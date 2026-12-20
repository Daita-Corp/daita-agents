"""Connect to, discover and health-check MySQL and MariaDB databases."""

from __future__ import annotations

import asyncio
import ssl
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import cache
from typing import Any, cast
from urllib.parse import parse_qsl, unquote, urlsplit

from ...._json import canonical_json
from ....catalog.models import ResourceKind, TabularColumn, TabularIndex
from ....security import SecretProvider, SecretReference, default_secret_provider
from ...dialects.mysql import SYSTEM_SCHEMAS
from ...discovery import DiscoveryAdapter
from ...models import DiscoveryRequest, SourceHealth, SourceRegistration
from ...network import private_destination
from ...protocols import ResourceAdapterError
from ...registry import (
    SourceChoice,
    SourceConnectForm,
    SourceFieldKind,
    SourceFormField,
    SourceTestResult,
)
from ...relational import InformationSchemaReconciler, RelationalReference, TableKey

MYSQL_ADAPTER_ID = "mysql"
# The PostgreSQL names, so one ssl_mode setting means the same on both types.
SSL_MODES = frozenset(
    {"disable", "allow", "prefer", "require", "verify-ca", "verify-full"}
)
_CONNECT_SECONDS = 8.0
_DISCOVERY_SECONDS = 60.0
_MAX_PROBE_SCHEMAS = 100
# Set on every connection so quoting, escapes and strictness never depend on the
# server's default: no ANSI_QUOTES, NO_BACKSLASH_ESCAPES or PIPES_AS_CONCAT.
SQL_MODE = (
    "ONLY_FULL_GROUP_BY,STRICT_TRANS_TABLES,NO_ZERO_IN_DATE,NO_ZERO_DATE,"
    "ERROR_FOR_DIVISION_BY_ZERO,NO_ENGINE_SUBSTITUTION"
)


class MySQLSourceError(ResourceAdapterError):
    def __init__(
        self, code: str, message: str, *, source_id: str = "mysql:unopened"
    ) -> None:
        super().__init__(source_id, code, message)


class MySQLTLSUnavailable(Exception):
    """The server offered no TLS where the SSL mode requires it."""


# --- Connections ------------------------------------------------------------


@cache
def _connection_class() -> Any:
    import aiomysql  # type: ignore[import-untyped]
    from pymysql.constants import CLIENT  # type: ignore[import-untyped]

    class _Connection(aiomysql.Connection):
        def __init__(self, *args: Any, tls_required: bool, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            # One statement per call: a second one is a protocol error.
            self.client_flag &= ~CLIENT.MULTI_STATEMENTS
            self._daita_tls_required = tls_required

        async def _request_authentication(self) -> None:
            # aiomysql otherwise continues in plain text when the server lacks TLS,
            # and a full caching_sha2 login would then fetch a key a relay supplies.
            # shortcut: aiomysql's handshake hook, pinned below 0.4; recheck on upgrade
            if self._daita_tls_required and not self.server_capabilities & CLIENT.SSL:
                raise MySQLTLSUnavailable()
            await super()._request_authentication()

    return _Connection


def _ssl_context(mode: str) -> tuple[ssl.SSLContext | None, bool]:
    """The TLS context for a mode, and whether TLS is required."""

    if mode == "disable":
        return None, False
    context = ssl.create_default_context()
    if mode not in {"verify-ca", "verify-full"}:
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
    else:
        context.check_hostname = mode == "verify-full"
    return context, mode not in {"allow", "prefer"}


async def _password(
    configuration: Mapping[str, object], secrets: SecretProvider, source_id: str
) -> str:
    reference = configuration.get("credential_ref")
    if reference is None:
        return ""
    if not isinstance(reference, str):
        raise MySQLSourceError(
            "mysql_configuration_invalid",
            "MySQL source credential reference is invalid.",
            source_id=source_id,
        )
    failed = False
    password: object = None
    try:
        password = await secrets.resolve(SecretReference.parse(reference))
    except asyncio.CancelledError:
        raise
    except Exception:
        # A provider's own text may hold the secret; none of it crosses.
        failed = True
    if failed:
        raise MySQLSourceError(
            "mysql_credential_unavailable",
            "MySQL credential resolution failed.",
            source_id=source_id,
        )
    if not isinstance(password, str) or not password:
        raise MySQLSourceError(
            "mysql_credential_invalid",
            "MySQL credential resolution returned an invalid value.",
            source_id=source_id,
        )
    return password


async def connect(
    configuration: Mapping[str, object],
    secrets: SecretProvider,
    *,
    source_id: str,
    found_rows: bool = False,
) -> Any:
    """One connection with a fixed sql_mode and autocommit off.

    ``found_rows`` makes an UPDATE report the rows it matched, not changed.
    """

    from pymysql.constants import CLIENT

    password = await _password(configuration, secrets, source_id)
    context, tls_required = _ssl_context(_text(configuration, "ssl_mode"))
    host, port = _text(configuration, "host"), _port(configuration)
    public_only = _public_network_only(configuration)
    connection = _connection_class()(
        host=host,
        port=port,
        user=_text(configuration, "username"),
        password=password,
        db=_text(configuration, "database"),
        charset="utf8mb4",
        use_unicode=True,
        autocommit=False,
        local_infile=False,
        ssl=context,
        connect_timeout=_CONNECT_SECONDS,
        client_flag=CLIENT.FOUND_ROWS if found_rows else 0,
        program_name="daita",
        tls_required=tls_required,
    )
    code = ""
    try:
        async with asyncio.timeout(_CONNECT_SECONDS):
            refusal = await private_destination(host, port) if public_only else None
            if refusal is not None:
                code = f"mysql_{refusal}"
            else:
                await connection._connect()
                await execute(connection, f"SET SESSION sql_mode = '{SQL_MODE}'")
    except asyncio.CancelledError:
        connection.close()
        raise
    except MySQLTLSUnavailable:
        code = "mysql_tls_unavailable"
    except Exception:
        # Driver text can carry addresses and server banners.
        code = "mysql_connect_failed"
    if code:
        connection.close()
        raise MySQLSourceError(code, _CONNECT_FAILURES[code], source_id=source_id)
    return connection


_CONNECT_FAILURES = {
    "mysql_tls_unavailable": (
        "The MySQL server offered no TLS, which the SSL mode requires."
    ),
    "mysql_host_resolution_failed": "MySQL host could not be resolved.",
    "mysql_network_disallowed": (
        "MySQL host must resolve only to public network addresses."
    ),
    "mysql_connect_failed": "MySQL source could not be opened.",
}


def _public_network_only(configuration: Mapping[str, object]) -> bool:
    value = configuration.get("public_network_only", False)
    if not isinstance(value, bool):
        raise MySQLSourceError(
            "mysql_configuration_invalid", "MySQL source network policy is invalid."
        )
    return value


async def execute(
    connection: Any, sql: str, parameters: Sequence[object] | None = None
) -> list[tuple[object, ...]]:
    """Run code-owned SQL in the driver's ``%s`` style; return its rows."""

    cursor = await connection.cursor()
    try:
        await cursor.execute(sql, None if parameters is None else tuple(parameters))
        return list(await cursor.fetchall()) if cursor.description else []
    finally:
        await cursor.close()


def errno(error: BaseException) -> int | None:
    """The server's error number, if a PyMySQL error carries one."""

    args = getattr(error, "args", ())
    return args[0] if args and type(args[0]) is int else None


def placeholders(count: int) -> str:
    return ", ".join(["%s"] * count)


# --- Discovery --------------------------------------------------------------

_RECONCILER = InformationSchemaReconciler("mysql")
_GENERATED = ("VIRTUAL GENERATED", "STORED GENERATED", "PERSISTENT GENERATED")
_TABLE_TYPES = "('BASE TABLE', 'VIEW', 'SYSTEM VERSIONED')"
# Binary order, so case-variant names never swap places between passes.
_NAME_ORDER = "CAST(TABLE_SCHEMA AS BINARY), CAST(TABLE_NAME AS BINARY)"


class _Reader:
    """information_schema queries for one pass, on the adapter's connection."""

    def __init__(self, connection: Any) -> None:
        self._connection = connection

    async def relations(
        self, schemas: tuple[str, ...], limit: int
    ) -> list[tuple[str, str, ResourceKind]]:
        rows = await execute(
            self._connection,
            "SELECT TABLE_SCHEMA, TABLE_NAME, TABLE_TYPE "
            "FROM information_schema.TABLES "
            f"WHERE TABLE_SCHEMA IN ({placeholders(len(schemas))}) "
            f"AND TABLE_TYPE IN {_TABLE_TYPES} ORDER BY {_NAME_ORDER} LIMIT %s",
            (*schemas, limit),
        )
        return [
            (
                str(schema),
                str(name),
                ResourceKind.VIEW if kind == "VIEW" else ResourceKind.TABLE,
            )
            for schema, name, kind in rows
        ]

    async def columns(
        self, tables: Sequence[TableKey]
    ) -> dict[TableKey, list[TabularColumn]]:
        return await table_columns(self._connection, tables)

    async def indexes(
        self, tables: Sequence[TableKey]
    ) -> dict[TableKey, list[TabularIndex]]:
        return await table_indexes(self._connection, tables)

    async def references(
        self, schemas: tuple[str, ...], limit: int
    ) -> list[RelationalReference]:
        rows = await execute(
            self._connection,
            "SELECT k.CONSTRAINT_NAME, k.TABLE_SCHEMA, k.TABLE_NAME, k.COLUMN_NAME, "
            "k.REFERENCED_TABLE_SCHEMA, k.REFERENCED_TABLE_NAME, "
            "k.REFERENCED_COLUMN_NAME, IFNULL(r.UPDATE_RULE, 'unknown'), "
            "IFNULL(r.DELETE_RULE, 'unknown') "
            "FROM information_schema.KEY_COLUMN_USAGE AS k "
            # MariaDB shows a read-only account the keys but not their rules.
            "LEFT JOIN information_schema.REFERENTIAL_CONSTRAINTS AS r "
            "ON r.CONSTRAINT_SCHEMA = k.CONSTRAINT_SCHEMA "
            "AND r.CONSTRAINT_NAME = k.CONSTRAINT_NAME AND r.TABLE_NAME = k.TABLE_NAME "
            f"WHERE k.TABLE_SCHEMA IN ({placeholders(len(schemas))}) "
            "AND k.REFERENCED_TABLE_NAME IS NOT NULL "
            "ORDER BY CAST(k.TABLE_SCHEMA AS BINARY), CAST(k.TABLE_NAME AS BINARY), "
            "CAST(k.CONSTRAINT_NAME AS BINARY), k.ORDINAL_POSITION",
            schemas,
        )
        found: dict[tuple[str, str, str], list[tuple[object, ...]]] = {}
        for row in rows:
            key = (str(row[1]), str(row[2]), str(row[0]))
            if key not in found and len(found) >= limit:
                break
            found.setdefault(key, []).append(row)
        return [
            RelationalReference(
                name=name,
                source=(schema, table),
                target=(str(items[0][4]), str(items[0][5])),
                source_columns=tuple(str(item[3]) for item in items),
                target_columns=tuple(str(item[6]) for item in items),
                on_update=str(items[0][7]),
                on_delete=str(items[0][8]),
            )
            for (schema, table, name), items in found.items()
        ]

    async def estimates(self, tables: Sequence[TableKey]) -> dict[TableKey, int | None]:
        wanted = set(tables)
        schemas = tuple(sorted({schema for schema, _ in wanted}))
        rows = await execute(
            self._connection,
            "SELECT TABLE_SCHEMA, TABLE_NAME, TABLE_ROWS FROM information_schema.TABLES "
            f"WHERE TABLE_SCHEMA IN ({placeholders(len(schemas))}) "
            "AND TABLE_TYPE <> 'VIEW'",
            schemas,
        )
        return {
            (str(schema), str(name)): int(count) if isinstance(count, int) else None
            for schema, name, count in rows
            if (str(schema), str(name)) in wanted
        }


async def table_columns(
    connection: Any, tables: Sequence[TableKey]
) -> dict[TableKey, list[TabularColumn]]:
    """Each wanted table's columns in order, its primary key marked."""

    wanted = set(tables)
    if not wanted:
        return {}
    schemas = tuple(sorted({schema for schema, _ in wanted}))
    rows = await execute(
        connection,
        "SELECT c.TABLE_SCHEMA, c.TABLE_NAME, c.COLUMN_NAME, c.ORDINAL_POSITION, "
        "c.COLUMN_TYPE, c.IS_NULLABLE, c.COLUMN_DEFAULT, c.EXTRA, c.COLLATION_NAME, "
        "c.COLUMN_COMMENT, s.SEQ_IN_INDEX, v.IS_UPDATABLE "
        "FROM information_schema.COLUMNS AS c "
        "LEFT JOIN information_schema.STATISTICS AS s "
        "ON s.TABLE_SCHEMA = c.TABLE_SCHEMA AND s.TABLE_NAME = c.TABLE_NAME "
        "AND s.COLUMN_NAME = c.COLUMN_NAME AND s.INDEX_NAME = 'PRIMARY' "
        "LEFT JOIN information_schema.VIEWS AS v "
        "ON v.TABLE_SCHEMA = c.TABLE_SCHEMA AND v.TABLE_NAME = c.TABLE_NAME "
        f"WHERE c.TABLE_SCHEMA IN ({placeholders(len(schemas))}) "
        "ORDER BY CAST(c.TABLE_SCHEMA AS BINARY), CAST(c.TABLE_NAME AS BINARY), "
        "c.ORDINAL_POSITION",
        schemas,
    )
    found: dict[TableKey, list[TabularColumn]] = {}
    for row in rows:
        key = (str(row[0]), str(row[1]))
        if key not in wanted:
            continue
        extra = str(row[7] or "").upper()
        generated = any(item in extra for item in _GENERATED)
        columns = found.setdefault(key, [])
        columns.append(
            TabularColumn(
                name=str(row[2]),
                native_type=_bounded(str(row[4]), 256),
                ordinal=len(columns),
                nullable=row[5] == "YES",
                primary_key_ordinal=int(cast(int, row[10])) if row[10] else None,
                default_expression=(
                    None if row[6] is None else _bounded(str(row[6]), 2_048)
                ),
                collation=None if row[8] is None else str(row[8]),
                identity="AUTO_INCREMENT" in extra,
                generated=generated,
                updatable=(row[11] == "YES") if row[11] is not None else not generated,
                comment=_bounded(str(row[9]), 2_048) if row[9] else None,
            )
        )
    return found


async def table_indexes(
    connection: Any, tables: Sequence[TableKey]
) -> dict[TableKey, list[TabularIndex]]:
    """Each wanted table's indexes over whole columns; prefix and expression keys
    constrain no column and are left out."""

    wanted = set(tables)
    if not wanted:
        return {}
    schemas = tuple(sorted({schema for schema, _ in wanted}))
    rows = await execute(
        connection,
        "SELECT TABLE_SCHEMA, TABLE_NAME, INDEX_NAME, NON_UNIQUE, INDEX_TYPE, "
        "COLUMN_NAME, SUB_PART FROM information_schema.STATISTICS "
        f"WHERE TABLE_SCHEMA IN ({placeholders(len(schemas))}) "
        f"ORDER BY {_NAME_ORDER}, CAST(INDEX_NAME AS BINARY), SEQ_IN_INDEX",
        schemas,
    )
    grouped: dict[tuple[str, str, str], list[tuple[object, ...]]] = {}
    for row in rows:
        if (str(row[0]), str(row[1])) in wanted:
            grouped.setdefault((str(row[0]), str(row[1]), str(row[2])), []).append(row)
    found: dict[TableKey, list[TabularIndex]] = {}
    for (schema, table, name), items in grouped.items():
        if any(item[5] is None or item[6] is not None for item in items):
            continue
        unique = not int(cast(int, items[0][3]))
        found.setdefault((schema, table), []).append(
            TabularIndex(
                name=name,
                kind=str(items[0][4]).lower(),
                columns=tuple(str(item[5]) for item in items),
                unique=unique,
                write_conflict_supported=unique,
            )
        )
    return found


def _bounded(value: str, maximum: int) -> str:
    value = value.strip()
    return value if len(value) <= maximum else value[: maximum - 3] + "..."


_SCHEMA_PROBE_SQL = (
    "SELECT s.SCHEMA_NAME, EXISTS (SELECT 1 FROM information_schema.TABLES AS t "
    "WHERE t.TABLE_SCHEMA = s.SCHEMA_NAME AND t.TABLE_TYPE = 'BASE TABLE') "
    "FROM information_schema.SCHEMATA AS s "
    f"WHERE s.SCHEMA_NAME NOT IN ({', '.join(repr(item) for item in sorted(SYSTEM_SCHEMAS))}) "
    "ORDER BY CAST(s.SCHEMA_NAME AS BINARY) LIMIT %s"
)

# The account's own grants: a GRANTEE filter keeps an account that can read the
# mysql schema from seeing everyone's.
_GRANTEE = (
    "CONCAT('''', SUBSTRING_INDEX(CURRENT_USER(), '@', 1), '''@''', "
    "SUBSTRING_INDEX(CURRENT_USER(), '@', -1), '''')"
)
_WRITE_PRIVILEGES = "('INSERT', 'UPDATE', 'DELETE', 'CREATE', 'DROP', 'ALTER')"


def _health_sql(count: int) -> str:
    listed = placeholders(count)
    return (
        "SELECT CURRENT_USER(), "
        "(SELECT GROUP_CONCAT(PRIVILEGE_TYPE) FROM information_schema.USER_PRIVILEGES "
        f"WHERE GRANTEE = {_GRANTEE}), "
        "(SELECT COUNT(DISTINCT TABLE_SCHEMA) FROM information_schema.SCHEMA_PRIVILEGES "
        f"WHERE GRANTEE = {_GRANTEE} AND PRIVILEGE_TYPE IN {_WRITE_PRIVILEGES} "
        f"AND TABLE_SCHEMA IN ({listed})), "
        "(SELECT COUNT(*) FROM (SELECT TABLE_SCHEMA, TABLE_NAME "
        "FROM information_schema.TABLE_PRIVILEGES "
        f"WHERE GRANTEE = {_GRANTEE} AND PRIVILEGE_TYPE IN {_WRITE_PRIVILEGES} "
        f"AND TABLE_SCHEMA IN ({listed}) UNION SELECT TABLE_SCHEMA, TABLE_NAME "
        "FROM information_schema.COLUMN_PRIVILEGES "
        f"WHERE GRANTEE = {_GRANTEE} AND PRIVILEGE_TYPE IN ('INSERT', 'UPDATE') "
        f"AND TABLE_SCHEMA IN ({listed})) AS writable)"
    )


_ADMIN_PRIVILEGES = frozenset({"SUPER", "GRANT OPTION", "CREATE USER", "SHUTDOWN"})
_GLOBAL_WRITES = frozenset(
    {"INSERT", "UPDATE", "DELETE", "CREATE", "DROP", "ALTER", "FILE", "ALL PRIVILEGES"}
)


def health_details(row: Sequence[object]) -> dict[str, object]:
    """The account, whether it can only read, and a sentence for each broad grant."""

    held = {item.strip() for item in str(row[1] or "").split(",") if item.strip()}
    writable_schemas = int(cast(int, row[2] or 0))
    writable_tables = int(cast(int, row[3] or 0))
    warnings: list[str] = []
    if held & _ADMIN_PRIVILEGES or "ALL PRIVILEGES" in held:
        warnings.append("This account has global administrative privileges.")
    if held & _GLOBAL_WRITES:
        warnings.append(
            "This account can change data or objects in every database on the server."
        )
    if "FILE" in held:
        warnings.append("This account can read and write files on the server host.")
    if writable_schemas:
        warnings.append(
            f"This account can change data in {writable_schemas} configured "
            f"database{'' if writable_schemas == 1 else 's'} as a whole."
        )
    if writable_tables:
        warnings.append(
            f"This account can change data in {writable_tables} table"
            f"{'' if writable_tables == 1 else 's'}. Daita only writes what is "
            "enabled and approved, but a read-only account is safer unless writes "
            "are planned."
        )
    return {
        "role": str(row[0]),
        "read_only": not (
            held & (_ADMIN_PRIVILEGES | _GLOBAL_WRITES)
            or writable_schemas
            or writable_tables
        ),
        "warnings": tuple(warnings),
    }


class MySQLResourceAdapter(DiscoveryAdapter):
    def __init__(
        self,
        *,
        registration: SourceRegistration,
        connection: Any,
        clock: Callable[[], datetime],
    ) -> None:
        super().__init__(registration=registration, clock=clock)
        self._connection = connection

    async def _discover(self, request: DiscoveryRequest) -> tuple[Any, Any]:
        failed = False
        batches = None
        try:
            async with asyncio.timeout(_DISCOVERY_SECONDS):
                await execute(self._connection, "START TRANSACTION READ ONLY")
                batches = await _RECONCILER.reconcile(
                    request,
                    _Reader(self._connection),
                    _configuration_schemas(self._registration.configuration),
                )
                await execute(self._connection, "COMMIT")
        except asyncio.CancelledError:
            self._connection.close()
            self._closed = True
            raise
        except ResourceAdapterError:
            raise
        except Exception:
            # Server text can carry identifiers an attacker chose.
            failed = True
        if failed or batches is None:
            self._connection.close()
            self._closed = True
            raise MySQLSourceError(
                "mysql_discovery_failed",
                "MySQL source discovery failed.",
                source_id=self._registration.id,
            )
        return batches

    async def health(self) -> SourceHealth:
        async with self._lock:
            checked_at = self._clock()
            if self._closed:
                return self._health(
                    checked_at, healthy=False, error_code="source_closed"
                )
            details = None
            try:
                schemas = _configuration_schemas(self._registration.configuration)
                rows = await execute(
                    self._connection, _health_sql(len(schemas)), schemas * 3
                )
                await execute(self._connection, "COMMIT")
                details = health_details(rows[0])
            except asyncio.CancelledError:
                raise
            except Exception:
                details = None
            return self._health(
                checked_at,
                healthy=details is not None,
                error_code=None if details else "mysql_health_failed",
                details=details or {},
            )

    async def _release(self) -> None:
        self._connection.close()


# --- The source -------------------------------------------------------------


@dataclass(frozen=True)
class MySQLSource:
    """A MySQL or MariaDB database, and the other databases the agent may read.

    ``schemas`` always starts with ``database``, where unqualified names resolve.
    """

    host: str
    database: str
    username: str
    credential: SecretReference | None = None
    port: int = 3306
    schemas: tuple[str, ...] = ()
    ssl_mode: str = "require"
    public_network_only: bool = False
    name: str | None = None
    secret_provider: SecretProvider = field(
        default_factory=default_secret_provider, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.host, str) or not 1 <= len(self.host) <= 253:
            raise ValueError("host must be a hostname or address")
        if any(mark in self.host for mark in ("://", "/", "@")) or any(
            character.isspace() for character in self.host
        ):
            raise ValueError("host must be a hostname or address")
        _name(self.database, "database")
        if not isinstance(self.username, str) or not 1 <= len(self.username) <= 128:
            raise ValueError("username must be from 1 through 128 characters")
        if "\0" in self.username:
            raise ValueError("username is invalid")
        if type(self.port) is not int or not 1 <= self.port <= 65_535:
            raise ValueError("port must be from 1 through 65535")
        if self.ssl_mode not in SSL_MODES:
            raise ValueError("ssl_mode is not supported")
        if not isinstance(self.public_network_only, bool):
            raise TypeError("public_network_only must be a boolean")
        if self.credential is not None and not isinstance(
            self.credential, SecretReference
        ):
            raise TypeError("credential must be a SecretReference")
        if not isinstance(self.secret_provider, SecretProvider):
            raise TypeError("secret_provider must implement SecretProvider")
        if self.name is not None and (
            not isinstance(self.name, str) or not 1 <= len(self.name.strip()) <= 512
        ):
            raise ValueError("name must be from 1 through 512 characters")
        if not isinstance(self.schemas, tuple | list):
            raise TypeError("schemas must be a sequence of database names")
        schemas = tuple(dict.fromkeys((self.database, *self.schemas)))
        if len(schemas) > 64:
            raise ValueError("schemas holds at most 64 databases")
        for schema in schemas:
            _name(schema, "schema")
        object.__setattr__(self, "schemas", schemas)

    def configuration(self) -> dict[str, object]:
        configuration: dict[str, object] = {
            "database": self.database,
            "host": self.host,
            "port": self.port,
            "schemas": self.schemas,
            "ssl_mode": self.ssl_mode,
            "username": self.username,
        }
        if self.public_network_only:
            configuration["public_network_only"] = True
        if self.credential is not None:
            configuration["credential_ref"] = self.credential.to_uri()
        return configuration

    async def open(
        self,
        *,
        agent_id: str,
        attached_at: datetime,
        clock: Callable[[], datetime],
    ) -> MySQLResourceAdapter:
        registration = SourceRegistration.build(
            agent_id=agent_id,
            adapter_id=MYSQL_ADAPTER_ID,
            native_identity="mysql:"
            + canonical_json(
                {
                    "database": self.database,
                    "host": self.host,
                    "port": self.port,
                    "schemas": self.schemas,
                    "username": self.username,
                }
            ),
            display_name=self.name or self.database,
            configuration=self.configuration(),
            attached_at=attached_at,
        )
        connection = await connect(
            registration.configuration, self.secret_provider, source_id=registration.id
        )
        return MySQLResourceAdapter(
            registration=registration, connection=connection, clock=clock
        )

    async def list_databases(self) -> SourceTestResult:
        """Connect once and list the databases the account can see."""

        connection = await connect(
            self.configuration(), self.secret_provider, source_id="mysql:probe"
        )
        rows: list[tuple[object, ...]] | None = None
        try:
            rows = await execute(
                connection, _SCHEMA_PROBE_SQL, (_MAX_PROBE_SCHEMAS + 1,)
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            rows = None
        finally:
            connection.close()
        if rows is None:
            raise MySQLSourceError(
                "mysql_probe_failed",
                "MySQL database listing failed.",
                source_id="mysql:probe",
            )
        return SourceTestResult(
            setting="schemas",
            choices=tuple(
                SourceChoice(str(name), suggested=bool(tables))
                for name, tables in rows[:_MAX_PROBE_SCHEMAS]
            ),
            truncated=len(rows) > _MAX_PROBE_SCHEMAS,
        )


def _name(value: object, label: str) -> None:
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= 64
        or value != value.rstrip()
        or "\0" in value
    ):
        raise ValueError(f"{label} must be a MySQL database name")
    if value.lower() in SYSTEM_SCHEMAS:
        raise ValueError(f"{label} cannot be a MySQL system database")


def mysql_source_from_registration(
    registration: SourceRegistration, *, secret_provider: SecretProvider
) -> MySQLSource:
    """Rebuild one stored MySQL source from its exact configuration."""

    configuration = registration.configuration
    required = {"database", "host", "port", "schemas", "ssl_mode", "username"}
    optional = {"credential_ref", "public_network_only"}
    if not required <= set(configuration) <= required | optional:
        raise ValueError("MySQL source configuration is invalid")
    reference = configuration.get("credential_ref")
    try:
        if reference is not None and not isinstance(reference, str):
            raise TypeError("credential_ref must be text")
        schemas = configuration["schemas"]
        if not isinstance(schemas, tuple):
            raise TypeError("schemas must be a tuple")
        return MySQLSource(
            host=_text(configuration, "host"),
            port=_port(configuration),
            database=_text(configuration, "database"),
            username=_text(configuration, "username"),
            credential=None if reference is None else SecretReference.parse(reference),
            schemas=schemas,
            ssl_mode=_text(configuration, "ssl_mode"),
            public_network_only=_public_network_only(configuration),
            name=registration.display_name,
            secret_provider=secret_provider,
        )
    except (TypeError, ValueError, MySQLSourceError) as error:
        raise ValueError("MySQL source configuration is invalid") from error


def _text(configuration: Mapping[str, object], key: str) -> str:
    value = configuration.get(key)
    if not isinstance(value, str) or not value:
        raise MySQLSourceError(
            "mysql_configuration_invalid", f"MySQL source {key} is invalid."
        )
    return value


def _port(configuration: Mapping[str, object]) -> int:
    value = configuration.get("port")
    if type(value) is not int or not 1 <= value <= 65_535:
        raise MySQLSourceError(
            "mysql_configuration_invalid", "MySQL source port is invalid."
        )
    return value


def _configuration_schemas(configuration: Mapping[str, object]) -> tuple[str, ...]:
    value = configuration.get("schemas")
    if not isinstance(value, tuple | list) or not value:
        raise MySQLSourceError(
            "mysql_configuration_invalid", "MySQL source databases are invalid."
        )
    return tuple(str(item) for item in value)


# --- The connect form -------------------------------------------------------


def _connect_mysql(
    settings: Mapping[str, object],
    name: str | None,
    credential: SecretReference | None,
    secrets: SecretProvider,
) -> MySQLSource:
    return MySQLSource(
        host=cast(str, settings["host"]),
        port=cast(int, settings.get("port", 3306)),
        database=cast(str, settings["database"]),
        username=cast(str, settings["username"]),
        credential=credential,
        schemas=tuple(cast(list[str], settings.get("schemas", ()))),
        ssl_mode=cast(str, settings.get("ssl_mode", "require")),
        public_network_only=cast(bool, settings.get("public_network_only", False)),
        name=name,
        secret_provider=secrets,
    )


async def _test_mysql(
    settings: Mapping[str, object],
    credential: SecretReference | None,
    secrets: SecretProvider,
) -> SourceTestResult:
    return await _connect_mysql(settings, None, credential, secrets).list_databases()


def _mysql_settings(configuration: Mapping[str, object]) -> dict[str, object]:
    settings: dict[str, object] = {
        "host": _text(configuration, "host"),
        "port": _port(configuration),
        "database": _text(configuration, "database"),
        "username": _text(configuration, "username"),
        "schemas": list(_configuration_schemas(configuration)),
        "ssl_mode": _text(configuration, "ssl_mode"),
    }
    if _public_network_only(configuration):
        settings["public_network_only"] = True
    return settings


MAX_MYSQL_CONNECTION_URL_BYTES = 64 * 1_024
# MySQL's own ssl-mode names, PostgreSQL's, and the sslaccept values hosted
# MySQL connection strings carry.
_URL_SSL_MODES = {
    "disabled": "disable",
    "preferred": "prefer",
    "required": "require",
    "verify_ca": "verify-ca",
    "verify_identity": "verify-full",
    **{mode: mode for mode in SSL_MODES},
}
_URL_SSL_ACCEPT = {"strict": "verify-full", "accept_invalid_certs": "require"}


def parse_mysql_url(value: str) -> tuple[dict[str, object], str | None]:
    """Read connection settings, and any password, from a mysql:// URL."""

    invalid = ValueError("MySQL connection URL is invalid")
    if (
        not isinstance(value, str)
        or not value
        or len(value.encode("utf-8", "surrogatepass")) > MAX_MYSQL_CONNECTION_URL_BYTES
        or any(ord(character) < 32 or ord(character) == 127 for character in value)
    ):
        raise invalid
    try:
        parsed = urlsplit(value)
        host = parsed.hostname
        port = 3306 if parsed.port is None else parsed.port
        username = parsed.username
        password = parsed.password
        parameters = parse_qsl(parsed.query, strict_parsing=bool(parsed.query))
    except (TypeError, ValueError):
        raise invalid from None
    database = parsed.path[1:]
    if (
        parsed.scheme not in {"mysql", "mariadb"}
        or parsed.fragment
        or not host
        or "," in host
        or not username
        or not database
        or "/" in database
    ):
        raise invalid
    ssl_mode = "require"
    for name, item in parameters:
        if name in {"ssl-mode", "sslmode", "ssl_mode"}:
            mode = _URL_SSL_MODES.get(item.lower())
        elif name == "sslaccept":
            mode = _URL_SSL_ACCEPT.get(item.lower())
        else:
            mode = None
        if mode is None:
            raise invalid
        ssl_mode = mode
    try:
        settings: dict[str, object] = {
            "host": host,
            "port": port,
            "database": unquote(database, errors="strict"),
            "username": unquote(username, errors="strict"),
            "ssl_mode": ssl_mode,
        }
        secret = unquote(password, errors="strict") if password else None
    except UnicodeDecodeError:
        raise invalid from None
    return settings, secret


MYSQL_CONNECT_FORM = SourceConnectForm(
    # The same schemas as PostgreSQL's settings of these names.
    settings={
        "host": {"type": "string", "minLength": 1, "maxLength": 253},
        "port": {"type": "integer", "minimum": 1, "maximum": 65_535},
        "database": {"type": "string", "minLength": 1, "maxLength": 128},
        "username": {"type": "string", "minLength": 1, "maxLength": 128},
        "schemas": {
            "type": "array",
            "minItems": 1,
            "maxItems": 64,
            "items": {"type": "string", "minLength": 1, "maxLength": 63},
        },
        "ssl_mode": {"type": "string", "enum": sorted(SSL_MODES)},
    },
    required=("host", "database", "username"),
    build=_connect_mysql,
    credential_label="Password",
    hint="schemas: other databases to read besides database",
    fields={
        "host": SourceFormField("Host", placeholder="db.example.com"),
        "port": SourceFormField("Port", SourceFieldKind.NUMBER, default=3306),
        "database": SourceFormField(
            "Database", help="Where unqualified table names resolve."
        ),
        "username": SourceFormField("Username", help="A read-only account is best."),
        "password": SourceFormField(
            "Password",
            SourceFieldKind.SECRET,
            help="Kept in the keychain, never in the source's settings.",
        ),
        "schemas": SourceFormField(
            "Databases",
            SourceFieldKind.LIST,
            help="Other databases the agent may read; a test lists them.",
        ),
        "ssl_mode": SourceFormField(
            "SSL mode", SourceFieldKind.ENUM, default="require"
        ),
        "public_network_only": SourceFormField(
            "Public network only",
            SourceFieldKind.BOOLEAN,
            help="Refuse a host that resolves to a private address.",
            default=False,
        ),
    },
    shortcut=parse_mysql_url,
    test=_test_mysql,
    from_configuration=_mysql_settings,
)


__all__ = [
    "MAX_MYSQL_CONNECTION_URL_BYTES",
    "MYSQL_ADAPTER_ID",
    "MYSQL_CONNECT_FORM",
    "MySQLResourceAdapter",
    "MySQLSource",
    "MySQLSourceError",
    "connect",
    "execute",
    "mysql_source_from_registration",
    "parse_mysql_url",
]
