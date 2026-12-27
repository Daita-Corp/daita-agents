"""Preview and transactionally execute one policy-checked MySQL write.

Preview runs the derived SELECT in a read-only consistent snapshot: no row lock,
no trigger. Apply reruns it as a locking read in the write transaction, refuses
any change, runs the statement, and rolls back unless MySQL reports the count the
locked read predicts (an upsert's rows are also reread and compared).
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any

from ...._json import FrozenJsonObject, canonical_json
from ....capabilities import (
    EffectEvidenceBasis,
    EffectObservation,
    EffectOutcome,
    ToolExecution,
)
from ....catalog.models import ResourceKind, catalog_resource_id
from ....domains.data.capabilities import VerifiedEffect
from ....domains.data.sql import (
    SqlValidationIssue,
    WriteFacts,
    WritePreview,
    denied_relations,
    shown_row_key,
    write_permission_issue,
)
from ....security import SecretProvider, default_secret_provider
from ....storage.sqlite_records import (
    RelationalWriteScope,
    SourcePermissionStateError,
    relational_write_authorization_fingerprint,
)
from ...errors import RelationalWriteCancelled, RelationalWriteError
from ...models import SourceRegistration
from ...protocols import SourcePermissionStore
from ...relational import json_value
from ...write_readiness import (
    RelationalWriteReadiness,
    unwritable_source_readiness,
    write_readiness,
)
from .mysql import _GRANTEE, MYSQL_ADAPTER_ID, MySQLSourceError, connect, errno, execute
from .mysql_query import set_time_limit
from .mysql_write_sql import (
    COLUMN_DEFAULT,
    COMPUTED_AT_WRITE,
    MySQLStatement,
    derived_scan,
    describe_write,
    server_affected_rows,
)

_MAX_SAMPLE_ROWS = 5
_MAX_SAMPLE_BYTES = 64 * 1_024
_MAX_LISTED_NAMES = 16
_SAMPLE_CELL_CHARACTERS = 1_024
_CASCADING_RULES = frozenset({"CASCADE", "SET NULL", "SET DEFAULT"})
_REPLICATION = frozenset({"REPLICATION SLAVE", "REPLICA"})
# Server error numbers; a client error (2000 and up) leaves the outcome unknown.
_TIME_LIMITS = frozenset({3024, 1969, 1317})
_DENIED = frozenset({1044, 1142, 1143, 1227, 1370})
_CONSTRAINTS = frozenset(
    {1048, 1062, 1216, 1217, 1263, 1364, 1406, 1451, 1452, 1557, 1586, 3819, 4025}
)
_DATA_ERRORS = frozenset({1264, 1265, 1292, 1366, 1367, 3140})
_UNDEFINED = frozenset({1054, 1146})
_CONNECTION_LOST = frozenset({2003, 2006, 2013, 2055})

_TABLE_SQL = (
    "/* daita:mysql.write_table */ SELECT TABLE_TYPE, ENGINE "
    "FROM information_schema.TABLES WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s"
)
_COLUMNS_SQL = (
    "/* daita:mysql.write_columns */ SELECT COLUMN_NAME, COLUMN_TYPE, IS_NULLABLE, "
    "COLUMN_DEFAULT, EXTRA FROM information_schema.COLUMNS "
    "WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s ORDER BY ORDINAL_POSITION"
)
_INDEXES_SQL = (
    "/* daita:mysql.write_indexes */ SELECT INDEX_NAME, NON_UNIQUE, COLUMN_NAME, "
    "SUB_PART FROM information_schema.STATISTICS "
    "WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s "
    "ORDER BY INDEX_NAME = 'PRIMARY' DESC, CAST(INDEX_NAME AS BINARY), SEQ_IN_INDEX"
)
_TRIGGERS_SQL = (
    "/* daita:mysql.write_triggers */ SELECT TRIGGER_NAME "
    "FROM information_schema.TRIGGERS "
    "WHERE EVENT_OBJECT_SCHEMA = %s AND EVENT_OBJECT_TABLE = %s "
    "ORDER BY CAST(TRIGGER_NAME AS BINARY)"
)
# Rules a low-privilege account cannot see read as unknown, so they still warn.
_CASCADES_SQL = (
    "/* daita:mysql.write_cascades */ SELECT DISTINCT k.TABLE_SCHEMA, k.TABLE_NAME, "
    "r.DELETE_RULE, r.UPDATE_RULE FROM information_schema.KEY_COLUMN_USAGE AS k "
    "LEFT JOIN information_schema.REFERENTIAL_CONSTRAINTS AS r "
    "ON r.CONSTRAINT_SCHEMA = k.CONSTRAINT_SCHEMA "
    "AND r.CONSTRAINT_NAME = k.CONSTRAINT_NAME AND r.TABLE_NAME = k.TABLE_NAME "
    "WHERE k.REFERENCED_TABLE_SCHEMA = %s AND k.REFERENCED_TABLE_NAME = %s"
)
# The account's own grants at each level; roles' grants do not show here.
_PRIVILEGES_SQL = (
    "/* daita:mysql.write_grants */ "
    "SELECT 'global', PRIVILEGE_TYPE, NULL FROM information_schema.USER_PRIVILEGES "
    f"WHERE GRANTEE = {_GRANTEE} "
    "UNION ALL SELECT 'table', PRIVILEGE_TYPE, NULL "
    "FROM information_schema.SCHEMA_PRIVILEGES "
    f"WHERE GRANTEE = {_GRANTEE} AND %s LIKE TABLE_SCHEMA "
    "UNION ALL SELECT 'table', PRIVILEGE_TYPE, NULL "
    "FROM information_schema.TABLE_PRIVILEGES "
    f"WHERE GRANTEE = {_GRANTEE} AND TABLE_SCHEMA = %s AND TABLE_NAME = %s "
    "UNION ALL SELECT 'column', PRIVILEGE_TYPE, COLUMN_NAME "
    "FROM information_schema.COLUMN_PRIVILEGES "
    f"WHERE GRANTEE = {_GRANTEE} AND TABLE_SCHEMA = %s AND TABLE_NAME = %s"
)


@dataclass(frozen=True, slots=True)
class _Grants:
    """What this account holds on one table, from its own grants."""

    global_privileges: frozenset[str]
    table_privileges: frozenset[str]
    column_privileges: frozenset[tuple[str, str]]

    def column(self, privilege: str, column: str) -> bool:
        return (
            privilege in self.table_privileges
            or (privilege, column.lower()) in self.column_privileges
        )


@dataclass(frozen=True, slots=True)
class _LiveTable:
    """What the table's metadata says: columns, keys, guardrails and warnings."""

    facts: Mapping[str, object]
    # (name, type, nullable, default, extra) for each column.
    columns: tuple[tuple[object, ...], ...]
    triggers: tuple[str, ...]
    # Whether this account can see every trigger on the table.
    triggers_visible: bool
    cascades: tuple[str, ...]
    # Each unique index over whole columns, primary key first.
    unique_keys: tuple[tuple[str, ...], ...]
    indexed: frozenset[str]
    grants: _Grants = field(compare=False)

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(str(column[0]) for column in self.columns)

    @property
    def structure_sha256(self) -> str:
        return _sha256_json(
            {
                "facts": dict(self.facts),
                "columns": self.columns,
                "triggers": self.triggers,
                "triggers_visible": self.triggers_visible,
                "cascades": self.cascades,
                "keys": self.unique_keys,
            }
        )

    def column(self, name: str) -> tuple[object, ...] | None:
        return next(
            (item for item in self.columns if str(item[0]).lower() == name.lower()),
            None,
        )


@dataclass(frozen=True, slots=True)
class _Scan:
    counts: Mapping[str, int]
    target_set_sha256: str
    samples: tuple[Mapping[str, object], ...]
    samples_omitted: bool
    # An upsert's incoming rows: each update's row as it was, and each insert.
    updates: Mapping[int, object] = field(default_factory=dict)
    inserts: frozenset[int] = frozenset()

    @property
    def affected_rows(self) -> int:
        return sum(count for action, count in self.counts.items() if action != "skip")


class MySQLWriteBackend:
    """Own the one write flow: readiness, preview and the bounded transaction."""

    def __init__(
        self,
        sources: SourcePermissionStore,
        secret_provider: SecretProvider | None = None,
        *,
        clock: Callable[[], datetime] | None = None,
        statement_timeout_seconds: float = 5.0,
        lock_timeout_seconds: float = 1.0,
        cleanup_timeout_seconds: float = 1.0,
    ) -> None:
        provider = default_secret_provider(secret_provider)
        if not isinstance(provider, SecretProvider):
            raise TypeError("secret_provider must implement SecretProvider")
        for value, name, maximum in (
            (statement_timeout_seconds, "statement_timeout_seconds", 60),
            (lock_timeout_seconds, "lock_timeout_seconds", 10),
            (cleanup_timeout_seconds, "cleanup_timeout_seconds", 10),
        ):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not 0 < float(value) <= maximum
            ):
                raise ValueError(f"{name} must be positive and at most {maximum}")
        self._sources = sources
        self._secret_provider = provider
        self._clock = clock or (lambda: datetime.now(UTC))
        self._statement_timeout_seconds = float(statement_timeout_seconds)
        self._lock_timeout_seconds = float(lock_timeout_seconds)
        self._cleanup_timeout_seconds = float(cleanup_timeout_seconds)

    def describe(
        self,
        sql: str,
        *,
        source_id: str,
        parameters: Sequence[object] = (),
        allowed_resource_ids: frozenset[str] | None = None,
        schemas: tuple[str, ...] = (),
    ) -> WriteFacts | tuple[SqlValidationIssue, ...]:
        """Parse for early errors; the live table is checked in each transaction."""

        return describe_write(
            sql,
            source_id=source_id,
            parameters=parameters,
            allowed_resource_ids=allowed_resource_ids,
            schemas=schemas,
        )

    # --- Shared steps --------------------------------------------------------

    async def _registration(self, agent_id: str, source_id: str) -> SourceRegistration:
        registration = await self._sources.load_source(agent_id, source_id)
        if (
            registration is None
            or registration.agent_id != agent_id
            or registration.id != source_id
            or not registration.active
            or registration.adapter_id != MYSQL_ADAPTER_ID
        ):
            raise RelationalWriteError(
                "write_source_not_available",
                "The selected source is not an active MySQL source owned by this "
                "agent.",
            )
        return registration

    async def _current_scope(
        self, registration: SourceRegistration, facts: WriteFacts
    ) -> RelationalWriteScope:
        """Recheck stored permission: it can change while a write waits."""

        try:
            scopes = await self._sources.list_relational_write_scopes(
                registration.agent_id, registration.id
            )
            read_scope = await self._sources.load_source_read_scope(
                registration.agent_id, registration.id
            )
        except SourcePermissionStateError:
            raise RelationalWriteError(
                "source_permission_state_invalid",
                "Stored source permission state is missing or invalid.",
            ) from None
        scope = next(
            (item for item in scopes if item.resource_id == facts.resource_id), None
        )
        denied = denied_relations(facts, read_scope)  # type: ignore[arg-type]
        if scope is None or denied is None or denied:
            raise RelationalWriteError(
                "resource_write_not_allowed",
                f"{facts.table} no longer has the permission this write needs.",
            )
        if (
            scope.authorization_fingerprint
            != relational_write_authorization_fingerprint(
                source=registration, scope=scope
            )
        ):
            raise RelationalWriteError(
                "source_permission_state_invalid",
                "Stored source permission state is missing or invalid.",
            )
        if write_permission_issue(scope, facts) is not None:
            raise RelationalWriteError(
                "resource_write_not_allowed",
                f"{facts.table} no longer has the permission this write needs.",
            )
        return scope

    async def _open(self, registration: SourceRegistration, *, write: bool) -> Any:
        """A connection inside one REPEATABLE READ transaction with bounded waits."""

        connection = await connect(
            registration.configuration,
            self._secret_provider,
            source_id=registration.id,
            found_rows=write,
        )
        try:
            async with asyncio.timeout(self._statement_timeout_seconds + 1):
                await set_time_limit(connection, self._statement_timeout_seconds)
                # Session-wide on a connection that lives for this one transaction.
                lock = max(1, math.ceil(self._lock_timeout_seconds))
                await execute(
                    connection, "SET SESSION innodb_lock_wait_timeout = %s", (lock,)
                )
                await execute(connection, "SET SESSION lock_wait_timeout = %s", (lock,))
                await execute(
                    connection, "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ"
                )
                await execute(
                    connection,
                    (
                        "START TRANSACTION READ WRITE"
                        if write
                        else "START TRANSACTION READ ONLY, WITH CONSISTENT SNAPSHOT"
                    ),
                )
        except BaseException:
            connection.close()
            raise
        return connection

    async def _fetch(
        self, connection: Any, sql: str, parameters: Sequence[object] = ()
    ) -> list[tuple[object, ...]]:
        async with asyncio.timeout(self._statement_timeout_seconds + 1):
            return await execute(connection, sql, tuple(parameters) or None)

    async def _finish(self, connection: Any, finished: bool) -> bool:
        """Roll back an unfinished transaction and close; whether it rolled back."""

        rolled_back = True
        if connection is None:
            return rolled_back
        try:
            if not finished:
                try:
                    async with asyncio.timeout(self._cleanup_timeout_seconds):
                        await connection.rollback()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    rolled_back = False
        finally:
            # Closing without COMMIT also ends the transaction on the server.
            connection.close()
        return rolled_back

    async def _live_table(
        self,
        connection: Any,
        table: str,
        update_columns: tuple[str, ...],
        insert_columns: tuple[str, ...],
    ) -> _LiveTable:
        schema, _, name = table.partition(".")
        found = await self._fetch(connection, _TABLE_SQL, (schema, name))
        if not found:
            raise RelationalWriteError(
                "write_resource_not_writable", f"{table} does not exist."
            )
        table_type, engine = found[0]
        columns = tuple(
            (str(row[0]), str(row[1]), row[2] == "YES", row[3], str(row[4] or ""))
            for row in await self._fetch(connection, _COLUMNS_SQL, (schema, name))
        )
        grouped: dict[str, list[tuple[object, ...]]] = {}
        for row in await self._fetch(connection, _INDEXES_SQL, (schema, name)):
            grouped.setdefault(str(row[0]), []).append(row)
        indexed = frozenset(
            str(row[2]).lower()
            for rows in grouped.values()
            for row in rows
            if row[2] is not None
        )
        unique_keys = tuple(
            tuple(str(row[2]) for row in rows)
            for rows in grouped.values()
            if not int(str(rows[0][1]))
            and all(row[2] is not None and row[3] is None for row in rows)
        )
        triggers = tuple(
            str(row[0])
            for row in await self._fetch(connection, _TRIGGERS_SQL, (schema, name))
        )
        cascades = tuple(
            dict.fromkeys(
                f"{row[0]}.{row[1]}"
                for row in await self._fetch(connection, _CASCADES_SQL, (schema, name))
                if row[2] is None
                or row[3] is None
                or {str(row[2]), str(row[3])} & _CASCADING_RULES
            )
        )
        grants = await self._grants(connection, schema, name)
        update_ok = all(grants.column("UPDATE", item) for item in update_columns)
        insert_ok = all(grants.column("INSERT", item) for item in insert_columns)
        facts: dict[str, object] = {
            "relation_kind": "r" if table_type == "BASE TABLE" else "v",
            "transactional": str(engine or "").upper() == "INNODB",
            "role_superuser": "SUPER" in grants.global_privileges,
            "role_create_database": "CREATE" in grants.global_privileges,
            "role_create_role": "CREATE USER" in grants.global_privileges,
            "role_replication": bool(grants.global_privileges & _REPLICATION),
            "can_select_table": "SELECT" in grants.table_privileges,
            "can_delete_rows": "DELETE" in grants.table_privileges,
            "can_update_columns": update_ok,
            "can_insert_columns": insert_ok,
        }
        return _LiveTable(
            facts=facts,
            columns=columns,
            triggers=triggers,
            triggers_visible="TRIGGER" in grants.table_privileges,
            cascades=cascades,
            unique_keys=unique_keys,
            indexed=indexed,
            grants=grants,
        )

    async def _grants(self, connection: Any, schema: str, table: str) -> _Grants:
        rows = await self._fetch(
            connection, _PRIVILEGES_SQL, (schema, schema, table, schema, table)
        )
        global_privileges = frozenset(
            str(row[1]).upper() for row in rows if row[0] == "global"
        )
        return _Grants(
            global_privileges=global_privileges,
            table_privileges=global_privileges
            | {str(row[1]).upper() for row in rows if row[0] == "table"},
            column_privileges=frozenset(
                (str(row[1]).upper(), str(row[2]).lower())
                for row in rows
                if row[0] == "column"
            ),
        )

    async def _prepare(
        self, connection: Any, facts: WriteFacts
    ) -> tuple[_LiveTable, tuple[tuple[str, ...], ...]]:
        """The live table and, for an upsert, the unique keys MySQL can match."""

        live = await self._live_table(
            connection, facts.table, facts.update_columns, facts.insert_columns
        )
        _admit_guardrails(live, facts)
        return live, _conflict_keys(live, facts)

    async def _scan(
        self,
        connection: Any,
        facts: WriteFacts,
        live: _LiveTable,
        keys: tuple[tuple[str, ...], ...],
        max_rows: int,
        *,
        mode: str,
    ) -> _Scan:
        """Stream the derived rows: count each target once and digest what it found.

        Row values join the digest only when another evaluation would repeat them.
        """

        statement = MySQLStatement.of(facts)
        varies = statement.varies
        columns = live.column_names
        shown_key = _shown_key(live, facts)
        derived = derived_scan(statement, columns, keys, mode=mode)
        counts: dict[str, int] = {}
        samples: list[Mapping[str, object]] = []
        digest = 0
        incoming: dict[int, list[tuple[object, ...]]] = {}

        def admit(action: str) -> None:
            counts[action] = counts.get(action, 0) + 1
            if sum(n for a, n in counts.items() if a != "skip") > max_rows:
                raise RelationalWriteError(
                    "write_row_limit",
                    f"This write touches more than the {max_rows} rows allowed on "
                    f"{facts.table}. Narrow it, or ask a person to raise the limit.",
                    {"max_rows": max_rows},
                )

        n = len(columns)
        k = len(facts.insert_columns)
        position = 0
        async with asyncio.timeout(self._statement_timeout_seconds + 1):
            async for row in _stream(connection, derived.sql, derived.parameters):
                values = tuple(json_value(item) for item in row)
                if statement.upsert:
                    incoming.setdefault(int(str(row[0])), []).append(values)
                    continue
                if facts.operation == "insert":
                    admit("insert")
                    shown = _shown(values, derived.defaults, position, varies)
                    position += 1
                    digest += _row_digest(None, "insert", None if varies else values)
                    if len(samples) < _MAX_SAMPLE_ROWS:
                        samples.append(
                            {
                                "action": "insert",
                                "values": _named(facts.insert_columns, shown),
                            }
                        )
                    continue
                target, after = values[:n], values[n:]
                admit(facts.operation)
                bound = None if varies else after
                digest += _row_digest(target, facts.operation, bound)
                if len(samples) < _MAX_SAMPLE_ROWS:
                    samples.append(
                        _sample(
                            facts, columns, target, after, derived, varies, shown_key
                        )
                    )
        updates: dict[int, object] = {}
        inserts: set[int] = set()
        for position, rows in sorted(incoming.items()):
            matches = {
                canonical_json(row[2 + k : 2 + k + n]): row[2 + k : 2 + k + n]
                for row in rows
                if row[1]
            }
            if len(matches) > 1:
                raise RelationalWriteError(
                    "write_preview_failed",
                    f"Row {position + 1} matches different existing rows on different "
                    "unique keys, so MySQL would update only one of them.",
                )
            first = rows[0]
            values = first[2 : 2 + k]
            after = first[2 + k + n :]
            bound = None if varies else (values, after)
            if matches:
                target = next(iter(matches.values()))
                admit("update")
                updates[position] = target
                digest += _row_digest(target, "update", bound)
                sample = _sample(
                    facts, columns, target, after, derived, varies, shown_key
                )
            else:
                admit("insert")
                inserts.add(position)
                digest += _row_digest(None, "insert", bound)
                shown = _shown(values, derived.defaults, position, varies)
                sample = {
                    "action": "insert",
                    "values": _named(facts.insert_columns, shown),
                }
            if len(samples) < _MAX_SAMPLE_ROWS:
                samples.append(sample)
        size = len(canonical_json(samples).encode("utf-8"))
        return _Scan(
            counts=counts,
            target_set_sha256=_sha256_json([counts, _sum_text(digest)]),
            samples=() if size > _MAX_SAMPLE_BYTES else tuple(samples),
            samples_omitted=size > _MAX_SAMPLE_BYTES,
            updates=updates,
            inserts=frozenset(inserts),
        )

    # --- Inspection and readiness -------------------------------------------

    async def inspect_write_table(
        self, *, agent_id: str, source_id: str, table: str
    ) -> Mapping[str, tuple[str, ...]]:
        """Read one table live for enabling writes: what can be written, by name.

        ``columns`` is every column a write could name; ``update_columns``,
        ``insert_columns`` and ``operations`` are what this account is granted.
        """

        registration = await self._registration(agent_id, source_id)
        connection = None
        finished = False
        try:
            connection = await self._open(registration, write=False)
            live = await self._live_table(connection, table, (), ())
            await connection.commit()
            finished = True
        except (asyncio.CancelledError, ImportError, RelationalWriteError):
            raise
        except MySQLSourceError:
            raise RelationalWriteError(
                "write_source_not_available",
                "MySQL could not open the selected source.",
            ) from None
        except Exception:
            raise RelationalWriteError(
                "write_inspection_failed", f"MySQL could not inspect {table}."
            ) from None
        finally:
            await self._finish(connection, finished)
        if live.facts["relation_kind"] != "r":
            raise RelationalWriteError(
                "write_relation_not_base_table",
                f"{table} is not a plain table, so it cannot be written.",
            )
        writable = tuple(
            str(column[0])
            for column in live.columns
            if "GENERATED" not in str(column[4]).upper()
        )
        updatable = tuple(
            name for name in writable if live.grants.column("UPDATE", name)
        )
        insertable = tuple(
            name for name in writable if live.grants.column("INSERT", name)
        )
        operations = (
            *(("update",) if updatable else ()),
            *(("insert",) if insertable else ()),
            *(("delete",) if live.facts["can_delete_rows"] is True else ()),
        )
        return {
            "columns": writable,
            "update_columns": updatable,
            "insert_columns": insertable,
            "operations": operations,
        }

    async def relational_write_readiness(
        self, *, agent_id: str, source_id: str, table: str
    ) -> RelationalWriteReadiness:
        """Inspect one table's stored scope without granting or mutating anything."""

        registration = await self._sources.load_source(agent_id, source_id)
        if (
            registration is None
            or registration.agent_id != agent_id
            or not registration.active
            or registration.adapter_id != MYSQL_ADAPTER_ID
        ):
            return unwritable_source_readiness(source_id, table)
        resource_id = catalog_resource_id(source_id, ResourceKind.TABLE, table)
        try:
            scope = next(
                (
                    item
                    for item in await self._sources.list_relational_write_scopes(
                        agent_id, source_id
                    )
                    if item.resource_id == resource_id
                ),
                None,
            )
        except SourcePermissionStateError:
            return _readiness(
                source_id,
                table,
                (),
                rejections=("source_permission_state_invalid",),
                remediation=("configure_source_permissions",),
            )
        if scope is None:
            return _readiness(
                source_id,
                table,
                (),
                rejections=("resource_write_not_allowed",),
                remediation=("configure_source_permissions",),
            )
        connection = None
        finished = False
        live: _LiveTable | None = None
        rejections: tuple[str, ...] = ()
        remediation: tuple[str, ...] = ()
        try:
            connection = await self._open(registration, write=False)
            live = await self._live_table(
                connection,
                table,
                scope.allowed_update_columns,
                scope.allowed_insert_columns,
            )
            rejections, remediation = _guardrail_rejections(
                live.facts, scope.allowed_operations
            )
            await connection.commit()
            finished = True
        except (asyncio.CancelledError, ImportError):
            raise
        except RelationalWriteError as error:
            rejections = (error.error_code,)
            remediation = ("select_supported_base_table",)
        except Exception:
            rejections = ("write_readiness_unavailable",)
            remediation = ("check_connection_and_credentials",)
        finally:
            await self._finish(connection, finished)
        return _readiness(
            source_id,
            table,
            scope.allowed_operations,
            scope_ready=True,
            live=live,
            rejections=rejections,
            remediation=remediation,
        )

    # --- Preview and apply ---------------------------------------------------

    async def preview(
        self, *, agent_id: str, source_id: str, facts: WriteFacts
    ) -> WritePreview:
        """Run the derived SELECT read-only: no trigger fires, no row lock is taken."""

        registration = await self._registration(agent_id, source_id)
        scope = await self._current_scope(registration, facts)
        connection = None
        finished = False
        failure: RelationalWriteError | None = None
        result: WritePreview | None = None
        try:
            connection = await self._open(registration, write=False)
            live, keys = await self._prepare(connection, facts)
            scan = await self._scan(
                connection, facts, live, keys, scope.max_rows, mode="preview"
            )
            result = _preview(agent_id, source_id, facts, scope, live, scan)
            await connection.commit()
            finished = True
        except (asyncio.CancelledError, ImportError, RelationalWriteError):
            raise
        except MySQLSourceError:
            failure = RelationalWriteError(
                "write_source_not_available",
                "MySQL could not open the selected source.",
            )
        except Exception as error:
            failure = _preview_failure(error, self._statement_timeout_seconds)
        finally:
            await self._finish(connection, finished)
        if failure is not None:
            raise failure
        assert result is not None
        return result

    async def apply(
        self,
        *,
        agent_id: str,
        source_id: str,
        execution: ToolExecution,
        facts: WriteFacts,
        preview_fingerprint: str,
        expected_affected_rows: int,
    ) -> VerifiedEffect:
        """Execute one receipt-backed write and classify commit certainty."""

        written = MySQLStatement.of(facts)
        if execution.effect_receipt_id is None:
            raise RelationalWriteError(
                "write_receipt_unavailable",
                "Runtime receipt reservation is required before native execution.",
            )
        try:
            registration = await self._registration(agent_id, source_id)
            scope = await self._current_scope(registration, facts)
        except asyncio.CancelledError as error:
            raise RelationalWriteCancelled(_not_dispatched()) from error
        except RelationalWriteError as error:
            raise RelationalWriteError(
                error.error_code, str(error), effect_observation=_not_dispatched()
            ) from None
        except Exception:
            raise RelationalWriteError(
                "write_not_dispatched",
                "Native write admission failed before write dispatch.",
                effect_observation=_not_dispatched(),
            ) from None

        connection = None
        transaction_finished = False
        commit_attempted = False
        mutation_attempted = False
        target_set_sha256: str | None = None
        affected_rows: int | None = None
        counts: Mapping[str, int] = {}
        terminal_outcome = EffectOutcome.NOT_APPLIED
        terminal_code: str | None = "write_not_committed"
        cancelled: asyncio.CancelledError | None = None
        try:
            connection = await self._open(registration, write=True)
            live, keys = await self._prepare(connection, facts)
            # A locking read sees the latest rows and holds them until commit.
            scan = await self._scan(
                connection, facts, live, keys, scope.max_rows, mode="lock"
            )
            locked = _preview(agent_id, source_id, facts, scope, live, scan)
            target_set_sha256 = locked.target_set_sha256
            counts = scan.counts
            if (
                scan.affected_rows != expected_affected_rows
                or locked.preview_fingerprint != preview_fingerprint
            ):
                raise RelationalWriteError(
                    "write_state_changed",
                    "The target rows or the table changed after approval.",
                )
            if await self._current_scope(registration, facts) != scope:
                raise RelationalWriteError(
                    "write_state_changed", "Write permission changed before mutation."
                )
            mutation_attempted = True
            reported = await self._execute(connection, written)
            changed = await self._changed_updates(connection, facts, live, keys, scan)
            expected = server_affected_rows(
                facts.operation,
                inserted=counts.get("insert", 0),
                updated=counts.get("update", 0),
                deleted=counts.get("delete", 0),
                changed=changed if changed is not None else 0,
                found_rows=True,
                upsert=written.upsert,
            )
            if changed is None or reported != expected:
                raise RelationalWriteError(
                    "write_affected_rows_mismatch",
                    "MySQL touched different rows than the approved preview, so the "
                    "write was rolled back.",
                )
            affected_rows = expected_affected_rows
            commit_attempted = True
            async with asyncio.timeout(self._statement_timeout_seconds + 1):
                await connection.commit()
            transaction_finished = True
            terminal_outcome = EffectOutcome.SUCCEEDED
            terminal_code = None
        except asyncio.CancelledError as error:
            cancelled = error
            if commit_attempted:
                terminal_outcome = EffectOutcome.UNCERTAIN
                terminal_code = "write_outcome_unknown"
            else:
                terminal_outcome = EffectOutcome.NOT_APPLIED
                terminal_code = "write_not_committed"
        except RelationalWriteError as error:
            terminal_outcome = (
                EffectOutcome.UNCERTAIN
                if commit_attempted
                else EffectOutcome.NOT_APPLIED
            )
            terminal_code = (
                "write_outcome_unknown" if commit_attempted else error.error_code
            )
        except Exception as error:
            number = errno(error)
            # The server answered the COMMIT with an error: it did not commit.
            commit_rejected = commit_attempted and number is not None and number < 2000
            terminal_outcome = (
                EffectOutcome.UNCERTAIN
                if commit_attempted and not commit_rejected
                else EffectOutcome.NOT_APPLIED
            )
            terminal_code = (
                "write_outcome_unknown"
                if terminal_outcome is EffectOutcome.UNCERTAIN
                else _normalized_write_failure(error)
            )
        finally:
            try:
                rolled_back = await self._finish(connection, transaction_finished)
            except asyncio.CancelledError as error:
                cancelled = cancelled or error
                rolled_back = False
            if not rolled_back and mutation_attempted and not transaction_finished:
                terminal_outcome, terminal_code = (
                    EffectOutcome.UNCERTAIN,
                    "write_outcome_unknown",
                )

        completed_at = self._clock()
        observation = EffectObservation(
            terminal_outcome,
            EffectEvidenceBasis.ADAPTER_VERIFIED,
            FrozenJsonObject.from_mapping(
                {
                    "source_id": source_id,
                    "resource_id": facts.resource_id,
                    "table": facts.table,
                    "operation": facts.operation,
                    "intent_sha256": _intent_sha256(facts),
                    "preview_fingerprint": preview_fingerprint,
                    "target_set_sha256": target_set_sha256,
                    "expected_affected_rows": expected_affected_rows,
                    "affected_rows": (
                        affected_rows
                        if terminal_outcome is EffectOutcome.SUCCEEDED
                        else (
                            0 if terminal_outcome is EffectOutcome.NOT_APPLIED else None
                        )
                    ),
                    "normalized_error_code": terminal_code,
                }
            ),
        )
        if cancelled is not None:
            raise RelationalWriteCancelled(observation) from cancelled
        if terminal_outcome is not EffectOutcome.SUCCEEDED:
            assert terminal_code is not None
            raise RelationalWriteError(
                terminal_code,
                (
                    "MySQL commit certainty was lost; do not retry automatically."
                    if terminal_outcome is EffectOutcome.UNCERTAIN
                    else "MySQL did not commit the approved write."
                ),
                {
                    "receipt_id": execution.effect_receipt_id,
                    "outcome": terminal_outcome.value,
                    "affected_rows": (
                        0 if terminal_outcome is EffectOutcome.NOT_APPLIED else None
                    ),
                },
                effect_observation=observation,
            )
        assert affected_rows is not None
        assert target_set_sha256 is not None
        return VerifiedEffect(
            receipt_id=execution.effect_receipt_id,
            source_id=source_id,
            table=facts.table,
            operation=facts.operation,
            canonical_sql=written.canonical_sql,
            preview_fingerprint=preview_fingerprint,
            intent_sha256=_intent_sha256(facts),
            target_set_sha256=target_set_sha256,
            affected_rows=affected_rows,
            inserted_rows=counts.get("insert", 0),
            updated_rows=counts.get("update", 0),
            deleted_rows=counts.get("delete", 0),
            skipped_rows=counts.get("skip", 0),
            committed_at=completed_at.isoformat(),
            effect_observation=observation,
        )

    async def _execute(self, connection: Any, statement: MySQLStatement) -> int:
        """Run the exact statement; MySQL's affected-row count (ROW_COUNT())."""

        from ...dialects.mysql import driver_sql

        cursor = await connection.cursor()
        try:
            async with asyncio.timeout(self._statement_timeout_seconds + 1):
                if statement.parameters:
                    await cursor.execute(
                        driver_sql(statement.canonical_sql), statement.parameters
                    )
                else:
                    await cursor.execute(statement.canonical_sql)
            return int(cursor.rowcount)
        finally:
            await cursor.close()

    async def _changed_updates(
        self,
        connection: Any,
        facts: WriteFacts,
        live: _LiveTable,
        keys: tuple[tuple[str, ...], ...],
        scan: _Scan,
    ) -> int | None:
        """How many upserted rows MySQL changed, or None if the rows are not as
        predicted: each incoming row must now match exactly one row of its own."""

        statement = MySQLStatement.of(facts)
        if not statement.upsert:
            return 0
        derived = derived_scan(statement, live.column_names, keys, mode="after")
        found: dict[int, list[tuple[object, ...]]] = {}
        async with asyncio.timeout(self._statement_timeout_seconds + 1):
            async for row in _stream(connection, derived.sql, derived.parameters):
                values = tuple(json_value(item) for item in row)
                found.setdefault(int(str(row[0])), []).append(values[1:])
        expected = set(scan.updates) | scan.inserts
        if set(found) != expected or any(len(rows) != 1 for rows in found.values()):
            return None
        if len({canonical_json(rows[0]) for rows in found.values()}) != len(found):
            return None
        return sum(found[position][0] != row for position, row in scan.updates.items())


async def _stream(
    connection: Any, sql: str, parameters: tuple[object, ...]
) -> AsyncIterator[tuple[object, ...]]:
    """Rows as they arrive; leaving early is fine, as the connection then closes."""

    import aiomysql  # type: ignore[import-untyped]

    cursor = await connection.cursor(aiomysql.SSCursor)
    await cursor.execute(sql, parameters or None)
    while batch := await cursor.fetchmany(256):
        for row in batch:
            yield tuple(row)


def _conflict_keys(live: _LiveTable, facts: WriteFacts) -> tuple[tuple[str, ...], ...]:
    """The unique keys an upsert's incoming rows can collide on.

    A key the INSERT does not list collides only through generated or default
    values, so it is refused unless an unlisted column can never collide: one
    filled by AUTO_INCREMENT, or a nullable one that defaults to NULL.
    """

    if not MySQLStatement.of(facts).upsert:
        return ()
    listed = {column.lower() for column in facts.insert_columns}
    keys: list[tuple[str, ...]] = []
    # An update may assign key columns: the locked reread after the statement
    # finds each row by the incoming keys, so a key moved elsewhere rolls back.
    for key in live.unique_keys:
        lowered = {column.lower() for column in key}
        if lowered <= listed:
            keys.append(key)
            continue
        never = all(
            column.lower() in listed or _never_collides(live.column(column))
            for column in key
        )
        if not never:
            raise RelationalWriteError(
                "write_preview_failed",
                "This write cannot be previewed. List every column of the unique key "
                f"({', '.join(key)}) so the preview can tell inserts from updates.",
            )
    if not keys:
        raise RelationalWriteError(
            "write_preview_failed",
            "This write cannot be previewed. ON DUPLICATE KEY UPDATE needs the INSERT "
            "to list every column of a unique key.",
        )
    return tuple(keys)


def _never_collides(column: tuple[object, ...] | None) -> bool:
    """AUTO_INCREMENT makes a new value; a nullable column defaulting to NULL
    never equals anything."""

    if column is None:
        return False
    _name, _type, nullable, default, extra = column
    return "auto_increment" in str(extra).lower() or (
        nullable is True and default is None
    )


def _shown(
    values: tuple[object, ...],
    defaults: tuple[tuple[bool, ...], ...],
    position: int,
    varies: bool,
) -> tuple[object, ...]:
    row_defaults = defaults[position] if position < len(defaults) else ()
    return tuple(
        (
            COLUMN_DEFAULT
            if index < len(row_defaults) and row_defaults[index]
            else (COMPUTED_AT_WRITE if varies else _cell(value))
        )
        for index, value in enumerate(values)
    )


def _named(columns: Sequence[str], values: Sequence[object]) -> dict[str, object]:
    return dict(zip(columns, values, strict=True))


def _shown_key(live: _LiveTable, facts: WriteFacts) -> tuple[str, ...]:
    # A nullable unique key can hold NULL for several rows, so it names none.
    required = {str(column[0]) for column in live.columns if not column[2]}
    return shown_row_key([k for k in live.unique_keys if required.issuperset(k)], facts)


def _sample(
    facts: WriteFacts,
    columns: tuple[str, ...],
    target: tuple[object, ...],
    after: tuple[object, ...],
    derived: Any,
    varies: bool,
    shown_key: tuple[str, ...],
) -> Mapping[str, object]:
    """One row for the card, which must read the same when rechecked after approval."""

    row = {name: _cell(value) for name, value in zip(columns, target, strict=True)}
    if facts.operation == "delete":
        return {"action": "delete", "row": row}
    lowered = {name.lower(): name for name in columns}
    return {
        "action": "update",
        **({"key": {name: row[name] for name in shown_key}} if shown_key else {}),
        "before": {
            column: row.get(lowered.get(column.lower(), column))
            for column in facts.update_columns
        },
        "after": {
            column: (
                COLUMN_DEFAULT
                if default
                else COMPUTED_AT_WRITE if varies else _cell(value)
            )
            for column, value, default in zip(
                facts.update_columns, after, derived.default_assignments, strict=True
            )
        },
    }


def _cell(value: object) -> object:
    if isinstance(value, str) and len(value) > _SAMPLE_CELL_CHARACTERS:
        return value[:_SAMPLE_CELL_CHARACTERS]
    return value


def _row_digest(*parts: object) -> int:
    return int(sha256(canonical_json(parts).encode("utf-8")).hexdigest(), 16)


def _sum_text(total: int) -> str:
    # A sum, so the digest does not depend on the order rows arrive in.
    return f"{total % 2**256:064x}"


def _intent_sha256(facts: WriteFacts) -> str:
    statement = MySQLStatement.of(facts)
    return _sha256_json(
        {"sql": statement.canonical_sql, "parameters": statement.parameters}
    )


def _preview(
    agent_id: str,
    source_id: str,
    facts: WriteFacts,
    scope: RelationalWriteScope,
    live: _LiveTable,
    scan: _Scan,
) -> WritePreview:
    statement = MySQLStatement.of(facts)
    # A foreign key must reference indexed columns, so only a DELETE or a change
    # to an indexed column can cascade, from tables this account may not see.
    may_cascade = facts.operation == "delete" or bool(
        {column.lower() for column in facts.update_columns} & live.indexed
    )
    warnings: list[str] = []
    if scan.affected_rows == 0:
        warnings.append("target_not_found")
    if statement.matches_all:
        warnings.append("where_matches_every_row")
    if live.triggers or not live.triggers_visible:
        warnings.append("triggers_not_previewed")
    if may_cascade:
        warnings.append("cascades_not_previewed")
    if scan.samples_omitted:
        warnings.append("oversized_samples_omitted")
    if scan.counts.get("update") and not _shown_key(live, facts):
        warnings.append("updated_rows_not_identified")
    if statement.varies:
        warnings.append("values_can_change")
    intent = _intent_sha256(facts)
    return WritePreview(
        source_id=source_id,
        table=facts.table,
        operation=facts.operation,
        sql=statement.canonical_sql,
        columns_changed=facts.columns,
        affected_rows=scan.affected_rows,
        inserted_rows=scan.counts.get("insert", 0),
        updated_rows=scan.counts.get("update", 0),
        deleted_rows=scan.counts.get("delete", 0),
        skipped_rows=scan.counts.get("skip", 0),
        samples=scan.samples,
        triggers=live.triggers[:_MAX_LISTED_NAMES],
        cascades=live.cascades[:_MAX_LISTED_NAMES] if may_cascade else (),
        warnings=tuple(warnings),
        # MySQL returns no rows from a write, so only its count is compared.
        verification="count",
        intent_sha256=intent,
        target_set_sha256=scan.target_set_sha256,
        structure_sha256=live.structure_sha256,
        preview_fingerprint=_sha256_json(
            {
                "agent_id": agent_id,
                "source_id": source_id,
                "resource_id": facts.resource_id,
                "intent_sha256": intent,
                "structure_sha256": live.structure_sha256,
                "target_set_sha256": scan.target_set_sha256,
                "affected_rows": scan.affected_rows,
                "permission_fingerprint": scope.authorization_fingerprint,
            }
        ),
    )


def _not_dispatched() -> EffectObservation:
    return EffectObservation(
        EffectOutcome.NOT_APPLIED, EffectEvidenceBasis.LOCAL_NOT_DISPATCHED
    )


def _admit_guardrails(live: _LiveTable, facts: WriteFacts) -> None:
    operations = {facts.operation, *(("update",) if facts.update_columns else ())}
    rejections, _remediation = _guardrail_rejections(live.facts, tuple(operations))
    if rejections:
        raise RelationalWriteError(
            "write_guardrail_rejected",
            f"{facts.table} or the source's account cannot take this write: "
            f"{', '.join(rejections)}.",
            {"rejection_codes": rejections},
        )


def _guardrail_rejections(
    facts: Mapping[str, object], operations: tuple[str, ...]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    checks = (
        (
            facts["relation_kind"] != "r",
            "write_relation_not_base_table",
            "select_supported_base_table",
        ),
        (
            facts["transactional"] is not True,
            "write_relation_not_transactional",
            "select_supported_base_table",
        ),
        (
            facts["role_superuser"] is True,
            "write_role_superuser",
            "use_least_privileged_role",
        ),
        (
            facts["role_create_database"] is True,
            "write_role_create_database",
            "use_least_privileged_role",
        ),
        (
            facts["role_create_role"] is True,
            "write_role_create_role",
            "use_least_privileged_role",
        ),
        (
            facts["role_replication"] is True,
            "write_role_replication",
            "use_least_privileged_role",
        ),
        (
            facts["can_select_table"] is not True,
            "write_privilege_table_select_missing",
            "grant_table_select_externally",
        ),
        (
            "update" in operations and facts["can_update_columns"] is not True,
            "write_privilege_column_update_missing",
            "grant_column_update_externally",
        ),
        (
            "insert" in operations and facts["can_insert_columns"] is not True,
            "write_privilege_column_insert_missing",
            "grant_column_insert_externally",
        ),
        (
            "delete" in operations and facts["can_delete_rows"] is not True,
            "write_privilege_table_delete_missing",
            "grant_table_delete_externally",
        ),
    )
    return (
        tuple(code for rejected, code, _category in checks if rejected),
        tuple(
            dict.fromkeys(category for rejected, _code, category in checks if rejected)
        ),
    )


def _readiness(
    source_id: str,
    table: str,
    operations: tuple[str, ...],
    *,
    scope_ready: bool = False,
    live: _LiveTable | None = None,
    rejections: tuple[str, ...],
    remediation: tuple[str, ...],
) -> RelationalWriteReadiness:
    if live is None:
        return write_readiness(
            source_id,
            table,
            operations,
            scope_ready=scope_ready,
            rejections=rejections,
            remediation=remediation,
        )
    facts = live.facts
    return write_readiness(
        source_id,
        table,
        operations,
        scope_ready=scope_ready,
        role={
            "superuser": facts["role_superuser"],
            "bypass_rls": False,
            "create_database": facts["role_create_database"],
            "create_role": facts["role_create_role"],
            "replication": facts["role_replication"],
        },
        privileges={
            # Connected, and MySQL has no separate schema usage privilege.
            "database_connect": True,
            "schema_usage": True,
            "table_select": facts["can_select_table"],
            "requested_columns_insert": facts["can_insert_columns"],
            "requested_columns_update": facts["can_update_columns"],
            "table_delete": facts["can_delete_rows"],
        },
        relation={
            "base_table": facts["relation_kind"] == "r",
            "partition": False,
            "inheritance": False,
            "row_level_security": False,
            "force_row_level_security": False,
            # Unknown when this account cannot see the table's triggers.
            "user_triggers": bool(live.triggers) if live.triggers_visible else None,
            "rewrite_rules": False,
        },
        rejections=rejections,
        remediation=remediation,
    )


def _normalized_write_failure(error: BaseException) -> str:
    if isinstance(error, TimeoutError):
        return "write_statement_timeout"
    number = errno(error)
    if number in _CONSTRAINTS or number in _DATA_ERRORS:
        return "write_constraint_violation"
    if number in _DENIED:
        return "write_permission_denied"
    if number == 1205:
        return "write_lock_timeout"
    if number in _TIME_LIMITS:
        return "write_statement_timeout"
    # A deadlock rolls the transaction back; a missing object means it changed.
    if number == 1213 or number in _UNDEFINED:
        return "write_state_changed"
    return "write_not_committed"


def _preview_failure(error: Exception, timeout_seconds: float) -> RelationalWriteError:
    from .mysql_query import MySQLEngine

    if errno(error) == 1205:
        return RelationalWriteError(
            "write_lock_timeout", "MySQL preview exceeded its lock timeout."
        )
    failure = MySQLEngine().classify(error, None, timeout_seconds)
    return RelationalWriteError(
        (
            failure.code
            if failure.code in {"mysql_query_timeout", "mysql_connection_failed"}
            else "write_preview_failed"
        ),
        f"MySQL could not preview this write: {failure}",
        dict(failure.details),
    )


def _sha256_json(value: object) -> str:
    return "sha256:" + sha256(canonical_json(value).encode("utf-8")).hexdigest()


__all__ = ["MySQLWriteBackend"]
