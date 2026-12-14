"""MySQL 8.4 and MariaDB 11 stand-ins from ``tests/fixtures/mysql/compose.yaml``.

The admin connection answers like an asyncpg connection (``execute``, ``fetch``,
``fetchrow``, ``fetchval``, ``transaction``), so a harness written against
PostgreSQL drives either server. Importing this module performs no I/O.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any

import pytest

from daita.security import SecretReference
from tests.support.postgresql_write_release import DriverProbe

SERVERS = {
    "mysql": ("DAITA_MYSQL_PORT", "53306"),
    "mariadb": ("DAITA_MARIADB_PORT", "53307"),
}
ADMIN_PASSWORD = "fixture_admin_password"
ENABLED_VARIABLE = "DAITA_RUN_MYSQL_FIXTURE"
_DOLLAR = re.compile(r"'(?:[^'\\]|\\.|'')*'|\$\d+")


def enabled() -> bool:
    return os.environ.get(ENABLED_VARIABLE) == "1"


def server_port(server: str) -> int:
    variable, default = SERVERS[server]
    return int(os.environ.get(variable, default))


def question_marks(sql: str, parameters: Sequence[object]) -> tuple[str, list[object]]:
    """PostgreSQL ``$n`` text as MySQL ``?`` text, values in occurrence order.

    Quoted strings are left alone, so a literal ``'$1'`` stays a literal.
    """

    values: list[object] = []

    def swap(match: re.Match[str]) -> str:
        token = match.group(0)
        if token.startswith("'"):
            return token
        values.append(parameters[int(token[1:]) - 1])
        return "?"

    text = _DOLLAR.sub(swap, sql)
    return text, values if values or not parameters else list(parameters)


class Row(tuple[object, ...]):
    """A row that is a tuple of values and a mapping by column name."""

    _names: tuple[str, ...]

    def __new__(cls, names: Sequence[str], values: Sequence[object]) -> Row:
        row = super().__new__(cls, values)
        row._names = tuple(names)
        return row

    def keys(self) -> tuple[str, ...]:
        return self._names

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            return tuple.__getitem__(self, self._names.index(key))
        return tuple.__getitem__(self, key)


class _Transaction:
    def __init__(self, admin: MySQLAdmin) -> None:
        self._admin = admin

    async def start(self) -> None:
        await self._admin.execute("START TRANSACTION")
        self._admin.in_transaction = True

    async def commit(self) -> None:
        await self._admin.connection.commit()
        self._admin.in_transaction = False

    async def rollback(self) -> None:
        await self._admin.connection.rollback()
        self._admin.in_transaction = False

    async def __aenter__(self) -> _Transaction:
        await self.start()
        return self

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        await (self.rollback() if kind is not None else self.commit())


class MySQLAdmin:
    """The fixture administrator's connection, autocommitting between calls."""

    def __init__(self, connection: Any) -> None:
        self.connection = connection
        self.in_transaction = False

    async def fetch(self, sql: str, *parameters: object) -> list[Row]:
        text, values = question_marks(sql, parameters)
        if values:
            text = text.replace("%", "%%").replace("?", "%s")
        async with self.connection.cursor() as cursor:
            await cursor.execute(text, tuple(values) or None)
            if not cursor.description:
                return []
            names = [str(item[0]) for item in cursor.description]
            return [Row(names, row) for row in await cursor.fetchall()]

    async def execute(self, sql: str, *parameters: object) -> None:
        await self.fetch(sql, *parameters)

    async def fetchrow(self, sql: str, *parameters: object) -> Row | None:
        rows = await self.fetch(sql, *parameters)
        return rows[0] if rows else None

    async def fetchval(self, sql: str, *parameters: object) -> object:
        row = await self.fetchrow(sql, *parameters)
        return None if row is None else row[0]

    def transaction(self) -> _Transaction:
        return _Transaction(self)

    def is_in_transaction(self) -> bool:
        return self.in_transaction

    async def close(self) -> None:
        self.connection.close()


async def admin_connection(server: str, database: str | None = None) -> MySQLAdmin:
    import aiomysql  # type: ignore[import-untyped]

    # No configurable host: this harness must never target a customer database.
    connection = await aiomysql.connect(
        host="127.0.0.1",
        port=server_port(server),
        user="root",
        password=os.environ.get("DAITA_MYSQL_ADMIN_PASSWORD", ADMIN_PASSWORD),
        db=database,
        autocommit=True,
        charset="utf8mb4",
    )
    return MySQLAdmin(connection)


# --- The release harness on MySQL and MariaDB -------------------------------

_TABLE = "write_acceptance.companies"
_WRITER = "'daita_writer'@'%'"
_CREDENTIAL = SecretReference.keychain("fixture:mysql:write-release")


class WriterSecrets:
    async def resolve(self, reference: SecretReference) -> str:
        assert reference == _CREDENTIAL
        return os.environ.get("DAITA_MYSQL_WRITER_PASSWORD", "writer_password")


class MySQLServer:
    """What the release harness asks of a MySQL or MariaDB stand-in."""

    role = _WRITER
    # ON DUPLICATE KEY UPDATE matches any unique key, so a repeated key updates
    # the batch's own new row: the reread differs from the preview and Daita rolls
    # back. A key taken during approval changes the previewed rows: refused
    # before dispatch, with no receipt (an empty code).
    batch_outcomes: Mapping[str, tuple[str, int]] = {
        "within_batch": ("write_affected_rows_mismatch", 1),
        "after_preview": ("", 0),
        "duplicate_key": ("", 1),
    }

    def __init__(self, engine: str) -> None:
        self.engine = engine

    async def reset(self, admin: MySQLAdmin) -> None:
        if await admin.fetchval(
            "SELECT COUNT(*) FROM information_schema.COLUMNS "
            "WHERE TABLE_SCHEMA = 'write_acceptance' AND TABLE_NAME = 'companies' "
            "AND COLUMN_NAME = 'release_drift'"
        ):
            await admin.execute(f"ALTER TABLE {_TABLE} DROP COLUMN release_drift")
        await admin.execute(f"GRANT SELECT, UPDATE ON {_TABLE} TO {_WRITER}")
        await admin.execute(
            f"GRANT INSERT (domain, name, evidence_url, notes) ON {_TABLE} TO {_WRITER}"
        )
        await admin.execute(f"TRUNCATE TABLE {_TABLE}")
        await admin.execute("TRUNCATE TABLE write_acceptance.cells")

    def upsert(
        self,
        source_id: str,
        table: str,
        columns: list[str],
        key: str,
        rows: list[dict[str, object]],
    ) -> dict[str, object]:
        """One INSERT ... VALUES ... ON DUPLICATE KEY UPDATE with bound values."""

        values = ", ".join(
            "(" + ", ".join("?" for _ in columns) + ")" for _ in range(len(rows))
        )
        updates = ", ".join(
            f"{column} = VALUES({column})" for column in columns if column != key
        )
        return {
            "source_id": source_id,
            "sql": (
                f"INSERT INTO {table} ({', '.join(columns)}) VALUES {values} "
                f"ON DUPLICATE KEY UPDATE {updates}"
            ),
            "parameters": [item.get(column) for item in rows for column in columns],
        }

    def update(self, source_id: str) -> dict[str, object]:
        return {
            "source_id": source_id,
            "sql": f"UPDATE {_TABLE} SET name = ? WHERE id = ?",
            "parameters": ["Updated", 1],
        }

    def insert_identity(self, source_id: str) -> dict[str, object]:
        return {
            "source_id": source_id,
            "sql": f"INSERT INTO {_TABLE} (id, domain) VALUES (?, ?)",
            "parameters": [42, "new.test"],
        }

    async def role_is_restricted(self, admin: MySQLAdmin) -> bool:
        held = {
            str(row[0])
            for row in await admin.fetch(
                "SELECT PRIVILEGE_TYPE FROM information_schema.USER_PRIVILEGES "
                "WHERE GRANTEE = $1 UNION ALL SELECT PRIVILEGE_TYPE "
                "FROM information_schema.SCHEMA_PRIVILEGES WHERE GRANTEE = $1 "
                "UNION ALL SELECT PRIVILEGE_TYPE FROM information_schema.TABLE_PRIVILEGES "
                "WHERE GRANTEE = $1 AND TABLE_NAME = 'companies'",
                _WRITER,
            )
        }
        return not held & {
            "DELETE",
            "DROP",
            "TRIGGER",
            "REFERENCES",
            "CREATE",
            "ALTER",
            "SUPER",
            "CREATE USER",
        }

    async def identity_advanced(self, admin: MySQLAdmin) -> bool:
        # AUTO_INCREMENT values are intentionally not a rollback guarantee.
        with contextlib.suppress(Exception):
            # MySQL caches table statistics; MariaDB reads them live.
            await admin.execute("SET SESSION information_schema_stats_expiry = 0")
        value = await admin.fetchval(
            "SELECT AUTO_INCREMENT FROM information_schema.TABLES "
            "WHERE TABLE_SCHEMA = 'write_acceptance' AND TABLE_NAME = 'companies'"
        )
        return int(str(value)) >= 2

    async def lock_waiting(self, admin: MySQLAdmin, probe: DriverProbe) -> bool:
        """Whether the write has reached its locking scan.

        INNODB_TRX refreshes only after 0.1 s unread, so polling it misses waits.
        The scan reads the latest committed rows whether it waits on the held row
        or starts just after it commits, so reaching it is enough for the test.
        """

        if probe.write_pid is None:
            return False
        return bool(
            await admin.fetchval(
                "SELECT COUNT(*) FROM information_schema.PROCESSLIST "
                "WHERE ID = $1 AND INFO LIKE '%daita:mysql.write_scan%'",
                probe.write_pid,
            )
        )

    @contextlib.asynccontextmanager
    async def table_lock(self, admin: MySQLAdmin) -> AsyncIterator[None]:
        """Block every read of the table: a preview then waits and gives up."""

        holder = await admin_connection(self.engine, "write_acceptance")
        try:
            await holder.execute(f"LOCK TABLES {_TABLE} WRITE")
            try:
                yield
            finally:
                await holder.execute("UNLOCK TABLES")
        finally:
            await holder.close()

    async def version(self, admin: MySQLAdmin) -> object:
        return await admin.fetchval("SELECT VERSION()")


class MySQLDriverProbe(DriverProbe):
    """Observe real aiomysql writes; inject one explicitly selected failure."""

    def wrap(self, connection: Any) -> Any:
        probed = _ProbedConnection(connection, self)
        self.connections.append(probed)
        return probed


class _ProbedConnection:
    def __init__(self, connection: Any, probe: DriverProbe) -> None:
        self.connection = connection
        self.probe = probe
        self.writing = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self.connection, name)

    def is_closed(self) -> bool:
        # asyncpg's name, which the harnesses ask every probed connection.
        return bool(self.connection.closed)

    async def cursor(self, *args: Any) -> Any:
        return _ProbedCursor(await self.connection.cursor(*args), self)

    async def after_mutation(self) -> None:
        self.probe.mutations += 1
        if self.probe.mode == "pause_after_mutation" and self.probe.mutations == 1:
            self.probe.worker = asyncio.current_task()
            self.probe.reached.set()
            await self.probe.release.wait()

    async def commit(self) -> None:
        # A read-only transaction commits nothing a fault can target.
        if not self.writing:
            await self.connection.commit()
            return
        self.probe.commit_attempts += 1
        if self.probe.mode == "disconnect_before_commit":
            self.connection.close()
            raise ConnectionError("test-only disconnect before COMMIT dispatch")
        await self.connection.commit()
        self.probe.server_commits += 1
        if self.probe.mode == "disconnect_after_commit":
            self.connection.close()
            raise ConnectionError("test-only loss of a real COMMIT confirmation")
        if self.probe.mode == "pause_after_commit":
            self.probe.worker = asyncio.current_task()
            self.probe.reached.set()
            await self.probe.release.wait()


class _ProbedCursor:
    def __init__(self, cursor: Any, connection: _ProbedConnection) -> None:
        self.cursor = cursor
        self.connection = connection
        self.mutated = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self.cursor, name)

    async def execute(self, sql: str, args: Any = None) -> Any:
        result = await self.cursor.execute(sql, args)
        if sql == "START TRANSACTION READ WRITE":
            self.connection.writing = True
            self.connection.probe.write_pid = self.connection.server_thread_id[0]
        if sql.startswith(("INSERT ", "UPDATE ", "DELETE ")):
            self.mutated = True
            await self.connection.after_mutation()
        return result

    @property
    def rowcount(self) -> int:
        if self.mutated and self.connection.probe.mode == "wrong_update_count":
            return 0
        return int(self.cursor.rowcount)


@contextlib.asynccontextmanager
async def release_database(
    engine: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Any]:
    """The release harness on one stand-in, its column-scoped writer attached."""

    from daita import Agent, ApprovalDecision, ApprovalRequest
    from daita.sources.types.mysql import mysql_write as native
    from daita.sources.types.mysql.mysql import MySQLSource
    from tests.support.postgresql_live import Fixture
    from tests.support.postgresql_write_release import WriteModel
    from tests.support.workspace import workspace_for

    admin = await admin_connection(engine, "write_acceptance")
    server = MySQLServer(engine)
    probe = MySQLDriverProbe()
    secrets = WriterSecrets()
    locked = False
    fixture: Fixture | None = None
    agent = None
    try:
        assert await admin.fetchval("SELECT ready FROM fixture_status") == 1
        locked = await admin.fetchval("SELECT GET_LOCK('daita-write-release', 0)") == 1
        assert locked, "Another write-release suite owns this fixture; run serially."
        await server.reset(admin)
        model = WriteModel()

        async def approve(request: ApprovalRequest) -> ApprovalDecision:
            assert fixture is not None
            return await fixture.approve(request)

        agent = await Agent.create(
            "mysql-write-release",
            root=tmp_path,
            model=model,
            model_profile=model.model_profile,
            secret_provider=secrets,
            workspace=workspace_for(tmp_path),
            approval_handler=approve,
        )
        source = await agent.attach(
            MySQLSource(
                host="127.0.0.1",
                port=server_port(engine),
                database="write_acceptance",
                username="daita_writer",
                credential=_CREDENTIAL,
                ssl_mode="disable",
                secret_provider=secrets,
            )
        )
        inspection = await agent.inspect_source_permissions(source.id)
        resources = {
            item.display_name: item.resource_id for item in inspection.resources
        }
        assert {_TABLE, "write_acceptance.cells"} <= set(resources)
        connect = native.connect

        async def observed_connect(*args: Any, **kwargs: Any) -> Any:
            return probe.wrap(await connect(*args, **kwargs))

        monkeypatch.setattr(native, "connect", observed_connect)
        fixture = Fixture(
            agent,
            model,
            admin,
            probe,
            source.id,
            resources[_TABLE],
            resources["write_acceptance.cells"],
            tmp_path,
            [],
            server=server,
            secrets=secrets,
            name="mysql-write-release",
        )
        await fixture.permissions()
        yield fixture
    finally:
        try:
            if fixture is not None:
                await fixture.agent.close()
            elif agent is not None:
                await agent.close()
        finally:
            # Verify cleanup instead of hiding leaked transaction connections.
            leaked = [item for item in probe.connections if not item.closed]
            for item in leaked:
                item.close()
            try:
                if locked:
                    await server.reset(admin)
                    await admin.execute("SELECT RELEASE_LOCK('daita-write-release')")
            finally:
                await admin.close()
            assert not leaked, "native write left a MySQL connection open"


@contextlib.asynccontextmanager
async def server_database(
    engine: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Any]:
    """The write harness on ``postgresql`` (postgres-large) or a MySQL stand-in."""

    from tests.support.postgresql_live import postgresql_database

    if engine == "postgresql":
        async with postgresql_database(tmp_path, monkeypatch) as fixture:
            yield fixture
        return
    if not enabled():
        pytest.skip("set DAITA_RUN_MYSQL_FIXTURE=1 with the MySQL stand-ins")
    async with release_database(engine, tmp_path, monkeypatch) as fixture:
        yield fixture


__all__ = [
    "server_database",
    "MySQLDriverProbe",
    "MySQLServer",
    "release_database",
    "ADMIN_PASSWORD",
    "SERVERS",
    "MySQLAdmin",
    "Row",
    "admin_connection",
    "enabled",
    "question_marks",
    "server_port",
]
