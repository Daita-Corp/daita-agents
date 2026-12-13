"""The MySQL type against MySQL 8.4 and MariaDB 11 stand-ins.

Start ``tests/fixtures/mysql/compose.yaml`` and set ``DAITA_RUN_MYSQL_FIXTURE=1``.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from daita.security import EnvironmentSecretProvider, SecretReference
from daita.sources.registry import SourceTypeRegistry
from daita.sources.testing import (
    ProbeMutation,
    SourceFixture,
    assert_source_type,
    standard_sql,
)
from daita.sources.types.mysql.mysql import MySQLSource
from daita.sources.types.mysql.mysql_query import MySQLEngine

pytestmark = [
    pytest.mark.contract,
    pytest.mark.requires_db,
    pytest.mark.skipif(
        os.environ.get("DAITA_RUN_MYSQL_FIXTURE") != "1",
        reason="set DAITA_RUN_MYSQL_FIXTURE=1 after starting "
        "tests/fixtures/mysql/compose.yaml",
    ),
]

SERVERS = {
    "mysql": ("DAITA_MYSQL_PORT", "53306"),
    "mariadb": ("DAITA_MARIADB_PORT", "53307"),
}
ADMIN_PASSWORD = "fixture_admin_password"
_KIT = "daita_kit"
_READER = "daita_kit_reader"
_READER_PASSWORD = "kit_reader_password"


def server_port(server: str) -> int:
    variable, default = SERVERS[server]
    return int(os.environ.get(variable, default))


async def admin_connection(port: int) -> Any:
    import aiomysql  # type: ignore[import-untyped]

    return await aiomysql.connect(
        host="127.0.0.1",
        port=port,
        user="root",
        password=ADMIN_PASSWORD,
        autocommit=True,
    )


async def admin_run(connection: Any, *statements: str) -> None:
    async with connection.cursor() as cursor:
        for statement in statements:
            await cursor.execute(statement)


@pytest.fixture(params=sorted(SERVERS))
async def kit_server(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[tuple[int, Any]]:
    port = server_port(request.param)
    monkeypatch.setenv("DAITA_KIT_MYSQL_PASSWORD", _READER_PASSWORD)
    admin = await admin_connection(port)
    try:
        yield port, admin
    finally:
        await admin_run(
            admin,
            f"DROP DATABASE IF EXISTS {_KIT}",
            f"DROP USER IF EXISTS '{_READER}'@'%'",
        )
        admin.close()


async def test_mysql_passes_the_source_kit(kit_server: tuple[int, Any]) -> None:
    port, admin = kit_server

    def change(*statements: str) -> Callable[[], Awaitable[None]]:
        async def apply() -> None:
            await admin_run(admin, *statements)

        return apply

    async def factory(directory: Path) -> SourceFixture:
        del directory
        await admin_run(
            admin,
            f"DROP DATABASE IF EXISTS {_KIT}",
            f"DROP USER IF EXISTS '{_READER}'@'%'",
            f"CREATE DATABASE {_KIT}",
            f"USE {_KIT}",
            *standard_sql(),
            # MySQL ignores a REFERENCES written on the column itself.
            "ALTER TABLE orders ADD CONSTRAINT orders_customer "
            "FOREIGN KEY (customer_id) REFERENCES customers (id)",
            f"CREATE USER '{_READER}'@'%' IDENTIFIED BY '{_READER_PASSWORD}'",
            f"GRANT SELECT ON {_KIT}.* TO '{_READER}'@'%'",
        )
        secrets = EnvironmentSecretProvider()
        return SourceFixture(
            MySQLSource(
                host="127.0.0.1",
                port=port,
                database=_KIT,
                username=_READER,
                credential=SecretReference.environment("DAITA_KIT_MYSQL_PASSWORD"),
                ssl_mode="require",
                name="Kit MySQL",
                secret_provider=secrets,
            ),
            secrets,
            {"customers": f"{_KIT}.customers", "orders": f"{_KIT}.orders"},
            mutations=(
                ProbeMutation(
                    "rows written",
                    change(f"INSERT INTO {_KIT}.orders VALUES (9, 1, 1.0)"),
                ),
                ProbeMutation(
                    "table added",
                    change(f"CREATE TABLE {_KIT}.extra (x int)"),
                    frozenset({_KIT}),
                ),
                ProbeMutation(
                    "column added",
                    change(f"ALTER TABLE {_KIT}.customers ADD COLUMN note text"),
                    frozenset({_KIT}),
                ),
            ),
            probe_scope=lambda entry: entry.resource.native_identity.partition(".")[0],
        )

    await assert_source_type(SourceTypeRegistry().require("mysql"), factory)


@pytest.fixture(params=sorted(SERVERS))
def write_fixture_port(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> int:
    monkeypatch.setenv("DAITA_FIXTURE_MYSQL_READER", "reader_password")
    monkeypatch.setenv("DAITA_FIXTURE_MYSQL_WRITER", "writer_password")
    return server_port(request.param)


async def _registration(port: int, account: str) -> Any:
    """The write fixture's database, opened as a stored source of ``account``."""

    source = MySQLSource(
        host="127.0.0.1",
        port=port,
        database="write_acceptance",
        username=f"daita_{account}",
        credential=SecretReference.environment(
            f"DAITA_FIXTURE_MYSQL_{account.upper()}"
        ),
        secret_provider=EnvironmentSecretProvider(),
    )
    adapter = await source.open(
        agent_id="agent-live", attached_at=datetime.now(UTC), clock=_now
    )
    await adapter.close()
    return adapter.registration


def _now() -> datetime:
    return datetime.now(UTC)


async def _failure(registration: Any, sql: str, timeout: float = 1.0) -> str:
    engine = MySQLEngine()
    try:
        async with engine.session(
            registration, EnvironmentSecretProvider(), timeout
        ) as session:
            _, rows = await session.read(sql, ())
            async for _ in rows:
                pass
    except Exception as error:
        return engine.classify(error, None, timeout).code
    return ""


async def test_the_server_stops_a_read_past_its_time_limit(
    write_fixture_port: int,
) -> None:
    heavy = (
        "SELECT COUNT(*) FROM information_schema.COLUMNS AS a, "
        "information_schema.COLUMNS AS b, information_schema.COLUMNS AS c"
    )
    registration = await _registration(write_fixture_port, "reader")
    assert await _failure(registration, heavy) == "mysql_query_timeout"


async def test_a_read_transaction_refuses_a_write_on_the_server(
    write_fixture_port: int,
) -> None:
    # The dialect refuses this before any I/O; an account that may write still
    # cannot through a read.
    registration = await _registration(write_fixture_port, "writer")
    code = await _failure(registration, "UPDATE write_acceptance.cells SET v = v")
    assert code == "read_only_violation"
