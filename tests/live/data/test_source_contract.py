from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

from daita import PostgreSQLSource
from daita.security import EnvironmentSecretProvider, SecretReference
from daita.sources.registry import SourceTypeRegistry
from daita.sources.testing import (
    ProbeMutation,
    SourceFixture,
    assert_source_type,
    standard_sql,
)
from tests.support.source_contract import (
    assert_source_type_contract,
)

pytestmark = [
    pytest.mark.contract,
    pytest.mark.requires_db,
    pytest.mark.skipif(
        os.environ.get("DAITA_RUN_POSTGRES_FIXTURE") != "1",
        reason=(
            "set DAITA_RUN_POSTGRES_FIXTURE=1 after starting "
            "tests/fixtures/postgresql/compose.yaml"
        ),
    ),
]


def _fixture_source(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[PostgreSQLSource, EnvironmentSecretProvider]:
    monkeypatch.setenv(
        "DAITA_FIXTURE_POSTGRES_PASSWORD",
        os.environ.get("DAITA_FIXTURE_POSTGRES_PASSWORD", "daita_fixture_password"),
    )
    secrets = EnvironmentSecretProvider()
    source = PostgreSQLSource(
        host="127.0.0.1",
        port=int(os.environ.get("DAITA_FIXTURE_POSTGRES_PORT", "55432")),
        database="daita_fixture",
        username="daita_reader",
        credential=SecretReference.environment("DAITA_FIXTURE_POSTGRES_PASSWORD"),
        schemas=("analytics",),
        ssl_mode="disable",
        name="Contract PostgreSQL",
        secret_provider=secrets,
    )
    return source, secrets


async def test_postgresql_source_type_satisfies_the_source_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, secrets = _fixture_source(monkeypatch)

    await assert_source_type_contract(
        SourceTypeRegistry().require("postgresql"), source, secret_provider=secrets
    )


_KIT_SCHEMA = "daita_kit"


def _port(variable: str = "DAITA_FIXTURE_POSTGRES_PORT", default: str = "55432") -> int:
    return int(os.environ.get(variable, default))


async def _admin(port: int, *, reader: bool = False) -> Any:
    import asyncpg  # type: ignore[import-untyped]

    return await asyncpg.connect(
        host="127.0.0.1",
        port=port,
        database="daita_fixture",
        user="daita_reader" if reader else "postgres",
        password=(
            os.environ.get("DAITA_FIXTURE_POSTGRES_PASSWORD", "daita_fixture_password")
            if reader
            else os.environ.get(
                "DAITA_FIXTURE_POSTGRES_ADMIN_PASSWORD", "fixture_admin_password"
            )
        ),
        ssl=False,
        timeout=10,
        # Unnamed statements, so this control connection also works through a pooler.
        statement_cache_size=0,
    )


async def test_postgresql_passes_the_source_kit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _assert_kit(monkeypatch, _port())


@pytest.mark.skipif(
    os.environ.get("DAITA_RUN_POSTGRES_POOLER") != "1",
    reason="set DAITA_RUN_POSTGRES_POOLER=1 after starting pooler.compose.yaml too",
)
@pytest.mark.parametrize(
    ("variable", "default"),
    [
        ("DAITA_FIXTURE_POOLER_PORT", "55436"),
        ("DAITA_FIXTURE_UNPREPARED_POOLER_PORT", "55437"),
    ],
)
async def test_postgresql_passes_the_source_kit_through_a_transaction_pooler(
    monkeypatch: pytest.MonkeyPatch, variable: str, default: str
) -> None:
    """The pooler's server sessions hold statements another client prepared.

    That client used the names this process uses next, as a restarted Daita or
    any other asyncpg client of a shared pooler does.
    """

    import asyncpg.connection  # type: ignore[import-untyped]

    port = _port(variable, default)
    start = getattr(asyncpg.connection, "_uid", 0)
    prepares = "; ".join(
        f"PREPARE __asyncpg_stmt_{index:x}__ AS SELECT {index}"
        for index in range(start + 1, start + 257)
    )
    # The pooler keeps one pool per role, so the neighbour shares the reader's.
    neighbours = [await _admin(port, reader=True) for _ in range(2)]
    try:
        # Two open transactions pin both of the fixture pooler's server sessions.
        transactions = [item.transaction() for item in neighbours]
        for item, transaction in zip(neighbours, transactions, strict=True):
            await transaction.start()
            await item.execute(f"DEALLOCATE ALL; {prepares}")
        for transaction in transactions:
            await transaction.commit()
    finally:
        for item in neighbours:
            await item.close()
    await _assert_kit(monkeypatch, port)


_RESTRICTED = "daita_kit_restricted"
_STATISTICS_VIEWS = "pg_catalog.pg_stat_all_tables, pg_catalog.pg_stat_user_tables"
_RESTRICTED_RESET = f"""
GRANT SELECT ON {_STATISTICS_VIEWS} TO PUBLIC;
DROP SCHEMA IF EXISTS auth, storage CASCADE;
DO $$ BEGIN
    IF EXISTS (SELECT FROM pg_roles WHERE rolname = '{_RESTRICTED}') THEN
        DROP OWNED BY {_RESTRICTED};
        DROP ROLE {_RESTRICTED};
    END IF;
END $$;
"""
# A managed service's role: no superuser, no statistics views, and service
# schemas shaped like Supabase's that it can use but barely read.
_RESTRICTED_SETUP = f"""
CREATE ROLE {_RESTRICTED} LOGIN PASSWORD 'daita_restricted_password'
    NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT;
ALTER ROLE {_RESTRICTED} SET default_transaction_read_only = on;
GRANT CONNECT ON DATABASE daita_fixture TO {_RESTRICTED};
CREATE SCHEMA auth;
CREATE TABLE auth.users (id uuid PRIMARY KEY, email text);
CREATE SCHEMA storage;
CREATE TABLE storage.buckets (id text PRIMARY KEY, name text);
CREATE TABLE storage.objects (
    id uuid PRIMARY KEY, bucket_id text REFERENCES storage.buckets (id)
);
GRANT USAGE ON SCHEMA auth, storage TO {_RESTRICTED};
GRANT SELECT ON storage.buckets TO {_RESTRICTED};
REVOKE SELECT ON {_STATISTICS_VIEWS} FROM PUBLIC;
"""


async def test_postgresql_passes_the_source_kit_as_a_restricted_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DAITA_FIXTURE_RESTRICTED_PASSWORD", "daita_restricted_password")
    admin = await _admin(_port())
    try:
        await admin.execute(_RESTRICTED_RESET)
        await admin.execute(_RESTRICTED_SETUP)
        probe = await PostgreSQLSource(
            host="127.0.0.1",
            port=_port(),
            database="daita_fixture",
            username=_RESTRICTED,
            credential=SecretReference.environment("DAITA_FIXTURE_RESTRICTED_PASSWORD"),
            schemas=("public",),
            ssl_mode="disable",
            secret_provider=EnvironmentSecretProvider(),
        ).probe()
        offered = {item.name: item.has_base_tables for item in probe.schemas}
        assert offered["auth"] is False and offered["storage"] is True
        await _assert_kit(
            monkeypatch,
            _port(),
            role=_RESTRICTED,
            credential="DAITA_FIXTURE_RESTRICTED_PASSWORD",
            extra_schemas=("auth", "storage"),
        )
    finally:
        await admin.execute(_RESTRICTED_RESET)
        await admin.close()


async def _assert_kit(
    monkeypatch: pytest.MonkeyPatch,
    port: int,
    *,
    role: str = "daita_reader",
    credential: str = "DAITA_FIXTURE_POSTGRES_PASSWORD",
    extra_schemas: tuple[str, ...] = (),
) -> None:
    """The read fixture's admin seeds the standard dataset in its own schema."""

    monkeypatch.setenv(
        "DAITA_FIXTURE_POSTGRES_PASSWORD",
        os.environ.get("DAITA_FIXTURE_POSTGRES_PASSWORD", "daita_fixture_password"),
    )
    admin = await _admin(port)

    def change(*statements: str) -> Callable[[], Awaitable[None]]:
        async def apply() -> None:
            for statement in statements:
                await admin.execute(statement)

        return apply

    async def factory(directory: Path) -> SourceFixture:
        del directory
        await admin.execute(f"DROP SCHEMA IF EXISTS {_KIT_SCHEMA} CASCADE")
        await admin.execute(f"CREATE SCHEMA {_KIT_SCHEMA}")
        for statement in standard_sql(_KIT_SCHEMA):
            await admin.execute(statement)
        # A type asyncpg must look up on the server, as hosted schemas often have.
        await admin.execute(
            f"CREATE TYPE {_KIT_SCHEMA}.order_state AS ENUM ('open', 'closed'); "
            f"ALTER TABLE {_KIT_SCHEMA}.orders "
            f"ADD COLUMN state {_KIT_SCHEMA}.order_state NOT NULL DEFAULT 'open'"
        )
        await admin.execute(
            f"GRANT USAGE ON SCHEMA {_KIT_SCHEMA} TO {role}; "
            f"GRANT SELECT ON ALL TABLES IN SCHEMA {_KIT_SCHEMA} TO {role}"
        )
        secrets = EnvironmentSecretProvider()
        moved = frozenset({_KIT_SCHEMA})
        return SourceFixture(
            PostgreSQLSource(
                host="127.0.0.1",
                port=port,
                database="daita_fixture",
                username=role,
                credential=SecretReference.environment(credential),
                schemas=(_KIT_SCHEMA, *extra_schemas),
                ssl_mode="disable",
                name="Kit PostgreSQL",
                secret_provider=secrets,
            ),
            secrets,
            {
                "customers": f"{_KIT_SCHEMA}.customers",
                "orders": f"{_KIT_SCHEMA}.orders",
            },
            mutations=(
                ProbeMutation(
                    "rows written",
                    change(f"INSERT INTO {_KIT_SCHEMA}.orders VALUES (9, 1, 1.0)"),
                ),
                ProbeMutation(
                    "table added",
                    change(
                        f"CREATE TABLE {_KIT_SCHEMA}.extra (x int)",
                        f"GRANT SELECT ON {_KIT_SCHEMA}.extra TO {role}",
                    ),
                    moved,
                ),
            ),
            probe_scope=lambda entry: entry.resource.native_identity.partition(".")[0],
        )

    try:
        await assert_source_type(SourceTypeRegistry().require("postgresql"), factory)
    finally:
        await admin.execute(f"DROP SCHEMA IF EXISTS {_KIT_SCHEMA} CASCADE")
        await admin.close()
