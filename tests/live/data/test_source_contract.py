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


async def _admin() -> Any:
    import asyncpg  # type: ignore[import-untyped]

    return await asyncpg.connect(
        host="127.0.0.1",
        port=int(os.environ.get("DAITA_FIXTURE_POSTGRES_PORT", "55432")),
        database="daita_fixture",
        user="postgres",
        password=os.environ.get(
            "DAITA_FIXTURE_POSTGRES_ADMIN_PASSWORD", "fixture_admin_password"
        ),
        ssl=False,
        timeout=10,
    )


async def test_postgresql_passes_the_source_kit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The read fixture's admin seeds the standard dataset in its own schema."""

    monkeypatch.setenv(
        "DAITA_FIXTURE_POSTGRES_PASSWORD",
        os.environ.get("DAITA_FIXTURE_POSTGRES_PASSWORD", "daita_fixture_password"),
    )
    admin = await _admin()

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
        await admin.execute(
            f"GRANT USAGE ON SCHEMA {_KIT_SCHEMA} TO daita_reader; "
            f"GRANT SELECT ON ALL TABLES IN SCHEMA {_KIT_SCHEMA} TO daita_reader"
        )
        secrets = EnvironmentSecretProvider()
        moved = frozenset({_KIT_SCHEMA})
        return SourceFixture(
            PostgreSQLSource(
                host="127.0.0.1",
                port=int(os.environ.get("DAITA_FIXTURE_POSTGRES_PORT", "55432")),
                database="daita_fixture",
                username="daita_reader",
                credential=SecretReference.environment(
                    "DAITA_FIXTURE_POSTGRES_PASSWORD"
                ),
                schemas=(_KIT_SCHEMA,),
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
                        f"GRANT SELECT ON {_KIT_SCHEMA}.extra TO daita_reader",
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
