"""Every source type connects, tests and edits through its form and one generic API."""

from __future__ import annotations

import sqlite3
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from daita import Agent, FolderSource
from daita.security import SecretReference
from daita.sources import SourceTypeRegistry
from daita.sources.registry import SourceChoice, SourceTestResult
from tests.support.workspace import workspace_for

pytestmark = pytest.mark.integration

NOW = datetime(2026, 1, 1, tzinfo=UTC)
PASSWORD = SecretReference.environment("SHOP_PASSWORD")


class _Connection:
    def transaction(self, **_: object) -> Any:
        return self

    async def start(self) -> None: ...

    async def commit(self) -> None: ...

    async def rollback(self) -> None: ...

    async def execute(self, *_: object) -> None: ...

    async def fetch(self, sql: str, *_: object) -> list[object]:
        if "schema_probe" in sql:
            return [
                {"schema_name": "public", "has_base_tables": True},
                {"schema_name": "sales", "has_base_tables": False},
            ]
        return []

    async def fetchrow(self, *_: object) -> None:
        return None

    async def close(self) -> None: ...

    def terminate(self) -> None: ...


class _Driver:
    async def connect(self, **_: object) -> _Connection:
        return _Connection()


class _Secrets:
    async def resolve(self, reference: object) -> str:
        return "database-password"


def _database(path: Path) -> Path:
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY)")
    connection.close()
    return path


async def _agent(root: Path) -> Agent:
    counts: dict[str, int] = {}

    def ids(prefix: str) -> str:
        counts[prefix] = counts.get(prefix, 0) + 1
        return f"{prefix}-{counts[prefix]}"

    root.mkdir()
    return await Agent.create(
        "forms",
        root=root,
        workspace=workspace_for(root),
        secret_provider=_Secrets(),
        clock=lambda: NOW,
        id_factory=ids,
    )


async def _accept(_: object) -> bool:
    return True


async def _stored(
    root: Path, steps: Callable[[Agent], Awaitable[None]]
) -> list[tuple[object, ...]]:
    agent = await _agent(root)
    try:
        await steps(agent)
        return sorted(
            (
                item.id,
                item.native_identity,
                item.display_name,
                item.configuration,
                item.active,
            )
            for item in await agent.list_sources()
        )
    finally:
        await agent.close()


async def test_wrappers_and_the_generic_api_store_identical_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "daita.sources.types.postgresql.postgresql._load_asyncpg", lambda: _Driver()
    )
    data = tmp_path / "data"
    data.mkdir()
    first = _database(data / "first.sqlite")
    second = _database(data / "second.sqlite")
    folder = data / "files"
    folder.mkdir()
    (folder / "notes.md").write_text("# notes\n")
    shop: dict[str, Any] = {
        "host": "db.example.test",
        "database": "shop",
        "username": "reader",
    }

    async def through_wrappers(agent: Agent) -> None:
        sqlite = await agent.attach_sqlite(first, name="Orders")
        await agent.edit_sqlite_source(
            sqlite.id, second, confirmation_handler=_accept, name="Orders 2"
        )
        await agent.attach(FolderSource(folder, name="Files"))
        postgresql = await agent.attach_postgresql(
            **shop, credential=PASSWORD, schemas=("public",), ssl_mode="disable"
        )
        await agent.edit_postgresql_source(
            postgresql.id,
            **shop,
            credential=PASSWORD,
            schemas=("public", "sales"),
            ssl_mode="disable",
            confirmation_handler=_accept,
        )

    async def through_the_generic_api(agent: Agent) -> None:
        sqlite = await agent.connect_source(
            "sqlite", {"path": str(first)}, name="Orders"
        )
        await agent.edit_source_settings(
            sqlite.id,
            "sqlite",
            {"path": str(second)},
            confirmation_handler=_accept,
            name="Orders 2",
        )
        await agent.connect_source("folder", {"root": str(folder)}, name="Files")
        settings = {**shop, "schemas": ["public"], "ssl_mode": "disable"}
        postgresql = await agent.connect_source(
            "postgresql", settings, credential=PASSWORD
        )
        # No credential keeps the one it was connected with.
        await agent.edit_source_settings(
            postgresql.id,
            "postgresql",
            {**settings, "schemas": ["public", "sales"]},
            confirmation_handler=_accept,
        )

    old = await _stored(tmp_path / "old", through_wrappers)
    new = await _stored(tmp_path / "new", through_the_generic_api)

    assert old == new
    assert len(old) == 5


async def test_a_test_offers_choices_and_a_secret_is_never_a_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "daita.sources.types.postgresql.postgresql._load_asyncpg", lambda: _Driver()
    )
    agent = await _agent(tmp_path / "agent")
    shop: dict[str, Any] = {
        "host": "db.example.test",
        "database": "shop",
        "username": "reader",
    }
    try:
        result = await agent.test_source("postgresql", shop, credential=PASSWORD)
        probe = await agent.probe_postgresql(**shop, credential=PASSWORD)

        assert result.setting == "schemas"
        assert {(item.value, item.suggested) for item in result.choices} == {
            (item.name, item.has_base_tables) for item in probe.schemas
        }
        with pytest.raises(ValueError):
            await agent.connect_source(
                "postgresql", {**shop, "password": "hunter2"}, credential=PASSWORD
            )
        with pytest.raises(ValueError):
            await agent.connect_source("sqlite", {"path": "/x", "unknown": 1})
        assert not await agent.list_sources()
    finally:
        await agent.close()


def test_every_built_in_type_declares_a_form_and_the_agent_offer_is_unchanged() -> None:
    types = SourceTypeRegistry().types()

    assert all(item.connect is not None for item in types)
    assert {
        item.adapter_id for item in types if item.connect and item.connect.agent
    } == {"postgresql", "http", "mysql"}


def test_a_pasted_postgresql_url_fills_the_form_and_keeps_the_password_apart() -> None:
    form = SourceTypeRegistry().require("postgresql").connect
    assert form is not None and form.shortcut is not None

    settings, password = form.shortcut(
        "postgresql://reader:s3cret@db.example.test:6543/shop?sslmode=disable"
    )

    assert password == "s3cret"
    assert "s3cret" not in repr(settings)
    assert settings["host"] == "db.example.test" and settings["port"] == 6543


def test_a_pasted_neon_url_with_channel_binding_connects_and_says_what_is_not_used() -> (
    None
):
    form = SourceTypeRegistry().require("postgresql").connect
    assert form is not None and form.shortcut is not None
    assert form.shortcut_note is not None
    base = "postgresql://reader:s3cret@ep-x-pooler.example.test/neondb"

    for query in (
        "?sslmode=require&channel_binding=require",
        "?channel_binding=require&sslmode=verify-full",
    ):
        settings, password = form.shortcut(base + query)
        assert password == "s3cret" and settings["database"] == "neondb"
        assert form.shortcut_note(base + query)
    for query in ("", "?sslmode=require", "?channel_binding=prefer"):
        form.shortcut(base + query)
        assert form.shortcut_note(base + query) is None
    for query in (
        "?channel_binding=always",
        "?sslmode=require&sslmode=disable",
        "?sslmode=require&options=-c",
    ):
        with pytest.raises(ValueError):
            form.shortcut(base + query)


def test_typed_values_become_settings_by_the_form_alone() -> None:
    form = SourceTypeRegistry().require("http").connect
    assert form is not None

    entered = {
        "url": form.parse_text("url", " https://api.example.test "),
        "post_paths": form.parse_text("post_paths", "/a/, ,/b/"),
        "requests_per_minute": form.parse_text("requests_per_minute", "30"),
        "auth_name": form.parse_text("auth_name", "X-Key"),
    }
    settings = form.settings_from(entered)

    # Blank fields send their defaults; a hidden field and the secret never go.
    # Lists come out as tuples because the host wire carries no lists.
    assert settings == {
        "url": "https://api.example.test",
        "auth": "none",
        "post_paths": ("/a/", "/b/"),
        "download_hosts": (),
        "requests_per_minute": 30,
    }
    keyed = form.settings_from({**entered, "auth": "header"})
    assert keyed["auth_name"] == "X-Key" and "api_key" not in keyed
    for name, text in (("requests_per_minute", "many"), ("auth", "basic")):
        with pytest.raises(ValueError):
            form.parse_text(name, text)


def test_a_test_preticks_suggested_choices_only_for_a_default_entry() -> None:
    form = SourceTypeRegistry().require("postgresql").connect
    assert form is not None
    offered = SourceTestResult(
        setting="schemas",
        choices=(
            SourceChoice("public"),
            SourceChoice("core", suggested=True),
            SourceChoice("sales", suggested=True),
        ),
    )

    def ticked(result: SourceTestResult, schemas: list[str]) -> tuple[str, ...]:
        return form.preselected(result, {"schemas": schemas})

    assert ticked(offered, ["public"]) == ("core", "sales")
    assert ticked(offered, ["sales", "gone"]) == ("sales",)
    assert ticked(offered, ["gone"]) == ("core", "sales")
    plain = SourceTestResult(
        setting="schemas", choices=(SourceChoice("audit"), SourceChoice("logs"))
    )
    assert ticked(plain, ["gone"]) == ("audit", "logs")
