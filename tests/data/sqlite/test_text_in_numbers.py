"""A SQLite description says which number columns hold text."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from daita import SQLiteSource
from daita.sources.types.sqlite import sqlite_query
from daita.storage.sqlite_records import SourceReadScope
from tests.support.source_contract import StaticSources

_NOW = datetime(2026, 12, 29, tzinfo=UTC)


class _ReadableSources(StaticSources):
    async def load_source_read_scope(self, agent_id: str, source_id: str):
        return SourceReadScope.allow_all(agent_id=agent_id, source_id=source_id)


async def _describe(database: Path, name: str) -> dict[str, dict[str, object]]:
    adapter = await SQLiteSource(database).open(
        agent_id="agent", attached_at=_NOW, clock=lambda: _NOW
    )
    try:
        described = await sqlite_query.SQLiteQueryBackend(
            _ReadableSources(adapter.registration)
        ).describe_name(agent_id="agent", source_id=adapter.registration.id, name=name)
    finally:
        await adapter.close()
    assert described is not None
    columns: Any = described["columns"]
    return {column["name"]: column for column in columns}


def _database(tmp_path: Path, *statements: str) -> Path:
    database = tmp_path / "shop.sqlite"
    with closing(sqlite3.connect(database)) as connection, connection:
        for statement in statements:
            connection.execute(statement)
    return database


async def test_a_number_column_holding_text_is_noted(tmp_path: Path) -> None:
    database = _database(
        tmp_path,
        'CREATE TABLE "my orders" (id INTEGER PRIMARY KEY, region TEXT, clean REAL, '
        '"the ""amount""" INTEGER, price DECIMAL(9, 2), sold DATE)',
        """INSERT INTO "my orders" VALUES
           (1, 'north', 1.5, '1,250', 3, '2026-12-01'),
           (2, 'south', 2, 40, 'n/a', '2026-12-02'),
           (3, 'south', NULL, NULL, '', '2026-12-03')""",
        'CREATE VIEW seen AS SELECT * FROM "my orders"',
    )

    columns = await _describe(database, "my orders")

    assert {name: c["note"] for name, c in columns.items() if "note" in c} == {
        'the "amount"': "1 of 3 rows hold text, such as '1,250'",
        "price": "2 of 3 rows hold text, such as 'n/a'",
    }
    assert not any("note" in c for c in (await _describe(database, "seen")).values())


async def test_the_check_is_bounded_and_never_costs_the_description(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = _database(
        tmp_path,
        "CREATE TABLE orders (id INTEGER PRIMARY KEY, amount INTEGER)",
        """WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 5000)
           INSERT INTO orders SELECT i, '1,250' FROM n""",
    )
    monkeypatch.setattr(sqlite_query, "_TEXT_CHECK_ROWS", 1_000)
    note = (await _describe(database, "orders"))["amount"]["note"]
    assert note == "1,000 of the first 1,000 rows hold text, such as '1,250'"

    monkeypatch.setattr(sqlite_query, "_TEXT_CHECK_SECONDS", 0)
    assert (await _describe(database, "orders"))["amount"] == {
        "name": "amount",
        "type": "INTEGER",
        "nullable": True,
    }
