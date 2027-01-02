"""``daita tables``, ``describe`` and ``query`` as another program runs them."""

from __future__ import annotations

import asyncio
import csv
import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from daita import (
    ResourceRevisionBinding,
    SemanticAnnotation,
    SemanticEvidence,
    SemanticEvidenceKind,
    SemanticFieldReference,
    SemanticKind,
    SemanticSubject,
    SQLiteSource,
    outside,
)
from daita.host.client import connect
from daita.llm.models import ModelSensitivity
from tests.support.cli import invoke
from tests.support.host import HostHarness, StartHost

pytestmark = pytest.mark.integration


async def _shop(start_host: StartHost) -> HostHarness:
    harness = await start_host()
    await harness.create_agent()
    path = harness.work("data") / "shop.db"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.executescript("""
            CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL);
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                customer_id INTEGER REFERENCES customers (id)
            );
            INSERT INTO customers (name) VALUES ('one' || char(10) || char(27) || '[2J');
            """)
        connection.executemany(
            "INSERT INTO orders (customer_id) VALUES (?)", [(1,)] * 150
        )
    remote = await connect("sales", cwd=harness.work(), root=harness.root)
    await remote.attach(SQLiteSource(path, name="Shop"))
    await remote.close()
    return harness


async def _daita(
    harness: HostHarness, *argv: str, stdin: str = ""
) -> tuple[int, str, str]:
    return await asyncio.to_thread(
        invoke, ["--root", str(harness.root), *argv], stdin=stdin
    )


async def test_the_commands_print_what_an_agent_needs(start_host: StartHost) -> None:
    harness = await _shop(start_host)

    code, tables, _ = await _daita(harness, "tables", "customer")
    assert code == 0
    assert "Shop | main.orders" in tables
    code, described, _ = await _daita(harness, "describe", "Shop", "orders")
    assert code == 0
    assert "main.orders(customer_id) -> main.customers(id)" in described
    code, rows, _ = await _daita(
        harness, "query", "Shop", stdin="SELECT name FROM customers; SELECT 2 AS two;"
    )
    assert code == 0
    # Text from the data stays on its line and cannot drive a terminal.
    assert rows.splitlines() == [
        "name",
        "one\\n?[2J",
        "(1 rows)",
        "two",
        "2",
        "(1 rows)",
    ]
    code, output, _ = await _daita(
        harness, "query", "Shop", "--json", stdin="SELECT 2 AS two"
    )
    assert code == 0
    assert json.loads(output)["results"][0]["output"]["data"]["rows"] == [{"two": 2}]


async def test_describe_shows_the_users_notes_and_links_to_other_databases(
    start_host: StartHost,
) -> None:
    harness = await _shop(start_host)
    agent = await harness.host.registry.get("sales")
    path = harness.work("data") / "warehouse.db"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "CREATE TABLE shipments (order_id INTEGER, code TEXT UNIQUE, state TEXT)"
        )
    source = await agent.attach(SQLiteSource(path, name="Warehouse"))
    (table,) = await agent.list_catalog_resources(source_id=source.id)

    async def save(name: str, statement: str, field: str, **changes: Any) -> None:
        now = datetime.now(UTC)
        note = SemanticAnnotation(
            id=name,
            agent_id=agent.id,
            subject=SemanticSubject(
                (source.id,), (table.id,), (SemanticFieldReference(table.id, field),)
            ),
            kind=SemanticKind.CODE_MAPPING,
            statement=statement,
            evidence=(
                SemanticEvidence(
                    SemanticEvidenceKind.USER_ASSERTION, "run-1", message_position=0
                ),
            ),
            catalog_revisions=(
                ResourceRevisionBinding(table.id, table.current_revision),
            ),
            created_at=now,
            confirmed_at=now,
            sensitivity=ModelSensitivity.INTERNAL,
        )
        await agent._embedded._store.save_semantic_annotation(
            agent.id, replace(note, **changes)
        )

    await save("state", "state 3 means lost in transit", "state")
    await save(
        "secret",
        "code 9 marks a fraud case",
        "code",
        sensitivity=ModelSensitivity.RESTRICTED,
    )

    code, described, _ = await _daita(harness, "describe", "Warehouse", "shipments")

    assert code == 0
    assert "code mapping (state): state 3 means lost in transit" in described
    assert "fraud" not in described
    assert "1 saved notes on this table are not shown" in described
    assert "unique: code" in described
    assert "not confirmed: order_id -> Shop main.orders(id)" in described


async def test_a_saved_table_is_described_and_read_back(
    start_host: StartHost,
) -> None:
    harness = await _shop(start_host)

    async def query(*argv: str, sql: str) -> tuple[int, str, str]:
        return await _daita(harness, "query", *argv, stdin=sql)

    code, saved, _ = await query("Shop", "--save", "sold", sql="SELECT * FROM orders")
    assert code == 0
    assert "Saved 150 rows as sold" in saved
    assert "id BIGINT, customer_id BIGINT" in saved
    assert "TRUNCATED" not in saved  # only the preview is short

    code, read, _ = await query("scratchpad", sql="SELECT count(*) AS n FROM sold")
    assert code == 0
    assert read.startswith("n\n150\n")
    assert "sold holds data read from Shop at " in read

    for argv in (["Shop", "--save", "Bad Name"], ["scratchpad", "--save", "x;y"]):
        code, _, problem = await query(*argv, sql="SELECT 1 AS n")
        assert code == 1
        assert "name is up to 32 lowercase letters" in problem


async def test_a_long_result_says_so_and_a_csv_file_has_every_row(
    start_host: StartHost, tmp_path: Path
) -> None:
    harness = await _shop(start_host)
    sql = "SELECT id FROM orders ORDER BY id"

    _, shown, _ = await _daita(harness, "query", "Shop", stdin=sql)
    assert "TRUNCATED" in shown
    target = tmp_path / "orders.csv"
    code, _, stderr = await _daita(
        harness, "query", "Shop", "--csv", str(target), stdin=sql
    )

    assert (code, stderr) == (0, "")
    with target.open(newline="", encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == 150


async def test_exit_codes_and_messages_tell_refusals_from_wrong_usage(
    start_host: StartHost, tmp_path: Path
) -> None:
    harness = await _shop(start_host)
    target = tmp_path / "kept.csv"
    target.write_text("kept")

    refused = await _daita(harness, "query", "Shop", stdin="DELETE FROM orders")
    refused_file = await _daita(
        harness, "query", "Shop", "--csv", str(target), stdin="DELETE FROM orders"
    )
    unknown = await _daita(harness, "query", "Shp", stdin="SELECT 1")
    empty = await _daita(harness, "query", "Shop", stdin=" ")
    missing = await _daita(harness, "describe", "Shop")

    assert refused[0] == refused_file[0] == unknown[0] == 1
    assert "refused:" in refused[1]
    assert target.read_text() == "kept"
    assert "Sources: Shop." in unknown[2]
    assert empty[0] == missing[0] == 2


async def test_several_agents_need_a_name(start_host: StartHost) -> None:
    harness = await _shop(start_host)
    await harness.create_agent("other")

    unnamed = await _daita(harness, "tables")
    after = await _daita(harness, "tables", "--agent", "sales")
    before = await _daita(harness, "--agent", "sales", "tables")

    assert unnamed[0] == 1 and "--agent: other, sales" in unnamed[2]
    assert after[0] == before[0] == 0


@pytest.mark.unit
def test_a_folder_without_daita_gets_an_explanation(tmp_path: Path) -> None:
    code, stdout, stderr = invoke(["--root", str(tmp_path / "none"), "tables"])

    assert (code, stdout) == (1, "")
    assert "not set up yet" in stderr
    assert not (tmp_path / "none").exists()


@pytest.mark.unit
def test_only_these_commands_take_the_fast_path() -> None:
    assert outside.handles(["--root", "query", "tables", "x"])
    assert outside.handles(["query", "--help"])
    for argv in ([], ["--agent", "query"], ["run", "sales", "tables"], ["--version"]):
        assert not outside.handles(argv), argv


@pytest.mark.unit
def test_a_command_loads_no_agent_code(tmp_path: Path) -> None:
    script = """
import sys
from daita.cli import main
main(["--root", sys.argv[1], "tables"])
heavy = {"daita.agent", "daita._exports", "daita.host", "pydantic", "sqlglot", "httpx"}
raise SystemExit(f"loaded: {sorted(heavy & set(sys.modules))}" if heavy & set(sys.modules) else 0)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "none")],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
