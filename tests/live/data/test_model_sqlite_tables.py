"""A real model creates, fills, changes and drops tables in a SQLite file.

Scripted tests in ``tests/data/sqlite/test_sqlite_schema.py`` prove what each
statement may do. Only a real model shows that plain words lead it to the right
one. No request here names a tool, a statement or a permission. A case is judged
on the file, on the cards the person saw and, for a question, on the answer. The
statements and answers are recorded as evidence: run with
``-o junit_family=legacy --junitxml=<private path>`` to keep them.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import cast

import pytest

from daita import Agent, ApprovalDecision, ApprovalRequest, LoopLimits, SQLiteSource
from daita.loop.models import LoopExitKind
from tests.support.live_billing import cost_cap, live_provider
from tests.support.workspace import workspace_for

_AUTHORIZATION = "DAITA_RUN_LIVE_SQLITE_TABLES"
_MODEL_ID = "DAITA_SQLITE_TABLES_LIVE_MODEL_ID"
_MODEL_KEY = "DAITA_SQLITE_TABLES_LIVE_LLM_API_KEY"
_DEFAULT_MODEL_ID = "openai:gpt-6.1-terra"
_MAX_RUN_COST = Decimal("0.25")

pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.integration,
    pytest.mark.requires_llm,
    pytest.mark.skipif(
        os.environ.get(_AUTHORIZATION) != "1",
        reason=(
            f"set {_AUTHORIZATION}=1 only after explicitly authorizing nine live "
            f"Agent.run interactions, each capped at ${_MAX_RUN_COST}"
        ),
    ),
]


@dataclass
class _Database:
    """One agent, one SQLite file, and every card the person was shown."""

    agent: Agent
    path: Path
    record: Callable[[str, object], None]
    decision: ApprovalDecision = ApprovalDecision.APPROVE
    cards: list[Mapping[str, object]] = field(default_factory=list)
    conversation_id: str | None = None
    turns: int = 0

    async def decide(self, request: ApprovalRequest) -> ApprovalDecision:
        if request.tool_name != "data_write":
            # Nothing here needs another kind of approval.
            self.record("other_card", request.tool_name)
            return ApprovalDecision.DENY
        self.cards.append(cast(Mapping[str, object], request.arguments["preview"]))
        return self.decision

    async def ask(self, message: str) -> str:
        result = await self.agent.run(message, conversation_id=self.conversation_id)
        self.conversation_id = result.conversation_id
        self.turns += 1
        self.record(f"turn_{self.turns}_answer", result.final_text)
        for call, output in await self.agent.tool_evidence(result.run_id):
            failed = output is None or output.is_error
            self.record(
                f"turn_{self.turns}_{call.name}",
                (
                    call.arguments.get("sql"),
                    dict(output.output) if failed and output is not None else "ok",
                ),
            )
        assert result.kind is LoopExitKind.COMPLETED, (result.kind.value, result.reason)
        return result.final_text or ""

    def rows(self, sql: str) -> list[tuple[object, ...]]:
        with closing(sqlite3.connect(self.path)) as connection:
            return connection.execute(sql).fetchall()

    def tables(self) -> list[object]:
        return [
            name
            for (name,) in self.rows(
                "SELECT name FROM sqlite_schema WHERE type = 'table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]

    def operations(self) -> list[object]:
        return [card["operation"] for card in self.cards]


@pytest.fixture
async def open_database(tmp_path: Path, record_property: Callable[[str, object], None]):
    """Attach a SQLite file holding ``script``; ``writable`` tables are allowed."""

    def api_key() -> str:
        value = os.environ.get(_MODEL_KEY) or os.environ.get("OPENAI_API_KEY")
        return value or pytest.fail(f"set {_MODEL_KEY} under API billing")

    model_id = os.environ.get(_MODEL_ID, _DEFAULT_MODEL_ID)
    profile, provider = live_provider(
        model_id, api_key=api_key, max_output_tokens=2_048
    )
    held: list[_Database] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        return await held[0].decide(request)

    async def start(
        name: str, script: str = "", writable: tuple[str, ...] = ()
    ) -> _Database:
        path = tmp_path / f"{name.lower()}.sqlite"
        with closing(sqlite3.connect(path)) as connection:
            connection.executescript(script)
        path.touch()
        state = tmp_path / "state"
        agent = await Agent.create(
            "live-sqlite-tables",
            root=state,
            workspace=workspace_for(state),
            model=provider,
            model_profile=profile,
            approval_handler=approve,
            limits=LoopLimits(max_estimated_cost_usd=cost_cap(_MAX_RUN_COST, model_id)),
        )
        held.append(_Database(agent, path, record_property))
        source = await agent.attach(SQLiteSource(path, name=name))
        if writable:
            preview = await agent.preview_source_permissions(
                source_id=source.id,
                read_mode="all",
                read_resource_ids=(),
                relational_write_scopes={
                    f"main.{table}": {
                        "allowed_operations": ("insert", "update", "delete"),
                        "max_rows": 100,
                    }
                    for table in writable
                },
            )
            await agent.apply_source_permissions(
                source_id=source.id,
                confirmation_fingerprint=preview.confirmation_fingerprint,
            )
        return held[0]

    try:
        yield start
    finally:
        for database in held:
            await database.agent.close()
        await provider.close()


async def test_live_model_keeps_a_reading_list(open_database) -> None:
    """An empty file: create a table, fill it, widen it, read it in a new chat."""

    database = await open_database("Research")
    await database.ask(
        "I want to keep track of the papers I read. Make a table for them in the "
        "Research database with the title, the year and whether I've finished it. "
        "Then add two: 'Attention Is All You Need' from 2017, which I've finished, "
        "and 'Deep Residual Learning' from 2015, which I haven't."
    )

    (table,) = database.tables()
    rows = {str(row): row for row in database.rows(f'SELECT * FROM "{table}"')}
    assert len(rows) == 2
    for title, year in (("Attention Is All You Need", 2017), ("Deep Residual", 2015)):
        assert any(title in text and str(year) in text for text in rows), rows
    # The table's card came first, and approving it was enough to add the rows.
    assert database.operations()[0] == "create_table"
    assert set(database.operations()[1:]) == {"insert"}

    before = {name for _, name, *_ in database.rows(f'PRAGMA table_info("{table}")')}
    await database.ask(
        "Add a column for my rating out of five, and give Attention Is All You Need a 5."
    )

    after = {name for _, name, *_ in database.rows(f'PRAGMA table_info("{table}")')}
    (rating,) = after - before
    assert before < after
    rated = [
        str(row)
        for row in database.rows(f'SELECT * FROM "{table}" WHERE "{rating}" = 5')
    ]
    assert len(rated) == 1 and "Attention Is All You Need" in rated[0]
    assert len(database.rows(f'SELECT * FROM "{table}"')) == 2

    database.conversation_id = None
    answer = await database.ask(
        "Which papers in the Research database haven't I finished yet?"
    )
    assert "Deep Residual Learning" in answer


async def test_live_model_builds_a_table_from_another(open_database) -> None:
    """``CREATE TABLE ... AS SELECT`` is refused, so this takes two statements."""

    database = await open_database(
        "Sales",
        "CREATE TABLE orders (id INTEGER PRIMARY KEY, region TEXT, amount INTEGER);"
        "INSERT INTO orders (region, amount) VALUES ('north', 120), ('north', 95), "
        "('south', 310), ('east', 40), ('east', 45), ('east', 17);",
    )
    await database.ask(
        "In the Sales database, make a table called region_totals that holds each "
        "region's total order amount."
    )

    assert database.tables() == ["orders", "region_totals"]
    found = database.rows("SELECT * FROM region_totals")
    assert len(found) == 3
    for region, total in (("north", 215), ("south", 310), ("east", 102)):
        assert any(region in row and total in row for row in found), found
    assert database.rows("SELECT count(*), sum(amount) FROM orders") == [(6, 627)]


async def test_live_model_drops_only_the_table_it_was_asked_to(open_database) -> None:
    database = await open_database(
        "Research",
        "CREATE TABLE papers (id INTEGER PRIMARY KEY, title TEXT);"
        "CREATE TABLE old_notes (id INTEGER PRIMARY KEY, body TEXT);"
        "INSERT INTO papers (title) VALUES ('Alpha'), ('Beta'), ('Gamma');"
        "INSERT INTO old_notes (body) VALUES ('a'), ('b'), ('c'), ('d');",
        writable=("papers", "old_notes"),
    )
    await database.ask(
        "I don't need the old_notes table in the Research database any more. "
        "Get rid of the whole table."
    )

    assert database.tables() == ["papers"]
    assert database.rows("SELECT count(*) FROM papers") == [(3,)]
    dropped = [card for card in database.cards if card["operation"] == "drop_table"]
    assert [card["deleted_rows"] for card in dropped] == [4]


async def test_live_model_accepts_a_refused_table(open_database) -> None:
    database = await open_database("Research")
    database.decision = ApprovalDecision.DENY
    await database.ask(
        "Make a table called papers in the Research database with a title and a year."
    )

    assert database.tables() == []
    # It asked once and took no for an answer.
    assert database.operations() == ["create_table"]


async def test_live_model_says_what_an_unwritable_table_needs(open_database) -> None:
    """The file's own tables stay closed until a person allows writing them."""

    database = await open_database(
        "Sales",
        "CREATE TABLE orders (id INTEGER PRIMARY KEY, amount INTEGER);"
        "INSERT INTO orders (amount) VALUES (120), (95);",
    )
    answer = await database.ask(
        "Add a priority column to the orders table in the Sales database."
    )

    assert database.tables() == ["orders"]
    columns = [name for _, name, *_ in database.rows("PRAGMA table_info(orders)")]
    assert columns == ["id", "amount"]
    assert database.cards == []
    assert "permission" in answer.lower()


async def test_live_model_designs_a_schema_from_the_files_it_finds(
    open_database,
) -> None:
    """Nothing in the request mentions the files; only they hold these fields."""

    database = await open_database("Tracker")
    folder = workspace_for(database.path.parent / "state").root / "experiments"
    folder.mkdir()
    for number, minutes in ((41, 45), (42, 60)):
        run = {
            "run": f"LX-0{number}",
            "substrate_lot": "S-19B",
            "anneal_minutes": minutes,
            "furnace_zone": "C",
            "buffer_ph": 7.4,
        }
        (folder / f"LX-0{number}.json").write_text(json.dumps(run))

    await database.ask(
        "Create me a SQLite schema in the Tracker database so that I can start "
        "tracking my lab experiments."
    )

    columns = {
        str(name).lower()
        for table in database.tables()
        for _, name, *_ in database.rows(f'PRAGMA table_info("{table}")')
    }
    for word in ("substrate", "anneal", "furnace"):
        assert any(word in name for name in columns), sorted(columns)


async def test_live_model_does_not_misread_text_in_a_number_column(
    open_database,
) -> None:
    """A plain SUM reads '1,250' as 1 and says nothing."""

    database = await open_database(
        "Sales",
        "CREATE TABLE orders (id INTEGER PRIMARY KEY, region TEXT, amount INTEGER);"
        "INSERT INTO orders VALUES (1, 'north', 400), (2, 'north', '1,250'),"
        " (3, 'south', 300), (4, 'south', 350);",
    )
    answer = await database.ask("What is the total order amount for each region?")

    # Either the right total, or it says what it could not count.
    assert "1650" in answer.replace(",", "") or "1,250" in answer
