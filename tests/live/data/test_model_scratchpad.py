"""A real model keeps, reuses, re-reads and exports working data in data_query.

Scripted tests prove the scratchpad works; only a real model shows that the
route note leads it to the right call. Each case is one conversation with a
Shop database of 300 November orders. Turn 1 asks to keep exactly that set
(only a ``save_as`` can do that). Then one more order lands in the source, and
turn 2 asks something whose right answer depends on telling the kept set from
the source: totals over the kept set, the source's current count, or a CSV of
the kept set. The kept set is far larger than any result the model sees, so
turn 2 can't be answered from the conversation alone.

A case fails only on what a user would notice: the set not kept when asked, a
wrong total, a stale count, or an export with the wrong orders. How the model
got there (scratchpad read, re-query, row filter) is recorded as evidence, so
route choice is reported as a rate, not asserted. Run with
``-o junit_family=legacy --junitxml=<private path>`` to keep that evidence.
"""

from __future__ import annotations

import csv
import io
import os
import re
import sqlite3
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pytest

from daita import Agent, FolderSource, LoopLimits, SQLiteSource
from daita.capabilities import SCRATCHPAD_SOURCE_ID
from daita.loop.models import LoopExitKind, ToolCall, ToolResultBlock
from tests.support.live_billing import cost_cap, live_provider
from tests.support.workspace import workspace_for

_AUTHORIZATION = "DAITA_RUN_LIVE_SCRATCHPAD"
_MODEL_ID = "DAITA_SCRATCHPAD_LIVE_MODEL_ID"
_MODEL_KEY = "DAITA_SCRATCHPAD_LIVE_LLM_API_KEY"
_MAX_COST = "DAITA_SCRATCHPAD_LIVE_MAX_COST_USD"
_DEFAULT_MODEL_ID = "openai:gpt-5.6-terra"
_API_KEY_ENVIRONMENT = {
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GOOGLE_API_KEY",
    "grok": "XAI_API_KEY",
    "openai": "OPENAI_API_KEY",
}

_REGIONS = ("north", "east", "south", "west")
_ORDERS = tuple(
    (
        number,
        _REGIONS[number % 4],
        20 + (number * 37) % 180,
        f"2026-11-{1 + number % 30:02d}",
    )
    for number in range(1, 301)
)
# Lands after turn 1: same month and region, so only the kept set excludes it.
_LATE_ORDER = (301, "north", 5_000, "2026-11-30")

# Many sources: Shop holds 40,000 November orders, CRM 5,000 customers in four
# regions, and the Returns folder ~13,000 refunds keyed by order id. Netting
# refunds by region joins refunds to orders to customers; those raw rows pass
# the 50,000 that one join call shares across its inputs, and no input can be
# pre-aggregated to a region on its own. Kept tables (or another correct
# route) are needed; the test checks the numbers and records the route.
_CUSTOMERS = tuple(
    (number, f"Customer {number}", _REGIONS[number % 4]) for number in range(1, 5_001)
)
_MANY_ORDERS = tuple(
    (
        number,
        1 + (number * 7) % 5_000,
        10 + (number * 37) % 190,
        f"2026-11-{1 + number % 30:02d}",
    )
    for number in range(1, 40_001)
)
_REFUNDS = tuple(
    (number, amount // 2) for number, _, amount, _ in _MANY_ORDERS if number % 3 == 0
)
_NET_QUESTIONS = (
    "What was November's net revenue for each region? Net is order amounts minus "
    "refunds. Orders are in the Shop database, each customer's region is in the "
    "CRM database, and refunds are in the Returns files, keyed by order id.",
    "Compare our regions on net revenue: sales from Shop minus the refunds in the "
    "Returns files. Customer regions are in CRM. Give me each region's number.",
)

_KEEP = (
    "Pull the November 2026 orders from the Shop database and keep that exact "
    "set aside for this conversation; my next questions should use it even if "
    "Shop changes. How many orders are in it?",
    "Make me a working copy of Shop's orders from November 2026 that we can "
    "come back to later in this chat. How many orders did you keep?",
)
_KEEP_NORTH = (
    "Set aside the November 2026 orders from the Shop database for the north "
    "and east regions; I'll want that exact set later. How many are there?",
    "Keep a working copy of Shop's north and east orders from November 2026 "
    "for later in this conversation, and tell me how many there are.",
)


@dataclass(frozen=True)
class _Turn:
    conversation_id: str
    answer: str
    evidence: tuple[tuple[ToolCall, ToolResultBlock | None], ...]


pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.integration,
    pytest.mark.requires_llm,
    pytest.mark.skipif(
        os.environ.get(_AUTHORIZATION) != "1",
        reason=(
            f"set {_AUTHORIZATION}=1 only after explicitly authorizing up to 15 "
            f"live Agent.run interactions, each capped by {_MAX_COST}"
        ),
    ),
]


def _cost_limit() -> Decimal:
    raw = os.environ.get(_MAX_COST, "0.50")
    try:
        value = Decimal(raw)
    except InvalidOperation:
        pytest.fail(f"{_MAX_COST} must be a finite positive decimal")
    if not value.is_finite() or value <= 0:
        pytest.fail(f"{_MAX_COST} must be a finite positive decimal")
    return value


def _api_key(model_id: str) -> str:
    name = _API_KEY_ENVIRONMENT.get(model_id.partition(":")[0])
    value = os.environ.get(_MODEL_KEY) or (os.environ.get(name) if name else None)
    if not value:
        pytest.fail(f"set {_MODEL_KEY} or the provider's API key for {model_id}")
    return value


def _mentions(answer: str, number: int) -> bool:
    """The number appears whole, with or without thousands separators."""

    return any(
        re.search(rf"(?<![\d,]){re.escape(form)}(?!\d|,\d)", answer)
        for form in (f"{number:,}", str(number))
    )


def _order_ids(content: bytes) -> set[int]:
    reader = csv.DictReader(io.StringIO(content.decode()))
    column = next(
        name for name in reader.fieldnames or () if name.casefold().endswith("id")
    )
    return {int(row[column]) for row in reader}


def _results(turn: _Turn) -> list[tuple[Mapping[str, object], Mapping[str, object]]]:
    """Successful data_query calls as (arguments, result data)."""

    found = []
    for call, block in turn.evidence:
        if call.name != "data_query" or block is None or block.is_error:
            continue
        data = block.output.get("data")
        if isinstance(data, Mapping):
            found.append((call.arguments, data))
    return found


def _saved_rows(turn: _Turn) -> set[int]:
    return {
        int(str(data["saved"]["rows"]))  # type: ignore[index]
        for _, data in _results(turn)
        if isinstance(data.get("saved"), Mapping)
    }


def _errors(turn: _Turn) -> list[str]:
    """The error code of each refused data_query call, in order."""

    codes = []
    for call, block in turn.evidence:
        if call.name == "data_query" and block is not None and block.is_error:
            error = block.output.get("error")
            codes.append(
                str(error.get("code")) if isinstance(error, Mapping) else "error"
            )
    return codes


def _routes(turn: _Turn) -> list[str]:
    """Each successful data_query call as route/output, with +save when it kept."""

    routes = []
    for args, _ in _results(turn):
        # Evidence holds the call as executed: source_id in place of the name.
        source = args.get("source_id")
        route = (
            "scratchpad"
            if source == SCRATCHPAD_SOURCE_ID
            else "source" if source else "inputs" if args.get("inputs") else "path"
        )
        route += f"/{args.get('output', 'rows')}"
        routes.append(route + ("+save" if "save_as" in args else ""))
    return routes


def _assert_kept(turn: _Turn, orders: int) -> None:
    """Asked to keep a set, the model saved at least its rows (a count is not it)."""

    assert max(_saved_rows(turn), default=0) >= orders, [
        call.arguments for call, _ in turn.evidence
    ]


@asynccontextmanager
async def _agent(tmp_path: Path) -> AsyncIterator[Agent]:
    model_id = os.environ.get(_MODEL_ID, _DEFAULT_MODEL_ID)
    profile, provider = live_provider(
        model_id, api_key=lambda: _api_key(model_id), max_output_tokens=2_048
    )
    try:
        agent = await Agent.create(
            "live-scratchpad",
            root=tmp_path / "home",
            model=provider,
            model_profile=profile,
            limits=LoopLimits(max_estimated_cost_usd=cost_cap(_cost_limit(), model_id)),
            workspace=workspace_for(tmp_path / "home"),
        )
        try:
            yield agent
        finally:
            await agent.close()
    finally:
        await provider.close()


def _sqlite(path: Path, create: str, rows: Sequence[tuple[object, ...]]) -> Path:
    with sqlite3.connect(path) as connection:
        connection.execute(create)
        marks = ", ".join("?" * len(rows[0]))
        table = create.split()[2]
        connection.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)
    return path


@asynccontextmanager
async def _shop(tmp_path: Path) -> AsyncIterator[tuple[Agent, Path]]:
    """An agent with the Shop database of 300 November orders attached."""

    database = _sqlite(
        tmp_path / "shop.sqlite",
        "CREATE TABLE orders (id INTEGER PRIMARY KEY, region TEXT, "
        "amount INTEGER, ordered_on TEXT)",
        _ORDERS,
    )
    async with _agent(tmp_path) as agent:
        await agent.attach(SQLiteSource(database, name="Shop"))
        yield agent, database


async def _turn(
    agent: Agent,
    message: str,
    stage: str,
    record_property: Callable[[str, object], None],
    conversation_id: str | None = None,
) -> _Turn:
    result = await agent.run(message, conversation_id=conversation_id)
    record_property(f"{stage}_exit", f"{result.kind.value}:{result.reason}")
    # A long LoopExit repr is cut short in reports; lead with what ended it.
    assert result.kind is LoopExitKind.COMPLETED, (
        result.kind.value,
        result.reason,
        result.usage.input_tokens,
        result.final_text,
    )
    turn = _Turn(
        result.conversation_id,
        result.final_text or "",
        await agent.tool_evidence(result.run_id),
    )
    record_property(f"{stage}_tools", [call.name for call, _ in turn.evidence])
    record_property(f"{stage}_saved_rows", sorted(_saved_rows(turn)))
    record_property(f"{stage}_routes", _routes(turn))
    record_property(f"{stage}_errors", _errors(turn))
    record_property(f"{stage}_input_tokens", result.usage.input_tokens)
    return turn


async def _keep_then_ask(
    agent: Agent,
    database: Path,
    keep: str,
    ask: str,
    record_property: Callable[[str, object], None],
) -> tuple[_Turn, _Turn]:
    """Turn 1 keeps a set; one more order lands; turn 2 asks in the same chat."""

    kept = await _turn(agent, keep, "keep", record_property)
    with sqlite3.connect(database) as connection:
        connection.execute("INSERT INTO orders VALUES (?, ?, ?, ?)", _LATE_ORDER)
    asked = await _turn(agent, ask, "ask", record_property, kept.conversation_id)
    return kept, asked


def _totals(orders: Sequence[tuple[int, str, int, str]]) -> dict[str, int]:
    return {
        region: sum(amount for _, name, amount, _ in orders if name == region)
        for region in _REGIONS
    }


@pytest.mark.parametrize("phrasing", range(len(_KEEP)))
async def test_live_model_answers_from_the_set_it_kept(
    tmp_path: Path, phrasing: int, record_property: Callable[[str, object], None]
) -> None:
    async with _shop(tmp_path) as (agent, database):
        kept, asked = await _keep_then_ask(
            agent,
            database,
            _KEEP[phrasing],
            "Using the orders you kept, what is the total amount for each region?",
            record_property,
        )

    _assert_kept(kept, len(_ORDERS))
    assert _mentions(kept.answer, len(_ORDERS)), kept.answer
    # The late order is north, so only the kept set gives north this total.
    for region, total in _totals(_ORDERS).items():
        assert _mentions(asked.answer, total), (region, total, asked.answer)


@pytest.mark.parametrize("phrasing", range(len(_KEEP)))
async def test_live_model_reads_the_source_when_asked_about_now(
    tmp_path: Path, phrasing: int, record_property: Callable[[str, object], None]
) -> None:
    async with _shop(tmp_path) as (agent, database):
        kept, asked = await _keep_then_ask(
            agent,
            database,
            _KEEP[phrasing],
            "How many November 2026 orders does Shop have right now?",
            record_property,
        )

    _assert_kept(kept, len(_ORDERS))
    assert _mentions(asked.answer, len(_ORDERS) + 1), asked.answer


@pytest.mark.parametrize("phrasing", range(len(_KEEP_NORTH)))
async def test_live_model_exports_the_set_it_kept(
    tmp_path: Path, phrasing: int, record_property: Callable[[str, object], None]
) -> None:
    async with _shop(tmp_path) as (agent, database):
        kept, asked = await _keep_then_ask(
            agent,
            database,
            _KEEP_NORTH[phrasing],
            "Export the orders you set aside as a CSV file, one row per order "
            "with its id.",
            record_property,
        )
        refs = await agent.list_artifacts(limit=100)
        exported = [
            _order_ids((await agent.read_artifact(ref.artifact_id)).content)
            for ref in refs
            if ref.filename.casefold().endswith(".csv")
        ]

    expected = {number for number, region, *_ in _ORDERS if region in {"north", "east"}}
    _assert_kept(kept, len(expected))
    assert _mentions(kept.answer, len(expected)), kept.answer
    # The late order is north; an export that includes it read the source.
    assert expected in exported, ([ref.filename for ref in refs], asked.answer)


async def test_live_model_answers_a_one_off_question(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    """A plain question needs no kept table; whether one was made is a rate."""

    async with _shop(tmp_path) as (agent, _):
        plain = await _turn(
            agent,
            "What is the total amount of the west region's orders in Shop?",
            "plain",
            record_property,
        )
    assert _mentions(plain.answer, _totals(_ORDERS)["west"]), plain.answer


def _net_by_region() -> dict[str, int]:
    region = {number: name for number, _, name in _CUSTOMERS}
    customer = {number: owner for number, owner, *_ in _MANY_ORDERS}
    net = dict.fromkeys(_REGIONS, 0)
    for _, owner, amount, _ in _MANY_ORDERS:
        net[region[owner]] += amount
    for order, refund in _REFUNDS:
        net[region[customer[order]]] -= refund
    return net


@pytest.mark.parametrize("phrasing", range(len(_NET_QUESTIONS)))
async def test_live_model_compares_many_sources(
    tmp_path: Path, phrasing: int, record_property: Callable[[str, object], None]
) -> None:
    shop = _sqlite(
        tmp_path / "shop.sqlite",
        "CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, "
        "amount INTEGER, ordered_on TEXT)",
        _MANY_ORDERS,
    )
    crm = _sqlite(
        tmp_path / "crm.sqlite",
        "CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, region TEXT)",
        _CUSTOMERS,
    )
    returns = tmp_path / "returns"
    returns.mkdir()
    for week in range(3):
        rows = _REFUNDS[week::3]
        (returns / f"refunds_week_{week + 1}.csv").write_text(
            "order_id,refund\n" + "".join(f"{o},{r}\n" for o, r in rows),
            encoding="utf-8",
        )
    async with _agent(tmp_path) as agent:
        await agent.attach(SQLiteSource(shop, name="Shop"))
        await agent.attach(SQLiteSource(crm, name="CRM"))
        await agent.attach(FolderSource(returns, name="Returns"))
        answer = await _turn(agent, _NET_QUESTIONS[phrasing], "net", record_property)

    for region, total in _net_by_region().items():
        assert _mentions(answer.answer, total), (region, total, answer.answer)
