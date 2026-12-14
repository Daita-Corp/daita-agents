"""Authorized live-model reads from MySQL 8.4 and MariaDB 11 stand-ins.

Questions a person asks of a MySQL database: a join across two databases, a
month grouping, a case-insensitive name match, a top three, a CSV export, a
kept set that outlives a change, and a join with files. Each answer is checked
against numbers computed here, never against wording. Start
``tests/fixtures/mysql/compose.yaml``, set ``DAITA_RUN_MYSQL_FIXTURE=1`` and
``DAITA_RUN_LIVE_MYSQL_READS=1``; refused reads are recorded, not failed.
"""

from __future__ import annotations

import csv
import io
import os
import re
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import pytest

from daita import Agent, FolderSource, LoopLimits
from daita.loop.models import LoopExitKind
from daita.security import EnvironmentSecretProvider, SecretReference
from daita.sources.types.mysql.mysql import MySQLSource
from tests.support import mysql_live
from tests.support.live_billing import cost_cap, live_provider
from tests.support.workspace import workspace_for

_AUTHORIZATION = "DAITA_RUN_LIVE_MYSQL_READS"
_MODEL_ID = "DAITA_MYSQL_READS_LIVE_MODEL_ID"
_MODEL_KEY = "DAITA_MYSQL_READS_LIVE_LLM_API_KEY"
_MAX_COST = "DAITA_MYSQL_READS_LIVE_MAX_COST_USD"
_DEFAULT_MODEL_ID = "openai:gpt-6.1-terra"
_PASSWORD_VARIABLE = "DAITA_MYSQL_READS_PASSWORD"
_PASSWORD = "mysql_reads_reader_password"

pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.integration,
    pytest.mark.requires_llm,
    pytest.mark.requires_db,
    pytest.mark.skipif(
        os.environ.get(_AUTHORIZATION) != "1",
        reason=(
            f"set {_AUTHORIZATION}=1 only after explicitly authorizing up to 16 "
            f"live Agent.run interactions, each capped by {_MAX_COST}"
        ),
    ),
]

_REGIONS = ("north", "east", "south", "west")
_NAMES = {
    1: "Marta Quill",
    2: "Oren Vale",
    3: "Priya Nand",
    10: "Ann Smith",
    11: "Bo SMITHERS",
    12: "Cy Goldsmith",
    13: "Di smithson",
}
_CUSTOMERS = tuple(
    (number, _NAMES.get(number, f"Customer {number}"), _REGIONS[number % 4])
    for number in range(1, 201)
)
_STATUSES = ("paid", "paid", "paid", "refunded", "pending")
# (id, customer_id, amount, status, ordered_at): 200 orders a month, then three
# large paid orders for the top customers and 40 more in October.
_ORDERS = (
    *(
        (
            number,
            1 + (number * 7) % 200,
            10 + (number * 37) % 190,
            _STATUSES[number % 5],
            f"2026-{1 + number % 12:02d}-{1 + number % 28:02d} {number % 24:02d}:00:00",
        )
        for number in range(1, 2_401)
    ),
    (2_401, 1, 5_000, "paid", "2026-05-04 10:00:00"),
    (2_402, 2, 4_000, "paid", "2026-05-05 10:00:00"),
    (2_403, 3, 3_000, "paid", "2026-05-06 10:00:00"),
    *(
        (number, 20 + number % 100, 15, "pending", "2026-10-15 09:00:00")
        for number in range(2_404, 2_444)
    ),
)
# Lands after a set is kept: paid, in March, so only a kept set leaves it out.
_LATE_ORDER = (2_444, 7, 9_000, "paid", "2026-03-20 12:00:00")
# Refunds keyed by order id, in files: every paid March order with an even id.
_REFUNDS = tuple(
    (number, amount // 4)
    for number, _, amount, status, ordered_at in _ORDERS
    if status == "paid" and ordered_at.startswith("2026-03") and number % 2 == 0
)


def _region(customer: int) -> str:
    return _CUSTOMERS[customer - 1][2]


def _paid_march() -> list[tuple[Any, ...]]:
    return [row for row in _ORDERS if row[3] == "paid" and row[4].startswith("2026-03")]


@dataclass(frozen=True)
class _Store:
    port: int
    admin: Any
    shop: str
    crm: str
    reader: str


@pytest.fixture(params=sorted(mysql_live.SERVERS))
async def store(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[_Store]:
    """Shop and CRM databases, and an account that may only read them."""

    if not mysql_live.enabled():
        pytest.skip("set DAITA_RUN_MYSQL_FIXTURE=1 with the MySQL stand-ins")
    monkeypatch.setenv(_PASSWORD_VARIABLE, _PASSWORD)
    # Names of its own, so tests can run side by side on one server.
    suffix = uuid.uuid4().hex[:8]
    shop, crm, reader = (f"daita_{name}_{suffix}" for name in ("shop", "crm", "r"))
    admin = await mysql_live.admin_connection(request.param)
    reset = (
        f"DROP DATABASE IF EXISTS {shop}",
        f"DROP DATABASE IF EXISTS {crm}",
        f"DROP USER IF EXISTS '{reader}'@'%'",
    )
    try:
        for statement in (
            *reset,
            f"CREATE DATABASE {shop}",
            f"CREATE DATABASE {crm}",
            f"CREATE TABLE {crm}.customers (id INT PRIMARY KEY, "
            "name VARCHAR(64) NOT NULL, region VARCHAR(16) NOT NULL)",
            f"CREATE TABLE {shop}.orders (id INT PRIMARY KEY, "
            "customer_id INT NOT NULL, amount DECIMAL(10, 2) NOT NULL, "
            "status ENUM('paid', 'refunded', 'pending') NOT NULL, "
            "ordered_at DATETIME NOT NULL)",
            f"CREATE USER '{reader}'@'%' IDENTIFIED BY '{_PASSWORD}'",
            f"GRANT SELECT ON {shop}.* TO '{reader}'@'%'",
            f"GRANT SELECT ON {crm}.* TO '{reader}'@'%'",
        ):
            await admin.execute(statement)
        await _insert(admin, f"{crm}.customers", _CUSTOMERS)
        await _insert(admin, f"{shop}.orders", _ORDERS)
        yield _Store(mysql_live.server_port(request.param), admin, shop, crm, reader)
    finally:
        try:
            for statement in reset:
                await admin.execute(statement)
        finally:
            await admin.close()


async def _insert(admin: Any, table: str, rows: tuple[tuple[Any, ...], ...]) -> None:
    for start in range(0, len(rows), 500):
        values = ", ".join(
            "(" + ", ".join(repr(value) for value in row) + ")"
            for row in rows[start : start + 500]
        )
        await admin.execute(f"INSERT INTO {table} VALUES {values}")


def _cost_limit() -> Decimal:
    raw = os.environ.get(_MAX_COST, "0.50")
    try:
        value = Decimal(raw)
    except InvalidOperation:
        pytest.fail(f"{_MAX_COST} must be a finite positive decimal")
    if not value.is_finite() or value <= 0:
        pytest.fail(f"{_MAX_COST} must be a finite positive decimal")
    return value


def _api_key() -> str:
    for name in (_MODEL_KEY, "OPENAI_API_KEY"):
        value = os.environ.get(name)
        if value is not None and value.strip():
            return value
    pytest.fail(f"{_MODEL_KEY} or OPENAI_API_KEY must be set under API billing")


async def _agent(tmp_path: Path, store: _Store, *folders: Path) -> tuple[Agent, Any]:
    model_id = os.environ.get(_MODEL_ID, _DEFAULT_MODEL_ID)
    profile, provider = live_provider(
        model_id, api_key=_api_key, max_output_tokens=2_048
    )
    agent = await Agent.create(
        "live-mysql-reads",
        root=tmp_path / "home",
        workspace=workspace_for(tmp_path / "home"),
        model=provider,
        model_profile=profile,
        secret_provider=EnvironmentSecretProvider(),
        limits=LoopLimits(max_estimated_cost_usd=cost_cap(_cost_limit(), model_id)),
    )
    await agent.attach(
        MySQLSource(
            host="127.0.0.1",
            port=store.port,
            database=store.shop,
            username=store.reader,
            credential=SecretReference.environment(_PASSWORD_VARIABLE),
            schemas=(store.crm,),
            ssl_mode="disable",
            name="Shop",
        )
    )
    for folder in folders:
        await agent.attach(FolderSource(folder, name="Returns"))
    return agent, provider


async def _ask(
    agent: Agent,
    question: str,
    stage: str,
    record_property: Callable[[str, object], None],
    conversation_id: str | None = None,
) -> tuple[str, str]:
    """The answer and conversation; each refused read's code is recorded."""

    result = await agent.run(question, conversation_id=conversation_id)
    record_property(f"{stage}_exit", f"{result.kind.value}:{result.reason}")
    assert result.kind is LoopExitKind.COMPLETED, (result.reason, result.final_text)
    evidence = await agent.tool_evidence(result.run_id)
    record_property(f"{stage}_tools", [call.name for call, _ in evidence])
    record_property(
        f"{stage}_refusals",
        [
            str(error.get("code")) if isinstance(error, Mapping) else "error"
            for call, block in evidence
            if call.name == "data_query" and block is not None and block.is_error
            for error in (block.output.get("error"),)
        ],
    )
    return result.final_text or "", result.conversation_id


def _mentions(answer: str, number: int | Decimal) -> bool:
    """The number appears whole, with or without thousands separators."""

    whole = int(number)
    return any(
        re.search(rf"(?<![\d,]){re.escape(form)}(?!\d|,\d)", answer)
        for form in (f"{whole:,}", str(whole))
    )


async def _close(agent: Agent, provider: Any) -> None:
    try:
        await agent.close()
    finally:
        await provider.close()


async def test_live_model_joins_two_mysql_databases(
    tmp_path: Path, store: _Store, record_property: Callable[[str, object], None]
) -> None:
    expected = sum(row[2] for row in _paid_march() if _region(row[1]) == "west")
    agent, provider = await _agent(tmp_path, store)
    try:
        answer, _ = await _ask(
            agent,
            "What was the total amount of paid orders in March 2026 from customers "
            "in the west region? Customer regions are in the CRM database.",
            "join",
            record_property,
        )
    finally:
        await _close(agent, provider)
    assert _mentions(answer, expected), (expected, answer)


async def test_live_model_groups_orders_by_month(
    tmp_path: Path, store: _Store, record_property: Callable[[str, object], None]
) -> None:
    counts: dict[int, int] = {}
    for row in _ORDERS:
        month = int(row[4][5:7])
        counts[month] = counts.get(month, 0) + 1
    busiest = max(counts, key=lambda month: counts[month])
    assert sorted(counts.values())[-2] < counts[busiest]
    agent, provider = await _agent(tmp_path, store)
    try:
        answer, _ = await _ask(
            agent,
            "Which month of 2026 had the most orders, and how many orders was that?",
            "month",
            record_property,
        )
    finally:
        await _close(agent, provider)
    assert "october" in answer.casefold() and _mentions(answer, counts[busiest]), (
        counts[busiest],
        answer,
    )


async def test_live_model_matches_names_regardless_of_case(
    tmp_path: Path, store: _Store, record_property: Callable[[str, object], None]
) -> None:
    expected = sum("smith" in name.casefold() for _, name, _ in _CUSTOMERS)
    agent, provider = await _agent(tmp_path, store)
    try:
        answer, _ = await _ask(
            agent,
            "How many customers have 'smith' anywhere in their name, in any "
            "capitalisation?",
            "names",
            record_property,
        )
    finally:
        await _close(agent, provider)
    assert _mentions(answer, expected), (expected, answer)


async def test_live_model_names_the_top_three_customers(
    tmp_path: Path, store: _Store, record_property: Callable[[str, object], None]
) -> None:
    totals: dict[int, int] = {}
    for _, customer, amount, status, _ in _ORDERS:
        if status == "paid":
            totals[customer] = totals.get(customer, 0) + amount
    top = sorted(totals, key=lambda customer: -totals[customer])[:3]
    agent, provider = await _agent(tmp_path, store)
    try:
        answer, _ = await _ask(
            agent,
            "Who are our top three customers by total paid order amount? "
            "Give their names.",
            "top",
            record_property,
        )
    finally:
        await _close(agent, provider)
    for customer in top:
        assert _CUSTOMERS[customer - 1][1] in answer, (top, answer)


def _order_ids(content: bytes) -> set[int]:
    reader = csv.DictReader(io.StringIO(content.decode()))
    column = next(
        name for name in reader.fieldnames or () if name.casefold().endswith("id")
    )
    return {int(row[column]) for row in reader}


async def test_live_model_exports_mysql_rows_as_csv(
    tmp_path: Path, store: _Store, record_property: Callable[[str, object], None]
) -> None:
    expected = {row[0] for row in _paid_march()}
    agent, provider = await _agent(tmp_path, store)
    try:
        await _ask(
            agent,
            "Export every paid order from March 2026 as a CSV file, one row per "
            "order with its id.",
            "export",
            record_property,
        )
        exported = [
            _order_ids((await agent.read_artifact(ref.artifact_id)).content)
            for ref in await agent.list_artifacts(limit=100)
            if ref.filename.casefold().endswith(".csv")
        ]
    finally:
        await _close(agent, provider)
    assert expected in exported, exported


async def test_live_model_answers_from_a_set_kept_from_mysql(
    tmp_path: Path, store: _Store, record_property: Callable[[str, object], None]
) -> None:
    kept = _paid_march()
    agent, provider = await _agent(tmp_path, store)
    try:
        first, conversation = await _ask(
            agent,
            "Pull the paid orders from March 2026 and keep that exact set aside "
            "for this conversation; my next question should use it even if the "
            "database changes. How many orders are in it?",
            "keep",
            record_property,
        )
        await _insert(store.admin, f"{store.shop}.orders", (_LATE_ORDER,))
        second, _ = await _ask(
            agent,
            "What is the total amount of the orders you set aside?",
            "ask",
            record_property,
            conversation,
        )
    finally:
        await _close(agent, provider)
    assert _mentions(first, len(kept)), (len(kept), first)
    assert _mentions(second, sum(row[2] for row in kept)), second


async def test_live_model_nets_mysql_orders_against_files(
    tmp_path: Path, store: _Store, record_property: Callable[[str, object], None]
) -> None:
    returns = tmp_path / "returns"
    returns.mkdir()
    (returns / "refunds.csv").write_text(
        "order_id,refund\n" + "".join(f"{o},{r}\n" for o, r in _REFUNDS),
        encoding="utf-8",
    )
    refunded: Mapping[int, int] = dict(_REFUNDS)
    expected = sum(row[2] - refunded.get(row[0], 0) for row in _paid_march())
    agent, provider = await _agent(tmp_path, store, returns)
    try:
        answer, _ = await _ask(
            agent,
            "What was net revenue from paid orders in March 2026? Net is the "
            "order amounts in the Shop database minus the refunds in the Returns "
            "files, which are keyed by order id.",
            "net",
            record_property,
        )
    finally:
        await _close(agent, provider)
    assert _mentions(answer, expected), (expected, answer)
