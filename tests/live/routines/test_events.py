"""A real model turns "when this happens" into a trigger, which then starts a run.

Opt in with ``DAITA_RUN_CONTRACT_QUALIFICATION=1``. The database is a local file.
What a check may read and which events count is tested without a model in
``tests/routines/test_events.py``.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from daita import (
    Agent,
    ApprovalDecision,
    ApprovalRequest,
    LoopLimits,
    RoutineState,
    SQLiteSource,
)
from daita._json import canonical_json
from daita.loop.models import LoopExitKind
from daita.routines.models import EventSchedule, RoutineSlotKind
from tests.live.routines.test_contract_authoring import _api_key
from tests.support.host import bounded
from tests.support.live_billing import cost_cap, live_provider
from tests.support.workspace import workspace_for

pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.requires_llm,
    pytest.mark.skipif(
        os.environ.get("DAITA_RUN_CONTRACT_QUALIFICATION") != "1",
        reason="requires explicit bounded routine authoring authorization",
    ),
]


class _Clock:
    """Real time, moved forward so a test need not wait for a check."""

    ahead = timedelta(0)

    def __call__(self) -> datetime:
        return datetime.now(UTC) + self.ahead


@pytest.mark.parametrize(
    ("request_text", "happens", "once", "expected"),
    (
        pytest.param(
            "Whenever a new order comes in, tell me the customer's name and the "
            "order total.",
            "INSERT INTO orders VALUES (3, 'Grace Hopper', 742.5)",
            False,
            "Hopper",
            id="each-new-row",
        ),
        pytest.param(
            "The import called nightly is still running. Tell me when it's done.",
            "UPDATE imports SET status = 'done' WHERE name = 'nightly'",
            True,
            "nightly",
            id="one-time-wait",
        ),
    ),
)
async def test_live_plain_words_become_a_trigger_that_starts_a_run(
    tmp_path: Path,
    record_property: Callable[[str, object], None],
    request_text: str,
    happens: str,
    once: bool,
    expected: str,
) -> None:
    profile, provider = live_provider(
        os.environ.get("DAITA_CONTRACT_MODEL_ID", "openai:gpt-6.1-terra"),
        api_key=_api_key,
        max_output_tokens=2_048,
    )
    database = tmp_path / "shop.sqlite"
    with sqlite3.connect(database) as connection:
        connection.executescript(
            "CREATE TABLE orders (id INTEGER PRIMARY KEY, customer TEXT, total REAL);"
            "INSERT INTO orders VALUES (1, 'Ada Lovelace', 20), (2, 'Alan Turing', 35);"
            "CREATE TABLE imports (name TEXT PRIMARY KEY, status TEXT);"
            "INSERT INTO imports VALUES ('nightly', 'running');"
        )
    cards: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        cards.append(request)
        return ApprovalDecision.APPROVE

    clock = _Clock()
    root = tmp_path / "root"
    agent = await Agent.create(
        "routine-events",
        root=root,
        model=provider,
        model_profile=profile,
        limits=LoopLimits(max_estimated_cost_usd=cost_cap(Decimal("0.50"))),
        workspace=workspace_for(root),
        approval_handler=approve,
        clock=clock,
    )
    try:
        await agent.attach(SQLiteSource(path=database, name="Shop"))
        result = await agent.run(request_text)
        record_property("setup", result.final_text)
        record_property("cards", [canonical_json(card.arguments) for card in cards])
        assert result.kind is LoopExitKind.COMPLETED, result.reason
        (listed,) = await agent.list_routines()
        saved = await agent.inspect_routine(listed.routine_id)
        assert saved is not None
        schedule = saved.routine.schedule
        assert isinstance(schedule, EventSchedule)
        assert schedule.once is once
        assert saved.routine.grants == ()

        async def step() -> None:
            clock.ahead += timedelta(seconds=schedule.interval_seconds + 1)
            agent._embedded._routine_supervisor.wake()

        # What was there already starts nothing.
        await step()

        async def checked() -> bool:
            found = await agent.inspect_routine(listed.routine_id)
            assert found is not None and found.routine.check is not None
            return found.routine.check.checked_at != saved.routine.created_at

        await bounded(checked, timeout=60)
        with sqlite3.connect(database) as connection:
            connection.execute(happens)
        await step()

        async def ended() -> object:
            found = await agent.inspect_routine(listed.routine_id)
            assert found is not None
            return (
                found
                if found.recent_occurrences
                and found.routine.active_occurrence_id is None
                else None
            )

        after = await bounded(ended, timeout=5 * 60, interval=0.5)
        (occurrence,) = after.recent_occurrences
        assert occurrence.slot_kind is RoutineSlotKind.EVENT
        (delivery,) = await agent.list_deliveries()
        inspected = await agent.inspect_delivery(delivery.delivery_id)
        record_property("delivered", repr(inspected))
        assert expected.casefold() in repr(inspected).casefold()
        if once:
            assert after.routine.state is RoutineState.COMPLETED
    finally:
        await agent.close()
