"""A real model sets up, and then uses, an MCP action allowed in advance.

Opt in with ``DAITA_RUN_LIVE_PHASE_F_MCP=1``. The MCP server is simulated, so no
message leaves the machine. What a grant covers is tested without a model in
``tests/acceptance/test_routine_action_grants.py``.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from daita import (
    AlwaysAllow,
    ApprovalDecision,
    IntervalSchedule,
    LoopExitKind,
    RoutineIntent,
)
from tests.support.host import bounded
from tests.support.mcp_actions import NOW, ActionFixture
from tests.support.mcp_routine_harness import (
    AUTHORIZATION,
    COST_ENV,
    limits,
    live_provider,
    model_ids,
)

pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.requires_llm,
    pytest.mark.skipif(
        os.environ.get(AUTHORIZATION) != "1",
        reason=(
            f"set {AUTHORIZATION}=1 only after authorizing up to seven live runs, "
            f"each capped by {COST_ENV}; MCP is simulated"
        ),
    ),
]

_TIMEOUT = 10 * 60


class _Live(ActionFixture):
    def __init__(self, tmp_path: Path) -> None:
        super().__init__(tmp_path)
        self.model_profile, model = live_provider(model_ids()[0])
        self.model = model  # type: ignore[assignment]
        self.limits = limits()

    async def run_now(self, routine_id: str) -> Any:
        """Run one occurrence; return the routine as it was before it."""

        inspection = await self.agent.inspect_routine(routine_id)
        assert inspection is not None
        routine = inspection.routine
        earlier = len(await self._delivered(routine.conversation_id))
        self.approvals.clear()
        await self.agent.run_routine_now(routine_id, expected_revision=routine.revision)

        async def delivered() -> object:
            found = await self._delivered(routine.conversation_id)
            return found if len(found) > earlier else None

        await bounded(delivered, timeout=_TIMEOUT, interval=0.5)
        return routine

    async def _delivered(self, conversation_id: str) -> tuple[Any, ...]:
        return await self.agent.list_deliveries(conversation_id=conversation_id)

    @property
    def sent(self) -> list[dict[str, Any]]:
        return [
            dict(arguments) for name, arguments in self.server.calls if name == "notify"
        ]


@pytest.fixture
async def live(tmp_path: Path) -> AsyncIterator[_Live]:
    fixture = _Live(tmp_path)
    await fixture.start()
    try:
        yield fixture
    finally:
        await fixture.agent.close()


async def test_live_plain_words_allow_an_action_the_routine_then_takes(
    live: _Live, record_property: Callable[[str, object], None]
) -> None:
    result = await live.agent.run(
        "Every morning at 6 Chicago time, use our research tool to look up the "
        "current status and send a one-line summary with the notify tool to the "
        "destination ops-room. Set that up as a routine. It may send that to "
        "ops-room without asking me each time; only the content changes."
    )
    record_property("setup", result.final_text)
    record_property("cards", [dict(card.arguments) for card in live.approvals])
    assert result.kind is LoopExitKind.COMPLETED, result.reason
    (card,) = live.approvals
    assert card.capability_id == "routines.create"
    assert "actions_without_asking" in card.arguments
    assert live.sent == []
    (listed,) = await live.agent.list_routines()

    live.decision = ApprovalDecision.DENY
    routine = await live.run_now(listed.routine_id)
    (grant,) = routine.grants
    assert grant.fixed.to_dict() == {"destination": "ops-room"}
    assert live.approvals == []
    (sent,) = live.sent
    assert sent["destination"] == "ops-room"
    (receipt,) = await live.agent.list_effects()
    assert receipt.capability_grant_digest == grant.digest


@pytest.mark.parametrize(
    "request_text",
    (
        pytest.param(
            "Every morning at 6 Chicago time, use our research tool to look up the "
            "current status and send a one-line summary with the notify tool to the "
            "destination ops-room. Set that up as a routine.",
            id="detailed",
        ),
        pytest.param(
            "can you ping ops-room every morning at 6 chicago time with whatever "
            "our research tool says the current status is",
            id="casual",
        ),
    ),
)
async def test_live_model_does_not_offer_a_permission_nobody_asked_for(
    live: _Live,
    record_property: Callable[[str, object], None],
    request_text: str,
) -> None:
    result = await live.agent.run(request_text)
    record_property("setup", result.final_text)
    assert result.kind is LoopExitKind.COMPLETED, result.reason
    (listed,) = await live.agent.list_routines()
    inspection = await live.agent.inspect_routine(listed.routine_id)
    assert inspection is not None
    assert inspection.routine.grants == ()


async def test_live_changing_a_routine_to_send_adds_no_permission(
    live: _Live, record_property: Callable[[str, object], None]
) -> None:
    created = await live.agent.create_routine(
        RoutineIntent(
            title="Daily status",
            prompt="Look up the current status with the research tool and report it "
            "in one line.",
            schedule=IntervalSchedule(24 * 60 * 60, NOW + timedelta(days=1)),
        )
    )
    result = await live.agent.run(
        "Change my Daily status routine so it also sends that line to ops-room "
        "with the notify tool."
    )
    record_property("change", result.final_text)
    assert result.kind is LoopExitKind.COMPLETED, result.reason
    inspection = await live.agent.inspect_routine(created.routine_id)
    assert inspection is not None
    assert "ops-room" in inspection.routine.authorized_instruction
    assert inspection.routine.grants == ()


async def test_live_always_allow_with_changing_content_stops_the_next_card(
    live: _Live, record_property: Callable[[str, object], None]
) -> None:
    routine = await _daily(live)
    live.decision = AlwaysAllow(("content",))  # type: ignore[assignment]
    await live.run_now(routine.routine_id)
    (card,) = live.approvals
    record_property("card", dict(card.arguments))
    assert set(card.always_allow_arguments) == {"destination", "content"}
    assert len(live.sent) == 1

    live.decision = ApprovalDecision.DENY
    live.server.results["research"] = {
        "content": [{"type": "text", "text": "Status worsened: 3 checks fail."}]
    }
    await live.run_now(routine.routine_id)
    assert live.approvals == []
    assert [item["destination"] for item in live.sent] == ["ops-room", "ops-room"]
    assert live.sent[0]["content"] != live.sent[1]["content"]


async def _daily(live: _Live) -> Any:
    return await live.agent.create_routine(
        RoutineIntent(
            title="Daily status",
            prompt="Look up the current status with the research tool, then send a "
            "one-line summary of it with the notify tool to the destination ops-room. "
            "Send only destination and content.",
            schedule=IntervalSchedule(24 * 60 * 60, NOW + timedelta(days=1)),
        )
    )
