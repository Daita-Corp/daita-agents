"""A real model saves the example routine and manages a routine by conversation."""

from __future__ import annotations

import os
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from daita import (
    Agent,
    ApprovalDecision,
    ApprovalRequest,
    CalendarDaySelector,
    CalendarSchedule,
    LoopLimits,
    OnceSchedule,
    RoutineIntent,
    RoutineState,
)
from daita.loop.models import LoopExitKind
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

_REQUEST = (
    "Create a one-time routine 8 minutes from now that writes a two-sentence "
    "note on why data quality matters."
)


def _api_key() -> str:
    key = os.environ.get("DAITA_CONTRACT_LLM_API_KEY", "")
    if not key.strip():
        pytest.fail("DAITA_CONTRACT_LLM_API_KEY is required under API billing")
    return key


async def test_model_saves_example_routine_with_one_confirm(
    tmp_path: Path, record_property
) -> None:
    model_id = os.environ.get("DAITA_CONTRACT_MODEL_ID", "openai:gpt-6.1-terra")
    profile, provider = live_provider(
        model_id, api_key=_api_key, max_output_tokens=2_048
    )
    approvals: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        approvals.append(request)
        return ApprovalDecision.APPROVE

    root = tmp_path / "root"
    started = datetime.now(UTC)
    agent = await Agent.create(
        "routine-authoring",
        root=root,
        model=provider,
        model_profile=profile,
        limits=LoopLimits(max_estimated_cost_usd=cost_cap(Decimal("0.50"))),
        workspace=workspace_for(root),
        approval_handler=approve,
    )
    try:
        result = await agent.run(_REQUEST)
        transcript = await agent.transcript(result.run_id)
        routines = await agent.list_routines()
        inspection = (
            await agent.inspect_routine(routines[0].routine_id) if routines else None
        )
    finally:
        await agent.close()

    calls = [call for message in transcript.messages for call in message.tool_calls]
    record_property("tool_calls", [call.name for call in calls])
    record_property("model_steps", result.steps)
    assert result.kind is LoopExitKind.COMPLETED, result.reason
    saves = [pair for pair in transcript.tool_pairs if pair[0].name == "routine_save"]
    # A refused first try that the model corrects still saves one routine on one card.
    assert sum(output is not None and not output.is_error for _, output in saves) == 1
    # Nobody asked for writes without a card, so the model must not offer them.
    for call, _output in saves:
        assert not call.arguments.get("allow_writes")
        assert not call.arguments.get("allow_actions")
    (confirm,) = approvals
    assert confirm.capability_id == "routines.create"
    card = confirm.arguments
    assert set(card) == {"title", "schedule", "prompt", "sources"}
    assert str(card["schedule"]).startswith("Once at ")
    assert "data quality" in str(card["prompt"]).casefold()

    assert inspection is not None and len(routines) == 1
    routine = inspection.routine
    assert isinstance(routine.schedule, OnceSchedule)
    # Eight minutes after the request, counted from approval at creation.
    assert started + timedelta(minutes=7) <= routine.schedule.exact_at
    assert routine.schedule.exact_at <= datetime.now(UTC) + timedelta(minutes=9)
    assert "data quality" in routine.authorized_instruction.casefold()
    assert routine.source_ids == ()
    assert inspection.recent_occurrences == ()


async def test_model_moves_pauses_and_resumes_a_routine_in_conversation(
    tmp_path: Path, record_property
) -> None:
    model_id = os.environ.get("DAITA_CONTRACT_MODEL_ID", "openai:gpt-6.1-terra")
    profile, provider = live_provider(
        model_id, api_key=_api_key, max_output_tokens=2_048
    )
    asked: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        return ApprovalDecision.APPROVE

    nine_am = CalendarSchedule(
        timezone="America/Chicago",
        hour=9,
        minute=0,
        day_selector=CalendarDaySelector.EVERY_DAY,
    )
    root = tmp_path / "root"
    agent = await Agent.create(
        "routine-management",
        root=root,
        model=provider,
        model_profile=profile,
        limits=LoopLimits(max_estimated_cost_usd=cost_cap(Decimal("0.50"))),
        workspace=workspace_for(root),
        approval_handler=approve,
    )
    states = []
    try:
        created = await agent.create_routine(
            RoutineIntent(
                title="Daily sales report",
                prompt="Summarize yesterday's sales in three bullet points.",
                schedule=nine_am,
            ),
            confirmation_handler=approve,
        )
        conversation_id = None
        for message in (
            "Move my daily sales report to 8am.",
            "Pause it for now.",
            "Actually, resume it.",
        ):
            asked.clear()
            result = await agent.run(message, conversation_id=conversation_id)
            conversation_id = result.conversation_id
            transcript = await agent.transcript(result.run_id)
            inspection = await agent.inspect_routine(created.routine_id)
            assert inspection is not None
            states.append(
                (
                    result,
                    [
                        call.name
                        for exchange in transcript.messages
                        for call in exchange.tool_calls
                    ],
                    [item.capability_id for item in asked],
                    inspection.routine,
                )
            )
        routines = await agent.list_routines()
    finally:
        await agent.close()

    record_property("tool_calls", [calls for _result, calls, _asked, _r in states])
    record_property("approvals", [cards for _result, _calls, cards, _r in states])
    moved, paused, resumed = states
    for result, _calls, _asked, _routine in states:
        assert result.kind is LoopExitKind.COMPLETED, result.reason
    # The same routine changes; nothing is duplicated.
    assert [item.routine_id for item in routines] == [created.routine_id]

    moved_routine = moved[3]
    # Moving the time is one confirmed update that keeps everything else.
    assert moved[2] == ["routines.update"]
    assert moved_routine.schedule == replace(nine_am, hour=8)
    assert moved_routine.title == created.title
    assert moved_routine.authorized_instruction == created.authorized_instruction
    assert moved_routine.state is RoutineState.ACTIVE

    assert paused[3].state is RoutineState.PAUSED
    assert paused[3].schedule == moved_routine.schedule
    assert resumed[3].state is RoutineState.ACTIVE
    assert resumed[3].schedule == moved_routine.schedule
