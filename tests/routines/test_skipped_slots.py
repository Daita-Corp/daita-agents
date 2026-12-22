"""Scheduled times that did not run are shown wherever routines are inspected."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from daita import Agent, IntervalSchedule, RoutineIntent
from daita.llm.models import FinishReason, ModelResponse, ModelUsage
from daita.llm.pricing import CostEstimate
from daita.llm.providers.mock import MockModelProvider
from daita.routines.capabilities import routine_inspection_projection
from daita.tui.screens.routines import render_routine_details
from daita.work_board import WorkColumn
from tests.support.workspace import workspace_for

pytestmark = pytest.mark.integration

NOW = datetime(2026, 8, 28, 12, tzinfo=UTC)


async def test_slots_missed_while_the_host_was_down_are_shown(tmp_path: Path) -> None:
    clock = [NOW]
    provider = MockModelProvider(
        (
            ModelResponse(
                finish_reason=FinishReason.STOP,
                text="The value is 7.",
                usage=ModelUsage(
                    input_tokens=40,
                    output_tokens=8,
                    cost_estimate=CostEstimate.complete(Decimal("0")),
                ),
            ),
        ),
        provider_id="mock:skipped",
        complete_pricing=True,
    )
    options: dict[str, Any] = {
        "root": tmp_path,
        "workspace": workspace_for(tmp_path),
        "clock": lambda: clock[0],
    }
    agent = await Agent.create("atlas", **options)
    try:
        created = await agent.create_routine(
            RoutineIntent(
                title="Hourly value",
                prompt="Report the value.",
                schedule=IntervalSchedule(3_600, NOW + timedelta(hours=1)),
            )
        )
    finally:
        await agent.close()

    # Down across 13:00, 14:00 and 15:00: the last still runs, late.
    clock[0] = NOW + timedelta(hours=3, minutes=30)
    agent = await Agent.open(
        "atlas", **options, model=provider, model_profile=provider.model_profile
    )
    try:
        async with asyncio.timeout(30):
            while True:
                inspection = await agent.inspect_routine(created.routine_id)
                assert inspection is not None
                if inspection.routine.last_occurrence_id is not None:
                    break
                await asyncio.sleep(0.01)

        routine = routine_inspection_projection(inspection)["routine"]
        assert isinstance(routine, dict)
        assert (routine["missed_slots"], routine["overlapped_slots"]) == (2, 0)
        slots = [item["scheduled_for"] for item in routine["recent_skipped_slots"]]
        assert slots == [(NOW + timedelta(hours=hours)).isoformat() for hours in (2, 1)]
        details = render_routine_details(inspection)
        assert all(slot in details for slot in slots)

        (card,) = (await agent.work_board()).columns[WorkColumn.SCHEDULED]
        assert "2 missed" in card.summary
        assert sum(item.skipped_routines for item in agent.background_status()) == 1

        # Changing the routine keeps its history.
        revised = await agent.update_routine(
            created.routine_id,
            RoutineIntent(
                title="Hourly value, renamed",
                prompt="Report the value.",
                schedule=IntervalSchedule(3_600, NOW + timedelta(hours=1)),
            ),
            expected_revision=inspection.routine.revision,
        )
        assert revised.recent_skips == inspection.routine.recent_skips
        assert revised.missed_slots == 2

        # The health count is about the last week, not all time.
        clock[0] += timedelta(days=8)
        assert sum(item.skipped_routines for item in agent.background_status()) == 0
    finally:
        await agent.close()
