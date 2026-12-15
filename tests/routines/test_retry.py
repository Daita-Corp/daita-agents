"""An occurrence whose run the model provider cut short is tried again."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from daita import Agent, IntervalSchedule, RoutineIntent
from daita.llm.errors import ModelProviderError, ProviderErrorCode
from daita.llm.models import ModelRequest, ModelResponse
from daita.routines.models import (
    MAX_ROUTINE_ATTEMPTS,
    RoutineOccurrence,
    RoutineOccurrenceDisposition,
    RoutineState,
    ScheduledRoutine,
)
from daita.work_board import WorkColumn
from tests.routines.test_run_scope import NOW, USAGE, _call, _Model, _stop
from tests.support.workspace import workspace_for

pytestmark = pytest.mark.integration

RETRYABLE = RoutineOccurrenceDisposition.RETRYABLE
COMPLETED = RoutineOccurrenceDisposition.COMPLETED
FAILED = RoutineOccurrenceDisposition.TERMINAL_FAILED
HOUR = timedelta(hours=1)


class _Clock:
    now = NOW

    def __call__(self) -> datetime:
        return self.now


class _Outage(_Model):
    """Plays its steps, then fails every call until the outage ends."""

    def __init__(self, clock: _Clock) -> None:
        super().__init__()
        self._clock = clock
        self.ends_at = NOW + timedelta(seconds=1)
        self.code = ProviderErrorCode.PROVIDER_UNAVAILABLE

    async def generate(self, request: ModelRequest) -> ModelResponse:
        if self.steps:
            return await super().generate(request)
        if self._clock.now < self.ends_at:
            raise ModelProviderError(self.code, provider_id=self.provider_id)
        return _stop("Reported.")


async def _start(
    tmp_path: Path, model: _Outage, clock: _Clock
) -> tuple[Agent, ScheduledRoutine]:
    """An hourly routine, and its first run started an hour ahead of its slot."""

    agent = await Agent.create(
        "retry",
        root=tmp_path,
        workspace=workspace_for(tmp_path),
        model=model,
        model_profile=model.model_profile,
        clock=clock,
    )
    routine = await agent.create_routine(
        RoutineIntent(
            title="Current values",
            prompt="Report the current values.",
            schedule=IntervalSchedule(3_600, NOW + HOUR),
        )
    )
    return agent, await agent.run_routine_now(
        routine.routine_id, expected_revision=routine.revision
    )


async def _until(
    agent: Agent,
    routine_id: str,
    reached: Callable[[RoutineOccurrence], bool],
) -> tuple[ScheduledRoutine, RoutineOccurrence]:
    async with asyncio.timeout(30):
        while True:
            inspection = await agent.inspect_routine(routine_id)
            assert inspection is not None
            for occurrence in inspection.recent_occurrences:
                if reached(occurrence):
                    # An inspection reads the routine before its occurrences.
                    current = await agent.inspect_routine(routine_id)
                    assert current is not None
                    return current.routine, occurrence
            await asyncio.sleep(0.01)


def _settled(occurrence: RoutineOccurrence) -> bool:
    return occurrence.disposition in {COMPLETED, FAILED}


def _waiting(occurrence: RoutineOccurrence) -> bool:
    return occurrence.disposition is RETRYABLE


def _advance(agent: Agent, clock: _Clock, to: datetime | None) -> None:
    assert to is not None
    clock.now = to
    agent._embedded._routine_supervisor.wake()


async def test_a_run_cut_short_once_completes_on_its_retry_after_a_reopen(
    tmp_path: Path,
) -> None:
    clock = _Clock()
    model = _Outage(clock)
    # A sub-run that only reads and refused calls change nothing: they may repeat.
    model.steps = [
        _call("wrong", "no_such_tool", {}),
        _call("toolbox", "toolbox_load", {"unknown": True}),
        _call("split", "delegate", {"goal": "Count the rows.", "context": ""}),
        _stop("There are three rows."),
    ]
    agent, routine = await _start(tmp_path, model, clock)
    try:
        _, waiting = await _until(agent, routine.routine_id, _waiting)
        assert waiting.retry_at is not None
        assert not await agent.list_deliveries(include_acknowledged=True)
        assert await agent.next_wake_at() == waiting.retry_at
        (card,) = (await agent.work_board()).columns[WorkColumn.RUNNING]
        assert (card.id, card.status) == (waiting.occurrence_id, RETRYABLE.value)

        await agent.close()
        agent = await Agent.open(
            "retry",
            root=tmp_path,
            workspace=workspace_for(tmp_path),
            model=model,
            model_profile=model.model_profile,
            clock=clock,
        )
        assert await agent.next_wake_at() == waiting.retry_at
        _advance(agent, clock, waiting.retry_at)
        settled, done = await _until(agent, routine.routine_id, _settled)

        assert (done.disposition, done.attempt_count) == (COMPLETED, 2)
        assert done.occurrence_id == waiting.occurrence_id
        assert done.terminal_run_id != waiting.terminal_run_id
        (delivery,) = await agent.list_deliveries(include_acknowledged=True)
        assert delivery.resulting_run_id == done.terminal_run_id
        assert (settled.consecutive_failures, settled.occurrence_count) == (0, 1)
        # What the first attempt and its sub-run used is counted once.
        assert done.charged_tokens == waiting.charged_tokens + USAGE.total_tokens
        assert settled.charged_tokens == done.charged_tokens
    finally:
        await agent.close()


async def test_an_outage_that_outlasts_every_attempt_fails_the_occurrence_once(
    tmp_path: Path,
) -> None:
    clock = _Clock()
    model = _Outage(clock)
    model.ends_at = NOW + HOUR
    agent, routine = await _start(tmp_path, model, clock)
    try:
        for attempt in range(1, MAX_ROUTINE_ATTEMPTS):

            def waits(item: RoutineOccurrence, attempt: int = attempt) -> bool:
                return _waiting(item) and item.attempt_count == attempt

            _, waiting = await _until(agent, routine.routine_id, waits)
            _advance(agent, clock, waiting.retry_at)
        settled, done = await _until(agent, routine.routine_id, _settled)
        assert (done.disposition, done.attempt_count) == (FAILED, MAX_ROUTINE_ATTEMPTS)
        assert len(await agent.list_deliveries(include_acknowledged=True)) == 1
        assert settled.consecutive_failures == 1
        # The retries cost no later slot.
        assert settled.next_due_at == NOW + HOUR
    finally:
        await agent.close()


_SAVE_FILE = _call("save", "file_write", {"name": "report.md", "content": "Ready."})


@pytest.mark.parametrize(
    "steps, code",
    [
        pytest.param([_SAVE_FILE], None, id="saved-file"),
        pytest.param(
            [
                _call("split", "delegate", {"goal": "Save it.", "context": ""}),
                _SAVE_FILE,
                _stop("Saved."),
            ],
            None,
            id="sub-run-saved-file",
        ),
        pytest.param([], ProviderErrorCode.AUTHENTICATION_ERROR, id="permanent"),
    ],
)
async def test_a_run_that_changed_something_or_cannot_recover_fails_at_once(
    tmp_path: Path, steps: list, code: ProviderErrorCode | None
) -> None:
    clock = _Clock()
    model = _Outage(clock)
    model.steps = list(steps)
    model.code = code or model.code
    agent, routine = await _start(tmp_path, model, clock)
    try:
        settled, done = await _until(
            agent, routine.routine_id, lambda item: _settled(item) or _waiting(item)
        )
        assert (done.disposition, done.attempt_count) == (FAILED, 1)
        assert not model.steps
        assert settled.consecutive_failures == 1
        assert len(await agent.list_deliveries(include_acknowledged=True)) == 1
        saved = await agent.list_artifacts()
        assert len(saved) == (1 if steps else 0)
    finally:
        await agent.close()


@pytest.mark.parametrize("change", ["pause", "disable", "edit"])
async def test_a_person_can_change_a_routine_whose_retry_waits(
    tmp_path: Path, change: str
) -> None:
    clock = _Clock()
    agent, routine = await _start(tmp_path, _Outage(clock), clock)
    try:
        current, waiting = await _until(agent, routine.routine_id, _waiting)
        if change == "edit":
            changed = await agent.update_routine(
                current.routine_id,
                RoutineIntent(
                    title="Current values",
                    prompt="Report the totals.",
                    schedule=IntervalSchedule(3_600, NOW + 2 * HOUR),
                ),
                expected_revision=current.revision,
            )
        else:
            changed = await getattr(agent, f"{change}_routine")(
                current.routine_id, expected_revision=current.revision
            )
        state, wake = {
            "pause": (RoutineState.PAUSED, None),
            "disable": (RoutineState.DISABLED, None),
            "edit": (RoutineState.ACTIVE, NOW + 2 * HOUR),
        }[change]
        settled, ended = await _until(agent, routine.routine_id, _settled)
        assert (changed.state, settled.state) == (state, state)
        assert settled.active_occurrence_id is None
        assert (ended.occurrence_id, ended.disposition) == (
            waiting.occurrence_id,
            FAILED,
        )
        assert ended.charged_tokens == settled.charged_tokens == waiting.charged_tokens
        assert settled.consecutive_failures == 1
        assert len(await agent.list_deliveries(include_acknowledged=True)) == 1
        assert await agent.next_wake_at() == wake
    finally:
        await agent.close()


async def test_run_now_starts_the_waiting_retry_without_its_delay(
    tmp_path: Path,
) -> None:
    clock = _Clock()
    model = _Outage(clock)
    agent, routine = await _start(tmp_path, model, clock)
    try:
        current, waiting = await _until(agent, routine.routine_id, _waiting)
        model.ends_at = clock.now
        await agent.run_routine_now(
            current.routine_id, expected_revision=current.revision
        )
        settled, done = await _until(agent, routine.routine_id, _settled)
        assert (done.occurrence_id, done.disposition) == (
            waiting.occurrence_id,
            COMPLETED,
        )
        assert settled.occurrence_count == 1
    finally:
        await agent.close()


async def test_a_retry_waits_out_a_quota_hold_and_gives_way_to_the_next_slot(
    tmp_path: Path,
) -> None:
    clock = _Clock()
    model = _Outage(clock)
    agent, routine = await _start(tmp_path, model, clock)
    try:
        _, waiting = await _until(agent, routine.routine_id, _waiting)
        hold_end = NOW + HOUR
        agent._embedded._routine_supervisor._quota_holds[model.provider_id] = (
            hold_end,
            HOUR,
        )
        assert await agent.next_wake_at() == hold_end
        # The hold ends as the next slot comes: that slot runs, not the retry.
        _advance(agent, clock, hold_end)
        settled, done = await _until(
            agent, routine.routine_id, lambda item: item.disposition is COMPLETED
        )
        assert done.occurrence_id != waiting.occurrence_id
        assert done.scheduled_for == NOW + HOUR
        _, gave_way = await _until(
            agent, routine.routine_id, lambda item: item.disposition is FAILED
        )
        assert (gave_way.occurrence_id, gave_way.attempt_count) == (
            waiting.occurrence_id,
            1,
        )
        assert len(await agent.list_deliveries(include_acknowledged=True)) == 2
    finally:
        await agent.close()
