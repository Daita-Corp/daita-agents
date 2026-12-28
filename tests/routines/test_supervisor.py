from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import cast

import pytest

import daita.storage.sql_deliveries as delivery_store_module
from daita.artifacts.store import AgentHomeArtifactStore
from daita.capability_runtime import CapabilityRuntime
from daita.config import HostCapacityLimits
from daita.distribution import DistributionOwner, OutcomeState
from daita.hosting.session_models import SessionModel, SessionModels
from daita.identity import AgentIdentity
from daita.llm.models import (
    CanonicalMessage,
    MessageRole,
    ModelUsage,
    TextBlock,
)
from daita.llm.pricing import CostEstimate
from daita.loop.models import LoopExit, LoopExitKind, RunInput
from daita.routines.models import (
    IntervalSchedule,
    RoutineOccurrence,
    RoutineOccurrenceDisposition,
    RoutineSkipKind,
    RoutineState,
    ScheduledRoutine,
    text_digest,
)
from daita.routines.owner import RoutineOwner
from daita.routines.supervisor import RoutineSupervisor
from daita.run_modes import APPROVAL_UNAVAILABLE, ROUTINE_FAILURE_LIMIT
from daita.storage.errors import StorageUnavailableError
from daita.storage.sqlite import SQLiteStateStore
from tests.routines._supervisor_support import _ids
from tests.support.capability_runtime import machine_scope_builder

NOW = datetime(2026, 8, 28, 12, tzinfo=UTC)
_SCOPE = machine_scope_builder(
    capability_ids=(
        "catalog.describe",
        "data.query",
    ),
    resource_ids=("resource-1",),
)


class _Owner:
    """The supervisor needs no owner decisions for a stored routine."""


class _UnusedRuntime:
    """Routine occurrences execute through the loop, never internally."""


def _routine() -> ScheduledRoutine:
    instruction = "Read the exact resource and report its current value."
    return ScheduledRoutine(
        routine_id="routine-supervisor",
        agent_id="agent-1",
        conversation_id="conversation-1",
        owner_principal_id="agent:agent-1",
        title="Current value",
        authorized_instruction=instruction,
        instruction_digest=text_digest(instruction),
        schedule=IntervalSchedule(3600, NOW),
        schedule_interpreter_revision=1,
        source_ids=("source-1",),
        charged_tokens=0,
        charged_cost_usd=Decimal("0"),
        attempt_count=0,
        occurrence_count=0,
        consecutive_failures=0,
        next_due_at=None,
        active_occurrence_id=None,
        last_occurrence_id=None,
        last_delivery_ids=(),
        state=RoutineState.ACTIVE,
        revision=1,
        created_at=NOW,
        updated_at=NOW,
    )


async def _seed_conversation(store: SQLiteStateStore) -> None:
    if await store.load_identity() is None:
        await store.initialize_identity(AgentIdentity("agent-1", "routine-test", NOW))
    run = RunInput(
        id="run-foreground",
        agent_id="agent-1",
        conversation_id="conversation-1",
        message="Create the current value report.",
        created_at=NOW - timedelta(minutes=1),
    )
    await store.start(run)
    await store.append(run.id, run.start_message())
    await store.complete(
        LoopExit(
            run_id=run.id,
            conversation_id=cast(str, run.conversation_id),
            kind=LoopExitKind.COMPLETED,
            reason="assistant_text",
            created_at=NOW - timedelta(seconds=30),
            final_text="The report is ready.",
            steps=1,
        ),
        CanonicalMessage(
            role=MessageRole.ASSISTANT,
            content=(TextBlock("The report is ready."),),
        ),
    )


async def _wait_for_terminal(
    store: SQLiteStateStore, occurrence_id: str
) -> RoutineOccurrence:
    # Up to 10 s: a loaded parallel run has missed a 2 s wait; correct runs return early.
    for _ in range(1000):
        occurrence = await store.load_routine_occurrence("agent-1", occurrence_id)
        if occurrence is not None and occurrence.disposition in {
            RoutineOccurrenceDisposition.COMPLETED,
            RoutineOccurrenceDisposition.TERMINAL_FAILED,
        }:
            return occurrence
        await asyncio.sleep(0.01)
    raise AssertionError("routine occurrence did not become terminal")


async def _wait_for_occurrence_id(store: SQLiteStateStore, routine_id: str) -> str:
    for _ in range(1000):
        current = await store.load_scheduled_routine("agent-1", routine_id)
        if current is not None:
            occurrence_id = current.active_occurrence_id or current.last_occurrence_id
            if occurrence_id is not None:
                return occurrence_id
        await asyncio.sleep(0.01)
    raise AssertionError("routine occurrence was not claimed")


@pytest.mark.parametrize("worker_read_failures", (0, 3))
async def test_supervisor_runs_one_due_slot_and_delivers_once(
    tmp_path, monkeypatch, worker_read_failures
) -> None:
    store = await SQLiteStateStore.open(tmp_path / "state.db")
    await _seed_conversation(store)
    routine = await store.admit_scheduled_routine(_routine())
    distribution = DistributionOwner(agent_id="agent-1", store=store)
    artifacts = await AgentHomeArtifactStore.open(
        agent_id="agent-1",
        agent_home=tmp_path,
        registry=store,
    )
    executed = 0
    worker_reads: list[float] = []
    original_load = store.load_scheduled_routine

    async def load_with_transient_failure(*args, **kwargs):
        task = asyncio.current_task()
        if task is not None and task.get_name().startswith("daita-routine:"):
            worker_reads.append(asyncio.get_running_loop().time())
            if len(worker_reads) <= worker_read_failures:
                raise StorageUnavailableError("injected read failure")
        return await original_load(*args, **kwargs)

    monkeypatch.setattr(store, "load_scheduled_routine", load_with_transient_failure)

    async def execute(
        occurrence: RoutineOccurrence,
        run: RunInput,
    ) -> LoopExit | None:
        nonlocal executed
        executed += 1
        assert run.execution_scope is not None
        bound = await store.bind_routine_occurrence_run(
            "agent-1",
            occurrence.occurrence_id,
            claim_token=cast(str, occurrence.claim_token),
            run_id=run.id,
            execution_scope=run.execution_scope,
            bound_at=NOW,
        )
        assert bound is not None
        await store.start(run)
        await store.append(run.id, run.start_message())
        result = LoopExit(
            run_id=run.id,
            conversation_id=cast(str, run.conversation_id),
            kind=LoopExitKind.COMPLETED,
            reason="assistant_text",
            created_at=NOW,
            final_text="The current value is 42.",
            steps=1,
            usage=ModelUsage(cost_estimate=CostEstimate.complete(Decimal("0"))),
        )
        await store.complete(
            result,
            CanonicalMessage(
                role=MessageRole.ASSISTANT,
                content=(TextBlock("The current value is 42."),),
            ),
        )
        return result

    supervisor = RoutineSupervisor(
        agent_id="agent-1",
        store=store,
        owner=cast(RoutineOwner, _Owner()),
        runtime=cast(CapabilityRuntime, _UnusedRuntime()),
        distribution=distribution,
        artifacts=artifacts,
        execute_run=execute,
        machine_scope=_SCOPE,
        models=SessionModels(SessionModel(route_ids=("mock",))),
        per_run_max_tokens=1_000,
        per_run_max_cost_usd=Decimal("0.10"),
        clock=lambda: NOW,
        id_factory=_ids(),
        poll_seconds=0.02,
    )
    try:
        await supervisor.start()
        occurrence_id = await _wait_for_occurrence_id(store, routine.routine_id)
        terminal = await _wait_for_terminal(store, occurrence_id)
        supervisor.wake()
        await asyncio.sleep(0.05)
        assert terminal.disposition is RoutineOccurrenceDisposition.COMPLETED
        assert executed == 1
        if worker_read_failures:
            assert len(worker_reads) == 4
            assert all(
                worker_reads[index + 1] - worker_reads[index] >= delay
                for index, delay in enumerate((0.09, 0.19, 0.39))
            )
        assert supervisor.status.state == "running"
        assert supervisor.status.failure_code is None
        assert (
            len(await store.list_routine_occurrences("agent-1", routine.routine_id))
            == 1
        )
        assert len(await store.list_deliveries("agent-1")) == 1
    finally:
        await supervisor.close()
        await store.close()


async def test_quota_rejection_holds_the_route_without_counting_a_failure(
    tmp_path,
) -> None:
    store = await SQLiteStateStore.open(tmp_path / "state.db")
    await _seed_conversation(store)
    routine = await store.admit_scheduled_routine(_routine())
    distribution = DistributionOwner(agent_id="agent-1", store=store)
    artifacts = await AgentHomeArtifactStore.open(
        agent_id="agent-1",
        agent_home=tmp_path,
        registry=store,
    )
    route = "mock"

    async def execute(
        occurrence: RoutineOccurrence,
        run: RunInput,
    ) -> LoopExit | None:
        assert run.execution_scope is not None
        assert run.execution_scope.per_run_max_cost_usd is None
        bound = await store.bind_routine_occurrence_run(
            "agent-1",
            occurrence.occurrence_id,
            claim_token=cast(str, occurrence.claim_token),
            run_id=run.id,
            execution_scope=run.execution_scope,
            bound_at=NOW,
        )
        assert bound is not None
        await store.start(run)
        await store.append(run.id, run.start_message())
        result = LoopExit(
            run_id=run.id,
            conversation_id=cast(str, run.conversation_id),
            kind=LoopExitKind.FAILED,
            reason="rate_limit_error",
            created_at=NOW,
            provider_id=route,
        )
        await store.finish(result)
        return result

    supervisor = RoutineSupervisor(
        agent_id="agent-1",
        store=store,
        owner=cast(RoutineOwner, _Owner()),
        runtime=cast(CapabilityRuntime, _UnusedRuntime()),
        distribution=distribution,
        artifacts=artifacts,
        execute_run=execute,
        machine_scope=_SCOPE,
        # An uncapped subscription route: the run's token limit still bounds it.
        models=SessionModels(SessionModel(route_ids=("mock",))),
        per_run_max_tokens=1_000,
        per_run_max_cost_usd=None,
        clock=lambda: NOW,
        id_factory=_ids(),
        poll_seconds=0.02,
    )
    try:
        await supervisor.start()
        occurrence_id = await _wait_for_occurrence_id(store, routine.routine_id)
        terminal = await _wait_for_terminal(store, occurrence_id)
        assert terminal.disposition is RoutineOccurrenceDisposition.TERMINAL_FAILED
        persisted = await store.load_scheduled_routine("agent-1", routine.routine_id)
        assert persisted is not None
        assert persisted.state is RoutineState.ACTIVE
        assert persisted.consecutive_failures == 0
        assert persisted.charged_tokens == 0
        assert supervisor._quota_held(NOW + timedelta(minutes=4))
        assert not supervisor._quota_held(NOW + timedelta(minutes=6))
        repeated = await store.result(cast(str, terminal.terminal_run_id))
        assert repeated is not None
        # A rejection from a run started before the hold adds nothing to it.
        supervisor._observe_quota(repeated)
        assert not supervisor._quota_held(NOW + timedelta(minutes=6))
        # A repeat once the hold has ended doubles it; a completed run clears it.
        supervisor._clock = lambda: NOW + timedelta(minutes=6)
        supervisor._observe_quota(repeated)
        assert supervisor._quota_held(NOW + timedelta(minutes=15))
        supervisor._observe_quota(
            replace(
                repeated,
                kind=LoopExitKind.COMPLETED,
                reason="assistant_text",
                final_text="done",
                provider_id=None,
            ),
        )
        assert not supervisor._quota_held(NOW + timedelta(minutes=6))
    finally:
        await supervisor.close()
        await store.close()


async def test_unclaimable_past_due_routine_waits_the_poll_interval(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = await SQLiteStateStore.open(tmp_path / "state.db")
    await _seed_conversation(store)
    await store.admit_scheduled_routine(_routine())
    distribution = DistributionOwner(agent_id="agent-1", store=store)
    artifacts = await AgentHomeArtifactStore.open(
        agent_id="agent-1",
        agent_home=tmp_path,
        registry=store,
    )
    claims = 0

    async def refuse(*args: object, **kwargs: object) -> RoutineOccurrence | None:
        del args, kwargs
        nonlocal claims
        claims += 1
        raise ValueError("routine_claim_refused")

    monkeypatch.setattr(store, "claim_due_routine_occurrence", refuse)

    async def execute(
        occurrence: RoutineOccurrence,
        run: RunInput,
    ) -> LoopExit | None:
        del occurrence, run
        raise AssertionError("an unclaimable routine cannot run")

    supervisor = RoutineSupervisor(
        agent_id="agent-1",
        store=store,
        owner=cast(RoutineOwner, _Owner()),
        runtime=cast(CapabilityRuntime, _UnusedRuntime()),
        distribution=distribution,
        artifacts=artifacts,
        execute_run=execute,
        machine_scope=_SCOPE,
        models=SessionModels(SessionModel(route_ids=("mock",))),
        per_run_max_tokens=1_000,
        per_run_max_cost_usd=Decimal("0.10"),
        clock=lambda: NOW,
        id_factory=_ids(),
        poll_seconds=1,
    )
    try:
        await supervisor.start()
        await asyncio.sleep(0.5)
        # The 0.05 s floor would retry ~10 times; the poll interval allows one.
        assert claims == 1
    finally:
        await supervisor.close()
        await store.close()


async def test_past_due_routine_under_quota_hold_waits_for_the_hold_to_end(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = await SQLiteStateStore.open(tmp_path / "state.db")
    await _seed_conversation(store)
    await store.admit_scheduled_routine(_routine())
    distribution = DistributionOwner(agent_id="agent-1", store=store)
    artifacts = await AgentHomeArtifactStore.open(
        agent_id="agent-1",
        agent_home=tmp_path,
        registry=store,
    )
    started = asyncio.get_running_loop().time()

    def clock() -> datetime:
        return NOW + timedelta(seconds=asyncio.get_running_loop().time() - started)

    scans = 0
    claims = 0
    original_list = store.list_scheduled_routines

    async def counted_list(*args: object, **kwargs: object):
        nonlocal scans
        scans += 1
        return await original_list(*args, **kwargs)  # type: ignore[arg-type]

    async def refuse(*args: object, **kwargs: object) -> RoutineOccurrence | None:
        del args, kwargs
        nonlocal claims
        claims += 1
        raise ValueError("routine_claim_refused")

    monkeypatch.setattr(store, "list_scheduled_routines", counted_list)
    monkeypatch.setattr(store, "claim_due_routine_occurrence", refuse)

    async def execute(
        occurrence: RoutineOccurrence,
        run: RunInput,
    ) -> LoopExit | None:
        del occurrence, run
        raise AssertionError("an unclaimable routine cannot run")

    supervisor = RoutineSupervisor(
        agent_id="agent-1",
        store=store,
        owner=cast(RoutineOwner, _Owner()),
        runtime=cast(CapabilityRuntime, _UnusedRuntime()),
        distribution=distribution,
        artifacts=artifacts,
        execute_run=execute,
        machine_scope=_SCOPE,
        models=SessionModels(SessionModel(route_ids=("mock",))),
        per_run_max_tokens=1_000,
        per_run_max_cost_usd=Decimal("0.10"),
        clock=clock,
        id_factory=_ids(),
        poll_seconds=0.02,
    )
    try:
        # _observe_quota holds for 5 minutes; this test needs a hold that ends in 0.3 s.
        hold = timedelta(seconds=0.3)
        supervisor._quota_holds["mock"] = (clock() + hold, hold)
        await supervisor.start()
        await asyncio.sleep(0.15)
        # A 0.02 s poll would have scanned ~7 times; the hold's end is one wait.
        assert (scans, claims) == (1, 0)
        for _ in range(500):
            if claims:
                break
            await asyncio.sleep(0.01)
        assert claims >= 1
    finally:
        await supervisor.close()
        await store.close()


async def test_supervisor_retries_pending_finalization_after_capacity_is_freed(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = await SQLiteStateStore.open(tmp_path / "state.db")
    monkeypatch.setattr(delivery_store_module, "MAX_DELIVERIES_PER_AGENT", 1)
    await _seed_conversation(store)
    full_routine = await store.admit_scheduled_routine(
        replace(_routine(), routine_id="routine-capacity-first")
    )
    assert full_routine.next_due_at is not None
    full_occurrence = await store.claim_due_routine_occurrence(
        "agent-1",
        full_routine.routine_id,
        expected_revision=full_routine.revision,
        expected_due_at=full_routine.next_due_at,
        claimed_at=NOW,
        claim_token="claim-capacity-first",
    )
    assert full_occurrence is not None
    full_finalized = await store.finalize_routine_occurrence(
        "agent-1",
        full_occurrence.occurrence_id,
        delivery_id="delivery-capacity-first",
        finalized_at=NOW,
        failure_code="routine_test_failure",
    )
    assert full_finalized is not None and full_finalized[1] is not None

    waiting_routine = await store.admit_scheduled_routine(
        replace(_routine(), routine_id="routine-capacity-second")
    )
    distribution = DistributionOwner(agent_id="agent-1", store=store)
    artifacts = await AgentHomeArtifactStore.open(
        agent_id="agent-1",
        agent_home=tmp_path,
        registry=store,
    )

    async def execute(
        occurrence: RoutineOccurrence,
        run: RunInput,
    ) -> LoopExit | None:
        assert run.execution_scope is not None
        bound = await store.bind_routine_occurrence_run(
            "agent-1",
            occurrence.occurrence_id,
            claim_token=cast(str, occurrence.claim_token),
            run_id=run.id,
            execution_scope=run.execution_scope,
            bound_at=NOW,
        )
        assert bound is not None
        await store.start(run)
        await store.append(run.id, run.start_message())
        result = LoopExit(
            run_id=run.id,
            conversation_id=cast(str, run.conversation_id),
            kind=LoopExitKind.COMPLETED,
            reason="assistant_text",
            created_at=NOW,
            final_text="Capacity retry completed.",
            steps=1,
            usage=ModelUsage(cost_estimate=CostEstimate.complete(Decimal("0"))),
        )
        await store.complete(
            result,
            CanonicalMessage(
                role=MessageRole.ASSISTANT,
                content=(TextBlock("Capacity retry completed."),),
            ),
        )
        return result

    supervisor = RoutineSupervisor(
        agent_id="agent-1",
        store=store,
        owner=cast(RoutineOwner, _Owner()),
        runtime=cast(CapabilityRuntime, _UnusedRuntime()),
        distribution=distribution,
        artifacts=artifacts,
        execute_run=execute,
        machine_scope=_SCOPE,
        models=SessionModels(SessionModel(route_ids=("mock",))),
        per_run_max_tokens=1_000,
        per_run_max_cost_usd=Decimal("0.10"),
        clock=lambda: NOW,
        id_factory=_ids(),
        poll_seconds=30,
    )
    driver_ready_to_wait = asyncio.Event()
    release_driver = asyncio.Event()
    claim_due = supervisor._claim_due

    async def claim_due_with_wait_barrier() -> None:
        await claim_due()
        current = await store.load_scheduled_routine(
            "agent-1",
            waiting_routine.routine_id,
        )
        if current is None or current.active_occurrence_id is None:
            return
        occurrence = await store.load_routine_occurrence(
            "agent-1",
            current.active_occurrence_id,
        )
        if (
            occurrence is not None
            and occurrence.disposition
            is RoutineOccurrenceDisposition.RUN_TERMINAL_PENDING_FINALIZATION
            and not driver_ready_to_wait.is_set()
        ):
            driver_ready_to_wait.set()
            await release_driver.wait()

    monkeypatch.setattr(
        supervisor,
        "_claim_due",
        claim_due_with_wait_barrier,
    )
    try:
        await supervisor.start()
        occurrence_id = await _wait_for_occurrence_id(
            store,
            waiting_routine.routine_id,
        )
        for _ in range(200):
            pending = await store.load_routine_occurrence("agent-1", occurrence_id)
            if (
                pending is not None
                and pending.disposition
                is RoutineOccurrenceDisposition.RUN_TERMINAL_PENDING_FINALIZATION
            ):
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("routine did not reach pending finalization")
        await asyncio.wait_for(driver_ready_to_wait.wait(), timeout=2)

        acknowledged = await store.acknowledge_delivery(
            "agent-1",
            "delivery-capacity-first",
            acknowledged_at=NOW + timedelta(seconds=1),
        )
        assert acknowledged is not None
        supervisor.wake()
        release_driver.set()
        terminal = await _wait_for_terminal(store, occurrence_id)
        assert terminal.disposition is RoutineOccurrenceDisposition.COMPLETED
        deliveries = await store.list_deliveries(
            "agent-1",
            include_acknowledged=True,
        )
        assert tuple(value.subject_id for value in deliveries) == (occurrence_id,)
    finally:
        release_driver.set()
        await supervisor.close()
        await store.close()


@pytest.mark.parametrize("boundary", ["occurrence_attempts", "bound", "started"])
async def test_recovery_finishes_exhausted_or_unstarted_occurrence_without_replay(
    tmp_path, boundary
) -> None:
    store = await SQLiteStateStore.open(tmp_path / "state.db")
    await _seed_conversation(store)
    routine = await store.admit_scheduled_routine(_routine())
    artifacts = await AgentHomeArtifactStore.open(
        agent_id="agent-1", agent_home=tmp_path, registry=store
    )
    now = NOW
    executed = 0

    async def execute(occurrence, run):
        nonlocal executed
        executed += 1
        assert boundary in {"bound", "started"}, "expired claims must not dispatch"
        bound = await store.bind_routine_occurrence_run(
            "agent-1",
            occurrence.occurrence_id,
            claim_token=occurrence.claim_token,
            run_id=run.id,
            execution_scope=run.execution_scope,
            bound_at=now,
        )
        assert bound is not None
        if boundary == "started":
            await store.start(run)
        raise RuntimeError("process lost after occurrence binding")

    supervisor = RoutineSupervisor(
        agent_id="agent-1",
        store=store,
        owner=cast(RoutineOwner, _Owner()),
        runtime=cast(CapabilityRuntime, _UnusedRuntime()),
        distribution=DistributionOwner(agent_id="agent-1", store=store),
        artifacts=artifacts,
        execute_run=execute,
        machine_scope=_SCOPE,
        models=SessionModels(SessionModel(route_ids=("mock",))),
        per_run_max_tokens=1_000,
        per_run_max_cost_usd=Decimal("0.10"),
        clock=lambda: now,
        id_factory=_ids(),
    )
    try:
        claimed = await store.claim_due_routine_occurrence(
            "agent-1",
            routine.routine_id,
            expected_revision=1,
            expected_due_at=NOW,
            claimed_at=NOW,
            claim_token="first-claim",
        )
        assert claimed is not None
        if boundary in {"bound", "started"}:
            await supervisor._run_claimed(claimed)
        elif boundary == "occurrence_attempts":
            supervisor._execute_run = None
            tokens = {claimed.claim_token}
            for index in range(2):
                now += timedelta(seconds=31)
                await supervisor._recover()
                recovered = await store.load_routine_occurrence(
                    "agent-1", claimed.occurrence_id
                )
                assert recovered is not None and recovered.attempt_count == index + 2
                assert recovered.claim_token not in tokens
                tokens.add(recovered.claim_token)
        now += timedelta(seconds=31)
        await supervisor._recover()
        current = await store.load_routine_occurrence("agent-1", claimed.occurrence_id)
        assert current is not None
        if boundary == "started":
            # A live transcript is owned by the run lifecycle; its expired claim
            # alone cannot authorize terminal failure or another run.
            assert current.disposition is RoutineOccurrenceDisposition.RUNNING
            assert not await store.list_deliveries("agent-1")
        else:
            assert current.disposition is RoutineOccurrenceDisposition.TERMINAL_FAILED
            assert current.failure_code == (
                "routine_run_not_started"
                if boundary == "bound"
                else "routine_attempt_limit_exceeded"
            )
            persisted = await store.load_scheduled_routine(
                "agent-1", routine.routine_id
            )
            assert persisted is not None and persisted.active_occurrence_id is None
            assert current.attempt_count <= 3
            await supervisor._recover()
            deliveries = await store.list_deliveries("agent-1")
            assert len(deliveries) == 1
            assert deliveries[0].outcome.conclusion_state is OutcomeState.FAILED
        assert executed == (1 if boundary in {"bound", "started"} else 0)
    finally:
        await supervisor.close()
        await store.close()


async def _run_occurrences(
    tmp_path,
    result_for,
    clock: list[datetime],
    count: int,
) -> tuple[ScheduledRoutine, list[RoutineOccurrence]]:
    """Run ``count`` occurrences in turn; each run ends as ``result_for`` says."""

    store = await SQLiteStateStore.open(tmp_path / "state.db")
    await _seed_conversation(store)
    admitted = await store.admit_scheduled_routine(_routine())
    distribution = DistributionOwner(agent_id="agent-1", store=store)
    artifacts = await AgentHomeArtifactStore.open(
        agent_id="agent-1", agent_home=tmp_path, registry=store
    )

    async def execute(occurrence: RoutineOccurrence, run: RunInput) -> LoopExit:
        assert run.execution_scope is not None
        bound = await store.bind_routine_occurrence_run(
            "agent-1",
            occurrence.occurrence_id,
            claim_token=cast(str, occurrence.claim_token),
            run_id=run.id,
            execution_scope=run.execution_scope,
            bound_at=clock[0],
        )
        assert bound is not None
        await store.start(run)
        await store.append(run.id, run.start_message())
        result = result_for(run)
        if result.kind is LoopExitKind.COMPLETED:
            await store.complete(
                result,
                CanonicalMessage(
                    role=MessageRole.ASSISTANT,
                    content=(TextBlock(cast(str, result.final_text)),),
                ),
            )
        else:
            await store.finish(result)
        return result

    supervisor = RoutineSupervisor(
        agent_id="agent-1",
        store=store,
        owner=cast(RoutineOwner, _Owner()),
        runtime=cast(CapabilityRuntime, _UnusedRuntime()),
        distribution=distribution,
        artifacts=artifacts,
        execute_run=execute,
        machine_scope=_SCOPE,
        models=SessionModels(SessionModel(route_ids=("mock",))),
        per_run_max_tokens=1_000,
        per_run_max_cost_usd=Decimal("0.10"),
        clock=lambda: clock[0],
        id_factory=_ids(),
        poll_seconds=0.02,
    )
    terminals: list[RoutineOccurrence] = []
    try:
        await supervisor.start()
        while True:
            occurrence_id = await _wait_for_occurrence_id(store, admitted.routine_id)
            if terminals and occurrence_id == terminals[-1].occurrence_id:
                await asyncio.sleep(0.01)
                continue
            terminals.append(await _wait_for_terminal(store, occurrence_id))
            persisted = await store.load_scheduled_routine(
                "agent-1", admitted.routine_id
            )
            assert persisted is not None
            if len(terminals) == count or persisted.next_due_at is None:
                return persisted, terminals
            # Move to the next slot so the supervisor claims it.
            clock[0] = max(clock[0], persisted.next_due_at)
            supervisor.wake()
    finally:
        await supervisor.close()
        await store.close()


def _exit(run: RunInput, kind: LoopExitKind, reason: str, at: datetime) -> LoopExit:
    return LoopExit(
        run_id=run.id,
        conversation_id=cast(str, run.conversation_id),
        kind=kind,
        reason=reason,
        created_at=at,
        final_text=(
            "The current value is 42." if kind is LoopExitKind.COMPLETED else None
        ),
        steps=1,
        usage=ModelUsage(cost_estimate=CostEstimate.complete(Decimal("0"))),
    )


async def test_repeated_approval_refusals_pause_the_routine_as_needs_you(
    tmp_path,
) -> None:
    clock = [NOW]
    persisted, terminals = await _run_occurrences(
        tmp_path,
        lambda run: _exit(run, LoopExitKind.FAILED, APPROVAL_UNAVAILABLE, clock[0]),
        clock,
        ROUTINE_FAILURE_LIMIT,
    )

    assert len(terminals) == ROUTINE_FAILURE_LIMIT
    assert all(
        item.disposition is RoutineOccurrenceDisposition.TERMINAL_FAILED
        for item in terminals
    )
    assert persisted.state is RoutineState.NEEDS_ATTENTION


async def test_a_slot_due_while_the_previous_run_is_going_is_skipped_and_recorded(
    tmp_path, caplog: pytest.LogCaptureFixture
) -> None:
    clock = [NOW]
    finished_at = NOW + timedelta(hours=2, minutes=30)

    def long_run(run: RunInput) -> LoopExit:
        # The hourly run outlasts two later slots.
        clock[0] = finished_at
        return _exit(run, LoopExitKind.COMPLETED, "assistant_text", finished_at)

    with caplog.at_level("WARNING", logger="daita.storage.sql_routines"):
        persisted, (terminal,) = await _run_occurrences(tmp_path, long_run, clock, 1)

    assert terminal.disposition is RoutineOccurrenceDisposition.COMPLETED
    assert persisted.next_due_at is not None and persisted.next_due_at > finished_at
    assert "skipped them" in caplog.text
    assert (persisted.missed_slots, persisted.overlapped_slots) == (0, 2)
    assert [(item.scheduled_for, item.kind) for item in persisted.recent_skips] == [
        (NOW + timedelta(hours=2), RoutineSkipKind.OVERLAPPED),
        (NOW + timedelta(hours=1), RoutineSkipKind.OVERLAPPED),
    ]


async def test_a_routine_waiting_for_a_slot_keeps_its_claim_and_holds_up_no_other(
    tmp_path,
) -> None:
    store = await SQLiteStateStore.open(tmp_path / "state.db")
    await _seed_conversation(store)
    # Both are due now; the waiting one sorts first, so it is claimed first.
    waiting = await store.admit_scheduled_routine(
        replace(_routine(), routine_id="routine-a-waiting")
    )
    other = await store.admit_scheduled_routine(
        replace(_routine(), routine_id="routine-b-other")
    )
    distribution = DistributionOwner(agent_id="agent-1", store=store)
    artifacts = await AgentHomeArtifactStore.open(
        agent_id="agent-1", agent_home=tmp_path, registry=store
    )
    clock = [NOW]
    waiting_for_slot, slot_free = asyncio.Event(), asyncio.Event()
    executed: list[str] = []

    async def execute(occurrence: RoutineOccurrence, run: RunInput) -> LoopExit:
        executed.append(occurrence.routine_id)
        assert run.execution_scope is not None
        if occurrence.routine_id == waiting.routine_id:
            # Waiting for an execution slot, before the run is bound.
            waiting_for_slot.set()
            await slot_free.wait()
        bound = await store.bind_routine_occurrence_run(
            "agent-1",
            occurrence.occurrence_id,
            claim_token=cast(str, occurrence.claim_token),
            run_id=run.id,
            execution_scope=run.execution_scope,
            bound_at=clock[0],
        )
        assert bound is not None
        await store.start(run)
        await store.append(run.id, run.start_message())
        result = _exit(run, LoopExitKind.COMPLETED, "assistant_text", clock[0])
        await store.complete(
            result,
            CanonicalMessage(
                role=MessageRole.ASSISTANT,
                content=(TextBlock(cast(str, result.final_text)),),
            ),
        )
        return result

    supervisor = RoutineSupervisor(
        agent_id="agent-1",
        store=store,
        owner=cast(RoutineOwner, _Owner()),
        runtime=cast(CapabilityRuntime, _UnusedRuntime()),
        distribution=distribution,
        artifacts=artifacts,
        execute_run=execute,
        machine_scope=_SCOPE,
        models=SessionModels(SessionModel(route_ids=("mock",))),
        per_run_max_tokens=1_000,
        per_run_max_cost_usd=Decimal("0.10"),
        clock=lambda: clock[0],
        id_factory=_ids(),
        poll_seconds=0.02,
    )
    try:
        await supervisor.start()
        await asyncio.wait_for(waiting_for_slot.wait(), timeout=10)
        other_id = await _wait_for_occurrence_id(store, other.routine_id)
        assert (await _wait_for_terminal(store, other_id)).disposition is (
            RoutineOccurrenceDisposition.COMPLETED
        )
        # The wait outlasts the claim lease: recovery leaves the claim alone,
        # and the run still binds once it gets its slot.
        clock[0] = NOW + timedelta(minutes=1)
        supervisor.wake()
        await asyncio.sleep(0.1)
        waiting_id = await _wait_for_occurrence_id(store, waiting.routine_id)
        slot_free.set()
        assert (await _wait_for_terminal(store, waiting_id)).disposition is (
            RoutineOccurrenceDisposition.COMPLETED
        )
        assert sorted(executed) == sorted((waiting.routine_id, other.routine_id))
    finally:
        slot_free.set()
        await supervisor.close()
        await store.close()


async def test_an_agents_routines_leave_a_background_slot_for_its_jobs(
    tmp_path,
) -> None:
    limits = HostCapacityLimits()
    background = limits.execution_capacity - limits.foreground_execution_reserve
    store = await SQLiteStateStore.open(tmp_path / "state.db")
    await _seed_conversation(store)
    routines = [
        await store.admit_scheduled_routine(
            replace(_routine(), routine_id=f"routine-{name}")
        )
        for name in range(background + 1)
    ]
    distribution = DistributionOwner(agent_id="agent-1", store=store)
    artifacts = await AgentHomeArtifactStore.open(
        agent_id="agent-1", agent_home=tmp_path, registry=store
    )
    release = asyncio.Event()
    running: set[str] = set()
    most = 0

    async def execute(occurrence: RoutineOccurrence, run: RunInput) -> LoopExit:
        nonlocal most
        assert run.execution_scope is not None
        bound = await store.bind_routine_occurrence_run(
            "agent-1",
            occurrence.occurrence_id,
            claim_token=cast(str, occurrence.claim_token),
            run_id=run.id,
            execution_scope=run.execution_scope,
            bound_at=NOW,
        )
        assert bound is not None
        await store.start(run)
        await store.append(run.id, run.start_message())
        running.add(occurrence.routine_id)
        most = max(most, len(running))
        await release.wait()
        running.discard(occurrence.routine_id)
        result = _exit(run, LoopExitKind.COMPLETED, "assistant_text", NOW)
        await store.complete(
            result,
            CanonicalMessage(
                role=MessageRole.ASSISTANT,
                content=(TextBlock(cast(str, result.final_text)),),
            ),
        )
        return result

    supervisor = RoutineSupervisor(
        agent_id="agent-1",
        store=store,
        owner=cast(RoutineOwner, _Owner()),
        runtime=cast(CapabilityRuntime, _UnusedRuntime()),
        distribution=distribution,
        artifacts=artifacts,
        execute_run=execute,
        machine_scope=_SCOPE,
        models=SessionModels(SessionModel(route_ids=("mock",))),
        per_run_max_tokens=1_000,
        per_run_max_cost_usd=Decimal("0.10"),
        clock=lambda: NOW,
        id_factory=_ids(),
        poll_seconds=0.02,
    )
    try:
        await supervisor.start()
        async with asyncio.timeout(10):
            while len(running) < 2:
                await asyncio.sleep(0.01)
        # Another pass finds more routines due; they still wait their turn.
        supervisor.wake()
        await asyncio.sleep(0.2)
        release.set()
        for routine in routines:
            occurrence_id = await _wait_for_occurrence_id(store, routine.routine_id)
            assert (await _wait_for_terminal(store, occurrence_id)).disposition is (
                RoutineOccurrenceDisposition.COMPLETED
            )
        assert most < background
    finally:
        release.set()
        await supervisor.close()
        await store.close()
