from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from hashlib import sha256

import pytest

from daita.distribution import DeliveryState, DeliverySubjectKind, OutcomeState
from daita.llm.models import (
    CanonicalMessage,
    MessageRole,
    ModelSensitivity,
    ModelUsage,
    TextBlock,
    ToolCall,
    ToolResultBlock,
)
from daita.llm.pricing import CostEstimate
from daita.loop.models import (
    InstructionAuthority,
    LoopExit,
    LoopExitKind,
    RunInput,
    RunOrigin,
    RunStartEnvelope,
)
from daita.routines.models import (
    MAX_ROUTINE_RECENT_SKIPS,
    CalendarDaySelector,
    CalendarSchedule,
    IntervalSchedule,
    OnceSchedule,
    RoutineOccurrenceDisposition,
    RoutineSkipKind,
    RoutineState,
)
from daita.storage.protocols import StateStore
from tests.routines._storage_support import NOW, execution_scope, routine_record

pytestmark = [pytest.mark.integration, pytest.mark.contract]


@pytest.mark.parametrize(
    "changed",
    [
        {"principal_id": "different-principal"},
        {"grant_id": "unapproved-grant"},
        {"distribution_plan_digest": "sha256:" + "e" * 64},
    ],
)
async def test_run_binding_rejects_every_changed_authority_field(
    state_store: StateStore, changed
):
    store = state_store
    routine = await store.admit_scheduled_routine(routine_record())
    claimed = await store.claim_due_routine_occurrence(
        routine.agent_id,
        routine.routine_id,
        expected_revision=routine.revision,
        expected_due_at=NOW,
        claimed_at=NOW,
        claim_token="claim-exact",
    )
    assert claimed is not None
    scope = execution_scope(claimed)
    bound = await store.bind_routine_occurrence_run(
        routine.agent_id,
        claimed.occurrence_id,
        claim_token="claim-exact",
        run_id="run-exact",
        execution_scope=replace(scope, **changed),
        bound_at=NOW,
    )
    assert bound is None
    current = await store.load_routine_occurrence(
        routine.agent_id, claimed.occurrence_id
    )
    assert current == claimed


async def test_duplicate_ticks_reserve_one_occurrence(
    state_store: StateStore,
) -> None:
    store = state_store
    routine = await store.admit_scheduled_routine(routine_record())
    first, second = await asyncio.gather(
        store.claim_due_routine_occurrence(
            routine.agent_id,
            routine.routine_id,
            expected_revision=routine.revision,
            expected_due_at=NOW,
            claimed_at=NOW,
            claim_token="claim-first",
        ),
        store.claim_due_routine_occurrence(
            routine.agent_id,
            routine.routine_id,
            expected_revision=routine.revision,
            expected_due_at=NOW,
            claimed_at=NOW,
            claim_token="claim-second",
        ),
    )
    assert first is not None and second is not None
    assert first.occurrence_id == second.occurrence_id
    occurrences = await store.list_routine_occurrences("agent-1", "routine-1")
    assert len(occurrences) == 1
    persisted = await store.load_scheduled_routine("agent-1", "routine-1")
    assert persisted is not None
    assert persisted.occurrence_count == 1
    assert persisted.attempt_count == 1


@pytest.mark.parametrize(
    ("schedule", "due_at", "late", "latest", "skipped", "following"),
    [
        # An ordinary late wake: one outstanding slot runs, nothing is skipped.
        (None, NOW, timedelta(minutes=30), NOW, 0, NOW + timedelta(hours=1)),
        # Downtime across several interval slots: only the latest runs.
        (None, NOW, timedelta(hours=3, minutes=30), NOW + timedelta(hours=3), 3, None),
        # Downtime across several calendar slots: only the latest runs.
        (
            CalendarSchedule(
                timezone="Etc/UTC",
                hour=9,
                minute=0,
                day_selector=CalendarDaySelector.EVERY_DAY,
            ),
            NOW.replace(day=28, hour=9),
            timedelta(days=3, hours=4),
            NOW.replace(day=31, hour=9),
            3,
            NOW.replace(month=9, day=1, hour=9),
        ),
    ],
)
async def test_the_latest_missed_slot_runs_once_and_the_skips_are_recorded(
    state_store: StateStore,
    caplog: pytest.LogCaptureFixture,
    schedule,
    due_at,
    late,
    latest,
    skipped,
    following,
) -> None:
    store = state_store
    routine = await store.admit_scheduled_routine(
        routine_record(
            next_due_at=due_at,
            **({} if schedule is None else {"schedule": schedule}),
        )
    )
    assert routine.next_due_at == due_at
    claimed_at = due_at + late
    first = await store.claim_due_routine_occurrence(
        routine.agent_id,
        routine.routine_id,
        expected_revision=routine.revision,
        expected_due_at=due_at,
        claimed_at=claimed_at,
        claim_token="claim-latest",
    )
    assert first is not None
    assert first.scheduled_for == latest
    assert ("skipped %d older" % skipped in caplog.text) == bool(skipped)
    # The same tick again is the same slot: each slot runs at most once.
    again = await store.claim_due_routine_occurrence(
        routine.agent_id,
        routine.routine_id,
        expected_revision=routine.revision,
        expected_due_at=due_at,
        claimed_at=claimed_at,
        claim_token="claim-again",
    )
    assert again is not None and again.occurrence_id == first.occurrence_id
    assert len(await store.list_routine_occurrences("agent-1", "routine-1")) == 1

    finalized = await store.finalize_routine_occurrence(
        routine.agent_id,
        first.occurrence_id,
        delivery_id="delivery-latest",
        finalized_at=claimed_at + timedelta(seconds=1),
        failure_code="routine_authority_revoked",
    )
    assert finalized is not None
    persisted = await store.load_scheduled_routine(routine.agent_id, routine.routine_id)
    assert persisted is not None
    assert persisted.next_due_at == (following or latest + timedelta(hours=1))
    # Neither the repeated claim nor the finished run counted them again.
    assert (persisted.missed_slots, persisted.overlapped_slots) == (skipped, 0)
    assert len(persisted.recent_skips) == skipped
    assert all(
        item.kind is RoutineSkipKind.MISSED
        and due_at <= item.scheduled_for < latest
        and item.recorded_at == claimed_at
        for item in persisted.recent_skips
    )


async def test_skipped_slots_are_all_counted_while_the_list_keeps_the_latest(
    state_store: StateStore,
) -> None:
    store = state_store
    minute = timedelta(minutes=1)
    routine = await store.admit_scheduled_routine(
        routine_record(schedule=IntervalSchedule(60, NOW))
    )
    # The host was down for a week of minutes, then the run took three more.
    claimed_at = NOW + timedelta(days=7)
    missed = 7 * 24 * 60
    claimed = await store.claim_due_routine_occurrence(
        routine.agent_id,
        routine.routine_id,
        expected_revision=routine.revision,
        expected_due_at=NOW,
        claimed_at=claimed_at,
        claim_token="claim-week",
    )
    assert claimed is not None and claimed.scheduled_for == claimed_at
    recorded = await store.load_scheduled_routine(routine.agent_id, routine.routine_id)
    assert recorded is not None and recorded.missed_slots == missed
    assert len(recorded.recent_skips) == MAX_ROUTINE_RECENT_SKIPS

    finished = await store.finalize_routine_occurrence(
        routine.agent_id,
        claimed.occurrence_id,
        delivery_id="delivery-week",
        finalized_at=claimed_at + 3 * minute,
        failure_code="routine_authority_revoked",
    )
    assert finished is not None
    settled = await store.load_scheduled_routine(routine.agent_id, routine.routine_id)
    assert settled is not None
    assert (settled.missed_slots, settled.overlapped_slots) == (missed, 3)
    assert [item.scheduled_for for item in settled.recent_skips] == [
        claimed_at + (3 - index) * minute
        for index in range(MAX_ROUTINE_RECENT_SKIPS + 1)
        if index != 3  # The slot that ran.
    ]


async def test_pre_run_failure_below_threshold_advances_with_one_delivery(
    state_store: StateStore,
) -> None:
    store = state_store
    routine = await store.admit_scheduled_routine(routine_record())
    claimed = await store.claim_due_routine_occurrence(
        routine.agent_id,
        routine.routine_id,
        expected_revision=routine.revision,
        expected_due_at=NOW,
        claimed_at=NOW,
        claim_token="claim-pre-run-failure",
    )
    assert claimed is not None

    finalized = await store.finalize_routine_occurrence(
        routine.agent_id,
        claimed.occurrence_id,
        delivery_id="delivery-pre-run-failure",
        finalized_at=NOW + timedelta(seconds=1),
        failure_code="routine_authority_revoked",
    )

    assert finalized is not None
    occurrence, delivery = finalized
    assert occurrence.disposition is RoutineOccurrenceDisposition.TERMINAL_FAILED
    assert delivery is not None
    assert occurrence.delivery_ids == (delivery.delivery_id,)
    assert delivery.outcome.resulting_run_id is None
    assert delivery.outcome.conclusion_state is OutcomeState.FAILED
    assert delivery.outcome.failure_code == "routine_authority_revoked"
    persisted = await store.load_scheduled_routine(routine.agent_id, routine.routine_id)
    assert persisted is not None
    assert persisted.state is RoutineState.ACTIVE
    assert persisted.consecutive_failures == 1
    assert persisted.active_occurrence_id is None
    assert persisted.next_due_at == NOW + timedelta(hours=1)
    assert persisted.last_delivery_ids == (delivery.delivery_id,)
    assert await store.list_deliveries(routine.agent_id) == (delivery,)


async def test_active_unbound_occurrence_preserves_target_until_delivery_commit(
    state_store: StateStore,
) -> None:
    store = state_store
    origin = RunInput(
        id="run-target-origin",
        agent_id="agent-1",
        conversation_id="conversation-1",
        message="Authorize the scheduled inbox target.",
        created_at=NOW - timedelta(minutes=1),
    )
    await store.start(origin)
    await store.append(origin.id, origin.start_message())
    origin_result = LoopExit(
        run_id=origin.id,
        conversation_id="conversation-1",
        kind=LoopExitKind.COMPLETED,
        reason="assistant_text",
        created_at=NOW - timedelta(seconds=30),
        final_text="Target authorized.",
        steps=1,
    )
    await store.complete(
        origin_result,
        CanonicalMessage(
            role=MessageRole.ASSISTANT,
            content=(TextBlock("Target authorized."),),
        ),
    )
    routine = await store.admit_scheduled_routine(routine_record())
    claimed = await store.claim_due_routine_occurrence(
        routine.agent_id,
        routine.routine_id,
        expected_revision=routine.revision,
        expected_due_at=NOW,
        claimed_at=NOW,
        claim_token="claim-unbound-target",
    )
    assert claimed is not None and claimed.reserved_run_id is None

    assert await store.clear_conversations(routine.agent_id) == 0
    assert await store.conversation_exists(routine.agent_id, routine.conversation_id)
    finalized = await store.finalize_routine_occurrence(
        routine.agent_id,
        claimed.occurrence_id,
        delivery_id="delivery-unbound-target",
        finalized_at=NOW + timedelta(seconds=1),
        failure_code="routine_precheck_unavailable",
    )
    assert finalized is not None and finalized[1] is not None
    assert finalized[1].conversation_id == routine.conversation_id

    assert await store.clear_conversations(routine.agent_id) == 1
    assert not await store.conversation_exists(
        routine.agent_id, routine.conversation_id
    )
    assert len(await store.list_deliveries(routine.agent_id)) == 1


async def test_pre_run_failure_threshold_delivers_one_no_run_escalation(
    state_store: StateStore,
) -> None:
    store = state_store
    routine = await store.admit_scheduled_routine(
        routine_record(schedule=OnceSchedule(NOW))
    )
    claimed = await store.claim_due_routine_occurrence(
        routine.agent_id,
        routine.routine_id,
        expected_revision=routine.revision,
        expected_due_at=NOW,
        claimed_at=NOW,
        claim_token="claim-threshold-failure",
    )
    assert claimed is not None

    first = await store.finalize_routine_occurrence(
        routine.agent_id,
        claimed.occurrence_id,
        delivery_id="delivery-threshold-escalation",
        finalized_at=NOW + timedelta(seconds=1),
        failure_code="routine_precheck_unavailable",
    )
    duplicate = await store.finalize_routine_occurrence(
        routine.agent_id,
        claimed.occurrence_id,
        delivery_id="delivery-duplicate",
        finalized_at=NOW + timedelta(seconds=2),
        failure_code="routine_precheck_unavailable",
    )

    assert first is not None and duplicate is not None
    occurrence, delivery = first
    assert delivery is not None
    assert occurrence.disposition is RoutineOccurrenceDisposition.TERMINAL_FAILED
    assert occurrence.delivery_ids == (delivery.delivery_id,)
    assert delivery.outcome.resulting_run_id is None
    assert delivery.visibility_state is DeliveryState.AVAILABLE
    assert delivery.subject_kind is DeliverySubjectKind.ROUTINE_OCCURRENCE
    assert delivery.outcome.conclusion_state is OutcomeState.FAILED
    assert delivery.outcome.failure_code == "routine_precheck_unavailable"
    assert duplicate[1] == delivery
    assert len(await store.list_deliveries(routine.agent_id)) == 1

    persisted = await store.load_scheduled_routine(routine.agent_id, routine.routine_id)
    assert persisted is not None
    assert persisted.state is RoutineState.NEEDS_ATTENTION
    assert persisted.consecutive_failures == 1
    assert persisted.active_occurrence_id is None
    assert persisted.next_due_at is None
    assert persisted.last_delivery_ids == (delivery.delivery_id,)


async def test_three_consecutive_failures_pause_a_recurring_routine(
    state_store: StateStore,
) -> None:
    store = state_store
    routine = await store.admit_scheduled_routine(routine_record())
    due = NOW
    for failures in (1, 2, 3):
        claimed = await store.claim_due_routine_occurrence(
            routine.agent_id,
            routine.routine_id,
            expected_revision=routine.revision,
            expected_due_at=due,
            claimed_at=due,
            claim_token=f"claim-failure-{failures}",
        )
        assert claimed is not None
        finalized = await store.finalize_routine_occurrence(
            routine.agent_id,
            claimed.occurrence_id,
            delivery_id=f"delivery-failure-{failures}",
            finalized_at=due + timedelta(seconds=1),
            failure_code="routine_test_failure",
        )
        assert finalized is not None and finalized[1] is not None
        persisted = await store.load_scheduled_routine(
            routine.agent_id, routine.routine_id
        )
        assert persisted is not None
        assert persisted.consecutive_failures == failures
        if failures < 3:
            # Fewer failures keep it running at its next slot.
            assert persisted.state is RoutineState.ACTIVE
            due += timedelta(hours=1)
            assert persisted.next_due_at == due
        else:
            assert persisted.state is RoutineState.NEEDS_ATTENTION
            assert persisted.next_due_at is None
            assert finalized[1].outcome.conclusion_state is OutcomeState.FAILED
    assert len(await store.list_deliveries(routine.agent_id)) == 3


async def test_successful_one_time_routine_completes(state_store: StateStore) -> None:
    store = state_store
    routine = await store.admit_scheduled_routine(
        routine_record(schedule=OnceSchedule(NOW))
    )
    claimed = await store.claim_due_routine_occurrence(
        routine.agent_id,
        routine.routine_id,
        expected_revision=routine.revision,
        expected_due_at=NOW,
        claimed_at=NOW,
        claim_token="claim-once",
    )
    assert claimed is not None
    run = await _bound_run(store, claimed, "run-routine-once")
    result = LoopExit(
        run_id=run.id,
        conversation_id=routine.conversation_id,
        kind=LoopExitKind.COMPLETED,
        reason="completed",
        created_at=NOW + timedelta(seconds=2),
        final_text="Data quality matters.",
        steps=1,
        usage=ModelUsage(cost_estimate=CostEstimate.complete(Decimal("0"))),
    )
    await store.complete(
        result,
        CanonicalMessage(
            role=MessageRole.ASSISTANT, content=(TextBlock("Data quality matters."),)
        ),
    )
    assert await store.mark_routine_occurrence_run_terminal(
        routine.agent_id, claimed.occurrence_id, run_id=run.id, terminal_at=NOW
    )
    finalized = await store.finalize_routine_occurrence(
        routine.agent_id,
        claimed.occurrence_id,
        delivery_id="delivery-once",
        finalized_at=NOW + timedelta(seconds=3),
    )
    assert finalized is not None and finalized[1] is not None
    assert finalized[1].outcome.conclusion_state is OutcomeState.SUCCEEDED
    persisted = await store.load_scheduled_routine(routine.agent_id, routine.routine_id)
    assert persisted is not None
    assert persisted.state is RoutineState.COMPLETED
    assert persisted.next_due_at is None
    assert await store.next_routine_deadline(routine.agent_id) is None


async def _bound_run(store: StateStore, claimed, run_id: str) -> RunInput:
    scope = execution_scope(claimed)
    bound = await store.bind_routine_occurrence_run(
        claimed.agent_id,
        claimed.occurrence_id,
        claim_token=claimed.claim_token,
        run_id=run_id,
        execution_scope=scope,
        bound_at=NOW + timedelta(seconds=1),
    )
    assert bound is not None
    instruction = "Read the exact admitted resource and report its current value."
    run = RunInput(
        id=run_id,
        agent_id=claimed.agent_id,
        message=instruction,
        created_at=NOW + timedelta(seconds=1),
        conversation_id="conversation-1",
        source_scope_ids=("source-1",),
        start=RunStartEnvelope(
            origin=RunOrigin.SCHEDULED_ROUTINE,
            instruction_authority=InstructionAuthority.FOREGROUND_AUTHORIZED,
            trusted_instruction_id="routine:routine-1:revision:1",
            trusted_instruction=instruction,
            instruction_digest="sha256:" + sha256(instruction.encode()).hexdigest(),
            untrusted_payload={},
            payload_digest="sha256:" + sha256(b"{}").hexdigest(),
            execution_scope=scope,
        ),
    )
    await store.start(run)
    await store.append(run.id, run.start_message())
    return run


async def test_manual_control_identity_is_stable_and_cannot_overlap(
    state_store: StateStore,
) -> None:
    store = state_store
    routine = await store.admit_scheduled_routine(routine_record())
    first = await store.claim_manual_routine_occurrence(
        routine.agent_id,
        routine.routine_id,
        expected_revision=routine.revision,
        authorized_control_call_id="control-1",
        claimed_at=NOW + timedelta(minutes=1),
        claim_token="manual-claim",
    )
    duplicate = await store.claim_manual_routine_occurrence(
        routine.agent_id,
        routine.routine_id,
        expected_revision=routine.revision,
        authorized_control_call_id="control-1",
        claimed_at=NOW + timedelta(minutes=2),
        claim_token="different-token",
    )
    overlapping = await store.claim_manual_routine_occurrence(
        routine.agent_id,
        routine.routine_id,
        expected_revision=routine.revision,
        authorized_control_call_id="control-2",
        claimed_at=NOW + timedelta(minutes=2),
        claim_token="overlap-token",
    )
    assert first is not None and duplicate is not None
    assert first.occurrence_id == duplicate.occurrence_id
    assert overlapping is None


async def test_stale_claim_recovery_fences_the_old_token(
    state_store: StateStore,
) -> None:
    store = state_store
    routine = await store.admit_scheduled_routine(routine_record())
    claimed = await store.claim_due_routine_occurrence(
        routine.agent_id,
        routine.routine_id,
        expected_revision=routine.revision,
        expected_due_at=NOW,
        claimed_at=NOW,
        claim_token="old-token",
    )
    assert claimed is not None
    recovered = await store.recover_stale_routine_occurrences(
        routine.agent_id,
        recovered_at=NOW + timedelta(seconds=31),
        claim_token_factory=lambda identity: f"recovered:{identity}",
    )
    assert len(recovered) == 1
    assert recovered[0].attempt_count == 2
    assert recovered[0].claim_token != "old-token"
    assert (
        await store.bind_routine_occurrence_run(
            routine.agent_id,
            claimed.occurrence_id,
            claim_token="old-token",
            run_id="run-old-token",
            execution_scope=execution_scope(recovered[0]),
            bound_at=NOW + timedelta(seconds=32),
        )
        is None
    )


async def test_terminal_result_sensitivity_reaches_the_inbox_without_a_ceiling(
    state_store: StateStore,
) -> None:
    store = state_store
    routine = await store.admit_scheduled_routine(routine_record())
    claimed = await store.claim_due_routine_occurrence(
        routine.agent_id,
        routine.routine_id,
        expected_revision=routine.revision,
        expected_due_at=NOW,
        claimed_at=NOW,
        claim_token="claim-sensitive",
    )
    assert claimed is not None
    scope = execution_scope(claimed)
    run_id = "run-routine-sensitive"
    bound = await store.bind_routine_occurrence_run(
        routine.agent_id,
        claimed.occurrence_id,
        claim_token="claim-sensitive",
        run_id=run_id,
        execution_scope=scope,
        bound_at=NOW + timedelta(seconds=1),
    )
    assert bound is not None
    run = RunInput(
        id=run_id,
        agent_id=routine.agent_id,
        message=routine.authorized_instruction,
        created_at=NOW + timedelta(seconds=1),
        conversation_id=routine.conversation_id,
        source_scope_ids=("source-1",),
        start=RunStartEnvelope(
            origin=RunOrigin.SCHEDULED_ROUTINE,
            instruction_authority=InstructionAuthority.FOREGROUND_AUTHORIZED,
            trusted_instruction_id="routine:routine-1:revision:1",
            trusted_instruction=routine.authorized_instruction,
            instruction_digest=routine.instruction_digest,
            untrusted_payload={},
            payload_digest="sha256:" + sha256(b"{}").hexdigest(),
            execution_scope=scope,
        ),
    )
    await store.start(run)
    await store.append(run.id, run.start_message())
    call = ToolCall(id="sensitive-read", name="data_sqlite_query", arguments={})
    await store.append(
        run.id,
        CanonicalMessage(role=MessageRole.ASSISTANT, tool_calls=(call,)),
    )
    await store.append(
        run.id,
        CanonicalMessage(
            role=MessageRole.TOOL,
            content=(
                ToolResultBlock(
                    call_id=call.id,
                    output={"kind": "data.query", "data": {"value": 42}},
                    sensitivity=ModelSensitivity.CONFIDENTIAL,
                    sensitivity_provenance={"authority": "current_resource"},
                    capability_id="data.query",
                    executor_id="data.query.executor",
                ),
            ),
        ),
    )
    result = LoopExit(
        run_id=run.id,
        conversation_id=routine.conversation_id,
        kind=LoopExitKind.COMPLETED,
        reason="completed",
        created_at=NOW + timedelta(seconds=2),
        final_text="The sensitive current value is 42.",
        steps=2,
        usage=ModelUsage(cost_estimate=CostEstimate.complete(Decimal("0"))),
    )
    await store.complete(
        result,
        CanonicalMessage(
            role=MessageRole.ASSISTANT,
            content=(TextBlock("The sensitive current value is 42."),),
        ),
    )
    terminal = await store.mark_routine_occurrence_run_terminal(
        routine.agent_id,
        claimed.occurrence_id,
        run_id=run.id,
        terminal_at=result.created_at,
    )
    assert terminal is not None
    finalized = await store.finalize_routine_occurrence(
        routine.agent_id,
        claimed.occurrence_id,
        delivery_id="delivery-sensitive",
        finalized_at=NOW + timedelta(seconds=3),
    )
    assert finalized is not None
    occurrence, delivery = finalized
    assert delivery is not None
    # A routine has no sensitivity ceiling: the result keeps its own
    # classification and the conversation's Inbox shows it.
    assert occurrence.disposition is RoutineOccurrenceDisposition.COMPLETED
    assert delivery.outcome.conclusion_state is OutcomeState.SUCCEEDED
    assert delivery.outcome.effective_sensitivity is ModelSensitivity.CONFIDENTIAL
    assert delivery.outcome.conclusion_preview == "The sensitive current value is 42."
    assert delivery.visibility_state is DeliveryState.AVAILABLE
    assert delivery.blocked_reason_code is None


async def test_terminal_failure_at_threshold_uses_its_one_conclusion_as_escalation(
    state_store: StateStore,
) -> None:
    store = state_store
    routine = await store.admit_scheduled_routine(
        routine_record(schedule=OnceSchedule(NOW))
    )
    claimed = await store.claim_due_routine_occurrence(
        routine.agent_id,
        routine.routine_id,
        expected_revision=routine.revision,
        expected_due_at=NOW,
        claimed_at=NOW,
        claim_token="claim-terminal-failure",
    )
    assert claimed is not None
    scope = execution_scope(claimed)
    run_id = "run-routine-threshold-failure"
    bound = await store.bind_routine_occurrence_run(
        routine.agent_id,
        claimed.occurrence_id,
        claim_token="claim-terminal-failure",
        run_id=run_id,
        execution_scope=scope,
        bound_at=NOW + timedelta(seconds=1),
    )
    assert bound is not None
    run = RunInput(
        id=run_id,
        agent_id=routine.agent_id,
        message=routine.authorized_instruction,
        created_at=NOW + timedelta(seconds=1),
        conversation_id=routine.conversation_id,
        source_scope_ids=("source-1",),
        start=RunStartEnvelope(
            origin=RunOrigin.SCHEDULED_ROUTINE,
            instruction_authority=InstructionAuthority.FOREGROUND_AUTHORIZED,
            trusted_instruction_id="routine:routine-1:revision:1",
            trusted_instruction=routine.authorized_instruction,
            instruction_digest=routine.instruction_digest,
            untrusted_payload={},
            payload_digest="sha256:" + sha256(b"{}").hexdigest(),
            execution_scope=scope,
        ),
    )
    await store.start(run)
    await store.append(run.id, run.start_message())
    failed = LoopExit(
        run_id=run.id,
        conversation_id=routine.conversation_id,
        kind=LoopExitKind.FAILED,
        reason="model_limit",
        created_at=NOW + timedelta(seconds=2),
        steps=1,
    )
    await store.finish(failed)
    terminal = await store.mark_routine_occurrence_run_terminal(
        routine.agent_id,
        claimed.occurrence_id,
        run_id=run.id,
        terminal_at=failed.created_at,
    )
    assert terminal is not None

    first = await store.finalize_routine_occurrence(
        routine.agent_id,
        claimed.occurrence_id,
        delivery_id="delivery-terminal-escalation",
        finalized_at=NOW + timedelta(seconds=3),
    )
    duplicate = await store.finalize_routine_occurrence(
        routine.agent_id,
        claimed.occurrence_id,
        delivery_id="delivery-terminal-duplicate",
        finalized_at=NOW + timedelta(seconds=4),
    )

    assert first is not None and duplicate is not None
    occurrence, delivery = first
    assert delivery is not None
    assert occurrence.failure_code == "routine_run_model_limit"
    assert delivery.outcome.resulting_run_id == run.id
    assert delivery.outcome.conclusion_state is OutcomeState.FAILED
    assert delivery.outcome.failure_code == "routine_run_model_limit"
    assert duplicate[1] == delivery
    assert len(await store.list_deliveries(routine.agent_id)) == 1
    persisted = await store.load_scheduled_routine(routine.agent_id, routine.routine_id)
    assert persisted is not None
    assert persisted.state is RoutineState.NEEDS_ATTENTION
    assert persisted.last_delivery_ids == (delivery.delivery_id,)


@pytest.mark.parametrize("case", ["repeatable", "effect", "unanswered"])
async def test_a_transient_failure_is_retried_only_when_every_call_may_repeat(
    state_store: StateStore, case: str
) -> None:
    store = state_store
    routine = await store.admit_scheduled_routine(routine_record())
    claimed = await store.claim_due_routine_occurrence(
        routine.agent_id,
        routine.routine_id,
        expected_revision=routine.revision,
        expected_due_at=NOW,
        claimed_at=NOW,
        claim_token="claim-first",
    )
    assert claimed is not None
    run = await _bound_run(store, claimed, "run-first")
    call = ToolCall(id="read", name="data_query", arguments={})
    await store.append(
        run.id, CanonicalMessage(role=MessageRole.ASSISTANT, tool_calls=(call,))
    )
    if case != "unanswered":
        await store.append(
            run.id,
            CanonicalMessage(
                role=MessageRole.TOOL,
                content=(
                    ToolResultBlock(
                        call_id=call.id,
                        output={"kind": "data.query", "data": {"value": 42}},
                        sensitivity=ModelSensitivity.INTERNAL,
                        sensitivity_provenance={"authority": "current_resource"},
                        capability_id="data.query",
                        executor_id="data.query.executor",
                    ),
                ),
            ),
        )
    await store.finish(
        LoopExit(
            run_id=run.id,
            conversation_id="conversation-1",
            kind=LoopExitKind.FAILED,
            reason="provider_unavailable",
            created_at=NOW + timedelta(seconds=2),
            steps=1,
            usage=ModelUsage(cost_estimate=CostEstimate.complete(Decimal("0"))),
        )
    )
    await store.mark_routine_occurrence_run_terminal(
        routine.agent_id,
        claimed.occurrence_id,
        run_id=run.id,
        terminal_at=NOW + timedelta(seconds=2),
    )
    contracts = dict(execution_scope(claimed).contract_bindings.capability_contracts)
    if case == "effect":
        del contracts["data.query"]

    async def finalize():
        return await store.finalize_routine_occurrence(
            routine.agent_id,
            claimed.occurrence_id,
            delivery_id="delivery-first",
            finalized_at=NOW + timedelta(seconds=3),
            repeatable=contracts,
        )

    finalized = await finalize()
    assert finalized is not None
    occurrence, delivery = finalized
    if case != "repeatable":
        assert occurrence.disposition is RoutineOccurrenceDisposition.TERMINAL_FAILED
        assert delivery is not None
        return
    assert occurrence.disposition is RoutineOccurrenceDisposition.RETRYABLE
    assert delivery is None and occurrence.retry_at is not None
    assert await finalize() is None

    async def claim(at):
        return await store.claim_routine_retry(
            routine.agent_id,
            claimed.occurrence_id,
            claimed_at=at,
            claim_token="claim-second",
        )

    assert await claim(occurrence.retry_at - timedelta(microseconds=1)) is None
    # Clearing history while it waits neither blocks the retry nor loses usage.
    await store.clear_conversations(routine.agent_id)
    second = await claim(occurrence.retry_at)
    assert second is not None and second.attempt_count == 2
    assert await claim(occurrence.retry_at) is None
    scope = execution_scope(second)
    assert (
        await store.bind_routine_occurrence_run(
            routine.agent_id,
            second.occurrence_id,
            claim_token="claim-first",
            run_id="run-stale",
            execution_scope=scope,
            bound_at=occurrence.retry_at,
        )
        is None
    )
    assert await _bound_run(store, second, "run-second")
