"""Scheduled routines run effects through the one loop and supervisor."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import pytest

from daita._json import FrozenJsonObject, canonical_json
from daita.artifacts.store import AgentHomeArtifactStore
from daita.capabilities import (
    AccessMode,
    CallProvenance,
    CapabilityRegistry,
    EffectEvidenceBasis,
    EffectObservation,
    EffectOutcome,
    ExecutionContractBindings,
    OperationalEffect,
    ToolLoadMode,
    ToolView,
)
from daita.capability_runtime import CapabilityRuntime, SideEffectPlan
from daita.distribution import DistributionOwner, OutcomeState
from daita.hosting.session_models import SessionModel, SessionModels
from daita.identity import AgentIdentity
from daita.llm.errors import ModelProviderError, ProviderErrorCode
from daita.llm.models import (
    FinishReason,
    ModelRequest,
    ModelResponse,
    ModelSensitivity,
    ModelUsage,
    ToolCall,
)
from daita.llm.pricing import CostEstimate
from daita.loop import (
    AgentLoop,
    LoopLimits,
    RunCancellationToken,
    RunSession,
    RunSessionOptions,
    RunSessionWriter,
)
from daita.routines.models import (
    IntervalSchedule,
    RoutineIntent,
    RoutineOccurrenceDisposition,
    RoutineState,
)
from daita.routines.owner import RoutineOwner
from daita.routines.supervisor import RoutineSupervisor
from daita.run_modes import MODE_POLICIES, RunMode
from tests.capabilities._effect_contract_support import _capability
from tests.capabilities._effect_receipt_support import STARTED_AT, _store
from tests.capabilities._effect_runtime_support import _EffectExecutor
from tests.routines._supervisor_support import _ids
from tests.support.capability_runtime import (
    StaticTestDomain,
    machine_scope_builder,
    presentation_metadata,
)
from tests.support.toolbox_model import ToolboxAwareMockModelProvider


class _Context:
    async def prepare(self, run, messages, tool_context, *, max_total_tokens=None):
        return None

    def project(
        self,
        snapshot,
        messages,
        *,
        step,
        tool_context,
        previous_request_input_tokens=None,
        remaining_tokens=None,
        request_input_growth_tokens=None,
        previous_response_output_tokens=None,
        remaining_steps=None,
    ):
        return ModelRequest(
            messages=messages,
            tools=tool_context.provider_definitions,
            sensitivity=ModelSensitivity.INTERNAL,
        )


class _DocumentDomain(StaticTestDomain):
    async def derive_call_provenance(
        self, run, call, capability, arguments, *, session=None
    ):
        return CallProvenance()


class _ActionDomain(StaticTestDomain):
    async def side_effect_plan(self, run, call, capability, execution, fingerprint):
        # Scheduled effects ask a person at the time, like the real domains.
        return SideEffectPlan(
            effect_intent=FrozenJsonObject.from_mapping(
                {"arguments": execution.arguments}
            ),
        )


class _RoutineExecutor(_EffectExecutor):
    async def execute(self, request):
        output = await super().execute(request)
        if self.mode == "not-applied":
            assert output.effect_observation is not None
            return replace(
                output,
                effect_observation=EffectObservation(
                    EffectOutcome.NOT_APPLIED,
                    EffectEvidenceBasis.ADAPTER_VERIFIED,
                    output.effect_observation.payload,
                ),
            )
        return output


async def _assignment(
    tmp_path: Path,
    *,
    basis=EffectEvidenceBasis.SERVER_REPORTED,
    mode="success",
    invoke=True,
    repeated=False,
    defer=False,
    read_only=False,
    through_tool=False,
    approvals=None,
    approval_seconds=0.0,
    denied=frozenset(),
    same_step=False,
    document=False,
    after_run=None,
    clock=None,
    outage=False,
):
    clock = clock or (lambda: STARTED_AT)
    store = await _store(tmp_path / "state.db")
    store._clock = clock
    identity_factory = _ids()
    capability = _capability()
    assert capability.effect_receipt_policy is not None
    capability = replace(
        capability,
        effect_receipt_policy=replace(
            capability.effect_receipt_policy, success_evidence_basis=basis
        ),
        access_mode=(
            AccessMode.WRITE
            if basis is EffectEvidenceBasis.ADAPTER_VERIFIED
            else AccessMode.NONE
        ),
        operational_effect=(
            OperationalEffect.MUTATE_DATA
            if basis is EffectEvidenceBasis.ADAPTER_VERIFIED
            else OperationalEffect.EXTERNAL_ACTION
        ),
    )
    if read_only:
        capability = replace(
            capability,
            access_mode=AccessMode.NONE,
            operational_effect=OperationalEffect.NONE,
            effect_receipt_policy=None,
        )
    from collections.abc import Mapping

    properties = capability.input_schema["properties"]
    assert isinstance(properties, Mapping)
    capability = replace(
        capability,
        input_schema={
            **dict(capability.input_schema),
            "properties": {**dict(properties), "value": {"type": "integer"}},
        },
    )
    view = ToolView(
        name="test_action",
        capability_id=capability.id,
        description=capability.description,
        presentation=presentation_metadata(load_mode=ToolLoadMode.ON_DEMAND),
    )
    domain = _ActionDomain((capability,), (view,))
    executor = _RoutineExecutor(store=store, mode=mode, basis=basis)
    from daita.domains.data.export_capabilities import (
        FILE_WRITE_CAPABILITY_ID,
        FileWriteExecutor,
        artifact_capability_declarations,
    )

    declarations = artifact_capability_declarations(include_local_edit=False)
    document_capability = next(
        item
        for item in declarations.capabilities
        if item.id == FILE_WRITE_CAPABILITY_ID
    )
    # An outputs-only projection of file_write keeps this domain to the one
    # executor these assignments use.
    create_view = next(
        item
        for item in declarations.tool_views
        if document_capability.id in dict(item.mode_capability_ids).values()
    )
    document_view = ToolView(
        name=create_view.name,
        capability_id=document_capability.id,
        description=document_capability.description,
        presentation=create_view.presentation,
    )
    document_domain = _DocumentDomain(
        (document_capability,), (document_view,), domain_owner_id="artifact"
    )
    if await store.load_identity() is None:
        await store.initialize_identity(
            AgentIdentity("agent-effect", "effect-test", clock())
        )
    artifacts = await AgentHomeArtifactStore.open(
        agent_id="agent-effect",
        agent_home=tmp_path,
        registry=store,
        clock=clock,
    )
    usage = ModelUsage(cost_estimate=CostEstimate.complete(Decimal("0")))
    second = ToolCall(
        "action-two", view.name, {"target": "admitted-target", "value": 2}
    )
    script: list[ModelResponse | ModelProviderError] = (
        [
            ModelResponse(
                usage=usage,
                finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=(
                    ToolCall("action-one", view.name, {"target": "admitted-target"}),
                    *((second,) if same_step else ()),
                ),
            )
        ]
        if invoke
        else []
    )
    if repeated:
        script.append(
            ModelResponse(
                usage=usage,
                finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=(
                    ToolCall(
                        "action-two",
                        view.name,
                        {"target": "admitted-target", "value": 2},
                    ),
                ),
            )
        )
    script.append(
        ModelProviderError(ProviderErrorCode.PROVIDER_UNAVAILABLE)
        if outage
        else ModelResponse(
            usage=usage,
            finish_reason=FinishReason.STOP,
            text="The assignment is finished.",
        )
    )
    if document:
        script.insert(
            0,
            ModelResponse(
                usage=usage,
                finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=(
                    ToolCall(
                        "partial-report",
                        document_view.name,
                        {
                            "name": "report.md",
                            "content": "Research completed; pending action evidence.",
                        },
                    ),
                ),
            ),
        )
    model = ToolboxAwareMockModelProvider(script, complete_pricing=True)
    registry: CapabilityRegistry | None = None

    async def read_contracts(**kwargs):
        assert kwargs["connector_binding_ids"] == ()
        current_registry = registry
        assert current_registry is not None
        return ExecutionContractBindings(
            capability_contracts={
                key: current_registry.contract_digest(key)
                for key in kwargs["capability_ids"]
            },
            model_routes={
                key: "sha256:" + "c" * 64 for key in kwargs["model_route_ids"]
            },
        )

    limits = LoopLimits(max_total_tokens=10000, max_estimated_cost_usd=Decimal("1"))
    distribution = DistributionOwner(agent_id="agent-effect", store=store)
    owner = RoutineOwner(agent_id="agent-effect", store=store, clock=clock)
    from daita.capabilities import (
        ApprovalDecision,
        CapabilityDeclarations,
    )
    from daita.routines.capabilities import (
        ROUTINE_DOMAIN_OWNER_ID,
        RoutineCapabilityDomain,
        routine_capability_declarations,
    )

    lifecycle = routine_capability_declarations(owner)
    routine_domain = RoutineCapabilityDomain(
        CapabilityDeclarations(
            domain_owner_id=ROUTINE_DOMAIN_OWNER_ID,
            capabilities=lifecycle.capabilities,
            executor_ids=tuple(item.executor_id for item in lifecycle.capabilities),
            tool_views=lifecycle.tool_views,
        ),
        owner,
    )
    registry = CapabilityRegistry(
        declarations=(
            domain.declarations,
            routine_domain.declarations,
            document_domain.declarations,
        ),
        executors=(executor, *lifecycle.executors, FileWriteExecutor()),
    )

    async def approve(request):
        if approvals is not None:
            approvals.append(request)
        await asyncio.sleep(approval_seconds)  # a person reading the card
        if request.call_id in denied:
            return ApprovalDecision.DENY
        return ApprovalDecision.APPROVE

    runtime = CapabilityRuntime(
        registry,
        (domain, routine_domain, document_domain),
        effect_receipts=store,
        artifacts=artifacts,
        execution_contract_reader=read_contracts,
        limits=limits,
        approval_handler=approve,
        clock=clock,
    )
    intent = RoutineIntent(
        title="Exact external assignment",
        prompt="Invoke the exact admitted action and report its evidence.",
        schedule=IntervalSchedule(3600, STARTED_AT),
        run_immediately=True,
    )
    proposal = (
        await owner.prepare(
            intent, conversation_id="conversation-effect", identity="create-effect"
        )
    ).routine
    if through_tool:
        from tests.support.capability_runtime import execute_projected

        origin = (await store.load("run-effect")).run
        outcome = await execute_projected(
            runtime,
            origin,
            (
                ToolCall(
                    "create-effect",
                    "routine_save",
                    {
                        "title": intent.title,
                        "prompt": intent.prompt,
                        "schedule": {
                            "kind": "interval",
                            "interval_seconds": 3600,
                            "anchor_at": STARTED_AT.isoformat(),
                        },
                        "run_immediately": True,
                    },
                ),
            ),
        )
        assert not outcome.ordered_results[0].is_error, outcome.ordered_results[
            0
        ].output
        (routine,) = await store.list_scheduled_routines("agent-effect")
    else:
        routine = await owner.save(
            await owner.prepare(
                intent, conversation_id="conversation-effect", identity="create-effect"
            )
        )
    loop = AgentLoop(
        model=model,
        context_builder=_Context(),
        tools=runtime,
        transcripts=store,
        limits=limits,
        clock=clock,
    )

    async def execute_run(occurrence, run):
        # As the host runs a routine: in a session, so a card stops its clock.
        session = RunSession(
            run=run,
            writer=RunSessionWriter(store, run, bind_predecessor=False),
            absolute_deadline=asyncio.get_running_loop().time()
            + MODE_POLICIES[run.mode].wall_seconds(limits.max_wall_time_seconds),
            cancellation=RunCancellationToken(),
            options=RunSessionOptions(requester=intent.title),
        )
        prepared = await loop.prepare(session)
        assert run.execution_scope is not None
        bound = await store.bind_routine_occurrence_run(
            "agent-effect",
            occurrence.occurrence_id,
            claim_token=occurrence.claim_token,
            run_id=run.id,
            execution_scope=run.execution_scope,
            bound_at=clock(),
        )
        assert bound is not None
        result = await loop.run(session.with_prepared(prepared))
        if after_run is not None:
            await after_run(store, run, result)
        return result

    supervisor = RoutineSupervisor(
        agent_id="agent-effect",
        store=store,
        owner=owner,
        runtime=runtime,
        distribution=distribution,
        artifacts=artifacts,
        execute_run=execute_run,
        machine_scope=machine_scope_builder(
            agent_id="agent-effect", registry=registry, contracts=read_contracts
        ),
        models=SessionModels(SessionModel(route_ids=(model.provider_id,))),
        per_run_max_tokens=limits.max_total_tokens,
        per_run_max_cost_usd=limits.max_estimated_cost_usd,
        clock=clock,
        id_factory=identity_factory,
        # Every capability, so only what a run did can stop its retry.
        repeatable=lambda: {
            key: registry.contract_digest(key) for key in registry.capability_ids
        },
    )
    assert routine.active_occurrence_id is not None
    occurrence = await store.load_routine_occurrence(
        "agent-effect", routine.active_occurrence_id
    )
    assert occurrence is not None
    if not defer:
        await supervisor._run_claimed(occurrence)
    inspection = await owner.inspect(routine.routine_id)
    assert inspection is not None
    return store, owner, runtime, executor, model, inspection, proposal, supervisor


@pytest.mark.parametrize(
    "basis", (EffectEvidenceBasis.ADAPTER_VERIFIED, EffectEvidenceBasis.SERVER_REPORTED)
)
async def test_routine_effect_asks_at_the_time_and_records_one_authenticated_receipt(
    tmp_path, basis, monkeypatch
):
    from daita.capabilities import ApprovalRequest

    # The card stays open past the run's whole time limit, which it never uses.
    routine = MODE_POLICIES[RunMode.ROUTINE]
    monkeypatch.setitem(
        MODE_POLICIES, RunMode.ROUTINE, replace(routine, run_seconds=2.0)
    )
    approvals: list[ApprovalRequest] = []
    store, owner, runtime, executor, model, inspection, proposal, supervisor = (
        await _assignment(
            tmp_path, basis=basis, approvals=approvals, approval_seconds=3.0
        )
    )
    try:
        assert [item.capability_id for item in approvals] == ["test.action"]
        occurrence = inspection.recent_occurrences[0]
        assert occurrence.disposition is RoutineOccurrenceDisposition.COMPLETED
        assert executor.calls == 1
        assert len(occurrence.effect_receipt_ids) == 1
        receipt = await store.load_effect_receipt(
            "agent-effect", occurrence.effect_receipt_ids[0]
        )
        assert receipt is not None and receipt.outcome is EffectOutcome.SUCCEEDED
        assert receipt.evidence_basis is basis
        # Approved at the time, so no standing grant authorized the receipt.
        assert receipt.capability_grant_digest is None
        delivery = (await store.list_deliveries("agent-effect"))[0]
        assert delivery.outcome.conclusion_state is OutcomeState.SUCCEEDED
        assert delivery.outcome.effect_receipt_ids == occurrence.effect_receipt_ids
        assert inspection.routine.next_due_at == STARTED_AT + timedelta(hours=1)
    finally:
        await store.close()


async def test_speech_alone_performs_no_action_and_records_no_receipt(tmp_path):
    store, owner, runtime, executor, model, inspection, proposal, supervisor = (
        await _assignment(tmp_path, invoke=False)
    )
    try:
        occurrence = inspection.recent_occurrences[0]
        assert occurrence.disposition is RoutineOccurrenceDisposition.COMPLETED
        assert occurrence.effect_receipt_ids == () and executor.calls == 0
    finally:
        await store.close()


@pytest.mark.parametrize(
    "mode,basis,receipt_outcome,failure",
    (
        (
            "disconnect",
            EffectEvidenceBasis.SERVER_REPORTED,
            EffectOutcome.UNCERTAIN,
            "outcome_effect_uncertain",
        ),
        (
            "bad-output",
            EffectEvidenceBasis.SERVER_REPORTED,
            EffectOutcome.UNCERTAIN,
            "outcome_effect_uncertain",
        ),
        (
            "bad-output",
            EffectEvidenceBasis.ADAPTER_VERIFIED,
            EffectOutcome.SUCCEEDED,
            "outcome_effect_result_invalid",
        ),
    ),
)
async def test_uncertain_or_unusable_required_effect_never_reports_success(
    tmp_path, mode, basis, receipt_outcome, failure
):
    store, owner, runtime, executor, model, inspection, proposal, supervisor = (
        await _assignment(tmp_path, mode=mode, basis=basis)
    )
    try:
        occurrence = inspection.recent_occurrences[0]
        assert occurrence.disposition is RoutineOccurrenceDisposition.TERMINAL_FAILED
        assert occurrence.failure_code == failure
        assert executor.calls == 1
        receipt = await store.load_effect_receipt(
            "agent-effect", occurrence.effect_receipt_ids[0]
        )
        assert receipt is not None and receipt.outcome is receipt_outcome
        if receipt_outcome is EffectOutcome.UNCERTAIN:
            assert inspection.routine.state is RoutineState.PAUSED
    finally:
        await store.close()


@pytest.mark.parametrize(
    "mode, state",
    (("success", RoutineState.ACTIVE), ("disconnect", RoutineState.PAUSED)),
)
async def test_a_run_that_wrote_or_may_have_is_not_retried_after_an_outage(
    tmp_path, mode, state
):
    store, owner, runtime, executor, model, inspection, proposal, supervisor = (
        await _assignment(tmp_path, mode=mode, outage=True)
    )
    try:
        (occurrence,) = inspection.recent_occurrences
        assert occurrence.disposition is RoutineOccurrenceDisposition.TERMINAL_FAILED
        assert executor.calls == 1
        assert inspection.routine.state is state
        assert len(await store.list_deliveries("agent-effect")) == 1
    finally:
        await store.close()


async def test_each_distinct_operation_in_an_occurrence_asks_and_is_receipted(
    tmp_path,
):
    from daita.capabilities import ApprovalRequest

    approvals: list[ApprovalRequest] = []
    store, owner, runtime, executor, model, inspection, proposal, supervisor = (
        await _assignment(tmp_path, repeated=True, approvals=approvals)
    )
    try:
        assert [item.call_id for item in approvals] == ["action-one", "action-two"]
        assert executor.calls == 2
        assert len(await store.list_effect_receipts("agent-effect")) == 2
    finally:
        await store.close()


async def test_a_denial_stops_the_other_writes_in_its_step(tmp_path):
    from daita.capabilities import ApprovalRequest

    approvals: list[ApprovalRequest] = []
    store, owner, runtime, executor, model, inspection, proposal, supervisor = (
        await _assignment(
            tmp_path, same_step=True, approvals=approvals, denied={"action-one"}
        )
    )
    try:
        # The second write in the step is neither asked for nor performed.
        assert [item.call_id for item in approvals] == ["action-one"]
        assert executor.calls == 0
        assert await store.list_effect_receipts("agent-effect") == ()
        occurrence = inspection.recent_occurrences[0]
        assert occurrence.disposition is RoutineOccurrenceDisposition.TERMINAL_FAILED
        assert occurrence.failure_code == "routine_run_approval_denied"
    finally:
        await store.close()


async def test_uncertainty_blocks_resume_after_reopen(
    tmp_path,
):
    from daita.routines.models import RoutineControlAction
    from daita.storage.sqlite import SQLiteStateStore
    from daita.storage.sqlite_records import EffectUnresolvedError

    store, owner, runtime, executor, model, inspection, proposal, supervisor = (
        await _assignment(tmp_path, mode="disconnect")
    )
    routine = inspection.routine
    with pytest.raises(EffectUnresolvedError):
        await owner.control(
            routine.routine_id,
            expected_revision=routine.revision,
            action=RoutineControlAction.RESUME,
            authorized_control_call_id="explicit-resume",
        )
    await store.close()
    reopened = await SQLiteStateStore.open(
        tmp_path / "state.db", clock=lambda: STARTED_AT
    )
    try:
        with pytest.raises(EffectUnresolvedError) as blocked:
            await reopened.transition_scheduled_routine(
                "agent-effect",
                routine.routine_id,
                expected_revision=routine.revision,
                state=RoutineState.ACTIVE,
                transitioned_at=STARTED_AT,
            )
        assert (
            blocked.value.receipt_ids
            == inspection.recent_occurrences[0].effect_receipt_ids
        )
        assert len(await reopened.list_effect_receipts("agent-effect")) == 1
        assert executor.calls == 1
    finally:
        await reopened.close()


async def test_existing_unrelated_routine_can_finish_while_uncertain_routine_stays_blocked(
    tmp_path,
):
    from daita.routines.models import RoutineControlAction
    from daita.storage.sqlite_records import EffectUnresolvedError

    store, owner, runtime, executor, model, inspection, proposal, supervisor = (
        await _assignment(tmp_path, mode="disconnect", defer=True)
    )
    try:
        independent = await store.admit_scheduled_routine(
            replace(
                proposal,
                routine_id="routine-earlier-independent",
                schedule=IntervalSchedule(3600, STARTED_AT + timedelta(hours=1)),
            )
        )
        await supervisor._run_claimed(inspection.recent_occurrences[0])
        failed = await owner.inspect(inspection.routine.routine_id)
        assert failed is not None and failed.routine.state is RoutineState.PAUSED
        with pytest.raises(EffectUnresolvedError):
            await owner.control(
                failed.routine.routine_id,
                expected_revision=failed.routine.revision,
                action=RoutineControlAction.RUN_NOW,
                authorized_control_call_id="blocked-run-now",
            )
        executor.mode = "success"
        usage = ModelUsage(cost_estimate=CostEstimate.complete(Decimal("0")))
        model.replace_script(
            (
                ModelResponse(
                    usage=usage,
                    finish_reason=FinishReason.TOOL_CALLS,
                    tool_calls=(
                        ToolCall(
                            "independent-action",
                            "test_action",
                            {"target": "admitted-target"},
                        ),
                    ),
                ),
                ModelResponse(
                    usage=usage,
                    finish_reason=FinishReason.STOP,
                    text="The independent action completed.",
                ),
            )
        )
        independent = await owner.control(
            independent.routine_id,
            expected_revision=independent.revision,
            action=RoutineControlAction.RUN_NOW,
            authorized_control_call_id="independent-run-now",
        )
        assert independent.active_occurrence_id is not None
        occurrence = await store.load_routine_occurrence(
            "agent-effect", independent.active_occurrence_id
        )
        assert occurrence is not None
        await supervisor._run_claimed(occurrence)
        completed = await owner.inspect(independent.routine_id)
        assert (
            completed is not None
            and completed.recent_occurrences[0].disposition
            is RoutineOccurrenceDisposition.COMPLETED
        )
        assert executor.calls == 2
        assert (
            len(await store.list_effect_receipts("agent-effect", unresolved_only=True))
            == 1
        )
    finally:
        await store.close()


async def test_known_nonapplication_is_receipted_and_left_resolved(
    tmp_path,
):
    store, owner, runtime, executor, model, inspection, proposal, supervisor = (
        await _assignment(
            tmp_path,
            mode="not-applied",
            basis=EffectEvidenceBasis.ADAPTER_VERIFIED,
            repeated=True,
        )
    )
    try:
        receipts = await store.list_effect_receipts("agent-effect")
        assert executor.calls == len(receipts) == 2
        assert {item.outcome for item in receipts} == {EffectOutcome.NOT_APPLIED}
        assert not any(item.unresolved for item in receipts)
    finally:
        await store.close()


async def test_bound_run_can_dispatch_after_its_initial_claim_lease(
    tmp_path, monkeypatch
):
    now = STARTED_AT
    store, owner, runtime, executor, model, inspection, proposal, supervisor = (
        await _assignment(tmp_path, defer=True, clock=lambda: now)
    )
    generate = model.generate

    async def slow_model(request):
        nonlocal now
        response = await generate(request)
        now += timedelta(seconds=31)
        return response

    monkeypatch.setattr(model, "generate", slow_model)
    try:
        await supervisor._run_claimed(inspection.recent_occurrences[0])
        updated = await owner.inspect(inspection.routine.routine_id)
        assert updated is not None
        assert (
            updated.recent_occurrences[0].disposition
            is RoutineOccurrenceDisposition.COMPLETED
        )
        receipts = await store.list_effect_receipts("agent-effect")
        assert executor.calls == len(receipts) == 1
        assert receipts[0].outcome is EffectOutcome.SUCCEEDED
    finally:
        await store.close()


async def test_a_recovered_claim_prevents_reservation_and_dispatch(tmp_path):
    now = STARTED_AT
    store, owner, runtime, executor, model, inspection, proposal, supervisor = (
        await _assignment(tmp_path, defer=True, clock=lambda: now)
    )
    try:
        now += timedelta(hours=1)
        stale = inspection.recent_occurrences[0]
        # Recovery gives the expired claim a new token; its old holder can't bind.
        await store.recover_stale_routine_occurrences(
            "agent-effect",
            recovered_at=now,
            claim_token_factory=lambda occurrence_id: "routine-claim-recovered",
        )
        await supervisor._run_claimed(stale)
        updated = await owner.inspect(inspection.routine.routine_id)
        assert updated is not None
        assert updated.recent_occurrences[0].reserved_run_id is None
        assert executor.calls == 0
        assert await store.list_effect_receipts("agent-effect") == ()
    finally:
        await store.close()


async def test_source_free_effect_free_assignment_uses_the_same_occurrence_path(
    tmp_path,
):
    store, owner, runtime, executor, model, inspection, proposal, supervisor = (
        await _assignment(tmp_path, read_only=True, invoke=False)
    )
    try:
        assert (
            inspection.recent_occurrences[0].disposition
            is RoutineOccurrenceDisposition.COMPLETED
        )
        # The occurrence's run records the scope it started with.
        terminal_run_id = inspection.recent_occurrences[0].terminal_run_id
        assert terminal_run_id is not None
        scope = (await store.load(terminal_run_id)).run.execution_scope
        assert (
            scope is not None
            and scope.allowed_source_ids
            == scope.allowed_resource_ids
            == scope.allowed_connector_binding_ids
            == ()
        )
        assert scope.capability_grants == ()
        assert inspection.recent_occurrences[0].effect_receipt_ids == ()
        assert executor.calls == 0 and len(model.logical_requests) == 1
    finally:
        await store.close()


@pytest.mark.parametrize(
    "basis", (EffectEvidenceBasis.ADAPTER_VERIFIED, EffectEvidenceBasis.SERVER_REPORTED)
)
async def test_immediate_assignment_confirms_creation_then_asks_before_its_effect(
    tmp_path, basis
):
    from daita.capabilities import ApprovalRequest

    approvals: list[ApprovalRequest] = []
    store, owner, runtime, executor, model, inspection, proposal, supervisor = (
        await _assignment(
            tmp_path,
            through_tool=True,
            approvals=approvals,
            basis=basis,
        )
    )
    try:
        assert [item.capability_id for item in approvals] == [
            "routines.create",
            "test.action",
        ]
        assert (
            inspection.recent_occurrences[0].disposition
            is RoutineOccurrenceDisposition.COMPLETED
        )
        assert executor.calls == 1
        assert inspection.routine.occurrence_count == 1
        # The one confirm card says the routine also runs now.
        assert str(approvals[0].arguments["schedule"]).startswith("Now, then every")
    finally:
        await store.close()


@pytest.mark.parametrize("crash_before_terminal", (False, True))
async def test_failed_assignment_keeps_authenticated_partial_artifacts(
    tmp_path, crash_before_terminal
):
    async def recover_missing_terminal(store, run, result):
        import sqlite3

        # Emulate process loss after the durable tool results, before the loop's
        # terminal write. Use the same recovery entry point as Agent.open.
        with sqlite3.connect(store.path) as connection:
            connection.execute("UPDATE runs SET result = NULL WHERE id = ?", (run.id,))
            connection.execute(
                "DELETE FROM messages WHERE run_id = ? AND position = "
                "(SELECT MAX(position) FROM messages WHERE run_id = ?)",
                (run.id, run.id),
            )
        recovered = await store.recover_unfinished_runs(
            "agent-effect", created_at=STARTED_AT
        )
        recovered_run = next(item for item in recovered if item.run_id == run.id)
        assert recovered_run.artifacts == result.artifacts

    store, owner, runtime, executor, model, inspection, proposal, supervisor = (
        await _assignment(
            tmp_path,
            mode="disconnect",
            document=True,
            after_run=recover_missing_terminal if crash_before_terminal else None,
        )
    )
    try:
        occurrence = inspection.recent_occurrences[0]
        assert occurrence.disposition is RoutineOccurrenceDisposition.TERMINAL_FAILED
        assert occurrence.failure_code == "outcome_effect_uncertain"
        delivery = (await store.list_deliveries("agent-effect"))[0]
        assert len(delivery.outcome.artifact_references) == 1
        assert (
            delivery.outcome.artifact_references[0].producing_run_id
            == occurrence.terminal_run_id
        )
        assert delivery.outcome.effect_receipt_ids == occurrence.effect_receipt_ids
        assert executor.calls == 1
    finally:
        await store.close()


def _older_result(output):
    """The result as a version without ``approved_by_person`` saved it."""

    reference = dict(output["effect_receipt"])
    del reference["approved_by_person"]
    return {**output, "effect_receipt": reference}


def _other_outcome(output):
    reference = {**output["effect_receipt"], "outcome": "not_applied"}
    return {**output, "effect_receipt": reference}


@pytest.mark.parametrize(
    "saved, failure",
    (
        (
            lambda output: {"receipt_id": "a receipt ID alone is not evidence"},
            "outcome_effect_result_invalid",
        ),
        (_other_outcome, "outcome_effect_result_invalid"),
        (_older_result, None),
    ),
)
async def test_only_a_result_that_matches_its_receipt_satisfies_an_effect_requirement(
    tmp_path, saved, failure
):
    import sqlite3

    from daita.llm.models import MessageRole, ToolResultBlock
    from daita.storage.sqlite_codecs import decode_message, encode_message

    async def rewrite_result(store, run, result):
        with sqlite3.connect(store.path) as connection:
            for position, data in connection.execute(
                "SELECT position, data FROM messages WHERE run_id = ?", (run.id,)
            ):
                message = decode_message(data)
                if message.role is not MessageRole.TOOL:
                    continue
                block = message.content[0]
                if isinstance(block, ToolResultBlock) and block.call_id == "action-one":
                    output = saved(block.output)
                    digest = sha256(canonical_json(output).encode()).hexdigest()
                    forged = replace(
                        block, output=output, output_sha256=f"sha256:{digest}"
                    )
                    connection.execute(
                        "UPDATE messages SET data = ? WHERE run_id = ? AND position = ?",
                        (
                            encode_message(replace(message, content=(forged,))),
                            run.id,
                            position,
                        ),
                    )

    store, owner, runtime, executor, model, inspection, proposal, supervisor = (
        await _assignment(
            tmp_path,
            after_run=rewrite_result,
        )
    )
    try:
        assert inspection.recent_occurrences[0].failure_code == failure
        receipt = (await store.list_effect_receipts("agent-effect"))[0]
        assert receipt.outcome is EffectOutcome.SUCCEEDED and executor.calls == 1
    finally:
        await store.close()


async def test_human_resolution_keeps_observation_and_requires_explicit_future_work(
    tmp_path,
):
    from daita.routines.models import RoutineControlAction
    from daita.storage.sqlite_records import EffectResolution, EffectResolutionDecision

    store, owner, runtime, executor, model, inspection, proposal, supervisor = (
        await _assignment(
            tmp_path,
            mode="disconnect",
        )
    )
    try:
        receipt = (await store.list_effect_receipts("agent-effect"))[0]
        resolved = await store.resolve_effect_receipt(
            "agent-effect",
            EffectResolution(
                receipt_id=receipt.receipt_id,
                receipt_digest=receipt.receipt_digest,
                decision=EffectResolutionDecision.ALLOW_FUTURE_WORK,
                approving_principal_id="agent:agent-effect",
                control_id="foreground-reviewed-resolution",
                resolved_at=STARTED_AT,
                note="Reviewed external state; allow future authorized work.",
            ),
        )
        assert resolved.outcome is EffectOutcome.UNCERTAIN
        assert (
            resolved.receipt_digest == receipt.receipt_digest
            and not resolved.unresolved
        )
        current = await owner.inspect(proposal.routine_id)
        assert current is not None and current.routine.state is RoutineState.PAUSED
        assert executor.calls == 1 and current.routine.active_occurrence_id is None
        resumed = await owner.control(
            proposal.routine_id,
            expected_revision=current.routine.revision,
            action=RoutineControlAction.RESUME,
            authorized_control_call_id="explicit-resume",
        )
        assert (
            resumed.state is RoutineState.ACTIVE
            and resumed.active_occurrence_id is None
        )
        assert executor.calls == 1
        usage = ModelUsage(cost_estimate=CostEstimate.complete(Decimal("0")))
        model.replace_script(
            (
                ModelResponse(
                    usage=usage,
                    finish_reason=FinishReason.TOOL_CALLS,
                    tool_calls=(
                        ToolCall(
                            "new-authorized-action",
                            "test_action",
                            {"target": "admitted-target"},
                        ),
                    ),
                ),
                ModelResponse(
                    usage=usage,
                    finish_reason=FinishReason.STOP,
                    text="The new invocation completed.",
                ),
            )
        )
        executor.mode = "success"
        claimed = await owner.control(
            proposal.routine_id,
            expected_revision=resumed.revision,
            action=RoutineControlAction.RUN_NOW,
            authorized_control_call_id="new-explicit-run",
        )
        assert claimed.active_occurrence_id is not None
        occurrence = await store.load_routine_occurrence(
            "agent-effect", claimed.active_occurrence_id
        )
        assert occurrence is not None
        await supervisor._run_claimed(occurrence)
        receipts = await store.list_effect_receipts("agent-effect")
        assert executor.calls == len(receipts) == 2
        assert len({item.operation_key for item in receipts}) == 2
        assert (
            await store.load_effect_receipt("agent-effect", receipt.receipt_id)
        ) == resolved
    finally:
        await store.close()


async def test_recovery_disable_survives_delayed_failed_occurrence_finalization(
    tmp_path,
):
    from daita.storage.sqlite_records import EffectResolution, EffectResolutionDecision

    async def resolve_before_finalization(store, run, result):
        receipt = (await store.list_effect_receipts("agent-effect", run_id=run.id))[0]
        await store.resolve_effect_receipt(
            "agent-effect",
            EffectResolution(
                receipt_id=receipt.receipt_id,
                receipt_digest=receipt.receipt_digest,
                decision=EffectResolutionDecision.CLOSE_WITHOUT_RETRY,
                approving_principal_id="agent:agent-effect",
                control_id="foreground-disable-after-review",
                resolved_at=STARTED_AT,
                note="Accept the unknown result and permanently close this assignment.",
            ),
        )

    store, owner, runtime, executor, model, inspection, proposal, supervisor = (
        await _assignment(
            tmp_path,
            mode="disconnect",
            after_run=resolve_before_finalization,
        )
    )
    try:
        assert inspection.routine.state is RoutineState.DISABLED
        assert (
            inspection.routine.active_occurrence_id is None
            and inspection.routine.next_due_at is None
        )
        assert (
            inspection.recent_occurrences[0].disposition
            is RoutineOccurrenceDisposition.TERMINAL_FAILED
        )
        assert executor.calls == 1
        assert (
            await store.list_effect_receipts("agent-effect", unresolved_only=True) == ()
        )
        delivery = (await store.list_deliveries("agent-effect"))[0]
        assert delivery.outcome.conclusion_state is OutcomeState.FAILED
        assert "did not meet" in delivery.outcome.conclusion_preview
        assert "The assignment is finished" not in delivery.outcome.conclusion_preview
    finally:
        await store.close()
