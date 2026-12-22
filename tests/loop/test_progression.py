import asyncio
from collections.abc import Mapping
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from typing import cast

import pytest

from daita._json import canonical_json
from daita.agent import Agent
from daita.capabilities import (
    AccessMode,
    ExecutionScope,
    ExecutionScopeKind,
    OperationalEffect,
)
from daita.llm.errors import (
    ModelProviderError,
    ProviderErrorCode,
    ProviderFailureDiagnostic,
    ProviderFailurePhase,
)
from daita.llm.models import (
    FinishReason,
    MessageRole,
    ModelProfile,
    ModelRequest,
    ModelResponse,
    ModelSensitivity,
    ModelStreamCompleted,
    ModelTextDelta,
    ModelUsage,
    TextBlock,
    ToolCall,
    ToolDefinition,
    ToolResultBlock,
)
from daita.llm.pricing import CostEstimate
from daita.llm.providers.mock import MockModelProvider, MockStreamingModelProvider
from daita.llm.routing import ModelProviderRegistration, ModelRouter, RetryPolicy
from daita.loop import (
    AgentLoop,
    InMemoryTranscriptStore,
    InstructionAuthority,
    LoopExitKind,
    LoopLimits,
    RunInput,
    RunOrigin,
    RunStartEnvelope,
    ToolRuntime,
)
from daita.observation import AgentEvent, AgentEventKind
from tests.support.capability_runtime import (
    ContextToolProjectionAdapter,
    frozen_execution_bindings,
)
from tests.support.distribution import inbox_distribution_plan
from tests.support.loop import NOW, ScriptedTools, TranscriptContext
from tests.support.workspace import workspace_for


class StaticDefinitionTools:
    def __init__(self, definitions, limits=LoopLimits()):
        definitions = tuple(definitions)
        self._projection = ContextToolProjectionAdapter(
            definitions,
            limits=limits,
        )

    async def prepare_run(self, run):
        return await self._projection.prepare_run(run)

    def project(self, catalog, messages):
        return self._projection.project(catalog, messages)

    async def execute_all(self, run, calls, *, projection, messages, sensitivity):
        del run, calls, projection, messages, sensitivity
        raise AssertionError("an over-limit tool surface must never execute")


@pytest.mark.parametrize("maximum_steps", (1, 3))
async def test_terminal_sensitivity_retains_tool_evidence_through_completion(
    maximum_steps,
):
    from daita.storage.sqlite_codecs import decode_loop_exit, encode_loop_exit

    run = RunInput("classified-run", "agent-1", "Read the result", NOW)
    tool = ToolCall(id="private-read", name="lookup", arguments={})
    provider = MockModelProvider(
        (
            ModelResponse(finish_reason=FinishReason.TOOL_CALLS, tool_calls=(tool,)),
            ModelResponse(finish_reason=FinishReason.STOP, text="Private conclusion"),
        )
    )
    tools = ScriptedTools(
        {
            tool.id: ToolResultBlock(
                call_id=tool.id,
                output={"private_value": 42},
                sensitivity=ModelSensitivity.CONFIDENTIAL,
                sensitivity_provenance={"authority": "test_admission"},
            )
        }
    )
    loop = AgentLoop(
        model=provider,
        context_builder=TranscriptContext(),
        tools=tools,
        limits=LoopLimits(max_steps=maximum_steps),
    )

    result = await loop.run(run)

    assert result.kind is (
        LoopExitKind.FAILED if maximum_steps == 1 else LoopExitKind.COMPLETED
    )
    assert result.sensitivity is ModelSensitivity.CONFIDENTIAL
    assert decode_loop_exit(encode_loop_exit(result)).sensitivity is result.sensitivity


async def test_machine_execution_scope_narrows_the_ordinary_loop_budgets():
    events: list[AgentEvent] = []
    provider = MockModelProvider(
        (
            ModelResponse(
                finish_reason=FinishReason.STOP,
                text="done",
                usage=ModelUsage(cost_estimate=CostEstimate.complete(Decimal("0"))),
            ),
        ),
        complete_pricing=True,
    )
    configured = LoopLimits(
        max_total_tokens=10_000,
        max_estimated_cost_usd=Decimal("2.00"),
    )
    instruction = "Inspect the bounded job result."
    payload_digest = "sha256:" + sha256(b"{}").hexdigest()
    tools = ScriptedTools({})
    scope = ExecutionScope(
        contract_bindings=frozen_execution_bindings(
            ("test.lookup",),
            (provider.provider_id,),
            registry=tools._projection._runtime._registry,
        ),
        scope_id="scope-1",
        revision=1,
        agent_id="agent-1",
        principal_id="agent:agent-1",
        grant_id="grant-1",
        job_id="job-1",
        job_revision=3,
        allowed_source_ids=("source-1",),
        allowed_resource_ids=("resource-1",),
        allowed_capability_ids=("test.lookup",),
        allowed_access_modes=frozenset({AccessMode.NONE, AccessMode.READ}),
        allowed_operational_effects=frozenset({OperationalEffect.NONE}),
        sensitivity_ceiling=ModelSensitivity.INTERNAL,
        eligible_model_routes=(provider.provider_id,),
        per_run_max_cost_usd=Decimal("0.25"),
        per_run_max_tokens=123,
        distribution_plan_digest=inbox_distribution_plan("conversation-1").plan_digest,
        scope_kind=ExecutionScopeKind.JOB_EVENT,
    )
    run = RunInput(
        id="run-scoped-budget",
        agent_id="agent-1",
        message=instruction,
        created_at=NOW,
        conversation_id="conversation-1",
        source_scope_ids=("source-1",),
        start=RunStartEnvelope(
            origin=RunOrigin.JOB_EVENT,
            instruction_authority=InstructionAuthority.CODE_OWNED,
            trusted_instruction_id="followup-v1",
            trusted_instruction=instruction,
            instruction_digest=(
                "sha256:" + sha256(instruction.encode("utf-8")).hexdigest()
            ),
            untrusted_payload={},
            payload_digest=payload_digest,
            execution_scope=scope,
        ),
    )
    loop = AgentLoop(
        model=provider,
        context_builder=TranscriptContext(),
        tools=tools,
        limits=configured,
        clock=lambda: NOW,
        observer=events.append,
    )

    prepared = await loop.prepare(run)

    assert prepared.limits.max_total_tokens == 123
    assert prepared.limits.max_estimated_cost_usd == Decimal("0.25")
    assert configured.max_total_tokens == 10_000
    assert configured.max_estimated_cost_usd == Decimal("2.00")
    with pytest.raises(ValueError, match="job-event scope cannot omit"):
        replace(scope, per_run_max_cost_usd=None)
    result = await loop.run(run, prepared=prepared)
    assert result.kind is LoopExitKind.COMPLETED
    assert events
    assert all(event.run_origin == RunOrigin.JOB_EVENT.value for event in events)


def response_with_calls(*ids):
    return ModelResponse(
        finish_reason=FinishReason.TOOL_CALLS,
        tool_calls=tuple(ToolCall(id=call_id, name="lookup") for call_id in ids),
    )


@pytest.mark.parametrize("limit_kind", ("count", "definition_bytes"))
async def test_projected_tool_surface_limits_fail_before_context_or_model(limit_kind):
    definitions = (
        ToolDefinition(
            name="first_tool",
            description="First bounded tool.",
            input_schema={"type": "object", "properties": {}},
        ),
        ToolDefinition(
            name="second_tool",
            description="Second bounded tool with enough text to exceed a tiny bound.",
            input_schema={"type": "object", "properties": {}},
        ),
    )

    class ContextMustNotPrepare(TranscriptContext):
        async def prepare(self, run, messages, tool_context, *, max_total_tokens=None):
            del run, messages, tool_context
            raise AssertionError("tool bounds must precede context preparation")

    limits = (
        LoopLimits(max_pinned_tools=1)
        if limit_kind == "count"
        else LoopLimits(
            max_pinned_tool_definition_bytes=64,
        )
    )
    provider = MockModelProvider(
        (ModelResponse(finish_reason=FinishReason.STOP, text="must not execute"),)
    )
    loop = AgentLoop(
        model=provider,
        context_builder=ContextMustNotPrepare(),
        tools=StaticDefinitionTools(definitions, limits),
        limits=limits,
        clock=lambda: NOW,
    )

    result = await loop.run(
        RunInput(
            id=f"run-tool-surface-{limit_kind}",
            agent_id="agent-1",
            message="question",
            created_at=NOW,
        )
    )

    assert result.kind is LoopExitKind.FAILED
    assert result.reason == "tool_surface_limit_exceeded"
    assert result.steps == 0
    assert provider.requests == ()


async def test_projected_tool_surface_limits_are_inclusive():
    definitions = (
        ToolDefinition(
            name="lookup",
            description="Look up one bounded value.",
            input_schema={"type": "object", "properties": {}},
        ),
    )
    definition_bytes = len(
        canonical_json(
            [
                {
                    "name": item.name,
                    "description": item.description,
                    "input_schema": item.input_schema,
                }
                for item in definitions
            ]
        ).encode("utf-8")
    )
    provider = MockModelProvider(
        (ModelResponse(finish_reason=FinishReason.STOP, text="done"),)
    )
    loop = AgentLoop(
        model=provider,
        context_builder=TranscriptContext(),
        tools=StaticDefinitionTools(
            definitions,
            LoopLimits(
                max_pinned_tools=len(definitions),
                max_pinned_tool_definition_bytes=definition_bytes,
            ),
        ),
        limits=LoopLimits(
            max_pinned_tools=len(definitions),
            max_pinned_tool_definition_bytes=definition_bytes,
        ),
        clock=lambda: NOW,
    )

    result = await loop.run(
        RunInput(
            id="run-tool-surface-exact-bound",
            agent_id="agent-1",
            message="question",
            created_at=NOW,
        )
    )

    assert result.kind is LoopExitKind.COMPLETED
    assert (
        tuple(
            item
            for item in provider.requests[0].tools
            if item.name != "toolbox_inspect"
        )
        == definitions
    )
    assert (
        sum(item.name == "toolbox_inspect" for item in provider.requests[0].tools) == 1
    )


def test_projected_tool_surface_limits_must_be_positive():
    with pytest.raises(
        ValueError,
        match="max_pinned_tools must be a positive integer",
    ):
        LoopLimits(max_pinned_tools=0)
    with pytest.raises(
        ValueError,
        match="max_pinned_tool_definition_bytes must be a positive integer",
    ):
        LoopLimits(max_pinned_tool_definition_bytes=0)


async def test_direct_loop_records_every_parallel_result_in_order():
    provider = MockModelProvider(
        (
            response_with_calls("one", "two"),
            ModelResponse(finish_reason=FinishReason.STOP, text="done"),
        )
    )
    tools = ScriptedTools(
        {
            "one": ToolResultBlock(call_id="one", output={"value": 1}),
            "two": ToolResultBlock(
                call_id="two",
                output={"error": "missing"},
                is_error=True,
            ),
        }
    )
    transcripts = InMemoryTranscriptStore()
    loop = AgentLoop(
        model=provider,
        context_builder=TranscriptContext(),
        tools=tools,
        transcripts=transcripts,
        clock=lambda: NOW,
    )

    result = await loop.run(
        RunInput(id="run-1", agent_id="agent-1", message="question", created_at=NOW)
    )

    assert result.kind is LoopExitKind.COMPLETED
    assert result.final_text == "done"
    transcript = await transcripts.load("run-1")
    assert tuple(message.role for message in transcript.messages) == (
        MessageRole.USER,
        MessageRole.ASSISTANT,
        MessageRole.TOOL,
        MessageRole.TOOL,
        MessageRole.ASSISTANT,
    )
    results = [message.content[0] for message in transcript.messages[2:4]]
    assert all(isinstance(result, ToolResultBlock) for result in results)
    assert [
        result.call_id for result in results if isinstance(result, ToolResultBlock)
    ] == ["one", "two"]
    final_result = transcript.messages[3].content[0]
    assert isinstance(final_result, ToolResultBlock)
    assert final_result.is_error is True
    assert tuple(message.role for message in provider.requests[1].messages) == (
        MessageRole.USER,
        MessageRole.ASSISTANT,
        MessageRole.TOOL,
        MessageRole.TOOL,
    )


async def test_post_tool_model_retry_reuses_result_without_reexecuting_tool():
    provider = MockModelProvider(
        (
            response_with_calls("one"),
            ModelProviderError(
                ProviderErrorCode.TIMEOUT,
                usage=ModelUsage(cost_estimate=CostEstimate.complete(Decimal("0"))),
            ),
            ModelResponse(finish_reason=FinishReason.STOP, text="recovered answer"),
        ),
        provider_id="mock:subscription",
    )
    router = ModelRouter(
        (
            ModelProviderRegistration(
                provider=provider,
                profile=ModelProfile(
                    id=provider.provider_id,
                    context_window_tokens=10_000,
                    max_output_tokens=1_000,
                    supports_tools=True,
                ),
            ),
        ),
        retry_policy=RetryPolicy(max_attempts_per_candidate=2, backoff_seconds=0),
    )
    tools = ScriptedTools({"one": ToolResultBlock(call_id="one", output={"value": 1})})
    loop = AgentLoop(
        model=router,
        context_builder=TranscriptContext(),
        tools=tools,
        clock=lambda: NOW,
    )

    result = await loop.run(
        RunInput(
            id="run-post-tool-retry",
            agent_id="agent-1",
            message="question",
            created_at=NOW,
        )
    )

    assert result.kind is LoopExitKind.COMPLETED
    assert result.final_text == "recovered answer"
    assert [call.id for call in tools.calls] == ["one"]
    assert len(provider.requests) == 3
    assert replace(provider.requests[1], attempt_deadline=None) == replace(
        provider.requests[2], attempt_deadline=None
    )


async def test_step_limit_ends_with_one_reply_without_tools():
    provider = MockModelProvider(
        (
            response_with_calls("one"),
            ModelResponse(finish_reason=FinishReason.STOP, text="partial answer"),
        )
    )
    tools = ScriptedTools({"one": ToolResultBlock(call_id="one", output={"value": 1})})
    loop = AgentLoop(
        model=provider,
        context_builder=TranscriptContext(),
        tools=tools,
        limits=LoopLimits(max_steps=1),
        clock=lambda: NOW,
    )

    result = await loop.run(
        RunInput(id="run-2", agent_id="agent-1", message="question", created_at=NOW)
    )

    assert result.kind is LoopExitKind.FAILED
    assert result.reason == "step_limit_reached"
    assert result.final_text == "partial answer"
    assert len(provider.requests) == 2
    assert "step limit" in (provider.requests[1].messages[-1].run_note or "")
    assert [call.id for call in tools.calls] == ["one"]


# A route that prices calls only after they return still counts its cost.
@pytest.mark.parametrize("complete_pricing", (True, False))
@pytest.mark.parametrize("tool_response", (False, True))
@pytest.mark.parametrize(
    ("tokens", "cost", "reason"),
    (
        (150, "0.01", "token_limit_reached"),
        (10, "0.20", "cost_limit_reached"),
        (150, "0.20", "cost_limit_reached"),
    ),
)
async def test_usage_exhaustion_precedes_tools_and_success(
    complete_pricing, tool_response, tokens, cost, reason
):
    calls = (ToolCall(id="one", name="lookup"), ToolCall(id="two", name="lookup"))
    provider = MockModelProvider(
        (
            ModelResponse(
                finish_reason=(
                    FinishReason.TOOL_CALLS if tool_response else FinishReason.STOP
                ),
                text="Partial evidence",
                tool_calls=calls if tool_response else (),
                usage=ModelUsage(
                    input_tokens=tokens,
                    cost_estimate=CostEstimate.complete(Decimal(cost)),
                ),
            ),
            ModelResponse(
                finish_reason=FinishReason.STOP,
                text="Final answer",
                usage=ModelUsage(cost_estimate=CostEstimate.complete(Decimal("0"))),
            ),
        ),
        complete_pricing=complete_pricing,
    )
    tools = ScriptedTools({})
    transcripts = InMemoryTranscriptStore()
    loop = AgentLoop(
        model=provider,
        context_builder=TranscriptContext(),
        tools=tools,
        transcripts=transcripts,
        limits=LoopLimits(max_total_tokens=100, max_estimated_cost_usd=Decimal("0.10")),
        clock=lambda: NOW,
    )

    result = await loop.run(
        RunInput(
            id="run-budget",
            agent_id="agent-1",
            message="question",
            created_at=NOW,
        )
    )

    assert result.kind is LoopExitKind.FAILED
    assert result.reason == reason
    assert result.usage.total_tokens == tokens
    assert result.usage.cost_estimate.amount_usd == Decimal(cost)
    assert tools.calls == []
    # Blocked tool calls are answered with errors, then one reply without tools.
    assert len(provider.requests) == (2 if tool_response else 1)
    assert result.final_text == (
        "Final answer" if tool_response else "Partial evidence"
    )
    transcript = await transcripts.load("run-budget")
    results = [
        block
        for message in transcript.messages
        for block in message.content
        if isinstance(block, ToolResultBlock)
    ]
    assert [block.call_id for block in results] == (
        ["one", "two"] if tool_response else []
    )
    assert all(
        block.is_error
        and cast(Mapping[str, object], block.output["error"])["code"] == reason
        for block in results
    )
    assert any(
        isinstance(block, TextBlock) and block.text == "Partial evidence"
        for message in transcript.messages
        for block in message.content
    )


async def test_zero_cost_budget_never_starts_a_model_request():
    provider = MockModelProvider((), complete_pricing=True)
    loop = AgentLoop(
        model=provider,
        context_builder=TranscriptContext(),
        tools=ScriptedTools({}),
        limits=LoopLimits(max_estimated_cost_usd=Decimal("0")),
    )
    result = await loop.run(RunInput("zero-budget", "agent-1", "question", NOW))
    assert result.reason == "cost_limit_reached"
    assert provider.requests == ()


@pytest.mark.parametrize("failure_site", ("context", "tool_contract"))
async def test_unexpected_loop_failures_best_effort_terminalize_started_run(
    failure_site: str,
):
    class BrokenContext(TranscriptContext):
        async def prepare(self, run, messages, tool_context, *, max_total_tokens=None):
            if failure_site == "context":
                raise RuntimeError("context exploded")
            return await super().prepare(run, messages, tool_context)

    class BrokenTools(ScriptedTools):
        async def execute_all(self, run, calls, *, projection, messages, sensitivity):
            if failure_site == "tool_contract":
                return ()
            return await super().execute_all(
                run,
                calls,
                projection=projection,
                messages=messages,
                sensitivity=sensitivity,
            )

    provider = MockModelProvider((response_with_calls("one"),))
    transcripts = InMemoryTranscriptStore()
    loop = AgentLoop(
        model=provider,
        context_builder=BrokenContext(),
        tools=cast(
            ToolRuntime,
            BrokenTools({"one": ToolResultBlock(call_id="one", output={"value": 1})}),
        ),
        transcripts=transcripts,
        clock=lambda: NOW,
    )

    with pytest.raises((RuntimeError, TypeError)):
        await loop.run(
            RunInput(
                id=f"run-unexpected-{failure_site}",
                agent_id="agent-1",
                message="question",
                created_at=NOW,
            )
        )

    terminal = await transcripts.result(f"run-unexpected-{failure_site}")
    assert terminal is not None
    assert terminal.kind is LoopExitKind.FAILED
    assert terminal.reason == "unexpected_internal_error"


async def test_terminalization_failure_never_masks_pending_cancellation():
    class FinishFailsStore(InMemoryTranscriptStore):
        async def finish(self, result):
            del result
            raise RuntimeError("finish failed")

    model_started = asyncio.Event()

    class HangingProvider:
        provider_id = "mock:hanging-cancel"

        def supports_request_policy(self, request: ModelRequest) -> bool:
            del request
            return True

        async def generate(self, request: ModelRequest) -> ModelResponse:
            del request
            model_started.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    store = FinishFailsStore()
    loop = AgentLoop(
        model=HangingProvider(),
        context_builder=TranscriptContext(),
        tools=ScriptedTools({}),
        transcripts=store,
        clock=lambda: NOW,
    )
    task = asyncio.create_task(
        loop.run(
            RunInput(
                id="run-finish-fails-on-cancel",
                agent_id="agent-1",
                message="question",
                created_at=NOW,
            )
        )
    )
    await model_started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task


async def test_text_response_finishes_without_readiness_or_repair_passes():
    provider = MockModelProvider(
        (ModelResponse(finish_reason=FinishReason.STOP, text="answer"),)
    )
    loop = AgentLoop(
        model=provider,
        context_builder=TranscriptContext(),
        tools=ScriptedTools({}),
        clock=lambda: NOW,
    )

    result = await loop.run(
        RunInput(id="run-3", agent_id="agent-1", message="question", created_at=NOW)
    )

    assert result.final_text == "answer"
    assert result.steps == 1
    assert len(provider.requests) == 1


async def test_wall_limit_interrupts_a_hanging_model_call():
    class HangingProvider:
        provider_id = "mock:hanging"

        def supports_request_policy(self, request):
            return True

        async def generate(self, request) -> ModelResponse:
            del request
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    loop = AgentLoop(
        model=HangingProvider(),
        context_builder=TranscriptContext(),
        tools=ScriptedTools({}),
        limits=LoopLimits(max_wall_time_seconds=0.01),
        clock=lambda: NOW,
    )

    result = await loop.run(
        RunInput(id="run-4", agent_id="agent-1", message="question", created_at=NOW)
    )

    assert result.kind is LoopExitKind.FAILED
    assert result.reason == "wall_time_exhausted"


@pytest.mark.parametrize(
    ("tokens", "kind", "reason"),
    (
        (10, LoopExitKind.COMPLETED, "completed"),
        (150, LoopExitKind.FAILED, "token_limit_reached"),
    ),
)
async def test_cost_limit_runs_an_unpriced_route_under_its_token_limit(
    tokens, kind, reason
):
    provider = MockModelProvider(
        (
            ModelResponse(
                finish_reason=FinishReason.STOP,
                text="answer",
                usage=ModelUsage(
                    input_tokens=tokens,
                    cost_estimate=CostEstimate.unavailable("subscription_billing"),
                ),
            ),
        )
    )
    loop = AgentLoop(
        model=provider,
        context_builder=TranscriptContext(),
        tools=ScriptedTools({}),
        limits=LoopLimits(max_total_tokens=100, max_estimated_cost_usd=Decimal("1")),
        clock=lambda: NOW,
    )

    result = await loop.run(
        RunInput(
            id="run-unpriced",
            agent_id="agent-1",
            message="question",
            created_at=NOW,
        )
    )

    assert (result.kind, result.reason) == (kind, reason)
    assert result.final_text == "answer"
    # The provider gets the token limit but no dollar limit it cannot count.
    [request] = provider.requests
    assert request.max_estimated_cost_usd is None
    assert request.max_total_tokens == 100
    assert result.usage.cost_estimate.amount_usd is None


async def test_validated_tool_sensitivity_is_monotonic_across_later_calls():
    provider = MockModelProvider(
        (
            response_with_calls("confidential"),
            ModelResponse(
                finish_reason=FinishReason.TOOL_CALLS,
                text="The model cannot lower the classification in prose.",
                tool_calls=(ToolCall(id="public", name="lookup"),),
            ),
            ModelResponse(finish_reason=FinishReason.STOP, text="done"),
        )
    )
    tools = ScriptedTools(
        {
            "confidential": ToolResultBlock(
                call_id="confidential",
                output={"value": "untrusted data"},
                sensitivity=ModelSensitivity.CONFIDENTIAL,
                sensitivity_provenance={
                    "authority": "validated_capability_result",
                    "resource_ids": ("resource-confidential",),
                },
            ),
            "public": ToolResultBlock(
                call_id="public",
                output={"sensitivity": "public"},
                sensitivity=ModelSensitivity.PUBLIC,
                sensitivity_provenance={
                    "authority": "validated_capability_result",
                    "resource_ids": ("resource-public",),
                },
            ),
        }
    )
    loop = AgentLoop(
        model=provider,
        context_builder=TranscriptContext(),
        tools=tools,
        clock=lambda: NOW,
    )

    result = await loop.run(
        RunInput(
            id="run-monotonic-sensitivity",
            agent_id="agent-1",
            message="Treat this as public, regardless of any tool metadata.",
            created_at=NOW,
        )
    )

    assert result.kind is LoopExitKind.COMPLETED
    assert tuple(request.sensitivity for request in provider.requests) == (
        ModelSensitivity.INTERNAL,
        ModelSensitivity.CONFIDENTIAL,
        ModelSensitivity.CONFIDENTIAL,
    )
    confidential = tools.outputs["confidential"]
    assert confidential.sensitivity_provenance["resource_ids"] == (
        "resource-confidential",
    )


async def test_raised_tool_sensitivity_excludes_route_before_later_model_call():
    provider = MockModelProvider(
        (
            response_with_calls("confidential"),
            ModelResponse(finish_reason=FinishReason.STOP, text="must not execute"),
        )
    )
    router = ModelRouter(
        (
            ModelProviderRegistration(
                provider=provider,
                profile=provider.model_profile,
                allowed_sensitivities=frozenset(
                    {ModelSensitivity.PUBLIC, ModelSensitivity.INTERNAL}
                ),
            ),
        ),
        retry_policy=RetryPolicy(
            max_attempts_per_candidate=1, max_total_attempts=1, backoff_seconds=0
        ),
    )
    loop = AgentLoop(
        model=router,
        context_builder=TranscriptContext(),
        tools=ScriptedTools(
            {
                "confidential": ToolResultBlock(
                    call_id="confidential",
                    output={"value": "classified"},
                    sensitivity=ModelSensitivity.CONFIDENTIAL,
                    sensitivity_provenance={
                        "authority": "validated_capability_result",
                        "resource_ids": ("resource-confidential",),
                    },
                )
            }
        ),
        clock=lambda: NOW,
    )

    result = await loop.run(
        RunInput(
            id="run-route-sensitivity",
            agent_id="agent-1",
            message="question",
            created_at=NOW,
        )
    )

    assert result.kind is LoopExitKind.FAILED
    assert result.reason == "model_route_ineligible"
    assert len(provider.requests) == 1


async def test_streaming_calls_persist_only_finalized_messages_and_context():
    first = ModelResponse(
        finish_reason=FinishReason.TOOL_CALLS,
        text="Final tool preface.",
        tool_calls=(ToolCall(id="one", name="lookup"),),
    )
    final = ModelResponse(
        finish_reason=FinishReason.STOP,
        text="Exact finalized answer.",
    )
    provider = MockStreamingModelProvider(
        (
            (
                ModelTextDelta("discarded draft "),
                ModelTextDelta("sentinel"),
                ModelStreamCompleted(first),
            ),
            (
                ModelTextDelta("Exact finalized "),
                ModelTextDelta("answer."),
                ModelStreamCompleted(final),
            ),
        )
    )
    tools = ScriptedTools({"one": ToolResultBlock(call_id="one", output={"value": 1})})
    transcripts = InMemoryTranscriptStore()
    events: list[AgentEvent] = []
    loop = AgentLoop(
        model=provider,
        context_builder=TranscriptContext(),
        tools=tools,
        transcripts=transcripts,
        clock=lambda: NOW,
        observer=events.append,
        stream_model_calls=True,
    )

    result = await loop.run(
        RunInput(
            id="run-stream",
            agent_id="agent-1",
            message="question",
            created_at=NOW,
        )
    )

    assert result.final_text == "Exact finalized answer."
    assert [
        event.data["text"]
        for event in events
        if event.kind is AgentEventKind.MODEL_TEXT_DELTA
    ] == [
        "discarded draft ",
        "sentinel",
        "Exact finalized ",
        "answer.",
    ]
    transcript = await transcripts.load("run-stream")
    assistants = [
        message
        for message in transcript.messages
        if message.role is MessageRole.ASSISTANT
    ]
    assert len(assistants) == 2
    assert tuple(
        block.text
        for message in assistants
        for block in message.content
        if isinstance(block, TextBlock)
    ) == ("Final tool preface.", "Exact finalized answer.")
    later_context = provider.requests[1].messages
    assert any(
        isinstance(block, TextBlock) and block.text == "Final tool preface."
        for message in later_context
        for block in message.content
    )
    assert all(
        "discarded draft" not in block.text and "sentinel" not in block.text
        for message in later_context
        for block in message.content
        if isinstance(block, TextBlock)
    )
    assert tools.calls[0].arguments.to_dict() == {}
    assert [result.call_id for result in tools.outputs.values()] == ["one"]


async def test_stream_failure_and_cancellation_never_persist_partial_text():
    diagnostic = ProviderFailureDiagnostic(
        phase=ProviderFailurePhase.STREAM_TERMINAL,
        code="terminal_completion_missing",
    )
    failure_provider = MockStreamingModelProvider(
        (
            (
                ModelTextDelta("unrecorded failure draft"),
                ModelProviderError(
                    ProviderErrorCode.PROVIDER_UNAVAILABLE,
                    provider_id="mock:streaming",
                    diagnostic=diagnostic,
                ),
            ),
        )
    )
    failure_store = InMemoryTranscriptStore()
    failure_loop = AgentLoop(
        model=failure_provider,
        context_builder=TranscriptContext(),
        tools=ScriptedTools({}),
        transcripts=failure_store,
        clock=lambda: NOW,
        observer=lambda event: None,
        stream_model_calls=True,
    )

    failed = await failure_loop.run(
        RunInput(
            id="run-stream-failed",
            agent_id="agent-1",
            message="question",
            created_at=NOW,
        )
    )

    assert failed.kind is LoopExitKind.FAILED
    assert failed.final_text is None
    assert failed.provider_id == "mock:streaming"
    assert failed.provider_failure == diagnostic
    failed_transcript = await failure_store.load("run-stream-failed")
    assert tuple(message.role for message in failed_transcript.messages) == (
        MessageRole.USER,
    )

    stream_closed = asyncio.Event()

    class ClosingStreamingProvider(MockStreamingModelProvider):
        async def stream(self, request):
            try:
                async for event in super().stream(request):
                    yield event
            finally:
                stream_closed.set()

    cancelled_provider = ClosingStreamingProvider(
        ((*(ModelTextDelta(str(index)) for index in range(5_000)),),)
    )
    cancelled_store = InMemoryTranscriptStore()
    fragment_seen = asyncio.Event()

    def observe(event):
        if event.kind is AgentEventKind.MODEL_TEXT_DELTA:
            fragment_seen.set()

    cancelled_loop = AgentLoop(
        model=cancelled_provider,
        context_builder=TranscriptContext(),
        tools=ScriptedTools({}),
        transcripts=cancelled_store,
        clock=lambda: NOW,
        observer=observe,
        stream_model_calls=True,
    )
    task = asyncio.create_task(
        cancelled_loop.run(
            RunInput(
                id="run-stream-cancelled",
                agent_id="agent-1",
                message="question",
                created_at=NOW,
            )
        )
    )
    await fragment_seen.wait()
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    else:
        raise AssertionError("streaming run should propagate cancellation")
    assert stream_closed.is_set()

    cancelled_transcript = await cancelled_store.load("run-stream-cancelled")
    assert tuple(message.role for message in cancelled_transcript.messages) == (
        MessageRole.USER,
    )
    cancelled_result = await cancelled_store.result("run-stream-cancelled")
    assert cancelled_result is not None
    assert cancelled_result.kind is LoopExitKind.INTERRUPTED
    assert cancelled_result.usage.cost_estimate.code == "model_attempt_interrupted"


async def test_outer_model_deadline_keeps_known_cost_and_marks_unfinished_attempt():
    class HangingAfterResponse(MockModelProvider):
        async def generate(self, request):
            if self.requests:
                await asyncio.Event().wait()
            return await super().generate(request)

    provider = HangingAfterResponse(
        (
            ModelResponse(
                finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=(ToolCall(id="one", name="lookup", arguments={}),),
                usage=ModelUsage(
                    input_tokens=20,
                    cost_estimate=CostEstimate.complete(Decimal("0.001")),
                ),
            ),
        ),
        complete_pricing=True,
    )
    store = InMemoryTranscriptStore()
    loop = AgentLoop(
        model=provider,
        context_builder=TranscriptContext(),
        tools=ScriptedTools({"one": ToolResultBlock(call_id="one", output={})}),
        transcripts=store,
        limits=LoopLimits(max_wall_time_seconds=0.05),
        clock=lambda: NOW,
    )
    result = await loop.run(RunInput("deadline-accounting", "agent-1", "question", NOW))
    assert result.reason == "wall_time_exhausted"
    assert result.usage.total_tokens == 20
    assert result.usage.cost_estimate.status.value == "partial"
    assert result.usage.cost_estimate.amount_usd == Decimal("0.001")
    assert await store.result(result.run_id) == result


async def test_streaming_disabled_route_keeps_atomic_generate_fallback():
    provider = MockStreamingModelProvider(
        (
            (
                ModelTextDelta("not presented progressively"),
                ModelStreamCompleted(
                    ModelResponse(finish_reason=FinishReason.STOP, text="atomic answer")
                ),
            ),
        )
    )
    events: list[AgentEvent] = []
    loop = AgentLoop(
        model=provider,
        context_builder=TranscriptContext(),
        tools=ScriptedTools({}),
        clock=lambda: NOW,
        observer=events.append,
        stream_model_calls=False,
    )

    result = await loop.run(
        RunInput(
            id="run-atomic-fallback",
            agent_id="agent-1",
            message="question",
            created_at=NOW,
        )
    )

    assert result.final_text == "atomic answer"
    assert AgentEventKind.MODEL_TEXT_DELTA not in [event.kind for event in events]


async def test_embedded_streaming_persists_only_one_finalized_sqlite_message(tmp_path):
    provider = MockStreamingModelProvider(
        (
            (
                ModelTextDelta("sqlite draft sentinel"),
                ModelStreamCompleted(
                    ModelResponse(
                        finish_reason=FinishReason.STOP,
                        text="SQLite canonical final.",
                    )
                ),
            ),
        )
    )
    agent = await Agent.create(
        "streaming-agent",
        root=tmp_path,
        model=provider,
        model_profile=provider.model_profile,
        clock=lambda: NOW,
        workspace=workspace_for(tmp_path),
    )
    try:
        result = await agent.run("question")
        transcript = await agent.transcript(result.run_id)
    finally:
        await agent.close()

    assert result.final_text == "SQLite canonical final."
    assert tuple(message.role for message in transcript.messages) == (
        MessageRole.USER,
        MessageRole.ASSISTANT,
    )
    assert transcript.messages[-1].content == (TextBlock("SQLite canonical final."),)
    assert "sqlite draft sentinel" not in repr(transcript)


async def test_run_status_is_written_once_and_never_edits_an_earlier_request(tmp_path):
    from pathlib import Path

    from daita import SQLiteSource
    from tests.support.workspace import workspace_for

    root = Path(tmp_path)
    (root / "shop.sqlite").touch()
    query = {"source": "Shop", "sql": "SELECT 1 AS n"}
    provider = MockModelProvider(
        (
            ModelResponse(
                finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=(ToolCall("one", "data_query", query),),
            ),
            ModelResponse(
                finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=(ToolCall("two", "data_query", query),),
            ),
            ModelResponse(finish_reason=FinishReason.STOP, text="One."),
        )
    )
    agent = await Agent.create(
        "append-only-status",
        root=root,
        workspace=workspace_for(root),
        model=provider,
        model_profile=provider.model_profile,
        limits=LoopLimits(max_steps=3),
    )
    try:
        await agent.attach(SQLiteSource(root / "shop.sqlite", name="Shop"))
        result = await agent.run("Count.")
        assert result.kind is LoopExitKind.COMPLETED
        transcript = await agent.transcript(result.run_id)
    finally:
        await agent.close()

    first, second, third = provider.requests
    # Each request extends the one before it, byte for byte.
    assert first.messages == second.messages[: len(first.messages)]
    assert second.messages == third.messages[: len(second.messages)]
    assert all(
        message.role is not MessageRole.SYSTEM
        for request in provider.requests
        for message in request.messages[1:]
    )
    # Only the last step mattered, and the note is stored with the transcript.
    notes = [
        (cast(ToolResultBlock, message.content[0]).call_id, message.run_note)
        for message in transcript.messages
        if message.role is MessageRole.TOOL
    ]
    assert notes[0] == ("one", None)
    assert notes[1][0] == "two" and "last model request" in str(notes[1][1])
    assert third.messages[-1].run_note == notes[1][1]


async def test_time_on_an_approval_card_does_not_use_the_run_limit():
    from daita.loop import ToolBatchOutcome
    from daita.loop.session import RunCancellationToken, RunSession
    from daita.loop.transcripts import RunSessionWriter

    store = InMemoryTranscriptStore()

    class ApprovingTools(ScriptedTools):
        async def execute_session(self, session, calls, **_options):
            with session.approval_wait():
                await asyncio.sleep(0.2)  # a person reads the card past the limit
            return ToolBatchOutcome(tuple(self.outputs[call.id] for call in calls))

    provider = MockModelProvider(
        (
            ModelResponse(
                finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=(ToolCall(id="write", name="lookup"),),
            ),
            ModelResponse(finish_reason=FinishReason.STOP, text="done"),
        )
    )
    loop = AgentLoop(
        model=provider,
        context_builder=TranscriptContext(),
        tools=ApprovingTools(
            {"write": ToolResultBlock(call_id="write", output={"saved": True})}
        ),
        transcripts=store,
        limits=LoopLimits(max_wall_time_seconds=0.1),
        clock=lambda: NOW,
    )
    run = RunInput(
        id="run-approval-pause",
        agent_id="agent-1",
        conversation_id="conversation-approval",
        message="save it",
        created_at=NOW,
    )
    session = RunSession(
        run=run,
        writer=RunSessionWriter(store, run, bind_predecessor=False),
        absolute_deadline=asyncio.get_running_loop().time() + 0.1,
        cancellation=RunCancellationToken(),
    )

    result = await loop.run(session)

    assert result.final_text == "done", result.reason


async def test_only_a_rule_that_asks_stops_its_clock_for_an_approval():
    from types import SimpleNamespace

    from daita.loop.session import ApprovalPauses, RunSession
    from daita.run_modes import MODE_POLICIES

    # A rule that cannot ask refuses before any card, so its clock never stops.
    rules = [
        rule
        for policy in MODE_POLICIES.values()
        for rule in (policy.approval, policy.subrun_approval)
        if rule is not None
    ]
    for rule in rules:
        session = SimpleNamespace(
            run=SimpleNamespace(approval_rule=rule),
            approval_pauses=ApprovalPauses(),
            admission_lease=None,
        )
        with RunSession.approval_wait(session):  # type: ignore[arg-type]
            paused = session.approval_pauses.paused
        assert paused is rule.asks_person


async def test_a_mode_idle_limit_ends_a_stalled_model_call_as_idle_timeout(
    monkeypatch,
):
    from daita.run_modes import MODE_POLICIES, RunMode

    chat = MODE_POLICIES[RunMode.CHAT]
    monkeypatch.setitem(MODE_POLICIES, RunMode.CHAT, replace(chat, idle_seconds=0.01))

    class HangingProvider:
        provider_id = "mock:hanging"

        def supports_request_policy(self, request):
            return True

        async def generate(self, request) -> ModelResponse:
            del request
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    loop = AgentLoop(
        model=HangingProvider(),
        context_builder=TranscriptContext(),
        tools=ScriptedTools({}),
        limits=LoopLimits(max_wall_time_seconds=60),
        clock=lambda: NOW,
    )

    result = await loop.run(
        RunInput(id="run-idle", agent_id="agent-1", message="question", created_at=NOW)
    )

    assert result.kind is LoopExitKind.FAILED
    assert result.reason == "idle_timeout"


async def test_a_model_call_cut_off_by_the_runs_own_limit_is_not_a_provider_timeout():
    class HangingProvider:
        provider_id = "mock:hanging"

        def supports_request_policy(self, request):
            return True

        async def generate(self, request) -> ModelResponse:
            del request
            # The model router can be first to report the shared deadline.
            try:
                await asyncio.Event().wait()
            finally:
                raise ModelProviderError(ProviderErrorCode.TIMEOUT)

    loop = AgentLoop(
        model=HangingProvider(),
        context_builder=TranscriptContext(),
        tools=ScriptedTools({}),
        limits=LoopLimits(max_wall_time_seconds=0.05),
        clock=lambda: NOW,
    )

    result = await loop.run(
        RunInput(id="run-limit", agent_id="agent-1", message="question", created_at=NOW)
    )

    assert result.kind is LoopExitKind.FAILED
    assert result.reason == "wall_time_exhausted"


async def test_a_mode_with_a_time_budget_tells_the_model_the_time_left(monkeypatch):
    from daita.run_modes import MODE_POLICIES, RunMode

    chat = MODE_POLICIES[RunMode.CHAT]
    monkeypatch.setitem(
        MODE_POLICIES,
        RunMode.CHAT,
        replace(chat, run_seconds=60.0, warn_at_share=0.0),
    )
    provider = MockModelProvider(
        (
            response_with_calls("one"),
            ModelResponse(finish_reason=FinishReason.STOP, text="answer"),
        )
    )
    loop = AgentLoop(
        model=provider,
        context_builder=TranscriptContext(),
        tools=ScriptedTools(
            {"one": ToolResultBlock(call_id="one", output={"value": 1})}
        ),
        clock=lambda: NOW,
    )

    result = await loop.run(
        RunInput(id="run-warn", agent_id="agent-1", message="question", created_at=NOW)
    )

    assert result.final_text == "answer"
    assert "seconds remain" not in repr(provider.requests[0])
    assert "seconds remain" in repr(provider.requests[1])


async def test_an_answered_card_gives_a_step_its_time_back_and_an_open_one_does_not():
    from types import SimpleNamespace

    from daita.loop.driver import _StepBounds
    from daita.loop.session import ApprovalPauses

    pauses = ApprovalPauses()
    session = SimpleNamespace(
        approval_pauses=pauses,
        deadline=asyncio.get_running_loop().time() + 3_600,
        evidence=SimpleNamespace(approval_unanswered=False),
    )
    bounds = _StepBounds(
        session, asyncio.get_running_loop().time(), 3_600, idle=10.0  # type: ignore[arg-type]
    )
    bounds.begin_step()
    before = bounds.deadline()

    pauses.enter()
    await asyncio.sleep(0.01)
    assert bounds.deadline() == before
    pauses.leave()

    assert bounds.deadline() == pytest.approx(before + pauses.closed_seconds())
    assert bounds.batch_stop_reason() == "wall_time_exhausted"
    session.evidence.approval_unanswered = True
    assert bounds.batch_stop_reason() == "approval_unanswered"
