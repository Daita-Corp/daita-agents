"""Run the direct model-to-tools transcript loop and enforce outer run budgets."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, Protocol, TypeVar, cast

from .._json import FrozenJsonObject
from ..artifacts.models import (
    ArtifactDeliveryReceipt,
    ArtifactRef,
    artifact_delivery_receipt_from_mapping,
    artifact_ref_from_mapping,
)
from ..llm._lifecycle import closing_stream
from ..llm.errors import (
    ContextEvidencePressureExceeded,
    ContextWindowExceeded,
    ModelProviderError,
    ProviderErrorCode,
    ProviderFailureDiagnostic,
    RequestSensitivityUnavailable,
    ToolCatalogLimitExceeded,
    ToolManifestLimitExceeded,
    ToolSurfaceLimitExceeded,
    interrupted_model_attempts,
    interrupted_model_usage,
    with_cancelled_model_usage,
)
from ..llm.models import (
    _DEFAULT_CALL_POLICY,
    CanonicalMessage,
    FinishReason,
    MessageRole,
    ModelAttemptRecord,
    ModelCallPolicy,
    ModelRequest,
    ModelResponse,
    ModelSensitivity,
    ModelStreamCompleted,
    ModelStreamEvent,
    ModelStreamRestarted,
    ModelTextDelta,
    ModelToolCallDelta,
    ModelUsage,
    TextBlock,
    ToolCall,
    ToolResultBlock,
    usage_diagnostic,
)
from ..llm.pricing import (
    UNPRICED_COST_CODES,
    CostEstimate,
    CostEstimateStatus,
    aggregate_cost_estimates,
    canonical_decimal,
    format_cost_estimate,
)
from ..llm.protocols import (
    ModelProvider,
    StreamingModelProvider,
    provider_has_complete_pricing,
    provider_supports_request_policy,
)
from ..observation import AgentEvent, AgentEventKind, AgentObserver, _emit_safely
from ..run_modes import (
    APPROVAL_DENIED,
    APPROVAL_UNANSWERED,
    APPROVAL_UNAVAILABLE,
    IDLE_TIMEOUT,
    MODE_POLICIES,
    ModePolicy,
    RunMode,
    time_warning,
)
from .analysis import AnalysisEvidence
from .models import (
    CONTEXT_THRESHOLD_REASON,
    FINAL_ANSWER_REASONS,
    JOB_ORIGINS,
    ConversationRun,
    LoopExit,
    LoopExitKind,
    LoopLimits,
    RunInput,
    RunOrigin,
    ToolBatchCertainty,
    ToolBatchInterruption,
    ToolBatchOutcome,
    Transcript,
    build_run_note,
    final_answer_note,
    validate_completed_transcript,
)
from .session import (
    ApprovalPauses,
    RunCancellationToken,
    RunSession,
    RunSessionOptions,
)
from .transcripts import ConversationPredecessor, RunSessionWriter, TranscriptWriteStore

_T = TypeVar("_T")

_EXPECTED_LOOP_FAILURE_REASONS: dict[type[Exception], str] = {
    ContextWindowExceeded: "context_window_exceeded",
    ContextEvidencePressureExceeded: "context_evidence_limit_exceeded",
    ToolSurfaceLimitExceeded: "tool_surface_limit_exceeded",
    ToolCatalogLimitExceeded: "tool_catalog_limit_exceeded",
    ToolManifestLimitExceeded: "tool_manifest_limit_exceeded",
    RequestSensitivityUnavailable: "request_sensitivity_unavailable",
}


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _expected_loop_failure_reason(error: Exception) -> str:
    return _EXPECTED_LOOP_FAILURE_REASONS[type(error)]


class ContextBuilder(Protocol):
    async def prepare(
        self,
        run: RunInput,
        messages: tuple[CanonicalMessage, ...],
        tool_context: object,
        *,
        max_total_tokens: int | None = None,
    ) -> object: ...

    def project(
        self,
        snapshot: object,
        messages: tuple[CanonicalMessage, ...],
        *,
        step: int,
        tool_context: object,
        previous_request_input_tokens: int | None = None,
        remaining_tokens: int | None = None,
        remaining_steps: int | None = None,
    ) -> ModelRequest: ...


class ToolRuntime(Protocol):
    async def prepare_run(self, run: RunInput) -> object: ...

    def project(
        self,
        catalog: object,
        messages: tuple[CanonicalMessage, ...],
    ) -> object: ...

    async def execute_all(
        self,
        run: RunInput,
        calls: tuple[ToolCall, ...],
        *,
        projection: object,
        messages: tuple[CanonicalMessage, ...],
        sensitivity: ModelSensitivity,
    ) -> ToolBatchOutcome:
        """Return one ordered, cancellation-safe outcome for the whole batch."""

        ...


class TranscriptStore(TranscriptWriteStore, Protocol):
    async def append(self, run_id: str, message: CanonicalMessage) -> None: ...


class InMemoryTranscriptStore:
    """Small default store for embedded use and focused loop tests."""

    _UNSPECIFIED_PREDECESSOR = object()

    def __init__(self) -> None:
        self._transcripts: dict[str, Transcript] = {}
        self._results: dict[str, LoopExit] = {}
        self._turn_indexes: dict[str, int] = {}
        self._analysis: dict[tuple[str, str], AnalysisEvidence] = {}

    async def record_analysis_evidence(
        self, agent_id: str, evidence: AnalysisEvidence
    ) -> None:
        transcript = self._transcripts.get(evidence.run_id)
        if (
            transcript is None
            or transcript.run.agent_id != agent_id
            or evidence.run_id in self._results
        ):
            raise ValueError("Analysis evidence requires its exact live run")
        key = (evidence.run_id, evidence.evidence_id)
        previous = self._analysis.get(key)
        if previous is not None and previous.facts.get("status") not in {
            "admitted",
            "running",
        }:
            raise ValueError("Analysis evidence cannot be replayed")
        self._analysis[key] = evidence

    async def load_analysis_evidence(
        self, agent_id: str, run_id: str
    ) -> tuple[AnalysisEvidence, ...]:
        if self._transcripts[run_id].run.agent_id != agent_id:
            raise ValueError("Analysis evidence belongs to another agent")
        return tuple(
            record for (owner, _), record in self._analysis.items() if owner == run_id
        )

    async def start(
        self,
        run: RunInput,
        *,
        predecessor=_UNSPECIFIED_PREDECESSOR,
    ) -> Transcript:
        if run.id in self._transcripts:
            raise ValueError(f"run already exists: {run.id}")
        conversation_id = run.conversation_id or run.id
        prior = tuple(
            (run_id, self._turn_indexes[run_id], transcript)
            for run_id, transcript in self._transcripts.items()
            if (transcript.run.conversation_id or transcript.run.id) == conversation_id
        )
        latest = max(prior, key=lambda item: item[1], default=None)
        if predecessor is self._UNSPECIFIED_PREDECESSOR:
            turn_index = 0 if latest is None else latest[1] + 1
        elif predecessor is None:
            if latest is not None:
                raise ValueError("conversation predecessor changed before run start")
            turn_index = 0
        else:
            if not isinstance(predecessor, ConversationPredecessor):
                raise TypeError("conversation predecessor is invalid")
            if (
                latest is None
                or latest[0] != predecessor.run_id
                or latest[1] != predecessor.turn_index
                or self._results.get(latest[0]) is None
            ):
                raise ValueError("conversation predecessor changed before run start")
            current_predecessor = ConversationPredecessor.from_run(
                ConversationRun(
                    turn_index=latest[1],
                    transcript=latest[2],
                    result=self._results[latest[0]],
                )
            )
            if current_predecessor != predecessor:
                raise ValueError("conversation predecessor changed before run start")
            turn_index = predecessor.turn_index + 1
        transcript = Transcript(run=run)
        self._transcripts[run.id] = transcript
        self._turn_indexes[run.id] = turn_index
        return transcript

    async def append(self, run_id: str, message: CanonicalMessage) -> None:
        try:
            position = len(self._transcripts[run_id].messages)
        except KeyError as error:
            raise KeyError(f"unknown run: {run_id}") from error
        await self.append_at(run_id, position, message)

    async def append_at(
        self,
        run_id: str,
        position: int,
        message: CanonicalMessage,
    ) -> None:
        try:
            current = self._transcripts[run_id]
        except KeyError as error:
            raise KeyError(f"unknown run: {run_id}") from error
        if run_id in self._results:
            raise ValueError(f"run is already terminal: {run_id}")
        if type(position) is not int or position != len(current.messages):
            raise ValueError("transcript append position is out of order")
        self._transcripts[run_id] = Transcript(
            run=current.run,
            messages=(*current.messages, message),
        )

    async def amend_note_at(
        self,
        run_id: str,
        position: int,
        message: CanonicalMessage,
    ) -> None:
        try:
            current = self._transcripts[run_id]
        except KeyError as error:
            raise KeyError(f"unknown run: {run_id}") from error
        if run_id in self._results:
            raise ValueError(f"run is already terminal: {run_id}")
        if position != len(current.messages) - 1:
            raise ValueError("only a run's last message can be amended")
        if replace(current.messages[position], run_note=message.run_note) != message:
            raise ValueError("an amendment may change only the run note")
        self._transcripts[run_id] = Transcript(
            run=current.run, messages=(*current.messages[:-1], message)
        )

    async def finish(self, result: LoopExit) -> None:
        if result.run_id not in self._transcripts:
            raise KeyError(f"unknown run: {result.run_id}")
        if result.kind is LoopExitKind.COMPLETED:
            raise ValueError("completed runs require atomic transcript completion")
        self._results[result.run_id] = result

    async def complete(
        self,
        result: LoopExit,
        final_message: CanonicalMessage,
    ) -> None:
        try:
            current = self._transcripts[result.run_id]
        except KeyError as error:
            raise KeyError(f"unknown run: {result.run_id}") from error
        candidate = Transcript(
            run=current.run,
            messages=(*current.messages, final_message),
        )
        validate_completed_transcript(candidate, result)
        self._transcripts[result.run_id] = candidate
        self._results[result.run_id] = result

    async def load(self, run_id: str) -> Transcript:
        try:
            return self._transcripts[run_id]
        except KeyError as error:
            raise KeyError(f"unknown run: {run_id}") from error

    async def result(self, run_id: str) -> LoopExit | None:
        return self._results.get(run_id)


@dataclass(frozen=True, slots=True)
class PreparedLoopRun:
    """One transient preflight; it creates no transcript or resumable state."""

    run: RunInput
    prior_messages: tuple[CanonicalMessage, ...]
    tool_catalog: object
    context_snapshot: object
    run_route: object | None
    limits: LoopLimits
    session_options: RunSessionOptions = field(default_factory=RunSessionOptions)


# Exit reasons a passed deadline produces; an idle bound reports idle_timeout.
_DEADLINE_REASONS = frozenset({"wall_time_exhausted", ProviderErrorCode.TIMEOUT.value})


class _StepBounds:
    """When one run's model calls and tool batches must finish, and why they stop.

    The run's total time moves back by time spent on approval cards. With an
    idle limit, each model call or tool batch must also finish within it from
    its start; an answered card's time does not count against it, and an open
    card is bounded by the run's approval rule instead.
    """

    def __init__(
        self,
        session: RunSession,
        started: float,
        wall_seconds: float,
        idle: float | None,
    ) -> None:
        self._session = session
        self._started = started
        self._wall_seconds = wall_seconds
        self._idle = idle
        self._step_idle_at: float | None = None
        self._answered_at_start = 0.0

    def total(self) -> float:
        pauses = self._session.approval_pauses
        return min(
            self._session.deadline,
            self._started + self._wall_seconds + pauses.seconds(),
        )

    def begin_step(self) -> None:
        """A model call or tool batch starts; its idle bound counts from now."""
        if self._idle is None:
            return
        self._step_idle_at = asyncio.get_running_loop().time() + self._idle
        self._answered_at_start = self._session.approval_pauses.closed_seconds()

    def end_step(self) -> None:
        self._step_idle_at = None

    def deadline(self) -> float:
        idle = self._step_idle()
        return self.total() if idle is None else min(self.total(), idle)

    def stop_reason(self, reason: str) -> str:
        """Name a deadline stop after the bound that ended it: idle or total time."""
        if reason not in _DEADLINE_REASONS:
            return reason
        idle, total = self._step_idle(), self.total()
        now = asyncio.get_running_loop().time()
        if idle is not None and idle < total and now >= idle:
            return IDLE_TIMEOUT
        # A model call cut off by the run's own limit is not a provider timeout.
        return "wall_time_exhausted" if now >= total else reason

    def batch_stop_reason(self) -> str:
        """Why a tool batch stopped at its deadline."""
        if self._session.approval_pauses.unanswered:
            return APPROVAL_UNANSWERED
        return self.stop_reason("wall_time_exhausted")

    def _step_idle(self) -> float | None:
        if self._step_idle_at is None:
            return None
        answered = (
            self._session.approval_pauses.closed_seconds() - self._answered_at_start
        )
        return self._step_idle_at + answered


class LoopPreparationError(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _effective_run_limits(configured: LoopLimits, run: RunInput) -> LoopLimits:
    """The agent's limits, with the run mode's time and a machine run's caps.

    A machine run's token and cost caps were fixed in its scope when it was
    prepared (invariant 6), so they are its budget as recorded.
    """

    limits = replace(
        configured,
        max_wall_time_seconds=MODE_POLICIES[run.mode].wall_seconds(
            configured.max_wall_time_seconds
        ),
    )
    scope = run.execution_scope
    if scope is None:
        return limits
    return replace(
        limits,
        max_total_tokens=scope.per_run_max_tokens,
        max_estimated_cost_usd=scope.per_run_max_cost_usd,
    )


def _normalize_run_invocation(
    invocation: RunInput | RunSession,
    *,
    prior_messages: tuple[CanonicalMessage, ...],
    prepared: PreparedLoopRun | None,
    transcripts: TranscriptStore,
    configured_limits: LoopLimits,
) -> tuple[RunInput, RunSession, RunSession | None, PreparedLoopRun | None]:
    """Create or validate the isolated single-use session for one loop run."""

    if isinstance(invocation, RunSession):
        session = invocation
        runtime_session: RunSession | None = session
        run = session.run
        if run.conversation_id is None:
            raise ValueError("run session requires a resolved conversation_id")
        if prepared is None and isinstance(session.prepared, PreparedLoopRun):
            prepared = session.prepared
    elif isinstance(invocation, RunInput):
        runtime_session = None
        run = invocation
        if run.conversation_id is None:
            run = replace(run, conversation_id=run.id)
        limits = _effective_run_limits(configured_limits, run)
        session = RunSession(
            run=run,
            # Compatibility-only direct callers have no preparation-time
            # predecessor token. Production host origins always construct an
            # admitted session with an exact predecessor binding.
            writer=RunSessionWriter(transcripts, run, bind_predecessor=False),
            absolute_deadline=(
                asyncio.get_running_loop().time() + limits.max_wall_time_seconds
            ),
            cancellation=RunCancellationToken(),
        )
    else:
        raise TypeError("run must be RunInput or RunSession")
    if any(not isinstance(message, CanonicalMessage) for message in prior_messages):
        raise TypeError("prior_messages must contain CanonicalMessage records")
    if run.origin in JOB_ORIGINS and prior_messages:
        raise ValueError("job runs cannot import conversation history")
    if prepared is not None and (
        prepared.run != run
        or prepared.prior_messages != prior_messages
        or prepared.session_options != session.options
    ):
        raise ValueError("prepared loop run differs from its execution input")
    return run, session, runtime_session, prepared


class AgentLoop:
    """Own only cognitive progression; tools and persistence keep their own data."""

    def __init__(
        self,
        *,
        model: ModelProvider,
        context_builder: ContextBuilder,
        tools: ToolRuntime,
        transcripts: TranscriptStore | None = None,
        limits: LoopLimits = LoopLimits(),
        model_call_policy: ModelCallPolicy = _DEFAULT_CALL_POLICY,
        clock: Callable[[], datetime] = _utc_now,
        observer: AgentObserver | None = None,
        stream_model_calls: bool = False,
        preparation_scope: (
            Callable[[RunInput], AbstractAsyncContextManager[object]] | None
        ) = None,
    ) -> None:
        """``preparation_scope`` wraps only tool and context preparation for a
        run, never model calls or tool execution; a host can serve repeated
        store reads from one snapshot inside it."""

        if not isinstance(limits, LoopLimits):
            raise TypeError("limits must be LoopLimits")
        if not callable(clock):
            raise TypeError("clock must be callable")
        if observer is not None and not callable(observer):
            raise TypeError("observer must be callable or None")
        if not isinstance(stream_model_calls, bool):
            raise TypeError("stream_model_calls must be a boolean")
        if preparation_scope is not None and not callable(preparation_scope):
            raise TypeError("preparation_scope must be callable or None")
        self._preparation_scope = preparation_scope
        self._model = model
        self._context_builder = context_builder
        self._tools = tools
        self._transcripts = transcripts or InMemoryTranscriptStore()
        self._limits = limits
        if not isinstance(model_call_policy, ModelCallPolicy):
            raise TypeError("model_call_policy must be ModelCallPolicy")
        self._model_call_policy = model_call_policy
        self._clock = clock
        self._observer = observer
        self._stream_model_calls = stream_model_calls

    def _preparing(self, run: RunInput) -> AbstractAsyncContextManager[object]:
        return (
            nullcontext()
            if self._preparation_scope is None
            else self._preparation_scope(run)
        )

    async def prepare(
        self,
        run: RunInput | RunSession,
        *,
        prior_messages: tuple[CanonicalMessage, ...] = (),
    ) -> PreparedLoopRun:
        """Validate the first request and route before durable run creation."""

        if isinstance(run, RunSession):
            session: RunSession | None = run
            run_input = run.run
        else:
            session = None
            run_input = run
        if not isinstance(run_input, RunInput):
            raise TypeError("run must be RunInput or RunSession")
        run = run_input
        if run.origin in JOB_ORIGINS and prior_messages:
            raise ValueError("job runs cannot import conversation history")
        if run.conversation_id is None:
            run = replace(run, conversation_id=run.id)
        start_message = run.start_message()
        messages = (*prior_messages, start_message)
        try:
            limits = _effective_run_limits(self._limits, run)
            async with self._preparing(run):
                tool_catalog = await _prepare_tools(self._tools, run, session)
                snapshot = await self._context_builder.prepare(
                    run,
                    messages,
                    tool_catalog,
                    max_total_tokens=limits.max_total_tokens,
                )
            projection = self._tools.project(tool_catalog, (start_message,))
            request = self._context_builder.project(
                snapshot,
                (start_message,),
                step=1,
                tool_context=projection,
                remaining_tokens=limits.max_total_tokens,
                remaining_steps=limits.max_steps,
            )
            request = replace(
                request,
                call_policy=self._model_call_policy,
                deadline=None,
                attempt_deadline=None,
            )
            run_route = _begin_run_route(self._model, request)
            if not _provider_supports_run_request(self._model, run_route, request):
                raise LoopPreparationError("model_route_ineligible")
            scope = run.execution_scope
            if scope is not None and not set(
                _run_route_provider_ids(self._model, run_route)
            ) <= set(scope.eligible_model_routes):
                raise LoopPreparationError("model_route_outside_execution_scope")
        except LoopPreparationError:
            raise
        except ModelProviderError as error:
            raise LoopPreparationError("model_route_ineligible") from error
        except Exception as error:
            code = _EXPECTED_LOOP_FAILURE_REASONS.get(type(error))
            if code is not None:
                raise LoopPreparationError(code) from error
            raise
        return PreparedLoopRun(
            run=run,
            prior_messages=prior_messages,
            tool_catalog=tool_catalog,
            context_snapshot=snapshot,
            run_route=run_route,
            limits=limits,
            session_options=(
                RunSessionOptions() if session is None else session.options
            ),
        )

    async def run(
        self,
        run: RunInput | RunSession,
        *,
        prior_messages: tuple[CanonicalMessage, ...] = (),
        prepared: PreparedLoopRun | None = None,
    ) -> LoopExit:
        run, session, runtime_session, prepared = _normalize_run_invocation(
            run,
            prior_messages=prior_messages,
            prepared=prepared,
            transcripts=self._transcripts,
            configured_limits=self._limits,
        )
        session.consume()
        session.cancellation.raise_if_cancelled()
        writer = session.writer
        transcript = await writer.start()
        run_started = asyncio.get_running_loop().time()
        session.evidence.run_started_monotonic = run_started
        if self._observer is not None:
            self._emit(
                AgentEventKind.RUN_STARTED,
                run,
                {"agent_id": run.agent_id},
            )
        messages = (*prior_messages, *transcript.messages)
        current_start = len(prior_messages)
        usage = ModelUsage(cost_estimate=CostEstimate.unavailable("no_model_attempts"))
        artifacts: list[ArtifactRef] = []
        artifact_deliveries: list[ArtifactDeliveryReceipt] = []
        sensitivity = run.history_sensitivity
        previous_request_input_tokens: int | None = None
        request_input_growth_tokens: int | None = None
        request_cache_read_tokens = 0
        cached_prefix_tokens = 0
        noted_warnings: set[str] = set()
        run_route: object | None = None if prepared is None else prepared.run_route
        limits = (
            _effective_run_limits(self._limits, run)
            if prepared is None
            else prepared.limits
        )

        policy = MODE_POLICIES[run.mode]
        background = session.options.background
        bounds: _StepBounds | None = None
        time_warned = False

        async def finish(
            kind: LoopExitKind, reason: str, steps: int, **details: Any
        ) -> LoopExit:
            if bounds is not None:
                reason = bounds.stop_reason(reason)
            return await self._finish(
                run,
                writer,
                kind,
                reason,
                steps,
                usage,
                run_started,
                artifacts=tuple(artifacts),
                artifact_deliveries=tuple(artifact_deliveries),
                sensitivity=sensitivity,
                **details,
            )

        async def final_answer(
            reason: str,
            steps: int,
            fallback_text: str | None = None,
            **details: Any,
        ) -> LoopExit:
            """End at a limit with one more reply, without tools, from the work so far."""
            nonlocal usage, messages
            if (
                reason not in FINAL_ANSWER_REASONS
                or bounds is None
                or messages[-1].role is not MessageRole.TOOL
                or self._wall_time_exhausted(started, limits, session)
            ):
                return await finish(
                    LoopExitKind.FAILED,
                    reason,
                    steps,
                    final_text=fallback_text,
                    **details,
                )
            text = fallback_text
            try:
                amended = replace(
                    messages[-1],
                    run_note=_with_note(
                        messages[-1].run_note,
                        final_answer_note(
                            reason, job_continues=run.origin is RunOrigin.JOB
                        ),
                    ),
                )
                await writer.amend_note(amended)
                messages = (*messages[:-1], amended)
                step_messages = messages[current_start:]
                # Tools stay in the request so its cached prefix still matches;
                # a tool call in the reply is dropped.
                request = self._context_builder.project(
                    context_snapshot,
                    step_messages,
                    step=steps + 1,
                    tool_context=self._tools.project(tool_catalog, step_messages),
                    previous_request_input_tokens=previous_request_input_tokens,
                    remaining_tokens=0,
                    remaining_steps=1,
                )
                bounds.begin_step()
                deadline = bounds.deadline()
                # No token or cost allowance: this reply is what a run may take
                # beyond its limit, bounded by the model's output cap.
                request = replace(
                    request,
                    deadline=deadline,
                    attempt_deadline=None,
                    call_policy=self._model_call_policy,
                )
                response = await self._model_response(
                    request,
                    run,
                    model_call_index=steps + 1,
                    deadline=deadline,
                    run_route=run_route,
                )
                bounds.end_step()
                usage = _add_usage(usage, response.usage)
                if response.text:
                    text = response.text
                    await writer.append(
                        CanonicalMessage(
                            role=MessageRole.ASSISTANT,
                            content=(TextBlock(response.text),),
                            provider_id=response.provider_id,
                            provider_metadata=(
                                {}
                                if response.tool_calls
                                else response.provider_metadata
                            ),
                        ),
                        position=writer.next_position,
                    )
            except ModelProviderError as error:
                usage = _add_usage(usage, error.usage)
            except (
                TimeoutError,
                ContextWindowExceeded,
                ContextEvidencePressureExceeded,
                ToolSurfaceLimitExceeded,
                ToolCatalogLimitExceeded,
                ToolManifestLimitExceeded,
                RequestSensitivityUnavailable,
            ):
                pass  # The run still ends on its limit, with what it had.
            return await finish(
                LoopExitKind.FAILED, reason, steps, final_text=text, **details
            )

        try:
            start_message = run.start_message()
            await writer.append(start_message, position=writer.next_position)
            messages = (*messages, start_message)
            started = asyncio.get_running_loop().time()
            bounds = _StepBounds(
                session, started, limits.max_wall_time_seconds, policy.idle_seconds
            )
            deadline = bounds.total()
            if prepared is None:
                async with self._preparing(run):
                    tool_catalog = await _before(
                        deadline,
                        _prepare_tools(self._tools, run, runtime_session),
                    )
                    context_snapshot = await _before(
                        deadline,
                        self._context_builder.prepare(
                            run,
                            messages,
                            tool_catalog,
                            max_total_tokens=limits.max_total_tokens,
                        ),
                    )
            else:
                tool_catalog = prepared.tool_catalog
                context_snapshot = prepared.context_snapshot
            for step in range(1, limits.max_steps + 1):
                session.cancellation.raise_if_cancelled()
                sensitivity = max(
                    sensitivity,
                    writer.analysis_sensitivity,
                    key=lambda value: value.routing_rank,
                )
                if limits.max_estimated_cost_usd == 0:
                    return await finish(
                        LoopExitKind.FAILED,
                        "cost_limit_reached",
                        step - 1,
                    )
                if self._wall_time_exhausted(started, limits, session):
                    return await finish(
                        LoopExitKind.FAILED,
                        "wall_time_exhausted",
                        step - 1,
                    )
                step_messages = messages[current_start:]
                step_tool_projection = self._tools.project(
                    tool_catalog,
                    step_messages,
                )
                request = self._context_builder.project(
                    context_snapshot,
                    step_messages,
                    step=step,
                    tool_context=step_tool_projection,
                    previous_request_input_tokens=previous_request_input_tokens,
                    remaining_tokens=max(
                        0, limits.max_total_tokens - usage.budget_tokens
                    ),
                    remaining_steps=limits.max_steps - step + 1,
                )
                sensitivity = max(
                    sensitivity, request.sensitivity, key=lambda item: item.routing_rank
                )
                bounds.begin_step()
                deadline = bounds.deadline()
                try:
                    request = replace(
                        request,
                        max_total_tokens=limits.max_total_tokens,
                        max_estimated_cost_usd=(
                            limits.max_estimated_cost_usd
                            if _cost_is_countable(usage)
                            else None
                        ),
                        deadline=deadline,
                        attempt_deadline=None,
                        call_policy=self._model_call_policy,
                        expected_cache_read_tokens=cached_prefix_tokens,
                    ).remaining_after(usage)
                except ModelProviderError as error:
                    # Admission consumed nothing; retained usage is already cumulative.
                    return await final_answer(error.code.value, step - 1)
                if run_route is None:
                    try:
                        run_route = _begin_run_route(self._model, request)
                    except ModelProviderError:
                        return await finish(
                            LoopExitKind.FAILED,
                            "model_route_ineligible",
                            step - 1,
                        )
                if not _provider_supports_run_request(
                    self._model,
                    run_route,
                    request,
                ):
                    return await finish(
                        LoopExitKind.FAILED,
                        "model_route_ineligible",
                        step - 1,
                    )
                if (
                    request.max_estimated_cost_usd is not None
                    and not _provider_has_complete_run_pricing(
                        self._model, run_route, request
                    )
                ):
                    # The route cannot price this call in advance. It runs under
                    # the token limit, and its cost counts after the call when
                    # the provider reports one.
                    request = replace(request, max_estimated_cost_usd=None)
                model_started = (
                    asyncio.get_running_loop().time()
                    if self._observer is not None
                    else None
                )
                try:
                    response = await self._model_response(
                        request,
                        run,
                        model_call_index=step,
                        deadline=deadline,
                        run_route=run_route,
                    )
                except ModelProviderError as error:
                    # Normalized failures carry their own attempt usage below.
                    if model_started is not None:
                        self._emit_model_failed(
                            run,
                            request,
                            error.usage,
                            error.attempts,
                            _duration_ms(model_started),
                            model_call_index=step,
                            error_code=error.code.value,
                            provider_id=error.provider_id,
                        )
                    if error.code.value in FINAL_ANSWER_REASONS:
                        usage = _add_usage(usage, error.usage)
                        return await final_answer(
                            error.code.value,
                            step - 1,
                            provider_id=error.provider_id or self._model.provider_id,
                            provider_failure=error.diagnostic,
                        )
                    raise
                except BaseException as error:
                    # Cancellation and the outer deadline can interrupt a billed
                    # request before the provider returns any terminal usage.
                    interrupted = interrupted_model_usage(error)
                    usage = _add_usage(usage, interrupted)
                    if model_started is not None:
                        self._emit_model_failed(
                            run,
                            request,
                            interrupted,
                            interrupted_model_attempts(error),
                            _duration_ms(model_started),
                            model_call_index=step,
                            error_code=_interruption_code(error),
                            provider_id=None,
                        )
                    raise
                bounds.end_step()
                model_duration_ms = (
                    _duration_ms(model_started) if model_started is not None else None
                )
                usage = _add_usage(usage, response.usage)
                request_input_growth_tokens = (
                    max(
                        0, response.request_input_tokens - previous_request_input_tokens
                    )
                    if response.request_input_tokens is not None
                    and previous_request_input_tokens is not None
                    else None
                )
                previous_request_input_tokens = response.request_input_tokens
                request_cache_read_tokens = response.usage.cache_read_tokens
                cached_prefix_tokens = (
                    response.usage.cache_read_tokens + response.usage.cache_write_tokens
                )
                assistant = _assistant_message(response)
                if self._observer is not None:
                    assert model_duration_ms is not None
                    self._emit_model_completed(
                        run,
                        request,
                        response,
                        model_duration_ms,
                        model_call_index=step,
                    )

                budget_reason = self._usage_limit_reason(usage, limits)
                if (
                    budget_reason is None
                    and len(response.tool_calls) > limits.max_tool_calls_per_response
                ):
                    budget_reason = "tool_calls_per_response_exceeded"
                if (
                    budget_reason is None
                    and session.evidence.tool_calls_attempted + len(response.tool_calls)
                    > limits.max_tool_calls_per_run
                ):
                    budget_reason = "tool_calls_per_run_exceeded"
                if budget_reason is not None:
                    session.evidence.count_tool_attempts(
                        len(response.tool_calls), limits.max_tool_calls_per_run
                    )
                    await writer.append(assistant, position=writer.next_position)
                    messages = (*messages, assistant)
                    for call in response.tool_calls:
                        result_message = CanonicalMessage(
                            role=MessageRole.TOOL,
                            content=(
                                ToolResultBlock(
                                    call_id=call.id,
                                    is_error=True,
                                    output={
                                        "error": {
                                            "code": budget_reason,
                                            "message": "The run budget prevented execution; this tool was not called.",
                                            "details": {
                                                "execution_disposition": "not_dispatched",
                                                "recovery": {
                                                    "kind": "terminal",
                                                    "constraint": "The run reached a budget limit and stops here; nothing further runs.",
                                                },
                                            },
                                        }
                                    },
                                ),
                            ),
                        )
                        await writer.append(
                            result_message,
                            position=writer.next_position,
                        )
                        messages = (*messages, result_message)
                    return await final_answer(
                        budget_reason, step, fallback_text=response.text
                    )

                if (
                    background is not None
                    and response.finish_reason is FinishReason.STOP
                    and background.outstanding
                    and messages[-1].role is MessageRole.TOOL
                ):
                    # The run does not end while sub-runs it started are
                    # working: it waits for them within its own deadline,
                    # then continues with their results on the last tool
                    # result. This reply is not kept; its usage is.
                    waiting = asyncio.ensure_future(background.settle())
                    try:
                        settled = await _done_before(
                            bounds.total, session.approval_pauses, waiting
                        )
                    finally:
                        waiting.cancel()
                    if not settled or session.approval_pauses.unanswered:
                        # Children still running are cut off when it ends.
                        await writer.append(assistant, position=writer.next_position)
                        messages = (*messages, assistant)
                        return await finish(
                            LoopExitKind.FAILED,
                            (APPROVAL_UNANSWERED if settled else "wall_time_exhausted"),
                            step,
                            final_text=response.text,
                        )
                    amended = replace(
                        messages[-1],
                        run_note=_with_note(
                            messages[-1].run_note, background.take_finished()
                        ),
                    )
                    await writer.amend_note(amended)
                    messages = (*messages[:-1], amended)
                    continue

                terminal_response = await self._finish_terminal_model_response(
                    response=response,
                    assistant=assistant,
                    run=run,
                    writer=writer,
                    step=step,
                    usage=usage,
                    run_started=run_started,
                    artifacts=tuple(artifacts),
                    artifact_deliveries=tuple(artifact_deliveries),
                    sensitivity=sensitivity,
                )
                if terminal_response is not None:
                    return terminal_response

                assert response.tool_calls
                session.evidence.count_tool_attempts(
                    len(response.tool_calls), limits.max_tool_calls_per_run
                )
                await writer.append(assistant, position=writer.next_position)
                messages = (*messages, assistant)

                bounds.begin_step()
                outcome, cancellation_requested = await _tool_batch_before(
                    bounds.deadline,
                    session,
                    _execute_tools(
                        self._tools,
                        runtime_session,
                        run,
                        response.tool_calls,
                        projection=step_tool_projection,
                        messages=step_messages,
                        sensitivity=request.sensitivity,
                    ),
                    response.tool_calls,
                    recovery_timeout_seconds=(
                        limits.side_effect_recovery_timeout_seconds + 0.25
                    ),
                    card_seconds=run.approval_rule.card_seconds,
                )
                batch_stop_reason = bounds.batch_stop_reason()
                bounds.end_step()
                results = outcome.ordered_results
                sensitivity = max(
                    (
                        sensitivity,
                        *(item.sensitivity or sensitivity for item in results),
                    ),
                    key=lambda item: item.routing_rank,
                )
                if len(results) != len(response.tool_calls) or any(
                    result.call_id != call.id
                    for call, result in zip(response.tool_calls, results, strict=True)
                ):
                    raise ValueError(
                        "tool runtime must return one ordered result per tool call"
                    )
                for call, result in zip(response.tool_calls, results, strict=True):
                    session.evidence.observe_progress(call, result)
                    session.evidence.record_outer_result(
                        result.call_id, failed=result.is_error
                    )
                    run_note = None
                    if result is results[-1]:
                        time_note = self._time_warning(
                            policy, limits, session, started, time_warned
                        )
                        time_warned = time_warned or time_note is not None
                        warnings = session.evidence.progress_warnings(
                            frozenset(
                                entry.view.name
                                for entry in getattr(
                                    step_tool_projection, "callable_entries", ()
                                )
                            )
                        )
                        run_note = build_run_note(
                            remaining_tokens=max(
                                0, limits.max_total_tokens - usage.budget_tokens
                            ),
                            remaining_steps=limits.max_steps - step,
                            request_input_tokens=previous_request_input_tokens,
                            request_input_growth_tokens=request_input_growth_tokens,
                            response_output_tokens=response.usage.output_tokens,
                            request_cache_read_tokens=request_cache_read_tokens,
                            new_warnings=(
                                *(
                                    item
                                    for item in warnings
                                    if item not in noted_warnings
                                ),
                                *(() if time_note is None else (time_note,)),
                            ),
                            job_continues=run.origin is RunOrigin.JOB,
                        )
                        noted_warnings.update(warnings)
                        if background is not None:
                            run_note = _with_note(run_note, background.take_finished())
                    tool_message = CanonicalMessage(
                        role=MessageRole.TOOL,
                        content=(result,),
                        run_note=run_note,
                    )
                    if outcome.interruption_kind is None:
                        await writer.append(
                            tool_message,
                            position=writer.next_position,
                        )
                    else:
                        await _complete_before_cancellation(
                            writer.append(
                                tool_message,
                                position=writer.next_position,
                            )
                        )
                    messages = (*messages, tool_message)
                    artifacts.extend(_artifact_refs(result))
                    receipt = _artifact_delivery(result)
                    if receipt is not None:
                        artifact_deliveries.append(receipt)

                terminal_batch = await self._finish_terminal_tool_batch(
                    deadline_reason=batch_stop_reason,
                    outcome=outcome,
                    cancellation_requested=cancellation_requested,
                    session=session,
                    run=run,
                    writer=writer,
                    step=step,
                    usage=usage,
                    run_started=run_started,
                    artifacts=tuple(artifacts),
                    artifact_deliveries=tuple(artifact_deliveries),
                    sensitivity=sensitivity,
                )
                if terminal_batch is not None:
                    return terminal_batch

                stop_at = session.options.stop_after_input_tokens
                if (
                    stop_at is not None
                    and previous_request_input_tokens is not None
                    and previous_request_input_tokens >= stop_at
                ):
                    # The context is full enough to start over: the job
                    # continues in a new run from its saved checklist.
                    return await finish(
                        LoopExitKind.MACHINE_TERMINATED,
                        CONTEXT_THRESHOLD_REASON,
                        step,
                    )

            return await final_answer("step_limit_reached", limits.max_steps)
        except asyncio.CancelledError:
            await self._finish_best_effort(
                run,
                writer,
                LoopExitKind.INTERRUPTED,
                "cancelled",
                _completed_steps(messages[current_start:]),
                usage,
                run_started,
                artifacts=tuple(artifacts),
                artifact_deliveries=tuple(artifact_deliveries),
                sensitivity=sensitivity,
            )
            raise
        except TimeoutError:
            return await finish(
                LoopExitKind.FAILED,
                "wall_time_exhausted",
                _completed_steps(messages[current_start:]),
            )
        except (
            ContextWindowExceeded,
            ContextEvidencePressureExceeded,
            ToolSurfaceLimitExceeded,
            ToolCatalogLimitExceeded,
            ToolManifestLimitExceeded,
            RequestSensitivityUnavailable,
        ) as error:
            return await finish(
                LoopExitKind.FAILED,
                _expected_loop_failure_reason(error),
                _completed_steps(messages[current_start:]),
            )
        except ModelProviderError as error:
            usage = _add_usage(usage, error.usage)
            return await finish(
                LoopExitKind.FAILED,
                error.code.value,
                _completed_steps(messages[current_start:]),
                # A bare injected provider does not stamp its own identity, and
                # a failure diagnostic is only valid with one.
                provider_id=error.provider_id or self._model.provider_id,
                provider_failure=error.diagnostic,
            )
        except Exception:
            await self._finish_best_effort(
                run,
                writer,
                LoopExitKind.FAILED,
                "unexpected_internal_error",
                _completed_steps(messages[current_start:]),
                usage,
                run_started,
                artifacts=tuple(artifacts),
                artifact_deliveries=tuple(artifact_deliveries),
                sensitivity=sensitivity,
            )
            raise
        finally:
            session.evidence.clear_progress()

    async def _finish(
        self,
        run: RunInput,
        writer: RunSessionWriter,
        kind: LoopExitKind,
        reason: str,
        steps: int,
        usage: ModelUsage,
        run_started: float,
        *,
        sensitivity: ModelSensitivity,
        final_text: str | None = None,
        final_message: CanonicalMessage | None = None,
        provider_id: str | None = None,
        provider_failure: ProviderFailureDiagnostic | None = None,
        artifacts: tuple[ArtifactRef, ...] = (),
        artifact_deliveries: tuple[ArtifactDeliveryReceipt, ...] = (),
    ) -> LoopExit:
        try:
            await writer.settle_analysis()
        except Exception:
            kind = LoopExitKind.FAILED
            reason = "analysis_cleanup_failed"
            final_text = None
            final_message = None
        if writer.analysis_budget_exhausted:
            kind = LoopExitKind.FAILED
            reason = (
                writer.analysis_budget_reason or "analysis_compute_budget_exhausted"
            )
            final_text = None
            final_message = None
        sensitivity = max(
            sensitivity,
            writer.analysis_sensitivity,
            key=lambda value: value.routing_rank,
        )
        result = LoopExit(
            run_id=run.id,
            conversation_id=run.conversation_id or run.id,
            kind=kind,
            reason=reason,
            final_text=final_text,
            steps=steps,
            usage=usage,
            provider_id=provider_id,
            provider_failure=provider_failure,
            artifacts=artifacts,
            artifact_deliveries=artifact_deliveries,
            created_at=self._clock(),
            sensitivity=sensitivity,
        )
        if kind is LoopExitKind.COMPLETED:
            if final_message is None:
                raise ValueError("completed loop exit requires a final assistant")
            await writer.complete(result, final_message)
        else:
            if final_message is not None:
                raise ValueError("only completed loop exits accept a final assistant")
            await writer.finish(result)
        if self._observer is not None:
            self._emit(
                AgentEventKind.RUN_COMPLETED,
                run,
                {
                    "exit_kind": result.kind.value,
                    "reason": result.reason,
                    "steps": result.steps,
                    "duration_ms": _duration_ms(run_started),
                    "input_tokens": result.usage.input_tokens,
                    "output_tokens": result.usage.output_tokens,
                    "reasoning_tokens": result.usage.reasoning_tokens,
                    "cache_read_tokens": result.usage.cache_read_tokens,
                    "cache_write_tokens": result.usage.cache_write_tokens,
                    "total_tokens": result.usage.total_tokens,
                    "cost_status": result.usage.cost_estimate.status.value,
                    "cost_amount_usd": (
                        None
                        if result.usage.cost_estimate.amount_usd is None
                        else canonical_decimal(result.usage.cost_estimate.amount_usd)
                    ),
                    "cost_basis": (
                        None
                        if result.usage.cost_estimate.basis is None
                        else result.usage.cost_estimate.basis.value
                    ),
                    "cost_rate_schedule_id": (
                        result.usage.cost_estimate.rate_schedule_id
                    ),
                    "cost_code": result.usage.cost_estimate.code,
                    "cost_display": format_cost_estimate(result.usage.cost_estimate),
                },
            )
        return result

    async def _finish_best_effort(
        self,
        run: RunInput,
        writer: RunSessionWriter,
        kind: LoopExitKind,
        reason: str,
        steps: int,
        usage: ModelUsage,
        run_started: float,
        *,
        sensitivity: ModelSensitivity,
        artifacts: tuple[ArtifactRef, ...] = (),
        artifact_deliveries: tuple[ArtifactDeliveryReceipt, ...] = (),
    ) -> None:
        try:
            await _complete_before_cancellation(
                self._finish(
                    run,
                    writer,
                    kind,
                    reason,
                    steps,
                    usage,
                    run_started,
                    artifacts=artifacts,
                    artifact_deliveries=artifact_deliveries,
                    sensitivity=sensitivity,
                )
            )
        except BaseException:
            pass

    def _emit_model_completed(
        self,
        run: RunInput,
        request: ModelRequest,
        response: ModelResponse,
        duration_ms: int,
        *,
        model_call_index: int,
    ) -> None:
        """Observe one completed logical step; the only event counted as a call."""

        try:
            data: dict[str, object] = {
                "provider_id": response.provider_id or self._model.provider_id,
                "model_call_index": model_call_index,
                "has_text": response.text is not None,
                "has_tool_calls": bool(response.tool_calls),
                "duration_ms": duration_ms,
                "context_input_tokens": response.request_input_tokens,
                **_step_usage_diagnostic(request, response.usage, response.attempts),
            }
        except Exception:
            return
        self._emit(AgentEventKind.MODEL_COMPLETED, run, data)

    def _emit_model_failed(
        self,
        run: RunInput,
        request: ModelRequest,
        usage: ModelUsage,
        attempts: tuple[ModelAttemptRecord, ...] | None,
        duration_ms: int,
        *,
        model_call_index: int,
        error_code: str,
        provider_id: str | None,
    ) -> None:
        """Observe one failed or cancelled logical step without counting it."""

        try:
            data: dict[str, object] = {
                "provider_id": provider_id or self._model.provider_id,
                "model_call_index": model_call_index,
                "duration_ms": duration_ms,
                "error_code": error_code,
                **_step_usage_diagnostic(request, usage, attempts),
            }
        except Exception:
            return
        self._emit(AgentEventKind.MODEL_FAILED, run, data)

    async def _finish_terminal_model_response(
        self,
        *,
        response: ModelResponse,
        assistant: CanonicalMessage,
        run: RunInput,
        writer: RunSessionWriter,
        step: int,
        usage: ModelUsage,
        run_started: float,
        artifacts: tuple[ArtifactRef, ...],
        artifact_deliveries: tuple[ArtifactDeliveryReceipt, ...],
        sensitivity: ModelSensitivity,
    ) -> LoopExit | None:
        """Finalize a terminal provider response."""

        if response.finish_reason is FinishReason.STOP:
            assert response.text is not None and not response.tool_calls
            return await self._finish(
                run,
                writer,
                LoopExitKind.COMPLETED,
                "completed",
                step,
                usage,
                run_started,
                final_text=response.text,
                final_message=assistant,
                artifacts=artifacts,
                artifact_deliveries=artifact_deliveries,
                sensitivity=sensitivity,
            )
        if response.finish_reason is FinishReason.TOOL_CALLS:
            return None
        await writer.append(assistant, position=writer.next_position)
        return await self._finish(
            run,
            writer,
            LoopExitKind.FAILED,
            _finish_reason_failure(response.finish_reason),
            step,
            usage,
            run_started,
            artifacts=artifacts,
            artifact_deliveries=artifact_deliveries,
            sensitivity=sensitivity,
        )

    async def _finish_terminal_tool_batch(
        self,
        *,
        deadline_reason: str,
        outcome: ToolBatchOutcome,
        cancellation_requested: bool,
        session: RunSession,
        run: RunInput,
        writer: RunSessionWriter,
        step: int,
        usage: ModelUsage,
        run_started: float,
        artifacts: tuple[ArtifactRef, ...],
        artifact_deliveries: tuple[ArtifactDeliveryReceipt, ...],
        sensitivity: ModelSensitivity,
    ) -> LoopExit | None:
        """Apply terminal batch conditions after every ordered result is retained."""

        if (
            session.evidence.analysis_budget_exhausted
            or writer.analysis_budget_exhausted
        ):
            kind = LoopExitKind.FAILED
            reason = (
                writer.analysis_budget_reason or "analysis_compute_budget_exhausted"
            )
        elif session.evidence.tool_budget_exhausted:
            kind = LoopExitKind.FAILED
            reason = "tool_calls_per_run_exceeded"
        elif session.evidence.approval_refused:
            # Nobody can approve in this mode; the refusal is the run's end.
            kind = LoopExitKind.FAILED
            reason = APPROVAL_UNAVAILABLE
        elif session.evidence.approval_denied:
            # The person declined, and in this mode that is the run's end.
            kind = LoopExitKind.FAILED
            reason = APPROVAL_DENIED
        elif outcome.machine_run_directive is not None:
            kind = LoopExitKind.MACHINE_TERMINATED
            reason = outcome.machine_run_directive.kind.value
        elif (
            session.approval_pauses.unanswered
            and run.mode is not RunMode.CHAT
            and not cancellation_requested
        ):
            # Its card, or a sub-run's, closed with no answer; asking again
            # would only open the same card.
            kind = LoopExitKind.FAILED
            reason = APPROVAL_UNANSWERED
        elif outcome.interruption_kind is not None:
            if cancellation_requested:
                raise asyncio.CancelledError
            if outcome.interruption_kind is ToolBatchInterruption.DEADLINE:
                kind = LoopExitKind.FAILED
                reason = deadline_reason
            else:
                kind = LoopExitKind.INTERRUPTED
                reason = "tool_batch_interrupted"
        else:
            return None
        return await self._finish(
            run,
            writer,
            kind,
            reason,
            step,
            usage,
            run_started,
            artifacts=artifacts,
            artifact_deliveries=artifact_deliveries,
            sensitivity=sensitivity,
        )

    async def _model_response(
        self,
        request: ModelRequest,
        run: RunInput,
        *,
        model_call_index: int,
        deadline: float,
        run_route: object | None,
    ) -> ModelResponse:
        model = self._model
        if not self._stream_model_calls or not isinstance(
            model, StreamingModelProvider
        ):
            generate_for_run = getattr(model, "generate_for_run", None)
            if run_route is not None and callable(generate_for_run):
                routed_generate = cast(
                    Callable[[object, ModelRequest], Awaitable[ModelResponse]],
                    generate_for_run,
                )
                awaitable = routed_generate(run_route, request)
            else:
                awaitable = model.generate(request)
            return await _before(deadline, awaitable)

        async def consume() -> ModelResponse:
            completed: ModelResponse | None = None
            stream_for_run = getattr(model, "stream_for_run", None)
            if run_route is not None and callable(stream_for_run):
                routed_stream = cast(
                    Callable[[object, ModelRequest], AsyncIterator[ModelStreamEvent]],
                    stream_for_run,
                )
                events = routed_stream(run_route, request)
            else:
                events = model.stream(request)
            try:
                async with closing_stream(events):
                    async for event in events:
                        if completed is not None:
                            raise ModelProviderError(
                                ProviderErrorCode.MALFORMED_RESPONSE,
                                "model stream continued after its canonical completion",
                                provider_id=self._model.provider_id,
                            )
                        if isinstance(event, ModelTextDelta):
                            self._emit_model_text_delta(
                                run,
                                event.text,
                                model_call_index=model_call_index,
                            )
                        elif isinstance(event, ModelToolCallDelta):
                            pass
                        elif isinstance(event, ModelStreamRestarted):
                            if self._observer is not None:
                                self._emit(
                                    AgentEventKind.MODEL_TEXT_DISCARDED,
                                    run,
                                    {"model_call_index": model_call_index},
                                )
                        elif isinstance(event, ModelStreamCompleted):
                            completed = event.response
                        else:
                            raise ModelProviderError(
                                ProviderErrorCode.MALFORMED_RESPONSE,
                                "model stream returned an unsupported canonical event",
                                provider_id=self._model.provider_id,
                            )
                        # A deterministic or local provider may have an immediately-ready
                        # iterator. Yield so presentation, input, and cancellation remain
                        # responsive even for a high-rate canonical stream.
                        await asyncio.sleep(0)
            except asyncio.CancelledError as error:
                if completed is not None:
                    with_cancelled_model_usage(error, completed.usage)
                raise
            except ModelProviderError as error:
                if completed is not None:
                    # Completion carries the authoritative logical-request usage;
                    # stream cleanup does not submit another model request.
                    error.usage = completed.usage
                    error.attempts = completed.attempts
                raise
            if completed is None:
                raise ModelProviderError(
                    ProviderErrorCode.MALFORMED_RESPONSE,
                    "model stream ended without its canonical completion",
                    provider_id=self._model.provider_id,
                )
            return completed

        return await _before(deadline, consume())

    def _emit_model_text_delta(
        self,
        run: RunInput,
        text: str,
        *,
        model_call_index: int,
    ) -> None:
        if self._observer is None:
            return
        for offset in range(0, len(text), 1_024):
            self._emit(
                AgentEventKind.MODEL_TEXT_DELTA,
                run,
                {
                    "model_call_index": model_call_index,
                    "text": text[offset : offset + 1_024],
                },
            )

    def _emit(
        self,
        kind: AgentEventKind,
        run: RunInput,
        data: dict[str, object],
    ) -> None:
        try:
            event = AgentEvent(
                kind=kind,
                occurred_at=self._clock(),
                run_id=run.id,
                conversation_id=run.conversation_id or run.id,
                data=FrozenJsonObject.from_mapping(data),
                run_origin=run.origin.value,
            )
        except Exception:
            return
        _emit_safely(
            self._observer,
            event,
        )

    def _time_warning(
        self,
        policy: ModePolicy,
        limits: LoopLimits,
        session: RunSession,
        started: float,
        warned: bool,
    ) -> str | None:
        """Tell the model once when its mode's share of the run time is used."""

        if warned or policy.warn_at_share is None:
            return None
        elapsed = (
            asyncio.get_running_loop().time()
            - started
            - session.approval_pauses.seconds()
        )
        if elapsed < policy.warn_at_share * limits.max_wall_time_seconds:
            return None
        return time_warning(limits.max_wall_time_seconds - elapsed)

    def _wall_time_exhausted(
        self, started: float, limits: LoopLimits, session: RunSession
    ) -> bool:
        elapsed = asyncio.get_running_loop().time() - started
        return (
            elapsed - session.approval_pauses.seconds() >= limits.max_wall_time_seconds
        )

    def _usage_limit_reason(
        self,
        usage: ModelUsage,
        limits: LoopLimits,
    ) -> str | None:
        cost_limit = limits.max_estimated_cost_usd
        if cost_limit is not None:
            estimate = usage.cost_estimate
            if estimate.amount_usd is not None and estimate.amount_usd >= cost_limit:
                return "cost_limit_reached"
            # A route with no price is bounded by tokens alone; other unknown
            # cost on a capped run cannot be counted, so the run stops.
            if (
                estimate.status is not CostEstimateStatus.COMPLETE
                and estimate.code not in UNPRICED_COST_CODES
            ):
                return "cost_limit_unpriced_route"
        if usage.budget_tokens >= limits.max_total_tokens:
            return "token_limit_reached"
        return None


def _assistant_message(response: ModelResponse) -> CanonicalMessage:
    content = () if response.text is None else (TextBlock(response.text),)
    return CanonicalMessage(
        role=MessageRole.ASSISTANT,
        content=content,
        tool_calls=response.tool_calls,
        provider_id=response.provider_id,
        provider_metadata=response.provider_metadata,
    )


def _finish_reason_failure(finish_reason: FinishReason) -> str:
    failures = {
        FinishReason.LENGTH: "model_output_limit",
        FinishReason.CONTENT_FILTER: "content_filtered",
        FinishReason.ERROR: "model_response_error",
    }
    try:
        return failures[finish_reason]
    except KeyError as error:
        raise ValueError(
            f"finish reason is not a terminal failure: {finish_reason.value}"
        ) from error


def _begin_run_route(provider: object, request: ModelRequest) -> object | None:
    begin = getattr(provider, "begin_run", None)
    if not callable(begin):
        return None
    return begin(request.sensitivity)


def _run_route_provider_ids(
    provider: object,
    run_route: object | None,
) -> tuple[str, ...]:
    candidates = getattr(run_route, "candidate_provider_ids", None)
    if isinstance(candidates, tuple) and all(
        isinstance(item, str) and item for item in candidates
    ):
        return candidates
    provider_id = getattr(provider, "provider_id", None)
    if not isinstance(provider_id, str) or not provider_id:
        raise LoopPreparationError("model_route_identity_unavailable")
    return (provider_id,)


def _provider_supports_run_request(
    provider: object,
    run_route: object | None,
    request: ModelRequest,
) -> bool:
    probe = getattr(provider, "supports_run_request", None)
    if run_route is not None and callable(probe):
        try:
            return probe(run_route, request) is True
        except Exception:
            return False
    return provider_supports_request_policy(provider, request)


def _cost_is_countable(usage: ModelUsage) -> bool:
    estimate = usage.cost_estimate
    return (
        estimate.status is CostEstimateStatus.COMPLETE
        or estimate.code == "no_model_attempts"
    )


def _provider_has_complete_run_pricing(
    provider: object,
    run_route: object | None,
    request: ModelRequest,
) -> bool:
    probe = getattr(provider, "has_complete_run_pricing", None)
    if run_route is not None and callable(probe):
        try:
            return probe(run_route, request) is True
        except Exception:
            return False
    return provider_has_complete_pricing(provider, request)


async def _prepare_tools(
    tools: ToolRuntime,
    run: RunInput,
    session: RunSession | None,
) -> object:
    prepare_session = getattr(tools, "prepare_session", None)
    if session is not None and callable(prepare_session):
        prepare = cast(
            Callable[[RunSession], Awaitable[object]],
            prepare_session,
        )
        return await prepare(session)
    return await tools.prepare_run(run)


async def _execute_tools(
    tools: ToolRuntime,
    session: RunSession | None,
    run: RunInput,
    calls: tuple[ToolCall, ...],
    *,
    projection: object,
    messages: tuple[CanonicalMessage, ...],
    sensitivity: ModelSensitivity,
) -> ToolBatchOutcome:
    execute_session = getattr(tools, "execute_session", None)
    if session is not None and callable(execute_session):
        execute = cast(
            Callable[..., Awaitable[ToolBatchOutcome]],
            execute_session,
        )
        return await execute(
            session,
            calls,
            projection=projection,
            messages=messages,
            sensitivity=sensitivity,
        )
    return await tools.execute_all(
        run,
        calls,
        projection=projection,
        messages=messages,
        sensitivity=sensitivity,
    )


def _add_usage(left: ModelUsage, right: ModelUsage) -> ModelUsage:
    if (
        left.total_tokens == 0
        and left.reasoning_tokens == 0
        and left.cache_read_tokens == 0
        and left.cache_write_tokens == 0
        and left.cost_estimate.code == "no_model_attempts"
    ):
        return right
    return ModelUsage(
        input_tokens=left.input_tokens + right.input_tokens,
        output_tokens=left.output_tokens + right.output_tokens,
        reasoning_tokens=left.reasoning_tokens + right.reasoning_tokens,
        cache_read_tokens=left.cache_read_tokens + right.cache_read_tokens,
        cache_write_tokens=left.cache_write_tokens + right.cache_write_tokens,
        cost_estimate=aggregate_cost_estimates(
            (left.cost_estimate, right.cost_estimate)
        ),
    )


def _step_usage_diagnostic(
    request: ModelRequest,
    usage: ModelUsage,
    attempts: tuple[ModelAttemptRecord, ...] | None,
) -> dict[str, object]:
    """Payload-free step usage: counted tokens, never an unknown shown as 0.

    The token fields are exactly what the loop added to run usage. When some
    physical attempts reported no usage, the counted tokens are a lower bound
    and the status is ``partial``.
    """

    data = usage_diagnostic(usage)
    if attempts:
        reasons = tuple(
            reason
            for reason in (item.usage_unavailable_reason for item in attempts)
            if reason is not None
        )
        status = (
            "reported"
            if not reasons
            else "unavailable" if len(reasons) == len(attempts) else "partial"
        )
        known = status != "unavailable"
        data.update(
            usage_status=status,
            usage_unavailable_reason=reasons[0] if reasons else None,
            input_tokens=usage.input_tokens if known else None,
            output_tokens=usage.output_tokens if known else None,
            total_tokens=usage.total_tokens if known else None,
            cache_read_tokens=usage.cache_read_tokens if known else None,
            cache_write_tokens=usage.cache_write_tokens if known else None,
            reasoning_tokens=usage.reasoning_tokens if known else None,
        )
    data["remaining_tokens_before"] = request.max_total_tokens
    data["attempt_count"] = None if attempts is None else len(attempts)
    data["attempts"] = (
        None if attempts is None else [item.diagnostic() for item in attempts]
    )
    return data


def _interruption_code(error: BaseException) -> str:
    if isinstance(error, asyncio.CancelledError):
        return "cancelled"
    if isinstance(error, TimeoutError):
        return ProviderErrorCode.TIMEOUT.value
    return "unexpected_internal_error"


def _with_note(note: str | None, addition: str | None) -> str | None:
    return "\n\n".join(part for part in (note, addition) if part) or None


def _completed_steps(messages: tuple[CanonicalMessage, ...]) -> int:
    return sum(message.role is MessageRole.ASSISTANT for message in messages)


def _artifact_refs(result: ToolResultBlock) -> tuple[ArtifactRef, ...]:
    if result.is_error:
        return ()
    values = result.output.get("artifacts", (result.output.get("artifact"),))
    if not isinstance(values, (tuple, list)) or len(values) > 4:
        return ()
    refs = []
    for value in values:
        if not isinstance(value, Mapping):
            continue
        try:
            ref = artifact_ref_from_mapping(value)
        except (TypeError, ValueError):
            continue
        if ref.call_id == result.call_id and ref not in refs:
            refs.append(ref)
    return tuple(refs)


def _artifact_delivery(result: ToolResultBlock) -> ArtifactDeliveryReceipt | None:
    if result.is_error or result.output.get("kind") != "artifact.delivery_receipt":
        return None
    value = result.output.get("data")
    if not isinstance(value, Mapping):
        return None
    try:
        return artifact_delivery_receipt_from_mapping(value)
    except (TypeError, ValueError):
        return None


def _duration_ms(started: float) -> int:
    elapsed = asyncio.get_running_loop().time() - started
    return max(0, int(elapsed * 1_000))


async def _before(deadline: float, awaitable: Awaitable[_T]) -> _T:
    async with asyncio.timeout_at(deadline):
        return await awaitable


async def _done_before(
    deadline: Callable[[], float],
    pauses: ApprovalPauses,
    worker: asyncio.Future[Any],
    *,
    card_seconds: float | None = None,
) -> bool:
    """Wait for ``worker`` until ``deadline``, which open approval cards stop."""

    loop = asyncio.get_running_loop()
    while True:
        if pauses.paused:
            # A person is deciding: wait for the work or the card, untimed
            # unless the run's approval rule bounds how long it stays open.
            card_until = (
                None if card_seconds is None else pauses.opened_at + card_seconds
            )
            resumed = asyncio.ensure_future(pauses.resumed.wait())
            try:
                await asyncio.wait(
                    (worker, resumed),
                    timeout=(
                        None
                        if card_until is None
                        else max(0.0, card_until - loop.time())
                    ),
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                resumed.cancel()
            if (
                pauses.paused
                and not worker.done()
                and card_until is not None
                and loop.time() >= card_until
            ):
                return False
        remaining = max(0.0, deadline() - loop.time())
        # Wake when a card opens, so its own bound applies from then.
        opened = asyncio.ensure_future(pauses.opened.wait())
        try:
            await asyncio.wait(
                (worker, opened),
                timeout=remaining,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            opened.cancel()
        # A card opened or closed meanwhile moves the deadline; wait again.
        if worker.done():
            return True
        if not pauses.paused and deadline() <= loop.time():
            return False


async def _tool_batch_before(
    deadline: Callable[[], float],
    session: RunSession,
    awaitable: Awaitable[ToolBatchOutcome],
    calls: tuple[ToolCall, ...],
    *,
    recovery_timeout_seconds: float,
    card_seconds: float | None = None,
) -> tuple[ToolBatchOutcome, bool]:
    worker: asyncio.Future[ToolBatchOutcome] = asyncio.ensure_future(awaitable)
    try:
        done = await _done_before(
            deadline, session.approval_pauses, worker, card_seconds=card_seconds
        )
    except asyncio.CancelledError:
        worker.cancel(ToolBatchInterruption.CANCELLED.value)
        outcome = await _recover_tool_batch(
            worker,
            calls,
            ToolBatchInterruption.CANCELLED,
            timeout_seconds=recovery_timeout_seconds,
        )
        return outcome, True
    if done:
        return _validated_tool_batch(worker.result()), False
    worker.cancel(ToolBatchInterruption.DEADLINE.value)
    outcome = await _recover_tool_batch(
        worker,
        calls,
        ToolBatchInterruption.DEADLINE,
        timeout_seconds=recovery_timeout_seconds,
    )
    return outcome, False


async def _recover_tool_batch(
    worker: asyncio.Future[ToolBatchOutcome],
    calls: tuple[ToolCall, ...],
    interruption: ToolBatchInterruption,
    *,
    timeout_seconds: float,
) -> ToolBatchOutcome:
    settled = await _complete_before_cancellation(
        asyncio.wait((worker,), timeout=timeout_seconds)
    )
    if not settled[0]:
        worker.cancel(interruption.value)
        worker.add_done_callback(_consume_tool_batch_future)
        return _unknown_batch(calls, interruption)
    try:
        outcome = await _complete_before_cancellation(worker)
    except asyncio.CancelledError:
        return _unknown_batch(calls, interruption)
    return _validated_tool_batch(outcome, interruption=interruption)


def _consume_tool_batch_future(
    worker: asyncio.Future[ToolBatchOutcome],
) -> None:
    try:
        worker.exception()
    except BaseException:
        pass


def _validated_tool_batch(
    value: ToolBatchOutcome,
    *,
    interruption: ToolBatchInterruption | None = None,
) -> ToolBatchOutcome:
    if not isinstance(value, ToolBatchOutcome):
        raise TypeError("tool runtime must return ToolBatchOutcome")
    if interruption is None or value.interruption_kind is interruption:
        return value
    return ToolBatchOutcome(
        ordered_results=value.ordered_results,
        interruption_kind=interruption,
        outcome_certainty=value.outcome_certainty,
    )


def _unknown_batch(
    calls: tuple[ToolCall, ...],
    interruption: ToolBatchInterruption,
) -> ToolBatchOutcome:
    return ToolBatchOutcome(
        ordered_results=tuple(
            ToolResultBlock(
                call_id=call.id,
                is_error=True,
                output={
                    "error": {
                        "code": "outcome_unknown",
                        "message": (
                            "The tool runtime did not return a classified outcome "
                            "within the bounded interruption path."
                        ),
                        "details": {
                            "interruption_kind": interruption.value,
                            "outcome_certainty": (
                                ToolBatchCertainty.OUTCOME_UNKNOWN.value
                            ),
                        },
                    }
                },
            )
            for call in calls
        ),
        interruption_kind=interruption,
        outcome_certainty=ToolBatchCertainty.OUTCOME_UNKNOWN,
    )


async def _complete_before_cancellation(awaitable: Awaitable[_T]) -> _T:
    async def complete() -> _T:
        return await awaitable

    worker = asyncio.create_task(complete())
    while not worker.done():
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError:
            continue
    return worker.result()


__all__ = [
    "AgentLoop",
    "ContextBuilder",
    "InMemoryTranscriptStore",
    "LoopPreparationError",
    "PreparedLoopRun",
    "ToolRuntime",
    "TranscriptStore",
]
