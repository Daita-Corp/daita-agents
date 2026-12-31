"""Select ordered model providers and apply transport-only retries and fallbacks."""

from __future__ import annotations

import asyncio
import random
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
)
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, replace
from decimal import Decimal
from enum import Enum
from typing import cast

from .._json import FrozenJsonObject
from ..errors import ErrorRetryability
from ..security import SecretReference
from ._lifecycle import (
    FIRST_PROGRESS_TIMEOUT,
    IDLE_PROGRESS_TIMEOUT,
    UNSENT_TRANSPORT_FAILURES,
    NativeOwner,
    await_cleanup,
    closing_stream,
    materialize_request,
    shutdown_deadline,
)
from .errors import (
    UNREADABLE_REPLY,
    ModelProviderError,
    ProviderErrorCode,
    ProviderFailureDiagnostic,
    ProviderFailurePhase,
    before_generation,
    interrupted_model_usage,
    with_cancelled_model_attempts,
    with_cancelled_model_usage,
)
from .models import (
    ModelAttemptRecord,
    ModelProfile,
    ModelRequest,
    ModelResponse,
    ModelSensitivity,
    ModelStreamCompleted,
    ModelStreamEvent,
    ModelStreamRestarted,
    ModelTextDelta,
    ModelUsage,
)
from .pricing import (
    STALL_USAGE_UNREPORTED,
    CostEstimate,
    CostEstimateStatus,
    aggregate_cost_estimates,
)
from .protocols import (
    ManagedModelProvider,
    ModelProvider,
    StreamingModelProvider,
    provider_has_complete_pricing,
    provider_supports_request_policy,
)
from .provider_definitions import reasoning_efforts

ProviderAdmission = Callable[
    [str, float | None],
    Awaitable[AbstractAsyncContextManager[object]],
]


@asynccontextmanager
async def _unadmitted_provider_attempt() -> AsyncIterator[None]:
    yield None


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts_per_candidate: int = 2
    max_total_attempts: int = 3
    backoff_seconds: float = 0.25

    def __post_init__(self) -> None:
        if (
            not isinstance(self.max_attempts_per_candidate, int)
            or isinstance(self.max_attempts_per_candidate, bool)
            or not 1 <= self.max_attempts_per_candidate <= 5
        ):
            raise ValueError("retry attempts must be from 1 through 5")
        if (
            type(self.max_total_attempts) is not int
            or not 1 <= self.max_total_attempts <= 25
        ):
            raise ValueError("total attempts must be from 1 through 25")
        if (
            not isinstance(self.backoff_seconds, (int, float))
            or isinstance(self.backoff_seconds, bool)
            or not 0 <= self.backoff_seconds <= 30
        ):
            raise ValueError("retry backoff_seconds must be from 0 through 30")
        object.__setattr__(self, "backoff_seconds", float(self.backoff_seconds))


@dataclass(frozen=True, slots=True)
class ModelProviderRegistration:
    provider: ModelProvider
    profile: ModelProfile
    allowed_sensitivities: frozenset[ModelSensitivity] = frozenset(
        {ModelSensitivity.PUBLIC, ModelSensitivity.INTERNAL}
    )
    close_with_router: bool = False
    concurrency_key: str | None = None

    def __post_init__(self) -> None:
        if self.provider.provider_id != self.profile.id:
            raise ValueError("provider and profile identities differ")
        if not isinstance(self.close_with_router, bool):
            raise TypeError("close_with_router must be a boolean")
        if self.close_with_router and not isinstance(
            self.provider, ManagedModelProvider
        ):
            raise TypeError("a router-owned provider must support managed close")
        if self.concurrency_key is not None and (
            not isinstance(self.concurrency_key, str)
            or not self.concurrency_key
            or any(character in self.concurrency_key for character in "\r\n\x00")
        ):
            raise ValueError("provider concurrency key must be bounded text or None")
        allowed = frozenset(self.allowed_sensitivities)
        if not allowed or any(
            not isinstance(item, ModelSensitivity) for item in allowed
        ):
            raise ValueError("allowed_sensitivities must contain model sensitivities")
        object.__setattr__(self, "allowed_sensitivities", allowed)


@dataclass(frozen=True, slots=True)
class ModelRouteCandidate:
    provider_id: str
    profile: ModelProfile
    base_url: str | None = None
    secret_reference: SecretReference | None = None
    allowed_sensitivities: frozenset[ModelSensitivity] = frozenset(
        {ModelSensitivity.PUBLIC, ModelSensitivity.INTERNAL}
    )
    # None keeps the provider's default; a level is fixed for the provider's life.
    reasoning_effort: str | None = None

    def __post_init__(self) -> None:
        if self.provider_id != self.profile.id:
            raise ValueError("route candidate provider_id must match its profile")
        if self.reasoning_effort is not None and self.reasoning_effort not in (
            reasoning_efforts(*self.provider_id.split(":", 1))
        ):
            raise ValueError(
                f"{self.provider_id} does not accept reasoning effort "
                f"{self.reasoning_effort!r}"
            )
        if self.base_url is not None and (
            not isinstance(self.base_url, str) or not self.base_url.strip()
        ):
            raise ValueError("base_url must be non-empty when provided")
        if self.secret_reference is not None and not isinstance(
            self.secret_reference, SecretReference
        ):
            raise TypeError("secret_reference must be SecretReference or None")
        allowed = frozenset(self.allowed_sensitivities)
        if not allowed or any(
            not isinstance(item, ModelSensitivity) for item in allowed
        ):
            raise ValueError("route candidate requires an allowed sensitivity")
        object.__setattr__(self, "allowed_sensitivities", allowed)


@dataclass(frozen=True, slots=True)
class ModelRoute:
    candidates: tuple[ModelRouteCandidate, ...]
    retry_policy: RetryPolicy = RetryPolicy()

    def __post_init__(self) -> None:
        candidates = tuple(self.candidates)
        if not candidates or any(
            not isinstance(item, ModelRouteCandidate) for item in candidates
        ):
            raise ValueError("model route requires candidates")
        ids = tuple(item.provider_id for item in candidates)
        if len(ids) != len(set(ids)):
            raise ValueError("model route candidates cannot repeat")
        if not isinstance(self.retry_policy, RetryPolicy):
            raise TypeError("retry_policy must be RetryPolicy")
        object.__setattr__(self, "candidates", candidates)

    @property
    def model_profile(self) -> ModelProfile:
        if len(self.candidates) == 1:
            return self.candidates[0].profile
        profiles = tuple(item.profile for item in self.candidates)
        return ModelProfile(
            id="router:configured",
            context_window_tokens=min(item.context_window_tokens for item in profiles),
            max_output_tokens=min(item.max_output_tokens for item in profiles),
            supports_tools=all(item.supports_tools for item in profiles),
            supports_parallel_tools=all(
                item.supports_parallel_tools for item in profiles
            ),
            supports_structured_output=all(
                item.supports_structured_output for item in profiles
            ),
            supports_streaming=all(item.supports_streaming for item in profiles),
            supports_reasoning=all(item.supports_reasoning for item in profiles),
            supports_vision=all(item.supports_vision for item in profiles),
            supports_documents=all(item.supports_documents for item in profiles),
        )


class ModelTask(str, Enum):
    """Work that can use another model than the agent's main one."""

    ROUTINE = "routine"
    JOB = "job"
    # A sub-run without its own model uses the one of the run that started it.
    SUBRUN = "subrun"

    @property
    def label(self) -> str:
        return "sub-runs" if self is ModelTask.SUBRUN else f"{self.value}s"


@dataclass(slots=True)
class RunRoute:
    """One explicit provider-selection handle owned by a single run."""

    candidate_provider_ids: tuple[str, ...]
    initial_sensitivity: ModelSensitivity
    selected_provider_id: str | None = None

    def __post_init__(self) -> None:
        candidates = tuple(self.candidate_provider_ids)
        if not candidates or len(candidates) != len(set(candidates)):
            raise ValueError("run route requires distinct candidate provider IDs")
        if any(not isinstance(item, str) or not item for item in candidates):
            raise ValueError("run route candidate provider IDs must be non-empty")
        if not isinstance(self.initial_sensitivity, ModelSensitivity):
            raise TypeError("run route initial sensitivity is invalid")
        if self.selected_provider_id is not None and (
            self.selected_provider_id not in candidates
        ):
            raise ValueError("run route selected provider is not a candidate")
        self.candidate_provider_ids = candidates


class _AttemptLog:
    """Read-only copy of each physical attempt the router accounts for.

    Every entry mirrors exactly one ``attempt_usage`` append (plus an attempt
    interrupted in flight), so the records reconcile with the aggregate usage.
    Nothing here feeds usage, budgets or retry decisions.
    """

    def __init__(self) -> None:
        self._records: list[ModelAttemptRecord] = []
        self._current: tuple[str, int, int, float] | None = None

    def begin(self, provider_id: str, candidate: int, total: int) -> None:
        self._current = (provider_id, candidate, total, _monotonic())

    def finish(self, outcome: str, usage: ModelUsage) -> None:
        current = self._current
        if current is None:
            return
        self._current = None
        provider_id, candidate, total, started = current
        try:
            record = ModelAttemptRecord(
                provider_id=provider_id,
                candidate_attempt_number=candidate,
                total_attempt_number=total,
                duration_ms=max(0, int((_monotonic() - started) * 1000)),
                outcome=outcome,
                retried=False,
                usage=usage,
            )
        except Exception:
            # A diagnostic can never interrupt routing or accounting.
            return
        if self._records:
            # A later attempt means the previous one was retried or fell back.
            self._records[-1] = replace(self._records[-1], retried=True)
        self._records.append(record)

    def interrupted(
        self, outcome: str, error: BaseException, in_flight: bool
    ) -> tuple[ModelAttemptRecord, ...]:
        if in_flight:
            self.finish(outcome, interrupted_model_usage(error))
        return self.records()

    def records(self) -> tuple[ModelAttemptRecord, ...]:
        return tuple(self._records)


def _monotonic() -> float:
    return asyncio.get_running_loop().time()


def _attempt_outcome(error: ModelProviderError) -> str:
    return "stalled" if _unreported_stall(error) else error.code.value


def _with_attempts(
    error: ModelProviderError, attempts: tuple[ModelAttemptRecord, ...]
) -> ModelProviderError:
    error.attempts = attempts
    return error


class ModelRouter:
    """Try eligible providers in order; retry only normalized transient failures."""

    def __init__(
        self,
        candidates: Iterable[ModelProviderRegistration],
        *,
        retry_policy: RetryPolicy = RetryPolicy(),
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        registrations = tuple(candidates)
        if not registrations or any(
            not isinstance(item, ModelProviderRegistration) for item in registrations
        ):
            raise ValueError("router requires provider registrations")
        if len({item.provider.provider_id for item in registrations}) != len(
            registrations
        ):
            raise ValueError("router providers cannot repeat")
        self._candidates = registrations
        self._retry_policy = retry_policy
        self._sleep = sleep
        self._close_task: asyncio.Task[None] | None = None
        self._native_owner = NativeOwner()
        self._provider_admission: ProviderAdmission | None = None

    def bind_provider_admission(
        self,
        admission: ProviderAdmission,
    ) -> None:
        """Bind the one host-owned candidate-attempt permit boundary."""

        if not callable(admission):
            raise TypeError("provider admission must be callable")
        if self._provider_admission is not None:
            raise RuntimeError("provider admission is already bound")
        self._provider_admission = admission

    @property
    def provider_admission_bound(self) -> bool:
        return self._provider_admission is not None

    @property
    def provider_id(self) -> str:
        return self.model_profile.id

    @property
    def candidates(self) -> tuple[ModelProviderRegistration, ...]:
        return self._candidates

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    @property
    def model_profile(self) -> ModelProfile:
        return ModelRoute(
            tuple(
                ModelRouteCandidate(
                    provider_id=item.profile.id,
                    profile=item.profile,
                    allowed_sensitivities=item.allowed_sensitivities,
                )
                for item in self._candidates
            ),
            self._retry_policy,
        ).model_profile

    async def close(self, *, deadline: float | None = None) -> None:
        """Join once-only cleanup without activating unused delegates."""

        deadline = shutdown_deadline(deadline)
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._finish_close(deadline))
        await await_cleanup(
            self._close_task, deadline=deadline, owner=self._native_owner
        )

    async def _finish_close(self, deadline: float) -> None:
        # Ask every owner to close before waiting on any slow one.
        closures = [
            asyncio.create_task(
                cast(ManagedModelProvider, registration.provider).close(
                    deadline=deadline
                )
            )
            for registration in reversed(self._candidates)
            if registration.close_with_router
        ]
        results = await asyncio.gather(*closures, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result

    def _require_open(self) -> None:
        self._native_owner.require_available()
        if self._close_task is not None:
            raise before_generation(
                ModelProviderError(
                    ProviderErrorCode.PROVIDER_UNAVAILABLE,
                    "model router is closed",
                ),
                code="router_closed",
            )

    def supports_request_policy(self, request: ModelRequest) -> bool:
        return any(_eligible(item, request) for item in self._candidates)

    def has_complete_pricing(self, request: ModelRequest) -> bool:
        eligible = tuple(item for item in self._candidates if _eligible(item, request))
        return bool(eligible) and all(
            provider_has_complete_pricing(item.provider, request) for item in eligible
        )

    def begin_run(self, sensitivity: ModelSensitivity) -> RunRoute:
        """Freeze the eligible initial candidate order for one run."""

        self._require_open()
        if not isinstance(sensitivity, ModelSensitivity):
            raise TypeError("run route sensitivity must be ModelSensitivity")
        candidates = tuple(
            item.provider.provider_id
            for item in self._candidates
            if sensitivity in item.allowed_sensitivities
            and item.profile.available
            and item.profile.healthy
        )
        if not candidates:
            raise ModelProviderError(
                ProviderErrorCode.INVALID_REQUEST,
                "no configured provider is eligible for the run sensitivity",
            )
        return RunRoute(candidates, sensitivity)

    def supports_run_request(self, route: RunRoute, request: ModelRequest) -> bool:
        return any(_eligible(item, request) for item in self._run_candidates(route))

    def has_complete_run_pricing(
        self,
        route: RunRoute,
        request: ModelRequest,
    ) -> bool:
        eligible = tuple(
            item for item in self._run_candidates(route) if _eligible(item, request)
        )
        return bool(eligible) and all(
            provider_has_complete_pricing(item.provider, request) for item in eligible
        )

    async def generate(self, request: ModelRequest) -> ModelResponse:
        return await self._generate(request, None)

    async def generate_for_run(
        self,
        route: RunRoute,
        request: ModelRequest,
    ) -> ModelResponse:
        return await self._generate(request, route)

    async def _generate(
        self,
        request: ModelRequest,
        route: RunRoute | None,
    ) -> ModelResponse:
        self._require_open()
        request = materialize_request(request, attempt=False)
        total_attempts = 0
        last_error: ModelProviderError | None = None
        attempt_usage: list[ModelUsage] = []
        attempts = _AttemptLog()
        in_flight = False
        candidates = self._candidates if route is None else self._run_candidates(route)
        try:
            for registration in candidates:
                if not _eligible(registration, request):
                    continue
                for attempt in range(self._retry_policy.max_attempts_per_candidate):
                    attempt_request = self._admit_attempt(
                        request, attempt_usage, total_attempts, last_error
                    )
                    total_attempts += 1
                    in_flight = True
                    attempts.begin(
                        registration.provider.provider_id, attempt + 1, total_attempts
                    )
                    try:
                        permit = await self._admit_provider(
                            registration,
                            attempt_request,
                        )
                        async with permit:
                            attempt_request = _attempt_started(attempt_request)
                            response = await registration.provider.generate(
                                attempt_request
                            )
                    except ModelProviderError as error:
                        if error.provider_id is None:
                            error.provider_id = registration.provider.provider_id
                        in_flight = False
                        last_error = error
                        _number_attempt(error, attempt + 1, total_attempts)
                        attempt_usage.append(_attempt_usage(error))
                        attempts.finish(_attempt_outcome(error), attempt_usage[-1])
                        _require_recoverable_usage(request, error, attempt_usage)
                        if not await self._wait_for_retry(
                            request, error, attempt, attempt_usage, total_attempts
                        ):
                            break
                    else:
                        in_flight = False
                        attempt_usage.append(response.usage)
                        attempts.finish("completed", response.usage)
                        if route is not None:
                            route.selected_provider_id = (
                                registration.provider.provider_id
                            )
                        return _number_response(
                            replace(
                                response,
                                usage=_aggregate_usage(attempt_usage),
                                attempts=attempts.records(),
                            ),
                            attempt + 1,
                            total_attempts,
                        )
        except asyncio.CancelledError as error:
            # Record the in-flight attempt before the aggregate replaces its usage.
            interrupted = attempts.interrupted("cancelled", error, in_flight)
            raise with_cancelled_model_attempts(
                with_cancelled_model_usage(
                    error,
                    _interruption_usage(error, attempt_usage, in_flight),
                ),
                interrupted,
            ) from None
        except TimeoutError as error:
            raise _with_attempts(
                ModelProviderError(
                    ProviderErrorCode.TIMEOUT,
                    "The model request deadline expired.",
                    usage=_interruption_usage(error, attempt_usage, in_flight),
                ),
                attempts.interrupted(ProviderErrorCode.TIMEOUT.value, error, in_flight),
            ) from None
        except ModelProviderError as error:
            raise _with_attempts(error, attempts.records())
        except Exception as error:
            raise _with_attempts(
                ModelProviderError(
                    ProviderErrorCode.MALFORMED_RESPONSE,
                    "The model provider boundary failed.",
                    usage=_interruption_usage(error, attempt_usage, in_flight),
                ),
                attempts.interrupted(
                    ProviderErrorCode.MALFORMED_RESPONSE.value, error, in_flight
                ),
            ) from None
        if last_error is not None:
            raise _with_attempts(
                _aggregate_failure(last_error, attempt_usage), attempts.records()
            )
        raise _with_attempts(
            ModelProviderError(
                ProviderErrorCode.INVALID_REQUEST,
                "no configured provider can handle this request",
                usage=_aggregate_usage(attempt_usage),
            ),
            attempts.records(),
        )

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        """Route one canonical stream; after output, only a stall is replayed."""

        async with closing_stream(self._stream(request, None)) as events:
            async for event in events:
                yield event

    async def stream_for_run(
        self,
        route: RunRoute,
        request: ModelRequest,
    ) -> AsyncIterator[ModelStreamEvent]:
        async with closing_stream(self._stream(request, route)) as events:
            async for event in events:
                yield event

    async def _stream(
        self,
        request: ModelRequest,
        route: RunRoute | None,
    ) -> AsyncIterator[ModelStreamEvent]:
        """Replay an attempt that failed before output, or that stalled.

        A stall after output is replayed too: nothing acts on a reply before its
        completion. When text was already passed on, ModelStreamRestarted tells
        the consumer to discard it before the next attempt streams.
        """
        self._require_open()
        request = materialize_request(request, attempt=False)
        total_attempts = 0
        last_error: ModelProviderError | None = None
        attempt_usage: list[ModelUsage] = []
        attempts = _AttemptLog()
        in_flight = False
        text_streamed = False
        candidates = self._candidates if route is None else self._run_candidates(route)
        try:
            for registration in candidates:
                if not _eligible(registration, request):
                    continue
                if not registration.profile.supports_streaming:
                    continue
                for attempt in range(self._retry_policy.max_attempts_per_candidate):
                    attempt_request = self._admit_attempt(
                        request, attempt_usage, total_attempts, last_error
                    )
                    if text_streamed:
                        text_streamed = False
                        yield ModelStreamRestarted()
                    total_attempts += 1
                    emitted = False
                    completed = False
                    in_flight = True
                    attempts.begin(
                        registration.provider.provider_id, attempt + 1, total_attempts
                    )
                    try:
                        permit = await self._admit_provider(
                            registration,
                            attempt_request,
                        )
                        async with permit:
                            attempt_request = _attempt_started(attempt_request)
                            async with closing_stream(
                                _candidate_stream(
                                    registration.provider, attempt_request
                                )
                            ) as events:
                                async for event in events:
                                    # Completion is visible progress. The permit is
                                    # retained through stream cleanup, then released
                                    # before any retry backoff or route change.
                                    emitted = True
                                    if isinstance(event, ModelStreamCompleted):
                                        completed = True
                                        in_flight = False
                                        attempt_usage.append(event.response.usage)
                                        attempts.finish(
                                            "completed", event.response.usage
                                        )
                                        terminal = replace(
                                            event.response,
                                            usage=_aggregate_usage(attempt_usage),
                                            attempts=attempts.records(),
                                        )
                                        break
                                    if isinstance(event, ModelTextDelta):
                                        text_streamed = True
                                    yield event
                        if completed:
                            if route is not None:
                                route.selected_provider_id = (
                                    registration.provider.provider_id
                                )
                            request.remaining_after(_aggregate_usage(()))
                            yield ModelStreamCompleted(
                                _number_response(terminal, attempt + 1, total_attempts)
                            )
                            return
                        raise ModelProviderError(
                            ProviderErrorCode.MALFORMED_RESPONSE,
                            "provider stream ended without a canonical completion",
                            provider_id=registration.provider.provider_id,
                            diagnostic=ProviderFailureDiagnostic(
                                phase=ProviderFailurePhase.STREAM_TERMINAL,
                                code="canonical_completion_missing",
                            ),
                        )
                    except ModelProviderError as error:
                        in_flight = False
                        last_error = error
                        # Cleanup after completion is not another model attempt.
                        if not completed:
                            if error.provider_id is None:
                                error.provider_id = registration.provider.provider_id
                            _number_attempt(error, attempt + 1, total_attempts)
                            attempt_usage.append(_attempt_usage(error))
                            attempts.finish(_attempt_outcome(error), attempt_usage[-1])
                        _require_recoverable_usage(
                            request,
                            error,
                            attempt_usage,
                            emitted=emitted,
                            completed=completed,
                        )
                        if not await self._wait_for_retry(
                            request, error, attempt, attempt_usage, total_attempts
                        ):
                            break
        except asyncio.CancelledError as error:
            # Record the in-flight attempt before the aggregate replaces its usage.
            interrupted = attempts.interrupted("cancelled", error, in_flight)
            raise with_cancelled_model_attempts(
                with_cancelled_model_usage(
                    error,
                    _interruption_usage(error, attempt_usage, in_flight),
                ),
                interrupted,
            ) from None
        except TimeoutError as error:
            raise _with_attempts(
                ModelProviderError(
                    ProviderErrorCode.TIMEOUT,
                    "The model request deadline expired.",
                    usage=_interruption_usage(error, attempt_usage, in_flight),
                ),
                attempts.interrupted(ProviderErrorCode.TIMEOUT.value, error, in_flight),
            ) from None
        except ModelProviderError as error:
            raise _with_attempts(error, attempts.records())
        except Exception as error:
            raise _with_attempts(
                ModelProviderError(
                    ProviderErrorCode.MALFORMED_RESPONSE,
                    "The model provider stream failed.",
                    usage=_interruption_usage(error, attempt_usage, in_flight),
                ),
                attempts.interrupted(
                    ProviderErrorCode.MALFORMED_RESPONSE.value, error, in_flight
                ),
            ) from None
        if last_error is not None:
            raise _with_attempts(
                _aggregate_failure(last_error, attempt_usage), attempts.records()
            )
        raise _with_attempts(
            ModelProviderError(
                ProviderErrorCode.INVALID_REQUEST,
                "no configured provider can stream this request",
                usage=_aggregate_usage(attempt_usage),
            ),
            attempts.records(),
        )

    async def _admit_provider(
        self,
        registration: ModelProviderRegistration,
        request: ModelRequest,
    ) -> AbstractAsyncContextManager[object]:
        admission = self._provider_admission
        if admission is None:
            return _unadmitted_provider_attempt()
        key = registration.concurrency_key or (
            f"provider:{registration.provider.provider_id}"
        )
        try:
            return await admission(key, request.deadline)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            raise before_generation(
                ModelProviderError(
                    ProviderErrorCode.PROVIDER_UNAVAILABLE,
                    "model provider admission is unavailable",
                    provider_id=registration.provider.provider_id,
                ),
                code="provider_admission_unavailable",
            ) from error

    def _admit_attempt(self, request, usage, total_attempts, last_error):
        if total_attempts >= self._retry_policy.max_total_attempts:
            assert last_error is not None
            raise _aggregate_failure(last_error, usage)
        narrowed = request.remaining_after(_aggregate_usage(usage))
        return materialize_request(narrowed)

    async def _wait_for_retry(
        self,
        request: ModelRequest,
        error: ModelProviderError,
        attempt: int,
        usage: list[ModelUsage],
        total_attempts: int,
    ) -> bool:
        """One retry/backoff policy for both delivery modes, within existing limits."""
        if (
            (
                error.retryability is not ErrorRetryability.TRANSIENT
                and not _unreadable_reply(error)
            )
            or attempt + 1 >= self._retry_policy.max_attempts_per_candidate
            or total_attempts >= self._retry_policy.max_total_attempts
        ):
            return False
        request.remaining_after(_aggregate_usage(usage))
        delay = error.retry_after_seconds
        if delay is None:
            delay = min(
                30.0, self._retry_policy.backoff_seconds * (2**attempt)
            ) * random.uniform(0.75, 1.0)
        # Never shorten a server's minimum wait. A request cannot spend unlimited
        # time waiting or begin a retry with an already exhausted deadline.
        if delay > 60 or (
            request.deadline is not None
            and asyncio.get_running_loop().time() + delay >= request.deadline
        ):
            raise _aggregate_failure(error, usage)
        if delay:
            async with asyncio.timeout_at(request.deadline):
                await self._sleep(delay)
        request.remaining_after(_aggregate_usage(usage))
        return True

    def _run_candidates(
        self,
        route: RunRoute,
    ) -> tuple[ModelProviderRegistration, ...]:
        if not isinstance(route, RunRoute):
            raise TypeError("route must be RunRoute")
        configured = {item.provider.provider_id: item for item in self._candidates}
        if any(item not in configured for item in route.candidate_provider_ids):
            raise ValueError("run route does not belong to this router")
        provider_ids = (
            (route.selected_provider_id,)
            if route.selected_provider_id is not None
            else route.candidate_provider_ids
        )
        return tuple(configured[item] for item in provider_ids)


def _eligible(registration: ModelProviderRegistration, request: ModelRequest) -> bool:
    profile = registration.profile
    if request.sensitivity not in registration.allowed_sensitivities:
        return False
    if not profile.available or not profile.healthy:
        return False
    if request.tools and not profile.supports_tools:
        return False
    if request.response_schema is not None and not profile.supports_structured_output:
        return False
    return provider_supports_request_policy(registration.provider, request)


def _require_recoverable_usage(
    request: ModelRequest,
    error: ModelProviderError,
    usage: list[ModelUsage],
    *,
    emitted: bool = False,
    completed: bool = False,
) -> None:
    emitted = emitted or error.canonical_emitted
    if (
        completed
        or error.terminal_observed
        # A stalled reply never completed, so nothing acted on its output. Its
        # usage is unreported, so a dollar cap still ends the request.
        or (
            emitted
            and not (
                _unreported_stall(error) and request.max_estimated_cost_usd is None
            )
        )
        or error.cleanup_unresolved
        or error.code
        in {
            ProviderErrorCode.CLEANUP_TIMEOUT,
            ProviderErrorCode.CLEANUP_FAILED,
            ProviderErrorCode.OWNER_UNAVAILABLE,
        }
    ) or (
        (
            request.max_total_tokens is not None
            or request.max_estimated_cost_usd is not None
        )
        and error.usage.cost_estimate.status is not CostEstimateStatus.COMPLETE
        and not (
            request.max_estimated_cost_usd is None and _failed_without_result(error)
        )
    ):
        raise _aggregate_failure(error, usage) from None


_STALL_TIMEOUT_CODES = frozenset({FIRST_PROGRESS_TIMEOUT, IDLE_PROGRESS_TIMEOUT})


def _failed_without_result(error: ModelProviderError) -> bool:
    """A failure that left no completed output for the run to act on.

    The caller has already excluded terminal output, unresolved cleanup and any
    output before a failure other than a stall. Rate limits, unavailable
    providers (5xx and dropped connections), stalls and unsent transport
    timeouts are safe to replay with the identical request. Their consumption may
    be unreported: without a dollar cap the token limit can be exceeded by at
    most one unmeasured attempt per replay within the bounded retry policy, and
    a dollar-capped request replays only when the attempt proved zero usage.
    Attempt-deadline timeouts may have generated unobservable output and are
    never exempt.
    """

    if _unreadable_reply(error) or error.code in {
        ProviderErrorCode.RATE_LIMIT_ERROR,
        ProviderErrorCode.PROVIDER_UNAVAILABLE,
    }:
        return True
    if error.code is not ProviderErrorCode.TIMEOUT:
        return False
    if _unreported_stall(error):
        return True
    attempt = None if error.diagnostic is None else error.diagnostic.attempt
    return (
        attempt is not None
        and attempt.get("transport_error_kind") in UNSENT_TRANSPORT_FAILURES
    )


def _unreadable_reply(error: ModelProviderError) -> bool:
    """A complete reply that was rejected whole, so no tool call in it ran."""

    diagnostic = error.diagnostic
    return diagnostic is not None and diagnostic.code == UNREADABLE_REPLY


def _unreported_stall(error: ModelProviderError) -> bool:
    """A stream that went silent before it completed.

    No tool runs before completion and the caller has checked that cleanup
    resolved, so replaying the same request is safe even after partial output.
    The provider reports no final usage for it, so only routes without
    a dollar cap may replay it. The replayed attempt's tokens are never counted
    toward the request's token limit, which can therefore be exceeded by one
    unreported attempt per replay within the bounded retry policy. Routines
    charge their reservation for it.
    """

    diagnostic = error.diagnostic
    return (
        error.code is ProviderErrorCode.TIMEOUT
        and diagnostic is not None
        and diagnostic.code in _STALL_TIMEOUT_CODES
    )


def _candidate_stream(
    provider: ModelProvider, request: ModelRequest
) -> AsyncIterator[ModelStreamEvent]:
    """Stream a candidate directly, or present generate-only work as completion."""

    if isinstance(provider, StreamingModelProvider):
        return provider.stream(request)
    return _generated_stream(provider, request)


async def _generated_stream(
    provider: ModelProvider, request: ModelRequest
) -> AsyncIterator[ModelStreamEvent]:
    yield ModelStreamCompleted(await provider.generate(request))


def _attempt_usage(error: ModelProviderError) -> ModelUsage:
    """Name a stall's unreported consumption so settlement can charge it."""

    if not _unreported_stall(error):
        return error.usage
    return replace(
        error.usage, cost_estimate=CostEstimate.unavailable(STALL_USAGE_UNREPORTED)
    )


def _number_attempt(error: ModelProviderError, candidate: int, total: int) -> None:
    diagnostic = error.diagnostic or ProviderFailureDiagnostic(
        phase=ProviderFailurePhase.PROVIDER_BOUNDARY, code=error.code.value
    )
    material = {} if diagnostic.attempt is None else diagnostic.attempt.to_dict()
    material.update(candidate_attempt_number=candidate, total_attempt_number=total)
    error.diagnostic = replace(
        diagnostic, attempt=FrozenJsonObject.from_mapping(material)
    )


def _number_response(
    response: ModelResponse, candidate: int, total: int
) -> ModelResponse:
    metadata = dict(response.provider_metadata)
    existing = metadata.get("attempt_diagnostic")
    diagnostic = dict(existing) if isinstance(existing, Mapping) else {}
    diagnostic.update(candidate_attempt_number=candidate, total_attempt_number=total)
    metadata["attempt_diagnostic"] = diagnostic
    return replace(response, provider_metadata=metadata)


def _interruption_usage(
    error: BaseException,
    usage: list[ModelUsage],
    in_flight: bool,
) -> ModelUsage:
    return _aggregate_usage(
        [*usage, interrupted_model_usage(error)] if in_flight else usage
    )


def _aggregate_failure(
    error: ModelProviderError, usage: Iterable[ModelUsage]
) -> ModelProviderError:
    return ModelProviderError(
        error.code,
        str(error),
        provider_id=error.provider_id,
        retry_after_seconds=error.retry_after_seconds,
        usage=_aggregate_usage(usage),
        diagnostic=error.diagnostic,
        terminal_observed=error.terminal_observed,
        cleanup_unresolved=error.cleanup_unresolved,
        canonical_emitted=error.canonical_emitted,
    )


def _aggregate_usage(items: Iterable[ModelUsage]) -> ModelUsage:
    usage = tuple(items)
    if not usage:
        return ModelUsage(cost_estimate=CostEstimate.complete(Decimal(0)))
    return ModelUsage(
        input_tokens=sum(item.input_tokens for item in usage),
        output_tokens=sum(item.output_tokens for item in usage),
        reasoning_tokens=sum(item.reasoning_tokens for item in usage),
        cache_read_tokens=sum(item.cache_read_tokens for item in usage),
        cache_write_tokens=sum(item.cache_write_tokens for item in usage),
        cost_estimate=aggregate_cost_estimates(item.cost_estimate for item in usage),
    )


def _attempt_started(request: ModelRequest) -> ModelRequest:
    """The attempt's own clock starts once it holds a provider slot.

    Waiting for the slot still counts against the request's deadline.
    """

    return materialize_request(replace(request, attempt_deadline=None))


__all__ = [
    "ModelProviderRegistration",
    "ModelRoute",
    "ModelRouteCandidate",
    "ModelRouter",
    "ModelTask",
    "RetryPolicy",
    "RunRoute",
]
