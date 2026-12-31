"""Claim, execute, recover, and converge scheduled-read occurrences."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from dataclasses import replace
from datetime import datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from typing import Any

from .._json import canonical_json
from ..artifacts.models import ArtifactError
from ..artifacts.store import AgentHomeArtifactStore
from ..capabilities import (
    AccessMode,
    ExecutionScope,
    ExecutionScopeKind,
    OperationalEffect,
)
from ..capability_runtime import (
    CapabilityRuntime,
    MachineRunScope,
    MachineScopeBuilder,
)
from ..distribution import DistributionOwner, OutcomeArtifactReference
from ..distribution.owner import conversation_inbox_plan
from ..grants import actions_to_tell
from ..hosting.execution_governor import AdmissionClosedError
from ..hosting.session_models import SessionModels
from ..llm.errors import ProviderErrorCode
from ..llm.models import ModelSensitivity
from ..llm.routing import ModelTask
from ..loop.models import (
    InstructionAuthority,
    LoopExit,
    LoopExitKind,
    RunInput,
    RunOrigin,
    RunStartEnvelope,
)
from ..observation import SupervisorStatus
from ..storage.errors import (
    StorageError,
    StorageUnavailableError,
)
from ..storage.sqlite_records import (
    MAX_UNEXPECTED_FAILURES,
    unexpected_is_retryable,
)
from .models import (
    MAX_EVENTS_PER_RUN,
    ROUTINE_INBOX_SENSITIVITY,
    ROUTINE_OUTCOME,
    ROUTINE_SKIP_NOTICE_WINDOW,
    CheckResult,
    EventSchedule,
    RoutineEvent,
    RoutineOccurrence,
    RoutineOccurrenceDisposition,
    RoutineSlotKind,
    RoutineState,
    ScheduledRoutine,
)
from .owner import RoutineCheckError, RoutineOwner, RoutineSupervisorStore

_logger = logging.getLogger(__name__)

_DEFAULT_POLL_SECONDS = 1.0
# Backstop only; every in-process change wakes the driver; must exceed a consumer pool's idle window.
_IDLE_WAIT_SECONDS = 300.0
# A provider quota rejection holds new claims on that route, doubling per repeat.
# Loop exits do not carry the provider's retry-after, so the window is bounded here.
_QUOTA_HOLD_INITIAL = timedelta(minutes=5)
_QUOTA_HOLD_MAXIMUM = timedelta(hours=1)
# Different routines of one agent that run at once, those waiting on a card
# included. One of the agent's default background slots stays free for its jobs.
# shortcut: this many unanswered cards hold up the other routines until one is
# answered or expires; stop counting waiting runs if that shows up.
_PARALLEL_RUNS = 6
# Checks of different event routines made at once, apart from the runs above, so
# a slow server delays neither runs nor other routines' times.
_PARALLEL_CHECKS = 4
# What a run is told of its events; with its allowed actions, it fits a payload.
_MAX_TOLD_EVENTS_BYTES = 28 * 1024
_RUN_ID = re.compile(r"run-[0-9a-f]{32}\Z")

RoutineRunExecutor = Callable[
    [RoutineOccurrence, RunInput],
    Awaitable[LoopExit | None],
]


class RoutineSupervisor:
    """Drive one bounded scheduled-routine owner under an admitted host."""

    def __init__(
        self,
        *,
        agent_id: str,
        store: RoutineSupervisorStore,
        owner: RoutineOwner,
        runtime: CapabilityRuntime,
        distribution: DistributionOwner,
        artifacts: AgentHomeArtifactStore,
        execute_run: RoutineRunExecutor | None,
        machine_scope: MachineScopeBuilder,
        models: SessionModels,
        per_run_max_tokens: int,
        per_run_max_cost_usd: Decimal | None,
        clock: Callable[[], datetime],
        id_factory: Callable[[str], str],
        poll_seconds: float = _DEFAULT_POLL_SECONDS,
        repeatable: Callable[[], Mapping[str, str]] = dict,
        check: Callable[[ScheduledRoutine], Awaitable[CheckResult]] | None = None,
    ) -> None:
        """The model and per-run limits are the agent's own: every occurrence
        runs with the routines' current model and the normal run limits. ``repeatable``
        names the capabilities a run may use and still be tried again, with
        their current contract digests. ``check`` makes an event routine's read."""
        if not isinstance(agent_id, str) or not agent_id:
            raise ValueError("routine supervisor agent_id must be non-empty text")
        if execute_run is not None and not callable(execute_run):
            raise TypeError("routine run executor must be callable or None")
        if not callable(machine_scope):
            raise TypeError("routine machine scope builder must be callable")
        if per_run_max_tokens < 1:
            raise ValueError("routine supervisor needs the agent's run limits")
        if not isinstance(poll_seconds, (int, float)) or not 0 < poll_seconds <= 30:
            raise ValueError("routine supervisor poll interval is outside its bound")
        self._agent_id = agent_id
        self._ended: Callable[[str], Awaitable[None]] | None = None
        self._store = store
        self._owner = owner
        self._runtime = runtime
        self._distribution = distribution
        self._artifacts = artifacts
        self._execute_run = execute_run
        self._machine_scope = machine_scope
        self._models = models
        self._per_run_max_tokens = per_run_max_tokens
        self._per_run_max_cost_usd = per_run_max_cost_usd
        self._clock = clock
        self._id_factory = id_factory
        self._poll_seconds = float(poll_seconds)
        self._repeatable = repeatable
        self._wake = asyncio.Event()
        self._driver: asyncio.Task[None] | None = None
        # One run per routine at a time; different routines run side by side,
        # so a card open in one never holds up another.
        self._workers: dict[str, asyncio.Task[None]] = {}
        self._check = check
        self._checks: dict[str, asyncio.Task[None]] = {}
        self._closing = False
        self._host_closed = False
        self._failed = False
        self._failure_code: str | None = None
        self._consecutive_failures = 0
        self._unexpected_failures = 0
        self._retry_at = 0.0
        self._quota_holds: dict[str, tuple[datetime, timedelta]] = {}
        self._claim_refused = False
        self._lease_ends_at: datetime | None = None
        # When each routine that ever skipped a slot last recorded one.
        self._skips_recorded_at: dict[str, datetime] = {}

    def bind_ended(self, ended: Callable[[str], Awaitable[None]]) -> None:
        """Call ``ended`` with an occurrence's id when each attempt is settled."""

        self._ended = ended

    async def _finalize(self, occurrence_id: str, **facts: Any) -> None:
        finalized = await self._store.finalize_routine_occurrence(
            self._agent_id, occurrence_id, repeatable=self._repeatable(), **facts
        )
        if finalized is None:
            return
        if self._ended is not None:
            await self._ended(occurrence_id)
        await self._observe_skips(finalized[0].routine_id)

    @property
    def status(self) -> SupervisorStatus:
        return SupervisorStatus(
            name="routines",
            state=(
                "failed"
                if self._failed
                else (
                    "stopped"
                    if self._driver is None or self._driver.done()
                    else "retrying" if self._consecutive_failures else "running"
                )
            ),
            consecutive_failures=self._consecutive_failures,
            failure_code=self._failure_code,
            active_runs=len(self._running()),
            skipped_routines=sum(
                self._clock() - recorded_at <= ROUTINE_SKIP_NOTICE_WINDOW
                for recorded_at in self._skips_recorded_at.values()
            ),
        )

    def _stop_for_host_close(self) -> None:
        """Stop claiming work once host admission closes; this is not a failure.

        The host drains admitted work and then joins this supervisor's tasks in
        ``close`` before any storage closes.
        """
        if not self._host_closed:
            self._host_closed = True
            _logger.info("routines supervisor stopped (host_closing)")
        self._wake.set()

    def _record_failure(self, error: BaseException) -> None:
        if isinstance(error, AdmissionClosedError):
            self._stop_for_host_close()
            return
        if self._failed:
            return
        self._consecutive_failures += 1
        self._failure_code = (
            error.code if isinstance(error, StorageError) else "supervisor_failed"
        )
        if isinstance(error, StorageUnavailableError):
            pass
        elif unexpected_is_retryable(error):
            self._unexpected_failures += 1
            self._failed = self._unexpected_failures >= MAX_UNEXPECTED_FAILURES
        else:
            self._failed = True
        if self._failed:
            _logger.error(
                "routines supervisor stopped (%s, %s)",
                self._failure_code,
                type(error).__name__,
            )
            if self._driver is not None and self._driver is not asyncio.current_task():
                self._driver.cancel("supervisor_failed")
        else:
            self._retry_at = asyncio.get_running_loop().time() + min(
                5.0, 0.1 * 2 ** min(self._consecutive_failures - 1, 6)
            )
        self._wake.set()

    async def start(self) -> None:
        if self._driver is not None:
            raise RuntimeError("routine supervisor is already started")
        for routine in await self._store.list_scheduled_routines(
            self._agent_id, limit=None
        ):
            self._record_skips(routine)
        await self._recover()
        self._driver = asyncio.create_task(
            self._drive(),
            name=f"daita-routine-supervisor:{self._agent_id}",
        )

    async def next_wake_at(self) -> datetime | None:
        """Read-only: when this supervisor next has work, as ``_drive`` would act."""
        if self._execute_run is None:
            return None
        deadline, lease_end = await self._store.routine_wake_times(self._agent_id)
        now = self._clock()
        held = [
            hold[0]
            for route in self._models.for_task(ModelTask.ROUTINE).route_ids
            if (hold := self._quota_holds.get(route))
        ]
        if deadline is not None and any(end > now for end in held):
            # A hold delays claiming until it ends, even for a slot due earlier.
            deadline = max(deadline, *held)
        return min((t for t in (deadline, lease_end) if t is not None), default=None)

    def wake(self) -> None:
        if not self._closing:
            self._wake.set()

    def model_changed(self) -> None:
        """Claim occurrences held by the old model's quota on the new one now."""

        self._quota_holds.clear()
        self.wake()

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        current_loop = asyncio.get_running_loop()
        tasks = tuple(
            item
            for item in (
                self._driver,
                *self._workers.values(),
                *self._checks.values(),
            )
            if item is not None and item.get_loop() is current_loop
        )
        if tasks:
            self._wake.set()
        for task in tasks:
            task.cancel("host_closing")
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._driver = None
        self._workers.clear()
        self._checks.clear()

    async def _drive(self) -> None:
        try:
            while not self._closing and not self._failed and not self._host_closed:
                while (
                    remaining := self._retry_at - asyncio.get_running_loop().time()
                ) > 0:
                    await asyncio.sleep(remaining)
                failures_before_poll = self._consecutive_failures
                self._wake.clear()
                try:
                    if self._execute_run is not None:
                        await self._recover()
                        await self._claim_due()
                    timeout = _IDLE_WAIT_SECONDS
                    if self._execute_run is not None:
                        now = self._clock()
                        # A dead host's claim is recovered only once its lease ends.
                        if (
                            self._lease_ends_at is not None
                            and self._lease_ends_at > now
                        ):
                            timeout = max(
                                0.05, (self._lease_ends_at - now).total_seconds()
                            )
                        deadline = await self._store.next_routine_deadline(
                            self._agent_id
                        )
                        until_deadline = (
                            None
                            if deadline is None
                            else (deadline - now).total_seconds()
                        )
                        if until_deadline is not None and until_deadline > 0:
                            timeout = min(timeout, max(0.05, until_deadline))
                        elif until_deadline is not None:
                            # Past due and unclaimable this pass: wait for the cause to
                            # end. Effect and worker blocks wake the driver themselves.
                            if self._quota_held(now):
                                timeout = min(
                                    timeout, max(0.05, self._quota_hold_end(now))
                                )
                            elif self._claim_refused or self._checks:
                                # A routine being checked is past due itself and
                                # must not hide the next one's time.
                                timeout = min(timeout, self._poll_seconds)
                except AdmissionClosedError:
                    self._stop_for_host_close()
                    break
                except Exception as error:
                    self._record_failure(error)
                    continue
                if (
                    not self._failed
                    and self._consecutive_failures == failures_before_poll
                    and not self._running()
                ):
                    self._consecutive_failures = 0
                    self._unexpected_failures = 0
                    self._failure_code = None
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=timeout)
                except TimeoutError:
                    pass
        except asyncio.CancelledError:
            return
        finally:
            workers = (*self._workers.values(), *self._checks.values())
            if self._failed and workers:
                for worker in workers:
                    worker.cancel("supervisor_failed")
                await asyncio.gather(*workers, return_exceptions=True)

    def _running(self) -> frozenset[str]:
        """Routines with a run going in this process."""
        return frozenset(
            routine_id
            for routine_id, worker in self._workers.items()
            if not worker.done()
        )

    async def _claim_due(self) -> None:
        self._claim_refused = False
        self._lease_ends_at = None
        now = self._clock()
        running = self._running()
        # Any state: a paused routine's claim still ends by lease (see _drive).
        runnable = await self._store.list_runnable_routines(self._agent_id, due_by=now)
        for routine in sorted(runnable, key=lambda item: item.routine_id):
            if routine.active_occurrence_id is None:
                continue
            occurrence = await self._store.load_routine_occurrence(
                self._agent_id,
                routine.active_occurrence_id,
            )
            if (
                occurrence is not None
                and occurrence.lease_expires_at is not None
                and occurrence.lease_expires_at > now
            ):
                self._lease_ends_at = min(
                    occurrence.lease_expires_at,
                    self._lease_ends_at or occurrence.lease_expires_at,
                )
            if (
                occurrence is not None
                and occurrence.disposition is RoutineOccurrenceDisposition.RETRYABLE
            ):
                if (
                    routine.state is RoutineState.ACTIVE
                    and routine.routine_id not in running
                    and occurrence.retry_at is not None
                    and occurrence.retry_at <= now
                    and self._can_launch()
                    and len(self._running()) < _PARALLEL_RUNS
                    and not self._quota_held(now)
                ):
                    try:
                        claimed = await self._store.claim_routine_retry(
                            self._agent_id,
                            occurrence.occurrence_id,
                            claimed_at=now,
                            claim_token=self._id_factory("routine-claim"),
                        )
                    except ValueError:
                        claimed = None
                    if claimed is None:
                        # It gave way to the next slot: look again soon.
                        self._claim_refused = True
                    else:
                        self._launch(claimed)
                continue
            if (
                routine.state is RoutineState.ACTIVE
                and routine.routine_id not in running
                and len(self._running()) < _PARALLEL_RUNS
                and occurrence is not None
                and occurrence.reserved_run_id is None
                and occurrence.lease_expires_at is not None
                and occurrence.lease_expires_at > now
                and occurrence.disposition is RoutineOccurrenceDisposition.CLAIMED
            ):
                self._launch(occurrence)
        due = sorted(
            (
                routine
                for routine in runnable
                if routine.state is RoutineState.ACTIVE
                and routine.next_due_at is not None
                and routine.next_due_at <= now
                and routine.active_occurrence_id is None
            ),
            key=lambda item: (item.next_due_at, item.routine_id),
        )
        for routine in due:
            assert routine.next_due_at is not None
            if not self._can_launch() or len(self._running()) >= _PARALLEL_RUNS:
                break
            if self._quota_held(now):
                continue
            if isinstance(routine.schedule, EventSchedule):
                if (
                    self._check is not None
                    and routine.routine_id not in running
                    and routine.routine_id not in self._checks
                    and len(self._checks) < _PARALLEL_CHECKS
                ):
                    self._track(
                        self._checks,
                        routine.routine_id,
                        self._look(routine, self._check),
                    )
                continue
            try:
                occurrence = await self._store.claim_due_routine_occurrence(
                    self._agent_id,
                    routine.routine_id,
                    expected_revision=routine.revision,
                    expected_due_at=routine.next_due_at,
                    claimed_at=now,
                    claim_token=self._id_factory("routine-claim"),
                )
            except ValueError:
                self._claim_refused = True
                continue
            if occurrence is None:
                self._claim_refused = True
                continue
            self._launch(occurrence)
            # A claim records the older slots it skipped: report them now, not
            # when its run ends.
            await self._observe_skips(routine.routine_id)

    async def _observe_skips(self, routine_id: str) -> None:
        routine = await self._store.load_scheduled_routine(self._agent_id, routine_id)
        if routine is not None:
            self._record_skips(routine)

    def _record_skips(self, routine: ScheduledRoutine) -> None:
        if routine.recent_skips:
            self._skips_recorded_at[routine.routine_id] = routine.recent_skips[
                0
            ].recorded_at

    def _can_launch(self) -> bool:
        return not (
            self._failed
            or self._host_closed
            or self._closing
            or self._retry_at > asyncio.get_running_loop().time()
        )

    def _launch(self, occurrence: RoutineOccurrence) -> None:
        if not self._can_launch() or occurrence.routine_id in self._running():
            return
        self._track(self._workers, occurrence.routine_id, self._run_held(occurrence))

    def _track(
        self,
        tasks: dict[str, asyncio.Task[None]],
        routine_id: str,
        work: Coroutine[Any, Any, None],
    ) -> None:
        task = asyncio.create_task(work, name=f"daita-routine:{routine_id}")
        tasks[routine_id] = task

        def done(completed: asyncio.Task[None]) -> None:
            if tasks.get(routine_id) is completed:
                del tasks[routine_id]
            if not completed.cancelled():
                error = completed.exception()
                if error is not None:
                    self._record_failure(error)
                elif not self._failed:
                    self._consecutive_failures = 0
                    self._unexpected_failures = 0
                    self._failure_code = None
            self._wake.set()

        task.add_done_callback(done)

    async def _look(
        self,
        routine: ScheduledRoutine,
        check: Callable[[ScheduledRoutine], Awaitable[CheckResult]],
    ) -> None:
        """Make one check of an event routine; start its run if events wait."""

        assert routine.next_due_at is not None
        try:
            async with self._models.hold(ModelTask.ROUTINE):
                found = await check(routine)
        except StorageError:
            raise
        except Exception as error:
            code = _failure_code(error).removeprefix("routine_")
            _logger.warning(
                "routine %s could not be checked (%s)", routine.routine_id, code
            )
            await self._store.record_routine_check_failure(
                self._agent_id,
                routine.routine_id,
                expected_revision=routine.revision,
                expected_due_at=routine.next_due_at,
                failed_at=self._clock(),
                failure_code=code,
            )
            return
        now = self._clock()
        can_start = (
            self._can_launch()
            and len(self._running()) < _PARALLEL_RUNS
            and not self._quota_held(now)
        )
        occurrence = await self._store.record_routine_check(
            self._agent_id,
            routine.routine_id,
            expected_revision=routine.revision,
            expected_due_at=routine.next_due_at,
            checked_at=now,
            found=found,
            claim_token=self._id_factory("routine-claim") if can_start else None,
        )
        if occurrence is not None:
            self._launch(occurrence)

    async def _run_held(self, occurrence: RoutineOccurrence) -> None:
        # The run keeps this model until it ends, as do sub-runs without their own.
        async with self._models.hold(ModelTask.ROUTINE):
            await self._run_claimed(occurrence)

    async def _run_claimed(self, occurrence: RoutineOccurrence) -> None:
        try:
            routine = await self._store.load_scheduled_routine(
                self._agent_id,
                occurrence.routine_id,
            )
            if (
                routine is None
                or routine.revision != occurrence.routine_revision
                or routine.active_occurrence_id != occurrence.occurrence_id
            ):
                return
            if occurrence.attempt_count > 1 and self._ended is not None:
                # A crash may have kept the last attempt's leftovers.
                await self._ended(occurrence.occurrence_id)
            scope = await self._execution_scope(routine, occurrence)
            run_id = self._id_factory("run")
            if _RUN_ID.fullmatch(run_id) is None:
                raise ValueError("routine run identity is invalid")
            events = (
                await self._store.list_routine_events(
                    self._agent_id,
                    routine.routine_id,
                    occurrence_id=occurrence.occurrence_id,
                    limit=MAX_EVENTS_PER_RUN,
                )
                if occurrence.slot_kind is RoutineSlotKind.EVENT
                else ()
            )
            run_input = _run_input(routine, occurrence, scope, run_id, events)
            assert self._execute_run is not None
            result = await self._execute_run(occurrence, run_input)
            if result is None:
                return
            self._observe_quota(result)
            terminal = await self._store.mark_routine_occurrence_run_terminal(
                self._agent_id,
                occurrence.occurrence_id,
                run_id=run_id,
                terminal_at=result.created_at,
            )
            if terminal is None:
                return
            artifact_references: tuple[OutcomeArtifactReference, ...] = ()
            outcome_contract_failure_code = None
            try:
                artifact_references = (
                    await self._distribution.validate_outcome_artifacts(
                        self._artifacts,
                        result.artifacts,
                        contract=ROUTINE_OUTCOME,
                        resulting_run_id=run_id,
                        require_minimum_counts=False,
                    )
                )
            except (ArtifactError, TypeError, ValueError):
                outcome_contract_failure_code = "outcome_artifact_contract_failed"
            await self._finalize(
                occurrence.occurrence_id,
                delivery_id=self._id_factory("delivery"),
                finalized_at=self._clock(),
                artifact_references=artifact_references,
                outcome_contract_failure_code=outcome_contract_failure_code,
            )
        except asyncio.CancelledError:
            raise
        except StorageError:
            raise
        except Exception as error:
            await self._fail_unbound(occurrence, error)

    def _quota_held(self, now: datetime) -> bool:
        """Leave due slots unclaimed while any route of the routines' model is over quota."""
        return any(
            hold[0] > now
            for route in self._models.for_task(ModelTask.ROUTINE).route_ids
            if (hold := self._quota_holds.get(route)) is not None
        )

    def _quota_hold_end(self, now: datetime) -> float:
        return max(
            (hold[0] - now).total_seconds()
            for route in self._models.for_task(ModelTask.ROUTINE).route_ids
            if (hold := self._quota_holds.get(route)) is not None and hold[0] > now
        )

    def _observe_quota(self, result: LoopExit) -> None:
        if self._models.replaced:
            return  # It says nothing about the model the next run uses.
        if result.kind is LoopExitKind.COMPLETED:
            # Completed exits carry no provider identity; any route served.
            for route in self._models.current.route_ids:
                self._quota_holds.pop(route, None)
            return
        provider = result.provider_id
        if (
            provider is not None
            and result.kind is LoopExitKind.FAILED
            and result.reason == ProviderErrorCode.RATE_LIMIT_ERROR.value
        ):
            previous = self._quota_holds.get(provider)
            if previous is not None and previous[0] > self._clock():
                # Runs started before the hold add nothing to it.
                return
            window = (
                _QUOTA_HOLD_INITIAL
                if previous is None
                else min(previous[1] * 2, _QUOTA_HOLD_MAXIMUM)
            )
            self._quota_holds[provider] = (self._clock() + window, window)
            _logger.warning("routine model route over quota; holding new claims")

    async def _fail_unbound(
        self,
        occurrence: RoutineOccurrence,
        error: BaseException,
    ) -> None:
        current = await self._store.load_routine_occurrence(
            self._agent_id,
            occurrence.occurrence_id,
        )
        if current is None or current.reserved_run_id is not None:
            return
        await self._finalize(
            occurrence.occurrence_id,
            delivery_id=self._id_factory("delivery"),
            finalized_at=self._clock(),
            failure_code=_failure_code(error),
        )

    async def _recover(self) -> None:
        recovered_at = self._clock()
        recovered = await self._store.recover_stale_routine_occurrences(
            self._agent_id,
            recovered_at=recovered_at,
            claim_token_factory=lambda occurrence_id: self._id_factory("routine-claim"),
            # A run going here is not stale, however long it waits for a slot.
            skip_routine_ids=self._running(),
        )
        for occurrence in recovered:
            try:
                if (
                    occurrence.disposition
                    is RoutineOccurrenceDisposition.RUN_TERMINAL_PENDING_FINALIZATION
                ):
                    (
                        artifact_references,
                        outcome_contract_failure_code,
                    ) = await self._recovered_artifact_references(occurrence)
                    await self._finalize(
                        occurrence.occurrence_id,
                        delivery_id=self._id_factory("delivery"),
                        finalized_at=self._clock(),
                        artifact_references=artifact_references,
                        outcome_contract_failure_code=(outcome_contract_failure_code),
                    )
                elif occurrence.reserved_run_id is not None:
                    await self._finalize(
                        occurrence.occurrence_id,
                        delivery_id=self._id_factory("delivery"),
                        finalized_at=self._clock(),
                        failure_code="routine_run_not_started",
                    )
                elif (
                    occurrence.lease_expires_at is None
                    or occurrence.lease_expires_at <= recovered_at
                ):
                    await self._finalize(
                        occurrence.occurrence_id,
                        delivery_id=self._id_factory("delivery"),
                        finalized_at=self._clock(),
                        failure_code="routine_attempt_limit_exceeded",
                    )
                elif self._execute_run is not None:
                    self._launch(occurrence)
            except (ArtifactError, ValueError):
                continue

    async def _recovered_artifact_references(
        self,
        occurrence: RoutineOccurrence,
    ) -> tuple[tuple[OutcomeArtifactReference, ...], str | None]:
        if occurrence.terminal_run_id is None:
            return (), "outcome_artifact_contract_failed"
        result = await self._store.result(occurrence.terminal_run_id)
        if result is None:
            return (), "outcome_artifact_contract_failed"
        try:
            references = await self._distribution.validate_outcome_artifacts(
                self._artifacts,
                result.artifacts,
                contract=ROUTINE_OUTCOME,
                resulting_run_id=occurrence.terminal_run_id,
                require_minimum_counts=False,
            )
        except (ArtifactError, TypeError, ValueError):
            return (), "outcome_artifact_contract_failed"
        return references, None

    async def _execution_scope(
        self,
        routine: ScheduledRoutine,
        occurrence: RoutineOccurrence,
    ) -> ExecutionScope:
        """Fix the occurrence's scope now: current sources and capabilities.

        The routine's named sources narrow it; the routines' current model and
        normal run limits bound it. Nothing else comes from the record
        (invariant 6), and a routine has no sensitivity ceiling of its own.
        """

        fixed = await self._machine_scope(
            RunOrigin.SCHEDULED_ROUTINE,
            routine.source_ids,
            self._models.current.route_ids,
        )
        return routine_execution_scope(
            routine,
            occurrence.occurrence_id,
            fixed,
            routes=self._models.current.route_ids,
            per_run_max_cost_usd=self._per_run_max_cost_usd,
            per_run_max_tokens=self._per_run_max_tokens,
        )


def routine_execution_scope(
    routine: ScheduledRoutine,
    occurrence_id: str,
    fixed: MachineRunScope,
    *,
    routes: tuple[str, ...],
    per_run_max_cost_usd: Decimal | None,
    per_run_max_tokens: int,
) -> ExecutionScope:
    """The scope of one occurrence, or of one check, which has its own ID."""

    return ExecutionScope(
        contract_bindings=fixed.contract_bindings,
        scope_id=f"scope:{occurrence_id}",
        revision=1,
        agent_id=routine.agent_id,
        principal_id=routine.owner_principal_id,
        grant_id=f"routine:{routine.routine_id}:revision:{routine.revision}",
        job_id=None,
        job_revision=None,
        routine_id=routine.routine_id,
        routine_revision=routine.revision,
        occurrence_id=occurrence_id,
        allowed_source_ids=fixed.source_ids,
        allowed_connector_binding_ids=fixed.connector_binding_ids,
        allowed_resource_ids=fixed.resource_ids,
        unrestricted_source_ids=fixed.unrestricted_source_ids,
        allowed_capability_ids=fixed.capability_ids,
        allowed_access_modes=frozenset(AccessMode),
        allowed_operational_effects=frozenset(OperationalEffect),
        sensitivity_ceiling=ModelSensitivity.RESTRICTED,
        eligible_model_routes=routes,
        per_run_max_cost_usd=per_run_max_cost_usd,
        per_run_max_tokens=per_run_max_tokens,
        distribution_plan_digest=conversation_inbox_plan(
            routine.conversation_id,
            sensitivity_ceiling=ROUTINE_INBOX_SENSITIVITY,
        ).plan_digest,
        scope_kind=ExecutionScopeKind.SCHEDULED_ROUTINE,
    )


def _run_input(
    routine: ScheduledRoutine,
    occurrence: RoutineOccurrence,
    scope: ExecutionScope,
    run_id: str,
    events: tuple[RoutineEvent, ...] = (),
) -> RunInput:
    payload: dict[str, object] = {
        "routine_id": routine.routine_id,
        "routine_revision": routine.revision,
        "occurrence_id": occurrence.occurrence_id,
        "scheduled_for": occurrence.scheduled_for.isoformat(),
        "slot_kind": occurrence.slot_kind.value,
        **actions_to_tell(routine.grants),
        **_events_to_tell(events),
    }
    run = machine_run_input(
        routine,
        scope,
        run_id=run_id,
        created_at=occurrence.claimed_at or occurrence.created_at,
        payload=payload,
    )
    return replace(
        run,
        history_sensitivity=max(
            (run.history_sensitivity, *(item.sensitivity for item in events)),
            key=lambda item: item.routing_rank,
        ),
    )


def _events_to_tell(events: tuple[RoutineEvent, ...]) -> dict[str, object]:
    """The events that started a run, as untrusted data within a payload's bound."""

    if not events:
        return {}
    told: list[dict[str, object]] = []
    size = 0
    for event in events:
        bare: dict[str, object] = {
            "id": event.key,
            "noticed_at": event.noticed_at.isoformat(),
        }
        for item in ({**bare, "item": event.facts}, bare):
            added = len(canonical_json(item).encode("utf-8")) + 1
            if size + added <= _MAX_TOLD_EVENTS_BYTES:
                told.append(item)
                size += added
                break
    return {
        "events": told,
        **(
            {"events_not_shown": len(events) - len(told)}
            if len(told) < len(events)
            else {}
        ),
        **(
            {"more_events_may_exist": True}
            if len(events) == MAX_EVENTS_PER_RUN
            or any(item.may_be_more for item in events)
            else {}
        ),
    }


def machine_run_input(
    routine: ScheduledRoutine,
    scope: ExecutionScope,
    *,
    run_id: str,
    created_at: datetime,
    payload: Mapping[str, object],
) -> RunInput:
    """The input of a routine's run, or of its check, which no model sees."""

    return RunInput(
        id=run_id,
        agent_id=routine.agent_id,
        message=routine.authorized_instruction,
        created_at=created_at,
        # Runs live in the routine's own conversation, so they never queue
        # behind its chat; results still go to routine.conversation_id's Inbox.
        conversation_id=routine.routine_id,
        source_scope_ids=routine.source_ids,
        start=RunStartEnvelope(
            origin=RunOrigin.SCHEDULED_ROUTINE,
            instruction_authority=InstructionAuthority.FOREGROUND_AUTHORIZED,
            trusted_instruction_id=(
                f"routine:{routine.routine_id}:revision:{routine.revision}"
            ),
            trusted_instruction=routine.authorized_instruction,
            instruction_digest=routine.instruction_digest,
            untrusted_payload=payload,
            payload_digest=(
                "sha256:" + sha256(canonical_json(payload).encode("utf-8")).hexdigest()
            ),
            execution_scope=scope,
        ),
    )


def _failure_code(error: BaseException) -> str:
    raw = getattr(error, "code", type(error).__name__)
    if isinstance(error, RoutineCheckError):
        raw = error.cause
    normalized = re.sub(r"[^a-z0-9_]+", "_", str(raw).casefold()).strip("_")
    return f"routine_{normalized[:96] or 'execution_failed'}"


__all__ = [
    "RoutineRunExecutor",
    "RoutineSupervisor",
    "machine_run_input",
    "routine_execution_scope",
]
