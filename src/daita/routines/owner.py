"""Own routine saves, controls and views for one agent."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta, tzinfo
from decimal import Decimal
from hashlib import sha256
from typing import Protocol, cast
from zoneinfo import ZoneInfo

from .._json import FrozenJsonObject, canonical_json
from ..adapters.mcp import (
    MCPServerBinding,
    MCPToolBinding,
    mcp_action_fingerprint,
    validate_mcp_schema_value,
)
from ..capabilities import (
    RecoveryKind,
    ToolRecovery,
    looks_secret_shaped,
    map_argument_paths,
    recovery_details,
)
from ..distribution import Delivery, OutcomeArtifactReference
from ..errors import DaitaError, ErrorRetryability
from ..grants import (
    ActionGrant,
    TableWriteGrant,
    action_card,
    enabled_actions,
    enabled_writes,
    lapsed,
    sorted_grants,
    text_digest,
    write_text,
)
from ..llm.models import ModelSensitivity
from ..loop.models import LoopExit, Transcript
from ..scope import SOURCE_REF_PREFIX, ScopeRefs, scope_refs
from ..sources.models import SourceRegistration
from ..storage.sqlite_records import RelationalWriteScope
from .models import (
    DEFAULT_CHECK_SECONDS,
    EVENT_OPERATORS,
    MAX_ROUTINE_HISTORY_PAGE_SIZE,
    MAX_ROUTINE_IDENTITY_ITEMS,
    MAX_ROUTINE_LIST_PAGE_SIZE,
    SCHEDULE_INTERPRETER_REVISION,
    AmbiguousTimePolicy,
    Becomes,
    CalendarDaySelector,
    CalendarSchedule,
    CheckResult,
    EventSchedule,
    IntervalSchedule,
    NewItems,
    NonexistentTimePolicy,
    OnceSchedule,
    RoutineControlAction,
    RoutineEvent,
    RoutineIntent,
    RoutineOccurrence,
    RoutineSchedule,
    RoutineState,
    ScheduledRoutine,
    ScheduledRoutineInspection,
    ScheduledRoutineSummary,
)
from .schedule import validate_schedule
from .temporal import next_weekday_utc, system_user_timezone

MAX_RELATIVE_SCHEDULE_SECONDS = 30 * 24 * 60 * 60
SCHEDULE_KEYS = {
    "once": frozenset({"exact_at", "after_seconds"}),
    "interval": frozenset({"interval_seconds", "anchor_at", "anchor_after_seconds"}),
    "once_next_weekday": frozenset({"timezone", "weekday", "hour", "minute"}),
    "calendar": frozenset(
        {
            "timezone",
            "hour",
            "minute",
            "day_selector",
            "weekdays",
            "month_days",
            "months",
            "nonexistent_time_policy",
            "ambiguous_time_policy",
        }
    ),
    "event": frozenset(
        {
            "tool",
            "arguments",
            "interval_seconds",
            "items",
            "id_fields",
            "value",
            *EVENT_OPERATORS,
            "once",
        }
    ),
}
_WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


class RoutineError(DaitaError):
    def __init__(
        self, code: str, message: str, recovery: ToolRecovery | None = None
    ) -> None:
        self.code = code
        self.details = {} if recovery is None else recovery_details(recovery)
        super().__init__(
            message,
            error_code=code,
            retryability=ErrorRetryability.PERMANENT,
        )


class RoutineCheckError(RoutineError):
    """A check could not be made; ``cause`` is the code a routine keeps of it."""

    def __init__(
        self, cause: str, message: str, details: Mapping[str, object] | None = None
    ) -> None:
        super().__init__("routine_check_failed", f"The check failed. {message}"[:2_000])
        self.cause = cause
        self.details = {} if details is None else dict(details)


# The routine to check, and how sensitive what its author has read is.
_SavingCheck = Callable[
    ["ScheduledRoutine", ModelSensitivity], Awaitable["CheckResult"]
]


class RoutineStore(Protocol):
    async def require_effects_unblocked(
        self, agent_id: str, *, run_id: str | None = None, routine_id: str | None = None
    ) -> None: ...

    async def admit_scheduled_routine(
        self,
        routine: ScheduledRoutine,
        *,
        run_immediately: bool = False,
        found: CheckResult | None = None,
    ) -> ScheduledRoutine: ...

    async def list_routine_events(
        self,
        agent_id: str,
        routine_id: str,
        *,
        occurrence_id: str | None = None,
        limit: int = ...,
    ) -> tuple[RoutineEvent, ...]: ...

    async def load_scheduled_routine(
        self, agent_id: str, routine_id: str
    ) -> ScheduledRoutine | None: ...

    async def list_scheduled_routines(
        self,
        agent_id: str,
        *,
        states: frozenset[RoutineState] = frozenset(),
        limit: int = MAX_ROUTINE_LIST_PAGE_SIZE,
    ) -> tuple[ScheduledRoutine, ...]: ...

    async def list_routine_occurrences(
        self,
        agent_id: str,
        routine_id: str,
        *,
        limit: int = MAX_ROUTINE_HISTORY_PAGE_SIZE,
    ) -> tuple[RoutineOccurrence, ...]: ...

    async def list_active_routine_occurrences(
        self,
        agent_id: str,
        *,
        limit: int = MAX_ROUTINE_HISTORY_PAGE_SIZE,
    ) -> tuple[RoutineOccurrence, ...]: ...

    async def load_routine_occurrences(
        self, agent_id: str, occurrence_ids: tuple[str, ...]
    ) -> tuple[RoutineOccurrence, ...]: ...

    async def revise_scheduled_routine(
        self,
        routine: ScheduledRoutine,
        *,
        expected_revision: int,
        found: CheckResult | None = None,
    ) -> ScheduledRoutine | None: ...

    async def transition_scheduled_routine(
        self,
        agent_id: str,
        routine_id: str,
        *,
        expected_revision: int,
        state: RoutineState,
        transitioned_at: datetime,
    ) -> ScheduledRoutine | None: ...

    async def claim_manual_routine_occurrence(
        self,
        agent_id: str,
        routine_id: str,
        *,
        expected_revision: int,
        authorized_control_call_id: str,
        claimed_at: datetime,
        claim_token: str,
    ) -> RoutineOccurrence | None: ...

    async def list_sources(self, agent_id: str) -> tuple[SourceRegistration, ...]: ...

    async def list_relational_write_scopes(
        self, agent_id: str, source_id: str
    ) -> tuple[RelationalWriteScope, ...]: ...

    async def list_mcp_bindings(
        self, agent_id: str
    ) -> tuple[MCPServerBinding, ...]: ...

    async def load(self, run_id: str) -> Transcript: ...


class RoutineSupervisorStore(Protocol):
    """Durable operations required by the routines supervisor."""

    async def record_routine_check(
        self,
        agent_id: str,
        routine_id: str,
        *,
        expected_revision: int,
        expected_due_at: datetime,
        checked_at: datetime,
        found: CheckResult,
        claim_token: str | None,
    ) -> RoutineOccurrence | None: ...

    async def record_routine_check_failure(
        self,
        agent_id: str,
        routine_id: str,
        *,
        expected_revision: int,
        expected_due_at: datetime,
        failed_at: datetime,
        failure_code: str,
    ) -> None: ...

    async def list_routine_events(
        self,
        agent_id: str,
        routine_id: str,
        *,
        occurrence_id: str | None = None,
        limit: int = ...,
    ) -> tuple[RoutineEvent, ...]: ...

    async def claim_routine_retry(
        self,
        agent_id: str,
        occurrence_id: str,
        *,
        claimed_at: datetime,
        claim_token: str,
    ) -> RoutineOccurrence | None: ...

    async def claim_due_routine_occurrence(
        self,
        agent_id: str,
        routine_id: str,
        *,
        expected_revision: int,
        expected_due_at: datetime,
        claimed_at: datetime,
        claim_token: str,
    ) -> RoutineOccurrence | None: ...

    async def finalize_routine_occurrence(
        self,
        agent_id: str,
        occurrence_id: str,
        *,
        delivery_id: str,
        finalized_at: datetime,
        failure_code: str | None = ...,
        artifact_references: tuple[OutcomeArtifactReference, ...] = ...,
        outcome_contract_failure_code: str | None = ...,
        repeatable: Mapping[str, str] = ...,
    ) -> tuple[RoutineOccurrence, Delivery | None] | None: ...

    async def list_scheduled_routines(
        self, agent_id: str, *, states: frozenset[RoutineState] = ..., limit: int = ...
    ) -> tuple[ScheduledRoutine, ...]: ...

    async def load_routine_occurrence(
        self, agent_id: str, occurrence_id: str
    ) -> RoutineOccurrence | None: ...

    async def load_scheduled_routine(
        self, agent_id: str, routine_id: str
    ) -> ScheduledRoutine | None: ...

    async def mark_routine_occurrence_run_terminal(
        self, agent_id: str, occurrence_id: str, *, run_id: str, terminal_at: datetime
    ) -> RoutineOccurrence | None: ...

    async def next_routine_deadline(self, agent_id: str) -> datetime | None: ...

    async def routine_wake_times(
        self, agent_id: str
    ) -> tuple[datetime | None, datetime | None]: ...

    async def recover_stale_routine_occurrences(
        self,
        agent_id: str,
        *,
        recovered_at: datetime,
        claim_token_factory: Callable[[str], str],
        skip_routine_ids: frozenset[str] = frozenset(),
    ) -> tuple[RoutineOccurrence, ...]: ...

    async def result(self, run_id: str) -> LoopExit | None: ...


@dataclass(frozen=True, slots=True)
class PreparedRoutine:
    """One validated routine save, not yet stored, and its confirm card."""

    routine: ScheduledRoutine
    expected_revision: int | None
    run_immediately: bool
    card: FrozenJsonObject
    # What a new event trigger's check returned just now.
    found: CheckResult | None = None


class RoutineOwner:
    """Validate routine saves and own agent-scoped routine transitions."""

    def __init__(
        self,
        *,
        agent_id: str,
        store: RoutineStore,
        clock: Callable[[], datetime],
    ) -> None:
        if not isinstance(agent_id, str) or not agent_id:
            raise ValueError("routine owner agent_id must be non-empty text")
        if not callable(clock):
            raise TypeError("routine owner clock must be callable")
        self.agent_id = agent_id
        self._store = store
        self._clock = clock
        self._wake: Callable[[], None] | None = None
        self._check: _SavingCheck | None = None
        self._source_arguments: Callable[[str], tuple[str, ...]] = lambda _: ()

    def bind_check(
        self,
        check: _SavingCheck,
        source_arguments: Callable[[str], tuple[str, ...]],
    ) -> None:
        """Try each new event trigger with ``check`` before it is saved.

        ``source_arguments`` names a tool's arguments that hold a source.
        """

        self._check = check
        self._source_arguments = source_arguments

    def _rename_sources(
        self, schedule: EventSchedule, rename: Callable[[str], str]
    ) -> FrozenJsonObject:
        def leaf(value: object, _: str) -> object:
            return rename(value) if isinstance(value, str) else value

        return FrozenJsonObject.from_mapping(
            map_argument_paths(
                schedule.arguments,
                ((path, leaf) for path in self._source_arguments(schedule.tool)),
            )
        )

    def bind_wake(self, wake: Callable[[], None]) -> None:
        if self._wake is not None:
            raise RuntimeError("routine owner wake callback is already bound")
        if not callable(wake):
            raise TypeError("routine wake callback must be callable")
        self._wake = wake

    def current_time(self) -> datetime:
        """The same trusted UTC clock used by routine admission and execution."""

        return self._clock()

    async def prepare(
        self,
        intent: RoutineIntent,
        *,
        conversation_id: str | None,
        identity: str,
        routine_id: str | None = None,
        expected_revision: int | None = None,
        origin_run_id: str | None = None,
        reference_at: datetime | None = None,
        relative_at: datetime | None = None,
        request_sensitivity: ModelSensitivity = ModelSensitivity.PUBLIC,
    ) -> PreparedRoutine:
        """Validate one create (no ``routine_id``) or update and build its card.

        A named local instant resolves at ``reference_at`` (default: now), when
        the card was shown, so approval never moves it to a later week.
        Relative delays count from ``relative_at`` (default: ``reference_at``):
        the save after approval passes the moment it commits. A new trigger's
        check runs before the card, so ``request_sensitivity`` limits what its
        arguments may send, as it does for the same read in a run.
        """

        if not isinstance(intent, RoutineIntent):
            raise TypeError("routine intent must be RoutineIntent")
        now = self._clock()
        timing_at = reference_at or now
        saving_at = relative_at or timing_at
        current = None if routine_id is None else await self._load_owned(routine_id)
        if routine_id is not None and (
            current is None
            or (expected_revision is not None and current.revision != expected_revision)
        ):
            raise RoutineError(
                "routine_revision_changed",
                "The routine changed or is no longer owned by this agent.",
            )
        if current is None:
            missing = [
                name
                for name in ("title", "prompt", "schedule")
                if getattr(intent, name) is None
            ]
            if missing:
                raise RoutineError(
                    "routine_argument_missing",
                    "A new routine needs " + ", ".join(missing) + ".",
                )
        elif intent.run_immediately:
            raise RoutineError(
                "routine_immediate_creation_only",
                "run_immediately is for creation; use run_now for an existing routine.",
            )
        prompt = (
            intent.prompt
            if intent.prompt is not None
            else current.authorized_instruction if current is not None else ""
        )
        refs: ScopeRefs | None = None
        if origin_run_id is not None:
            origin = await self._store.load(origin_run_id)
            # The model names sources by the s# handles its own run shows it.
            refs = scope_refs(origin.run.resolved_source_scope)
        relative = isinstance(intent.schedule, FrozenJsonObject) and bool(
            {"after_seconds", "anchor_after_seconds"} & set(intent.schedule)
        )
        if isinstance(intent.schedule, FrozenJsonObject):
            schedule = parse_schedule(
                intent.schedule, reference_at=timing_at, relative_at=saving_at
            )
        elif intent.schedule is not None:
            schedule = intent.schedule
        else:
            assert current is not None
            schedule = current.schedule
        try:
            validate_schedule(schedule)
        except ValueError as error:
            raise RoutineError("routine_schedule_invalid", str(error)) from error
        if intent.run_immediately and isinstance(
            schedule, (OnceSchedule, EventSchedule)
        ):
            raise RoutineError(
                "routine_schedule_invalid",
                "run_immediately needs an interval or calendar schedule.",
            )
        if (
            intent.schedule is not None
            and isinstance(schedule, OnceSchedule)
            and schedule.exact_at <= saving_at
        ):
            raise RoutineError(
                "routine_schedule_passed",
                "The schedule's time passed before creation; choose a later time.",
            )
        registrations = tuple(
            item
            for item in await self._store.list_sources(self.agent_id)
            if item.active
        )
        if intent.schedule is not None and isinstance(schedule, EventSchedule):
            _refuse_unsafe_check(schedule)
            # Stored by ID, so a name cannot come to mean another source.
            schedule = replace(
                schedule,
                arguments=self._rename_sources(
                    schedule,
                    lambda name: _resolve_sources((name,), registrations, refs)[0],
                ),
            )
        source_ids = (
            _resolve_sources(intent.sources, registrations, refs)
            if intent.sources is not None
            else current.source_ids if current is not None else ()
        )
        title = (
            intent.title
            if intent.title is not None
            else current.title if current is not None else ""
        )
        names = {item.id: item.display_name for item in registrations}
        scopes = await enabled_writes(
            self._store,
            self.agent_id,
            source_ids if intent.allow_writes or current and current.grants else (),
        )
        held = () if current is None else current.grants
        # A person approved the held grants for the current prompt and sources, and
        # for who can start its runs, which an event trigger decides.
        kept = (
            held
            if current is not None
            and (prompt, source_ids, _trigger(schedule))
            == (
                current.authorized_instruction,
                current.source_ids,
                _trigger(current.schedule),
            )
            else ()
        )
        actions = (
            await enabled_actions(self._store, self.agent_id)
            if intent.allow_actions or any(isinstance(g, ActionGrant) for g in kept)
            else {}
        )
        grants = sorted_grants(
            (
                *(
                    (item for item in kept if isinstance(item, TableWriteGrant))
                    if intent.allow_writes is None
                    else _resolve_grants(
                        intent.allow_writes,
                        source_ids,
                        registrations,
                        names,
                        scopes,
                        refs,
                    )
                ),
                *(
                    (item for item in kept if isinstance(item, ActionGrant))
                    if intent.allow_actions is None
                    else await _resolve_action_grants(
                        intent.allow_actions,
                        actions,
                        sources_named=bool(source_ids) or not registrations,
                    )
                ),
            )
        )
        if len(grants) > MAX_ROUTINE_IDENTITY_ITEMS:
            raise RoutineError(
                "routine_grant_limit",
                "A routine can hold at most "
                f"{MAX_ROUTINE_IDENTITY_ITEMS} writes and actions without asking.",
            )
        if current is None:
            new_id = (
                "routine-"
                + sha256(f"{self.agent_id}\x00{identity}".encode()).hexdigest()[:32]
            )
            routine = ScheduledRoutine(
                routine_id=new_id,
                agent_id=self.agent_id,
                # Without one, it delivers to the conversation its runs live in.
                conversation_id=conversation_id or new_id,
                owner_principal_id=f"agent:{self.agent_id}",
                title=title,
                authorized_instruction=prompt,
                instruction_digest=text_digest(prompt),
                schedule=schedule,
                schedule_interpreter_revision=SCHEDULE_INTERPRETER_REVISION,
                source_ids=source_ids,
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
                created_at=now,
                updated_at=now,
                grants=grants,
            )
        else:
            routine = replace(
                current,
                title=title,
                authorized_instruction=prompt,
                instruction_digest=text_digest(prompt),
                schedule=schedule,
                source_ids=source_ids,
                revision=current.revision + 1,
                updated_at=max(now, current.updated_at),
                grants=grants,
                # The store keeps an unchanged trigger's own.
                check=None,
            )
        found: CheckResult | None = None
        if isinstance(schedule, EventSchedule) and (
            current is None
            or (schedule, source_ids) != (current.schedule, current.source_ids)
        ):
            if self._check is None:
                raise RoutineError(
                    "routine_event_unavailable",
                    "This agent has no model yet, so it cannot run on events.",
                )
            found = await self._check(routine, request_sensitivity)
        allowed: dict[str, object] = {}
        for field, kind, asked, text in (
            (
                "writes_without_asking",
                TableWriteGrant,
                intent.allow_writes,
                "None. Every write asks again.",
            ),
            (
                "actions_without_asking",
                ActionGrant,
                intent.allow_actions,
                "None. Every action asks again.",
            ),
        ):
            if any(isinstance(item, kind) for item in grants):
                allowed[field] = tuple(
                    (
                        write_text(item, names, scopes)
                        if isinstance(item, TableWriteGrant)
                        else action_card(item, actions)
                    )
                    for item in grants
                    if isinstance(item, kind)
                )
            elif any(isinstance(item, kind) for item in held):
                allowed[field] = text + (
                    " The prompt, sources or trigger changed." if asked is None else ""
                )
        if grants:
            allowed["anything_else"] = "Asks each time"
        card = FrozenJsonObject.from_mapping(
            {
                "title": routine.title,
                "schedule": schedule_text(
                    schedule,
                    run_immediately=intent.run_immediately,
                    from_approval=relative,
                ),
                **(
                    {
                        "check": {
                            "tool": schedule.tool,
                            "arguments": self._rename_sources(
                                schedule, lambda item: names.get(item, item)
                            ),
                        },
                        "started_by": "Anyone who can change what this check reads",
                    }
                    if isinstance(schedule, EventSchedule)
                    else {}
                ),
                "prompt": routine.authorized_instruction,
                "sources": (
                    tuple(names.get(item, item) for item in routine.source_ids)
                    if routine.source_ids
                    else "All current sources"
                ),
                **allowed,
            }
        )
        return PreparedRoutine(
            routine=routine,
            expected_revision=None if current is None else current.revision,
            run_immediately=intent.run_immediately,
            card=card,
            found=found,
        )

    async def save(self, prepared: PreparedRoutine) -> ScheduledRoutine:
        """Store one prepared create or update."""

        try:
            if prepared.expected_revision is None:
                stored = await self._store.admit_scheduled_routine(
                    prepared.routine,
                    run_immediately=prepared.run_immediately,
                    found=prepared.found,
                )
            else:
                revised = await self._store.revise_scheduled_routine(
                    prepared.routine,
                    expected_revision=prepared.expected_revision,
                    found=prepared.found,
                )
                if revised is None:
                    raise RoutineError(
                        "routine_revision_changed",
                        "The routine changed or is no longer owned by this agent.",
                    )
                stored = revised
        except ValueError as error:
            raise self._store_error(error, "routine_save_failed") from error
        self._notify()
        return stored

    async def list(
        self,
        *,
        states: frozenset[RoutineState] = frozenset(),
        limit: int = MAX_ROUTINE_LIST_PAGE_SIZE,
    ) -> tuple[ScheduledRoutineSummary, ...]:
        records = await self._store.list_scheduled_routines(
            self.agent_id,
            states=states,
            limit=limit,
        )
        return tuple(_summary(item) for item in records)

    async def inspect(self, routine_id: str) -> ScheduledRoutineInspection | None:
        routine = await self._load_owned(routine_id)
        if routine is None:
            return None
        occurrences = await self._store.list_routine_occurrences(
            self.agent_id,
            routine_id,
            limit=MAX_ROUTINE_HISTORY_PAGE_SIZE,
        )
        asks_again = await lapsed(self._store, self.agent_id, routine.grants)
        return ScheduledRoutineInspection(
            routine,
            tuple(occurrences),
            tuple(dict.fromkeys(item.label for item in asks_again)),
            (
                await self._store.list_routine_events(self.agent_id, routine_id)
                if isinstance(routine.schedule, EventSchedule)
                else ()
            ),
        )

    async def list_active_occurrences(
        self, *, limit: int = MAX_ROUTINE_HISTORY_PAGE_SIZE
    ) -> tuple[RoutineOccurrence, ...]:
        """Return this agent's queued or running occurrences, newest identity first."""

        return await self._store.list_active_routine_occurrences(
            self.agent_id, limit=limit
        )

    async def load_occurrences(
        self, occurrence_ids: tuple[str, ...]
    ) -> tuple[RoutineOccurrence, ...]:
        """Return the known occurrences among bounded exact identities."""

        return await self._store.load_routine_occurrences(self.agent_id, occurrence_ids)

    async def control(
        self,
        routine_id: str,
        *,
        expected_revision: int,
        action: RoutineControlAction,
        authorized_control_call_id: str,
    ) -> ScheduledRoutine:
        current = await self._load_owned(routine_id)
        if current is None or current.revision != expected_revision:
            raise RoutineError(
                "routine_revision_changed",
                "The routine changed or is no longer owned by this agent.",
            )
        now = self._clock()
        if action in {RoutineControlAction.RUN_NOW, RoutineControlAction.RESUME}:
            # An uncertain write stays unresolved until a person decides.
            await self._store.require_effects_unblocked(
                self.agent_id, routine_id=routine_id
            )
        if action is RoutineControlAction.RUN_NOW:
            if current.state is not RoutineState.ACTIVE:
                raise RoutineError(
                    "routine_not_active", "Only an active routine can run now."
                )
            claim_hash = sha256(
                f"{self.agent_id}\x00{routine_id}\x00{authorized_control_call_id}".encode(
                    "utf-8"
                )
            ).hexdigest()[:32]
            try:
                occurrence = await self._store.claim_manual_routine_occurrence(
                    self.agent_id,
                    routine_id,
                    expected_revision=expected_revision,
                    authorized_control_call_id=authorized_control_call_id,
                    claimed_at=now,
                    claim_token=f"routine-claim-{claim_hash}",
                )
            except ValueError as error:
                raise self._store_error(error, "routine_run_now_failed") from error
            if occurrence is None:
                raise RoutineError(
                    "routine_run_now_conflict",
                    "The routine cannot start a manual occurrence in its current state.",
                )
            self._notify()
            reloaded = await self._load_owned(routine_id)
            if reloaded is None:
                raise RoutineError("routine_not_found", "The routine no longer exists.")
            return reloaded
        target = {
            RoutineControlAction.PAUSE: RoutineState.PAUSED,
            RoutineControlAction.RESUME: RoutineState.ACTIVE,
            RoutineControlAction.DISABLE: RoutineState.DISABLED,
        }[action]
        if (
            action is RoutineControlAction.PAUSE
            and current.state is not RoutineState.ACTIVE
        ):
            raise RoutineError(
                "routine_not_active", "Only an active routine can be paused."
            )
        if action is RoutineControlAction.RESUME and current.state not in {
            RoutineState.PAUSED,
            RoutineState.NEEDS_ATTENTION,
        }:
            raise RoutineError("routine_not_paused", "This routine cannot be resumed.")
        if action is RoutineControlAction.DISABLE and current.state in {
            RoutineState.DISABLED,
            RoutineState.COMPLETED,
            RoutineState.EXPIRED,
        }:
            raise RoutineError("routine_terminal", "This routine is already terminal.")
        try:
            updated = await self._store.transition_scheduled_routine(
                self.agent_id,
                routine_id,
                expected_revision=expected_revision,
                state=target,
                transitioned_at=now,
            )
        except ValueError as error:
            raise self._store_error(error, "routine_control_failed") from error
        if updated is None:
            raise RoutineError(
                "routine_revision_changed", "The routine changed during control."
            )
        self._notify()
        return updated

    async def _load_owned(self, routine_id: str) -> ScheduledRoutine | None:
        if not isinstance(routine_id, str) or not routine_id:
            raise ValueError("routine_id must be non-empty text")
        return await self._store.load_scheduled_routine(self.agent_id, routine_id)

    @staticmethod
    def _store_error(error: ValueError, fallback: str) -> RoutineError:
        code = str(error)
        if not code.startswith("routine_"):
            code = fallback
        return RoutineError(code, "The routine transition failed its current contract.")

    def _notify(self) -> None:
        if self._wake is not None:
            self._wake()


def parse_schedule(
    value: Mapping[str, object],
    *,
    reference_at: datetime,
    relative_at: datetime | None = None,
) -> RoutineSchedule:
    """Turn the JSON schedule shape into a typed schedule.

    A named next local weekday resolves from ``reference_at``; relative
    timing (``after_seconds``, ``anchor_after_seconds``) counts from
    ``relative_at``, which defaults to ``reference_at``.
    """

    relative_at = relative_at or reference_at

    kind = value.get("kind")
    if not isinstance(kind, str) or kind not in SCHEDULE_KEYS:
        raise RoutineError(
            "routine_schedule_invalid",
            "Schedule kind must be once, interval, once_next_weekday, calendar, "
            "or event.",
        )
    unexpected = set(value) - {"kind"} - SCHEDULE_KEYS[kind]
    if unexpected:
        raise RoutineError(
            "routine_schedule_invalid",
            f"Schedule kind {kind!r} does not accept: {', '.join(sorted(unexpected))}.",
        )
    if kind == "once" and ("exact_at" in value) == ("after_seconds" in value):
        raise RoutineError(
            "routine_schedule_invalid",
            "A once schedule needs exact_at or after_seconds.",
        )
    if kind == "interval" and ("anchor_at" in value) == (
        "anchor_after_seconds" in value
    ):
        raise RoutineError(
            "routine_schedule_invalid",
            "An interval schedule needs anchor_at or anchor_after_seconds.",
        )
    try:
        if kind == "event":
            return _parse_event(value)
        if kind == "once":
            return OnceSchedule(
                _relative(value, "after_seconds", relative_at)
                if "after_seconds" in value
                else _instant(value, "exact_at")
            )
        if kind == "interval":
            return IntervalSchedule(
                _integer(value, "interval_seconds"),
                (
                    _relative(value, "anchor_after_seconds", relative_at)
                    if "anchor_after_seconds" in value
                    else _instant(value, "anchor_at")
                ),
            )
        if kind == "once_next_weekday":
            return OnceSchedule(
                next_weekday_utc(
                    now=reference_at,
                    timezone=_string(value, "timezone"),
                    weekday=_integer(value, "weekday"),
                    hour=_integer(value, "hour"),
                    minute=_integer(value, "minute"),
                )
            )
        weekdays = _integers(value, "weekdays")
        month_days = _integers(value, "month_days")
        if "day_selector" in value:
            selector = CalendarDaySelector(_string(value, "day_selector"))
        elif weekdays and not month_days:
            selector = CalendarDaySelector.WEEKDAYS
        elif month_days and not weekdays:
            selector = CalendarDaySelector.MONTH_DAYS
        else:
            selector = CalendarDaySelector.EVERY_DAY
        return CalendarSchedule(
            timezone=_string(value, "timezone"),
            hour=_integer(value, "hour"),
            minute=_integer(value, "minute"),
            day_selector=selector,
            weekdays=weekdays,
            month_days=month_days,
            months=_integers(value, "months"),
            nonexistent_time_policy=NonexistentTimePolicy(
                str(value.get("nonexistent_time_policy", "skip"))
            ),
            ambiguous_time_policy=AmbiguousTimePolicy(
                str(value.get("ambiguous_time_policy", "first"))
            ),
        )
    except RoutineError:
        raise
    except (TypeError, ValueError) as error:
        message = str(error)
        if kind == "calendar":
            message += (
                ". Correct the schedule: day_selector weekdays takes weekdays, "
                "month_days takes month_days, every_day takes neither."
            )
        raise RoutineError("routine_schedule_invalid", message) from error


def _parse_event(value: Mapping[str, object]) -> EventSchedule:
    arguments = value.get("arguments", {})
    if not isinstance(arguments, Mapping):
        raise RoutineError("routine_schedule_invalid", "arguments must be an object.")
    rule: NewItems | Becomes
    if "items" in value and "value" not in value:
        fields = value.get("id_fields")
        if not isinstance(fields, (list, tuple)):
            raise RoutineError(
                "routine_schedule_invalid", "items needs id_fields, a list of names."
            )
        rule = NewItems(_string(value, "items"), tuple(fields))
        unused = set(EVENT_OPERATORS) & set(value)
    else:
        given = [name for name in EVENT_OPERATORS if name in value]
        if "value" not in value or "items" in value or len(given) != 1:
            raise RoutineError(
                "routine_schedule_invalid",
                "An event needs items with id_fields, or value with one of "
                f"{', '.join(EVENT_OPERATORS)}.",
            )
        rule = Becomes(
            _string(value, "value"), given[0], cast(str | None, value[given[0]])
        )
        unused = {"id_fields"} & set(value)
    if unused:
        raise RoutineError(
            "routine_schedule_invalid",
            f"This event does not take {', '.join(sorted(unused))}.",
        )
    return EventSchedule(
        tool=_string(value, "tool"),
        arguments=FrozenJsonObject.from_mapping(arguments),
        rule=rule,
        interval_seconds=(
            _integer(value, "interval_seconds")
            if "interval_seconds" in value
            else DEFAULT_CHECK_SECONDS
        ),
        once=cast(bool, value.get("once", False)),
    )


def _trigger(schedule: RoutineSchedule) -> EventSchedule | None:
    return schedule if isinstance(schedule, EventSchedule) else None


def _refuse_unsafe_check(schedule: EventSchedule) -> None:
    if looks_secret_shaped(canonical_json(schedule.arguments)):
        raise RoutineError(
            "routine_event_secret",
            "A check's arguments are saved, so they cannot hold a password, key "
            "or token.",
        )
    if "save_as" in schedule.arguments:
        raise RoutineError(
            "routine_schedule_invalid", "A check only reads; leave out save_as."
        )


def _event_text(schedule: EventSchedule) -> str:
    rule = schedule.rule
    if isinstance(rule, NewItems):
        noticed = (
            f"{schedule.tool} returns new {rule.items[1:]} "
            f"(by {', '.join(rule.id_fields)})"
        )
    else:
        verb = "is" if rule.operator == "equals" else f"is {rule.operator}"
        noticed = (
            f"{rule.value[1:]} of {schedule.tool} {verb} {canonical_json(rule.target)}"
        )
    text = (
        f"{'Once, when' if schedule.once else 'When'} {noticed}, "
        f"checked every {_duration(schedule.interval_seconds)}"
    )
    return text if len(text) <= 500 else text[:499] + "…"


def schedule_text(
    schedule: RoutineSchedule,
    *,
    run_immediately: bool = False,
    from_approval: bool = False,
) -> str:
    """Describe a schedule in the person's local time."""

    if isinstance(schedule, EventSchedule):
        return _event_text(schedule)
    zone_name = system_user_timezone()
    zone: tzinfo = UTC if zone_name is None else ZoneInfo(zone_name)
    if isinstance(schedule, OnceSchedule):
        text = "Once at " + _local(schedule.exact_at, zone)
    elif isinstance(schedule, IntervalSchedule):
        text = f"Every {_duration(schedule.interval_seconds)} from " + _local(
            schedule.anchor_at, zone
        )
    else:
        if schedule.day_selector is CalendarDaySelector.WEEKDAYS:
            days = "on " + ", ".join(_WEEKDAYS[day - 1] for day in schedule.weekdays)
        elif schedule.day_selector is CalendarDaySelector.MONTH_DAYS:
            days = "on day " + ", ".join(map(str, schedule.month_days))
        else:
            days = "every day"
        months = (
            " in months " + ", ".join(map(str, schedule.months))
            if schedule.months
            else ""
        )
        text = (
            f"Calendar {days}{months} at {schedule.hour:02d}:{schedule.minute:02d} "
            f"{schedule.timezone}"
        )
    if from_approval:
        text += " (timed from approval)"
    return ("Now, then " + text[0].lower() + text[1:]) if run_immediately else text


def schedule_payload(schedule: RoutineSchedule) -> dict[str, object]:
    payload: dict[str, object] = {"kind": schedule.kind.value}
    if isinstance(schedule, EventSchedule):
        rule = schedule.rule
        payload.update(
            tool=schedule.tool,
            arguments=schedule.arguments,
            interval_seconds=schedule.interval_seconds,
            once=schedule.once,
            **(
                {"items": rule.items, "id_fields": rule.id_fields}
                if isinstance(rule, NewItems)
                else {"value": rule.value, rule.operator: rule.target}
            ),
        )
    elif isinstance(schedule, OnceSchedule):
        payload["exact_at"] = schedule.exact_at.isoformat()
    elif isinstance(schedule, IntervalSchedule):
        payload.update(
            {
                "interval_seconds": schedule.interval_seconds,
                "anchor_at": schedule.anchor_at.isoformat(),
            }
        )
    else:
        assert isinstance(schedule, CalendarSchedule)
        payload.update(
            {
                "timezone": schedule.timezone,
                "hour": schedule.hour,
                "minute": schedule.minute,
                "day_selector": schedule.day_selector.value,
                "weekdays": schedule.weekdays,
                "month_days": schedule.month_days,
                "months": schedule.months,
                "nonexistent_time_policy": schedule.nonexistent_time_policy.value,
                "ambiguous_time_policy": schedule.ambiguous_time_policy.value,
            }
        )
    return payload


def _summary(routine: ScheduledRoutine) -> ScheduledRoutineSummary:
    return ScheduledRoutineSummary(
        routine_id=routine.routine_id,
        title=routine.title,
        state=routine.state,
        schedule_kind=routine.schedule.kind,
        next_due_at=routine.next_due_at,
        revision=routine.revision,
        occurrence_count=routine.occurrence_count,
        consecutive_failures=routine.consecutive_failures,
        missed_slots=routine.missed_slots,
        overlapped_slots=routine.overlapped_slots,
        last_skip_recorded_at=(
            routine.recent_skips[0].recorded_at if routine.recent_skips else None
        ),
        check_failure_code=(
            None if routine.check is None else routine.check.failure_code
        ),
    )


def _resolve_sources(
    requested: tuple[str, ...],
    registrations: tuple[SourceRegistration, ...],
    refs: ScopeRefs | None = None,
) -> tuple[str, ...]:
    """Resolve source handles, names or ids against the agent's current sources.

    Handles (``s1``, ``s2``...) mean something only with the origin run's refs.
    """

    resolved: set[str] = set()
    for requested_item in requested:
        item = (
            refs.resolve(SOURCE_REF_PREFIX, requested_item) if refs else None
        ) or requested_item
        matches = {
            source.id
            for source in registrations
            if item == source.id or item.casefold() == source.display_name.casefold()
        }
        if len(matches) > 1:
            raise RoutineError(
                "source_ambiguous",
                f"{len(matches)} sources are named {requested_item!r}.",
                ToolRecovery(
                    RecoveryKind.REQUIRES_HUMAN_PERMISSION,
                    (
                        "Ask the person to rename one of these sources: "
                        + ", ".join(
                            sorted(
                                f"{source.display_name} ({source.adapter_id})"
                                for source in registrations
                                if source.id in matches
                            )
                        )
                    )[:512],
                ),
            )
        if not matches:
            names = ", ".join(sorted(source.display_name for source in registrations))
            raise RoutineError(
                "routine_source_unknown",
                f"No single current source is named {requested_item!r}.",
                ToolRecovery(
                    RecoveryKind.CORRECT_ARGUMENTS,
                    (
                        "MCP servers are not data sources. Current data sources: "
                        + (names or "none")
                    )[:512],
                ),
            )
        resolved |= matches
    return tuple(sorted(resolved))


def _resolve_grants(
    requested: tuple[FrozenJsonObject, ...],
    source_ids: tuple[str, ...],
    registrations: tuple[SourceRegistration, ...],
    names: Mapping[str, str],
    scopes: Mapping[str, RelationalWriteScope],
    refs: ScopeRefs | None,
) -> tuple[TableWriteGrant, ...]:
    """Bind each requested write to a table a person already enabled for it."""

    if requested and not source_ids:
        raise RoutineError(
            "routine_grant_needs_sources",
            "A routine that writes without asking must name its sources.",
            ToolRecovery(
                RecoveryKind.CORRECT_ARGUMENTS,
                "List every source the routine reads or writes in sources.",
            ),
        )
    grants: dict[str, TableWriteGrant] = {}
    for item in requested:
        (source_id,) = _resolve_sources((str(item["source"]),), registrations, refs)
        source, table = names[source_id], str(item["table"])
        if source_id not in source_ids:
            raise RoutineError(
                "routine_grant_source_not_named",
                f"{source} is not one of the routine's sources.",
                ToolRecovery(
                    RecoveryKind.CORRECT_ARGUMENTS,
                    "Add it to sources or leave it out of allow_writes.",
                ),
            )
        operations = cast(tuple[str, ...], item["operations"])
        enabled = {
            scope.table: scope
            for scope in scopes.values()
            if scope.source_id == source_id
        }
        scope = enabled.get(table)
        if scope is None or not set(operations) <= set(scope.allowed_operations):
            allowed = "; ".join(
                f"{name}: {', '.join(enabled[name].allowed_operations)}"
                for name in sorted(enabled)
            )
            raise RoutineError(
                "routine_grant_not_permitted",
                f"{source} does not allow {', '.join(operations)} on {table}. "
                f"Enabled for writing: {allowed or 'no table'}."[:1_024],
                ToolRecovery(
                    RecoveryKind.REQUIRES_HUMAN_PERMISSION,
                    "A person enables writes for a table with /sources.",
                ),
            )
        if scope.resource_id in grants:
            raise RoutineError(
                "routine_grant_repeated",
                f"allow_writes lists {table} twice; give its operations once.",
            )
        grants[scope.resource_id] = TableWriteGrant(
            source_id=source_id,
            resource_id=scope.resource_id,
            table=table,
            operations=operations,
            permission_fingerprint=scope.authorization_fingerprint,
        )
    return tuple(grants[key] for key in sorted(grants))


async def _resolve_action_grants(
    requested: tuple[FrozenJsonObject, ...],
    actions: Mapping[str, tuple[MCPServerBinding, MCPToolBinding]],
    *,
    sources_named: bool,
) -> tuple[ActionGrant, ...]:
    """Bind each requested call to an MCP action a person already enabled."""

    if requested and not sources_named:
        raise RoutineError(
            "routine_grant_needs_sources",
            "A routine that takes actions without asking must name its sources.",
            ToolRecovery(
                RecoveryKind.CORRECT_ARGUMENTS,
                "List every source the routine reads or writes in sources.",
            ),
        )
    grants: list[ActionGrant] = []
    for item in requested:
        name = str(item["tool"])
        if name not in actions:
            enabled = ", ".join(sorted(actions))
            raise RoutineError(
                "routine_action_not_enabled",
                f"{name} is not an enabled MCP action. "
                f"Enabled: {enabled or 'none'}."[:1_024],
                ToolRecovery(
                    RecoveryKind.CORRECT_ARGUMENTS,
                    "Use an action's exact tool name; a person enables actions with "
                    "/mcp.",
                ),
            )
        binding, tool = actions[name]
        fixed = cast(FrozenJsonObject, item["fixed"])
        may_change = cast(tuple[str, ...], item["may_change"])
        schema = tool.raw_input_schema or tool.input_schema
        known = cast(Mapping[str, object], schema.get("properties", {}))
        required = set(cast(Iterable[str], schema.get("required", ())))
        given = {*fixed, *may_change}
        if given - set(known) or required - given:
            raise RoutineError(
                "routine_action_arguments",
                f"{name} takes {', '.join(sorted(known)) or 'no arguments'}; "
                f"required: {', '.join(sorted(required)) or 'none'}. List each one "
                "the routine sends in fixed or may_change."[:1_024],
                ToolRecovery(
                    RecoveryKind.CORRECT_ARGUMENTS,
                    "List the action's own arguments, each in one of the two.",
                ),
            )
        if looks_secret_shaped(canonical_json({**fixed, **dict.fromkeys(may_change)})):
            raise RoutineError(
                "routine_action_secret",
                f"{name} takes a password, key or token as an argument, so a person "
                "has to be asked each time.",
            )
        # Only the arguments given: the call supplies the rest when it is made.
        partial = {
            key: schema[key]
            for key in ("$schema", "$defs", "definitions", "type", "properties")
            if key in schema
        }
        try:
            await validate_mcp_schema_value(partial, fixed)
        except ValueError as error:
            raise RoutineError(
                "routine_action_arguments",
                f"A fixed value does not match what {name} accepts.",
                ToolRecovery(
                    RecoveryKind.CORRECT_ARGUMENTS,
                    "Give each fixed argument the type the action declares.",
                ),
            ) from error
        grant = ActionGrant(
            capability_id=tool.capability_id,
            tool_name=name,
            server=binding.local_label,
            tool=tool.remote_name,
            fixed=fixed,
            may_change=may_change,
            permission_fingerprint=mcp_action_fingerprint(binding, tool),
        )
        if any(
            (held.capability_id, held.fixed) == (grant.capability_id, grant.fixed)
            for held in grants
        ):
            raise RoutineError(
                "routine_grant_repeated",
                f"allow_actions lists {name} twice with the same fixed arguments.",
            )
        grants.append(grant)
    return tuple(grants)


def save_reason(card: Mapping[str, object], *, created: bool) -> str:
    """What the confirm card says above one routine save."""

    if not created:
        return "Save these changes to the routine?"
    asks = (
        "does what is listed below without asking"
        if "anything_else" in card
        else "asks before any write"
    )
    return f"Save this routine? Each run uses the agent's current model and {asks}."


def _local(value: datetime, zone: tzinfo) -> str:
    return value.astimezone(zone).strftime("%a %Y-%m-%d %H:%M %Z")


def _duration(seconds: int) -> str:
    for size, unit in ((86_400, "day"), (3_600, "hour"), (60, "minute")):
        if seconds % size == 0:
            count = seconds // size
            return f"{count} {unit}" + ("" if count == 1 else "s")
    return f"{seconds} seconds"


def _relative(
    values: Mapping[str, object], name: str, reference_at: datetime
) -> datetime:
    seconds = _integer(values, name)
    if not 1 <= seconds <= MAX_RELATIVE_SCHEDULE_SECONDS:
        # Name the field and bound: a bare refusal left the model blaming the interval.
        raise RoutineError(
            "routine_relative_time_invalid",
            f"{name} must be 1 to {MAX_RELATIVE_SCHEDULE_SECONDS} seconds from now; "
            "to start right away, use run_immediately.",
        )
    return reference_at.astimezone(UTC) + timedelta(seconds=seconds)


def _instant(values: Mapping[str, object], name: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(_string(values, name))
    except ValueError as error:
        raise RoutineError(
            "routine_datetime_invalid", f"{name} must be ISO 8601 text."
        ) from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise RoutineError(
            "routine_datetime_invalid", f"{name} must include a UTC offset."
        )
    return parsed.astimezone(UTC)


def _string(values: Mapping[str, object], name: str) -> str:
    value = values.get(name)
    if not isinstance(value, str) or not value:
        raise RoutineError("routine_schedule_invalid", f"{name} must be text.")
    return value


def _integer(values: Mapping[str, object], name: str) -> int:
    value = values.get(name)
    if not isinstance(value, int) or isinstance(value, bool):
        raise RoutineError("routine_schedule_invalid", f"{name} must be an integer.")
    return value


def _integers(values: Mapping[str, object], name: str) -> tuple[int, ...]:
    value = values.get(name, ())
    if not isinstance(value, (tuple, list)) or any(
        not isinstance(item, int) or isinstance(item, bool) for item in value
    ):
        raise RoutineError(
            "routine_schedule_invalid", f"{name} must be an integer array."
        )
    return tuple(value)


__all__ = [
    "PreparedRoutine",
    "RoutineError",
    "RoutineOwner",
    "RoutineStore",
    "RoutineSupervisorStore",
    "parse_schedule",
    "save_reason",
    "schedule_payload",
    "schedule_text",
]
