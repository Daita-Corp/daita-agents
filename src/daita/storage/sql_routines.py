"""Scheduled-routine persistence for the SQL state store.

Every public function runs inside a caller-owned transaction or read connection;
``SQLStateStore`` owns validation before admission and the transaction boundary.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from types import MappingProxyType

from .._json import FrozenJsonObject, canonical_json
from ..capabilities import RESERVED_TOOL_NAMES, ExecutionScope
from ..distribution.models import (
    Delivery,
    DeliverySubjectKind,
    DistributionPlan,
    OutcomeArtifactReference,
    OutcomeConclusionKind,
    OutcomeState,
    conclusion_preview_projection,
    outcome_artifact_reference,
    validate_outcome_artifact_references,
)
from ..distribution.owner import construct_logical_delivery, conversation_inbox_plan
from ..grants import allowing, without_table
from ..llm.errors import ProviderErrorCode
from ..llm.models import MessageRole, ModelSensitivity, ToolResultBlock
from ..llm.pricing import (
    STALL_USAGE_UNREPORTED,
    UNPRICED_COST_CODES,
    CostEstimateStatus,
)
from ..loop.models import LoopExitKind, RunOrigin, Transcript
from ..routines.models import (
    ACTIVE_OCCURRENCE_DISPOSITIONS,
    CHECK_FAILURE_LIMIT,
    MAX_ACTIVE_ROUTINES_PER_AGENT,
    MAX_CHECK_BACKOFF,
    MAX_ROUTINE_ATTEMPTS,
    MAX_ROUTINE_CONSECUTIVE_FAILURES,
    MAX_ROUTINE_RECENT_SKIPS,
    MAX_SCHEDULED_ROUTINES_PER_AGENT,
    ROUTINE_CLAIM_LEASE_SECONDS,
    ROUTINE_INBOX_SENSITIVITY,
    ROUTINE_OUTCOME,
    TOO_MANY_RUNS,
    CheckResult,
    EventSchedule,
    RoutineCheckState,
    RoutineOccurrence,
    RoutineOccurrenceDisposition,
    RoutineSkipKind,
    RoutineSkippedSlot,
    RoutineSlotKind,
    RoutineState,
    ScheduledRoutine,
    routine_subrun_conversation_range,
)
from ..routines.schedule import (
    event_slot_key,
    first_slot,
    manual_slot_key,
    next_slot,
    occurrence_id as routine_occurrence_id,
    passed_slots,
    scheduled_slot_key,
    select_due_slot,
)
from ..run_modes import ROUTINE_FAILURE_LIMIT
from . import sql_events as _events
from .sql_connection import SQLConnection
from .sql_deliveries import reserve_delivery_slot
from .sqlite_codecs import (
    decode_delivery,
    decode_loop_exit,
    decode_message,
    decode_receipt,
    decode_routine_occurrence,
    decode_run_input,
    decode_scheduled_routine,
    encode_delivery,
    encode_routine_occurrence,
    encode_scheduled_routine,
)
from .sqlite_records import (
    EffectOutcome,
    EffectUnresolvedError,
    effect_receipt_text as _effect_receipt_text,
)

_logger = logging.getLogger(__name__)

# The model provider was briefly unavailable; the same run may work later.
_TRANSIENT_RUN_REASONS = frozenset(
    {ProviderErrorCode.PROVIDER_UNAVAILABLE.value, ProviderErrorCode.TIMEOUT.value}
)
# Waited before the second and the third attempt of one occurrence.
_RETRY_DELAYS = (timedelta(minutes=1), timedelta(minutes=5))


def _insert_delivery(connection: SQLConnection, delivery: Delivery) -> None:
    if not reserve_delivery_slot(connection, delivery.agent_id):
        raise ValueError("delivery_retention_limit_exceeded")
    connection.execute(
        """INSERT INTO deliveries(
               agent_id, delivery_id, conversation_id, subject_kind, subject_id,
               logical_key, target_kind, target_fingerprint, state,
               created_at_us, data
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            delivery.agent_id,
            delivery.delivery_id,
            delivery.conversation_id,
            delivery.subject_kind.value,
            delivery.subject_id,
            delivery.logical_key,
            "conversation_inbox",
            delivery.target.target_fingerprint,
            delivery.visibility_state.value,
            _datetime_us(delivery.created_at),
            encode_delivery(delivery),
        ),
    )


def _datetime_us(value: datetime | None) -> int | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError("routine query instant must be timezone-aware UTC")
    delta = value - datetime(1970, 1, 1, tzinfo=UTC)
    return delta.days * 86_400_000_000 + delta.seconds * 1_000_000 + delta.microseconds


def _load_routine_row(
    connection: SQLConnection,
    agent_id: str,
    routine_id: str,
) -> tuple[ScheduledRoutine, str] | None:
    row = connection.execute(
        "SELECT data FROM scheduled_routines WHERE agent_id = ? AND routine_id = ?",
        (agent_id, routine_id),
    ).fetchone()
    if row is None:
        return None
    if not isinstance(row[0], str):
        raise RuntimeError("stored scheduled routine payload is invalid")
    return (
        decode_scheduled_routine(
            row[0],
            agent_id=agent_id,
            routine_id=routine_id,
        ),
        row[0],
    )


def _replace_routine_row(
    connection: SQLConnection,
    current_data: str,
    routine: ScheduledRoutine,
) -> None:
    result = connection.execute(
        """UPDATE scheduled_routines
           SET conversation_id = ?, state = ?, next_due_at_us = ?, data = ?
           WHERE agent_id = ? AND routine_id = ? AND data = ?""",
        (
            routine.conversation_id,
            routine.state.value,
            _datetime_us(routine.next_due_at),
            encode_scheduled_routine(routine),
            routine.agent_id,
            routine.routine_id,
            current_data,
        ),
    )
    if result.rowcount != 1:
        raise RuntimeError("scheduled routine changed during its transition")


def _load_routine_occurrence_row(
    connection: SQLConnection,
    agent_id: str,
    occurrence_id: str,
) -> tuple[RoutineOccurrence, str] | None:
    row = connection.execute(
        "SELECT data FROM routine_occurrences WHERE agent_id = ? AND occurrence_id = ?",
        (agent_id, occurrence_id),
    ).fetchone()
    if row is None:
        return None
    if not isinstance(row[0], str):
        raise RuntimeError("stored routine occurrence payload is invalid")
    return (
        decode_routine_occurrence(
            row[0],
            agent_id=agent_id,
            occurrence_id=occurrence_id,
        ),
        row[0],
    )


def _replace_routine_occurrence_row(
    connection: SQLConnection,
    current_data: str,
    occurrence: RoutineOccurrence,
) -> None:
    result = connection.execute(
        """UPDATE routine_occurrences
           SET state = ?, lease_expires_at_us = ?, reserved_run_id = ?, data = ?
           WHERE agent_id = ? AND occurrence_id = ? AND data = ?""",
        (
            occurrence.disposition.value,
            _datetime_us(occurrence.lease_expires_at),
            occurrence.reserved_run_id,
            encode_routine_occurrence(occurrence),
            occurrence.agent_id,
            occurrence.occurrence_id,
            current_data,
        ),
    )
    if result.rowcount != 1:
        raise RuntimeError("routine occurrence changed during its transition")


def _insert_routine_occurrence(
    connection: SQLConnection,
    occurrence: RoutineOccurrence,
) -> None:
    connection.execute(
        """INSERT INTO routine_occurrences(
               agent_id, occurrence_id, routine_id, routine_revision, slot_key,
               state, lease_expires_at_us, reserved_run_id, data
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            occurrence.agent_id,
            occurrence.occurrence_id,
            occurrence.routine_id,
            occurrence.routine_revision,
            occurrence.slot_key,
            occurrence.disposition.value,
            _datetime_us(occurrence.lease_expires_at),
            occurrence.reserved_run_id,
            encode_routine_occurrence(occurrence),
        ),
    )


# Cost-estimate codes that mean "no price", never "unknown token usage".
def _subrun_charges(
    connection: SQLConnection,
    agent_id: str,
    occurrence: RoutineOccurrence,
    scope: ExecutionScope,
) -> tuple[int, Decimal]:
    """What this attempt's sub-runs used; unknown usage is charged their limits.

    An earlier attempt's sub-runs started before this attempt's claim and were
    charged when its retry was scheduled.
    """

    rows = connection.execute(
        "SELECT input, result FROM runs WHERE agent_id = ? AND conversation_id >= ? "
        "AND conversation_id < ?",
        (agent_id, *routine_subrun_conversation_range(occurrence.occurrence_id)),
    ).fetchall()
    tokens, cost = 0, Decimal("0")
    cost_limit = scope.per_run_max_cost_usd or Decimal("0")
    for run_data, data in rows:
        if (
            occurrence.claimed_at is not None
            and decode_run_input(run_data).created_at < occurrence.claimed_at
        ):
            continue
        if data is None:
            tokens, cost = tokens + scope.per_run_max_tokens, cost + cost_limit
            continue
        usage = decode_loop_exit(data).usage
        estimate = usage.cost_estimate
        known = (
            estimate.status is CostEstimateStatus.COMPLETE
            or estimate.code == "no_model_attempts"
            or (estimate.code in UNPRICED_COST_CODES and usage.total_tokens > 0)
        )
        amount = estimate.amount_usd or Decimal("0")
        tokens += (
            usage.budget_tokens
            if known
            else max(usage.budget_tokens, scope.per_run_max_tokens)
        )
        cost += amount if known else max(amount, cost_limit)
    return tokens, cost


def _changed_nothing(
    connection: SQLConnection,
    occurrence: RoutineOccurrence,
    repeatable: Mapping[str, str],
) -> bool:
    """Whether the occurrence's run and all its sub-runs provably changed nothing.

    ``repeatable`` maps each capability that may run again to its contract
    digest. Anything missing, unknown or unreadable answers no.
    """

    agent_id, occurrence_id = occurrence.agent_id, occurrence.occurrence_id
    rows = connection.execute(
        "SELECT id, input, result FROM runs WHERE agent_id = ? "
        "AND (id = ? OR (conversation_id >= ? AND conversation_id < ?))",
        (
            agent_id,
            occurrence.reserved_run_id,
            *routine_subrun_conversation_range(occurrence_id),
        ),
    ).fetchall()
    for run_id, run_data, result_data in rows:
        if result_data is None:
            return False
        result = decode_loop_exit(result_data)
        if result.artifacts or result.artifact_deliveries:
            return False
        if (
            connection.execute(
                "SELECT 1 FROM artifacts WHERE agent_id = ? AND run_id = ? LIMIT 1",
                (agent_id, run_id),
            ).fetchone()
            is not None
            or connection.execute(
                "SELECT 1 FROM effect_receipts WHERE agent_id = ? "
                "AND (run_id = ? OR occurrence_id = ?) LIMIT 1",
                (agent_id, run_id, occurrence_id),
            ).fetchone()
            is not None
        ):
            return False
        run = decode_run_input(run_data)
        if run.execution_scope is None:
            return False
        contracts = run.execution_scope.contract_bindings.capability_contracts
        messages = connection.execute(
            "SELECT data FROM messages WHERE run_id = ? ORDER BY position", (run_id,)
        ).fetchall()
        try:
            transcript = Transcript(
                run=run, messages=tuple(decode_message(data) for (data,) in messages)
            )
            answers = [(call.name, answer) for call, answer in transcript.tool_pairs]
        except ValueError:
            return False
        if not all(
            answer is not None
            and (
                _reached_no_capability(name, answer)
                if answer.capability_id is None
                else answer.capability_id in repeatable
                and contracts.get(answer.capability_id)
                == repeatable[answer.capability_id]
            )
            for name, answer in answers
        ):
            return False
    return bool(rows)


def _reached_no_capability(name: str, answer: ToolResultBlock) -> bool:
    """A toolbox call, or a call refused before any capability was reached."""

    if name in RESERVED_TOOL_NAMES:
        return True
    error = answer.output.get("error")
    details = error.get("details") if isinstance(error, Mapping) else None
    return (
        answer.is_error
        and isinstance(details, Mapping)
        and details.get("execution_disposition") == "not_dispatched"
    )


def _require_effects_unblocked(
    connection: SQLConnection,
    agent_id: str,
    *,
    run_id: str | None = None,
    routine_id: str | None = None,
) -> None:
    _effect_receipt_text(agent_id, "effect agent")
    rows = connection.execute(
        "SELECT id, run_id, data, EXISTS (SELECT 1 FROM runs WHERE runs.agent_id = effect_receipts.agent_id AND runs.id = effect_receipts.run_id AND runs.result IS NULL) FROM effect_receipts WHERE agent_id = ? AND unresolved = 1 AND (CAST(? AS TEXT) IS NULL OR routine_id = ? OR run_id = ?) ORDER BY id",
        (agent_id, routine_id, routine_id, run_id),
    ).fetchall()
    # Another run's write still under way is not uncertain. A started receipt
    # whose run has ended is: nothing is left to record its outcome.
    blocking = tuple(
        str(receipt_id)
        for receipt_id, owner_run_id, data, run_open in rows
        if not run_open
        or owner_run_id == run_id
        or routine_id is not None
        or decode_receipt(data).outcome is not EffectOutcome.STARTED
    )
    if blocking:
        raise EffectUnresolvedError(blocking[:20], len(blocking[20:]))


def admit_routine(
    connection: SQLConnection,
    normalized: ScheduledRoutine,
    encoded: str,
    *,
    clock: Callable[[], datetime],
    run_immediately: bool,
    found: CheckResult | None,
) -> ScheduledRoutine:
    row = connection.execute(
        "SELECT 1 FROM scheduled_routines WHERE agent_id = ? AND routine_id = ?",
        (normalized.agent_id, normalized.routine_id),
    ).fetchone()
    if row is not None:
        raise ValueError("routine_identity_already_exists")
    count = connection.execute(
        "SELECT COUNT(*) FROM scheduled_routines WHERE agent_id = ?",
        (normalized.agent_id,),
    ).fetchone()
    assert count is not None
    if int(count[0]) >= MAX_SCHEDULED_ROUTINES_PER_AGENT:
        raise ValueError("routine_retention_limit_exceeded")
    active_count = connection.execute(
        "SELECT COUNT(*) FROM scheduled_routines WHERE agent_id = ? AND state = ?",
        (normalized.agent_id, RoutineState.ACTIVE.value),
    ).fetchone()
    assert active_count is not None
    if (
        normalized.state is RoutineState.ACTIVE
        and int(active_count[0]) >= MAX_ACTIVE_ROUTINES_PER_AGENT
    ):
        raise ValueError("routine_active_limit_exceeded")
    connection.execute(
        """INSERT INTO scheduled_routines(
               agent_id, routine_id, conversation_id, state,
               next_due_at_us, data
           ) VALUES (?, ?, ?, ?, ?, ?)""",
        (
            normalized.agent_id,
            normalized.routine_id,
            normalized.conversation_id,
            normalized.state.value,
            _datetime_us(normalized.next_due_at),
            encoded,
        ),
    )
    if isinstance(normalized.schedule, EventSchedule):
        _events.save_trigger(
            connection, normalized, found, saved_at=normalized.created_at
        )
        started = replace(
            normalized,
            check=RoutineCheckState(checked_at=normalized.created_at),
            next_due_at=(
                None
                if normalized.next_due_at is None
                else _first_due(connection, normalized, normalized.created_at)
            ),
        )
        _replace_routine_row(connection, encoded, started)
        return started
    if run_immediately:
        if normalized.state is not RoutineState.ACTIVE:
            raise ValueError("routine_immediate_requires_active_creation")
        claimed_at = clock()
        following = next_slot(normalized.schedule, after=claimed_at)
        immediate = replace(normalized, next_due_at=following)
        _replace_routine_row(connection, encoded, immediate)
        immediate_encoded = encode_scheduled_routine(immediate)
        creation_identity = f"create:{normalized.routine_id}"
        _claim_routine_slot(
            connection,
            immediate,
            immediate_encoded,
            slot_kind=RoutineSlotKind.MANUAL,
            slot_key=manual_slot_key(
                normalized.routine_id, normalized.revision, creation_identity
            ),
            scheduled_for=claimed_at,
            claimed_at=claimed_at,
            claim_token=creation_identity,
        )
        claimed = _load_routine_row(
            connection, normalized.agent_id, normalized.routine_id
        )
        assert claimed is not None
        return claimed[0]
    return normalized


def list_routines(
    connection: SQLConnection,
    agent_id: str,
    *,
    states: frozenset[RoutineState],
    limit: int,
) -> tuple[ScheduledRoutine, ...]:
    rows = tuple(
        connection.execute(
            "SELECT routine_id, data FROM scheduled_routines WHERE agent_id = ?",
            (agent_id,),
        )
    )
    if len(rows) > MAX_SCHEDULED_ROUTINES_PER_AGENT:
        raise RuntimeError("stored routine count exceeds its fixed bound")
    decoded = tuple(
        decode_scheduled_routine(data, agent_id=agent_id, routine_id=routine_id)
        for routine_id, data in rows
    )
    selected = tuple(item for item in decoded if not states or item.state in states)
    return tuple(
        sorted(
            selected,
            key=lambda item: (item.updated_at, item.routine_id),
            reverse=True,
        )[:limit]
    )


def list_occurrences(
    connection: SQLConnection,
    agent_id: str,
    routine_id: str,
    *,
    limit: int,
) -> tuple[RoutineOccurrence, ...]:
    rows = tuple(
        connection.execute(
            """SELECT occurrence_id, data FROM routine_occurrences
               WHERE agent_id = ? AND routine_id = ?
               ORDER BY occurrence_id DESC LIMIT ?""",
            (agent_id, routine_id, limit),
        )
    )
    return tuple(
        decode_routine_occurrence(data, agent_id=agent_id, occurrence_id=occurrence_id)
        for occurrence_id, data in rows
    )


def list_active_occurrences(
    connection: SQLConnection,
    agent_id: str,
    *,
    limit: int,
) -> tuple[RoutineOccurrence, ...]:
    states = sorted(item.value for item in ACTIVE_OCCURRENCE_DISPOSITIONS)
    rows = tuple(
        connection.execute(
            "SELECT occurrence_id, data FROM routine_occurrences "
            f"WHERE agent_id = ? AND state IN ({', '.join('?' for _ in states)}) "
            "ORDER BY occurrence_id DESC LIMIT ?",
            (agent_id, *states, limit),
        )
    )
    return tuple(
        decode_routine_occurrence(data, agent_id=agent_id, occurrence_id=occurrence_id)
        for occurrence_id, data in rows
    )


def load_occurrences(
    connection: SQLConnection,
    agent_id: str,
    occurrence_ids: tuple[str, ...],
) -> tuple[RoutineOccurrence, ...]:
    if not occurrence_ids:
        return ()
    rows = tuple(
        connection.execute(
            "SELECT occurrence_id, data FROM routine_occurrences "
            "WHERE agent_id = ? AND occurrence_id IN "
            f"({', '.join('?' for _ in occurrence_ids)}) ORDER BY occurrence_id",
            (agent_id, *occurrence_ids),
        )
    )
    return tuple(
        decode_routine_occurrence(data, agent_id=agent_id, occurrence_id=occurrence_id)
        for occurrence_id, data in rows
    )


def revise_routine(
    connection: SQLConnection,
    routine: ScheduledRoutine,
    *,
    expected_revision: int,
    found: CheckResult | None,
) -> ScheduledRoutine | None:
    loaded = _load_routine_row(connection, routine.agent_id, routine.routine_id)
    if loaded is None:
        return None
    current, encoded = loaded
    if current.revision != expected_revision:
        return None
    settled, encoded = _end_waiting_retry(
        connection, current, encoded, ended_at=routine.updated_at
    )
    if (
        routine.revision != current.revision + 1
        or routine.agent_id != current.agent_id
        or routine.routine_id != current.routine_id
        or routine.conversation_id != current.conversation_id
        or routine.owner_principal_id != current.owner_principal_id
        or routine.created_at != current.created_at
        or routine.charged_tokens != current.charged_tokens
        or routine.charged_cost_usd != current.charged_cost_usd
        or routine.attempt_count != current.attempt_count
        or routine.occurrence_count != current.occurrence_count
    ):
        raise ValueError("routine revision changed immutable lifecycle state")
    check = settled.check
    if routine.schedule != current.schedule:
        _events.save_trigger(connection, routine, found, saved_at=routine.updated_at)
        check = (
            RoutineCheckState(checked_at=routine.updated_at)
            if isinstance(routine.schedule, EventSchedule)
            else None
        )
    if routine.state is RoutineState.ACTIVE:
        due = _first_due(connection, routine, routine.updated_at)
        if due is None:
            raise ValueError("routine_schedule_passed")
    else:
        due = None
    normalized = replace(
        routine,
        charged_tokens=settled.charged_tokens,
        charged_cost_usd=settled.charged_cost_usd,
        consecutive_failures=settled.consecutive_failures,
        last_occurrence_id=settled.last_occurrence_id,
        last_delivery_ids=settled.last_delivery_ids,
        missed_slots=settled.missed_slots,
        overlapped_slots=settled.overlapped_slots,
        recent_skips=settled.recent_skips,
        check=check,
        next_due_at=due,
        active_occurrence_id=None,
    )
    _replace_routine_row(connection, encoded, normalized)
    return normalized


def _first_due(
    connection: SQLConnection, routine: ScheduledRoutine, saved_at: datetime
) -> datetime | None:
    """The first time after a save; an event already waiting starts at once."""

    if _events.any_waiting(connection, routine.agent_id, routine.routine_id):
        return saved_at
    return first_slot(routine.schedule, not_before=saved_at)


def record_check(
    connection: SQLConnection,
    agent_id: str,
    routine_id: str,
    *,
    expected_revision: int,
    expected_due_at: datetime,
    checked_at: datetime,
    found: CheckResult,
    claim_token: str | None,
) -> RoutineOccurrence | None:
    """Save one check's events and claim the run that takes the waiting ones.

    Without a ``claim_token`` no run can start now: waiting events stay, and the
    routine stays due.
    """

    loaded = _checked_routine(
        connection, agent_id, routine_id, expected_revision, expected_due_at
    )
    if loaded is None:
        return None
    current, encoded = loaded
    assert current.check is not None
    _events.save_found(connection, current, found, noticed_at=checked_at)
    checked = replace(
        current,
        check=replace(
            current.check, checked_at=checked_at, failures=0, failure_code=None
        ),
        next_due_at=next_slot(current.schedule, after=checked_at),
        updated_at=max(checked_at, current.updated_at),
    )
    if not _events.any_waiting(connection, agent_id, routine_id):
        _replace_routine_row(connection, encoded, checked)
        return None
    if _events.too_many_runs(connection, current, checked_at):
        assert checked.check is not None
        _logger.warning("routine %s stopped: events start it too often", routine_id)
        _replace_routine_row(
            connection,
            encoded,
            replace(
                checked,
                check=replace(checked.check, failure_code=TOO_MANY_RUNS),
                next_due_at=None,
                state=RoutineState.NEEDS_ATTENTION,
            ),
        )
        return None
    if claim_token is None:
        _replace_routine_row(
            connection, encoded, replace(checked, next_due_at=expected_due_at)
        )
        return None
    occurrence = _claim_routine_slot(
        connection,
        checked,
        encoded,
        slot_kind=RoutineSlotKind.EVENT,
        slot_key=event_slot_key(routine_id, current.revision, checked_at),
        scheduled_for=checked_at,
        claimed_at=checked_at,
        claim_token=claim_token,
    )
    _events.take_waiting(
        connection,
        agent_id,
        routine_id,
        occurrence_id=occurrence.occurrence_id,
        taken_at=checked_at,
    )
    return occurrence


def record_check_failure(
    connection: SQLConnection,
    agent_id: str,
    routine_id: str,
    *,
    expected_revision: int,
    expected_due_at: datetime,
    failed_at: datetime,
    failure_code: str,
) -> None:
    """Wait longer after each failed check; ask the person after too many."""

    loaded = _checked_routine(
        connection, agent_id, routine_id, expected_revision, expected_due_at
    )
    if loaded is None:
        return
    current, encoded = loaded
    assert current.check is not None and isinstance(current.schedule, EventSchedule)
    failures = current.check.failures + 1
    interval = timedelta(seconds=current.schedule.interval_seconds)
    stopped = failures >= CHECK_FAILURE_LIMIT
    _replace_routine_row(
        connection,
        encoded,
        replace(
            current,
            check=replace(
                current.check,
                checked_at=failed_at,
                failures=failures,
                failure_code=failure_code,
            ),
            next_due_at=(
                None
                if stopped
                else failed_at
                + max(interval, min(interval * 2**failures, MAX_CHECK_BACKOFF))
            ),
            state=(RoutineState.NEEDS_ATTENTION if stopped else RoutineState.ACTIVE),
            updated_at=max(failed_at, current.updated_at),
        ),
    )


def _checked_routine(
    connection: SQLConnection,
    agent_id: str,
    routine_id: str,
    expected_revision: int,
    expected_due_at: datetime,
) -> tuple[ScheduledRoutine, str] | None:
    """The routine a check was for, unless it changed or started meanwhile."""

    loaded = _load_routine_row(connection, agent_id, routine_id)
    if (
        loaded is None
        or not isinstance(loaded[0].schedule, EventSchedule)
        or loaded[0].revision != expected_revision
        or loaded[0].state is not RoutineState.ACTIVE
        or loaded[0].next_due_at != expected_due_at
        or loaded[0].active_occurrence_id is not None
    ):
        return None
    return loaded


def allow_routine_write(
    connection: SQLConnection,
    agent_id: str,
    routine_id: str,
    *,
    expected_revision: int,
    grant_facts: Mapping[str, object],
) -> bool:
    """Add one grant a person gave on a run's card; False if the routine changed.

    The revision stays: it fences the run that asked, which has yet to write.
    """

    loaded = _load_routine_row(connection, agent_id, routine_id)
    if (
        loaded is None
        or loaded[0].revision != expected_revision
        or loaded[0].state is not RoutineState.ACTIVE
    ):
        return False
    routine = replace(loaded[0], grants=allowing(loaded[0].grants, grant_facts))
    _replace_routine_row(connection, loaded[1], routine)
    return True


def end_table_grants(
    connection: SQLConnection, agent_id: str, source_id: str, resource_id: str
) -> None:
    """Drop every routine's grant for one table; revisions stay, as when adding."""

    for (routine_id,) in connection.execute(
        "SELECT routine_id FROM scheduled_routines WHERE agent_id = ?", (agent_id,)
    ).fetchall():
        loaded = _load_routine_row(connection, agent_id, routine_id)
        assert loaded is not None
        left = without_table(loaded[0].grants, source_id, resource_id)
        if left != loaded[0].grants:
            _replace_routine_row(connection, loaded[1], replace(loaded[0], grants=left))


def transition_routine(
    connection: SQLConnection,
    agent_id: str,
    routine_id: str,
    *,
    expected_revision: int,
    state: RoutineState,
    transitioned_at: datetime,
) -> ScheduledRoutine | None:
    loaded = _load_routine_row(connection, agent_id, routine_id)
    if loaded is None:
        return None
    current, encoded = loaded
    if current.revision != expected_revision:
        return None
    current, encoded = _end_waiting_retry(
        connection, current, encoded, ended_at=transitioned_at
    )
    failures = current.consecutive_failures
    check = current.check
    if state is RoutineState.ACTIVE:
        _require_effects_unblocked(connection, agent_id, routine_id=routine_id)
        due = next_slot(current.schedule, after=transitioned_at)
        # A person resumed it: the failure count starts again.
        failures = 0
        if check is not None:
            # They may have fixed what stopped its checks, so look now.
            due = transitioned_at
            check = replace(
                check, failures=0, failure_code=None, resumed_at=transitioned_at
            )
        state_value = RoutineState.ACTIVE if due is not None else RoutineState.COMPLETED
    else:
        state_value = state
        due = None
    updated = replace(
        current,
        consecutive_failures=failures,
        state=state_value,
        next_due_at=due,
        revision=current.revision + 1,
        updated_at=transitioned_at,
        check=check,
    )
    _replace_routine_row(connection, encoded, updated)
    return updated


def _end_waiting_retry(
    connection: SQLConnection,
    routine: ScheduledRoutine,
    encoded: str,
    *,
    ended_at: datetime,
) -> tuple[ScheduledRoutine, str]:
    """Free the routine for a person's change, failing a retry that only waits.

    Work that is claimed, running or not yet settled still refuses the change.
    """

    if routine.active_occurrence_id is None:
        return routine, encoded
    loaded = _load_routine_occurrence_row(
        connection, routine.agent_id, routine.active_occurrence_id
    )
    if (
        loaded is None
        or loaded[0].disposition is not RoutineOccurrenceDisposition.RETRYABLE
        or _conclude_waiting_retry(connection, loaded[0], ended_at=ended_at) is None
    ):
        raise ValueError("routine_has_active_occurrence")
    freed = _load_routine_row(connection, routine.agent_id, routine.routine_id)
    assert freed is not None
    return freed


def _conclude_waiting_retry(
    connection: SQLConnection,
    occurrence: RoutineOccurrence,
    *,
    ended_at: datetime,
) -> tuple[RoutineOccurrence, Delivery | None] | None:
    """Finalize the failed run a waiting retry would have repeated."""

    identity = sha256(occurrence.occurrence_id.encode("utf-8")).hexdigest()[:32]
    return finalize_occurrence(
        connection,
        occurrence.agent_id,
        occurrence.occurrence_id,
        delivery_id=f"delivery-{identity}",
        finalized_at=max(ended_at, occurrence.updated_at),
        failure_code=None,
        artifact_references=(),
        outcome_contract_failure_code=None,
        end_waiting=True,
    )


def next_deadline(connection: SQLConnection, agent_id: str) -> datetime | None:
    """Earliest scheduled time that can be claimed, or waiting retry."""

    times = [
        retry_at
        for occurrence_id, data in connection.execute(
            """SELECT occurrence_id, data FROM routine_occurrences
               WHERE agent_id = ? AND state = ? AND routine_id IN (
                   SELECT routine_id FROM scheduled_routines
                   WHERE agent_id = ? AND state = ?)""",
            (
                agent_id,
                RoutineOccurrenceDisposition.RETRYABLE.value,
                agent_id,
                RoutineState.ACTIVE.value,
            ),
        ).fetchall()
        if (
            retry_at := decode_routine_occurrence(
                data, agent_id=agent_id, occurrence_id=occurrence_id
            ).retry_at
        )
        is not None
    ]
    rows = tuple(
        connection.execute(
            """SELECT routine_id, data FROM scheduled_routines
               WHERE agent_id = ? AND state = ?
                 AND next_due_at_us IS NOT NULL
               ORDER BY next_due_at_us, routine_id""",
            (agent_id, RoutineState.ACTIVE.value),
        )
    )
    for routine_id, data in rows:
        routine = decode_scheduled_routine(
            data, agent_id=agent_id, routine_id=routine_id
        )
        if routine.active_occurrence_id is None and routine.next_due_at is not None:
            times.append(routine.next_due_at)
            break
    return min(times, default=None)


def next_claim_expiry(connection: SQLConnection, agent_id: str) -> datetime | None:
    """Earliest lease end among live claims; recovery fences a claim only then."""
    row = connection.execute(
        """SELECT MIN(lease_expires_at_us) FROM routine_occurrences
           WHERE agent_id = ? AND state IN (?, ?)
             AND lease_expires_at_us IS NOT NULL""",
        (
            agent_id,
            RoutineOccurrenceDisposition.CLAIMED.value,
            RoutineOccurrenceDisposition.RUNNING.value,
        ),
    ).fetchone()
    if row is None or row[0] is None:
        return None
    return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(microseconds=row[0])


def claim_due_occurrence(
    connection: SQLConnection,
    agent_id: str,
    routine_id: str,
    *,
    expected_revision: int,
    expected_due_at: datetime,
    claimed_at: datetime,
    claim_token: str,
) -> RoutineOccurrence | None:
    loaded = _load_routine_row(connection, agent_id, routine_id)
    if loaded is None:
        return None
    current, encoded = loaded
    if (
        current.revision != expected_revision
        or current.state is not RoutineState.ACTIVE
        or current.next_due_at != expected_due_at
    ):
        return None
    if current.active_occurrence_id is not None:
        active = _load_routine_occurrence_row(
            connection,
            agent_id,
            current.active_occurrence_id,
        )
        if active is not None and active[0].slot_kind is RoutineSlotKind.SCHEDULED:
            return active[0]
        return None
    selection = select_due_slot(
        current.schedule,
        materialized_due_at=expected_due_at,
        now=claimed_at,
    )
    if selection.selected_at is None:
        skipped = replace(
            current,
            next_due_at=selection.next_due_at,
            updated_at=claimed_at,
            state=(
                RoutineState.ACTIVE
                if selection.next_due_at is not None
                else RoutineState.COMPLETED
            ),
        )
        _replace_routine_row(connection, encoded, skipped)
        return None
    if selection.skipped_slots:
        current = _with_skipped_slots(
            current,
            RoutineSkipKind.MISSED,
            selection.skipped_slots,
            selection.recent_skipped,
            recorded_at=claimed_at,
        )
        _logger.warning(
            "routine %s ran its latest missed slot; skipped %d older slots",
            routine_id,
            selection.skipped_slots,
        )
    return _claim_routine_slot(
        connection,
        current,
        encoded,
        slot_kind=RoutineSlotKind.SCHEDULED,
        slot_key=scheduled_slot_key(
            current.routine_id,
            current.revision,
            selection.selected_at,
        ),
        scheduled_for=selection.selected_at,
        claimed_at=claimed_at,
        claim_token=claim_token,
    )


def _with_skipped_slots(
    routine: ScheduledRoutine,
    kind: RoutineSkipKind,
    count: int,
    latest: tuple[datetime, ...],
    *,
    recorded_at: datetime,
) -> ScheduledRoutine:
    """Count skipped slots on the routine and keep the times of the latest.

    The caller writes them with the row that moves the routine past the slots,
    so none is lost or counted twice.
    """

    newest = tuple(
        RoutineSkippedSlot(slot, kind, recorded_at) for slot in reversed(latest)
    )
    missed = count if kind is RoutineSkipKind.MISSED else 0
    return replace(
        routine,
        missed_slots=routine.missed_slots + missed,
        overlapped_slots=routine.overlapped_slots + count - missed,
        recent_skips=(*newest, *routine.recent_skips)[:MAX_ROUTINE_RECENT_SKIPS],
    )


def claim_retry(
    connection: SQLConnection,
    agent_id: str,
    occurrence_id: str,
    *,
    claimed_at: datetime,
    claim_token: str,
) -> RoutineOccurrence | None:
    """Claim a waiting retry that is due, for a run of its own.

    When the routine's next scheduled time has already come, the retry ends as
    failed instead, so it never costs that slot.
    """

    loaded = _load_routine_occurrence_row(connection, agent_id, occurrence_id)
    if loaded is None:
        return None
    current, occurrence_data = loaded
    routine_loaded = _load_routine_row(connection, agent_id, current.routine_id)
    if routine_loaded is None:
        return None
    routine, routine_data = routine_loaded
    if (
        current.disposition is not RoutineOccurrenceDisposition.RETRYABLE
        or current.retry_at is None
        or current.retry_at > claimed_at
        or routine.active_occurrence_id != occurrence_id
        or routine.state is not RoutineState.ACTIVE
    ):
        return None
    following, _, _ = _following_slot(routine, current, through=current.retry_at)
    if following is not None and following <= claimed_at:
        _conclude_waiting_retry(connection, current, ended_at=claimed_at)
        return None
    claimed = replace(
        current,
        claimed_at=claimed_at,
        claim_token=claim_token,
        lease_expires_at=claimed_at + timedelta(seconds=ROUTINE_CLAIM_LEASE_SECONDS),
        reserved_run_id=None,
        run_bound_at=None,
        run_terminal_at=None,
        terminal_run_id=None,
        attempt_count=current.attempt_count + 1,
        failure_code=None,
        retry_at=None,
        disposition=RoutineOccurrenceDisposition.CLAIMED,
        updated_at=claimed_at,
    )
    _replace_routine_occurrence_row(connection, occurrence_data, claimed)
    _replace_routine_row(
        connection,
        routine_data,
        replace(
            routine, attempt_count=routine.attempt_count + 1, updated_at=claimed_at
        ),
    )
    return claimed


def _following_slot(
    routine: ScheduledRoutine,
    occurrence: RoutineOccurrence,
    *,
    through: datetime,
) -> tuple[datetime | None, int, tuple[datetime, ...]]:
    """The routine's next time after this occurrence, and the ones it ran over.

    Scheduled times up to ``through`` passed while the occurrence was running:
    their count and the latest of them, oldest first.
    """

    if occurrence.slot_kind is RoutineSlotKind.MANUAL:
        return routine.next_due_at, 0, ()
    if isinstance(routine.schedule, EventSchedule):
        # Its next check; one that passed during the run skipped nothing.
        return (
            (
                None
                if routine.schedule.once
                else next_slot(routine.schedule, after=through)
            ),
            0,
            (),
        )
    following = next_slot(routine.schedule, after=occurrence.scheduled_for)
    if following is None or following > through:
        return following, 0, ()
    passed = passed_slots(routine.schedule, first=following, through=through)
    return passed.following, passed.count, passed.latest


def claim_manual_occurrence(
    connection: SQLConnection,
    agent_id: str,
    routine_id: str,
    *,
    expected_revision: int,
    slot: str,
    claimed_at: datetime,
    claim_token: str,
) -> RoutineOccurrence | None:
    existing = connection.execute(
        """SELECT occurrence_id, data FROM routine_occurrences
           WHERE agent_id = ? AND routine_id = ?
             AND routine_revision = ? AND slot_key = ?""",
        (agent_id, routine_id, expected_revision, slot),
    ).fetchone()
    if existing is not None:
        return decode_routine_occurrence(
            existing[1],
            agent_id=agent_id,
            occurrence_id=existing[0],
        )
    loaded = _load_routine_row(connection, agent_id, routine_id)
    if loaded is None:
        return None
    current, encoded = loaded
    _require_effects_unblocked(connection, agent_id, routine_id=routine_id)
    if (
        current.revision != expected_revision
        or current.state is not RoutineState.ACTIVE
    ):
        return None
    if current.active_occurrence_id is not None:
        active = _load_routine_occurrence_row(
            connection, agent_id, current.active_occurrence_id
        )
        if (
            active is None
            or active[0].disposition is not RoutineOccurrenceDisposition.RETRYABLE
            or active[0].retry_at is None
        ):
            return None
        # The waiting retry is the run asked for: start it without its delay.
        hastened = replace(active[0], retry_at=min(active[0].retry_at, claimed_at))
        _replace_routine_occurrence_row(connection, active[1], hastened)
        return hastened
    return _claim_routine_slot(
        connection,
        current,
        encoded,
        slot_kind=RoutineSlotKind.MANUAL,
        slot_key=slot,
        scheduled_for=claimed_at,
        claimed_at=claimed_at,
        claim_token=claim_token,
    )


def _claim_routine_slot(
    connection: SQLConnection,
    current: ScheduledRoutine,
    encoded: str,
    *,
    slot_kind: RoutineSlotKind,
    slot_key: str,
    scheduled_for: datetime,
    claimed_at: datetime,
    claim_token: str,
) -> RoutineOccurrence:
    identity = routine_occurrence_id(current.routine_id, slot_key)
    occurrence = RoutineOccurrence(
        occurrence_id=identity,
        agent_id=current.agent_id,
        routine_id=current.routine_id,
        routine_revision=current.revision,
        slot_kind=slot_kind,
        slot_key=slot_key,
        scheduled_for=scheduled_for,
        claimed_at=claimed_at,
        claim_token=claim_token,
        lease_expires_at=claimed_at + timedelta(seconds=ROUTINE_CLAIM_LEASE_SECONDS),
        reserved_run_id=None,
        charged_tokens=0,
        charged_cost_usd=Decimal("0"),
        run_bound_at=None,
        run_terminal_at=None,
        conclusion_digest=None,
        terminal_run_id=None,
        delivery_ids=(),
        attempt_count=1,
        failure_code=None,
        retry_at=None,
        disposition=RoutineOccurrenceDisposition.CLAIMED,
        created_at=claimed_at,
        updated_at=claimed_at,
    )
    _insert_routine_occurrence(connection, occurrence)
    updated = replace(
        current,
        active_occurrence_id=identity,
        attempt_count=current.attempt_count + 1,
        occurrence_count=current.occurrence_count + 1,
        updated_at=claimed_at,
    )
    _replace_routine_row(connection, encoded, updated)
    return occurrence


def bind_occurrence_run(
    connection: SQLConnection,
    agent_id: str,
    occurrence_id: str,
    *,
    claim_token: str,
    run_id: str,
    execution_scope: ExecutionScope,
    bound_at: datetime,
) -> RoutineOccurrence | None:
    loaded = _load_routine_occurrence_row(connection, agent_id, occurrence_id)
    if loaded is None:
        return None
    current, encoded = loaded
    if current.reserved_run_id is not None:
        return (
            current
            if (
                current.reserved_run_id == run_id and current.claim_token == claim_token
            )
            else None
        )
    # The claim token fences the bind, not the lease: recovery rotates the
    # token before anyone else may run this occurrence, and never while the
    # process holding it still runs it, however long it waited for a slot.
    if (
        current.disposition is not RoutineOccurrenceDisposition.CLAIMED
        or current.claim_token != claim_token
        or execution_scope.agent_id != current.agent_id
        or execution_scope.routine_id != current.routine_id
        or execution_scope.routine_revision != current.routine_revision
        or execution_scope.occurrence_id != current.occurrence_id
    ):
        return None
    routine = _load_routine_row(connection, agent_id, current.routine_id)
    if routine is None or routine[0].active_occurrence_id != occurrence_id:
        return None
    if (
        routine[0].revision != execution_scope.routine_revision
        or routine[0].state is not RoutineState.ACTIVE
        or execution_scope.scope_id != f"scope:{occurrence_id}"
        or execution_scope.revision != 1
        or execution_scope.principal_id != routine[0].owner_principal_id
        or execution_scope.grant_id
        != f"routine:{current.routine_id}:revision:{current.routine_revision}"
        or execution_scope.distribution_plan_digest
        != _inbox_plan(routine[0].conversation_id).plan_digest
    ):
        return None
    updated = replace(
        current,
        reserved_run_id=run_id,
        run_bound_at=bound_at,
        disposition=RoutineOccurrenceDisposition.RUNNING,
        updated_at=bound_at,
    )
    _replace_routine_occurrence_row(connection, encoded, updated)
    return updated


def mark_occurrence_run_terminal(
    connection: SQLConnection,
    agent_id: str,
    occurrence_id: str,
    *,
    run_id: str,
    terminal_at: datetime,
) -> RoutineOccurrence | None:
    loaded = _load_routine_occurrence_row(connection, agent_id, occurrence_id)
    if loaded is None:
        return None
    current, encoded = loaded
    if (
        current.disposition
        is RoutineOccurrenceDisposition.RUN_TERMINAL_PENDING_FINALIZATION
    ):
        return current
    if (
        current.disposition is not RoutineOccurrenceDisposition.RUNNING
        or current.reserved_run_id != run_id
    ):
        return None
    row = connection.execute(
        "SELECT result FROM runs WHERE id = ? AND agent_id = ?",
        (run_id, agent_id),
    ).fetchone()
    if row is None or row[0] is None:
        return None
    result = decode_loop_exit(row[0])
    if result.run_id != run_id:
        raise ValueError("routine terminal run identity is invalid")
    updated = replace(
        current,
        run_terminal_at=terminal_at,
        terminal_run_id=run_id,
        lease_expires_at=None,
        disposition=(RoutineOccurrenceDisposition.RUN_TERMINAL_PENDING_FINALIZATION),
        updated_at=terminal_at,
    )
    _replace_routine_occurrence_row(connection, encoded, updated)
    return updated


def finalize_occurrence(
    connection: SQLConnection,
    agent_id: str,
    occurrence_id: str,
    *,
    delivery_id: str,
    finalized_at: datetime,
    failure_code: str | None,
    artifact_references: tuple[OutcomeArtifactReference, ...],
    outcome_contract_failure_code: str | None,
    repeatable: Mapping[str, str] = MappingProxyType({}),
    end_waiting: bool = False,
) -> tuple[RoutineOccurrence, Delivery | None] | None:
    """Settle one finished occurrence, or schedule its retry without a delivery.

    ``repeatable`` maps each capability that may run again to its contract
    digest; without it no run is retried. ``end_waiting`` settles an occurrence
    whose retry is waiting, as if that retry had not been scheduled.
    """

    loaded = _load_routine_occurrence_row(connection, agent_id, occurrence_id)
    if loaded is None:
        return None
    current, occurrence_data = loaded
    if outcome_contract_failure_code is not None and not re.fullmatch(
        r"[a-z][a-z0-9_]{0,127}", outcome_contract_failure_code
    ):
        raise ValueError("routine outcome contract failure code is invalid")
    contract_failure_code = outcome_contract_failure_code
    routine_loaded = _load_routine_row(
        connection,
        agent_id,
        current.routine_id,
    )
    if routine_loaded is None:
        return None
    routine, routine_data = routine_loaded
    target = _inbox_plan(routine.conversation_id).targets[0]
    existing_row = connection.execute(
        "SELECT delivery_id, data FROM deliveries "
        "WHERE agent_id = ? AND subject_kind = ? AND subject_id = ? "
        "AND target_fingerprint = ?",
        (
            agent_id,
            DeliverySubjectKind.ROUTINE_OCCURRENCE.value,
            occurrence_id,
            target.target_fingerprint,
        ),
    ).fetchone()
    if existing_row is not None:
        existing_delivery = decode_delivery(
            existing_row[1],
            agent_id=agent_id,
            delivery_id=existing_row[0],
        )
        return current, existing_delivery
    if routine.active_occurrence_id != occurrence_id:
        return None
    waiting = end_waiting and (
        current.disposition is RoutineOccurrenceDisposition.RETRYABLE
    )
    pre_run_outcome = failure_code is not None
    if pre_run_outcome:
        bound_without_transcript = (
            failure_code == "routine_run_not_started"
            and current.disposition is RoutineOccurrenceDisposition.RUNNING
            and current.reserved_run_id is not None
            and connection.execute(
                "SELECT 1 FROM runs WHERE id = ? AND agent_id = ?",
                (current.reserved_run_id, agent_id),
            ).fetchone()
            is None
        )
        if current.disposition is RoutineOccurrenceDisposition.TERMINAL_FAILED:
            return current, None
        if not bound_without_transcript and (
            current.disposition is not RoutineOccurrenceDisposition.CLAIMED
            or current.reserved_run_id is not None
        ):
            return None
    elif (
        not waiting
        and current.disposition
        is not RoutineOccurrenceDisposition.RUN_TERMINAL_PENDING_FINALIZATION
    ) or current.reserved_run_id is None:
        return None

    resulting_run_id: str | None = None
    # Earlier attempts' usage, saved when each retry was scheduled.
    charged_tokens = current.charged_tokens
    charged_cost = current.charged_cost_usd
    sensitivity = ModelSensitivity.PUBLIC
    report_digest: str | None = None
    report_preview: str | None = None
    report_truncated = False
    validated_artifact_references: tuple[OutcomeArtifactReference, ...] = ()
    effect_receipt_ids: tuple[str, ...] = ()
    uncertain_effect = False
    rate_limited = False
    transient = False
    scope_digest: str | None = None
    if pre_run_outcome:
        successful = False
        terminal_failure_code = failure_code
        disposition = RoutineOccurrenceDisposition.TERMINAL_FAILED
        outcome = "failed"
        reason = terminal_failure_code
    else:
        assert current.reserved_run_id is not None
        run_row = connection.execute(
            "SELECT input, result FROM runs WHERE id = ? AND agent_id = ?",
            (current.reserved_run_id, agent_id),
        ).fetchone()
        if run_row is None or run_row[1] is None:
            return None
        run_input = decode_run_input(run_row[0])
        # What the events that started it hold counts as read by the run.
        sensitivity = run_input.history_sensitivity
        result = decode_loop_exit(run_row[1])
        if (
            run_input.origin is not RunOrigin.SCHEDULED_ROUTINE
            or run_input.execution_scope is None
            or run_input.execution_scope.routine_id != current.routine_id
            or run_input.execution_scope.routine_revision != current.routine_revision
            or run_input.execution_scope.occurrence_id != current.occurrence_id
            or run_input.execution_scope.distribution_plan_digest
            != _inbox_plan(routine.conversation_id).plan_digest
            or result.run_id != current.reserved_run_id
        ):
            raise ValueError("routine terminal run scope is invalid")
        message_rows = connection.execute(
            "SELECT data FROM messages WHERE run_id = ? ORDER BY position",
            (current.reserved_run_id,),
        ).fetchall()
        transcript = Transcript(
            run=run_input,
            messages=tuple(
                decode_message(message_data) for (message_data,) in message_rows
            ),
        )
        successful = (
            result.kind is LoopExitKind.COMPLETED
            and isinstance(result.final_text, str)
            and bool(result.final_text.strip())
        )
        receipt_rows = connection.execute(
            "SELECT data FROM effect_receipts WHERE agent_id = ? AND run_id = ? ORDER BY id LIMIT 257",
            (agent_id, current.reserved_run_id),
        ).fetchall()
        if len(receipt_rows) > 256:
            raise ValueError("routine effect receipt references exceed their bound")
        receipts = tuple(decode_receipt(row[0]) for row in receipt_rows)
        effect_receipt_ids = tuple(receipt.receipt_id for receipt in receipts)
        scope = run_input.execution_scope
        assert scope is not None
        scope_digest = scope.digest
        scope_contracts = scope.contract_bindings.capability_contracts
        result_blocks: dict[str, list[ToolResultBlock]] = {}
        for exchange in transcript.messages:
            if exchange.role is MessageRole.TOOL:
                for tool_result in exchange.content:
                    if isinstance(tool_result, ToolResultBlock):
                        result_blocks.setdefault(tool_result.call_id, []).append(
                            tool_result
                        )
        for receipt in receipts:
            if receipt.sensitivity.routing_rank > sensitivity.routing_rank:
                sensitivity = receipt.sensitivity
            if receipt.outcome in {
                EffectOutcome.STARTED,
                EffectOutcome.UNCERTAIN,
            }:
                uncertain_effect = True
            if (
                receipt.routine_id != current.routine_id
                or receipt.routine_revision != current.routine_revision
                or receipt.occurrence_id != current.occurrence_id
                or receipt.capability_contract_digest
                != scope_contracts.get(receipt.capability_id)
            ):
                contract_failure_code = "outcome_effect_binding_invalid"
                continue
            if receipt.outcome in {
                EffectOutcome.STARTED,
                EffectOutcome.UNCERTAIN,
            }:
                uncertain_effect = True
                contract_failure_code = "outcome_effect_uncertain"
                continue
            if receipt.outcome is not EffectOutcome.SUCCEEDED:
                continue
            results = result_blocks.get(receipt.call_id, [])
            reference = results[0].output.get("effect_receipt") if results else None
            expected_reference = {
                "receipt_id": receipt.receipt_id,
                "receipt_digest": receipt.receipt_digest,
                "outcome": receipt.outcome.value,
                "evidence_basis": receipt.evidence_basis.value,
            }
            if (
                len(results) != 1
                or results[0].is_error
                or results[0].capability_id != receipt.capability_id
                or not isinstance(reference, Mapping)
                # Results saved by an older version have only these fields.
                or any(
                    reference.get(name) != value
                    for name, value in expected_reference.items()
                )
                or results[0].output_sha256
                != "sha256:"
                + sha256(canonical_json(results[0].output).encode("utf-8")).hexdigest()
            ):
                contract_failure_code = "outcome_effect_result_invalid"
                continue
        if uncertain_effect:
            contract_failure_code = "outcome_effect_uncertain"
        if contract_failure_code is not None:
            successful = False
        for message in transcript.messages:
            for block in message.content:
                if (
                    isinstance(block, ToolResultBlock)
                    and block.sensitivity is not None
                    and block.sensitivity.routing_rank > sensitivity.routing_rank
                ):
                    sensitivity = block.sensitivity
        estimate = result.usage.cost_estimate
        charged_tokens = result.usage.budget_tokens
        charged_cost = estimate.amount_usd or Decimal("0")
        dollar_capped = scope.per_run_max_cost_usd is not None
        # A rate-limit or out-of-credits rejection bills nothing for the request.
        rate_limited = result.kind is LoopExitKind.FAILED and result.reason in {
            ProviderErrorCode.RATE_LIMIT_ERROR.value,
            ProviderErrorCode.BILLING_ERROR.value,
        }
        # An unpriced route (a subscription or a model with no price schedule)
        # is complete when it reported tokens; a dollar ceiling does not apply
        # to it, and its token ceiling bounded the run.
        unpriced_with_known_tokens = estimate.code in UNPRICED_COST_CODES and (
            result.usage.total_tokens > 0 or rate_limited
        )
        if (
            estimate.status is not CostEstimateStatus.COMPLETE
            and estimate.code != "no_model_attempts"
            and not unpriced_with_known_tokens
        ):
            # Unknown consumption is charged the run's own limits, without
            # discarding a larger known partial amount.
            charged_cost = max(charged_cost, scope.per_run_max_cost_usd or Decimal("0"))
            charged_tokens = max(charged_tokens, scope.per_run_max_tokens)
            # A token-only run whose unknown is a replayed stall's
            # unreported attempt is bounded by that charge and keeps its
            # outcome. Other unknown consumption fails the run.
            unreported_stall = (
                not dollar_capped
                and estimate.code == STALL_USAGE_UNREPORTED
                and result.usage.total_tokens > 0
            )
            if not unreported_stall:
                if successful:
                    contract_failure_code = (
                        contract_failure_code or "routine_run_usage_incomplete"
                    )
                successful = False
        if result.usage.budget_tokens > scope.per_run_max_tokens or (
            scope.per_run_max_cost_usd is not None
            and charged_cost > scope.per_run_max_cost_usd
        ):
            contract_failure_code = (
                contract_failure_code or "routine_run_budget_exceeded"
            )
            successful = False
        # Sub-runs the occurrence delegated count toward its spend; each was
        # bounded by its own run limits.
        subrun_tokens, subrun_cost = _subrun_charges(
            connection, agent_id, current, scope
        )
        charged_tokens += current.charged_tokens + subrun_tokens
        charged_cost += current.charged_cost_usd + subrun_cost
        if waiting:
            # Settled when this retry was scheduled.
            charged_tokens = current.charged_tokens
            charged_cost = current.charged_cost_usd
        # Authenticate committed partial artifacts even when a different
        # required action failed. Minimum counts decide completion only.
        try:
            expected_artifact_references = tuple(
                sorted(
                    (outcome_artifact_reference(ref) for ref in result.artifacts),
                    key=lambda item: item.artifact_id,
                )
            )
            validated_artifact_references = validate_outcome_artifact_references(
                artifact_references,
                contract=ROUTINE_OUTCOME,
                resulting_run_id=current.reserved_run_id,
                require_minimum_counts=False,
            )
            if validated_artifact_references != expected_artifact_references:
                raise ValueError("validated artifact references differ")
        except (TypeError, ValueError):
            contract_failure_code = (
                contract_failure_code or "outcome_artifact_contract_failed"
            )
            validated_artifact_references = ()
            successful = False
        else:
            try:
                validate_outcome_artifact_references(
                    validated_artifact_references,
                    contract=ROUTINE_OUTCOME,
                    resulting_run_id=current.reserved_run_id,
                )
            except (TypeError, ValueError):
                contract_failure_code = (
                    contract_failure_code or "outcome_artifact_contract_failed"
                )
                successful = False
        if result.final_text is not None:
            report_digest, report_preview, report_truncated = (
                conclusion_preview_projection(result.final_text)
            )
        resulting_run_id = current.reserved_run_id
        terminal_failure_code = (
            None
            if successful
            else (contract_failure_code or f"routine_run_{result.reason}")
        )
        transient = (
            not waiting
            and contract_failure_code is None
            and result.kind is LoopExitKind.FAILED
            and result.reason in _TRANSIENT_RUN_REASONS
        )
        disposition = (
            RoutineOccurrenceDisposition.COMPLETED
            if successful
            else RoutineOccurrenceDisposition.TERMINAL_FAILED
        )
        outcome = "completed" if successful else "failed"
        reason = "completed" if successful else terminal_failure_code

    accounted_routine = replace(
        routine,
        charged_tokens=routine.charged_tokens + charged_tokens,
        charged_cost_usd=routine.charged_cost_usd + charged_cost,
    )
    following, overlapped, latest_overlapped = _following_slot(
        routine,
        current,
        through=(current.retry_at if waiting and current.retry_at else finalized_at),
    )
    if (
        transient
        and current.attempt_count < MAX_ROUTINE_ATTEMPTS
        and routine.state is RoutineState.ACTIVE
        and routine.revision == current.routine_revision
        and (
            following is None
            or finalized_at + _RETRY_DELAYS[current.attempt_count - 1] < following
        )
        and _changed_nothing(connection, current, repeatable)
    ):
        retry_at = finalized_at + _RETRY_DELAYS[current.attempt_count - 1]
        scheduled = replace(
            current,
            charged_tokens=charged_tokens,
            charged_cost_usd=charged_cost,
            failure_code=terminal_failure_code,
            retry_at=retry_at,
            disposition=RoutineOccurrenceDisposition.RETRYABLE,
            updated_at=finalized_at,
        )
        _replace_routine_occurrence_row(connection, occurrence_data, scheduled)
        _logger.warning(
            "routine %s attempt %d of %d failed (%s); trying again at %s",
            routine.routine_id,
            current.attempt_count,
            MAX_ROUTINE_ATTEMPTS,
            terminal_failure_code,
            retry_at.isoformat(),
        )
        return scheduled, None
    if (
        not successful
        and current.slot_kind is RoutineSlotKind.EVENT
        and (waiting or _changed_nothing(connection, current, repeatable))
    ):
        _events.give_back(connection, agent_id, routine.routine_id, occurrence_id)
    if overlapped:
        accounted_routine = _with_skipped_slots(
            accounted_routine,
            RoutineSkipKind.OVERLAPPED,
            overlapped,
            latest_overlapped,
            recorded_at=finalized_at,
        )
        _logger.warning(
            "routine %s was still running at %d of its scheduled times; "
            "skipped them",
            routine.routine_id,
            overlapped,
        )
    # A quota rejection is the provider's pause, not the routine failing;
    # the supervisor holds new claims until the quota window passes.
    failures = (
        0 if successful else routine.consecutive_failures + (0 if rate_limited else 1)
    )
    if successful:
        # A one-time routine ends after it runs; a recurring one keeps going.
        next_state = (
            RoutineState.ACTIVE if following is not None else RoutineState.COMPLETED
        )
    elif failures >= ROUTINE_FAILURE_LIMIT or following is None:
        next_state = RoutineState.NEEDS_ATTENTION
        following = None
    else:
        next_state = RoutineState.ACTIVE
    if uncertain_effect:
        next_state = RoutineState.PAUSED
        following = None
    if routine.state in {
        RoutineState.PAUSED,
        RoutineState.DISABLED,
        RoutineState.EXPIRED,
    }:
        # A foreground stop/recovery decision survives delayed producer
        # finalization; that finalizer cannot reactivate the assignment.
        next_state = routine.state
        following = None
    escalation = not successful and next_state is RoutineState.NEEDS_ATTENTION

    payload = {
        "subject": {
            "kind": DeliverySubjectKind.ROUTINE_OCCURRENCE.value,
            "subject_id": occurrence_id,
        },
        "routine_id": current.routine_id,
        "routine_revision": current.routine_revision,
        "occurrence_id": current.occurrence_id,
        "scheduled_for": current.scheduled_for.isoformat(),
        "run_id": resulting_run_id,
        "effect_receipt_ids": effect_receipt_ids,
        "outcome": outcome,
        "reason": reason,
        "escalation": escalation,
        "routine_state": next_state.value,
        "report_digest": report_digest,
        "report_preview": report_preview,
        "report_truncated": report_truncated,
    }
    conclusion_digest = (
        "sha256:" + sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    )
    conclusion_kind = (
        OutcomeConclusionKind.TERMINAL_RUN
        if resulting_run_id is not None
        else OutcomeConclusionKind.NO_MODEL_OCCURRENCE
    )
    delivery = construct_logical_delivery(
        delivery_id=delivery_id,
        agent_id=agent_id,
        conversation_id=routine.conversation_id,
        subject_kind=DeliverySubjectKind.ROUTINE_OCCURRENCE,
        subject_id=occurrence_id,
        target=target,
        conclusion_kind=conclusion_kind,
        conclusion_state=(
            OutcomeState.SUCCEEDED if successful else OutcomeState.FAILED
        ),
        conclusion_id=resulting_run_id or occurrence_id,
        conclusion_digest=(
            report_digest if successful and report_digest else conclusion_digest
        ),
        conclusion_preview=report_preview or "",
        conclusion_preview_truncated=report_truncated,
        resulting_run_id=resulting_run_id,
        artifact_references=(
            validated_artifact_references if resulting_run_id is not None else ()
        ),
        effective_sensitivity=sensitivity,
        provenance_digest=scope_digest or conclusion_digest,
        failure_code=terminal_failure_code,
        observed_at=finalized_at,
        effect_receipt_ids=effect_receipt_ids,
    )
    _insert_delivery(connection, delivery)

    completed_occurrence = replace(
        current,
        charged_tokens=charged_tokens,
        charged_cost_usd=charged_cost,
        conclusion_digest=conclusion_digest,
        delivery_ids=(delivery.delivery_id,),
        effect_receipt_ids=effect_receipt_ids,
        failure_code=terminal_failure_code,
        lease_expires_at=None,
        retry_at=None,
        disposition=disposition,
        updated_at=finalized_at,
    )
    completed_routine = replace(
        accounted_routine,
        consecutive_failures=min(failures, MAX_ROUTINE_CONSECUTIVE_FAILURES),
        active_occurrence_id=None,
        last_occurrence_id=current.occurrence_id,
        last_delivery_ids=(delivery.delivery_id,),
        next_due_at=following,
        state=next_state,
        updated_at=finalized_at,
    )
    _replace_routine_occurrence_row(
        connection,
        occurrence_data,
        completed_occurrence,
    )
    _replace_routine_row(connection, routine_data, completed_routine)
    return completed_occurrence, delivery


def _inbox_plan(conversation_id: str) -> DistributionPlan:
    return conversation_inbox_plan(
        conversation_id, sensitivity_ceiling=ROUTINE_INBOX_SENSITIVITY
    )


def recover_stale_occurrences(
    connection: SQLConnection,
    agent_id: str,
    *,
    recovered_at: datetime,
    recovered_us: int | None,
    claim_token_factory: Callable[[str], str],
    skip_routine_ids: frozenset[str] = frozenset(),
) -> tuple[RoutineOccurrence, ...]:
    rows = tuple(
        connection.execute(
            """SELECT occurrence_id, data FROM routine_occurrences
               WHERE agent_id = ?
                 AND (state = ?
                      OR (state IN (?, ?)
                          AND (lease_expires_at_us IS NULL
                               OR lease_expires_at_us <= ?)))
               ORDER BY COALESCE(lease_expires_at_us, 0), occurrence_id""",
            (
                agent_id,
                (RoutineOccurrenceDisposition.RUN_TERMINAL_PENDING_FINALIZATION.value),
                RoutineOccurrenceDisposition.CLAIMED.value,
                RoutineOccurrenceDisposition.RUNNING.value,
                recovered_us,
            ),
        )
    )
    recovered: list[RoutineOccurrence] = []
    for occurrence_id_value, occurrence_data in rows:
        current = decode_routine_occurrence(
            occurrence_data,
            agent_id=agent_id,
            occurrence_id=occurrence_id_value,
        )
        if current.routine_id in skip_routine_ids:
            continue
        if (
            current.disposition
            is RoutineOccurrenceDisposition.RUN_TERMINAL_PENDING_FINALIZATION
        ):
            recovered.append(current)
            continue
        if current.disposition not in {
            RoutineOccurrenceDisposition.CLAIMED,
            RoutineOccurrenceDisposition.RUNNING,
        }:
            continue
        if current.reserved_run_id is not None:
            run_row = connection.execute(
                "SELECT result FROM runs WHERE id = ? AND agent_id = ?",
                (current.reserved_run_id, agent_id),
            ).fetchone()
            if run_row is not None and run_row[0] is not None:
                updated = replace(
                    current,
                    run_terminal_at=recovered_at,
                    terminal_run_id=current.reserved_run_id,
                    lease_expires_at=None,
                    disposition=(
                        RoutineOccurrenceDisposition.RUN_TERMINAL_PENDING_FINALIZATION
                    ),
                    updated_at=recovered_at,
                )
                _replace_routine_occurrence_row(
                    connection,
                    occurrence_data,
                    updated,
                )
                recovered.append(updated)
                continue
            # A reserved ID is never rebound, including a crash before
            # the loop created its transcript. The ordinary finalizer
            # rechecks that absence and records a no-model failure.
            if run_row is None:
                recovered.append(current)
            continue
        routine_loaded = _load_routine_row(
            connection,
            agent_id,
            current.routine_id,
        )
        if routine_loaded is None:
            continue
        routine, routine_data = routine_loaded
        if routine.active_occurrence_id != current.occurrence_id:
            continue
        if current.attempt_count >= MAX_ROUTINE_ATTEMPTS:
            # Return the expired claim for atomic failure/delivery,
            # without consuming another attempt or renewing its lease.
            recovered.append(current)
            continue
        token = claim_token_factory(current.occurrence_id)
        updated = replace(
            current,
            claimed_at=recovered_at,
            claim_token=token,
            lease_expires_at=recovered_at
            + timedelta(seconds=ROUTINE_CLAIM_LEASE_SECONDS),
            attempt_count=current.attempt_count + 1,
            updated_at=recovered_at,
        )
        updated_routine = replace(
            routine,
            attempt_count=routine.attempt_count + 1,
            updated_at=recovered_at,
        )
        _replace_routine_occurrence_row(
            connection,
            occurrence_data,
            updated,
        )
        _replace_routine_row(connection, routine_data, updated_routine)
        recovered.append(updated)
    return tuple(recovered)
