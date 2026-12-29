"""Encode and decode the current canonical routine aggregates."""

from __future__ import annotations

from datetime import datetime

from ..._json import FrozenJsonObject
from ...llm.models import ModelSensitivity
from ...routines.models import (
    AmbiguousTimePolicy,
    Becomes,
    CalendarDaySelector,
    CalendarSchedule,
    EventSchedule,
    IntervalSchedule,
    NewItems,
    NonexistentTimePolicy,
    OnceSchedule,
    RoutineCheckState,
    RoutineEvent,
    RoutineOccurrence,
    RoutineOccurrenceDisposition,
    RoutineSchedule,
    RoutineSkipKind,
    RoutineSkippedSlot,
    RoutineSlotKind,
    RoutineState,
    ScheduledRoutine,
)
from .common import (
    JsonValue,
    boolean,
    datetime_decode,
    datetime_encode,
    decimal_decode,
    decimal_encode,
    dump_payload,
    integer,
    load_payload,
    mapping,
    optional_datetime_decode,
    optional_datetime_encode,
    optional_text,
    plain_decode,
    plain_encode,
    record,
    record_fields,
    sequence,
    text,
)
from .grants import decode_grant, encode_grant


def encode_scheduled_routine(value: ScheduledRoutine) -> str:
    if not isinstance(value, ScheduledRoutine):
        raise TypeError("routine codec requires ScheduledRoutine")
    return dump_payload(
        record(
            "ScheduledRoutine",
            {
                "conversation_id": value.conversation_id,
                "owner_principal_id": value.owner_principal_id,
                "title": value.title,
                "authorized_instruction": value.authorized_instruction,
                "instruction_digest": value.instruction_digest,
                "schedule": _encode_schedule(value.schedule),
                "schedule_interpreter_revision": value.schedule_interpreter_revision,
                "source_ids": list(value.source_ids),
                "charged_tokens": value.charged_tokens,
                "charged_cost_usd": decimal_encode(value.charged_cost_usd),
                "attempt_count": value.attempt_count,
                "occurrence_count": value.occurrence_count,
                "consecutive_failures": value.consecutive_failures,
                "next_due_at": optional_datetime_encode(value.next_due_at),
                "active_occurrence_id": value.active_occurrence_id,
                "last_occurrence_id": value.last_occurrence_id,
                "last_delivery_ids": list(value.last_delivery_ids),
                "state": value.state.value,
                "revision": value.revision,
                "missed_slots": value.missed_slots,
                "overlapped_slots": value.overlapped_slots,
                "recent_skips": [
                    record(
                        "RoutineSkippedSlot",
                        {
                            "scheduled_for": datetime_encode(item.scheduled_for),
                            "kind": item.kind.value,
                            "recorded_at": datetime_encode(item.recorded_at),
                        },
                    )
                    for item in value.recent_skips
                ],
                "grants": [encode_grant(item) for item in value.grants],
                "check": (
                    None
                    if value.check is None
                    else record(
                        "RoutineCheckState",
                        {
                            "checked_at": optional_datetime_encode(
                                value.check.checked_at
                            ),
                            "failures": value.check.failures,
                            "failure_code": value.check.failure_code,
                            "resumed_at": optional_datetime_encode(
                                value.check.resumed_at
                            ),
                        },
                    )
                ),
                "created_at": datetime_encode(value.created_at),
                "updated_at": datetime_encode(value.updated_at),
            },
        )
    )


def decode_scheduled_routine(
    value: str,
    *,
    agent_id: str,
    routine_id: str,
) -> ScheduledRoutine:
    fields = record_fields(
        load_payload(value),
        "ScheduledRoutine",
        (
            "conversation_id",
            "owner_principal_id",
            "title",
            "authorized_instruction",
            "instruction_digest",
            "schedule",
            "schedule_interpreter_revision",
            "source_ids",
            "charged_tokens",
            "charged_cost_usd",
            "attempt_count",
            "occurrence_count",
            "consecutive_failures",
            "next_due_at",
            "active_occurrence_id",
            "last_occurrence_id",
            "last_delivery_ids",
            "state",
            "revision",
            "missed_slots",
            "overlapped_slots",
            "recent_skips",
            "grants",
            "check",
            "created_at",
            "updated_at",
        ),
    )
    try:
        state = RoutineState(text(fields["state"], "routine state"))
    except ValueError:
        raise ValueError("stored routine enum is invalid") from None
    return ScheduledRoutine(
        routine_id=routine_id,
        agent_id=agent_id,
        conversation_id=text(fields["conversation_id"], "routine conversation"),
        owner_principal_id=text(fields["owner_principal_id"], "routine principal"),
        title=text(fields["title"], "routine title"),
        authorized_instruction=text(
            fields["authorized_instruction"],
            "routine instruction",
        ),
        instruction_digest=text(
            fields["instruction_digest"],
            "routine instruction digest",
        ),
        schedule=_decode_schedule(fields["schedule"]),
        schedule_interpreter_revision=integer(
            fields["schedule_interpreter_revision"],
            "routine schedule interpreter revision",
        ),
        source_ids=_text_sequence(fields["source_ids"], "source ids"),
        charged_tokens=integer(fields["charged_tokens"], "routine charged tokens"),
        charged_cost_usd=decimal_decode(fields["charged_cost_usd"]),
        attempt_count=integer(fields["attempt_count"], "routine attempts"),
        occurrence_count=integer(fields["occurrence_count"], "routine occurrences"),
        consecutive_failures=integer(
            fields["consecutive_failures"],
            "routine consecutive failures",
        ),
        next_due_at=optional_datetime_decode(fields["next_due_at"]),
        active_occurrence_id=optional_text(
            fields["active_occurrence_id"],
            "routine active occurrence",
        ),
        last_occurrence_id=optional_text(
            fields["last_occurrence_id"],
            "routine last occurrence",
        ),
        last_delivery_ids=_text_sequence(
            fields["last_delivery_ids"],
            "last delivery ids",
        ),
        state=state,
        revision=integer(fields["revision"], "routine revision"),
        missed_slots=integer(fields["missed_slots"], "routine missed slots"),
        overlapped_slots=integer(
            fields["overlapped_slots"], "routine overlapped slots"
        ),
        recent_skips=tuple(
            _decode_skipped_slot(item)
            for item in sequence(fields["recent_skips"], "routine recent skips")
        ),
        grants=tuple(
            decode_grant(item) for item in sequence(fields["grants"], "routine grants")
        ),
        check=_decode_check(fields["check"]),
        created_at=datetime_decode(fields["created_at"]),
        updated_at=datetime_decode(fields["updated_at"]),
    )


def _decode_check(value: JsonValue) -> RoutineCheckState | None:
    if value is None:
        return None
    fields = record_fields(
        value,
        "RoutineCheckState",
        ("checked_at", "failures", "failure_code", "resumed_at"),
    )
    return RoutineCheckState(
        checked_at=optional_datetime_decode(fields["checked_at"]),
        failures=integer(fields["failures"], "routine check failures"),
        failure_code=optional_text(fields["failure_code"], "routine check failure"),
        resumed_at=optional_datetime_decode(fields["resumed_at"]),
    )


def encode_routine_event(value: RoutineEvent) -> str:
    """The event's facts; its key, time and occurrence are columns."""

    if not isinstance(value, RoutineEvent):
        raise TypeError("routine codec requires RoutineEvent")
    return dump_payload(
        record(
            "RoutineEvent",
            {
                "facts": plain_encode(value.facts),
                "sensitivity": value.sensitivity.value,
                "may_be_more": value.may_be_more,
            },
        )
    )


def decode_routine_event(
    value: str, *, key: str, noticed_at: datetime, occurrence_id: str | None
) -> RoutineEvent:
    fields = record_fields(
        load_payload(value), "RoutineEvent", ("facts", "sensitivity", "may_be_more")
    )
    return RoutineEvent(
        key=key,
        noticed_at=noticed_at,
        facts=_json_object(fields["facts"], "event facts"),
        sensitivity=ModelSensitivity(text(fields["sensitivity"], "event sensitivity")),
        occurrence_id=occurrence_id,
        may_be_more=boolean(fields["may_be_more"], "event may be more"),
    )


def _json_object(value: JsonValue, name: str) -> FrozenJsonObject:
    decoded = plain_decode(value)
    if not isinstance(decoded, dict):
        raise ValueError(f"stored {name} must be an object")
    return FrozenJsonObject.from_mapping(decoded)


def _decode_skipped_slot(value: JsonValue) -> RoutineSkippedSlot:
    fields = record_fields(
        value, "RoutineSkippedSlot", ("scheduled_for", "kind", "recorded_at")
    )
    try:
        kind = RoutineSkipKind(text(fields["kind"], "skipped slot kind"))
    except ValueError:
        raise ValueError("stored skipped slot enum is invalid") from None
    return RoutineSkippedSlot(
        scheduled_for=datetime_decode(fields["scheduled_for"]),
        kind=kind,
        recorded_at=datetime_decode(fields["recorded_at"]),
    )


def encode_routine_occurrence(value: RoutineOccurrence) -> str:
    if not isinstance(value, RoutineOccurrence):
        raise TypeError("routine codec requires RoutineOccurrence")
    return dump_payload(
        record(
            "RoutineOccurrence",
            {
                "routine_id": value.routine_id,
                "routine_revision": value.routine_revision,
                "slot_kind": value.slot_kind.value,
                "slot_key": value.slot_key,
                "scheduled_for": datetime_encode(value.scheduled_for),
                "claimed_at": optional_datetime_encode(value.claimed_at),
                "claim_token": value.claim_token,
                "lease_expires_at": optional_datetime_encode(value.lease_expires_at),
                "reserved_run_id": value.reserved_run_id,
                "charged_tokens": value.charged_tokens,
                "charged_cost_usd": decimal_encode(value.charged_cost_usd),
                "run_bound_at": optional_datetime_encode(value.run_bound_at),
                "run_terminal_at": optional_datetime_encode(value.run_terminal_at),
                "conclusion_digest": value.conclusion_digest,
                "terminal_run_id": value.terminal_run_id,
                "delivery_ids": list(value.delivery_ids),
                "effect_receipt_ids": list(value.effect_receipt_ids),
                "attempt_count": value.attempt_count,
                "failure_code": value.failure_code,
                "retry_at": optional_datetime_encode(value.retry_at),
                "disposition": value.disposition.value,
                "created_at": datetime_encode(value.created_at),
                "updated_at": datetime_encode(value.updated_at),
            },
        )
    )


def decode_routine_occurrence(
    value: str,
    *,
    agent_id: str,
    occurrence_id: str,
) -> RoutineOccurrence:
    fields = record_fields(
        load_payload(value),
        "RoutineOccurrence",
        (
            "routine_id",
            "routine_revision",
            "slot_kind",
            "slot_key",
            "scheduled_for",
            "claimed_at",
            "claim_token",
            "lease_expires_at",
            "reserved_run_id",
            "charged_tokens",
            "charged_cost_usd",
            "run_bound_at",
            "run_terminal_at",
            "conclusion_digest",
            "terminal_run_id",
            "delivery_ids",
            "effect_receipt_ids",
            "attempt_count",
            "failure_code",
            "retry_at",
            "disposition",
            "created_at",
            "updated_at",
        ),
    )
    try:
        slot_kind = RoutineSlotKind(text(fields["slot_kind"], "slot kind"))
        disposition = RoutineOccurrenceDisposition(
            text(fields["disposition"], "occurrence disposition")
        )
    except ValueError:
        raise ValueError("stored occurrence enum is invalid") from None
    return RoutineOccurrence(
        effect_receipt_ids=_text_sequence(
            fields["effect_receipt_ids"], "occurrence effect receipt IDs"
        ),
        occurrence_id=occurrence_id,
        agent_id=agent_id,
        routine_id=text(fields["routine_id"], "occurrence routine id"),
        routine_revision=integer(
            fields["routine_revision"],
            "occurrence routine revision",
        ),
        slot_kind=slot_kind,
        slot_key=text(fields["slot_key"], "occurrence slot key"),
        scheduled_for=datetime_decode(fields["scheduled_for"]),
        claimed_at=optional_datetime_decode(fields["claimed_at"]),
        claim_token=optional_text(fields["claim_token"], "occurrence claim token"),
        lease_expires_at=optional_datetime_decode(fields["lease_expires_at"]),
        reserved_run_id=optional_text(
            fields["reserved_run_id"],
            "occurrence reserved run id",
        ),
        charged_tokens=integer(
            fields["charged_tokens"],
            "occurrence charged tokens",
        ),
        charged_cost_usd=decimal_decode(fields["charged_cost_usd"]),
        run_bound_at=optional_datetime_decode(fields["run_bound_at"]),
        run_terminal_at=optional_datetime_decode(fields["run_terminal_at"]),
        conclusion_digest=optional_text(
            fields["conclusion_digest"],
            "occurrence conclusion digest",
        ),
        terminal_run_id=optional_text(
            fields["terminal_run_id"],
            "occurrence terminal run id",
        ),
        delivery_ids=_text_sequence(fields["delivery_ids"], "delivery ids"),
        attempt_count=integer(fields["attempt_count"], "occurrence attempts"),
        failure_code=optional_text(fields["failure_code"], "occurrence failure code"),
        retry_at=optional_datetime_decode(fields["retry_at"]),
        disposition=disposition,
        created_at=datetime_decode(fields["created_at"]),
        updated_at=datetime_decode(fields["updated_at"]),
    )


def _encode_schedule(value: RoutineSchedule) -> JsonValue:
    if isinstance(value, OnceSchedule):
        return record("OnceSchedule", {"exact_at": datetime_encode(value.exact_at)})
    if isinstance(value, IntervalSchedule):
        return record(
            "IntervalSchedule",
            {
                "interval_seconds": value.interval_seconds,
                "anchor_at": datetime_encode(value.anchor_at),
            },
        )
    if isinstance(value, CalendarSchedule):
        return record(
            "CalendarSchedule",
            {
                "timezone": value.timezone,
                "hour": value.hour,
                "minute": value.minute,
                "day_selector": value.day_selector.value,
                "weekdays": list(value.weekdays),
                "month_days": list(value.month_days),
                "months": list(value.months),
                "nonexistent_time_policy": value.nonexistent_time_policy.value,
                "ambiguous_time_policy": value.ambiguous_time_policy.value,
            },
        )
    if isinstance(value, EventSchedule):
        rule = value.rule
        return record(
            "EventSchedule",
            {
                "tool": value.tool,
                "arguments": plain_encode(value.arguments),
                "rule": (
                    record(
                        "NewItems",
                        {"items": rule.items, "id_fields": list(rule.id_fields)},
                    )
                    if isinstance(rule, NewItems)
                    else record(
                        "Becomes",
                        {
                            "value": rule.value,
                            "operator": rule.operator,
                            "target": rule.target,
                        },
                    )
                ),
                "interval_seconds": value.interval_seconds,
                "once": value.once,
            },
        )
    raise TypeError("routine schedule is invalid")


def _decode_schedule(value: JsonValue) -> RoutineSchedule:
    envelope = mapping(value, "routine schedule")
    name = envelope.get("__record__")
    if name == "OnceSchedule":
        fields = record_fields(value, "OnceSchedule", ("exact_at",))
        return OnceSchedule(datetime_decode(fields["exact_at"]))
    if name == "IntervalSchedule":
        fields = record_fields(
            value,
            "IntervalSchedule",
            ("interval_seconds", "anchor_at"),
        )
        return IntervalSchedule(
            integer(fields["interval_seconds"], "interval seconds"),
            datetime_decode(fields["anchor_at"]),
        )
    if name == "EventSchedule":
        fields = record_fields(
            value,
            "EventSchedule",
            ("tool", "arguments", "rule", "interval_seconds", "once"),
        )
        return EventSchedule(
            tool=text(fields["tool"], "event tool"),
            arguments=_json_object(fields["arguments"], "event arguments"),
            rule=_decode_rule(fields["rule"]),
            interval_seconds=integer(fields["interval_seconds"], "event interval"),
            once=boolean(fields["once"], "event once"),
        )
    if name != "CalendarSchedule":
        raise ValueError("stored routine schedule kind is invalid")
    fields = record_fields(
        value,
        "CalendarSchedule",
        (
            "timezone",
            "hour",
            "minute",
            "day_selector",
            "weekdays",
            "month_days",
            "months",
            "nonexistent_time_policy",
            "ambiguous_time_policy",
        ),
    )
    try:
        selector = CalendarDaySelector(
            text(fields["day_selector"], "calendar selector")
        )
        nonexistent = NonexistentTimePolicy(
            text(fields["nonexistent_time_policy"], "nonexistent-time policy")
        )
        ambiguous = AmbiguousTimePolicy(
            text(fields["ambiguous_time_policy"], "ambiguous-time policy")
        )
    except ValueError:
        raise ValueError("stored calendar enum is invalid") from None
    return CalendarSchedule(
        timezone=text(fields["timezone"], "calendar timezone"),
        hour=integer(fields["hour"], "calendar hour"),
        minute=integer(fields["minute"], "calendar minute"),
        day_selector=selector,
        weekdays=_integer_sequence(fields["weekdays"], "calendar weekdays"),
        month_days=_integer_sequence(fields["month_days"], "calendar month days"),
        months=_integer_sequence(fields["months"], "calendar months"),
        nonexistent_time_policy=nonexistent,
        ambiguous_time_policy=ambiguous,
    )


def _decode_rule(value: JsonValue) -> NewItems | Becomes:
    if mapping(value, "event rule").get("__record__") == "NewItems":
        fields = record_fields(value, "NewItems", ("items", "id_fields"))
        return NewItems(
            text(fields["items"], "event items"),
            _text_sequence(fields["id_fields"], "event id fields"),
        )
    fields = record_fields(value, "Becomes", ("value", "operator", "target"))
    target = fields["target"]
    if isinstance(target, (list, dict)):
        raise ValueError("stored event target is invalid")
    return Becomes(
        text(fields["value"], "event value"),
        text(fields["operator"], "event operator"),
        target,
    )


def _text_sequence(value: JsonValue, name: str) -> tuple[str, ...]:
    return tuple(text(item, name) for item in sequence(value, name))


def _integer_sequence(value: JsonValue, name: str) -> tuple[int, ...]:
    return tuple(integer(item, name) for item in sequence(value, name))


__all__ = [
    "decode_routine_occurrence",
    "decode_scheduled_routine",
    "encode_routine_occurrence",
    "encode_scheduled_routine",
]
