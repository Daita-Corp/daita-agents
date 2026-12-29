"""Saved events of event routines, for the SQL state store.

Every function runs inside its caller's transaction, so saving an event, giving
it to a run and moving the routine on succeed or fail together.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from .._json import FrozenJsonObject
from ..llm.models import ModelSensitivity
from ..routines.models import (
    MAX_EVENT_RUNS_PER_HOUR,
    MAX_EVENTS_PER_RUN,
    OWN,
    SETTLING,
    Becomes,
    CheckItem,
    CheckResult,
    EventSchedule,
    RoutineEvent,
    ScheduledRoutine,
)
from .sql_connection import SQLConnection
from .sqlite_codecs import decode_routine_event, encode_routine_event
from .sqlite_graph import datetime_from_us, datetime_to_us

# How long, and how many per agent, settled events are kept.
KEPT_EVENTS = 10_000
EVENT_DAYS = 90


def save_trigger(
    connection: SQLConnection,
    routine: ScheduledRoutine,
    found: CheckResult | None,
    *,
    saved_at: datetime,
) -> None:
    """Start the routine's trigger over from what its check found on saving.

    What is there already starts nothing, except that a one-time wait for a
    value that is already reached is over at once.
    """

    connection.execute(
        "DELETE FROM events WHERE agent_id = ? AND owner_id = ?",
        (routine.agent_id, routine.routine_id),
    )
    schedule = routine.schedule
    if not isinstance(schedule, EventSchedule):
        return
    if found is None:
        raise ValueError("routine_event_not_checked")
    reached = isinstance(schedule.rule, Becomes)
    waits = reached and schedule.once
    for item in found.items:
        _insert(
            connection,
            routine,
            CheckItem(
                saved_at.isoformat() if reached else item.key,
                item.facts if waits else FrozenJsonObject.from_mapping({}),
            ),
            found.sensitivity,
            noticed_at=saved_at,
            settled=not waits,
        )


def save_found(
    connection: SQLConnection,
    routine: ScheduledRoutine,
    found: CheckResult,
    *,
    noticed_at: datetime,
) -> None:
    """Save what is new in one check, each event once."""

    schedule = routine.schedule
    assert isinstance(schedule, EventSchedule)
    known = {
        key: bool(present)
        for key, present in connection.execute(
            "SELECT key, present FROM events WHERE agent_id = ? AND owner_id = ?",
            (routine.agent_id, routine.routine_id),
        ).fetchall()
    }
    present = {key for key, is_present in known.items() if is_present}
    items: tuple[CheckItem, ...]
    if isinstance(schedule.rule, Becomes):
        # Still true is the same event; it can happen again once it was false.
        items = (
            (CheckItem(noticed_at.isoformat(), found.items[0].facts),)
            if found.items and not present
            else ()
        )
        now = present if found.items else set()
        may_be_more = False
    else:
        items = tuple(
            item
            for item in found.items
            if item.key not in known and item.state != SETTLING
        )
        now = {item.key for item in found.items}
        may_be_more = bool(items) and len(items) == len(found.items)
    connection.executemany(
        "UPDATE events SET present = ? "
        "WHERE agent_id = ? AND owner_id = ? AND key = ?",
        [
            (int(key in now), routine.agent_id, routine.routine_id, key)
            for key in sorted(present ^ (now & known.keys()))
        ],
    )
    # Reads list the newest first, and waiting events are taken oldest first.
    for item in reversed(items):
        _insert(
            connection,
            routine,
            item,
            found.sensitivity,
            noticed_at=noticed_at,
            settled=item.state == OWN,
            may_be_more=may_be_more,
        )
    if items:
        _trim(connection, routine.agent_id, noticed_at)


def take_waiting(
    connection: SQLConnection,
    agent_id: str,
    owner_id: str,
    *,
    occurrence_id: str,
    taken_at: datetime,
) -> None:
    connection.executemany(
        "UPDATE events SET taken_at_us = ?, taken_by = ? "
        "WHERE agent_id = ? AND owner_id = ? AND key = ?",
        [
            (datetime_to_us(taken_at), occurrence_id, agent_id, owner_id, key)
            for (key,) in connection.execute(
                "SELECT key FROM events WHERE agent_id = ? AND owner_id = ? "
                "AND taken_at_us IS NULL "
                f"ORDER BY noticed_at_us, {connection.insertion_order} LIMIT ?",
                (agent_id, owner_id, MAX_EVENTS_PER_RUN),
            ).fetchall()
        ],
    )


def give_back(
    connection: SQLConnection, agent_id: str, owner_id: str, occurrence_id: str
) -> None:
    """Offer the events of a run that changed nothing to the next one."""

    connection.execute(
        "UPDATE events SET taken_at_us = NULL, taken_by = NULL "
        "WHERE agent_id = ? AND owner_id = ? AND taken_by = ?",
        (agent_id, owner_id, occurrence_id),
    )


def any_waiting(connection: SQLConnection, agent_id: str, owner_id: str) -> bool:
    return (
        connection.execute(
            "SELECT 1 FROM events WHERE agent_id = ? AND owner_id = ? "
            "AND taken_at_us IS NULL LIMIT 1",
            (agent_id, owner_id),
        ).fetchone()
        is not None
    )


def too_many_runs(
    connection: SQLConnection, routine: ScheduledRoutine, now: datetime
) -> bool:
    """Whether events already started this hour's most runs of the routine."""

    since = now - timedelta(hours=1)
    if routine.check is not None and routine.check.resumed_at is not None:
        since = max(since, routine.check.resumed_at)
    row = connection.execute(
        "SELECT COUNT(DISTINCT taken_by) FROM events "
        "WHERE agent_id = ? AND owner_id = ? AND taken_at_us >= ?",
        (routine.agent_id, routine.routine_id, datetime_to_us(since)),
    ).fetchone()
    assert row is not None
    return int(row[0]) >= MAX_EVENT_RUNS_PER_HOUR


def list_events(
    connection: SQLConnection,
    agent_id: str,
    owner_id: str,
    *,
    occurrence_id: str | None,
    limit: int,
) -> tuple[RoutineEvent, ...]:
    """The routine's events newest first, or one occurrence's oldest first."""

    order = connection.insertion_order
    where, parameters, direction = (
        # Rows settled without a run were there when the trigger was saved.
        ("AND (taken_at_us IS NULL OR taken_by IS NOT NULL)", (), "DESC")
        if occurrence_id is None
        else ("AND taken_by = ?", (occurrence_id,), "ASC")
    )
    return tuple(
        decode_routine_event(
            data,
            key=key,
            noticed_at=datetime_from_us(noticed_at_us, "event"),
            occurrence_id=taken_by,
        )
        for key, noticed_at_us, taken_by, data in connection.execute(
            "SELECT key, noticed_at_us, taken_by, data FROM events "
            f"WHERE agent_id = ? AND owner_id = ? {where} "
            f"ORDER BY noticed_at_us {direction}, {order} {direction} LIMIT ?",
            (agent_id, owner_id, *parameters, limit),
        ).fetchall()
    )


def _insert(
    connection: SQLConnection,
    routine: ScheduledRoutine,
    item: CheckItem,
    sensitivity: ModelSensitivity,
    *,
    noticed_at: datetime,
    settled: bool = False,
    may_be_more: bool = False,
) -> None:
    connection.execute(
        "INSERT INTO events(agent_id, owner_id, key, noticed_at_us, taken_at_us, "
        "taken_by, present, data) VALUES (?, ?, ?, ?, ?, NULL, 1, ?)",
        (
            routine.agent_id,
            routine.routine_id,
            item.key,
            datetime_to_us(noticed_at),
            datetime_to_us(noticed_at) if settled else None,
            encode_routine_event(
                RoutineEvent(
                    key=item.key,
                    noticed_at=noticed_at,
                    facts=item.facts,
                    sensitivity=sensitivity,
                    may_be_more=may_be_more,
                )
            ),
        ),
    )


def _trim(connection: SQLConnection, agent_id: str, now: datetime) -> None:
    """Drop old settled events, but none the latest check still returned."""

    oldest = connection.execute(
        "SELECT noticed_at_us FROM events WHERE agent_id = ? "
        "ORDER BY noticed_at_us DESC LIMIT 1 OFFSET ?",
        (agent_id, KEPT_EVENTS),
    ).fetchone()
    before = now - timedelta(days=EVENT_DAYS)
    if oldest is not None:
        before = max(before, datetime_from_us(oldest[0], "event"))
    connection.execute(
        "DELETE FROM events WHERE agent_id = ? AND present = 0 "
        "AND taken_at_us IS NOT NULL AND noticed_at_us < ?",
        (agent_id, datetime_to_us(before)),
    )


__all__ = [
    "any_waiting",
    "give_back",
    "list_events",
    "save_found",
    "save_trigger",
    "take_waiting",
    "too_many_runs",
]
