"""Add routine skips, grants and events, conversation permissions, saved models and higher limits."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from ..sqlite_schema import (
    CONVERSATION_PERMISSIONS_SQL,
    EFFECT_TARGETS_SQL,
    EVENTS_SQL,
    SCHEMA_REVISION_5,
)
from .models import HomeMigration

# Literal copies: a released migration must not follow later defaults.
_OLD_CALL_POLICY = {
    "max_request_seconds": 180.0,
    "max_attempt_seconds": 120.0,
    "first_progress_timeout_seconds": 60.0,
    "progress_idle_timeout_seconds": 30.0,
    "read_timeout_seconds": 120.0,
}
_NEW_CALL_POLICY = {
    "max_request_seconds": 1_200.0,
    "max_attempt_seconds": 900.0,
    "first_progress_timeout_seconds": 180.0,
    "progress_idle_timeout_seconds": 180.0,
    "read_timeout_seconds": 180.0,
}
_OLD_RUN_LIMITS = {
    "max_steps": 24,
    "max_total_tokens": 200_000,
    "max_wall_time_seconds": 300.0,
}
_NEW_RUN_LIMITS = {
    "max_steps": 50,
    "max_total_tokens": 1_000_000,
    "max_wall_time_seconds": 900.0,
}
# Each field may not exceed these, which are settled before it.
_CALL_POLICY_CEILINGS = {
    "max_attempt_seconds": ("max_request_seconds",),
    "first_progress_timeout_seconds": ("max_attempt_seconds",),
    "progress_idle_timeout_seconds": ("max_attempt_seconds", "read_timeout_seconds"),
}
_CALL_POLICY_ORDER = (
    "max_request_seconds",
    "max_attempt_seconds",
    "read_timeout_seconds",
    "first_progress_timeout_seconds",
    "progress_idle_timeout_seconds",
)


def _dump(record: object) -> str:
    return json.dumps(record, sort_keys=True, separators=(",", ":"))


def _raised_call_policy(stored: dict[str, float]) -> dict[str, float]:
    """Move each limit still at its old default to the new one.

    A limit a person changed stays, and caps the raised ones that must not
    exceed it. A raised limit never ends below its old value.
    """

    policy = dict(stored)
    for name in _CALL_POLICY_ORDER:
        old = _OLD_CALL_POLICY[name]
        if stored[name] == old:
            ceilings = [policy[item] for item in _CALL_POLICY_CEILINGS.get(name, ())]
            policy[name] = max(old, min([_NEW_CALL_POLICY[name], *ceilings]))
    return policy


def _raised_run_limits(stored: dict[str, object]) -> dict[str, object]:
    """Move each run limit still at its old default; a changed one stays."""

    return stored | {
        name: new
        for name, new in _NEW_RUN_LIMITS.items()
        if stored[name] == _OLD_RUN_LIMITS[name]
    }


def _first_connections(value: dict[str, object]) -> list[object]:
    """Save the route's logins as connections, one per provider."""

    route = value.get("model_route")
    candidates = route.get("candidates") if isinstance(route, dict) else None
    if not isinstance(candidates, list):
        raise ValueError("Historical model route is invalid")
    connections: dict[str, object] = {}
    for candidate in candidates:
        provider_id = (
            candidate.get("provider_id") if isinstance(candidate, dict) else None
        )
        if not isinstance(provider_id, str):
            raise ValueError("Historical model route candidate is invalid")
        connections.setdefault(provider_id.partition(":")[0], candidate)
    return list(connections.values())


def _upgrade_model_configuration(path: Path) -> None:
    if not path.exists():
        return
    if path.is_symlink() or not path.is_file():
        raise ValueError("Historical model configuration path is invalid")
    value = json.loads(path.read_bytes().decode("utf-8"))
    policy = value.get("model_call_policy") if isinstance(value, dict) else None
    if not isinstance(policy, dict) or any(
        type(policy.get(name)) not in (int, float) for name in _OLD_CALL_POLICY
    ):
        raise ValueError("Historical model call policy is invalid")
    limits = value.get("limits")
    if not isinstance(limits, dict) or any(
        type(limits.get(name)) not in (int, float) for name in _OLD_RUN_LIMITS
    ):
        raise ValueError("Historical run limits are invalid")
    value["model_call_policy"] = _raised_call_policy(policy)
    value["limits"] = _raised_run_limits(limits)
    value["connections"] = _first_connections(value)
    # The coordinator applies this to a private staged copy and publishes it.
    path.write_bytes(
        json.dumps(
            value, ensure_ascii=True, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
    )


def _apply_revision_5(home: Path, source_shape: str | None) -> None:
    if source_shape is not None:
        raise ValueError("Unknown routine history migration source")
    with sqlite3.connect(home / "state.db") as connection:
        # Empty: no conversation could be allowed anything before.
        connection.executescript(CONVERSATION_PERMISSIONS_SQL)
        connection.executescript(EVENTS_SQL)
        # Null on earlier receipts: an unknown target matches every new effect.
        connection.executescript(EFFECT_TARGETS_SQL)
        for agent_id, routine_id, encoded in connection.execute(
            "SELECT agent_id, routine_id, data FROM scheduled_routines"
        ).fetchall():
            record = json.loads(encoded)
            if record["__record__"] != "ScheduledRoutine":
                raise ValueError("Historical routine record is invalid")
            # Slots skipped before this revision were only logged.
            # No routine could be granted a write before, so each still asks, and
            # every one starts on a schedule, so none has a check.
            record["fields"].update(
                missed_slots=0,
                overlapped_slots=0,
                recent_skips=[],
                grants=[],
                check=None,
            )
            connection.execute(
                "UPDATE scheduled_routines SET data = ? "
                "WHERE agent_id = ? AND routine_id = ?",
                (_dump(record), agent_id, routine_id),
            )
        connection.commit()
    _upgrade_model_configuration(home / "config.json")


REVISION_5 = HomeMigration(
    revision=5,
    migration_id="0005_routine_skips_and_call_window",
    definition=(
        "Each routine gains a count of missed and of overlapped scheduled times and its latest "
        "skipped times, all starting empty: earlier skips were only logged. "
        "Each routine gains an empty list of writes it may make without asking, so existing "
        "routines keep asking. "
        "A new, empty table holds what a person allows in one conversation. "
        "Each routine gains an empty check state, and a new, empty table holds the events "
        "that start routines: no earlier routine starts on an event. "
        "Each effect receipt gains what it acted on, unknown for earlier ones. "
        "Each saved model call limit still at its old default moves to the new one; a changed "
        "limit is kept and caps the raised limits that must not exceed it. "
        "Each saved run limit (steps, tokens, time) still at its old default moves to the new "
        "one; a changed limit is kept. "
        "The model configuration gains a list of saved connections, one per provider, that "
        "starts with the models of the saved route."
    ),
    affected_paths=("state.db", "config.json"),
    target_schema=SCHEMA_REVISION_5,
    apply=_apply_revision_5,
)
