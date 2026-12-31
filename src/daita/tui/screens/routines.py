"""Inspect and control scheduled routines from authoritative records."""

from __future__ import annotations

import json
from typing import ClassVar

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Footer, Static

from daita import (
    ConversationPermission,
    EventSchedule,
    RoutineState,
    ScheduledRoutineInspection,
)
from daita._json import FrozenJsonObject, canonical_json
from daita.grants import Grant, TableWriteGrant
from daita.routines.capabilities import (
    routine_inspection_projection,
)
from daita.routines.models import RoutineCheckState

from ..sanitization import safe_display, sanitize_terminal_text
from .confirm import ConfirmScreen

_ENDED = frozenset(
    {RoutineState.COMPLETED, RoutineState.EXPIRED, RoutineState.DISABLED}
)


class RoutineScreen(ModalScreen[None]):
    """One routine: what it does, when it runs, and the controls its state allows."""

    # The keys shown are the screen's only row of controls, in this order.
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("p", "control('pause')", "Pause", priority=True),
        Binding("u", "control('resume')", "Resume", priority=True),
        Binding("n", "control('run_now')", "Run now", priority=True),
        Binding("w", "control('revoke_writes')", "Ask every time", priority=True),
        Binding("d", "control('disable')", "Disable", priority=True),
        Binding("x", "record", "Full record", priority=True),
        Binding("escape", "close", "Back", priority=True),
    ]

    def __init__(self, routine_id: str) -> None:
        super().__init__()
        self._routine_id = routine_id
        self._inspection: ScheduledRoutineInspection | None = None
        self._exact = False
        self._busy = False

    def compose(self) -> ComposeResult:
        with Vertical(id="routines-manager", classes="item-view"):
            yield Static("Loading…", id="routines-title", markup=False)
            with VerticalScroll(id="routines-detail-scroll"):
                yield Static("", id="routines-detail", markup=False)
            yield Static("", id="routines-error", markup=False)
            yield Footer()

    def on_mount(self) -> None:
        self.query_one("#routines-detail-scroll", VerticalScroll).focus()
        self._schedule("refresh")

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        # Decides which keys the row shows; each action still checks for itself.
        if action == "record":
            return self._inspection is not None
        if action == "control":
            return parameters[0] in self._controls()
        return True

    def _controls(self) -> frozenset[str]:
        if self._inspection is None:
            return frozenset()
        routine = self._inspection.routine
        controls = set()
        if routine.state is RoutineState.ACTIVE:
            controls |= {"pause", "run_now"}
        if routine.state in {RoutineState.PAUSED, RoutineState.NEEDS_ATTENTION}:
            controls.add("resume")
        if routine.state not in _ENDED:
            controls.add("disable")
            if routine.grants:
                controls.add("revoke_writes")
        return frozenset(controls)

    def action_close(self) -> None:
        if not self._busy:
            self.dismiss(None)

    def action_control(self, action: str) -> None:
        self._schedule(action)

    def action_record(self) -> None:
        if not self._busy and self._inspection is not None:
            self._exact = not self._exact
            self._show()

    def _schedule(self, action: str) -> None:
        if self._busy or (action != "refresh" and action not in self._controls()):
            return
        self._busy = True
        self.run_worker(
            self._handle(action),
            name=f"routines-{action}",
            group="routines-interaction",
            exclusive=True,
        )

    async def _handle(self, action: str) -> None:
        self._set_error("")
        controller = self.app.controller  # type: ignore[attr-defined]
        try:
            if action != "refresh":
                assert self._inspection is not None
                routine = self._inspection.routine
                title = safe_display(routine.title, fallback="this routine")
                accepted = await self.app._await_modal(  # type: ignore[attr-defined]
                    ConfirmScreen(
                        f"Make routine {title} ask before every write and action?"
                        if action == "revoke_writes"
                        else f"{action.replace('_', ' ').title()} routine {title}?"
                    )
                )
                if not accepted:
                    return
                await controller.control_routine(
                    self._routine_id,
                    expected_revision=routine.revision,
                    action=action,
                )
            self._inspection = await controller.inspect_routine(self._routine_id)
            if self._inspection is None:
                raise ValueError("This routine no longer exists.")
            self._show()
        except (ValueError, RuntimeError, OSError) as error:
            if self._inspection is None:
                self.query_one("#routines-title", Static).update("Routine")
            self._set_error(
                sanitize_terminal_text(
                    str(error),
                    maximum=512,
                    preserve_lines=False,
                    fallback="Routine action failed.",
                )
            )
        finally:
            self._busy = False
            self.refresh_bindings()

    def _show(self) -> None:
        inspection = self._inspection
        assert inspection is not None
        self.query_one("#routines-title", Static).update(
            Text(
                safe_display(inspection.routine.title, fallback="Routine", maximum=128),
                style="bold",
            )
        )
        self.query_one("#routines-detail", Static).update(
            render_routine_inspection(inspection)
            if self._exact
            else render_routine_details(inspection)
        )
        self.query_one("#routines-detail-scroll", VerticalScroll).scroll_home(
            animate=False
        )

    def _set_error(self, message: str) -> None:
        error = self.query_one("#routines-error", Static)
        error.update(message)
        error.set_class(bool(message), "-visible")


def render_routine_details(inspection: ScheduledRoutineInspection) -> str:
    """Readable lifecycle detail from the routine domain's current projection."""
    projection = routine_inspection_projection(inspection)
    routine = projection["routine"]
    assert isinstance(routine, dict)
    prompt = sanitize_terminal_text(
        routine["prompt"],
        maximum=1200,
        preserve_lines=True,
        fallback="(empty prompt)",
    )
    sources = routine["source_ids"]
    assert isinstance(sources, tuple)
    due = inspection.routine.next_due_at
    lines = [
        f"State: {routine['state']}",
        f"ID: {safe_display(routine['routine_id'], fallback='routine', maximum=256)}",
        "",
        "Schedule",
        safe_display(routine["schedule_text"], fallback="schedule", maximum=512),
        *(
            _check_lines(inspection.routine.schedule, inspection.routine.check)
            if isinstance(inspection.routine.schedule, EventSchedule)
            else ()
        ),
        ("Next run" if inspection.routine.check is None else "Next check")
        # The reader's own time, as the Work tab shows it.
        + ": "
        + ("none" if due is None else due.astimezone().strftime("%Y-%m-%d %H:%M")),
        "",
        "Instruction",
        prompt,
        "",
        "Sources: " + (f"{len(sources)} named" if sources else "all current sources"),
        f"Used: {routine['charged_tokens']} tokens · ${routine['charged_cost_usd']} · {routine['attempt_count']} attempts",
        "Each run uses the model set for routines in /model and normal run limits.",
        *_grant_lines(inspection),
        "",
        "Recent runs",
    ]
    occurrences = projection["recent_occurrences"]
    assert isinstance(occurrences, tuple)
    if not occurrences:
        lines.append("No runs yet.")
    for item in occurrences:
        assert isinstance(item, dict)
        failure = "" if item["failure_code"] is None else f" · {item['failure_code']}"
        lines.append(
            f"{item['scheduled_for']} · {item['disposition']}"
            f"{failure} · {len(item['delivery_ids'])} deliveries · "
            f"{len(item['effect_receipt_ids'])} effect receipts"
            + _started_by(inspection, item["occurrence_id"])
        )
    skips = routine["recent_skipped_slots"]
    assert isinstance(skips, tuple)
    if skips:
        lines += [
            "",
            f"Skipped times: {routine['missed_slots']} missed · "
            f"{routine['overlapped_slots']} overlapped a run",
            *(f"{item['scheduled_for']} · {item['kind']}" for item in skips),
        ]
    lines.append("\nx shows the full record: bindings, receipt IDs and delivery IDs.")
    return sanitize_terminal_text(
        "\n".join(lines),
        maximum=8000,
        preserve_lines=True,
        fallback="Routine details unavailable.",
    )


def _check_lines(
    schedule: EventSchedule, check: RoutineCheckState | None
) -> tuple[str, ...]:
    read = safe_display(
        canonical_json(schedule.arguments), fallback="no arguments", maximum=1200
    )
    last = "none yet"
    if check is not None and check.checked_at is not None:
        last = check.checked_at.isoformat() + (
            "" if check.failure_code is None else f" · {check.failure_code}"
        )
    return (f"Reads: {read}", f"Last check: {last}")


def _started_by(inspection: ScheduledRoutineInspection, occurrence_id: object) -> str:
    keys = [
        item.key
        for item in inspection.recent_events
        if item.occurrence_id == occurrence_id
    ]
    if not keys:
        return ""
    more = f" and {len(keys) - 3} more" if len(keys) > 3 else ""
    return (
        " · event "
        + ", ".join(safe_display(key, fallback="event", maximum=64) for key in keys[:3])
        + more
    )


def _grant_lines(inspection: ScheduledRoutineInspection) -> tuple[str, ...]:
    grants = inspection.routine.grants
    if not grants:
        return ("It asks before any write or action.",)
    return (
        "",
        "Without asking (w to revoke)",
        *(
            f"{safe_display(item.label, fallback='action', maximum=256)}: "
            + _grant_terms(item)
            + (
                " · asks: its permission changed"
                if item.label in inspection.lapsed_grants
                else ""
            )
            for item in grants
        ),
        "Any other write or action asks.",
    )


def conversation_permission_text(item: ConversationPermission) -> str:
    name = (
        item.grant.label
        if item.source is None
        else f"{item.source}, {item.grant.label}"
    )
    return (
        f"{safe_display(name, fallback='action', maximum=256)}: "
        + _grant_terms(item.grant)
        + (" · asks: its permission changed" if item.lapsed else "")
    )


def _grant_terms(grant: Grant) -> str:
    if isinstance(grant, TableWriteGrant):
        return ", ".join(grant.operations)
    return (
        ", ".join(
            (
                *(
                    f"{safe_display(name, fallback='argument')} always "
                    + safe_display(
                        value if isinstance(value, str) else canonical_json(value),
                        fallback="empty",
                    )
                    for name, value in grant.fixed.items()
                ),
                *(
                    f"{safe_display(name, fallback='argument')} may change"
                    for name in grant.may_change
                ),
            )
        )
        or "no arguments"
    )


def render_routine_inspection(inspection: ScheduledRoutineInspection) -> Text:
    """Expose the exact current projection only when the user requests it."""
    projection = routine_inspection_projection(inspection)
    exact = json.dumps(
        FrozenJsonObject.from_mapping(projection).to_dict(),
        ensure_ascii=True,
        indent=2,
        sort_keys=True,
    )
    return Text("Full record\n" + exact)


__all__ = [
    "RoutineScreen",
    "conversation_permission_text",
    "render_routine_details",
    "render_routine_inspection",
]
