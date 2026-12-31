"""Show one background job: checklist, sub-runs, question, answer."""

from __future__ import annotations

from typing import ClassVar

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Footer, Input, Markdown, Static

from daita.jobs import ChecklistStatus, DelegationState, Job, JobState

from ..sanitization import safe_display, sanitize_markdown, sanitize_terminal_text
from .confirm import ConfirmScreen

_LIVE = frozenset({JobState.RUNNING, JobState.WAITING_FOR_YOU})
_LIMIT_FAILURES = frozenset({"job_run_limit_reached", "job_token_limit_reached"})
_ITEM_MARKS = {
    ChecklistStatus.PENDING: "[ ]",
    ChecklistStatus.IN_PROGRESS: "[~]",
    ChecklistStatus.DONE: "[x]",
    ChecklistStatus.CANCELLED: "[-]",
}


class JobScreen(ModalScreen[None]):
    """One background job: its result or progress; answer it or cancel it."""

    # Plain letters stay free for the answer box, so these are not priority keys.
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter", "answer", "Answer"),
        Binding("c", "cancel_job", "Cancel job"),
        Binding("r", "refresh", "Refresh"),
        Binding("escape", "close", "Back", priority=True),
    ]

    def __init__(self, job_id: str) -> None:
        super().__init__()
        self._job_id = job_id
        self._job: Job | None = None
        self._busy = False

    def compose(self) -> ComposeResult:
        with Vertical(id="jobs-manager", classes="item-view"):
            yield Static("", id="jobs-notice", markup=False)
            with VerticalScroll(id="jobs-detail-scroll"):
                # A finished job's result comes first, rendered like a chat answer.
                yield Markdown("", id="jobs-result")
                yield Static("Loading…", id="jobs-detail", markup=False)
            yield Input(placeholder="Answer the job's question", id="jobs-answer")
            yield Static("", id="jobs-error", markup=False)
            yield Footer()

    def on_mount(self) -> None:
        self.query_one("#jobs-detail-scroll", VerticalScroll).focus()
        self._update_actions()
        self._schedule("refresh")

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        # Decides which keys the row shows. While an answer is typed its
        # letters are text, so the letter keys are not offered.
        typing = self.query_one("#jobs-answer", Input).has_focus
        if action == "answer":
            return self._answerable() and not typing
        if action in {"cancel_job", "refresh"}:
            live = self._job is not None and self._job.state in _LIVE
            return live and not typing
        return True

    def _answerable(self) -> bool:
        job = self._job
        return job is not None and (
            job.state is JobState.WAITING_FOR_YOU
            or (job.state is JobState.FAILED and job.failure_code in _LIMIT_FAILURES)
        )

    def action_answer(self) -> None:
        self.query_one("#jobs-answer", Input).focus()

    def action_close(self) -> None:
        if not self._busy:
            self.dismiss(None)

    def action_refresh(self) -> None:
        self._schedule("refresh")

    def action_cancel_job(self) -> None:
        self._schedule("cancel")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self._schedule("send")

    def _schedule(self, action: str) -> None:
        if not self._busy:
            self.run_worker(
                self._handle(action),
                name=f"jobs-{action}",
                group="jobs-interaction",
                exclusive=True,
            )

    async def _handle(self, action: str) -> None:
        self._set_busy(True)
        self.query_one("#jobs-error", Static).update("")
        controller = self.app.controller  # type: ignore[attr-defined]
        try:
            job = self._job
            if action == "send":
                answer = self.query_one("#jobs-answer", Input)
                if job is None or not answer.value.strip():
                    raise ValueError("Type an answer first.")
                await controller.answer_job(job.job_id, answer.value)
                answer.value = ""
                self._notice("Answered; the job continues.")
            elif action == "cancel":
                if job is None or job.state not in _LIVE:
                    raise ValueError("Only a running or waiting job can be cancelled.")
                accepted = await self.app._await_modal(  # type: ignore[attr-defined]
                    ConfirmScreen(
                        "Cancel this job?\n"
                        + safe_display(job.objective, fallback="job", maximum=128)
                        + "\n\nIts runs stop now; this cannot be undone."
                    )
                )
                if not accepted:
                    return
                await controller.cancel_job(job.job_id)
                self._notice("Job cancelled.")
            self._job = await controller.inspect_job(self._job_id)
            if self._job is None:
                raise ValueError("This job no longer exists.")
            self._show()
        except (ValueError, RuntimeError, OSError) as error:
            if self._job is None:
                self.query_one("#jobs-detail", Static).update("")
            self.query_one("#jobs-error", Static).update(
                sanitize_terminal_text(
                    str(error),
                    maximum=512,
                    preserve_lines=False,
                    fallback="Job action failed.",
                )
            )
        finally:
            if self.is_mounted:
                self._set_busy(False)

    def _notice(self, text: str) -> None:
        self.query_one("#jobs-notice", Static).update(text)

    def _show(self) -> None:
        job = self._job
        assert job is not None
        result = self.query_one("#jobs-result", Markdown)
        result.display = bool(job.final_summary)
        result.update(sanitize_markdown(job.final_summary or ""))
        self.query_one("#jobs-detail", Static).update(render_job(job))

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._update_actions()

    def _update_actions(self) -> None:
        if not self.is_mounted:
            return
        answer = self.query_one("#jobs-answer", Input)
        if answer.has_focus and not self._answerable():
            self.query_one("#jobs-detail-scroll", VerticalScroll).focus()
        answer.display = self._answerable()
        # Lines with nothing to say take no rows from the result.
        for line_id in ("#jobs-notice", "#jobs-error"):
            line = self.query_one(line_id, Static)
            line.display = bool(str(line.content))
        self.refresh_bindings()


def _clean(value: str, maximum: int, *, lines: bool = False) -> str:
    return sanitize_terminal_text(
        value, maximum=maximum, preserve_lines=lines, fallback=""
    )


def render_job(job: Job) -> str:
    """One job for the terminal; every model-written value is sanitized."""

    done, total = job.progress
    # The objective's first line is its title; later lines carry hand-off context.
    title, _, brief = job.objective.partition("\n")
    lines = [
        _clean(title, 300),
        f"State: {job.state.value.replace('_', ' ')}"
        + (f" ({_clean(job.failure_code, 128)})" if job.failure_code else "")
        + f"  ·  {done} of {total} done  ·  run {job.run_count} of {job.run_limit}",
        f"Updated: {job.updated_at.astimezone().strftime('%Y-%m-%d %H:%M')}",
    ]
    if job.question:
        lines += ["", "Question for you:", _clean(job.question, 2_000, lines=True)]
    elif job.state is JobState.FAILED and job.failure_code in _LIMIT_FAILURES:
        lines += ["", "The job reached its limits. Answer to raise them and continue."]
    if job.checklist:
        lines += ["", "Checklist:"]
        for item in job.checklist:
            after = f"  (after {', '.join(item.after)})" if item.after else ""
            lines.append(
                f"  {_ITEM_MARKS[item.status]} {_clean(item.title, 200)}"
                f"{_clean(after, 300)}"
            )
    if job.delegations:
        lines += ["", "Sub-runs:"]
        for delegation in job.delegations[-12:]:
            mark = "…" if delegation.state is DelegationState.RUNNING else "·"
            lines.append(
                f"  {mark} {delegation.state.value}: {_clean(delegation.goal, 200)}"
            )
            if delegation.summary:
                lines.append("    " + _clean(delegation.summary, 400))
    if job.answers:
        lines += ["", "Your answers:"]
        lines += ["  " + _clean(answer.text, 400) for answer in job.answers[-5:]]
    if brief.strip():
        lines += ["", "Brief:", _clean(brief.strip(), 2_000, lines=True)]
    return "\n".join(lines)


__all__ = ["JobScreen", "render_job"]
