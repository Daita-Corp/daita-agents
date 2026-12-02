"""Display once-only side-effect approvals and return the user's exact decision."""

from __future__ import annotations

import asyncio

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Input, Label, Static

from daita import ApprovalDecision, ApprovalRequest, SecretApproval

from ..models import MIN_APPROVAL_ROWS
from ..projection import approval_review_document
from ..sanitization import sanitize_terminal_text

Answer = ApprovalDecision | SecretApproval


class ApprovalPanel(Vertical):
    """One transient inline review; None means interrupted, never denial."""

    BINDINGS = [
        Binding("y", "approve", "Approve once", show=True),
        Binding("n", "deny", "Deny", show=True),
        Binding("escape", "cancel", "Cancel", show=True),
    ]

    def __init__(self) -> None:
        super().__init__(id="approval-inline")
        self._future: asyncio.Future[Answer | None] | None = None
        self._reviewable = False
        self._asks_secret = False

    def compose(self) -> ComposeResult:
        yield Label("Approval required", id="approval-inline-title", markup=False)
        with VerticalScroll(id="approval-inline-document"):
            yield Static("", id="approval-inline-text", markup=False)
        yield Label(
            "This change cannot be reviewed here. Approval is unavailable.",
            id="approval-inline-unreviewable",
            markup=False,
        )
        # Only for a request that needs a secret; the value never leaves this card
        # except as the approval itself.
        yield Input(password=True, id="approval-inline-secret")
        with Horizontal(id="approval-inline-actions"):
            yield Button("Y  Approve once", id="approval-inline-yes")
            yield Button("N  Deny", id="approval-inline-no")
            yield Button("Close", id="approval-inline-close")

    def on_mount(self) -> None:
        self.display = False

    @property
    def active(self) -> bool:
        return self._future is not None and not self._future.done()

    async def request(self, request: ApprovalRequest) -> Answer | None:
        if self.active:
            raise RuntimeError("another approval is already awaiting review")
        if self.app.size.height < MIN_APPROVAL_ROWS:
            return None

        rendered = request.render_arguments_for_review()
        document, self._reviewable = approval_review_document(
            tool_name=request.tool_name,
            capability_id=request.capability_id,
            arguments_text=rendered,
            reason=request.reason,
            requester=request.requester,
        )
        self.query_one("#approval-inline-text", Static).update(
            self._document_text(document)
        )
        self.query_one("#approval-inline-unreviewable", Label).display = (
            not self._reviewable
        )
        self.query_one("#approval-inline-yes", Button).display = self._reviewable
        self.query_one("#approval-inline-no", Button).display = self._reviewable
        self.query_one("#approval-inline-close", Button).display = not self._reviewable
        for button in self.query(Button):
            button.disabled = False
        secret = self.query_one("#approval-inline-secret", Input)
        self._asks_secret = self._reviewable and request.secret_label is not None
        secret.value = ""
        secret.disabled = False
        secret.placeholder = sanitize_terminal_text(
            request.secret_label or "",
            maximum=200,
            preserve_lines=False,
            fallback="Secret",
        )
        secret.display = self._asks_secret

        future: asyncio.Future[Answer | None] = (
            asyncio.get_running_loop().create_future()
        )
        self._future = future
        self.display = True
        target = (
            secret
            if self._asks_secret
            else self.query_one(
                "#approval-inline-no" if self._reviewable else "#approval-inline-close",
                Button,
            )
        )
        self.call_after_refresh(target.focus)
        try:
            return await future
        finally:
            secret.value = ""
            if self._future is future:
                self._future = None
                self.display = False

    def on_resize(self) -> None:
        if self.active and self.app.size.height < MIN_APPROVAL_ROWS:
            self._decide(None)

    def on_unmount(self) -> None:
        self._decide(None)

    def action_approve(self) -> None:
        if not self._reviewable:
            return
        if not self._asks_secret:
            self._decide(ApprovalDecision.APPROVE)
            return
        secret = self.query_one("#approval-inline-secret", Input)
        if not secret.value.strip():
            secret.focus()
            return
        self._decide(SecretApproval(secret.value))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "approval-inline-secret":
            event.stop()
            self.action_approve()

    def action_deny(self) -> None:
        if self._reviewable:
            self._decide(ApprovalDecision.DENY)

    def action_cancel(self) -> None:
        self._decide(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "approval-inline-yes":
            self.action_approve()
        elif event.button.id == "approval-inline-no":
            self.action_deny()
        else:
            self.action_cancel()

    def _decide(self, decision: Answer | None) -> None:
        future = self._future
        if future is None or future.done():
            return
        if decision is not None and not self._reviewable:
            return
        for button in self.query(Button):
            button.disabled = True
        self.query_one("#approval-inline-secret", Input).disabled = True
        future.set_result(decision)

    def _document_text(self, document: str | None) -> str:
        if document is None:
            return "Approval unavailable: exact arguments exceed the review bound."
        return sanitize_terminal_text(
            document,
            maximum=len(document) + 1,
            preserve_lines=True,
            fallback="unreviewable",
        )
