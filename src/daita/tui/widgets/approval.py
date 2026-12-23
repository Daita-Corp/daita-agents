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
# A routine's or job's card takes the keyboard of an idle chat only after this
# long with nothing typed, so a key meant for a message never answers it.
KEYS_AFTER_SECONDS = 0.5


class ApprovalPanel(Vertical):
    """One transient inline review; None means put aside, never denial.

    A card a routine or job raised (``background``) opens while the person may be
    typing, so it never takes focus itself: the chat screen moves to it once
    nobody is typing, and a card put aside with Esc waits for F2 or a click.
    """

    BINDINGS = [
        Binding("y", "approve", "Approve once", show=True),
        Binding("n", "deny", "Deny", show=True),
        Binding("a", "always_allow", "Always allow", show=True),
        Binding("escape", "later", "Later", show=True),
        Binding("escape", "cancel", "Cancel", show=True),
    ]

    def __init__(self) -> None:
        super().__init__(id="approval-inline")
        self._future: asyncio.Future[Answer | None] | None = None
        self._reviewable = False
        self._asks_secret = False
        self._offers_always = False
        self._background = False
        self._key = ("", "")
        # Cards put aside with Esc; they no longer take the keyboard by themselves.
        self._later: set[tuple[str, str]] = set()

    def compose(self) -> ComposeResult:
        yield Label("Approval needed", id="approval-inline-title", markup=False)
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
            yield Button("y approve once", id="approval-inline-yes", compact=True)
            yield Button("n deny", id="approval-inline-no", compact=True)
            yield Button("a always allow", id="approval-inline-always", compact=True)
            yield Button("esc later", id="approval-inline-later", compact=True)
            yield Button("close", id="approval-inline-close", compact=True)
            yield Label(
                "keys go to your message · F2 to answer",
                id="approval-inline-hint",
                markup=False,
            )

    def on_mount(self) -> None:
        self.display = False

    @property
    def active(self) -> bool:
        return self._future is not None and not self._future.done()

    @property
    def background(self) -> bool:
        """An open card the person has not necessarily seen yet."""

        return self.active and self._background

    @property
    def put_aside(self) -> bool:
        """A background card the person put aside with Esc."""

        return self.background and self._key in self._later

    @property
    def blocking(self) -> bool:
        """An open card of this chat's own run, which holds the keyboard."""

        return self.active and not self._background

    def allow_focus_children(self) -> bool:
        # Disabling the message box moves focus to the nearest widget; that must
        # never be a card the person did not choose.
        return not self._background or self.has_focus_within

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action in ("later", "cancel"):
            return self._background == (action == "later")
        if action == "always_allow":
            return self._offers_always
        return super().check_action(action, parameters)

    async def request(self, request: ApprovalRequest) -> Answer | None:
        if self.active:
            raise RuntimeError("another approval is already awaiting review")
        self._background = request.requester is not None
        self._key = (request.run_id, request.call_id)
        if not self._background and not self._fits:
            return None
        self.query_one("#approval-inline-title", Label).update(
            "Approval needed"
            if request.requester is None
            else sanitize_terminal_text(
                request.requester,
                maximum=256,
                preserve_lines=False,
                fallback="A routine",
            )
            + " needs your approval"
        )

        rendered = request.render_arguments_for_review()
        # The title already names who asked.
        document, self._reviewable = approval_review_document(
            tool_name=request.tool_name,
            capability_id=request.capability_id,
            arguments_text=rendered,
            reason=request.reason,
            always_allow=request.always_allow,
        )
        self._offers_always = self._reviewable and request.always_allow is not None
        self.query_one("#approval-inline-text", Static).update(
            self._document_text(document)
        )
        self.query_one("#approval-inline-unreviewable", Label).display = (
            not self._reviewable
        )
        self.query_one("#approval-inline-yes", Button).display = self._reviewable
        self.query_one("#approval-inline-no", Button).display = self._reviewable
        self.query_one("#approval-inline-always", Button).display = self._offers_always
        self.query_one("#approval-inline-later", Button).display = (
            self._background and self._reviewable
        )
        self.query_one("#approval-inline-close", Button).display = not self._reviewable
        self._show_hint()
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
        self.display = self._fits
        if not self._background:
            self.call_after_refresh(self.review)
        try:
            return await future
        finally:
            secret.value = ""
            if self._future is future:
                self._future = None
                self.display = False

    def review(self) -> bool:
        """Move to the open card; False when the window is too short to read it."""

        if not self.active or not self.display:
            return False
        if self._asks_secret:
            self.query_one("#approval-inline-secret", Input).focus()
        else:
            self.query_one(
                "#approval-inline-no" if self._reviewable else "#approval-inline-close",
                Button,
            ).focus()
        return True

    def on_descendant_focus(self) -> None:
        self._show_hint()

    def on_descendant_blur(self) -> None:
        self.call_after_refresh(self._show_hint)

    def _show_hint(self) -> None:
        self.query_one("#approval-inline-hint", Label).display = (
            self._background and not self.has_focus_within
        )

    @property
    def _fits(self) -> bool:
        return self.app.size.height >= MIN_APPROVAL_ROWS

    def fit_window(self) -> None:
        """In a window too short to review, hide a background card and end others."""

        if self.background:
            self.display = self._fits
        elif self.active and not self._fits:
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

    def action_always_allow(self) -> None:
        if self._offers_always:
            self._decide(ApprovalDecision.ALWAYS_ALLOW)

    def action_cancel(self) -> None:
        self._decide(None)

    def action_later(self) -> None:
        self._later.add(self._key)
        self._decide(None)

    def give_way(self) -> None:
        """Make room for the chat's own card; this one comes back unchanged."""

        self._decide(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "approval-inline-yes":
            self.action_approve()
        elif event.button.id == "approval-inline-no":
            self.action_deny()
        elif event.button.id == "approval-inline-always":
            self.action_always_allow()
        elif event.button.id == "approval-inline-later":
            self.action_later()
        elif self._future is not None:
            self._later.discard(self._key)
            # Nobody can answer this card here, so closing it ends the question.
            self._future.cancel()

    def _decide(self, decision: Answer | None) -> None:
        future = self._future
        if future is None or future.done():
            return
        if decision is not None and not self._reviewable:
            return
        if decision is not None:
            self._later.discard(self._key)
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
