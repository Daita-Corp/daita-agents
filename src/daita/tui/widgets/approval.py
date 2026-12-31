"""Display once-only side-effect approvals and return the user's exact decision."""

from __future__ import annotations

import asyncio
import textwrap
from collections.abc import Mapping

from rich.segment import Segment
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.strip import Strip
from textual.widget import Widget
from textual.widgets import Button, Input, Label, SelectionList, Static

from daita import AlwaysAllow, ApprovalDecision, ApprovalRequest, SecretApproval
from daita._json import canonical_json

from ..models import MIN_APPROVAL_ROWS
from ..projection import approval_headline, approval_review_document, safe_part
from ..sanitization import sanitize_terminal_text

Answer = ApprovalDecision | AlwaysAllow | SecretApproval
# A routine's or job's card takes the keyboard of an idle chat only after this
# long with nothing typed, so a key meant for a message never answers it.
KEYS_AFTER_SECONDS = 0.5
# The widest line of a review: long text is easier to read in a column than edge to edge.
_MEASURE = 100
# A longer text value shows this many lines until the person opens it.
_FOLD = 4


class _ArgumentList(SelectionList[str]):
    """An action's arguments; a mark lets later calls change that one."""

    # Space marks, as in every list; Enter must answer instead of marking too.
    BINDINGS = [Binding("enter", "allow", "Allow", show=False)]

    def action_allow(self) -> None:
        self.screen.query_one(ApprovalPanel).confirm_always_allow()

    def render_line(self, y: int) -> Strip:
        # Textual draws the same X on every row and tells marks apart by colour.
        strip = super().render_line(y)
        row = self.scroll_offset.y + y
        if (
            row >= self.option_count
            or self.get_option_at_index(row).value in self.selected
        ):
            return strip
        left, mark, *rest = strip
        return Strip([left, Segment(" ", mark.style), *rest], strip.cell_length)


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
        Binding("e", "expand", "Show all", show=True),
    ]

    def __init__(self) -> None:
        super().__init__(id="approval-inline")
        self._future: asyncio.Future[Answer | None] | None = None
        self._reviewable = False
        self._asks_secret = False
        self._offers_always = False
        # An action's arguments, and whether the person is marking them now.
        self._arguments: tuple[str, ...] = ()
        self._shown_arguments: tuple[tuple[str, str], ...] = ()
        self._choosing = False
        self._background = False
        self._key = ("", "")
        self._document: str | None = None
        # Long text is cut to its first lines until the person opens it.
        self._folded = False
        self._expanded = False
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
        yield Label(
            "Space marks what later calls may change. The rest must stay exactly the "
            "same.",
            id="approval-inline-choose",
        )
        yield _ArgumentList(id="approval-inline-arguments")
        # Only for a request that needs a secret; the value never leaves this card
        # except as the approval itself.
        yield Input(password=True, id="approval-inline-secret")
        with Horizontal(id="approval-inline-actions"):
            yield Button("y approve once", id="approval-inline-yes", compact=True)
            # Deny before the long always-allow label, so a narrow window keeps it.
            yield Button("n deny", id="approval-inline-no", compact=True)
            yield Button("a always allow", id="approval-inline-always", compact=True)
            yield Button("enter allow", id="approval-inline-allow", compact=True)
            yield Button("esc back", id="approval-inline-back", compact=True)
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
        if self._choosing and action in ("approve", "deny", "always_allow"):
            return False
        if action == "expand":
            return self._folded and not self._choosing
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
        rendered = request.render_arguments_for_review()
        # The card leads with what is asked; who asked follows for a routine.
        headline = approval_headline(rendered, request.capability_id, request.tool_name)
        self.query_one("#approval-inline-title", Label).update(
            headline or "Approval needed"
            if request.requester is None
            else sanitize_terminal_text(
                request.requester,
                maximum=256,
                preserve_lines=False,
                fallback="A routine",
            )
            + " needs your approval"
        )

        # The title already names who asked.
        document, self._reviewable = approval_review_document(
            tool_name=request.tool_name,
            capability_id=request.capability_id,
            arguments_text=rendered,
            reason=request.reason,
            always_allow=request.always_allow,
            always_allow_scope=request.always_allow_scope,
            name_tool=not headline,
        )
        self.query_one("#approval-inline-always", Button).label = (
            "a always allow"
            # A background card's row also has to fit how to reach it.
            if self._background or request.always_allow_scope == "routine"
            else "a always allow in this conversation"
        )
        self._offers_always = self._reviewable and request.always_allow is not None
        self._arguments = request.always_allow_arguments
        self._list_arguments(request)
        if headline and self._background and document is not None:
            document = headline + "\n" + document
        self._document = document
        self._expanded = False
        self._show_document()
        self.query_one("#approval-inline-unreviewable", Label).display = (
            not self._reviewable
        )
        self._show_choosing(False)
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

    def _list_arguments(self, request: ApprovalRequest) -> None:
        listing = self.query_one(_ArgumentList)
        listing.clear_options()
        values = request.arguments.get("arguments")
        self._shown_arguments = tuple(
            (
                safe_part(name, "argument"),
                safe_part(
                    value if isinstance(value, str) else canonical_json(value), "empty"
                ),
            )
            for name in self._arguments
            for value in (values.get(name) if isinstance(values, Mapping) else None,)
        )
        listing.add_options(
            (self._argument_row(index, False), str(index))
            for index in range(len(self._arguments))
        )
        self._show_allowed()

    def _show_allowed(self) -> None:
        """Say on the button what Enter would allow."""

        marked = self.query_one(_ArgumentList).selected
        if not marked:
            allowed = "only this exact call"
        elif len(marked) > 1:
            allowed = f"· {len(marked)} values may change"
        else:
            name = self._shown_arguments[int(marked[0])][0]
            allowed = f"· {name if len(name) <= 24 else '1 value'} may change"
        self.query_one("#approval-inline-allow", Button).label = Content(
            f"enter allow {allowed}"
        )

    def _argument_row(self, index: int, may_change: bool) -> Content:
        # In words: a permission never hangs on the colour of a mark.
        name, value = self._shown_arguments[index]
        return Content(
            f"{name}: may change (now {value})"
            if may_change
            else f"{name}: always {value}"
        )

    def on_selection_list_selection_toggled(
        self, event: SelectionList.SelectionToggled[str]
    ) -> None:
        event.stop()
        index = event.selection_index
        event.selection_list.replace_option_prompt_at_index(
            index,
            self._argument_row(
                index, event.selection.value in event.selection_list.selected
            ),
        )
        self._show_allowed()

    def _show_choosing(self, choosing: bool) -> None:
        """Show the card, or the list of arguments that takes its place."""

        self._choosing = choosing
        for name, shown in (
            ("choose", choosing),
            ("arguments", choosing),
            ("allow", choosing),
            ("back", choosing),
            ("document", not choosing),
            ("yes", self._reviewable and not choosing),
            ("no", self._reviewable and not choosing),
            ("always", self._offers_always and not choosing),
            ("later", self._background and self._reviewable and not choosing),
            ("close", not self._reviewable),
        ):
            self.query_one(f"#approval-inline-{name}").display = shown
        self.call_after_refresh(self._fit_details)

    def review(self) -> bool:
        """Move to the open card; False when the window is too short to read it."""

        if not self.active or not self.display:
            return False
        if self._choosing:
            self.query_one(_ArgumentList).focus()
        elif self._asks_secret:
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
        self.call_after_refresh(self._fit_details)

    def on_resize(self) -> None:
        self._show_document()
        # The first fit can run before the card is laid out; this one cannot.
        self._fit_details()

    def _show_document(self) -> None:
        """Wrap the review at a readable width and cut long text to its first lines.

        Only a value's text is cut, never the card's own lines or a list of values,
        and what is cut is one key away.
        """

        # The card's own width less the text's padding and a scrollbar; before the
        # card is laid out, the window's.
        room = (self.size.width or self.app.size.width - 6) - 4
        width = max(24, min(_MEASURE, room))
        rows: list[str] = []
        # The value being read: its rows, how many to keep, where its text starts,
        # and for text of several lines the indent those lines have at least.
        value: list[str] = []
        keep, pad, block = _FOLD, "", -1
        folded = False

        def close() -> None:
            nonlocal folded
            hidden = len(value) - keep
            if hidden > 1 and pad and not self._expanded:
                rows.extend(value[:keep])
                rows.append(f"{pad}… {hidden} more lines · e shows all")
                folded = True
            else:
                rows.extend(value)
            value.clear()

        for line in self._document_text(self._document).split("\n"):
            indent = len(line) - len(line.lstrip(" "))
            if not (0 <= block and (indent >= block or not line.strip())):
                close()
                # Text of several lines: its label ends in a bar, its lines sit deeper.
                block = indent + 4 if indent and line.endswith(" |") else -1
                keep = _FOLD + (block >= 0)
                pad = " " * (block if block >= 0 else indent + 2) if indent else ""
            # A long value stays inside its field: it never wraps back to the edge,
            # where the card's own lines sit and it could read as one of them.
            # shortcut: counts characters, not cells; wide scripts may wrap once more.
            value += textwrap.wrap(
                line,
                width,
                subsequent_indent=" " * (indent + 2) if indent else "",
                replace_whitespace=False,
            ) or [""]
        close()
        if folded != self._folded:
            self._folded = folded
            self.refresh_bindings()
        text = self.query_one("#approval-inline-text", Static)
        wrapped = "\n".join(rows)
        if str(text.content) != wrapped:
            text.update(wrapped)

    def _fit_details(self) -> None:
        """Cap the details at the rows left over, so the answer keys stay in view."""

        pane = self.parent
        if not self.display or not isinstance(pane, Widget):
            return
        details = self.query_one(
            "#approval-inline-arguments"
            if self._choosing
            else "#approval-inline-document"
        )
        rest = (
            self.outer_size.height
            + self.styles.margin.height
            - details.outer_size.height
        )
        below = sum(
            widget.outer_size.height
            for widget in pane.children[pane.children.index(self) + 1 :]
            if widget.display
        )
        # The conversation above the card never takes less than one row.
        room = pane.size.height - 1 - below - rest
        # A routine's or job's card leaves the conversation it interrupts in view.
        details.styles.max_height = max(1, min(room, 11) if self._background else room)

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

    def action_expand(self) -> None:
        self._expanded = True
        self._show_document()
        self.call_after_refresh(self._fit_details)

    def action_deny(self) -> None:
        if self._reviewable:
            self._decide(ApprovalDecision.DENY)

    def action_always_allow(self) -> None:
        if not self._offers_always:
            return
        if not self._arguments:
            self._decide(ApprovalDecision.ALWAYS_ALLOW)
            return
        listing = self.query_one(_ArgumentList)
        listing.display = True
        listing.highlighted = 0
        # Before the focused button goes, so the keyboard never leaves the card.
        listing.focus()
        self._show_choosing(True)

    def confirm_always_allow(self) -> None:
        if self._choosing:
            marked = {int(item) for item in self.query_one(_ArgumentList).selected}
            self._decide(
                AlwaysAllow(
                    tuple(
                        name
                        for index, name in enumerate(self._arguments)
                        if index in marked
                    )
                )
            )

    def _back(self) -> None:
        self.query_one("#approval-inline-no", Button).display = True
        self.query_one("#approval-inline-no", Button).focus()
        self._show_choosing(False)

    def action_cancel(self) -> None:
        if self._choosing:
            self._back()
        else:
            self._decide(None)

    def action_later(self) -> None:
        if self._choosing:
            self._back()
            return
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
        elif event.button.id == "approval-inline-allow":
            self.confirm_always_allow()
        elif event.button.id == "approval-inline-back":
            self._back()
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
