"""Implement multiline message entry, limits, key handling, and completions."""

from __future__ import annotations

import re

from rich.cells import cell_len
from rich.text import Text
from textual import events
from textual.message import Message
from textual.reactive import reactive
from textual.widgets import OptionList, Static, TextArea
from textual.widgets.option_list import Option

from ..models import MAX_COMPOSER_CHARACTERS
from ..sanitization import sanitize_terminal_text


class ComposerSubmitted(Message):
    def __init__(self, text: str) -> None:
        super().__init__()
        self.text = text


class Composer(TextArea):
    """Enter submits, Ctrl-J inserts a newline, Escape-Escape clears."""

    BINDINGS = [
        ("enter", "submit", "Send"),
        ("ctrl+j", "newline", "Newline"),
        ("tab", "tab", "Complete"),
        ("escape", "escape", "Clear"),
        ("ctrl+d", "eof", "Exit"),
    ]

    can_focus = True
    completion_active = reactive(False, toggle_class="-completing")

    def __init__(self) -> None:
        super().__init__("", id="composer", language=None)
        self.compact = True
        self._escape_armed = False
        self.disabled_reason = ""
        # A run is working: Enter queues the next message and Escape stops the run.
        self.running = False

    def on_mount(self) -> None:
        self.tab_behavior = "indent"

    async def _on_key(self, event: events.Key) -> None:
        action = {
            "enter": self.action_submit,
            "ctrl+j": self.action_newline,
            "tab": self.action_tab,
            "escape": self.action_escape,
            "ctrl+d": self.action_eof,
        }.get(event.key)
        if action is not None:
            event.stop()
            event.prevent_default()
            action()
            return
        await super()._on_key(event)

    def watch_text(self, value: str) -> None:
        if len(value) > MAX_COMPOSER_CHARACTERS:
            self.load_text(value[:MAX_COMPOSER_CHARACTERS])
            self.post_message(ComposerLimitReached())

    def action_newline(self) -> None:
        if len(self.text) >= MAX_COMPOSER_CHARACTERS:
            self.post_message(ComposerLimitReached())
            return
        self.insert("\n")

    def action_submit(self) -> None:
        if self.disabled:
            return
        if self.completion_active:
            self.post_message(ComposerCompletionAccepted(run=True))
            return
        self.post_message(ComposerSubmitted(self.text))

    def action_tab(self) -> None:
        if self.disabled:
            return
        if self.completion_active:
            self.post_message(ComposerCompletionAccepted())
            return
        if len(self.text) >= MAX_COMPOSER_CHARACTERS:
            self.post_message(ComposerLimitReached())
            return
        self.insert("\t")

    def action_cursor_up(self, select: bool = False) -> None:
        if self.completion_active and not select:
            self.post_message(ComposerCompletionMoved(-1))
            return
        super().action_cursor_up(select)

    def action_cursor_down(self, select: bool = False) -> None:
        if self.completion_active and not select:
            self.post_message(ComposerCompletionMoved(1))
            return
        super().action_cursor_down(select)

    def action_escape(self) -> None:
        if self.completion_active:
            self._escape_armed = False
            self.post_message(ComposerCompletionDismissed())
            return
        if self.running:
            self.post_message(ComposerStopRequested())
            return
        if self._escape_armed:
            self.clear()
            self._escape_armed = False
            return
        self._escape_armed = True
        self.set_timer(0.8, self._clear_escape)

    def _clear_escape(self) -> None:
        self._escape_armed = False

    def action_eof(self) -> None:
        if self.text.strip():
            return
        self.post_message(ComposerExitRequested())

    def set_submitting(self, submitting: bool) -> None:
        self.running = submitting
        if submitting:
            self.completion_active = False

    def consume(self) -> str:
        text = self.text
        self.clear()
        return text


class ComposerLimitReached(Message):
    pass


class ComposerExitRequested(Message):
    pass


class ComposerStopRequested(Message):
    """Escape, while a run is working."""


class ComposerCompletionAccepted(Message):
    """Tab completes the highlighted row; Enter also runs it when it is whole."""

    def __init__(self, *, run: bool = False) -> None:
        super().__init__()
        self.run = run


class ComposerCompletionDismissed(Message):
    pass


class ComposerCompletionMoved(Message):
    def __init__(self, delta: int) -> None:
        super().__init__()
        self.delta = -1 if delta < 0 else 1


def _completion_row(shown: str, description: str) -> tuple[str, str]:
    """Split one completion into its name and its description, safe to display."""

    if shown.startswith("/"):
        # An argument hint reads as part of the description, not of the name.
        name, *hint = re.split(r" (?=[<\[])", shown, maxsplit=1)
        shown, description = name, " — ".join((*hint, description))
    return (
        sanitize_terminal_text(
            shown, maximum=160, preserve_lines=False, fallback="command"
        ),
        sanitize_terminal_text(
            description, maximum=320, preserve_lines=False, fallback=""
        ),
    )


class CompletionPopup(Static):
    """Contextual slash, skill, and source completions."""

    MAX_MATCHES = 100
    # Matches the list's max-height in daita.tcss.
    VISIBLE_ROWS = 5
    MAX_NAME_WIDTH = 32

    matches: reactive[tuple[tuple[str, str, str], ...]] = reactive(())

    def compose(self):
        yield Static(id="completion-title", markup=False)
        yield OptionList(id="completion-list")

    def update_matches(
        self, matches: tuple[tuple[str, str, str], ...], typed: str = ""
    ) -> None:
        listing = self.query_one(OptionList)
        listing.clear_options()
        self.matches = matches[: self.MAX_MATCHES]
        kind = "sources" if typed.startswith("@") else "commands"
        word = sanitize_terminal_text(
            typed[1:], maximum=48, preserve_lines=False, fallback=""
        )
        self._title = f"{kind} matching “{word}”" if word else kind
        self._rows = [_completion_row(*match[1:]) for match in self.matches]
        self._name_width = min(
            self.MAX_NAME_WIDTH,
            max((cell_len(name) for name, _description in self._rows), default=0),
        )
        listing.add_options(
            Option(self._row_label(index), id=f"completion-{index}")
            for index in range(len(self.matches))
        )
        self.display = bool(self.matches)
        if self.matches:
            self._highlight(0)

    def dismiss(self) -> None:
        self.update_matches(())

    def move_highlight(self, delta: int) -> None:
        if self.matches:
            current = self.query_one(OptionList).highlighted or 0
            self._highlight((current + delta) % len(self.matches))

    def _highlight(self, index: int) -> None:
        listing = self.query_one(OptionList)
        previous = listing.highlighted
        if previous is not None:
            listing.replace_option_prompt_at_index(previous, self._row_label(previous))
        listing.replace_option_prompt_at_index(
            index, self._row_label(index, selected=True)
        )
        listing.highlighted = index
        # Keep the selection mid-list, so the rows move and the marker stays put.
        listing.scroll_to(
            y=index - listing.size.height // 2, animate=False, immediate=True
        )
        count = len(self.matches)
        self.query_one("#completion-title", Static).update(
            f"{self._title} · {count}"
            # Past what the list shows at once, say where the selection is.
            if count <= self.VISIBLE_ROWS
            else f"{self._title} · {index + 1} of {count}"
        )

    def _row_label(self, index: int, *, selected: bool = False) -> Text:
        name, description = self._rows[index]
        column = Text(name)
        column.truncate(self._name_width, overflow="ellipsis", pad=True)
        return Text.assemble(
            "→ " if selected else "  ",
            column,
            "  ",
            (description, "" if selected else "dim"),
            style="bold" if selected else "",
        )

    def insertion_at(self, index: int) -> str | None:
        if not 0 <= index < len(self.matches):
            return None
        return self.matches[index][0]

    def selected_insertion(self) -> str | None:
        listing = self.query_one(OptionList)
        if listing.highlighted is None:
            return None
        return self.insertion_at(listing.highlighted)
