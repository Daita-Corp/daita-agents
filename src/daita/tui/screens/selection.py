"""Provide a searchable picker for agent, model, source, and permission choices."""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Footer, Input, Label, OptionList
from textual.widgets.option_list import Option

from ..models import PickerOption
from ..sanitization import sanitize_terminal_text


class SelectionScreen(ModalScreen[tuple[str, ...] | None]):
    """Filterable single or multi-select picker. None means cancelled."""

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", show=True),
        Binding("enter", "confirm", "Confirm", show=True),
        Binding("space", "toggle_selected", "Toggle", show=False),
        Binding("up", "move(-1)", "Up", show=False),
        Binding("down", "move(1)", "Down", show=False),
    ]

    def __init__(
        self,
        *,
        title: str,
        options: tuple[PickerOption, ...],
        multi: bool = False,
        allow_select_all: bool = False,
        allow_empty: bool = False,
        initial_selected: tuple[str, ...] = (),
        secondary_action: PickerOption | None = None,
        tertiary_action: PickerOption | None = None,
        initial_error: str = "",
        show_confirm_action: bool = True,
    ) -> None:
        super().__init__()
        self._title = title
        self._options = options
        self._multi = multi
        self._allow_select_all = allow_select_all
        self._allow_empty = allow_empty
        identities = {option.identity for option in options}
        if secondary_action is not None and secondary_action.identity in identities:
            raise ValueError(
                "secondary action identity must differ from picker options"
            )
        if tertiary_action is not None and tertiary_action.identity in identities:
            raise ValueError("tertiary action identity must differ from picker options")
        if (
            secondary_action is not None
            and tertiary_action is not None
            and secondary_action.identity == tertiary_action.identity
        ):
            raise ValueError("picker action identities must be distinct")
        if multi and not show_confirm_action:
            raise ValueError("multi-select picker requires a confirm action")
        if not multi and initial_selected:
            raise ValueError("initial selection requires a multi-select picker")
        if not set(initial_selected) <= identities:
            raise ValueError("initial selection must contain known option identities")
        self._selected: set[str] = set(initial_selected)
        self._visible: tuple[PickerOption, ...] = options
        self._secondary_action = secondary_action
        self._tertiary_action = tertiary_action
        self._initial_error = initial_error
        self._show_confirm_action = show_confirm_action

    def compose(self) -> ComposeResult:
        with Vertical(id="picker", classes="modal-panel"):
            yield Label(
                sanitize_terminal_text(
                    self._title,
                    maximum=240,
                    preserve_lines=False,
                    fallback="Select",
                ),
                id="picker-title",
                markup=False,
            )
            yield Input(placeholder="Filter", id="picker-filter")
            yield OptionList(id="picker-options")
            yield Label(
                sanitize_terminal_text(
                    self._initial_error,
                    maximum=512,
                    preserve_lines=False,
                    fallback="",
                ),
                id="picker-error",
                markup=False,
            )
            with Horizontal(id="picker-actions"):
                if self._show_confirm_action:
                    yield Button(
                        "Continue" if self._multi else "Select",
                        id="picker-confirm",
                        variant="primary",
                    )
                if self._secondary_action is not None:
                    yield Button(
                        Text(
                            sanitize_terminal_text(
                                self._secondary_action.label,
                                maximum=120,
                                preserve_lines=False,
                                fallback="Additional action",
                            )
                        ),
                        id="picker-secondary",
                    )
                if self._tertiary_action is not None:
                    yield Button(
                        Text(
                            sanitize_terminal_text(
                                self._tertiary_action.label,
                                maximum=120,
                                preserve_lines=False,
                                fallback="Additional action",
                            )
                        ),
                        id="picker-tertiary",
                        variant="error",
                    )
            yield Footer()

    def on_mount(self) -> None:
        self._render_options(self._options)
        self.query_one("#picker-filter", Input).focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id != "picker-filter":
            return
        needle = event.value.casefold()
        visible = tuple(
            option
            for option in self._options
            if needle in option.label.casefold()
            or needle in option.description.casefold()
            or needle in option.identity.casefold()
        )
        self._render_options(visible)

    def on_input_submitted(self, _event: Input.Submitted) -> None:
        # Several choices are confirmed only by their own button.
        if not self._multi:
            self.action_confirm()

    def action_move(self, step: int) -> None:
        """Move through the list while the filter keeps focus."""

        listing = self.query_one("#picker-options", OptionList)
        if step > 0:
            listing.action_cursor_down()
        else:
            listing.action_cursor_up()

    def _render_options(self, options: tuple[PickerOption, ...]) -> None:
        listing = self.query_one("#picker-options", OptionList)
        listing.clear_options()
        self._visible = options
        for option in options:
            mark = (
                "[x] "
                if option.identity in self._selected
                else "[ ] " if self._multi else ""
            )
            description = f" — {option.description}" if option.description else ""
            listing.add_option(
                Option(
                    Text(
                        sanitize_terminal_text(
                            f"{mark}{option.label}{description}",
                            maximum=240,
                            preserve_lines=False,
                            fallback="option",
                        )
                    ),
                    id=option.identity,
                )
            )
        if options and not self._multi:
            listing.highlighted = 0

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "picker-confirm":
            self.action_confirm()
        elif (
            event.button.id == "picker-secondary" and self._secondary_action is not None
        ):
            self.dismiss((self._secondary_action.identity,))
        elif event.button.id == "picker-tertiary" and self._tertiary_action is not None:
            self.dismiss((self._tertiary_action.identity,))

    def action_toggle_selected(self) -> None:
        if not self._multi:
            return
        identity = self._highlighted()
        if identity is None:
            return
        if identity in self._selected:
            self._selected.discard(identity)
        else:
            self._selected.add(identity)
        self._render_options(self._visible)

    def action_confirm(self) -> None:
        if self._multi:
            if not self._selected and not self._allow_empty:
                self.query_one("#picker-error", Label).update(
                    "Select at least one option."
                )
                return
            self.dismiss(
                tuple(
                    option.identity
                    for option in self._options
                    if option.identity in self._selected
                )
            )
            return
        identity = self._highlighted()
        if identity is None:
            self.query_one("#picker-error", Label).update("Select an option.")
            return
        self.dismiss((identity,))

    def action_cancel(self) -> None:
        self.dismiss(None)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if self._multi:
            self.action_toggle_selected()
            return
        if event.option.id is not None:
            self.dismiss((str(event.option.id),))

    def _highlighted(self) -> str | None:
        listing = self.query_one("#picker-options", OptionList)
        if listing.highlighted is None:
            return None
        option = listing.get_option_at_index(listing.highlighted)
        return str(option.id) if option.id is not None else None
