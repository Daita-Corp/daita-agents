"""Edit source connections and apply replacements atomically through the public API."""

from __future__ import annotations

from typing import Any

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Checkbox, Footer, Input, Label, Select, Static

from ... import SourceOperation
from ..models import PickerOption, UserInputError
from ..sanitization import sanitize_terminal_text
from .confirm import ConfirmScreen
from .selection import SelectionScreen
from .source_form import (
    choice_picker,
    clear_secret,
    field_widgets,
    read_fields,
    show_fields,
)


class SourceEditScreen(Screen[bool]):
    """Edit one active source only after the public API produces a preview."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, *, source_id: str | None = None) -> None:
        super().__init__()
        self._initial_source_id = source_id
        self._source: Any = None
        self._form: Any = None
        self._preview_error: str | None = None
        self._choice_cancelled = False

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="source-edit", classes="control-panel"):
            yield Label("Edit a source connection", id="onboard-title", markup=False)
            yield Static(
                "The current connection remains active until its replacement "
                "validates, catalogs, and is confirmed.",
                id="source-edit-help",
                markup=False,
            )
            yield Button("Choose source", id="edit-source-choose")
            yield Input(placeholder="Display name", id="edit-source-name")
            yield Vertical(id="edit-source-fields")
            yield Label("", id="source-edit-error", markup=False)
            yield Button(
                "Validate and review", id="edit-source-apply", variant="primary"
            )
            yield Footer()

    def on_mount(self) -> None:
        self.run_worker(
            self._load_initial_source(),
            name="source-edit-initial-source",
            group="source-edit-interaction",
            exclusive=True,
        )

    async def _load_initial_source(self) -> None:
        controller = self.app.controller  # type: ignore[attr-defined]
        sources = tuple(item for item in await controller.list_sources() if item.active)
        if self._initial_source_id is not None:
            source = next(
                (item for item in sources if item.id == self._initial_source_id),
                None,
            )
            if source is None:
                self._show_error("The selected source is no longer active.")
                return
            await self._load_source(source)
            return
        if len(sources) == 1:
            await self._load_source(sources[0])
            return
        await self._choose_source()

    def action_cancel(self) -> None:
        self.dismiss(False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "edit-source-choose":
            self.run_worker(
                self._choose_source(),
                name="source-edit-selection",
                group="source-edit-interaction",
                exclusive=True,
            )
            return
        if event.button.id == "edit-source-apply":
            self.run_worker(
                self._apply(),
                name="source-edit-apply",
                group="source-edit-interaction",
                exclusive=True,
            )

    async def _choose_source(self) -> None:
        controller = self.app.controller  # type: ignore[attr-defined]
        sources = tuple(
            source for source in await controller.list_sources() if source.active
        )
        options = tuple(
            PickerOption(source.id, source.display_name, source.adapter_id)
            for source in sources
        )
        if not options:
            self._show_error("No active source is available to edit.")
            return
        selected = await self.app._await_modal(  # type: ignore[attr-defined]
            SelectionScreen(title="Choose a source to edit", options=options)
        )
        if selected is None:
            return
        source = next(item for item in sources if item.id == selected[0])
        await self._load_source(source)

    async def _load_source(self, source: Any) -> None:
        controller = self.app.controller  # type: ignore[attr-defined]
        try:
            defaults = controller.source_edit_defaults(source)
        except UserInputError as error:
            # Raised inside a worker, an uncaught error would close the whole app.
            self._show_error(
                sanitize_terminal_text(
                    str(error),
                    maximum=512,
                    preserve_lines=False,
                    fallback="This source cannot be edited here.",
                )
            )
            return
        form = controller.source_form(source.adapter_id)
        container = self.query_one("#edit-source-fields", Vertical)
        await container.remove_children()
        await container.mount_all(field_widgets(form, defaults, editing=True))
        self._source = source
        self._form = form
        show_fields(container, form)
        self.query_one("#edit-source-name", Input).value = str(source.display_name)
        self.query_one("#source-edit-help", Static).update(
            sanitize_terminal_text(
                f"Editing {source.display_name} ({source.adapter_id}). "
                "The current connection remains active until confirmation.",
                maximum=512,
                preserve_lines=False,
                fallback="Editing source.",
            )
        )
        self._show_error("")

    def on_select_changed(self, _event: Select.Changed) -> None:
        if self._form is not None:
            show_fields(self.query_one("#edit-source-fields", Vertical), self._form)

    def on_checkbox_changed(self, _event: Checkbox.Changed) -> None:
        if self._form is not None:
            show_fields(self.query_one("#edit-source-fields", Vertical), self._form)

    async def _apply(self) -> None:
        source, form = self._source, self._form
        if source is None or form is None:
            self._show_error("Choose a source first.")
            return
        name = self.query_one("#edit-source-name", Input).value.strip()
        if not name:
            self._show_error("Display name cannot be empty.")
            return
        container = self.query_one("#edit-source-fields", Vertical)
        self._preview_error = None
        self._choice_cancelled = False
        self._show_error("")
        secret: str | None = None
        try:
            entered, secret = read_fields(container, form)
            clear_secret(container, form)
            settings = form.settings_from(entered)
            missing = form.missing(settings)
            if missing:
                raise ValueError(
                    "Enter "
                    + ", ".join(form.fields[key].title.lower() for key in missing)
                )
            self._show_help("Testing the connection…")
            result = await self.app.controller.edit(  # type: ignore[attr-defined]
                source,
                settings,
                secret=secret,
                name=name,
                choose=self._choose,
                confirmation_handler=self._confirm_preview,
            )
        except Exception as error:
            self._show_error(
                sanitize_terminal_text(
                    str(error),
                    maximum=512,
                    preserve_lines=False,
                    fallback="Source edit failed.",
                )
            )
            return
        finally:
            secret = None
            clear_secret(container, form)
        if result is None:
            if self._choice_cancelled:
                self._show_help(
                    "Connection unchanged. Choose to continue reviewing it."
                )
            elif self._preview_error is None:
                self._show_error("Connection changes were not applied.")
            return
        self.dismiss(True)

    async def _choose(
        self, title: str, result: Any, initial: tuple[str, ...]
    ) -> tuple[str, ...] | None:
        label = self.app.controller.source_type(self._source.adapter_id).label  # type: ignore[attr-defined]
        selected = await self.app._await_modal(  # type: ignore[attr-defined]
            choice_picker(label, title, result.choices, initial)
        )
        if selected is None:
            self._choice_cancelled = True
            return None
        self._show_help("Cataloging…")
        return tuple(str(item) for item in selected)

    async def _confirm_preview(self, preview: Any) -> bool:
        if preview.resource_count == 0:
            self._preview_error = (
                "Connection succeeded, but the selected schemas contain no "
                "catalogable tables. Choose schemas marked as containing tables."
            )
            self._show_error(self._preview_error)
            return False
        if preview.read_mode.value == "all":
            read_summary = "all cataloged resources"
        elif preview.read_mode.value == "none":
            read_summary = "none"
        else:
            read_summary = (
                f"{preview.preserved_read_resource_count} exact matching resources"
            )
        lines = [
            "Apply this source connection change?",
            f"Catalog: {preview.resource_count} resources, "
            f"{preview.relationship_count} relationships",
            f"Read access carried forward: {read_summary}",
        ]
        if preview.omitted_read_resources:
            shown = ", ".join(preview.omitted_read_resources[:5])
            suffix = "" if len(preview.omitted_read_resources) <= 5 else ", ..."
            lines.append(f"Not carried forward: {shown}{suffix}")
        source_type = self.app.controller.source_type(preview.adapter_id)  # type: ignore[attr-defined]
        if (
            source_type is not None
            and SourceOperation.RELATIONAL_WRITE in source_type.operations
        ):
            lines.append(
                f"{source_type.label} update/upsert access: none; exact scopes must "
                "be enabled again"
            )
        lines.append("A new conversation will start; existing history is retained.")
        accepted = await self.app._await_modal(  # type: ignore[attr-defined]
            ConfirmScreen("\n".join(lines))
        )
        return bool(accepted)

    def _show_help(self, text: str) -> None:
        self.query_one("#source-edit-help", Static).update(
            sanitize_terminal_text(
                text,
                maximum=512,
                preserve_lines=False,
                fallback="Editing source.",
            )
        )

    def _show_error(self, text: str) -> None:
        self.query_one("#source-edit-error", Label).update(text)
