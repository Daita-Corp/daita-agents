"""Draw a source type's connect form and read back what the person entered.

One widget per field kind, in form order, with ids from the setting name
(``#field-host``), so no screen knows any source type.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from textual.widget import Widget
from textual.widgets import Checkbox, Input, Select

from ..models import PickerOption
from ..sanitization import sanitize_terminal_text
from .selection import SelectionScreen


def field_id(name: str) -> str:
    return f"field-{name}"


def field_widgets(
    form: Any,
    values: Mapping[str, object] | None = None,
    *,
    editing: bool = False,
) -> list[Widget]:
    """One widget per field; an edit prefills ``values`` and locks fixed fields."""

    widgets: list[Widget] = []
    for name, item in form.fields.items():
        value = None if values is None else values.get(name)
        widget = _widget(name, item, value, form, editing=editing)
        widget.disabled = editing and not item.editable_after_create
        if item.help is not None:
            widget.tooltip = item.help
        widgets.append(widget)
    return widgets


def _widget(
    name: str,
    item: Any,
    value: object,
    form: Any,
    *,
    editing: bool,
) -> Widget:
    if item.kind.value == "enum":
        return Select(
            (
                (str(option), option)
                for option in cast(list[object], form.settings[name]["enum"])
            ),
            prompt=item.title,
            value=Select.NULL if value is None else value,
            id=field_id(name),
        )
    if item.kind.value == "boolean":
        checked = item.default if value is None else value
        return Checkbox(item.title, value=bool(checked), id=field_id(name))
    secret = item.kind.value == "secret"
    if isinstance(value, list | tuple):
        text = ", ".join(str(part) for part in value)
    else:
        text = "" if value is None else str(value)
    return Input(
        value=text,
        placeholder=_placeholder(item, keeps_current=secret and editing),
        password=secret,
        id=field_id(name),
    )


def _placeholder(item: Any, *, keeps_current: bool) -> str:
    if keeps_current:
        return f"New {item.title.lower()} (blank keeps current)"
    if item.placeholder is not None:
        return f"{item.title}: {item.placeholder}"
    if item.kind.value == "list":
        shown = ", ".join(str(part) for part in cast(list[object], item.default or []))
        suffix = f" (default {shown})" if shown else " (optional)"
        return f"{item.title}, comma-separated{suffix}"
    if item.default not in (None, ""):
        return f"{item.title} (default {item.default})"
    return item.title


def read_fields(container: Widget, form: Any) -> tuple[dict[str, object], str | None]:
    """Entered values parsed by kind (blank is None), and the secret apart."""

    entered: dict[str, object] = {}
    secret: str | None = None
    for name, item in form.fields.items():
        widget = container.query_one(f"#{field_id(name)}")
        if isinstance(widget, Select):
            entered[name] = None if widget.value is Select.NULL else widget.value
        elif isinstance(widget, Checkbox):
            entered[name] = widget.value
        elif item.kind.value == "secret":
            assert isinstance(widget, Input)
            secret = widget.value or None
        else:
            assert isinstance(widget, Input)
            entered[name] = form.parse_text(name, widget.value)
    return entered, secret


def clear_secret(container: Widget, form: Any) -> None:
    for name, item in form.fields.items():
        if item.kind.value == "secret":
            container.query_one(f"#{field_id(name)}", Input).clear()


def show_fields(
    container: Widget,
    form: Any,
    *,
    hidden: frozenset[str] = frozenset(),
) -> None:
    """Show each field unless ``hidden`` or its ``visible_when`` is unmet now."""

    values: dict[str, object] = {}
    for name in form.fields:
        widget = container.query_one(f"#{field_id(name)}")
        if isinstance(widget, Select):
            values[name] = None if widget.value is Select.NULL else widget.value
        elif isinstance(widget, Checkbox):
            values[name] = widget.value
    for name in form.fields:
        container.query_one(f"#{field_id(name)}").display = (
            name not in hidden and form.visible(name, values)
        )


def choice_picker(
    label: str, title: str, choices: tuple[Any, ...], initial: tuple[str, ...]
) -> SelectionScreen:
    """A multi-select of what a source test offers for one setting."""

    return SelectionScreen(
        title=f"Select {label} {title.lower()}",
        options=tuple(
            PickerOption(
                item.value,
                sanitize_terminal_text(
                    item.value, maximum=240, preserve_lines=False, fallback="choice"
                ),
                "suggested" if item.suggested else "",
            )
            for item in choices
        ),
        multi=True,
        initial_selected=initial,
    )


__all__ = [
    "choice_picker",
    "clear_secret",
    "field_id",
    "field_widgets",
    "read_fields",
    "show_fields",
]
