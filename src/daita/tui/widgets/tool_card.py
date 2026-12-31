"""Display one executed step as a line that opens to its query, rows and raw record."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

from rich.text import Text
from textual import events
from textual.containers import Vertical
from textual.reactive import reactive
from textual.widgets import Collapsible, DataTable, Static

from ..models import ToolCardState, ToolTablePreview
from ..sanitization import sanitize_terminal_text

# A whole cell that is a number, with an optional sign, currency mark or percent.
NUMBER = re.compile(r"[+\-−]?[$€£]?\d[\d,]*(\.\d+)?%?")

_MARKS = {"done": ("✓", "green"), "failed": ("✗", "red")}


def step_line(
    label: str, *, state: str, outcome: str = "", duration_ms: object = None
) -> Text:
    """One step: its mark, what ran, what came back and how long it took."""

    mark, style = _MARKS.get(state, ("·", "dim"))
    parts = [label, outcome]
    if isinstance(duration_ms, (int, float)) and not isinstance(duration_ms, bool):
        parts.append(f"{duration_ms / 1000:.1f}s")
    return Text.assemble(
        (f"{mark} ", style),
        (
            sanitize_terminal_text(
                " · ".join(part for part in parts if part),
                maximum=240,
                preserve_lines=False,
                fallback="step",
            ),
            "dim",
        ),
    )


def steps_line(cards: Sequence[ToolCardState]) -> Text:
    """Steps that ran together on one line: one as itself, several as what ran."""

    if len(cards) == 1:
        card = cards[0]
        return step_line(
            card.label,
            state=card.state,
            outcome=card.outcome,
            duration_ms=card.duration_ms,
        )
    states = {card.state for card in cards}
    kinds = Counter(card.label for card in cards)
    line = step_line(
        " · ".join(
            [
                f"{len(cards)} steps",
                *(
                    label if count == 1 else f"{label} ×{count}"
                    for label, count in kinds.items()
                ),
            ]
        ),
        state=(
            states.pop()
            if len(states) == 1
            else "done" if "done" in states else "unknown"
        ),
    )
    failed = sum(card.state == "failed" for card in cards)
    if failed:
        line.append(f" · {failed} failed", style="red")
    return line


class ToolCard(Vertical):
    """A step line; opened, it shows the query and rows, then the raw record."""

    expanded = reactive(False)

    def __init__(self, card: ToolCardState) -> None:
        super().__init__(id=f"tool-{card.call_id}")
        self.card = card
        self.set_reactive(ToolCard.expanded, card.expanded)

    def compose(self):
        card = self.card
        yield Static(
            step_line(
                card.label,
                state=card.state,
                outcome=card.outcome,
                duration_ms=card.duration_ms,
            ),
            classes="tool-line",
        )
        with Vertical(classes="tool-detail"):
            yield Static(
                self._detail_text(), markup=False, id=f"tool-detail-{card.call_id}"
            )
            details = card.details
            if details is not None and details.table is not None:
                yield _table(details.table, f"tool-table-{card.call_id}")
            raw = (
                "\n\n".join(
                    part
                    for part in (details.arguments_text, details.result_text)
                    if part
                )
                if details is not None
                else ""
            )
            if raw:
                with Collapsible(title="Raw record", classes="tool-raw"):
                    yield Static(raw, markup=False)

    def on_mount(self) -> None:
        self.watch_expanded(self.expanded)

    def watch_expanded(self, expanded: bool) -> None:
        if self.is_mounted:
            self.query_one(".tool-detail").display = expanded

    def on_click(self, event: events.Click) -> None:
        if event.widget is self.query_one(".tool-line"):
            event.stop()
            self.expanded = not self.expanded

    def _detail_text(self) -> str:
        details = self.card.details
        if details is None:
            return sanitize_terminal_text(
                self.card.state,
                maximum=240,
                preserve_lines=False,
                fallback="working",
            )
        # A successful query's summary is its own code on one line.
        parts = [] if details.code and not details.error_message else [details.summary]
        if details.code:
            parts.append(details.code)
        return "\n\n".join(parts)


def _table(preview: ToolTablePreview, widget_id: str) -> DataTable[Text]:
    table: DataTable[Text] = DataTable(
        id=widget_id, cursor_type="none", zebra_stripes=False
    )
    rows = preview.rows[:10]
    numeric = [
        bool(rows) and all(NUMBER.fullmatch(row[index]) for row in rows)
        for index in range(len(preview.columns))
    ]
    table.add_columns(
        *(
            Text(column, justify="right" if right else "left")
            for column, right in zip(preview.columns, numeric, strict=True)
        )
    )
    for row in rows:
        table.add_row(
            *(
                Text(cell, justify="right" if right else "left")
                for cell, right in zip(row, numeric, strict=False)
            )
        )
    return table
