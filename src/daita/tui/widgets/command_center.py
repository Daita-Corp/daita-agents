"""Read-only navigation projections for the chat command center."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Button, ContentSwitcher, OptionList, Static
from textual.widgets.option_list import Option

from daita import SourceTypeRegistry, WorkBoard, WorkCard, WorkColumn, WorkKind
from daita.artifacts import ArtifactRef

from ..models import HOST_GUIDANCE, source_type_label
from ..sanitization import safe_display


class CommandCenterNavigate(Message):
    """Open an existing owner screen, optionally selecting an exact item."""

    def __init__(
        self, section: str, item_id: str | None = None, title: str = ""
    ) -> None:
        super().__init__()
        self.section = section
        self.item_id = item_id
        self.title = title


class ProjectionList(OptionList):
    """Keep keyboard selection stable as bounded controller rows change."""

    def __init__(self, section: str, empty: str) -> None:
        super().__init__(id=f"command-{section}")
        self.section = section
        self._empty = empty
        self._rows: tuple[tuple[str, str], ...] | None = None
        self.details: dict[str, Text] = {}

    def update_rows(
        self,
        rows: tuple[tuple[str, str], ...],
        details: dict[str, Text] | None = None,
    ) -> None:
        self.details = details or {}
        if rows == self._rows:
            return
        selected = (
            self.get_option_at_index(self.highlighted).id
            if self.highlighted is not None
            else None
        )
        self._rows = rows
        self.clear_options()
        self.add_options(
            [
                Option(Text(label, no_wrap=True, overflow="ellipsis"), id=identity)
                for identity, label in rows
            ]
            or [Option(Text(self._empty, style="dim"), disabled=True)]
        )
        self.highlighted = (
            next((i for i, row in enumerate(rows) if row[0] == selected), 0)
            if rows
            else None
        )

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        if event.option.id is not None:
            self.post_message(CommandCenterNavigate(self.section, event.option.id))


def _elapsed(delta: timedelta) -> str:
    seconds = max(0, int(delta.total_seconds()))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m {seconds:02d}s"


def _ago(delta: timedelta) -> str:
    seconds = max(0, int(delta.total_seconds()))
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{seconds // 60}m ago"
    if seconds < 86_400:
        return f"{seconds // 3600}h ago"
    return f"{seconds // 86_400}d ago"


def _card_timing(card: WorkCard, now: datetime) -> list[str]:
    details = [card.status.replace("_", " ")]
    if card.column is WorkColumn.RUNNING and card.started_at is not None:
        details.append(_elapsed(now - card.started_at))
    elif card.column is WorkColumn.SCHEDULED and card.due_at is not None:
        details.append("due " + card.due_at.astimezone().strftime("%m/%d %H:%M"))
    elif card.column is WorkColumn.DONE:
        details.append("finished " + _ago(now - card.updated_at))
    elif card.kind is not WorkKind.ROUTINE:
        details.append(_ago(now - card.updated_at))
    return details


# What waits for the person leads; the rest follows in the order it matters.
_HOME_SECTIONS = (
    (WorkColumn.NEEDS_YOU, "Needs you", "bold yellow"),
    (WorkColumn.RUNNING, "Running", "bold"),
    (WorkColumn.DONE, "Finished", "bold"),
    (WorkColumn.SCHEDULED, "Coming up", "bold"),
)
_HOME_ROWS = 3


def home_text(board: WorkBoard | None, sources: Sequence[Any]) -> Text:
    """The agent's standing work for an empty chat; empty when there is none."""

    text = Text()
    for column, title, style in _HOME_SECTIONS:
        cards = () if board is None else board.columns[column]
        if board is None or not cards:
            continue
        more = len(cards) - _HOME_ROWS + board.truncated[column]
        text.append(("\n\n" if text else "") + title, style=style)
        if column is WorkColumn.NEEDS_YOU:
            text.append(" · answer in the Work tab", style="dim")
        for card in cards[:_HOME_ROWS]:
            text.append("\n  " + safe_display(card.title, fallback="Work", maximum=60))
            text.append(
                " · " + " · ".join(_card_timing(card, board.generated_at)),
                style="dim",
            )
        if more > 0:
            text.append(f"\n  and {more} more", style="dim")
    names = [
        safe_display(source.display_name, fallback="source", maximum=40)
        for source in sources
        if source.active
    ]
    if names:
        text.append(("\n\n" if text else "") + "Sources", style="bold")
        text.append("\n  " + ", ".join(names[:4]))
        if len(names) > 4:
            text.append(f" and {len(names) - 4} more", style="dim")
    return text


def work_card_label(card: WorkCard, now: datetime) -> Text:
    """Two sanitized lines: the title, then status, timing and summary."""

    details = _card_timing(card, now)
    summary = safe_display(card.summary, fallback="", maximum=240)
    if summary:
        details.append(summary)
    label = Text(safe_display(card.title, fallback="Work", maximum=120))
    label.append("\n" + " · ".join(details), style="dim")
    return label


def _detail(title: str, rows: tuple[tuple[str, str], ...], hint: str) -> Text:
    text = Text(safe_display(title, fallback="item", maximum=120), style="bold")
    text.append("\n")
    for label, value in rows:
        if value:
            text.append(f"\n{label.ljust(10)}", style="dim")
            text.append(safe_display(value, fallback="", maximum=240))
    text.append(f"\n\n{hint}", style="dim")
    return text


def source_detail(source: Any, type_label: str, unavailable: str = "") -> Text:
    return _detail(
        source.display_name,
        (
            ("Type", type_label),
            ("Unavailable", unavailable),
            ("Connected", source.attached_at.astimezone().strftime("%Y-%m-%d %H:%M")),
            ("About", getattr(source, "summary", "")),
            ("Use when", getattr(source, "when_to_use", "")),
        ),
        "Enter opens tables, relationships, permissions and settings",
    )


_WORK_KINDS = {
    WorkKind.JOB: "Job",
    WorkKind.ROUTINE: "Routine",
    WorkKind.ROUTINE_RUN: "Routine run",
    WorkKind.CATALOG_REVIEW: "Catalog review",
}


def work_detail(card: WorkCard, now: datetime) -> Text:
    def when(value: datetime | None) -> str:
        return "" if value is None else value.astimezone().strftime("%Y-%m-%d %H:%M")

    return _detail(
        card.title,
        (
            ("Kind", _WORK_KINDS[card.kind]),
            ("Status", " · ".join(_card_timing(card, now))),
            ("Started", when(card.started_at)),
            ("Next run", when(card.due_at)),
            ("Updated", when(card.updated_at)),
            ("About", card.summary),
        ),
        "Enter opens it"
        + (" · d dismisses this result" if card.delivery_id is not None else ""),
    )


def artifact_detail(item: ArtifactRef) -> Text:
    size = item.byte_size
    size_text = f"{size:,} B" if size < 1_024 else f"{size / 1_024:,.1f} KiB"
    return _detail(
        item.filename,
        (
            ("Type", item.media_type),
            ("Size", size_text),
            ("Created", item.created_at.astimezone().strftime("%Y-%m-%d %H:%M")),
        ),
        "Enter opens preview, save and delete",
    )


def _work_target(card: WorkCard) -> tuple[str, str | None]:
    if card.kind is WorkKind.JOB:
        return "jobs", card.id
    if card.kind is WorkKind.ROUTINE:
        return "routines", card.id
    if card.kind is WorkKind.CATALOG_REVIEW:
        return "memory", None
    if card.delivery_id is not None:
        return "result", card.delivery_id
    return "routines", card.routine_id


class WorkBoardView(Widget):
    """All live and recent work in one list, grouped by what state it is in.

    What waits for the person comes first. Enter opens a card and d dismisses a
    finished routine result.
    """

    BINDINGS = [Binding("d", "dismiss_card", "Dismiss")]

    class DismissRequested(Message):
        """Ask the app to dismiss one finished or failed routine result."""

        def __init__(self, delivery_id: str) -> None:
            super().__init__()
            self.delivery_id = delivery_id

    def __init__(self) -> None:
        super().__init__(id="work-board")
        self._cards: dict[str, WorkCard] = {}
        self._now = datetime.now().astimezone()

    def compose(self) -> ComposeResult:
        yield OptionList(id="work-list", classes="work-cards")
        yield Static("", id="detail-work", classes="section-detail", markup=False)

    def update_board(self, board: WorkBoard) -> None:
        """Replace the list, keeping the selected card selected."""

        listing = self._listing()
        selected = self._highlighted_key()
        self._cards = {}
        self._now = board.generated_at
        options: list[Option] = []
        for column, title, style in _HOME_SECTIONS:
            cards = board.columns[column]
            hidden = board.truncated[column]
            if not cards and not hidden:
                continue
            options.append(
                Option(
                    Text(
                        ("\n" if options else "") + f"{title} · {len(cards) + hidden}",
                        style=style,
                    ),
                    disabled=True,
                )
            )
            for card in cards:
                key = f"{card.kind.value}:{card.id}"
                self._cards[key] = card
                options.append(
                    Option(work_card_label(card, board.generated_at), id=key)
                )
            if hidden:
                options.append(
                    Option(Text(f"+{hidden} more", style="dim"), disabled=True)
                )
        listing.clear_options()
        listing.add_options(
            options
            or [
                Option(
                    Text(
                        "Nothing is scheduled, running or waiting. "
                        "Ask for a job or use /schedule after an answer.",
                        style="dim",
                    ),
                    disabled=True,
                )
            ]
        )
        keys = [option.id for option in options]
        listing.highlighted = (
            keys.index(selected)
            if selected in self._cards
            else next((i for i, key in enumerate(keys) if key is not None), None)
        )
        self._show_detail()
        self.refresh_bindings()

    def focus_board(self) -> None:
        self._listing().focus()

    def selected_card(self) -> WorkCard | None:
        key = self._highlighted_key()
        return None if key is None else self._cards.get(key)

    def action_dismiss_card(self) -> None:
        card = self.selected_card()
        if card is not None and card.delivery_id is not None:
            self.post_message(self.DismissRequested(card.delivery_id))

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action == "dismiss_card":
            card = self.selected_card()
            return card is not None and card.delivery_id is not None
        return True

    def on_option_list_option_highlighted(
        self, event: OptionList.OptionHighlighted
    ) -> None:
        event.stop()
        self._show_detail()
        self.refresh_bindings()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        card = self._cards.get(event.option.id or "")
        if card is not None:
            self.post_message(CommandCenterNavigate(*_work_target(card), card.title))

    def _show_detail(self) -> None:
        card = self.selected_card()
        self.query_one("#detail-work", Static).update(
            "" if card is None else work_detail(card, self._now)
        )

    def _listing(self) -> OptionList:
        return self.query_one("#work-list", OptionList)

    def _highlighted_key(self) -> str | None:
        listing = self._listing()
        if listing.highlighted is None:
            return None
        return listing.get_option_at_index(listing.highlighted).id


class CommandSections(ContentSwitcher):
    """One read-only section at a time, with owner screens for deeper controls.

    A future evidence view can add a page here using the same controller reads
    and exact-item navigation, without changing execution or approval owners.
    """

    def __init__(self) -> None:
        super().__init__(initial="section-sources", id="command-sections")

    def compose(self) -> ComposeResult:
        with Vertical(id="section-sources", classes="command-section"):
            yield Button(
                "Manage sources ›", id="open-sources", classes="section-action"
            )
            yield Static(
                "Connected sources available for questions. Sources are optional.",
                classes="section-description",
                markup=False,
            )
            with Horizontal(classes="section-body"):
                yield ProjectionList(
                    "sources", "No connected sources. Open Manage sources to add one."
                )
                yield Static("", id="detail-sources", classes="section-detail")
        with Vertical(id="section-work", classes="command-section"):
            with Horizontal(id="work-actions"):
                yield Button("All jobs ›", id="open-jobs", classes="section-action")
                yield Button(
                    "All routines ›", id="open-routines", classes="section-action"
                )
            yield WorkBoardView()
            yield Static(
                HOST_GUIDANCE,
                classes="section-description",
                markup=False,
            )
        with Vertical(id="section-artifacts", classes="command-section"):
            yield Button(
                "Manage artifacts ›", id="open-artifacts", classes="section-action"
            )
            yield Static(
                "Recent stored files. Open a file to preview, save, or delete it.",
                classes="section-description",
                markup=False,
            )
            with Horizontal(classes="section-body"):
                yield ProjectionList("artifacts", "No stored artifacts")
                yield Static("", id="detail-artifacts", classes="section-detail")

    def on_mount(self) -> None:
        self.on_resize()

    def on_resize(self) -> None:
        # Lists sit beside their details only where both stay readable.
        self.set_class(self.app.size.width >= 100, "-wide")

    def update_sources(
        self, sources: tuple[Any, ...], source_types: tuple[Any, ...] = ()
    ) -> None:
        active = tuple(item for item in sources if item.active)
        registry = SourceTypeRegistry()
        self._update_list(
            "sources",
            tuple(
                (item.id, safe_display(item.display_name, maximum=80))
                for item in active
            ),
            {
                item.id: source_detail(
                    item,
                    source_type_label(source_types, item.adapter_id),
                    registry.unavailable_reason(item.adapter_id) or "",
                )
                for item in active
            },
        )

    def update_work(self, board: WorkBoard) -> None:
        self.query_one(WorkBoardView).update_board(board)

    def update_artifacts(self, items: tuple[ArtifactRef, ...]) -> None:
        self._update_list(
            "artifacts",
            tuple((item.artifact_id, safe_display(item.filename)) for item in items),
            {item.artifact_id: artifact_detail(item) for item in items},
        )

    def _update_list(
        self,
        section: str,
        rows: tuple[tuple[str, str], ...],
        details: dict[str, Text],
    ) -> None:
        listing = self.query_one(f"#command-{section}", ProjectionList)
        listing.update_rows(rows, details)
        self._show_detail(listing)

    def _show_detail(self, listing: ProjectionList) -> None:
        option = (
            listing.get_option_at_index(listing.highlighted)
            if listing.highlighted is not None
            else None
        )
        detail = listing.details.get(option.id or "") if option else None
        self.query_one(f"#detail-{listing.section}", Static).update(detail or "")

    def on_option_list_option_highlighted(
        self, event: OptionList.OptionHighlighted
    ) -> None:
        if isinstance(event.option_list, ProjectionList):
            event.stop()
            self._show_detail(event.option_list)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(
            CommandCenterNavigate((event.button.id or "").removeprefix("open-"))
        )
