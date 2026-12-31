"""Read-only navigation projections for the chat command center."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widget import Widget
from textual.widgets import ContentSwitcher, Input, OptionList, Static
from textual.widgets.option_list import Option

from daita import SourceTypeRegistry, WorkBoard, WorkCard, WorkColumn, WorkKind
from daita.artifacts import ArtifactRef
from daita.routines.models import RoutineState, ScheduledRoutineSummary

from ..models import HOST_GUIDANCE, source_type_label
from ..sanitization import safe_display

# As many files as one listing call returns.
ARTIFACT_ROWS = 100
_ARTIFACTS_HELP = "Files Daita created. Open one to read it, save a copy or delete it."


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
        self._shown: tuple[tuple[tuple[str, str], ...], str] | None = None
        self.details: dict[str, Text] = {}

    def update_rows(
        self,
        rows: tuple[tuple[str, str], ...],
        details: dict[str, Text] | None = None,
        empty: str | None = None,
    ) -> None:
        self.details = details or {}
        shown = (rows, empty or self._empty)
        if shown == self._shown:
            return
        selected = (
            self.get_option_at_index(self.highlighted).id
            if self.highlighted is not None
            else None
        )
        self._shown = shown
        self.clear_options()
        self.add_options(
            [
                Option(Text(label, no_wrap=True, overflow="ellipsis"), id=identity)
                for identity, label in rows
            ]
            or [Option(Text(shown[1], style="dim"), disabled=True)]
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


def home_text(board: WorkBoard | None) -> Text:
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


def paused_cards(
    routines: tuple[ScheduledRoutineSummary, ...], now: datetime
) -> tuple[WorkCard, ...]:
    """Paused routines as cards: the board itself lists only work that will run."""

    return tuple(
        WorkCard(
            kind=WorkKind.ROUTINE,
            id=routine.routine_id,
            column=WorkColumn.SCHEDULED,
            title=" ".join(routine.title.split())[:120] or "Routine",
            status="paused",
            summary="",
            updated_at=now,
        )
        for routine in routines
        if routine.state is RoutineState.PAUSED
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

    def update_board(self, board: WorkBoard, paused: tuple[WorkCard, ...] = ()) -> None:
        """Replace the list, keeping the selected card selected."""

        listing = self._listing()
        selected = self._highlighted_key()
        self._cards = {}
        self._now = board.generated_at
        options: list[Option] = []
        for title, style, cards, hidden in (
            *(
                (title, style, board.columns[column], board.truncated[column])
                for column, title, style in _HOME_SECTIONS
            ),
            # Last: a paused routine waits for nobody until it is resumed.
            ("Paused", "bold", paused, 0),
        ):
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

    BINDINGS = [
        Binding("a", "add_source", "Add source"),
        Binding("slash", "search", "Search", key_display="/"),
        Binding("escape", "clear_search", "Clear search"),
        Binding("down", "leave_search", show=False),
    ]

    def __init__(self) -> None:
        super().__init__(initial="section-sources", id="command-sections")

    def compose(self) -> ComposeResult:
        with Vertical(id="section-sources", classes="command-section"):
            yield Static(
                "Connected sources available for questions. Sources are optional.",
                classes="section-description",
                markup=False,
            )
            with Horizontal(classes="section-body"):
                yield ProjectionList(
                    "sources", "No connected sources. Press a to add one."
                )
                yield Static("", id="detail-sources", classes="section-detail")
        with Vertical(id="section-work", classes="command-section"):
            yield WorkBoardView()
            yield Static(
                HOST_GUIDANCE,
                classes="section-description",
                markup=False,
            )
        with Vertical(id="section-artifacts", classes="command-section"):
            yield Static(
                _ARTIFACTS_HELP,
                id="artifacts-help",
                classes="section-description",
                markup=False,
            )
            yield Input(
                placeholder="Search by name",
                id="artifact-search",
                select_on_focus=False,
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

    def update_work(self, board: WorkBoard, paused: tuple[WorkCard, ...] = ()) -> None:
        self.query_one(WorkBoardView).update_board(board, paused)

    @property
    def artifact_search(self) -> str:
        """The words the Artifacts tab's files must have in their name."""

        return self.query_one("#artifact-search", Input).value.strip()

    def update_artifacts(
        self, items: tuple[ArtifactRef, ...], search: str = ""
    ) -> None:
        self._update_list(
            "artifacts",
            tuple((item.artifact_id, safe_display(item.filename)) for item in items),
            {item.artifact_id: artifact_detail(item) for item in items},
            "No file's name has every word you typed." if search else None,
        )
        self.query_one("#artifacts-help", Static).update(
            f"The newest {ARTIFACT_ROWS} files. Search by name to find older ones."
            if len(items) >= ARTIFACT_ROWS and not search
            else _ARTIFACTS_HELP
        )

    def _update_list(
        self,
        section: str,
        rows: tuple[tuple[str, str], ...],
        details: dict[str, Text],
        empty: str | None = None,
    ) -> None:
        listing = self.query_one(f"#command-{section}", ProjectionList)
        listing.update_rows(rows, details, empty)
        self._show_detail(listing)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        box = self.query_one("#artifact-search", Input)
        on_artifacts = self.current == "section-artifacts"
        if action == "add_source":
            return self.current == "section-sources"
        if action == "search":
            return on_artifacts and not box.has_focus
        if action == "clear_search":
            return on_artifacts and bool(box.value or box.has_focus)
        if action == "leave_search":
            return box.has_focus
        return True

    def action_add_source(self) -> None:
        self.post_message(CommandCenterNavigate("sources"))

    def action_search(self) -> None:
        self.query_one("#artifact-search", Input).focus()

    def action_clear_search(self) -> None:
        self.query_one("#artifact-search", Input).clear()
        self.action_leave_search()

    def action_leave_search(self) -> None:
        self.query_one("#command-artifacts", ProjectionList).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        # Enter opens the first match.
        # shortcut: pressed in the instant before the list catches up, it opens
        # the row shown then; wait for the listing if that is ever seen.
        event.stop()
        self.action_leave_search()
        self.query_one("#command-artifacts", ProjectionList).action_select()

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
