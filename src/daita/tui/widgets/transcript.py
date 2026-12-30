"""Render transcript blocks with follow scrolling and wrap-stable copy text."""

from __future__ import annotations

import asyncio
import time
from itertools import groupby

from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.content import Content
from textual.layout import Layout
from textual.widget import AwaitMount
from textual.widgets import Markdown, Static
from textual.widgets._markdown import MarkdownTable, MarkdownTableContent
from textual.worker import Worker

from ..commands import NEXT_STEPS
from ..models import ToolCardState, TranscriptBlock
from ..sanitization import sanitize_markdown, sanitize_terminal_text
from .status import ActivityBar
from .tool_card import NUMBER, ToolCard, step_line, steps_line


class _TableContent(MarkdownTableContent):
    """Mark number columns and signed changes; the stylesheet does the rest."""

    def pre_layout(self, layout: Layout) -> None:
        super().pre_layout(layout)
        # Columns as wide as their content, not stretched across the window.
        layout.expand = False  # type: ignore[attr-defined]

    def on_mount(self) -> None:
        self._mark_cells()

    async def _update_rows(self, updated_rows: list[list[Content]]) -> None:
        await super()._update_rows(updated_rows)
        self._mark_cells()

    def _mark_cells(self) -> None:
        columns = len(self.headers)
        cells = list(self.children)
        for column in range(columns):
            body = cells[columns + column :: columns]
            texts = [getattr(cell.content, "plain", "").strip() for cell in body]  # type: ignore[attr-defined]
            numeric = any(texts) and all(
                not text or NUMBER.fullmatch(text) for text in texts
            )
            cells[column].set_class(numeric, "-number")
            for cell, text in zip(body, texts, strict=True):
                cell.set_class(numeric, "-number")
                cell.set_class(numeric and text.startswith("+"), "-up")
                cell.set_class(numeric and text[:1] in ("-", "−"), "-down")


class _Table(MarkdownTable):
    def compose(self) -> ComposeResult:
        self._headers, self._rows = self._get_headers_and_rows()
        yield _TableContent(self._headers, self._rows)


class AnswerMarkdown(Markdown):
    """Model-written Markdown, with tables sized to their content."""

    BLOCKS = {**Markdown.BLOCKS, "table_open": _Table}


class _AnswerFooter(Horizontal):
    """Under an answer: what to do with it, then how long it took and its tokens."""

    def __init__(self, stats: str, identity: str) -> None:
        super().__init__(id=identity, classes="transcript-summary")
        self._stats = stats

    def compose(self) -> ComposeResult:
        actions = Static(
            " · ".join(
                f"[@click=screen.answer_action('{command}')]{command}[/]"
                for command, _label in NEXT_STEPS
            ),
            classes="answer-actions",
        )
        actions.tooltip = "\n".join(
            f"{command}  {label}" for command, label in NEXT_STEPS
        )
        yield actions
        yield Static(self._stats, classes="answer-stats", markup=False)

    def on_mount(self) -> None:
        self.query_ancestor(TranscriptView).show_actions()


class TranscriptView(VerticalScroll):
    """One vertically scrollable transcript that follows latest until review.

    The activity line is always its last child, so a run's steps and streamed
    answer end at what the agent is doing now.
    """

    def __init__(self) -> None:
        super().__init__(id="transcript")
        self.following = True
        self._blocks: list[TranscriptBlock] = []
        self._steps_open = False
        self._actions_offered = False
        self._activity = ActivityBar()
        # A streamed answer: the signal that its text changed, and the task rendering it.
        self._partials: dict[str, tuple[asyncio.Event, Worker[None]]] = {}
        # call_id -> (label, started_at) of a step that is running now.
        self._live_steps: dict[str, tuple[str, float]] = {}
        # The running run's finished steps, and the one line that sums them up.
        self._live_done: list[ToolCardState] = []
        self._live_line: Static | None = None
        # Steps next to each other share one line: its steps, then the line.
        self._step_group: tuple[list[ToolCardState], Static] | None = None

    def compose(self) -> ComposeResult:
        yield self._activity

    def on_scroll(self) -> None:
        if self.max_scroll_y <= 0:
            self.following = True
            return
        self.following = self.scroll_y >= self.max_scroll_y - 1

    @property
    def is_empty(self) -> bool:
        return not self._blocks

    async def set_blocks(self, blocks: tuple[TranscriptBlock, ...]) -> None:
        incoming = list(blocks)
        if len(incoming) >= len(self._blocks) and all(
            prior == current
            for prior, current in zip(self._blocks, incoming, strict=False)
        ):
            additions = incoming[len(self._blocks) :]
            self._blocks = incoming
            for block in additions:
                self._mount_block(block)
            self._maybe_follow()
            return
        self._blocks = incoming
        await self._rebuild()

    def append_block(self, block: TranscriptBlock) -> None:
        self._blocks.append(block)
        self._mount_block(block)
        self._maybe_follow()

    def replace_partial(self, identity: str, text: str) -> None:
        """Show a streamed answer so far, rendered as it will be when it settles."""

        block = next((item for item in self._blocks if item.identity == identity), None)
        if block is None:
            self.append_block(TranscriptBlock("assistant_partial", identity, text))
            return
        block.text = text
        self._partials[identity][0].set()

    async def _render_partial(
        self,
        mounted: AwaitMount,
        widget: Markdown,
        block: TranscriptBlock,
        changed: asyncio.Event,
    ) -> None:
        """Render one streamed answer in order; several deltas may land in one pass."""

        await mounted
        shown = ""
        while True:
            await changed.wait()
            changed.clear()
            text = sanitize_markdown(block.text)
            if text.startswith(shown):
                if text != shown:
                    await widget.append(text[len(shown) :])
            else:
                # Text was taken back: render it again from the start.
                await widget.update(text)
            shown = text
            self._maybe_follow()

    def _drop_partials(self) -> None:
        for _changed, worker in self._partials.values():
            worker.cancel()
        self._partials.clear()

    def remove_block(self, identity: str) -> None:
        self._blocks = [block for block in self._blocks if block.identity != identity]
        partial = self._partials.pop(identity, None)
        if partial is not None:
            partial[1].cancel()
        try:
            self.query_one(f"#{_css_id(identity)}").remove()
        except Exception:
            pass

    def toggle_tools(self) -> None:
        """Swap each line of steps for the steps themselves, opened, and back."""

        self._steps_open = not self._steps_open
        self.set_class(self._steps_open, "-steps-open")
        for card in self.query(ToolCard):
            card.expanded = self._steps_open
        self._maybe_follow()

    def show_actions(self, offered: bool | None = None) -> None:
        """Offer the answer commands under the latest answer only."""

        if offered is not None:
            self._actions_offered = offered
        lines = list(self.query(".answer-actions"))
        for line in lines:
            line.display = self._actions_offered and line is lines[-1]

    def set_activity(self, stage: str, *, restart: bool = False) -> None:
        if restart or not self._activity.display:
            self._activity.start(stage)
        else:
            self._activity.update_stage(stage)
        self._maybe_follow()

    def clear_activity(self) -> None:
        """End the live view of a run; its saved steps replace these lines."""

        self._activity.stop()
        self._live_steps.clear()
        self._live_done.clear()
        if self._live_line is not None:
            self._live_line.remove()
            self._live_line = None

    def step_started(self, call_id: str, label: str) -> None:
        self._live_steps[call_id] = (label, time.monotonic())

    def step_finished(
        self, call_id: str, *, success: bool, duration_ms: object = None
    ) -> None:
        step = self._live_steps.pop(call_id, None)
        if step is None:
            return
        if not isinstance(duration_ms, (int, float)) or isinstance(duration_ms, bool):
            duration_ms = max(0.0, time.monotonic() - step[1]) * 1000
        self._live_done.append(
            ToolCardState(
                run_id="",
                call_id=call_id,
                capability_id=None,
                label=step[0],
                state="done" if success else "failed",
                duration_ms=round(duration_ms),
            )
        )
        line = steps_line(self._live_done)
        if self._live_line is None:
            self._live_line = Static(line, classes="tool-line -live")
            self.mount(self._live_line, before=self._activity)
        else:
            self._live_line.update(line)
        self._maybe_follow()

    def copy_text(self) -> str:
        parts: list[str] = []
        for _, blocks in groupby(self._blocks, key=lambda block: block.kind == "tool"):
            group = list(blocks)
            cards = [block.tool_card for block in group if block.tool_card is not None]
            if cards and not self._steps_open:
                parts.append(steps_line(cards).plain)
                continue
            for card in cards:
                parts.append(
                    step_line(card.label, state=card.state, outcome=card.outcome).plain
                )
                if card.details is not None:
                    parts.append(card.details.summary)
            parts.extend(block.text for block in group if block.text)
        return "\n\n".join(parts)

    def follow_latest(self) -> None:
        self.following = True
        self.scroll_end(animate=False)

    async def _rebuild(self) -> None:
        blocks = list(self._blocks)
        self._drop_partials()
        # Both lines go with the children below; the next step mounts them again.
        self._step_group = self._live_line = None
        # Removal finishes later; remounting the same block IDs first raises DuplicateIds.
        await self.remove_children(
            [child for child in self.children if child is not self._activity]
        )
        for block in blocks:
            self._mount_block(block)
        self._maybe_follow()

    def _mount(self, widget: Static | Markdown | ToolCard) -> AwaitMount:
        return self.mount(widget, before=self._activity)

    def _mount_block(self, block: TranscriptBlock) -> None:
        if block.kind == "tool":
            if block.tool_card is None:
                return
            if self._step_group is None:
                self._step_group = ([], Static(classes="tool-line steps-line"))
                self._mount(self._step_group[1])
            cards, line = self._step_group
            cards.append(block.tool_card)
            line.update(steps_line(cards))
            card = ToolCard(block.tool_card)
            card.expanded = self._steps_open or block.tool_card.expanded
            self._mount(card)
            return
        self._step_group = None
        classes = "transcript-user" if block.kind == "user" else "transcript-assistant"
        if block.kind == "summary":
            self.mount(
                _AnswerFooter(block.text, _css_id(block.identity)),
                before=self._activity,
            )
            return
        if block.kind == "assistant_partial":
            widget = AnswerMarkdown(id=_css_id(block.identity), classes=classes)
            changed = asyncio.Event()
            changed.set()
            self._partials[block.identity] = (
                changed,
                self.run_worker(
                    self._render_partial(self._mount(widget), widget, block, changed),
                    group="streamed-answer",
                ),
            )
            return
        if block.kind == "notice":
            self._mount(
                Static(
                    sanitize_terminal_text(
                        block.text,
                        maximum=4_096,
                        preserve_lines=True,
                        fallback="",
                    ),
                    id=_css_id(block.identity),
                    classes="transcript-notice",
                    markup=False,
                )
            )
            return
        if block.kind == "assistant":
            self._mount(
                AnswerMarkdown(
                    sanitize_markdown(block.text),
                    id=_css_id(block.identity),
                    classes=classes,
                )
            )
            return
        self._mount(
            Static(
                sanitize_terminal_text(
                    block.text,
                    maximum=16_384,
                    preserve_lines=True,
                    fallback="",
                ),
                id=_css_id(block.identity),
                classes=classes,
                markup=False,
            )
        )

    def _maybe_follow(self) -> None:
        if self.following:
            self.scroll_end(animate=False)


def _css_id(identity: str) -> str:
    return "block-" + "".join(
        character if character.isalnum() else "-" for character in identity
    )
