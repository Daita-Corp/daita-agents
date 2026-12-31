"""Show one of the open agent's stored files through owner APIs."""

from __future__ import annotations

import asyncio
import csv
import json
import re
from collections.abc import Sequence
from io import StringIO

from rich import box
from rich.console import Group, RenderableType
from rich.markdown import Markdown
from rich.table import Table
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Collapsible, Footer, Static

from daita.artifacts import ArtifactError, ArtifactPayload, ArtifactRef
from daita.artifacts.renderers import (
    HTML_MEDIA_TYPE,
    TEXT_EDIT_MEDIA_TYPES,
    XLSX_MEDIA_TYPE,
    read_exact_xlsx_data,
)

from ..sanitization import safe_display, sanitize_terminal_text
from .confirm import ConfirmScreen

MAX_PREVIEW_BYTES = 16_384
MAX_PREVIEW_ROWS = 20
MAX_PREVIEW_COLUMNS = 8


class ArtifactScreen(ModalScreen[None]):
    """One stored file: read it, save a copy of it or delete it."""

    # The keys shown are the screen's only row of controls, in this order.
    BINDINGS = [
        Binding("s", "save", "Save copy", priority=True),
        Binding("d", "delete", "Delete", priority=True),
        Binding("i", "details", "Details", priority=True),
        Binding("escape", "close", "Back", priority=True),
        Binding("up", "scroll(-1)", priority=True, show=False),
        Binding("down", "scroll(1)", priority=True, show=False),
        Binding("pageup", "scroll_page(-1)", priority=True, show=False),
        Binding("pagedown", "scroll_page(1)", priority=True, show=False),
    ]

    def __init__(self, artifact_id: str) -> None:
        super().__init__()
        self._artifact_id = artifact_id
        self._ref: ArtifactRef | None = None
        self._busy = False

    def compose(self) -> ComposeResult:
        with Vertical(id="artifacts-manager", classes="item-view"):
            yield Static("", id="artifacts-overview", markup=False)
            with VerticalScroll(id="artifacts-detail-scroll"):
                yield Static("Loading preview…", id="artifacts-detail", markup=False)
                with Collapsible(title="Details", id="artifacts-details"):
                    yield Static("", id="artifacts-metadata", markup=False)
                yield Static("", id="artifacts-notice", markup=False)
                yield Static("", id="artifacts-error", markup=False)
            yield Footer()

    def on_mount(self) -> None:
        self.query_one("#artifacts-details", Collapsible).display = False
        self.query_one("#artifacts-detail-scroll", VerticalScroll).focus()
        self._schedule("open")

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        # Decides which keys the row shows; each action still checks for itself.
        if action in {"save", "delete", "details"}:
            return self._ref is not None
        return True

    def action_close(self) -> None:
        if not self._busy:
            self.dismiss(None)

    def action_save(self) -> None:
        self._schedule("save")

    def action_delete(self) -> None:
        self._schedule("delete")

    def action_details(self) -> None:
        if not self._busy and self._ref is not None:
            details = self.query_one("#artifacts-details", Collapsible)
            details.collapsed = not details.collapsed
            if not details.collapsed:
                details.scroll_visible(animate=False, top=True)

    def action_scroll(self, lines: int) -> None:
        self.query_one("#artifacts-detail-scroll", VerticalScroll).scroll_relative(
            y=lines, animate=False
        )

    def action_scroll_page(self, pages: int) -> None:
        scroll = self.query_one("#artifacts-detail-scroll", VerticalScroll)
        scroll.scroll_relative(y=pages * scroll.size.height, animate=False)

    def _schedule(self, action: str) -> None:
        if self._busy or (action != "open" and self._ref is None):
            return
        self._busy = True
        self.run_worker(
            self._handle_action(action), group="artifact-action", exclusive=True
        )

    async def _handle_action(self, action: str) -> None:
        self.query_one("#artifacts-error", Static).update("")
        self.query_one("#artifacts-notice", Static).update("")
        controller = self.app.controller  # type: ignore[attr-defined]
        try:
            if action == "open":
                payload = await controller.read_artifact(self._artifact_id)
                self._ref = payload.ref
                self.query_one("#artifacts-overview", Static).update(
                    render_artifact_overview(payload.ref)
                )
                self.query_one("#artifacts-metadata", Static).update(
                    render_artifact_details(payload.ref)
                )
                self.query_one("#artifacts-details", Collapsible).display = True
                preview = await asyncio.to_thread(render_artifact_preview, payload)
                self.query_one("#artifacts-detail", Static).update(preview)
                return
            selected = self._ref
            assert selected is not None
            if action == "save":
                destination = await controller.artifact_export_destination()
                accepted = await self.app.push_screen_wait(
                    ConfirmScreen(
                        f"Save a copy of {selected.filename} to {destination.display_name}? "
                        "Existing files will not be overwritten."
                    )
                )
                if accepted:
                    receipt = await controller.save_artifact(selected.artifact_id)
                    self.query_one("#artifacts-notice", Static).update(
                        "Saved copy: "
                        + safe_display(
                            receipt.saved_path, fallback="saved", maximum=512
                        )
                    )
                    self.query_one("#artifacts-notice", Static).scroll_visible(
                        animate=False, top=True
                    )
                return
            if action == "delete":
                accepted = await self.app.push_screen_wait(
                    ConfirmScreen(
                        f"Permanently delete {selected.filename}\n{selected.artifact_id}?\n"
                        "This removes the stored artifact. Conversation history and saved copies remain."
                    )
                )
                if accepted:
                    await controller.delete_artifact(selected.artifact_id)
                    self.dismiss(None)
        except (ArtifactError, ValueError, RuntimeError, OSError) as error:
            if action == "open":
                self.query_one("#artifacts-detail", Static).update(
                    "Preview is unavailable."
                )
            message = str(error)
            if isinstance(error, ArtifactError):
                message = f"{error.code}: {message}"
                if error.code == "artifact_busy":
                    message += " Wait for the active job attempt to finish, then retry."
                elif error.details.get("stage") == "delete_cleanup":
                    message += " Reopen the agent to resume cleanup."
            self.query_one("#artifacts-error", Static).update(
                safe_display(message, fallback="Artifact action failed.", maximum=768)
            )
            self.query_one("#artifacts-error", Static).scroll_visible(
                animate=False, top=True
            )
        finally:
            if self.is_mounted:
                self._busy = False
                self.refresh_bindings()


def _display_name(ref: ArtifactRef) -> str:
    for prefix, label in (
        ("data-profile", "Data profile"),
        ("graph-result", "Job result"),
    ):
        if re.fullmatch(prefix + r"-job-[0-9a-f]{32}\.json", ref.filename):
            return label
    return ref.filename.rsplit(".", 1)[0] if "." in ref.filename else ref.filename


def _format_label(ref: ArtifactRef) -> str:
    if ref.media_type == XLSX_MEDIA_TYPE:
        return "XLSX"
    extension = (
        ref.filename.rsplit(".", 1)[-1].upper() if "." in ref.filename else "File"
    )
    return safe_display(extension, fallback="File", maximum=6)


def _file_size(byte_size: int) -> str:
    if byte_size < 1024:
        return f"{byte_size} B"
    if byte_size < 1024 * 1024:
        return f"{byte_size / 1024:.1f} KB"
    return f"{byte_size / (1024 * 1024):.1f} MB"


def render_artifact_overview(ref: ArtifactRef) -> Text:
    created = ref.created_at.astimezone().strftime("%b %d, %Y · %I:%M %p %Z")
    facts = f"{_format_label(ref)} · {_file_size(ref.byte_size)} · {created} · {ref.sensitivity.value.title()}"
    return Text.assemble(
        (safe_display(_display_name(ref), fallback="Artifact", maximum=256), "bold"),
        "\n",
        (safe_display(facts, fallback="", maximum=256), "dim"),
    )


def render_artifact_details(ref: ArtifactRef) -> str:
    lines = [
        ref.filename,
        f"ID: {ref.artifact_id}",
        f"Format: {ref.media_type} · {ref.byte_size:,} bytes",
        f"Created: {ref.created_at.isoformat()}",
        f"Sensitivity: {ref.sensitivity.value}",
        f"Origin: {ref.provenance.authorship.value.replace('_', ' ')}",
        f"Conversation: {ref.conversation_id}",
        f"Run: {ref.run_id}",
        f"Checksum: {ref.sha256}",
    ]
    if ref.provenance.derived_from_artifact_id:
        lines.append(f"Parent artifact: {ref.provenance.derived_from_artifact_id}")
    return sanitize_terminal_text(
        "\n".join(lines),
        maximum=4096,
        preserve_lines=True,
        fallback="Artifact details unavailable.",
    )


def render_artifact_preview(payload: ArtifactPayload) -> RenderableType:
    """Format bounded content without executing markup, files or links."""
    if payload.ref.media_type == XLSX_MEDIA_TYPE:
        data = read_exact_xlsx_data(
            payload.content, expected_authorship=payload.ref.provenance.authorship
        )
        return _table_preview(
            data.columns,
            data.rows[:MAX_PREVIEW_ROWS],
            truncated=len(data.rows) > MAX_PREVIEW_ROWS,
        )
    elif payload.ref.media_type in {*TEXT_EDIT_MEDIA_TYPES, HTML_MEDIA_TYPE}:
        text = payload.content[:MAX_PREVIEW_BYTES].decode("utf-8", errors="replace")
        truncated = len(payload.content) > MAX_PREVIEW_BYTES
    else:
        return "No text preview for this format. Save a copy to open it locally."
    if payload.ref.media_type == "application/json" and not truncated:
        try:
            text = json.dumps(json.loads(text), indent=2, ensure_ascii=False)
        except (ValueError, RecursionError):
            pass
    elif payload.ref.media_type in {"text/csv", "text/tab-separated-values"}:
        try:
            reader = csv.reader(
                StringIO(text),
                delimiter=(
                    "\t"
                    if payload.ref.media_type == "text/tab-separated-values"
                    else ","
                ),
                strict=True,
            )
            columns = next(reader, [])
            rows: list[list[str]] = []
            for row in reader:
                if len(rows) == MAX_PREVIEW_ROWS:
                    truncated = True
                    break
                rows.append(row)
            if columns:
                return _table_preview(columns, rows, truncated=truncated)
        except csv.Error:
            pass
    truncated |= len(text) > MAX_PREVIEW_BYTES
    preview = sanitize_terminal_text(
        text,
        maximum=MAX_PREVIEW_BYTES,
        preserve_lines=True,
        fallback="(empty artifact)",
    )
    if payload.ref.media_type == "text/markdown":
        rendered: RenderableType = Markdown(
            preview, hyperlinks=False, code_theme="ansi_dark"
        )
    else:
        rendered = Text(preview)
    return (
        Group(
            rendered,
            Text(
                "\nPreview truncated. Save a copy to view the complete artifact.",
                style="dim",
            ),
        )
        if truncated
        else rendered
    )


def _table_preview(
    columns: Sequence[str], rows: Sequence[Sequence[object]], *, truncated: bool
) -> RenderableType:
    """Render at most eight columns and twenty rows as literal cells."""
    table = Table(
        box=box.SIMPLE_HEAD,
        expand=True,
        header_style="bold",
        border_style="dim",
        show_edge=False,
    )
    truncated |= len(columns) > MAX_PREVIEW_COLUMNS or len(rows) > MAX_PREVIEW_ROWS
    for column in columns[:MAX_PREVIEW_COLUMNS]:
        truncated |= len(column) > 128
        table.add_column(
            Text(safe_display(column, fallback="", maximum=128)), overflow="fold"
        )
    for row in rows[:MAX_PREVIEW_ROWS]:
        cells = []
        truncated |= len(row) > len(table.columns)
        for value in row[: len(table.columns)]:
            cell = "" if value is None else str(value)
            truncated |= len(cell) > 64
            cells.append(Text(safe_display(cell, fallback="", maximum=64)))
        table.add_row(*cells)
    return (
        Group(
            table,
            Text(
                "\nPreview truncated. Save a copy to view the complete artifact.",
                style="dim",
            ),
        )
        if truncated
        else table
    )
