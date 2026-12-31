"""Pure and Pilot tests for the Textual interactive presentation."""

from __future__ import annotations

__all__ = (
    "BUILTIN_SLASH_COMMANDS",
    "BUILTIN_SLASH_COMMAND_ROOTS",
    "CAPABILITY_LABELS",
    "MAX_CLIPBOARD_UTF8_BYTES",
    "MAX_COMPOSER_CHARACTERS",
    "MIN_READY_ROWS",
    "MIN_USABLE_COLUMNS",
    "SLASH_COMMAND_COMPLETIONS",
    "UTC",
    "ActivityBar",
    "Agent",
    "AgentCreateScreen",
    "AgentEvent",
    "AgentEventKind",
    "App",
    "ApprovalDecision",
    "ApprovalPanel",
    "ApprovalRequest",
    "Button",
    "CatalogScreen",
    "ChatScreen",
    "ClipboardResult",
    "CollapsibleTitle",
    "CompletionPopup",
    "ComposeResult",
    "Composer",
    "ConfirmScreen",
    "CredentialSession",
    "DaitaApp",
    "FinishReason",
    "Footer",
    "FrozenJsonObject",
    "Input",
    "Iterator",
    "JobScreen",
    "LoopExit",
    "LoopExitKind",
    "MockModelProvider",
    "ModelResponse",
    "ModelSensitivity",
    "ModelConnectionsScreen",
    "ModelSetupScreen",
    "ObserverEvent",
    "Offset",
    "OptionList",
    "Path",
    "PermissionsScreen",
    "PickerOption",
    "RoutineState",
    "RoutineScreen",
    "SQLiteSource",
    "ScheduleKind",
    "ScheduledRoutineInspection",
    "ScheduledRoutineSummary",
    "SecretReference",
    "SecretResolutionError",
    "Select",
    "Selection",
    "SelectionScreen",
    "SimpleNamespace",
    "SourceEditScreen",
    "SourceSetupScreen",
    "Static",
    "Text",
    "ToolCall",
    "ToolCard",
    "ToolCardDetails",
    "ToolCardState",
    "ToolResultBlock",
    "TranscriptBlock",
    "TranscriptView",
    "Tree",
    "UserInputError",
    "WelcomeView",
    "_create_sqlite_source",
    "_mock_profile",
    "_tui_delivery_view",
    "_tui_job",
    "approval_review_document",
    "asyncio",
    "clipboard_mechanism",
    "context_window_text",
    "contextmanager",
    "datetime",
    "deliver_clipboard",
    "format_token_count",
    "learning_invocation_message",
    "os",
    "osc52_sequence",
    "FormAgent",
    "parse_source_override",
    "project_tool_details",
    "pytest",
    "redact_presentation_value",
    "replace",
    "run_failure_notice",
    "sanitize_terminal_text",
    "open_source",
    "settle_until",
    "sqlite3",
    "workspace_for",
)

import asyncio
import os
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from rich.text import Text
from textual.app import App, ComposeResult
from textual.geometry import Offset
from textual.pilot import Pilot
from textual.selection import Selection
from textual.widgets import (
    Button,
    Footer,
    Input,
    OptionList,
    Select,
    Static,
    Tree,
)
from textual.widgets._collapsible import CollapsibleTitle

from daita import (
    Agent,
    AgentEvent,
    AgentEventKind,
    ApprovalDecision,
    ApprovalRequest,
    DeliveryState,
    DeliverySubjectKind,
    DeliveryView,
    LoopExit,
    LoopExitKind,
    OutcomeConclusionKind,
    OutcomeState,
    RoutineState,
    ScheduledRoutineInspection,
    ScheduledRoutineSummary,
    SQLiteSource,
)
from daita._json import FrozenJsonObject
from daita.jobs import Job, JobState
from daita.llm.models import (
    FinishReason,
    ModelProfile,
    ModelResponse,
    ModelSensitivity,
    ToolCall,
    ToolResultBlock,
)
from daita.llm.providers.mock import MockModelProvider
from daita.routines.models import ScheduleKind
from daita.security import CredentialSession, SecretReference, SecretResolutionError
from daita.sources.registry import SourceChoice, SourceTestResult
from daita.tui.app import DaitaApp
from daita.tui.clipboard import (
    MAX_CLIPBOARD_UTF8_BYTES,
    ClipboardResult,
    clipboard_mechanism,
    deliver_clipboard,
    osc52_sequence,
)
from daita.tui.commands import (
    BUILTIN_SLASH_COMMAND_ROOTS,
    BUILTIN_SLASH_COMMANDS,
    SLASH_COMMAND_COMPLETIONS,
    learning_invocation_message,
    parse_source_override,
)
from daita.tui.models import (
    MAX_COMPOSER_CHARACTERS,
    MIN_READY_ROWS,
    MIN_USABLE_COLUMNS,
    PickerOption,
    ToolCardDetails,
    ToolCardState,
    TranscriptBlock,
    UserInputError,
)
from daita.tui.observer import ObserverEvent
from daita.tui.projection import (
    CAPABILITY_LABELS,
    approval_review_document,
    project_tool_details,
    redact_presentation_value,
    run_failure_notice,
)
from daita.tui.sanitization import sanitize_terminal_text
from daita.tui.screens.catalog import CatalogScreen
from daita.tui.screens.chat import ChatScreen
from daita.tui.screens.confirm import ConfirmScreen
from daita.tui.screens.jobs import JobScreen
from daita.tui.screens.onboarding import (
    AgentCreateScreen,
    ModelConnectionsScreen,
    ModelSetupScreen,
    SourceSetupScreen,
)
from daita.tui.screens.permissions import PermissionsScreen
from daita.tui.screens.routines import RoutineScreen
from daita.tui.screens.selection import SelectionScreen
from daita.tui.screens.source_edit import SourceEditScreen
from daita.tui.widgets.approval import ApprovalPanel
from daita.tui.widgets.composer import CompletionPopup, Composer
from daita.tui.widgets.status import (
    ActivityBar,
    context_window_text,
    format_token_count,
)
from daita.tui.widgets.tool_card import ToolCard
from daita.tui.widgets.transcript import TranscriptView
from daita.tui.widgets.welcome import WelcomeView
from tests.support.workspace import workspace_for


def _tui_delivery_view(
    delivery_id: str = "delivery-stage-c",
    *,
    report: str = "The durable profile completed successfully.",
) -> DeliveryView:
    observed = datetime(2026, 8, 23, 14, 5, tzinfo=UTC)
    return DeliveryView(
        delivery_id=delivery_id,
        conversation_id="conversation-results",
        subject_kind=DeliverySubjectKind.ROUTINE_OCCURRENCE,
        subject_id="occurrence-results",
        conclusion_kind=OutcomeConclusionKind.TERMINAL_RUN,
        conclusion_state=OutcomeState.SUCCEEDED,
        conclusion_digest="sha256:" + "2" * 64,
        conclusion_preview=report,
        conclusion_preview_truncated=False,
        resulting_run_id="run-routine",
        artifact_references=(),
        effective_sensitivity=ModelSensitivity.INTERNAL,
        provenance_digest="sha256:" + "3" * 64,
        destination_id="conversation_inbox:conversation-results",
        state=DeliveryState.AVAILABLE,
        created_at=observed,
        updated_at=observed,
        acknowledged_at=None,
        blocked_reason_code=None,
        failure_code=None,
    )


def _tui_job(job_id: str, state: JobState = JobState.RUNNING) -> Job:
    observed = datetime(2026, 8, 23, 14, 0, tzinfo=UTC)
    return Job(
        job_id=job_id,
        agent_id="agent-jobs",
        conversation_id="conversation-jobs",
        objective="Profile the selected data.",
        source_ids=("source-one",),
        state=state,
        created_at=observed,
        updated_at=observed,
    )


def _mock_profile(provider: MockModelProvider) -> ModelProfile:
    return ModelProfile(
        id=provider.provider_id,
        context_window_tokens=32_000,
        max_output_tokens=1_024,
        supports_tools=True,
        supports_parallel_tools=True,
        supports_streaming=True,
    )


def _create_sqlite_source(path: Path, table: str) -> None:
    connection = sqlite3.connect(path)
    try:
        connection.execute(f'CREATE TABLE "{table}" (id INTEGER PRIMARY KEY)')
        connection.commit()
    finally:
        connection.close()


async def settle_until(
    pilot: Pilot, ready: Callable[[], bool], *, attempts: int = 100
) -> None:
    """Pause until a rendered state appears, bounded, instead of after one pause.

    Under parallel test load one ``pilot.pause()`` can return before a pushed
    screen mounts or a status refresh renders. Callers still assert the state.
    """
    for _ in range(attempts):
        await pilot.pause()
        if ready():
            return


async def open_source(app: DaitaApp, pilot: Pilot, name: str) -> None:
    """Type /sources, then open the named source from the Sources tab."""

    chat = app.chat()
    assert chat is not None
    chat.composer().load_text("/sources")
    chat.composer().action_submit()
    listing = chat.query_one("#command-sources", OptionList)

    def row() -> int | None:
        return next(
            (
                index
                for index in range(listing.option_count)
                if str(listing.get_option_at_index(index).prompt) == name
            ),
            None,
        )

    await settle_until(pilot, lambda: listing.has_focus and row() is not None)
    listing.highlighted = row()
    await pilot.press("enter")
    await settle_until(
        pilot,
        lambda: (
            isinstance(app.screen, CatalogScreen)
            and any(tree.has_focus for tree in app.screen.query("#catalog-tree"))
        ),
    )


class FormAgent:
    """The generic source API the TUI calls, recording what it was sent.

    ``choices`` are (value, suggested) pairs a test offers for ``setting``.
    """

    def __init__(
        self,
        *,
        setting: str | None = None,
        choices: tuple[tuple[str, bool], ...] = (),
        sources: tuple[object, ...] = (),
    ) -> None:
        self.setting = setting
        self.choices = choices
        self.sources = sources
        self.connected: list[dict[str, object]] = []
        self.edited: list[dict[str, object]] = []
        self.tested: list[dict[str, object]] = []
        # Stored secrets not yet deleted, by reference.
        self.secrets: dict[SecretReference, str] = {}

    async def store_source_credential(
        self, adapter_id: str, secret: str
    ) -> SecretReference:
        reference = SecretReference.keychain(f"stored-{len(self.secrets) + 1}")
        self.secrets[reference] = secret
        return reference

    async def delete_source_credential(
        self, adapter_id: str, reference: SecretReference
    ) -> None:
        self.secrets.pop(reference, None)

    async def test_source(
        self, adapter_id: str, settings: Any, *, credential: Any = None
    ) -> SourceTestResult:
        self.tested.append(dict(settings))
        return SourceTestResult(
            setting=self.setting if self.choices else None,
            choices=tuple(
                SourceChoice(value, suggested=suggested)
                for value, suggested in self.choices
            ),
        )

    async def connect_source(
        self,
        adapter_id: str,
        settings: Any,
        *,
        credential: Any = None,
        name: Any = None,
    ) -> object:
        self.connected.append(
            {
                "adapter_id": adapter_id,
                "settings": dict(settings),
                "credential": credential,
                "name": name,
            }
        )
        return SimpleNamespace(id=f"source-{len(self.connected)}")

    async def edit_source_settings(
        self,
        source_id: str,
        adapter_id: str,
        settings: Any,
        *,
        confirmation_handler: Any,
        credential: Any = None,
        name: Any = None,
    ) -> object:
        self.edited.append(
            {
                "source_id": source_id,
                "settings": dict(settings),
                "credential": credential,
                "name": name,
            }
        )
        return SimpleNamespace(source=None)

    async def check_source(self, source_id: str) -> object:
        raise RuntimeError("no live source in this test")

    async def list_sources(self) -> tuple[object, ...]:
        return self.sources

    async def close(self) -> None:
        return None
