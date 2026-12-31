"""Coordinate the Textual application lifecycle, navigation, and Agent.run path."""

from __future__ import annotations

import asyncio
import itertools
import sys
import traceback
from collections.abc import Awaitable, Collection
from pathlib import Path
from typing import Any

from textual.app import App, ComposeResult, SuspendNotSupported
from textual.theme import Theme

from daita import (
    AlwaysAllow,
    ApprovalDecision,
    ApprovalRequest,
    LocalWorkspace,
    LoopExit,
    LoopExitKind,
    SecretApproval,
    WorkCard,
    WorkColumn,
    WorkKind,
)
from daita.errors import StateCompatibilityError
from daita.host.protocol import AgentLockedError
from daita.jobs import JobState
from daita.observation import AgentEventKind

from .clipboard import deliver_clipboard
from .commands import (
    SKILL_DESCRIPTION_PLACEHOLDER,
    SKILL_INSTRUCTIONS_PLACEHOLDER,
    LearningInvocation,
    matching_completions,
    parse_skill_editor_document,
    render_skill_editor_document,
    source_override_completions,
)
from .controller import PresentationController, summarize_sources
from .models import (
    MAX_COMPOSER_CHARACTERS,
    MIN_APPROVAL_ROWS,
    MIN_READY_ROWS,
    MIN_USABLE_COLUMNS,
    PickerOption,
    TranscriptBlock,
    UserInputError,
)
from .observer import ObserverEvent, RunObserver
from .projection import capability_label, project_conversation
from .sanitization import render_model_answer, safe_display, sanitize_terminal_text
from .screens.artifacts import ArtifactScreen
from .screens.catalog import CatalogScreen, SourceManagerAction
from .screens.chat import ChatScreen
from .screens.confirm import ConfirmScreen
from .screens.editing import ScheduleScreen, SkillNameScreen
from .screens.help import HelpScreen
from .screens.jobs import JobScreen
from .screens.mcp import MCPManagementScreen, MCPSetupScreen
from .screens.onboarding import (
    AgentCreateScreen,
    ModelConnectionsScreen,
    ModelSetupScreen,
    SourceSetupScreen,
)
from .screens.permissions import PermissionsScreen
from .screens.result import ResultScreen
from .screens.routines import RoutineScreen, conversation_permission_text
from .screens.selection import SelectionScreen
from .screens.source_edit import SourceEditScreen
from .widgets.approval import ApprovalPanel
from .widgets.command_center import (
    ARTIFACT_ROWS,
    CommandSections,
    home_text,
    paused_cards,
)
from .widgets.composer import (
    ComposerExitRequested,
    ComposerLimitReached,
    ComposerStopRequested,
    ComposerSubmitted,
)
from .widgets.status import JobLines
from .widgets.transcript import TranscriptView
from .widgets.welcome import WelcomeView

# ANSI defaults defer foreground, background, and opacity to the terminal.
# Daita supplies layout and semantic states, rather than a second color palette:
# one accent for what is yours, focused or active; green and red for outcomes;
# yellow only for what needs the person. Each is a colour of the terminal's own.
DAITA_THEME = Theme(
    name="daita",
    primary="ansi_default",
    secondary="ansi_default",
    accent="ansi_default",
    foreground="ansi_default",
    background="ansi_default",
    warning="ansi_yellow",
    error="ansi_red",
    success="ansi_green",
    ansi=True,
    variables={
        "daita-accent": "ansi_cyan",
        "ansi-background": "ansi_default",
        "ansi-foreground": "ansi_default",
        "surface": "ansi_default",
        "panel": "ansi_default",
        "boost": "ansi_default",
        "border": "ansi_default",
        "border-blurred": "ansi_default",
        "block-cursor-background": "ansi_default",
        "block-cursor-foreground": "ansi_default",
        "block-cursor-text-style": "bold reverse",
        "block-cursor-blurred-background": "ansi_default",
        "block-cursor-blurred-foreground": "ansi_default",
        "block-cursor-blurred-text-style": "reverse",
        "footer-key-foreground": "ansi_default",
        "scrollbar-background": "ansi_default",
        "scrollbar-background-hover": "ansi_default",
        "scrollbar-background-active": "ansi_default",
        "scrollbar": "ansi_default",
        "scrollbar-hover": "ansi_default",
        "scrollbar-active": "ansi_default",
        **{f"markdown-h{level}-color": "ansi_default" for level in range(1, 7)},
    },
)

_CREATE_NEW_AGENT_SELECTION = "daita:create-new-agent"
_DELETE_AGENT_SELECTION = "daita:delete-agent"
_LIVE_JOB_STATUSES = frozenset({JobState.RUNNING.value, JobState.WAITING_FOR_YOU.value})


class DaitaApp(App[int]):
    """One Textual app for onboarding, chat, commands, and approval."""

    CSS_PATH = "daita.tcss"
    TITLE = "Daita"

    def __init__(
        self,
        *,
        root: str | Path | None = None,
        workspace: LocalWorkspace,
        agent_name: str | None = None,
        conversation_id: str | None = None,
        start_bootstrap: bool = True,
    ) -> None:
        super().__init__(ansi_color=True)
        self.register_theme(DAITA_THEME)
        self.theme = DAITA_THEME.name
        self.controller = PresentationController(root=root, workspace=workspace)
        self.controller.on_reset = self._on_host_reset
        self._requested_agent = agent_name
        self._requested_conversation_id = conversation_id
        self._observer = RunObserver(self)
        self._run_task: asyncio.Task[None] | None = None
        self._foreground_run_id: str | None = None
        # The foreground run's result is in; its events may still be arriving.
        self._run_ended = False
        self._foreground_tools: dict[str, str] = {}
        # Host questions arrive from any run at any time; review one at a time.
        self._approval_lock = asyncio.Lock()
        # Set by ChatScreen whenever it becomes the shown, mounted screen.
        self.chat_resumed = asyncio.Event()
        self._pending_user_identity: str | None = None
        self._notice_numbers = itertools.count()
        # call_id -> milliseconds, for the steps this window watched run.
        self._step_durations: dict[str, int] = {}
        # Typed while a run worked; sent in order once it finishes.
        self._queued: list[str] = []
        self._pending_question: str | None = None
        self._partial_identity = "assistant.partial"
        self._partial_text = ""
        self._partial_call: tuple[object, int] = (None, 0)
        self._context_input_tokens: int | None = None
        self._context_conversation_id: str | None = None
        self._shutting_down = False
        self._too_small = False
        self._exit_code = 0
        self._modal_future: asyncio.Future[Any] | None = None
        self._start_bootstrap = start_bootstrap
        self._startup_error: Exception | None = None
        self._work_counts: dict[WorkColumn, int] = {}
        self._job_cards: tuple[WorkCard, ...] = ()
        self._foreground_state = "ready"
        self._source_count = 0
        self._source_summary: str | None = None
        self._autonomous_run_ids: set[str] = set()
        # Needs-you and Done card keys from the last refresh, for notifications.
        self._known_work: dict[WorkColumn, set[tuple[WorkKind, str]]] | None = None
        self._background_refresh_lock = asyncio.Lock()
        self._completion_cache: (
            tuple[
                tuple[tuple[str, str], ...],
                tuple[tuple[str, str, str], ...],
            ]
            | None
        ) = None

    def compose(self) -> ComposeResult:
        yield WelcomeView(booting=True, id="boot")

    def on_mount(self) -> None:
        self.set_interval(
            2.0,
            self._poll_background_status,
            name="daita-background-status",
        )
        if self._start_bootstrap:
            self.run_worker(self._bootstrap(), exclusive=True, name="bootstrap")

    async def _await_modal(self, screen: Any) -> Any:
        """Await a modal from any app-loop task, including Agent.run()."""

        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._modal_future = future

        def _done(result: Any) -> None:
            if not future.done():
                future.set_result(result)

        self.push_screen(screen, callback=_done)
        try:
            return await future
        finally:
            if self._modal_future is future:
                self._modal_future = None

    async def _shutdown(self) -> None:
        """Detach from the host, then finish Textual's own shutdown.

        Textual's shutdown flushes and joins the writer that restores the
        terminal; without it those last bytes can be lost at process exit.
        """

        if self._shutting_down:
            return
        self._shutting_down = True
        try:
            self._observer.close()
            # Detach first: open questions stay pending and runs keep going in
            # the host, so closing the panels and the run wait below cancels
            # nothing.
            await self.controller.close()
            for screen in self.screen_stack:
                for panel in screen.query(ApprovalPanel):
                    panel.action_cancel()
            pending = self._modal_future
            if pending is not None and not pending.done():
                pending.set_result(None)
            await self._settle_run()
        finally:
            await super()._shutdown()

    async def _settle_run(self) -> None:
        task = self._run_task
        if task is None or task.done():
            return
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass

    async def handle_approval(
        self, request: ApprovalRequest
    ) -> ApprovalDecision | AlwaysAllow | SecretApproval:
        background = request.requester is not None
        if not background:
            # This chat's own run goes before a waiting routine or job card,
            # unless the person is reading that card now.
            for open_screen in self.screen_stack:
                for panel in open_screen.query(ApprovalPanel):
                    if panel.background and not panel.has_focus_within:
                        panel.give_way()
        while not self._shutting_down:
            async with self._approval_lock:
                # A question opened before the chat (or behind a dialog) waits for
                # it; another window may answer meanwhile, which cancels this wait.
                while (screen := self.chat()) is None or not screen.is_mounted:
                    self.chat_resumed.clear()
                    await self.chat_resumed.wait()
                if not background and self.size.height < MIN_APPROVAL_ROWS:
                    raise RuntimeError("terminal is too small to review this change")
                decision = await screen.request_approval(request)
            if decision is not None:
                return decision
            if not background:
                break
            # Put aside, not answered: queue again behind any other open card.
        raise asyncio.CancelledError

    async def _bootstrap(self) -> None:
        try:
            await self._bootstrap_inner()
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._exit_code = 1
            self._startup_error = error
            self.exit(1)

    async def _bootstrap_inner(self) -> None:
        names = await self.controller.list_agents()
        # Agents whose state this release cannot admit stay listed so the user
        # can still pick, create, or delete another agent.
        unavailable: set[str] = set()
        picker_error = ""
        if self._requested_conversation_id is not None and not self._requested_agent:
            raise ValueError("conversation_id requires a requested agent")
        first = self._requested_agent or (names[0] if len(names) == 1 else None)
        if first:
            picker_error = await self._open_or_report(first, unavailable)
            if not picker_error and self._requested_conversation_id is not None:
                if not await self.controller.require_agent().conversation_exists(
                    self._requested_conversation_id
                ):
                    raise ValueError("unknown conversation for requested agent")
                self.controller.conversation_id = self._requested_conversation_id
        if names:
            while self.controller.agent is None:
                selected = await self._await_modal(
                    SelectionScreen(
                        title="Select an agent",
                        options=tuple(
                            PickerOption(
                                name,
                                name,
                                (
                                    "cannot open with this release"
                                    if name in unavailable
                                    else ""
                                ),
                            )
                            for name in names
                        ),
                        secondary_action=PickerOption(
                            _CREATE_NEW_AGENT_SELECTION,
                            "Create new agent",
                        ),
                        tertiary_action=PickerOption(
                            _DELETE_AGENT_SELECTION,
                            "Delete agent",
                        ),
                        initial_error=picker_error,
                        show_confirm_action=False,
                    )
                )
                picker_error = ""
                if selected is None:
                    self.exit(0)
                    return
                if selected == (_CREATE_NEW_AGENT_SELECTION,):
                    await self._await_modal(AgentCreateScreen())
                    continue
                if selected == (_DELETE_AGENT_SELECTION,):
                    target = await self._await_modal(
                        SelectionScreen(
                            title="Select an agent to delete",
                            options=tuple(PickerOption(name, name) for name in names),
                            show_confirm_action=False,
                        )
                    )
                    if target is None:
                        continue
                    name = target[0]
                    accepted = await self._await_modal(
                        ConfirmScreen(
                            "Permanently delete agent "
                            + name
                            + "?\nThis removes its conversations, memory, skills, "
                            "settings, schedules, artifacts, and Daita-owned "
                            "credentials.\nConnected databases and local files "
                            "are not modified.",
                            expected_text=name,
                        )
                    )
                    if not accepted:
                        continue
                    try:
                        await self.controller.delete_agent(name)
                    except UserInputError as error:
                        picker_error = str(error)
                    names = await self.controller.list_agents()
                    if not names:
                        created = await self._await_modal(AgentCreateScreen())
                        if created is None:
                            self.exit(0)
                            return
                    continue
                picker_error = await self._open_or_report(selected[0], unavailable)
        elif self.controller.agent is None:
            created = await self._await_modal(AgentCreateScreen())
            if created is None:
                self.exit(0)
                return
        await self._ensure_ready()

    async def create_named_agent(self, name: str) -> None:
        self._reset_background_status()
        await self.controller.create_agent(
            name,
            observer=self._observer,
            approval_handler=self.handle_approval,
        )

    async def _open_or_report(self, name: str, unavailable: set[str]) -> str:
        """Open one agent, or return a picker error when its state is incompatible."""

        try:
            await self._open(name)
        except StateCompatibilityError as error:
            unavailable.add(name)
            return f"{name}: {error}"
        except AgentLockedError as error:
            # Held by a script: "In use by a Python script (pid 5530)."
            return f"{name}: {error}"
        unavailable.discard(name)
        return ""

    async def _open(self, name: str) -> None:
        self._reset_background_status()
        await self.controller.open_agent(
            name,
            observer=self._observer,
            approval_handler=self.handle_approval,
        )

    async def _ensure_ready(self) -> None:
        await self._show_chat()
        if self.controller.model_configuration_requires_replacement:
            changed = await self._choose_model(
                initial_help=(
                    "This agent's saved model settings are no longer compatible "
                    "with this Daita release. Choose a provider and model to "
                    "replace them. The agent's conversations, memory, sources, "
                    "and other data are preserved."
                )
            )
            if changed:
                await self.controller.reopen_agent(
                    observer=self._observer,
                    approval_handler=self.handle_approval,
                )
                self._reset_context_usage()
                await self._replace_conversation_transcript()
                await self._refresh_status()
        await self._show_home_guidance()

    async def _choose_model(self, *, initial_help: str | None = None) -> bool:
        """Offer the saved connections, or the form when there are none."""

        connections = await self.controller.model_connections()
        return bool(
            await self._await_modal(
                ModelConnectionsScreen(connections, initial_help=initial_help)
                if connections
                else ModelSetupScreen(initial_help=initial_help)
            )
        )

    async def _show_home_guidance(self) -> None:
        chat = self.chat()
        if chat is None or self.controller.agent is None:
            return
        agent = self.controller.require_agent()
        sources = tuple(
            source for source in await self.controller.list_sources() if source.active
        )
        catalog_empty = (
            bool(sources) and (await self.controller.catalog_summary()).is_empty
        )
        chat.set_welcome(
            model=(
                None if agent.model_profile is None else self.controller.model_label()
            ),
            sources=len(sources),
            catalog_empty=catalog_empty,
        )
        # The empty chat shows the checklist; a resumed conversation needs a notice.
        if chat.query_one(TranscriptView).is_empty:
            return
        setup_guidance: list[str] = []
        if agent.model_profile is None:
            setup_guidance.append("no model · use /model")
        if catalog_empty:
            setup_guidance.append(
                "catalog has 0 resources · open /sources and choose Edit"
            )
        chat.show_notice("  ·  ".join(setup_guidance))

    async def _show_chat(self) -> None:
        self.invalidate_completion_cache()
        await self._load_completion_cache()
        for boot in self.query("#boot").results(WelcomeView):
            await boot.intro_finished()
        await self.push_screen(ChatScreen())
        await self._replace_conversation_transcript()
        await self._rejoin_active_run()
        await self._reload_sources()
        await self._refresh_status()
        await self._show_home_guidance()
        await self.refresh_background_status(notify_new=False)

    async def _rejoin_active_run(self) -> None:
        """Show a foreground run that outlived the window that started it.

        With no conversation requested, the newest active run's conversation
        becomes this window's conversation.
        """

        screen = self.chat()
        if screen is None or self._run_task is not None:
            return
        agent = self.controller.require_agent()
        wanted = self.controller.conversation_id
        runs = [
            run
            for run in await agent.active_runs()
            if run["conversation_id"] is not None
            and wanted in (None, run["conversation_id"])
        ]
        if not runs:
            return
        run = runs[-1]
        if wanted is None:
            self.controller.conversation_id = run["conversation_id"]
            self._reset_context_usage()
            await self._replace_conversation_transcript()
        screen.set_submitting(True)
        screen.set_activity("Working", restart=True)
        self._partial_text = ""
        self._partial_call = (None, 0)
        self._foreground_tools.clear()
        self._foreground_run_id = run["run_id"]
        self._run_task = asyncio.create_task(
            self._execute_run(
                agent.follow_run(run["run_ref"]), learning=run["mode"] == "learn"
            ),
            name="daita-agent-rejoin",
        )
        await self._refresh_status(running=True, state="working")

    def _on_host_reset(self) -> None:
        # Missed events cannot be replayed: re-read what they would have changed.
        self.run_worker(self._reload_after_reset(), group="host-reset", exclusive=True)

    async def _reload_after_reset(self) -> None:
        if self._shutting_down or self.controller.agent is None:
            return
        # An active run replaces the transcript itself when it settles.
        if self._run_task is None or self._run_task.done():
            await self._replace_conversation_transcript()
        await self.refresh_background_status(notify_new=False)

    def _reset_background_status(self) -> None:
        self._work_counts = {}
        self._job_cards = ()
        self._source_count = 0
        self._source_summary = None
        self._autonomous_run_ids.clear()
        self._known_work = None

    async def _poll_background_status(self) -> None:
        self._schedule_background_refresh(notify_new=True)

    def _schedule_background_refresh(self, *, notify_new: bool) -> None:
        # A worker: Textual cancels app workers when the app stops, before
        # unmount detaches the agent, so a refresh never runs on past quitting.
        async def refresh() -> None:
            await self.refresh_background_status(notify_new=notify_new)

        # A function, not a coroutine: nothing is left unawaited if the worker
        # never starts because the app is closing. Textual's WorkType stub wants
        # Coroutine[None, None, T], which no async def matches for mypy.
        self.run_worker(
            refresh,  # type: ignore[arg-type]
            group="background-refresh",
            exclusive=True,
            exit_on_error=False,
        )

    async def _reload_sources(self) -> None:
        """Re-read sources for the status bar and Sources section.

        Called by the background refresh and after source changes, never per
        event, so a status refresh makes no host call.
        """

        agent = self.controller.agent
        if agent is None or agent.connection != "connected":
            return
        try:
            sources = await self.controller.list_sources()
        except asyncio.CancelledError:
            raise
        except Exception:
            return  # the host is unreachable for now: keep the last view
        self._source_count = sum(item.active for item in sources)
        self._source_summary = summarize_sources(sources)
        screen = self.chat()
        if screen is not None:
            screen.query_one(CommandSections).update_sources(
                sources, self.controller.source_types()
            )

    async def refresh_artifacts(self) -> None:
        """List the Artifacts tab's newest files, or the newest its search matches."""

        # shortcut: one listing call's worth of rows; the search reaches older
        # files. Page the list if browsing past the newest 100 is ever wanted.

        screen = self.chat()
        agent = self.controller.agent
        if screen is None or agent is None or agent.connection != "connected":
            return
        sections = screen.query_one(CommandSections)
        search = sections.artifact_search
        try:
            items = await self.controller.list_artifacts(
                limit=ARTIFACT_ROWS, offset=0, newest_first=True, search=search or None
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            return
        # More may have been typed while the list loaded.
        if sections.artifact_search == search:
            sections.update_artifacts(items, search)

    async def refresh_background_status(self, *, notify_new: bool) -> None:
        """Refresh bounded read-only background indicators for the open TUI."""

        if (
            self._shutting_down
            or self.controller.agent is None
            or self._background_refresh_lock.locked()
        ):
            return
        if self.controller.agent.connection != "connected":
            # Polling must not restart a host someone stopped, or race its
            # restart; show the connection instead and wait for the stream.
            await self._refresh_status()
            return
        async with self._background_refresh_lock:
            screen = self.chat()
            board = None
            try:
                board = await self.controller.work_board()
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            new_work: dict[WorkColumn, int] = {}
            if board is not None:
                self._work_counts = {
                    column: len(board.columns[column]) + board.truncated[column]
                    for column in WorkColumn
                }
                if screen is not None:
                    paused: tuple[WorkCard, ...] = ()
                    if screen.section == "work":
                        # shortcut: the 50 routines the list call returns; page
                        # it if an agent ever keeps more than that.
                        try:
                            paused = paused_cards(
                                await self.controller.list_routines(),
                                board.generated_at,
                            )
                        except asyncio.CancelledError:
                            raise
                        except Exception:
                            pass
                    screen.query_one(CommandSections).update_work(board, paused)
                    screen.set_home(home_text(board))
                # Waiting jobs first: only the first few lines show.
                self._job_cards = tuple(
                    card
                    for column in (
                        WorkColumn.NEEDS_YOU,
                        WorkColumn.RUNNING,
                        WorkColumn.DONE,
                    )
                    for card in board.columns[column]
                    if card.kind is WorkKind.JOB
                )
                current = {
                    column: {(card.kind, card.id) for card in board.columns[column]}
                    for column in (WorkColumn.NEEDS_YOU, WorkColumn.DONE)
                }
                if self._known_work is not None:
                    new_work = {
                        column: len(keys - self._known_work[column])
                        for column, keys in current.items()
                    }
                self._known_work = current
            await self._reload_sources()
            if screen is not None and screen.section == "artifacts":
                await self.refresh_artifacts()
            await self._refresh_status()
            needs_you = new_work.get(WorkColumn.NEEDS_YOU, 0)
            finished = new_work.get(WorkColumn.DONE, 0)
            shown = (
                frozenset() if screen is None else screen.query_one(JobLines).job_ids
            )
            ended = shown - {card.id for card in self._chat_jobs()}
            if (finished or ended) and (
                self._run_task is None or self._run_task.done()
            ):
                # A job this chat started shows its result here; during a run
                # the transcript reload after that run shows it instead.
                try:
                    await self._replace_conversation_transcript()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    pass
            else:
                self._show_job_lines(ended)
            if notify_new and needs_you:
                noun = "item needs" if needs_you == 1 else "items need"
                self.notify(
                    f"{needs_you} {noun} you. Open /work.", title="Work", timeout=8
                )
            elif notify_new and finished:
                noun = "item" if finished == 1 else "items"
                self.notify(
                    f"{finished} {noun} finished. Open /work.", title="Work", timeout=8
                )

    def _chat_jobs(self, ended: Collection[str] = ()) -> tuple[WorkCard, ...]:
        """The open conversation's unfinished jobs, and the ``ended`` ones."""

        # shortcut: from the board, which keeps 25 cards per column; read the jobs
        # themselves if a chat ever has more unfinished ones.
        return tuple(
            card
            for card in self._job_cards
            if card.conversation_id == self.controller.conversation_id
            and (card.status in _LIVE_JOB_STATUSES or card.id in ended)
        )

    def _show_job_lines(self, ended: Collection[str] = ()) -> None:
        screen = self.chat()
        if screen is not None:
            screen.query_one(JobLines).show(self._chat_jobs(ended))

    async def _replace_conversation_transcript(self) -> None:
        screen = self.chat()
        if screen is None:
            return
        conversation_id = self.controller.conversation_id
        if conversation_id is None:
            await screen.set_blocks(())
            self._show_job_lines()
            return
        try:
            runs = await self.controller.conversation_runs(conversation_id)
        except ValueError as error:
            # Damaged or cleared: say why, and let the next message start afresh.
            self.controller.conversation_id = None
            self._reset_context_usage()
            await screen.set_blocks(())
            self._show_job_lines()
            screen.show_notice(str(error))
            return
        evidence = {
            run.transcript.run.id: await self.controller.tool_evidence(
                run.transcript.run.id
            )
            for run in runs
        }
        try:
            source_names = {
                source.id: source.display_name
                for source in await self.controller.list_sources()
            }
        except Exception:
            # The steps still read; they only lose the source's name.
            source_names = {}
        blocks = project_conversation(
            runs,
            tool_pairs=evidence,
            source_names=source_names,
            jobs=await self.controller.conversation_jobs(conversation_id),
            routine_results=await self.controller.conversation_routine_results(
                conversation_id
            ),
            show_thinking=self.controller.show_model_thinking(),
        )
        for block in blocks:
            if block.tool_card is not None:
                block.tool_card.duration_ms = self._step_durations.get(
                    block.tool_card.call_id
                )
        await screen.set_blocks(blocks)
        self._show_job_lines()

    def _reset_context_usage(self) -> None:
        self._context_input_tokens = None
        self._context_conversation_id = self.controller.conversation_id

    def invalidate_completion_cache(self) -> None:
        self._completion_cache = None

    async def _load_completion_cache(
        self,
    ) -> tuple[
        tuple[tuple[str, str], ...],
        tuple[tuple[str, str, str], ...],
    ]:
        cached = self._completion_cache
        if cached is not None:
            return cached
        skill_matches: tuple[tuple[str, str], ...] = ()
        source_matches: tuple[tuple[str, str, str], ...] = ()
        if self.controller.agent is not None:
            try:
                skill_matches = await self.controller.skill_completions()
            except Exception:
                skill_matches = ()
            try:
                source_matches = source_override_completions(
                    await self.controller.list_sources(),
                    self.controller.source_types(),
                )
            except Exception:
                source_matches = ()
        cached = (skill_matches, source_matches)
        self._completion_cache = cached
        return cached

    async def completion_matches(self, prefix: str) -> tuple[tuple[str, str, str], ...]:
        if "\n" in prefix or not prefix.startswith(("/", "@")):
            return ()
        skill_matches, source_matches = await self._load_completion_cache()
        return matching_completions(
            prefix,
            skill_completions=skill_matches,
            source_completions=source_matches,
        )

    def chat(self) -> ChatScreen | None:
        if not self.screen_stack:
            return None
        if isinstance(self.screen, ChatScreen):
            return self.screen
        return None

    async def _refresh_status(
        self, *, running: bool | None = None, state: str = "ready"
    ) -> None:
        if running is not None:
            self._foreground_state = state if running else "ready"
        running = self._foreground_state != "ready"
        screen = self.chat()
        if screen is None or self.controller.agent is None:
            return
        too_small = (
            self.size.width < MIN_USABLE_COLUMNS or self.size.height < MIN_READY_ROWS
        )
        self._too_small = too_small
        # No host call here: status refreshes run on every run event.
        agent = self.controller.require_agent()
        profile = agent.model_profile
        screen.set_status(
            agent=agent.name,
            model=self.controller.model_label(),
            host=agent.connection,
            source=self._source_summary or "unavailable",
            state=(
                "queued behind background"
                if running and self._autonomous_run_ids
                else (
                    self._foreground_state
                    if running
                    else "background running" if self._autonomous_run_ids else "ready"
                )
            ),
            context_used=self._context_input_tokens,
            context_total=(
                profile.context_window_tokens if profile is not None else None
            ),
            scheduled=self._work_counts.get(WorkColumn.SCHEDULED, 0),
            running=self._work_counts.get(WorkColumn.RUNNING, 0),
            needs_you=self._work_counts.get(WorkColumn.NEEDS_YOU, 0),
            active_reports=len(self._autonomous_run_ids),
            source_count=self._source_count,
            too_small=too_small,
        )
        if too_small:
            screen.set_submitting(True)
        elif not running:
            screen.set_submitting(False)

    def on_resize(self) -> None:
        self.call_later(self._refresh_status)

    async def open_command_center_item(
        self, section: str, item_id: str | None, *, title: str = ""
    ) -> None:
        """Reuse owner screens without dispatching a model command or changing scope."""

        chat = self.chat()
        if (
            chat is None
            or self.controller.agent is None
            or chat.query_one(ApprovalPanel).blocking
            or (self._run_task is not None and not self._run_task.done())
        ):
            return
        try:
            if section == "sources":
                if item_id is None:
                    await self._add_source()
                else:
                    await self._manage_sources(item_id)
            elif section == "jobs" and item_id is not None:
                await self._await_modal(JobScreen(item_id))
            elif section == "routines" and item_id is not None:
                await self._await_modal(RoutineScreen(item_id))
            elif section == "result" and item_id is not None:
                await self._await_modal(ResultScreen(delivery_id=item_id, title=title))
            elif section == "artifacts" and item_id is not None:
                await self._await_modal(ArtifactScreen(item_id))
            elif section == "memory":
                await self._handle_command("/memory")
            await self.refresh_background_status(notify_new=False)
        except (UserInputError, ValueError, RuntimeError, OSError) as error:
            chat.show_notice(safe_display(str(error), maximum=512))
        finally:
            if self.chat() is chat:
                # Closing an item returns to the tab it was opened from; only
                # /memory answers in the chat.
                if section == "memory":
                    chat.action_focus_conversation()
                else:
                    chat.focus_section()

    async def _manage_conversation_permissions(self) -> None:
        """List what this conversation does without asking; choosing one revokes it."""

        while permissions := await self.controller.conversation_permissions():
            options = tuple(
                PickerOption(item.permission_id, conversation_permission_text(item))
                for item in permissions
            )
            chosen = await self._await_modal(
                SelectionScreen(
                    title="Without asking, in this conversation and its jobs",
                    options=options,
                    show_confirm_action=False,
                )
            )
            if chosen is None:
                return
            text = next(item.label for item in options if item.identity == chosen[0])
            if await self._await_modal(
                ConfirmScreen(f"Ask again before this?\n{text}")
            ):
                await self.controller.revoke_conversation_permission(chosen[0])
        chat = self.chat()
        if chat is not None:
            chat.show_notice("This conversation asks before every write and action.")

    async def dismiss_work_result(self, delivery_id: str) -> None:
        """Acknowledge one result from the work board, then refresh it."""

        chat = self.chat()
        if (
            chat is None
            or self.controller.agent is None
            or chat.query_one(ApprovalPanel).blocking
        ):
            return
        try:
            if await self.controller.acknowledge_delivery(delivery_id) is None:
                chat.show_notice("That result no longer exists.")
            await self.refresh_background_status(notify_new=False)
        except (ValueError, RuntimeError, OSError) as error:
            chat.show_notice(safe_display(str(error), maximum=512))

    def on_composer_submitted(self, event: ComposerSubmitted) -> None:
        # A command may await a modal result. Keep that wait out of the App's
        # message handler so key and mouse events can continue reaching the
        # modal screen.
        self.run_worker(
            self.submit_composer(event.text),
            name="composer-submit",
            group="foreground-interaction",
        )

    async def on_composer_stop_requested(self, _event: ComposerStopRequested) -> None:
        await self._settle_run()

    def send_queued(self) -> None:
        """Send what was typed during a run, once the chat is free to take it."""

        self.run_worker(
            self._send_queued(), name="composer-queued", group="foreground-interaction"
        )

    async def _send_queued(self) -> None:
        while (
            self._queued
            and (screen := self.chat()) is not None
            and self.controller.agent is not None
            and (self._run_task is None or self._run_task.done())
        ):
            text = self._queued.pop(0)
            screen.show_queued(self._queued)
            await self.submit_composer(text)

    def _return_queued(self) -> None:
        """A run that did not finish sends nothing unasked: the text comes back."""

        screen = self.chat()
        if screen is None or not self._queued:
            return
        composer = screen.composer()
        composer.load_text("\n".join((*self._queued, composer.text)).strip())
        self._queued.clear()
        screen.show_queued(self._queued)

    async def on_composer_limit_reached(self, _event: ComposerLimitReached) -> None:
        screen = self.chat()
        if screen is not None:
            screen.show_notice(
                f"Input is limited to {MAX_COMPOSER_CHARACTERS} characters."
            )

    def on_composer_exit_requested(self, _event: ComposerExitRequested) -> None:
        self.run_worker(
            self._request_exit(),
            name="exit-request",
            group="foreground-interaction",
        )

    async def submit_composer(self, raw: str) -> None:
        screen = self.chat()
        if screen is None or self._too_small:
            return
        if self.controller.agent is None:
            screen.show_notice(
                "Waiting for the agent to reopen. Your input has been kept."
            )
            return
        text = raw.strip()
        if not text:
            return
        if self._run_task is not None and not self._run_task.done():
            self._queued.append(text)
            screen.composer().clear()
            screen.show_queued(self._queued)
            return
        screen.composer().clear()
        screen.clear_notice()
        if text == "/files" or text.startswith("/files "):
            message = text.removeprefix("/files").strip()
            if not message:
                screen.show_notice("Usage: /files <question>")
                return
            await self._start_run(
                message,
                files_only=True,
                display=text,
                question=message,
            )
            return
        if text.startswith("/"):
            await self._handle_command(text)
            return
        try:
            message, source_id, _learn = await self.controller.prepare_message(text)
        except UserInputError as error:
            screen.show_notice(str(error))
            return
        await self._start_run(message, source_id=source_id, display=text, question=text)

    async def _handle_command(self, command: str) -> None:
        screen = self.chat()
        if screen is None:
            return
        self.invalidate_completion_cache()
        try:
            invocation = await self.controller.skill_invocation_message(command)
        except ValueError as error:
            screen.show_notice(str(error))
            return
        if invocation is not None and (
            command.startswith("/skills use") or command.split()[0] != "/skills"
        ):
            await self._start_run(invocation, display=command)
            return
        prior_conversation_id = self.controller.conversation_id
        try:
            outcome = await self.controller.dispatch_command(command)
        except (UserInputError, ValueError, RuntimeError, OSError) as error:
            screen.show_notice(str(error))
            return
        if self.controller.conversation_id != prior_conversation_id:
            screen.show_next_steps(False)
            self._reset_context_usage()
            await self._replace_conversation_transcript()
            await self._refresh_status()
            if outcome.kind == "notice" and screen.query_one(TranscriptView).is_empty:
                return  # the empty chat's home screen already says it
        if outcome.kind == "exit":
            await self._request_exit()
            return
        if outcome.kind == "run" and outcome.run_message is not None:
            await self._start_run(outcome.run_message, display=command)
            return
        if outcome.kind == "notice":
            screen.append_block(
                TranscriptBlock(
                    "notice",
                    # Counted: a freed outcome's id() is reused, which crashed here.
                    f"notice-{next(self._notice_numbers)}",
                    outcome.message,
                )
            )
            return
        if outcome.kind == "screen":
            try:
                await self._open_command_screen(
                    outcome.screen,
                    outcome.payload,
                    message=outcome.message,
                )
            except (UserInputError, ValueError, RuntimeError, OSError) as error:
                screen.show_notice(
                    sanitize_terminal_text(
                        str(error),
                        maximum=512,
                        preserve_lines=False,
                        fallback="Command failed.",
                    )
                )
            return
        if outcome.kind == "confirm":
            try:
                await self._open_command_screen(
                    outcome.screen,
                    outcome.payload,
                    message=outcome.message,
                )
            except (UserInputError, ValueError, RuntimeError, OSError) as error:
                screen.show_notice(
                    sanitize_terminal_text(
                        str(error),
                        maximum=512,
                        preserve_lines=False,
                        fallback="Command failed.",
                    )
                )

    async def _open_command_screen(
        self,
        screen_name: str | None,
        payload: dict[str, Any],
        message: str = "",
    ) -> None:
        if screen_name == "help":
            await self._await_modal(HelpScreen())
            return
        if screen_name == "schedule_prompt":
            when = await self._await_modal(
                ScheduleScreen(question=str(payload.get("question", "")))
            )
            if when is not None:
                await self._handle_command(f"/schedule {when}")
            return
        if screen_name == "source_setup":
            setup = SourceSetupScreen()
            await self._await_modal(setup)
            await self._reload_sources()
            await self._refresh_status()
            await self._show_home_guidance()
            chat = self.chat()
            if chat is not None and setup.connection_notice[0]:
                chat.show_notice(setup.connection_notice[0])
            return
        if screen_name == "source_edit":
            changed = await self._await_modal(
                SourceEditScreen(source_id=payload.get("source_id"))
            )
            if changed:
                self.controller.conversation_id = None
                self._reset_context_usage()
                await self._replace_conversation_transcript()
                chat = self.chat()
                if chat is not None:
                    summary = await self.controller.catalog_summary()
                    notice = "Source connection updated. Started a new conversation."
                    if summary.is_empty:
                        notice += (
                            " Catalog contains 0 resources; open /sources and choose "
                            "Edit to correct its scope."
                        )
                    chat.show_notice(notice)
            await self._show_home_guidance()
            await self._reload_sources()
            await self._refresh_status()
            return
        if screen_name == "model_setup":
            changed = await self._choose_model()
            if changed:
                await self.controller.reopen_agent(
                    observer=self._observer,
                    approval_handler=self.handle_approval,
                )
                self._reset_context_usage()
            # The model-thinking switch may have changed what answers show.
            await self._replace_conversation_transcript()
            await self._refresh_status()
            await self._show_home_guidance()
            return
        if screen_name == "permissions":
            await self._await_modal(
                PermissionsScreen(source_id=payload.get("source_id"))
            )
            return
        if screen_name == "mcp_management":
            result = await self._await_modal(MCPManagementScreen())
            await self._complete_mcp_screen(result)
            return
        if screen_name == "mcp_setup":
            result = await self._await_modal(MCPSetupScreen())
            await self._complete_mcp_screen(result)
            return
        if screen_name in {"sources", "work", "artifacts"}:
            # The tab is the page; its command only goes there.
            chat = self.chat()
            if chat is not None:
                chat.action_section(screen_name)
            return
        if screen_name == "catalog":
            await self._manage_sources(
                str(payload.get("source_id", "")),
                notice=message,
                notice_warning=bool(payload.get("catalog_notice_warning", False)),
            )
            if message:
                chat = self.chat()
                if chat is not None:
                    chat.show_notice(message)
            return

        if screen_name == "skill_create":
            await self._create_skill(str(payload.get("name", "")))
            return
        if screen_name == "skill_edit":
            await self._edit_skill(str(payload.get("name", "")))
            return
        if screen_name == "edit_memory":
            await self._edit_memory_target("memory")
            return
        if screen_name == "edit_user":
            await self._edit_memory_target("user")
            return
        if screen_name == "conversation_permissions":
            await self._manage_conversation_permissions()
            return
        if screen_name == "confirm_clear_conversations":
            accepted = await self._await_modal(ConfirmScreen(message))
            if accepted:
                outcome = await self.controller.clear_conversations()
                self._reset_context_usage()
                await self._replace_conversation_transcript()
                chat = self.chat()
                if chat is not None:
                    chat.show_notice(outcome.message)
            return
        if screen_name == "confirm_delete_agent":
            name = str(payload.get("name", ""))
            accepted = await self._await_modal(
                ConfirmScreen(message, expected_text=name)
            )
            if accepted:
                await self.controller.delete_open_agent()
                self.exit(0)
            return
        if screen_name == "confirm_detach_source":
            accepted = await self._await_modal(ConfirmScreen(message))
            if accepted:
                await self.controller.detach_source(str(payload["source_id"]))
                self.controller.conversation_id = None
                self._reset_context_usage()
                await self._replace_conversation_transcript()
                await self._reload_sources()
                await self._show_home_guidance()
            await self._refresh_status()
            return
        if screen_name == "confirm_revoke_mcp":
            accepted = await self._await_modal(ConfirmScreen(message))
            if accepted:
                notice = await self.controller.revoke_mcp_server(
                    str(payload["binding_id"])
                )
                chat = self.chat()
                if chat is not None:
                    chat.show_notice(notice)
            await self._refresh_status()
            return
        if screen_name == "confirm_delete_skill":
            accepted = await self._await_modal(ConfirmScreen(message))
            if accepted:
                name = str(payload["name"])
                deleted = await self.controller.delete_skill(name)
                chat = self.chat()
                if chat is not None:
                    chat.show_notice(
                        f"Skill {name!r} {'deleted' if deleted else 'not found'}."
                    )
            return
        if screen_name == "confirm_delete_semantic":
            accepted = await self._await_modal(ConfirmScreen(message))
            if accepted:
                annotation_id = str(payload["annotation_id"])
                deleted = await self.controller.delete_semantic_annotation(
                    annotation_id
                )
                chat = self.chat()
                if chat is not None:
                    chat.show_notice(
                        f"Semantic annotation {annotation_id!r} "
                        f"{'deleted' if deleted else 'not found'}."
                    )
            return

    async def _add_source(self) -> None:
        """Connect a source from the Sources tab, then open it."""

        known = {item.id for item in await self.controller.list_sources()}
        setup = SourceSetupScreen()
        if not await self._await_modal(setup):
            return
        await self._reload_sources()
        await self._refresh_status()
        notice, notice_warning = setup.connection_notice
        added = [
            item.id
            for item in await self.controller.list_sources()
            if item.active and item.id not in known
        ]
        if added:
            await self._manage_sources(
                added[0],
                notice=notice or "Source attached.",
                notice_warning=notice_warning,
            )

    async def _manage_sources(
        self,
        selected_source_id: str,
        *,
        notice: str = "",
        notice_warning: bool = False,
    ) -> None:
        """Show one source and carry out what is chosen for it, until closed."""

        while True:
            sources = tuple(
                source
                for source in await self.controller.list_sources()
                if source.active
            )
            source = next(
                (item for item in sources if item.id == selected_source_id),
                None,
            )
            if source is None:
                # Detached meanwhile: its tab no longer lists it either.
                await self._show_home_guidance()
                return
            # Every source's resources: a relationship can lead to another source.
            resources_by_source = await asyncio.gather(
                *(
                    self.controller.list_catalog_resources(source_id=item.id)
                    for item in sources
                )
            )
            resources = tuple(
                resource
                for source_resources in resources_by_source
                for resource in source_resources
            )
            action = await self._await_modal(
                CatalogScreen(
                    sources=(source,),
                    resources=resources,
                    notice=notice,
                    notice_warning=notice_warning,
                    initial_source_id=selected_source_id,
                )
            )
            notice = ""
            notice_warning = False
            if action is None:
                await self._show_home_guidance()
                return
            if not isinstance(action, SourceManagerAction):
                raise RuntimeError("invalid source manager action")

            if action.kind == "refresh":
                try:
                    refreshed = await self.controller.refresh_source(selected_source_id)
                    refreshed_resources = await self.controller.list_catalog_resources(
                        source_id=refreshed.id
                    )
                except (UserInputError, ValueError, RuntimeError, OSError) as error:
                    notice = sanitize_terminal_text(
                        str(error),
                        maximum=512,
                        preserve_lines=False,
                        fallback="Source refresh failed.",
                    )
                    notice_warning = True
                    continue
                noun = "resource" if len(refreshed_resources) == 1 else "resources"
                if refreshed_resources:
                    notice = (
                        "Catalog refresh succeeded · "
                        + safe_display(
                            refreshed.display_name,
                            fallback="source",
                        )
                        + f" · {len(refreshed_resources)} {noun}"
                    )
                else:
                    notice = (
                        "Catalog refresh completed, but found no resources · "
                        + safe_display(
                            refreshed.display_name,
                            fallback="source",
                        )
                        + " · choose Edit to review its schemas or path"
                    )
                    notice_warning = True
                continue

            if action.kind == "keep_current":
                try:
                    current = await self.controller.catalog_status(selected_source_id)
                    updated = await self.controller.set_keep_current(
                        selected_source_id, not current.keep_current
                    )
                except (UserInputError, ValueError, RuntimeError, OSError) as error:
                    notice = sanitize_terminal_text(
                        str(error),
                        maximum=512,
                        preserve_lines=False,
                        fallback="Could not change Keep current.",
                    )
                    notice_warning = True
                    continue
                notice = "Keep current is " + (
                    "on." if updated.keep_current else "off."
                )
                continue

            if action.kind == "edit":
                changed = await self._await_modal(
                    SourceEditScreen(source_id=selected_source_id)
                )
                if changed:
                    self.controller.conversation_id = None
                    self._reset_context_usage()
                    await self._replace_conversation_transcript()
                    notice = "Source connection updated. Started a new conversation."
                    await self._reload_sources()
                    await self._refresh_status()
                continue

            if action.kind == "permissions":
                changed = await self._await_modal(
                    PermissionsScreen(source_id=selected_source_id)
                )
                if changed:
                    notice = "Source permissions updated."
                continue

            if action.kind == "detach":
                accepted = await self._await_modal(
                    ConfirmScreen(
                        "Detach "
                        + safe_display(
                            source.display_name,
                            fallback="this source",
                        )
                        + " and delete its Daita-owned credential?"
                    )
                )
                if accepted:
                    await self.controller.detach_source(selected_source_id)
                    self.controller.conversation_id = None
                    self._reset_context_usage()
                    await self._replace_conversation_transcript()
                    await self._reload_sources()
                    await self._refresh_status()
                    await self._show_home_guidance()
                    chat = self.chat()
                    if chat is not None:
                        chat.show_notice(
                            safe_display(source.display_name, fallback="Source")
                            + " detached. Started a new conversation."
                        )
                    return
                continue

            raise RuntimeError("unknown source manager action")

    async def _complete_mcp_screen(self, result: str | None) -> None:
        chat = self.chat()
        if result == "active" and chat is not None:
            chat.show_notice("MCP tools activated.")
        elif result == "saved" and chat is not None:
            chat.show_notice("MCP server saved. Activation is pending; check /mcp.")
        await self._refresh_status()

    def _edit_document(self, seed: str) -> str:
        """Give the configured external editor temporary control of the terminal."""

        # Textual skips resuming the terminal if the suspended block raises, so the
        # error is held until the TUI is back (e.g. $EDITOR unset froze the TUI).
        failure: Exception | None = None
        edited = seed
        try:
            with self.suspend():
                try:
                    edited = self.controller.edit_document(seed)
                except Exception as error:
                    failure = error
        except SuspendNotSupported as error:
            raise RuntimeError("An external editor cannot open here.") from error
        if failure is not None:
            raise failure
        return edited

    async def _edit_memory_target(self, target: str) -> None:
        current = (
            await self.controller.read_memory()
            if target == "memory"
            else await self.controller.read_user_profile()
        )
        edited = self._edit_document(current)
        if target == "memory":
            await self.controller.set_memory(edited)
        else:
            await self.controller.set_user_profile(edited)
        chat = self.chat()
        if chat is not None:
            chat.show_notice(f"{target.capitalize()} updated.")

    async def _edit_skill(self, name: str) -> None:
        skill = await self.controller.read_skill(name)
        if skill is None:
            raise ValueError(f"skill not found: {name}")
        document = render_skill_editor_document(
            skill.name,
            skill.description,
            skill.instructions,
        )
        edited = self._edit_document(document)
        description, instructions = parse_skill_editor_document(name, edited)
        changed = await self.controller.save_skill(name, description, instructions)
        chat = self.chat()
        if chat is not None:
            chat.show_notice(f"Skill {name!r} {'updated' if changed else 'unchanged'}.")

    async def _create_skill(self, requested_name: str) -> None:
        name = requested_name.strip()
        if not name:
            selected = await self._await_modal(SkillNameScreen())
            if selected is None:
                return
            name = selected
        if await self.controller.read_skill(name) is not None:
            raise ValueError(f"skill already exists: {name}")
        seed = render_skill_editor_document(
            name,
            SKILL_DESCRIPTION_PLACEHOLDER,
            SKILL_INSTRUCTIONS_PLACEHOLDER,
        )
        draft = seed
        while True:
            edited = self._edit_document(draft)
            if edited == seed:
                chat = self.chat()
                if chat is not None:
                    chat.show_notice(
                        "Skill creation cancelled; template was unchanged."
                    )
                return
            try:
                description, instructions = parse_skill_editor_document(name, edited)
                if description == SKILL_DESCRIPTION_PLACEHOLDER:
                    raise ValueError("replace the description placeholder")
                if instructions == SKILL_INSTRUCTIONS_PLACEHOLDER:
                    raise ValueError("replace the instructions placeholder")
                if await self.controller.read_skill(name) is not None:
                    raise ValueError(f"skill already exists: {name}")
                changed = await self.controller.save_skill(
                    name,
                    description,
                    instructions,
                )
                if not changed:
                    raise RuntimeError("new skill was not persisted")
            except ValueError as error:
                reopen = await self._await_modal(
                    ConfirmScreen(
                        "Skill document is invalid: "
                        + sanitize_terminal_text(
                            str(error),
                            maximum=320,
                            preserve_lines=False,
                            fallback="invalid document",
                        )
                        + "\nReopen $EDITOR?"
                    )
                )
                if not reopen:
                    return
                draft = edited
                continue
            chat = self.chat()
            if chat is not None:
                chat.show_notice(f"Skill {name!r} created. Invoke it with /{name}.")
            return

    async def _start_run(
        self,
        message: str,
        *,
        source_id: str | None = None,
        files_only: bool = False,
        display: str | None = None,
        question: str | None = None,
    ) -> None:
        """Start one foreground run; ``question`` marks an answer to act on."""

        if self._run_task is not None and not self._run_task.done():
            return
        screen = self.chat()
        if screen is None:
            return
        screen.show_next_steps(False)
        self._pending_question = question
        pending_user_identity = f"user-{id(message)}"
        self._pending_user_identity = pending_user_identity
        screen.append_block(
            TranscriptBlock(
                "user",
                pending_user_identity,
                sanitize_terminal_text(
                    display or message,
                    maximum=MAX_COMPOSER_CHARACTERS,
                    preserve_lines=True,
                    fallback="",
                ),
            )
        )
        screen.set_submitting(True)
        if self.controller.conversation_id != self._context_conversation_id:
            self._reset_context_usage()
        screen.set_activity("Thinking", restart=True)
        self._partial_text = ""
        self._partial_call = (None, 0)
        self._foreground_run_id = None
        self._foreground_tools.clear()
        agent = self.controller.require_agent()
        scope = () if source_id is None else (source_id,)
        learning = isinstance(message, LearningInvocation)
        # /learn needs the explicit-learning run so semantic_save is offered.
        call = (
            agent.learn(
                str(message),  # the marker type has no host wire codec
                conversation_id=self.controller.conversation_id,
                source_scope_ids=scope,
            )
            if learning
            else agent.run(
                message,
                conversation_id=self.controller.conversation_id,
                source_scope_ids=scope,
                files_only=files_only,
            )
        )
        self._run_task = asyncio.create_task(
            self._execute_run(call, learning=learning), name="daita-agent-run"
        )
        self._run_task.add_done_callback(self._on_run_done)
        await self._refresh_status(running=True, state="thinking")

    async def _execute_run(self, call: Awaitable[LoopExit], *, learning: bool) -> None:
        try:
            try:
                result = await call
            finally:
                # Events reach the window after the result does: text and steps
                # still on their way must not reopen the live view.
                self._run_ended = True
            await self._settle_result(result, learning=learning)
        except asyncio.CancelledError:
            screen = self.chat()
            if screen is not None and not self._shutting_down:
                screen.remove_block(self._partial_identity)
                screen.clear_activity()
                await self._replace_conversation_transcript()
                screen.show_notice("Run cancelled.")
            self._return_queued()
            raise
        except Exception as error:
            screen = self.chat()
            if screen is not None:
                screen.remove_block(self._partial_identity)
                screen.clear_activity()
                screen.show_notice(
                    sanitize_terminal_text(
                        str(error),
                        maximum=512,
                        preserve_lines=False,
                        fallback="Run failed.",
                    )
                )
            self._return_queued()
        finally:
            self._foreground_run_id = None
            self._run_ended = False
            self._foreground_tools.clear()
            self.invalidate_completion_cache()
            chat = self.chat()
            if chat is not None:
                chat.clear_activity()
                chat.set_submitting(False)
            await self._refresh_status(running=False)

    def _on_run_done(self, task: asyncio.Task[None]) -> None:
        if not task.cancelled() and not self._shutting_down:
            self.send_queued()

    async def _settle_result(self, result: LoopExit, *, learning: bool = False) -> None:
        self.controller.conversation_id = result.conversation_id
        self._context_conversation_id = result.conversation_id
        question, self._pending_question = self._pending_question, None
        if result.kind is LoopExitKind.COMPLETED and question is not None:
            self.controller.last_answer = (
                result.conversation_id,
                result.run_id,
                question,
            )
        screen = self.chat()
        if screen is None:
            return
        screen.show_next_steps(
            result.kind is LoopExitKind.COMPLETED and question is not None
        )
        screen.remove_block(self._partial_identity)
        if self._pending_user_identity is not None:
            screen.remove_block(self._pending_user_identity)
            self._pending_user_identity = None
        self._partial_text = ""
        # The saved steps take the place of the live ones.
        screen.clear_activity()
        await self._replace_conversation_transcript()
        if result.kind is LoopExitKind.COMPLETED and result.final_text:
            # Canonical assistant text is already in the transcript.
            pass
        for notice in await self.controller.artifact_notices(result):
            screen.append_block(
                TranscriptBlock(
                    "notice", f"artifact-{result.run_id}-{id(notice)}", notice
                )
            )
        if learning and not await self.controller.learning_saved(result.run_id):
            screen.append_block(
                TranscriptBlock(
                    "notice",
                    f"learning-{result.run_id}",
                    "Nothing was saved. Daita keeps what you teach only after "
                    "you approve a change.",
                )
            )
        summary = await self.controller.require_agent().analysis_usage(result.run_id)
        if summary is not None and not (
            summary["processes_reaped"] and summary["scratch_deleted"]
        ):
            cleanup_issues = []
            if not summary["processes_reaped"]:
                cleanup_issues.append("worker shutdown could not be verified")
            if not summary["scratch_deleted"]:
                cleanup_issues.append("temporary file deletion could not be verified")
            screen.append_block(
                TranscriptBlock(
                    "notice",
                    f"analysis-{result.run_id}",
                    f"Python cleanup incomplete: {'; '.join(cleanup_issues)}.",
                )
            )
        await self._offer_background_host(result.run_id)

    async def _offer_background_host(self, run_id: str) -> None:
        """Once, after a run creates a routine, offer the login service (§12.2)."""

        if not self.controller.background_offer_due():
            return
        if not await self.controller.created_routine(run_id):
            return
        accepted = await self._await_modal(
            ConfirmScreen(
                "Keep Daita running in the background after you close this "
                "window?\nRoutines then run while no window is open "
                "(daita host install). You won't be asked again."
            )
        )
        try:
            # No polling meanwhile: a poll could start a host while the
            # service takes over.
            async with self._background_refresh_lock:
                notes = await self.controller.answer_background_offer(accepted)
        except (ValueError, RuntimeError, OSError) as error:
            notes = [f"Could not install the Daita host service: {error}"]
        screen = self.chat()
        if screen is not None and notes:
            screen.show_notice(
                sanitize_terminal_text(
                    " ".join(notes),
                    maximum=512,
                    preserve_lines=False,
                    fallback="Daita host service installed.",
                )
            )

    async def on_observer_event(self, message: ObserverEvent) -> None:
        if self._shutting_down:
            return
        event = message.event
        if not event.started_by_person:
            if event.kind is AgentEventKind.RUN_STARTED:
                self._autonomous_run_ids.add(event.run_id)
                await self._refresh_status()
            elif event.kind is AgentEventKind.RUN_COMPLETED:
                self._autonomous_run_ids.discard(event.run_id)
                await self._refresh_status()
                self._schedule_background_refresh(notify_new=True)
            return
        if event.kind is AgentEventKind.RUN_STARTED:
            if self._run_task is not None and not self._run_task.done():
                self._foreground_run_id = event.run_id
            return
        if event.run_id != self._foreground_run_id:
            return
        if self._run_ended and event.kind is not AgentEventKind.MODEL_COMPLETED:
            return
        screen = self.chat()
        if screen is None:
            return
        if event.kind is AgentEventKind.ANALYSIS_UPDATED:
            cpu = event.data.get("user_cpu_seconds")
            memory = event.data.get("peak_rss_bytes")
            cpu_text = f"{cpu:.2f}s" if isinstance(cpu, (int, float)) else "unavailable"
            memory_text = (
                f"{memory / (1024 * 1024):.1f} MiB"
                if isinstance(memory, (int, float))
                else "unavailable"
            )
            screen.set_activity(f"Python · CPU {cpu_text} · peak memory {memory_text}")
            return
        if event.kind is AgentEventKind.MODEL_TEXT_DELTA:
            fragment = event.data.get("text")
            if isinstance(fragment, str) and fragment:
                call = event.data.get("model_call_index")
                if call != self._partial_call[0]:
                    self._partial_call = (call, len(self._partial_text))
                self._partial_text += fragment
                screen.replace_partial(
                    self._partial_identity,
                    render_model_answer(self._partial_text),
                )
                screen.set_activity("Writing answer")
            return
        if event.kind is AgentEventKind.MODEL_TEXT_DISCARDED:
            streamed_call, start = self._partial_call
            if streamed_call == event.data.get("model_call_index"):
                self._partial_text = self._partial_text[:start]
                if self._partial_text:
                    screen.replace_partial(
                        self._partial_identity,
                        render_model_answer(self._partial_text),
                    )
                else:
                    screen.remove_block(self._partial_identity)
                screen.set_activity("Retrying a stalled reply")
            return
        if event.kind is AgentEventKind.MODEL_COMPLETED:
            context_input_tokens = event.data.get("context_input_tokens")
            if (
                isinstance(context_input_tokens, int)
                and not isinstance(context_input_tokens, bool)
                and context_input_tokens >= 0
            ):
                self._context_input_tokens = context_input_tokens or None
            if not self._run_ended:
                await self._refresh_status(running=True, state="working")
            return
        if event.kind is AgentEventKind.TOOL_STARTED:
            raw_tool_name = (
                event.data.get("tool_name") or event.data.get("capability_id") or "tool"
            )
            tool_name = raw_tool_name if isinstance(raw_tool_name, str) else "tool"
            activity = {
                "toolbox_search": "Searching toolboxes",
                "toolbox_load": "Loading selected tools",
                "file_search": "Searching files",
                "file_read": "Reading file",
                "catalog_search": "Searching catalog",
                "catalog_describe": "Describing catalog",
                "data_query": "Querying data source",
                "data_write": "Writing data",
                "python_execute": "Running Python",
                "artifact_create": "Creating artifact",
                "file_edit": "Editing local file",
                "file_write": "Writing file",
                "artifact_save_local": "Publishing local artifact",
            }.get(
                tool_name,
                f"Using {capability_label(tool_name)}",
            )
            call_id = event.data.get("call_id")
            if isinstance(call_id, str):
                self._foreground_tools[call_id] = activity
                screen.step_started(call_id, capability_label(tool_name))
            screen.set_activity(activity)
            await self._refresh_status(running=True, state=activity.casefold())
            return
        if event.kind is AgentEventKind.TOOL_COMPLETED:
            call_id = event.data.get("call_id")
            if isinstance(call_id, str):
                self._foreground_tools.pop(call_id, None)
                duration_ms = event.data.get("duration_ms")
                if isinstance(duration_ms, int) and not isinstance(duration_ms, bool):
                    self._step_durations[call_id] = duration_ms
                screen.step_finished(
                    call_id,
                    success=event.data.get("success") is not False,
                    duration_ms=duration_ms,
                )
            screen.set_activity(
                next(reversed(self._foreground_tools.values()))
                if self._foreground_tools
                else "Waiting for model"
            )
            await self._refresh_status(running=True, state="working")
            return
        if event.kind is AgentEventKind.APPROVAL_REQUESTED:
            editing = event.data.get("tool_name") in {
                "artifact_save_local",
                "file_edit",
                "file_write",
            }
            screen.set_activity(
                "Review local file change" if editing else "Waiting for approval"
            )
            await self._refresh_status(
                running=True,
                state="edit approval" if editing else "approval",
            )
            return
        if event.kind is AgentEventKind.APPROVAL_DECIDED:
            screen.set_activity("Applying decision")
            await self._refresh_status(running=True, state="working")
            return
        if event.kind is AgentEventKind.RUN_COMPLETED:
            self._foreground_run_id = None
            self._foreground_tools.clear()
            screen.clear_activity()
            await self._refresh_status(running=False)

    async def copy_or_cancel(self) -> None:
        if self._run_task is not None and not self._run_task.done():
            await self._settle_run()
            return
        screen = self.chat()
        if screen is None:
            return
        text = screen.get_selected_text() or ""
        await self._deliver_clipboard_text(text)

    def copy_to_clipboard(self, text: str) -> None:
        """Use Daita's terminal-aware clipboard path for every screen."""

        # Preserve Textual's local clipboard so copied input can still be pasted
        # within the app while the platform delivery runs asynchronously.
        self._clipboard = text
        self.run_worker(
            self._deliver_clipboard_text(text),
            name="clipboard-copy",
            group="clipboard",
            exclusive=True,
            exit_on_error=False,
        )

    async def _deliver_clipboard_text(self, text: str) -> None:
        result = await deliver_clipboard(text)
        screen = self.chat()
        if screen is not None:
            screen.show_notice(result.message)
            return
        self.notify(
            result.message,
            title="Clipboard",
            severity="information" if result.status == "success" else "warning",
            markup=False,
        )

    async def _request_exit(self) -> None:
        # An active run keeps going in the host; reopening Daita shows it.
        self.exit(self._exit_code)

    async def action_quit(self) -> None:
        await self._request_exit()


async def run_daita_app(
    *,
    root: str | Path | None = None,
    workspace: LocalWorkspace,
    agent_name: str | None = None,
    conversation_id: str | None = None,
) -> int:
    app = DaitaApp(
        root=root,
        workspace=workspace,
        agent_name=agent_name,
        conversation_id=conversation_id,
    )
    result = await app.run_async()
    if app._startup_error is not None:
        raise app._startup_error
    if app.return_code not in (None, 0):
        print("Daita terminal UI failed:", file=sys.stderr)
        # Textual captures message-handler exceptions instead of raising them
        # from run_async(). Print the original traceback after terminal restore.
        error = getattr(app, "_exception", None)
        if isinstance(error, BaseException):
            traceback.print_exception(error, file=sys.stderr)
        else:
            print(f"Textual exit code: {app.return_code}", file=sys.stderr)
        return app.return_code
    return 0 if result is None else int(result)
