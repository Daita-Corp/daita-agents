"""Component-owned tests split from ``test_screens.py``."""

from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import replace
from datetime import timedelta

from textual.widgets import Markdown

from daita import ConversationRun, JobState, Transcript
from daita.llm.models import CanonicalMessage, MessageRole, TextBlock, ToolCall
from daita.loop.models import RunInput
from daita.tui.models import CommandOutcome
from daita.tui.projection import project_conversation
from daita.tui.widgets.status import NoticeBar
from tests.support.host import StartHost, host_workspace, remote_agent
from tests.tui._support import (
    MAX_CLIPBOARD_UTF8_BYTES,
    MAX_COMPOSER_CHARACTERS,
    UTC,
    ActivityBar,
    AgentEvent,
    AgentEventKind,
    ChatScreen,
    ClipboardResult,
    Composer,
    ConfirmScreen,
    DaitaApp,
    FinishReason,
    FrozenJsonObject,
    LoopExit,
    MockModelProvider,
    ModelResponse,
    ObserverEvent,
    Offset,
    Selection,
    Static,
    ToolCard,
    ToolCardDetails,
    ToolCardState,
    TranscriptBlock,
    TranscriptView,
    _mock_profile,
    _tui_delivery_view,
    _tui_job,
    clipboard_mechanism,
    context_window_text,
    datetime,
    deliver_clipboard,
    format_token_count,
    osc52_sequence,
    pytest,
    sanitize_terminal_text,
    settle_until,
    workspace_for,
)


def test_sanitize_strips_terminal_controls_and_bounds_text():
    assert (
        sanitize_terminal_text(
            "ok\x1b[31msecret\x07",
            maximum=32,
            preserve_lines=False,
            fallback="x",
        )
        == "ok?[31msecret?"
    )
    assert sanitize_terminal_text(
        "a" * 20,
        maximum=10,
        preserve_lines=False,
        fallback="x",
    ).endswith("...")


def test_clipboard_mechanism_and_osc52_bounds():
    assert clipboard_mechanism(platform="darwin", environ={}) == "pbcopy"
    assert clipboard_mechanism(platform="linux", environ={}) == "osc52"
    assert (
        clipboard_mechanism(
            platform="darwin",
            environ={"SSH_TTY": "/dev/pts/1"},
        )
        == "osc52"
    )
    payload = b"hello"
    assert "52;c;" in osc52_sequence(payload, tmux=False)
    with pytest.raises(ValueError):
        osc52_sequence(b"x" * (MAX_CLIPBOARD_UTF8_BYTES + 1), tmux=False)


async def test_clipboard_reports_empty_and_oversize_truthfully():
    assert await deliver_clipboard("") == ClipboardResult(
        "failure",
        "none",
        "Copy failed: selection is empty.",
    )
    huge = "é" * (MAX_CLIPBOARD_UTF8_BYTES // 2 + 1)
    result = await deliver_clipboard(huge)
    assert result.status == "failure"
    assert "64 KiB" in result.message


def test_context_window_copy_is_compact_exact_and_warns_near_capacity():
    assert format_token_count(999) == "999"
    assert format_token_count(8_500) == "8.5K"
    assert format_token_count(32_000) == "32K"
    assert format_token_count(1_050_000) == "1.1M"
    assert context_window_text(None, 32_000).plain == ""
    healthy = context_window_text(8_500, 32_000)
    warning = context_window_text(25_000, 32_000)
    critical = context_window_text(30_000, 32_000)
    assert healthy.plain == "ctx 27%"
    assert healthy.style == "dim"
    assert warning.style == "yellow"
    assert critical.style == "red"
    with pytest.raises(ValueError):
        format_token_count(-1)


def test_answer_summary_reports_time_and_tokens():
    from datetime import timedelta

    from daita import LoopExitKind, Transcript
    from daita.llm.models import ModelUsage
    from daita.loop.models import RunInput
    from daita.tui.projection import run_summary_text

    started = datetime(2026, 10, 1, 9, 0, tzinfo=UTC)
    transcript = Transcript(
        run=RunInput(id="run-1", agent_id="agent", message="q", created_at=started)
    )
    result = LoopExit(
        run_id="run-1",
        conversation_id="conversation-1",
        kind=LoopExitKind.COMPLETED,
        reason="done",
        created_at=started + timedelta(seconds=4.1),
        final_text="answer",
        usage=ModelUsage(input_tokens=3_000, output_tokens=200),
    )
    # The steps above an answer say what ran; this line says what it cost.
    assert run_summary_text(result, transcript) == "4.1s · 3.2K tokens"


@pytest.mark.tui_driven
async def test_live_activity_and_exact_model_context_update_from_observation(
    start_host: StartHost,
):
    provider = MockModelProvider(
        (
            ModelResponse(
                finish_reason=FinishReason.STOP,
                text="unused",
            ),
        )
    )
    profile = _mock_profile(provider)
    harness = await start_host(model=provider, agent_options={"model_profile": profile})
    opened = await remote_agent(harness, "observed-agent")
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened
    try:
        async with app.run_test(size=(100, 30)) as pilot:
            await app._show_chat()
            await pilot.pause()
            chat = app.chat()
            assert chat is not None
            activity = chat.query_one(ActivityBar)
            context = chat.query_one("#context-window", Static)
            assert str(context.content) == "" and not context.display

            pending_run = asyncio.create_task(asyncio.sleep(3600))
            app._run_task = pending_run
            await app.on_observer_event(
                ObserverEvent(
                    AgentEvent(
                        kind=AgentEventKind.RUN_STARTED,
                        occurred_at=datetime.now(UTC),
                        run_id="run-live",
                        conversation_id="conversation-live",
                        data=FrozenJsonObject.from_mapping({"agent_id": opened.id}),
                    )
                )
            )
            pending_run.cancel()
            await asyncio.gather(pending_run, return_exceptions=True)
            chat.set_activity("Thinking", restart=True)
            await app.on_observer_event(
                ObserverEvent(
                    AgentEvent(
                        kind=AgentEventKind.TOOL_COMPLETED,
                        occurred_at=datetime.now(UTC),
                        run_id="run-background",
                        conversation_id="conversation-live",
                        data=FrozenJsonObject.from_mapping(
                            {
                                "tool_name": "internal:profile",
                                "call_id": "call-background",
                            }
                        ),
                    )
                )
            )
            assert "Thinking" in str(activity.content)
            delta = AgentEvent(
                kind=AgentEventKind.MODEL_TEXT_DELTA,
                occurred_at=datetime.now(UTC),
                run_id="run-live",
                conversation_id="conversation-live",
                data=FrozenJsonObject.from_mapping(
                    {"model_call_index": 1, "text": "Streaming answer"}
                ),
            )
            await app.on_observer_event(ObserverEvent(delta))
            assert activity.display is True
            assert "Writing answer" in str(activity.content)
            assert "Streaming answer" in chat.query_one(TranscriptView).copy_text()

            await app.on_observer_event(
                ObserverEvent(
                    AgentEvent(
                        kind=AgentEventKind.MODEL_TEXT_DELTA,
                        occurred_at=datetime.now(UTC),
                        run_id="run-live",
                        conversation_id="conversation-live",
                        data=FrozenJsonObject.from_mapping(
                            {"model_call_index": 1, "text": " with **details**"}
                        ),
                    )
                )
            )
            await pilot.pause()
            transcript = chat.query_one(TranscriptView)
            assert "Streaming answer with **details**" in transcript.copy_text()
            partial = transcript.query_one("#block-assistant-partial", Markdown)
            await settle_until(pilot, lambda: partial.source.endswith("details**"))
            assert partial.source == "Streaming answer with **details**"

            # A retried call drops only its own text, not an earlier call's.
            def second_call(kind: AgentEventKind, **data: object) -> ObserverEvent:
                return ObserverEvent(
                    AgentEvent(
                        kind=kind,
                        occurred_at=datetime.now(UTC),
                        run_id="run-live",
                        conversation_id="conversation-live",
                        data=FrozenJsonObject.from_mapping(
                            {"model_call_index": 2, **data}
                        ),
                    )
                )

            delta_kind = AgentEventKind.MODEL_TEXT_DELTA
            await app.on_observer_event(second_call(delta_kind, text=" half"))
            await app.on_observer_event(
                second_call(AgentEventKind.MODEL_TEXT_DISCARDED)
            )
            await app.on_observer_event(second_call(delta_kind, text=" whole"))
            await pilot.pause()
            # Text that was taken back is rendered again from the start.
            partial = transcript.query_one("#block-assistant-partial", Markdown)
            await settle_until(pilot, lambda: partial.source.endswith("whole"))
            assert partial.source == "Streaming answer with **details** whole"

            completed = AgentEvent(
                kind=AgentEventKind.MODEL_COMPLETED,
                occurred_at=datetime.now(UTC),
                run_id="run-live",
                conversation_id="conversation-live",
                data=FrozenJsonObject.from_mapping(
                    {
                        "provider_id": provider.provider_id,
                        "model_call_index": 1,
                        "has_text": True,
                        "has_tool_calls": False,
                        "duration_ms": 12,
                        "input_tokens": 8_500,
                        "context_input_tokens": 8_500,
                        "output_tokens": 50,
                    }
                ),
            )
            await app.on_observer_event(ObserverEvent(completed))
            await pilot.pause()
            assert "ctx 27%" in str(context.content)

            for tool_name, expected in (
                ("toolbox_search", "Searching toolboxes"),
                ("toolbox_load", "Loading selected tools"),
                ("file_search", "Searching files"),
                ("file_read", "Reading file"),
                ("python_execute", "Running Python"),
                ("file_edit", "Editing local file"),
                ("artifact_save_local", "Publishing local artifact"),
            ):
                started = AgentEvent(
                    kind=AgentEventKind.TOOL_STARTED,
                    occurred_at=datetime.now(UTC),
                    run_id="run-live",
                    conversation_id="conversation-live",
                    data=FrozenJsonObject.from_mapping(
                        {"tool_name": tool_name, "call_id": f"call-{tool_name}"}
                    ),
                )
                await app.on_observer_event(ObserverEvent(started))
                assert expected in str(activity.content)
                assert (
                    expected.casefold()
                    not in str(
                        chat.query_one("#status-primary", Static).content
                    ).casefold()
                )
                await app.on_observer_event(
                    ObserverEvent(
                        AgentEvent(
                            kind=AgentEventKind.TOOL_COMPLETED,
                            occurred_at=datetime.now(UTC),
                            run_id="run-live",
                            conversation_id="conversation-live",
                            data=FrozenJsonObject.from_mapping(
                                {"tool_name": tool_name, "call_id": f"call-{tool_name}"}
                            ),
                        )
                    )
                )
                assert "Waiting for model" in str(activity.content)
                assert "[working]" not in str(
                    chat.query_one("#status-primary", Static).content
                )

            for tool_name, call_id in (
                ("data_query", "call-live"),
                ("file_read", "call-file"),
            ):
                await app.on_observer_event(
                    ObserverEvent(
                        AgentEvent(
                            kind=AgentEventKind.TOOL_STARTED,
                            occurred_at=datetime.now(UTC),
                            run_id="run-live",
                            conversation_id="conversation-live",
                            data=FrozenJsonObject.from_mapping(
                                {"tool_name": tool_name, "call_id": call_id}
                            ),
                        )
                    )
                )

            tool_completed = AgentEvent(
                kind=AgentEventKind.TOOL_COMPLETED,
                occurred_at=datetime.now(UTC),
                run_id="run-live",
                conversation_id="conversation-live",
                data=FrozenJsonObject.from_mapping(
                    {
                        "tool_name": "data_query",
                        "capability_id": "data.query",
                        "call_id": "call-live",
                        "duration_ms": 10,
                        "is_error": False,
                        "error_code": None,
                    }
                ),
            )
            await app.on_observer_event(ObserverEvent(tool_completed))
            assert "Reading file" in str(activity.content)
            # The run's finished steps share one line in the conversation.
            await pilot.pause()
            (steps,) = chat.query(".tool-line.-live").results(Static)
            assert str(steps.content).endswith("· Query data")
            await app.on_observer_event(
                ObserverEvent(
                    AgentEvent(
                        kind=AgentEventKind.TOOL_COMPLETED,
                        occurred_at=datetime.now(UTC),
                        run_id="run-live",
                        conversation_id="conversation-live",
                        data=FrozenJsonObject.from_mapping(
                            {
                                "tool_name": "file_read",
                                "call_id": "call-file",
                                "success": False,
                            }
                        ),
                    )
                )
            )
            assert "Waiting for model" in str(activity.content)
            await pilot.pause()
            # A later step joins that line, which also says what failed.
            (steps,) = chat.query(".tool-line.-live").results(Static)
            assert str(steps.content).endswith("· 1 failed")

            run_completed = AgentEvent(
                kind=AgentEventKind.RUN_COMPLETED,
                occurred_at=datetime.now(UTC),
                run_id="run-live",
                conversation_id="conversation-live",
                data=FrozenJsonObject.from_mapping({"exit_kind": "completed"}),
            )
            await app.on_observer_event(ObserverEvent(run_completed))
            assert activity.display is False
            app.exit(0)
    finally:
        await opened.close()


@pytest.mark.tui_driven
async def test_composer_submit_runs_agent_once(start_host: StartHost):
    from datetime import UTC, datetime

    from daita import LoopExit, LoopExitKind
    from daita.tui.screens.chat import ChatScreen

    harness = await start_host()
    opened = await remote_agent(harness, "ready")
    calls: list[str] = []

    async def fake_run(message: str, **_kwargs: object) -> LoopExit:
        calls.append(message)
        return LoopExit(
            run_id="run-test",
            conversation_id="conv-test",
            kind=LoopExitKind.COMPLETED,
            reason="done",
            created_at=datetime.now(UTC),
            final_text="one answer",
        )

    opened.run = fake_run  # type: ignore[method-assign]
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened
    try:
        async with app.run_test(size=(80, 24)) as pilot:
            await app._show_chat()
            await pilot.pause()
            assert isinstance(app.screen, ChatScreen)
            await app.submit_composer("what is ready?")
            assert app._run_task is not None
            await app._run_task
            await pilot.pause()
            assert calls == ["what is ready?"]
            assert MAX_COMPOSER_CHARACTERS == 16_384
            app.exit(0)
    finally:
        await opened.close()


@pytest.mark.tui_driven
async def test_text_that_arrives_after_the_run_ended_does_not_reopen_the_answer(
    start_host: StartHost,
):
    from daita import LoopExitKind

    harness = await start_host()
    opened = await remote_agent(harness, "late-text")
    answer: asyncio.Future[LoopExit] = asyncio.get_running_loop().create_future()
    settling, proceed = asyncio.Event(), asyncio.Event()

    async def fake_run(message: str, **_kwargs: object) -> LoopExit:
        return await answer

    async def paused_runs(
        conversation_id: str, *, caller_principal_id: str | None = None
    ) -> tuple[ConversationRun, ...]:
        settling.set()
        await proceed.wait()
        return ()

    opened.run = fake_run  # type: ignore[method-assign]
    opened.conversation_runs = paused_runs  # type: ignore[method-assign]
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened

    def event(kind: AgentEventKind, **data: object) -> ObserverEvent:
        return ObserverEvent(
            AgentEvent(
                kind=kind,
                occurred_at=datetime.now(UTC),
                run_id="run-late",
                conversation_id="conv-late",
                data=FrozenJsonObject.from_mapping(data),
            )
        )

    try:
        async with app.run_test(size=(80, 24)) as pilot:
            await app._show_chat()
            await pilot.pause()
            await app.submit_composer("how do the tables relate?")
            await app.on_observer_event(
                event(AgentEventKind.RUN_STARTED, agent_id=opened.id)
            )
            delta = AgentEventKind.MODEL_TEXT_DELTA
            await app.on_observer_event(
                event(delta, model_call_index=1, text="Half an answer")
            )
            await pilot.pause()
            chat = app.chat()
            assert chat is not None
            transcript = chat.query_one(TranscriptView)
            assert "Half an answer" in transcript.copy_text()

            answer.set_result(
                LoopExit(
                    run_id="run-late",
                    conversation_id="conv-late",
                    kind=LoopExitKind.COMPLETED,
                    reason="done",
                    created_at=datetime.now(UTC),
                    final_text="Half an answer, and the rest",
                )
            )
            await settling.wait()
            # The result is in and the live answer is closed; its last text lands now.
            await app.on_observer_event(
                event(delta, model_call_index=1, text=", and the rest")
            )
            assert "and the rest" not in transcript.copy_text()
            proceed.set()
            assert app._run_task is not None
            await app._run_task
            await pilot.pause()
            app.exit(0)
    finally:
        await opened.close()


@pytest.mark.tui_driven
async def test_chat_accumulates_and_resumes_the_full_conversation_transcript(
    start_host: StartHost,
):
    provider = MockModelProvider(
        (
            ModelResponse(finish_reason=FinishReason.STOP, text="First answer"),
            ModelResponse(finish_reason=FinishReason.STOP, text="Second answer"),
        )
    )
    harness = await start_host(
        model=provider, agent_options={"model_profile": _mock_profile(provider)}
    )
    opened = await remote_agent(harness, "conversation-transcript")
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened
    try:
        async with app.run_test(size=(80, 18)) as pilot:
            await app._show_chat()
            await app.submit_composer("First question")
            assert app._run_task is not None
            await app._run_task
            await pilot.pause()
            conversation_id = app.controller.conversation_id
            assert conversation_id is not None

            await app.submit_composer("Second question")
            assert app._run_task is not None
            await app._run_task
            await pilot.pause()

            chat = app.chat()
            assert chat is not None
            # Each answer says what it cost; only the latest offers its commands.
            await settle_until(pilot, lambda: len(chat.query(".answer-actions")) == 2)
            assert [line.display for line in chat.query(".answer-actions")] == [
                False,
                True,
            ]
            assert len(chat.query(".answer-stats")) == 2
            last_run = app.controller.last_answer
            assert last_run is not None
            assert last_run[0] == conversation_id
            assert last_run[2] == "Second question"

            scheduled = await app.controller.dispatch_command("/schedule every monday")
            assert scheduled.kind == "run" and scheduled.run_message is not None
            assert "'Second question' on this schedule: every monday" in (
                scheduled.run_message
            )
            assert "routine_save" in scheduled.run_message
            prompt = await app.controller.dispatch_command("/schedule")
            assert prompt.screen == "schedule_prompt"
            assert prompt.payload == {"question": "Second question"}
            taught = await app.controller.dispatch_command("/learn")
            assert taught.kind == "run" and taught.run_message is not None
            assert taught.run_message.startswith("/learn ")
            assert last_run[1] in taught.run_message
            saved = await app.controller.dispatch_command("/save")
            assert saved.kind == "run"

            transcript = app.screen.query_one(TranscriptView)
            rendered = transcript.copy_text()
            assert rendered.index("First question") < rendered.index("First answer")
            assert rendered.index("First answer") < rendered.index("Second question")
            assert rendered.index("Second question") < rendered.index("Second answer")

            await app._handle_command("/new")
            await pilot.pause()
            assert not any(line.display for line in chat.query(".answer-actions"))
            stale = await app.controller.dispatch_command("/save")
            assert stale.kind == "notice" and "Ask a question first" in stale.message
            assert "First question" not in transcript.copy_text()
            assert "Second answer" not in transcript.copy_text()

            await app._handle_command(f"/resume {conversation_id}")
            await pilot.pause()
            resumed = transcript.copy_text()
            assert resumed.index("First question") < resumed.index("First answer")
            assert resumed.index("First answer") < resumed.index("Second question")
            assert resumed.index("Second question") < resumed.index("Second answer")

            # A damaged chat says so and leaves an empty one, ready for a question.
            await app._handle_command("/new")
            (database,) = harness.root.rglob("state.db")
            with sqlite3.connect(database) as connection:
                connection.execute("UPDATE messages SET data = '{}'")
            await app._handle_command(f"/resume {conversation_id}")
            await pilot.pause()
            assert app.controller.conversation_id is None
            assert "damaged" in str(chat.query_one(NoticeBar).render())
            app.exit(0)
    finally:
        await opened.close()


@pytest.mark.tui_driven
async def test_chat_shows_what_was_remembered_and_how_to_remove_it(
    start_host: StartHost,
):
    provider = MockModelProvider(
        (
            ModelResponse(
                finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=(
                    ToolCall("load", "toolbox_load", {"tool_names": ["memory_set"]}),
                ),
            ),
            ModelResponse(
                finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=(
                    ToolCall(
                        "save",
                        "memory_set",
                        {
                            "target": "user",
                            "action": "add",
                            "content": "Reports revenue in EUR.",
                            "quote": "report revenue in EUR",
                        },
                    ),
                ),
            ),
            ModelResponse(finish_reason=FinishReason.STOP, text="Will do."),
            ModelResponse(
                finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=(
                    ToolCall("reload", "toolbox_load", {"tool_names": ["memory_set"]}),
                ),
            ),
            ModelResponse(
                finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=(
                    ToolCall(
                        "save-weeks",
                        "memory_set",
                        {
                            "target": "user",
                            "action": "add",
                            "content": "Reports by week from Monday.",
                            "quote": "report in weeks, starting Monday",
                        },
                    ),
                ),
            ),
            # No answer follows, so this run fails after its save.
        )
    )
    harness = await start_host(
        model=provider, agent_options={"model_profile": _mock_profile(provider)}
    )
    opened = await remote_agent(harness, "remembered-notice")
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened
    try:
        async with app.run_test(size=(80, 24)) as pilot:
            await app._show_chat()
            await app.submit_composer("Please report revenue in EUR.")
            assert app._run_task is not None
            await app._run_task
            await pilot.pause()
            shown = app.screen.query_one(TranscriptView).copy_text()
            assert "Remembered: Reports revenue in EUR." in shown
            assert "/user edit" in shown
            # A run that fails after saving says it too, and so does a resumed chat.
            await app.submit_composer("Also report in weeks, starting Monday.")
            assert app._run_task is not None
            await app._run_task
            await app._handle_command(f"/resume {app.controller.conversation_id}")
            await pilot.pause()
            shown = app.screen.query_one(TranscriptView).copy_text()
            assert "Remembered: Reports revenue in EUR." in shown
            assert "Remembered: Reports by week from Monday." in shown
            app.exit(0)
    finally:
        await opened.close()


@pytest.mark.tui_driven
async def test_redrawing_a_changed_run_reuses_its_block_ids():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with app.run_test(size=(60, 14)) as pilot:
        await app.push_screen(ChatScreen())
        chat = app.chat()
        assert chat is not None
        asked = TranscriptBlock("user", "run-x:user:0", "/billing-backlog")
        await chat.set_blocks((asked, TranscriptBlock("notice", "run-x:n", "first")))
        # A changed tail forces a full redraw with the same block IDs.
        await chat.set_blocks((asked, TranscriptBlock("notice", "run-x:n", "second")))
        await pilot.pause()
        assert "second" in chat.query_one(TranscriptView).copy_text()
        app.exit(0)


@pytest.mark.tui_driven
async def test_transcript_history_supports_review_and_latest_navigation():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with app.run_test(size=(60, 14)) as pilot:
        await app.push_screen(ChatScreen())
        chat = app.chat()
        assert chat is not None
        await chat.set_blocks(
            tuple(
                TranscriptBlock(
                    "assistant" if index % 2 else "user",
                    f"history-{index}",
                    f"Turn {index}\n" + "detail\n" * 3,
                )
                for index in range(12)
            )
        )
        transcript = chat.query_one(TranscriptView)
        await pilot.pause()
        transcript.follow_latest()
        await pilot.pause()
        bottom = transcript.scroll_y
        assert transcript.max_scroll_y > 0
        assert bottom == transcript.max_scroll_y

        await pilot.press("pageup")
        await pilot.pause()
        assert transcript.scroll_y < bottom
        assert transcript.following is False

        await pilot.press("ctrl+home")
        await pilot.pause()
        assert transcript.scroll_y == 0

        await pilot.press("ctrl+end")
        await pilot.pause()
        assert transcript.scroll_y == transcript.max_scroll_y
        assert transcript.following is True
        app.exit(0)


@pytest.mark.tui_driven
async def test_ctrl_o_opens_and_closes_the_steps_without_exiting_chat():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with app.run_test(size=(80, 24)) as pilot:
        try:
            await app.push_screen(ChatScreen())
            chat = app.screen
            assert isinstance(chat, ChatScreen)
            await chat.set_blocks(
                (
                    TranscriptBlock("user", "user-one", "Inspect the records"),
                    TranscriptBlock(
                        "tool",
                        "tool-one",
                        tool_card=ToolCardState(
                            run_id="run-one",
                            call_id="call-one",
                            capability_id="data.query",
                            label="Query records",
                            state="done",
                            details=ToolCardDetails(summary="Returned one record"),
                        ),
                    ),
                    TranscriptBlock(
                        "tool",
                        "tool-two",
                        tool_card=ToolCardState(
                            run_id="run-one",
                            call_id="call-two",
                            capability_id="data.query",
                            label="Query records",
                            state="done",
                        ),
                    ),
                    TranscriptBlock("assistant", "assistant-one", "Done"),
                )
            )
            composer = chat.query_one(Composer)
            composer.focus()
            await pilot.pause()
            cards = list(chat.query(ToolCard))
            assert len(cards) == 2
            # Steps that ran together are one line; the steps themselves are closed.
            steps = chat.query_one(".steps-line", Static)
            assert str(steps.content) == "✓ 2 steps · Query records ×2"
            assert steps.region.height == 1
            detail = cards[0].query_one("#tool-detail-call-one", Static)
            assert detail.region.height == 0

            await pilot.press("ctrl+o")
            await pilot.pause()
            assert app.screen is chat
            assert composer.has_focus is True
            assert "Returned one record" in str(detail.content)
            assert detail.region.height > 0
            assert detail.styles.color.ansi == -1
            assert steps.region.height == 0

            await pilot.press("ctrl+o")
            await pilot.pause()
            assert app.screen is chat
            assert detail.region.height == 0
            app.exit(0)

        finally:
            app.exit(0)


@pytest.mark.tui_driven
async def test_copy_uses_native_wrap_independent_text_selection(monkeypatch):
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    copied: list[str] = []

    async def deliver(text: str) -> ClipboardResult:
        copied.append(text)
        return ClipboardResult("success", "test", "Copied selection.")

    monkeypatch.setattr("daita.tui.app.deliver_clipboard", deliver)
    async with app.run_test(size=(80, 24)) as pilot:
        await app.push_screen(ChatScreen())
        chat = app.chat()
        assert chat is not None
        chat.append_block(TranscriptBlock("user", "selection-user", "hello world"))
        await pilot.pause()
        widget = chat.query_one(".transcript-user", Static)
        chat.selections = {widget: Selection.from_offsets(Offset(0, 0), Offset(5, 0))}
        await app.copy_or_cancel()
        assert copied == ["hello"]
        app.exit(0)


@pytest.mark.tui_driven
async def test_popup_copy_uses_terminal_aware_clipboard(monkeypatch):
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    copied: list[str] = []

    async def deliver(text: str) -> ClipboardResult:
        copied.append(text)
        return ClipboardResult("success", "test", "Copied selection.")

    monkeypatch.setattr("daita.tui.app.deliver_clipboard", deliver)
    async with app.run_test(size=(80, 24)) as pilot:
        popup = ConfirmScreen("copy popup text")
        await app.push_screen(popup)
        await pilot.pause()
        message = popup.query_one("#confirm-message", Static)
        popup.selections = {
            message: Selection.from_offsets(Offset(0, 0), Offset(10, 0))
        }

        await pilot.press("ctrl+c")
        await pilot.pause()

        assert copied == ["copy popup"]
        assert app.clipboard == "copy popup"
        assert app.screen is popup
        app.exit(0)


def test_a_finished_job_shows_its_result_where_it_finished_in_its_chat():
    start = datetime(2026, 12, 8, 18, 0, tzinfo=UTC)

    def turn(index: int, text: str) -> ConversationRun:
        run = RunInput(
            id=f"run-{index}",
            agent_id="agent-jobs",
            message=text,
            created_at=start + timedelta(minutes=10 * index),
            conversation_id="conversation-jobs",
        )
        message = CanonicalMessage(MessageRole.USER, (TextBlock(text),))
        return ConversationRun(index, Transcript(run, (message,)), None)

    done = replace(
        _tui_job("job-done"),
        state=JobState.DONE,
        updated_at=start + timedelta(minutes=5),
        final_summary="Billing: 2,890 invoices.",
    )
    failed = replace(
        _tui_job("job-failed"),
        state=JobState.FAILED,
        failure_code="job_token_limit_reached",
        updated_at=start + timedelta(minutes=15),
    )
    blocks = project_conversation(
        (turn(0, "Fan out subagents."), turn(1, "Anything else?")),
        tool_pairs={"run-0": (), "run-1": ()},
        jobs=(failed, done),
    )
    texts = [block.text for block in blocks]
    # The result sits between the turn that started the job and the next one.
    assert texts.index("Fan out subagents.") < texts.index("Billing: 2,890 invoices.")
    assert texts.index("Billing: 2,890 invoices.") < texts.index("Anything else?")
    # A stopped job is a notice after the turn it ended during.
    assert blocks[-1].kind == "notice" and blocks[-1].identity == "job-failed:result"


def test_a_routine_result_shows_where_it_finished_in_its_inbox_chat():
    start = datetime(2026, 12, 8, 18, 0, tzinfo=UTC)

    def turn(index: int, text: str, run_id: str) -> ConversationRun:
        run = RunInput(
            id=run_id,
            agent_id="agent-jobs",
            message=text,
            created_at=start + timedelta(minutes=10 * index),
            conversation_id="conversation-results",
        )
        message = CanonicalMessage(MessageRole.USER, (TextBlock(text),))
        return ConversationRun(index, Transcript(run, (message,)), None)

    delivered = replace(
        _tui_delivery_view("delivery-new", report="Totals saved: 42 rows."),
        resulting_run_id="run-in-its-own-conversation",
        created_at=start + timedelta(minutes=5),
    )
    # A run from before routines had their own conversation shows inline.
    inline = replace(
        _tui_delivery_view("delivery-old", report="Shown by its run."),
        resulting_run_id="run-routine-inline",
    )
    blocks = project_conversation(
        (
            turn(0, "Save totals daily.", "run-0"),
            turn(1, "Anything else?", "run-1"),
            turn(2, "Old routine turn.", "run-routine-inline"),
        ),
        tool_pairs={"run-0": (), "run-1": (), "run-routine-inline": ()},
        routine_results=(delivered, inline),
    )
    texts = [block.text for block in blocks]
    assert texts.index("Save totals daily.") < texts.index("Totals saved: 42 rows.")
    assert texts.index("Totals saved: 42 rows.") < texts.index("Anything else?")
    assert "Shown by its run." not in texts


@pytest.mark.tui_driven
async def test_the_same_command_notice_shows_each_time_it_is_asked_for(monkeypatch):
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    outcome = CommandOutcome("notice", "Nothing is saved yet.")

    async def no_skill(command: str) -> None:
        return None

    async def dispatch(command: str) -> CommandOutcome:
        return outcome

    monkeypatch.setattr(app.controller, "skill_invocation_message", no_skill)
    monkeypatch.setattr(app.controller, "dispatch_command", dispatch)
    async with app.run_test(size=(80, 24)) as pilot:
        chat = ChatScreen()
        await app.push_screen(chat)
        await app._handle_command("/status")
        await app._handle_command("/status")
        await pilot.pause()

        assert len(chat.query(".transcript-notice")) == 2
        app.exit(0)


def test_a_step_reads_as_one_line_and_signed_numbers_are_recognized():
    from daita.tui.projection import capability_label
    from daita.tui.widgets.tool_card import NUMBER, step_line, steps_line

    line = step_line("Query Books", state="done", outcome="4 rows", duration_ms=120)

    def ran(label: str, state: str = "done") -> ToolCardState:
        return ToolCardState("run", "call", None, label, state=state, outcome="4 rows")

    # One step reads as itself; several read as what ran, how often and what failed.
    assert steps_line([ran("Query Books")]).plain == "✓ Query Books · 4 rows"
    several = steps_line(
        [ran("Search catalog"), ran("Query Books"), ran("Query Books", "failed")]
    )
    assert several.plain == "✓ 3 steps · Search catalog · Query Books ×2 · 1 failed"
    assert steps_line([ran("Query Books", "failed")] * 2).plain.startswith("✗ 2 steps")
    # A step never shows a raw tool name: one without a label is put in plain words.
    assert capability_label("data_write") == "Write data"
    assert capability_label("job_start") == "Job start"
    assert line.plain == "✓ Query Books · 4 rows · 0.1s"
    assert NUMBER.fullmatch("-63,808") and NUMBER.fullmatch("+0.4%")
    assert not NUMBER.fullmatch("Europe")
