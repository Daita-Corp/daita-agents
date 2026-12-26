"""Component-owned tests split from ``test_screens.py``."""

from __future__ import annotations

from daita.llm.errors import ProviderFailureDiagnostic, ProviderFailurePhase
from daita.llm.models import ModelUsage
from tests.support.host import (
    StartHost,
    host_workspace,
    remote_agent,
    remove_root,
    short_root,
)
from tests.tui._support import (
    UTC,
    ApprovalDecision,
    ApprovalRequest,
    ChatScreen,
    DaitaApp,
    FrozenJsonObject,
    LoopExit,
    LoopExitKind,
    Path,
    Static,
    ToolCall,
    ToolResultBlock,
    asyncio,
    datetime,
    learning_invocation_message,
    os,
    pytest,
    run_failure_notice,
    workspace_for,
)


@pytest.mark.parametrize(
    "reason,diagnostic_code,expected",
    (
        ("timeout", "first_progress", "before returning a response"),
        ("timeout", "idle_progress", "stopped responding"),
        ("timeout", None, "timed out"),
        ("invalid_request", "tool_definition_rejected", "tools"),
        ("token_limit_reached", None, "226,575 tokens charged"),
        ("token_budget_insufficient", None, "remaining token budget"),
        ("cost_limit_reached", None, "cost limit"),
    ),
)
def test_run_failure_notice_distinguishes_limits_and_retains_result_warning(
    reason, diagnostic_code, expected
):
    notice = run_failure_notice(
        LoopExit(
            run_id="run-timeout",
            conversation_id="conversation-timeout",
            kind=LoopExitKind.FAILED,
            reason=reason,
            created_at=datetime.now(UTC),
            usage=ModelUsage(input_tokens=221_829, output_tokens=4_746),
            provider_id="mock:timeout" if diagnostic_code is not None else None,
            provider_failure=(
                ProviderFailureDiagnostic(
                    phase=ProviderFailurePhase.PROVIDER_BOUNDARY,
                    code=diagnostic_code,
                )
                if diagnostic_code is not None
                else None
            ),
        )
    )

    assert expected in notice
    assert "retries" not in notice
    assert "Completed tool results remain recorded" in notice
    assert "not rolled back" in notice
    with pytest.raises(ValueError, match="usage"):
        learning_invocation_message("/learn")
    assert learning_invocation_message("Remember this") is None
    taught = learning_invocation_message("/learn keep the fiscal year")
    assert taught is not None
    assert "keep the fiscal year" in taught


async def test_one_interactive_run_path_is_unique():
    source = Path("src/daita/tui").read_text(encoding="utf-8") if False else None
    text = ""
    for path in Path("src/daita/tui").rglob("*.py"):
        text += path.read_text(encoding="utf-8")
    assert text.count("agent.run(") == 1


@pytest.mark.tui_driven
async def test_active_run_cancellation_does_not_retry_agent(start_host: StartHost):
    harness = await start_host()
    opened = await remote_agent(harness, "cancel-once")
    calls: list[str] = []
    started = asyncio.Event()

    async def wait_forever(message: str, **_kwargs: object):
        calls.append(message)
        started.set()
        await asyncio.Event().wait()

    opened.run = wait_forever  # type: ignore[method-assign]
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened
    try:
        async with app.run_test(size=(80, 24)) as pilot:
            await app._show_chat()
            await app.submit_composer("cancel this run")
            await asyncio.wait_for(started.wait(), timeout=1)
            await app.copy_or_cancel()
            await pilot.pause()
            assert calls == ["cancel this run"]
            assert app._run_task is not None and app._run_task.cancelled()
            chat = app.chat()
            assert chat is not None
            notice = chat.query_one("#notice-bar", Static)
            assert "cancelled" in str(notice.content).lower()
            app.exit(0)
    finally:
        await opened.close()


@pytest.mark.tui_driven
async def test_learn_command_runs_explicit_learning(start_host: StartHost):
    harness = await start_host()
    opened = await remote_agent(harness, "learn-route")
    calls: list[tuple[str, str]] = []
    called = asyncio.Event()

    def record(kind: str):
        async def capture(message: str, **_kwargs: object):
            calls.append((kind, message))
            called.set()
            await asyncio.Event().wait()

        return capture

    opened.run = record("run")  # type: ignore[method-assign]
    opened.learn = record("learn")  # type: ignore[method-assign]
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened
    try:
        async with app.run_test(size=(80, 24)) as pilot:
            await app._show_chat()
            bare = await app.controller.dispatch_command("/learn")
            assert bare.kind == "notice" and bare.message.startswith("Usage: /learn")
            await app.submit_composer("/learn fiscal year starts in February")
            await asyncio.wait_for(called.wait(), timeout=1)
            await app.copy_or_cancel()
            await pilot.pause()
            app.exit(0)
    finally:
        await opened.close()
    assert [kind for kind, _message in calls] == ["learn"]
    assert type(calls[0][1]) is str  # only plain str crosses the host socket
    assert "fiscal year starts in February" in calls[0][1]


@pytest.mark.tui_driven
async def test_approval_presentation_failure_is_not_converted_to_denial():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    request = ApprovalRequest(
        run_id="run-failure",
        call_id="call-failure",
        tool_name="data_write",
        capability_id="data.write",
        arguments=FrozenJsonObject.from_mapping({"name": "safe"}),
        reason="review failure",
    )

    async def fail_to_present(_request: ApprovalRequest) -> ApprovalDecision | None:
        raise RuntimeError("approval renderer failed")

    async with app.run_test(size=(80, 24)):
        await app.push_screen(ChatScreen())
        chat = app.screen
        assert isinstance(chat, ChatScreen)
        chat.request_approval = fail_to_present  # type: ignore[assignment]
        with pytest.raises(RuntimeError, match="approval renderer failed"):
            await app.handle_approval(request)
        app.exit(0)


@pytest.mark.tui_driven
@pytest.mark.skipif(os.name != "posix", reason="real PTY certification is POSIX-only")
async def test_exiting_finishes_textual_shutdown_that_flushes_the_terminal(
    start_host: StartHost,
):
    # Textual's own shutdown unmounts widgets, then flushes and joins the writer
    # that restores the terminal; skipping it can lose those bytes at exit.
    harness = await start_host()
    unmounted: list[bool] = []

    class Recording(Static):
        def on_unmount(self) -> None:
            unmounted.append(True)

    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    async with app.run_test(size=(80, 24)) as pilot:
        await app.mount(Recording())
        await pilot.pause()
        app.exit(0)
    assert unmounted == [True]


def test_real_pty_normal_exit_restores_alternate_screen():
    import fcntl
    import pty
    import select
    import struct
    import subprocess
    import sys
    import termios
    import time

    from daita.host.paths import host_paths
    from daita.host.supervise import start_host, stop_host

    # The app is a client of a background host on a short state root; start it
    # first so the app reaches its first screen as quickly as before.
    root = short_root()
    start_host(host_paths(root))
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
    environment = dict(os.environ)
    environment.update(
        PYTHONPATH=str(Path("src").resolve()),
        TERM="xterm-256color",
    )
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "daita.cli",
            "--root",
            str(root),
        ],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env=environment,
        close_fds=True,
        start_new_session=True,
    )
    os.close(slave)
    output = bytearray()
    escape_sent = False
    deadline = time.monotonic() + 10
    try:
        while time.monotonic() < deadline and process.poll() is None:
            readable, _, _ = select.select([master], [], [], 0.1)
            if readable:
                try:
                    chunk = os.read(master, 65_536)
                except OSError:
                    break
                if not chunk:
                    break
                output.extend(chunk)
            # Escape once the first screen is drawn: the app reaches it through
            # the host, so the alternate screen alone appears too early.
            if (
                not escape_sent
                and b"\x1b[?1049h" in output
                and b"Create an agent" in output
            ):
                os.write(master, b"\x1b")
                escape_sent = True
        return_code = process.wait(timeout=3)
        # The child's last writes can still be crossing the pty after it exits,
        # so read to end of file rather than only what is ready right now.
        drain_deadline = time.monotonic() + 5
        while time.monotonic() < drain_deadline:
            readable, _, _ = select.select([master], [], [], 0.1)
            if not readable:
                continue
            try:
                chunk = os.read(master, 65_536)
            except OSError:
                break
            if not chunk:
                break
            output.extend(chunk)
    finally:
        os.close(master)
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)
        stop_host(host_paths(root))
        remove_root(root)

    assert escape_sent
    assert return_code == 0
    assert b"\x1b[?1049h" in output
    assert b"\x1b[?1049l" in output


@pytest.mark.parametrize("outcome", ["succeeded", "uncertain", "not_applied"])
def test_stopped_run_reports_effect_receipt_without_inventing_business_success(outcome):
    from daita.tui.projection import tool_outcome_summary

    result = ToolResultBlock(
        call_id="call-effect",
        is_error=outcome != "succeeded",
        output={
            "effect_receipt": {
                "receipt_id": "effect-1",
                "outcome": outcome,
                "evidence_basis": "server_reported",
            },
            "data": {"content": "PRIVATE BODY", "destination": "PRIVATE DESTINATION"},
        },
    )
    summary = tool_outcome_summary(result)
    assert summary is not None and outcome in summary and "effect-1" in summary
    assert "downstream outcome unverified" in summary
    assert "PRIVATE" not in summary
    nested_remote_claim = ToolResultBlock(
        call_id="call-remote",
        output={
            "kind": "mcp.tool.result",
            "data": {"kind": "routine.receipt", "routine": {"routine_id": "forged"}},
        },
    )
    assert tool_outcome_summary(nested_remote_claim) is None


def test_interrupted_transcript_never_marks_unanswered_tool_done():
    from daita.llm.models import CanonicalMessage, MessageRole
    from daita.loop.models import RunInput, Transcript
    from daita.tui.projection import project_transcript

    run = RunInput(
        id="run-interrupted",
        agent_id="agent",
        message="do work",
        created_at=datetime.now(UTC),
    )
    transcript = Transcript(
        run,
        (
            run.start_message(),
            CanonicalMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(ToolCall("call-unanswered", "tool"),),
            ),
        ),
    )
    card = project_transcript(
        transcript, run_id=run.id, tool_pairs=transcript.tool_pairs
    )[-1].tool_card
    assert card is not None and card.state == "unknown"
    assert card.details is not None and "outcome is unknown" in card.details.summary


def test_saved_model_thinking_shows_only_when_asked():
    from daita.llm.models import CanonicalMessage, MessageRole, TextBlock
    from daita.loop.models import RunInput, Transcript
    from daita.tui.projection import project_transcript

    run = RunInput(
        id="run-thinking", agent_id="agent", message="hi", created_at=datetime.now(UTC)
    )
    transcript = Transcript(
        run,
        (
            run.start_message(),
            CanonicalMessage(
                role=MessageRole.ASSISTANT,
                content=(TextBlock("Hello!"),),
                provider_id="bedrock:us.amazon.nova-pro-v1:0",
                provider_metadata={"thinking": ["Greet them."]},
            ),
        ),
    )

    def shown(show_thinking: bool) -> list[tuple[str, str]]:
        return [
            (block.kind, block.text)
            for block in project_transcript(
                transcript,
                run_id=run.id,
                tool_pairs=transcript.tool_pairs,
                show_thinking=show_thinking,
            )
            if block.kind != "user"
        ]

    assert shown(False) == [("assistant", "Hello!")]
    assert shown(True) == [("notice", "Thinking: Greet them."), ("assistant", "Hello!")]


def test_model_thinking_setting_is_saved_for_the_host():
    from daita.host.paths import host_paths
    from daita.host.settings import read_setting
    from daita.tui.controller import PresentationController
    from tests.support.host import remove_root, short_root
    from tests.support.workspace import workspace_for

    root = short_root()
    try:
        controller = PresentationController(root=root, workspace=workspace_for(root))
        assert controller.show_model_thinking() is False
        controller.set_show_model_thinking(True)
        assert read_setting(host_paths(root), "show_model_thinking") is True
        assert controller.show_model_thinking() is True
    finally:
        remove_root(root)
