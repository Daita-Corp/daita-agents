"""Component-owned tests split from ``test_screens.py``."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

from textual.widgets import Input, SelectionList

from daita import AlwaysAllow, SecretApproval, WorkCard, WorkColumn, WorkKind
from daita.tui.widgets.approval import KEYS_AFTER_SECONDS
from daita.tui.widgets.status import JobLines
from tests.tui._support import (
    CAPABILITY_LABELS,
    App,
    ApprovalDecision,
    ApprovalPanel,
    ApprovalRequest,
    Button,
    ChatScreen,
    Composer,
    ComposeResult,
    ConfirmScreen,
    DaitaApp,
    FrozenJsonObject,
    Static,
    ToolCall,
    ToolResultBlock,
    approval_review_document,
    asyncio,
    project_tool_details,
    pytest,
    settle_until,
    workspace_for,
)


def test_tool_projection_and_approval_document():
    assert CAPABILITY_LABELS["toolbox_search"] == "Search toolboxes"
    assert CAPABILITY_LABELS["toolbox_load"] == "Load selected tools"
    assert CAPABILITY_LABELS["file_search"] == "Search files"
    assert CAPABILITY_LABELS["file_read"] == "Read file"
    assert CAPABILITY_LABELS["file_edit"] == "Edit local file"
    assert CAPABILITY_LABELS["artifact_save_local"] == "Save artifact locally"
    details = project_tool_details(
        ToolCall(
            id="c1",
            name="data_query",
            arguments={
                "source_id": "source-1",
                "resource_ids": ("resource-1",),
                "sql": "SELECT 1",
            },
        ),
        ToolResultBlock(
            call_id="c1",
            output={
                "kind": "table",
                "data": {
                    "columns": ["n"],
                    "rows": [{"n": 1}],
                    "canonical_sql": "SELECT 1",
                },
            },
        ),
    )
    assert details.table is not None
    assert details.table.recorded_rows == 1
    assert details.table.rows
    document, reviewable = approval_review_document(
        tool_name="tool",
        capability_id="cap",
        arguments_text='{\n  "name": "safe"\n}',
        reason="Replace the exact unchanged local file config.yaml?",
    )
    assert reviewable and document is not None
    assert (
        "Replace the exact unchanged local file config.yaml?\ntool\n  Name: safe"
        in document
    )
    _secret_doc, secret_ok = approval_review_document(
        tool_name="tool",
        capability_id="cap",
        arguments_text='{"password": "x"}',
    )
    assert secret_ok is False
    assert approval_review_document(
        tool_name="tool",
        capability_id="cap",
        arguments_text=None,
    ) == (None, False)


def test_failed_tool_card_shows_the_tool_error():
    failed = project_tool_details(
        ToolCall(id="c2", name="data_query", arguments={"sql": "SELECT 1"}),
        ToolResultBlock(
            call_id="c2",
            output={
                "error": {
                    "code": "postgresql_connect_failed",
                    "message": "orders-db refused the connection",
                }
            },
            is_error=True,
        ),
    )
    assert "orders-db refused the connection" in failed.summary
    assert "tool_failed" not in failed.summary


@pytest.mark.tui_driven
@pytest.mark.parametrize(
    "size,section", [((80, 24), "chat"), ((80, 24), "artifacts"), ((140, 32), "work")]
)
async def test_approval_approve_deny_cancel_and_unreviewable(size, section):
    request = ApprovalRequest(
        run_id="run-1",
        call_id="call-1",
        tool_name="data_write",
        capability_id="data.write",
        arguments=FrozenJsonObject.from_mapping({"name": "safe"}),
        reason="update one row",
    )
    secret = ApprovalRequest(
        run_id="run-2",
        call_id="call-2",
        tool_name="data_write",
        capability_id="data.write",
        arguments=FrozenJsonObject.from_mapping({"password": "hidden-secret"}),
        reason="secret shaped",
    )
    oversized = ApprovalRequest(
        run_id="run-3",
        call_id="call-3",
        tool_name="data_write",
        capability_id="data.write",
        arguments=FrozenJsonObject.from_mapping({"blob": "x" * (70 * 1024)}),
        reason="too big",
    )

    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with app.run_test(size=size) as pilot:
        chat = ChatScreen()
        await app.push_screen(chat)
        chat.action_section(section)
        await pilot.pause()
        panel = chat.query_one(ApprovalPanel)

        approved = asyncio.create_task(app.handle_approval(request))
        await pilot.pause()
        assert app.screen is chat
        assert panel.display is True
        assert panel.styles.border_left[0] == "solid"
        assert panel.region.y < chat.query_one(Composer).region.y
        approve_button = panel.query_one("#approval-inline-yes")
        assert panel.region.contains_region(approve_button.region)
        assert approve_button.region.bottom <= chat.query_one(Composer).region.y
        assert chat.section == "chat"
        await pilot.press("ctrl+3", "ctrl+4", "f6", "f1")
        await pilot.pause()
        assert chat.focused is panel.query_one("#approval-inline-no")
        await pilot.press("y")
        await pilot.pause()
        assert await approved is ApprovalDecision.APPROVE
        assert panel.display is False

        denied = asyncio.create_task(app.handle_approval(request))
        await pilot.pause()
        await pilot.press("n")
        await pilot.pause()
        assert await denied is ApprovalDecision.DENY

        cancelled = asyncio.create_task(app.handle_approval(request))
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        with pytest.raises(asyncio.CancelledError):
            await cancelled

        hidden = asyncio.create_task(app.handle_approval(secret))
        await pilot.pause()
        assert panel.query_one("#approval-inline-unreviewable").display is True
        panel.action_cancel()
        await pilot.pause()
        with pytest.raises(asyncio.CancelledError):
            await hidden

        hidden_oversize = asyncio.create_task(app.handle_approval(oversized))
        await pilot.pause()
        assert panel.query_one("#approval-inline-unreviewable").display is True
        panel.action_cancel()
        await pilot.pause()
        with pytest.raises(asyncio.CancelledError):
            await hidden_oversize
        app.exit(0)

    too_small = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with too_small.run_test(size=(40, 10)):
        await too_small.push_screen(ChatScreen())
        with pytest.raises(RuntimeError, match="too small"):
            await too_small.handle_approval(request)
        too_small.exit(0)


@pytest.mark.tui_driven
async def test_destructive_confirm_requires_explicit_yes():
    class Harness(App[bool]):
        def compose(self) -> ComposeResult:
            yield Static("host")

        def on_mount(self) -> None:
            self.run_worker(self._present(), exclusive=True)

        async def _present(self) -> None:
            result: bool = await self.push_screen_wait(ConfirmScreen("Delete?"))
            self.exit(result)

    declined = Harness()
    async with declined.run_test() as pilot:
        await pilot.pause()
        await pilot.press("n")
        await pilot.pause()
    assert declined.return_value is False

    accepted = Harness()
    async with accepted.run_test() as pilot:
        await pilot.pause()
        await pilot.press("y")
        await pilot.pause()
    assert accepted.return_value is True


@pytest.mark.tui_driven
async def test_approval_that_needs_a_key_takes_it_privately():
    request = ApprovalRequest(
        run_id="run-1",
        call_id="call-1",
        tool_name="source_connect",
        capability_id="source.connect",
        arguments=FrozenJsonObject.from_mapping(
            {
                "connect": "HTTP API",
                "name": "Spend API",
                "settings": {"url": "https://api.example.com", "auth": "bearer"},
                "credential_source": "entered on this card; stored in the keychain",
            }
        ),
        reason="Connect this HTTP API?",
        secret_label="API key for Spend API",
    )
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with app.run_test(size=(100, 32)) as pilot:
        chat = ChatScreen()
        await app.push_screen(chat)
        await pilot.pause()
        panel = chat.query_one(ApprovalPanel)
        answer = asyncio.create_task(app.handle_approval(request))
        await pilot.pause()
        field = panel.query_one("#approval-inline-secret", Input)
        assert field.display is True and field.password is True
        assert chat.focused is field
        # Approving with no key does nothing; the card stays open.
        panel.action_approve()
        await pilot.pause()
        assert not answer.done()
        await pilot.press(*"tok-123", "enter")
        await pilot.pause()
        decision = await answer
        assert isinstance(decision, SecretApproval)
        assert decision.secret == "tok-123"
        assert "tok-123" not in repr(decision)
        assert field.value == ""

        # An ordinary approval shows no key field.
        plain = asyncio.create_task(
            app.handle_approval(
                ApprovalRequest(
                    run_id="run-2",
                    call_id="call-2",
                    tool_name="data_write",
                    capability_id="data.write",
                    arguments=FrozenJsonObject.from_mapping({"name": "safe"}),
                    reason="update one row",
                )
            )
        )
        await pilot.pause()
        assert field.display is False
        await pilot.press("y")
        assert await plain is ApprovalDecision.APPROVE


@pytest.mark.tui_driven
async def test_always_allow_on_an_action_asks_which_arguments_may_change():
    request = replace(
        _background_request(),
        tool_name="mcp_post_message",
        capability_id="mcp.post_message",
        arguments=FrozenJsonObject.from_mapping(
            {"arguments": {"channel": "C1", "text": "[red]Monday"}}
        ),
        always_allow="call post_message on Slack",
        always_allow_arguments=("channel", "text"),
        requester=None,
    )
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with app.run_test(size=(80, 24)) as pilot:
        chat = ChatScreen()
        await app.push_screen(chat)
        await pilot.pause()
        panel = chat.query_one(ApprovalPanel)
        answer = asyncio.create_task(app.handle_approval(request))
        await pilot.pause()
        await pilot.press("a")
        await pilot.pause()
        listing = panel.query_one("#approval-inline-arguments", SelectionList)
        assert listing.has_focus and not answer.done()
        assert "[red]Monday" in str(listing.get_option_at_index(1).prompt)
        allow = panel.query_one("#approval-inline-allow", Button)
        assert "only this exact call" in str(allow.label)
        assert not any("X" in listing.render_line(row).text for row in (0, 1))
        # Esc goes back to the card, where the usual keys work again.
        await pilot.press("escape")
        await pilot.pause()
        assert not listing.display and not answer.done()
        await pilot.press("a", "down", "space")
        await pilot.pause()
        rows = [str(listing.get_option_at_index(row).prompt) for row in (0, 1)]
        assert "channel: always C1" in rows[0] and "text: may change" in rows[1]
        assert "text may change" in str(allow.label)
        drawn = [listing.render_line(row).text for row in (0, 1)]
        assert "X" not in drawn[0] and "X" in drawn[1]
        # The card's own keys answer nothing while the list is open.
        await pilot.press("y", "n")
        await pilot.pause()
        assert not answer.done()
        await pilot.press("enter")
        assert await answer == AlwaysAllow(("text",))


def _background_request(title: str = "Nightly load") -> ApprovalRequest:
    return ApprovalRequest(
        run_id="run-routine",
        call_id="call-routine",
        tool_name="data_write",
        capability_id="data.write",
        arguments=FrozenJsonObject.from_mapping({"name": "safe"}),
        reason="update one row",
        requester=title,
    )


def _job_card(job_id: str) -> WorkCard:
    return WorkCard(
        kind=WorkKind.JOB,
        id=job_id,
        column=WorkColumn.RUNNING,
        title="Load regional files",
        status="running",
        summary="1 of 3 done",
        updated_at=datetime(2026, 10, 18, tzinfo=UTC),
    )


@pytest.mark.tui_driven
async def test_a_long_card_shows_the_job_the_helper_and_its_buttons():
    # The longest names a job gives its helper's card.
    request = replace(
        _background_request(f"{'job ' * 15}(helper: {'goal ' * 11}north)"),
        arguments=FrozenJsonObject.from_mapping({f"row{n}": "x" for n in range(30)}),
    )
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with app.run_test(size=(80, 24)) as pilot:
        chat = ChatScreen()
        await app.push_screen(chat)
        await pilot.pause()
        # The chat's job lines give way to the card.
        chat.query_one(JobLines).show([_job_card(f"job-{n}") for n in range(3)])
        answer = asyncio.create_task(app.handle_approval(request))
        await pilot.pause()
        panel = chat.query_one(ApprovalPanel)
        title = panel.query_one("#approval-inline-title")
        assert "north" in "".join(
            title.render_line(row).text for row in range(title.size.height)
        )
        buttons = [item for item in panel.query(Button) if item.region.area]
        assert buttons
        for button in buttons:
            shown, _region = app.screen.get_widget_at(*button.region.offset)
            assert shown is button
        answer.cancel()
        app.exit(0)


# Long enough for a background card to take the keyboard of an idle chat.
_SETTLED = KEYS_AFTER_SECONDS + 0.3


@pytest.mark.tui_driven
async def test_a_background_card_takes_the_keyboard_only_when_nobody_is_typing():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with app.run_test(size=(100, 32)) as pilot:
        chat = ChatScreen()
        await app.push_screen(chat)
        await pilot.pause()
        panel, composer = chat.query_one(ApprovalPanel), chat.query_one(Composer)
        await pilot.press(*"what ran ")
        answer = asyncio.create_task(app.handle_approval(_background_request()))
        await pilot.pause()
        assert panel.display is True
        await pilot.press(*"yesterday now")
        await pilot.pause(_SETTLED)
        # A draft keeps the keyboard, however long the card waits.
        assert composer.text == "what ran yesterday now"
        assert chat.focused is composer
        assert not answer.done()

        # The message box stays live while a run works: a key goes to the next
        # message, never to the card.
        chat.set_submitting(True)
        composer.clear()
        await pilot.pause()
        await pilot.press("y")
        assert not answer.done()
        assert composer.text == "y"
        chat.set_submitting(False)
        composer.clear()
        await pilot.pause()

        # With nothing typed, the card takes the keyboard and y answers it.
        await pilot.pause(_SETTLED)
        assert panel.has_focus_within
        await pilot.press("y")
        await pilot.pause()
        assert await answer is ApprovalDecision.APPROVE
        assert panel.display is False
        assert chat.focused is composer
        app.exit(0)


@pytest.mark.tui_driven
async def test_keys_typed_as_a_card_opens_stay_in_the_message(
    monkeypatch: pytest.MonkeyPatch,
):
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with app.run_test(size=(100, 32)) as pilot:
        chat = ChatScreen()
        await app.push_screen(chat)
        await pilot.pause()
        composer = chat.query_one(Composer)
        # On a slow machine the first key can come after the card may take the
        # keyboard, so hold the card back until that key is in the message.
        with monkeypatch.context() as patch:
            patch.setattr("daita.tui.screens.chat.KEYS_AFTER_SECONDS", 60.0)
            answer = asyncio.create_task(app.handle_approval(_background_request()))
            await pilot.pause()
            await pilot.press("y")
        await pilot.press(*"es")
        await pilot.pause(_SETTLED)
        assert composer.text == "yes"
        assert chat.focused is composer
        assert not answer.done()

        # Clearing the draft lets the card take the keyboard.
        composer.clear()
        await pilot.pause(_SETTLED)
        await pilot.press("n")
        await pilot.pause()
        assert await answer is ApprovalDecision.DENY
        app.exit(0)


@pytest.mark.tui_driven
async def test_escape_and_a_small_window_leave_a_background_request_open():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with app.run_test(size=(100, 32)) as pilot:
        chat = ChatScreen()
        await app.push_screen(chat)
        await pilot.pause()
        panel, composer = chat.query_one(ApprovalPanel), chat.query_one(Composer)
        answer = asyncio.create_task(app.handle_approval(_background_request()))
        await pilot.pause(_SETTLED)
        assert panel.has_focus_within

        # Put aside, the card stays open and stops taking the keyboard.
        await pilot.press("escape")
        await pilot.pause(_SETTLED)
        assert not answer.done()
        assert panel.display is True
        assert chat.focused is composer
        await pilot.press("y")
        assert composer.text == "y"
        composer.clear()

        # Too short to read the change: the card hides, and comes back.
        await pilot.resize_terminal(100, 12)
        await pilot.pause()
        assert panel.display is False
        await pilot.press("f2", "y")
        await pilot.pause()
        assert not answer.done()
        assert composer.text == "y"
        composer.clear()
        await pilot.resize_terminal(100, 32)
        await pilot.pause()
        assert panel.display is True

        await pilot.press("f2", "n")
        await pilot.pause()
        assert await answer is ApprovalDecision.DENY

        # Nobody can approve what cannot be shown, so closing that card ends it.
        unreviewable = replace(
            _background_request(),
            arguments=FrozenJsonObject.from_mapping({"password": "hidden-secret"}),
        )
        closed = asyncio.create_task(app.handle_approval(unreviewable))
        await pilot.pause(_SETTLED)
        await pilot.press("enter")
        await pilot.pause()
        with pytest.raises(asyncio.CancelledError):
            await closed
        app.exit(0)


@pytest.mark.tui_driven
async def test_a_background_card_gives_way_to_the_chats_own_card():
    own = replace(_background_request(), run_id="run-chat", requester=None)
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with app.run_test(size=(100, 32)) as pilot:
        chat = ChatScreen()
        await app.push_screen(chat)
        chat.action_section("work")
        await pilot.pause()
        panel = chat.query_one(ApprovalPanel)
        background = asyncio.create_task(app.handle_approval(_background_request()))
        await pilot.pause(_SETTLED)
        # Another tab keeps the keyboard; the card waits in Chat.
        assert chat.section == "work"
        assert not panel.has_focus_within

        mine = asyncio.create_task(app.handle_approval(own))
        await pilot.pause()
        await pilot.press("n")
        await pilot.pause()
        assert await mine is ApprovalDecision.DENY
        assert not background.done()

        # Back in an idle Chat, the routine's card takes the keyboard.
        await pilot.pause(_SETTLED)
        assert panel.display is True and panel.has_focus_within
        await pilot.press("y")
        await pilot.pause()
        assert await background is ApprovalDecision.APPROVE
        app.exit(0)


@pytest.mark.tui_driven
async def test_always_allow_is_offered_and_answered_only_when_the_card_has_it():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with app.run_test(size=(100, 32)) as pilot:
        chat = ChatScreen()
        await app.push_screen(chat)
        await pilot.pause()
        panel = chat.query_one(ApprovalPanel)
        allowed = "insert rows in public.daily"
        for always_allow, answer in (
            (None, ApprovalDecision.DENY),
            (allowed, ApprovalDecision.ALWAYS_ALLOW),
        ):
            request = replace(_background_request(), always_allow=always_allow)
            pending = asyncio.create_task(app.handle_approval(request))
            for _ in range(100):
                await pilot.pause(0.05)
                if panel.has_focus_within:
                    break
            offered = always_allow is not None
            assert panel.query_one("#approval-inline-always", Button).display is offered
            text = str(panel.query_one("#approval-inline-text", Static).content)
            assert (allowed in text) is offered
            await pilot.press("a")
            await pilot.pause()
            assert pending.done() is offered
            if not offered:
                await pilot.press("n")
            assert await pending is answer
        app.exit(0)


@pytest.mark.tui_driven
async def test_a_card_is_titled_by_its_action_and_long_text_wraps_inside_its_field():
    request = ApprovalRequest(
        run_id="run-1",
        call_id="call-1",
        tool_name="routine_save",
        capability_id="routine.save",
        arguments=FrozenJsonObject.from_mapping(
            {"prompt": "report the open invoices " * 20, "title": "Weekly report"}
        ),
        reason="Save this routine?",
    )
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with app.run_test(size=(70, 30)) as pilot:
        chat = ChatScreen()
        await app.push_screen(chat)
        answer = asyncio.create_task(app.handle_approval(request))
        panel = chat.query_one(ApprovalPanel)
        text = panel.query_one("#approval-inline-text", Static)
        await settle_until(pilot, lambda: panel.display and text.size.width > 0)

        assert str(panel.query_one("#approval-inline-title", Static).content) == (
            "Save routine"
        )
        lines = str(text.content).split("\n")
        assert lines[0] == "Save this routine?"
        # What it is called first, then the prompt, cut to its first four lines.
        assert lines[1] == "  Title: Weekly report"
        assert len(lines) == 7 and "more lines · e shows all" in lines[-1]

        await pilot.press("e")
        await pilot.pause()
        opened = str(text.content).split("\n")
        assert len(opened) > 7 and "more lines" not in opened[-1]
        # No line of the prompt reaches the edge, where the card's own lines sit.
        assert all(line.startswith("  ") for line in opened[1:])
        assert max(map(len, opened)) <= text.size.width

        await pilot.press("n")
        assert await answer is ApprovalDecision.DENY


@pytest.mark.tui_driven
async def test_a_long_review_in_a_short_window_keeps_its_answer_keys_in_view():
    request = ApprovalRequest(
        run_id="run-1",
        call_id="call-1",
        tool_name="data_write",
        capability_id="data.write",
        arguments=FrozenJsonObject.from_mapping(
            {f"value_{index}": index for index in range(40)}
        ),
        reason="update many values",
    )
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with app.run_test(size=(60, 18)) as pilot:
        chat = ChatScreen()
        await app.push_screen(chat)
        answer = asyncio.create_task(app.handle_approval(request))
        panel = chat.query_one(ApprovalPanel)
        details = panel.query_one("#approval-inline-document")
        deny = panel.query_one("#approval-inline-no")
        composer = chat.query_one(Composer)
        await settle_until(
            pilot, lambda: panel.display and deny.region.bottom <= composer.region.y
        )

        assert panel.region.contains_region(deny.region)
        assert deny.region.bottom <= composer.region.y
        # The rest of the review is a Page Down away.
        assert details.max_scroll_y > 0
        await pilot.press("pagedown")
        await settle_until(pilot, lambda: details.scroll_y > 0)
        assert details.scroll_y > 0

        await pilot.press("n")
        assert await answer is ApprovalDecision.DENY
        app.exit(0)
