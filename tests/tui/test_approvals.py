"""Component-owned tests split from ``test_screens.py``."""

from __future__ import annotations

from textual.widgets import Input

from daita import SecretApproval
from tests.tui._support import (
    CAPABILITY_LABELS,
    App,
    ApprovalDecision,
    ApprovalPanel,
    ApprovalRequest,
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
