"""``/permissions``: what a conversation does without asking, and revoking it."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any

import pytest

from daita import ConversationPermission
from daita._json import FrozenJsonObject
from daita.capabilities import ApprovalDecision, ApprovalRequest
from daita.grants import ActionGrant, TableWriteGrant
from daita.tui.models import PickerOption
from daita.tui.screens.chat import ChatScreen
from daita.tui.widgets.approval import ApprovalPanel
from tests.tui._support import (
    Button,
    ConfirmScreen,
    DaitaApp,
    OptionList,
    SelectionScreen,
    settle_until,
    workspace_for,
)

DIGEST = "sha256:" + "1" * 64


def _held() -> list[ConversationPermission]:
    table = TableWriteGrant("source-1", "r-1", "public.daily", ("insert",), DIGEST)
    action = ActionGrant(
        "mcp.post",
        "mcp_post",
        "Slack",
        "post",
        FrozenJsonObject.from_mapping({"channel": "[red]C1"}),
        ("text",),
        DIGEST,
    )
    return [
        ConversationPermission(table.digest, "Warehouse", table, lapsed=False),
        ConversationPermission(action.digest, None, action, lapsed=True),
    ]


@pytest.mark.tui_driven
async def test_permissions_lists_them_and_revokes_the_one_confirmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held = _held()
    first = held[0]

    async def listed() -> tuple[ConversationPermission, ...]:
        return tuple(held)

    async def revoke(permission_id: str) -> bool:
        held[:] = [item for item in held if item.permission_id != permission_id]
        return True

    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    monkeypatch.setattr(app.controller, "conversation_permissions", listed)
    monkeypatch.setattr(app.controller, "revoke_conversation_permission", revoke)
    async with app.run_test(size=(100, 32)) as pilot:
        await app.push_screen(ChatScreen())
        shown = asyncio.create_task(app._manage_conversation_permissions())
        await settle_until(pilot, lambda: isinstance(app.screen, SelectionScreen))
        picker: Any = app.screen
        rows = str([item.label for item in picker._options])
        assert "public.daily" in rows and "Warehouse" in rows
        assert "[red]C1" in rows and "its permission changed" in rows
        assert await pilot.click(OptionList, offset=(2, 0))
        await settle_until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
        await pilot.press("y")
        await settle_until(
            pilot,
            lambda: len(held) == 1 and isinstance(app.screen, SelectionScreen),
        )
        assert first not in held
        await pilot.press("escape")
        await shown
        app.exit(0)


@pytest.mark.tui_driven
@pytest.mark.parametrize(
    ("keys", "multi", "chosen"),
    [
        (("enter",), False, ("a",)),
        (("down", "enter"), False, ("b",)),
        (("c", "enter"), False, ("c",)),
        # Enter while filtering must not save an unfinished set of choices.
        (("enter", "escape"), True, None),
    ],
)
async def test_a_picker_is_answered_from_the_keyboard(
    keys: tuple[str, ...], multi: bool, chosen: tuple[str, ...] | None
) -> None:
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with app.run_test(size=(100, 32)) as pilot:
        await app.push_screen(ChatScreen())
        answers: list[tuple[str, ...] | None] = []
        await app.push_screen(
            SelectionScreen(
                title="Choose",
                options=tuple(PickerOption(name, name) for name in "abc"),
                multi=multi,
                allow_empty=multi,
                show_confirm_action=multi,
            ),
            answers.append,
        )
        await pilot.pause()
        await pilot.press(*keys)
        await settle_until(pilot, lambda: bool(answers))
        assert answers == [chosen]
        app.exit(0)


@pytest.mark.tui_driven
async def test_a_chat_card_says_always_allow_is_for_the_conversation() -> None:
    request = ApprovalRequest(
        run_id="run-1",
        call_id="write",
        tool_name="data_write",
        capability_id="data.write",
        arguments=FrozenJsonObject.from_mapping({"name": "safe"}),
        reason="Write one row.",
        always_allow="insert rows in public.daily",
        always_allow_scope="conversation",
    )
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with app.run_test(size=(80, 24)) as pilot:
        chat = ChatScreen()
        await app.push_screen(chat)
        await pilot.pause()
        panel = chat.query_one(ApprovalPanel)
        always = panel.query_one("#approval-inline-always", Button)
        labels = []
        for scope in ("conversation", "routine"):
            answer = asyncio.create_task(
                app.handle_approval(replace(request, always_allow_scope=scope))
            )
            await settle_until(pilot, lambda: always.display)
            labels.append(str(always.label))
            # Every choice stays on the narrowest supported screen.
            for button in panel.query(Button):
                if button.display:
                    assert button.region.right <= 80
            await pilot.press("a")
            assert await answer is ApprovalDecision.ALWAYS_ALLOW
            await pilot.pause()
        assert "conversation" in labels[0] and "conversation" not in labels[1]
        app.exit(0)
