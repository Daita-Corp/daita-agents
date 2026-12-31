"""Component-owned tests split from ``test_screens.py``."""

from __future__ import annotations

import pytest

from daita.grants import TableWriteGrant
from tests.routines._storage_support import routine_record
from tests.tui._support import (
    ConfirmScreen,
    DaitaApp,
    RoutineScreen,
    RoutineState,
    ScheduledRoutineInspection,
    Static,
    replace,
    workspace_for,
)


async def test_routines_command_opens_the_work_tab_and_routes_create_through_agent_loop():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    listing = await app.controller.dispatch_command("/routines")
    assert listing.kind == "screen"
    # Routines are on the Work tab; the command opens no screen of its own.
    assert listing.screen == "work"
    create = await app.controller.dispatch_command(
        "/routines create report the current invoice count every morning"
    )
    assert create.kind == "run"
    assert create.run_message is not None
    assert "routine_save" in create.run_message
    update = await app.controller.dispatch_command(
        "/routines update routine-1 report the current invoice count every afternoon"
    )
    assert update.kind == "run"
    assert update.run_message is not None
    assert "routine_save" in update.run_message


def _open(app, monkeypatch, routine):
    """Serve one routine to the screen and record what it is asked to do."""

    state = {"routine": routine}
    controls: list[tuple[str, int, str]] = []

    async def inspect_routine(routine_id: str) -> ScheduledRoutineInspection | None:
        current = state["routine"]
        if routine_id != current.routine_id:
            return None
        return ScheduledRoutineInspection(current, ())

    async def control_routine(
        routine_id: str, *, expected_revision: int, action: str
    ) -> object:
        controls.append((routine_id, expected_revision, action))
        state["routine"] = replace(
            state["routine"],
            state=RoutineState.PAUSED,
            revision=expected_revision + 1,
            next_due_at=None,
        )
        return state["routine"]

    monkeypatch.setattr(app.controller, "inspect_routine", inspect_routine)
    monkeypatch.setattr(app.controller, "control_routine", control_routine)
    return controls


async def _shown(pilot, manager: RoutineScreen, text: str) -> str:
    for _ in range(40):
        detail = str(manager.query_one("#routines-detail", Static).content)
        if text in detail:
            return detail
        await pilot.pause(0.05)
    raise AssertionError(f"{text!r} never showed")


@pytest.mark.tui_driven
@pytest.mark.parametrize("size", [(110, 36), (80, 24)])
async def test_a_routine_shows_its_details_and_only_the_controls_that_fit(
    monkeypatch, size
):
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    controls = _open(app, monkeypatch, routine_record(routine_id="routine-ui"))

    async with app.run_test(size=size) as pilot:
        manager = RoutineScreen("routine-ui")
        await app.push_screen(manager)
        # The instruction is there at once; the stored record only when asked.
        details = await _shown(pilot, manager, "Instruction")
        assert "instruction_digest" not in details
        assert "Current value report" in str(
            manager.query_one("#routines-title", Static).content
        )
        # One row of keys, all of it on screen; no second row of buttons.
        assert not manager.query("Button")
        assert all(key.region.right <= size[0] for key in manager.query("FooterKey"))
        await pilot.press("x")
        await _shown(pilot, manager, "instruction_digest")
        await pilot.press("x")
        await _shown(pilot, manager, "Instruction")

        assert manager.check_action("control", ("pause",))
        assert not manager.check_action("control", ("resume",))
        await pilot.press("p")
        for _ in range(40):
            await pilot.pause(0.05)
            if isinstance(app.screen, ConfirmScreen):
                break
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.press("y")
        for _ in range(40):
            await pilot.pause(0.05)
            if app.screen is manager and manager.check_action("control", ("resume",)):
                break
        assert controls == [("routine-ui", 1, "pause")]
        assert manager.check_action("control", ("resume",))
        assert not manager.check_action("control", ("pause",))
        app.exit(0)


@pytest.mark.tui_driven
async def test_a_routine_that_is_gone_says_so_and_offers_no_controls(monkeypatch):
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    _open(app, monkeypatch, routine_record(routine_id="another"))
    async with app.run_test(size=(110, 36)) as pilot:
        manager = RoutineScreen("routine-ui")
        await app.push_screen(manager)
        for _ in range(40):
            await pilot.pause(0.05)
            if str(manager.query_one("#routines-error", Static).content):
                break
        assert "no longer exists" in str(
            manager.query_one("#routines-error", Static).content
        )
        assert not manager.check_action("control", ("pause",))
        app.exit(0)


async def test_revoking_writes_from_a_routine_saves_an_empty_list(monkeypatch):
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    routine = replace(
        routine_record(routine_id="routine-ui"),
        revision=3,
        grants=(
            TableWriteGrant(
                "source-1", "r-1", "public.daily", ("insert",), "sha256:" + "1" * 64
            ),
        ),
    )
    saved = []

    class _Agent:
        async def inspect_routine(self, routine_id):
            return ScheduledRoutineInspection(routine, ())

        async def update_routine(self, routine_id, intent, *, expected_revision):
            saved.append((routine_id, intent.allow_writes, expected_revision))

    monkeypatch.setattr(app.controller, "require_agent", _Agent)
    async with app.run_test(size=(110, 36)) as pilot:
        manager = RoutineScreen("routine-ui")
        await app.push_screen(manager)
        # The key is offered because this routine writes without asking.
        for _ in range(100):
            await pilot.pause(0.05)
            if manager.check_action("control", ("revoke_writes",)):
                break
        await pilot.press("w")
        for _ in range(100):
            await pilot.pause(0.05)
            if isinstance(app.screen, ConfirmScreen):
                break
        await pilot.press("y")
        for _ in range(100):
            await pilot.pause(0.05)
            if saved:
                break
        assert saved == [("routine-ui", (), 3)]
        app.exit(0)
