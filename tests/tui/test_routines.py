"""Component-owned tests split from ``test_screens.py``."""

from __future__ import annotations

import pytest

from tests.tui._support import (
    UTC,
    Button,
    ConfirmScreen,
    DaitaApp,
    OptionList,
    RoutinesScreen,
    RoutineState,
    ScheduledRoutineInspection,
    ScheduledRoutineSummary,
    ScheduleKind,
    Static,
    datetime,
    replace,
    workspace_for,
)


async def test_routines_command_opens_records_and_routes_create_through_agent_loop():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    listing = await app.controller.dispatch_command("/routines")
    assert listing.kind == "screen"
    assert listing.screen == "routines"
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


@pytest.mark.tui_driven
async def test_routines_screen_lists_authoritative_state_and_controls(monkeypatch):
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    observed = datetime(2026, 8, 28, 12, tzinfo=UTC)
    summary = ScheduledRoutineSummary(
        routine_id="routine-ui",
        title="Invoice count",
        state=RoutineState.ACTIVE,
        schedule_kind=ScheduleKind.INTERVAL,
        next_due_at=observed,
        revision=1,
        occurrence_count=0,
        consecutive_failures=0,
    )
    current = summary
    controls: list[tuple[str, int, str]] = []

    def inspection() -> ScheduledRoutineInspection:
        from tests.routines._storage_support import routine_record

        routine = replace(
            routine_record(
                routine_id=current.routine_id,
                state=current.state,
                next_due_at=current.next_due_at,
            ),
            title=current.title,
            revision=current.revision,
        )
        return ScheduledRoutineInspection(routine, ())

    async def list_routines() -> tuple[ScheduledRoutineSummary, ...]:
        return (current,)

    async def inspect_routine(routine_id: str) -> ScheduledRoutineInspection | None:
        return inspection() if routine_id == current.routine_id else None

    async def control_routine(
        routine_id: str, *, expected_revision: int, action: str
    ) -> object:
        nonlocal current
        controls.append((routine_id, expected_revision, action))
        current = replace(
            current,
            state=RoutineState.PAUSED,
            revision=current.revision + 1,
            next_due_at=None,
        )
        return inspection().routine

    monkeypatch.setattr(app.controller, "list_routines", list_routines)
    monkeypatch.setattr(app.controller, "inspect_routine", inspect_routine)
    monkeypatch.setattr(app.controller, "control_routine", control_routine)

    async with app.run_test(size=(110, 36)) as pilot:
        await app.push_screen(RoutinesScreen())
        for _ in range(20):
            await pilot.pause(0.05)
            if "1 routine" in str(
                app.screen.query_one("#routines-summary", Static).content
            ):
                break
        manager = app.screen
        assert isinstance(manager, RoutinesScreen)
        panel = manager.query_one("#routines-manager")
        assert panel.size.width <= 100
        assert panel.size.width < app.size.width
        actions = manager.query_one("#routines-actions")
        assert (
            manager.query_one("#routines-close", Button).region.right
            <= actions.region.right
        )
        assert manager.query_one("#routines-list", OptionList).option_count == 1
        overview = str(manager.query_one("#routines-detail", Static).content)
        assert "Choose Details" in overview
        assert "instruction_digest" not in overview
        assert await pilot.click("#routines-details") is True
        for _ in range(20):
            await pilot.pause(0.05)
            if "Instruction" in str(
                manager.query_one("#routines-detail", Static).content
            ):
                break
        assert "Instruction" in str(
            manager.query_one("#routines-detail", Static).content
        )
        assert await pilot.click("#routines-record") is True
        for _ in range(20):
            await pilot.pause(0.05)
            if "instruction_digest" in str(
                manager.query_one("#routines-detail", Static).content
            ):
                break
        assert "instruction_digest" in str(
            manager.query_one("#routines-detail", Static).content
        )
        assert await pilot.click("#routines-toggle") is True
        for _ in range(20):
            await pilot.pause(0.05)
            if isinstance(app.screen, ConfirmScreen):
                break
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.press("y")
        for _ in range(20):
            await pilot.pause(0.05)
            if app.screen is manager and controls:
                break
        assert controls == [("routine-ui", 1, "pause")]
        toggle = manager.query_one("#routines-toggle", Button)
        assert str(toggle.label) == "Resume"
        assert toggle.disabled is False
        app.exit(0)


@pytest.mark.tui_driven
async def test_routines_screen_keeps_actions_inside_compact_panel(monkeypatch):
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))

    async def list_routines() -> tuple[ScheduledRoutineSummary, ...]:
        return ()

    monkeypatch.setattr(app.controller, "list_routines", list_routines)
    async with app.run_test(size=(80, 24)) as pilot:
        await app.push_screen(RoutinesScreen())
        await pilot.pause(0.2)
        manager = app.screen
        assert isinstance(manager, RoutinesScreen)
        assert manager.has_class("-compact")
        panel = manager.query_one("#routines-manager")
        actions = manager.query_one("#routines-actions")
        assert actions.region.bottom <= panel.region.bottom
        assert (
            manager.query_one("#routines-disable", Button).region.right
            <= actions.region.right
        )
        app.exit(0)


async def test_revoking_writes_from_the_routines_page_saves_an_empty_list(monkeypatch):
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    summary = ScheduledRoutineSummary(
        routine_id="routine-ui",
        title="Daily totals",
        state=RoutineState.ACTIVE,
        schedule_kind=ScheduleKind.INTERVAL,
        next_due_at=datetime(2026, 8, 28, 12, tzinfo=UTC),
        revision=3,
        occurrence_count=0,
        consecutive_failures=0,
    )
    saved = []

    class _Agent:
        async def list_routines(self, *, limit):
            return (summary,)

        async def update_routine(self, routine_id, intent, *, expected_revision):
            saved.append((routine_id, intent.allow_writes, expected_revision))

    monkeypatch.setattr(app.controller, "require_agent", _Agent)
    async with app.run_test(size=(110, 36)) as pilot:
        await app.push_screen(RoutinesScreen())
        manager = app.screen
        for _ in range(100):
            await pilot.pause(0.05)
            if manager.query_one("#routines-list", OptionList).option_count:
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
