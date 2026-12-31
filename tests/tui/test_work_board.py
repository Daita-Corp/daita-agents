"""The Work tab shows the work board, opens cards and dismisses results."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import MappingProxyType

import pytest
from textual.widgets import Label, OptionList, Static, Tab

from daita import (
    DeliveryInspection,
    DeliveryState,
    DeliverySubjectKind,
    OutcomeConclusionKind,
    OutcomeState,
    RoutineState,
    ScheduledRoutineInspection,
    ScheduledRoutineSummary,
    WorkBoard,
    WorkCard,
    WorkColumn,
    WorkKind,
)
from daita.distribution import delivery_view
from daita.distribution.owner import construct_logical_delivery
from daita.host.client import RemoteAgent
from daita.llm.models import ModelSensitivity
from daita.routines.models import ScheduleKind
from daita.tui.app import DaitaApp
from daita.tui.commands import SLASH_COMMAND_COMPLETIONS
from daita.tui.screens.jobs import JobScreen
from daita.tui.screens.result import ResultScreen, render_result
from daita.tui.screens.routines import RoutineScreen
from daita.tui.widgets.command_center import WorkBoardView
from daita.tui.widgets.transcript import TranscriptView
from tests.support.distribution import inbox_distribution_plan
from tests.support.host import StartHost, host_workspace, remote_agent
from tests.tui._support import _tui_delivery_view, _tui_job

NOW = datetime(2026, 10, 18, 12, tzinfo=UTC)


def _card(
    kind: WorkKind,
    card_id: str,
    column: WorkColumn,
    *,
    title: str = "Weekly revenue report",
    status: str = "active",
    summary: str = "",
    started_at: datetime | None = None,
    due_at: datetime | None = None,
    routine_id: str | None = None,
    delivery_id: str | None = None,
    updated_at: datetime = NOW - timedelta(hours=2),
) -> WorkCard:
    return WorkCard(
        kind=kind,
        id=card_id,
        column=column,
        title=title,
        status=status,
        summary=summary,
        updated_at=updated_at,
        started_at=started_at,
        due_at=due_at,
        routine_id=routine_id,
        delivery_id=delivery_id,
    )


def _board(
    *cards: WorkCard, truncated: dict[WorkColumn, int] | None = None
) -> WorkBoard:
    return WorkBoard(
        columns=MappingProxyType(
            {
                column: tuple(card for card in cards if card.column is column)
                for column in WorkColumn
            }
        ),
        truncated=MappingProxyType(
            {column: (truncated or {}).get(column, 0) for column in WorkColumn}
        ),
        generated_at=NOW,
    )


def _result_inspection(delivery_id: str = "delivery-1") -> DeliveryInspection:
    (target,) = inbox_distribution_plan("conversation-1").targets
    return DeliveryInspection(
        delivery=construct_logical_delivery(
            delivery_id=delivery_id,
            agent_id="agent-1",
            conversation_id="conversation-1",
            subject_kind=DeliverySubjectKind.ROUTINE_OCCURRENCE,
            subject_id="occurrence-1",
            target=target,
            conclusion_kind=OutcomeConclusionKind.TERMINAL_RUN,
            conclusion_state=OutcomeState.SUCCEEDED,
            conclusion_id="run-routine",
            conclusion_digest="sha256:" + "1" * 64,
            conclusion_preview="Ready\x1b[31m @everyone",
            conclusion_preview_truncated=False,
            resulting_run_id="run-routine",
            artifact_references=(),
            effective_sensitivity=ModelSensitivity.INTERNAL,
            provenance_digest="sha256:" + "2" * 64,
            failure_code=None,
            observed_at=NOW - timedelta(hours=1),
        )
    )


async def _app_with_board(
    start_host: StartHost, monkeypatch: pytest.MonkeyPatch, boards: list[WorkBoard]
) -> tuple[DaitaApp, RemoteAgent]:
    harness = await start_host()
    agent = await remote_agent(harness, "work-board-tui")
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = agent

    async def work_board() -> WorkBoard:
        return boards[-1]

    monkeypatch.setattr(app.controller, "work_board", work_board)
    return app, agent


def _option_ids(listing: OptionList) -> list[str | None]:
    return [listing.get_option_at_index(i).id for i in range(listing.option_count)]


@pytest.mark.tui_driven
async def test_work_command_routes_to_the_work_tab_without_a_model_call(
    start_host: StartHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert any(item[0] == "/work" for item in SLASH_COMMAND_COMPLETIONS)
    assert not any(item[0].startswith("/inbox") for item in SLASH_COMMAND_COMPLETIONS)
    app, agent = await _app_with_board(start_host, monkeypatch, [_board()])
    outcome = await app.controller.dispatch_command("/work")
    assert (outcome.kind, outcome.screen) == ("screen", "work")
    malformed = await app.controller.dispatch_command("/work extra")
    assert (malformed.kind, malformed.message) == ("notice", "Usage: /work")
    try:
        async with app.run_test(size=(140, 36)) as pilot:
            await app._show_chat()
            chat = app.chat()
            assert chat is not None
            await app.submit_composer("/work")
            await pilot.pause()
            assert chat.section == "work"
            assert chat.query_one(WorkBoardView).display
            await pilot.press("ctrl+1")
            await pilot.pause()
            assert chat.section == "chat"
            await pilot.press("ctrl+3")
            await pilot.pause()
            assert chat.section == "work"
            assert isinstance(chat.focused, OptionList)
            assert chat.focused.id == "work-list"
            assert app.screen.query_one(TranscriptView).is_empty
            app.exit(0)
    finally:
        await agent.close()


@pytest.mark.tui_driven
async def test_board_groups_work_by_state_with_counts_and_truncation(
    start_host: StartHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    board = _board(
        _card(WorkKind.JOB, "job-running", WorkColumn.RUNNING, started_at=NOW),
        _card(
            WorkKind.JOB,
            "job-blocked",
            WorkColumn.NEEDS_YOU,
            status="blocked",
            summary="Waiting for you",
        ),
        _card(
            WorkKind.ROUTINE_RUN,
            "occurrence-failed",
            WorkColumn.NEEDS_YOU,
            status="failed",
            summary="routine_source_unavailable",
            delivery_id="delivery-failed",
        ),
        truncated={WorkColumn.NEEDS_YOU: 3},
    )
    app, agent = await _app_with_board(start_host, monkeypatch, [board])
    try:
        async with app.run_test(size=(140, 36)) as pilot:
            await app._show_chat()
            chat = app.chat()
            assert chat is not None
            chat.action_section("work")
            await app.refresh_background_status(notify_new=False)
            await pilot.pause()
            listing = chat.query_one("#work-list", OptionList)
            rows = [
                str(listing.get_option_at_index(index).prompt).strip()
                for index in range(listing.option_count)
            ]
            # What waits for the person leads; empty states are left out.
            assert _option_ids(listing) == [
                None,
                "job:job-blocked",
                "routine_run:occurrence-failed",
                None,
                None,
                "job:job-running",
            ]
            assert rows[0] == "Needs you · 5"
            assert rows[1].splitlines() == [
                "Weekly revenue report",
                "blocked · 2h ago · Waiting for you",
            ]
            assert rows[3] == "+3 more"
            assert rows[4] == "Running · 1"
            assert rows[5].splitlines()[1] == "active · 0m 00s"
            assert listing.highlighted == 1
            assert "Waiting for you" in str(
                chat.query_one("#detail-work", Static).content
            )
            assert str(chat.query_one("#tab-work", Tab).label) == "Work 5"
            assert chat.query_one("#tab-work").tooltip == (
                "1 running · 0 scheduled · 5 need you"
            )
            assert "5 need you" in str(chat.query_one("#status-bar").tooltip)
            app.exit(0)
    finally:
        await agent.close()


@pytest.mark.tui_driven
async def test_an_empty_board_says_so_and_fits_a_narrow_terminal(
    start_host: StartHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, agent = await _app_with_board(start_host, monkeypatch, [_board()])
    try:
        async with app.run_test(size=(60, 24)) as pilot:
            await app._show_chat()
            chat = app.chat()
            assert chat is not None
            chat.action_section("work")
            await app.refresh_background_status(notify_new=False)
            await pilot.pause()
            listing = chat.query_one("#work-list", OptionList)
            assert listing.get_option_at_index(0).disabled
            assert "Nothing is scheduled" in str(listing.get_option_at_index(0).prompt)
            assert 0 < listing.region.width and listing.region.right <= 60
            app.exit(0)
    finally:
        await agent.close()


@pytest.mark.tui_driven
@pytest.mark.parametrize(
    "card,screen_type,holds,expected_id",
    [
        (
            _card(WorkKind.JOB, "job-target", WorkColumn.RUNNING, started_at=NOW),
            JobScreen,
            "_job_id",
            "job-target",
        ),
        (
            _card(
                WorkKind.ROUTINE,
                "routine-target",
                WorkColumn.SCHEDULED,
                routine_id="routine-target",
                due_at=NOW + timedelta(hours=1),
            ),
            RoutineScreen,
            "_routine_id",
            "routine-target",
        ),
        (
            _card(
                WorkKind.ROUTINE_RUN,
                "occurrence-running",
                WorkColumn.RUNNING,
                routine_id="routine-target",
                started_at=NOW,
            ),
            RoutineScreen,
            "_routine_id",
            "routine-target",
        ),
        (
            _card(
                WorkKind.ROUTINE_RUN,
                "occurrence-1",
                WorkColumn.DONE,
                routine_id="routine-target",
                delivery_id="delivery-1",
                status="succeeded",
            ),
            ResultScreen,
            "_delivery_id",
            "delivery-1",
        ),
    ],
)
async def test_enter_opens_each_card_alone_and_esc_returns_to_the_work_tab(
    start_host: StartHost,
    monkeypatch: pytest.MonkeyPatch,
    card: WorkCard,
    screen_type: type,
    holds: str,
    expected_id: str,
) -> None:
    app, agent = await _app_with_board(start_host, monkeypatch, [_board(card)])
    job = _tui_job("job-target")
    routine = ScheduledRoutineSummary(
        routine_id="routine-target",
        title="Next report",
        state=RoutineState.ACTIVE,
        schedule_kind=ScheduleKind.ONCE,
        next_due_at=NOW + timedelta(hours=1),
        revision=1,
        occurrence_count=0,
        consecutive_failures=0,
    )

    async def inspect_job(job_id: str):
        return job if job_id == job.job_id else None

    async def list_routines():
        return (routine,)

    async def inspect_routine(routine_id: str):
        from tests.routines._storage_support import routine_record

        return ScheduledRoutineInspection(routine_record(routine_id=routine_id), ())

    async def inspect_delivery(delivery_id: str) -> DeliveryInspection | None:
        return _result_inspection(delivery_id)

    monkeypatch.setattr(app.controller, "inspect_job", inspect_job)
    monkeypatch.setattr(app.controller, "list_routines", list_routines)
    monkeypatch.setattr(app.controller, "inspect_routine", inspect_routine)
    monkeypatch.setattr(app.controller, "inspect_delivery", inspect_delivery)
    try:
        async with app.run_test(size=(140, 40)) as pilot:
            await app._show_chat()
            chat = app.chat()
            assert chat is not None
            chat.composer().load_text("keep this draft")
            chat.action_section("work")
            await app.refresh_background_status(notify_new=False)
            await pilot.pause()
            chat.query_one("#work-list", OptionList).focus()
            await pilot.press("enter")
            for _ in range(100):
                await pilot.pause(0.02)
                if isinstance(app.screen, screen_type):
                    break
            # The screen is that one item: no list of the others to pick from.
            assert isinstance(app.screen, screen_type)
            assert getattr(app.screen, holds) == expected_id
            assert not app.screen.query(OptionList)
            await pilot.press("escape")
            for _ in range(100):
                await pilot.pause(0.02)
                if app.screen is chat:
                    break
            assert app.screen is chat and chat.section == "work"
            assert chat.composer().text == "keep this draft"
            app.exit(0)
    finally:
        await agent.close()


@pytest.mark.tui_driven
async def test_d_dismisses_only_cards_that_carry_a_result(
    start_host: StartHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _card(
        WorkKind.ROUTINE_RUN,
        "occurrence-done",
        WorkColumn.DONE,
        status="succeeded",
        routine_id="routine-1",
        delivery_id="delivery-done",
    )
    job = _card(WorkKind.JOB, "job-done", WorkColumn.DONE, status="succeeded")
    boards = [_board(result, job)]
    dismissed: list[str] = []

    async def acknowledge_delivery(delivery_id: str):
        dismissed.append(delivery_id)
        boards.append(_board(job))
        return _tui_delivery_view(delivery_id)

    app, agent = await _app_with_board(start_host, monkeypatch, boards)
    monkeypatch.setattr(app.controller, "acknowledge_delivery", acknowledge_delivery)
    try:
        async with app.run_test(size=(140, 36)) as pilot:
            await app._show_chat()
            chat = app.chat()
            assert chat is not None
            chat.action_section("work")
            await app.refresh_background_status(notify_new=False)
            await pilot.pause()
            done = chat.query_one("#work-list", OptionList)
            done.focus()
            done.highlighted = _option_ids(done).index("job:job-done")
            await pilot.pause()
            view = chat.query_one(WorkBoardView)
            assert view.check_action("dismiss_card", ()) is False
            await pilot.press("d")
            await pilot.pause()
            assert dismissed == []

            done.highlighted = _option_ids(done).index("routine_run:occurrence-done")
            await pilot.pause()
            assert view.check_action("dismiss_card", ()) is True
            assert "d" in {
                key for key, value in chat.active_bindings.items() if value.binding.show
            }
            await pilot.press("d")
            for _ in range(100):
                await pilot.pause(0.02)
                if _option_ids(done) == [None, "job:job-done"]:
                    break
            assert dismissed == ["delivery-done"]
            assert _option_ids(done) == [None, "job:job-done"]
            app.exit(0)
    finally:
        await agent.close()


@pytest.mark.tui_driven
async def test_selection_survives_refresh_and_card_text_is_sanitized(
    start_host: StartHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _card(
        WorkKind.JOB,
        "job-one",
        WorkColumn.SCHEDULED,
        title="[bold]unsafe\x1b[2J",
        status="queued",
        summary="progress\x1b[31m [red]note[/red]",
    )
    second = _card(WorkKind.JOB, "job-two", WorkColumn.SCHEDULED, status="queued")
    boards = [_board(first, second)]
    app, agent = await _app_with_board(start_host, monkeypatch, boards)
    try:
        async with app.run_test(size=(140, 36)) as pilot:
            await app._show_chat()
            chat = app.chat()
            assert chat is not None
            chat.action_section("work")
            await app.refresh_background_status(notify_new=False)
            await pilot.pause()
            scheduled = chat.query_one("#work-list", OptionList)
            prompt = str(scheduled.get_option_at_index(1).prompt)
            assert "[bold]" in prompt and "[red]note[/red]" in prompt
            assert "\x1b" not in prompt
            assert prompt.count("\n") == 1
            scheduled.focus()
            scheduled.highlighted = 2
            boards.append(
                _board(
                    _card(WorkKind.JOB, "job-new", WorkColumn.SCHEDULED),
                    first,
                    second,
                )
            )
            await app.refresh_background_status(notify_new=False)
            await pilot.pause()
            assert chat.focused is scheduled
            assert scheduled.get_option_at_index(scheduled.highlighted).id == (
                "job:job-two"
            )
            app.exit(0)
    finally:
        await agent.close()


@pytest.mark.tui_driven
async def test_new_needs_you_or_done_cards_notify_once_per_batch(
    start_host: StartHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    waiting = _card(WorkKind.JOB, "job-waiting", WorkColumn.NEEDS_YOU, status="blocked")
    boards = [_board(waiting)]
    app, agent = await _app_with_board(start_host, monkeypatch, boards)
    notifications: list[tuple[str, str | None]] = []

    def notify(message: str, *, title: str | None = None, **_kwargs: object) -> None:
        notifications.append((message, title))

    monkeypatch.setattr(app, "notify", notify)
    try:
        async with app.run_test(size=(110, 32)) as pilot:
            await app._show_chat()
            await pilot.pause()
            await app.refresh_background_status(notify_new=True)
            assert notifications == []

            boards.append(
                _board(
                    waiting,
                    _card(WorkKind.JOB, "job-new-1", WorkColumn.NEEDS_YOU),
                    _card(WorkKind.JOB, "job-new-2", WorkColumn.NEEDS_YOU),
                    _card(WorkKind.JOB, "job-finished", WorkColumn.DONE),
                )
            )
            await app.refresh_background_status(notify_new=True)
            await app.refresh_background_status(notify_new=True)
            assert notifications == [("2 items need you. Open /work.", "Work")]

            boards.append(
                replace(
                    boards[-1],
                    columns=MappingProxyType(
                        {
                            **boards[-1].columns,
                            WorkColumn.DONE: (
                                *boards[-1].columns[WorkColumn.DONE],
                                _card(WorkKind.JOB, "job-later", WorkColumn.DONE),
                            ),
                        }
                    ),
                )
            )
            await app.refresh_background_status(notify_new=True)
            assert notifications[1:] == [("1 item finished. Open /work.", "Work")]
            assert app.screen.query_one(TranscriptView).is_empty
            app.exit(0)
    finally:
        await agent.close()


@pytest.mark.tui_driven
async def test_result_screen_shows_a_sanitized_result_and_dismisses_it(
    start_host: StartHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, agent = await _app_with_board(start_host, monkeypatch, [_board()])
    inspection = _result_inspection()
    dismissed: list[str] = []

    async def inspect_delivery(delivery_id: str) -> DeliveryInspection | None:
        return inspection if delivery_id == "delivery-1" else None

    async def acknowledge_delivery(delivery_id: str):
        dismissed.append(delivery_id)
        return delivery_view(inspection.delivery)

    monkeypatch.setattr(app.controller, "inspect_delivery", inspect_delivery)
    monkeypatch.setattr(app.controller, "acknowledge_delivery", acknowledge_delivery)
    try:
        async with app.run_test(size=(110, 36)) as pilot:
            await app.push_screen(ResultScreen(delivery_id="delivery-missing"))
            for _ in range(100):
                await pilot.pause(0.02)
                if str(app.screen.query_one("#result-error", Static).content):
                    break
            assert "no longer exists" in str(
                app.screen.query_one("#result-error", Static).content
            )
            assert not app.screen.check_action("dismiss_result", ())
            await pilot.press("escape")
            await pilot.pause()

            screen = ResultScreen(delivery_id="delivery-1", title="Weekly tickets")
            await app.push_screen(screen)
            assert str(screen.query_one("#result-title", Label).content) == (
                "Weekly tickets"
            )
            for _ in range(100):
                await pilot.pause(0.02)
                if "Ready?" in str(screen.query_one("#result-detail", Static).content):
                    break
            detail = str(screen.query_one("#result-detail", Static).content)
            assert "Ready?[31m @everyone" in detail
            assert "\x1b" not in detail
            assert "run-routine" not in detail  # ids and checksums stay off screen
            assert "never reruns" in str(
                screen.query_one("#result-help", Static).content
            )
            assert screen.check_action("dismiss_result", ())
            await pilot.press("d")
            for _ in range(100):
                await pilot.pause(0.02)
                if app.screen is not screen:
                    break
            assert dismissed == ["delivery-1"]
            assert app.screen is not screen
            app.exit(0)
    finally:
        await agent.close()


def test_result_rendering_withholds_blocked_reports_and_marks_bounded_previews():
    available = _tui_delivery_view(report="bounded preview")
    truncated = replace(
        available,
        conclusion_preview_truncated=True,
    )
    assert "Preview truncated" in render_result(truncated)

    blocked = replace(
        available,
        state=DeliveryState.BLOCKED,
        conclusion_preview="",
        blocked_reason_code="sensitivity_exceeds_destination",
    )
    rendered = render_result(blocked)
    assert "bounded preview" not in rendered
    assert "withheld here" in rendered
    assert "sensitivity_exceeds_destination" in rendered

    routine_escalation = replace(
        available,
        subject_kind=DeliverySubjectKind.ROUTINE_OCCURRENCE,
        subject_id="occurrence-pre-run-failure",
        conclusion_kind=OutcomeConclusionKind.NO_MODEL_OCCURRENCE,
        conclusion_state=OutcomeState.FAILED,
        resulting_run_id=None,
        conclusion_preview="",
        failure_code="routine_precheck_unavailable",
    )
    escalation = render_result(routine_escalation)
    assert "occurrence-pre-run-failure" not in escalation
    assert escalation.startswith("✗ Failed")
    assert "failed before it could start" in escalation
    assert "Reason: routine_precheck_unavailable" in escalation


@pytest.mark.tui_driven
async def test_a_review_card_opens_memory_not_routines(
    start_host: StartHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    card = _card(
        WorkKind.CATALOG_REVIEW,
        "resource-1",
        WorkColumn.NEEDS_YOU,
        title="2 notes need review after changes to sales.orders",
        status="needs_review",
    )
    app, agent = await _app_with_board(start_host, monkeypatch, [_board(card)])
    opened: list[str] = []

    async def handle_command(command: str) -> None:
        opened.append(command)

    monkeypatch.setattr(app, "_handle_command", handle_command)
    try:
        async with app.run_test(size=(140, 40)) as pilot:
            await app._show_chat()
            chat = app.chat()
            assert chat is not None
            chat.action_section("work")
            await app.refresh_background_status(notify_new=False)
            await pilot.pause()
            listing = chat.query_one("#work-list", OptionList)
            assert "sales.orders" in str(listing.get_option_at_index(1).prompt)
            listing.focus()
            await pilot.press("enter")
            for _ in range(100):
                await pilot.pause(0.02)
                if opened:
                    break
            assert opened == ["/memory"]
            assert not isinstance(app.screen, RoutineScreen)
            app.exit(0)
    finally:
        await agent.close()


def test_home_leads_with_what_needs_the_person_and_is_empty_without_work():
    from daita.tui.widgets.command_center import home_text

    assert not home_text(_board())
    home = home_text(
        _board(
            _card(WorkKind.JOB, "job-running", WorkColumn.RUNNING, started_at=NOW),
            _card(WorkKind.JOB, "job-blocked", WorkColumn.NEEDS_YOU, status="blocked"),
        )
    ).plain
    assert home.startswith("Needs you")
    assert home.index("Needs you") < home.index("Running")


@pytest.mark.tui_driven
async def test_text_sent_during_a_run_waits_and_returns_if_the_run_stops(
    start_host: StartHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    app, agent = await _app_with_board(start_host, monkeypatch, [_board()])
    try:
        async with app.run_test(size=(100, 30)) as pilot:
            await app._show_chat()
            chat = app.chat()
            assert chat is not None
            app._run_task = asyncio.create_task(asyncio.sleep(60))
            await app.submit_composer("and by month")
            await pilot.pause()
            assert app._queued == ["and by month"]
            assert "and by month" in str(chat.query_one("#queued", Static).content)
            # A stopped run sends nothing unasked: the text comes back.
            app._return_queued()
            assert chat.composer().text == "and by month" and not app._queued
            app._run_task.cancel()
            app._run_task = None
            app.exit(0)
    finally:
        await agent.close()


@pytest.mark.tui_driven
async def test_a_paused_routine_is_listed_on_the_work_tab(
    start_host: StartHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, agent = await _app_with_board(start_host, monkeypatch, [_board()])
    paused = ScheduledRoutineSummary(
        routine_id="routine-paused",
        title="Weekly totals",
        state=RoutineState.PAUSED,
        schedule_kind=ScheduleKind.INTERVAL,
        next_due_at=None,
        revision=2,
        occurrence_count=0,
        consecutive_failures=0,
    )

    async def list_routines():
        return (paused,)

    monkeypatch.setattr(app.controller, "list_routines", list_routines)
    try:
        async with app.run_test(size=(140, 40)) as pilot:
            await app._show_chat()
            chat = app.chat()
            assert chat is not None
            chat.action_section("work")
            await app.refresh_background_status(notify_new=False)
            await pilot.pause()
            listing = chat.query_one("#work-list", OptionList)
            rows = {
                listing.get_option_at_index(index).id: str(
                    listing.get_option_at_index(index).prompt
                )
                for index in range(listing.option_count)
            }
            assert "paused" in rows["routine:routine-paused"]
            app.exit(0)
    finally:
        await agent.close()
