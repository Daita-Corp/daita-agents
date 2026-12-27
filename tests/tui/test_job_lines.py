"""The chat shows one line for each unfinished job its conversation started."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Collection
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime

import pytest
from textual.pilot import Pilot

from daita import WorkBoard
from daita.jobs import Job, JobState
from daita.jobs.models import ChecklistItem, ChecklistStatus
from daita.tui.app import DaitaApp
from daita.tui.widgets.status import JobLines
from daita.tui.widgets.transcript import TranscriptView
from daita.work_board import project_work_board
from tests.support.host import StartHost, host_workspace, remote_agent
from tests.tui._support import _tui_job

pytestmark = pytest.mark.tui_driven

CHAT = "conversation-jobs"
STEPS = tuple(
    ChecklistItem(name, name, status)
    for name, status in (
        ("a", ChecklistStatus.DONE),
        ("b", ChecklistStatus.PENDING),
        ("c", ChecklistStatus.PENDING),
    )
)


class _Chat:
    """An open chat over jobs the test changes, seen through the real board."""

    def __init__(self, app: DaitaApp, pilot: Pilot[int]) -> None:
        self.app = app
        self.pilot = pilot
        self.jobs: dict[str, Job] = {}
        self.awaiting: Collection[str] = ()

    def put(self, job_id: str, objective: str, **changes: object) -> None:
        job = replace(_tui_job(job_id), objective=objective, checklist=STEPS)
        self.jobs[job_id] = replace(job, **changes)  # type: ignore[arg-type]

    async def work_board(self) -> WorkBoard:
        return project_work_board(
            jobs=self.jobs.values(),
            routines=(),
            active_occurrences=(),
            result_occurrences=(),
            deliveries=(),
            now=datetime(2026, 8, 23, 15, tzinfo=UTC),
            runs_awaiting_approval=self.awaiting,
        )

    async def conversation_jobs(self, conversation_id: str) -> tuple[Job, ...]:
        return tuple(
            job
            for job in self.jobs.values()
            if job.conversation_id == conversation_id
            and job.state in {JobState.DONE, JobState.FAILED}
        )

    async def refresh(self) -> list[str]:
        await self.app.refresh_background_status(notify_new=False)
        await self.pilot.pause()
        return self.lines()

    def lines(self) -> list[str]:
        """What is drawn, one entry per line; nothing while hidden."""

        chat = self.app.chat()
        assert chat is not None
        widget = chat.query_one(JobLines)
        if not widget.region.area:
            return []
        return [
            widget.render_line(row).text.strip() for row in range(widget.size.height)
        ]

    def transcript(self) -> str:
        chat = self.app.chat()
        assert chat is not None
        return chat.query_one(TranscriptView).copy_text()


@asynccontextmanager
async def _chat(
    start_host: StartHost,
    monkeypatch: pytest.MonkeyPatch,
    size: tuple[int, int] = (100, 30),
) -> AsyncIterator[_Chat]:
    harness = await start_host()
    agent = await remote_agent(harness, "job-lines-tui")
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = agent

    async def no_runs(_conversation_id: str) -> tuple[()]:
        return ()

    # The test refreshes by hand.
    monkeypatch.setattr(app, "_poll_background_status", lambda: None)
    monkeypatch.setattr(app.controller, "conversation_runs", no_runs)
    try:
        async with app.run_test(size=size) as pilot:
            chat = _Chat(app, pilot)
            monkeypatch.setattr(app.controller, "work_board", chat.work_board)
            monkeypatch.setattr(
                app.controller, "conversation_jobs", chat.conversation_jobs
            )
            await app._show_chat()
            app.controller.conversation_id = CHAT
            yield chat
            app.exit(0)
    finally:
        await agent.close()


async def test_a_line_shows_progress_and_when_the_job_waits_for_the_person(
    start_host: StartHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _chat(start_host, monkeypatch) as chat:
        chat.put(
            "job-load",
            "Load regional files\nContext the chat handed over.",
            current_run_id="run-load",
        )
        chat.put("job-other", "Belongs elsewhere", conversation_id="conversation-2")
        (line,) = await chat.refresh()
        assert "Load regional files" in line and "1 of 3" in line
        assert "handed over" not in line and "approval" not in line

        chat.awaiting = {"run-load"}
        (line,) = await chat.refresh()
        assert "1 of 3" in line and "approval" in line

        chat.awaiting = ()
        chat.put(
            "job-load",
            "Load regional files",
            state=JobState.WAITING_FOR_YOU,
            question="Which region?",
        )
        (line,) = await chat.refresh()
        assert "1 of 3" in line and "needs you" in line and "Which region?" in line

        # Another chat shows its own jobs at once, and a new one shows none.
        chat.app.controller.conversation_id = "conversation-2"
        await chat.app._replace_conversation_transcript()
        await chat.pilot.pause()
        (line,) = chat.lines()
        assert "Belongs elsewhere" in line
        chat.app.controller.conversation_id = None
        await chat.app._replace_conversation_transcript()
        await chat.pilot.pause()
        assert chat.lines() == []


@pytest.mark.parametrize(
    "ended,result",
    [
        ({"state": JobState.DONE, "final_summary": "All three loaded."}, "All three"),
        (
            {"state": JobState.FAILED, "failure_code": "job_run_failed"},
            "job_run_failed",
        ),
    ],
)
async def test_the_line_gives_way_to_the_result(
    start_host: StartHost,
    monkeypatch: pytest.MonkeyPatch,
    ended: dict[str, object],
    result: str,
) -> None:
    async with _chat(start_host, monkeypatch) as chat:
        chat.put("job-load", "Load regional files")
        assert len(await chat.refresh()) == 1

        # The result waits for the answer being written, and the line with it.
        answering: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        chat.app._run_task = asyncio.ensure_future(asyncio.wait_for(answering, None))
        chat.put("job-load", "Load regional files", **ended)
        for _ in range(2):
            (line,) = await chat.refresh()
            assert "Load regional files" in line and "1 of 3" not in line
            assert result not in chat.transcript()

        answering.set_result(None)
        await chat.app._run_task
        assert await chat.refresh() == []
        assert result in chat.transcript()


async def test_many_jobs_and_a_short_window_leave_room_for_the_chat(
    start_host: StartHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _chat(start_host, monkeypatch) as chat:
        for number in range(9):
            chat.put(f"job-{number}", f"Load file {number} " + "x" * 200)
        lines = await chat.refresh()
        assert 1 < len(lines) < 9
        assert any(character.isdigit() for character in lines[-1])
        await chat.pilot.resize_terminal(100, 10)
        await chat.pilot.pause()
        assert chat.lines() == []
        await chat.pilot.resize_terminal(100, 30)
        await chat.pilot.pause()
        assert chat.lines() == lines
