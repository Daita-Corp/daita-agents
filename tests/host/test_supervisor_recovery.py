"""The host reopens an agent whose job or routine supervisor gave up."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from datetime import UTC, datetime, timedelta

import pytest

from daita import JobState, OnceSchedule, RoutineIntent, cli_commands as cli, connect
from daita.host.client import RemoteAgent
from daita.host.registry import REOPEN_HOLD_SECONDS, REOPEN_MAX_SECONDS, REOPEN_SECONDS
from daita.host.supervise import host_status
from daita.hosting.execution_governor import (
    AdmissionDrainTimeout,
    RunAdmissionCoordinator,
)
from daita.llm.models import ModelRequest, ModelResponse
from daita.storage.errors import StorageCommitUnknownError, StorageUnavailableError
from daita.storage.sqlite import SQLiteStateStore
from tests.support.approval_learning import (
    MockModelProvider,
    _call,
    _memory_call,
    _stop,
)
from tests.support.host import (
    Clock,
    HostHarness,
    StartHost,
    bounded,
    measured,
    pending_interaction,
    value,
)
from tests.support.jobs import JobModel, reply

pytestmark = pytest.mark.integration

SECRET = "secret connection string"
# A process that holds an agent's writer lock, as a script with it open does.
HOLD_LOCK = """
import fcntl, os, sys, time
lock = open(sys.argv[1], "r+")
fcntl.flock(lock, fcntl.LOCK_EX)
lock.truncate(0)
lock.write(f"pid={os.getpid()}\\nrole=script\\n")
lock.flush()
print("held", flush=True)
time.sleep(600)
"""


class Faults:
    """Storage failures a test switches on and off in every open agent."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._monkeypatch = monkeypatch
        self.poll = False  # the supervisor's next reads fail while set
        self.once = False  # only the next read fails
        self.polls_failed = 0
        self.open = False  # opening an agent's state fails while set
        # Held while a test sends a request: a reopen would cut the request off.
        self.request = asyncio.Lock()
        original_open = SQLiteStateStore.open

        async def open_state(*args: object, **kwargs: object) -> SQLiteStateStore:
            if self.open:
                raise StorageUnavailableError(SECRET)
            return await original_open(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(SQLiteStateStore, "open", open_state)
        self.fail("next_routine_deadline")

    def fail(self, operation: str) -> None:
        original = getattr(SQLiteStateStore, operation)

        async def read(store: SQLiteStateStore, *args: object, **kwargs: object):
            if self.poll:
                async with self.request:
                    self.poll = not self.once
                    self.polls_failed += 1
                    raise StorageCommitUnknownError(SECRET)
            return await original(store, *args, **kwargs)

        self._monkeypatch.setattr(SQLiteStateStore, operation, read)


@pytest.fixture
def faults(monkeypatch: pytest.MonkeyPatch) -> Faults:
    return Faults(monkeypatch)


class Notices(list[str]):
    def __call__(self, _title: str, text: str) -> None:
        self.append(text)


async def _routine(agent: RemoteAgent, faults: Faults, due_in: timedelta) -> str:
    """Schedule a routine, which also wakes the routine supervisor."""

    async with faults.request:
        routine = await agent.create_routine(
            RoutineIntent(
                title="Paid invoice count",
                prompt="Report the paid invoice count.",
                schedule=OnceSchedule(datetime.now(UTC) + due_in),
            )
        )
    return routine.routine_id


async def _stop_routines(
    harness: HostHarness, faults: Faults, name: str = "sales"
) -> None:
    """Make the routine supervisor of one open agent give up."""

    failed = faults.polls_failed
    agent = await connect(name, cwd=harness.work(), root=harness.root)
    try:
        faults.poll = True
        await _routine(agent, faults, timedelta(days=1))
        await bounded(lambda: faults.polls_failed > failed)
    finally:
        await agent.close()


async def _lose_agent(harness: HostHarness, faults: Faults) -> None:
    """Stop ``sales``'s routines and let the host's reopen of it fail."""

    faults.open = True
    await _stop_routines(harness, faults)
    faults.poll = False
    await bounded(lambda: harness.host.registry.open_names() == ())
    await bounded(lambda: _stopped(harness)["reopen_error"])


def _stopped(harness: HostHarness) -> dict[str, object]:
    (stopped,) = harness.host.registry.stopped()
    return stopped


def _running(harness: HostHarness, name: str = "sales") -> bool:
    agent = harness.host.registry.opened(name)
    return agent is not None and all(
        item.state == "running" for item in agent.background_status()
    )


@pytest.mark.parametrize("supervisor", ["jobs", "routines"])
async def test_a_fault_that_clears_is_repaired_without_telling_anyone(
    start_host: StartHost, faults: Faults, supervisor: str
) -> None:
    clock, sent, model = Clock(), Notices(), JobModel()
    model.script(main=[reply(text="Checked.")])
    harness = await start_host(
        model=model, clock=clock, sweep_seconds=0.02, notify=sent
    )
    await harness.create_agent()
    agent = await connect("sales", cwd=harness.work(), root=harness.root)
    before = harness.host.registry.opened("sales")

    def reopened() -> bool:
        return _running(harness) and harness.host.registry.opened("sales") != before

    try:
        faults.poll = faults.once = True
        if supervisor == "jobs":
            faults.fail("list_jobs")
            async with faults.request:
                job = await agent.start_job("Check every invoice.")
            await bounded(reopened)

            # The job its supervisor never picked up runs after the reopen.
            async def done() -> bool:
                current = await agent.inspect_job(job.job_id)
                return current is not None and current.state is JobState.DONE

            await bounded(done)
        else:
            await _routine(agent, faults, timedelta(days=1))
            await bounded(reopened)
        clock.tick(REOPEN_MAX_SECONDS)
        await asyncio.sleep(0.2)
        assert _running(harness) and harness.host.registry.stopped() == ()
    finally:
        await agent.close()
    assert not [text for text in sent if "background work" in text]


async def test_a_lasting_fault_is_retried_apart_told_once_and_then_catches_up(
    start_host: StartHost,
    faults: Faults,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clock, sent = Clock(), Notices()
    model = MockModelProvider((measured("Seven are paid."),))
    harness = await start_host(
        model=model, clock=clock, sweep_seconds=0.02, notify=sent
    )
    await harness.create_agent()
    agent = await connect("sales", cwd=harness.work(), root=harness.root)
    try:
        due = datetime.now(UTC) + timedelta(seconds=2)
        faults.poll = True
        routine_id = await _routine(agent, faults, timedelta(seconds=2))

        # The supervisor stops, is reopened at once and stops again.
        await bounded(lambda: faults.polls_failed == 2)
        for _ in range(2):
            tried = faults.polls_failed
            await asyncio.sleep(0.2)
            assert faults.polls_failed == tried
            await bounded(lambda: clock.ticked(lambda: faults.polls_failed > tried))
        tried = faults.polls_failed
        clock.tick(REOPEN_SECONDS)  # enough at first; by now the wait has grown
        await asyncio.sleep(0.2)
        assert faults.polls_failed == tried

        status = await asyncio.to_thread(host_status, harness.paths)
        assert status is not None
        assert isinstance(status["stopped"], tuple)
        (stopped,) = status["stopped"]
        assert stopped["agent"] == "sales"
        assert stopped["failures"] == {"routines": StorageCommitUnknownError.code}
        capsys.readouterr()
        await asyncio.to_thread(
            cli.main, ["--root", str(harness.root), "host", "status"]
        )
        shown = capsys.readouterr().out
        assert "sales" in shown and StorageCommitUnknownError.code in shown

        await bounded(lambda: datetime.now(UTC) > due)
        faults.poll = False
        await bounded(lambda: clock.ticked(lambda: _running(harness)))
        assert len(await bounded(agent.list_deliveries)) == 1
        inspection = await agent.inspect_routine(routine_id)
        assert inspection is not None and len(inspection.recent_occurrences) == 1
        model.assert_consumed()
        assert harness.host.registry.stopped() == ()
    finally:
        await agent.close()
    # Told although a client watched: no client shows stopped background work.
    assert len([text for text in sent if "background work" in text]) == 1
    assert SECRET not in caplog.text + str(sent) + str(status) + shown


async def test_an_agent_that_cannot_open_is_retried_and_never_taken_over(
    start_host: StartHost, faults: Faults
) -> None:
    clock, sent = Clock(), Notices()
    harness = await start_host(
        model=MockModelProvider(()), clock=clock, sweep_seconds=0.02, notify=sent
    )
    await harness.create_agent()
    await _lose_agent(harness, faults)
    assert _stopped(harness)["failures"] == {"routines": StorageCommitUnknownError.code}

    lock = harness.root / "agents" / "sales" / "run" / "host.lock"
    other = subprocess.Popen(
        [sys.executable, "-c", HOLD_LOCK, str(lock)], stdout=subprocess.PIPE
    )
    try:
        assert other.stdout is not None
        assert await asyncio.to_thread(other.stdout.readline) == b"held\n"
        faults.open = False
        await bounded(
            lambda: clock.ticked(
                lambda: _stopped(harness)["reopen_error"] == "agent_locked"
            )
        )
        assert _stopped(harness)["restart_host"] is False
        assert harness.host.registry.open_names() == ()
        assert other.poll() is None
    finally:
        other.kill()
        other.communicate()

    await bounded(lambda: clock.ticked(lambda: _running(harness)))
    assert harness.host.registry.stopped() == ()
    assert len(sent) == 1


async def test_a_failed_close_points_to_a_host_restart_and_delays_no_other_agent(
    start_host: StartHost, faults: Faults, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = Notices()
    harness = await start_host(
        model=MockModelProvider(()), sweep_seconds=0.02, notify=sent
    )
    for name in ("ops", "sales"):
        await harness.create_agent(name)
    closing, give_up = asyncio.Event(), asyncio.Event()
    close = RunAdmissionCoordinator.close

    async def first_never_settles(
        coordinator: RunAdmissionCoordinator, *, deadline: float
    ) -> None:
        if not closing.is_set():
            closing.set()
            await give_up.wait()
            raise AdmissionDrainTimeout("admitted work did not settle")
        await close(coordinator, deadline=deadline)

    monkeypatch.setattr(RunAdmissionCoordinator, "close", first_never_settles)
    await _stop_routines(harness, faults)
    faults.poll = False
    await asyncio.wait_for(closing.wait(), 10)

    # While that close hangs, the sweep repairs another agent.
    before = harness.host.registry.opened("ops")
    await _stop_routines(harness, faults, "ops")
    faults.poll = False
    await bounded(
        lambda: _running(harness, "ops")
        and harness.host.registry.opened("ops") is not before
    )
    assert sent == [] and not give_up.is_set()

    give_up.set()
    await bounded(lambda: sent)
    assert "daita host restart" in sent[0]
    assert _stopped(harness)["restart_host"] is True


@pytest.mark.parametrize("action", ["close", "delete"])
async def test_an_agent_closed_or_deleted_on_purpose_is_not_brought_back(
    start_host: StartHost, faults: Faults, action: str
) -> None:
    clock = Clock()
    harness = await start_host(
        model=MockModelProvider(()), clock=clock, sweep_seconds=0.02
    )
    await harness.create_agent()
    await _lose_agent(harness, faults)

    faults.open = False
    if action == "close":
        value(await harness.http.post("/v1/agents/sales/close"))
    else:
        value(await harness.http.delete("/v1/agents/sales"))
    for _ in range(10):
        clock.tick(REOPEN_MAX_SECONDS)
        await asyncio.sleep(0.03)
    assert harness.host.registry.open_names() == ()
    assert harness.host.registry.stopped() == ()


async def test_an_open_question_is_waited_for_before_the_reopen(
    start_host: StartHost, faults: Faults
) -> None:
    script = (_call(_memory_call(content="note")), _stop("Saved."))
    harness = await start_host(
        model=MockModelProvider(script), clock=Clock(), sweep_seconds=0.02
    )
    await harness.create_agent()
    await harness.submit(message="Remember this.", cwd=str(harness.work()))
    question = await pending_interaction(harness.http, "sales")
    await _stop_routines(harness, faults)
    faults.poll = False

    await asyncio.sleep(0.3)
    assert (await pending_interaction(harness.http, "sales"))["id"] == question["id"]
    assert not _running(harness)
    value(
        await harness.http.post(
            f"/v1/agents/sales/interactions/{question['id']}",
            json={"decision": "approve"},
        )
    )
    await bounded(lambda: _running(harness))


async def test_a_job_run_is_cut_off_only_after_the_bound_and_then_continues(
    start_host: StartHost, faults: Faults
) -> None:
    clock, model = Clock(), JobModel()
    started, cut_off = asyncio.Event(), asyncio.Event()

    async def endless(_request: ModelRequest) -> ModelResponse:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cut_off.set()
        raise AssertionError("unreachable")

    model.script(main=[endless, reply(text="Finished after the reopen.")])
    harness = await start_host(model=model, clock=clock, sweep_seconds=0.02)
    await harness.create_agent()
    agent = await connect("sales", cwd=harness.work(), root=harness.root)
    try:
        job = await agent.start_job("Check every invoice.")
        await asyncio.wait_for(started.wait(), 10)
        await _stop_routines(harness, faults)
        faults.poll = False
        clock.tick(REOPEN_HOLD_SECONDS / 2)
        await asyncio.sleep(0.3)
        assert not cut_off.is_set()

        clock.tick(REOPEN_HOLD_SECONDS)
        await bounded(lambda: cut_off.is_set() and _running(harness))

        async def done() -> bool:
            current = await agent.inspect_job(job.job_id)
            return current is not None and current.state is JobState.DONE

        await bounded(done, timeout=20)
        assert cut_off.is_set() and _running(harness)
        assert model.kinds() == ["job", "job"]
    finally:
        await agent.close()
