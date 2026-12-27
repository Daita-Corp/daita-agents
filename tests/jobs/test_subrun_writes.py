"""A job's sub-runs ask the person for their writes, as its main run does.

The cards here are the host's own, so answering, expiring and closing one is
what a client sees.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, cast

import pytest

from daita import Agent, ApprovalRequest, WorkCard, WorkColumn
from daita.capabilities import EffectOutcome
from daita.host.interactions import InteractionHub, InteractionKind, approval_handler
from daita.jobs import DelegationState, Job, JobState
from daita.jobs.models import UNANSWERED_APPROVAL_QUESTION
from daita.jobs.supervisor import RunChildren
from daita.llm.models import ModelRequest, ToolCall
from tests.support.host import bounded
from tests.support.job_writes import open_write_agent, write_steps
from tests.support.jobs import (
    JobModel,
    SubrunStep,
    in_state,
    reply,
    tool_result,
    wait_for_job,
)
from tests.support.write_database import write_guardrails

pytestmark = pytest.mark.integration

OBJECTIVE = "Record new companies."
PERSON = "person"


class _Bus:
    def publish(self, *_event: object) -> None: ...


@dataclass
class _Job:
    agent: Agent
    model: JobModel
    db: Any
    batch: Mapping[str, object]
    hub: InteractionHub
    outcomes: dict[str, str] = field(default_factory=dict)

    def helper(self, company: str) -> SubrunStep:
        """A sub-run that writes one company and records how the write ended."""

        row = (f"{company}.test", company, f"https://source.test/{company}")
        steps: list[Any] = [
            *write_steps({**self.batch, "parameters": row}),
            self._report(company),
        ]

        def step(request: ModelRequest) -> Any:
            following = steps.pop(0)
            return following(request) if callable(following) else following

        return step

    def _report(self, name: str) -> Callable[[ModelRequest], Any]:
        def report(request: ModelRequest) -> Any:
            error = tool_result(request, "write").output.get("error")
            self.outcomes[name] = (
                str(error["code"]) if isinstance(error, Mapping) else "written"
            )
            return reply(text="Done.")

        return report

    def cards(self) -> dict[str, tuple[str, ApprovalRequest]]:
        """The open cards by the company each asks to write."""

        found = {}
        for view in self.hub.pending(PERSON):
            request = cast(Any, view["request"])["approval"]
            company = re.search(r"(\w+)\.test", str(request.arguments))
            assert company is not None
            found[company[1]] = (str(view["id"]), request)
        return found

    async def opened(self, *companies: str) -> dict[str, tuple[str, ApprovalRequest]]:
        async def shown() -> object:
            assert not self.model.errors, self.model.errors
            cards = self.cards()
            return cards if set(companies) <= set(cards) else None

        return cast(Any, await bounded(shown, timeout=20))

    def answer(self, company: str, decision: str) -> None:
        self.hub.answer(PERSON, self.cards()[company][0], {"decision": decision})

    async def until(self, job: Job, *states: JobState) -> Job:
        return await wait_for_job(
            self.agent, job.job_id, in_state(*states), model=self.model
        )


@pytest.fixture
async def open_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Callable[..., Any]]:
    opened: list[Agent] = []

    async def open_(expiry: timedelta = timedelta(hours=24)) -> _Job:
        hub = InteractionHub(cast(Any, _Bus()), expiry=expiry)
        model = JobModel()
        agent, db, batch = await open_write_agent(
            tmp_path,
            monkeypatch,
            model,
            approval_handler(hub, PERSON, InteractionKind.TOOL_APPROVAL),
        )
        opened.append(agent)
        return _Job(agent, model, db, batch, hub)

    yield open_
    for agent in opened:
        await agent.close()


def delegate(goal: str, **options: object) -> ToolCall:
    return ToolCall(goal, "delegate", {"goal": goal, "context": "", **options})


def an_hour_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Move the event loop's clock past every time limit a job's run has."""

    loop = asyncio.get_running_loop()
    clock = loop.time
    monkeypatch.setattr(loop, "time", lambda: clock() + 3_600)


async def test_a_card_names_the_job_and_the_helper_and_stops_both_clocks(
    open_job: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    job = await open_job()
    other_finished = asyncio.Event()

    def other(request: ModelRequest) -> Any:
        other_finished.set()
        return reply(text="Counted.")

    job.model.script(
        main=[
            reply(delegate("Write north"), delegate("Count")),
            reply(text="Recorded."),
        ],
        subruns={"Write north": job.helper("north"), "Count": other},
    )
    started = await job.agent.start_job(OBJECTIVE)
    _id, request = (await job.opened("north"))["north"]
    assert request.requester is not None
    assert OBJECTIVE in request.requester and "Write north" in request.requester

    # The board says so: the job is still running, but waits for the person.
    async def board_card() -> WorkCard:
        board = await job.agent.work_board()
        (card,) = board.columns[WorkColumn.RUNNING]
        return card

    waiting = await board_card()
    assert waiting.id == started.job_id and "approval" in waiting.summary
    assert waiting.conversation_id == started.conversation_id

    # The open card holds up neither the other helper nor its result.
    await asyncio.wait_for(other_finished.wait(), timeout=20)

    async def counted() -> object:
        current = await job.agent.inspect_job(started.job_id)
        assert current is not None
        return DelegationState.DONE in [item.state for item in current.delegations]

    await bounded(counted, timeout=20)
    an_hour_passes(monkeypatch)
    await asyncio.sleep(0.1)
    assert "north" in job.cards()
    job.answer("north", "approve")

    done = await job.until(started, JobState.DONE, JobState.WAITING_FOR_YOU)
    assert done.state is JobState.DONE and done.run_count == 1
    assert {item.state for item in done.delegations} == {DelegationState.DONE}
    assert job.outcomes == {"north": "written"} and job.db.inserts() == 1
    (receipt,) = await job.agent.list_effects()
    assert receipt.outcome is EffectOutcome.SUCCEEDED


async def test_a_run_waiting_for_a_background_helper_waits_for_its_card(
    open_job: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    job = await open_job()
    waiting = asyncio.Event()
    settle = RunChildren.settle

    async def settling(self: RunChildren) -> None:
        waiting.set()
        await settle(self)

    monkeypatch.setattr(RunChildren, "settle", settling)
    job.model.script(
        main=[
            reply(delegate("Write north", background=True)),
            reply(text="Waiting for it."),
            reply(text="Recorded."),
        ],
        subruns={"Write north": job.helper("north")},
    )
    started = await job.agent.start_job(OBJECTIVE)
    await job.opened("north")
    await asyncio.wait_for(waiting.wait(), timeout=20)
    an_hour_passes(monkeypatch)
    await asyncio.sleep(0.1)
    job.answer("north", "approve")

    done = await job.until(started, JobState.DONE, JobState.WAITING_FOR_YOU)
    assert done.state is JobState.DONE and done.run_count == 1
    assert job.outcomes == {"north": "written"}


async def test_one_always_allow_lets_the_waiting_cards_it_covers_through(
    open_job: Callable[..., Any],
) -> None:
    job = await open_job()
    job.model.script(
        main=[
            reply(delegate("Write north"), delegate("Write south")),
            reply(text="Recorded."),
        ],
        subruns={
            "Write north": job.helper("north"),
            "Write south": job.helper("south"),
        },
        # Another conversation asks for the same kind of write.
        user=[*write_steps(job.batch), job._report("chat")],
    )
    started = await job.agent.start_job(OBJECTIVE)
    chat = asyncio.create_task(job.agent.run("Record it."))
    await job.opened("north", "south", "new")

    job.answer("north", "always_allow")
    await job.until(started, JobState.DONE)
    assert job.outcomes == {"north": "written", "south": "written"}
    receipts = await job.agent.list_effects()
    # Only the write no person was asked about on its own names the permission.
    assert sum(bool(item.capability_grant_digest) for item in receipts) == 1
    assert set(job.cards()) == {"new"}

    job.answer("new", "deny")
    await chat
    assert job.outcomes["chat"] == "approval_denied" and job.db.inserts() == 2


async def test_a_covered_card_still_passes_its_own_checks_before_it_writes(
    open_job: Callable[..., Any],
) -> None:
    job = await open_job()
    job.model.script(
        main=[
            reply(delegate("Write north"), delegate("Write south")),
            reply(text="Not recorded."),
        ],
        subruns={
            "Write north": job.helper("north"),
            "Write south": job.helper("south"),
        },
    )
    started = await job.agent.start_job(OBJECTIVE)
    await job.opened("north", "south")
    # The database takes the permission away while both cards are open.
    job.db.guardrails = write_guardrails(can_insert_columns=False)
    job.answer("north", "always_allow")

    await job.until(started, JobState.DONE)
    assert "written" not in job.outcomes.values() and len(job.outcomes) == 2
    assert job.db.inserts() == 0 and await job.agent.list_effects() == ()


@pytest.mark.parametrize("asks", ["main", "helper", "background_helper"])
async def test_an_expired_card_puts_the_job_in_needs_you(
    open_job: Callable[..., Any], asks: str
) -> None:
    job = await open_job(expiry=timedelta(seconds=0.3))
    first: list[Any] = {
        "main": write_steps(job.batch),
        "helper": [reply(delegate("Write north"))],
        "background_helper": [
            reply(delegate("Write north", background=True)),
            reply(text="Waiting for it."),
        ],
    }[asks]
    job.model.script(main=first, subruns={"Write north": job.helper("north")})
    started = await job.agent.start_job(OBJECTIVE)

    waiting = await job.until(started, JobState.WAITING_FOR_YOU, JobState.FAILED)
    assert waiting.state is JobState.WAITING_FOR_YOU
    assert waiting.question == UNANSWERED_APPROVAL_QUESTION
    assert waiting.run_count == 1 and not job.cards()
    assert job.db.inserts() == 0 and await job.agent.list_effects() == ()

    job.model.main.clear()
    job.model.script(main=[reply(text="Finished without it.")])
    await job.agent.answer_job(started.job_id, "Skip it.")
    await job.until(started, JobState.DONE)


async def test_cancelling_a_job_closes_its_helpers_cards(
    open_job: Callable[..., Any],
) -> None:
    job = await open_job()
    job.model.script(
        main=[reply(delegate("Write north"), delegate("Write south"))],
        subruns={
            "Write north": job.helper("north"),
            "Write south": job.helper("south"),
        },
    )
    started = await job.agent.start_job(OBJECTIVE)
    await job.opened("north", "south")
    await job.agent.cancel_job(started.job_id)

    async def closed() -> object:
        return not job.cards()

    await bounded(closed, timeout=20)
    final = await job.until(started, JobState.CANCELLED)
    assert final.state is JobState.CANCELLED
    assert job.db.inserts() == 0 and await job.agent.list_effects() == ()


async def test_a_read_only_helper_still_cannot_write_or_ask(
    open_job: Callable[..., Any],
) -> None:
    job = await open_job()
    job.model.script(
        main=[
            reply(delegate("Write north", read_only=True)),
            reply(text="Not recorded."),
        ],
        subruns={"Write north": job.helper("north")},
    )
    started = await job.agent.start_job(OBJECTIVE)
    await job.until(started, JobState.DONE)
    assert job.outcomes["north"] != "written"
    assert not job.cards() and job.db.inserts() == 0
