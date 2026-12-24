"""A job's writes ask a person, commit once and are never replayed.

An approval nobody answers within the job's idle limit holds the job as Needs
you; a delegated sub-run cannot ask, so its writes are refused.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from daita import Agent
from daita.adapters.mcp import SDKMCPClientFactory
from daita.capabilities import (
    ApprovalDecision,
    ApprovalHandler,
    ApprovalRequest,
    EffectOutcome,
)
from daita.jobs import DelegationState, JobState
from daita.jobs.models import APPROVAL_REFUSED_QUESTION, UNANSWERED_APPROVAL_QUESTION
from daita.llm.models import ModelRequest, ModelResponse, ToolCall
from daita.run_modes import MODE_POLICIES, RunMode
from daita.storage.sqlite_records import EffectResolutionDecision
from tests.support.jobs import (
    JobModel,
    in_state,
    job_payload,
    open_job_agent,
    reply,
    tool_result,
    wait_for_job,
)
from tests.support.mcp import mock_transport
from tests.support.native_writes import create_fixture
from tests.support.workspace import workspace_for
from tests.support.write_database import Connection

pytestmark = pytest.mark.integration

OBJECTIVE = "Record New Co in the companies table."


def write_steps(batch: Mapping[str, object]) -> list[Any]:
    """Load the write tool and write the fixture's one row in one call."""

    return [
        reply(ToolCall("load", "toolbox_load", {"tool_names": ["data_write"]})),
        reply(ToolCall("write", "data_write", dict(batch))),
    ]


async def _open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: JobModel,
    approve: ApprovalHandler | None,
) -> tuple[Agent, Any, Mapping[str, object]]:
    agent, _provider, db, alpha, *_rest, batch, clock, _approvals = (
        await create_fixture(tmp_path, monkeypatch)
    )
    await agent.close()
    reopened = await Agent.open(
        "native-acceptance",
        root=tmp_path,
        workspace=workspace_for(tmp_path),
        model=model,
        model_profile=model.model_profile,
        clock=lambda: clock[0],
        mcp_client_factory=SDKMCPClientFactory(http_transport=mock_transport(alpha)),
        approval_handler=approve,
    )
    return reopened, db, batch


async def test_a_job_write_asks_commits_once_and_is_not_replayed_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        return ApprovalDecision.APPROVE

    model = JobModel()
    seen: dict[str, object] = {}

    def wrote(request: ModelRequest) -> ModelResponse:
        write = tool_result(request, "write")
        assert not write.is_error, write.output
        return reply(ToolCall("q", "ask_user", {"question": "Anything else?"}))

    def resumed(request: ModelRequest) -> ModelResponse:
        seen["payload"] = job_payload(request)
        return reply(text="New Co is recorded.")

    agent, db, batch = await _open(tmp_path, monkeypatch, model, approve)
    model.script(main=[*write_steps(batch), wrote, resumed])
    try:
        job = await agent.start_job(OBJECTIVE)
        await wait_for_job(
            agent, job.job_id, in_state(JobState.WAITING_FOR_YOU), model=model
        )
        (request,) = asked
        assert request.capability_id == "data.write"
        assert request.requester == OBJECTIVE
        assert db.inserts() == 1
        (receipt,) = await agent.list_effects()
        assert receipt.outcome is EffectOutcome.SUCCEEDED

        await agent.answer_job(job.job_id, "No.")
        await wait_for_job(agent, job.job_id, in_state(JobState.DONE), model=model)
        payload = seen["payload"]
        assert isinstance(payload, Mapping)
        (committed,) = payload["committed_writes"]
        assert receipt.payload is not None
        assert committed["table"] == receipt.payload["table"]
        assert committed["source"] == "Company research"
        assert (committed["rows"], committed["writes"]) == (1, 1)
        # Resuming never replays the write, and asks nothing more.
        assert db.inserts() == 1 and len(asked) == 1
    finally:
        await agent.close()


async def test_a_write_cut_off_by_a_close_holds_the_job_after_the_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    committing, lost = asyncio.Event(), asyncio.Event()

    async def lost_commit(connection: Connection) -> None:
        if not connection.readonly:
            committing.set()
            await lost.wait()
            raise ConnectionError("lost")

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        return ApprovalDecision.APPROVE

    monkeypatch.setattr(Connection, "commit", lost_commit)
    model = JobModel()
    agent, db, batch = await _open(tmp_path, monkeypatch, model, approve)
    model.script(main=write_steps(batch))
    try:
        job = await agent.start_job(OBJECTIVE)
        await asyncio.wait_for(committing.wait(), timeout=30)
    finally:
        closing = asyncio.create_task(agent.close())
        await asyncio.sleep(0.1)  # the run is being cut off before the answer is lost
        lost.set()
        await closing
    written = db.inserts()

    agent = await open_job_agent(
        tmp_path, model, name="native-acceptance", reopen=True, approval_handler=approve
    )
    try:
        await wait_for_job(
            agent, job.job_id, in_state(JobState.WAITING_FOR_YOU), model=model
        )
        (receipt,) = await agent.list_effects(unresolved_only=True)
        assert receipt.outcome is EffectOutcome.UNCERTAIN
        assert db.inserts() == written
    finally:
        await agent.close()


async def test_a_chat_write_waits_its_turn_while_a_job_write_commits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    committing, release = asyncio.Event(), asyncio.Event()

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        if committing.is_set():
            # The chat's write was let through to its card, not refused.
            release.set()
        return ApprovalDecision.APPROVE

    commit = Connection.commit

    async def held_commit(connection: Connection) -> None:
        # Only the first write, the job's, is held.
        if not connection.readonly and not committing.is_set():
            committing.set()
            await release.wait()
        await commit(connection)

    monkeypatch.setattr(Connection, "commit", held_commit)

    def report(request: ModelRequest) -> ModelResponse:
        write = tool_result(request, "write")
        assert not write.is_error, write.output
        return reply(text="Recorded.")

    model = JobModel()
    agent, _db, batch = await _open(tmp_path, monkeypatch, model, approve)
    second = {
        **batch,
        "parameters": ("second.test", "Second Co", "https://source.test/2"),
    }
    model.script(
        main=[*write_steps(batch), report], user=[*write_steps(second), report]
    )
    try:
        job = await agent.start_job(OBJECTIVE)
        await asyncio.wait_for(committing.wait(), timeout=30)
        chat = await agent.run("Record Second Co in the companies table.")
        assert chat.final_text == "Recorded.", model.errors

        await wait_for_job(agent, job.job_id, in_state(JobState.DONE), model=model)
        receipts = await agent.list_effects()
        assert [item.outcome for item in receipts] == [EffectOutcome.SUCCEEDED] * 2
    finally:
        release.set()
        await agent.close()


async def test_an_unanswered_job_approval_holds_the_job_as_needs_you(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = MODE_POLICIES[RunMode.JOB]
    monkeypatch.setitem(
        MODE_POLICIES,
        RunMode.JOB,
        replace(policy, approval=replace(policy.approval, card_seconds=0.5)),
    )

    async def never_answered(request: ApprovalRequest) -> ApprovalDecision:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    model = JobModel()
    agent, db, batch = await _open(tmp_path, monkeypatch, model, never_answered)
    model.script(main=write_steps(batch))
    try:
        job = await agent.start_job(OBJECTIVE)
        waiting = await wait_for_job(
            agent, job.job_id, in_state(JobState.WAITING_FOR_YOU), model=model
        )
        assert waiting.question == UNANSWERED_APPROVAL_QUESTION
        assert db.inserts() == 0 and await agent.list_effects() == ()
    finally:
        await agent.close()


async def test_a_job_with_no_approval_handler_refuses_and_waits_for_you(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = JobModel()
    agent, db, batch = await _open(tmp_path, monkeypatch, model, None)
    model.script(main=[*write_steps(batch), reply(text="Finished without it.")])
    try:
        job = await agent.start_job(OBJECTIVE)
        waiting = await wait_for_job(
            agent, job.job_id, in_state(JobState.WAITING_FOR_YOU), model=model
        )
        assert waiting.question == APPROVAL_REFUSED_QUESTION
        assert db.inserts() == 0 and await agent.list_effects() == ()

        await agent.answer_job(job.job_id, "Skip it.")
        await wait_for_job(agent, job.job_id, in_state(JobState.DONE), model=model)
        assert db.inserts() == 0
    finally:
        await agent.close()


async def test_resolving_an_uncertain_job_write_relaunches_the_job_promptly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        return ApprovalDecision.APPROVE

    model = JobModel()
    agent, db, batch = await _open(tmp_path, monkeypatch, model, approve)
    model.script(
        main=[
            *write_steps(batch),
            reply(text="The write may not have committed."),
            reply(text="Checked by hand."),
        ]
    )
    db.commit_error = ConnectionError("lost")
    try:
        job = await agent.start_job(OBJECTIVE)
        await wait_for_job(
            agent, job.job_id, in_state(JobState.WAITING_FOR_YOU), model=model
        )
        (uncertain,) = await agent.list_effects(unresolved_only=True)
        await agent.resolve_effect(
            uncertain.receipt_id,
            expected_digest=uncertain.receipt_digest,
            decision=EffectResolutionDecision.CLOSE_WITHOUT_RETRY,
            note="Checked the table by hand.",
        )
        # An idle supervisor waits minutes; only the resolution's wake gets here.
        await wait_for_job(
            agent, job.job_id, in_state(JobState.DONE), model=model, timeout=0.5
        )
    finally:
        await agent.close()


async def test_a_subrun_write_is_refused_and_the_subrun_reports_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        return ApprovalDecision.APPROVE

    model = JobModel()
    agent, db, batch = await _open(tmp_path, monkeypatch, model, approve)
    subrun_steps = [*write_steps(batch), reply(text="The write was refused.")]
    model.script(
        main=[
            reply(ToolCall("d", "delegate", {"goal": "Write", "context": ""})),
            reply(text="The write needs the main run."),
        ],
        subruns={"Write": lambda request: _next(subrun_steps, request)},
    )
    try:
        job = await agent.start_job(OBJECTIVE)
        done = await wait_for_job(
            agent, job.job_id, in_state(JobState.DONE), model=model
        )
        assert [item.state for item in done.delegations] == [DelegationState.DONE]
        # Code names the refused tool in the summary, whatever the child wrote.
        assert "data_write" in (done.delegations[0].summary or "")
        assert asked == [] and db.inserts() == 0
        assert await agent.list_effects() == ()
    finally:
        await agent.close()


def _next(steps: list[Any], request: ModelRequest) -> ModelResponse:
    step = steps.pop(0)
    return cast(ModelResponse, step(request) if callable(step) else step)
