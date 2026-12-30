"""A job's writes ask a person, commit once and are never replayed.

With nobody to ask, the write is refused and the job waits as Needs you. Cards
that sub-runs open, and cards that expire, are in ``test_subrun_writes.py``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from daita.capabilities import (
    ApprovalDecision,
    ApprovalRequest,
    EffectOutcome,
)
from daita.jobs import DelegationState, JobState
from daita.jobs.models import APPROVAL_REFUSED_QUESTION, UNCERTAIN_WRITE_QUESTION
from daita.llm.models import ModelRequest, ModelResponse, ToolCall
from daita.storage.sqlite_records import EffectResolutionDecision
from tests.support.job_writes import open_write_agent, write_steps
from tests.support.jobs import (
    JobModel,
    in_state,
    job_payload,
    open_job_agent,
    reply,
    tool_result,
    wait_for_job,
)
from tests.support.write_database import Connection

pytestmark = pytest.mark.integration

OBJECTIVE = "Record New Co in the companies table."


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

    agent, db, batch = await open_write_agent(tmp_path, monkeypatch, model, approve)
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


async def test_a_job_goes_on_after_a_close_cut_off_its_write(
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
    agent, db, batch = await open_write_agent(tmp_path, monkeypatch, model, approve)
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
    model.script(main=[reply(text="The write may not have committed.")])

    agent = await open_job_agent(
        tmp_path, model, name="native-acceptance", reopen=True, approval_handler=approve
    )
    try:
        await wait_for_job(agent, job.job_id, in_state(JobState.DONE), model=model)
        assert len(job_payload(model.requests[-1][1])["uncertain_writes"]) == 1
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
    agent, _db, batch = await open_write_agent(tmp_path, monkeypatch, model, approve)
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


async def test_a_job_with_no_approval_handler_refuses_and_waits_for_you(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = JobModel()
    agent, db, batch = await open_write_agent(tmp_path, monkeypatch, model, None)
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


async def test_a_job_makes_a_lost_write_again_once_the_person_agrees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        return ApprovalDecision.ALWAYS_ALLOW

    async def approve_once(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        # What was allowed for good does not cover a write that may repeat one.
        return ApprovalDecision.APPROVE

    model = JobModel()
    agent, db, batch = await open_write_agent(
        tmp_path,
        monkeypatch,
        model,
        lambda request: (approve_once if asked else approve)(request),
    )

    other = {
        **batch,
        "parameters": ("other.test", "Other Co", "https://source.test/other"),
    }

    def server_is_back(request: ModelRequest) -> ModelResponse:
        assert tool_result(request, "write").is_error
        db.commit_error = None
        return reply(ToolCall("again", "data_write", dict(batch)))

    model.script(
        main=[
            *write_steps(batch),
            server_is_back,
            reply(ToolCall("next", "data_write", other)),
            reply(text="Both companies are recorded."),
        ]
    )
    db.commit_error = ConnectionError("lost")
    try:
        job = await agent.start_job(OBJECTIVE)
        await wait_for_job(agent, job.job_id, in_state(JobState.DONE), model=model)
        # The first write, then the repeat; the third is covered as before.
        assert ["already have gone through" in item.reason for item in asked] == [
            False,
            True,
        ]
        assert db.inserts() == 3
        assert await agent.list_effects(unresolved_only=True) == ()
    finally:
        await agent.close()


async def test_resolving_the_write_releases_a_job_an_earlier_version_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        return ApprovalDecision.APPROVE

    model = JobModel()
    agent, db, batch = await open_write_agent(tmp_path, monkeypatch, model, approve)
    model.script(
        main=[
            *write_steps(batch),
            reply(ToolCall("q", "ask_user", {"question": "Go on?"})),
            reply(text="Checked by hand."),
        ]
    )
    db.commit_error = ConnectionError("lost")
    try:
        job = await agent.start_job(OBJECTIVE)
        waiting = await wait_for_job(
            agent, job.job_id, in_state(JobState.WAITING_FOR_YOU), model=model
        )
        store = agent._embedded._store
        await store.replace_job(
            replace(
                waiting,
                question=UNCERTAIN_WRITE_QUESTION,
                revision=waiting.revision + 1,
            )
        )
        (uncertain,) = await agent.list_effects(unresolved_only=True)
        await agent.resolve_effect(
            uncertain.receipt_id,
            expected_digest=uncertain.receipt_digest,
            decision=EffectResolutionDecision.CLOSE_WITHOUT_RETRY,
            note="Checked the table by hand.",
        )
        await wait_for_job(agent, job.job_id, in_state(JobState.DONE), model=model)
    finally:
        await agent.close()


async def test_with_nobody_to_ask_a_subrun_reports_what_was_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = JobModel()
    agent, db, batch = await open_write_agent(tmp_path, monkeypatch, model, None)
    subrun_steps = [*write_steps(batch), reply(text="The write was refused.")]
    model.script(
        main=[
            reply(ToolCall("d", "delegate", {"goal": "Write", "context": ""})),
            reply(text="The write was not made."),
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
        assert db.inserts() == 0 and await agent.list_effects() == ()
    finally:
        await agent.close()


def _next(steps: list[Any], request: ModelRequest) -> ModelResponse:
    step = steps.pop(0)
    return cast(ModelResponse, step(request) if callable(step) else step)
