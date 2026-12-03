"""A job cannot ask while it runs, so its writes are refused at once (D6)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest

from daita import Agent
from daita.adapters.mcp import SDKMCPClientFactory
from daita.capabilities import ApprovalDecision, ApprovalRequest
from daita.jobs import DelegationState, JobState
from daita.jobs.models import APPROVAL_REFUSED_QUESTION
from daita.llm.models import ModelRequest, ModelResponse, ToolCall
from tests.support.jobs import (
    JobModel,
    in_state,
    job_payload,
    reply,
    wait_for_job,
)
from tests.support.mcp import mock_transport
from tests.support.native_writes import create_fixture
from tests.support.workspace import workspace_for

pytestmark = pytest.mark.integration

OBJECTIVE = "Record New Co in the companies table."


def write_steps(batch: Mapping[str, object]) -> list[Any]:
    """Load the write tool and write the fixture's one row in one call."""

    return [
        reply(ToolCall("load", "toolbox_load", {"tool_names": ["data_write"]})),
        reply(ToolCall("write", "data_write", dict(batch))),
    ]


async def _open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: JobModel
) -> tuple[Agent, Any, Mapping[str, object], list[ApprovalRequest]]:
    agent, _provider, db, alpha, *_rest, batch, clock, _approvals = (
        await create_fixture(tmp_path, monkeypatch)
    )
    await agent.close()
    asked: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        # A person is available, but a job run never asks them.
        asked.append(request)
        return ApprovalDecision.APPROVE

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
    return reopened, db, batch, asked


async def test_a_job_write_is_refused_at_once_and_the_job_waits_for_you(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = JobModel()
    seen: dict[str, object] = {}

    def resumed(request: ModelRequest) -> ModelResponse:
        seen["payload"] = job_payload(request)
        return reply(text="Finished without the write.")

    agent, db, batch, asked = await _open(tmp_path, monkeypatch, model)
    model.script(main=[*write_steps(batch), resumed])
    try:
        job = await agent.start_job(OBJECTIVE)
        waiting = await wait_for_job(
            agent, job.job_id, in_state(JobState.WAITING_FOR_YOU), model=model
        )
        assert waiting.question == APPROVAL_REFUSED_QUESTION
        assert asked == [] and db.inserts() == 0
        assert await agent.list_effects() == ()

        await agent.answer_job(job.job_id, "Skip it.")
        await wait_for_job(agent, job.job_id, in_state(JobState.DONE), model=model)
        payload = seen["payload"]
        assert isinstance(payload, Mapping)
        assert payload["committed_writes"] == []
        assert asked == [] and db.inserts() == 0
    finally:
        await agent.close()


async def test_a_subrun_write_is_refused_and_the_subrun_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = JobModel()
    agent, db, batch, asked = await _open(tmp_path, monkeypatch, model)
    subrun_steps = write_steps(batch)
    model.script(
        main=[
            reply(ToolCall("d", "delegate", {"goal": "Write", "context": ""})),
            reply(text="The write needs a chat."),
        ],
        subruns={"Write": lambda request: _next(subrun_steps, request)},
    )
    try:
        job = await agent.start_job(OBJECTIVE)
        done = await wait_for_job(
            agent, job.job_id, in_state(JobState.DONE), model=model
        )
        assert [item.state for item in done.delegations] == [DelegationState.FAILED]
        assert asked == [] and db.inserts() == 0
        assert await agent.list_effects() == ()
    finally:
        await agent.close()


def _next(steps: list[Any], request: ModelRequest) -> ModelResponse:
    step = steps.pop(0)
    return cast(ModelResponse, step(request) if callable(step) else step)
