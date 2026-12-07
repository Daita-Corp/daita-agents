"""Background sub-runs work inside the main run that started them.

``delegate`` with ``background`` returns at once; the child's result comes
back into the same run, and a run that would finish waits for its children.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from daita.jobs import DelegationState, JobState
from daita.llm.models import ModelRequest, ModelResponse, ToolCall
from tests.support.jobs import (
    JobModel,
    in_state,
    open_job_agent,
    reply,
    tool_result,
    wait_for_job,
)

pytestmark = pytest.mark.integration

CHILD_ANSWER = "Region north grew 12 percent."


def _notes(request: ModelRequest) -> str:
    return "\n".join(message.run_note or "" for message in request.messages)


async def test_a_background_child_returns_into_the_run_that_waits_for_it(
    tmp_path: Path,
) -> None:
    model = JobModel()
    main_kept_working = asyncio.Event()

    async def child(request: ModelRequest) -> ModelResponse:
        # Finishes only after the main run has moved on, so delegate returned
        # before the child was done.
        await main_kept_working.wait()
        return reply(text=CHILD_ANSWER)

    def keep_working(request: ModelRequest) -> ModelResponse:
        started = tool_result(request, "d")
        assert not started.is_error
        main_kept_working.set()
        # Replying while the child still works: the run waits for it.
        return reply(text="Waiting on the north figures.")

    def answer(request: ModelRequest) -> ModelResponse:
        assert CHILD_ANSWER in _notes(request)
        return reply(text="North grew 12 percent.")

    model.script(
        main=[
            reply(
                ToolCall(
                    "d",
                    "delegate",
                    {"goal": "North", "context": "", "background": True},
                )
            ),
            keep_working,
            answer,
        ],
        subruns={"North": child},
    )
    agent = await open_job_agent(tmp_path, model)
    try:
        job = await agent.start_job("Report regional growth.")
        done = await wait_for_job(
            agent, job.job_id, in_state(JobState.DONE), model=model
        )
        assert done.run_count == 1
        assert [item.state for item in done.delegations] == [DelegationState.DONE]
        assert done.final_summary == "North grew 12 percent."
    finally:
        await agent.close()
