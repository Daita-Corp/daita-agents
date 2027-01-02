"""A job continues in new runs: answers, a full context, raised limits, restarts."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from daita import AgentConfig, LoopLimits, WorkColumn
from daita.config import HostCapacityLimits
from daita.hosting.execution_governor import AdmissionLeaseState, WorkloadClass
from daita.jobs import ChecklistStatus, DelegationState, Job, JobState
from daita.jobs.models import (
    INTERRUPTED_BY_RESTART,
    JOB_RUN_LIMIT,
    JOB_TOKEN_LIMIT_RUNS,
)
from daita.llm.errors import ModelProviderError, ProviderErrorCode
from daita.llm.models import (
    FinishReason,
    MessageRole,
    ModelRequest,
    ModelResponse,
    ModelUsage,
    ToolCall,
)
from daita.llm.pricing import CostEstimate
from daita.run_modes import JOB_RUN_TOKEN_LIMIT
from tests.support.jobs import (
    REQUEST_USAGE,
    JobModel,
    in_state,
    job_payload,
    open_job_agent,
    reply,
    tool_result,
    wait_for_job,
)

pytestmark = pytest.mark.integration

OBJECTIVE = "Check the two parts and report."
PLAN = {
    "items": [
        {"id": "a", "title": "Part A"},
        {"id": "c", "title": "Combine", "after": ["a"]},
    ]
}


# A reply ends the job only once no checklist item is open.
def _mark_all(call_id: str, status: str) -> ModelResponse:
    items = [{"id": "a", "status": status}, {"id": "c", "status": status}]
    return reply(ToolCall(call_id, "checklist_write", {"items": items, "merge": True}))


FINISH = _mark_all("finish", "done")
GIVE_UP = _mark_all("give-up", "cancelled")


def error_code(request: ModelRequest, call_id: str) -> str:
    result = tool_result(request, call_id)
    assert result.is_error, result.output
    error = result.output["error"]
    assert isinstance(error, Mapping)
    return str(error["code"])


async def test_delegating_an_item_waits_for_its_after_items_and_a_failure_reopens_it(
    tmp_path: Path,
) -> None:
    model = JobModel()
    seen: dict[str, object] = {}

    def after_refusal(request: ModelRequest) -> ModelResponse:
        seen["refusal"] = error_code(request, "early")
        seen["message"] = tool_result(request, "early").output["error"]["message"]  # type: ignore[index]
        return reply(
            ToolCall("try-a", "delegate", {"goal": "A", "context": "", "item": "a"})
        )

    def after_failure(request: ModelRequest) -> ModelResponse:
        seen["failed"] = tool_result(request, "try-a").output["data"]
        return reply(text="Part A failed; trying again next run.")

    def next_run(request: ModelRequest) -> ModelResponse:
        # That reply left items open, so it ended only the run.
        seen["reopened"] = [
            item["status"] for item in job_payload(request)["checklist"]
        ]
        return GIVE_UP

    model.script(
        main=[
            reply(ToolCall("plan", "checklist_write", PLAN)),
            reply(
                ToolCall("early", "delegate", {"goal": "C", "context": "", "item": "c"})
            ),
            after_refusal,
            after_failure,
            next_run,
            reply(text="Part A could not be read."),
        ],
        subruns={
            "A": lambda request: ModelResponse(
                finish_reason=FinishReason.LENGTH, text="cut off"
            )
        },
    )
    agent = await open_job_agent(tmp_path, model)
    try:
        job = await agent.start_job(OBJECTIVE)
        done = await wait_for_job(
            agent, job.job_id, in_state(JobState.DONE), model=model
        )
        assert seen["refusal"] == "checklist_item_blocked"
        assert "a" in str(seen["message"])
        failed = seen["failed"]
        assert isinstance(failed, Mapping) and failed["state"] == "failed"
        # The refused delegation never started; the failed one reopened its item.
        (delegation,) = done.delegations
        assert delegation.item == "a" and delegation.state is DelegationState.FAILED
        assert seen["reopened"] == ["pending", "pending"]
        assert done.run_count == 2
        assert done.final_summary == "Part A could not be read."
    finally:
        await agent.close()


async def test_ask_user_waits_for_the_answer_and_a_new_run_sees_it(
    tmp_path: Path,
) -> None:
    model = JobModel()
    model.script(
        main=[
            reply(ToolCall("q", "ask_user", {"question": "Which month?"})),
            lambda request: reply(
                text="Using " + str(job_payload(request)["answers"][0]["answer"])
            ),
        ]
    )
    agent = await open_job_agent(tmp_path, model)
    try:
        job = await agent.start_job(OBJECTIVE)
        waiting = await wait_for_job(
            agent, job.job_id, in_state(JobState.WAITING_FOR_YOU), model=model
        )
        assert waiting.question == "Which month?"
        assert waiting.run_count == 1
        board = await agent.work_board()
        (card,) = board.columns[WorkColumn.NEEDS_YOU]
        assert card.id == job.job_id and card.summary == "Which month?"
        # The question ended the run: nothing else was asked of the model.
        assert model.kinds() == ["job"]

        await agent.answer_job(job.job_id, "September")
        done = await wait_for_job(
            agent, job.job_id, in_state(JobState.DONE), model=model
        )
        assert done.final_summary == "Using September"
        assert done.run_count == 2
        assert [item.text for item in done.answers] == ["September"]
    finally:
        await agent.close()


async def test_a_full_context_continues_the_job_in_a_new_run_with_its_checklist(
    tmp_path: Path,
) -> None:
    model = JobModel()
    window = model.model_profile.maximum_input_tokens
    full = replace(
        reply(ToolCall("plan", "checklist_write", PLAN)),
        request_input_tokens=int(window * 0.61),
    )

    def resumed(request: ModelRequest) -> ModelResponse:
        payload = job_payload(request)
        assert payload["run"] == 2
        assert [item["id"] for item in payload["checklist"]] == ["a", "c"]
        return FINISH

    # A second step would be needed if the run had not ended on its context.
    model.script(main=[full, resumed, reply(text="Resumed from the checklist.")])
    agent = await open_job_agent(tmp_path, model)
    try:
        job = await agent.start_job(OBJECTIVE)
        done = await wait_for_job(
            agent, job.job_id, in_state(JobState.DONE), model=model
        )
        assert done.run_count == 2
        assert done.final_summary == "Resumed from the checklist."
        first, *_later = (request for kind, request in model.requests if kind == "job")
        assert job_payload(first)["run"] == 1
    finally:
        await agent.close()


async def test_the_run_limit_fails_the_job_and_raising_it_continues(
    tmp_path: Path,
) -> None:
    model = JobModel()
    window = model.model_profile.maximum_input_tokens
    keep_going = replace(
        reply(ToolCall("note", "checklist_write", PLAN)),
        request_input_tokens=int(window * 0.9),
    )
    model.script(main=[keep_going] * JOB_RUN_LIMIT + [FINISH, reply(text="Finished.")])
    agent = await open_job_agent(tmp_path, model)
    try:
        job = await agent.start_job(OBJECTIVE)
        failed = await wait_for_job(
            agent, job.job_id, in_state(JobState.FAILED), model=model
        )
        assert failed.failure_code == "job_run_limit_reached"
        assert failed.run_count == JOB_RUN_LIMIT
        board = await agent.work_board()
        assert [card.id for card in board.columns[WorkColumn.NEEDS_YOU]] == [job.job_id]

        await agent.answer_job(job.job_id, "Keep going.")
        done = await wait_for_job(
            agent, job.job_id, in_state(JobState.DONE), model=model
        )
        assert done.run_limit == 2 * JOB_RUN_LIMIT
        assert done.run_count == JOB_RUN_LIMIT + 1
    finally:
        await agent.close()


async def test_a_rate_limited_run_holds_the_job_without_using_a_run_or_tokens(
    tmp_path: Path,
) -> None:
    def refuse(_request: ModelRequest) -> ModelResponse:
        raise ModelProviderError(ProviderErrorCode.RATE_LIMIT_ERROR)

    clock = [datetime.now(UTC)]
    model = JobModel()
    model.script(main=[refuse, reply(text="Finished.")])
    agent = await open_job_agent(tmp_path, model, clock=lambda: clock[0])
    try:
        job = await agent.start_job(OBJECTIVE)

        def after_the_hold(job: Job) -> bool:
            # The refusal holds the job for minutes; move the clock past each poll.
            clock[0] += timedelta(minutes=10)
            return job.state is JobState.DONE

        # Not passing the model: its refusal is the point, not a script error.
        done = await wait_for_job(agent, job.job_id, after_the_hold)
        assert done.failure_code is None
        assert (done.run_count, done.tokens_used) == (1, REQUEST_USAGE.total_tokens)
    finally:
        await agent.close()


@pytest.mark.parametrize(
    "code",
    [
        # Waiting cannot restore credits, so the first refusal fails the job.
        ProviderErrorCode.BILLING_ERROR,
        # A rate limit holds the job, but not forever.
        ProviderErrorCode.RATE_LIMIT_ERROR,
    ],
)
async def test_a_refusal_waiting_cannot_fix_fails_the_job(
    tmp_path: Path, code: ProviderErrorCode
) -> None:
    model = JobModel()

    def refuse(_request: ModelRequest) -> ModelResponse:
        model.main.append(refuse)  # The provider keeps refusing.
        raise ModelProviderError(code)

    clock = [datetime.now(UTC)]
    model.script(main=[refuse])
    agent = await open_job_agent(tmp_path, model, clock=lambda: clock[0])
    try:
        job = await agent.start_job(OBJECTIVE)

        def after_the_holds(job: Job) -> bool:
            clock[0] += timedelta(minutes=10)
            return job.state is JobState.FAILED

        done = await wait_for_job(agent, job.job_id, after_the_holds)
        assert done.failure_code == f"job_run_{code.value}"
    finally:
        await agent.close()


@pytest.mark.parametrize(
    "code",
    [
        ProviderErrorCode.TOKEN_BUDGET_INSUFFICIENT,
        ProviderErrorCode.TIMEOUT,
        ProviderErrorCode.OUTPUT_LIMIT,
    ],
)
async def test_a_run_out_of_budget_stalled_or_cut_off_continues_in_a_new_run(
    tmp_path: Path, code: ProviderErrorCode
) -> None:
    def interrupted(_request: ModelRequest) -> ModelResponse:
        raise ModelProviderError(code)

    model = JobModel()
    model.script(main=[interrupted, reply(text="Finished.")])
    agent = await open_job_agent(tmp_path, model)
    try:
        job = await agent.start_job(OBJECTIVE)
        done = await wait_for_job(agent, job.job_id, in_state(JobState.DONE))
        assert done.run_count == 2
    finally:
        await agent.close()


async def test_the_token_limit_fails_the_job_and_raising_it_continues(
    tmp_path: Path,
) -> None:
    model = JobModel()
    per_run = 2_000
    heavy = ModelUsage(
        input_tokens=per_run * JOB_TOKEN_LIMIT_RUNS // 2,
        output_tokens=0,
        cost_estimate=CostEstimate.complete(Decimal("0")),
    )
    free = ModelUsage(cost_estimate=CostEstimate.complete(Decimal("0")))
    # Each run spends half the job's allowance, stops at its own limit and
    # gives one reply without tools.
    model.script(
        main=[
            replace(reply(ToolCall("n1", "checklist_write", PLAN)), usage=heavy),
            replace(reply(text="Stopped at the limit."), usage=free),
            replace(reply(ToolCall("n2", "checklist_write", PLAN)), usage=heavy),
            replace(reply(text="Stopped at the limit."), usage=free),
            reply(text="Finished."),
        ]
    )
    agent = await open_job_agent(
        tmp_path, model, limits=LoopLimits(max_total_tokens=per_run)
    )
    try:
        job = await agent.start_job(OBJECTIVE)
        failed = await wait_for_job(
            agent, job.job_id, in_state(JobState.FAILED), model=model
        )
        assert failed.failure_code == "job_token_limit_reached"
        assert failed.tokens_used == per_run * JOB_TOKEN_LIMIT_RUNS
        assert failed.run_count == 2

        await agent.answer_job(job.job_id, "Spend more.")
        done = await wait_for_job(
            agent, job.job_id, in_state(JobState.DONE), model=model
        )
        assert done.token_limit == 2 * per_run * JOB_TOKEN_LIMIT_RUNS
    finally:
        await agent.close()


async def test_a_higher_agent_limit_does_not_raise_what_a_job_may_spend(
    tmp_path: Path,
) -> None:
    model = JobModel()
    allowances: list[int | None] = []

    def finish(request: ModelRequest) -> ModelResponse:
        allowances.append(request.max_total_tokens)
        return reply(text="Finished.")

    model.script(main=[finish])
    agent = await open_job_agent(
        tmp_path, model, limits=LoopLimits(max_total_tokens=5 * JOB_RUN_TOKEN_LIMIT)
    )
    try:
        job = await agent.start_job(OBJECTIVE)
        done = await wait_for_job(agent, job.job_id, in_state(JobState.DONE))
        assert done.token_limit == JOB_TOKEN_LIMIT_RUNS * JOB_RUN_TOKEN_LIMIT
        assert allowances == [JOB_RUN_TOKEN_LIMIT]
    finally:
        await agent.close()


async def test_cancel_stops_the_main_run_and_its_subruns(tmp_path: Path) -> None:
    model = JobModel()
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def hang(request: ModelRequest) -> ModelResponse:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        raise AssertionError("unreachable")

    model.script(
        main=[reply(ToolCall("d", "delegate", {"goal": "Slow", "context": ""}))],
        subruns={"Slow": hang},
    )
    agent = await open_job_agent(tmp_path, model)
    try:
        job = await agent.start_job(OBJECTIVE)
        await asyncio.wait_for(started.wait(), timeout=10)
        stopped = await agent.cancel_job(job.job_id)
        assert stopped is not None and stopped.state is JobState.CANCELLED
        await asyncio.wait_for(cancelled.wait(), timeout=10)
        final = await wait_for_job(
            agent,
            job.job_id,
            lambda current: all(
                item.state is DelegationState.CANCELLED for item in current.delegations
            ),
        )
        assert final.state is JobState.CANCELLED
        assert len(final.delegations) == 1
        # Nothing restarts a cancelled job.
        await asyncio.sleep(0.2)
        assert model.kinds() == ["job", "subrun"]
    finally:
        await agent.close()


async def test_a_restart_resumes_from_the_checklist_and_reports_interrupted_subruns(
    tmp_path: Path,
) -> None:
    model = JobModel()
    started = asyncio.Event()

    async def hang(request: ModelRequest) -> ModelResponse:
        if run_kind_steps(request) == 0:
            # One measured request first, so the cut-off sub-run spent tokens.
            return reply(ToolCall("look", "no_such_tool", {}))
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    model.script(
        main=[
            reply(ToolCall("plan", "checklist_write", PLAN)),
            reply(
                ToolCall("d", "delegate", {"goal": "Slow", "context": "", "item": "a"})
            ),
        ],
        subruns={"Slow": hang},
    )
    agent = await open_job_agent(tmp_path, model)
    job = await agent.start_job(OBJECTIVE)
    await asyncio.wait_for(started.wait(), timeout=10)
    await agent.close()

    resumed_model = JobModel()

    def resumed(request: ModelRequest) -> ModelResponse:
        payload = job_payload(request)
        (delegation,) = payload["delegations"]
        assert delegation["state"] == "failed"
        assert delegation["summary"] == INTERRUPTED_BY_RESTART
        assert [item["status"] for item in payload["checklist"]] == [
            "pending",
            "pending",
        ]
        return reply(
            ToolCall("again", "delegate", {"goal": "Fast", "context": "", "item": "a"})
        )

    resumed_model.script(
        main=[resumed, FINISH, reply(text="Done after the restart.")],
        subruns={"Fast": lambda request: reply(text="A is fine.")},
    )
    agent = await open_job_agent(tmp_path, resumed_model, reopen=True)
    try:
        done = await wait_for_job(
            agent, job.job_id, in_state(JobState.DONE), model=resumed_model
        )
        assert done.run_count == 2
        assert done.final_summary == "Done after the restart."
        assert [item.state for item in done.delegations] == [
            DelegationState.FAILED,
            DelegationState.DONE,
        ]
        assert done.checklist[0].status is ChecklistStatus.DONE
        # The cut-off sub-run's spend is charged with the restarted job's runs.
        resumed_tokens = len(resumed_model.requests) * REQUEST_USAGE.total_tokens
        assert done.tokens_used > resumed_tokens
    finally:
        await agent.close()


def run_kind_steps(request: ModelRequest) -> int:
    """How many assistant replies this run has had so far."""

    return sum(message.role is MessageRole.ASSISTANT for message in request.messages)


async def test_the_done_card_carries_the_outputs_of_every_run_after_a_restart(
    tmp_path: Path,
) -> None:
    model = JobModel()
    started = asyncio.Event()

    async def hang(request: ModelRequest) -> ModelResponse:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    write = {"name": "report.md", "content": "# Report\n"}
    model.script(main=[reply(ToolCall("write", "file_write", write)), hang])
    agent = await open_job_agent(tmp_path, model)
    job = await agent.start_job(OBJECTIVE)
    await asyncio.wait_for(started.wait(), timeout=10)
    await agent.close()

    resumed_model = JobModel()
    resumed_model.script(main=[reply(text="The report is written.")])
    agent = await open_job_agent(tmp_path, resumed_model, reopen=True)
    try:
        done = await wait_for_job(
            agent, job.job_id, in_state(JobState.DONE), model=resumed_model
        )
        assert done.run_count == 2
        (delivery,) = await agent.list_deliveries(conversation_id=job.conversation_id)
        (output,) = delivery.artifact_references
        payload = await agent.read_artifact(output.artifact_id)
        assert payload.ref.filename == "report.md"
        assert output.producing_run_id != delivery.resulting_run_id
    finally:
        await agent.close()


async def test_the_done_card_carries_a_file_a_subrun_saved(tmp_path: Path) -> None:
    model = JobModel()

    def write_then_report(request: ModelRequest) -> ModelResponse:
        if run_kind_steps(request) == 0:
            write = {"name": "part-a.md", "content": "# Part A\n"}
            return reply(ToolCall("write", "file_write", write))
        return reply(text="Saved part-a.md.")

    model.script(
        main=[
            reply(ToolCall("d", "delegate", {"goal": "Write A", "context": ""})),
            reply(text="Part A is written up."),
        ],
        subruns={"Write A": write_then_report},
    )
    agent = await open_job_agent(tmp_path, model)
    try:
        job = await agent.start_job(OBJECTIVE)
        await wait_for_job(agent, job.job_id, in_state(JobState.DONE), model=model)
        (delivery,) = await agent.list_deliveries(conversation_id=job.conversation_id)
        (output,) = delivery.artifact_references
        payload = await agent.read_artifact(output.artifact_id)
        assert payload.ref.filename == "part-a.md"
    finally:
        await agent.close()


async def test_a_job_waiting_for_a_slot_keeps_waiting_and_runs_with_its_full_time(
    tmp_path: Path,
) -> None:
    model = JobModel()
    model.script(main=[reply(text="Finished after the wait.")])
    # One background slot, held below, and a run time shorter than the wait.
    agent = await open_job_agent(
        tmp_path,
        model,
        config=AgentConfig(
            host_capacity=HostCapacityLimits(
                execution_capacity=2, foreground_execution_reserve=1
            )
        ),
        limits=LoopLimits(max_wall_time_seconds=0.5),
    )
    coordinator = agent._embedded._admission_coordinator
    holder = await coordinator.admit_execution(WorkloadClass.JOB, "holder")
    try:
        job = await agent.start_job("Wait for a slot.")
        # Several waits time out; none counts a run or fails the job.
        await asyncio.sleep(1.6)
        waiting = await agent.inspect_job(job.job_id)
        assert waiting is not None
        assert (waiting.state, waiting.run_count) == (JobState.RUNNING, 0)
        assert model.requests == []
        await holder.release()
        done = await wait_for_job(
            agent, job.job_id, in_state(JobState.DONE), model=model
        )
        assert done.run_count == 1
        assert done.final_summary == "Finished after the wait."
    finally:
        if holder.state is AdmissionLeaseState.ACTIVE:
            await holder.release()
        await agent.close()
