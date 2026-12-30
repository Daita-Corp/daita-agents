"""A job learns from receipts, not from its model, what its runs already wrote.

A run that is told less than was committed writes the same rows again.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from daita import Agent
from daita._json import FrozenJsonObject
from daita.capabilities import (
    EffectEvidenceBasis,
    EffectObservation,
    EffectOutcome,
)
from daita.jobs import DelegationState, JobState
from daita.jobs.models import MAX_SUMMARY_CHARACTERS
from daita.llm.models import ModelRequest, ModelResponse, ModelSensitivity, ToolCall
from daita.storage.sqlite_records import EffectReceipt, effect_receipt_id
from tests.support.jobs import (
    JobModel,
    in_state,
    job_payload,
    open_job_agent,
    reply,
    wait_for_job,
)

pytestmark = pytest.mark.integration

OBJECTIVE = "Load the regional files."
WAREHOUSE = "source:sha256:" + "a" * 64


async def record_write(
    agent: Agent,
    run_id: str,
    call: str,
    *,
    rows: int = 1,
    table: str = "public.daily",
    tool: str | None = None,
    outcome: EffectOutcome | None = EffectOutcome.SUCCEEDED,
) -> None:
    """Reserve and finish one receipt of ``run_id``; None leaves it started."""

    digest = "sha256:" + sha256(f"{run_id}:{call}".encode()).hexdigest()
    started = datetime.now(UTC)
    name = "data.write" if tool is None else f"mcp.{tool}"
    receipt = EffectReceipt(
        receipt_id=effect_receipt_id(
            agent_id=agent.id, run_id=run_id, call_id=call, operation_key=digest
        ),
        receipt_kind="data.write" if tool is None else "mcp.tool_call",
        agent_id=agent.id,
        run_id=run_id,
        call_id=call,
        capability_id=name,
        domain_owner_id="data" if tool is None else "mcp",
        capability_contract_digest=digest,
        operation_key=digest,
        argument_fingerprint=digest,
        sensitivity=ModelSensitivity.INTERNAL,
        started_at=started,
    )
    store = agent._embedded._store
    await store.start_effect_receipt(receipt, max_receipts_per_run=256)
    if outcome is None:
        return
    payload: dict[str, object] = (
        {"remote_tool_name": tool}
        if tool is not None
        else {
            "source_id": WAREHOUSE,
            "table": table,
            "operation": "insert",
            "expected_affected_rows": rows,
            "affected_rows": rows if outcome is EffectOutcome.SUCCEEDED else None,
        }
    )
    await store.finish_effect_receipt(
        receipt.finish(
            EffectObservation(
                outcome,
                EffectEvidenceBasis.ADAPTER_VERIFIED,
                FrozenJsonObject.from_mapping(payload),
            ),
            finished_at=started,
        )
    )


async def current_run(agent: Agent) -> str:
    (job,) = await agent.list_jobs()
    assert job.current_run_id is not None
    return job.current_run_id


@pytest.mark.parametrize("ending", ["done", "failed", "stopped", "interrupted"])
async def test_a_helper_reports_what_it_wrote_however_it_ends(
    tmp_path: Path, ending: str
) -> None:
    model = JobModel()
    opened: list[Agent] = []
    wrote = asyncio.Event()

    async def helper(request: ModelRequest) -> ModelResponse:
        (job,) = await opened[0].list_jobs()
        run_id = job.delegations[0].run_id
        for index in range(4):
            await record_write(opened[0], run_id, f"insert-{index}", rows=500)
        await record_write(opened[0], run_id, "post", tool="post_message")
        wrote.set()
        if ending == "done":
            # Longer than a summary may be, so only its start is kept.
            return reply(text="All loaded. " * MAX_SUMMARY_CHARACTERS)
        if ending == "failed":
            return reply()  # an empty reply does not finish a sub-run
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    async def main_ends(request: ModelRequest) -> ModelResponse:
        await wrote.wait()
        return reply(ToolCall("q", "ask_user", {"question": "Go on?"}))

    call: dict[str, Any] = {"goal": "North", "context": ""}
    if ending == "stopped":
        call["background"] = True
    model.script(
        main=[reply(ToolCall("d", "delegate", call)), main_ends],
        subruns={"North": helper},
    )
    agent = await open_job_agent(tmp_path, model)
    opened.append(agent)
    try:
        job = await agent.start_job(OBJECTIVE)
        await asyncio.wait_for(wrote.wait(), timeout=20)
        if ending == "interrupted":
            await agent.close()
            model.main.clear()
            model.script(main=[main_ends])
            agent = await open_job_agent(tmp_path, model, reopen=True)
        # The job waits as soon as it asks; its run then ends and stops the helper.
        waiting = await wait_for_job(
            agent,
            job.job_id,
            lambda item: item.state is JobState.WAITING_FOR_YOU
            and not item.running_delegations,
        )
        (delegation,) = waiting.delegations
        assert delegation.state is (
            DelegationState.DONE if ending == "done" else DelegationState.FAILED
        )
        summary = delegation.summary or ""
        for fact in ("insert", "public.daily", "2,000 rows", "4 writes"):
            assert fact in summary
        assert "post_message" in summary
    finally:
        await agent.close()


async def test_a_job_with_more_than_256_writes_continues_with_all_of_them_counted(
    tmp_path: Path,
) -> None:
    model = JobModel()
    opened: list[Agent] = []
    seen: list[Mapping[str, Any]] = []
    ask = reply(ToolCall("q", "ask_user", {"question": "Go on?"}))

    async def write_many(request: ModelRequest) -> ModelResponse:
        seen.append(job_payload(request))
        run_id = await current_run(opened[0])
        for index in range(200):
            await record_write(opened[0], run_id, f"insert-{index}", rows=2)
        return ask

    async def write_one_left_open(request: ModelRequest) -> ModelResponse:
        seen.append(job_payload(request))
        run_id = await current_run(opened[0])
        await record_write(opened[0], run_id, "other", table="public.other")
        await record_write(opened[0], run_id, "lost", outcome=None)
        return ask

    async def finish(request: ModelRequest) -> ModelResponse:
        seen.append(job_payload(request))
        return reply(text="One write may not have happened.")

    model.script(main=[write_many, write_many, write_one_left_open, finish])
    agent = await open_job_agent(tmp_path, model)
    opened.append(agent)
    try:
        job = await agent.start_job(OBJECTIVE)
        for _ in range(3):
            waiting = await wait_for_job(
                agent,
                job.job_id,
                in_state(JobState.WAITING_FOR_YOU),
                model=model,
                timeout=60,
            )
            assert waiting.question == "Go on?"
            await agent.answer_job(job.job_id, "Yes.")

        assert [item["committed_writes"] for item in seen[:1]] == [[]]
        (total,) = seen[2]["committed_writes"]
        assert (total["table"], total["operation"]) == ("public.daily", "insert")
        assert (total["rows"], total["writes"]) == (800, 400)

        # The next run is told of the one unresolved write, past the first 256.
        await wait_for_job(agent, job.job_id, in_state(JobState.DONE), model=model)
        (uncertain,) = seen[3]["uncertain_writes"]
        assert uncertain["writes"] == 1
    finally:
        await agent.close()
