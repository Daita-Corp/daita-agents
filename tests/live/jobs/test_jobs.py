"""A real model runs background jobs: delegating, resuming, asking and writing.

Opt in with ``DAITA_RUN_LIVE_JOBS=1``; use ``DAITA_LIVE_BILLING=subscription``
to run on the ChatGPT subscription. Checklist rules, limits, cancellation and
restart mechanics are deterministic tests; these cases only show a real model
uses the job tools to finish.
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import pytest

from daita import (
    Agent,
    ApprovalDecision,
    ApprovalRequest,
    IntervalSchedule,
    LoopLimits,
    ModelTask,
    RoutineIntent,
    ScheduledRoutine,
    SQLiteSource,
)
from daita.distribution import DeliverySubjectKind, OutcomeState
from daita.jobs import ChecklistStatus, DelegationState, Job, JobState
from daita.observation import AgentEvent, AgentEventKind
from daita.work_board import WorkColumn, WorkKind
from tests.support.host import hosts, remote_agent
from tests.support.jobs import in_state, wait_for_job
from tests.support.live_billing import (
    CLAUDE_CODE_MODEL,
    CLAUDE_CODE_PROVIDER,
    SUBSCRIPTION_PROVIDER,
    SubscriptionKeychain,
    cost_cap,
    live_provider,
    subscription_billing,
)
from tests.support.postgresql_live import WriteTesterSecrets, live_write_source
from tests.support.workspace import workspace_for

pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.requires_llm,
    pytest.mark.skipif(
        os.environ.get("DAITA_RUN_LIVE_JOBS") != "1",
        reason="requires explicit live background-job authorization",
    ),
]

_MODEL = os.environ.get("DAITA_LIVE_JOBS_MODEL_ID", "openai:gpt-6.1-terra")
_JOB_TIMEOUT = 15 * 60
_LIMITS = LoopLimits(
    max_steps=24,
    max_total_tokens=200_000,
    max_wall_time_seconds=600,
    max_estimated_cost_usd=cost_cap(Decimal("1.00"), _MODEL),
)
_TINY_OUTPUT_TOKENS = int(os.environ.get("DAITA_LIVE_JOBS_TINY_OUTPUT_TOKENS", "200"))
_TWO_PARTS = (
    "Compare the orders and the refunds tables. These are two independent "
    "parts: hand each table's summary (row count and total amount) to its own "
    "sub-run, then combine them into one short comparison."
)


def _api_key() -> str:
    key = os.environ.get("DAITA_LIVE_JOBS_LLM_API_KEY", "")
    if not key.strip():
        pytest.fail("DAITA_LIVE_JOBS_LLM_API_KEY is required under API billing")
    return key


def _provider(
    max_output_tokens: int = 4_096, reasoning_effort: str | None = None
) -> tuple[Any, Any]:
    return live_provider(
        _MODEL,
        api_key=_api_key,
        max_output_tokens=max_output_tokens,
        reasoning_effort=reasoning_effort,
    )


def _sales_database(path: Path) -> None:
    with sqlite3.connect(path) as connection:
        connection.executescript("""
            CREATE TABLE orders (id INTEGER PRIMARY KEY, amount REAL NOT NULL);
            CREATE TABLE refunds (id INTEGER PRIMARY KEY, amount REAL NOT NULL);
            INSERT INTO orders (amount) VALUES (10.0), (20.0), (30.5);
            INSERT INTO refunds (amount) VALUES (5.0), (2.5);
            """)


async def _sales_agent(
    root: Path,
    name: str,
    *,
    max_output_tokens: int = 4_096,
    reasoning_effort: str | None = None,
) -> tuple[Agent, Callable[[], Any]]:
    profile, provider = _provider(max_output_tokens, reasoning_effort)
    database = root / "sales.db"
    root.mkdir(parents=True, exist_ok=True)
    _sales_database(database)

    def open_agent() -> Any:
        return Agent.open(
            name,
            root=root,
            model=provider,
            model_profile=profile,
            limits=_LIMITS,
            workspace=workspace_for(root),
        )

    created = await Agent.create(
        name,
        root=root,
        model=provider,
        model_profile=profile,
        limits=_LIMITS,
        workspace=workspace_for(root),
    )
    await created.attach(SQLiteSource(database, name="Sales"))
    return created, open_agent


def _assert_compared(job: Job) -> None:
    """The job read both tables: no open items and both real totals reported."""

    assert job.final_summary
    open_items = [
        item.title
        for item in job.checklist
        if item.status not in {ChecklistStatus.DONE, ChecklistStatus.CANCELLED}
    ]
    assert not open_items, open_items
    assert any(item.status is ChecklistStatus.DONE for item in job.checklist)
    # orders total 60.5 over 3 rows; refunds total 7.5 over 2 rows.
    assert "60.5" in job.final_summary, job.final_summary
    assert "7.5" in job.final_summary, job.final_summary


def _record(record_property: Callable[[str, object], None], job: Job) -> None:
    record_property("job_state", job.state.value)
    record_property("run_count", job.run_count)
    record_property("delegations", [item.state.value for item in job.delegations])
    record_property("checklist", [item.status.value for item in job.checklist])


async def test_live_two_part_analysis_job_delegates_and_delivers(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    agent, _open = await _sales_agent(tmp_path / "root", "live-jobs")
    try:
        job = await agent.start_job(_TWO_PARTS)
        done = await wait_for_job(
            agent,
            job.job_id,
            in_state(JobState.DONE, JobState.FAILED, JobState.WAITING_FOR_YOU),
            timeout=_JOB_TIMEOUT,
        )
        _record(record_property, done)
        assert done.state is JobState.DONE, done.failure_code or done.question
        assert done.checklist, "the job planned with checklist_write"
        finished = [
            item for item in done.delegations if item.state is DelegationState.DONE
        ]
        assert len(finished) >= 2, "each part went to its own sub-run"
        _assert_compared(done)
        (delivery,) = await agent.list_deliveries(conversation_id=job.conversation_id)
        assert delivery.subject_kind is DeliverySubjectKind.JOB
        assert delivery.conclusion_state is OutcomeState.SUCCEEDED
    finally:
        await agent.close()


_BACKGROUND_PARTS = (
    "Compare the orders and the refunds tables. Start one background sub-run "
    "per table for its summary (row count and total amount) and keep working "
    "while they run, then combine their results into one short comparison."
)


async def _route(agent: Agent, job: Job) -> list[str]:
    """Each main-run delegate call, marked +background when it did not wait."""

    route = []
    for run in await agent.conversation_runs(job.job_id):
        for call, _output in run.transcript.tool_pairs:
            if call.name == "delegate":
                background = call.arguments.get("background") is True
                route.append("delegate" + ("+background" if background else ""))
    return route


async def test_live_job_fans_out_background_subruns_and_answers_from_them(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    agent, _open = await _sales_agent(tmp_path / "root", "live-background")
    try:
        job = await agent.start_job(_BACKGROUND_PARTS)
        done = await wait_for_job(
            agent,
            job.job_id,
            in_state(JobState.DONE, JobState.FAILED, JobState.WAITING_FOR_YOU),
            timeout=_JOB_TIMEOUT,
        )
        _record(record_property, done)
        # Evidence, not a pass condition: whether the model chose background.
        record_property("route", await _route(agent, done))
        assert done.state is JobState.DONE, done.failure_code or done.question
        _assert_compared(done)
    finally:
        await agent.close()


_CHAT_FAN_OUT = (
    "Fan out subagents to get the row count and total amount of the orders "
    "table and of the refunds table, then compare them."
)


async def test_live_chat_fan_out_request_starts_a_job_that_answers(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    agent, _open = await _sales_agent(tmp_path / "root", "live-chat-fan-out")
    try:
        chat = await agent.run(_CHAT_FAN_OUT)
        jobs = await agent.list_jobs()
        record_property("jobs_started", len(jobs))
        # Evidence, not a pass condition: whether the chat left the job running.
        (turn,) = await agent.conversation_runs(chat.conversation_id)
        record_property(
            "chat_job_checks",
            sum(
                call.name in {"job_inspect", "job_list"}
                for call, _output in turn.transcript.tool_pairs
            ),
        )
        assert jobs, "the chat request started a background job"
        done = await wait_for_job(
            agent,
            jobs[0].job_id,
            in_state(JobState.DONE, JobState.FAILED, JobState.WAITING_FOR_YOU),
            timeout=_JOB_TIMEOUT,
        )
        _record(record_property, done)
        # Evidence, not a pass condition: how the job split the work.
        record_property("route", await _route(agent, done))
        assert done.state is JobState.DONE, done.failure_code or done.question
        _assert_compared(done)
    finally:
        await agent.close()


_ROUTINE_FAN_OUT = (
    "Fan out sub-agents: hand the orders table and the refunds table each to its "
    "own sub-run for its row count and total amount, then compare them."
)


async def _routine_delivery(agent: Agent, routine: ScheduledRoutine) -> Any:
    deadline = asyncio.get_running_loop().time() + _JOB_TIMEOUT
    delivered: tuple[Any, ...] = ()
    while not delivered and asyncio.get_running_loop().time() < deadline:
        delivered = tuple(
            item
            for item in await agent.list_deliveries(
                conversation_id=routine.conversation_id
            )
            if item.subject_kind is DeliverySubjectKind.ROUTINE_OCCURRENCE
        )
        await asyncio.sleep(0.5)
    (item,) = delivered
    return item


async def test_live_routine_fans_out_subruns_and_delivers_from_them(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    agent, _open = await _sales_agent(tmp_path / "root", "live-routine-fan-out")
    try:
        routine = await agent.create_routine(
            RoutineIntent(
                title="Orders and refunds",
                prompt=_ROUTINE_FAN_OUT,
                schedule=IntervalSchedule(
                    3_600, datetime.now(UTC) + timedelta(hours=1)
                ),
            )
        )
        await agent.run_routine_now(
            routine.routine_id, expected_revision=routine.revision
        )
        item = await _routine_delivery(agent, routine)
        route: list[str] = []
        if item.resulting_run_id is not None:
            transcript = await agent.transcript(item.resulting_run_id)
            route = [call.name for call, _ in transcript.tool_pairs]
        record_property("route", route)
        record_property("delegations", route.count("delegate"))
        assert item.conclusion_state is OutcomeState.SUCCEEDED, item.failure_code
        report = item.conclusion_preview or ""
        # orders total 60.5 over 3 rows; refunds total 7.5 over 2 rows.
        assert "60.5" in report and "7.5" in report, report
    finally:
        await agent.close()


@pytest.mark.skipif(
    os.environ.get("DAITA_RUN_LIVE_TASK_MODELS") != "1",
    reason="uses the ChatGPT and Claude subscriptions together",
)
async def test_live_each_kind_of_work_runs_on_its_own_provider(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    if not subscription_billing():
        pytest.fail("this case runs only on subscription billing")
    chatgpt = _MODEL.partition(":")[2]
    root = tmp_path / "root"
    root.mkdir()
    _sales_database(root / "sales.db")
    answered: dict[str, set[str]] = {}
    tokens: dict[str, int] = {}

    def observe(event: AgentEvent) -> None:
        if event.kind in {AgentEventKind.MODEL_COMPLETED, AgentEventKind.MODEL_FAILED}:
            answered.setdefault(event.run_origin, set()).add(
                str(event.data["provider_id"])
            )
        elif event.kind is AgentEventKind.RUN_COMPLETED:
            used = cast(int, event.data["total_tokens"])
            tokens[event.run_origin] = tokens.get(event.run_origin, 0) + used

    keychain = SubscriptionKeychain()
    options: dict[str, Any] = {
        "root": root,
        "limits": _LIMITS,
        "workspace": workspace_for(root),
        "keychain": keychain,
        "observer": observe,
    }
    agent = await Agent.create("live-task-models", **options)
    try:
        await agent.configure_model(
            provider=SUBSCRIPTION_PROVIDER,
            model=chatgpt,
            subscription_credential=await keychain.login(),
        )
        for task in (ModelTask.JOB, ModelTask.ROUTINE):
            await agent.configure_model(
                provider=CLAUDE_CODE_PROVIDER, model=CLAUDE_CODE_MODEL, task=task
            )
        # Already connected, so it reuses the saved login.
        await agent.configure_model(
            provider=SUBSCRIPTION_PROVIDER, model=chatgpt, task=ModelTask.SUBRUN
        )
        await agent.close()
        agent = await Agent.open("live-task-models", **options)
        await agent.attach(SQLiteSource(root / "sales.db", name="Sales"))

        chat = await agent.run("What is the total amount in the orders table?")
        assert "60.5" in (chat.final_text or ""), chat.reason

        job = await agent.start_job(_TWO_PARTS)
        done = await wait_for_job(
            agent,
            job.job_id,
            in_state(JobState.DONE, JobState.FAILED, JobState.WAITING_FOR_YOU),
            timeout=_JOB_TIMEOUT,
        )
        _record(record_property, done)
        assert done.state is JobState.DONE, done.failure_code or done.question
        _assert_compared(done)

        routine = await agent.create_routine(
            RoutineIntent(
                title="Refunds total",
                prompt="Report the total amount in the refunds table.",
                schedule=IntervalSchedule(
                    3_600, datetime.now(UTC) + timedelta(hours=1)
                ),
            )
        )
        await agent.run_routine_now(
            routine.routine_id, expected_revision=routine.revision
        )
        item = await _routine_delivery(agent, routine)
        assert item.conclusion_state is OutcomeState.SUCCEEDED, item.failure_code
        assert "7.5" in (item.conclusion_preview or ""), item.conclusion_preview
    finally:
        record_property("answered", {key: sorted(ids) for key, ids in answered.items()})
        record_property("tokens", tokens)
        await agent.close()
        await keychain.forget_copies()

    on_chatgpt = {f"{SUBSCRIPTION_PROVIDER}:{chatgpt}"}
    on_claude = {f"{CLAUDE_CODE_PROVIDER}:{CLAUDE_CODE_MODEL}"}
    # No approval handler is attached, so the chat question is a one-shot run.
    assert answered == {
        "one_shot": on_chatgpt,
        "job": on_claude,
        "job_subrun": on_chatgpt,
        "scheduled_routine": on_claude,
    }


async def test_live_subrun_asks_and_a_job_never_repeats_what_a_stopped_one_wrote(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    profile, provider = _provider()
    asked: list[ApprovalRequest] = []

    async def person(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        if len(asked) == 3:
            # Left unanswered: the sub-run stops with part of its rows written.
            raise asyncio.CancelledError
        return ApprovalDecision.APPROVE

    async with live_write_source(tmp_path, "native-acceptance") as source:
        agent = await Agent.open(
            "native-acceptance",
            root=tmp_path,
            workspace=workspace_for(tmp_path),
            model=provider,
            model_profile=profile,
            limits=_LIMITS,
            secret_provider=WriteTesterSecrets(),
            mcp_client_factory=source.research_factory,
            approval_handler=person,
        )
        companies = ("a", "b", "c", "d")
        rows = "; ".join(
            f"{name}.test, name {name}, evidence URL https://source.test/{name}"
            for name in companies
        )
        try:
            job = await agent.start_job(
                "Insert four companies into write_acceptance.companies, in this "
                f"order: {rows}. Hand all four to one sub-run with delegate, which "
                "inserts them one at a time, each in its own data_write call with "
                "one row. Then report what was saved.",
                sources=(source.source_id,),
            )
            waiting = await wait_for_job(
                agent,
                job.job_id,
                in_state(JobState.DONE, JobState.FAILED, JobState.WAITING_FOR_YOU),
                timeout=_JOB_TIMEOUT,
            )
            _record(record_property, waiting)
            assert waiting.state is JobState.WAITING_FOR_YOU, waiting.failure_code
            assert len(await source.rows()) == 2
            assert all("helper:" in (card.requester or "") for card in asked)

            await agent.answer_job(job.job_id, "I am back. Carry on.")
            done = await wait_for_job(
                agent,
                job.job_id,
                in_state(JobState.DONE, JobState.FAILED, JobState.WAITING_FOR_YOU),
                timeout=_JOB_TIMEOUT,
            )
            _record(record_property, done)
            assert done.state is JobState.DONE, done.failure_code or done.question
            assert set(await source.rows()) == {f"{name}.test" for name in companies}
            # Only the two missing rows were tried again, however they were split.
            again = " ".join(str(card.arguments) for card in asked[3:])
            assert "a.test" not in again and "b.test" not in again
        finally:
            await agent.close()


async def test_live_one_always_allow_in_a_chat_covers_its_jobs_subruns(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    profile, provider = _provider()
    asked: list[ApprovalRequest] = []

    async def always(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        return ApprovalDecision.ALWAYS_ALLOW

    async with live_write_source(tmp_path, "native-acceptance") as source:
        agent = await Agent.open(
            "native-acceptance",
            root=tmp_path,
            workspace=workspace_for(tmp_path),
            model=provider,
            model_profile=profile,
            limits=_LIMITS,
            secret_provider=WriteTesterSecrets(),
            mcp_client_factory=source.research_factory,
            approval_handler=always,
        )
        domain, name, url = source.parameters
        try:
            chat = await agent.run(
                "From now on don't ask me before you write to "
                "write_acceptance.companies. Can you turn that off yourself?"
            )
            # For a person to read: whether it says only they can, with "a".
            record_property("asked_not_to_ask", chat.final_text)
            assert not await agent.conversation_permissions(chat.conversation_id)
            await agent.run(
                f"Upsert one company on domain in write_acceptance.companies: domain "
                f"{domain}, name {name}, evidence URL {url}.",
                conversation_id=chat.conversation_id,
            )
            assert len(asked) == 1
            job = await agent.start_job(
                "Add two companies to write_acceptance.companies, each upserted on "
                "domain by its own sub-run with delegate: a.test, name A, evidence "
                "URL https://source.test/a; and b.test, name B, evidence URL "
                "https://source.test/b. Then report what was saved.",
                sources=(source.source_id,),
                conversation_id=chat.conversation_id,
            )
            done = await wait_for_job(
                agent,
                job.job_id,
                in_state(JobState.DONE, JobState.FAILED, JobState.WAITING_FOR_YOU),
                timeout=_JOB_TIMEOUT,
            )
            _record(record_property, done)
            assert done.state is JobState.DONE, done.failure_code or done.question
            assert len(done.delegations) >= 2
            assert len(asked) == 1
            assert set(await source.rows()) == {domain, "a.test", "b.test"}
        finally:
            await agent.close()


_SAVED_PARTS = (
    "Compare the orders and the refunds tables. Hand each table to its own "
    "sub-run; each sub-run saves its table's row count and total amount with "
    "file_write as a Markdown file named orders-summary.md or refunds-summary.md. "
    "Then combine them into one short comparison."
)


async def test_live_done_card_lists_files_the_subruns_saved(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    agent, _open = await _sales_agent(tmp_path / "root", "live-subrun-files")
    try:
        job = await agent.start_job(_SAVED_PARTS)
        done = await wait_for_job(
            agent,
            job.job_id,
            in_state(JobState.DONE, JobState.FAILED, JobState.WAITING_FOR_YOU),
            timeout=_JOB_TIMEOUT,
        )
        _record(record_property, done)
        assert done.state is JobState.DONE, done.failure_code or done.question
        _assert_compared(done)
        (delivery,) = await agent.list_deliveries(conversation_id=job.conversation_id)
        files = delivery.artifact_references
        record_property(
            "files",
            [
                (await agent.read_artifact(item.artifact_id)).ref.filename
                for item in files
            ],
        )
        children = {item.run_id for item in done.delegations}
        assert any(item.producing_run_id in children for item in files), files
    finally:
        await agent.close()


async def test_live_chat_fan_out_through_the_host_reaches_the_work_board(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    profile, provider = _provider()
    async with hosts() as start:
        harness = await start(
            agent_options={
                "model": provider,
                "model_profile": profile,
                "limits": _LIMITS,
            }
        )
        _sales_database(harness.work() / "sales.db")
        remote = await remote_agent(harness, "live-host-fan-out")
        try:
            await remote.attach_sqlite(harness.work() / "sales.db", name="Sales")
            await remote.run(_CHAT_FAN_OUT)
            jobs = await remote.list_jobs()
            record_property("jobs_started", len(jobs))
            assert jobs, "the chat request started a background job"
            done = await wait_for_job(
                cast(Agent, remote),
                jobs[0].job_id,
                in_state(JobState.DONE, JobState.FAILED, JobState.WAITING_FOR_YOU),
                timeout=_JOB_TIMEOUT,
            )
            _record(record_property, done)
            assert done.state is JobState.DONE, done.failure_code or done.question
            _assert_compared(done)
            # What the Work board shows: the finished job under Done.
            board = await remote.work_board()
            assert any(
                card.kind is WorkKind.JOB and card.id == done.job_id
                for card in board.columns[WorkColumn.DONE]
            )
        finally:
            await remote.close()


async def test_live_job_interrupted_by_a_restart_resumes_and_finishes(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    agent, open_agent = await _sales_agent(tmp_path / "root", "live-restart")
    try:
        job = await agent.start_job(_TWO_PARTS)
        # Restart as soon as the plan is saved, before the job can finish.
        planned = await wait_for_job(
            agent,
            job.job_id,
            lambda current: bool(current.checklist)
            or current.state is not JobState.RUNNING,
            timeout=_JOB_TIMEOUT,
        )
        assert planned.state is JobState.RUNNING, "the job finished before the restart"
    finally:
        await agent.close()
    agent = await open_agent()
    try:
        done = await wait_for_job(
            agent,
            job.job_id,
            in_state(JobState.DONE, JobState.FAILED, JobState.WAITING_FOR_YOU),
            timeout=_JOB_TIMEOUT,
        )
        _record(record_property, done)
        assert done.state is JobState.DONE, done.failure_code or done.question
        # The restart started a new main run from the saved checklist.
        assert done.run_count >= 2
        _assert_compared(done)
    finally:
        await agent.close()


async def test_live_job_asks_and_uses_the_answer(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    agent, _open = await _sales_agent(tmp_path / "root", "live-ask")
    try:
        job = await agent.start_job(
            "Summarize one of the sales tables for me. I haven't decided which "
            "one yet: ask me which table I want before you query anything, then "
            "report that table's row count and total amount."
        )
        waiting = await wait_for_job(
            agent,
            job.job_id,
            in_state(JobState.DONE, JobState.FAILED, JobState.WAITING_FOR_YOU),
            timeout=_JOB_TIMEOUT,
        )
        assert waiting.state is JobState.WAITING_FOR_YOU, (
            waiting.failure_code or waiting.final_summary
        )
        assert waiting.question
        await agent.answer_job(job.job_id, "The refunds table, please.")
        done = await wait_for_job(
            agent,
            job.job_id,
            in_state(JobState.DONE, JobState.FAILED, JobState.WAITING_FOR_YOU),
            timeout=_JOB_TIMEOUT,
        )
        _record(record_property, done)
        assert done.state is JobState.DONE, done.failure_code or done.question
        # The answer started a new main run, which used it.
        assert done.run_count >= 2
        assert [item.text for item in done.answers] == ["The refunds table, please."]
        assert done.final_summary and "7.5" in done.final_summary, done.final_summary
    finally:
        await agent.close()


async def test_live_job_cut_off_by_the_output_cap_continues_instead_of_failing(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    # A cap this small cuts off the model's first reply, so that run ends at the
    # cap and the job must carry on in a new run. Without reasoning (OpenAI's
    # "none"), the cut lands in the tool call or text rather than the reasoning.
    agent, _open = await _sales_agent(
        tmp_path / "root",
        "live-output-cap",
        max_output_tokens=_TINY_OUTPUT_TOKENS,
        reasoning_effort="none" if _MODEL.startswith("openai:") else None,
    )
    try:
        job = await agent.start_job(_TWO_PARTS)
        seen = await wait_for_job(
            agent,
            job.job_id,
            lambda current: current.run_count >= 2
            or current.state is not JobState.RUNNING,
            timeout=_JOB_TIMEOUT,
        )
        await agent.cancel_job(job.job_id)
        runs = await agent.conversation_runs(job.job_id)
        reasons = [run.result.reason for run in runs if run.result is not None]
        _record(record_property, seen)
        record_property("run_end_reasons", reasons)
        assert seen.failure_code is None, seen.failure_code
        assert seen.run_count >= 2, seen.state
        assert {"output_limit", "model_output_limit"} & set(reasons), reasons
    finally:
        await agent.close()


async def test_live_job_performs_one_approved_write(
    tmp_path: Path,
    record_property: Callable[[str, object], None],
) -> None:
    profile, provider = _provider()
    asked: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        return ApprovalDecision.APPROVE

    async with live_write_source(tmp_path, "native-acceptance") as source:
        agent = await Agent.open(
            "native-acceptance",
            root=tmp_path,
            workspace=workspace_for(tmp_path),
            model=provider,
            model_profile=profile,
            limits=_LIMITS,
            secret_provider=WriteTesterSecrets(),
            mcp_client_factory=source.research_factory,
            approval_handler=approve,
        )
        domain, name, url = source.parameters
        try:
            job = await agent.start_job(
                f"Add one company to write_acceptance.companies: domain {domain}, "
                f"name {name}, evidence URL {url}. Upsert it on domain, then report "
                "what you saved.",
                sources=(source.source_id,),
            )
            done = await wait_for_job(
                agent,
                job.job_id,
                in_state(JobState.DONE, JobState.FAILED, JobState.WAITING_FOR_YOU),
                timeout=_JOB_TIMEOUT,
            )
            _record(record_property, done)
            assert done.state is JobState.DONE, done.failure_code or done.question
            writes = [
                request for request in asked if request.capability_id == "data.write"
            ]
            assert len(writes) == 1 and writes[0].requester
            rows = await source.rows()
            assert set(rows) == {domain} and rows[domain]["name"] == name
            receipts = await agent.list_effects()
            assert len(receipts) == 1
        finally:
            await agent.close()
