"""A job's spend on sub-runs: every live job is reached, and the budget holds."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import count
from pathlib import Path

import pytest

from daita.jobs import DelegationState, JobError, JobState
from daita.jobs.models import MAX_JOB_LIST_PAGE_SIZE, Delegation
from daita.jobs.owner import JobOwner
from daita.llm.models import ModelSensitivity
from daita.storage.sqlite import SQLiteStateStore
from tests.support.jobs import stored_job

pytestmark = pytest.mark.integration

NOW = datetime(2026, 12, 6, 12, tzinfo=UTC)


@pytest.fixture
async def store(tmp_path: Path) -> AsyncIterator[SQLiteStateStore]:
    opened = await SQLiteStateStore.open(tmp_path / "state.db", clock=lambda: NOW)
    try:
        yield opened
    finally:
        await opened.close()


def _owner(store: SQLiteStateStore, *, per_run_max_tokens: int = 1_000) -> JobOwner:
    ids = count()
    return JobOwner(
        agent_id="agent-1",
        store=store,
        clock=lambda: NOW,
        id_factory=lambda prefix: f"{prefix}-{next(ids)}",
        per_run_max_tokens=per_run_max_tokens,
    )


async def test_the_restart_pass_charges_cut_off_subruns_of_every_live_job(
    store: SQLiteStateStore,
) -> None:
    total = MAX_JOB_LIST_PAGE_SIZE + 3
    for index in range(total):
        job = stored_job(f"job-{index}", at=NOW + timedelta(seconds=index))
        running = Delegation(
            id=f"delegation-{index}",
            goal="Part",
            state=DelegationState.RUNNING,
            run_id=f"run-{index}",
        )
        await store.admit_job(replace(job, delegations=(running,)))
    charged: list[str] = []

    async def spent(run_id: str) -> tuple[int, ModelSensitivity]:
        charged.append(run_id)
        return 40, ModelSensitivity.PUBLIC

    await _owner(store).interrupt_delegations("Interrupted.", spent)

    assert sorted(charged) == sorted(f"run-{index}" for index in range(total))
    for index in range(total):
        loaded = await store.load_job("agent-1", f"job-{index}")
        assert loaded is not None
        (delegation,) = loaded.delegations
        assert delegation.state is DelegationState.FAILED
        assert loaded.tokens_used == 40


async def test_a_subrun_is_refused_once_the_job_budget_is_spent(
    store: SQLiteStateStore,
) -> None:
    owner = _owner(store, per_run_max_tokens=100)
    job = await owner.start("Check everything.", conversation_id="conversation-1")
    _, first = await owner.begin_delegation(
        job.job_id, run_id="run-1", goal="First", item=None
    )
    spent = await owner.end_delegation(
        job.job_id,
        first.id,
        state=DelegationState.DONE,
        summary="Done.",
        tokens=job.token_limit,
    )
    assert spent is not None and spent.state is JobState.RUNNING

    with pytest.raises(JobError) as refused:
        await owner.begin_delegation(
            job.job_id, run_id="run-2", goal="Second", item=None
        )
    assert refused.value.code == "job_token_limit_reached"
    after = await owner.inspect(job.job_id)
    assert after is not None and len(after.delegations) == 1
