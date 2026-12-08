"""A chat turn learns what the jobs its conversation started found."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from daita import Agent, JobState
from daita.llm.models import FinishReason, ModelResponse, TextBlock
from daita.llm.providers.mock import MockModelProvider
from daita.storage.sqlite import SQLiteStateStore
from tests.support.jobs import stored_job
from tests.support.workspace import workspace_for

_START = datetime(2026, 12, 8, 18, 0, tzinfo=UTC)
_RESULT = "Billing: 2,890 invoices, 76 open."


def _last_user_text(provider: MockModelProvider, index: int) -> str:
    return "\n".join(
        block.text
        for block in provider.requests[index].messages[-1].content
        if isinstance(block, TextBlock)
    )


async def test_the_next_chat_turn_gets_a_finished_jobs_result_once(
    tmp_path: Path,
) -> None:
    provider = MockModelProvider(
        tuple(
            ModelResponse(finish_reason=FinishReason.STOP, text="Done.")
            for _ in range(3)
        )
    )
    ticks = iter(_START + timedelta(minutes=minute) for minute in range(0, 600, 10))

    def clock() -> datetime:
        return next(ticks)

    agent = await Agent.create(
        "chat",
        root=tmp_path,
        workspace=workspace_for(tmp_path),
        model=provider,
        model_profile=provider.model_profile,
        clock=clock,
    )
    try:
        first = await agent.run("Fan out subagents over billing.")
        agent_id = agent.id
    finally:
        await agent.close()
    conversation_id = first.conversation_id
    assert conversation_id is not None
    store = await SQLiteStateStore.open(tmp_path / "agents" / "chat" / "state.db")
    try:
        await store.admit_job(
            replace(
                stored_job("job-billing", agent_id, at=_START),
                conversation_id=conversation_id,
                state=JobState.DONE,
                # Finished after the turn that started it.
                updated_at=first.created_at + timedelta(seconds=1),
                final_summary=_RESULT,
            )
        )
    finally:
        await store.close()

    agent = await Agent.open(
        "chat",
        root=tmp_path,
        workspace=workspace_for(tmp_path),
        model=provider,
        model_profile=provider.model_profile,
        clock=clock,
    )
    try:
        await agent.run("What did it find?", conversation_id=conversation_id)
        await agent.run("Thanks.", conversation_id=conversation_id)
    finally:
        await agent.close()
    assert _RESULT not in _last_user_text(provider, 0)
    assert _RESULT in _last_user_text(provider, 1)
    # The turn after has its own history; the result is not repeated.
    assert _RESULT not in _last_user_text(provider, 2)
