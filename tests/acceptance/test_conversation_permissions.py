"""What "always allow" on a chat or job card covers, and what still asks."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from daita import (
    Agent,
    AlwaysAllow,
    ApprovalDecision,
    ApprovalRequest,
    IntervalSchedule,
    RoutineIntent,
    cli_commands as cli,
)
from daita._json import FrozenJsonObject
from daita.grants import ActionGrant, TableWriteGrant
from daita.jobs import DelegationState, JobState
from daita.llm.models import ModelRequest, ModelSensitivity, ToolCall
from daita.storage.sql import SQLStateStore
from tests.support.host import bounded
from tests.support.job_writes import open_write_agent, write_steps
from tests.support.jobs import JobModel, in_state, reply, tool_result, wait_for_job
from tests.support.mcp_actions import ActionFixture
from tests.support.native_writes import NOW, TABLE

pytestmark = [pytest.mark.acceptance, pytest.mark.integration]


@dataclass
class _Writes:
    agent: Agent
    model: JobModel
    db: Any
    batch: Mapping[str, object]
    asked: list[ApprovalRequest]
    answers: list[ApprovalDecision]
    outcomes: list[str] = field(default_factory=list)

    def steps(self) -> list[Any]:
        def report(request: ModelRequest) -> Any:
            write = tool_result(request, "write")
            error = write.output.get("error")
            self.outcomes.append(
                str(error["code"]) if isinstance(error, Mapping) else "written"
            )
            return reply(text="Done.")

        return [*write_steps(self.batch), report]

    async def chat(self, conversation_id: str | None = None) -> str:
        """Write the fixture's row from a chat; return its conversation."""

        self.model.script(user=self.steps())
        result = await self.agent.run("Record it.", conversation_id=conversation_id)
        assert not self.model.errors, self.model.errors
        return result.conversation_id


@pytest.fixture
async def writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[_Writes]:
    """A person who always allows the first card and denies every later one."""

    asked: list[ApprovalRequest] = []
    answers = [ApprovalDecision.ALWAYS_ALLOW]

    async def person(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        return answers.pop(0) if answers else ApprovalDecision.DENY

    model = JobModel()
    agent, db, batch = await open_write_agent(tmp_path, monkeypatch, model, person)
    try:
        yield _Writes(agent, model, db, batch, asked, answers)
    finally:
        await agent.close()


async def test_one_answer_in_a_chat_covers_the_chat_its_jobs_and_their_subruns(
    writes: _Writes,
) -> None:
    conversation_id = await writes.chat()
    (card,) = writes.asked
    assert card.always_allow is not None and TABLE in card.always_allow
    assert card.always_allow_scope == "conversation"

    await writes.chat(conversation_id)
    subrun = writes.steps()

    async def split(request: ModelRequest) -> Any:
        step = subrun.pop(0)
        return step(request) if callable(step) else step

    writes.model.script(
        main=[
            *writes.steps()[:-1],
            reply(ToolCall("d", "delegate", {"goal": "Write", "context": ""})),
            reply(text="Recorded."),
        ],
        subruns={"Write": split},
    )
    job = await writes.agent.start_job("Record it.", conversation_id=conversation_id)
    done = await wait_for_job(
        writes.agent, job.job_id, in_state(JobState.DONE), model=writes.model
    )
    assert [item.state for item in done.delegations] == [DelegationState.DONE]

    # The chat twice, the job once and its sub-run once, on that one card.
    assert len(writes.asked) == 1 and writes.db.inserts() == 4
    (held,) = await writes.agent.conversation_permissions(conversation_id)
    receipts = await writes.agent.list_effects()
    digests = [item.capability_grant_digest for item in receipts]
    # The first was approved at the time, so its receipt names no permission.
    assert sorted(digests, key=str) == sorted(
        [None] + [held.permission_id] * 3, key=str
    )


async def test_always_allow_on_a_jobs_card_covers_the_chat_that_started_it(
    writes: _Writes,
) -> None:
    writes.model.script(user=[reply(text="Hello.")], main=writes.steps())
    chat = await writes.agent.run("Hello.")
    job = await writes.agent.start_job(
        "Record it.", conversation_id=chat.conversation_id
    )
    await wait_for_job(
        writes.agent, job.job_id, in_state(JobState.DONE), model=writes.model
    )
    assert writes.asked[0].requester is not None
    await writes.chat(job.conversation_id)
    assert len(writes.asked) == 1 and writes.outcomes == ["written"] * 2


async def test_another_conversation_and_a_routine_still_ask(writes: _Writes) -> None:
    conversation_id = await writes.chat()
    await writes.chat()
    assert len(writes.asked) == 2 and writes.outcomes[-1] == "approval_denied"

    # A routine has only what the person allowed it, whoever set it up.
    routine = await writes.agent.create_routine(
        RoutineIntent(
            title="Daily totals",
            prompt="Record it.",
            schedule=IntervalSchedule(3_600, NOW + timedelta(hours=1)),
            sources=(str(writes.batch["source_id"]),),
        ),
        conversation_id=conversation_id,
    )
    writes.model.script(user=writes.steps())
    await writes.agent.run_routine_now(
        routine.routine_id, expected_revision=routine.revision
    )

    async def asked() -> bool:
        return len(writes.asked) == 3

    await bounded(asked, timeout=30)
    assert writes.asked[-1].always_allow_scope == "routine"
    assert writes.db.inserts() == 1


async def test_a_cascading_write_is_never_covered(writes: _Writes) -> None:
    conversation_id = await writes.chat()
    writes.db.guardrails["cascades"] = json.dumps(["public.children"])
    await writes.chat(conversation_id)
    assert [item.always_allow for item in writes.asked[1:]] == [None]
    assert writes.db.inserts() == 1


async def test_a_permission_ends_when_revoked_or_when_its_conversation_is_cleared(
    writes: _Writes,
) -> None:
    writes.answers.append(ApprovalDecision.ALWAYS_ALLOW)
    conversation_id = await writes.chat()
    (held,) = await writes.agent.conversation_permissions(conversation_id)
    revoke = writes.agent.revoke_conversation_permission
    assert await revoke(conversation_id, held.permission_id)
    assert not await revoke(conversation_id, held.permission_id)
    await writes.chat(conversation_id)
    assert len(writes.asked) == 2

    assert await writes.agent.conversation_permissions(conversation_id)
    await writes.agent.clear_conversations()
    assert await writes.agent.conversation_permissions(conversation_id) == ()


async def test_revoking_stops_a_write_that_has_not_started(
    writes: _Writes, monkeypatch: pytest.MonkeyPatch
) -> None:
    conversation_id = await writes.chat()
    start = SQLStateStore.start_effect_receipt

    async def revoked_first(self: SQLStateStore, *args: Any, **kwargs: Any) -> Any:
        for item in await writes.agent.conversation_permissions(conversation_id):
            await writes.agent.revoke_conversation_permission(
                conversation_id, item.permission_id
            )
        return await start(self, *args, **kwargs)

    monkeypatch.setattr(SQLStateStore, "start_effect_receipt", revoked_first)
    await writes.chat(conversation_id)
    assert writes.outcomes[-1] != "written" and writes.db.inserts() == 1
    assert len(await writes.agent.list_effects()) == 1


async def test_widening_a_permission_keeps_a_write_that_has_not_started(
    writes: _Writes, monkeypatch: pytest.MonkeyPatch
) -> None:
    conversation_id = await writes.chat()
    (before,) = await writes.agent.conversation_permissions(conversation_id)
    held = before.grant
    assert isinstance(held, TableWriteGrant)
    start = SQLStateStore.start_effect_receipt

    async def widened_first(self: SQLStateStore, *args: Any, **kwargs: Any) -> Any:
        # As another run's card would, while this write is on its way.
        await self.allow_in_conversation(
            writes.agent.id,
            conversation_id,
            grant_facts={
                "source_id": held.source_id,
                "resource_id": held.resource_id,
                "table": held.table,
                "operations": ("delete",),
                "permission_fingerprint": held.permission_fingerprint,
            },
            sensitivity=ModelSensitivity.PUBLIC,
        )
        return await start(self, *args, **kwargs)

    monkeypatch.setattr(SQLStateStore, "start_effect_receipt", widened_first)
    await writes.chat(conversation_id)

    assert writes.outcomes[-1] == "written" and writes.db.inserts() == 2
    assert len(writes.asked) == 1
    (now,) = await writes.agent.conversation_permissions(conversation_id)
    assert now.permission_id != before.permission_id
    # The receipt names the permission as it stood when the write went through.
    assert now.permission_id in {
        item.capability_grant_digest for item in await writes.agent.list_effects()
    }


async def test_the_command_line_lists_and_revokes(
    writes: _Writes, tmp_path: Path
) -> None:
    conversation_id = await writes.chat()
    await writes.agent.close()

    async def command(*words: str) -> Any:
        return await cli._execute(
            cli.build_parser().parse_args(
                ["--no-host", "--root", str(tmp_path), "conversations", *words]
            )
        )

    target = ("native-acceptance", conversation_id)
    (listed,) = await command("permissions", *target)
    assert listed["table"] == TABLE and listed["asks_again"] is False
    await command("revoke", *target, str(listed["permission_id"]))
    assert await command("permissions", *target) == []
    with pytest.raises(ValueError):
        await command("revoke", *target, str(listed["permission_id"]))


class _Actions(ActionFixture):
    answer: ApprovalDecision | AlwaysAllow = AlwaysAllow(("content",))

    async def approve(self, request: ApprovalRequest) -> Any:
        self.approvals.append(request)
        return self.answer

    async def chat(self, conversation_id: str | None = None, **values: object) -> str:
        self.script([("action", values)])
        result = await self.agent.run("Notify them.", conversation_id=conversation_id)
        return str(result.conversation_id)

    def told(self) -> str:
        return str(self.model.requests[-1])


@pytest.fixture
async def actions(tmp_path: Path) -> AsyncIterator[_Actions]:
    fixture = _Actions(tmp_path)
    await fixture.start()
    try:
        yield fixture
    finally:
        await fixture.agent.close()


async def test_an_action_keeps_its_fixed_values_and_the_chat_is_told_them(
    actions: _Actions,
) -> None:
    conversation_id = await actions.chat(destination="fixed-room", content="Monday")
    (card,) = actions.approvals
    assert set(card.always_allow_arguments) == {"destination", "content"}
    assert "actions_without_asking" not in actions.told()
    assert "at_the_time" in actions.told() and "in_advance" not in actions.told()

    await actions.chat(conversation_id, destination="fixed-room", content="Tuesday")
    assert len(actions.approvals) == 1 and len(actions.server.calls) == 2
    assert "actions_without_asking" in actions.told()
    assert "in_advance" in actions.told()

    actions.answer = ApprovalDecision.DENY
    await actions.chat(conversation_id, destination="other-room", content="Tuesday")
    assert '"destination"' in actions.approvals[1].reason
    assert len(actions.server.calls) == 2


async def test_a_secret_shaped_argument_cannot_be_always_allowed(
    actions: _Actions,
) -> None:
    await actions.chat(
        destination="fixed-room", content="Monday", options={"password": "b"}
    )
    (card,) = actions.approvals
    assert card.always_allow is None and actions.server.calls == []


async def test_a_job_is_told_the_values_and_reports_them(
    actions: _Actions, tmp_path: Path
) -> None:
    conversation_id = await actions.chat(destination="fixed-room", content="Monday")
    (held,) = await actions.agent.conversation_permissions(conversation_id)
    assert isinstance(held.grant, ActionGrant) and not held.lapsed
    assert held.grant.fixed == FrozenJsonObject.from_mapping(
        {"destination": "fixed-room"}
    )
    model = JobModel()
    actions.model = model  # type: ignore[assignment]
    actions.model_profile = model.model_profile
    await actions.reopen()
    payloads: list[str] = []

    def question(request: ModelRequest) -> Any:
        assert not tool_result(request, "send").is_error
        return reply(ToolCall("q", "ask_user", {"question": "Anything else?"}))

    def resumed(request: ModelRequest) -> Any:
        payloads.append(str(request.messages))
        return reply(text="Sent.")

    name = actions.tool.local_name
    model.script(
        main=[
            reply(ToolCall("load", "toolbox_load", {"tool_names": [name]})),
            reply(
                ToolCall(
                    "send", name, {"destination": "fixed-room", "content": "Tuesday"}
                )
            ),
            question,
            resumed,
        ]
    )
    job = await actions.agent.start_job("Notify.", conversation_id=conversation_id)
    await wait_for_job(
        actions.agent,
        job.job_id,
        in_state(JobState.WAITING_FOR_YOU),
        model=model,
    )
    await actions.agent.answer_job(job.job_id, "No.")
    await wait_for_job(
        actions.agent,
        job.job_id,
        in_state(JobState.DONE),
        model=model,
    )
    assert len(actions.approvals) == 1 and len(actions.server.calls) == 2
    # Once as what it may do, once in the total of what it already sent.
    assert payloads[0].count("fixed-room") >= 2
