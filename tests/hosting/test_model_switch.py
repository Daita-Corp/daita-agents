"""Changing models while work runs: what is running keeps its model and its login."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path

import pytest

from daita import Agent, IntervalSchedule, MCPToolSelection, RoutineIntent
from daita.adapters.mcp import MCPAdmissionError, SDKMCPClientFactory
from daita.hosting import embedded as embedded_module
from daita.jobs import DelegationState, JobState
from daita.llm.errors import ModelProviderError, ProviderErrorCode
from daita.llm.models import ModelRequest, ModelResponse, ToolCall
from tests.support.host import bounded
from tests.support.jobs import in_state, reply, wait_for_job
from tests.support.mcp import conformance_identities, mock_transport
from tests.support.session_models import (
    ScriptedModels,
    connection,
    open_saved_agent,
    provider_of,
    reopen,
    scripted_models as scripted_models,
)

pytestmark = pytest.mark.integration

OPENAI, ANTHROPIC = "openai:test-model", "anthropic:test-model"


class Blocked:
    """A model step that waits, so its run is in progress while the test acts."""

    def __init__(self, then: ModelResponse | Exception) -> None:
        self.started, self.release = asyncio.Event(), asyncio.Event()
        self._then = then

    async def __call__(self, _request: ModelRequest) -> ModelResponse:
        self.started.set()
        await self.release.wait()
        if isinstance(self._then, Exception):
            raise self._then
        return self._then

    async def reached(self) -> None:
        await asyncio.wait_for(self.started.wait(), 10)


async def test_a_job_and_its_subruns_finish_on_their_model_while_the_chat_uses_the_new(
    tmp_path: Path, scripted_models: ScriptedModels
) -> None:
    delegate = ToolCall("d", "delegate", {"goal": "Count", "context": ""})
    step = Blocked(reply(delegate))
    scripted_models[OPENAI].script(
        main=[step, reply(text="Counted.")],
        subruns={"Count": lambda _request: reply(text="Three.")},
    )
    scripted_models[ANTHROPIC].script(user=[reply(text="Hello.")])
    agent = await open_saved_agent(tmp_path, scripted_models, "anthropic", "openai")
    try:
        job = await agent.start_job("Count the invoices.")
        await step.reached()

        await agent.configure_model(provider="anthropic")
        assert provider_of(agent) == ANTHROPIC
        assert (await agent.run("Hello?")).final_text == "Hello."
        running = await agent.inspect_job(job.job_id)
        assert running is not None and running.state is JobState.RUNNING

        step.release.set()
        done = await wait_for_job(agent, job.job_id, in_state(JobState.DONE))
        assert [item.state for item in done.delegations] == [DelegationState.DONE]
        assert done.run_count == 1  # never cut off and run again
        await bounded(lambda: scripted_models.open == [ANTHROPIC])
    finally:
        await agent.close()
    assert scripted_models[OPENAI].kinds() == ["job", "subrun", "job"]
    assert scripted_models.open == []


async def test_a_chat_answer_in_progress_finishes_on_its_model(
    tmp_path: Path, scripted_models: ScriptedModels
) -> None:
    step = Blocked(reply(text="From the first."))
    scripted_models[OPENAI].script(user=[step])
    scripted_models[ANTHROPIC].script(user=[reply(text="From the second.")])
    agent = await open_saved_agent(tmp_path, scripted_models, "openai")
    try:
        answer = asyncio.create_task(agent.run("Hello?"))
        await step.reached()
        await agent.configure_model(**connection("anthropic"))
        step.release.set()
        first = await asyncio.wait_for(answer, 10)
        second = await agent.run("Again?", conversation_id=first.conversation_id)
    finally:
        await agent.close()
    assert [first.final_text, second.final_text] == [
        "From the first.",
        "From the second.",
    ]


async def test_a_routine_run_keeps_its_model_and_the_next_one_uses_the_new(
    tmp_path: Path, scripted_models: ScriptedModels
) -> None:
    def routine(title: str) -> RoutineIntent:
        return RoutineIntent(
            title=title,
            prompt="Check every invoice.",
            schedule=IntervalSchedule(86_400, datetime.now(UTC)),
            run_immediately=True,
        )

    step = Blocked(reply(text="Checked."))
    # A routine's run asks the model like a chat does.
    scripted_models[OPENAI].script(user=[step])
    scripted_models[ANTHROPIC].script(user=[reply(text="Checked too.")])
    agent = await open_saved_agent(tmp_path, scripted_models, "anthropic", "openai")

    async def delivered(count: int) -> bool:
        return len(await agent.list_deliveries()) == count

    try:
        await agent.create_routine(routine("First"))
        await step.reached()
        await agent.configure_model(provider="anthropic")
        await agent.create_routine(routine("Second"))
        await bounded(lambda: delivered(1))
        assert len(scripted_models[ANTHROPIC].requests) == 1

        step.release.set()
        await bounded(lambda: delivered(2))
    finally:
        await agent.close()
    assert len(scripted_models[OPENAI].requests) == 1


@pytest.mark.parametrize("switch_first", [True, False])
async def test_a_rate_limited_job_continues_on_the_new_model_without_waiting(
    tmp_path: Path, scripted_models: ScriptedModels, switch_first: bool
) -> None:
    refusal = Blocked(ModelProviderError(ProviderErrorCode.RATE_LIMIT_ERROR))
    scripted_models[OPENAI].script(main=[refusal] * 10)  # each retry is refused too
    scripted_models[ANTHROPIC].script(main=[reply(text="Finished.")])
    agent = await open_saved_agent(tmp_path, scripted_models, "anthropic", "openai")

    async def refused() -> bool:
        current = await agent.inspect_job(job.job_id)
        return current is not None and (current.run_count, current.state) == (
            0,
            JobState.RUNNING,
        )

    try:
        job = await agent.start_job("Check every invoice.")
        await refusal.reached()
        if switch_first:
            await agent.configure_model(provider="anthropic")
            refusal.release.set()
        else:
            refusal.release.set()
            await bounded(refused)  # The old model's limit now holds the job.
            await agent.configure_model(provider="anthropic")
        done = await wait_for_job(agent, job.job_id, in_state(JobState.DONE))
    finally:
        await agent.close()
    assert done.final_summary == "Finished."


@pytest.mark.parametrize("change", ["replace", "disconnect"])
@pytest.mark.parametrize("ending", ["finish", "close"])
async def test_a_login_a_job_uses_is_deleted_once_that_run_ends(
    tmp_path: Path, scripted_models: ScriptedModels, change: str, ending: str
) -> None:
    step = Blocked(reply(text="Finished."))
    scripted_models[OPENAI].script(main=[step])
    agent = await open_saved_agent(tmp_path, scripted_models, "anthropic", "openai")
    try:
        job = await agent.start_job("Check every invoice.")
        await step.reached()
        if change == "replace":
            await agent.configure_model(**connection("openai", "openai-new-key"))
            left = ["anthropic-key", "openai-new-key"]
        else:
            await agent.configure_model(provider="anthropic")
            await agent.disconnect_model(provider="openai")
            assert [i.provider_id for i in await agent.list_model_connections()] == [
                ANTHROPIC
            ]
            left = ["anthropic-key"]
        assert "openai-key" in scripted_models.keys

        if ending == "finish":
            step.release.set()
            await wait_for_job(agent, job.job_id, in_state(JobState.DONE))
            await bounded(lambda: scripted_models.keys == left)
    finally:
        await agent.close()
    assert scripted_models.keys == left


@pytest.mark.parametrize("stage", ["check", "build", "save"])
async def test_a_switch_that_fails_leaves_the_working_model_and_the_running_job(
    tmp_path: Path,
    scripted_models: ScriptedModels,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    async def reject() -> None:
        raise ModelProviderError(ProviderErrorCode.AUTHENTICATION_ERROR)

    def fail(*_args: object, **_options: object) -> None:
        raise OSError("no space left")

    step = Blocked(reply(text="Finished."))
    scripted_models[OPENAI].script(main=[step], user=[reply(text="Still here.")] * 2)
    agent = await open_saved_agent(tmp_path, scripted_models, "openai")
    try:
        job = await agent.start_job("Check every invoice.")
        await step.reached()
        with monkeypatch.context() as patch:
            if stage == "check":
                patch.setattr(scripted_models, "during_check", reject)
            elif stage == "build":
                patch.setattr(embedded_module, "create_model_route_provider", fail)
            else:
                patch.setattr(embedded_module, "_write_model_configuration", fail)
            with pytest.raises((ModelProviderError, OSError)):
                await agent.configure_model(**connection("anthropic"))

        assert provider_of(agent) == OPENAI
        assert scripted_models.keys == ["openai-key"]
        assert (await agent.run("Hello?")).final_text == "Still here."
        step.release.set()
        await wait_for_job(agent, job.job_id, in_state(JobState.DONE))
    finally:
        await agent.close()

    again = await reopen(tmp_path, scripted_models)
    try:
        assert (await again.run("Hello?")).final_text == "Still here."
    finally:
        await again.close()


async def _attach_nullable_lookup(agent: Agent, endpoint: str) -> bool:
    status = await agent.attach_mcp_server(
        endpoint=endpoint, selections=(MCPToolSelection("lookup"),)
    )
    return status.active_in_runtime


async def test_a_model_and_an_attached_mcp_tool_always_fit_each_other(
    tmp_path: Path, scripted_models: ScriptedModels
) -> None:
    identity, _ = conformance_identities()
    # OpenAI accepts this schema and Gemini does not.
    identity.tool("lookup")["inputSchema"] = {
        "type": "object",
        "properties": {"query": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
    }
    agent = await open_saved_agent(
        tmp_path,
        scripted_models,
        "gemini",
        "openai",
        mcp_client_factory=SDKMCPClientFactory(http_transport=mock_transport(identity)),
    )
    try:
        # After a switch the new model decides what can be attached.
        await agent.configure_model(provider="gemini")
        with pytest.raises((MCPAdmissionError, ValueError)):
            await _attach_nullable_lookup(agent, identity.endpoint)
        assert await agent.list_mcp_servers() == ()

        # A tool attached while the new model is being checked stops the switch.
        await agent.configure_model(provider="openai")
        scripted_models.during_check = lambda: _attach_nullable_lookup(
            agent, identity.endpoint
        )
        with pytest.raises(MCPAdmissionError):
            await agent.configure_model(provider="gemini")
        assert provider_of(agent) == OPENAI
        assert (await agent.list_mcp_servers())[0].active_in_runtime
    finally:
        await agent.close()
