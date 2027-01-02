"""Routines, jobs and sub-runs with their own model, from any connected provider."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from daita import (
    AgentConfig,
    IntervalSchedule,
    MCPToolSelection,
    ModelTask,
    RoutineIntent,
)
from daita.adapters.mcp import MCPAdmissionError, SDKMCPClientFactory
from daita.hosting.errors import AgentModelConfigurationError
from daita.jobs import DelegationState, JobState
from daita.llm.errors import ModelProviderError, ProviderErrorCode
from daita.llm.models import ToolCall
from tests.support.host import bounded
from tests.support.jobs import SubrunStep, in_state, reply, wait_for_job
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

OPENAI, ANTHROPIC, GEMINI = (
    f"{provider}:test-model" for provider in ("openai", "anthropic", "gemini")
)
DELEGATE = ToolCall("d", "delegate", {"goal": "Count", "context": ""})


def routine(title: str) -> RoutineIntent:
    return RoutineIntent(
        title=title,
        prompt="Check every invoice.",
        schedule=IntervalSchedule(86_400, datetime.now(UTC)),
        run_immediately=True,
    )


async def test_each_kind_of_work_uses_its_own_provider_after_a_reopen(
    tmp_path: Path, scripted_models: ScriptedModels
) -> None:
    scripted_models[OPENAI].script(user=[reply(text="Hello.")])
    scripted_models[ANTHROPIC].script(main=[reply(DELEGATE), reply(text="Counted.")])
    scripted_models[GEMINI].script(
        subruns={"Count": lambda _request: reply(text="Three.")},
        user=[reply(text="Checked.")],
    )
    agent = await open_saved_agent(tmp_path, scripted_models, "openai")
    try:
        await agent.configure_model(**connection("anthropic"), task=ModelTask.JOB)
        await agent.configure_model(**connection("gemini"), task=ModelTask.SUBRUN)
        # A provider that is already connected needs no key.
        await agent.configure_model(provider="gemini", task=ModelTask.ROUTINE)
        assert provider_of(agent) == OPENAI
        saved = agent.task_routes
    finally:
        await agent.close()

    agent = await reopen(tmp_path, scripted_models)
    try:
        assert agent.task_routes == saved
        assert (await agent.run("Hello?")).final_text == "Hello."
        job = await agent.start_job("Count the invoices.")
        done = await wait_for_job(agent, job.job_id, in_state(JobState.DONE))
        assert [item.state for item in done.delegations] == [DelegationState.DONE]
        await agent.create_routine(routine("Invoices"))

        async def delivered() -> bool:
            return len(scripted_models[GEMINI].requests) == 2

        await bounded(delivered)
    finally:
        await agent.close()
    assert scripted_models[OPENAI].kinds() == ["user"]
    assert scripted_models[ANTHROPIC].kinds() == ["job", "job"]
    assert scripted_models.open == []


async def test_subruns_without_a_model_use_their_jobs_and_a_cleared_task_the_main_one(
    tmp_path: Path, scripted_models: ScriptedModels
) -> None:
    counting: dict[str, SubrunStep] = {"Count": lambda _request: reply(text="Three.")}
    for provider in (OPENAI, ANTHROPIC):
        scripted_models[provider].script(
            main=[reply(DELEGATE), reply(text="Counted.")], subruns=counting
        )
    agent = await open_saved_agent(tmp_path, scripted_models, "openai")

    async def count() -> None:
        job = await agent.start_job("Count the invoices.")
        await wait_for_job(agent, job.job_id, in_state(JobState.DONE))

    try:
        await agent.configure_model(**connection("anthropic"), task=ModelTask.JOB)
        await count()
        assert scripted_models[ANTHROPIC].kinds() == ["job", "subrun", "job"]
        assert scripted_models[OPENAI].requests == []

        with pytest.raises(ValueError, match="jobs"):
            await agent.disconnect_model(provider="anthropic")
        await agent.clear_task_model(task=ModelTask.JOB)
        await agent.disconnect_model(provider="anthropic")
        assert scripted_models.keys == ["openai-key"]

        await count()
        assert scripted_models[OPENAI].kinds() == ["job", "subrun", "job"]
    finally:
        await agent.close()


async def test_a_new_key_reaches_everything_that_uses_that_provider(
    tmp_path: Path, scripted_models: ScriptedModels
) -> None:
    scripted_models[OPENAI].script(
        user=[reply(text="Hello.")], main=[reply(text="Finished.")]
    )
    agent = await open_saved_agent(tmp_path, scripted_models, "openai")
    try:
        await agent.configure_model(provider="openai", task=ModelTask.JOB)
        await agent.configure_model(
            **connection("openai", "openai-new-key"), task=ModelTask.ROUTINE
        )
        # The old key is gone, so whatever still used it would fail.
        assert scripted_models.keys == ["openai-new-key"]
        assert (await agent.run("Hello?")).final_text == "Hello."
        job = await agent.start_job("Check every invoice.")
        await wait_for_job(agent, job.job_id, in_state(JobState.DONE))
    finally:
        await agent.close()


async def test_a_task_never_moves_to_the_main_model_when_its_own_fails(
    tmp_path: Path, scripted_models: ScriptedModels
) -> None:
    refused = ModelProviderError(ProviderErrorCode.AUTHENTICATION_ERROR)

    def fail(_request: object) -> None:
        raise refused

    scripted_models[ANTHROPIC].script(main=[fail] * 10)  # type: ignore[list-item]
    agent = await open_saved_agent(tmp_path, scripted_models, "openai")
    try:
        await agent.configure_model(**connection("anthropic"), task=ModelTask.JOB)
        job = await agent.start_job("Check every invoice.")
        await wait_for_job(agent, job.job_id, in_state(JobState.FAILED))
    finally:
        await agent.close()
    assert scripted_models[OPENAI].requests == []


async def test_a_rate_limited_job_continues_when_jobs_get_another_model(
    tmp_path: Path, scripted_models: ScriptedModels
) -> None:
    def limited(_request: object) -> None:
        raise ModelProviderError(ProviderErrorCode.RATE_LIMIT_ERROR)

    scripted_models[ANTHROPIC].script(main=[limited] * 10)  # type: ignore[list-item]
    scripted_models[OPENAI].script(user=[reply(text="Hello.")])
    scripted_models[GEMINI].script(main=[reply(text="Finished.")])
    agent = await open_saved_agent(tmp_path, scripted_models, "openai")
    try:
        await agent.configure_model(**connection("anthropic"), task=ModelTask.JOB)
        job = await agent.start_job("Check every invoice.")
        await bounded(lambda: bool(scripted_models[ANTHROPIC].requests))
        assert (await agent.run("Hello?")).final_text == "Hello."
        await agent.configure_model(**connection("gemini"), task=ModelTask.JOB)
        done = await wait_for_job(agent, job.job_id, in_state(JobState.DONE))
        assert done.final_summary == "Finished."
    finally:
        await agent.close()


async def test_an_mcp_tool_must_fit_every_model_in_use(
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
        "openai",
        mcp_client_factory=SDKMCPClientFactory(http_transport=mock_transport(identity)),
    )

    async def attach() -> None:
        await agent.attach_mcp_server(
            endpoint=identity.endpoint, selections=(MCPToolSelection("lookup"),)
        )

    try:
        await agent.configure_model(**connection("gemini"), task=ModelTask.JOB)
        with pytest.raises((MCPAdmissionError, ValueError)):
            await attach()
        await agent.clear_task_model(task=ModelTask.JOB)
        await attach()
        with pytest.raises(MCPAdmissionError):
            await agent.configure_model(provider="gemini", task=ModelTask.JOB)
        assert agent.task_routes == {}
    finally:
        await agent.close()


async def test_a_task_model_needs_a_main_model_first(
    tmp_path: Path, scripted_models: ScriptedModels
) -> None:
    agent = await open_saved_agent(tmp_path, scripted_models)
    try:
        with pytest.raises(ValueError, match="main model"):
            await agent.configure_model(**connection("openai"), task=ModelTask.JOB)
        assert scripted_models.keys == []
        await agent.configure_model(**connection("openai"))
    finally:
        await agent.close()
    agent = await reopen(tmp_path, scripted_models)
    try:
        route = agent.model_route
        assert route is not None
        with pytest.raises(ValueError):
            AgentConfig(task_routes={ModelTask.JOB: route})
        # A library user passes routes instead of saving them.
        config = AgentConfig(model_route=route, task_routes={ModelTask.JOB: route})
    finally:
        await agent.close()
    agent = await reopen(tmp_path, scripted_models, config=config)
    try:
        assert agent.task_routes == {ModelTask.JOB: route}
    finally:
        await agent.close()


async def test_an_unusable_saved_task_model_asks_for_new_settings(
    tmp_path: Path, scripted_models: ScriptedModels
) -> None:
    agent = await open_saved_agent(tmp_path, scripted_models, "openai")
    try:
        await agent.configure_model(**connection("anthropic"), task=ModelTask.JOB)
        path = agent.home / "config.json"
    finally:
        await agent.close()
    document = json.loads(path.read_text())
    # As when a reviewed model is retired: its limits are not known any more.
    document["task_routes"]["job"]["candidates"][0]["profile_limits"] = None
    path.write_text(json.dumps(document))

    # Work never moves to another model without the person knowing.
    with pytest.raises(AgentModelConfigurationError):
        await reopen(tmp_path, scripted_models)
    agent = await reopen(tmp_path, scripted_models, config=AgentConfig())
    try:
        await agent.configure_model(provider="openai")
    finally:
        await agent.close()
    agent = await reopen(tmp_path, scripted_models)
    try:
        assert provider_of(agent) == OPENAI
        assert agent.task_routes == {}
    finally:
        await agent.close()
