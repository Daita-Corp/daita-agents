"""Scripted models an agent connects to and switches between, without a network."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from daita import Agent
from daita.llm import factory
from daita.llm.errors import ModelProviderError, ProviderErrorCode
from daita.llm.models import (
    FinishReason,
    ModelRequest,
    ModelResponse,
    ModelStreamCompleted,
    ModelStreamEvent,
    ToolCall,
)
from tests.support.jobs import JobModel
from tests.support.mcp import MemoryKeychain
from tests.support.workspace import workspace_for

_CHECK = "daita_validate_tool_support"


class ScriptedModels:
    """The scripts of each model by provider ID, and the keychain they need.

    A model answers only while its connection is open and its key is still in the
    keychain, so a run that loses either fails.
    """

    def __init__(self) -> None:
        self.keychain = MemoryKeychain()
        self.scripts: dict[str, JobModel] = {}
        self.open: list[str] = []
        # Runs inside the setup check of a model being configured; may raise.
        self.during_check: Callable[[], Awaitable[object]] | None = None

    def __getitem__(self, provider_id: str) -> JobModel:
        return self.scripts.setdefault(provider_id, JobModel())

    def create(self, provider_id: str, *, api_key: str, **_options: Any) -> _Connection:
        self.open.append(provider_id)
        return _Connection(self, provider_id, api_key)

    @property
    def keys(self) -> list[str]:
        return sorted(self.keychain.values.values())


class _Connection:
    def __init__(self, models: ScriptedModels, provider_id: str, key: str) -> None:
        self._models = models
        self.provider_id = provider_id
        self._key = key
        self._closed = False

    def supports_request_policy(self, _request: ModelRequest) -> bool:
        return True

    def has_complete_pricing(self, _request: ModelRequest) -> bool:
        return True

    async def generate(self, request: ModelRequest) -> ModelResponse:
        if [tool.name for tool in request.tools] == [_CHECK]:
            if self._models.during_check is not None:
                await self._models.during_check()
            return ModelResponse(
                finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=(ToolCall("check", _CHECK, {}),),
                provider_id=self.provider_id,
            )
        answer = await self._models[self.provider_id].generate(request)
        if self._closed or self._key not in self._models.keys:
            raise ModelProviderError(ProviderErrorCode.AUTHENTICATION_ERROR)
        return replace(answer, provider_id=self.provider_id)

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        yield ModelStreamCompleted(await self.generate(request))

    async def close(self, *, deadline: float | None = None) -> None:
        if not self._closed:
            self._closed = True
            self._models.open.remove(self.provider_id)


@pytest.fixture
def scripted_models(monkeypatch: pytest.MonkeyPatch) -> ScriptedModels:
    models = ScriptedModels()
    monkeypatch.setattr(factory, "create_llm_provider", models.create)
    return models


def connection(provider: str, key: str | None = None) -> dict[str, Any]:
    """What a person enters to connect ``provider`` for the first time."""

    return {
        "provider": provider,
        "model": "test-model",
        "api_key": key or f"{provider}-key",
        "context_window_tokens": 64_000,
        "max_output_tokens": 2_000,
    }


async def open_saved_agent(
    root: Path, models: ScriptedModels, *providers: str, **options: Any
) -> Agent:
    """An agent with these saved connections, using the last one."""

    agent = await Agent.create(
        "jobs", root=root, workspace=workspace_for(root), keychain=models.keychain
    )
    try:
        for provider in providers:
            await agent.configure_model(**connection(provider))
    finally:
        await agent.close()
    return await reopen(root, models, **options)


async def reopen(root: Path, models: ScriptedModels, **options: Any) -> Agent:
    return await Agent.open(
        "jobs",
        root=root,
        workspace=workspace_for(root),
        keychain=models.keychain,
        **options,
    )


def provider_of(agent: Agent) -> str:
    route = agent.model_route
    assert route is not None
    return route.candidates[0].provider_id


__all__ = [
    "ScriptedModels",
    "connection",
    "open_saved_agent",
    "provider_of",
    "reopen",
    "scripted_models",
]
