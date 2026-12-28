import asyncio
import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import anthropic
import httpx
import pytest
from google import genai

import daita.hosting.embedded as embedded
from daita import Agent, AgentConfig, LoopLimits, MCPToolSelection
from daita.adapters.mcp import MCPAdmissionError, SDKMCPClientFactory
from daita.agent import (
    AgentModelConfigurationError,
    AgentNotConfiguredError,
    HostActiveError,
)
from daita.llm.errors import ModelProviderError, ProviderErrorCode
from daita.llm.factory import create_model_route_provider
from daita.llm.models import (
    CanonicalMessage,
    FinishReason,
    MessageRole,
    ModelProfile,
    ModelRequest,
    ModelResponse,
    TextBlock,
    ToolCall,
)
from daita.llm.profiles import reviewed_model_profile
from daita.llm.protocols import provider_has_complete_pricing
from daita.llm.providers.mock import MockModelProvider
from daita.llm.routing import ModelRoute, ModelRouteCandidate, RetryPolicy
from daita.security import (
    CredentialSession,
    EmptySecretProvider,
    EnvironmentSecretProvider,
    KeychainSecretProvider,
    SecretReference,
    SecretResolutionError,
    default_secret_provider,
)
from tests.support.mcp import conformance_identities, mock_transport
from tests.support.workspace import workspace_for


class _FakeKeychain:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.events: list[tuple[str, str]] = []
        self.before_delete: Callable[[SecretReference], None] | None = None

    async def resolve(self, reference: SecretReference) -> str:
        return self.values[reference.name]

    async def set(self, reference: SecretReference, value: str) -> None:
        self.events.append(("set", reference.name))
        self.values[reference.name] = value

    async def delete(self, reference: SecretReference) -> None:
        if self.before_delete is not None:
            self.before_delete(reference)
        self.events.append(("delete", reference.name))
        self.values.pop(reference.name, None)


class _FakeKeyringClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str, str | None]] = []
        self.values: dict[tuple[str, str], str] = {}

    def get_password(self, service_name: str, username: str) -> str | None:
        self.calls.append(("get", service_name, username, None))
        return self.values.get((service_name, username))

    def set_password(self, service_name: str, username: str, password: str) -> None:
        self.calls.append(("set", service_name, username, password))
        self.values[(service_name, username)] = password

    def delete_password(self, service_name: str, username: str) -> None:
        self.calls.append(("delete", service_name, username, None))
        self.values.pop((service_name, username), None)


def _provider(
    provider_id: str,
    result: ModelResponse | ModelProviderError | None = None,
) -> MockModelProvider:
    item = result or _tool_validation_response(provider_id)
    script = (
        (item, item)
        if isinstance(item, ModelProviderError)
        and item.code
        in {
            ProviderErrorCode.RATE_LIMIT_ERROR,
            ProviderErrorCode.PROVIDER_UNAVAILABLE,
            ProviderErrorCode.TIMEOUT,
        }
        else (item,)
    )
    return MockModelProvider(
        script,
        provider_id=provider_id,
    )


def _tool_validation_response(provider_id: str) -> ModelResponse:
    return ModelResponse(
        finish_reason=FinishReason.TOOL_CALLS,
        tool_calls=(
            ToolCall(
                id="validation-call",
                name="daita_validate_tool_support",
                arguments={},
            ),
        ),
        provider_id=provider_id,
    )


async def _create_unconfigured(root: Path, name: str = "atlas") -> None:
    agent = await Agent.create(name, root=root, workspace=workspace_for(root))
    await agent.close()


async def _configure(
    root: Path,
    keychain: _FakeKeychain,
    provider: MockModelProvider,
    *,
    provider_name: str = "openai",
    model: str = "test-model",
    api_key: str | None = "secret-value",
    subscription_credential: str | None = None,
    base_url: str | None = None,
    context_window_tokens: int | None = 8_192,
    max_output_tokens: int | None = 1_024,
    reasoning_effort: str | None = None,
    profile: str | None = None,
) -> ModelRoute:
    agent = await Agent.open(
        "atlas",
        root=root,
        keychain=keychain,
        model_validator=provider,
        workspace=workspace_for(root),
    )
    try:
        return await agent.configure_model(
            provider=provider_name,
            model=model,
            base_url=base_url,
            api_key=api_key,
            subscription_credential=subscription_credential,
            context_window_tokens=context_window_tokens,
            max_output_tokens=max_output_tokens,
            reasoning_effort=reasoning_effort,
            profile=profile,
        )
    finally:
        await agent.close()


async def test_bedrock_profile_is_saved_behind_an_owned_keychain_reference(tmp_path):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    model = "us.anthropic.claude-sonnet-4-6"
    endpoint = "https://bedrock-runtime.us-east-1.amazonaws.com"
    route = await _configure(
        tmp_path,
        keychain,
        _provider(f"bedrock:{model}"),
        provider_name="bedrock",
        model=model,
        api_key=None,
        base_url=endpoint,
        profile="prod-sso",
    )

    reference = route.candidates[0].secret_reference
    assert reference is not None and reference.scheme == "keychain"
    assert json.loads(keychain.values[reference.name])["profile"] == "prod-sso"
    config_path = tmp_path / "agents" / "atlas" / "config.json"
    assert "prod-sso" not in config_path.read_text(encoding="utf-8")
    reopened = await Agent.open(
        "atlas", root=tmp_path, keychain=keychain, workspace=workspace_for(tmp_path)
    )
    try:
        assert reopened.model_route == route
    finally:
        await reopened.close()

    # Back to the default credential chain: the saved profile is removed.
    replacement = await _configure(
        tmp_path,
        keychain,
        _provider(f"bedrock:{model}"),
        provider_name="bedrock",
        model=model,
        api_key=None,
        base_url=endpoint,
    )
    assert replacement.candidates[0].secret_reference is None
    assert reference.name not in keychain.values

    # A reference this agent does not own still fails closed.
    document = json.loads(config_path.read_text(encoding="utf-8"))
    document["model_route"]["candidates"][0][
        "secret_reference"
    ] = "keychain:another-agent:bedrock:0123456789abcdef01234567"
    config_path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(Exception, match="model configuration"):
        await Agent.open(
            "atlas",
            root=tmp_path,
            keychain=keychain,
            workspace=workspace_for(tmp_path),
        )


async def test_a_profile_is_refused_for_providers_without_profiles(tmp_path):
    await _create_unconfigured(tmp_path)
    with pytest.raises(ValueError, match="named profile"):
        await _configure(
            tmp_path,
            _FakeKeychain(),
            _provider("openai:test-model"),
            profile="prod",
        )


async def test_model_configuration_round_trips_without_persisting_the_key(tmp_path):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    route = await _configure(tmp_path, keychain, _provider("openai:test-model"))

    config_path = tmp_path / "agents" / "atlas" / "config.json"
    persisted = config_path.read_text(encoding="utf-8")
    assert "secret-value" not in persisted
    document = json.loads(persisted)
    stored_candidate = document["model_route"]["candidates"][0]
    assert stored_candidate["profile_limits"] == {
        "context_window_tokens": 8192,
        "max_output_tokens": 1024,
    }
    assert "profile" not in stored_candidate
    assert stored_candidate["reasoning_effort"] is None
    assert route.candidates[0].secret_reference is not None
    assert route.candidates[0].secret_reference.to_uri() in persisted

    reopened = await Agent.open(
        "atlas", root=tmp_path, keychain=keychain, workspace=workspace_for(tmp_path)
    )
    try:
        assert reopened.model_route == route
        assert reopened.model_profile == route.model_profile
    finally:
        await reopened.close()


async def test_reasoning_effort_survives_reopen_and_is_checked_before_saving(tmp_path):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    route = await _configure(
        tmp_path, keychain, _provider("openai:test-model"), reasoning_effort="xhigh"
    )
    assert route.candidates[0].reasoning_effort == "xhigh"
    config_path = tmp_path / "agents" / "atlas" / "config.json"
    document = json.loads(config_path.read_text(encoding="utf-8"))
    assert document["model_route"]["candidates"][0]["reasoning_effort"] == "xhigh"

    reopened = await Agent.open(
        "atlas", root=tmp_path, keychain=keychain, workspace=workspace_for(tmp_path)
    )
    try:
        assert reopened.model_route == route
    finally:
        await reopened.close()

    before = config_path.read_bytes()
    with pytest.raises(ValueError, match="reasoning effort"):
        await _configure(
            tmp_path, keychain, _provider("openai:test-model"), reasoning_effort="ultra"
        )
    assert config_path.read_bytes() == before


def _offline_validation_reply(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path.endswith("/count_tokens"):
        return httpx.Response(200, json={"input_tokens": 10})
    if path.endswith(":countTokens"):
        return httpx.Response(200, json={"totalTokens": 10})
    if path.endswith("/messages"):
        return httpx.Response(
            200,
            json={
                "id": "msg-offline",
                "type": "message",
                "role": "assistant",
                "model": "offline",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu-offline",
                        "name": "daita_validate_tool_support",
                        "input": {},
                    }
                ],
                "stop_reason": "tool_use",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "functionCall": {
                                    "name": "daita_validate_tool_support",
                                    "args": {},
                                }
                            }
                        ],
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
        },
    )


@pytest.mark.parametrize(
    ("provider_name", "model"),
    (("anthropic", "claude-sonnet-5"), ("gemini", "gemini-3.8-flash")),
)
async def test_anthropic_and_gemini_routes_save_through_their_sdk_adapters(
    tmp_path, monkeypatch, provider_name, model
):
    sent: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return _offline_validation_reply(request)

    real_anthropic, real_gemini = anthropic.AsyncAnthropic, genai.Client
    monkeypatch.setattr(
        anthropic,
        "AsyncAnthropic",
        lambda **kwargs: real_anthropic(
            **kwargs,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        ),
    )
    monkeypatch.setattr(
        genai,
        "Client",
        lambda **kwargs: real_gemini(
            **kwargs,
            http_options=genai.types.HttpOptions(
                httpx_async_client=httpx.AsyncClient(
                    transport=httpx.MockTransport(respond)
                )
            ),
        ),
    )
    await _create_unconfigured(tmp_path)
    agent = await Agent.open(
        "atlas",
        root=tmp_path,
        keychain=_FakeKeychain(),
        workspace=workspace_for(tmp_path),
    )
    try:
        route = await agent.configure_model(
            provider=provider_name, model=model, api_key="offline-not-a-real-key"
        )
    finally:
        await agent.close()

    assert route.candidates[0].provider_id == f"{provider_name}:{model}"
    assert any(
        request.url.path.endswith(("/messages", ":generateContent")) for request in sent
    )


async def test_nondefault_call_policy_survives_reopen_and_model_replacement(tmp_path):
    from dataclasses import asdict

    from daita.config import AgentConfig
    from daita.llm.models import ModelCallPolicy

    policy = ModelCallPolicy(
        max_request_seconds=150,
        max_attempt_seconds=100,
        first_progress_timeout_seconds=50,
        progress_idle_timeout_seconds=25,
        input_count_timeout_seconds=12,
        connect_timeout_seconds=4,
        read_timeout_seconds=95,
        write_timeout_seconds=24,
        pool_timeout_seconds=3,
        cleanup_timeout_seconds=4,
    )
    keychain = _FakeKeychain()
    first_validator = _provider("openai:first-model")
    agent = await Agent.create(
        "atlas",
        root=tmp_path,
        workspace=workspace_for(tmp_path),
        config=AgentConfig(model_call_policy=policy),
        keychain=keychain,
        model_validator=first_validator,
    )
    try:
        # configure_model is the public persistence boundary. Creation-time
        # injected configuration alone is intentionally runtime-only.
        await agent.configure_model(
            provider="openai",
            model="first-model",
            api_key="secret-value",
            context_window_tokens=8192,
            max_output_tokens=1024,
        )
        assert len(first_validator.requests) == 1
        assert first_validator.requests[0].call_policy == policy
    finally:
        await agent.close()
    config_path = tmp_path / "agents" / "atlas" / "config.json"
    assert json.loads(config_path.read_text())["model_call_policy"] == asdict(policy)
    for model_name in ("replacement-model",):
        validator = _provider(f"openai:{model_name}")
        route = await _configure(tmp_path, keychain, validator, model=model_name)
        assert len(validator.requests) == 1
        assert validator.requests[0].call_policy == policy
        document = json.loads(config_path.read_text())
        assert document["model_call_policy"] == asdict(policy)
        reopened = await Agent.open(
            "atlas",
            root=tmp_path,
            keychain=keychain,
            workspace=workspace_for(tmp_path),
        )
        try:
            assert reopened.model_route == route
        finally:
            await reopened.close()


async def test_explicit_model_injection_precedes_persisted_config_without_rewrite(
    tmp_path,
):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    await _configure(tmp_path, keychain, _provider("openai:test-model"))
    config_path = tmp_path / "agents" / "atlas" / "config.json"
    before = config_path.read_bytes()
    injected = _provider("mock:injected")
    profile = ModelProfile(
        id="mock:injected",
        context_window_tokens=1_000,
        max_output_tokens=20,
        supports_tools=True,
    )

    agent = await Agent.open(
        "atlas",
        root=tmp_path,
        model=injected,
        model_profile=profile,
        workspace=workspace_for(tmp_path),
    )
    try:
        assert agent.model_profile == profile
        assert agent.model_route is None
    finally:
        await agent.close()
    assert config_path.read_bytes() == before


async def test_limits_override_retains_the_persisted_model_route(tmp_path):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    route = await _configure(
        tmp_path,
        keychain,
        _provider("openai:test-model"),
    )
    limits = LoopLimits(
        max_steps=3,
        max_total_tokens=1_234,
        max_wall_time_seconds=12.5,
    )

    reopened = await Agent.open(
        "atlas",
        root=tmp_path,
        keychain=keychain,
        limits=limits,
        workspace=workspace_for(tmp_path),
    )
    try:
        assert reopened.model_route == route
        assert reopened.model_profile == route.model_profile
        assert reopened._embedded._limits == limits
    finally:
        await reopened.close()


@pytest.mark.parametrize("content", (b"{", b"{}", b"x" * (64 * 1024 + 1)))
async def test_malformed_incomplete_or_oversized_config_fails_closed(
    tmp_path,
    content,
):
    await _create_unconfigured(tmp_path)
    path = tmp_path / "agents" / "atlas" / "config.json"
    path.write_bytes(content)

    with pytest.raises(Exception, match="model configuration"):
        await Agent.open("atlas", root=tmp_path, workspace=workspace_for(tmp_path))


async def test_symlinked_config_fails_closed(tmp_path):
    await _create_unconfigured(tmp_path)
    target = tmp_path / "outside.json"
    target.write_text("{}", encoding="utf-8")
    path = tmp_path / "agents" / "atlas" / "config.json"
    path.symlink_to(target)

    with pytest.raises(Exception, match="model configuration"):
        await Agent.open("atlas", root=tmp_path, workspace=workspace_for(tmp_path))


@pytest.mark.parametrize("mutation", ("missing_reference", "terminal_control"))
async def test_incomplete_or_terminal_unsafe_route_fails_closed(tmp_path, mutation):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    await _configure(tmp_path, keychain, _provider("openai:test-model"))
    path = tmp_path / "agents" / "atlas" / "config.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    candidate = document["model_route"]["candidates"][0]
    if mutation == "missing_reference":
        candidate["secret_reference"] = None
    else:
        candidate["provider_id"] = "openai:test\x1b[2J"
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(Exception, match="model configuration"):
        await Agent.open("atlas", root=tmp_path, workspace=workspace_for(tmp_path))


async def test_validation_requires_one_exact_tool_call_without_retries(tmp_path):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    provider = MockModelProvider(
        (
            ModelProviderError(ProviderErrorCode.TIMEOUT),
            _tool_validation_response("anthropic:claude-test"),
        ),
        provider_id="anthropic:claude-test",
    )

    with pytest.raises(ModelProviderError) as error:
        await _configure(
            tmp_path, keychain, provider, provider_name="anthropic", model="claude-test"
        )
    assert error.value.code is ProviderErrorCode.TIMEOUT
    assert len(provider.requests) == 1
    request = provider.requests[0]
    assert tuple(tool.name for tool in request.tools) == (
        "daita_validate_tool_support",
    )
    assert request.response_schema is None
    assert request.allow_parallel_tool_calls is None
    assert len(request.messages) == 1
    assert len(request.messages[0].content) == 1
    validation_prompt = request.messages[0].content[0]
    assert isinstance(validation_prompt, TextBlock)
    assert len(validation_prompt.text) <= 40


async def test_text_only_validation_cannot_persist_tool_support(tmp_path):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    text_only = MockModelProvider(
        (
            ModelResponse(
                finish_reason=FinishReason.STOP,
                text="OK",
                provider_id="openai:text-only",
            ),
        ),
        provider_id="openai:text-only",
    )

    with pytest.raises(ValueError, match="tool-call support"):
        await _configure(
            tmp_path,
            keychain,
            text_only,
            model="text-only",
            context_window_tokens=9_001,
            max_output_tokens=777,
        )

    assert keychain.values == {}
    assert not (tmp_path / "agents" / "atlas" / "config.json").exists()


async def test_manual_model_retains_explicit_limits_and_disables_parallel_tools(
    tmp_path,
):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    route = await _configure(
        tmp_path,
        keychain,
        _provider("openai:manual-profile"),
        model="manual-profile",
        context_window_tokens=32_123,
        max_output_tokens=4_321,
    )

    assert route.model_profile.context_window_tokens == 32_123
    assert route.model_profile.max_output_tokens == 4_321
    assert route.model_profile.supports_tools is True
    assert route.model_profile.supports_parallel_tools is False
    reopened = await Agent.open(
        "atlas", root=tmp_path, keychain=keychain, workspace=workspace_for(tmp_path)
    )
    try:
        assert reopened.model_profile == route.model_profile
    finally:
        await reopened.close()


async def test_reviewed_openai_suggestions_use_authoritative_profile_facts(tmp_path):
    for suggestion in ("gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"):
        profile = reviewed_model_profile(f"openai:{suggestion}")
        assert profile is not None
        assert profile.context_window_tokens == 1_050_000
        assert profile.max_output_tokens == 128_000
        assert profile.supports_tools is True
        assert profile.supports_parallel_tools is False
        assert profile.supports_reasoning is True


async def test_invalid_custom_profile_limits_require_reconfiguration(tmp_path):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    await _configure(
        tmp_path,
        keychain,
        _provider("openai:legacy-model"),
        model="legacy-model",
    )
    path = tmp_path / "agents" / "atlas" / "config.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["model_route"]["candidates"][0]["profile_limits"][
        "context_window_tokens"
    ] = 0
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(
        AgentModelConfigurationError,
        match="must be replaced",
    ):
        await Agent.open(
            "atlas", root=tmp_path, keychain=keychain, workspace=workspace_for(tmp_path)
        )


async def test_failed_validation_preserves_previous_route_and_credential(tmp_path):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    previous = await _configure(
        tmp_path,
        keychain,
        _provider("openai:old-model"),
        model="old-model",
        api_key="old-secret",
    )
    config_path = tmp_path / "agents" / "atlas" / "config.json"
    before = config_path.read_bytes()
    old_reference = previous.candidates[0].secret_reference
    assert old_reference is not None

    with pytest.raises(ModelProviderError) as caught:
        await _configure(
            tmp_path,
            keychain,
            _provider(
                "anthropic:new-model",
                ModelProviderError(ProviderErrorCode.AUTHENTICATION_ERROR),
            ),
            provider_name="anthropic",
            model="new-model",
            api_key="new-secret",
        )

    assert caught.value.code is ProviderErrorCode.AUTHENTICATION_ERROR
    assert config_path.read_bytes() == before
    assert keychain.values == {old_reference.name: "old-secret"}


@pytest.mark.parametrize(
    "outcome", ("success", "validation_failure", "write_failure", "cancel")
)
async def test_subscription_model_change_reuses_and_preserves_saved_login(
    tmp_path, monkeypatch, outcome
):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    previous = await _configure(
        tmp_path,
        keychain,
        _provider("codex:gpt-5.6-sol"),
        provider_name="codex",
        model="gpt-5.6-sol",
        api_key=None,
        context_window_tokens=None,
        max_output_tokens=None,
        subscription_credential="saved-subscription-credential",
    )
    reference = previous.candidates[0].secret_reference
    assert reference is not None
    config_path = tmp_path / "agents" / "atlas" / "config.json"
    before = config_path.read_bytes()
    keychain.events.clear()
    validator = _provider(
        "codex:gpt-5.6-terra",
        (
            ModelProviderError(ProviderErrorCode.MODEL_NOT_FOUND)
            if outcome == "validation_failure"
            else None
        ),
    )
    if outcome in {"write_failure", "cancel"}:

        def fail_commit(*_args):
            if outcome == "cancel":
                raise asyncio.CancelledError()
            raise OSError("fixture write failure")

        monkeypatch.setattr(embedded, "_write_model_configuration", fail_commit)
    if outcome == "success":
        replacement = await _configure(
            tmp_path,
            keychain,
            validator,
            provider_name="codex",
            model="gpt-5.6-terra",
            api_key=None,
            context_window_tokens=None,
            max_output_tokens=None,
        )
        assert replacement.candidates[0].secret_reference == reference
        assert "codex:gpt-5.6-terra" in config_path.read_text()
    else:
        expected_error = {
            "validation_failure": ModelProviderError,
            "write_failure": OSError,
            "cancel": asyncio.CancelledError,
        }[outcome]
        with pytest.raises(expected_error):
            await _configure(
                tmp_path,
                keychain,
                validator,
                provider_name="codex",
                model="gpt-5.6-terra",
                api_key=None,
                context_window_tokens=None,
                max_output_tokens=None,
            )
        assert config_path.read_bytes() == before
    assert len(validator.requests) == 1
    assert keychain.events == []
    assert keychain.values == {reference.name: "saved-subscription-credential"}


@pytest.mark.parametrize("previous_provider", (None, "openai"))
async def test_subscription_model_change_requires_a_matching_saved_login(
    tmp_path, previous_provider
):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    if previous_provider is not None:
        await _configure(tmp_path, keychain, _provider("openai:test-model"))
    existing_secrets = dict(keychain.values)
    validator = _provider("codex:gpt-5.6-sol")
    with pytest.raises(ValueError, match="subscription login"):
        await _configure(
            tmp_path,
            keychain,
            validator,
            provider_name="codex",
            model="gpt-5.6-sol",
            api_key=None,
            context_window_tokens=None,
            max_output_tokens=None,
        )
    assert keychain.values == existing_secrets
    assert not validator.requests


@pytest.mark.parametrize("provider_name", ("codex", "gemini"))
async def test_model_change_checks_attached_mcp_before_saving(tmp_path, provider_name):
    identity, _ = conformance_identities()
    identity.tool("lookup")["inputSchema"] = {
        "type": "object",
        "properties": {
            "query": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "limit": {"type": "integer", "exclusiveMinimum": 0},
        },
    }
    keychain = _FakeKeychain()
    agent = await Agent.create(
        "atlas",
        root=tmp_path,
        workspace=workspace_for(tmp_path),
        keychain=keychain,
        model_validator=_provider("openai:test-model"),
        mcp_client_factory=SDKMCPClientFactory(http_transport=mock_transport(identity)),
    )
    try:
        status = await agent.attach_mcp_server(
            endpoint=identity.endpoint, selections=(MCPToolSelection("lookup"),)
        )
        await agent.configure_model(
            provider="openai",
            model="test-model",
            api_key="old-secret",
            context_window_tokens=8192,
            max_output_tokens=1024,
        )
    finally:
        await agent.close()
    config_path = tmp_path / "agents" / "atlas" / "config.json"
    before = config_path.read_bytes()
    secrets_before = dict(keychain.values)
    keychain.events.clear()
    validator = _provider(f"{provider_name}:test-model")
    agent = await Agent.open(
        "atlas",
        root=tmp_path,
        workspace=workspace_for(tmp_path),
        keychain=keychain,
        model_validator=validator,
    )
    try:
        configuration = agent.configure_model(
            provider=provider_name,
            model="test-model",
            api_key=None if provider_name == "codex" else "new-secret",
            subscription_credential=(
                "subscription-secret" if provider_name == "codex" else None
            ),
            context_window_tokens=8192,
            max_output_tokens=1024,
        )
        if provider_name == "codex":
            await configuration
            assert len(validator.requests) == 1
        else:
            with pytest.raises(MCPAdmissionError, match="MCP tool"):
                await configuration
            assert config_path.read_bytes() == before
            assert keychain.values == secrets_before
            assert keychain.events == []
            assert not validator.requests
            assert (await agent.list_mcp_servers())[0].active_in_runtime
    finally:
        await agent.close()
    # Opening the retained or replacement route reconstructs tools without I/O.
    request_count = len(identity.request_methods)
    reopened = await Agent.open(
        "atlas", root=tmp_path, workspace=workspace_for(tmp_path), keychain=keychain
    )
    try:
        restored = (await reopened.list_mcp_servers())[0]
        assert restored.active_in_runtime
        assert restored.binding == status.binding
        assert len(identity.request_methods) == request_count
    finally:
        await reopened.close()


async def test_successful_replacement_deletes_old_key_only_after_config_commit(
    tmp_path,
):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    previous = await _configure(
        tmp_path,
        keychain,
        _provider("openai:old-model"),
        model="old-model",
        api_key="old-secret",
    )
    old_reference = previous.candidates[0].secret_reference
    assert old_reference is not None
    config_path = tmp_path / "agents" / "atlas" / "config.json"

    def check_committed(reference):
        if reference == old_reference:
            assert "openai:new-model" in config_path.read_text(encoding="utf-8")

    keychain.before_delete = check_committed
    replacement = await _configure(
        tmp_path,
        keychain,
        _provider("openai:new-model"),
        provider_name="openai",
        model="new-model",
        api_key="new-secret",
    )
    new_reference = replacement.candidates[0].secret_reference
    assert new_reference is not None

    assert old_reference.name not in keychain.values
    assert keychain.values == {new_reference.name: "new-secret"}
    assert keychain.events[-1] == ("delete", old_reference.name)


async def test_config_write_failure_preserves_old_route_and_removes_new_key(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    previous = await _configure(
        tmp_path,
        keychain,
        _provider("openai:old-model"),
        model="old-model",
        api_key="old-secret",
    )
    old_reference = previous.candidates[0].secret_reference
    assert old_reference is not None
    config_path = tmp_path / "agents" / "atlas" / "config.json"
    before = config_path.read_bytes()
    agent = await Agent.open(
        "atlas",
        root=tmp_path,
        keychain=keychain,
        model_validator=_provider("anthropic:new-model"),
        workspace=workspace_for(tmp_path),
    )

    def fail_write(home: Path, config) -> None:
        del home, config
        raise OSError("simulated config write failure")

    monkeypatch.setattr(embedded, "_write_model_configuration", fail_write)
    try:
        with pytest.raises(OSError, match="simulated config write failure"):
            await agent.configure_model(
                provider="anthropic",
                model="new-model",
                api_key="new-secret",
                context_window_tokens=8_192,
                max_output_tokens=1_024,
            )
    finally:
        await agent.close()

    assert config_path.read_bytes() == before
    assert keychain.values == {old_reference.name: "old-secret"}


async def test_old_credential_cleanup_failure_does_not_reverse_committed_route(
    tmp_path,
):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    previous = await _configure(
        tmp_path,
        keychain,
        _provider("openai:old-model"),
        model="old-model",
        api_key="old-secret",
    )
    old_reference = previous.candidates[0].secret_reference
    assert old_reference is not None

    def fail_old_delete(reference: SecretReference) -> None:
        if reference == old_reference:
            raise SecretResolutionError(
                "secret_provider_unavailable",
                "secret-safe cleanup failure",
            )

    keychain.before_delete = fail_old_delete
    replacement = await _configure(
        tmp_path,
        keychain,
        _provider("openai:new-model"),
        provider_name="openai",
        model="new-model",
        api_key="new-secret",
    )
    new_reference = replacement.candidates[0].secret_reference
    assert new_reference is not None
    assert keychain.values == {
        old_reference.name: "old-secret",
        new_reference.name: "new-secret",
    }

    reopened = await Agent.open(
        "atlas", root=tmp_path, keychain=keychain, workspace=workspace_for(tmp_path)
    )
    try:
        assert reopened.model_route == replacement
    finally:
        await reopened.close()


async def test_cancellation_during_post_commit_cleanup_returns_committed_route(
    tmp_path,
):
    await _create_unconfigured(tmp_path)
    entered_delete = asyncio.Event()
    never_release = asyncio.Event()

    class _CleanupBlockingKeychain(_FakeKeychain):
        def __init__(self) -> None:
            super().__init__()
            self.blocked_reference: SecretReference | None = None

        async def delete(self, reference: SecretReference) -> None:
            if reference == self.blocked_reference:
                entered_delete.set()
                await never_release.wait()
            await super().delete(reference)

    keychain = _CleanupBlockingKeychain()
    previous = await _configure(
        tmp_path,
        keychain,
        _provider("openai:old-model"),
        model="old-model",
        api_key="old-secret",
    )
    old_reference = previous.candidates[0].secret_reference
    assert old_reference is not None
    keychain.blocked_reference = old_reference
    agent = await Agent.open(
        "atlas",
        root=tmp_path,
        keychain=keychain,
        model_validator=_provider("openai:new-model"),
        workspace=workspace_for(tmp_path),
    )
    configuring = asyncio.create_task(
        agent.configure_model(
            provider="openai",
            model="new-model",
            api_key="new-secret",
            context_window_tokens=8_192,
            max_output_tokens=1_024,
        )
    )
    try:
        await entered_delete.wait()
        configuring.cancel()
        replacement = await configuring
    finally:
        await agent.close()

    reopened = await Agent.open(
        "atlas", root=tmp_path, keychain=keychain, workspace=workspace_for(tmp_path)
    )
    try:
        assert reopened.model_route == replacement
    finally:
        await reopened.close()


_ANTHROPIC: dict[str, Any] = {
    "provider_name": "anthropic",
    "model": "claude-test",
    "api_key": "anthropic-secret",
}


async def _switch(
    root: Path,
    keychain: _FakeKeychain,
    validator: MockModelProvider,
    provider: str,
    reasoning_effort: str | None = None,
) -> ModelRoute:
    """Switch to a saved connection, as picking it from the list does."""

    agent = await Agent.open(
        "atlas",
        root=root,
        keychain=keychain,
        model_validator=validator,
        workspace=workspace_for(root),
    )
    try:
        return await agent.configure_model(
            provider=provider, reasoning_effort=reasoning_effort
        )
    finally:
        await agent.close()


async def _connections(root: Path, keychain: _FakeKeychain) -> dict[str, str]:
    agent = await Agent.open(
        "atlas", root=root, keychain=keychain, workspace=workspace_for(root)
    )
    try:
        return {
            item.provider_id: "" if item.secret_reference is None else "key"
            for item in await agent.list_model_connections()
        }
    finally:
        await agent.close()


async def test_switching_away_and_back_reuses_each_saved_login_and_setting(tmp_path):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    first = await _configure(
        tmp_path, keychain, _provider("openai:test-model"), reasoning_effort="high"
    )
    await _configure(
        tmp_path, keychain, _provider("anthropic:claude-test"), **_ANTHROPIC
    )
    await _configure(
        tmp_path,
        keychain,
        _provider("ollama:local-model"),
        provider_name="ollama",
        model="local-model",
        api_key=None,
    )
    secrets = dict(keychain.values)
    assert sorted(secrets.values()) == ["anthropic-secret", "secret-value"]

    back = await _switch(tmp_path, keychain, _provider("openai:test-model"), "openai")
    assert back == first
    local = await _switch(tmp_path, keychain, _provider("ollama:local-model"), "ollama")
    assert local.candidates[0].profile.context_window_tokens == 8_192

    assert keychain.values == secrets
    assert await _connections(tmp_path, keychain) == {
        "ollama:local-model": "",
        "openai:test-model": "key",
        "anthropic:claude-test": "key",
    }


async def test_another_model_of_a_saved_provider_needs_no_key(tmp_path):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    first = await _configure(tmp_path, keychain, _provider("openai:test-model"))
    await _configure(
        tmp_path, keychain, _provider("anthropic:claude-test"), **_ANTHROPIC
    )
    second = await _configure(
        tmp_path, keychain, _provider("openai:other"), model="other", api_key=None
    )
    assert second.candidates[0].secret_reference == first.candidates[0].secret_reference
    # One connection per provider: the latest model replaced the earlier one.
    assert set(await _connections(tmp_path, keychain)) == {
        "openai:other",
        "anthropic:claude-test",
    }


async def test_switching_back_to_bedrock_keeps_its_saved_profile(tmp_path):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    model = "us.anthropic.claude-sonnet-4-6"
    first = await _configure(
        tmp_path,
        keychain,
        _provider(f"bedrock:{model}"),
        provider_name="bedrock",
        model=model,
        api_key=None,
        base_url="https://bedrock-runtime.us-east-1.amazonaws.com",
        profile="prod-sso",
    )
    await _configure(tmp_path, keychain, _provider("openai:test-model"))
    back = await _switch(tmp_path, keychain, _provider(f"bedrock:{model}"), "bedrock")
    assert back == first


async def test_a_saved_connection_changes_only_its_reasoning_level(tmp_path):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    (first,) = (
        await _configure(tmp_path, keychain, _provider("openai:test-model"))
    ).candidates

    async def level(value: str) -> ModelRouteCandidate:
        route = await _switch(
            tmp_path, keychain, _provider("openai:test-model"), "openai", value
        )
        return route.candidates[0]

    assert await level("high") == replace(first, reasoning_effort="high")
    before = await _connections(tmp_path, keychain), dict(keychain.values)
    with pytest.raises(ValueError):
        await level("not-a-level")
    assert (await _connections(tmp_path, keychain), keychain.values) == before
    assert await level("default") == first


async def test_a_saved_key_is_never_sent_to_another_address(tmp_path):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    first = await _configure(
        tmp_path,
        keychain,
        _provider("corp:test-model"),
        provider_name="corp",
        base_url="https://models.corp.test/v1",
    )
    config_path = tmp_path / "agents" / "atlas" / "config.json"
    before, secrets = config_path.read_bytes(), dict(keychain.values)
    validator = _provider("corp:test-model")
    with pytest.raises(ValueError, match="address"):
        await _configure(
            tmp_path,
            keychain,
            validator,
            provider_name="corp",
            api_key=None,
            base_url="https://elsewhere.test/v1",
        )
    assert not validator.requests
    assert config_path.read_bytes() == before
    assert keychain.values == secrets

    moved = await _configure(
        tmp_path,
        keychain,
        validator,
        provider_name="corp",
        api_key="new-secret",
        base_url="https://elsewhere.test/v1",
    )
    assert moved != first
    assert list(keychain.values.values()) == ["new-secret"]


@pytest.mark.parametrize(
    ("stage", "new_key"),
    (
        ("store_key", True),
        ("check", True),
        ("check", False),
        ("write", True),
        ("write", False),
        ("cancelled", True),
        ("cancelled", False),
    ),
)
async def test_a_failed_switch_leaves_the_model_connections_and_keys_as_they_were(
    tmp_path, monkeypatch, stage, new_key
):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    await _configure(tmp_path, keychain, _provider("openai:test-model"))
    current = await _configure(
        tmp_path, keychain, _provider("anthropic:claude-test"), **_ANTHROPIC
    )
    config_path = tmp_path / "agents" / "atlas" / "config.json"
    before, secrets = config_path.read_bytes(), dict(keychain.values)
    validator = _provider(
        "openai:test-model",
        (
            ModelProviderError(ProviderErrorCode.AUTHENTICATION_ERROR)
            if stage == "check"
            else None
        ),
    )

    async def refuse_set(reference: SecretReference, value: str) -> None:
        raise SecretResolutionError("secret_provider_unavailable", "keychain locked")

    def fail_write(*_args: object) -> None:
        if stage == "cancelled":
            raise asyncio.CancelledError()
        raise OSError("disk full")

    with monkeypatch.context() as patched:
        if stage == "store_key":
            patched.setattr(keychain, "set", refuse_set)
        if stage in {"write", "cancelled"}:
            patched.setattr(embedded, "_write_model_configuration", fail_write)
        with pytest.raises(
            (ModelProviderError, SecretResolutionError, OSError, asyncio.CancelledError)
        ):
            if new_key:
                await _configure(tmp_path, keychain, validator, api_key="replacement")
            else:
                await _switch(tmp_path, keychain, validator, "openai")

    assert config_path.read_bytes() == before
    assert keychain.values == secrets
    reopened = await Agent.open(
        "atlas", root=tmp_path, keychain=keychain, workspace=workspace_for(tmp_path)
    )
    try:
        assert reopened.model_route == current
    finally:
        await reopened.close()


async def test_a_new_key_keeps_the_saved_model_and_replaces_only_that_key(tmp_path):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    first = await _configure(
        tmp_path, keychain, _provider("openai:test-model"), reasoning_effort="low"
    )
    await _configure(
        tmp_path, keychain, _provider("anthropic:claude-test"), **_ANTHROPIC
    )
    agent = await Agent.open(
        "atlas",
        root=tmp_path,
        keychain=keychain,
        model_validator=_provider("openai:test-model"),
        workspace=workspace_for(tmp_path),
    )
    try:
        with pytest.raises(ValueError):
            await agent.configure_model(provider="openai", max_output_tokens=512)
        route = await agent.configure_model(provider="openai", api_key="fresh-secret")
    finally:
        await agent.close()
    assert route.candidates[0].reasoning_effort == "low"
    assert route.candidates[0].profile == first.candidates[0].profile
    assert sorted(keychain.values.values()) == ["anthropic-secret", "fresh-secret"]


async def test_disconnect_removes_one_connection_and_its_key(tmp_path):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    await _configure(tmp_path, keychain, _provider("openai:test-model"))
    await _configure(
        tmp_path, keychain, _provider("anthropic:claude-test"), **_ANTHROPIC
    )
    agent = await Agent.open(
        "atlas",
        root=tmp_path,
        keychain=keychain,
        model_validator=_provider("openai:test-model"),
        workspace=workspace_for(tmp_path),
    )
    try:
        with pytest.raises(ValueError):
            await agent.disconnect_model(provider="anthropic")
        with pytest.raises(ValueError):
            await agent.disconnect_model(provider="gemini")
        assert len(keychain.values) == 2

        def refuse(_reference: SecretReference) -> None:
            raise SecretResolutionError("secret_provider_unavailable", "locked")

        # The connection stays listed until its key is really gone.
        keychain.before_delete = refuse
        with pytest.raises(SecretResolutionError):
            await agent.disconnect_model(provider="openai")
        assert len(await agent.list_model_connections()) == 2
        keychain.before_delete = None

        await agent.disconnect_model(provider="openai")
        assert list(keychain.values.values()) == ["anthropic-secret"]
        assert [i.provider_id for i in await agent.list_model_connections()] == [
            "anthropic:claude-test"
        ]
        with pytest.raises(ValueError):
            await agent.configure_model(provider="openai")
    finally:
        await agent.close()


async def test_only_the_model_in_use_cannot_be_disconnected(tmp_path):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    await _configure(tmp_path, keychain, _provider("openai:test-model"))
    agent = await Agent.open(
        "atlas",
        root=tmp_path,
        keychain=keychain,
        model_validator=_provider("anthropic:claude-test"),
        workspace=workspace_for(tmp_path),
    )
    try:
        await agent.configure_model(
            provider="anthropic",
            model="claude-test",
            api_key="anthropic-secret",
            context_window_tokens=8_192,
            max_output_tokens=1_024,
        )
        with pytest.raises(ValueError):
            await agent.disconnect_model(provider="anthropic")
        await agent.disconnect_model(provider="openai")
    finally:
        await agent.close()
    assert list(keychain.values.values()) == ["anthropic-secret"]


async def test_an_unusable_saved_connection_is_kept_without_blocking_the_agent(
    tmp_path,
):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    await _configure(tmp_path, keychain, _provider("openai:test-model"))
    current = await _configure(
        tmp_path, keychain, _provider("anthropic:claude-test"), **_ANTHROPIC
    )
    config_path = tmp_path / "agents" / "atlas" / "config.json"
    document = json.loads(config_path.read_text())
    (entry,) = [
        item
        for item in document["connections"]
        if item["provider_id"] == "openai:test-model"
    ]
    # A reviewed model a later release no longer knows.
    entry["profile_limits"] = None
    config_path.write_text(json.dumps(document))

    assert set(await _connections(tmp_path, keychain)) == {"anthropic:claude-test"}
    route = await _switch(
        tmp_path, keychain, _provider("anthropic:claude-test"), "anthropic"
    )
    assert route == current
    assert entry in json.loads(config_path.read_text())["connections"]
    assert len(keychain.values) == 2

    # Replacing it cleans up the key it held.
    await _configure(
        tmp_path, keychain, _provider("openai:test-model"), api_key="new-secret"
    )
    assert sorted(keychain.values.values()) == ["anthropic-secret", "new-secret"]


async def test_replacing_an_unreadable_current_model_keeps_the_other_logins(tmp_path):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    await _configure(tmp_path, keychain, _provider("openai:test-model"))
    await _configure(
        tmp_path, keychain, _provider("anthropic:claude-test"), **_ANTHROPIC
    )
    config_path = tmp_path / "agents" / "atlas" / "config.json"
    document = json.loads(config_path.read_text())
    document["model_route"]["candidates"][0]["profile_limits"] = None
    config_path.write_text(json.dumps(document))

    recovery = await Agent.open(
        "atlas",
        root=tmp_path,
        config=AgentConfig(),
        keychain=keychain,
        model_validator=_provider("openai:test-model"),
        workspace=workspace_for(tmp_path),
    )
    try:
        route = await recovery.configure_model(provider="openai")
    finally:
        await recovery.close()
    assert route.candidates[0].provider_id == "openai:test-model"
    assert len(await _connections(tmp_path, keychain)) == 2


async def test_an_agent_with_its_own_configuration_reopens_to_use_a_saved_model(
    tmp_path,
):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    await _configure(
        tmp_path,
        keychain,
        _provider("openai:old-model"),
        model="old-model",
    )
    agent = await Agent.open(
        "atlas",
        root=tmp_path,
        config=AgentConfig(),
        keychain=keychain,
        model_validator=_provider("anthropic:new-model"),
        workspace=workspace_for(tmp_path),
    )
    try:
        await agent.configure_model(
            provider="anthropic",
            model="new-model",
            api_key="new-secret",
            context_window_tokens=32_000,
            max_output_tokens=2_000,
        )
        assert agent.model_reopen_required
        with pytest.raises(AgentNotConfiguredError):
            await agent.run("Do not use the stale provider")
    finally:
        await agent.close()


async def test_persisted_model_reference_must_belong_to_current_agent_and_provider(
    tmp_path,
):
    keychain = _FakeKeychain()
    references: dict[str, SecretReference] = {}
    for name, model in (("alpha", "alpha-model"), ("beta", "beta-model")):
        await _create_unconfigured(tmp_path, name)
        agent = await Agent.open(
            name,
            root=tmp_path,
            keychain=keychain,
            model_validator=_provider(f"openai:{model}"),
            workspace=workspace_for(tmp_path),
        )
        try:
            route = await agent.configure_model(
                provider="openai",
                model=model,
                api_key=f"{name}-secret",
                context_window_tokens=8_192,
                max_output_tokens=1_024,
            )
            reference = route.candidates[0].secret_reference
            assert reference is not None
            references[name] = reference
        finally:
            await agent.close()

    beta_path = tmp_path / "agents" / "beta" / "config.json"
    document = json.loads(beta_path.read_text(encoding="utf-8"))
    document["model_route"]["candidates"][0]["secret_reference"] = references[
        "alpha"
    ].to_uri()
    beta_path.write_text(json.dumps(document), encoding="utf-8")
    before_events = tuple(keychain.events)

    with pytest.raises(Exception, match="model configuration"):
        await Agent.open(
            "beta", root=tmp_path, keychain=keychain, workspace=workspace_for(tmp_path)
        )

    assert tuple(keychain.events) == before_events
    assert keychain.values[references["alpha"].name] == "alpha-secret"
    assert keychain.values[references["beta"].name] == "beta-secret"


async def test_keychain_set_delete_use_bounded_daita_service_and_account():
    client = _FakeKeyringClient()
    keychain = KeychainSecretProvider(client=client)
    reference = SecretReference.keychain("agent-123:openai:credential-456")

    await keychain.set(reference, "not-printed")
    assert await keychain.resolve(reference) == "not-printed"
    await keychain.delete(reference)

    assert client.calls == [
        ("set", "daita", reference.name, "not-printed"),
        ("get", "daita", reference.name, None),
        ("delete", "daita", reference.name, None),
    ]
    assert len(reference.name) <= 256


async def test_credential_session_reuses_and_invalidates_native_secrets():
    keychain = _FakeKeychain()
    session = CredentialSession(keychain)
    reference = SecretReference.keychain("agent:postgresql:credential")

    await session.set(reference, "first-secret")
    assert await session.resolve(reference) == "first-secret"
    assert await session.resolve(reference) == "first-secret"

    await session.delete(reference)
    keychain.values[reference.name] = "replacement-secret"
    assert await session.resolve(reference) == "replacement-secret"

    await session.close()
    with pytest.raises(SecretResolutionError, match="credential session is closed"):
        await session.resolve(reference)


async def test_credential_session_reads_env_references_afresh_without_caching(
    monkeypatch: pytest.MonkeyPatch,
):
    keychain = _FakeKeychain()
    session = CredentialSession(keychain)
    reference = SecretReference.environment("DAITA_TEST_SESSION_SECRET")

    monkeypatch.setenv(reference.name, "first-value")
    assert await session.resolve(reference) == "first-value"
    monkeypatch.setenv(reference.name, "rotated-value")
    assert await session.resolve(reference) == "rotated-value"
    monkeypatch.delenv(reference.name)
    with pytest.raises(SecretResolutionError):
        await session.resolve(reference)
    with pytest.raises(SecretResolutionError):
        await session.set(reference, "value")
    assert keychain.events == []
    await session.close()


async def test_credential_session_coalesces_concurrent_native_reads():
    entered = asyncio.Event()
    release = asyncio.Event()

    class _BlockingKeychain(_FakeKeychain):
        def __init__(self) -> None:
            super().__init__()
            self.resolve_calls = 0

        async def resolve(self, reference: SecretReference) -> str:
            self.resolve_calls += 1
            entered.set()
            await release.wait()
            return await super().resolve(reference)

    keychain = _BlockingKeychain()
    reference = SecretReference.keychain("agent:postgresql:shared")
    keychain.values[reference.name] = "one-secret"
    session = CredentialSession(keychain)

    first = asyncio.create_task(session.resolve(reference))
    await entered.wait()
    second = asyncio.create_task(session.resolve(reference))
    await asyncio.sleep(0)
    assert keychain.resolve_calls == 1

    release.set()
    assert await asyncio.gather(first, second) == ["one-secret", "one-secret"]
    assert keychain.resolve_calls == 1
    await session.close()


def test_default_provider_cannot_bypass_a_credential_session():
    session = CredentialSession(_FakeKeychain())

    provider = default_secret_provider(session)

    assert provider.providers[0] is session
    assert len(provider.providers) == 2
    assert isinstance(provider.providers[1], EnvironmentSecretProvider)
    assert not any(
        isinstance(candidate, KeychainSecretProvider)
        for candidate in provider.providers[1:]
    )


async def test_missing_keyring_uses_the_application_repair_guidance():
    keychain = KeychainSecretProvider()
    reference = SecretReference.keychain("agent:openai:test")
    real_import = __import__

    def missing_keyring(name, *args, **kwargs):
        if name == "keyring":
            raise ImportError
        return real_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=missing_keyring):
        with pytest.raises(ImportError, match="pipx reinstall daita-agents"):
            await keychain.set(reference, "secret")


async def test_missing_configured_credential_is_normalized_as_authentication():
    profile = ModelProfile(
        id="openai:test-model",
        context_window_tokens=1_000,
        max_output_tokens=20,
    )
    route = ModelRoute(
        (
            ModelRouteCandidate(
                provider_id=profile.id,
                profile=profile,
                secret_reference=SecretReference.keychain("missing-key"),
            ),
        ),
        RetryPolicy(max_attempts_per_candidate=1, max_total_attempts=1),
    )
    provider = create_model_route_provider(
        route,
        secret_provider=EmptySecretProvider(),
    )
    request = ModelRequest(
        messages=(
            CanonicalMessage(
                role=MessageRole.USER,
                content=(TextBlock("hello"),),
            ),
        )
    )

    with pytest.raises(ModelProviderError) as caught:
        await provider.generate(request)

    assert caught.value.code is ProviderErrorCode.AUTHENTICATION_ERROR
    assert "missing-key" not in str(caught.value)


def test_lazy_model_route_exposes_pricing_without_resolving_credential():
    class _CountingSecrets(EmptySecretProvider):
        def __init__(self) -> None:
            self.calls = 0

        async def resolve(self, reference: SecretReference) -> str:
            del reference
            self.calls += 1
            return "not-read-by-pricing-preflight"

    profile = reviewed_model_profile("openai:gpt-5.6-sol")
    assert profile is not None
    route = ModelRoute(
        (
            ModelRouteCandidate(
                provider_id=profile.id,
                profile=profile,
                secret_reference=SecretReference.keychain("hidden-reference"),
            ),
        ),
        RetryPolicy(max_attempts_per_candidate=3, backoff_seconds=0),
    )
    secrets = _CountingSecrets()
    provider = create_model_route_provider(route, secret_provider=secrets)
    request = ModelRequest(
        messages=(
            CanonicalMessage(
                role=MessageRole.USER,
                content=(TextBlock("hello"),),
            ),
        )
    )

    assert provider_has_complete_pricing(provider, request) is True
    assert secrets.calls == 0


@pytest.mark.parametrize(
    ("secret_code", "provider_code", "resolve_calls"),
    (
        (
            "secret_not_found",
            ProviderErrorCode.AUTHENTICATION_ERROR,
            1,
        ),
        (
            "secret_provider_unavailable",
            ProviderErrorCode.PROVIDER_UNAVAILABLE,
            2,
        ),
        (
            "secret_provider_invalid_response",
            ProviderErrorCode.CONFIGURATION_ERROR,
            1,
        ),
    ),
)
async def test_secret_failures_keep_distinct_routing_classification(
    secret_code,
    provider_code,
    resolve_calls,
):
    class _FailingSecrets(EmptySecretProvider):
        def __init__(self) -> None:
            self.calls = 0

        async def resolve(self, reference: SecretReference) -> str:
            del reference
            self.calls += 1
            raise SecretResolutionError(secret_code, "secret-safe failure")

    secrets = _FailingSecrets()
    profile = ModelProfile(
        id="openai:test-model",
        context_window_tokens=1_000,
        max_output_tokens=20,
    )
    route = ModelRoute(
        (
            ModelRouteCandidate(
                provider_id=profile.id,
                profile=profile,
                secret_reference=SecretReference.keychain("hidden-reference"),
            ),
        ),
        RetryPolicy(max_attempts_per_candidate=2, backoff_seconds=0),
    )
    provider = create_model_route_provider(route, secret_provider=secrets)
    request = ModelRequest(
        messages=(
            CanonicalMessage(
                role=MessageRole.USER,
                content=(TextBlock("hello"),),
            ),
        )
    )

    with pytest.raises(ModelProviderError) as caught:
        await provider.generate(request)

    assert caught.value.code is provider_code
    assert secrets.calls == resolve_calls
    assert "hidden-reference" not in str(caught.value)


def test_package_and_terminal_import_keep_default_integrations_lazy():
    script = """
import builtins
import sys

blocked = {
    "anthropic",
    "asyncpg",
    "google",
    "keyring",
    "openai",
    "prompt_toolkit",
    "sqlglot",
    "textual",
}
original = builtins.__import__

def guarded(name, *args, **kwargs):
    level = kwargs.get("level", args[3] if len(args) >= 4 else 0)
    if level == 0 and name.split(".")[0] in blocked:
        raise AssertionError(f"eager integration import: {name}")
    return original(name, *args, **kwargs)

builtins.__import__ = guarded
import daita
import daita.terminal
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr


async def test_custom_provider_requires_an_explicit_base_url_before_key_storage(
    tmp_path,
):
    await _create_unconfigured(tmp_path)
    keychain = _FakeKeychain()
    agent = await Agent.open(
        "atlas",
        root=tmp_path,
        keychain=keychain,
        model_validator=_provider("custom:test-model"),
        workspace=workspace_for(tmp_path),
    )
    try:
        with pytest.raises(ValueError, match="base URL"):
            await agent.configure_model(
                provider="custom",
                model="test-model",
                api_key="secret",
            )
    finally:
        await agent.close()
    assert keychain.events == []


async def test_cancelled_close_keeps_writer_lock_until_admitted_configuration_finishes(
    tmp_path,
):
    await _create_unconfigured(tmp_path)
    entered_set = asyncio.Event()
    release_set = asyncio.Event()

    class _BlockingKeychain(_FakeKeychain):
        async def set(self, reference: SecretReference, value: str) -> None:
            entered_set.set()
            await release_set.wait()
            await super().set(reference, value)

    keychain = _BlockingKeychain()
    agent = await Agent.open(
        "atlas",
        root=tmp_path,
        keychain=keychain,
        model_validator=_provider("openai:replacement"),
        workspace=workspace_for(tmp_path),
    )
    configure = asyncio.create_task(
        agent.configure_model(
            provider="openai",
            model="replacement",
            api_key="replacement-secret",
            context_window_tokens=8_192,
            max_output_tokens=1_024,
        )
    )
    await entered_set.wait()
    closing = asyncio.create_task(agent.close())
    await asyncio.sleep(0)
    closing.cancel()
    await asyncio.sleep(0)

    with pytest.raises(HostActiveError):
        await Agent.open(
            "atlas", root=tmp_path, keychain=keychain, workspace=workspace_for(tmp_path)
        )

    release_set.set()
    route = await configure
    with pytest.raises(asyncio.CancelledError):
        await closing

    reopened = await Agent.open(
        "atlas", root=tmp_path, keychain=keychain, workspace=workspace_for(tmp_path)
    )
    try:
        assert reopened.model_route == route
    finally:
        await reopened.close()
