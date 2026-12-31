from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Mapping
from dataclasses import replace
from typing import cast

import openai
import pytest

import daita.llm.providers.codex as codex_provider
import daita.llm.providers.subscription_cli.process as subscription_process
import daita.llm.subscription_auth as subscription_auth
from daita import Agent
from daita.llm.errors import (
    ModelProviderError,
    ProviderErrorCode,
    ProviderFailurePhase,
)
from daita.llm.factory import create_llm_provider
from daita.llm.models import (
    CanonicalMessage,
    FinishReason,
    MessageRole,
    ModelCallPolicy,
    ModelRequest,
    ModelResponse,
    TextBlock,
    ToolCall,
    ToolDefinition,
)
from daita.llm.pricing import CostEstimateStatus
from daita.llm.providers import (
    ClaudeCodeSubscriptionProvider,
    CodexSubscriptionProvider,
)
from daita.llm.providers.mock import MockModelProvider
from daita.llm.routing import ModelRouter, RetryPolicy
from daita.llm.subscription_auth import (
    CodexDevicePrompt,
    CodexOAuthCredential,
    login_codex_subscription,
)
from daita.security import SecretReference
from tests.llm._routing_support import registration
from tests.llm._subscription_support import _credential, _jwt
from tests.support.workspace import workspace_for


def _request() -> ModelRequest:
    return ModelRequest(
        messages=(
            CanonicalMessage(
                role=MessageRole.SYSTEM,
                content=(TextBlock("Keep answers grounded."),),
            ),
            CanonicalMessage(
                role=MessageRole.USER,
                content=(TextBlock("Inspect the admitted source."),),
            ),
        ),
        tools=(
            ToolDefinition(
                name="catalog_describe",
                description="Inspect the admitted catalog schema",
                input_schema={
                    "type": "object",
                    "properties": {"source_id": {"type": "string"}},
                    "required": ["source_id"],
                    "additionalProperties": False,
                },
            ),
        ),
        allow_parallel_tool_calls=False,
    )


class _Stream:
    async def close(self) -> None:
        pass

    def __init__(self, events: list[dict[str, object]]) -> None:
        self._events = events

    def __aiter__(self):
        return self

    async def __anext__(self) -> dict[str, object]:
        if not self._events:
            raise StopAsyncIteration
        return self._events.pop(0)


class _Responses:
    def __init__(self) -> None:
        self.arguments: dict[str, object] | None = None
        self.tool_name = "catalog_describe"
        self.tool_arguments = '{"source_id":"source-1"}'

    async def create(self, **kwargs: object) -> _Stream:
        self.arguments = kwargs
        response: dict[str, object] = {
            "id": "response-1",
            "model": "gpt-test",
            "output": [],
            "service_tier": None,
            "status": "completed",
            "usage": {
                "input_tokens": 30,
                "input_tokens_details": {
                    "cached_tokens": 10,
                    "cache_write_tokens": 0,
                },
                "output_tokens": 8,
                "output_tokens_details": {"reasoning_tokens": 2},
            },
        }
        return _Stream(
            [
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "type": "function_call",
                        "call_id": "provider-call-1",
                        "name": self.tool_name,
                    },
                },
                {
                    "type": "response.function_call_arguments.delta",
                    "output_index": 0,
                    "delta": self.tool_arguments,
                },
                {
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": {
                        "type": "function_call",
                        "call_id": "provider-call-1",
                        "name": self.tool_name,
                        "arguments": self.tool_arguments,
                    },
                },
                {"type": "response.completed", "response": response},
            ]
        )


class _Client:
    def __init__(self) -> None:
        self.responses = _Responses()
        self.close_calls = 0

    async def close(self) -> None:
        self.close_calls += 1


class _HangingResponses:
    async def create(self, **kwargs: object) -> object:
        del kwargs
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


class _HangingClient:
    def __init__(self) -> None:
        self.responses = _HangingResponses()

    async def close(self) -> None:
        return None


class _EmptyResponses:
    async def create(self, **kwargs: object) -> _Stream:
        del kwargs
        return _Stream([])


class _EmptyClient:
    def __init__(self) -> None:
        self.responses = _EmptyResponses()

    async def close(self) -> None:
        return None


async def test_codex_subscription_uses_direct_responses_and_daita_tool_loop():
    client = _Client()
    provider = CodexSubscriptionProvider(
        "gpt-test",
        credential=_credential().to_secret(),
        max_output_tokens=2_048,
        client=client,
    )

    request = _request()
    schema = {
        "type": "object",
        "properties": {
            "source_id": {"type": ["string", "null"]},
            "limit": {
                "anyOf": [
                    {"type": "integer", "exclusiveMinimum": 0},
                    {"type": "null"},
                ]
            },
        },
        "additionalProperties": False,
    }
    request = replace(request, tools=(replace(request.tools[0], input_schema=schema),))
    response = await provider.generate(request)

    assert response.finish_reason is FinishReason.TOOL_CALLS
    assert response.provider_id == "codex:gpt-test"
    assert response.provider_response_id == "response-1"
    assert response.tool_calls[0].name == "catalog_describe"
    assert dict(response.tool_calls[0].arguments) == {"source_id": "source-1"}
    metadata = dict(response.provider_metadata)
    attempt = metadata.pop("attempt_diagnostic")
    assert isinstance(attempt, Mapping) and attempt["terminal_observed"] is True
    assert metadata == {
        "auth_mode": "subscription",
        "transport": "chatgpt_responses",
    }
    assert response.usage.cost_estimate.status is CostEstimateStatus.UNAVAILABLE

    arguments = client.responses.arguments
    assert arguments is not None
    assert arguments["stream"] is True
    assert arguments["instructions"] == "Keep answers grounded."
    assert arguments["input"] == [
        {"role": "user", "content": "Inspect the admitted source."}
    ]
    assert "service_tier" not in arguments
    assert "max_output_tokens" not in arguments
    assert arguments["tool_choice"] == "auto"
    assert arguments["parallel_tool_calls"] is False
    assert arguments["tools"] == [
        {
            "type": "function",
            "name": "catalog_describe",
            "description": "Inspect the admitted catalog schema",
            "parameters": schema,
            "strict": False,
        }
    ]


async def test_codex_keeps_a_machine_run_start_instruction_as_input():
    client = _Client()
    provider = CodexSubscriptionProvider(
        "gpt-test",
        credential=_credential().to_secret(),
        max_output_tokens=2_048,
        client=client,
    )
    # Machine runs (graph tasks, routines, job events) start with a system
    # instruction and no user message; the surface rejects an empty input.
    request = replace(
        _request(),
        messages=(
            _request().messages[0],
            CanonicalMessage(
                role=MessageRole.SYSTEM,
                content=(TextBlock("Machine-originated bounded run."),),
            ),
        ),
    )
    await provider.generate(request)

    arguments = client.responses.arguments
    assert arguments is not None
    assert arguments["instructions"] == "Keep answers grounded."
    assert arguments["input"] == [
        {"role": "developer", "content": "Machine-originated bounded run."}
    ]


async def test_codex_keys_its_prompt_cache_by_session_header():
    client = _Client()
    provider = CodexSubscriptionProvider(
        "gpt-test",
        credential=_credential().to_secret(),
        max_output_tokens=2_048,
        client=client,
    )
    await provider.generate(_request())

    arguments = client.responses.arguments
    assert arguments is not None
    key = arguments["prompt_cache_key"]
    assert isinstance(key, str) and key.startswith("daita-")
    # The surface caches by session header; the key alone caches nothing.
    assert arguments["extra_headers"] == {"session_id": key}


def test_codex_default_client_uses_bounded_transport_without_sdk_retries(monkeypatch):
    captured: dict[str, object] = {}
    client = _Client()

    def construct(**kwargs: object) -> _Client:
        captured.update(kwargs)
        return client

    monkeypatch.setattr(openai, "AsyncOpenAI", construct)
    provider = CodexSubscriptionProvider(
        "gpt-test",
        credential=_credential().to_secret(),
    )

    assert provider.client is client
    timeout = captured["timeout"]
    assert isinstance(timeout, openai.Timeout)
    assert timeout.connect == 5.0
    assert timeout.read == ModelCallPolicy().read_timeout_seconds
    assert timeout.write == 30.0
    assert timeout.pool == 5.0
    assert captured["max_retries"] == 0


async def test_codex_closes_only_its_internally_created_client(monkeypatch):
    client = _Client()
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **_kwargs: client)
    provider = CodexSubscriptionProvider(
        "gpt-test",
        credential=_credential().to_secret(),
    )
    assert provider.client is client

    await provider.close()
    await provider.close()

    assert client.close_calls == 1
    with pytest.raises(RuntimeError, match="closed"):
        _ = provider.client


async def test_codex_refresh_closes_the_replaced_internal_client(monkeypatch):
    original = _credential(expired=True)
    refreshed = _credential()
    clients = [_Client(), _Client()]
    created = iter(clients)
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **_kwargs: next(created))

    async def refresh(value: CodexOAuthCredential) -> CodexOAuthCredential:
        assert value == original
        return refreshed

    monkeypatch.setattr(codex_provider, "refresh_codex_subscription", refresh)
    provider = CodexSubscriptionProvider(
        "gpt-test",
        credential=original.to_secret(),
    )
    assert provider.client is clients[0]

    from daita.llm._lifecycle import AttemptLifecycle

    async with AttemptLifecycle(provider._native_owner, _request()) as attempt:
        await provider._ensure_current_credential(attempt)

    assert clients[0].close_calls == 1
    assert provider.client is clients[1]
    await provider.close()
    assert clients[1].close_calls == 1


async def test_codex_total_attempt_timeout_is_normalized(monkeypatch):
    provider = CodexSubscriptionProvider(
        "gpt-test",
        credential=_credential().to_secret(),
        client=_HangingClient(),
    )

    with pytest.raises(ModelProviderError) as caught:
        await asyncio.wait_for(
            provider.generate(
                replace(
                    _request(),
                    call_policy=ModelCallPolicy(
                        max_attempt_seconds=0.01,
                        first_progress_timeout_seconds=0.01,
                        progress_idle_timeout_seconds=0.01,
                        cleanup_timeout_seconds=0.1,
                    ),
                )
            ),
            timeout=0.5,
        )

    assert caught.value.code is ProviderErrorCode.TIMEOUT
    assert caught.value.provider_id == "codex:gpt-test"


async def test_codex_empty_stream_retains_bounded_terminal_diagnostic():
    provider = CodexSubscriptionProvider(
        "gpt-test",
        credential=_credential().to_secret(),
        client=_EmptyClient(),
    )

    with pytest.raises(ModelProviderError) as caught:
        await provider.generate(_request())

    assert caught.value.code is ProviderErrorCode.MALFORMED_RESPONSE
    assert caught.value.provider_id == "codex:gpt-test"
    assert caught.value.diagnostic is not None
    assert caught.value.diagnostic.phase is ProviderFailurePhase.STREAM_TERMINAL
    assert caught.value.diagnostic.code == "terminal_completion_missing"
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


async def test_codex_refresh_is_persisted_before_using_rotated_token(monkeypatch):
    original = _credential(expired=True)
    refreshed = _credential()
    persisted: list[str] = []

    async def refresh(value: CodexOAuthCredential) -> CodexOAuthCredential:
        assert value == original
        return refreshed

    async def persist(value: str) -> None:
        persisted.append(value)

    monkeypatch.setattr(codex_provider, "refresh_codex_subscription", refresh)
    provider = CodexSubscriptionProvider(
        "gpt-test",
        credential=original.to_secret(),
        credential_updater=persist,
        client=_Client(),
    )

    await provider.generate(_request())

    assert persisted == [refreshed.to_secret()]


async def test_two_models_on_one_codex_login_refresh_it_once(monkeypatch):
    original, refreshed = _credential(expired=True), _credential()
    used: list[CodexOAuthCredential] = []
    persisted: list[str] = []

    async def refresh(value: CodexOAuthCredential) -> CodexOAuthCredential:
        # A refresh token works once: a second use would end the login.
        assert not used
        used.append(value)
        await asyncio.sleep(0)
        return refreshed

    async def persist(value: str) -> None:
        persisted.append(value)

    monkeypatch.setattr(codex_provider, "refresh_codex_subscription", refresh)
    first, second, later = (
        CodexSubscriptionProvider(
            model,
            credential=original.to_secret(),
            credential_updater=persist,
            client=_Client(),
        )
        for model in ("gpt-first", "gpt-second", "gpt-later")
    )

    await asyncio.gather(first.generate(_request()), second.generate(_request()))
    await later.generate(_request())

    assert persisted == [refreshed.to_secret()]


async def test_claude_subscription_remains_an_official_client_transport(monkeypatch):
    monkeypatch.setenv("HOME", "/safe/home")
    monkeypatch.setenv("HTTPS_PROXY", "https://proxy.invalid")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/safe/claude")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "api-billing-must-not-win")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-secret")
    monkeypatch.setenv("POSTGRES_PASSWORD", "unrelated-secret")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "unmanaged-oauth-secret")
    commands = []

    async def run(command):
        commands.append(command)
        return subscription_process._CompletedCommand(
            0,
            json.dumps(
                {
                    "type": "result",
                    "subtype": "success",
                    "is_error": False,
                    "session_id": "claude-session-1",
                    "structured_output": {
                        "kind": "tool_calls",
                        "text": "",
                        "tool_calls": [
                            {
                                "name": "catalog_describe",
                                "arguments": {"source_id": "source-1"},
                            }
                        ],
                    },
                    "usage": {"input_tokens": 20, "output_tokens": 5},
                }
            ).encode(),
            b"",
        )

    provider = ClaudeCodeSubscriptionProvider("sonnet", runner=run)

    response = await provider.generate(_request())

    assert response.provider_id == "claude-code:sonnet"
    assert response.finish_reason is FinishReason.TOOL_CALLS
    assert response.tool_calls[0].name == "catalog_describe"
    assert response.tool_calls[0].arguments["source_id"] == "source-1"
    assert response.provider_metadata["auth_mode"] == "subscription"
    assert response.provider_metadata["transport"] == "claude_code_cli"
    # Claude is asked for plain JSON arguments, not JSON text inside JSON.
    sent = commands[0].arguments
    schema = json.loads(sent[sent.index("--json-schema") + 1])
    call = schema["properties"]["tool_calls"]["items"]
    assert call["properties"]["arguments"] == {"type": "object"}
    assert "arguments_json" not in sent[sent.index("--system-prompt") + 1]
    diagnostic = response.provider_metadata["attempt_diagnostic"]
    assert isinstance(diagnostic, Mapping)
    assert diagnostic["progress_mode"] == "unobservable"
    assert commands[0].arguments[0] == "claude"
    assert commands[0].environment["HOME"] == "/safe/home"
    assert commands[0].environment["HTTPS_PROXY"] == "https://proxy.invalid"
    assert commands[0].environment["CLAUDE_CONFIG_DIR"] == "/safe/claude"
    assert "ANTHROPIC_API_KEY" not in commands[0].environment
    assert "OPENAI_API_KEY" not in commands[0].environment
    assert "POSTGRES_PASSWORD" not in commands[0].environment
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in commands[0].environment
    assert commands[0].environment["DISABLE_TELEMETRY"] == "1"
    assert commands[0].environment["DISABLE_ERROR_REPORTING"] == "1"
    assert commands[0].environment["DISABLE_BUG_COMMAND"] == "1"


async def test_claude_subscription_retries_do_not_inflate_request_size():
    # Shape recorded from Claude Code 2.1.306: a retry adds a turn, and the
    # usage sums both model calls while leaving usage.iterations empty.
    async def run(command):
        return subscription_process._CompletedCommand(
            0,
            json.dumps(
                {
                    "type": "result",
                    "subtype": "success",
                    "is_error": False,
                    "num_turns": 3,
                    "structured_output": {
                        "kind": "message",
                        "text": "done",
                        "tool_calls": [],
                    },
                    "usage": {
                        "input_tokens": 4,
                        "cache_read_input_tokens": 12_934,
                        "cache_creation_input_tokens": 12_983,
                        "output_tokens": 1_539,
                        "iterations": [],
                    },
                }
            ).encode(),
            b"",
        )

    response = await ClaudeCodeSubscriptionProvider("sonnet", runner=run).generate(
        _request()
    )

    assert response.usage.input_tokens == 25_921  # every call still counts as spent
    assert response.request_input_tokens == 12_960


async def test_claude_subscription_reuses_one_working_directory():
    folders = []

    async def run(command):
        folders.append(command.cwd)
        return subscription_process._CompletedCommand(
            0,
            json.dumps(
                {
                    "type": "result",
                    "subtype": "success",
                    "is_error": False,
                    "structured_output": {
                        "kind": "message",
                        "text": "done",
                        "tool_calls": [],
                    },
                }
            ).encode(),
            b"",
        )

    provider = ClaudeCodeSubscriptionProvider("sonnet", runner=run)
    await provider.generate(_request())
    await provider.generate(_request())
    await provider.close()

    # Claude Code prompts include the folder, so a new one per call defeats caching.
    assert folders[0] == folders[1]
    assert not folders[0].exists()


async def test_claude_subscription_total_attempt_timeout_is_normalized():
    async def hang(command):
        del command
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    provider = ClaudeCodeSubscriptionProvider(
        "claude-test",
        runner=hang,
    )

    with pytest.raises(ModelProviderError) as caught:
        await asyncio.wait_for(
            provider.generate(
                replace(
                    _request(),
                    call_policy=ModelCallPolicy(
                        max_attempt_seconds=0.01,
                        first_progress_timeout_seconds=0.01,
                        progress_idle_timeout_seconds=0.01,
                        cleanup_timeout_seconds=0.1,
                    ),
                )
            ),
            timeout=0.5,
        )

    assert caught.value.code is ProviderErrorCode.TIMEOUT
    assert caught.value.provider_id == "claude-code:claude-test"


async def test_claude_subscription_malformed_output_retains_bounded_diagnostic():
    async def run(command):
        del command
        return subscription_process._CompletedCommand(0, b"not-json", b"")

    provider = ClaudeCodeSubscriptionProvider("claude-test", runner=run)

    with pytest.raises(ModelProviderError) as caught:
        await provider.generate(_request())

    assert caught.value.code is ProviderErrorCode.MALFORMED_RESPONSE
    assert caught.value.provider_id == "claude-code:claude-test"
    assert caught.value.diagnostic is not None
    assert caught.value.diagnostic.phase is ProviderFailurePhase.SUBSCRIPTION_OUTPUT
    assert caught.value.diagnostic.code == "response_decode_failed"
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


def _claude_reply(arguments: object) -> subscription_process._CompletedCommand:
    call = {"name": "catalog_describe", "arguments": arguments}
    return subscription_process._CompletedCommand(
        0,
        json.dumps(
            {
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "structured_output": {
                    "kind": "tool_calls",
                    "text": "",
                    "tool_calls": [call],
                },
                "usage": {"input_tokens": 20, "output_tokens": 5},
            }
        ).encode(),
        b"",
    )


@pytest.mark.parametrize(
    "garbled",
    (
        '{"source_id":"source-1"},{"name":"catalog_describe","arguments":"{}"}',
        {"source_id": "source\u001b[2J"},
    ),
)
@pytest.mark.parametrize("second_reply_is_readable", (True, False))
async def test_an_unreadable_reply_is_asked_for_once_more(
    second_reply_is_readable, garbled
):
    readable = {"source_id": "source-1"}
    replies = [garbled, readable if second_reply_is_readable else garbled]
    asked = []

    async def run(command):
        asked.append(command.stdin)
        return _claude_reply(replies[len(asked) - 1])

    router = ModelRouter(
        (
            registration(
                ClaudeCodeSubscriptionProvider("sonnet", runner=run), tools=True
            ),
        ),
        retry_policy=RetryPolicy(backoff_seconds=0),
    )
    # A run always has a token limit, which must not stop the second request.
    request = replace(_request(), max_total_tokens=1_000)

    if second_reply_is_readable:
        response = await router.generate(request)
        assert [call.arguments["source_id"] for call in response.tool_calls] == [
            "source-1"
        ]
        assert response.request_input_tokens == 20
        usage = response.usage
    else:
        with pytest.raises(ModelProviderError) as caught:
            await router.generate(request)
        assert caught.value.code is ProviderErrorCode.MALFORMED_RESPONSE
        usage = caught.value.usage
    assert len(asked) == 2
    assert (usage.input_tokens, usage.output_tokens) == (40, 10)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("access_token", "unsafe\naccess"),
        ("refresh_token", "unsafe\rrefresh"),
        ("account_id", "unsafe\naccount"),
        ("expires_at", float("inf")),
    ),
)
def test_codex_credential_rejects_header_injection_and_nonfinite_expiry(field, value):
    arguments = {
        "access_token": _jwt(),
        "refresh_token": "refresh-token",
        "expires_at": time.time() + 3_600,
        "account_id": "account-1",
    }
    arguments[field] = value

    with pytest.raises(ValueError):
        CodexOAuthCredential(
            access_token=cast(str, arguments["access_token"]),
            refresh_token=cast(str, arguments["refresh_token"]),
            expires_at=cast(float, arguments["expires_at"]),
            account_id=cast(str, arguments["account_id"]),
        )


async def test_codex_device_login_rejects_terminal_controls_before_display(
    monkeypatch,
):
    async def post_json(url: str, body: object):
        return subscription_auth._HttpResult(
            200,
            json.dumps(
                {
                    "device_auth_id": "device-1",
                    "user_code": "ABCD-EFGH\x1b[2J",
                }
            ).encode(),
        )

    monkeypatch.setattr(subscription_auth, "_post_json", post_json)
    prompts: list[CodexDevicePrompt] = []

    with pytest.raises(ModelProviderError) as caught:
        await login_codex_subscription(on_verification=prompts.append)

    assert caught.value.code is ProviderErrorCode.MALFORMED_RESPONSE
    assert prompts == []


async def test_codex_device_login_returns_a_daita_owned_credential(monkeypatch):
    access = _jwt("account-device")
    results = iter(
        (
            subscription_auth._HttpResult(
                200,
                json.dumps(
                    {
                        "device_auth_id": "device-1",
                        "user_code": "ABCD-EFGH",
                        "interval": 1,
                    }
                ).encode(),
            ),
            subscription_auth._HttpResult(
                200,
                json.dumps(
                    {
                        "authorization_code": "authorization-1",
                        "code_verifier": "verifier-1",
                    }
                ).encode(),
            ),
        )
    )
    forms: list[dict[str, str]] = []

    async def post_json(url: str, body: object):
        return next(results)

    async def post_form(url: str, body: object):
        forms.append(dict(cast(dict[str, str], body)))
        return subscription_auth._HttpResult(
            200,
            json.dumps(
                {
                    "access_token": access,
                    "refresh_token": "refresh-device",
                    "expires_in": 3_600,
                }
            ).encode(),
        )

    monkeypatch.setattr(subscription_auth, "_post_json", post_json)
    monkeypatch.setattr(subscription_auth, "_post_form", post_form)
    prompts: list[CodexDevicePrompt] = []

    encoded = await login_codex_subscription(on_verification=prompts.append)
    decoded = CodexOAuthCredential.from_secret(encoded)

    assert prompts[0].verification_url == "https://auth.openai.com/codex/device"
    assert prompts[0].user_code == "ABCD-EFGH"
    assert decoded.account_id == "account-device"
    assert decoded.refresh_token == "refresh-device"
    assert forms == [
        {
            "client_id": "app_EMoamEEZ73f0CkXaXp7hrann",
            "code": "authorization-1",
            "code_verifier": "verifier-1",
            "grant_type": "authorization_code",
            "redirect_uri": "https://auth.openai.com/deviceauth/callback",
        }
    ]


def test_factory_requires_subscription_credential_without_api_key_fallback():
    secret = _credential().to_secret()
    codex = create_llm_provider("codex:gpt-5.6-sol", subscription_credential=secret)
    claude = create_llm_provider("claude-code:claude-sonnet-5")

    assert isinstance(codex, CodexSubscriptionProvider)
    assert isinstance(claude, ClaudeCodeSubscriptionProvider)
    with pytest.raises(ValueError, match="Daita subscription login"):
        create_llm_provider("codex:gpt-5.6-sol")
    with pytest.raises(ValueError, match="does not accept an API key"):
        create_llm_provider("codex:gpt-5.6-sol", api_key="wrong")


class _FakeKeychain:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    async def resolve(self, reference: SecretReference) -> str:
        return self.values[reference.name]

    async def set(self, reference: SecretReference, value: str) -> None:
        self.values[reference.name] = value

    async def delete(self, reference: SecretReference) -> None:
        self.values.pop(reference.name, None)


@pytest.mark.parametrize("expired", (False, True))
async def test_codex_route_persists_and_reuses_only_a_keychain_reference(
    tmp_path, monkeypatch, expired
):
    created = await Agent.create(
        "atlas", root=tmp_path, workspace=workspace_for(tmp_path)
    )
    await created.close()
    keychain = _FakeKeychain()
    validator = MockModelProvider(
        (
            ModelResponse(
                finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=(
                    ToolCall(
                        id="validation-call",
                        name="daita_validate_tool_support",
                        arguments={},
                    ),
                ),
                provider_id="codex:gpt-5.6-sol",
            ),
        ),
        provider_id="codex:gpt-5.6-sol",
    )
    original = _credential(expired=expired)
    secret = original.to_secret()
    agent = await Agent.open(
        "atlas",
        root=tmp_path,
        keychain=keychain,
        model_validator=validator,
        workspace=workspace_for(tmp_path),
    )
    try:
        route = await agent.configure_model(
            provider="codex",
            model="gpt-5.6-sol",
            subscription_credential=secret,
        )
    finally:
        await agent.close()

    reference = route.candidates[0].secret_reference
    assert reference is not None
    assert keychain.values[reference.name] == secret
    persisted = (tmp_path / "agents" / "atlas" / "config.json").read_text()
    assert secret not in persisted
    assert reference.to_uri() in persisted

    # Exercise the actual factory, subscription provider and refresh callback for
    # the replacement; only the external SDK transport and token exchange are fakes.
    refreshed = replace(_credential(), refresh_token="rotated-refresh-token")
    refresh_calls = []

    async def refresh(value):
        refresh_calls.append(value)
        return refreshed

    client = _Client()
    client.responses.tool_name = "daita_validate_tool_support"
    client.responses.tool_arguments = "{}"
    client_credentials = []

    def sdk_client(**kwargs):
        client_credentials.append(kwargs["api_key"])
        return client

    monkeypatch.setattr(openai, "AsyncOpenAI", sdk_client)
    monkeypatch.setattr(codex_provider, "refresh_codex_subscription", refresh)
    agent = await Agent.open(
        "atlas", root=tmp_path, keychain=keychain, workspace=workspace_for(tmp_path)
    )
    try:
        replacement = await agent.configure_model(
            provider="codex", model="gpt-5.6-terra"
        )
        assert replacement.candidates[0].secret_reference == reference
    finally:
        await agent.close()
    expected = refreshed if expired else original
    assert keychain.values == {reference.name: expected.to_secret()}
    assert refresh_calls == ([original] if expired else [])
    assert client_credentials == [expected.access_token]
    assert client.responses.arguments is not None
    assert client.responses.arguments["model"] == "gpt-5.6-terra"
    assert client.close_calls == 1
    persisted = (tmp_path / "agents" / "atlas" / "config.json").read_text()
    assert "codex:gpt-5.6-terra" in persisted
    assert expected.access_token not in persisted
    assert expected.refresh_token not in persisted
    assert reference.to_uri() in persisted


async def test_terminal_codex_onboarding_runs_device_login_without_api_key():
    class _Agent:
        def __init__(self) -> None:
            self.arguments: dict[str, object] | None = None

        def model_requires_explicit_limits(self, *, provider: str, model: str) -> bool:
            return False

        async def configure_model(self, **kwargs: object) -> None:
            self.arguments = kwargs

        async def authenticate_model_subscription(
            self, *, provider, on_verification, on_progress
        ):
            assert provider == "codex"
            on_progress("Requesting a ChatGPT device code")
            on_verification(
                subscription_auth.CodexDevicePrompt(
                    "https://auth.openai.com/codex/device", "ABCD-EFGH", 900
                )
            )
            return _credential().to_secret()

    agent = _Agent()
    prompts: list[str] = []

    def on_verification(prompt) -> None:
        prompts.append(prompt.user_code)

    credential = await agent.authenticate_model_subscription(
        provider="codex",
        on_verification=on_verification,
        on_progress=lambda _message: None,
    )
    await agent.configure_model(
        provider="codex",
        model="gpt-5.6-sol",
        subscription_credential=credential,
    )

    assert agent.arguments is not None
    assert agent.arguments.get("api_key") is None
    assert agent.arguments["subscription_credential"] is not None
    assert "ABCD-EFGH" in prompts
