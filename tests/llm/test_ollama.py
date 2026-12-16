"""Ollama: installed and hosted models, the window each really has, and replies.

The payloads follow what Ollama 0.40.22 returned on 2026-12-15.
"""

from __future__ import annotations

import json
from typing import Any, cast

import httpx
import pytest
from openai import AsyncOpenAI

from daita.llm import discovery
from daita.llm.discovery import discover_models, model_access_warning
from daita.llm.models import CanonicalMessage, MessageRole, ModelRequest, TextBlock
from daita.llm.provider_definitions import ProviderConstruction, provider_definition
from daita.llm.providers.ollama import OllamaCloudProvider, OllamaProvider


class _Ollama:
    """A server that reports a model's running window only once it is loaded."""

    def __init__(self, *models: dict[str, object], runs_with: int = 4_096) -> None:
        self.models = models
        self.runs_with = runs_with
        self.loaded: list[str] = []
        self.can_load = True

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": self.models})
        if request.url.path == "/api/ps":
            running = [
                {"name": name, "context_length": self.runs_with} for name in self.loaded
            ]
            return httpx.Response(200, json={"models": running})
        assert (request.method, request.url.path) == ("POST", "/api/generate")
        if not self.can_load:
            return httpx.Response(500, json={"error": "private detail"})
        self.loaded.append(json.loads(request.content)["model"])
        return httpx.Response(200, json={"done": True})


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch):
    client = httpx.AsyncClient

    def install(server: Any) -> Any:
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **options: client(transport=httpx.MockTransport(server), **options),
        )
        return server

    return install


def _model(name: str, *capabilities: str, largest: int = 131_072) -> dict[str, object]:
    return {
        "name": name,
        "details": {"family": "qwen3", "context_length": largest},
        "capabilities": ["completion", *capabilities],
    }


async def test_only_installed_models_that_call_tools_are_listed(serve):
    unreported = _model("older:latest")
    del unreported["capabilities"]
    serve(_Ollama(_model("qwen3:8b", "tools"), _model("chat:latest"), unreported))

    rows = await discover_models(provider="ollama")

    assert [row.model_id for row in rows] == ["qwen3:8b", "older:latest"]
    # The largest window a model supports is never offered as the one it has.
    assert all(row.limits_from is None for row in rows)


async def test_a_loaded_model_reports_the_window_it_runs_with(serve):
    serve(_Ollama(_model("qwen3:8b", "tools"), runs_with=65_536))

    assert await model_access_warning(provider="ollama", model="qwen3:8b") is None
    (row,) = await discover_models(provider="ollama")

    assert (row.limits_from, row.context_window_tokens) == ("Ollama", 65_536)
    assert row.max_output_tokens is not None
    assert row.max_output_tokens < 65_536 // 2


@pytest.mark.parametrize(
    ("largest", "advice"),
    [(131_072, "Raise the context length"), (4_096, "choose a model")],
)
async def test_a_small_window_warns_with_the_fix_that_can_work(serve, largest, advice):
    serve(_Ollama(_model("qwen3:8b", "tools", largest=largest)))

    warning = await model_access_warning(provider="ollama", model="qwen3:8b")

    assert warning is not None and "4,096" in warning and advice in warning


async def test_setup_problems_say_what_to_do(serve):
    def refuse(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("private detail")

    serve(refuse)
    with pytest.raises(ValueError, match="Start Ollama"):
        await discover_models(provider="ollama")

    serve(_Ollama(_model("chat:latest")))
    with pytest.raises(ValueError, match="ollama pull"):
        await discover_models(provider="ollama")

    server = serve(_Ollama(_model("huge:latest", "tools")))
    server.can_load = False
    warning = await model_access_warning(provider="ollama", model="huge:latest")
    assert warning is not None and "memory" in warning
    assert "private detail" not in warning


@pytest.mark.parametrize("model", ["gemma4:cloud", "gpt-oss:120b-cloud"])
async def test_a_hosted_model_behind_local_ollama_warns_without_being_called(
    serve, model
):
    server = serve(_Ollama())

    warning = await model_access_warning(provider="ollama", model=model)

    assert warning is not None and "Ollama's servers" in warning
    assert server.loaded == []


async def test_hosted_models_come_with_their_limits_and_thinking_levels(
    serve, monkeypatch
):
    shown = {
        "glm-5.4": {
            "model_info": {"general.architecture": "glm", ".context_length": 1_048_576},
            "thinking": {"values": ["low", "high", "max"], "default": "max"},
        },
        "gemma4:31b": {
            "model_info": {"gemma4.context_length": 262_144},
            "thinking": {"values": [False, True], "default": False},
        },
        "brand-new": {"model_info": {"brand.context_length": 262_144}},
    }

    def cloud(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "ollama.com"
        assert "authorization" not in request.headers
        if request.url.path == "/api/tags":
            models = [_model(name, "tools") for name in (*shown, "unreadable")]
            return httpx.Response(200, json={"models": [*models, _model("clef:27b")]})
        assert (request.method, request.url.path) == ("POST", "/api/show")
        name = json.loads(request.content)["model"]
        if name not in shown:
            return httpx.Response(500)
        return httpx.Response(200, json=shown[name])

    async def models_dev() -> bytes:
        limit = {"context": 1_048_576, "output": 131_072}
        return json.dumps(
            {
                "ollama-cloud": {
                    "models": {
                        "glm-5.4": {"limit": limit},
                        "gemma4:31b": {"limit": {"context": 262_144, "output": 4_096}},
                    }
                }
            }
        ).encode()

    serve(cloud)
    monkeypatch.setattr(discovery, "_fetch_models_dev", models_dev)

    rows = {row.model_id: row for row in await discover_models(provider="ollama-cloud")}

    assert set(rows) == {*shown, "unreadable"}
    assert rows["glm-5.4"].context_window_tokens == 1_048_576
    assert rows["glm-5.4"].reasoning_efforts == ("low", "high", "max")
    assert rows["gemma4:31b"].max_output_tokens == 4_096
    # Thinking that only switches on and off offers just the switch.
    assert rows["gemma4:31b"].reasoning_efforts == ("none",)
    # A limit no one publishes is asked for, never guessed.
    assert rows["brand-new"].limits_from is None
    assert rows["unreadable"].limits_from is None


async def test_an_unreachable_hosted_catalog_says_so(serve):
    serve(lambda _request: httpx.Response(503))

    with pytest.raises(ValueError, match="Ollama Cloud could not list"):
        await discover_models(provider="ollama-cloud")


def test_a_route_saved_as_a_custom_ollama_cloud_provider_still_loads():
    definition = provider_definition("ollama-cloud")
    assert definition is not None

    provider = definition.construct(
        ProviderConstruction(
            model="gpt-oss:120b",
            api_key="key",
            subscription_credential=None,
            credential_updater=None,
            base_url="https://ollama.com/v1",
            max_output_tokens=1_024,
        )
    )

    assert provider.provider_id == "ollama-cloud:gpt-oss:120b"


async def test_a_hosted_request_carries_the_key_and_thinking_level():
    sent: list[httpx.Request] = []

    def reply(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-oss:120b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 9,
                    "completion_tokens": 3,
                    "total_tokens": 12,
                },
            },
        )

    client = AsyncOpenAI(
        api_key="test-key",
        base_url="https://ollama.com/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)),
    )
    response = await OllamaCloudProvider(
        "gpt-oss:120b", reasoning_effort="high", client=cast(Any, client)
    ).generate(
        ModelRequest(
            messages=(
                CanonicalMessage(role=MessageRole.USER, content=(TextBlock("Hi."),)),
            )
        )
    )

    assert response.text == "Hello."
    (request,) = sent
    assert str(request.url) == "https://ollama.com/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer test-key"
    assert json.loads(request.content)["reasoning_effort"] == "high"


async def test_a_tool_call_beside_empty_text_is_accepted():
    call = {
        "id": "call_1",
        "index": 0,
        "type": "function",
        "function": {"name": "lookup", "arguments": "{}"},
    }
    message = {"role": "assistant", "content": "", "tool_calls": [call]}
    body = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "qwen3:8b",
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12},
    }
    client = AsyncOpenAI(
        api_key="offline",
        base_url="http://127.0.0.1:11434/v1",
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
        ),
    )

    response = await OllamaProvider("qwen3:8b", client=cast(Any, client)).generate(
        ModelRequest(
            messages=(
                CanonicalMessage(role=MessageRole.USER, content=(TextBlock("Hi."),)),
            )
        )
    )

    assert response.text is None
    assert [item.name for item in response.tool_calls] == ["lookup"]
