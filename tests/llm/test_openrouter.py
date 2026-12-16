"""OpenRouter: its model list, and requests through the real OpenAI SDK."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any, cast

import httpx
import pytest
from openai import AsyncOpenAI

from daita.llm.discovery import discover_models
from daita.llm.errors import ModelProviderError, ProviderErrorCode
from daita.llm.models import (
    CanonicalMessage,
    MessageRole,
    ModelRequest,
    ModelStreamCompleted,
    TextBlock,
    ToolResultBlock,
)
from daita.llm.provider_definitions import admit_model_selection
from daita.llm.providers import openrouter
from daita.llm.providers.openrouter import OpenRouterProvider, discovered_rows

_CHAT = "/api/v1/chat/completions"
_QUESTION = CanonicalMessage(role=MessageRole.USER, content=(TextBlock("Hi."),))


def _entry(model_id: str, **changes: object) -> dict[str, object]:
    return {
        "id": model_id,
        "name": "Anthropic: Claude Sonnet 5.5",
        "context_length": 1_000_000,
        "top_provider": {"max_completion_tokens": 128_000},
        "supported_parameters": ["max_tokens", "tools"],
        "endpoints": [_CHAT],
        "expiration_date": None,
        "reasoning": {"supported_efforts": ["max", "high", "low"]},
        **changes,
    }


def test_rows_keep_models_that_chat_and_call_tools():
    rows = discovered_rows(
        [
            _entry("z/retiring", name="A: Old", expiration_date="2027-01-28"),
            _entry("anthropic/claude-sonnet-5.5"),
            _entry("anthropic/claude-sonnet-5.5:batch", endpoints=["/api/v1/batches"]),
            _entry("text/only", supported_parameters=["max_tokens"]),
            _entry("bad id"),
            "not an entry",
        ]
    )

    assert [row.model_id for row in rows] == [
        "anthropic/claude-sonnet-5.5",
        "z/retiring",
    ]
    row = rows[0]
    assert (row.vendor, row.name) == ("Anthropic", "Claude Sonnet 5.5")
    assert (row.context_window_tokens, row.max_output_tokens) == (1_000_000, 128_000)
    assert row.reasoning_efforts == ("low", "high", "max")
    assert rows[1].older


def test_prefilled_output_leaves_room_for_input_and_unusable_limits_are_asked():
    whole_window, no_output, no_context = discovered_rows(
        [
            _entry(
                "a/whole",
                context_length=262_144,
                top_provider={"max_completion_tokens": 262_144},
            ),
            _entry("a/none", top_provider={"max_completion_tokens": None}),
            _entry("a/zero", context_length=0),
        ]
    )

    assert whole_window.max_output_tokens is not None
    assert whole_window.max_output_tokens < 262_144 // 2
    assert no_output.limits_from is None and no_context.limits_from is None


@pytest.mark.parametrize(
    ("reasoning", "offered"),
    [
        (None, False),
        ({"mandatory": False}, False),  # Reasons, but takes no level.
        ({"supported_efforts": None}, True),  # Takes every level.
    ],
)
def test_reasoning_levels_follow_what_the_catalog_reports(reasoning, offered):
    (row,) = discovered_rows([_entry("a/model", reasoning=reasoning)])
    assert bool(row.reasoning_efforts) is offered


async def test_discovery_uses_the_default_endpoint_and_explains_failures(monkeypatch):
    urls: list[str] = []

    async def fetched(url: str) -> bytes:
        urls.append(url)
        return json.dumps({"data": [_entry("a/model")]}).encode()

    monkeypatch.setattr(openrouter, "fetch_bounded", fetched)
    (row,) = await discover_models(provider="openrouter")
    assert row.model_id == "a/model"
    assert urls == ["https://openrouter.ai/api/v1/models"]

    async def unreachable(_url: str) -> bytes:
        raise OSError("private detail")

    monkeypatch.setattr(openrouter, "fetch_bounded", unreachable)
    with pytest.raises(ValueError, match="enter a model ID") as caught:
        await discover_models(provider="openrouter")
    assert "private detail" not in str(caught.value)


def test_a_route_saved_as_a_custom_openrouter_provider_still_loads():
    url = "https://openrouter.ai/api/v1"
    assert admit_model_selection("openrouter", "a/model", url) == (
        "openrouter",
        "a/model",
        url,
        True,
    )
    assert admit_model_selection("openrouter", "a/model", None)[2] is None


def _chunk(delta: dict[str, object], **fields: object) -> dict[str, object]:
    finish = fields.pop("finish_reason", None)
    return {
        "id": "gen-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "anthropic/claude-sonnet-5.5",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        **fields,
    }


def _provider(
    *bodies: list[dict[str, object]] | dict[str, object],
    model: str = "anthropic/claude-sonnet-5.5",
    effort: str | None = None,
) -> tuple[OpenRouterProvider, list[dict[str, Any]]]:
    """A provider whose real SDK client answers with each body in turn."""

    sent: list[dict[str, Any]] = []
    queue = list(bodies)

    def answer(request: httpx.Request) -> httpx.Response:
        assert request.url.path == _CHAT
        sent.append(json.loads(request.content))
        body = queue.pop(0)
        if isinstance(body, dict):
            return httpx.Response(200, json=body)
        lines = [": OPENROUTER PROCESSING"]
        lines += [f"data: {json.dumps(item)}" for item in body]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content="\n\n".join([*lines, "data: [DONE]", ""]),
        )

    client = AsyncOpenAI(
        api_key="offline",
        base_url=openrouter.OPENROUTER_BASE_URL,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(answer)),
    )
    provider = OpenRouterProvider(
        model, client=cast(Any, client), reasoning_effort=effort
    )
    return provider, sent


async def _complete(provider: OpenRouterProvider, request: ModelRequest) -> Any:
    events = [event async for event in provider.stream(request)]
    assert isinstance(events[-1], ModelStreamCompleted)
    return events[-1].response


async def test_a_tool_turn_returns_its_reasoning_and_reports_the_charge():
    def text(value: str | None, index: int, signature: str | None = None):
        detail = {"type": "reasoning.text", "text": value, "index": index}
        return _chunk(
            {"reasoning_details": [{**detail, "signature": signature, "id": None}]}
        )

    encrypted = {"type": "reasoning.encrypted", "data": "opaque", "index": 2}
    provider, sent = _provider(
        [
            text("Look it ", 0),
            text("up.", 0),
            text(None, 0, "signed-0"),
            text("Second.", 1, "signed-1"),
            _chunk({"reasoning_details": [encrypted]}),
            _chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "native-call",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": "{}"},
                        }
                    ]
                }
            ),
            _chunk(
                {"content": ""},
                finish_reason="tool_calls",
                usage={
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "cost": 0.000484,
                    "is_byok": False,
                    "prompt_tokens_details": {"cached_tokens": 4},
                },
            ),
        ],
        [_chunk({"content": "Done."}, finish_reason="stop")],
        effort="high",
    )

    first = await _complete(provider, ModelRequest(messages=(_QUESTION,)))
    assert first.usage.cache_read_tokens == 4
    assert first.usage.cost_estimate.amount_usd == Decimal("0.000484")

    (call,) = first.tool_calls
    await _complete(
        provider,
        ModelRequest(
            messages=(
                _QUESTION,
                CanonicalMessage(
                    role=MessageRole.ASSISTANT,
                    tool_calls=first.tool_calls,
                    provider_id=first.provider_id,
                    provider_metadata=first.provider_metadata,
                ),
                CanonicalMessage(
                    role=MessageRole.TOOL,
                    content=(ToolResultBlock(call_id=call.id, output={}),),
                ),
            )
        ),
    )

    assert sent[0]["reasoning"] == {"effort": "high"}
    assert sent[0]["cache_control"] == {"type": "ephemeral"}
    details = sent[1]["messages"][1]["reasoning_details"]
    assert [item.get("text") or item.get("data") for item in details] == [
        "Look it up.",
        "Second.",
        "opaque",
    ]
    assert [item.get("signature") for item in details] == ["signed-0", "signed-1", None]


async def test_only_claude_models_ask_for_prompt_caching():
    provider, sent = _provider(
        [_chunk({"content": "Hi."}, finish_reason="stop")], model="openai/gpt-6.1-terra"
    )
    await _complete(provider, ModelRequest(messages=(_QUESTION,)))
    assert not {"cache_control", "reasoning"} & set(sent[0])


async def test_a_charge_on_the_accounts_own_vendor_key_stays_unknown():
    usage = {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0, "is_byok": True}
    provider, _ = _provider(
        [_chunk({"content": "Hi."}, finish_reason="stop", usage=usage)]
    )
    response = await _complete(provider, ModelRequest(messages=(_QUESTION,)))
    assert response.usage.input_tokens == 1
    assert response.usage.cost_estimate.amount_usd is None


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (402, ProviderErrorCode.BILLING_ERROR),
        (429, ProviderErrorCode.RATE_LIMIT_ERROR),
        (502, ProviderErrorCode.PROVIDER_UNAVAILABLE),
    ],
)
async def test_errors_reported_after_http_200_keep_their_meaning(code, expected):
    error = {"code": code, "message": "upstream detail"}
    streamed, _ = _provider(
        [_chunk({"content": ""}, finish_reason="error", error=error)]
    )
    with pytest.raises(ModelProviderError) as caught:
        await _complete(streamed, ModelRequest(messages=(_QUESTION,)))
    assert caught.value.code is expected

    whole, _ = _provider({"error": error})
    with pytest.raises(ModelProviderError) as caught:
        await whole.generate(ModelRequest(messages=(_QUESTION,)))
    assert caught.value.code is expected
    assert "upstream detail" not in str(caught.value)
