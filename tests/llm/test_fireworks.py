"""Fireworks: its model list, and requests through the real OpenAI SDK."""

from __future__ import annotations

import json
from typing import Any, cast

import httpx
import pytest
from openai import AsyncOpenAI

from daita.llm.discovery import discover_models
from daita.llm.models import (
    CanonicalMessage,
    MessageRole,
    ModelRequest,
    ModelStreamCompleted,
    TextBlock,
    ToolResultBlock,
)
from daita.llm.provider_definitions import admit_model_selection
from daita.llm.providers import fireworks
from daita.llm.providers.fireworks import FireworksProvider, discovered_rows

_MODEL = "accounts/fireworks/models/glm-5p3"
_QUESTION = CanonicalMessage(role=MessageRole.USER, content=(TextBlock("Hi."),))


def _entry(**changes: object) -> dict[str, object]:
    return {
        "name": "GLM 5.3",
        "tool_call": True,
        "canonical_model_id": "zhipuai/glm-5.3",
        "release_date": "2026-08-14",
        "limit": {"context": 1_048_573, "output": 262_144},
        "reasoning_options": [
            {"type": "toggle"},
            {"type": "effort", "values": ["low", "high", "max", "unknown"]},
        ],
        **changes,
    }


def test_rows_keep_models_that_call_tools_and_list_plain_models_first():
    rows = discovered_rows(
        {
            "accounts/fireworks/models/retired": _entry(status="deprecated"),
            "accounts/fireworks/routers/glm-latest": _entry(),
            "accounts/fireworks/models/glm-5": _entry(release_date="2026-01-01"),
            _MODEL: _entry(),
            "accounts/fireworks/models/text-only": _entry(tool_call=False),
            "bad id": _entry(),
            "accounts/fireworks/models/broken": "not an entry",
        }
    )

    assert [row.model_id.rpartition("/")[2] for row in rows] == [
        "glm-5p3",
        "glm-5",
        "glm-latest",
        "retired",
    ]
    row = rows[0]
    assert (row.vendor, row.name) == ("zhipuai", "GLM 5.3")
    assert row.context_window_tokens == 1_048_573
    assert row.max_output_tokens is not None and row.max_output_tokens <= 262_144
    # A model whose thinking can be turned off also takes "none".
    assert row.reasoning_efforts == ("none", "low", "high", "max")
    assert rows[-1].older


def test_missing_facts_are_asked_for_instead_of_guessed():
    (row,) = discovered_rows({_MODEL: {"tool_call": True}})
    assert (row.name, row.vendor) == (_MODEL, "Fireworks")
    assert row.limits_from is None and row.context_window_tokens is None
    assert row.reasoning_efforts == ()


async def test_discovery_needs_no_key_and_explains_failures(monkeypatch):
    async def fetched(_url: str) -> bytes:
        return json.dumps({"fireworks-ai": {"models": {_MODEL: _entry()}}}).encode()

    monkeypatch.setattr(fireworks, "fetch_bounded", fetched)
    (row,) = await discover_models(provider="fireworks")
    assert row.model_id == _MODEL

    async def unreachable(_url: str) -> bytes:
        raise OSError("private detail")

    monkeypatch.setattr(fireworks, "fetch_bounded", unreachable)
    with pytest.raises(ValueError, match="enter a model ID") as caught:
        await discover_models(provider="fireworks")
    assert "private detail" not in str(caught.value)


def test_a_route_saved_as_a_custom_fireworks_provider_still_loads():
    url = "https://api.fireworks.ai/inference/v1"
    assert admit_model_selection("fireworks", _MODEL, url) == (
        "fireworks",
        _MODEL,
        url,
        True,
    )
    assert admit_model_selection("fireworks", _MODEL, None)[2] is None


def _provider(
    *bodies: list[dict[str, object]] | dict[str, object], effort: str | None = None
) -> tuple[FireworksProvider, list[dict[str, Any]]]:
    """A provider whose real SDK client answers with each body in turn."""

    sent: list[dict[str, Any]] = []
    queue = list(bodies)

    def answer(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/inference/v1/chat/completions"
        sent.append(json.loads(request.content))
        body = queue.pop(0)
        if isinstance(body, dict):
            return httpx.Response(200, json=body)
        lines = [f"data: {json.dumps(item)}" for item in body]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content="\n\n".join([*lines, "data: [DONE]", ""]),
        )

    client = AsyncOpenAI(
        api_key="offline",
        base_url=fireworks.FIREWORKS_BASE_URL,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(answer)),
    )
    provider = FireworksProvider(
        _MODEL, client=cast(Any, client), reasoning_effort=effort
    )
    return provider, sent


def _chunk(delta: dict[str, object], finish: str | None = None) -> dict[str, object]:
    return {
        "id": "gen-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": _MODEL,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


_CALL = {
    "id": "native-call",
    "type": "function",
    "function": {"name": "lookup", "arguments": "{}"},
}


@pytest.mark.parametrize("streamed", [True, False])
async def test_a_tool_turn_sends_its_reasoning_back(streamed: bool):
    first_body: list[dict[str, object]] | dict[str, object]
    if streamed:
        first_body = [
            _chunk({"reasoning_content": "Look it "}),
            _chunk({"reasoning_content": "up."}),
            _chunk({"tool_calls": [{"index": 0, **_CALL}]}),
            _chunk({}, "tool_calls"),
        ]
    else:
        message = {
            "role": "assistant",
            "content": None,
            "reasoning_content": "Look it up.",
            "tool_calls": [_CALL],
        }
        first_body = {
            "id": "gen-1",
            "object": "chat.completion",
            "created": 1,
            "model": _MODEL,
            "choices": [
                {"index": 0, "message": message, "finish_reason": "tool_calls"}
            ],
        }
    provider, sent = _provider(
        first_body, [_chunk({"content": "Done."}, "stop")], effort="high"
    )

    request = ModelRequest(messages=(_QUESTION,))
    if streamed:
        events = [event async for event in provider.stream(request)]
        assert isinstance(events[-1], ModelStreamCompleted)
        first = events[-1].response
    else:
        first = await provider.generate(request)
    # Reasoning is not part of the answer.
    assert first.text is None

    (call,) = first.tool_calls
    follow_up = ModelRequest(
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
    )
    assert [event async for event in provider.stream(follow_up)]

    assert sent[0]["reasoning_effort"] == "high"
    assert sent[1]["messages"][1]["reasoning_content"] == "Look it up."


async def test_no_reasoning_level_is_sent_unless_one_is_chosen():
    provider, sent = _provider([_chunk({"content": "Hi."}, "stop")])
    assert [e async for e in provider.stream(ModelRequest(messages=(_QUESTION,)))]
    assert "reasoning_effort" not in sent[0]
