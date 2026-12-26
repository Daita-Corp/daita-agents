"""Bedrock Converse translation, streaming, counting and error normalization."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from botocore.exceptions import (  # type: ignore[import-untyped]
    ClientError,
    NoCredentialsError,
)

from daita.llm.errors import (
    TOOL_DEFINITION_REJECTED,
    ModelProviderError,
    ProviderErrorCode,
)
from daita.llm.models import (
    CanonicalMessage,
    FinishReason,
    MessageRole,
    ModelRequest,
    ModelStreamCompleted,
    ModelTextDelta,
    ModelToolCallDelta,
    TextBlock,
    ToolDefinition,
    ToolResultBlock,
)
from daita.llm.providers.bedrock import BedrockProvider, adapter
from daita.llm.providers.bedrock.identity import (
    bedrock_endpoint,
    profile_document,
    profile_from_document,
    reviewed_model_id,
)

ENDPOINT = "https://bedrock-runtime.us-east-1.amazonaws.com"
TOOL = ToolDefinition(
    name="get_row_count",
    description="Return the number of rows in a table.",
    input_schema={"type": "object", "properties": {"table": {"type": "string"}}},
)


def _client_error(code: str, message: str, status: int) -> ClientError:
    return ClientError(
        {
            "Error": {"Code": code, "Message": message},
            "ResponseMetadata": {"HTTPStatusCode": status},
        },
        "Converse",
    )


class _EventStream:
    def __init__(self, events: list[Mapping[str, object]]) -> None:
        self._events = events
        self.closed = threading.Event()

    def __iter__(self):
        for event in self._events:
            if self.closed.is_set():
                return
            yield event

    def close(self) -> None:
        self.closed.set()


class _StubRuntime:
    """Shapes recorded from live Converse calls on 2026-11-28."""

    def __init__(
        self,
        *,
        responses: list[object] = (),  # type: ignore[assignment]
        stream: _EventStream | None = None,
        count: object = None,
    ) -> None:
        self.responses = list(responses)
        self.stream = stream
        self.count = count
        self.converse_calls: list[dict[str, Any]] = []
        self.count_calls: list[dict[str, Any]] = []

    def converse(self, **kwargs: Any) -> Mapping[str, object]:
        self.converse_calls.append(kwargs)
        result = self.responses.pop(0)
        if isinstance(result, BaseException):
            raise result
        assert isinstance(result, Mapping)
        return result

    def converse_stream(self, **kwargs: Any) -> Mapping[str, object]:
        self.converse_calls.append(kwargs)
        return {"stream": self.stream}

    def count_tokens(self, **kwargs: Any) -> Mapping[str, object]:
        self.count_calls.append(kwargs)
        if isinstance(self.count, BaseException):
            raise self.count
        return {"inputTokens": self.count}

    def close(self) -> None:
        pass


def _provider(model: str, client: _StubRuntime, **kwargs: Any) -> BedrockProvider:
    ids = iter(f"call-{index}" for index in range(100))
    return BedrockProvider(
        model,
        base_url=ENDPOINT,
        max_tokens=400,
        client=client,
        id_factory=lambda _prefix: next(ids),
        **kwargs,
    )


def _question() -> CanonicalMessage:
    return CanonicalMessage(
        role=MessageRole.USER,
        content=(TextBlock("How many rows are in orders?"),),
    )


def _tool_use_response() -> dict[str, object]:
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "reasoningContent": {
                            "reasoningText": {"text": "Check.", "signature": "sig-1"}
                        }
                    },
                    {"text": "Let me check."},
                    {
                        "toolUse": {
                            "toolUseId": "tooluse_1",
                            "name": "get_row_count",
                            "input": {"table": "orders"},
                        }
                    },
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {
            "inputTokens": 10,
            "outputTokens": 67,
            "totalTokens": 1687,
            "cacheReadInputTokens": 1610,
            "cacheWriteInputTokens": 0,
        },
    }


async def test_tool_loop_replays_tool_ids_and_reasoning_on_the_next_turn():
    client = _StubRuntime(
        responses=[
            _tool_use_response(),
            {
                "output": {
                    "message": {"role": "assistant", "content": [{"text": "1,234."}]}
                },
                "stopReason": "end_turn",
                "usage": {"inputTokens": 20, "outputTokens": 5},
            },
        ]
    )
    provider = _provider("us.anthropic.claude-opus-5-5", client, reasoning_effort="low")
    system = CanonicalMessage(
        role=MessageRole.SYSTEM, content=(TextBlock("Be exact."),)
    )

    first = await provider.generate(
        ModelRequest(messages=(system, _question()), tools=(TOOL,))
    )

    assert first.finish_reason is FinishReason.TOOL_CALLS
    assert first.tool_calls[0].name == "get_row_count"
    assert dict(first.tool_calls[0].arguments) == {"table": "orders"}
    # Converse inputTokens excludes cached tokens; canonical input includes them.
    assert first.usage.input_tokens == 1620
    assert first.usage.cache_read_tokens == 1610
    assert first.usage.cost_estimate.amount_usd is None
    sent = client.converse_calls[0]
    assert sent["system"][0] == {"text": "Be exact."}
    assert sent["additionalModelRequestFields"]["output_config"] == {"effort": "low"}

    assistant = CanonicalMessage(
        role=MessageRole.ASSISTANT,
        content=(TextBlock("Let me check."),),
        tool_calls=first.tool_calls,
        provider_id=first.provider_id,
        provider_metadata=first.provider_metadata,
    )
    result = CanonicalMessage(
        role=MessageRole.TOOL,
        content=(
            ToolResultBlock(call_id=first.tool_calls[0].id, output={"rows": 1234}),
        ),
    )
    second = await provider.generate(
        ModelRequest(messages=(system, _question(), assistant, result), tools=(TOOL,))
    )

    assert second.text == "1,234."
    replayed = client.converse_calls[1]["messages"]
    assert [turn["role"] for turn in replayed] == ["user", "assistant", "user"]
    assert replayed[1]["content"][0] == {
        "reasoningContent": {"reasoningText": {"text": "Check.", "signature": "sig-1"}}
    }
    assert replayed[1]["content"][-1]["toolUse"]["toolUseId"] == "tooluse_1"
    assert replayed[2]["content"][0]["toolResult"]["toolUseId"] == "tooluse_1"


async def test_history_tools_are_declared_when_a_request_offers_none():
    client = _StubRuntime(
        responses=[
            {
                "output": {
                    "message": {"role": "assistant", "content": [{"text": "Done."}]}
                },
                "stopReason": "end_turn",
                "usage": {"inputTokens": 5, "outputTokens": 1},
            }
        ]
    )
    provider = _provider("amazon.nova-lite-v1:0", client)
    call_response = await _provider(
        "amazon.nova-lite-v1:0", _StubRuntime(responses=[_tool_use_response()])
    ).generate(ModelRequest(messages=(_question(),), tools=(TOOL,)))
    assistant = CanonicalMessage(
        role=MessageRole.ASSISTANT, tool_calls=call_response.tool_calls
    )
    result = CanonicalMessage(
        role=MessageRole.TOOL,
        content=(ToolResultBlock(call_id=call_response.tool_calls[0].id),),
    )

    await provider.generate(ModelRequest(messages=(_question(), assistant, result)))

    declared = client.converse_calls[0]["toolConfig"]["tools"]
    assert [tool["toolSpec"]["name"] for tool in declared if "toolSpec" in tool] == [
        "get_row_count"
    ]


async def test_stream_emits_text_and_tool_deltas_then_the_completed_response():
    events = _EventStream(
        [
            {"messageStart": {"role": "assistant"}},
            {
                "contentBlockDelta": {
                    "contentBlockIndex": 0,
                    "delta": {"text": "Sure. "},
                }
            },
            {"contentBlockStop": {"contentBlockIndex": 0}},
            {
                "contentBlockStart": {
                    "contentBlockIndex": 1,
                    "start": {
                        "toolUse": {"toolUseId": "tooluse_9", "name": "get_row_count"}
                    },
                }
            },
            {
                "contentBlockDelta": {
                    "contentBlockIndex": 1,
                    "delta": {"toolUse": {"input": '{"table": '}},
                }
            },
            {
                "contentBlockDelta": {
                    "contentBlockIndex": 1,
                    "delta": {"toolUse": {"input": '"orders"}'}},
                }
            },
            {"contentBlockStop": {"contentBlockIndex": 1}},
            {"messageStop": {"stopReason": "tool_use"}},
            {"metadata": {"usage": {"inputTokens": 21, "outputTokens": 13}}},
        ]
    )
    provider = _provider("amazon.nova-lite-v1:0", _StubRuntime(stream=events))

    received = [
        event
        async for event in provider.stream(
            ModelRequest(messages=(_question(),), tools=(TOOL,))
        )
    ]

    assert [type(event) for event in received] == [
        ModelTextDelta,
        ModelToolCallDelta,
        ModelToolCallDelta,
        ModelToolCallDelta,
        ModelStreamCompleted,
    ]
    completed = received[-1]
    assert isinstance(completed, ModelStreamCompleted)
    response = completed.response
    assert response.text == "Sure."
    assert response.tool_calls[0].provider_call_id == "tooluse_9"
    assert dict(response.tool_calls[0].arguments) == {"table": "orders"}
    assert response.usage.output_tokens == 13
    assert events.closed.is_set()


async def test_stream_without_usage_reports_usage_as_unknown_not_zero():
    events = _EventStream(
        [
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "Hi."}}},
            {"messageStop": {"stopReason": "end_turn"}},
        ]
    )
    provider = _provider("amazon.nova-lite-v1:0", _StubRuntime(stream=events))

    received = [
        event async for event in provider.stream(ModelRequest(messages=(_question(),)))
    ]

    completed = received[-1]
    assert isinstance(completed, ModelStreamCompleted)
    from daita.llm.models import usage_unavailable_reason

    assert usage_unavailable_reason(completed.response.usage) == "no_usage_reported"


async def test_claude_counts_with_the_base_model_id():
    client = _StubRuntime(
        responses=[
            {
                "output": {
                    "message": {"role": "assistant", "content": [{"text": "OK"}]}
                },
                "stopReason": "end_turn",
                "usage": {"inputTokens": 10, "outputTokens": 1},
            }
        ],
        count=592,
    )
    provider = _provider("us.anthropic.claude-sonnet-4-6", client)

    await provider.generate(
        ModelRequest(messages=(_question(),), max_total_tokens=10_000)
    )

    assert client.count_calls[0]["modelId"] == "anthropic.claude-sonnet-4-6"


async def test_a_model_that_refuses_counting_still_generates():
    client = _StubRuntime(
        responses=[
            {
                "output": {
                    "message": {"role": "assistant", "content": [{"text": "OK"}]}
                },
                "stopReason": "end_turn",
                "usage": {"inputTokens": 10, "outputTokens": 1},
            }
        ]
        * 2,
        count=_client_error(
            "ValidationException",
            "The provided model doesn't support counting tokens.",
            400,
        ),
    )
    provider = _provider("us.anthropic.claude-sonnet-4-6", client)
    request = ModelRequest(messages=(_question(),), max_total_tokens=10_000)

    assert (await provider.generate(request)).text == "OK"
    assert (await provider.generate(request)).text == "OK"
    assert len(client.count_calls) == 1


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (NoCredentialsError(), ProviderErrorCode.AUTHENTICATION_ERROR),
        (
            _client_error(
                "AccessDeniedException",
                "anthropic.claude-sonnet-5 is not available for this account. 123456789012",
                403,
            ),
            ProviderErrorCode.AUTHENTICATION_ERROR,
        ),
        (
            _client_error("ThrottlingException", "Too many requests", 429),
            ProviderErrorCode.RATE_LIMIT_ERROR,
        ),
        (
            _client_error(
                "ValidationException", "The provided model identifier is invalid.", 400
            ),
            ProviderErrorCode.MODEL_NOT_FOUND,
        ),
        (
            _client_error(
                "ValidationException",
                "Input Tokens Exceeded: Number of input tokens exceeds maximum length.",
                400,
            ),
            ProviderErrorCode.CONTEXT_OVERFLOW,
        ),
        (
            _client_error("ModelNotReadyException", "Model is not ready", 429),
            ProviderErrorCode.PROVIDER_UNAVAILABLE,
        ),
    ],
)
async def test_aws_failures_normalize_without_leaking_aws_text(error, code):
    provider = _provider("amazon.nova-lite-v1:0", _StubRuntime(responses=[error]))

    with pytest.raises(ModelProviderError) as caught:
        await provider.generate(ModelRequest(messages=(_question(),)))

    assert caught.value.code is code
    assert "123456789012" not in str(caught.value)


@pytest.mark.parametrize(
    "model", ["amazon.nova-lite-v1:0", "us.anthropic.claude-sonnet-4-6"]
)
@pytest.mark.parametrize(
    "reason",
    [
        "tools[0].parameters: 'maxItems' must not exceed 10000 for 123456789012",
        "The value at toolConfig.tools.0.toolSpec is invalid for 123456789012",
    ],
)
async def test_a_refused_tool_definition_is_told_apart_without_aws_text(model, reason):
    refusal = _client_error("ValidationException", reason, 400)
    # Claude counts first, so there the count is what gets refused.
    provider = _provider(model, _StubRuntime(responses=[refusal], count=refusal))

    with pytest.raises(ModelProviderError) as caught:
        await provider.generate(
            ModelRequest(
                messages=(_question(),), tools=(TOOL,), max_total_tokens=10_000
            )
        )

    failure = caught.value
    assert failure.code is ProviderErrorCode.INVALID_REQUEST
    assert failure.diagnostic is not None
    assert failure.diagnostic.code == TOOL_DEFINITION_REJECTED
    assert "123456789012" not in f"{failure} {failure.diagnostic}"


async def test_another_invalid_request_does_not_blame_a_tool():
    refusal = _client_error("ValidationException", "messages.0 is malformed", 400)
    provider = _provider("amazon.nova-lite-v1:0", _StubRuntime(responses=[refusal]))

    with pytest.raises(ModelProviderError) as caught:
        await provider.generate(ModelRequest(messages=(_question(),), tools=(TOOL,)))

    assert caught.value.code is ProviderErrorCode.INVALID_REQUEST
    assert caught.value.diagnostic is not None
    assert caught.value.diagnostic.code != TOOL_DEFINITION_REJECTED


def test_bedrock_ids_map_to_reviewed_vendor_models_by_rule():
    assert (
        reviewed_model_id("us.anthropic.claude-opus-5-5") == "anthropic:claude-opus-5-5"
    )
    assert (
        reviewed_model_id("global.anthropic.claude-haiku-4-5-20251001-v1:0")
        == "anthropic:claude-haiku-4-5-20251001"
    )
    assert reviewed_model_id("amazon.nova-lite-v1:0") is None
    assert reviewed_model_id("us.anthropic.claude-unreleased-9") is None


def test_endpoints_must_be_https_and_name_one_region():
    assert bedrock_endpoint(ENDPOINT + "/") == (ENDPOINT, "us-east-1")
    assert (
        bedrock_endpoint(
            "https://vpce-0a1b.bedrock-runtime.eu-west-1.vpce.amazonaws.com"
        )[1]
        == "eu-west-1"
    )
    for invalid in (
        "http://bedrock-runtime.us-east-1.amazonaws.com",
        "https://bedrock.example.com",
        "https://user:secret@bedrock-runtime.us-east-1.amazonaws.com",
    ):
        with pytest.raises(ValueError):
            bedrock_endpoint(invalid)


async def test_a_saved_profile_builds_the_client_from_that_profile(monkeypatch):
    built: list[tuple[str, str, str | None]] = []
    client = _StubRuntime(
        responses=[
            {
                "output": {
                    "message": {"role": "assistant", "content": [{"text": "OK"}]}
                },
                "stopReason": "end_turn",
                "usage": {"inputTokens": 3, "outputTokens": 1},
            }
        ]
    )

    def new_client(region: str, endpoint: str, profile: str | None = None):
        built.append((region, endpoint, profile))
        return client

    monkeypatch.setattr(adapter, "_new_runtime_client", new_client)
    provider = BedrockProvider(
        "amazon.nova-lite-v1:0",
        base_url=ENDPOINT,
        credential=profile_document("prod-sso"),
    )

    await provider.generate(ModelRequest(messages=(_question(),)))

    assert built == [("us-east-1", ENDPOINT, "prod-sso")]


def test_profile_documents_are_versioned_and_fail_closed():
    assert profile_from_document(profile_document(" prod-sso ")) == "prod-sso"
    for name in ("", "has space", "[default]", "x" * 129):
        with pytest.raises(ValueError):
            profile_document(name)
    for document in (
        "prod",
        '{"v": 2, "kind": "aws_profile", "profile": "prod"}',
        '{"v": 1, "kind": "bedrock_api_key", "profile": "prod"}',
        '{"v": 1, "kind": "aws_profile", "profile": "prod", "extra": 1}',
    ):
        with pytest.raises(ValueError):
            profile_from_document(document)


def test_thinking_text_is_split_from_the_answer():
    from daita.llm.providers.bedrock.messages import split_thinking

    assert split_thinking("<thinking> plan </thinking>\n\nThe answer.") == (
        "The answer.",
        ["plan"],
    )
    # Nova Micro writes it mid-answer; an unclosed tag runs to the end.
    assert split_thinking("Hi! <thinking>a</thinking>Done. <thinking>cut") == (
        "Hi! Done.",
        ["a", "cut"],
    )
    assert split_thinking("No tags here.") == ("No tags here.", [])


def test_streamed_thinking_is_held_back_even_when_tags_split_across_chunks():
    from daita.llm.providers.bedrock.messages import ThinkingFilter

    stream = ["<thin", "king> secret ", "plan </thi", "nking>\n\nThe ", "answer", "."]
    filtered = ThinkingFilter()
    visible = "".join(filtered.feed(chunk) for chunk in stream) + filtered.flush()

    assert visible.strip() == "The answer."
    assert "secret" not in visible


async def test_nova_thinking_is_kept_apart_from_the_answer():
    client = _StubRuntime(
        responses=[
            {
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"text": "<thinking>Greet them.</thinking>\n\nHello!"}
                        ],
                    }
                },
                "stopReason": "end_turn",
                "usage": {"inputTokens": 5, "outputTokens": 9},
            },
            {
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [{"text": "<thinking>only this</thinking>"}],
                    }
                },
                "stopReason": "end_turn",
                "usage": {"inputTokens": 5, "outputTokens": 4},
            },
        ]
    )
    provider = _provider("us.amazon.nova-pro-v1:0", client)

    response = await provider.generate(ModelRequest(messages=(_question(),)))
    assert response.text == "Hello!"
    assert _thinking(response.provider_metadata) == ["Greet them."]
    # A reply that is only thinking keeps its text rather than failing.
    only = await provider.generate(ModelRequest(messages=(_question(),)))
    assert only.text == "<thinking>only this</thinking>"


async def test_streamed_nova_answer_never_shows_its_thinking():
    events = _EventStream(
        [
            {
                "contentBlockDelta": {
                    "contentBlockIndex": 0,
                    "delta": {"text": "<thinking>"},
                }
            },
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "plan"}}},
            {
                "contentBlockDelta": {
                    "contentBlockIndex": 0,
                    "delta": {"text": "</thinking>Hi."},
                }
            },
            {"messageStop": {"stopReason": "end_turn"}},
            {"metadata": {"usage": {"inputTokens": 3, "outputTokens": 5}}},
        ]
    )
    provider = _provider("us.amazon.nova-lite-v1:0", _StubRuntime(stream=events))

    received = [
        event async for event in provider.stream(ModelRequest(messages=(_question(),)))
    ]

    deltas = "".join(e.text for e in received if isinstance(e, ModelTextDelta))
    assert deltas == "Hi."
    completed = received[-1]
    assert isinstance(completed, ModelStreamCompleted)
    assert completed.response.text == "Hi."
    assert _thinking(completed.response.provider_metadata) == ["plan"]


def _thinking(metadata: Mapping[str, object]) -> list[object]:
    value = metadata["thinking"]
    assert isinstance(value, Sequence) and not isinstance(value, str)
    return list(value)
