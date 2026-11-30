"""Decode ConverseStream events read from botocore's blocking event stream."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping
from typing import TYPE_CHECKING, Any

from ..._lifecycle import AttemptLifecycle, native_events
from ...errors import (
    ModelProviderError,
    ProviderErrorCode,
    ProviderFailureDiagnostic,
    ProviderFailurePhase,
)
from ...models import (
    ModelRequest,
    ModelStreamCompleted,
    ModelStreamEvent,
    ModelTextDelta,
    ModelToolCallDelta,
)
from .._fields import (
    field as _field,
    nonnegative_int as _nonnegative_int,
    required_text as _required_text,
    safe_structural_token as _safe_structural_token,
)
from .messages import ThinkingFilter, plain_reasoning_block

if TYPE_CHECKING:
    from .adapter import BedrockProvider, _BedrockRuntimeClient

_END = object()


class _ThreadedEvents:
    """Read one blocking botocore EventStream without blocking the event loop."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._iterator = iter(stream)

    def __aiter__(self) -> _ThreadedEvents:
        return self

    async def __anext__(self) -> object:
        event = await asyncio.to_thread(next, self._iterator, _END)
        if event is _END:
            raise StopAsyncIteration
        return event

    async def close(self) -> None:
        # Closing stops a reader blocked in another thread; it then raises there.
        await asyncio.to_thread(self._stream.close)


async def _open_events(
    client: _BedrockRuntimeClient, arguments: Mapping[str, Any]
) -> _ThreadedEvents:
    response = await asyncio.to_thread(client.converse_stream, **arguments)
    return _ThreadedEvents(_field(response, "stream"))


class _StreamedBlock:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.fragments: list[str] = []
        self.signature: str | None = None
        self.redacted: bytes | None = None
        self.tool_index: int | None = None
        self.canonical_id: str | None = None
        self.provider_call_id: str | None = None
        self.name: str | None = None


async def decode_converse_stream(
    provider: BedrockProvider,
    client: _BedrockRuntimeClient,
    arguments: Mapping[str, Any],
    request: ModelRequest,
    attempt: AttemptLifecycle,
    *,
    input_tokens: int | None,
    output_cap: int,
) -> AsyncIterator[ModelStreamEvent]:
    from .adapter import _normalize_error, _ResponseParts

    blocks: dict[int, _StreamedBlock] = {}
    stop_reason: str | None = None
    usage_value: object | None = None
    tool_count = 0
    thinking = ThinkingFilter()
    source = native_events(lambda: _open_events(client, arguments))
    async with attempt.stream(source) as native_stream:
        while True:
            try:
                event = await anext(native_stream)
            except StopAsyncIteration:
                break
            except (asyncio.CancelledError, ModelProviderError):
                raise
            except Exception as error:
                attempt.transport_failure(error, phase="generation")
                raise _normalize_error(error) from error
            try:
                if not isinstance(event, Mapping) or len(event) != 1:
                    raise ValueError("stream event must hold one member")
                kind, body = next(iter(event.items()))
                if kind == "contentBlockStart":
                    index = _nonnegative_int(
                        _field(body, "contentBlockIndex"), "block index"
                    )
                    tool_use = _field(_field(body, "start"), "toolUse", None)
                    if tool_use is not None:
                        block = blocks.setdefault(index, _StreamedBlock("tool"))
                        block.tool_index = tool_count
                        tool_count += 1
                        block.canonical_id = provider._id_factory("call")
                        block.provider_call_id = _required_text(
                            _field(tool_use, "toolUseId"), "tool use id"
                        )
                        block.name = _required_text(
                            _field(tool_use, "name"), "tool name"
                        )
                        yield ModelToolCallDelta(
                            index=block.tool_index,
                            arguments_delta="",
                            id=block.canonical_id,
                            name=block.name,
                            provider_call_id=block.provider_call_id,
                        )
                elif kind == "contentBlockDelta":
                    index = _nonnegative_int(
                        _field(body, "contentBlockIndex"), "block index"
                    )
                    delta = _mapping(_field(body, "delta"), "delta")
                    if "text" in delta:
                        text = delta["text"]
                        if not isinstance(text, str):
                            raise ValueError("text delta must be text")
                        blocks.setdefault(
                            index, _StreamedBlock("text")
                        ).fragments.append(text)
                        if text:
                            # Hidden thinking still proves the model is working.
                            attempt.progress(text)
                            visible = thinking.feed(text)
                            if visible:
                                yield ModelTextDelta(visible)
                    elif "toolUse" in delta:
                        tool_block = blocks.get(index)
                        fragment = _field(delta["toolUse"], "input")
                        if tool_block is None or tool_block.kind != "tool":
                            raise ValueError("tool input delta without a tool start")
                        block = tool_block
                        if not isinstance(fragment, str):
                            raise ValueError("tool input delta must be text")
                        block.fragments.append(fragment)
                        attempt.progress(fragment)
                        assert block.tool_index is not None
                        yield ModelToolCallDelta(
                            index=block.tool_index, arguments_delta=fragment
                        )
                    elif "reasoningContent" in delta:
                        block = blocks.setdefault(index, _StreamedBlock("reasoning"))
                        reasoning = _mapping(delta["reasoningContent"], "reasoning")
                        if "text" in reasoning:
                            if not isinstance(reasoning["text"], str):
                                raise ValueError("reasoning delta must be text")
                            block.fragments.append(reasoning["text"])
                            attempt.progress(reasoning["text"])
                        if "signature" in reasoning:
                            block.signature = _required_text(
                                reasoning["signature"], "reasoning signature"
                            )
                        if "redactedContent" in reasoning:
                            block.redacted = bytes(reasoning["redactedContent"])
                elif kind == "messageStop":
                    stop_reason = _required_text(
                        _field(body, "stopReason"), "stop reason"
                    )
                elif kind == "metadata":
                    usage_value = _field(body, "usage", None)
                # messageStart and contentBlockStop carry nothing canonical.
            except (asyncio.CancelledError, ModelProviderError):
                raise
            except (KeyError, TypeError, ValueError, StopIteration) as error:
                raise _malformed(
                    provider, "event_decode_failed", stop_reason
                ) from error

        if stop_reason is None:
            raise _malformed(provider, "terminal_completion_missing", None)
        if rest := thinking.flush():
            yield ModelTextDelta(rest)
        try:
            parts = _ResponseParts(provider)
            for index in sorted(blocks):
                block = blocks[index]
                if block.kind == "text":
                    parts.text.append("".join(block.fragments))
                elif block.kind == "reasoning":
                    native: dict[str, object] = (
                        {"redactedContent": block.redacted}
                        if block.redacted is not None
                        else {
                            "reasoningText": {
                                "text": "".join(block.fragments),
                                **(
                                    {"signature": block.signature}
                                    if block.signature is not None
                                    else {}
                                ),
                            }
                        }
                    )
                    parts.reasoning.append(plain_reasoning_block(native))
                else:
                    encoded = "".join(block.fragments)
                    arguments_value = json.loads(encoded) if encoded else {}
                    if not isinstance(arguments_value, dict):
                        raise ValueError("tool input must decode to an object")
                    assert block.provider_call_id is not None and block.name
                    parts.add_call(
                        provider_call_id=block.provider_call_id,
                        name=block.name,
                        arguments=arguments_value,
                        canonical_id=block.canonical_id,
                    )
            response = parts.finish(
                stop_reason=stop_reason,
                usage_value=usage_value,
                request=request,
                input_tokens=input_tokens,
                output_cap=output_cap,
            )
        except ModelProviderError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise _malformed(
                provider, "terminal_response_decode_failed", stop_reason
            ) from error
        attempt.response(response)
    yield ModelStreamCompleted(response)


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _malformed(
    provider: BedrockProvider, code: str, stop_reason: str | None
) -> ModelProviderError:
    return ModelProviderError(
        ProviderErrorCode.MALFORMED_RESPONSE,
        "Bedrock returned a malformed stream",
        provider_id=provider.provider_id,
        diagnostic=ProviderFailureDiagnostic(
            phase=(
                ProviderFailurePhase.STREAM_TERMINAL
                if code != "event_decode_failed"
                else ProviderFailurePhase.STREAM_EVENT
            ),
            code=code,
            terminal_status=_safe_structural_token(stop_reason),
        ),
    )
