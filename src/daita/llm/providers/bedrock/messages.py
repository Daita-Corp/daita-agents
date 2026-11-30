"""Serialize canonical messages and reasoning continuations for Bedrock Converse."""

from __future__ import annotations

import base64
import re
from collections.abc import Mapping

from ...._json import FrozenJsonObject, canonical_json
from ...errors import ModelProviderError, ProviderErrorCode
from ...models import (
    CanonicalMessage,
    MessageRole,
    TextBlock,
    ToolResultBlock,
    model_tool_result,
)

_CONTINUATION_KEY = "bedrock_continuation"
_CACHE_POINT: dict[str, object] = {"cachePoint": {"type": "default"}}
# Converse requires the conversation to open with a user turn.
_RUN_START_TEXT = "Begin the run the system prompt describes."


def converse_input(
    messages: tuple[CanonicalMessage, ...],
    provider_id: str,
    result_refs: Mapping[str, str] | None = None,
    scope_names: Mapping[str, str] | None = None,
    *,
    cache_system: bool = False,
    cache_history: bool = False,
) -> tuple[list[dict[str, object]], list[dict[str, object]], set[str]]:
    """Return Converse ``system`` and ``messages`` plus the tool names they use."""

    system_parts: list[str] = []
    turns: list[dict[str, object]] = []
    call_ids: dict[str, str] = {}
    tool_names: set[str] = set()
    for message in messages:
        if message.role is MessageRole.SYSTEM:
            system_parts.extend(
                block.text for block in message.content if isinstance(block, TextBlock)
            )
            continue
        content: list[dict[str, object]] = []
        if message.role is MessageRole.ASSISTANT:
            # Converse requires reasoning blocks before the turn's other content.
            content.extend(_continuation_blocks(message, provider_id))
        content.extend(
            {"text": block.text}
            for block in message.content
            if isinstance(block, TextBlock) and block.text.strip()
        )
        if message.role is MessageRole.ASSISTANT:
            same_origin = message.provider_id == provider_id
            for call in message.tool_calls:
                native_id = (
                    call.provider_call_id
                    if same_origin and call.provider_call_id is not None
                    else call.id
                )
                call_ids[call.id] = native_id
                tool_names.add(call.name)
                content.append(
                    {
                        "toolUse": {
                            "toolUseId": native_id,
                            "name": call.name,
                            "input": FrozenJsonObject.from_mapping(
                                call.arguments
                            ).to_dict(),
                        }
                    }
                )
        elif message.role is MessageRole.TOOL:
            for block in message.content:
                if not isinstance(block, ToolResultBlock):
                    raise ValueError("tool message contains a non-tool result")
                content.append(
                    {
                        "toolResult": {
                            "toolUseId": call_ids.get(block.call_id, block.call_id),
                            "content": [
                                {
                                    "text": canonical_json(
                                        model_tool_result(
                                            block,
                                            (result_refs or {}).get(block.call_id),
                                            scope_names,
                                        )
                                    )
                                }
                            ],
                            "status": "error" if block.is_error else "success",
                        }
                    }
                )
            if message.run_note is not None:
                content.append({"text": message.run_note})
        if not content:
            raise ModelProviderError(
                ProviderErrorCode.INVALID_REQUEST,
                "canonical message produced no Converse content blocks",
            )
        role = "assistant" if message.role is MessageRole.ASSISTANT else "user"
        if turns and turns[-1]["role"] == role:
            # Converse requires alternating roles; adjacent turns merge.
            previous = turns[-1]["content"]
            assert isinstance(previous, list)
            previous.extend(content)
            continue
        if role == "assistant" and not turns:
            turns.append({"role": "user", "content": [{"text": _RUN_START_TEXT}]})
        turns.append({"role": role, "content": content})
    system = "\n\n".join(part for part in system_parts if part.strip()).strip()
    if not turns:
        if not system:
            raise ModelProviderError(
                ProviderErrorCode.INVALID_REQUEST,
                "canonical request produced no Converse messages",
            )
        turns.append({"role": "user", "content": [{"text": _RUN_START_TEXT}]})
    elif turns[-1]["role"] == "assistant":
        turns.append({"role": "user", "content": [{"text": _RUN_START_TEXT}]})
    system_blocks: list[dict[str, object]] = [{"text": system}] if system else []
    if cache_system and system_blocks:
        system_blocks.append(dict(_CACHE_POINT))
    if cache_history:
        # The growing tail: the next request reads this prefix from cache.
        tail = turns[-1]["content"]
        assert isinstance(tail, list)
        tail.append(dict(_CACHE_POINT))
    return system_blocks, turns, tool_names


def reasoning_continuation(
    provider_id: str, blocks: list[dict[str, object]]
) -> dict[str, object]:
    return {_CONTINUATION_KEY: {"provider_id": provider_id, "reasoning": blocks}}


def plain_reasoning_block(block: Mapping[str, object]) -> dict[str, object]:
    """Normalize one native reasoning block into JSON-safe replay metadata."""

    reasoning_text = block.get("reasoningText")
    if isinstance(reasoning_text, Mapping):
        text = reasoning_text.get("text", "")
        signature = reasoning_text.get("signature")
        if not isinstance(text, str):
            raise ValueError("reasoning text must be text")
        plain: dict[str, object] = {"text": text}
        if signature is not None:
            if not isinstance(signature, str) or not signature:
                raise ValueError("reasoning signature must be non-empty text")
            plain["signature"] = signature
        return {"reasoningText": plain}
    redacted = block.get("redactedContent")
    if isinstance(redacted, (bytes, bytearray)) and redacted:
        return {"redactedContent": base64.b64encode(bytes(redacted)).decode("ascii")}
    raise ValueError("unsupported reasoning block")


def _continuation_blocks(
    message: CanonicalMessage, provider_id: str
) -> list[dict[str, object]]:
    if message.provider_id != provider_id:
        return []
    value = message.provider_metadata.get(_CONTINUATION_KEY)
    if value is None:
        return []
    if not isinstance(value, FrozenJsonObject):
        raise _invalid_continuation()
    continuation = value.to_dict()
    blocks = continuation.get("reasoning")
    if continuation.get("provider_id") != provider_id or not isinstance(blocks, list):
        raise _invalid_continuation()
    native: list[dict[str, object]] = []
    for block in blocks:
        if not isinstance(block, dict):
            raise _invalid_continuation()
        if "redactedContent" in block:
            encoded = block["redactedContent"]
            if not isinstance(encoded, str):
                raise _invalid_continuation()
            try:
                data = base64.b64decode(encoded, validate=True)
            except ValueError:
                raise _invalid_continuation() from None
            native.append({"reasoningContent": {"redactedContent": data}})
        elif isinstance(block.get("reasoningText"), dict):
            native.append(
                {"reasoningContent": {"reasoningText": block["reasoningText"]}}
            )
        else:
            raise _invalid_continuation()
    return native


def _invalid_continuation() -> ModelProviderError:
    return ModelProviderError(
        ProviderErrorCode.INVALID_REQUEST,
        "Bedrock reasoning continuation metadata is malformed",
    )


_THINKING_OPEN = "<thinking>"
_THINKING_CLOSE = "</thinking>"
_THINKING = re.compile(r"<thinking>(.*?)(?:</thinking>|\Z)", re.DOTALL)
# Kept in message metadata so the TUI can show it on request; bounded.
THINKING_METADATA_KEY = "thinking"
_MAX_THINKING_CHARACTERS = 8_000


def split_thinking(text: str) -> tuple[str, list[str]]:
    """Separate <thinking>…</thinking> text a model wrote into its answer.

    Nova v1 writes its chain of thought this way whenever tools are offered,
    and AWS documents no switch for it. An unclosed tag runs to the end.
    """

    thoughts = [match.strip() for match in _THINKING.findall(text) if match.strip()]
    return _THINKING.sub("", text).strip(), thoughts


def bounded_thinking(thoughts: list[str]) -> list[str]:
    kept: list[str] = []
    remaining = _MAX_THINKING_CHARACTERS
    for thought in thoughts:
        if remaining <= 0:
            break
        kept.append(thought[:remaining])
        remaining -= len(kept[-1])
    return kept


class ThinkingFilter:
    """Hold back streamed <thinking> text; return only answer text."""

    def __init__(self) -> None:
        self._pending = ""
        self._inside = False

    def feed(self, fragment: str) -> str:
        self._pending += fragment
        visible: list[str] = []
        while self._pending:
            tag = _THINKING_CLOSE if self._inside else _THINKING_OPEN
            index = self._pending.find(tag)
            if index >= 0:
                if not self._inside:
                    visible.append(self._pending[:index])
                self._pending = self._pending[index + len(tag) :]
                self._inside = not self._inside
                continue
            # Keep a suffix that could be the start of a split tag.
            keep = next(
                (
                    size
                    for size in range(min(len(tag) - 1, len(self._pending)), 0, -1)
                    if tag.startswith(self._pending[-size:])
                ),
                0,
            )
            ready = self._pending[: len(self._pending) - keep]
            if not self._inside:
                visible.append(ready)
            self._pending = self._pending[len(ready) :]
            break
        return "".join(visible)

    def flush(self) -> str:
        rest, self._pending = self._pending, ""
        return "" if self._inside else rest
