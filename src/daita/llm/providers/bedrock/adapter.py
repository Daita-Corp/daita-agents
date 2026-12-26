"""Translate canonical requests for Amazon Bedrock Converse and ConverseStream."""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Protocol, cast
from uuid import uuid4

from ...._installation import repair_guidance
from ...._json import FrozenJsonObject
from ..._lifecycle import (
    AttemptLifecycle,
    CloseCoordinator,
    NativeOwner,
    execute_generate_attempt,
    execute_stream_attempt,
)
from ...errors import (
    TOOL_DEFINITION_REJECTED,
    ModelProviderError,
    ProviderErrorCode,
    ProviderFailureDiagnostic,
    ProviderFailurePhase,
    before_generation,
    token_count_error,
    with_cancelled_model_usage,
)
from ...models import (
    FinishReason,
    ModelCallPolicy,
    ModelRequest,
    ModelResponse,
    ModelStreamEvent,
    ModelUsage,
    ToolCall,
)
from ...pricing import CostEstimate, bound_request_output, with_request_admission
from ...provider_definitions import supports_builtin_request_policy
from .._fields import (
    field as _field,
    required_text as _required_text,
    safe_structural_token as _safe_structural_token,
    usage_int as _usage_int,
)
from .identity import (
    base_model_id,
    bedrock_endpoint,
    caches_history,
    caches_prompts,
    counts_input_tokens,
    profile_from_document,
)
from .messages import (
    THINKING_METADATA_KEY,
    bounded_thinking,
    converse_input,
    plain_reasoning_block,
    reasoning_continuation,
    split_thinking,
)

_STOP_REASONS = {
    "end_turn": FinishReason.STOP,
    "stop_sequence": FinishReason.STOP,
    "tool_use": FinishReason.TOOL_CALLS,
    "max_tokens": FinishReason.LENGTH,
}
_BLOCKED_STOP_REASONS = frozenset({"guardrail_intervened", "content_filtered"})
_CREDENTIAL_FAILURES = frozenset(
    {
        "nocredentialserror",
        "partialcredentialserror",
        "credentialretrievalerror",
        "ssotokenloaderror",
        "unauthorizedssotokenerror",
        "tokenretrievalerror",
        "profilenotfound",
        "unrecognizedclientexception",
        "expiredtokenexception",
        "expiredtoken",
        "invalidsignatureexception",
        "invalidclienttokenid",
    }
)
# How a validation message names one tool: "tools[0].…" or "toolConfig.tools.0.…".
_TOOL_DEFINITION_PATH = re.compile(r"\btools(?:\[\d+\]|\.\d+)")
_CREDENTIAL_HINT = (
    "AWS credentials for Amazon Bedrock are missing or expired. "
    "Run `aws sso login` or configure ~/.aws for this computer."
)
_ACCESS_HINT = (
    "This AWS account cannot call this Bedrock model. Check IAM "
    "bedrock:InvokeModel, the model's AWS Marketplace subscription, "
    "or the account's model access."
)


class _BedrockRuntimeClient(Protocol):
    def converse(self, **kwargs: object) -> Mapping[str, object]: ...

    def converse_stream(self, **kwargs: object) -> Mapping[str, object]: ...

    def count_tokens(self, **kwargs: object) -> Mapping[str, object]: ...

    def close(self) -> None: ...


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid4().hex}"


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _new_runtime_client(
    region: str, endpoint: str, profile: str | None = None
) -> _BedrockRuntimeClient:
    try:
        from botocore.config import Config  # type: ignore[import-untyped]
        from botocore.session import Session  # type: ignore[import-untyped]
    except ImportError as error:
        raise ImportError(
            "Daita's Amazon Bedrock runtime dependency is unavailable. "
            f"{repair_guidance()}"
        ) from error
    policy = ModelCallPolicy()
    return cast(
        _BedrockRuntimeClient,
        # The profile goes to this session only, never the process environment.
        Session(profile=profile).create_client(
            "bedrock-runtime",
            region_name=region,
            endpoint_url=endpoint,
            config=Config(
                # The router owns retries; botocore must not replay requests.
                retries={"total_max_attempts": 1},
                connect_timeout=policy.connect_timeout_seconds,
                read_timeout=policy.read_timeout_seconds,
            ),
        ),
    )


class BedrockProvider:
    """One Bedrock model in one region, called through the AWS credential chain."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str,
        max_tokens: int = 1_024,
        reasoning_effort: str | None = None,
        credential: str | None = None,
        client: _BedrockRuntimeClient | None = None,
        id_factory: Callable[[str], str] | None = None,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if (
            not isinstance(max_tokens, int)
            or isinstance(max_tokens, bool)
            or max_tokens < 1
        ):
            raise ValueError("max_tokens must be a positive integer")
        if reasoning_effort is not None and (
            not isinstance(reasoning_effort, str) or not reasoning_effort
        ):
            raise ValueError("reasoning_effort must be non-empty text or None")
        if id_factory is not None and not callable(id_factory):
            raise TypeError("id_factory must be callable")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self.model = model.strip()
        self.base_url, self.region = bedrock_endpoint(base_url)
        self._profile = (
            None if credential is None else profile_from_document(credential)
        )
        self.max_tokens = max_tokens
        self._reasoning_effort = reasoning_effort
        self._counts_input = counts_input_tokens(self.model)
        self._client = client
        self._owns_client = client is None
        self._client_lock = asyncio.Lock()
        self._native_owner = NativeOwner()
        self._close = CloseCoordinator(self._native_owner)
        self._id_factory = _new_id if id_factory is None else id_factory
        self._clock = clock

    @property
    def provider_id(self) -> str:
        return f"bedrock:{self.model}"

    def supports_request_policy(self, request: ModelRequest) -> bool:
        if not isinstance(request, ModelRequest):
            raise TypeError("request must be a canonical ModelRequest")
        return supports_builtin_request_policy("bedrock", request)

    def has_complete_pricing(self, request: ModelRequest) -> bool:
        if not isinstance(request, ModelRequest):
            raise TypeError("request must be a canonical ModelRequest")
        return False

    async def close(self, *, deadline: float | None = None) -> None:
        """Join the once-only cleanup of this provider's owned AWS client."""

        await self._close.close(self._finish_close, deadline=deadline)

    async def _finish_close(self) -> None:
        client = self._client
        self._client = None
        if self._owns_client and client is not None:
            await asyncio.to_thread(client.close)

    async def _runtime_client(self, attempt: AttemptLifecycle) -> _BedrockRuntimeClient:
        if self._close.started:
            raise RuntimeError("Bedrock provider is closed")
        if self._client is None:
            async with self._client_lock:
                if self._client is None:
                    # Reading ~/.aws and botocore's service model blocks.
                    client = await attempt.run_native(
                        asyncio.to_thread(
                            _new_runtime_client,
                            self.region,
                            self.base_url,
                            self._profile,
                        )
                    )
                    if self._close.started:
                        await asyncio.to_thread(client.close)
                        raise RuntimeError("Bedrock provider is closed")
                    self._client = client
        return self._client

    async def generate(self, request: ModelRequest) -> ModelResponse:
        return await execute_generate_attempt(
            self._native_owner,
            request,
            provider_id=self.provider_id,
            boundary_name="Bedrock",
            operation=self._generate,
            headers_supported=False,
        )

    async def _generate(
        self, request: ModelRequest, attempt: AttemptLifecycle
    ) -> ModelResponse:
        arguments = self._request_arguments(request)
        client = await self._runtime_client(attempt)
        counted = await self._admit_request(client, request, arguments, attempt)
        try:
            attempt.dispatch()
            response = await attempt.run_native(
                asyncio.to_thread(client.converse, **arguments)
            )
        except (asyncio.CancelledError, ImportError, ModelProviderError):
            raise
        except Exception as error:
            attempt.transport_failure(error, phase="generation")
            raise _normalize_error(error) from error
        try:
            output = _field(_field(response, "output"), "message")
            parts = _ResponseParts(self)
            for block in _sequence(_field(output, "content"), "message content"):
                parts.add_block(block)
            return parts.finish(
                stop_reason=_field(response, "stopReason"),
                usage_value=_field(response, "usage", None),
                request=request,
                input_tokens=counted,
                output_cap=_output_cap(arguments),
            )
        except ModelProviderError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise ModelProviderError(
                ProviderErrorCode.MALFORMED_RESPONSE,
                "Bedrock returned a malformed response",
                provider_id=self.provider_id,
                diagnostic=ProviderFailureDiagnostic(
                    phase=ProviderFailurePhase.RESPONSE_DECODE,
                    code="response_decode_failed",
                    terminal_status=_safe_structural_token(
                        _lenient_field(response, "stopReason")
                    ),
                ),
            ) from error

    def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        return execute_stream_attempt(
            self._native_owner,
            request,
            provider_id=self.provider_id,
            boundary_name="Bedrock",
            operation=self._stream,
            headers_supported=False,
        )

    async def _stream(
        self, request: ModelRequest, attempt: AttemptLifecycle
    ) -> AsyncIterator[ModelStreamEvent]:
        arguments = self._request_arguments(request)
        client = await self._runtime_client(attempt)
        counted = await self._admit_request(client, request, arguments, attempt)
        from .stream import decode_converse_stream

        attempt.dispatch()
        async for event in decode_converse_stream(
            self,
            client,
            arguments,
            request,
            attempt,
            input_tokens=counted,
            output_cap=_output_cap(arguments),
        ):
            yield event

    def _request_arguments(self, request: ModelRequest) -> dict[str, Any]:
        if not isinstance(request, ModelRequest):
            raise TypeError("request must be a canonical ModelRequest")
        if not self.supports_request_policy(request):
            raise ModelProviderError(
                ProviderErrorCode.INVALID_REQUEST,
                "Bedrock cannot enforce the requested tool-call policy",
            )
        if request.response_schema is not None:
            raise ModelProviderError(
                ProviderErrorCode.INVALID_REQUEST,
                "Bedrock routes do not support structured responses",
            )
        try:
            cache = caches_prompts(self.model)
            system, messages, used_tools = converse_input(
                request.messages,
                self.provider_id,
                request.tool_result_refs,
                request.scope_names,
                cache_system=cache,
                cache_history=cache and caches_history(self.model),
            )
            arguments: dict[str, Any] = {
                "modelId": self.model,
                "messages": messages,
                "inferenceConfig": {"maxTokens": self.max_tokens},
            }
            if system:
                arguments["system"] = system
            tools: list[dict[str, object]] = [
                {
                    "toolSpec": {
                        "name": tool.name,
                        "description": tool.description,
                        "inputSchema": {
                            "json": FrozenJsonObject.from_mapping(
                                tool.input_schema
                            ).to_dict()
                        },
                    }
                }
                for tool in request.tools
            ]
            offered = {tool.name for tool in request.tools}
            # Converse rejects tool blocks in history unless every tool used
            # there is declared, even when this request offers none.
            tools.extend(
                {
                    "toolSpec": {
                        "name": name,
                        "description": "A tool used earlier in this conversation.",
                        "inputSchema": {"json": {"type": "object"}},
                    }
                }
                for name in sorted(used_tools - offered)
            )
            if tools:
                if cache and caches_history(self.model):
                    tools.append({"cachePoint": {"type": "default"}})
                arguments["toolConfig"] = {"tools": tools}
            if self._reasoning_effort is not None:
                arguments["additionalModelRequestFields"] = {
                    "thinking": {"type": "adaptive"},
                    # botocore 1.43 rejects Converse's native outputConfig.effort.
                    "output_config": {"effort": self._reasoning_effort},
                }
            return arguments
        except ModelProviderError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise ModelProviderError(
                ProviderErrorCode.INVALID_REQUEST,
                "canonical request cannot be translated for Bedrock Converse",
            ) from error

    async def _admit_request(
        self,
        client: _BedrockRuntimeClient,
        request: ModelRequest,
        arguments: dict[str, Any],
        attempt: AttemptLifecycle,
    ) -> int | None:
        inference = arguments["inferenceConfig"]
        if not self._counts_input or (
            request.max_total_tokens is None and request.max_estimated_cost_usd is None
        ):
            inference["maxTokens"] = bound_request_output(
                request, input_tokens=None, maximum_output_tokens=self.max_tokens
            )
            return None
        # Bedrock prices are unreviewed: a cost-limited request stops here.
        bound_request_output(
            request,
            input_tokens=0,
            input_tokens_counted=False,
            maximum_output_tokens=self.max_tokens,
        )
        count_input = {
            key: arguments[key]
            for key in ("messages", "system", "toolConfig")
            if key in arguments
        }
        attempt.start_count()
        try:
            counted = await attempt.run_native(
                asyncio.to_thread(
                    client.count_tokens,
                    # CountTokens accepts the foundation ID, not a profile ID.
                    modelId=base_model_id(self.model),
                    input={"converse": count_input},
                )
            )
        except asyncio.CancelledError as error:
            raise with_cancelled_model_usage(
                error, ModelUsage(cost_estimate=CostEstimate.complete(Decimal(0)))
            ) from None
        except ImportError:
            raise
        except Exception as error:
            if _counting_unsupported(error):
                self._counts_input = False
                attempt.count_unavailable()
                inference["maxTokens"] = bound_request_output(
                    request, input_tokens=None, maximum_output_tokens=self.max_tokens
                )
                return None
            attempt.transport_failure(error, phase="count")
            normalized = _normalize_error(error)
            raise before_generation(
                normalized,
                code=(
                    "input_token_count_failed"
                    if normalized.diagnostic is None
                    else normalized.diagnostic.code
                ),
            ) from None
        tokens = _field(counted, "inputTokens", None)
        if type(tokens) is not int or tokens < 0:
            raise token_count_error(invalid=True)
        attempt.counted(tokens)
        inference["maxTokens"] = bound_request_output(
            request, input_tokens=tokens, maximum_output_tokens=self.max_tokens
        )
        return tokens


class _ResponseParts:
    """Accumulate one Converse message from complete or streamed blocks."""

    def __init__(self, provider: BedrockProvider) -> None:
        self._provider = provider
        self.text: list[str] = []
        self.calls: list[ToolCall] = []
        self.reasoning: list[dict[str, object]] = []

    def add_block(self, block: object) -> None:
        if not isinstance(block, Mapping):
            raise ValueError("content block must be an object")
        if "text" in block:
            text = block["text"]
            if not isinstance(text, str):
                raise ValueError("text block must be text")
            self.text.append(text)
        elif "toolUse" in block:
            tool_use = block["toolUse"]
            arguments = _field(tool_use, "input", {})
            if not isinstance(arguments, Mapping):
                raise ValueError("tool input must be an object")
            self.add_call(
                provider_call_id=_required_text(
                    _field(tool_use, "toolUseId"), "tool use id"
                ),
                name=_required_text(_field(tool_use, "name"), "tool name"),
                arguments=arguments,
            )
        elif "reasoningContent" in block:
            reasoning = block["reasoningContent"]
            if not isinstance(reasoning, Mapping):
                raise ValueError("reasoning block must be an object")
            self.reasoning.append(plain_reasoning_block(reasoning))
        # Other block kinds (citations, images) carry no canonical content.

    def add_call(
        self,
        *,
        provider_call_id: str,
        name: str,
        arguments: Mapping[str, object],
        canonical_id: str | None = None,
    ) -> None:
        call_id = (
            self._provider._id_factory("call") if canonical_id is None else canonical_id
        )
        if any(call.id == call_id for call in self.calls):
            raise ValueError("id_factory returned a duplicate call ID")
        self.calls.append(
            ToolCall(
                id=call_id,
                provider_call_id=provider_call_id,
                name=name,
                arguments=arguments,
            )
        )

    def finish(
        self,
        *,
        stop_reason: object,
        usage_value: object,
        request: ModelRequest,
        input_tokens: int | None,
        output_cap: int | None,
    ) -> ModelResponse:
        provider_id = self._provider.provider_id
        native_stop = _required_text(stop_reason, "stop reason")
        if native_stop in _BLOCKED_STOP_REASONS:
            raise ModelProviderError(
                ProviderErrorCode.CONTENT_BLOCKED, "Bedrock blocked the response"
            )
        if native_stop == "model_context_window_exceeded":
            raise ModelProviderError(
                ProviderErrorCode.CONTEXT_OVERFLOW,
                "The request exceeds the Bedrock model's context window",
            )
        finish = _STOP_REASONS.get(native_stop)
        if finish is None:
            raise ValueError("unknown or malformed stop reason")
        raw_text = "".join(self.text).strip()
        answer, thoughts = split_thinking(raw_text)
        if not answer and not self.calls:
            # A reply that is only thinking still has to say something.
            answer, thoughts = raw_text, []
        text = answer or None
        for block in self.reasoning:
            reasoning = block.get("reasoningText")
            if isinstance(reasoning, Mapping):
                reasoning_text = reasoning.get("text")
                if isinstance(reasoning_text, str) and reasoning_text.strip():
                    thoughts.append(reasoning_text)
        if finish is FinishReason.LENGTH and (self.calls or text is None):
            raise ModelProviderError(
                ProviderErrorCode.OUTPUT_LIMIT,
                "Bedrock exhausted the output token limit",
            )
        if self.calls:
            finish = FinishReason.TOOL_CALLS
        elif finish is FinishReason.TOOL_CALLS:
            raise ValueError("tool_use stop reason without a tool call")
        metadata: dict[str, object] = (
            reasoning_continuation(provider_id, self.reasoning)
            if self.reasoning
            else {}
        )
        if thoughts:
            # Hidden from the answer; the TUI shows it when asked to.
            metadata[THINKING_METADATA_KEY] = bounded_thinking(thoughts)
        return with_request_admission(
            ModelResponse(
                finish_reason=finish,
                text=text,
                tool_calls=tuple(self.calls),
                usage=_decode_usage(usage_value),
                provider_id=provider_id,
                provider_metadata=metadata,
            ),
            request,
            input_tokens=input_tokens,
            output_cap=output_cap,
        )


def _decode_usage(value: object) -> ModelUsage:
    if value is None:
        return ModelUsage()
    uncached = _usage_int(_field(value, "inputTokens"), "input tokens")
    cache_read = _usage_int(
        _field(value, "cacheReadInputTokens", 0), "cache read tokens"
    )
    cache_write = _usage_int(
        _field(value, "cacheWriteInputTokens", 0), "cache write tokens"
    )
    return ModelUsage(
        # Converse inputTokens excludes cached tokens; canonical input includes them.
        input_tokens=uncached + cache_read + cache_write,
        output_tokens=_usage_int(_field(value, "outputTokens"), "output tokens"),
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        cost_estimate=CostEstimate.unavailable("pricing_schedule_unavailable"),
    )


def _output_cap(arguments: Mapping[str, Any]) -> int:
    return cast(int, arguments["inferenceConfig"]["maxTokens"])


def _error_identity(error: BaseException) -> tuple[str, int | None]:
    response = _lenient_field(error, "response")
    code = _lenient_field(_lenient_field(response, "Error"), "Code")
    status = _lenient_field(
        _lenient_field(response, "ResponseMetadata"), "HTTPStatusCode"
    )
    return (
        (code if isinstance(code, str) and code else type(error).__name__).lower(),
        status if isinstance(status, int) and not isinstance(status, bool) else None,
    )


def _error_message(error: BaseException) -> str:
    response = _lenient_field(error, "response")
    message = _lenient_field(_lenient_field(response, "Error"), "Message")
    return message.lower() if isinstance(message, str) else ""


def _counting_unsupported(error: BaseException) -> bool:
    code, _ = _error_identity(error)
    return code == "validationexception" and "counting tokens" in _error_message(error)


def _normalize_error(error: BaseException) -> ModelProviderError:
    """Map botocore failures; AWS message text never leaves this boundary."""

    code, status = _error_identity(error)
    message = _error_message(error)
    hint: str | None = None
    diagnostic: ProviderFailureDiagnostic | None = None
    if code in _CREDENTIAL_FAILURES:
        normalized, hint = ProviderErrorCode.AUTHENTICATION_ERROR, _CREDENTIAL_HINT
    elif code == "accessdeniedexception" or status == 403:
        normalized, hint = ProviderErrorCode.AUTHENTICATION_ERROR, _ACCESS_HINT
    elif code in {
        "throttlingexception",
        "servicequotaexceededexception",
        "toomanyrequestsexception",
    }:
        normalized = ProviderErrorCode.RATE_LIMIT_ERROR
    elif code in {
        "readtimeouterror",
        "connecttimeouterror",
        "modeltimeoutexception",
    } or isinstance(error, (asyncio.TimeoutError, TimeoutError)):
        normalized = ProviderErrorCode.TIMEOUT
    elif code == "resourcenotfoundexception" or (
        code == "validationexception" and "model identifier is invalid" in message
    ):
        normalized = ProviderErrorCode.MODEL_NOT_FOUND
    elif code == "validationexception" and (
        "input tokens exceed" in message
        or "too long" in message
        or "context window" in message
    ):
        normalized = ProviderErrorCode.CONTEXT_OVERFLOW
    elif code == "validationexception" or (
        status is not None and 400 <= status < 500 and status != 429
    ):
        normalized = ProviderErrorCode.INVALID_REQUEST
        if _TOOL_DEFINITION_PATH.search(message):
            hint = "Amazon Bedrock refused a tool definition in the request."
            diagnostic = ProviderFailureDiagnostic(
                phase=ProviderFailurePhase.PROVIDER_BOUNDARY,
                code=TOOL_DEFINITION_REJECTED,
            )
    else:
        # ModelNotReady, ServiceUnavailable, InternalServer, ModelStreamError,
        # connection failures and anything unrecognized.
        normalized = ProviderErrorCode.PROVIDER_UNAVAILABLE
    return ModelProviderError(
        normalized,
        hint or f"Amazon Bedrock request failed: {normalized.value}",
        diagnostic=diagnostic,
    )


def _lenient_field(value: object, name: str) -> Any:
    try:
        return _field(value, name, None)
    except Exception:
        return None


def _sequence(value: object, label: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{label} must be a sequence")
    return value


__all__ = ["BedrockProvider"]
