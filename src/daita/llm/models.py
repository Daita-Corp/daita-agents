"""Define canonical messages, tool calls, requests, responses, usage, and profiles."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from decimal import Decimal
from enum import Enum
from typing import Any

from .._json import FrozenJsonObject, canonical_json
from .pricing import CostEstimate, CostEstimateStatus, canonical_decimal


def _required_text(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


_PROVIDER_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}\Z")
_SHA256 = re.compile(r"sha256:[0-9a-f]{64}\Z")


@dataclass(frozen=True, slots=True)
class ModelProfile:
    """Capabilities and hard token limits for one canonical model identity.

    Profiles are provider-neutral configuration. Provider adapters translate
    requests; they do not own context budgeting or routing policy.
    """

    id: str
    context_window_tokens: int
    max_output_tokens: int
    supports_tools: bool = False
    supports_parallel_tools: bool = False
    supports_structured_output: bool = False
    supports_streaming: bool = False
    supports_reasoning: bool = False
    supports_vision: bool = False
    supports_documents: bool = False
    supports_prompt_caching: bool = False
    supports_native_continuation: bool = False
    data_routing_classification: str = "standard"
    available: bool = True
    healthy: bool = True

    def __post_init__(self) -> None:
        _required_text(self.id, "model-profile id")
        if len(self.id) > 256 or any(character.isspace() for character in self.id):
            raise ValueError(
                "model-profile id must be a bounded provider:model identity"
            )
        provider, separator, model = self.id.partition(":")
        if not separator or not _PROVIDER_ID.fullmatch(provider) or not model:
            raise ValueError("model-profile id must use canonical provider:model form")
        for token_value, field_name in (
            (self.context_window_tokens, "context_window_tokens"),
            (self.max_output_tokens, "max_output_tokens"),
        ):
            if (
                not isinstance(token_value, int)
                or isinstance(token_value, bool)
                or token_value < 1
            ):
                raise ValueError(f"{field_name} must be a positive integer")
        if self.max_output_tokens >= self.context_window_tokens:
            raise ValueError(
                "max_output_tokens must leave positive model input capacity"
            )
        for field_name in (
            "supports_tools",
            "supports_parallel_tools",
            "supports_structured_output",
            "supports_streaming",
            "supports_reasoning",
            "supports_vision",
            "supports_documents",
            "supports_prompt_caching",
            "supports_native_continuation",
            "available",
            "healthy",
        ):
            if not isinstance(getattr(self, field_name), bool):
                raise TypeError(f"{field_name} must be a boolean")
        if self.supports_parallel_tools and not self.supports_tools:
            raise ValueError("parallel tool support requires native tool support")
        _required_text(
            self.data_routing_classification,
            "data_routing_classification",
        )
        if len(self.data_routing_classification) > 64:
            raise ValueError("data_routing_classification must be bounded")

    @property
    def maximum_input_tokens(self) -> int:
        """Input capacity after reserving the model's full output allowance."""

        return self.context_window_tokens - self.max_output_tokens


class MessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class FinishReason(str, Enum):
    STOP = "stop"
    TOOL_CALLS = "tool_calls"
    LENGTH = "length"
    CONTENT_FILTER = "content_filter"
    ERROR = "error"


class ModelSensitivity(str, Enum):
    """Authoritative data-routing sensitivity attached before provider I/O."""

    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"

    @property
    def routing_rank(self) -> int:
        return (
            ModelSensitivity.PUBLIC,
            ModelSensitivity.INTERNAL,
            ModelSensitivity.CONFIDENTIAL,
            ModelSensitivity.RESTRICTED,
        ).index(self)


@dataclass(frozen=True, slots=True)
class TextBlock:
    text: str

    def __post_init__(self) -> None:
        _required_text(self.text, "text")


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: Mapping[str, object] = field(default_factory=dict)
    provider_call_id: str | None = None

    def __post_init__(self) -> None:
        _required_text(self.id, "tool-call id")
        _required_text(self.name, "tool-call name")
        if self.provider_call_id is not None:
            _required_text(self.provider_call_id, "tool-call provider_call_id")
        object.__setattr__(
            self, "arguments", FrozenJsonObject.from_mapping(self.arguments)
        )


@dataclass(frozen=True, slots=True)
class ToolResultBlock:
    call_id: str
    output: Mapping[str, object] = field(default_factory=dict)
    is_error: bool = False
    sensitivity: ModelSensitivity | None = None
    sensitivity_provenance: Mapping[str, object] = field(default_factory=dict)
    capability_id: str | None = None
    executor_id: str | None = None
    output_sha256: str | None = None

    def __post_init__(self) -> None:
        _required_text(self.call_id, "tool-result call_id")
        if not isinstance(self.is_error, bool):
            raise TypeError("tool-result is_error must be a boolean")
        if self.sensitivity is not None and not isinstance(
            self.sensitivity, ModelSensitivity
        ):
            raise TypeError("tool-result sensitivity must be ModelSensitivity or None")
        provenance = FrozenJsonObject.from_mapping(self.sensitivity_provenance)
        if (self.sensitivity is None) is bool(provenance):
            raise ValueError(
                "tool-result sensitivity and provenance must be present together"
            )
        if self.is_error and self.sensitivity is not None:
            raise ValueError("error tool results cannot establish sensitivity")
        if (self.capability_id is None) != (self.executor_id is None):
            raise ValueError(
                "tool-result capability and executor lineage must be present together"
            )
        if self.capability_id is not None:
            _required_text(self.capability_id, "tool-result capability_id")
            assert self.executor_id is not None
            _required_text(self.executor_id, "tool-result executor_id")
        if self.output_sha256 is not None and (
            not isinstance(self.output_sha256, str)
            or _SHA256.fullmatch(self.output_sha256) is None
        ):
            raise ValueError("tool-result output_sha256 must be a canonical digest")
        if self.is_error and self.output_sha256 is not None:
            raise ValueError("error tool results cannot establish an output digest")
        object.__setattr__(self, "output", FrozenJsonObject.from_mapping(self.output))
        object.__setattr__(self, "sensitivity_provenance", provenance)


ContentBlock = TextBlock | ToolResultBlock


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    description: str
    input_schema: Mapping[str, object]

    def __post_init__(self) -> None:
        _required_text(self.name, "tool name")
        _required_text(self.description, "tool description")
        object.__setattr__(
            self, "input_schema", FrozenJsonObject.from_mapping(self.input_schema)
        )


@dataclass(frozen=True, slots=True)
class CanonicalMessage:
    role: MessageRole
    content: tuple[ContentBlock, ...] = ()
    tool_calls: tuple[ToolCall, ...] = ()
    provider_id: str | None = None
    provider_metadata: Mapping[str, object] = field(default_factory=dict)
    # Code-owned run status written once with a tool result and rendered after it,
    # unchanged on every later request, so per-step status never edits history.
    run_note: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.role, MessageRole):
            raise TypeError("message role must be a MessageRole")
        if self.run_note is not None:
            _required_text(self.run_note, "message run_note")
            if self.role is not MessageRole.TOOL:
                raise ValueError("only a tool message may carry a run note")
        if self.provider_id is not None:
            _required_text(self.provider_id, "message provider_id")

        content = tuple(self.content)
        tool_calls = tuple(self.tool_calls)
        if not content and not tool_calls:
            raise ValueError("message must contain content or assistant tool calls")
        if any(
            not isinstance(block, (TextBlock, ToolResultBlock)) for block in content
        ):
            raise TypeError("message content contains an unsupported block")
        if any(not isinstance(call, ToolCall) for call in tool_calls):
            raise TypeError("message tool_calls must contain ToolCall records")
        if tool_calls and self.role is not MessageRole.ASSISTANT:
            raise ValueError("only an assistant message may contain tool calls")
        provider_metadata = FrozenJsonObject.from_mapping(self.provider_metadata)
        if (
            provider_metadata or self.provider_id is not None
        ) and self.role is not MessageRole.ASSISTANT:
            raise ValueError(
                "only an assistant message may contain provider identity or metadata"
            )

        has_tool_result = any(isinstance(block, ToolResultBlock) for block in content)
        if self.role is MessageRole.TOOL:
            if not has_tool_result or any(
                not isinstance(block, ToolResultBlock) for block in content
            ):
                raise ValueError("a tool message must contain only tool-result blocks")
        elif has_tool_result:
            raise ValueError("tool-result blocks require the tool message role")

        call_ids = [call.id for call in tool_calls]
        if len(call_ids) != len(set(call_ids)):
            raise ValueError("Duplicate tool-call IDs in one message")
        provider_call_ids = [
            call.provider_call_id
            for call in tool_calls
            if call.provider_call_id is not None
        ]
        if len(provider_call_ids) != len(set(provider_call_ids)):
            raise ValueError("Duplicate provider tool-call IDs in one message")

        object.__setattr__(self, "content", content)
        object.__setattr__(self, "tool_calls", tool_calls)
        object.__setattr__(self, "provider_metadata", provider_metadata)


CACHE_READ_BUDGET_DIVISOR = 10


@dataclass(frozen=True, slots=True)
class ModelUsage:
    """Normalized usage; reasoning and cache counts are subsets, not totals."""

    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_estimate: CostEstimate = field(default_factory=CostEstimate.unavailable)

    def __post_init__(self) -> None:
        token_fields = (
            self.input_tokens,
            self.output_tokens,
            self.reasoning_tokens,
            self.cache_read_tokens,
            self.cache_write_tokens,
        )
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in token_fields
        ):
            raise ValueError("token counts must be non-negative integers")
        if not isinstance(self.cost_estimate, CostEstimate):
            raise TypeError("cost_estimate must be a CostEstimate")

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def budget_tokens(self) -> int:
        """Tokens charged to token limits: cache reads count at a tenth.

        A cached read costs about a tenth of fresh input, so a run that rereads
        its cached prefix each turn is charged for what it adds, not for
        repeating itself.
        """
        cached = min(self.cache_read_tokens, self.input_tokens)
        return self.total_tokens - cached + -(-cached // CACHE_READ_BUDGET_DIVISOR)


# Cost codes that mean the attempt's token counts themselves are unknown, as
# opposed to known tokens without a price (a subscription or unpriced model).
_UNMEASURED_USAGE_CODES = frozenset(
    {"model_attempt_interrupted", "no_model_attempts", "stall_usage_unreported"}
)
_NO_USAGE_REPORTED = "no_usage_reported"
_ATTEMPT_OUTCOME = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")


def usage_unavailable_reason(usage: ModelUsage) -> str | None:
    """Name why usage tokens are unknown, or None when they were reported.

    A priced estimate (complete or partial) was computed from reported
    quantities, so its tokens are known even when they are zero. An unpriced
    estimate is known only when the provider reported tokens. Unknown usage is
    never presented as a measured zero.
    """

    estimate = usage.cost_estimate
    if estimate.status is not CostEstimateStatus.UNAVAILABLE:
        return None
    if estimate.code in _UNMEASURED_USAGE_CODES:
        return estimate.code
    if (
        usage.total_tokens
        or usage.reasoning_tokens
        or usage.cache_read_tokens
        or usage.cache_write_tokens
    ):
        return None
    return _NO_USAGE_REPORTED


def usage_diagnostic(usage: ModelUsage) -> dict[str, object]:
    """Payload-free usage fields; unknown counts and prices are null, never 0."""

    reason = usage_unavailable_reason(usage)
    known = reason is None
    estimate = usage.cost_estimate
    return {
        "usage_status": "reported" if known else "unavailable",
        "usage_unavailable_reason": reason,
        "input_tokens": usage.input_tokens if known else None,
        "output_tokens": usage.output_tokens if known else None,
        "total_tokens": usage.total_tokens if known else None,
        "cache_read_tokens": usage.cache_read_tokens if known else None,
        "cache_write_tokens": usage.cache_write_tokens if known else None,
        "reasoning_tokens": usage.reasoning_tokens if known else None,
        "cost_status": estimate.status.value,
        "cost_code": estimate.code,
        "cost_amount_usd": (
            None
            if estimate.amount_usd is None
            else canonical_decimal(estimate.amount_usd)
        ),
    }


@dataclass(frozen=True, slots=True)
class ModelAttemptRecord:
    """One physical model attempt, copied read-only from the router's accounting.

    Records are diagnostics only. Usage, budgets and ledgers never read them;
    the router's own attempt usage remains the single accounting owner.
    """

    provider_id: str
    candidate_attempt_number: int
    total_attempt_number: int
    duration_ms: int
    outcome: str
    retried: bool
    usage: ModelUsage

    def __post_init__(self) -> None:
        _required_text(self.provider_id, "attempt provider_id")
        for value, field_name in (
            (self.candidate_attempt_number, "candidate_attempt_number"),
            (self.total_attempt_number, "total_attempt_number"),
        ):
            if type(value) is not int or not 1 <= value <= 1_000:
                raise ValueError(f"attempt {field_name} must be a bounded number")
        if type(self.duration_ms) is not int or self.duration_ms < 0:
            raise ValueError("attempt duration_ms must be a non-negative integer")
        if (
            not isinstance(self.outcome, str)
            or _ATTEMPT_OUTCOME.fullmatch(self.outcome) is None
        ):
            raise ValueError("attempt outcome must be a bounded code")
        if not isinstance(self.retried, bool):
            raise TypeError("attempt retried must be boolean")
        if not isinstance(self.usage, ModelUsage):
            raise TypeError("attempt usage must be a ModelUsage record")

    @property
    def usage_unavailable_reason(self) -> str | None:
        return usage_unavailable_reason(self.usage)

    def diagnostic(self) -> dict[str, object]:
        return {
            "provider_id": self.provider_id,
            "candidate_attempt_number": self.candidate_attempt_number,
            "total_attempt_number": self.total_attempt_number,
            "duration_ms": self.duration_ms,
            "outcome": self.outcome,
            "retried": self.retried,
            **usage_diagnostic(self.usage),
        }


@dataclass(frozen=True, slots=True)
class ModelCallPolicy:
    """Finite code-owned model execution, progress, transport and shutdown bounds."""

    max_request_seconds: float = 1200.0
    max_attempt_seconds: float = 900.0
    # Providers can be silent this long while working: keepalives come only about
    # every 30 seconds, and some send a whole tool call at once.
    first_progress_timeout_seconds: float = 180.0
    progress_idle_timeout_seconds: float = 180.0
    input_count_timeout_seconds: float = 15.0
    connect_timeout_seconds: float = 5.0
    # At least the idle window, or the transport ends a quiet stream first.
    read_timeout_seconds: float = 180.0
    write_timeout_seconds: float = 30.0
    pool_timeout_seconds: float = 5.0
    cleanup_timeout_seconds: float = 5.0

    def __post_init__(self) -> None:
        from dataclasses import fields

        for field_info in fields(self):
            name = field_info.name
            value = getattr(self, name)
            maximum = (
                60
                if name == "input_count_timeout_seconds"
                else 30 if name == "cleanup_timeout_seconds" else 3600
            )
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 < value <= maximum
            ):
                raise ValueError(
                    f"{name} must be finite, positive and at most {maximum}"
                )
            object.__setattr__(self, name, float(value))
        if self.max_attempt_seconds > self.max_request_seconds:
            raise ValueError("attempt duration cannot exceed request duration")
        if (
            max(self.first_progress_timeout_seconds, self.progress_idle_timeout_seconds)
            > self.max_attempt_seconds
        ):
            raise ValueError("progress timeout cannot exceed attempt duration")


_DEFAULT_CALL_POLICY = ModelCallPolicy()


@dataclass(frozen=True, slots=True)
class ModelRequest:
    messages: tuple[CanonicalMessage, ...]
    tools: tuple[ToolDefinition, ...] = ()
    response_schema: Mapping[str, object] | None = None
    sensitivity: ModelSensitivity = ModelSensitivity.INTERNAL
    sensitivity_provenance: Mapping[str, object] = field(default_factory=dict)
    allow_parallel_tool_calls: bool | None = None
    # Code-owned allowance for this logical request, including routed attempts.
    max_total_tokens: int | None = None
    max_estimated_cost_usd: Decimal | None = None
    # Input expected to be read from the provider's cache: what the previous
    # request in the run cached. Admission charges it as budgets do.
    expected_cache_read_tokens: int = 0
    # Runtime-only absolute monotonic deadline; never sent to a provider API.
    deadline: float | None = None
    call_policy: ModelCallPolicy = ModelCallPolicy()
    attempt_deadline: float | None = None
    # Run-scoped model-visible handles keyed by canonical ToolCall.id; adapters
    # render them beside each result and the stored transcript never holds them.
    tool_result_refs: Mapping[str, str] = field(default_factory=dict)
    # Source display names and resource native names keyed by full ID; adapters
    # render each in place of the ID in tool results, so the model never sees
    # an ID and the stored transcript never holds a name.
    scope_names: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        messages = tuple(self.messages)
        tools = tuple(self.tools)
        response_schema = (
            None
            if self.response_schema is None
            else FrozenJsonObject.from_mapping(self.response_schema)
        )
        if not messages:
            raise ValueError("model request must contain at least one message")
        if any(not isinstance(message, CanonicalMessage) for message in messages):
            raise TypeError("model request messages must be canonical messages")
        if any(not isinstance(tool, ToolDefinition) for tool in tools):
            raise TypeError("model request tools must be tool definitions")
        tool_names = [tool.name for tool in tools]
        if len(tool_names) != len(set(tool_names)):
            raise ValueError("Duplicate tool definitions in one model request")
        if response_schema is not None:
            if not response_schema:
                raise ValueError("model-request response_schema cannot be empty")
            if len(canonical_json(response_schema)) > 64 * 1_024:
                raise ValueError(
                    "model-request response_schema exceeds its character bound"
                )
        if not isinstance(self.sensitivity, ModelSensitivity):
            raise TypeError("model-request sensitivity must be ModelSensitivity")
        sensitivity_provenance = FrozenJsonObject.from_mapping(
            self.sensitivity_provenance
        )
        if self.allow_parallel_tool_calls is not None and not isinstance(
            self.allow_parallel_tool_calls,
            bool,
        ):
            raise TypeError(
                "model-request allow_parallel_tool_calls must be bool or None"
            )
        if self.max_total_tokens is not None and (
            type(self.max_total_tokens) is not int or self.max_total_tokens < 0
        ):
            raise ValueError("model-request token allowance must be non-negative")
        if (
            type(self.expected_cache_read_tokens) is not int
            or self.expected_cache_read_tokens < 0
        ):
            raise ValueError("model-request expected cache reads must be non-negative")
        if self.max_estimated_cost_usd is not None and (
            not isinstance(self.max_estimated_cost_usd, Decimal)
            or not self.max_estimated_cost_usd.is_finite()
            or self.max_estimated_cost_usd < 0
        ):
            raise ValueError(
                "model-request cost allowance must be finite and non-negative"
            )
        for name in ("deadline", "attempt_deadline"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"model-request {name} must be finite and non-negative"
                )
            if value is not None:
                object.__setattr__(self, name, float(value))
        if (
            self.deadline is not None
            and self.attempt_deadline is not None
            and self.attempt_deadline > self.deadline
        ):
            raise ValueError("attempt deadline cannot exceed logical deadline")
        if not isinstance(self.call_policy, ModelCallPolicy):
            raise TypeError("call_policy must be ModelCallPolicy")
        refs = FrozenJsonObject.from_mapping(self.tool_result_refs)
        if any(
            not isinstance(value, str) or _RESULT_REF.fullmatch(value) is None
            for value in refs.values()
        ):
            raise ValueError("model-request tool_result_refs are invalid")
        object.__setattr__(self, "tool_result_refs", refs)
        if not isinstance(self.scope_names, Mapping):
            raise TypeError("model-request scope_names must be a mapping")
        object.__setattr__(self, "messages", messages)
        object.__setattr__(self, "tools", tools)
        object.__setattr__(self, "response_schema", response_schema)
        object.__setattr__(
            self,
            "sensitivity_provenance",
            sensitivity_provenance,
        )

    def remaining_after(self, usage: ModelUsage) -> ModelRequest:
        """Narrow code-owned allowances by already incurred logical-call usage."""
        from .errors import ModelProviderError, ProviderErrorCode

        cost = self.max_estimated_cost_usd
        tokens = self.max_total_tokens
        reason = None
        if cost is not None:
            if (
                usage.cost_estimate.status is not CostEstimateStatus.COMPLETE
                and usage.cost_estimate.code != "no_model_attempts"
            ):
                reason = ProviderErrorCode.COST_LIMIT_UNPRICED_ROUTE
            cost -= usage.cost_estimate.amount_usd or Decimal("0")
            if cost <= 0:
                reason = ProviderErrorCode.COST_LIMIT_REACHED
        if tokens is not None:
            tokens -= usage.budget_tokens
            if tokens <= 0 and reason is None:
                reason = ProviderErrorCode.TOKEN_LIMIT_REACHED
        if (
            reason is None
            and self.deadline is not None
            and time.monotonic() >= self.deadline
        ):
            reason = ProviderErrorCode.TIMEOUT
        if reason is not None:
            raise ModelProviderError(
                reason, "The model request allowance is exhausted.", usage=usage
            )
        return replace(self, max_total_tokens=tokens, max_estimated_cost_usd=cost)


_RESULT_REF = re.compile(r"r[1-9][0-9]{0,5}\Z")


@dataclass(frozen=True, slots=True)
class ToolResultRefs:
    """Run-scoped model-visible result handles and the calls they name.

    Every tool result in the current run gets ``r1``, ``r2``... in transcript
    order. Only successful capability results are citable as evidence.
    """

    by_call_id: Mapping[str, str]
    call_ids: Mapping[str, str]
    citable: tuple[str, ...]

    def resolve(self, ref: object) -> str | None:
        """Return the canonical call ID one citable ref names, else None."""

        if not isinstance(ref, str) or ref not in self.citable:
            return None
        return self.call_ids[ref]


def tool_result_refs(
    messages: tuple[CanonicalMessage, ...],
    *,
    uncitable_tool_names: frozenset[str] = frozenset(),
) -> ToolResultRefs:
    """Number every current-run tool result in order; one shared definition."""

    names = {call.id: call.name for message in messages for call in message.tool_calls}
    by_call_id: dict[str, str] = {}
    citable: list[str] = []
    for message in messages:
        for block in message.content:
            if not isinstance(block, ToolResultBlock) or block.call_id in by_call_id:
                continue
            ref = f"r{len(by_call_id) + 1}"
            by_call_id[block.call_id] = ref
            if (
                not block.is_error
                and block.call_id in names
                and names[block.call_id] not in uncitable_tool_names
            ):
                citable.append(ref)
    return ToolResultRefs(
        by_call_id=by_call_id,
        call_ids={ref: call_id for call_id, ref in by_call_id.items()},
        citable=tuple(citable),
    )


def model_tool_result(
    block: ToolResultBlock,
    result_ref: str | None,
    scope_names: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Return the one model-facing rendering of a tool result for every adapter."""

    rendered: dict[str, object] = (
        {} if result_ref is None else {"result_ref": result_ref}
    )
    rendered["is_error"] = block.is_error
    output = FrozenJsonObject.from_mapping(block.output).to_dict()
    rendered["output"] = with_scope_names(output, scope_names or {})
    return rendered


# Canonical key suffix -> model-facing key, mirroring the argument keys the
# model sends (``source``, ``tables``...) so results and arguments agree.
_NAME_KEYS = (
    ("source_ids", "sources"),
    ("source_id", "source"),
    ("resource_ids", "tables"),
    ("resource_id", "table"),
)
_IDENTITY_TEXT = re.compile(
    r"(?:source:(?:workspace:)?|catalog-resource:)sha256:[0-9a-f]{64}"
)
# A relationship renders as its tables and key columns; no tool takes its ID.
_RELATIONSHIP_TEXT = re.compile(
    r"(?:relationship:)?catalog-(?:relationship|link):sha256:[0-9a-f]{64}"
)


def _name_key(key: str) -> str:
    for suffix, replacement in _NAME_KEYS:
        if key == suffix or key.endswith("_" + suffix):
            return key[: -len(suffix)] + replacement
    return key


def _holds_relationships(value: object) -> bool:
    if isinstance(value, str):
        return _RELATIONSHIP_TEXT.fullmatch(value) is not None
    return (
        isinstance(value, (list, tuple))
        and bool(value)
        and all(_holds_relationships(item) for item in value)
    )


def _holds_identities(value: object) -> bool:
    if isinstance(value, str):
        return _IDENTITY_TEXT.fullmatch(value) is not None
    return isinstance(value, (list, tuple)) and all(
        isinstance(item, str) and _IDENTITY_TEXT.fullmatch(item) for item in value
    )


def _named_text(text: str, scope_names: Mapping[str, str]) -> str:
    def named(match: re.Match[str]) -> str:
        identity = match.group(0)
        outside = "source" if identity.startswith("source:") else "table"
        return scope_names.get(identity) or f"a {outside} outside this run"

    return _RELATIONSHIP_TEXT.sub("relationship", _IDENTITY_TEXT.sub(named, text))


def with_scope_names(value: object, scope_names: Mapping[str, str]) -> Any:
    """Project every source or resource ID to its name, recursively.

    A key ``x_source_id`` holding an ID becomes ``x_source`` and
    ``x_resource_ids`` becomes ``x_tables``, with the display or native name of
    each ID. An ID the run's scope does not name renders as null, or is dropped
    as a key, so the model never sees an identity it cannot use; inside longer
    text it is replaced by a phrase. A key holding a relationship or link ID is
    dropped. Other values are copied as they are: a query result's own
    ``source_id`` column keeps its name and its value.
    """

    if isinstance(value, Mapping):
        rendered: dict[object, object] = {}
        for key, item in value.items():
            if _holds_relationships(item):
                continue
            if isinstance(key, str):
                if _IDENTITY_TEXT.fullmatch(key):
                    if key not in scope_names:
                        continue
                    key = scope_names[key]
                elif _holds_identities(item) and _name_key(key) not in value:
                    key = _name_key(key)
            rendered[key] = with_scope_names(item, scope_names)
        return rendered
    if isinstance(value, (list, tuple)):
        return type(value)(with_scope_names(item, scope_names) for item in value)
    if isinstance(value, str) and "sha256:" in value:
        if _IDENTITY_TEXT.fullmatch(value):
            return scope_names.get(value)
        return _named_text(value, scope_names)
    return value


@dataclass(frozen=True, slots=True)
class ModelResponse:
    finish_reason: FinishReason
    text: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    usage: ModelUsage = field(default_factory=ModelUsage)
    request_input_tokens: int | None = None
    provider_id: str | None = None
    provider_response_id: str | None = None
    provider_metadata: Mapping[str, object] = field(default_factory=dict)
    # The router's read-only per-attempt diagnostics; None from a bare provider.
    attempts: tuple[ModelAttemptRecord, ...] | None = field(
        default=None, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.finish_reason, FinishReason):
            raise TypeError("finish_reason must be a FinishReason")
        if self.text is not None:
            _required_text(self.text, "model-response text")
        tool_calls = tuple(self.tool_calls)
        if any(not isinstance(call, ToolCall) for call in tool_calls):
            raise TypeError("model-response tool_calls must be ToolCall records")
        if self.text is None and not tool_calls:
            raise ValueError("model response must contain text or tool calls")
        call_ids = [call.id for call in tool_calls]
        if len(call_ids) != len(set(call_ids)):
            raise ValueError("Duplicate tool-call IDs in one model response")
        provider_call_ids = [
            call.provider_call_id
            for call in tool_calls
            if call.provider_call_id is not None
        ]
        if len(provider_call_ids) != len(set(provider_call_ids)):
            raise ValueError("Duplicate provider tool-call IDs in one model response")
        if tool_calls and self.finish_reason is not FinishReason.TOOL_CALLS:
            raise ValueError("tool calls require the tool_calls finish reason")
        if not tool_calls and self.finish_reason is FinishReason.TOOL_CALLS:
            raise ValueError("tool_calls finish reason requires at least one tool call")
        if not isinstance(self.usage, ModelUsage):
            raise TypeError("usage must be a ModelUsage record")
        request_input_tokens = self.request_input_tokens
        if request_input_tokens is None:
            request_input_tokens = self.usage.input_tokens
        if (
            not isinstance(request_input_tokens, int)
            or isinstance(request_input_tokens, bool)
            or request_input_tokens < 0
        ):
            raise ValueError("request_input_tokens must be a non-negative integer")
        if self.provider_response_id is not None:
            _required_text(self.provider_response_id, "provider_response_id")
        if self.provider_id is not None:
            _required_text(self.provider_id, "model-response provider_id")
        if self.attempts is not None:
            attempts = tuple(self.attempts)
            if any(not isinstance(item, ModelAttemptRecord) for item in attempts):
                raise TypeError("model-response attempts must be attempt records")
            object.__setattr__(self, "attempts", attempts)
        object.__setattr__(self, "tool_calls", tool_calls)
        object.__setattr__(self, "request_input_tokens", request_input_tokens)
        object.__setattr__(
            self,
            "provider_metadata",
            FrozenJsonObject.from_mapping(self.provider_metadata),
        )


@dataclass(frozen=True, slots=True)
class ModelTextDelta:
    """One ordered non-empty text fragment from a streaming provider."""

    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text:
            raise ValueError("model text delta must be a non-empty string")


@dataclass(frozen=True, slots=True)
class ModelToolCallDelta:
    """One ordered fragment of a provider tool call's JSON arguments."""

    index: int
    arguments_delta: str
    id: str | None = None
    name: str | None = None
    provider_call_id: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.index, int)
            or isinstance(self.index, bool)
            or self.index < 0
        ):
            raise ValueError("tool-call delta index must be non-negative")
        if not isinstance(self.arguments_delta, str):
            raise TypeError("tool-call arguments_delta must be a string")
        for value, field_name in (
            (self.id, "tool-call delta id"),
            (self.name, "tool-call delta name"),
            (self.provider_call_id, "tool-call delta provider_call_id"),
        ):
            if value is not None:
                _required_text(value, field_name)


@dataclass(frozen=True, slots=True)
class ModelStreamCompleted:
    """Terminal stream event carrying the same canonical response as generate."""

    response: ModelResponse

    def __post_init__(self) -> None:
        if not isinstance(self.response, ModelResponse):
            raise TypeError("stream completion response must be ModelResponse")


@dataclass(frozen=True, slots=True)
class ModelStreamRestarted:
    """The attempt stalled and is replayed: discard the text streamed so far."""


ModelStreamEvent = (
    ModelTextDelta | ModelToolCallDelta | ModelStreamRestarted | ModelStreamCompleted
)
