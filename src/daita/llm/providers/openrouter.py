"""Configure the OpenAI-compatible chat adapter for OpenRouter and its catalog."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import datetime
from decimal import Decimal

from ..discovery import (
    DiscoveredModel,
    admissible_limits,
    admissible_model_id,
    clean_label,
    fetch_bounded,
)
from ..models import ModelRequest, ModelResponse, ModelUsage
from ..pricing import provider_reported_cost_estimate
from ..provider_definitions import reasoning_efforts, supports_builtin_request_policy
from ._fields import field as _field
from .openai_compatible.adapter import (
    OpenAICompatibleProvider,
    _decode_usage,
    _normalize_error,
    _OpenAICompatibleClient,
    _validate_base_url,
)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
LIMITS_SOURCE = "OpenRouter"
_CHAT_ENDPOINT = "/api/v1/chat/completions"
# Many models publish an output limit near their whole context window, and Daita
# reserves the output limit out of the input space. Setup can still change it.
_MAX_PREFILLED_OUTPUT_TOKENS = 128_000


class _ReportedError(Exception):
    """An error OpenRouter returned in the body of a successful response."""

    def __init__(self, code: object) -> None:
        super().__init__("OpenRouter reported an error")
        self.code = code


class OpenRouterProvider(OpenAICompatibleProvider):
    _replays_reasoning_details = True

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = OPENROUTER_BASE_URL,
        max_tokens: int = 1_024,
        reasoning_effort: str | None = None,
        client: _OpenAICompatibleClient | None = None,
        id_factory: Callable[[str], str] | None = None,
    ) -> None:
        super().__init__(
            model,
            provider="openrouter",
            base_url=base_url,
            api_key=api_key,
            max_tokens=max_tokens,
            client=client,
            id_factory=id_factory,
        )
        if reasoning_effort is not None and reasoning_effort not in reasoning_efforts(
            "openrouter", self.model
        ):
            raise ValueError("unsupported OpenRouter reasoning_effort")
        self._reasoning_effort = reasoning_effort

    def supports_request_policy(self, request: ModelRequest) -> bool:
        return supports_builtin_request_policy("openrouter", request)

    def _request_arguments(self, request: ModelRequest) -> dict[str, object]:
        arguments = super()._request_arguments(request)
        extra: dict[str, object] = {}
        if self._reasoning_effort is not None:
            extra["reasoning"] = {"effort": self._reasoning_effort}
        if self.model.startswith(("anthropic/", "~anthropic/")):
            # Other vendors cache on their own; Claude caches only when asked.
            extra["cache_control"] = {"type": "ephemeral"}
        if extra:
            arguments["extra_body"] = extra
        return arguments

    def _decode_response(
        self, response: object, *, requested_at: datetime | None = None
    ) -> ModelResponse:
        error = _field(response, "error", None)
        if error is not None:
            raise _normalize_error(
                _ReportedError(_field(error, "code", None)), self.provider
            )
        return super()._decode_response(response, requested_at=requested_at)

    def _decode_usage(self, value: object) -> ModelUsage:
        usage = _decode_usage(value)
        cost = _field(value, "cost", None)
        # With the account's own vendor key, `cost` omits what the vendor charges.
        if cost is None or _field(value, "is_byok", False) is True:
            return usage
        if not isinstance(cost, (int, float)) or isinstance(cost, bool) or cost < 0:
            raise ValueError("OpenRouter usage has an invalid USD charge")
        return replace(
            usage,
            cost_estimate=provider_reported_cost_estimate(
                Decimal(str(cost)), currency="USD", unit="request"
            ),
        )


def _accepted_efforts(entry: Mapping[str, object]) -> tuple[str, ...]:
    reasoning = entry.get("reasoning")
    if not isinstance(reasoning, Mapping) or "supported_efforts" not in reasoning:
        return ()
    levels = reasoning_efforts("openrouter")
    supported = reasoning["supported_efforts"]
    if supported is None:  # Documented as: every level is accepted.
        return levels
    if not isinstance(supported, list):
        return ()
    return tuple(level for level in levels if level in supported)


def discovered_rows(entries: object) -> tuple[DiscoveredModel, ...]:
    """Keep models that chat and call tools: supported before retiring, by vendor."""

    rows: list[DiscoveredModel] = []
    for entry in entries if isinstance(entries, list) else ():
        if not isinstance(entry, Mapping):
            continue
        model_id = entry.get("id")
        if (
            not admissible_model_id(model_id)
            or "tools" not in (entry.get("supported_parameters") or ())
            # Batch-only variants list another endpoint.
            or _CHAT_ENDPOINT not in (entry.get("endpoints") or ())
        ):
            continue
        top = entry.get("top_provider")
        limits = admissible_limits(
            entry.get("context_length"),
            top.get("max_completion_tokens") if isinstance(top, Mapping) else None,
        )
        # Names read "Vendor: Model".
        vendor, separator, name = clean_label(entry.get("name"), model_id).partition(
            ": "
        )
        rows.append(
            DiscoveredModel(
                model_id=model_id,
                name=name if separator else vendor,
                vendor=vendor if separator else model_id.partition("/")[0],
                older=entry.get("expiration_date") is not None,
                limits_from=None if limits is None else LIMITS_SOURCE,
                context_window_tokens=None if limits is None else limits[0],
                max_output_tokens=(
                    None
                    if limits is None
                    else min(limits[1], limits[0] // 3, _MAX_PREFILLED_OUTPUT_TOKENS)
                ),
                reasoning_efforts=_accepted_efforts(entry),
            )
        )
    # Stable: the catalog is newest first, which stays true within a vendor.
    return tuple(sorted(rows, key=lambda row: (row.older, row.vendor.lower())))


async def list_models(base_url: str) -> tuple[DiscoveredModel, ...]:
    """Read the public catalog, which needs no API key."""

    url = f"{_validate_base_url(base_url)}/models"
    try:
        return discovered_rows(json.loads(await fetch_bounded(url))["data"])
    except Exception:
        raise ValueError(
            "OpenRouter could not list its models. Check the connection, or enter "
            "a model ID instead."
        ) from None


__all__ = ["OPENROUTER_BASE_URL", "OpenRouterProvider", "list_models"]
