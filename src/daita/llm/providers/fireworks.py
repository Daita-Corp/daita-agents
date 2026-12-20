"""Configure the OpenAI-compatible chat adapter for Fireworks and its catalog."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping

from ..discovery import (
    MODELS_DEV_SOURCE,
    MODELS_DEV_URL,
    DiscoveredModel,
    admissible_limits,
    admissible_model_id,
    clean_label,
    fetch_bounded,
    prefilled_output_tokens,
)
from ..models import ModelRequest
from ..provider_definitions import reasoning_efforts, supports_builtin_request_policy
from .openai_compatible.adapter import (
    OpenAICompatibleProvider,
    _OpenAICompatibleClient,
)

FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"


class FireworksProvider(OpenAICompatibleProvider):
    _replays_reasoning_content = True

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = FIREWORKS_BASE_URL,
        max_tokens: int = 1_024,
        reasoning_effort: str | None = None,
        client: _OpenAICompatibleClient | None = None,
        id_factory: Callable[[str], str] | None = None,
    ) -> None:
        super().__init__(
            model,
            provider="fireworks",
            base_url=base_url,
            api_key=api_key,
            max_tokens=max_tokens,
            client=client,
            id_factory=id_factory,
        )
        if reasoning_effort is not None and reasoning_effort not in reasoning_efforts(
            "fireworks", self.model
        ):
            raise ValueError("unsupported Fireworks reasoning_effort")
        self._reasoning_effort = reasoning_effort

    def supports_request_policy(self, request: ModelRequest) -> bool:
        return supports_builtin_request_policy("fireworks", request)

    def _request_arguments(self, request: ModelRequest) -> dict[str, object]:
        arguments = super()._request_arguments(request)
        if self._reasoning_effort is not None:
            arguments["reasoning_effort"] = self._reasoning_effort
        return arguments


def _accepted_efforts(entry: Mapping[str, object]) -> tuple[str, ...]:
    options = entry.get("reasoning_options")
    accepted: set[object] = set()
    for option in options if isinstance(options, list) else ():
        if not isinstance(option, Mapping):
            continue
        values = option.get("values")
        if option.get("type") == "toggle":
            accepted.add("none")  # Thinking can be turned off.
        elif option.get("type") == "effort" and isinstance(values, list):
            accepted.update(value for value in values if isinstance(value, str))
    return tuple(level for level in reasoning_efforts("fireworks") if level in accepted)


def discovered_rows(models: object) -> tuple[DiscoveredModel, ...]:
    """Keep models that call tools: models before routers, by vendor, newest first."""

    rows: list[tuple[str, DiscoveredModel]] = []
    for model_id, entry in models.items() if isinstance(models, Mapping) else ():
        if (
            not admissible_model_id(model_id)
            or not isinstance(entry, Mapping)
            or entry.get("tool_call") is not True
        ):
            continue
        limit = entry.get("limit")
        limits = (
            admissible_limits(limit.get("context"), limit.get("output"))
            if isinstance(limit, Mapping)
            else None
        )
        # Reads "vendor/model"; the ID itself always starts "accounts/fireworks".
        origin = entry.get("canonical_model_id")
        vendor = origin.partition("/")[0] if isinstance(origin, str) else None
        rows.append(
            (
                str(entry.get("release_date")),
                DiscoveredModel(
                    model_id=model_id,
                    name=clean_label(entry.get("name"), model_id),
                    vendor=clean_label(vendor, "Fireworks"),
                    older=entry.get("status") == "deprecated",
                    limits_from=None if limits is None else MODELS_DEV_SOURCE,
                    context_window_tokens=None if limits is None else limits[0],
                    max_output_tokens=(
                        None if limits is None else prefilled_output_tokens(*limits)
                    ),
                    reasoning_efforts=_accepted_efforts(entry),
                ),
            )
        )
    rows.sort(key=lambda item: item[0], reverse=True)
    return tuple(
        sorted(
            (row for _, row in rows),
            key=lambda row: (
                row.older,
                "/routers/" in row.model_id,
                row.vendor.lower(),
            ),
        )
    )


async def list_models() -> tuple[DiscoveredModel, ...]:
    """Read Fireworks' models from models.dev: its own list needs an API key."""

    try:
        catalog = json.loads(await fetch_bounded(MODELS_DEV_URL))
        return discovered_rows(catalog["fireworks-ai"]["models"])
    except Exception:
        raise ValueError(
            "Fireworks models could not be listed. Check the connection, or enter "
            "a model ID instead."
        ) from None


__all__ = ["FIREWORKS_BASE_URL", "FireworksProvider", "list_models"]
