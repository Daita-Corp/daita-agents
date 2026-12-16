"""Setup-time model discovery for providers that can list an account's models."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypeGuard

from .provider_definitions import ModelDiscovery, provider_definition

MAX_DISCOVERED_MODELS = 500
_MAX_NAME = 120
MODELS_DEV_URL = "https://models.dev/api.json"
MODELS_DEV_SOURCE = "models.dev"
_LISTING_SECONDS = 10.0
_LISTING_MAX_BYTES = 32 * 1_024 * 1_024
_MAX_CONTEXT_TOKENS = 10_000_000
_MAX_PREFILLED_OUTPUT_TOKENS = 128_000


@dataclass(frozen=True, slots=True)
class DiscoveredModel:
    """One model a provider account reports, as untrusted display data."""

    model_id: str
    name: str
    vendor: str
    # Deprecated by the platform; AWS charges more during extended access.
    older: bool = False
    # The reviewed `vendor:model` whose limits were prefilled, if any.
    limits_from: str | None = None
    context_window_tokens: int | None = None
    max_output_tokens: int | None = None
    # Levels the platform reports for this model; None means it reports none
    # and the provider definition decides.
    reasoning_efforts: tuple[str, ...] | None = None


def clean_label(value: object, fallback: str) -> str:
    """Bound one remote label and drop control characters before display."""

    if not isinstance(value, str):
        return fallback
    text = "".join(
        character
        for character in value
        if character.isprintable() and character not in "\x1b\x7f"
    ).strip()
    return text[:_MAX_NAME] or fallback


def admissible_model_id(value: object) -> TypeGuard[str]:
    return (
        isinstance(value, str)
        and 0 < len(value) <= 200
        and all(
            not character.isspace() and 32 < ord(character) < 127 for character in value
        )
    )


def admissible_limits(context: object, output: object) -> tuple[int, int] | None:
    """Range-check one published context window and output limit."""

    if (
        type(context) is int
        and type(output) is int
        and 1_024 <= context <= _MAX_CONTEXT_TOKENS
        and output >= 1
    ):
        return context, output
    return None


def prefilled_output_tokens(context: int, output: int) -> int:
    """Suggest an output limit that leaves room for input.

    Many models publish one near their whole context window, and Daita reserves
    the output limit out of the input space. Setup can still change it.
    """

    return min(output, context // 3, _MAX_PREFILLED_OUTPUT_TOKENS)


async def published_limits(provider_key: str) -> dict[str, tuple[int, int]]:
    """Context and output limits models.dev publishes for one provider's IDs.

    Setup-time help only: values are untrusted, range-checked, shown to the
    person before saving, and any failure returns nothing so setup asks.
    """

    try:
        body = await asyncio.wait_for(_fetch_models_dev(), _LISTING_SECONDS)
        provider = json.loads(body).get(provider_key)
        models = provider.get("models") if isinstance(provider, Mapping) else None
    except Exception:
        return {}
    if not isinstance(models, Mapping):
        return {}
    limits: dict[str, tuple[int, int]] = {}
    for model_id, entry in models.items():
        limit = entry.get("limit") if isinstance(entry, Mapping) else None
        if not admissible_model_id(model_id) or not isinstance(limit, Mapping):
            continue
        found = admissible_limits(limit.get("context"), limit.get("output"))
        if found is not None and found[1] <= found[0]:
            limits[model_id] = found
    return limits


async def _fetch_models_dev() -> bytes:
    return await fetch_bounded(MODELS_DEV_URL)


async def fetch_bounded(url: str, query: Mapping[str, object] | None = None) -> bytes:
    """Read one public listing with a time and size bound and no redirects.

    A `query` is posted as JSON, for services that take one.
    """

    import httpx

    body = bytearray()
    async with httpx.AsyncClient(
        timeout=_LISTING_SECONDS, follow_redirects=False
    ) as client:
        async with client.stream(
            "GET" if query is None else "POST", url, json=query
        ) as response:
            response.raise_for_status()
            async for chunk in response.aiter_bytes():
                body += chunk
                if len(body) > _LISTING_MAX_BYTES:
                    raise ValueError("model listing exceeds its bound")
    return bytes(body)


def _discovery(provider: str, base_url: str | None) -> tuple[ModelDiscovery, str]:
    definition = provider_definition(provider)
    if definition is None or definition.model_discovery is None:
        raise ValueError(f"{provider} cannot list its models; enter a model ID")
    endpoint = base_url or definition.default_endpoint
    if endpoint is None:
        raise ValueError(f"{provider} requires an explicit base URL")
    return definition.model_discovery, endpoint


async def discover_models(
    *, provider: str, base_url: str | None = None, profile: str | None = None
) -> tuple[DiscoveredModel, ...]:
    """List the models this computer's account can choose for one endpoint."""

    discovery, endpoint = _discovery(provider, base_url)
    return (await discovery.list_models(endpoint, profile))[:MAX_DISCOVERED_MODELS]


async def model_access_warning(
    *,
    provider: str,
    base_url: str | None = None,
    model: str,
    profile: str | None = None,
) -> str | None:
    """Warn when the platform reports no access agreement yet, or a local server
    runs the model with a small context window, which loads the model.
    """

    discovery, endpoint = _discovery(provider, base_url)
    return await discovery.access_warning(endpoint, model, profile)


__all__ = [
    "MAX_DISCOVERED_MODELS",
    "MODELS_DEV_SOURCE",
    "published_limits",
    "DiscoveredModel",
    "admissible_limits",
    "admissible_model_id",
    "clean_label",
    "discover_models",
    "fetch_bounded",
    "model_access_warning",
    "prefilled_output_tokens",
]
