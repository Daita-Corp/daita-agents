"""Setup-time model discovery for providers that can list an account's models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeGuard

from .provider_definitions import ProviderDefinition, provider_definition

MAX_DISCOVERED_MODELS = 500
_MAX_NAME = 120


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


def _definition_with_discovery(provider: str) -> ProviderDefinition:
    definition = provider_definition(provider)
    if definition is None or definition.model_discovery is None:
        raise ValueError(f"{provider} cannot list its models; enter a model ID")
    return definition


async def discover_models(
    *, provider: str, base_url: str, profile: str | None = None
) -> tuple[DiscoveredModel, ...]:
    """List the models this computer's account can choose for one endpoint."""

    discovery = _definition_with_discovery(provider).model_discovery
    assert discovery is not None
    return (await discovery.list_models(base_url, profile))[:MAX_DISCOVERED_MODELS]


async def model_access_warning(
    *, provider: str, base_url: str, model: str, profile: str | None = None
) -> str | None:
    """Return a warning when the platform reports no access agreement yet."""

    discovery = _definition_with_discovery(provider).model_discovery
    assert discovery is not None
    return await discovery.access_warning(base_url, model, profile)


__all__ = [
    "MAX_DISCOVERED_MODELS",
    "DiscoveredModel",
    "admissible_model_id",
    "clean_label",
    "discover_models",
    "model_access_warning",
]
