"""Immutable definitions for Daita's statically supported model providers."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

from .._json_schema import PROJECTED_SCHEMA_KEYWORDS
from .models import ModelRequest
from .protocols import ManagedModelProvider

if TYPE_CHECKING:
    from .discovery import DiscoveredModel

_PROVIDER_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}\Z")
_PORTABLE_TOOL_KEYWORDS = frozenset(
    {
        "type",
        "enum",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "minItems",
        "maxItems",
    }
)


class AuthenticationMode(str, Enum):
    API_KEY = "api_key"
    CODEX_SUBSCRIPTION = "codex_subscription"
    OFFICIAL_CLIENT = "official_client"
    LOCAL = "local"
    # The platform's own credential chain resolves identity; nothing is saved.
    PLATFORM_IDENTITY = "platform_identity"


class EndpointMode(str, Enum):
    FIXED = "fixed"
    OPTIONAL_OVERRIDE = "optional_override"
    REQUIRED = "required"


@dataclass(frozen=True, slots=True)
class ProviderConstruction:
    model: str
    api_key: str | None
    subscription_credential: str | None
    credential_updater: Callable[[str], Awaitable[None]] | None
    base_url: str | None
    max_output_tokens: int
    reasoning_effort: str | None = None


ProviderConstructor = Callable[[ProviderConstruction], ManagedModelProvider]


class ModelDiscovery(Protocol):
    """Setup-time listing of the models one endpoint's account can use."""

    async def list_models(
        self, base_url: str, profile: str | None
    ) -> tuple[DiscoveredModel, ...]: ...

    async def access_warning(
        self, base_url: str, model: str, profile: str | None
    ) -> str | None: ...


RequestPolicySupport = Callable[[ModelRequest], bool]


@dataclass(frozen=True, slots=True)
class ProviderDefinition:
    id: str
    display_name: str
    authentication: AuthenticationMode
    endpoint: EndpointMode
    constructor: ProviderConstructor
    supports_request_policy: RequestPolicySupport
    profile_supports_parallel_tools: bool
    profile_supports_structured_output: bool
    profile_supports_streaming: bool
    profile_supports_reasoning: bool
    default_endpoint: str | None = None
    subscription_client: str | None = None
    subscription_login_command: str | None = None
    tool_schema_keywords: frozenset[str] = _PORTABLE_TOOL_KEYWORDS
    tool_schema_nullable_types: bool = False
    # Provider-native reasoning levels a route may pin; empty means none.
    reasoning_efforts: tuple[str, ...] = ()
    # Reviewed models whose accepted levels differ from the provider's list.
    model_reasoning_efforts: Mapping[str, tuple[str, ...]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    # Platforms serving other vendors' models map a native model ID to the
    # reviewed `vendor:model` it runs, or None when no reviewed model matches.
    reviewed_model: Callable[[str], str | None] | None = None
    # Builds a required endpoint from a region a person types during setup.
    endpoint_template: str | None = None
    model_discovery: ModelDiscovery | None = None
    # Platform identity routes that can name a local profile: turns the name
    # typed in setup into the credential document saved in the keychain.
    profile_credential: Callable[[str], str] | None = None
    # The adapter moves thinking a model writes out of its answers, so setup
    # offers to show it.
    separates_thinking: bool = False

    def reasoning_efforts_for(self, model: str | None) -> tuple[str, ...]:
        if model is None:
            return self.reasoning_efforts
        if self.reviewed_model is not None:
            vendor_model = self.reviewed_model(model)
            if vendor_model is None:
                return ()
            vendor, _, name = vendor_model.partition(":")
            return reasoning_efforts(vendor, name)
        return self.model_reasoning_efforts.get(model, self.reasoning_efforts)

    @property
    def requires_saved_credential(self) -> bool:
        return self.authentication in {
            AuthenticationMode.API_KEY,
            AuthenticationMode.CODEX_SUBSCRIPTION,
        }

    def construct(self, values: ProviderConstruction) -> ManagedModelProvider:
        if self.endpoint is EndpointMode.FIXED and values.base_url is not None:
            raise ValueError(f"{self.id} uses its fixed endpoint")
        if self.endpoint is EndpointMode.REQUIRED and values.base_url is None:
            raise ValueError(f"{self.id} requires an endpoint")
        if self.authentication is not AuthenticationMode.CODEX_SUBSCRIPTION:
            if values.subscription_credential is not None:
                raise ValueError(
                    "subscription_credential is only accepted by subscription providers"
                )
            if values.credential_updater is not None:
                raise ValueError("credential_updater is only accepted by Codex")
        if self.authentication is AuthenticationMode.CODEX_SUBSCRIPTION:
            if values.api_key is not None:
                raise ValueError("codex does not accept an API key")
            if values.subscription_credential is None:
                raise ValueError("codex requires a Daita subscription login")
        elif self.authentication is AuthenticationMode.OFFICIAL_CLIENT:
            if values.api_key is not None:
                raise ValueError(
                    f"{self.id} uses the official client's subscription login"
                )
        elif self.authentication is AuthenticationMode.PLATFORM_IDENTITY:
            # The only credential is a saved profile document, never a key.
            if values.api_key is not None and self.profile_credential is None:
                raise ValueError(f"{self.id} uses the platform's own credentials")
        if (
            values.reasoning_effort is not None
            and values.reasoning_effort not in self.reasoning_efforts_for(values.model)
        ):
            raise ValueError(
                f"{self.id} does not accept reasoning effort "
                f"{values.reasoning_effort!r}"
            )
        base_url = values.base_url
        if base_url is None:
            base_url = self.default_endpoint
        return self.constructor(
            ProviderConstruction(
                model=values.model,
                api_key=values.api_key,
                subscription_credential=values.subscription_credential,
                credential_updater=values.credential_updater,
                base_url=base_url,
                max_output_tokens=values.max_output_tokens,
                reasoning_effort=values.reasoning_effort,
            )
        )


def _all_requests(_request: ModelRequest) -> bool:
    return True


def _no_parallel_override(request: ModelRequest) -> bool:
    return request.allow_parallel_tool_calls is None


def _official_client_request(request: ModelRequest) -> bool:
    return request.response_schema is None or not request.tools


def _openai(values: ProviderConstruction) -> ManagedModelProvider:
    from .providers.openai import OpenAIProvider

    return OpenAIProvider(
        values.model,
        api_key=values.api_key,
        max_output_tokens=values.max_output_tokens,
        reasoning_effort=values.reasoning_effort,
    )


def _anthropic(values: ProviderConstruction) -> ManagedModelProvider:
    from .providers.anthropic import AnthropicProvider

    return AnthropicProvider(
        values.model,
        api_key=values.api_key,
        max_tokens=values.max_output_tokens,
        reasoning_effort=values.reasoning_effort,
    )


def _gemini(values: ProviderConstruction) -> ManagedModelProvider:
    from .providers.gemini import GeminiProvider

    return GeminiProvider(
        values.model,
        api_key=values.api_key,
        max_output_tokens=values.max_output_tokens,
        reasoning_effort=values.reasoning_effort,
    )


def _grok(values: ProviderConstruction) -> ManagedModelProvider:
    from .providers.grok import GrokProvider

    return GrokProvider(
        values.model,
        api_key=values.api_key,
        max_tokens=values.max_output_tokens,
    )


def _ollama(values: ProviderConstruction) -> ManagedModelProvider:
    from .providers.ollama import OllamaProvider

    assert values.base_url is not None
    return OllamaProvider(
        values.model,
        base_url=values.base_url,
        api_key=values.api_key or "ollama",
        max_tokens=values.max_output_tokens,
    )


class _OllamaDiscovery:
    async def list_models(
        self, base_url: str, profile: str | None
    ) -> tuple[DiscoveredModel, ...]:
        from .providers.ollama import list_models

        return await list_models(base_url)

    async def access_warning(
        self, base_url: str, model: str, profile: str | None
    ) -> str | None:
        from .providers.ollama import context_warning

        return await context_warning(base_url, model)


def _ollama_cloud(values: ProviderConstruction) -> ManagedModelProvider:
    from .providers.ollama import OllamaCloudProvider

    assert values.base_url is not None
    return OllamaCloudProvider(
        values.model,
        api_key=values.api_key,
        base_url=values.base_url,
        max_tokens=values.max_output_tokens,
        reasoning_effort=values.reasoning_effort,
    )


class _OllamaCloudDiscovery:
    async def list_models(
        self, base_url: str, profile: str | None
    ) -> tuple[DiscoveredModel, ...]:
        from .providers.ollama import list_cloud_models

        return await list_cloud_models(base_url)

    async def access_warning(
        self, base_url: str, model: str, profile: str | None
    ) -> str | None:
        return None  # Ollama reports no per-account access before a call.


def _codex(values: ProviderConstruction) -> ManagedModelProvider:
    from .providers.codex import CodexSubscriptionProvider

    assert values.subscription_credential is not None
    return CodexSubscriptionProvider(
        values.model,
        credential=values.subscription_credential,
        credential_updater=values.credential_updater,
        max_output_tokens=values.max_output_tokens,
        reasoning_effort=values.reasoning_effort,
    )


def _claude_code(values: ProviderConstruction) -> ManagedModelProvider:
    from .providers.subscription_cli import ClaudeCodeSubscriptionProvider

    return ClaudeCodeSubscriptionProvider(
        values.model,
        max_output_tokens=values.max_output_tokens,
        reasoning_effort=values.reasoning_effort,
    )


def _bedrock(values: ProviderConstruction) -> ManagedModelProvider:
    from .providers.bedrock import BedrockProvider

    assert values.base_url is not None
    return BedrockProvider(
        values.model,
        base_url=values.base_url,
        credential=values.api_key,
        max_tokens=values.max_output_tokens,
        reasoning_effort=values.reasoning_effort,
    )


def _bedrock_profile_credential(profile: str) -> str:
    from .providers.bedrock.identity import profile_document

    return profile_document(profile)


def _bedrock_reviewed_model(model: str) -> str | None:
    from .providers.bedrock.identity import reviewed_model_id

    return reviewed_model_id(model)


class _BedrockDiscovery:
    async def list_models(
        self, base_url: str, profile: str | None
    ) -> tuple[DiscoveredModel, ...]:
        from .providers.bedrock.discovery import list_models

        return await list_models(base_url, profile)

    async def access_warning(
        self, base_url: str, model: str, profile: str | None
    ) -> str | None:
        from .providers.bedrock.discovery import access_warning

        return await access_warning(base_url, model, profile)


def _openrouter(values: ProviderConstruction) -> ManagedModelProvider:
    from .providers.openrouter import OpenRouterProvider

    assert values.base_url is not None
    return OpenRouterProvider(
        values.model,
        api_key=values.api_key,
        base_url=values.base_url,
        max_tokens=values.max_output_tokens,
        reasoning_effort=values.reasoning_effort,
    )


class _OpenRouterDiscovery:
    async def list_models(
        self, base_url: str, profile: str | None
    ) -> tuple[DiscoveredModel, ...]:
        from .providers.openrouter import list_models

        return await list_models(base_url)

    async def access_warning(
        self, base_url: str, model: str, profile: str | None
    ) -> str | None:
        return None  # OpenRouter reports no per-account access before a call.


def _fireworks(values: ProviderConstruction) -> ManagedModelProvider:
    from .providers.fireworks import FireworksProvider

    assert values.base_url is not None
    return FireworksProvider(
        values.model,
        api_key=values.api_key,
        base_url=values.base_url,
        max_tokens=values.max_output_tokens,
        reasoning_effort=values.reasoning_effort,
    )


class _FireworksDiscovery:
    async def list_models(
        self, base_url: str, profile: str | None
    ) -> tuple[DiscoveredModel, ...]:
        from .providers.fireworks import list_models

        return await list_models()

    async def access_warning(
        self, base_url: str, model: str, profile: str | None
    ) -> str | None:
        return None  # Fireworks reports no per-account access before a call.


def _grok_build(values: ProviderConstruction) -> ManagedModelProvider:
    from .providers.subscription_cli import GrokBuildSubscriptionProvider

    return GrokBuildSubscriptionProvider(
        values.model,
        max_output_tokens=values.max_output_tokens,
        reasoning_effort=values.reasoning_effort,
    )


PROVIDER_DEFINITIONS = (
    ProviderDefinition(
        "openai",
        "OpenAI API",
        AuthenticationMode.API_KEY,
        EndpointMode.FIXED,
        _openai,
        _all_requests,
        False,
        False,
        True,
        False,
        tool_schema_keywords=PROJECTED_SCHEMA_KEYWORDS,
        tool_schema_nullable_types=True,
        # Levels the Responses API names as supported for each reviewed model,
        # checked live on 2026-11-05 and 2026-12-08; none accepts "minimal".
        reasoning_efforts=("none", "low", "medium", "high", "xhigh", "max"),
        model_reasoning_efforts=MappingProxyType(
            {
                model: ("low", "medium", "high", "xhigh", "max")
                for model in (
                    "gpt-6-astra",
                    "gpt-6.2-astra",
                    "gpt-6.2-sol",
                    "gpt-6.1-sol",
                )
            }
        ),
    ),
    ProviderDefinition(
        "anthropic",
        "Anthropic API",
        AuthenticationMode.API_KEY,
        EndpointMode.FIXED,
        _anthropic,
        _no_parallel_override,
        False,
        False,
        True,
        False,
        tool_schema_keywords=PROJECTED_SCHEMA_KEYWORDS,
        tool_schema_nullable_types=True,
        reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
        # Checked live on 2026-11-05: Haiku 4.5 rejects the effort parameter.
        model_reasoning_efforts=MappingProxyType({"claude-haiku-4-5-20251001": ()}),
    ),
    ProviderDefinition(
        "gemini",
        "Gemini API",
        AuthenticationMode.API_KEY,
        EndpointMode.FIXED,
        _gemini,
        _no_parallel_override,
        False,
        False,
        True,
        False,
        reasoning_efforts=("minimal", "low", "medium", "high"),
    ),
    ProviderDefinition(
        "grok",
        "xAI (Grok) API",
        AuthenticationMode.API_KEY,
        EndpointMode.FIXED,
        _grok,
        _all_requests,
        False,
        False,
        True,
        False,
    ),
    ProviderDefinition(
        "ollama",
        "Ollama local",
        AuthenticationMode.LOCAL,
        EndpointMode.OPTIONAL_OVERRIDE,
        _ollama,
        _all_requests,
        False,
        False,
        True,
        True,  # Many local models think before they answer.
        default_endpoint="http://127.0.0.1:11434/v1",
        model_discovery=_OllamaDiscovery(),
    ),
    ProviderDefinition(
        "ollama-cloud",
        "Ollama Cloud",
        AuthenticationMode.API_KEY,
        # An override, not fixed, so a route saved earlier as a custom provider
        # named "ollama-cloud" keeps loading.
        EndpointMode.OPTIONAL_OVERRIDE,
        _ollama_cloud,
        _no_parallel_override,
        False,
        False,  # Hosted models do not support structured output.
        True,
        True,
        default_endpoint="https://ollama.com/v1",
        # Every level its models name; the catalog narrows them per model.
        reasoning_efforts=("none", "low", "medium", "high", "xhigh", "max"),
        model_discovery=_OllamaCloudDiscovery(),
    ),
    ProviderDefinition(
        "codex",
        "Codex subscription",
        AuthenticationMode.CODEX_SUBSCRIPTION,
        EndpointMode.FIXED,
        _codex,
        _all_requests,
        True,
        True,
        False,
        True,
        subscription_client="ChatGPT",
        subscription_login_command="sign in through Daita",
        tool_schema_keywords=PROJECTED_SCHEMA_KEYWORDS,
        tool_schema_nullable_types=True,
        # From the Codex client's own model list, read on 2026-12-27. Its further
        # levels, such as "ultra", are modes of that client.
        reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
    ),
    ProviderDefinition(
        "claude-code",
        "Claude Code subscription",
        AuthenticationMode.OFFICIAL_CLIENT,
        EndpointMode.FIXED,
        _claude_code,
        _official_client_request,
        True,
        True,
        False,
        True,
        subscription_client="Claude Code",
        subscription_login_command="claude auth login",
        reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
        # Claude Code ignores a level this model cannot take instead of refusing it.
        model_reasoning_efforts=MappingProxyType({"claude-haiku-4-5-20251001": ()}),
    ),
    ProviderDefinition(
        "grok-build",
        "Grok Build subscription",
        AuthenticationMode.OFFICIAL_CLIENT,
        EndpointMode.FIXED,
        _grok_build,
        _official_client_request,
        True,
        True,
        False,
        True,
        subscription_client="Grok Build",
        subscription_login_command="grok login",
        # From xAI's model documentation, read on 2026-12-27.
        reasoning_efforts=("low", "medium", "high", "xhigh"),
        model_reasoning_efforts=MappingProxyType(
            {"grok-4.5": ("low", "medium", "high")}
        ),
    ),
    ProviderDefinition(
        "bedrock",
        "Amazon Bedrock",
        AuthenticationMode.PLATFORM_IDENTITY,
        EndpointMode.REQUIRED,
        _bedrock,
        _no_parallel_override,
        False,
        False,
        True,
        False,
        reviewed_model=_bedrock_reviewed_model,
        endpoint_template="https://bedrock-runtime.{region}.amazonaws.com",
        model_discovery=_BedrockDiscovery(),
        profile_credential=_bedrock_profile_credential,
        separates_thinking=True,
    ),
    ProviderDefinition(
        "openrouter",
        "OpenRouter",
        AuthenticationMode.API_KEY,
        # An override, not fixed: routes saved earlier as a custom provider named
        # "openrouter" carry their base URL and must keep loading.
        EndpointMode.OPTIONAL_OVERRIDE,
        _openrouter,
        _no_parallel_override,
        False,
        False,
        True,
        True,
        default_endpoint="https://openrouter.ai/api/v1",
        # Every level OpenRouter names; the catalog narrows them per model.
        reasoning_efforts=("none", "minimal", "low", "medium", "high", "xhigh", "max"),
        model_discovery=_OpenRouterDiscovery(),
    ),
    ProviderDefinition(
        "fireworks",
        "Fireworks",
        AuthenticationMode.API_KEY,
        # An override, not fixed, so a route saved earlier as a custom provider
        # named "fireworks" keeps loading.
        EndpointMode.OPTIONAL_OVERRIDE,
        _fireworks,
        _no_parallel_override,
        False,
        False,
        True,
        True,
        default_endpoint="https://api.fireworks.ai/inference/v1",
        # Every level its API names; the catalog narrows them per model.
        reasoning_efforts=("none", "low", "medium", "high", "xhigh", "max"),
        model_discovery=_FireworksDiscovery(),
    ),
)

_BY_ID: Mapping[str, ProviderDefinition] = MappingProxyType(
    {definition.id: definition for definition in PROVIDER_DEFINITIONS}
)
if len(_BY_ID) != len(PROVIDER_DEFINITIONS):
    raise RuntimeError("provider definitions contain duplicate IDs")

BUILTIN_PROVIDER_IDS = frozenset(_BY_ID)


def tool_schema_incompatibility(
    schema: Mapping[str, object], model_ids: tuple[str, ...]
) -> str | None:
    """Check every route candidate without weakening the external contract.

    OpenAI and Codex non-strict parameters and Anthropic input_schema pass reviewed
    JSON Schema assertions intact. Other and custom adapters retain the conservative
    portable subset until their additional constructs have been reviewed.
    """
    for model_id in model_ids:
        definition = _BY_ID.get(model_id.partition(":")[0])
        keywords = (
            _PORTABLE_TOOL_KEYWORDS
            if definition is None
            else definition.tool_schema_keywords
        )
        pending: list[object] = [schema]
        while pending:
            node = pending.pop()
            if isinstance(node, bool):
                continue
            if not isinstance(node, Mapping):
                return f"model_schema_unsupported:{model_id}"
            if set(node) - keywords:
                return f"model_schema_unsupported:{model_id}:{sorted(set(node) - keywords)[0]}"
            if isinstance(node.get("type"), (list, tuple)) and (
                definition is None or not definition.tool_schema_nullable_types
            ):
                return f"model_schema_unsupported:{model_id}:nullable_type"
            properties = node.get("properties")
            if isinstance(properties, Mapping):
                pending.extend(properties.values())
            for key in ("items", "additionalProperties", "propertyNames"):
                if key in node:
                    pending.append(node[key])
            for key in ("anyOf", "oneOf", "allOf"):
                branches = node.get(key)
                if isinstance(branches, (list, tuple)):
                    pending.extend(branches)
    return None


SUBSCRIPTION_PROVIDER_IDS = frozenset(
    definition.id
    for definition in PROVIDER_DEFINITIONS
    if definition.authentication
    in {
        AuthenticationMode.CODEX_SUBSCRIPTION,
        AuthenticationMode.OFFICIAL_CLIENT,
    }
)
SUBSCRIPTION_CREDENTIAL_PROVIDER_IDS = frozenset(
    definition.id
    for definition in PROVIDER_DEFINITIONS
    if definition.authentication is AuthenticationMode.CODEX_SUBSCRIPTION
)
PROVIDER_PRESENTATION = tuple(
    (definition.id, definition.display_name) for definition in PROVIDER_DEFINITIONS
)
SUBSCRIPTION_CLIENTS = MappingProxyType(
    {
        definition.id: (
            definition.subscription_client,
            definition.subscription_login_command,
        )
        for definition in PROVIDER_DEFINITIONS
        if definition.subscription_client is not None
        and definition.subscription_login_command is not None
    }
)


def provider_definition(provider_id: str) -> ProviderDefinition | None:
    return _BY_ID.get(provider_id)


def reasoning_efforts(provider_name: str, model: str | None = None) -> tuple[str, ...]:
    """Return the reasoning levels a route may pin for one built-in model."""

    definition = _BY_ID.get(provider_name)
    return () if definition is None else definition.reasoning_efforts_for(model)


def split_provider_model_id(model_id: str) -> tuple[str, str]:
    if not isinstance(model_id, str):
        raise TypeError("model_id must be a string")
    provider, separator, model = model_id.partition(":")
    if not separator or not _PROVIDER_NAME.fullmatch(provider) or not model:
        raise ValueError("model_id must use provider:model form")
    return provider, model


def admit_model_selection(
    provider: str,
    model: str,
    base_url: str | None,
) -> tuple[str, str, str | None, bool]:
    """Normalize user-entered configuration before secret resolution."""
    if not isinstance(provider, str):
        raise TypeError("provider must be a string")
    provider_name = provider.strip().lower()
    if _PROVIDER_NAME.fullmatch(provider_name) is None:
        raise ValueError("provider must be a bounded lowercase identifier")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model identifier must be non-empty")
    model_name = model.strip()
    if any(
        character.isspace() or ord(character) < 32 or ord(character) == 127
        for character in model_name
    ):
        raise ValueError("model identifier cannot contain whitespace or controls")
    endpoint: str | None = None
    if base_url is not None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base URL must be non-empty when provided")
        endpoint = base_url.strip()
        if (
            len(endpoint) > 2_048
            or any(
                ord(character) < 32 or ord(character) == 127 for character in endpoint
            )
            or not endpoint.startswith(("http://", "https://"))
        ):
            raise ValueError("base URL must be a bounded HTTP or HTTPS URL")
    definition = provider_definition(provider_name)
    if (
        definition is not None
        and definition.endpoint is EndpointMode.FIXED
        and endpoint is not None
    ):
        raise ValueError(f"{provider_name} uses its fixed endpoint")
    if definition is None and endpoint is None:
        raise ValueError("custom providers require an explicit base URL")
    if (
        definition is not None
        and definition.endpoint is EndpointMode.REQUIRED
        and endpoint is None
    ):
        raise ValueError(f"{provider_name} requires an explicit base URL")
    provider_id = f"{provider_name}:{model_name}"
    if len(provider_id) > 256:
        raise ValueError("model identity exceeds its 256 character bound")
    return (
        provider_name,
        model_name,
        endpoint,
        definition is None or definition.requires_saved_credential,
    )


def supports_builtin_request_policy(provider_id: str, request: ModelRequest) -> bool:
    definition = provider_definition(provider_id)
    if definition is None:
        raise ValueError("provider is not built in")
    return definition.supports_request_policy(request)


__all__ = [
    "AuthenticationMode",
    "admit_model_selection",
    "BUILTIN_PROVIDER_IDS",
    "EndpointMode",
    "ModelDiscovery",
    "PROVIDER_DEFINITIONS",
    "PROVIDER_PRESENTATION",
    "ProviderConstruction",
    "ProviderDefinition",
    "SUBSCRIPTION_CLIENTS",
    "SUBSCRIPTION_CREDENTIAL_PROVIDER_IDS",
    "SUBSCRIPTION_PROVIDER_IDS",
    "provider_definition",
    "reasoning_efforts",
    "split_provider_model_id",
    "supports_builtin_request_policy",
]
