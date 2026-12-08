"""Define framework-neutral records and validation for the terminal presentation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..llm.provider_definitions import (
    BUILTIN_PROVIDER_IDS as _DEFINED_BUILTIN_PROVIDER_IDS,
    PROVIDER_PRESENTATION,
    SUBSCRIPTION_PROVIDER_IDS as _DEFINED_SUBSCRIPTION_PROVIDER_IDS,
)

MAX_COMPOSER_CHARACTERS = 16_384
HOST_GUIDANCE = (
    "Routines run in the background Daita host. `daita host status` shows it."
)
MIN_USABLE_COLUMNS = 32
MIN_READY_ROWS = 8
MIN_APPROVAL_ROWS = 15
MAX_QUEUED_EVENTS = 4_096

PROVIDERS = (*PROVIDER_PRESENTATION, ("custom", "Custom API (OpenAI-compatible)"))
BUILTIN_PROVIDER_IDS = _DEFINED_BUILTIN_PROVIDER_IDS
SUBSCRIPTION_PROVIDER_IDS = _DEFINED_SUBSCRIPTION_PROVIDER_IDS
SSL_MODES = frozenset(
    {"disable", "prefer", "allow", "require", "verify-ca", "verify-full"}
)
MAX_POSTGRESQL_CONNECTION_URL_BYTES = 64 * 1_024
POSTGRESQL_CONNECTION_URL_ERROR = (
    "Enter a valid postgres:// or postgresql:// URL with a username, host, "
    "and database. Only the sslmode query parameter is supported."
)


@dataclass(frozen=True, slots=True)
class ModelSuggestion:
    provider_id: str
    model_id: str
    label: str
    description: str
    recommendation: str | None = None


# Curated model picker, reviewed 2026-12-08 against the vendors' official
# model catalogs. Runtime adapters continue to accept explicit model IDs
# where the provider contract permits them.
MODEL_SUGGESTIONS = {
    "openai": (
        ModelSuggestion(
            "openai",
            "gpt-6.2-astra",
            "GPT-6.2 Astra",
            "Highest capability for difficult end-to-end data-agent work",
            "Recommended",
        ),
        ModelSuggestion(
            "openai",
            "gpt-6.2-sol",
            "GPT-6.2 Sol",
            "Complex coding and agentic workflows at balanced cost",
            "Balanced",
        ),
        ModelSuggestion(
            "openai",
            "gpt-6.1-terra",
            "GPT-6.1 Terra",
            "Capable everyday agent work at lower cost",
        ),
        ModelSuggestion(
            "openai",
            "gpt-6-luna",
            "GPT-6 Luna",
            "Efficient model for focused high-volume tasks",
            "Fast",
        ),
        ModelSuggestion(
            "openai",
            "gpt-6.1-sol",
            "GPT-6.1 Sol",
            "Earlier Sol model for complex agentic work",
        ),
        ModelSuggestion(
            "openai",
            "gpt-6-astra",
            "GPT-6 Astra",
            "Earlier Astra model for difficult data-agent work",
        ),
    ),
    "anthropic": (
        ModelSuggestion(
            "anthropic",
            "claude-opus-5-5",
            "Claude Opus 5.5",
            "Top-tier coding, agents, and complex enterprise work",
            "Recommended",
        ),
        ModelSuggestion(
            "anthropic",
            "claude-fable-5-2",
            "Claude Fable 5.2",
            "Highest-capability Claude model for difficult reasoning",
            "Frontier",
        ),
        ModelSuggestion(
            "anthropic",
            "claude-sonnet-5-5",
            "Claude Sonnet 5.5",
            "Fast balance of speed and intelligence",
            "Balanced",
        ),
        ModelSuggestion(
            "anthropic",
            "claude-haiku-5-5",
            "Claude Haiku 5.5",
            "Low-latency model for high-volume agent tasks",
            "Fast",
        ),
        ModelSuggestion(
            "anthropic",
            "claude-opus-4-8",
            "Claude Opus 4.8",
            "Earlier Opus model for complex agentic work",
        ),
    ),
    "codex": (
        ModelSuggestion(
            "codex",
            "gpt-6.1-sol",
            "GPT-6.1 Sol",
            "Use GPT-6.1 Sol through Daita's ChatGPT connection",
            "Recommended",
        ),
        ModelSuggestion(
            "codex",
            "gpt-6.2-astra",
            "GPT-6.2 Astra",
            "Use GPT-6.2 Astra through Daita's ChatGPT connection",
        ),
        ModelSuggestion(
            "codex",
            "gpt-6.2-sol",
            "GPT-6.2 Sol",
            "Use GPT-6.2 Sol through Daita's ChatGPT connection",
        ),
        ModelSuggestion(
            "codex",
            "gpt-6.1-terra",
            "GPT-6.1 Terra",
            "Use GPT-6.1 Terra through Daita's ChatGPT connection",
        ),
        ModelSuggestion(
            "codex",
            "gpt-6-luna",
            "GPT-6 Luna",
            "Use GPT-6 Luna through Daita's ChatGPT connection",
            "Fast",
        ),
        ModelSuggestion(
            "codex",
            "gpt-6-astra",
            "GPT-6 Astra",
            "Use GPT-6 Astra through Daita's ChatGPT connection",
        ),
    ),
    "claude-code": (
        ModelSuggestion(
            "claude-code",
            "claude-opus-5-5",
            "Claude Opus 5.5",
            "Use Claude through an existing Claude Code subscription login",
            "Recommended",
        ),
        ModelSuggestion(
            "claude-code",
            "claude-fable-5-2",
            "Claude Fable 5.2",
            "Complex work through the signed-in Claude Code client",
            "Frontier",
        ),
        ModelSuggestion(
            "claude-code",
            "claude-sonnet-5-5",
            "Claude Sonnet 5.5",
            "Balanced work through the signed-in Claude Code client",
            "Balanced",
        ),
        ModelSuggestion(
            "claude-code",
            "claude-haiku-4-5-20251001",
            "Claude Haiku 4.5",
            "Low-latency work through the signed-in Claude Code client",
            "Fast",
        ),
        ModelSuggestion(
            "claude-code",
            "claude-opus-4-8",
            "Claude Opus 4.8",
            "Earlier Opus model through the signed-in Claude Code client",
        ),
    ),
    "grok-build": (
        ModelSuggestion(
            "grok-build",
            "grok-4.7",
            "Grok 4.7",
            "Use Grok 4.7 through an existing Grok Build subscription login",
            "Recommended",
        ),
        ModelSuggestion(
            "grok-build",
            "grok-4.5",
            "Grok 4.5",
            "Use Grok 4.5 through an existing Grok Build subscription login",
        ),
    ),
    "gemini": (
        ModelSuggestion(
            "gemini",
            "gemini-3.8-flash",
            "Gemini 3.8 Flash",
            "Latest stable Flash model for agentic and multimodal workflows",
            "Recommended",
        ),
        ModelSuggestion(
            "gemini",
            "gemini-4-carbon",
            "Gemini 4 Carbon",
            "Highest-capability Gemini model for difficult work",
            "Frontier",
        ),
        ModelSuggestion(
            "gemini",
            "gemini-3.6-flash",
            "Gemini 3.6 Flash",
            "Stable model for general agentic and everyday tasks",
        ),
        ModelSuggestion(
            "gemini",
            "gemini-3.5-flash-lite",
            "Gemini 3.5 Flash-Lite",
            "Low-latency model for high-volume agent tasks",
            "Fast",
        ),
    ),
    "grok": (
        ModelSuggestion(
            "grok",
            "grok-4.7",
            "Grok 4.7",
            "Agentic tool calling for general and code workflows",
            "Recommended",
        ),
        ModelSuggestion(
            "grok",
            "grok-4.6",
            "Grok 4.6",
            "Earlier model for agentic tool calling",
        ),
        ModelSuggestion(
            "grok",
            "grok-4.5",
            "Grok 4.5",
            "Agentic tool calling for software and engineering tasks",
        ),
    ),
    "ollama": (
        ModelSuggestion(
            "ollama",
            "qwen3.8",
            "Qwen 3.8",
            "Current local model with tool, vision, and reasoning support",
            "Recommended",
        ),
        ModelSuggestion(
            "ollama",
            "qwen4",
            "Qwen 4",
            "Newest local Qwen with tools and reasoning; about 37 GB",
            "Large",
        ),
        ModelSuggestion(
            "ollama",
            "llama3.1",
            "Llama 3.1",
            "Common local model with tool-use support",
            "Lightweight",
        ),
        ModelSuggestion(
            "ollama",
            "mistral-small3.2",
            "Mistral Small 3.2",
            "Local model improved for function calling",
            "Tool use",
        ),
    ),
}


@dataclass(frozen=True, slots=True)
class PickerOption:
    identity: str
    label: str
    description: str = ""


@dataclass(frozen=True, slots=True)
class CommandOutcome:
    kind: str
    message: str = ""
    conversation_id: str | None = None
    run_message: str | None = None
    source_id: str | None = None
    screen: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ToolTablePreview:
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    recorded_rows: int
    recorded_columns: int
    total_rows: int | None = None
    cells_truncated: bool = False


@dataclass(frozen=True, slots=True)
class ToolCardDetails:
    summary: str
    code: str | None = None
    code_language: str | None = None
    arguments_text: str | None = None
    result_text: str | None = None
    error_message: str | None = None
    table: ToolTablePreview | None = None


@dataclass(slots=True)
class ToolCardState:
    run_id: str
    call_id: str
    capability_id: str | None
    label: str
    state: str = "queued"
    duration_ms: int | None = None
    error_code: str | None = None
    approval_outcome: str | None = None
    details: ToolCardDetails | None = None
    expanded: bool = False


@dataclass(slots=True)
class TranscriptBlock:
    kind: str
    identity: str
    text: str = ""
    tool_card: ToolCardState | None = None


class UserInputError(ValueError):
    """Recoverable composer or command input that should not close the app."""


def source_type_label(source_types: tuple[Any, ...], adapter_id: str) -> str:
    """Display one source type's registered label, or its raw adapter ID."""

    return next(
        (item.label for item in source_types if item.adapter_id == adapter_id),
        adapter_id,
    )
