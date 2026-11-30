"""Bedrock model and endpoint identity, derived by rule rather than a model table."""

from __future__ import annotations

import json
import re
from urllib.parse import urlsplit

from ...profiles import reviewed_model_profile

# Geographic prefixes of AWS system-defined inference profiles. These name
# routing geographies, not models, so a new model needs no entry here.
_GEO_PREFIXES = ("us.", "us-gov.", "eu.", "apac.", "jp.", "au.", "ca.", "global.")
_VERSION_TRAILER = re.compile(r"-v\d+(?::\d+)?\Z")
_REGION = re.compile(r"[a-z]{2}(?:-gov|-iso[a-z]?)?-[a-z]+-\d\Z")
# Vendors whose Bedrock IDs map onto Daita's reviewed direct-route models.
_REVIEWED_VENDORS = frozenset({"anthropic"})
_PROMPT_CACHE_PREFIXES = ("anthropic.claude", "amazon.nova")
_HISTORY_CACHE_PREFIXES = ("anthropic.claude",)
# AWS profile names: no whitespace, and none of the INI section characters.
_PROFILE = re.compile(r"[^\s\[\]#;=]{1,128}\Z")
_DOCUMENT_VERSION = 1


def base_model_id(model_id: str) -> str:
    """Return the foundation model ID an inference profile ID routes to."""

    for prefix in _GEO_PREFIXES:
        if model_id.startswith(prefix):
            return model_id[len(prefix) :]
    return model_id


def reviewed_model_id(model_id: str) -> str | None:
    """Map a Bedrock model ID to the reviewed ``vendor:model`` it runs, if any."""

    vendor, separator, name = base_model_id(model_id).partition(".")
    if not separator or vendor not in _REVIEWED_VENDORS:
        return None
    for candidate in (_VERSION_TRAILER.sub("", name), name):
        reviewed = f"{vendor}:{candidate}"
        if reviewed_model_profile(reviewed) is not None:
            return reviewed
    return None


def counts_input_tokens(model_id: str) -> bool:
    # Checked live 2026-11-28: CountTokens accepts Claude base IDs, not Nova.
    return base_model_id(model_id).startswith("anthropic.")


def caches_prompts(model_id: str) -> bool:
    return base_model_id(model_id).startswith(_PROMPT_CACHE_PREFIXES)


def caches_history(model_id: str) -> bool:
    # Checked live 2026-11-28: Nova rejects a cache point after a tool result
    # and in tools, so only Claude caches the tools and the conversation tail.
    return base_model_id(model_id).startswith(_HISTORY_CACHE_PREFIXES)


def bedrock_endpoint(base_url: str) -> tuple[str, str]:
    """Validate a Bedrock runtime endpoint and return it with its AWS region."""

    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("Bedrock base_url must be a non-empty URL")
    endpoint = base_url.strip().rstrip("/")
    try:
        parsed = urlsplit(endpoint)
        _ = parsed.port
    except ValueError:
        raise ValueError("Bedrock base_url must be a valid URL") from None
    if (
        parsed.scheme != "https"
        or parsed.hostname is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Bedrock base_url must be an uncredentialed HTTPS endpoint")
    regions = [
        label for label in parsed.hostname.split(".") if _REGION.fullmatch(label)
    ]
    if len(regions) != 1:
        raise ValueError(
            "Bedrock base_url must name one AWS region, for example "
            "https://bedrock-runtime.us-east-1.amazonaws.com"
        )
    return endpoint, regions[0]


def profile_document(profile: str) -> str:
    """Encode a named AWS profile as the route's saved credential document."""

    if not isinstance(profile, str) or not _PROFILE.fullmatch(profile.strip()):
        raise ValueError(
            "AWS profile must be a profile name from ~/.aws/config, "
            "without spaces or brackets"
        )
    return json.dumps(
        {"v": _DOCUMENT_VERSION, "kind": "aws_profile", "profile": profile.strip()},
        separators=(",", ":"),
        sort_keys=True,
    )


def profile_from_document(document: str) -> str:
    """Decode a saved credential document; anything unknown fails closed."""

    try:
        value = json.loads(document)
    except (TypeError, ValueError):
        raise ValueError(
            "saved Bedrock credential is not a credential document"
        ) from None
    if (
        not isinstance(value, dict)
        or set(value) != {"v", "kind", "profile"}
        or value["v"] != _DOCUMENT_VERSION
        or value["kind"] != "aws_profile"
        or not isinstance(value["profile"], str)
        or not _PROFILE.fullmatch(value["profile"])
    ):
        raise ValueError(
            "saved Bedrock credential has an unknown version or kind; "
            "replace the model configuration"
        )
    return value["profile"]


__all__ = [
    "base_model_id",
    "bedrock_endpoint",
    "caches_prompts",
    "caches_history",
    "counts_input_tokens",
    "profile_document",
    "profile_from_document",
    "reviewed_model_id",
]
