"""Bedrock model discovery from an account's own listings."""

from __future__ import annotations

from typing import Any

import pytest
from botocore.exceptions import (  # type: ignore[import-untyped]
    ClientError,
    NoCredentialsError,
)

from daita import llm
from daita.llm.discovery import (
    MODELS_DEV_SOURCE,
    discover_models,
    model_access_warning,
    published_limits,
)
from daita.llm.providers.bedrock import discovery
from daita.tui.screens.onboarding import _endpoint

ENDPOINT = "https://bedrock-runtime.us-east-1.amazonaws.com"


def _model(
    model_id: str,
    *,
    types: tuple[str, ...] = ("INFERENCE_PROFILE",),
    status: str = "ACTIVE",
    inputs: tuple[str, ...] = ("TEXT",),
    outputs: tuple[str, ...] = ("TEXT",),
    streaming: bool = True,
    name: str | None = None,
    provider: str = "Anthropic",
) -> dict[str, Any]:
    # Field shapes recorded from ListFoundationModels on 2026-11-28.
    return {
        "modelId": model_id,
        "modelArn": f"arn:aws:bedrock:us-east-1::foundation-model/{model_id}",
        "modelName": name or model_id,
        "providerName": provider,
        "inputModalities": list(inputs),
        "outputModalities": list(outputs),
        "responseStreamingSupported": streaming,
        "inferenceTypesSupported": list(types),
        "modelLifecycle": {"status": status},
    }


def _profile(profile_id: str, model_id: str, name: str) -> dict[str, Any]:
    # Profiles name the model in every region they route to.
    return {
        "inferenceProfileId": profile_id,
        "inferenceProfileName": name,
        "status": "ACTIVE",
        "type": "SYSTEM_DEFINED",
        "models": [
            {"modelArn": f"arn:aws:bedrock:{region}::foundation-model/{model_id}"}
            for region in ("us-east-1", "us-west-2")
        ],
    }


FOUNDATION = [
    _model("anthropic.claude-opus-5-5", name="Claude Opus 5.5"),
    _model(
        "amazon.nova-lite-v1:0",
        types=("ON_DEMAND",),
        name="Nova Lite",
        provider="Amazon",
    ),
    _model("meta.llama3-8b-instruct-v1:0", types=("ON_DEMAND",), status="LEGACY"),
    _model("cohere.rerank-v3-5:0", types=("ON_DEMAND",), streaming=False),
    _model("amazon.nova-2-sonic-v1:0", types=("ON_DEMAND",), inputs=("SPEECH",)),
    _model(
        "amazon.nova-2-5-sonic",
        types=("ON_DEMAND",),
        inputs=("SPEECH", "TEXT"),
        outputs=("SPEECH", "TEXT"),
    ),
    _model("mistral.large-provisioned", types=("PROVISIONED",)),
    _model("bad id\x1b", types=("ON_DEMAND",)),
    _model(
        "deepseek.v3.2",
        types=("ON_DEMAND",),
        name="\x1b[31mDeepSeek\x1b[0m",
        provider="DeepSeek",
    ),
]
SYSTEM = [
    _profile(
        "global.anthropic.claude-opus-5-5", "anthropic.claude-opus-5-5", "Global Opus"
    ),
    _profile("us.anthropic.claude-opus-5-5", "anthropic.claude-opus-5-5", "US Opus"),
    _profile("us.amazon.nova-lite-v1:0", "amazon.nova-lite-v1:0", "US Nova Lite"),
    _profile("us.stability.image", "stability.image-v1", "Image model"),
]


@pytest.fixture(autouse=True)
def _offline_published_limits(monkeypatch):
    # Unit tests never reach models.dev; the lookup has its own tests below.
    async def none(_provider_key: str) -> dict[str, tuple[int, int]]:
        return {}

    monkeypatch.setattr(discovery, "published_limits", none)


def test_discovery_keeps_callable_chat_models_and_prefers_profiles():
    rows = discovery.discovered_rows(FOUNDATION, SYSTEM)
    ids = [row.model_id for row in rows]

    # Geo profiles first, then global, then on-demand bare IDs; older last.
    assert ids == [
        "us.amazon.nova-lite-v1:0",
        "us.anthropic.claude-opus-5-5",
        "global.anthropic.claude-opus-5-5",
        "deepseek.v3.2",
        "meta.llama3-8b-instruct-v1:0",
    ]
    opus = rows[1]
    assert opus.limits_from == "anthropic:claude-opus-5-5"
    assert opus.context_window_tokens and opus.max_output_tokens
    assert rows[0].limits_from is None and rows[0].context_window_tokens is None
    assert rows[-1].older is True
    assert "\x1b" not in rows[3].name


class _Control:
    def __init__(
        self, *, fail: BaseException | None = None, agreement: str = ""
    ) -> None:
        self.fail = fail
        self.agreement = agreement

    def list_foundation_models(self, **_: object) -> dict[str, object]:
        if self.fail is not None:
            raise self.fail
        return {"modelSummaries": FOUNDATION}

    def list_inference_profiles(self, **kwargs: object) -> dict[str, object]:
        return {
            "inferenceProfileSummaries": (
                SYSTEM if kwargs["typeEquals"] == "SYSTEM_DEFINED" else []
            )
        }

    def get_foundation_model_availability(self, **_: object) -> dict[str, object]:
        if self.fail is not None:
            raise self.fail
        return {"agreementAvailability": {"status": self.agreement}}

    def close(self) -> None:
        pass


async def test_discovery_reaches_bedrock_through_the_provider_definition(monkeypatch):
    monkeypatch.setattr(
        discovery, "_control_client", lambda _region, _profile=None: _Control()
    )

    rows = await discover_models(provider="bedrock", base_url=ENDPOINT)

    assert "us.anthropic.claude-opus-5-5" in {row.model_id for row in rows}
    with pytest.raises(ValueError, match="cannot list"):
        await discover_models(provider="anthropic", base_url=ENDPOINT)


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (NoCredentialsError(), "aws sso login"),
        (
            ClientError(
                {
                    "Error": {
                        "Code": "AccessDeniedException",
                        "Message": "User arn:aws:iam::123456789012:user/x is not authorized",
                    },
                    "ResponseMetadata": {"HTTPStatusCode": 403},
                },
                "ListFoundationModels",
            ),
            "bedrock:ListFoundationModels",
        ),
    ],
)
async def test_discovery_failures_explain_the_fix_without_aws_text(
    monkeypatch, failure, message
):
    monkeypatch.setattr(
        discovery,
        "_control_client",
        lambda _region, _profile=None: _Control(fail=failure),
    )

    with pytest.raises(ValueError) as caught:
        await discover_models(provider="bedrock", base_url=ENDPOINT)

    assert message in str(caught.value)
    assert "123456789012" not in str(caught.value)


async def test_access_warning_appears_only_for_a_missing_agreement(monkeypatch):
    for agreement, warned in (("NOT_AVAILABLE", True), ("AVAILABLE", False)):
        monkeypatch.setattr(
            discovery,
            "_control_client",
            lambda _region, _profile=None, agreement=agreement: _Control(
                agreement=agreement
            ),
        )
        warning = await model_access_warning(
            provider="bedrock", base_url=ENDPOINT, model="us.anthropic.claude-opus-5-5"
        )
        assert (warning is not None) is warned
    monkeypatch.setattr(
        discovery,
        "_control_client",
        lambda _region, _profile=None: _Control(fail=NoCredentialsError()),
    )
    assert (
        await model_access_warning(
            provider="bedrock", base_url=ENDPOINT, model="amazon.nova-lite-v1:0"
        )
        is None
    )


def test_setup_turns_a_typed_region_into_the_runtime_endpoint():
    assert _endpoint("bedrock", " us-east-1 ") == ENDPOINT
    assert _endpoint(
        "bedrock", "https://vpce-1.bedrock-runtime.eu-west-1.vpce.amazonaws.com"
    ) == ("https://vpce-1.bedrock-runtime.eu-west-1.vpce.amazonaws.com")
    assert _endpoint("bedrock", "  ") is None
    assert (
        _endpoint("ollama", "http://127.0.0.1:11434/v1") == "http://127.0.0.1:11434/v1"
    )


def test_published_limits_fill_models_daita_has_not_reviewed():
    rows = discovery.discovered_rows(
        FOUNDATION,
        SYSTEM,
        published={
            # Only the foundation ID is published for the profile below.
            "amazon.nova-lite-v1:0": (300_000, 10_000),
            "deepseek.v3.2": (163_840, 81_920),
            # Reviewed facts win over published ones.
            "us.anthropic.claude-opus-5-5": (1, 1),
        },
    )
    by_id = {row.model_id: row for row in rows}

    nova = by_id["us.amazon.nova-lite-v1:0"]
    assert (nova.limits_from, nova.context_window_tokens) == (
        MODELS_DEV_SOURCE,
        300_000,
    )
    assert by_id["deepseek.v3.2"].max_output_tokens == 81_920
    assert by_id["us.anthropic.claude-opus-5-5"].limits_from == (
        "anthropic:claude-opus-5-5"
    )
    assert by_id["meta.llama3-8b-instruct-v1:0"].limits_from is None


async def test_published_limits_are_range_checked_and_fail_quietly(monkeypatch):
    body = (
        b'{"amazon-bedrock": {"models": {'
        b'"good.model": {"limit": {"context": 200000, "output": 8000}},'
        b'"output.above.context": {"limit": {"context": 4096, "output": 9000}},'
        b'"tiny.context": {"limit": {"context": 10, "output": 5}},'
        b'"text.limits": {"limit": {"context": "200000", "output": 8000}},'
        b'"bad id": {"limit": {"context": 200000, "output": 8000}}'
        b"}}}"
    )

    async def fetched() -> bytes:
        return body

    monkeypatch.setattr(llm.discovery, "_fetch_models_dev", fetched)
    assert await published_limits("amazon-bedrock") == {"good.model": (200_000, 8_000)}
    assert await published_limits("not-a-provider") == {}

    async def unreachable() -> bytes:
        raise OSError("offline")

    monkeypatch.setattr(llm.discovery, "_fetch_models_dev", unreachable)
    assert await published_limits("amazon-bedrock") == {}
