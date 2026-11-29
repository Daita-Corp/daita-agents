"""List the Bedrock models an AWS account can call, from the account itself."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any

from ...._installation import repair_guidance
from ...discovery import (
    MODELS_DEV_SOURCE,
    DiscoveredModel,
    admissible_model_id,
    clean_label,
    published_limits,
)
from ...profiles import reviewed_model_profile
from .adapter import _CREDENTIAL_FAILURES, _CREDENTIAL_HINT, _error_identity
from .identity import (
    base_model_id,
    bedrock_endpoint,
    profile_document,
    profile_from_document,
    reviewed_model_id,
)

_DISCOVERY_SECONDS = 30.0
_MAX_PROFILE_PAGES = 5
_LIST_PERMISSIONS = "bedrock:ListFoundationModels and bedrock:ListInferenceProfiles"


def _control_client(region: str, profile: str | None = None) -> Any:
    try:
        from botocore.config import Config  # type: ignore[import-untyped]
        from botocore.session import Session  # type: ignore[import-untyped]
    except ImportError as error:
        raise ImportError(
            "Daita's Amazon Bedrock runtime dependency is unavailable. "
            f"{repair_guidance()}"
        ) from error
    return Session(profile=profile).create_client(
        "bedrock",
        region_name=region,
        config=Config(
            retries={"total_max_attempts": 1}, connect_timeout=5, read_timeout=15
        ),
    )


def _profiles(client: Any, kind: str) -> list[Mapping[str, Any]]:
    rows: list[Mapping[str, Any]] = []
    token: str | None = None
    for _ in range(_MAX_PROFILE_PAGES):
        arguments: dict[str, object] = {"typeEquals": kind, "maxResults": 1000}
        if token:
            arguments["nextToken"] = token
        page = client.list_inference_profiles(**arguments)
        rows.extend(page.get("inferenceProfileSummaries", ()))
        token = page.get("nextToken")
        if not token:
            break
    return rows


def _foundation_ids(profile: Mapping[str, Any]) -> list[str]:
    # Profiles name the model's ARN in every region they route to; join on the ID.
    return [
        arn.rsplit("foundation-model/", 1)[1]
        for entry in profile.get("models", ())
        if isinstance(entry, Mapping)
        and isinstance(arn := entry.get("modelArn"), str)
        and "foundation-model/" in arn
    ]


def _limits(
    model_id: str, published: Mapping[str, tuple[int, int]]
) -> tuple[str | None, int | None, int | None]:
    reviewed = reviewed_model_id(model_id)
    profile = None if reviewed is None else reviewed_model_profile(reviewed)
    if profile is not None:
        return reviewed, profile.context_window_tokens, profile.max_output_tokens
    # Daita's reviewed facts win; otherwise models.dev, by ID then foundation ID.
    found = published.get(model_id) or published.get(base_model_id(model_id))
    if found is None:
        return None, None, None
    return MODELS_DEV_SOURCE, found[0], found[1]


def discovered_rows(
    foundation: Sequence[Mapping[str, Any]],
    system: Sequence[Mapping[str, Any]],
    application: Sequence[Mapping[str, Any]] = (),
    published: Mapping[str, tuple[int, int]] | None = None,
) -> tuple[DiscoveredModel, ...]:
    """Keep chat models this region can call, preferring inference profiles."""

    published = {} if published is None else published
    usable: dict[str, Mapping[str, Any]] = {}
    for model in foundation:
        model_id = model.get("modelId")
        lifecycle = model.get("modelLifecycle")
        status = lifecycle.get("status") if isinstance(lifecycle, Mapping) else None
        if (
            admissible_model_id(model_id)
            and "TEXT" in model.get("inputModalities", ())
            and "TEXT" in model.get("outputModalities", ())
            # Models that speak need the bidirectional speech API, not Converse.
            and "SPEECH" not in model.get("outputModalities", ())
            and model.get("responseStreamingSupported") is True
            and status in {"ACTIVE", "LEGACY"}
        ):
            usable[model_id] = model
    ranked: list[tuple[int, DiscoveredModel]] = []
    wrapped: set[str] = set()
    for kind, profiles in (("APPLICATION", application), ("SYSTEM_DEFINED", system)):
        for profile in profiles:
            # Application profiles are invoked by ARN, system ones by ID.
            model_id = profile.get(
                "inferenceProfileArn" if kind == "APPLICATION" else "inferenceProfileId"
            )
            joined = [
                usable[item] for item in _foundation_ids(profile) if item in usable
            ]
            if (
                profile.get("status") != "ACTIVE"
                or not admissible_model_id(model_id)
                or not joined
            ):
                continue
            wrapped.update(item["modelId"] for item in joined)
            limits_from, context, output = _limits(model_id, published)
            rank = (
                0
                if kind == "APPLICATION"
                else 2 if str(model_id).startswith("global.") else 1
            )
            ranked.append(
                (
                    rank,
                    DiscoveredModel(
                        model_id=model_id,
                        name=clean_label(profile.get("inferenceProfileName"), model_id),
                        vendor=clean_label(joined[0].get("providerName"), "Unknown"),
                        older=any(
                            item["modelLifecycle"]["status"] == "LEGACY"
                            for item in joined
                        ),
                        limits_from=limits_from,
                        context_window_tokens=context,
                        max_output_tokens=output,
                    ),
                )
            )
    for model_id, model in usable.items():
        # Newer models reject their bare ID: they are callable only by profile.
        if model_id in wrapped or "ON_DEMAND" not in model.get(
            "inferenceTypesSupported", ()
        ):
            continue
        limits_from, context, output = _limits(model_id, published)
        ranked.append(
            (
                3,
                DiscoveredModel(
                    model_id=model_id,
                    name=clean_label(model.get("modelName"), model_id),
                    vendor=clean_label(model.get("providerName"), "Unknown"),
                    older=model["modelLifecycle"]["status"] == "LEGACY",
                    limits_from=limits_from,
                    context_window_tokens=context,
                    max_output_tokens=output,
                ),
            )
        )
    ranked.sort(
        key=lambda item: (
            item[1].older,
            item[0],
            item[1].vendor.lower(),
            item[1].name.lower(),
        )
    )
    return tuple(row for _, row in ranked)


def _list_blocking(
    region: str, profile: str | None
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    client = _control_client(region, profile)
    try:
        foundation = client.list_foundation_models(byOutputModality="TEXT")
        system = _profiles(client, "SYSTEM_DEFINED")
        try:
            application = _profiles(client, "APPLICATION")
        except Exception:
            application = []  # Optional: many identities may not list these.
        return list(foundation.get("modelSummaries", ())), system, application
    finally:
        client.close()


async def list_models(
    base_url: str, profile: str | None = None
) -> tuple[DiscoveredModel, ...]:
    _, region = bedrock_endpoint(base_url)
    if profile is not None:
        profile = profile_from_document(profile_document(profile))
    limits = asyncio.ensure_future(published_limits("amazon-bedrock"))
    try:
        foundation, system, application = await asyncio.wait_for(
            asyncio.to_thread(_list_blocking, region, profile), _DISCOVERY_SECONDS
        )
        return discovered_rows(foundation, system, application, await limits)
    except ImportError:
        raise
    except Exception as error:
        # AWS text can carry account IDs and ARNs; only fixed messages leave.
        code, status = _error_identity(error)
        if code in _CREDENTIAL_FAILURES:
            raise ValueError(_CREDENTIAL_HINT) from None
        if code == "accessdeniedexception" or status == 403:
            raise ValueError(
                f"This AWS identity cannot list Bedrock models ({_LIST_PERMISSIONS}). "
                "Enter a model ID instead."
            ) from None
        raise ValueError(
            f"Amazon Bedrock could not list models in {region}. "
            "Enter a model ID instead."
        ) from None
    finally:
        limits.cancel()  # No-op once awaited; stops the lookup after a failure.


def _access_blocking(region: str, model: str, profile: str | None) -> str | None:
    client = _control_client(region, profile)
    try:
        response = client.get_foundation_model_availability(
            modelId=base_model_id(model)
        )
    finally:
        client.close()
    agreement = response.get("agreementAvailability")
    if isinstance(agreement, Mapping) and agreement.get("status") == "NOT_AVAILABLE":
        return (
            "AWS reports no agreement for this model yet. Validating it may "
            "start an AWS Marketplace subscription, or be refused."
        )
    return None


async def access_warning(
    base_url: str, model: str, profile: str | None = None
) -> str | None:
    """Warn only on a missing agreement; AVAILABLE does not prove access."""

    if model.startswith("arn:"):
        return None
    _, region = bedrock_endpoint(base_url)
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(_access_blocking, region, model, profile),
            _DISCOVERY_SECONDS,
        )
    except ImportError:
        raise
    except Exception:
        return None  # The check is advisory; a missing permission skips it.


__all__ = ["access_warning", "discovered_rows", "list_models"]
