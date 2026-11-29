"""Authorized live coverage for an Amazon Bedrock route saved through setup."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from daita import Agent, LoopLimits, SQLiteSource
from daita.llm.discovery import discover_models
from daita.loop.models import LoopExitKind
from daita.security import KeychainSecretProvider
from tests.support.workspace import workspace_for

_AUTHORIZATION = "DAITA_RUN_LIVE_BEDROCK"
_REGION = "DAITA_LIVE_BEDROCK_REGION"
_MODEL = "DAITA_LIVE_BEDROCK_MODEL"
_PROFILE = "DAITA_LIVE_BEDROCK_PROFILE"
# Callable on the recording account (2026-11-28); newer Claude models need
# account-level access that an ordinary agreement does not grant.
_DEFAULT_MODEL = "us.anthropic.claude-sonnet-4-6"

pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.integration,
    pytest.mark.requires_llm,
    pytest.mark.requires_network,
    pytest.mark.skipif(
        os.environ.get(_AUTHORIZATION) != "1",
        reason=(
            f"set {_AUTHORIZATION}=1 only after authorizing Amazon Bedrock cost "
            "on the AWS account in ~/.aws"
        ),
    ),
]


def _endpoint() -> str:
    region = os.environ.get(_REGION, "us-east-1")
    return f"https://bedrock-runtime.{region}.amazonaws.com"


async def test_live_discovery_lists_the_configured_model():
    model = os.environ.get(_MODEL, _DEFAULT_MODEL)

    rows = await discover_models(
        provider="bedrock", base_url=_endpoint(), profile=os.environ.get(_PROFILE)
    )

    assert model in {row.model_id for row in rows}


async def test_live_saved_route_reopens_and_answers_from_a_source(tmp_path: Path):
    model = os.environ.get(_MODEL, _DEFAULT_MODEL)
    database = tmp_path / "orders.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, region TEXT)")
        connection.executemany(
            "INSERT INTO orders (region) VALUES (?)",
            [("EMEA",)] * 7 + [("APAC",)] * 4,
        )
    home = tmp_path / "home"
    # An explicit keychain, so the test removes the profile entry it saves.
    keychain = KeychainSecretProvider()
    options = {"root": home, "workspace": workspace_for(home), "keychain": keychain}

    agent = await Agent.create("live-bedrock", **options)  # type: ignore[arg-type]
    try:
        # Setup's own validation proves a real tool call before saving.
        route = await agent.configure_model(
            provider="bedrock",
            model=model,
            base_url=_endpoint(),
            context_window_tokens=200_000,
            max_output_tokens=4_000,
            profile=os.environ.get(_PROFILE),
        )
    finally:
        await agent.close()
    # A named profile is saved behind a keychain reference; the default chain
    # saves none.
    assert (route.candidates[0].secret_reference is None) is (
        os.environ.get(_PROFILE) is None
    )

    agent = await Agent.open(
        "live-bedrock", limits=LoopLimits(max_total_tokens=150_000), **options  # type: ignore[arg-type]
    )
    try:
        source = await agent.attach(SQLiteSource(database, name="Orders"))
        result = await agent.run(
            "How many orders are in the EMEA region? Answer with the number.",
            source_scope_ids=(source.id,),
        )
    finally:
        await agent.close()

        reference = route.candidates[0].secret_reference
        if reference is not None:
            await keychain.delete(reference)

    assert result.kind is LoopExitKind.COMPLETED, result.reason
    assert result.final_text is not None and "7" in result.final_text
    assert result.usage.total_tokens > 0
