"""Authorized live coverage for models chosen from a key-based provider's list."""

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


def _case(provider: str, variable: str, default_model: str):
    prefix = variable.removesuffix("_API_KEY")
    authorization = f"DAITA_RUN_LIVE_{prefix}"
    return pytest.param(
        provider,
        variable,
        os.environ.get(f"DAITA_LIVE_{prefix}_MODEL", default_model),
        id=provider,
        marks=pytest.mark.skipif(
            os.environ.get(authorization) != "1" or not os.environ.get(variable),
            reason=f"set {authorization}=1 and {variable} after authorizing its cost",
        ),
    )


pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.integration,
    pytest.mark.requires_llm,
    pytest.mark.requires_network,
]


@pytest.mark.parametrize(
    ("provider", "key", "model"),
    [
        _case("openrouter", "OPENROUTER_API_KEY", "anthropic/claude-sonnet-5.5"),
        _case("ollama-cloud", "OLLAMA_API_KEY", "gpt-oss:120b"),
        _case("fireworks", "FIREWORKS_API_KEY", "accounts/fireworks/models/glm-5p3"),
    ],
)
async def test_live_listed_model_is_saved_and_answers_from_a_source(
    tmp_path: Path, provider: str, key: str, model: str
):
    rows = {row.model_id: row for row in await discover_models(provider=provider)}
    row = rows[model]
    database = tmp_path / "orders.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, region TEXT)")
        connection.executemany(
            "INSERT INTO orders (region) VALUES (?)",
            [("EMEA",)] * 7 + [("APAC",)] * 4,
        )
    home = tmp_path / "home"
    # An explicit keychain, so the test removes the key entry it saves.
    keychain = KeychainSecretProvider()
    options = {"root": home, "workspace": workspace_for(home), "keychain": keychain}
    agent = await Agent.create("live-listed", **options)  # type: ignore[arg-type]
    reference = None
    try:
        # Setup's own validation proves a real tool call before saving.
        route = await agent.configure_model(
            provider=provider,
            model=model,
            api_key=os.environ[key],
            context_window_tokens=row.context_window_tokens,
            # Small: OpenRouter checks the balance against the whole allowance.
            max_output_tokens=4_000,
        )
        reference = route.candidates[0].secret_reference
        # A saved route is used from the next open.
        await agent.close()
        agent = await Agent.open(
            "live-listed", limits=LoopLimits(max_total_tokens=150_000), **options  # type: ignore[arg-type]
        )
        source = await agent.attach(SQLiteSource(database, name="Orders"))
        result = await agent.run(
            "How many orders are in the EMEA region? Answer with the number.",
            source_scope_ids=(source.id,),
        )
    finally:
        await agent.close()
        if reference is not None:
            await keychain.delete(reference)

    assert result.kind is LoopExitKind.COMPLETED, result.reason
    assert result.final_text is not None and "7" in result.final_text
    assert result.usage.total_tokens > 0
