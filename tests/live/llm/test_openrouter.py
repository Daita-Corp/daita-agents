"""Authorized live coverage for an OpenRouter route saved through setup."""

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

_AUTHORIZATION = "DAITA_RUN_LIVE_OPENROUTER"
_KEY = "OPENROUTER_API_KEY"
_MODEL = "DAITA_LIVE_OPENROUTER_MODEL"
_DEFAULT_MODEL = "anthropic/claude-sonnet-5.5"

pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.integration,
    pytest.mark.requires_llm,
    pytest.mark.requires_network,
    pytest.mark.skipif(
        os.environ.get(_AUTHORIZATION) != "1" or not os.environ.get(_KEY),
        reason=f"set {_AUTHORIZATION}=1 and {_KEY} after authorizing OpenRouter cost",
    ),
]


async def test_live_listed_model_is_saved_and_answers_from_a_source(tmp_path: Path):
    model = os.environ.get(_MODEL, _DEFAULT_MODEL)
    rows = {row.model_id: row for row in await discover_models(provider="openrouter")}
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
    agent = await Agent.create(
        "live-openrouter",
        root=home,
        workspace=workspace_for(home),
        keychain=keychain,
        limits=LoopLimits(max_total_tokens=150_000),
    )
    reference = None
    try:
        # Setup's own validation proves a real tool call before saving.
        route = await agent.configure_model(
            provider="openrouter",
            model=model,
            api_key=os.environ[_KEY],
            context_window_tokens=row.context_window_tokens,
            # Small: OpenRouter checks the balance against the whole allowance.
            max_output_tokens=4_000,
        )
        reference = route.candidates[0].secret_reference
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
