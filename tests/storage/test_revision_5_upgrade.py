"""Revision 5: routine skip history, higher limits and saved models."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from itertools import product
from pathlib import Path
from typing import Any

import pytest

from daita.errors import StateCompatibilityError
from daita.hosting.configuration import _credential_account
from daita.hosting.home_upgrade import upgrade_state_directory
from daita.llm.models import ModelCallPolicy
from daita.security import SecretReference
from daita.storage.home_migrations.revision_0005 import (
    _NEW_CALL_POLICY,
    _NEW_RUN_LIMITS,
    _OLD_CALL_POLICY,
    _OLD_RUN_LIMITS,
    _raised_call_policy,
    _raised_run_limits,
)
from daita.storage.sqlite_codecs.routines import decode_scheduled_routine
from tests.support.paths import REPO_ROOT

pytestmark = pytest.mark.integration

FIXTURE = REPO_ROOT / "tests/fixtures/state-upgrades/revision-4-to-5"


def _materialize(directory: Path) -> None:
    directory.mkdir()
    with closing(sqlite3.connect(directory / "state.db")) as connection:
        connection.executescript((FIXTURE / "before/state.sql").read_text())
    (directory / "config.json").write_text((FIXTURE / "before/config.json").read_text())


def _contents(directory: Path) -> tuple[dict[str, list[tuple[Any, ...]]], object]:
    with closing(sqlite3.connect(directory / "state.db")) as connection:
        tables = connection.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        rows = {
            table: sorted(connection.execute(f'SELECT * FROM "{table}"'), key=repr)
            for (table,) in tables
        }
    return rows, json.loads((directory / "config.json").read_text())


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        ({}, {}),
        # The person's limit stays and holds down the raised quiet windows.
        (
            {"max_attempt_seconds": 150.0},
            {
                "max_attempt_seconds": 150.0,
                "first_progress_timeout_seconds": 150.0,
                "progress_idle_timeout_seconds": 150.0,
            },
        ),
        (
            {"max_request_seconds": 400.0},
            {"max_request_seconds": 400.0, "max_attempt_seconds": 400.0},
        ),
        (
            {"progress_idle_timeout_seconds": 45.0},
            {"progress_idle_timeout_seconds": 45.0},
        ),
        # The quiet window stays within a read timeout the person chose.
        (
            {"read_timeout_seconds": 90.0},
            {"read_timeout_seconds": 90.0, "progress_idle_timeout_seconds": 90.0},
        ),
    ],
)
def test_only_limits_still_at_the_old_default_move(
    changed: dict[str, float], expected: dict[str, float]
) -> None:
    assert _raised_call_policy(_OLD_CALL_POLICY | changed) == (
        _NEW_CALL_POLICY | expected
    )


@pytest.mark.parametrize(
    "changed", [{}, {"max_total_tokens": 50_000}, {"max_steps": 99}]
)
def test_only_run_limits_still_at_the_old_default_move(
    changed: dict[str, object],
) -> None:
    cost = {"max_estimated_cost_usd": "1.50"}
    assert _raised_run_limits(_OLD_RUN_LIMITS | cost | changed) == (
        _NEW_RUN_LIMITS | cost | changed
    )


def test_every_valid_saved_policy_stays_valid_and_keeps_changed_limits() -> None:
    names = tuple(_OLD_CALL_POLICY)
    checked = 0
    for values in product((20.0, 30.0, 60.0, 120.0, 150.0, 180.0, 2_000.0), repeat=5):
        stored = dict(zip(names, values, strict=True))
        try:
            ModelCallPolicy(**stored)
        except ValueError:
            continue
        raised = _raised_call_policy(stored)
        ModelCallPolicy(**raised)
        for name, value in stored.items():
            assert raised[name] >= value
            if value != _OLD_CALL_POLICY[name]:
                assert raised[name] == value
        checked += 1
    assert checked


@pytest.mark.parametrize("phase", ("staging", "prepared", "committing", "committed"))
def test_an_interrupted_upgrade_finishes_with_the_published_records(
    tmp_path: Path, phase: str
) -> None:
    directory = tmp_path / "state"
    _materialize(directory)
    before = _contents(directory)

    def crash(observed: str) -> None:
        if observed == phase:
            raise RuntimeError(f"simulated crash at {phase}")

    with pytest.raises(StateCompatibilityError):
        upgrade_state_directory(directory, phase_hook=crash)
    result = upgrade_state_directory(directory)

    rows, config = _contents(directory)
    with closing(sqlite3.connect(":memory:")) as published:
        published.executescript((FIXTURE / "after/state.sql").read_text())
        for table, found in rows.items():
            assert found == sorted(
                published.execute(f'SELECT * FROM "{table}"'), key=repr
            )
    assert config == json.loads((FIXTURE / "after/config.json").read_text())
    (rollback,) = (directory / ".home-rollbacks").iterdir()
    assert _contents(rollback) == before
    assert result.rollback_path in (rollback, None)

    ((agent_id, routine_id, data),) = [
        row[:2] + row[-1:] for row in rows["scheduled_routines"]
    ]
    routine = decode_scheduled_routine(data, agent_id=agent_id, routine_id=routine_id)
    assert (routine.missed_slots, routine.overlapped_slots) == (0, 0)
    assert routine.recent_skips == ()


def test_a_damaged_saved_policy_stops_the_upgrade_without_changes(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "state"
    _materialize(directory)
    config = json.loads((directory / "config.json").read_text())
    config["model_call_policy"]["max_attempt_seconds"] = "150"
    (directory / "config.json").write_text(json.dumps(config))
    before = _contents(directory)

    with pytest.raises(StateCompatibilityError):
        upgrade_state_directory(directory)

    assert _contents(directory) == before
    assert not (directory / ".home-rollbacks").exists()


def test_the_saved_route_becomes_the_first_connections(tmp_path: Path) -> None:
    directory = tmp_path / "state"
    _materialize(directory)
    config = json.loads((directory / "config.json").read_text())
    (local,) = config["model_route"]["candidates"]
    with closing(sqlite3.connect(directory / "state.db")) as connection:
        ((agent_id,),) = connection.execute(
            "SELECT DISTINCT agent_id FROM scheduled_routines"
        ).fetchall()
    keyed = local | {
        "provider_id": "openai:test-model",
        "secret_reference": SecretReference.keychain(
            _credential_account(agent_id, "openai", "saved")
        ).to_uri(),
    }
    config["model_route"]["candidates"] = [
        keyed,
        keyed | {"provider_id": "openai:fallback"},
        local,
    ]
    (directory / "config.json").write_text(json.dumps(config))

    upgrade_state_directory(directory)

    upgraded = json.loads((directory / "config.json").read_text())
    # The model in use comes first, with one connection per provider.
    assert upgraded["connections"] == [keyed, local]
    assert upgraded["model_route"] == config["model_route"]


def test_a_home_without_model_settings_still_upgrades(tmp_path: Path) -> None:
    directory = tmp_path / "state"
    _materialize(directory)
    (directory / "config.json").unlink()

    assert upgrade_state_directory(directory).target_revision == 5
    assert not (directory / "config.json").exists()
