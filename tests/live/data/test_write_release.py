"""Opt-in release checks against disposable servers: postgres-large, MySQL, MariaDB.

Real Agent, catalog discovery, permissions, runtime, SQL, drivers, server
transactions and SQLite receipts; scripted model only. Never starts Docker.
PostgreSQL runs with ``DAITA_RUN_POSTGRES_WRITE_RELEASE=1``; MySQL and MariaDB
with ``DAITA_RUN_MYSQL_FIXTURE=1`` and ``tests/fixtures/mysql/compose.yaml``.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Callable, Mapping
from pathlib import Path
from time import monotonic
from typing import Any, cast

import pytest

from daita import ApprovalDecision
from daita.capabilities import EffectOutcome
from daita.storage.sqlite_records import EffectResolutionDecision
from tests.support import mysql_live
from tests.support.postgresql_live import (
    _TABLE,
    Fixture,
    row,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.acceptance,
    pytest.mark.requires_db,
]


@pytest.fixture(params=["postgresql", *sorted(mysql_live.SERVERS)])
async def database(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Fixture]:
    """Each server runs only when its disposable fixture is enabled."""

    if (
        request.param == "postgresql"
        and os.environ.get("DAITA_RUN_POSTGRES_WRITE_RELEASE") != "1"
    ):
        pytest.skip(
            "set DAITA_RUN_POSTGRES_WRITE_RELEASE=1 for the disposable "
            "postgres-large fixture"
        )
    async with mysql_live.server_database(
        request.param, tmp_path, monkeypatch
    ) as fixture:
        yield fixture


def _counts(database: Fixture) -> tuple[object, object, object]:
    data = database.model.results["write"].output["data"]
    assert isinstance(data, Mapping)
    return data["inserted_rows"], data["updated_rows"], data["skipped_rows"]


async def test_fixture_role_is_restricted_and_cannot_delete_or_create(
    database: Fixture,
) -> None:
    assert await database.server.role_is_restricted(database.admin)


async def test_mixed_upsert_has_an_exact_receipt_and_a_repeat_updates_again(
    database: Fixture,
) -> None:
    await database.seed()
    await database.admin.execute(
        f"INSERT INTO {_TABLE} (domain, name, evidence_url) "
        "VALUES ('stable.test', 'Stable', 'https://evidence.test/stable.test')"
    )
    rows: list[dict[str, object]] = [
        {
            "domain": "existing.test",
            "name": "After",
            "evidence_url": "https://evidence.test/existing",
        },
        row(),
        row("stable.test", "Stable"),
    ]
    database.upsert(rows)
    await database.run()
    receipt = await database.receipt(EffectOutcome.SUCCEEDED)
    assert receipt.payload is not None
    assert receipt.payload["affected_rows"] == 3
    assert _counts(database) == (1, 2, 0)
    actual = await database.rows()
    assert [(item["domain"], item["name"]) for item in actual] == [
        ("existing.test", "After"),
        ("new.test", "New"),
        ("stable.test", "Stable"),
    ]
    assert actual[0]["id"] == 1 and actual[0]["notes"] == "Retained"
    assert actual[1]["id"] > 1 and actual[1]["notes"] is None
    assert database.probe.mutations == 1 and database.probe.server_commits == 1
    assert len(database.approvals) == 1
    approved_arguments = database.approvals[0].arguments["arguments"]
    assert isinstance(approved_arguments, Mapping)
    # The receipt binds Daita's own preview; the approved call carried none.
    assert "preview_fingerprint" not in approved_arguments
    assert str(receipt.payload["preview_fingerprint"]).startswith("sha256:")
    database.upsert(rows)
    await database.run()
    receipts = await database.agent.list_effects()
    assert len(receipts) == 2
    repeated = next(item for item in receipts if item.receipt_id != receipt.receipt_id)
    assert repeated.outcome is EffectOutcome.SUCCEEDED and repeated.payload is not None
    # ON CONFLICT DO UPDATE rewrites a matching row, whether or not it differs.
    assert repeated.payload["affected_rows"] == 3
    assert _counts(database) == (0, 3, 0)
    assert database.probe.mutations == 2 and database.probe.server_commits == 2
    assert await database.rows() == actual
    await database.reopen()
    assert await database.agent.inspect_effect(receipt.receipt_id) == receipt
    assert len(await database.agent.list_effects()) == 2
    assert await database.rows() == actual


async def test_explicit_null_clears_while_omitted_value_is_retained(
    database: Fixture,
) -> None:
    await database.seed()
    database.upsert(
        [
            {
                "domain": "existing.test",
                "name": "Before",
                "evidence_url": "https://evidence.test/existing",
                "notes": None,
            }
        ],
        notes=True,
    )
    await database.run()
    await database.receipt(EffectOutcome.SUCCEEDED)
    assert (await database.rows())[0]["notes"] is None


@pytest.mark.parametrize("operation", ["update", "upsert"])
async def test_denied_approval_has_no_mutation_or_receipt(
    database: Fixture, operation: str
) -> None:
    await database.permissions(operation)
    await database.seed()
    before = await database.rows()
    database.approval_decision = ApprovalDecision.DENY
    database.update() if operation == "update" else database.upsert([row()])
    await database.run()
    assert len(database.approvals) == 1
    assert database.model.results["write"].is_error
    assert not await database.agent.list_effects()
    assert database.probe.mutations == 0 and await database.rows() == before


@pytest.mark.parametrize("operation", ["update", "upsert"])
@pytest.mark.parametrize("change", ["values", "structure", "database_permission"])
async def test_change_during_exact_approval_prevents_mutation(
    database: Fixture, operation: str, change: str
) -> None:
    await database.permissions(operation)
    await database.seed()
    (
        database.update()
        if operation == "update"
        else database.upsert(
            [
                {
                    "domain": "existing.test",
                    "name": "Updated",
                    "evidence_url": "https://evidence.test/existing",
                }
            ]
        )
    )

    async def change_after_preview() -> None:
        if change == "values":
            await database.admin.execute(
                f"UPDATE {_TABLE} SET name = 'Concurrent writer'"
            )
        elif change == "structure":
            await database.admin.execute(
                f"ALTER TABLE {_TABLE} ADD COLUMN release_drift text"
            )
        elif change == "database_permission":
            await database.admin.execute(
                f"REVOKE UPDATE ON {_TABLE} FROM {database.server.role}"
            )

    database.approval_hook = change_after_preview
    await database.run()
    assert len(database.approvals) == 1 and database.model.results["write"].is_error
    assert database.probe.mutations == 0
    assert [item["name"] for item in await database.rows()] == [
        "Concurrent writer" if change == "values" else "Before"
    ]
    # The runtime repeats preflight after approval, before reserving a receipt.
    # These changes must be rejected there, without entering a transaction.
    assert not await database.agent.list_effects()
    assert database.probe.write_pid is None
    error = database.model.results["write"].output["error"]
    assert isinstance(error, Mapping) and error["code"] == "state_changed"


@pytest.mark.parametrize("collision", ["within_batch", "after_preview"])
async def test_second_insert_unique_violation_rolls_back_entire_batch(
    database: Fixture,
    collision: str,
) -> None:
    # A second unique key is real server enforcement, independent of the
    # selected domain conflict key. The first insertion must also roll back.
    rows = [
        row("a.test"),
        {**row("b.test"), "evidence_url": "https://evidence.test/a.test"},
    ]
    expected_rows = []
    if collision == "after_preview":
        rows = [row("a.test"), row("b.test")]

        async def occupy_evidence_url() -> None:
            await database.admin.execute(
                f"INSERT INTO {_TABLE} (domain, name, evidence_url) VALUES "
                "('collision.test', 'Concurrent writer', 'https://evidence.test/b.test')"
            )

        database.approval_hook = occupy_evidence_url
        expected_rows = [
            {
                "id": 1,
                "domain": "collision.test",
                "name": "Concurrent writer",
                "evidence_url": "https://evidence.test/b.test",
                "notes": None,
            }
        ]
    database.upsert(rows)
    await database.run()
    # PostgreSQL's statement raises. MySQL's upsert matches any unique key: a
    # repeated key comes out unlike the preview and Daita rolls back, and a key
    # taken during approval changes the previewed rows, refused before dispatch.
    code, mutations = database.server.batch_outcomes[collision]
    if code:
        receipt = await database.receipt(EffectOutcome.NOT_APPLIED)
        assert receipt.payload is not None
        assert receipt.payload["normalized_error_code"] == code
        assert receipt.payload["affected_rows"] == 0
    else:
        error = database.model.results["write"].output["error"]
        assert isinstance(error, Mapping) and error["code"] == "state_changed"
        assert not await database.agent.list_effects()
    assert database.probe.mutations == mutations
    assert database.probe.commit_attempts == 0
    assert await database.rows() == expected_rows
    assert await database.server.identity_advanced(database.admin)


@pytest.mark.parametrize("operation", ["update", "upsert"])
async def test_wrong_reported_update_count_rolls_back_real_mutation(
    database: Fixture, operation: str
) -> None:
    await database.permissions(operation)
    await database.seed()
    before = await database.rows()
    database.probe.mode = "wrong_update_count"
    (
        database.update()
        if operation == "update"
        else database.upsert(
            [
                {
                    "domain": "existing.test",
                    "name": "Updated",
                    "evidence_url": "https://evidence.test/existing",
                }
            ]
        )
    )
    await database.run()
    receipt = await database.receipt(EffectOutcome.NOT_APPLIED)
    assert receipt.payload is not None
    assert receipt.payload["normalized_error_code"] == "write_affected_rows_mismatch"
    assert database.probe.mutations == 1 and database.probe.commit_attempts == 0
    assert await database.rows() == before


@pytest.mark.parametrize("invalid", ["row_limit", "update_only", "identity"])
async def test_invalid_batch_is_rejected_before_native_dispatch(
    database: Fixture, invalid: str
) -> None:
    await database.permissions(
        "update" if invalid == "update_only" else "upsert", max_rows=2
    )
    # Enabling writes reads the table live; a policy refusal must not connect.
    connected = len(database.probe.connections)
    if invalid == "row_limit":
        database.upsert([row(f"row-{i}.test") for i in range(3)])
    elif invalid == "identity":
        database.model.configure(database.server.insert_identity(database.source_id))
    else:
        database.upsert([row()])
    # Some invalid scopes reject toolbox load; still submit the exact preview
    # to establish a structured denial, without accepting an empty script.
    result = await database.agent.run("Preview only the requested fixture batch.")
    assert result.reason == "completed"
    assert database.model.results["preview"].is_error
    assert "write" not in database.model.results
    assert not database.approvals and not await database.agent.list_effects()
    if invalid == "row_limit":
        # The read-only preview counts the rows, and refuses above the scope's limit.
        assert database.probe.mutations == 0
    else:
        assert len(database.probe.connections) == connected
    assert not await database.rows()


@pytest.mark.parametrize("invalid", ["duplicate_key", "null_key"])
async def test_a_batch_only_the_server_can_refuse_rolls_back_whole(
    database: Fixture, invalid: str
) -> None:
    await database.permissions("upsert", max_rows=2)
    database.upsert(
        [row(), row()] if invalid == "duplicate_key" else [{**row(), "domain": None}]
    )
    await database.run()
    assert database.model.results["write"].is_error
    receipt = await database.receipt(EffectOutcome.NOT_APPLIED)
    assert receipt.payload is not None and receipt.payload["affected_rows"] == 0
    # A NULL key fails on every server; a repeated key fails only PostgreSQL's
    # statement, while MySQL's upsert updates its own new row and Daita rolls back.
    mutations = (
        database.server.batch_outcomes[invalid][1] if invalid == "duplicate_key" else 0
    )
    assert database.probe.mutations == mutations and not await database.rows()


@pytest.mark.parametrize("operation", ["update", "upsert"])
async def test_revoked_daita_permission_stays_revoked_after_reopen(
    database: Fixture, operation: str
) -> None:
    await database.permissions(operation)
    await database.seed()
    before = await database.rows()
    database.update() if operation == "update" else database.upsert([row()])
    database.model.preview_only = True
    await database.run()
    assert not database.model.results["preview"].is_error
    # Owner controls serialize with runs. Exercise revocation between runs,
    # rather than trying to re-enter the run lock from an approval callback.
    await database.permissions("none")
    await database.reopen()
    connections = len(database.probe.connections)
    database.update() if operation == "update" else database.upsert([row()])
    result = await database.agent.run("Try the old fixture write permission.")
    assert result.reason == "completed"
    assert database.model.results["preview"].is_error
    assert not database.approvals and not await database.agent.list_effects()
    assert len(database.probe.connections) == connections
    assert await database.rows() == before


async def _wait_for_lock(database: Fixture) -> None:
    async with asyncio.timeout(10):
        while not await database.server.lock_waiting(database.admin, database.probe):
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("operation", ["update", "upsert"])
async def test_real_lock_timeout_is_bounded_and_does_not_mutate(
    database: Fixture, operation: str
) -> None:
    await database.permissions(operation)
    await database.seed()
    before = await database.rows()
    database.update() if operation == "update" else database.upsert([row()])
    started = monotonic()
    async with database.server.table_lock(database.admin):
        await database.run()
    preview = database.model.results["preview"]
    assert preview.is_error
    assert cast(Mapping[str, Any], preview.output["error"])["code"] == (
        "write_lock_timeout"
    )
    assert await database.agent.list_effects() == ()
    assert monotonic() - started < 15
    assert database.probe.mutations == 0 and await database.rows() == before


async def test_a_concurrent_insert_of_the_same_key_refuses_while_waiting(
    database: Fixture,
) -> None:
    database.upsert([row()])
    transaction = database.admin.transaction()
    task = None
    await transaction.start()
    await database.admin.execute(
        f"INSERT INTO {_TABLE} (domain, name, evidence_url) VALUES "
        "('new.test', 'Concurrent writer', 'https://evidence.test/new.test')"
    )
    try:
        task = asyncio.create_task(database.run())
        await _wait_for_lock(database)
        await transaction.commit()
        await task
    finally:
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if database.admin.is_in_transaction():
            await transaction.rollback()
    receipt = await database.receipt(EffectOutcome.NOT_APPLIED)
    assert (
        receipt.payload is not None
        and receipt.payload["normalized_error_code"] == "write_state_changed"
    )
    assert database.probe.mutations == 0
    assert [item["name"] for item in await database.rows()] == ["Concurrent writer"]


@pytest.mark.parametrize("operation", ["update", "upsert"])
@pytest.mark.parametrize("stage", ["pause_after_mutation", "pause_after_commit"])
async def test_driver_cancellation_preserves_database_truth_and_terminal_receipt(
    database: Fixture, operation: str, stage: str
) -> None:
    await database.permissions(operation)
    await database.seed()
    before = await database.rows()
    database.probe.mode = stage
    (
        database.update()
        if operation == "update"
        else database.upsert([row("a.test"), row("b.test")])
    )
    task = asyncio.create_task(
        database.agent.run("Apply the exact fixture canary once.")
    )
    try:
        await asyncio.wait_for(database.probe.reached.wait(), timeout=15)
        # Inject cancellation at the asyncpg boundary. Cancelling the outer
        # Agent.run instead deliberately drains its already-started effect.
        assert database.probe.worker is not None
        database.probe.worker.cancel()
        result = await asyncio.wait_for(task, timeout=10)
        assert result.reason == "tool_batch_interrupted" and result.final_text is None
        assert len(database.model.requests) == 3 and result.usage.total_tokens == 36
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    outcome = (
        EffectOutcome.NOT_APPLIED
        if stage == "pause_after_mutation"
        # PostgreSQL is asked what became of it; the others keep no record.
        else (
            EffectOutcome.SUCCEEDED
            if database.server.engine == "postgresql"
            else EffectOutcome.UNCERTAIN
        )
    )
    receipt = await database.receipt(outcome)
    if stage == "pause_after_mutation":
        assert await database.rows() == before
        assert database.probe.mutations == 1 and database.probe.server_commits == 0
    else:
        assert await database.rows() != before and database.probe.server_commits == 1
    await database.reopen()
    assert await database.agent.inspect_effect(receipt.receipt_id) == receipt


@pytest.mark.parametrize("operation", ["update", "upsert"])
@pytest.mark.parametrize(
    "stage", ["disconnect_before_commit", "disconnect_after_commit"]
)
async def test_a_lost_commit_is_settled_by_the_server_or_by_the_person(
    database: Fixture, operation: str, stage: str
) -> None:
    def write() -> None:
        (
            database.update()
            if operation == "update"
            else database.upsert([row("different.test")])
        )

    await database.permissions(operation)
    await database.seed()
    before = await database.rows()
    database.probe.mode = stage
    database.update() if operation == "update" else database.upsert([row()])
    await database.run()
    committed = stage == "disconnect_after_commit"
    assert (await database.rows() == before) is not committed
    assert database.probe.commit_attempts == 1
    if database.server.engine == "postgresql":
        await database.receipt(
            EffectOutcome.SUCCEEDED if committed else EffectOutcome.NOT_APPLIED
        )
        assert database.model.results["write"].is_error is not committed
    else:
        await database.receipt(EffectOutcome.UNCERTAIN)
        assert database.model.results["write"].is_error
    await database.reopen()

    # The next write to the table is warned about only where nobody could say.
    database.probe.mode = None
    write()
    await database.run()
    assert not database.model.results["write"].is_error
    warned = "already have gone through" in database.approvals[-1].reason
    assert warned is (database.server.engine != "postgresql")
    assert not await database.agent.list_effects(unresolved_only=True)


@pytest.mark.parametrize("decision", list(EffectResolutionDecision))
async def test_settling_a_lost_commit_by_hand_performs_no_action(
    database: Fixture, decision: EffectResolutionDecision
) -> None:
    if database.server.engine == "postgresql":
        pytest.skip("PostgreSQL settles a lost commit itself")
    await database.permissions("upsert")
    database.probe.mode = "disconnect_after_commit"
    database.upsert([row()])
    await database.run()
    receipt = await database.receipt(EffectOutcome.UNCERTAIN)
    actual, mutations = await database.rows(), database.probe.mutations
    # Allowed even after the source's own write permission was taken away.
    await database.permissions("none")
    requests = len(database.model.requests)
    resolved = await database.agent.resolve_effect(
        receipt.receipt_id,
        expected_digest=receipt.receipt_digest,
        decision=decision,
        note="Fixture administrator independently inspected table state; no retry requested.",
    )
    assert resolved.resolution is not None and resolved.resolution.decision is decision
    assert (
        resolved.outcome is EffectOutcome.UNCERTAIN
        and resolved.payload == receipt.payload
    )
    assert len(database.model.requests) == requests
    assert database.probe.mutations == mutations and await database.rows() == actual
    await database.reopen()
    assert await database.agent.inspect_effect(receipt.receipt_id) == resolved


@pytest.mark.parametrize("count", [1, 100, 1000])
async def test_bounded_batch_size_records_real_transaction_duration(
    database: Fixture, count: int, record_property: Callable[[str, object], None]
) -> None:
    preview = await database.agent.preview_source_permissions(
        source_id=database.source_id,
        read_mode="all",
        read_resource_ids=(),
        relational_write_scopes={
            "write_acceptance.cells": {
                "allowed_operations": ("insert", "update"),
                "allowed_insert_columns": ("k", "v"),
                "allowed_update_columns": ("v",),
                "max_rows": 1000,
            }
        },
    )
    await database.agent.apply_source_permissions(
        source_id=database.source_id,
        confirmation_fingerprint=preview.confirmation_fingerprint,
    )
    database.model.configure(
        database.server.upsert(
            database.source_id,
            "write_acceptance.cells",
            ["k", "v"],
            "k",
            [{"k": i, "v": i} for i in range(count)],
        )
    )
    started = monotonic()
    await database.run()
    elapsed = monotonic() - started
    receipt = await database.receipt(EffectOutcome.SUCCEEDED)
    assert receipt.payload is not None
    assert receipt.payload["affected_rows"] == count
    assert _counts(database) == (count, 0, 0)
    actual = await database.admin.fetch(
        "SELECT k, v FROM write_acceptance.cells ORDER BY k"
    )
    assert [tuple(item) for item in actual] == [(i, i) for i in range(count)]
    assert database.probe.mutations == 1 and database.probe.server_commits == 1
    record_property("batch_rows", count)
    record_property("scripted_agent_wall_seconds", round(elapsed, 6))
    record_property(
        f"{database.server.engine}_version",
        await database.server.version(database.admin),
    )


async def test_wide_batch_cannot_bypass_byte_and_exact_approval_limits(
    database: Fixture,
) -> None:
    connected = len(database.probe.connections)
    database.upsert([row(f"company-{i:04d}.test") for i in range(1000)])
    await database.run()
    error = database.model.results["preview"].output["error"]
    assert isinstance(error, Mapping) and error["code"] == "write_too_large"
    assert "64 KiB" in str(error["message"])
    assert len(database.probe.connections) == connected and not database.approvals
    assert not await database.agent.list_effects() and not await database.rows()


@pytest.mark.parametrize("operation", ["update", "upsert"])
async def test_foreground_cancellation_drains_started_write_and_retains_commit(
    database: Fixture, operation: str
) -> None:
    await database.permissions(operation)
    await database.seed()
    database.probe.mode = "pause_after_mutation"
    database.update() if operation == "update" else database.upsert([row()])
    task = asyncio.create_task(database.agent.run("Apply the fixture canary once."))
    try:
        await asyncio.wait_for(database.probe.reached.wait(), timeout=15)
        task.cancel()
        # Let the shielded native operation finish normally. User cancellation
        # must not pretend an already-started external effect was rolled back.
        database.probe.release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=10)
    finally:
        if not task.done():
            task.cancel()
        database.probe.release.set()
        await asyncio.gather(task, return_exceptions=True)
    receipt = await database.receipt(EffectOutcome.SUCCEEDED)
    assert database.probe.mutations == 1 and database.probe.server_commits == 1
    actual = await database.rows()
    if operation == "update":
        assert [item["name"] for item in actual] == ["Updated"]
    else:
        assert len(actual) == 2
    await database.reopen()
    assert await database.agent.inspect_effect(receipt.receipt_id) == receipt
    assert await database.rows() == actual
    assert database.probe.mutations == 1
