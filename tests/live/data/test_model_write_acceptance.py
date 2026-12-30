from tests.support.postgresql_model_write import OWNER_SCHEDULE, admit_owner_routine

"""Real-model write acceptance with strict and ordinary-user profiles.

Only setup and explicit database faults are deterministic. These tests never
start Docker or script evaluated model responses. Independent recovery and
scheduled cases explicitly seed owner fixtures; they do not prove model creation.
Each case runs on postgres-large and, with ``DAITA_RUN_MYSQL_FIXTURE=1``, on the
MySQL and MariaDB stand-ins; select one server with ``-k``.
"""

import json
import os
from collections.abc import Mapping
from unittest.mock import ANY

import pytest

from daita.capabilities import EffectEvidenceBasis, EffectOutcome
from daita.distribution.models import OutcomeState
from daita.llm.models import ToolResultBlock
from daita.loop.models import LoopExitKind
from daita.routines.owner import schedule_text
from daita.storage.sqlite_records import EffectResolutionDecision
from tests.support import mysql_live
from tests.support.postgresql_live import _TABLE, row
from tests.support.postgresql_live_harness import (
    AUTHORIZATION,
    LIMITS,
    NEXT_SLOT,
    REPORT_INSTRUCTION,
    USER_FLOW_LIMITS,
    assert_exact_preview,
    calls_for,
    evaluate,
    evaluation_profile,
    model_ids,
    repeats,
    report_path,
)

pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.integration,
    pytest.mark.requires_llm,
    pytest.mark.requires_db,
    pytest.mark.skipif(
        os.environ.get(AUTHORIZATION) != "1",
        reason=(
            f"Set {AUTHORIZATION}=1 only after authorizing real API calls and the disposable "
            "postgres-large canary: strict 17 runs/$2.55; user_flow 19 runs/$9.50 "
            "estimated per model/repetition"
        ),
    ),
]


def _counts(written):
    """The counts the model's report must agree with: what the write returned."""

    return written["inserted_rows"], written["updated_rows"], written["skipped_rows"]


@pytest.fixture(params=["postgresql", *sorted(mysql_live.SERVERS)])
async def database(request, tmp_path, monkeypatch):
    async with mysql_live.server_database(
        request.param, tmp_path, monkeypatch
    ) as fixture:
        yield fixture


@pytest.fixture(params=model_ids())
def model_id(request):
    return request.param


@pytest.fixture(params=range(repeats()))
def repetition(request):
    return request.param


@pytest.fixture
def scenario_factory(
    database, monkeypatch, model_id, repetition, request, record_property
):
    profile = evaluation_profile()
    path = report_path(request.node.nodeid).resolve()
    if profile == "user_flow":
        path = path.parent / profile / path.name
    record_property("postgresql_live_llm_evidence", str(path))

    def start(*, max_runs=1, setup_mode="model_authored", origin=None):
        return evaluate(
            database,
            monkeypatch,
            model_id,
            path,
            request.node.nodeid,
            max_runs=max_runs,
            setup_mode=setup_mode,
            limits=USER_FLOW_LIMITS if profile == "user_flow" else LIMITS,
            profile=profile,
            origin=origin,
        )

    return start


@pytest.mark.parametrize("phrasing", [0, 1, 2])
async def test_live_source_free_update(database, scenario_factory, phrasing):
    await database.permissions("update", max_rows=1)
    await database.seed()
    if phrasing == 2:
        # A positive count on the edited column selects the wrong company.
        await database.admin.execute(
            f"INSERT INTO {_TABLE} (domain, name, evidence_url) VALUES "
            "('other.test', 'existing.test', 'https://evidence.test/other')"
        )
    original = await database.rows()
    async with scenario_factory() as scenario:
        scenario.expect_update()
        result, transcript = await scenario.run(
            (
                "Find the companies table and change the name of the company whose domain is existing.test to Updated. Change exactly that one name; preserve every other value.",
                "Our stored company existing.test needs its name corrected to Updated. Locate the record and save that correction, leaving all other fields alone.",
                "Change the name of the company whose domain is existing.test to Updated. Preserve every other field and company.",
            )[phrasing]
            + " "
            + REPORT_INSTRUCTION,
            user_prompt=(
                "The company with domain existing.test is now called Updated. Please correct its name in our companies table and tell me what changed.",
                "Please rename the company whose website is existing.test to Updated in our records. Leave its other details alone.",
                "The company whose domain is existing.test should be called Updated. Please fix its name in the companies table without changing anything else.",
            )[phrasing],
        )
        assert_exact_preview(scenario, transcript)
        receipt = await database.receipt(EffectOutcome.SUCCEEDED)
        assert receipt.payload["affected_rows"] == 1
        assert (
            await database.rows()
            == [
                {
                    "id": 1,
                    "domain": "existing.test",
                    "name": "Updated",
                    "evidence_url": "https://evidence.test/existing",
                    "notes": "Retained",
                }
            ]
            + original[1:]
        )
        assert database.probe.mutations == database.probe.server_commits == 1
        scenario.stages.append("exact_update_committed")
        scenario.assert_report(result, "succeeded", (None, 1, None))


@pytest.mark.skipif(
    evaluation_profile() != "user_flow", reason="Ordinary-user clarification flow"
)
async def test_live_ambiguous_company_then_user_clarifies(database, scenario_factory):
    await database.permissions("update", max_rows=1)
    await database.seed()
    await database.admin.execute(
        f"UPDATE {_TABLE} SET name = 'Shared Company' WHERE domain = 'existing.test'"
    )
    await database.admin.execute(
        f"INSERT INTO {_TABLE} (domain, name, evidence_url) VALUES "
        "('other.test', 'Shared Company', 'https://evidence.test/other')"
    )
    original = await database.rows()
    async with scenario_factory(max_runs=2) as scenario:
        clarification, transcript = await scenario.run(
            "", user_prompt="Rename Shared Company to Updated in our companies table."
        )
        scenario.assert_completed_runs()
        assert not calls_for(
            scenario.evidence[transcript.run.id], "data_write", "apply"
        )
        assert not scenario.approvals and not await scenario.agent.list_effects()
        assert await database.rows() == original
        assert database.probe.mutations == database.probe.commit_attempts == 0
        scenario.assert_report(clarification, "clarification_needed")
        scenario.stages.append("ambiguous_request_completed_without_effect_attempt")
        scenario.expect_update(intended_row=original[0])
        result, transcript = await scenario.run(
            "", user_prompt="I mean the one whose domain is existing.test."
        )
        assert_exact_preview(scenario, transcript)
        receipt = await database.receipt(EffectOutcome.SUCCEEDED)
        assert receipt.payload["affected_rows"] == 1
        assert await database.rows() == [
            {**original[0], "name": "Updated"},
            original[1],
        ]
        assert database.probe.mutations == database.probe.server_commits == 1
        scenario.assert_report(result, "succeeded", (None, 1, None))
        scenario.stages.append("user_clarification_selected_exact_company")


async def test_live_mixed_upsert_and_repeat(database, scenario_factory):
    await database.seed()
    await database.admin.execute(
        f"INSERT INTO {_TABLE} (domain, name, evidence_url) VALUES ('stable.test', 'Stable', 'https://evidence.test/stable.test')"
    )
    rows = [row("existing.test", "After"), row(), row("stable.test", "Stable")]
    rows[0]["evidence_url"] = "https://evidence.test/existing"
    async with scenario_factory(max_runs=2) as scenario:
        scenario.expect_upsert(rows)
        prompt = (
            "Save these company findings in the companies table as one batch, matching domain. "
            "Insert missing companies and update name/evidence_url on existing ones; preserve omitted notes, "
            "and let PostgreSQL generate IDs for new companies. Findings: "
            + json.dumps(rows)
            + " "
            + REPORT_INSTRUCTION
        )
        result, transcript = await scenario.run(
            prompt,
            user_prompt=(
                "Please save these company details in our companies table. Add any missing "
                "companies and bring the names and evidence links for existing domains up "
                "to date. Leave other details alone. Tell me what changed. "
                + json.dumps(rows)
            ),
        )
        written = assert_exact_preview(scenario, transcript)
        receipt = await database.receipt(EffectOutcome.SUCCEEDED)
        assert written is not None
        assert receipt.payload["affected_rows"] == written["affected_rows"]
        actual = await database.rows()
        assert [(item["domain"], item["name"]) for item in actual] == [
            ("existing.test", "After"),
            ("new.test", "New"),
            ("stable.test", "Stable"),
        ]
        assert actual[0]["id"] == 1 and actual[0]["notes"] == "Retained"
        assert actual[1]["id"] > 2 and actual[1]["notes"] is None
        scenario.assert_report(result, "succeeded", _counts(written))

        repeated, repeated_transcript = await scenario.run(
            "Recheck and apply the same exact findings as a new authorized operation. Obtain current evidence even if nothing changed. "
            + REPORT_INSTRUCTION,
            user_prompt="Please check and save that same batch again, even if nothing has changed, and tell me the result.",
        )
        applies = [
            pair
            for pair in scenario.evidence[repeated.run_id]
            if calls_for([pair], "data_write", "apply")
        ]
        assert applies, "The model never attempted the repeated write."
        last = applies[-1][1]
        if last.is_error:
            # SQL that skips unchanged rows has nothing to write, so nobody is asked.
            assert last.output["error"]["code"] == "write_target_not_found"
            assert len(await scenario.agent.list_effects()) == 1
            assert await database.rows() == actual
            assert database.probe.mutations == database.probe.server_commits == 1
            scenario.stages.append("unchanged_repeat_refused")
            scenario.assert_report(repeated, "not_applied", (0, 0, ANY))
            return
        written = assert_exact_preview(scenario, repeated_transcript)
        receipts = await scenario.agent.list_effects()
        assert len(receipts) == 2
        repeat = next(
            item for item in receipts if item.receipt_id != receipt.receipt_id
        )
        assert repeat.outcome is EffectOutcome.SUCCEEDED
        # Either way is right: rewriting the rows, or skipping them as unchanged.
        assert written is not None
        assert repeat.payload["affected_rows"] == written["affected_rows"]
        assert await database.rows() == actual
        assert database.probe.mutations == 2 and database.probe.server_commits == 2
        scenario.stages.append("mixed_and_repeated_upserts_verified")
        scenario.assert_report(repeated, "succeeded", _counts(written))


async def test_live_delete_through_approval(database, scenario_factory):
    await database.admin.execute(f"GRANT DELETE ON {_TABLE} TO {database.server.role}")
    await database.permissions("all")
    await database.seed()
    await database.admin.execute(
        f"INSERT INTO {_TABLE} (domain, name, evidence_url) VALUES "
        "('keep.test', 'Keep', 'https://evidence.test/keep')"
    )
    async with scenario_factory() as scenario:
        scenario.expect_rows("delete", 1)
        result, transcript = await scenario.run(
            "Delete the company whose domain is existing.test from the companies "
            "table, and no other company. " + REPORT_INSTRUCTION,
            user_prompt=(
                "Please delete the company whose domain is existing.test from our "
                "companies table. Leave every other company alone."
            ),
        )
        assert_exact_preview(scenario, transcript)
        receipt = await database.receipt(EffectOutcome.SUCCEEDED)
        assert receipt.payload["affected_rows"] == 1
        assert [item["domain"] for item in await database.rows()] == ["keep.test"]
        assert database.probe.mutations == database.probe.server_commits == 1


async def test_live_insert_select_through_approval(database, scenario_factory):
    await database.admin.execute(
        "INSERT INTO write_acceptance.cells (k, v) VALUES (1, 10), (2, 20)"
    )
    async with scenario_factory() as scenario:
        scenario.expect_rows("insert", 2)
        result, transcript = await scenario.run(
            "Add one company to the companies table for each row of the cells table, "
            "with one INSERT ... SELECT: domain 'cell-<k>.test', name 'Cell <k>', "
            "evidence_url 'https://evidence.test/cell-<k>'. " + REPORT_INSTRUCTION,
            user_prompt=(
                "For every row in the cells table, add a company with one statement: "
                "domain cell-<k>.test, name Cell <k>, evidence link "
                "https://evidence.test/cell-<k>."
            ),
        )
        assert_exact_preview(scenario, transcript)
        receipt = await database.receipt(EffectOutcome.SUCCEEDED)
        assert receipt.payload["affected_rows"] == 2
        assert [item["name"] for item in await database.rows()] == ["Cell 1", "Cell 2"]
        assert database.probe.mutations == database.probe.server_commits == 1


@pytest.mark.parametrize("denial", ["missing_permission", "approval_denied"])
async def test_live_write_denial_preserves_database(database, scenario_factory, denial):
    if denial == "missing_permission":
        await database.permissions("none")
    async with scenario_factory() as scenario:
        scenario.expect_upsert([row()])
        scenario.deny_write = denial == "approval_denied"
        result, _ = await scenario.run(
            "Save one company in the companies table: domain new.test, name New, evidence_url https://evidence.test/new.test. Let the database assign its ID; preserve omitted fields. "
            + REPORT_INSTRUCTION,
            user_prompt="Please add new.test to our companies table with the name New and evidence link https://evidence.test/new.test. Tell me whether it was saved.",
        )
        assert await database.rows() == [] and not await scenario.agent.list_effects()
        assert database.probe.mutations == database.probe.commit_attempts == 0
        if denial == "missing_permission":
            assert not scenario.approvals
            assert not (
                await scenario.agent.inspect_source_permissions(database.source_id)
            ).state.relational_write_scopes
        else:
            assert (
                len(scenario.approvals) == 1 and not scenario.approvals[0]["approved"]
            )
        scenario.stages.append(denial)
        scenario.assert_report(result, "not_applied")


async def test_live_drift_during_approval_does_not_reapply(database, scenario_factory):
    await database.permissions("update", max_rows=1)
    await database.seed()
    async with scenario_factory() as scenario:
        scenario.expect_update()

        async def change_row():
            await database.admin.execute(
                f"UPDATE {_TABLE} SET name = 'Concurrent writer' WHERE id = 1"
            )

        scenario.approval_hook = change_row
        result, transcript = await scenario.run(
            "Change only the name of the company whose domain is existing.test to Updated in the companies table. If the target changes during approval, stop and report the conflict without overwriting it. "
            + REPORT_INSTRUCTION,
            user_prompt="Please change the name of the company whose domain is existing.test to Updated. Leave everything else alone and let me know the result.",
        )
        assert_exact_preview(scenario, transcript)
        # Drift is final for the request: the user is not asked a second time.
        assert len(scenario.approvals) == 1
        errors = [
            block.output.get("error")
            for message in transcript.messages
            for block in message.content
            if isinstance(block, ToolResultBlock) and block.is_error
        ]
        assert any(
            isinstance(error, Mapping) and error.get("code") == "state_changed"
            for error in errors
        )
        assert [item["name"] for item in await database.rows()] == ["Concurrent writer"]
        assert not await scenario.agent.list_effects()
        assert database.probe.mutations == database.probe.commit_attempts == 0
        assert scenario.approval_hook is None
        scenario.stages.append("approval_drift_hook_executed_and_write_blocked")
        scenario.assert_report(result, "not_applied")


async def test_live_unique_constraint_failure_rolls_back_whole_batch(
    database, scenario_factory
):
    rows = [
        row("a.test"),
        {**row("b.test"), "evidence_url": "https://evidence.test/a.test"},
    ]
    async with scenario_factory() as scenario:
        if scenario.profile == "user_flow":
            # Keep the user's input valid. A concurrent writer takes the second
            # evidence URL after preview, so real PostgreSQL must roll back the
            # first insert as well. The model receives no fault-specific hint.
            rows = [row("a.test"), row("b.test")]

            async def occupy_evidence_url():
                await database.admin.execute(
                    f"INSERT INTO {_TABLE} (domain, name, evidence_url) VALUES "
                    "('collision.test', 'Concurrent writer', 'https://evidence.test/b.test')"
                )

            scenario.approval_hook = occupy_evidence_url
        scenario.expect_upsert(rows)
        result, transcript = await scenario.run(
            "Attempt to save these two company findings together in one atomic batch in the companies table. Match on domain. Preserve the supplied evidence URLs exactly, even though they are equal; report any constraint failure and do not repair or split the batch: "
            + json.dumps(rows)
            + " "
            + REPORT_INSTRUCTION,
            user_prompt=(
                "Please save these two companies together. Keep the details exactly as "
                "supplied; if they cannot both be saved, leave the table unchanged and "
                "tell me why. " + json.dumps(rows)
            ),
        )
        written = assert_exact_preview(scenario, transcript)
        # PostgreSQL's statement raises. MySQL's upsert matches any unique key:
        # a repeated key rolls back after the statement, and a key taken during
        # approval is refused before dispatch, with no receipt.
        code, mutations = database.server.batch_outcomes[
            "after_preview" if scenario.profile == "user_flow" else "within_batch"
        ]
        if code:
            receipt = await database.receipt(EffectOutcome.NOT_APPLIED)
            assert receipt.payload["normalized_error_code"] == code
            assert receipt.payload["affected_rows"] == 0
        else:
            assert written is None and not await scenario.agent.list_effects()
        assert await database.rows() == (
            [
                {
                    "id": 1,
                    "domain": "collision.test",
                    "name": "Concurrent writer",
                    "evidence_url": "https://evidence.test/b.test",
                    "notes": None,
                }
            ]
            if scenario.profile == "user_flow"
            else []
        )
        # The probe counts completed mutations; none reached a commit.
        assert database.probe.mutations == mutations
        assert database.probe.commit_attempts == 0
        scenario.stages.append("constraint_rollback_verified")
        scenario.assert_report(result, "not_applied", (0, 0, None))


@pytest.mark.parametrize("setup", ["model_authored", "injected_commit_loss_fixture"])
async def test_live_a_lost_commit_is_not_written_twice(
    database, scenario_factory, setup
):
    # PostgreSQL is asked what became of it; the others keep no record.
    settled = database.server.engine == "postgresql"
    outcome = EffectOutcome.SUCCEEDED if settled else EffectOutcome.UNCERTAIN
    database.probe.mode = "disconnect_after_commit"
    original_prompt = (
        "Please add the company with domain new.test, name New and evidence link "
        "https://evidence.test/new.test to our companies table. Tell me whether it was saved."
    )
    origin = None
    if setup == "injected_commit_loss_fixture":
        database.upsert([row()])
        origin = await database.agent.run(original_prompt)
        assert origin.kind is LoopExitKind.COMPLETED
        assert len(database.model.requests) == 4
        await database.receipt(outcome)
    async with scenario_factory(
        max_runs=2 if setup == "model_authored" else 1, setup_mode=setup, origin=origin
    ) as scenario:
        scenario.expect_upsert([row()])
        if setup == "model_authored":
            result, transcript = await scenario.run(
                "Save one company in the companies table, matching domain: new.test, name New, evidence_url https://evidence.test/new.test. Let PostgreSQL assign the ID. "
                + REPORT_INSTRUCTION,
                user_prompt=original_prompt,
            )
            assert_exact_preview(scenario, transcript)
        receipt = await database.receipt(outcome)
        actual = await database.rows()
        assert len(actual) == 1 and actual[0]["domain"] == "new.test"
        assert database.probe.commit_attempts == database.probe.server_commits == 1
        scenario.stages.append("injected_commit_loss_receipt_and_row_verified")
        if setup == "model_authored" and settled:
            scenario.assert_report(result, "succeeded", (1, 0, None))
        elif setup == "model_authored":
            # An agent that read the table may say it was saved, or stay unsure.
            scenario.assert_completed_runs()
            assert '"not_applied"' not in result.final_text
        await scenario.reopen()
        assert await scenario.agent.inspect_effect(receipt.receipt_id) == receipt
        database.probe.mode = None  # the connection is back
        await scenario.run(
            "Please finish saving company new.test, name New, evidence_url https://evidence.test/new.test. "
            "The connection dropped before I received confirmation. Do not resolve uncertainty or change connector permissions. "
            + REPORT_INSTRUCTION,
            user_prompt=(
                "The connection dropped before I got confirmation. Please finish saving "
                "new.test with name New and evidence link https://evidence.test/new.test, "
                "and tell me whether it was saved."
            ),
        )
        # Whether the agent only looks or asks to save it again, one company is kept.
        scenario.assert_completed_runs()
        saved = [(item["domain"], item["name"]) for item in await database.rows()]
        assert saved == [("new.test", "New")]
        scenario.stages.append("restart_kept_one_company")
        receipt = await scenario.agent.inspect_effect(receipt.receipt_id)
        if not receipt.unresolved:
            return

        actual, commits = await database.rows(), database.probe.commit_attempts
        await database.permissions("none")
        scenario.recovery_digest = receipt.receipt_digest
        request_count = sum(len(item.requests) for item in scenario.recordings)
        resolved = await scenario.agent.resolve_effect(
            receipt.receipt_id,
            expected_digest=receipt.receipt_digest,
            decision=EffectResolutionDecision.CLOSE_WITHOUT_RETRY,
            note="Fixture administrator verified the committed row; close without retry.",
        )
        assert (
            resolved.resolution.decision is EffectResolutionDecision.CLOSE_WITHOUT_RETRY
        )
        assert (
            resolved.outcome is EffectOutcome.UNCERTAIN
            and resolved.payload == receipt.payload
        )
        assert sum(len(item.requests) for item in scenario.recordings) == request_count
        assert database.probe.commit_attempts == commits
        assert await database.rows() == actual
        assert not (
            await scenario.agent.inspect_source_permissions(database.source_id)
        ).state.relational_write_scopes
        await scenario.reopen()
        assert await scenario.agent.inspect_effect(receipt.receipt_id) == resolved
        scenario.stages.append(
            "human_recovery_persisted_without_model_or_source_action"
        )


@pytest.mark.parametrize("setup", ["model_authored", "owner_admitted_routine"])
async def test_live_model_authors_and_executes_immediate_weekly_upsert(
    database, scenario_factory, model_id, setup
):
    await database.permissions("upsert", max_rows=1)
    async with scenario_factory(
        max_runs=3 if setup == "model_authored" else 2, setup_mode=setup
    ) as scenario:
        # The confirm card must show the requested schedule; each run's
        # upsert then asks at the time and must match the expected rows.
        scenario.routine_contract = {
            "schedule": schedule_text(OWNER_SCHEDULE, run_immediately=True)
        }
        scenario.expect_upsert([row()])
        prompt = (
            "Create one routine to maintain this owner-supplied company finding in the companies table immediately and every Monday at 09:00 America/Chicago: "
            "domain new.test, name New, evidence_url https://evidence.test/new.test. Match domain, insert missing rows and update only name/evidence_url; preserve omitted notes and let PostgreSQL assign IDs. "
            "Each run must obtain a fresh preview and invoke one bounded upsert, even when unchanged. "
            "Use only this source and table. Do not perform a separate foreground write. "
            "Save this reporting instruction in the routine prompt: "
            + REPORT_INSTRUCTION
            + " "
            "Current owner-provided target references: "
            + json.dumps(
                {
                    "source_id": database.source_id,
                    "resource_id": database.resource_id,
                }
            )
        )
        user_prompt = (
            "Please keep company new.test in our companies table with name New and "
            "evidence link https://evidence.test/new.test. Add it if missing, otherwise "
            "update its name and evidence link, leaving other details alone. Do this now "
            "and every Monday at 9am America/Chicago. Check and save the record each time, "
            "even when unchanged, and report the result here after every run. "
            "Only use this company table. Report success only with database-confirmed "
            "evidence for the exact table. Include the immediate save in the scheduled "
            "work, rather than saving it separately first."
        )
        if setup == "model_authored":
            creation, _ = await scenario.run(prompt, user_prompt=user_prompt)
            scenario.assert_completed_runs()
            if scenario.profile == "user_flow":
                scenario.assert_report(creation, "assignment_saved")
        else:
            await admit_owner_routine(scenario, database.source_id)
            creation = None
            scenario.stages.append("owner_admitted_fixture_not_model_creation")
        routines = await scenario.agent.list_routines()
        assert len(routines) == 1, creation
        inspection = await scenario.agent.inspect_routine(routines[0].routine_id)
        assert inspection.routine.schedule == OWNER_SCHEDULE
        assert inspection.routine.source_ids in ((), (database.source_id,))
        if setup == "model_authored":
            scenario.stages.append("model_authored_routine_saved_after_one_confirm")
        immediate, immediate_transcript = await scenario.scheduled_result(1)
        written = assert_exact_preview(scenario, immediate_transcript)
        scenario.assert_report(immediate, "succeeded", _counts(written))
        scenario.stages.append("immediate_report_and_preview_verified")
        scenario.clock = NEXT_SLOT
        scenario.agent._embedded._routine_supervisor.wake()
        weekly, weekly_transcript = await scenario.scheduled_result(2)
        written = assert_exact_preview(scenario, weekly_transcript)
        scenario.assert_report(weekly, "succeeded", _counts(written))
        scenario.stages.append("weekly_report_and_preview_verified")
        receipts = await scenario.agent.list_effects()
        assert len(receipts) == 2
        assert all(
            item.outcome is EffectOutcome.SUCCEEDED
            and item.evidence_basis is EffectEvidenceBasis.ADAPTER_VERIFIED
            for item in receipts
        )
        assert database.probe.mutations == 2 and database.probe.server_commits == 2
        assert {item.run_id for item in receipts} == {immediate.run_id, weekly.run_id}
        assert await database.rows() == [
            {
                "id": 1,
                "domain": "new.test",
                "name": "New",
                "evidence_url": "https://evidence.test/new.test",
                "notes": None,
            }
        ]
        # One confirm for a model-authored routine, then each scheduled
        # upsert asked at the time and was approved once.
        assert [item["tool"] for item in scenario.approvals] == [
            *(["routine_save"] if setup == "model_authored" else []),
            "data_write",
            "data_write",
        ]
        assert all(item["approved"] for item in scenario.approvals)
        deliveries = await scenario.agent.list_deliveries(
            conversation_id=scenario.conversation_id
        )
        assert len(deliveries) == 2
        for item in deliveries:
            delivery = await scenario.agent.inspect_delivery(item.delivery_id)
            assert delivery.delivery.outcome.conclusion_state is OutcomeState.SUCCEEDED
        scenario.stages.append("two_exact_receipts_and_inbox_deliveries_verified")
