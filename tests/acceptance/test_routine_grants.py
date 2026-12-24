"""Writes a person allowed in advance: they need no card, and nothing else gains."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from daita import (
    Agent,
    ApprovalDecision,
    ApprovalRequest,
    IntervalSchedule,
    RoutineIntent,
)
from daita._json import FrozenJsonObject
from daita.capabilities import EffectOutcome
from daita.capability_runtime import CapabilityRuntime
from daita.cli import _effect_receipt_mapping
from daita.llm.models import ToolCall, ToolResultBlock
from daita.routines.models import TableWriteGrant
from daita.tui.screens.routines import render_routine_details
from tests.support.host import bounded
from tests.support.native_writes import (
    NOW,
    TABLE,
    create_fixture,
    measured_step,
    response,
    scheduled_write_script,
)
from tests.support.workspace import workspace_for

pytestmark = [pytest.mark.acceptance, pytest.mark.integration]


@dataclass
class _Fixture:
    agent: Agent
    provider: Any
    db: Any
    batch: Mapping[str, object]
    constraints: Mapping[str, object]

    @property
    def source_id(self) -> str:
        return str(self.batch["source_id"])

    async def routine(self, *operations: str) -> str:
        """A routine whose runs may use ``operations`` on the fixture's table.

        With none it names its source and holds no grant.
        """

        routine = await self.agent.create_routine(
            RoutineIntent(
                title="Daily totals",
                prompt="Upsert today's totals.",
                schedule=IntervalSchedule(3_600, NOW + timedelta(hours=1)),
                sources=(self.source_id,),
                allow_writes=(
                    (
                        FrozenJsonObject.from_mapping(
                            {
                                "source": self.source_id,
                                "table": TABLE,
                                "operations": operations,
                            }
                        ),
                    )
                    if operations
                    else ()
                ),
            )
        )
        return routine.routine_id

    async def run(self, routine_id: str, *, delegated: bool = False) -> str:
        """Run the routine once on its scripted upsert; return what it reported."""

        script = scheduled_write_script(self.batch)
        if delegated:
            call = ToolCall("split", "delegate", {"goal": "Upsert.", "context": ""})
            script = [
                measured_step(response(call)),
                *script,
                measured_step(response(text="Delegated.")),
            ]
        self.provider.replace_script(script)
        inspection = await self.agent.inspect_routine(routine_id)
        assert inspection is not None
        conversation_id = inspection.routine.conversation_id
        earlier = {
            item.delivery_id
            for item in await self.agent.list_deliveries(
                conversation_id=conversation_id
            )
        }
        await self.agent.run_routine_now(
            routine_id, expected_revision=inspection.routine.revision
        )

        async def delivered() -> object:
            deliveries = await self.agent.list_deliveries(
                conversation_id=conversation_id
            )
            return next(
                (item for item in deliveries if item.delivery_id not in earlier), None
            )

        return str((await bounded(delivered, timeout=30)).conclusion_preview)


@asynccontextmanager
async def _opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, approval_handler: Any = None
) -> AsyncIterator[_Fixture]:
    agent, provider, db, _alpha, _binding, _resource, constraints, batch, clock, _ = (
        await create_fixture(tmp_path, monkeypatch)
    )
    await agent.close()
    agent = await Agent.open(
        "native-acceptance",
        root=tmp_path,
        workspace=workspace_for(tmp_path),
        model=provider,
        model_profile=provider.model_profile,
        clock=lambda: clock[0],
        approval_handler=approval_handler,
    )
    try:
        yield _Fixture(agent, provider, db, batch, constraints)
    finally:
        await agent.close()


@pytest.fixture
async def fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[_Fixture]:
    """No approval handler: whatever would ask a person is refused instead."""

    async with _opened(tmp_path, monkeypatch) as opened:
        yield opened


async def test_an_allowed_write_commits_without_a_card_and_its_receipt_says_so(
    fixture: _Fixture,
) -> None:
    routine_id = await fixture.routine("insert", "update")
    assert "Saved today's totals." in await fixture.run(routine_id)
    assert fixture.db.inserts() == 1
    inspection = await fixture.agent.inspect_routine(routine_id)
    assert inspection is not None
    (receipt,) = await fixture.agent.list_effects()
    assert receipt.outcome is EffectOutcome.SUCCEEDED
    assert receipt.capability_grant_digest == inspection.routine.grants[0].digest
    assert _effect_receipt_mapping(receipt)["approved_in_advance"] is True


@pytest.mark.parametrize("case", ("operation", "cascade", "subrun"))
async def test_a_write_outside_what_was_allowed_still_needs_a_person(
    fixture: _Fixture, case: str
) -> None:
    # The scripted upsert inserts and updates, so insert alone does not cover it.
    operations = ("insert",) if case == "operation" else ("insert", "update")
    if case == "cascade":
        fixture.db.guardrails["cascades"] = json.dumps(["public.children"])
    routine_id = await fixture.routine(*operations)
    await fixture.run(routine_id, delegated=case == "subrun")
    assert not fixture.provider.steps or case != "subrun"
    assert fixture.db.inserts() == 0
    assert await fixture.agent.list_effects() == ()


async def test_changing_the_tables_permission_ends_what_was_allowed(
    fixture: _Fixture,
) -> None:
    routine_id = await fixture.routine("insert", "update")
    preview = await fixture.agent.preview_source_permissions(
        source_id=fixture.source_id,
        read_mode="all",
        read_resource_ids=(),
        relational_write_scopes={TABLE: {**fixture.constraints, "max_rows": 5}},
    )
    await fixture.agent.apply_source_permissions(
        source_id=fixture.source_id,
        confirmation_fingerprint=preview.confirmation_fingerprint,
    )
    assert "approval_unavailable" in await fixture.run(routine_id)
    assert fixture.db.inserts() == 0
    inspection = await fixture.agent.inspect_routine(routine_id)
    assert inspection is not None
    assert inspection.lapsed_grants == (TABLE,)
    assert "its permission changed" in render_routine_details(inspection)


async def test_a_grant_the_routine_no_longer_holds_is_refused_before_the_write(
    fixture: _Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    routine_id = await fixture.routine("insert", "update")

    load = CapabilityRuntime._routine_with_grants

    async def outdated(self: CapabilityRuntime, run: Any) -> Any:
        routine = await load(self, run)
        assert routine is not None
        (grant,) = routine.grants
        assert isinstance(grant, TableWriteGrant)
        wider = replace(grant, operations=("insert", "update", "delete"))
        return replace(routine, grants=(wider,))

    monkeypatch.setattr(CapabilityRuntime, "_routine_with_grants", outdated)
    assert "Saved" not in await fixture.run(routine_id)
    assert fixture.db.inserts() == 0
    assert await fixture.agent.list_effects() == ()


async def test_always_allow_writes_now_and_stops_asking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[ApprovalRequest] = []

    async def person(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        return ApprovalDecision.ALWAYS_ALLOW

    async with _opened(tmp_path, monkeypatch, person) as opened:
        routine_id = await opened.routine()
        assert "Saved today's totals." in await opened.run(routine_id)
        (card,) = asked
        assert card.always_allow == f"insert and update rows in {TABLE}"
        # A person approved this one at the time, so no grant is on its receipt.
        (receipt,) = await opened.agent.list_effects()
        assert receipt.capability_grant_digest is None
        inspection = await opened.agent.inspect_routine(routine_id)
        assert inspection is not None
        (grant,) = inspection.routine.grants
        assert isinstance(grant, TableWriteGrant)
        assert (grant.table, grant.operations) == (TABLE, ("insert", "update"))

        # A cascade is outside every grant, so that card cannot offer it, and an
        # answer it did not offer writes nothing.
        opened.db.guardrails["cascades"] = json.dumps(["public.children"])
        await opened.run(routine_id)
        assert [item.always_allow for item in asked[1:]] == [None]
        assert opened.db.inserts() == 1


async def test_a_change_while_the_card_is_open_saves_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def person(request: ApprovalRequest) -> ApprovalDecision:
        await opened.agent.update_routine(
            routine_id, RoutineIntent(prompt="Do something else.")
        )
        return ApprovalDecision.ALWAYS_ALLOW

    async with _opened(tmp_path, monkeypatch, person) as opened:
        routine_id = await opened.routine()
        opened.provider.replace_script(scheduled_write_script(opened.batch))
        inspection = await opened.agent.inspect_routine(routine_id)
        assert inspection is not None
        await opened.agent.run_routine_now(
            routine_id, expected_revision=inspection.routine.revision
        )

        async def refused() -> bool:
            # The script's last step reports the refused write.
            return not opened.provider.steps

        await bounded(refused, timeout=30)
        after = await opened.agent.inspect_routine(routine_id)
        assert after is not None and after.routine.grants == ()
        assert opened.db.inserts() == 0


async def test_a_routine_on_all_sources_is_told_to_name_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[ApprovalRequest] = []

    async def person(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        return ApprovalDecision.APPROVE

    async with _opened(tmp_path, monkeypatch, person) as opened:
        routine = await opened.agent.create_routine(
            RoutineIntent(
                title="Daily totals",
                prompt="Upsert today's totals.",
                schedule=IntervalSchedule(3_600, NOW + timedelta(hours=1)),
            )
        )
        await opened.run(routine.routine_id)
        (card,) = asked
        assert card.always_allow is None
        assert "name the routine's sources" in card.reason


async def test_the_agent_can_inspect_a_routine_and_what_it_may_do(
    fixture: _Fixture,
) -> None:
    routine_id = await fixture.routine("insert", "update")
    load = {"tool_names": ("routine_inspect",)}
    fixture.provider.replace_script(
        [
            measured_step(response(ToolCall("load", "toolbox_load", load))),
            measured_step(
                response(
                    ToolCall("look", "routine_inspect", {"routine_id": routine_id})
                )
            ),
            measured_step(response(text="Done.")),
        ]
    )
    result = await fixture.agent.run("What may that routine do?")
    transcript = await fixture.agent.transcript(result.run_id)
    results = [
        block
        for message in transcript.messages
        for block in message.content
        if isinstance(block, ToolResultBlock)
    ]
    assert [item.is_error for item in results] == [False, False]
    assert TABLE in str(results[-1].output)
