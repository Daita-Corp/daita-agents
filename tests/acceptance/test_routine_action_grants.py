"""MCP actions a person allowed in advance: they need no card, and nothing else gains."""

from __future__ import annotations

import sqlite3
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from daita import (
    AlwaysAllow,
    ApprovalRequest,
    RoutineIntent,
    SQLiteSource,
)
from daita._json import FrozenJsonObject
from daita.capabilities import EffectOutcome
from daita.routines.owner import RoutineError
from daita.tui.screens.routines import render_routine_details
from tests.support.mcp_actions import ActionFixture

pytestmark = [pytest.mark.acceptance, pytest.mark.integration]

ROOM = {"destination": "fixed-room"}


class _Fixture(ActionFixture):
    deliveries = 0

    def allow(self, fixed: Mapping[str, object], *may_change: str) -> FrozenJsonObject:
        return FrozenJsonObject.from_mapping(
            {
                "tool": self.tool.local_name,
                "fixed": fixed,
                "may_change": may_change,
            }
        )

    async def routine(self, *allowed: FrozenJsonObject) -> str:
        intent = await self.draft()
        routine = await self.create(
            RoutineIntent(
                title=intent.title,
                prompt=intent.prompt,
                schedule=intent.schedule,
                allow_actions=allowed,
            )
        )
        return routine.routine_id

    async def inspect(self, routine_id: str) -> Any:
        inspection = await self.agent.inspect_routine(routine_id)
        assert inspection is not None
        return inspection

    async def run(self, routine_id: str, **arguments: object) -> None:
        """Run the routine once on one scripted ``notify`` call."""

        self.approvals.clear()
        self.script([("action", arguments)])
        routine = (await self.inspect(routine_id)).routine
        await self.agent.run_routine_now(routine_id, expected_revision=routine.revision)
        self.deliveries += 1
        await self.delivery(self.deliveries)

    @property
    def sent(self) -> int:
        return len(self.server.calls)


@pytest.fixture
async def actions(tmp_path: Path) -> AsyncIterator[_Fixture]:
    fixture = _Fixture(tmp_path)
    await fixture.start()
    try:
        yield fixture
    finally:
        await fixture.agent.close()


async def test_an_allowed_action_runs_without_a_card_and_the_run_knows_its_values(
    actions: _Fixture,
) -> None:
    routine_id = await actions.routine(actions.allow(ROOM, "content"))
    await actions.run(routine_id, destination="fixed-room", content="Monday")
    assert actions.approvals == []
    assert actions.sent == 1
    (receipt,) = await actions.agent.list_effects()
    assert receipt.outcome is EffectOutcome.SUCCEEDED
    (grant,) = (await actions.inspect(routine_id)).routine.grants
    assert receipt.capability_grant_digest == grant.digest
    told = "".join(
        str(block)
        for message in actions.model.requests[-1].messages
        for block in message.content
    )
    assert "actions_without_asking" in told


@pytest.mark.parametrize(
    ("arguments", "differs"),
    (
        ({"destination": "other-room", "content": "Monday"}, "destination"),
        ({"destination": "fixed-room", "content": "Monday", "options": {}}, "options"),
    ),
    ids=("another value", "an argument in neither list"),
)
async def test_a_call_outside_what_was_allowed_asks(
    actions: _Fixture, arguments: dict[str, object], differs: str
) -> None:
    routine_id = await actions.routine(actions.allow(ROOM, "content"))
    await actions.run(routine_id, **arguments)
    (card,) = actions.approvals
    assert card.tool_name == actions.tool.local_name
    assert f'Asking because "{differs}" is different' in card.reason


async def test_a_secret_shaped_argument_is_never_allowed_in_advance(
    actions: _Fixture,
) -> None:
    routine_id = await actions.routine(actions.allow(ROOM, "content", "options"))
    await actions.run(
        routine_id,
        destination="fixed-room",
        content="Monday",
        options={"recipient": "a", "password": "b"},
    )
    (card,) = actions.approvals
    assert card.always_allow is None


async def test_checking_the_server_again_keeps_it_and_a_changed_action_ends_it(
    actions: _Fixture,
) -> None:
    routine_id = await actions.routine(actions.allow(ROOM, "content"))
    checked = await actions.agent.refresh_mcp_server(actions.binding.binding_id)
    assert checked.binding.revision > actions.binding.revision
    await actions.reopen()
    await actions.run(routine_id, destination="fixed-room", content="Monday")
    assert actions.approvals == []

    schema: Any = actions.server.tool("notify")["inputSchema"]
    schema["properties"]["urgent"] = {"type": "boolean"}
    await actions.agent.refresh_mcp_server(actions.binding.binding_id)
    inspection = await actions.inspect(routine_id)
    assert len(inspection.lapsed_grants) == 1
    assert "its permission changed" in render_routine_details(inspection)
    # The changed action stays off until a person reviews it; then it asks.
    await actions.agent.revoke_mcp_server(actions.binding.binding_id)
    await actions.connect()
    await actions.run(routine_id, destination="fixed-room", content="Monday")
    (card,) = actions.approvals
    assert "changed since you allowed it" in card.reason


@asynccontextmanager
async def _answering(
    tmp_path: Path, answer: AlwaysAllow
) -> AsyncIterator[tuple[_Fixture, list[ApprovalRequest]]]:
    fixture = _Fixture(tmp_path)
    fixture.decision = answer  # type: ignore[assignment]
    await fixture.start()
    try:
        yield fixture, fixture.approvals
    finally:
        await fixture.agent.close()


async def test_always_allow_lets_only_the_marked_argument_change(
    tmp_path: Path,
) -> None:
    async with _answering(tmp_path, AlwaysAllow(("content",))) as (actions, asked):
        routine_id = await actions.routine()
        await actions.run(routine_id, destination="fixed-room", content="Monday")
        (card,) = asked
        assert card.always_allow is not None
        assert set(card.always_allow_arguments) == {"destination", "content"}
        assert actions.sent == 1
        (receipt,) = await actions.agent.list_effects()
        assert receipt.capability_grant_digest is None
        (grant,) = (await actions.inspect(routine_id)).routine.grants
        assert (grant.fixed.to_dict(), grant.may_change) == (ROOM, ("content",))

        await actions.run(routine_id, destination="fixed-room", content="Tuesday")
        assert asked == []
        assert actions.sent == 2


async def test_an_answer_naming_an_argument_the_call_lacks_does_nothing(
    tmp_path: Path,
) -> None:
    async with _answering(tmp_path, AlwaysAllow(("options",))) as (actions, asked):
        routine_id = await actions.routine()
        await actions.run(routine_id, destination="fixed-room", content="Monday")
        assert len(asked) == 1
        assert actions.sent == 0
        assert (await actions.inspect(routine_id)).routine.grants == ()


async def test_a_source_attached_later_ends_it_until_the_routine_names_sources(
    actions: _Fixture, tmp_path: Path
) -> None:
    routine_id = await actions.routine(actions.allow(ROOM, "content"))
    database = tmp_path / "sales.db"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY)")
    connection.close()
    await actions.agent.attach(SQLiteSource(database, name="sales"))
    await actions.run(routine_id, destination="fixed-room", content="Monday")
    (card,) = actions.approvals
    assert card.always_allow is None
    assert "name the routine's sources" in card.reason


async def test_saving_checks_each_action_against_the_one_enabled(
    actions: _Fixture,
) -> None:
    def named(tool: str) -> FrozenJsonObject:
        return FrozenJsonObject.from_mapping(
            {"tool": tool, "fixed": {}, "may_change": ()}
        )

    for entry, code in (
        (named("mcp_unknown"), "routine_action_not_enabled"),
        # Reads need no permission, so they cannot be listed.
        (named(actions.research.local_name), "routine_action_not_enabled"),
        (actions.allow(ROOM), "routine_action_arguments"),
        (actions.allow(ROOM, "content", "colour"), "routine_action_arguments"),
        (actions.allow({"destination": 7}, "content"), "routine_action_arguments"),
    ):
        with pytest.raises(RoutineError) as refused:
            await actions.routine(entry)
        assert refused.value.code == code

    routine_id = await actions.routine(
        actions.allow({}, "destination", "content"), actions.allow(ROOM, "content")
    )
    routine = (await actions.inspect(routine_id)).routine
    assert len(routine.grants) == 2
    kept = await actions.agent.update_routine(routine_id, RoutineIntent(title="Weekly"))
    assert kept.grants == routine.grants
    ended = await actions.agent.update_routine(
        routine_id, RoutineIntent(prompt="Do something else.")
    )
    assert ended.grants == ()
