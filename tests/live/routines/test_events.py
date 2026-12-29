"""A real model turns "when this happens" into a trigger, which then starts a run.

Opt in with ``DAITA_RUN_CONTRACT_QUALIFICATION=1``. The database is a local file.
What a check may read and which events count is tested without a model in
``tests/routines/test_events.py``.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from daita import (
    Agent,
    ApprovalDecision,
    ApprovalRequest,
    FolderSource,
    HttpSource,
    LoopLimits,
    RoutineState,
    SQLiteSource,
)
from daita._json import canonical_json
from daita.loop.models import LoopExitKind
from daita.routines.models import EventSchedule, RoutineSlotKind
from tests.live.routines.test_contract_authoring import _api_key
from tests.support.host import bounded
from tests.support.live_billing import cost_cap, live_provider
from tests.support.workspace import workspace_for

pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.requires_llm,
    pytest.mark.skipif(
        os.environ.get("DAITA_RUN_CONTRACT_QUALIFICATION") != "1",
        reason="requires explicit bounded routine authoring authorization",
    ),
]


class _Clock:
    """Real time, moved forward so a test need not wait for a check."""

    ahead = timedelta(0)

    def __call__(self) -> datetime:
        return datetime.now(UTC) + self.ahead


@dataclass
class _World:
    """What the agent can reach: a shop database, a folder and a build API."""

    database: Path
    folder: Path
    api: str = ""
    builds: list[dict[str, object]] = field(
        default_factory=lambda: [{"id": 11, "branch": "main", "state": "running"}]
    )

    def sql(self, statement: str) -> None:
        with sqlite3.connect(self.database) as connection:
            connection.execute(statement)


def _new_order(world: _World) -> None:
    world.sql("INSERT INTO orders VALUES (3, 'Grace Hopper', 742.5)")


def _import_ends(world: _World) -> None:
    world.sql("UPDATE imports SET status = 'done' WHERE name = 'nightly'")


def _new_file(world: _World) -> None:
    (world.folder / "october.csv").write_text("customer,total\nGrace Hopper,742.5\n")


def _build_ends(world: _World) -> None:
    world.builds[0]["state"] = "failed"


@pytest.fixture
def world(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_World]:
    root = tmp_path_factory.mktemp("world")
    world = _World(root / "shop.sqlite", root / "reports")
    world.folder.mkdir()
    (world.folder / "september.csv").write_text("customer,total\nAda Lovelace,20\n")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            del args

        def do_GET(self) -> None:
            body = json.dumps({"builds": world.builds}).encode()
            self.send_response(200 if self.path.startswith("/builds") else 404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        world.api = f"http://127.0.0.1:{server.server_address[1]}"
        yield world
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    ("request_text", "happens", "once", "expected"),
    (
        pytest.param(
            "Whenever a new order comes in, tell me the customer's name and the "
            "order total.",
            _new_order,
            False,
            "Hopper",
            id="each-new-row",
        ),
        pytest.param(
            "The import called nightly is still running. Tell me when it's done.",
            _import_ends,
            True,
            "nightly",
            id="one-time-wait",
        ),
        pytest.param(
            "Whenever a new report file lands in Reports, tell me which customers "
            "are in it.",
            _new_file,
            False,
            "Hopper",
            id="new-file",
        ),
        pytest.param(
            "The Builds API lists our builds at /builds. Build 11 is still running. "
            "Tell me how it ended when it is over.",
            _build_ends,
            True,
            "failed",
            id="api-answer",
        ),
    ),
)
async def test_live_plain_words_become_a_trigger_that_starts_a_run(
    tmp_path: Path,
    world: _World,
    record_property: Callable[[str, object], None],
    request_text: str,
    happens: Callable[[_World], None],
    once: bool,
    expected: str,
) -> None:
    profile, provider = live_provider(
        os.environ.get("DAITA_CONTRACT_MODEL_ID", "openai:gpt-6.1-terra"),
        api_key=_api_key,
        max_output_tokens=2_048,
    )
    with sqlite3.connect(world.database) as connection:
        connection.executescript(
            "CREATE TABLE orders (id INTEGER PRIMARY KEY, customer TEXT, total REAL);"
            "INSERT INTO orders VALUES (1, 'Ada Lovelace', 20), (2, 'Alan Turing', 35);"
            "CREATE TABLE imports (name TEXT PRIMARY KEY, status TEXT);"
            "INSERT INTO imports VALUES ('nightly', 'running');"
        )
    cards: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        cards.append(request)
        return ApprovalDecision.APPROVE

    clock = _Clock()
    root = tmp_path / "root"
    agent = await Agent.create(
        "routine-events",
        root=root,
        model=provider,
        model_profile=profile,
        limits=LoopLimits(max_estimated_cost_usd=cost_cap(Decimal("0.50"))),
        workspace=workspace_for(root),
        approval_handler=approve,
        clock=clock,
    )
    try:
        await agent.attach(SQLiteSource(path=world.database, name="Shop"))
        await agent.attach(FolderSource(world.folder, name="Reports"))
        await agent.attach(
            HttpSource(world.api, folder=tmp_path / "builds", name="Builds")
        )
        result = await agent.run(request_text)
        record_property("setup", result.final_text)
        record_property("cards", [canonical_json(card.arguments) for card in cards])
        assert result.kind is LoopExitKind.COMPLETED, result.reason
        (listed,) = await agent.list_routines()
        saved = await agent.inspect_routine(listed.routine_id)
        assert saved is not None
        schedule = saved.routine.schedule
        assert isinstance(schedule, EventSchedule)
        assert schedule.once is once
        assert saved.routine.grants == ()

        async def look() -> None:
            """Move to the next check and wait for it."""

            before = await agent.inspect_routine(listed.routine_id)
            assert before is not None and before.routine.check is not None
            last = before.routine.check.checked_at
            clock.ahead += timedelta(seconds=schedule.interval_seconds + 1)
            agent._embedded._routine_supervisor.wake()

            async def checked() -> bool:
                found = await agent.inspect_routine(listed.routine_id)
                assert found is not None and found.routine.check is not None
                return found.routine.check.checked_at != last

            await bounded(checked, timeout=60)

        # What was there already starts nothing.
        await look()
        happens(world)
        await look()
        if schedule.tool == "source_changes":
            await look()  # a file must stay the same for two checks

        async def ended() -> object:
            found = await agent.inspect_routine(listed.routine_id)
            assert found is not None
            return (
                found
                if found.recent_occurrences
                and found.routine.active_occurrence_id is None
                else None
            )

        after = await bounded(ended, timeout=5 * 60, interval=0.5)
        (occurrence,) = after.recent_occurrences
        assert occurrence.slot_kind is RoutineSlotKind.EVENT
        (delivery,) = await agent.list_deliveries()
        inspected = await agent.inspect_delivery(delivery.delivery_id)
        record_property("delivered", repr(inspected))
        assert expected.casefold() in repr(inspected).casefold()
        if once:
            assert after.routine.state is RoutineState.COMPLETED
    finally:
        await agent.close()
