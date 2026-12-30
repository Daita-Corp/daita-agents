"""Scheduled writes: asked for at the time, receipted once when approved.

A routine run asks a person before a write, as a job's main run does. Denied
or unanswered, nothing is written and the occurrence fails; with no approval
handler the write is refused at once.
"""

from __future__ import annotations

import asyncio
import json
import signal
import subprocess
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from daita import (
    Agent,
    ApprovalDecision,
    ApprovalRequest,
    IntervalSchedule,
    OnceSchedule,
    RoutineIntent,
    WorkColumn,
    WorkKind,
    connect,
)
from daita.capabilities import EffectOutcome
from daita.distribution import OutcomeState
from daita.host.paths import host_paths
from daita.host.supervise import host_status
from daita.llm.models import ModelRequest, ModelResponse, TextBlock
from daita.routines.models import (
    ROUTINE_CLAIM_LEASE_SECONDS,
    RoutineSchedule,
    RoutineState,
)
from daita.run_modes import MODE_POLICIES, RunMode
from tests.support.host import (
    StartHost,
    bounded,
    client,
    pending_interaction,
    routine_approval,
    short_root,
    value,
    work_folder,
)
from tests.support.native_writes import (
    NOW,
    ScriptedResearchModel,
    Step,
    create_fixture,
    measured_step,
    patch_fake_postgresql,
    response,
    scheduled_write_script,
)
from tests.support.workspace import workspace_for
from tests.support.write_database import Database

pytestmark = [pytest.mark.acceptance, pytest.mark.integration]


REPOSITORY = Path(__file__).resolve().parents[2]
NAME = "native-acceptance"
TITLE = "Daily totals"
INSTRUCTION = "Upsert today's totals into reporting.daily."
SECOND_TITLE = "Daily partners"
SECOND_INSTRUCTION = "Upsert today's partners into reporting.daily."
READ_TITLE = "Morning note"
READ_PROMPT = "Report that the morning note is ready."


class Sent:
    """A notification sender that records instead of showing anything."""

    def __init__(self) -> None:
        self.items: list[tuple[str, str]] = []

    def __call__(self, title: str, text: str) -> None:
        self.items.append((title, text))

    def texts(self) -> list[str]:
        return [text for _title, text in self.items]


def _intent(source_id: str, schedule: RoutineSchedule) -> RoutineIntent:
    """A routine is a title, a prompt and a schedule: no grant is authored."""

    return RoutineIntent(
        title=TITLE, prompt=INSTRUCTION, schedule=schedule, sources=(source_id,)
    )


def _inserts(db: Any) -> int:
    return db.inserts()


def _by_routine(scripts: dict[str, list[Step]]) -> Step:
    """Answer each run from its own routine's script, found by its prompt."""

    def step(request: ModelRequest) -> ModelResponse:
        text = "".join(
            block.text
            for message in request.messages
            for block in message.content
            if isinstance(block, TextBlock)
        )
        steps = next(steps for prompt, steps in scripts.items() if prompt in text)
        current = steps.pop(0)
        return current(request) if callable(current) else current

    return step


async def _scheduled_write(
    start_host: StartHost,
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_other_routines: bool = False,
    **host_options: object,
) -> tuple[Any, ScriptedResearchModel, Any, Sent, str]:
    """A host whose agent's routine fires in seconds while nobody watches.

    With ``with_other_routines``, a second routine writes another row at the
    same time, and a third that only reads falls due two seconds later, while
    both cards are open.
    """

    root = short_root()
    agent, provider, db, _alpha, _binding, _resource, _scope, batch, _clock, _ok = (
        await create_fixture(root, monkeypatch)
    )
    await agent.close()
    sent = Sent()
    harness = await start_host(
        model=provider, root=root, notify=sent, notify_interval=0.0, **host_options
    )
    remote = await connect(NAME, cwd=harness.work(), root=harness.root)
    try:
        provider.replace_script([measured_step(response(text="Noted."))])
        origin = await remote.run("Keep today's totals in the companies table.")
        assert origin.conversation_id is not None
        script = scheduled_write_script(batch)
        if with_other_routines:
            # The routines run at once, so each run takes its own steps.
            second = {
                **batch,
                "parameters": ("second.test", "Second Co", "https://source.test/2"),
            }
            scripts = {
                INSTRUCTION: script,
                SECOND_INSTRUCTION: scheduled_write_script(second),
                READ_PROMPT: [measured_step(response(text="The note is ready."))],
            }
            script = [_by_routine(scripts)] * sum(map(len, scripts.values()))
        provider.replace_script(script)
        due = datetime.now(UTC) + timedelta(seconds=2)
        routine = await remote.create_routine(
            _intent(str(batch["source_id"]), OnceSchedule(due)),
            conversation_id=origin.conversation_id,
        )
        if with_other_routines:
            await remote.create_routine(
                RoutineIntent(
                    title=SECOND_TITLE,
                    prompt=SECOND_INSTRUCTION,
                    schedule=OnceSchedule(due),
                    sources=(str(batch["source_id"]),),
                ),
                conversation_id=origin.conversation_id,
            )
            await remote.create_routine(
                RoutineIntent(
                    title=READ_TITLE,
                    prompt=READ_PROMPT,
                    schedule=OnceSchedule(due + timedelta(seconds=2)),
                ),
                conversation_id=origin.conversation_id,
            )
    finally:
        # Nobody watches from here on, so the question also notifies.
        await remote.close()
    return harness, provider, db, sent, routine.routine_id


async def _result(harness: Any, routine_id: str) -> tuple[Any, Any, Any]:
    """Wait for the occurrence's card on the work board and read its outcome."""

    remote = await connect(NAME, cwd=harness.work(), root=harness.root)

    async def probe() -> object:
        board = await remote.work_board()
        return next(
            (
                card
                for column in (WorkColumn.DONE, WorkColumn.NEEDS_YOU)
                for card in board.columns.get(column, ())
                if card.kind is WorkKind.ROUTINE_RUN
                and card.routine_id == routine_id
                and card.delivery_id is not None
            ),
            None,
        )

    try:
        card = await bounded(probe, timeout=30)
        inspection = await remote.inspect_delivery(card.delivery_id)
        assert inspection is not None
        return remote, card, inspection.delivery.outcome
    except BaseException:
        await remote.close()
        raise


async def test_a_scheduled_write_asks_notifies_and_commits_once_after_approval(
    start_host: StartHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness, provider, db, sent, routine_id = await _scheduled_write(
        start_host, monkeypatch
    )
    interaction = await routine_approval(harness, NAME, routine_id, timeout=30)
    assert interaction["kind"] == "tool_approval"
    approval = interaction["request"]["approval"]
    assert approval.capability_id == "data.write"
    assert approval.requester == TITLE
    assert f"Asked by: {TITLE}" in interaction["request"]["review_document"]
    await bounded(sent.texts)
    # The notification names only the agent, never the routine or its data.
    assert sent.texts() == [f"{NAME} needs your approval"]
    assert not db.rows and _inserts(db) == 0

    answered = await harness.http.post(
        f"/v1/agents/{NAME}/interactions/{interaction['id']}",
        json={"decision": "approve"},
    )
    value(answered)
    remote, card, outcome = await _result(harness, routine_id)
    try:
        assert card.column is WorkColumn.DONE
        assert outcome.conclusion_state is OutcomeState.SUCCEEDED
        assert "Saved today's totals." in outcome.conclusion_preview
        assert db.rows["new.test"]["name"] == "New Co"
        assert _inserts(db) == 1
        (receipt,) = await remote.list_effects()
        assert receipt.outcome is EffectOutcome.SUCCEEDED
        assert receipt.routine_id == routine_id
        assert receipt.capability_grant_digest is None
        assert outcome.effect_receipt_ids == (receipt.receipt_id,)
        assert not provider.steps
    finally:
        await remote.close()


async def test_cards_left_open_in_two_routines_hold_up_no_other(
    start_host: StartHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness, _provider, db, _sent, routine_id = await _scheduled_write(
        start_host, monkeypatch, with_other_routines=True
    )
    asked: list[ApprovalRequest] = []
    bystander_asked: list[ApprovalRequest] = []
    answer = asyncio.Event()

    async def person(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        await answer.wait()
        return ApprovalDecision.APPROVE

    async def bystander(request: ApprovalRequest) -> ApprovalDecision:
        bystander_asked.append(request)
        return ApprovalDecision.DENY

    # A script that never opted in leaves background cards alone; a client
    # that answers them (as the TUI does) gets the routines' cards.
    other = await connect(
        NAME, cwd=harness.work(), root=harness.root, approval_handler=bystander
    )
    remote = await connect(
        NAME, cwd=harness.work(), root=harness.root, approval_handler=person
    )
    remote.answer_background_approvals()
    try:
        await bounded(lambda: len(asked) == 2, timeout=30)
        assert {request.requester for request in asked} == {TITLE, SECOND_TITLE}
        ids = {item.title: item.routine_id for item in await remote.list_routines()}
        # The other routine delivers while both cards wait for the person.
        _client, _card, outcome = await _result(harness, ids[READ_TITLE])
        await _client.close()
        assert outcome.conclusion_state is OutcomeState.SUCCEEDED
        assert _inserts(db) == 0

        answer.set()
        for written in (routine_id, ids[SECOND_TITLE]):
            _client, card, outcome = await _result(harness, written)
            await _client.close()
            assert card.column is WorkColumn.DONE
            assert outcome.conclusion_state is OutcomeState.SUCCEEDED
        assert _inserts(db) == 2
        receipts = await remote.list_effects()
        assert sorted(receipt.routine_id or "" for receipt in receipts) == sorted(
            (routine_id, ids[SECOND_TITLE])
        )
        assert len(asked) == 2 and bystander_asked == []
    finally:
        await other.close()
        await remote.close()


async def test_waiting_for_an_approval_fails_at_once_when_the_run_ends_without_asking(
    start_host: StartHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness, provider, _db, _sent, routine_id = await _scheduled_write(
        start_host, monkeypatch
    )
    provider.replace_script([measured_step(response(text="Nothing to write."))])
    started = time.monotonic()
    # The poll can see the run before it finishes finalizing, so pin that it
    # ended cleanly, not which disposition it had reached.
    with pytest.raises(AssertionError, match="ended without asking.*failure_code None"):
        await routine_approval(harness, NAME, routine_id, timeout=60)
    assert time.monotonic() - started < 30


@pytest.mark.parametrize("answer", ("deny", None))
async def test_a_denied_or_unanswered_scheduled_write_fails_and_writes_nothing(
    start_host: StartHost, monkeypatch: pytest.MonkeyPatch, answer: str | None
) -> None:
    if answer is None:
        # A short card window stands in for ten unanswered minutes.
        routine = MODE_POLICIES[RunMode.ROUTINE]
        monkeypatch.setitem(
            MODE_POLICIES,
            RunMode.ROUTINE,
            replace(routine, approval=replace(routine.approval, card_seconds=0.5)),
        )
    harness, _provider, db, _sent, routine_id = await _scheduled_write(
        start_host, monkeypatch
    )
    if answer is not None:
        interaction = await pending_interaction(harness.http, NAME, timeout=30)
        value(
            await harness.http.post(
                f"/v1/agents/{NAME}/interactions/{interaction['id']}",
                json={"decision": answer},
            )
        )
    remote, card, outcome = await _result(harness, routine_id)
    try:
        assert card.column is WorkColumn.NEEDS_YOU
        assert outcome.conclusion_state is OutcomeState.FAILED
        inspection = await remote.inspect_routine(routine_id)
        assert inspection is not None
        expected = "approval_denied" if answer else "approval_unanswered"
        assert inspection.recent_occurrences[0].failure_code == (
            f"routine_run_{expected}"
        )
        assert not db.rows and _inserts(db) == 0
        assert await remote.list_effects() == ()
    finally:
        await remote.close()


async def test_a_host_killed_after_a_scheduled_write_dispatches_never_replays_it(
    start_host: StartHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = short_root()
    agent, *_fixture, batch, _clock, _approvals = await create_fixture(
        root, monkeypatch
    )
    await agent.close()
    batch_file = root.parent / f"{root.name}-batch.json"
    batch_file.write_text(json.dumps(batch), encoding="utf-8")
    committing = root.parent / f"{root.name}-committing"
    paths = host_paths(root)
    # A real host process: its approved write hangs at commit and is killed there.
    host = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tests.support.killed_write_host",
            str(root),
            str(batch_file),
            str(committing),
        ],
        cwd=REPOSITORY,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    http = client(paths)
    try:
        await bounded(lambda: host_status(paths), timeout=30)
        remote = await connect(NAME, cwd=work_folder(root), root=root)
        try:
            origin = await remote.run("Keep today's totals in the companies table.")
            assert origin.conversation_id is not None
            routine = await remote.create_routine(
                _intent(
                    str(batch["source_id"]),
                    OnceSchedule(datetime.now(UTC) + timedelta(seconds=2)),
                ),
                conversation_id=origin.conversation_id,
            )
        finally:
            await remote.close()
        interaction = await pending_interaction(http, NAME, timeout=30)
        value(
            await http.post(
                f"/v1/agents/{NAME}/interactions/{interaction['id']}",
                json={"decision": "approve"},
            )
        )
        await bounded(committing.exists, timeout=30)
        host.send_signal(signal.SIGKILL)
        host.wait(timeout=20)
    finally:
        await http.aclose()
        if host.poll() is None:
            host.kill()
            host.wait(timeout=20)

    # Any replay after the restart would reach this database.
    replay = Database()
    patch_fake_postgresql(monkeypatch, replay)
    model = ScriptedResearchModel()
    restarted = await start_host(model=model, root=root)
    remote = await connect(NAME, cwd=restarted.work(), root=root)
    try:
        (receipt,) = await bounded(remote.list_effects, timeout=30)
        # Nobody knows whether the commit landed, so the outcome stays uncertain.
        assert receipt.outcome is EffectOutcome.UNCERTAIN
        assert receipt.routine_id == routine.routine_id

        async def needs_you() -> object:
            board = await remote.work_board()
            return next(
                (
                    card
                    for card in board.columns.get(WorkColumn.NEEDS_YOU, ())
                    if card.kind is WorkKind.ROUTINE_RUN
                    and card.routine_id == routine.routine_id
                ),
                None,
            )

        # The killed host's claim fences the occurrence until its lease ends;
        # then it surfaces as Needs you.
        await bounded(needs_you, timeout=ROUTINE_CLAIM_LEASE_SECONDS + 30)
        inspection = await remote.inspect_routine(routine.routine_id)
        assert inspection is not None
        # It was to run once and that run failed, so it waits for the person.
        assert inspection.routine.state is RoutineState.NEEDS_ATTENTION
        assert value(await restarted.http.get(f"/v1/agents/{NAME}/interactions")) == ()
        assert _inserts(replay) == 0 and not replay.rows
        assert model.requests == []
    finally:
        await remote.close()


async def test_library_mode_without_an_approval_handler_refuses_a_scheduled_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (
        agent,
        provider,
        db,
        _alpha,
        _binding,
        _resource,
        _scope,
        batch,
        clock,
        approvals,
    ) = await create_fixture(tmp_path, monkeypatch)
    await agent.close()
    agent = await Agent.open(
        NAME,
        root=tmp_path,
        workspace=workspace_for(tmp_path),
        model=provider,
        model_profile=provider.model_profile,
        clock=lambda: clock[0],
    )
    try:
        provider.replace_script([measured_step(response(text="Noted."))])
        origin = await agent.run("Keep today's totals in the companies table.")
        assert origin.conversation_id is not None
        provider.replace_script(scheduled_write_script(batch))
        routine = await agent.create_routine(
            _intent(
                str(batch["source_id"]),
                IntervalSchedule(3_600, NOW + timedelta(hours=1)),
            ),
            conversation_id=origin.conversation_id,
        )
        await agent.run_routine_now(
            routine.routine_id, expected_revision=routine.revision
        )

        async def delivered() -> object:
            deliveries = await agent.list_deliveries(
                conversation_id=origin.conversation_id
            )
            return deliveries[0] if deliveries else None

        delivery = await bounded(delivered, timeout=30)
        assert "approval_unavailable" in delivery.conclusion_preview
        assert not db.rows and _inserts(db) == 0
        assert await agent.list_effects() == ()
        assert approvals == []
    finally:
        await agent.close()
