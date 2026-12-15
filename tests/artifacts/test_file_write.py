"""file_write: outputs by name with no approval, files on disk by path."""

from __future__ import annotations

import asyncio
import os
import stat
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

from daita import (
    Agent,
    ApprovalDecision,
    ApprovalRequest,
    IntervalSchedule,
    LocalFileAccess,
    LocalWorkspace,
    RoutineIntent,
)
from daita.llm.models import (
    FinishReason,
    ModelProfile,
    ModelRequest,
    ModelResponse,
    ToolCall,
    ToolResultBlock,
)

NOW = datetime(2026, 12, 4, 9, tzinfo=UTC)


class _Model:
    """Scripted model: each step is the next response."""

    provider_id = "mock:file-write"
    model_profile = ModelProfile(
        id=provider_id,
        context_window_tokens=64_000,
        max_output_tokens=2_000,
        supports_tools=True,
        supports_parallel_tools=False,
    )

    def __init__(self) -> None:
        self.steps: list[ModelResponse] = []
        self.requests: list[ModelRequest] = []

    def supports_request_policy(self, request: ModelRequest) -> bool:
        return True

    def has_complete_pricing(self, request: ModelRequest) -> bool:
        return False

    async def generate(self, request: ModelRequest) -> ModelResponse:
        assert self.steps, "script exhausted"
        self.requests.append(request)
        return self.steps.pop(0)

    async def close(self, *, deadline: float | None = None) -> None:
        return None

    def write(self, call_id: str, **arguments: object) -> None:
        self.steps.append(
            ModelResponse(
                finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=(ToolCall(call_id, "file_write", arguments),),
            )
        )

    def stop(self) -> None:
        self.steps.append(ModelResponse(finish_reason=FinishReason.STOP, text="done"))


class _Approvals:
    def __init__(self, before_answer: object = None) -> None:
        self.requests: list[ApprovalRequest] = []
        self.before_answer = before_answer

    async def __call__(self, request: ApprovalRequest) -> ApprovalDecision:
        self.requests.append(request)
        if callable(self.before_answer):
            self.before_answer()
        return ApprovalDecision.APPROVE


async def _agent(
    tmp_path: Path, model: _Model, approvals: _Approvals | None = None
) -> tuple[Agent, Path, Path]:
    """A local agent that may write anywhere on this computer."""

    working, downloads = tmp_path / "project", tmp_path / "downloads"
    working.mkdir()
    downloads.mkdir()
    agent = await Agent.create(
        "file-write",
        workspace=LocalWorkspace(working, access=LocalFileAccess.COMPUTER),
        root=tmp_path / "state",
        model=model,
        model_profile=model.model_profile,
        approval_handler=approvals,
        downloads_directory=downloads,
        clock=lambda: NOW,
    )
    return agent, working, downloads


async def _result(agent: Agent, run_id: str, call_id: str) -> ToolResultBlock:
    return next(
        block
        for message in (await agent.transcript(run_id)).messages
        for block in message.content
        if isinstance(block, ToolResultBlock) and block.call_id == call_id
    )


def _error_code(block: ToolResultBlock) -> object:
    assert block.is_error
    error = block.output["error"]
    assert isinstance(error, Mapping)
    return error["code"]


async def test_an_output_needs_no_approval_and_a_repeated_name_is_a_new_version(
    tmp_path: Path,
) -> None:
    model, approvals = _Model(), _Approvals()
    model.write("first", name="report.md", content="# Draft\n")
    model.write("second", name="report.md", content="# Final\n")
    model.stop()
    agent, working, _downloads = await _agent(tmp_path, model, approvals)
    try:
        result = await agent.run("Write a report.")
        assert approvals.requests == []
        first, second = result.artifacts
        assert (first.filename, second.filename) == ("report.md", "report.md")
        assert first.media_type == "text/markdown"
        assert second.provenance.derived_from_artifact_id == first.artifact_id
        # An output never touches the person's folders.
        assert list(working.iterdir()) == []
    finally:
        await agent.close()


async def test_a_hosted_home_declares_and_writes_only_outputs(tmp_path: Path) -> None:
    model = _Model()
    model.write("out", name="notes.txt", content="kept\n")
    model.write("disk", path="notes.txt", content="never\n")
    model.stop()
    agent = await Agent.create(
        "hosted-write",
        root=tmp_path,
        hosted=True,
        model=model,
        model_profile=model.model_profile,
    )
    try:
        registry = agent._embedded._capabilities
        assert dict(registry.resolve_tool("file_write")[0].mode_capability_ids) == {
            "outputs": "artifact.file_write",
            "from_result": "artifact.snapshot_result",
        }
        assert "artifact.file_write_disk" not in registry.capability_ids
        result = await agent.run("Keep a note.")
        assert [item.filename for item in result.artifacts] == ["notes.txt"]
        # A hosted home has no disk route, so path is not an argument at all.
        assert (await _result(agent, result.run_id, "disk")).is_error
        assert result.artifact_deliveries == ()
    finally:
        await agent.close()


async def test_the_model_is_told_where_the_configured_downloads_folder_is(
    tmp_path: Path,
) -> None:
    model = _Model()
    model.stop()
    agent, _working, downloads = await _agent(tmp_path, model)
    try:
        await agent.run("Where do downloads go?")
        # A new file written there needs no card, so the model must know the path.
        assert str(downloads) in repr(model.requests[0])
    finally:
        await agent.close()


async def test_a_new_file_on_disk_is_written_after_one_reviewed_card(
    tmp_path: Path,
) -> None:
    model, approvals = _Model(), _Approvals()
    agent, working, _downloads = await _agent(tmp_path, model, approvals)
    target = working / "notes.md"
    model.write("new", path=str(target), content="hello\r\nworld\n")
    model.stop()
    try:
        result = await agent.run("Save notes.md here.")
        assert target.read_text(encoding="utf-8") == "hello\nworld\n"
        (receipt,) = result.artifact_deliveries
        assert receipt.filename == "notes.md"
        (request,) = approvals.requests
        # The card shows what will be written and how sensitive it is.
        assert request.arguments["content"] == "hello\nworld\n"
        assert request.arguments["sensitivity"]
        assert request.arguments["result_sha256"] == receipt.sha256
        # A new file is the person's: the umask decides its mode, not 0600.
        umask = os.umask(0)
        os.umask(umask)
        assert stat.S_IMODE(target.stat().st_mode) == 0o666 & ~umask
    finally:
        await agent.close()


async def test_an_existing_name_needs_overwrite_and_drift_refuses_the_overwrite(
    tmp_path: Path,
) -> None:
    model = _Model()
    target_holder: list[Path] = []
    approvals = _Approvals(
        before_answer=lambda: target_holder[0].write_text("theirs\n", "utf-8")
    )
    agent, working, _downloads = await _agent(tmp_path, model, approvals)
    target = working / "config.yaml"
    target.write_text("old\n", encoding="utf-8")
    target_holder.append(target)
    model.write("plain", path=str(target), content="new\n")
    model.write("overwrite", path=str(target), content="new\n", overwrite=True)
    model.stop()
    try:
        result = await agent.run("Rewrite config.yaml.")
        assert _error_code(await _result(agent, result.run_id, "plain")) == (
            "file_exists"
        )
        assert len(approvals.requests) == 1
        assert approvals.requests[0].arguments["mode"] == "replace_bound_file"
        # The file changed while the card was open; nothing was written.
        assert _error_code(await _result(agent, result.run_id, "overwrite")) == (
            "state_changed"
        )
        assert target.read_text(encoding="utf-8") == "theirs\n"
        assert result.artifact_deliveries == ()
    finally:
        await agent.close()


async def test_an_approved_overwrite_replaces_the_file_and_keeps_its_mode(
    tmp_path: Path,
) -> None:
    model, approvals = _Model(), _Approvals()
    agent, working, _downloads = await _agent(tmp_path, model, approvals)
    target = working / "config.yaml"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o640)
    model.write("overwrite", path=str(target), content="new\n", overwrite=True)
    model.stop()
    try:
        result = await agent.run("Rewrite config.yaml.")
        assert target.read_text(encoding="utf-8") == "new\n"
        assert stat.S_IMODE(target.stat().st_mode) == 0o640
        assert len(approvals.requests) == 1
        assert len(result.artifact_deliveries) == 1
    finally:
        await agent.close()


async def test_restricted_names_private_state_and_missing_folders_are_refused(
    tmp_path: Path,
) -> None:
    model, approvals = _Model(), _Approvals()
    agent, working, _downloads = await _agent(tmp_path, model, approvals)
    model.write("secret", path=str(working / ".env"), content="KEY=1\n")
    model.write("key", path=str(working / "server.pem"), content="x\n")
    model.write("home", path=str(agent.home / "notes.md"), content="x\n")
    model.write("missing", path=str(working / "nowhere" / "a.md"), content="x\n")
    model.stop()
    try:
        result = await agent.run("Write these files.")
        codes = {
            call_id: _error_code(await _result(agent, result.run_id, call_id))
            for call_id in ("secret", "key", "home", "missing")
        }
        assert codes == {
            "secret": "path_restricted",
            "key": "path_restricted",
            "home": "path_restricted",
            "missing": "parent_missing",
        }
        assert approvals.requests == []
        assert sorted(item.name for item in working.iterdir()) == []
        assert not (agent.home / "notes.md").exists()
    finally:
        await agent.close()


async def test_a_routine_writes_outputs_and_new_downloads_without_a_card(
    tmp_path: Path,
) -> None:
    model, approvals = _Model(), _Approvals()
    agent, working, downloads = await _agent(tmp_path, model, approvals)
    try:
        model.stop()
        origin = await agent.run("Summarise every hour.")
        assert origin.conversation_id is not None
        routine = await agent.create_routine(
            RoutineIntent(
                title="Summary",
                prompt="Write the summary.",
                schedule=IntervalSchedule(3_600, NOW + timedelta(hours=1)),
            ),
            conversation_id=origin.conversation_id,
        )
        model.write("output", name="summary.md", content="# Summary\n")
        model.write("download", path=str(downloads / "summary.md"), content="hi\n")
        # Any other folder needs a card; a routine run asks only before external
        # writes, so this local save is refused and the run goes on.
        model.write("elsewhere", path=str(working / "summary.md"), content="hi\n")
        model.stop()
        await agent.run_routine_now(
            routine.routine_id, expected_revision=routine.revision
        )
        async with asyncio.timeout(30):
            while not (
                deliveries := await agent.list_deliveries(
                    conversation_id=origin.conversation_id,
                    include_acknowledged=True,
                )
            ):
                await asyncio.sleep(0.01)
        (delivery,) = deliveries
        run_id = delivery.resulting_run_id
        assert run_id is not None
        assert approvals.requests == []
        assert (downloads / "summary.md").read_text(encoding="utf-8") == "hi\n"
        assert not (working / "summary.md").exists()
        assert _error_code(await _result(agent, run_id, "elsewhere")) == (
            "approval_unavailable"
        )
        output = (await _result(agent, run_id, "output")).output["artifact"]
        assert {item.artifact_id for item in delivery.artifact_references} >= {
            output["artifact_id"]  # type: ignore[index]
        }
    finally:
        await agent.close()
