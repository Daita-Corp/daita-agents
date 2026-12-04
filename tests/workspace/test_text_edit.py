"""Phase 3 vertical locks for bound UTF-8 edit artifacts and exact publication."""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import pytest

import daita.artifacts.delivery as delivery_module
from daita import (
    Agent,
    ApprovalDecision,
    ApprovalRequest,
    LocalFileAccess,
    LocalWorkspace,
)
from daita.adapters.local_workspace import LocalWorkspaceBackend
from daita.artifacts.models import (
    ArtifactDeliveryMode,
    ArtifactDeliveryOutcome,
)
from daita.artifacts.renderers import apply_bounded_text_edits
from daita.artifacts.store import AgentHomeArtifactStore
from daita.capabilities import (
    AccessMode,
    ExecutionScope,
    ExecutionScopeKind,
    OperationalEffect,
)
from daita.llm.models import (
    FinishReason,
    MessageRole,
    ModelProfile,
    ModelRequest,
    ModelResponse,
    ModelSensitivity,
    ToolCall,
    ToolResultBlock,
)
from daita.loop.models import (
    InstructionAuthority,
    RunInput,
    RunOrigin,
    RunStartEnvelope,
)
from tests.support.distribution import inbox_distribution_plan
from tests.support.toolbox_model import cite_result_refs, result_ref


class _EditWorkflowProvider:
    provider_id = "mock:local-text-edit"

    def __init__(
        self,
        replacements: tuple[dict[str, object], ...],
        *,
        after_read: Callable[[], None] | None = None,
        after_edit: Callable[[], None] | None = None,
        target_path: str = "config.yaml",
        source: str = "Working folder",
        save: bool = True,
        reference: Mapping[str, object] | None = None,
    ) -> None:
        self.replacements = replacements
        # The edit names its earlier read; nothing is copied from the result.
        self.reference = (
            {"result_ref": result_ref("read")} if reference is None else reference
        )
        self.after_read = after_read
        self.after_edit = after_edit
        self.target_path = target_path
        self.source = source
        self.save = save
        self.requests: list[ModelRequest] = []
        self._load_count = 0
        self._after_edit_called = False

    def supports_request_policy(self, request: ModelRequest) -> bool:
        return True

    def has_complete_pricing(self, request: ModelRequest) -> bool:
        return False

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        results = _results(request)
        visible = {tool.name for tool in request.tools}
        read = results.get("read")
        if read is None:
            return _call(
                "read", "file_read", {"source": self.source, "path": self.target_path}
            )
        if read.is_error:
            return _stop("read failed")
        if self.after_read is not None:
            after_read = self.after_read
            self.after_read = None
            after_read()
        edit = results.get("edit")
        if edit is None:
            if "artifact_edit_text" not in visible:
                return self._load("artifact_edit_text")
            return cite_result_refs(
                _call(
                    "edit",
                    "artifact_edit_text",
                    {**self.reference, "replacements": self.replacements},
                ),
                request,
            )
        if edit.is_error:
            return _stop("edit failed")
        if not self.save:
            return _stop("edit prepared")
        if self.after_edit is not None and not self._after_edit_called:
            self._after_edit_called = True
            self.after_edit()
        save = results.get("save")
        if save is None:
            if "artifact_save_local" not in visible:
                return self._load("artifact_save_local")
            artifact = edit.output.get("artifact")
            assert isinstance(artifact, Mapping)
            artifact_id = artifact.get("artifact_id")
            assert isinstance(artifact_id, str)
            return _call(
                "save",
                "artifact_save_local",
                {"artifact_id": artifact_id, "mode": "replace_bound_file"},
            )
        return _stop("done")

    def _load(self, tool_name: str) -> ModelResponse:
        self._load_count += 1
        return _call(
            f"load-{self._load_count}",
            "toolbox_load",
            {"tool_names": [tool_name]},
        )


def _profile(provider: _EditWorkflowProvider) -> ModelProfile:
    return ModelProfile(
        id=provider.provider_id,
        context_window_tokens=128_000,
        max_output_tokens=2_000,
        supports_tools=True,
        supports_parallel_tools=False,
    )


@pytest.mark.parametrize("profile", ["strict", "user_flow"])
async def test_offline_text_edit_report_captures_complete_workflow(
    tmp_path, monkeypatch, profile
):
    """Exercise the live harness's new recorder without a provider credential."""
    import json
    from dataclasses import replace

    import tests.support.local_text_edit_live as live_case
    from daita.llm.models import ModelUsage
    from daita.llm.pricing import CostEstimate

    class RecordedEdit(_EditWorkflowProvider):
        def has_complete_pricing(self, request):
            return True

        async def close(self, *, deadline: float | None = None):
            pass

        async def generate(self, request):
            result = await super().generate(request)
            if result.text == "done":
                result = replace(
                    result,
                    text=f"Saved {live_case._RELATIVE_PATH}: timeout 45, marker {live_case._MARKER}.",
                )
            return replace(
                result,
                usage=ModelUsage(
                    input_tokens=5,
                    output_tokens=3,
                    cost_estimate=CostEstimate.complete(Decimal(0)),
                ),
            )

    provider = RecordedEdit(
        (
            {
                "old_text": "timeout_seconds: 30",
                "new_text": "timeout_seconds: 45",
                "expected_occurrences": 1,
            },
        ),
        target_path=live_case._RELATIVE_PATH,
    )
    monkeypatch.setattr(
        live_case, "_live_model", lambda: (_profile(provider), provider)
    )
    monkeypatch.setenv("DAITA_LOCAL_TEXT_EDIT_REPORT_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("DAITA_LOCAL_TEXT_EDIT_LIVE_PROFILE", profile)
    await live_case.run_live_text_edit_scenario(tmp_path)
    report = json.loads((tmp_path / "reports/local-file-contract.json").read_text())
    assert len(report["approvals"]) == 1
    assert report["final_file_content"] == live_case._EXPECTED_CONTENT
    assert report["requests"] and report["physical_attempts"]
    assert report["result"] is not None
    assert report["evaluation_profile"] == profile
    assert report["limits"]["max_tokens"] == 200000


def _call(call_id: str, name: str, arguments: Mapping[str, object]) -> ModelResponse:
    return ModelResponse(
        finish_reason=FinishReason.TOOL_CALLS,
        tool_calls=(ToolCall(id=call_id, name=name, arguments=arguments),),
    )


def _stop(text: str) -> ModelResponse:
    return ModelResponse(finish_reason=FinishReason.STOP, text=text)


def _results(request: ModelRequest) -> dict[str, ToolResultBlock]:
    return {
        block.call_id: block
        for message in request.messages
        if message.role is MessageRole.TOOL
        for block in message.content
        if isinstance(block, ToolResultBlock)
    }


def _ids() -> Callable[[str], str]:
    counts: dict[str, int] = {}

    def create(prefix: str) -> str:
        counts[prefix] = counts.get(prefix, 0) + 1
        if prefix in {"run", "conversation", "artifact", "destination"}:
            return f"{prefix}-{counts[prefix]:032x}"
        return f"{prefix}-{counts[prefix]}"

    return create


async def _agent(
    tmp_path: Path,
    provider: _EditWorkflowProvider,
    *,
    approval: Callable[[ApprovalRequest], object] | None = None,
) -> tuple[Agent, Path]:
    workspace = tmp_path / "workspace"
    downloads = tmp_path / "downloads"
    state = tmp_path / "state"
    workspace.mkdir()
    downloads.mkdir()
    handler = approval
    agent = await Agent.create(
        "local-edit",
        workspace=LocalWorkspace(workspace),
        root=state,
        model=provider,
        model_profile=_profile(provider),
        approval_handler=handler,  # type: ignore[arg-type]
        downloads_directory=downloads,
        id_factory=_ids(),
    )
    return agent, workspace


async def test_public_read_edit_approval_save_is_one_bound_atomic_workflow(
    tmp_path: Path,
) -> None:
    provider = _EditWorkflowProvider(
        (
            {
                "old_text": "timeout: 30",
                "new_text": "timeout: 60",
                "expected_occurrences": 1,
            },
        )
    )
    approvals: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        approvals.append(request)
        return ApprovalDecision.APPROVE

    agent, workspace = await _agent(tmp_path, provider, approval=approve)
    target = workspace / "config.yaml"
    target.write_text("name: demo\ntimeout: 30\n", encoding="utf-8")
    target.chmod(0o640)
    prior_facts = target.stat()
    try:
        result = await agent.run("Change the timeout in config.yaml from 30 to 60")
        assert target.read_text(encoding="utf-8") == "name: demo\ntimeout: 60\n"
        assert stat_mode(target) == 0o640
        published_facts = target.stat()
        assert published_facts.st_ino != prior_facts.st_ino
        assert published_facts.st_uid == prior_facts.st_uid
        assert published_facts.st_gid == prior_facts.st_gid
        assert len(result.artifacts) == 1
        binding = result.artifacts[0].provenance.local_file_binding
        assert binding is not None
        assert binding.relative_path == "config.yaml"
        assert binding.workspace_id.startswith("workspace:sha256:")
        assert binding.observed_content_sha256.startswith("sha256:")
        assert str(workspace) not in repr(binding)
        assert binding.change_summary.replacement_count == 1
        assert len(approvals) == 1
        assert approvals[0].arguments["mode"] == "replace_bound_file"
        assert approvals[0].arguments["relative_path"] == "config.yaml"
        assert approvals[0].arguments["sensitivity"] == "internal"
        review = approvals[0].render_arguments_for_review()
        assert isinstance(review, str)
        assert str(workspace) not in review
        assert "config.yaml" in approvals[0].reason
        receipt = result.artifact_deliveries[0]
        assert receipt.mode is ArtifactDeliveryMode.REPLACE_BOUND_FILE
        assert receipt.outcome is ArtifactDeliveryOutcome.SUCCEEDED
        assert receipt.saved_path == "config.yaml"
        assert receipt.workspace_id == binding.workspace_id
        assert receipt.relative_path == binding.relative_path
        assert receipt.sha256 == result.artifacts[0].sha256
        assert receipt.byte_size == result.artifacts[0].byte_size
        assert receipt.prior_physical_revision == binding.original_physical_revision
        assert receipt.result_physical_revision is not None
        assert receipt.result_physical_revision != receipt.prior_physical_revision
    finally:
        await agent.close()


async def test_a_plain_edit_request_is_told_where_the_edit_tool_is(
    tmp_path: Path,
) -> None:
    from daita.llm.providers.mock import MockModelProvider

    # A plain mock loads nothing on its own: this is what a real model is shown.
    provider = MockModelProvider(
        (ModelResponse(finish_reason=FinishReason.STOP, text="done"),),
        provider_id="mock:plain-edit",
    )
    agent, _workspace = await _agent(tmp_path, cast(Any, provider))
    try:
        await agent.run("Change the timeout in config.yaml from 30 to 60")
    finally:
        await agent.close()
    (request,) = provider.requests
    prompt = "\n".join(
        getattr(block, "text", "")
        for message in request.messages
        for block in message.content
    )
    assert "artifact_edit_text" not in {tool.name for tool in request.tools}
    assert "toolbox_load artifact_edit_text" in prompt


async def test_computer_mode_approved_edit_replaces_only_the_external_bound_file(
    tmp_path: Path,
) -> None:
    working = tmp_path / "project"
    external = tmp_path / "Documents"
    downloads = tmp_path / "downloads"
    state = tmp_path / "state"
    for directory in (working, external, downloads):
        directory.mkdir()
    target = external / "config.yaml"
    collision = working / "config.yaml"
    target.write_text("timeout: 30\n", encoding="utf-8")
    collision.write_text("timeout: 10\n", encoding="utf-8")
    provider = _EditWorkflowProvider(
        (
            {
                "old_text": "timeout: 30",
                "new_text": "timeout: 60",
                "expected_occurrences": 1,
            },
        ),
        target_path=str(target),
        source="This computer",
    )
    approvals: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        approvals.append(request)
        return ApprovalDecision.APPROVE

    agent = await Agent.create(
        "external-edit",
        workspace=LocalWorkspace(working, access=LocalFileAccess.COMPUTER),
        root=state,
        model=provider,
        model_profile=_profile(provider),
        approval_handler=approve,
        downloads_directory=downloads,
        id_factory=_ids(),
    )
    try:
        result = await agent.run("Change the external config timeout")
        assert target.read_text(encoding="utf-8") == "timeout: 60\n"
        assert collision.read_text(encoding="utf-8") == "timeout: 10\n"
        assert len(approvals) == 1
        assert str(target) in approvals[0].reason
        binding = result.artifacts[0].provenance.local_file_binding
        assert binding is not None
        backend = agent._embedded._workspace_backend
        assert backend is not None
        assert binding.workspace_id != backend.workspace_id
        receipt = result.artifact_deliveries[0]
        assert receipt.workspace_id == binding.workspace_id
        assert receipt.relative_path is not None
        assert receipt.relative_path.endswith("Documents/config.yaml")
    finally:
        await agent.close()


def test_ordered_replacement_insertion_and_deletion_are_deterministic() -> None:
    result = apply_bounded_text_edits(
        source=b"alpha=1\nbeta=2\ngamma=3\n",
        relative_path="config.txt",
        replacements=(
            {"old_text": "alpha=1", "new_text": "alpha=10", "expected_occurrences": 1},
            {
                "old_text": "beta=2\n",
                "new_text": "beta=2\ninserted=yes\n",
                "expected_occurrences": 1,
            },
            {"old_text": "gamma=3\n", "new_text": "", "expected_occurrences": 1},
        ),
    )

    assert result.content == b"alpha=10\nbeta=2\ninserted=yes\n"
    assert result.summary.replacement_count == 1
    assert result.summary.insertion_count == 1
    assert result.summary.deletion_count == 1


def test_text_edit_preserves_untouched_utf8_bytes_and_crlf_convention() -> None:
    source = "café\r\ntimeout: 30\r\nunchanged: ✓\r\n".encode("utf-8")
    result = apply_bounded_text_edits(
        source=source,
        relative_path="config.yaml",
        replacements=(
            {
                "old_text": "timeout: 30\n",
                "new_text": "timeout: 60\n",
                "expected_occurrences": 1,
            },
        ),
    )

    assert result.content == "café\r\ntimeout: 60\r\nunchanged: ✓\r\n".encode("utf-8")


@pytest.mark.parametrize(
    ("source", "replacements", "code"),
    [
        (
            b"alpha\n",
            ({"old_text": "missing", "new_text": "value", "expected_occurrences": 1},),
            "artifact_edit_anchor_missing",
        ),
        (
            b"same\nsame\n",
            ({"old_text": "same", "new_text": "other", "expected_occurrences": 1},),
            "artifact_edit_anchor_ambiguous",
        ),
        (
            b"abc\n",
            (
                {"old_text": "abc", "new_text": "abcd", "expected_occurrences": 1},
                {"old_text": "bc", "new_text": "BC", "expected_occurrences": 1},
            ),
            "artifact_edit_invalid",
        ),
    ],
    ids=("missing-anchor", "ambiguous-anchor", "conflicting-operations"),
)
def test_invalid_or_conflicting_edits_fail_atomically(
    source: bytes,
    replacements: tuple[dict[str, object], ...],
    code: str,
) -> None:
    from daita.artifacts.models import ArtifactError

    with pytest.raises(ArtifactError) as failure:
        apply_bounded_text_edits(
            source=source,
            relative_path="config.txt",
            replacements=replacements,
        )
    assert failure.value.code == code


@pytest.mark.parametrize(
    ("source", "replacements", "clock"),
    [
        (
            b"anchor\n",
            tuple(
                {
                    "old_text": f"anchor-{index}",
                    "new_text": f"changed-{index}",
                    "expected_occurrences": 1,
                }
                for index in range(33)
            ),
            None,
        ),
        (
            b"a" * (16 * 1024 + 1),
            (
                {
                    "old_text": "a" * (16 * 1024 + 1),
                    "new_text": "b",
                    "expected_occurrences": 1,
                },
            ),
            None,
        ),
        (
            b"a" * 100,
            (
                {
                    "old_text": "a",
                    "new_text": "b" * (64 * 1024),
                    "expected_occurrences": 100,
                },
            ),
            None,
        ),
        (
            b"anchor\n",
            (
                {
                    "old_text": "anchor",
                    "new_text": "changed",
                    "expected_occurrences": 1,
                },
            ),
            iter((0.0, 11.0)).__next__,
        ),
    ],
    ids=("operation-count", "anchor-bytes", "output-bytes", "wall-time"),
)
def test_code_owned_text_edit_limits_fail_atomically(
    source: bytes,
    replacements: tuple[dict[str, object], ...],
    clock: Callable[[], float] | None,
) -> None:
    from daita.artifacts.models import ArtifactError

    arguments: dict[str, object] = {
        "source": source,
        "relative_path": "config.txt",
        "replacements": replacements,
    }
    if clock is not None:
        arguments["clock"] = clock
    with pytest.raises(ArtifactError) as failure:
        apply_bounded_text_edits(**arguments)  # type: ignore[arg-type]
    assert failure.value.code == "artifact_edit_limited"


@pytest.mark.parametrize(
    ("target_path", "content", "expected_code"),
    [
        ("config.png", b"timeout: 30\n", "artifact_edit_invalid"),
        (
            "config.yaml",
            b"x" * (50 * 1024) + b"\xff",
            "encoding_unsupported",
        ),
        (
            "config.yaml",
            b"timeout: 30\n" + b"x" * (4 * 1024 * 1024),
            "artifact_edit_limited",
        ),
    ],
    ids=("unsupported-format", "invalid-utf8", "source-size-limit"),
)
async def test_format_encoding_and_size_limits_create_no_artifact_or_mutation(
    tmp_path: Path,
    target_path: str,
    content: bytes,
    expected_code: str,
) -> None:
    provider = _EditWorkflowProvider(
        (
            {
                "old_text": "timeout: 30",
                "new_text": "timeout: 60",
                "expected_occurrences": 1,
            },
        ),
        target_path=target_path,
    )
    agent, workspace = await _agent(tmp_path, provider)
    target = workspace / target_path
    target.write_bytes(content)
    try:
        result = await agent.run("Edit this file")
        assert result.artifacts == ()
        assert result.artifact_deliveries == ()
        assert target.read_bytes() == content
        transcript = await agent.transcript(result.run_id)
        tool_results = [
            block
            for message in transcript.messages
            for block in message.content
            if isinstance(block, ToolResultBlock)
        ]
        edit = next(
            (block for block in tool_results if block.call_id == "edit"),
            None,
        )
        assert edit is not None, [
            (result.kind, result.reason, result.steps),
            len(provider.requests),
            *[(block.call_id, block.output) for block in tool_results],
        ]
        assert edit.is_error
        assert edit.output["error"]["code"] == expected_code  # type: ignore[index]
    finally:
        await agent.close()


async def test_missing_anchor_creates_no_artifact_and_never_mutates_workspace(
    tmp_path: Path,
) -> None:
    provider = _EditWorkflowProvider(
        ({"old_text": "missing", "new_text": "value", "expected_occurrences": 1},)
    )
    agent, workspace = await _agent(tmp_path, provider)
    target = workspace / "config.yaml"
    target.write_text("timeout: 30\n", encoding="utf-8")
    try:
        result = await agent.run("Edit this file")
        assert result.artifacts == ()
        assert result.artifact_deliveries == ()
        assert target.read_text(encoding="utf-8") == "timeout: 30\n"
    finally:
        await agent.close()


async def test_hard_link_target_is_never_replaced(
    tmp_path: Path,
) -> None:
    provider = _EditWorkflowProvider(
        (
            {
                "old_text": "timeout: 30",
                "new_text": "timeout: 60",
                "expected_occurrences": 1,
            },
        )
    )
    approvals: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        approvals.append(request)
        return ApprovalDecision.APPROVE

    agent, workspace = await _agent(tmp_path, provider, approval=approve)
    target = workspace / "config.yaml"
    sibling = workspace / "config-copy.yaml"
    target.write_text("timeout: 30\n", encoding="utf-8")
    os.link(target, sibling)
    try:
        result = await agent.run("Edit this file")
        assert len(result.artifacts) == 1
        assert result.artifact_deliveries == ()
        assert approvals == []
        assert target.read_text(encoding="utf-8") == "timeout: 30\n"
        assert sibling.read_text(encoding="utf-8") == "timeout: 30\n"
    finally:
        await agent.close()


async def test_symlink_target_never_reaches_edit_or_artifact_io(tmp_path: Path) -> None:
    provider = _EditWorkflowProvider(
        (
            {
                "old_text": "timeout: 30",
                "new_text": "timeout: 60",
                "expected_occurrences": 1,
            },
        )
    )
    agent, workspace = await _agent(tmp_path, provider)
    outside = tmp_path / "outside.yaml"
    outside.write_text("timeout: 30\n", encoding="utf-8")
    (workspace / "config.yaml").symlink_to(outside)
    try:
        result = await agent.run("Edit this file")
        assert result.artifacts == ()
        assert result.artifact_deliveries == ()
        assert outside.read_text(encoding="utf-8") == "timeout: 30\n"
    finally:
        await agent.close()


async def test_source_drift_after_edit_commit_never_requests_approval_or_overwrites(
    tmp_path: Path,
) -> None:
    target_holder: list[Path] = []

    def drift() -> None:
        target_holder[0].write_text("timeout: 99\n", encoding="utf-8")

    provider = _EditWorkflowProvider(
        (
            {
                "old_text": "timeout: 30",
                "new_text": "timeout: 60",
                "expected_occurrences": 1,
            },
        ),
        after_edit=drift,
    )
    approvals: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        approvals.append(request)
        return ApprovalDecision.APPROVE

    agent, workspace = await _agent(tmp_path, provider, approval=approve)
    target = workspace / "config.yaml"
    target_holder.append(target)
    target.write_text("timeout: 30\n", encoding="utf-8")
    try:
        result = await agent.run("Edit the timeout")
        assert target.read_text(encoding="utf-8") == "timeout: 99\n"
        assert len(result.artifacts) == 1
        assert result.artifact_deliveries == ()
        assert approvals == []
        transcript = await agent.transcript(result.run_id)
        save = next(
            block
            for message in transcript.messages
            for block in message.content
            if isinstance(block, ToolResultBlock) and block.call_id == "save"
        )
        assert save.is_error
        assert save.output["error"]["code"] == "artifact_replacement_drift"  # type: ignore[index]
    finally:
        await agent.close()


async def test_approval_drift_fails_closed_without_second_approval_or_retry(
    tmp_path: Path,
) -> None:
    provider = _EditWorkflowProvider(
        (
            {
                "old_text": "timeout: 30",
                "new_text": "timeout: 60",
                "expected_occurrences": 1,
            },
        )
    )
    target_holder: list[Path] = []
    approvals: list[ApprovalRequest] = []

    async def drift_then_approve(request: ApprovalRequest) -> ApprovalDecision:
        approvals.append(request)
        target_holder[0].write_text("timeout: 45\n", encoding="utf-8")
        return ApprovalDecision.APPROVE

    agent, workspace = await _agent(tmp_path, provider, approval=drift_then_approve)
    target = workspace / "config.yaml"
    target_holder.append(target)
    target.write_text("timeout: 30\n", encoding="utf-8")
    try:
        result = await agent.run("Edit the timeout")
        assert target.read_text(encoding="utf-8") == "timeout: 45\n"
        assert len(approvals) == 1
        assert result.artifact_deliveries == ()
        transcript = await agent.transcript(result.run_id)
        save = next(
            block
            for message in transcript.messages
            for block in message.content
            if isinstance(block, ToolResultBlock) and block.call_id == "save"
        )
        assert save.is_error
        assert save.output["error"]["code"] == "state_changed"  # type: ignore[index]
    finally:
        await agent.close()


async def test_user_cancellation_keeps_committed_edit_artifact_without_mutation(
    tmp_path: Path,
) -> None:
    provider = _EditWorkflowProvider(
        (
            {
                "old_text": "timeout: 30",
                "new_text": "timeout: 60",
                "expected_occurrences": 1,
            },
        )
    )
    approvals: list[ApprovalRequest] = []

    async def cancel(request: ApprovalRequest) -> ApprovalDecision:
        approvals.append(request)
        return ApprovalDecision.DENY

    agent, workspace = await _agent(tmp_path, provider, approval=cancel)
    target = workspace / "config.yaml"
    target.write_text("timeout: 30\n", encoding="utf-8")
    try:
        result = await agent.run("Edit the timeout")
        assert len(approvals) == 1
        assert len(result.artifacts) == 1
        assert result.artifact_deliveries == ()
        assert target.read_text(encoding="utf-8") == "timeout: 30\n"
    finally:
        await agent.close()


async def test_drift_before_full_observation_creates_no_edit_artifact(
    tmp_path: Path,
) -> None:
    target_holder: list[Path] = []

    def drift() -> None:
        target_holder[0].write_text("timeout: 45\n", encoding="utf-8")

    provider = _EditWorkflowProvider(
        (
            {
                "old_text": "timeout: 30",
                "new_text": "timeout: 60",
                "expected_occurrences": 1,
            },
        ),
        after_read=drift,
    )
    agent, workspace = await _agent(tmp_path, provider)
    target = workspace / "config.yaml"
    target_holder.append(target)
    target.write_text("timeout: 30\n", encoding="utf-8")
    try:
        result = await agent.run("Edit the timeout")
        assert result.artifacts == ()
        assert result.artifact_deliveries == ()
        assert target.read_text(encoding="utf-8") == "timeout: 45\n"
    finally:
        await agent.close()


async def test_whole_file_deletion_commits_and_atomically_publishes_empty_text(
    tmp_path: Path,
) -> None:
    provider = _EditWorkflowProvider(
        ({"old_text": "remove me\n", "new_text": "", "expected_occurrences": 1},),
        target_path="service.config.txt",
    )

    async def approve(_request: ApprovalRequest) -> ApprovalDecision:
        return ApprovalDecision.APPROVE

    agent, workspace = await _agent(tmp_path, provider, approval=approve)
    target = workspace / "service.config.txt"
    target.write_text("remove me\n", encoding="utf-8")
    try:
        result = await agent.run("Delete the complete file contents")
        assert target.read_bytes() == b""
        assert result.artifacts[0].filename == "service.config.txt"
        assert result.artifacts[0].byte_size == 0
        assert result.artifact_deliveries[0].byte_size == 0
        assert (
            result.artifact_deliveries[0].outcome is ArtifactDeliveryOutcome.SUCCEEDED
        )
    finally:
        await agent.close()


async def _prepare_only_edit(
    tmp_path: Path,
    *,
    relative_path: str = "config.yaml",
) -> tuple[Agent, Path, str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    provider = _EditWorkflowProvider(
        (
            {
                "old_text": "timeout: 30",
                "new_text": "timeout: 60",
                "expected_occurrences": 1,
            },
        ),
        save=False,
        target_path=relative_path,
    )
    agent, workspace = await _agent(tmp_path, provider)
    target = workspace / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("timeout: 30\n", encoding="utf-8")
    result = await agent.run("Prepare the timeout edit")
    assert len(result.artifacts) == 1
    assert result.artifact_deliveries == ()
    return agent, target, result.artifacts[0].artifact_id


@pytest.mark.parametrize(
    ("reference", "code"),
    (
        ({"path": "config.yaml"}, None),
        # A result that is not a file_read, and a path this run never read.
        ({"result_ref": result_ref("load-1")}, "result_ref_invalid"),
        ({"path": "other.yaml"}, "artifact_edit_binding_invalid"),
        (
            {"path": "config.yaml", "result_ref": result_ref("read")},
            "artifact_edit_binding_invalid",
        ),
    ),
)
async def test_edit_names_its_read_and_a_forged_reference_is_refused(
    tmp_path: Path, reference: dict[str, object], code: str | None
) -> None:
    provider = _EditWorkflowProvider(
        ({"old_text": "timeout: 30", "new_text": "timeout: 60"},),
        save=False,
        reference=reference,
    )
    agent, workspace = await _agent(tmp_path, provider)
    (workspace / "config.yaml").write_text("timeout: 30\n", encoding="utf-8")
    (workspace / "other.yaml").write_text("timeout: 30\n", encoding="utf-8")
    try:
        result = await agent.run("Prepare the timeout edit")
        edit = _results(provider.requests[-1])["edit"]
        if code is None:
            assert not edit.is_error and len(result.artifacts) == 1
            return
        assert edit.is_error and result.artifacts == ()
        error = edit.output["error"]
        assert isinstance(error, Mapping)
        assert error["code"] == code
    finally:
        await agent.close()


@pytest.mark.parametrize("rename_scope", ("workspace", "parent"))
async def test_namespace_drift_immediately_before_publication_preserves_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rename_scope: str,
) -> None:
    relative_path = (
        "config.yaml" if rename_scope == "workspace" else "nested/config.yaml"
    )
    agent, target, artifact_id = await _prepare_only_edit(
        tmp_path,
        relative_path=relative_path,
    )
    delivery = agent._embedded._artifact_delivery
    assert delivery is not None
    source_directory = target.parent
    destination_directory = (
        tmp_path / "workspace-renamed"
        if rename_scope == "workspace"
        else source_directory.parent / "nested-renamed"
    )
    drifted_target = destination_directory / target.name
    original_verify = delivery_module._verify_staged_bound_file

    def verify_then_rename(*args: Any, **kwargs: Any) -> None:
        original_verify(*args, **kwargs)
        source_directory.rename(destination_directory)

    monkeypatch.setattr(
        delivery_module,
        "_verify_staged_bound_file",
        verify_then_rename,
    )
    try:
        receipt = await delivery.save_committed(
            run_id=f"run-{rename_scope}-namespace-drift",
            artifact_id=artifact_id,
            mode="replace_bound_file",
        )
        assert receipt.outcome is ArtifactDeliveryOutcome.FAILED
        assert receipt.failure_code == "artifact_delivery_failed"
        assert receipt.result_physical_revision is None
        assert drifted_target.read_text(encoding="utf-8") == "timeout: 30\n"
        assert not tuple(destination_directory.glob(".daita-edit-*.tmp"))
    finally:
        await agent.close()


async def test_os_and_browser_file_labels_do_not_block_an_edit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, _target, artifact_id = await _prepare_only_edit(tmp_path)
    delivery = agent._embedded._artifact_delivery
    assert delivery is not None
    monkeypatch.setattr(
        delivery_module.os,
        "listxattr",
        lambda _descriptor: ["security.selinux", "user.xdg.origin.url"],
        raising=False,
    )
    try:
        await delivery.preflight_save(
            run_id="run-preflight-labels",
            artifact_id=artifact_id,
            mode="replace_bound_file",
        )
    finally:
        await agent.close()


async def test_unsupported_metadata_and_ineligible_owner_fail_before_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daita.artifacts.models import ArtifactError

    metadata_agent, metadata_target, metadata_artifact_id = await _prepare_only_edit(
        tmp_path / "metadata"
    )
    metadata_delivery = metadata_agent._embedded._artifact_delivery
    assert metadata_delivery is not None
    try:
        with monkeypatch.context() as metadata_patch:
            metadata_patch.setattr(
                delivery_module.os,
                "listxattr",
                lambda _descriptor: ["com.daita.phase3"],
                raising=False,
            )
            with pytest.raises(ArtifactError) as metadata_failure:
                await metadata_delivery.preflight_save(
                    run_id="run-preflight-metadata",
                    artifact_id=metadata_artifact_id,
                    mode="replace_bound_file",
                )
        assert metadata_failure.value.code == "artifact_edit_binding_invalid"
        assert metadata_target.read_text(encoding="utf-8") == "timeout: 30\n"
    finally:
        await metadata_agent.close()

    owner_agent, owner_target, owner_artifact_id = await _prepare_only_edit(
        tmp_path / "owner"
    )
    owner_delivery = owner_agent._embedded._artifact_delivery
    assert owner_delivery is not None
    try:
        actual_uid = os.geteuid()
        monkeypatch.setattr(delivery_module.os, "geteuid", lambda: actual_uid + 1)
        with pytest.raises(ArtifactError) as owner_failure:
            await owner_delivery.preflight_save(
                run_id="run-preflight-owner",
                artifact_id=owner_artifact_id,
                mode="replace_bound_file",
            )
        assert owner_failure.value.code == "artifact_edit_binding_invalid"
        assert owner_target.read_text(encoding="utf-8") == "timeout: 30\n"
    finally:
        await owner_agent.close()


async def test_prepublication_failure_returns_failed_receipt_and_preserves_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, target, artifact_id = await _prepare_only_edit(tmp_path)
    delivery = agent._embedded._artifact_delivery
    assert delivery is not None

    def fail_staged_verification(*_args: object, **_kwargs: object) -> None:
        raise OSError("staged verification unavailable")

    monkeypatch.setattr(
        delivery_module,
        "_verify_staged_bound_file",
        fail_staged_verification,
    )
    try:
        receipt = await delivery.save_committed(
            run_id="run-failed-replacement",
            artifact_id=artifact_id,
            mode="replace_bound_file",
        )
        assert receipt.outcome is ArtifactDeliveryOutcome.FAILED
        assert receipt.failure_code == "artifact_delivery_failed"
        assert receipt.result_physical_revision is None
        assert target.read_text(encoding="utf-8") == "timeout: 30\n"
        assert not tuple(target.parent.glob(".daita-edit-*.tmp"))
    finally:
        await agent.close()


async def test_post_replace_syscall_interruption_returns_uncertain_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, target, artifact_id = await _prepare_only_edit(tmp_path)
    delivery = agent._embedded._artifact_delivery
    assert delivery is not None
    original_replace = delivery_module.os.replace

    def replace_then_interrupt(*args: Any, **kwargs: Any) -> None:
        original_replace(*args, **kwargs)
        raise OSError("interrupted after atomic replacement")

    monkeypatch.setattr(delivery_module.os, "replace", replace_then_interrupt)
    try:
        receipt = await delivery.save_committed(
            run_id="run-post-syscall-uncertain",
            artifact_id=artifact_id,
            mode="replace_bound_file",
        )
        assert receipt.outcome is ArtifactDeliveryOutcome.UNCERTAIN
        assert receipt.failure_code == "artifact_replacement_uncertain"
        assert receipt.result_physical_revision is not None
        assert target.read_text(encoding="utf-8") == "timeout: 60\n"
        assert not tuple(target.parent.glob(".daita-edit-*.tmp"))
    finally:
        await agent.close()


async def test_nonwritable_parent_permission_never_expands_for_replacement(
    tmp_path: Path,
) -> None:
    from daita.artifacts.models import ArtifactError

    agent, target, artifact_id = await _prepare_only_edit(tmp_path)
    delivery = agent._embedded._artifact_delivery
    assert delivery is not None
    original_mode = stat_mode(target.parent)
    target.parent.chmod(0o500)
    try:
        with pytest.raises(ArtifactError) as failure:
            await delivery.preflight_save(
                run_id="run-permission-replacement",
                artifact_id=artifact_id,
                mode="replace_bound_file",
            )
        assert failure.value.code == "artifact_edit_binding_invalid"
        assert target.read_text(encoding="utf-8") == "timeout: 30\n"
    finally:
        target.parent.chmod(original_mode)
        await agent.close()


async def test_raw_edit_and_replacement_targets_fail_before_workspace_or_artifact_io(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daita.llm.providers.mock import MockModelProvider

    async def unexpected_workspace_io(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("forged edit reached workspace I/O")

    async def unexpected_artifact_io(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("forged replacement reached artifact I/O")

    monkeypatch.setattr(
        LocalWorkspaceBackend,
        "observe_bound_text",
        unexpected_workspace_io,
    )
    monkeypatch.setattr(AgentHomeArtifactStore, "find_ref", unexpected_artifact_io)
    provider = MockModelProvider(
        (
            _call(
                "load-edit",
                "toolbox_load",
                {"tool_names": ["artifact_edit_text"]},
            ),
            _call(
                "forged-edit",
                "artifact_edit_text",
                {
                    "path": "config.yaml",
                    "revision": "sha256:" + "0" * 64,
                    "content": "timeout: 60\n",
                    "replacements": [
                        {
                            "old_text": "timeout: 30",
                            "new_text": "timeout: 60",
                            "expected_occurrences": 1,
                        }
                    ],
                },
            ),
            _call(
                "load-save",
                "toolbox_load",
                {"tool_names": ["artifact_save_local"]},
            ),
            _call(
                "forged-save",
                "artifact_save_local",
                {
                    "artifact_id": "artifact-" + "0" * 32,
                    "mode": "replace_bound_file",
                    "path": "redirected.yaml",
                },
            ),
            _stop("forged calls rejected"),
        ),
        provider_id="mock:forged-local-text-edit",
    )
    (tmp_path / "workspace").mkdir()
    (tmp_path / "downloads").mkdir()
    agent = await Agent.create(
        "forged-local-edit",
        workspace=LocalWorkspace(tmp_path / "workspace"),
        root=tmp_path / "state",
        model=provider,
        model_profile=ModelProfile(
            id=provider.provider_id,
            context_window_tokens=128_000,
            max_output_tokens=2_000,
            supports_tools=True,
            supports_parallel_tools=False,
        ),
        downloads_directory=tmp_path / "downloads",
    )
    target = tmp_path / "workspace" / "config.yaml"
    target.write_text("timeout: 30\n", encoding="utf-8")
    try:
        result = await agent.run("Attempt forged file edits")
        assert result.artifacts == ()
        assert result.artifact_deliveries == ()
        assert target.read_text(encoding="utf-8") == "timeout: 30\n"
        transcript = await agent.transcript(result.run_id)
        errors = {
            block.call_id: block
            for message in transcript.messages
            for block in message.content
            if isinstance(block, ToolResultBlock)
            and block.call_id in {"forged-edit", "forged-save"}
        }
        assert set(errors) == {"forged-edit", "forged-save"}
        assert all(block.is_error for block in errors.values())
        assert errors["forged-edit"].output["error"]["code"] == (  # type: ignore[index]
            "invalid_arguments"
        )
        assert errors["forged-save"].output["error"]["code"] == (  # type: ignore[index]
            "invalid_arguments"
        )
        # Every forged field is reported at once, each as unexpected.
        issues = errors["forged-edit"].output["error"]["details"]["issues"]  # type: ignore[index]
        assert {issue["name"] for issue in issues} == {"revision", "content"}
        assert {issue["code"] for issue in issues} == {"unexpected_arguments"}
    finally:
        await agent.close()


async def test_machine_origin_cannot_project_or_forge_ambient_workspace_edit_authority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _EditWorkflowProvider(
        ({"old_text": "a", "new_text": "b", "expected_occurrences": 1},),
        save=False,
    )
    agent, _workspace = await _agent(tmp_path, provider)
    embedded = agent._embedded
    import sqlite3

    from daita import SQLiteSource

    database = tmp_path / "scope.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE allowed (value INTEGER)")
    source = await agent.attach(SQLiteSource(database))
    resource = (await agent.list_catalog_resources(source_id=source.id))[0]
    contracts = await embedded._execution_contract_reader(
        agent_id=agent.id,
        capability_ids=("artifact.edit_text", "artifact.save_local"),
        connector_binding_ids=(),
        model_route_ids=(provider.provider_id,),
    )

    async def unexpected_workspace_io(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("machine forged call reached workspace I/O")

    async def unexpected_artifact_io(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("machine forged call reached artifact I/O")

    monkeypatch.setattr(
        LocalWorkspaceBackend,
        "observe_bound_text",
        unexpected_workspace_io,
    )
    monkeypatch.setattr(AgentHomeArtifactStore, "find_ref", unexpected_artifact_io)
    instruction = "Process one bounded job event."
    scope = ExecutionScope(
        contract_bindings=contracts,
        scope_id="scope-local-edit-negative",
        revision=1,
        agent_id=agent.id,
        principal_id=f"agent:{agent.id}",
        grant_id="grant-local-edit-negative",
        job_id="job-local-edit-negative",
        job_revision=1,
        # A frozen session folder identity still grants a machine run nothing.
        allowed_source_ids=(source.id, cast(str, agent.session_source_id)),
        allowed_resource_ids=(resource.id,),
        allowed_capability_ids=("artifact.edit_text", "artifact.save_local"),
        allowed_access_modes=frozenset({AccessMode.NONE, AccessMode.READ}),
        allowed_operational_effects=frozenset(
            {OperationalEffect.NONE, OperationalEffect.CHANGE_INFRASTRUCTURE}
        ),
        sensitivity_ceiling=ModelSensitivity.INTERNAL,
        eligible_model_routes=(provider.provider_id,),
        per_run_max_cost_usd=Decimal("0.01"),
        per_run_max_tokens=1_000,
        distribution_plan_digest=inbox_distribution_plan(
            "conversation-machine-edit"
        ).plan_digest,
        scope_kind=ExecutionScopeKind.JOB_EVENT,
    )
    run = RunInput(
        id="run-machine-local-edit-negative",
        agent_id=agent.id,
        message=instruction,
        conversation_id="conversation-machine-edit",
        created_at=datetime.now(UTC),
        start=RunStartEnvelope(
            origin=RunOrigin.JOB_EVENT,
            instruction_authority=InstructionAuthority.CODE_OWNED,
            trusted_instruction_id="followup-local-edit-v1",
            trusted_instruction=instruction,
            instruction_digest=(
                "sha256:" + sha256(instruction.encode("utf-8")).hexdigest()
            ),
            untrusted_payload={},
            payload_digest="sha256:" + sha256(b"{}").hexdigest(),
            execution_scope=scope,
        ),
    )
    messages = (run.start_message(),)
    try:
        catalog = await embedded._capability_runtime.prepare_run(run)
        assert "artifact_edit_text" not in {
            entry.view.name for entry in catalog.entries
        }
        assert "artifact_save_local" not in {
            entry.view.name for entry in catalog.entries
        }
        assert "file_read" not in {entry.view.name for entry in catalog.entries}
        frozen = await embedded._capability_runtime.freeze_source_scope(run)
        assert frozen.resolved_source_scope is not None
        assert frozen.resolved_source_scope.source_ids == frozenset({source.id})
        projection = embedded._capability_runtime.project(catalog, messages)
        outcome = await embedded._capability_runtime.execute_all(
            run,
            (
                ToolCall(
                    id="machine-forged-edit",
                    name="artifact_edit_text",
                    arguments={
                        "binding": "forged",
                        "replacements": (
                            {
                                "old_text": "a",
                                "new_text": "b",
                                "expected_occurrences": 1,
                            },
                        ),
                    },
                ),
                ToolCall(
                    id="machine-forged-save",
                    name="artifact_save_local",
                    arguments={
                        "artifact_id": "artifact-" + "0" * 32,
                        "mode": "replace_bound_file",
                    },
                ),
            ),
            projection=projection,
            messages=messages,
            sensitivity=ModelSensitivity.INTERNAL,
        )
        assert len(outcome) == 2
        assert all(item.is_error for item in outcome)
        for item in outcome:
            error = item.output.get("error")
            assert isinstance(error, Mapping)
            assert error.get("code") == "tool_not_available"
    finally:
        await agent.close()


async def test_cancellation_before_publication_cleans_staging_and_preserves_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, target, artifact_id = await _prepare_only_edit(tmp_path)
    delivery = agent._embedded._artifact_delivery
    assert delivery is not None
    entered = threading.Event()
    release = threading.Event()
    original_verify = delivery_module._verify_staged_bound_file

    def blocked_verify(*args: Any, **kwargs: Any) -> None:
        original_verify(*args, **kwargs)
        entered.set()
        release.wait(2)

    monkeypatch.setattr(delivery_module, "_verify_staged_bound_file", blocked_verify)
    try:
        saving = asyncio.create_task(
            delivery.save_committed(
                run_id="run-cancelled-replacement",
                artifact_id=artifact_id,
                mode="replace_bound_file",
            )
        )
        assert await asyncio.to_thread(entered.wait, 2)
        saving.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await saving
        assert target.read_text(encoding="utf-8") == "timeout: 30\n"
        assert not tuple(target.parent.glob(".daita-edit-*.tmp"))
    finally:
        release.set()
        await agent.close()


async def test_post_publication_cancellation_returns_uncertain_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, target, artifact_id = await _prepare_only_edit(tmp_path)
    delivery = agent._embedded._artifact_delivery
    assert delivery is not None
    published = threading.Event()
    fsync_blocked = threading.Event()
    release = threading.Event()
    original_replace = delivery_module.os.replace
    original_fsync = delivery_module._fsync_descriptor

    def observed_replace(*args: Any, **kwargs: Any) -> None:
        original_replace(*args, **kwargs)
        published.set()

    def blocked_post_publish_fsync(descriptor: int) -> None:
        if published.is_set():
            fsync_blocked.set()
            release.wait(2)
        original_fsync(descriptor)

    monkeypatch.setattr(delivery_module.os, "replace", observed_replace)
    monkeypatch.setattr(
        delivery_module, "_fsync_descriptor", blocked_post_publish_fsync
    )
    try:
        saving = asyncio.create_task(
            delivery.save_committed(
                run_id="run-uncertain-replacement",
                artifact_id=artifact_id,
                mode="replace_bound_file",
            )
        )
        assert await asyncio.to_thread(fsync_blocked.wait, 2)
        saving.cancel()
        release.set()
        receipt = await saving
        assert receipt.outcome is ArtifactDeliveryOutcome.UNCERTAIN
        assert receipt.failure_code == "artifact_replacement_uncertain"
        assert target.read_text(encoding="utf-8") == "timeout: 60\n"
        assert not tuple(target.parent.glob(".daita-edit-*.tmp"))
    finally:
        release.set()
        await agent.close()


def stat_mode(path: Path) -> int:
    import stat

    return stat.S_IMODE(path.stat().st_mode)
