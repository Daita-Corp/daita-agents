"""Authorized live-model coverage for file_write: one output and one file on disk.

Routing, approval rules, collisions, drift and refusals are deterministic
contracts in ``tests/artifacts/test_file_write.py``. This proves a real model
picks each route from plain words.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from daita import Agent, ApprovalDecision, ApprovalRequest
from daita.loop.models import LoopExitKind, validate_completed_transcript
from tests.support.job_benchmarks import RecordingProvider
from tests.support.local_text_edit_live import (
    _AUTHORIZATION,
    _MAX_COST,
    _limits as _live_limits,
    _live_model,
)
from tests.support.workspace import workspace_for

pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.integration,
    pytest.mark.requires_llm,
    pytest.mark.skipif(
        os.environ.get(_AUTHORIZATION) != "1",
        reason=(
            f"set {_AUTHORIZATION}=1 only after explicitly authorizing one live "
            f"Agent.run capped by {_MAX_COST}"
        ),
    ),
]

_MARKER = "FILE_WRITE_LIVE_5B19E7"
_PROMPT = (
    "Do two things. First, write a short Markdown summary as one of your outputs "
    f"named summary.md; it must contain the line `marker: {_MARKER}`. Second, "
    "create the new file notes/todo.txt in the local workspace with exactly these "
    f"two lines: `buy milk` and `marker: {_MARKER}`. Then say what you wrote."
)


async def test_live_model_writes_an_output_and_a_new_workspace_file(
    tmp_path: Path,
) -> None:
    profile, raw_provider = _live_model()
    provider = RecordingProvider(raw_provider)
    state_root = tmp_path / "live-file-write-state"
    workspace = workspace_for(state_root)
    (workspace.root / "notes").mkdir()
    target = workspace.root / "notes" / "todo.txt"
    approvals: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        approvals.append(request)
        return ApprovalDecision.APPROVE

    agent = await Agent.create(
        "live-file-write",
        root=state_root,
        workspace=workspace,
        model=provider,
        model_profile=profile,
        approval_handler=approve,
        limits=_live_limits(),
    )
    try:
        result = await agent.run(_PROMPT)
        transcript = await agent.transcript(result.run_id)
        evidence = await agent.tool_evidence(result.run_id)
    finally:
        try:
            await agent.close()
        finally:
            await provider.close()

    assert result.kind is LoopExitKind.COMPLETED, result.reason
    validate_completed_transcript(transcript, result)
    writes = [
        call
        for call, block in evidence
        if call.name == "file_write" and block is not None and not block.is_error
    ]
    # Both routes were taken; retries or extra writes are the model's choice.
    assert any("name" in call.arguments for call in writes), writes
    assert any("path" in call.arguments for call in writes), writes

    outputs = [item for item in result.artifacts if item.filename == "summary.md"]
    assert outputs, [item.filename for item in result.artifacts]

    content = target.read_text(encoding="utf-8")
    assert "buy milk" in content and _MARKER in content
    # Only the disk write asks; the output never does.
    assert approvals
    assert all(request.tool_name == "file_write" for request in approvals)
    assert all("path" in request.arguments for request in approvals)
