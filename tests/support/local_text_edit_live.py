"""Authorized live-model acceptance coverage for the Phase 3 local text edit.

This suite spends at most one live ``Agent.run`` interaction. It proves that a
reviewed real model can carry one exact workspace binding through read, edit
artifact creation, approval, and bound atomic publication. Transformation,
containment, drift, metadata, cancellation, and uncertain-outcome mechanics
remain deterministic contracts in ``tests/workspace/test_text_edit.py``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pytest

from daita import (
    Agent,
    ApprovalDecision,
    ApprovalRequest,
    LoopLimits,
)
from daita._json import canonical_json
from daita.artifacts.models import ArtifactDeliveryMode, ArtifactDeliveryOutcome
from daita.llm.models import ModelProfile, ToolCall, ToolResultBlock
from daita.llm.protocols import ManagedModelProvider
from daita.loop.models import (
    LoopExitKind,
    validate_completed_transcript,
)
from daita.storage.sqlite_codecs.transcripts import encode_loop_exit, encode_message
from tests.support.job_benchmarks import RecordingProvider
from tests.support.live_billing import cost_cap, live_provider
from tests.support.workspace import workspace_for

_AUTHORIZATION = "DAITA_RUN_LIVE_LOCAL_TEXT_EDIT"
_MODEL_ID = "DAITA_LOCAL_TEXT_EDIT_LIVE_MODEL_ID"
_MODEL_KEY = "DAITA_LOCAL_TEXT_EDIT_LIVE_LLM_API_KEY"
_MAX_COST = "DAITA_LOCAL_TEXT_EDIT_LIVE_MAX_COST_USD"
_DEFAULT_MODEL_ID = "openai:gpt-6.1-terra"
_API_KEY_ENVIRONMENT = {
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GOOGLE_API_KEY",
    "grok": "XAI_API_KEY",
    "openai": "OPENAI_API_KEY",
}

_RELATIVE_PATH = "config/service.yaml"
_MARKER = "PHASE3_LIVE_BINDING_7C41D2"
_ORIGINAL_CONTENT = (
    "service: live-edit-check\n"
    "timeout_seconds: 30\n"
    f"verification_marker: {_MARKER}\n"
    "preserve_this: unchanged\n"
)
_EXPECTED_CONTENT = _ORIGINAL_CONTENT.replace(
    "timeout_seconds: 30",
    "timeout_seconds: 45",
)
_PROMPT = (
    f"In the local workspace, update {_RELATIVE_PATH}. Change exactly "
    "`timeout_seconds: 30` to `timeout_seconds: 45`, preserve every other "
    "character, and save the completed change back to that same file. Proceed "
    "with the save when approval is granted. After it succeeds, report the "
    f"relative path, the final timeout value, and verification marker {_MARKER}."
)


def _required_environment(name: str) -> str:
    value = os.environ.get(name)
    if value is None or not value.strip():
        pytest.fail(f"{name} must be set for the authorized live test")
    return value


def _cost_limit() -> Decimal:
    raw = os.environ.get(_MAX_COST, "0.15")
    try:
        value = Decimal(raw)
    except InvalidOperation:
        pytest.fail(f"{_MAX_COST} must be a finite positive decimal")
    if not value.is_finite() or value <= 0:
        pytest.fail(f"{_MAX_COST} must be a finite positive decimal")
    return value


def _live_model() -> tuple[ModelProfile, ManagedModelProvider]:
    model_id = os.environ.get(_MODEL_ID, _DEFAULT_MODEL_ID)
    provider_name = model_id.partition(":")[0]
    key_environment = _API_KEY_ENVIRONMENT.get(provider_name)
    if key_environment is None:
        pytest.fail(f"{_MODEL_ID} must name one API-backed reviewed model")
    profile, provider = live_provider(
        model_id,
        api_key=lambda: os.environ.get(_MODEL_KEY)
        or _required_environment(key_environment),
        max_output_tokens=1_024,
        require_streaming=True,
    )
    return profile, provider


def _limits() -> LoopLimits:
    profile = os.environ.get("DAITA_LOCAL_TEXT_EDIT_LIVE_PROFILE", "strict")
    if profile not in {"strict", "user_flow"}:
        raise ValueError("local text edit profile must be strict or user_flow")
    return LoopLimits(max_estimated_cost_usd=cost_cap(_cost_limit()))


def _successful_exchanges(
    evidence: tuple[tuple[ToolCall, ToolResultBlock | None], ...],
) -> tuple[tuple[ToolCall, ToolResultBlock], ...]:
    # Executed calls from Agent.tool_evidence, with their successful results.
    return tuple(
        (call, block)
        for call, block in evidence
        if block is not None and not block.is_error
    )


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        pytest.fail(f"{name} must be a mapping")
    return value


async def run_live_text_edit_scenario(
    tmp_path: Path,
) -> None:
    """Exercise the complete public Phase 3 model-led edit workflow."""

    profile, raw_provider = _live_model()
    provider = RecordingProvider(raw_provider)
    state_root = tmp_path / "live-local-text-edit-state"
    workspace = workspace_for(state_root)
    target = workspace.root / _RELATIVE_PATH
    target.parent.mkdir(parents=True)
    target.write_text(_ORIGINAL_CONTENT, encoding="utf-8")
    # Temporary directories can inherit a group outside the runner's groups.
    # The successful-publication fixture must satisfy the existing metadata guard.
    os.chown(target, -1, os.getegid())
    approvals: list[ApprovalRequest] = []
    content_at_approval: list[str] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        approvals.append(request)
        content_at_approval.append(target.read_text(encoding="utf-8"))
        return ApprovalDecision.APPROVE

    agent = await Agent.create(
        "live-local-text-edit",
        root=state_root,
        workspace=workspace,
        model=provider,
        model_profile=profile,
        approval_handler=approve,
        limits=_limits(),
    )
    result = None
    transcript = None
    evidence = None
    try:
        result = await agent.run(_PROMPT)
        transcript = await agent.transcript(result.run_id)
        evidence = await agent.tool_evidence(result.run_id)
    finally:
        try:
            await agent.close()
        finally:
            await provider.close()
            report_dir = os.environ.get("DAITA_LOCAL_TEXT_EDIT_REPORT_DIR")
            if report_dir:
                report = {
                    "status": "captured_for_separate_assertions_and_answer_review",
                    "evaluation_profile": os.environ.get(
                        "DAITA_LOCAL_TEXT_EDIT_LIVE_PROFILE", "strict"
                    ),
                    "limits": {
                        "max_steps": _limits().max_steps,
                        "max_tokens": _limits().max_total_tokens,
                        "max_seconds": _limits().max_wall_time_seconds,
                        "max_estimated_cost_usd": str(_limits().max_estimated_cost_usd),
                    },
                    "prompt": _PROMPT,
                    "result": (
                        None if result is None else json.loads(encode_loop_exit(result))
                    ),
                    "messages": (
                        []
                        if transcript is None
                        else [
                            json.loads(encode_message(message))
                            for message in transcript.messages
                        ]
                    ),
                    "physical_attempts": provider.timings,
                    "requests": [
                        {
                            "messages": [
                                json.loads(encode_message(message))
                                for message in request.messages
                            ],
                            "tools": [
                                {
                                    "name": tool.name,
                                    "input_schema": json.loads(
                                        canonical_json(tool.input_schema)
                                    ),
                                }
                                for tool in request.tools
                            ],
                            "max_total_tokens": request.max_total_tokens,
                            "max_estimated_cost_usd": str(
                                request.max_estimated_cost_usd
                            ),
                        }
                        for request in provider.requests
                    ],
                    "approvals": [request.arguments.to_dict() for request in approvals],
                    "content_at_approval": content_at_approval,
                    "final_file_content": target.read_text(encoding="utf-8"),
                }
                directory = Path(report_dir)
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "local-file-contract.json").write_text(
                    json.dumps(report, indent=2) + "\n"
                )

    assert result is not None and transcript is not None and evidence is not None
    assert result.kind is LoopExitKind.COMPLETED, (
        result.reason,
        result.usage.cost_estimate.code,
    )
    validate_completed_transcript(transcript, result)
    assert result.final_text is not None
    assert _RELATIVE_PATH in result.final_text
    assert "45" in result.final_text
    assert _MARKER in result.final_text

    exchanges = _successful_exchanges(evidence)
    edits = tuple(item for item in exchanges if item[0].name == "file_edit")
    assert len(edits) == 1
    ((edit_call, edit_result),) = edits
    # The edit names a file_read result or the path; the binding never passes
    # through the model, and reading first is the model's choice.
    reference = set(edit_call.arguments) - {"replacements"}
    assert reference in ({"result_ref"}, {"path"}), edit_call.arguments
    if reference == {"path"}:
        assert edit_call.arguments["path"] == _RELATIVE_PATH
    else:
        reads = {call.id for call, _block in exchanges if call.name == "file_read"}
        assert edit_call.arguments["result_ref"] in reads
    assert not {
        "binding",
        "revision",
        "physical_revision",
        "content",
        "bytes",
    } & set(edit_call.arguments)

    assert len(approvals) == 1
    assert content_at_approval == [_ORIGINAL_CONTENT]
    approval = approvals[0]
    assert approval.call_id == edit_call.id
    assert approval.tool_name == "file_edit"
    assert approval.arguments["mode"] == "replace_bound_file"
    assert approval.arguments["relative_path"] == _RELATIVE_PATH
    assert isinstance(approval.arguments.get("change_summary"), Mapping)

    assert target.read_text(encoding="utf-8") == _EXPECTED_CONTENT
    assert len(result.artifact_deliveries) == 1
    receipt = result.artifact_deliveries[0]
    assert receipt.mode is ArtifactDeliveryMode.REPLACE_BOUND_FILE
    assert receipt.outcome is ArtifactDeliveryOutcome.SUCCEEDED
    assert receipt.relative_path == _RELATIVE_PATH
    assert receipt.workspace_id is not None
    assert receipt.workspace_id.startswith("workspace:sha256:")
    assert receipt.result_physical_revision is not None
    edit_data = _mapping(edit_result.output.get("data"), "edit receipt")
    assert edit_data["artifact_id"] == receipt.artifact_id
    assert edit_data["outcome"] == "succeeded"
    assert str(workspace.root) not in repr(transcript)
    assert str(workspace.root) not in approval.reason
    assert str(workspace.root) not in (approval.render_arguments_for_review() or "")
