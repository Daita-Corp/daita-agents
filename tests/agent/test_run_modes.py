"""A run's mode follows from how it started; overrides change only what they name."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal

import pytest

from daita import AgentConfig, LoopLimits
from daita.hosting.configuration import _resolve_configuration
from daita.llm.models import ToolResultBlock
from daita.loop.models import RunOrigin
from tests.support.approval_learning import (
    ApprovalDecision,
    ApprovalRequest,
    _agent,
    _call,
    _error_code,
    _memory_call,
    _stop,
)


@pytest.mark.parametrize("with_handler", (True, False))
async def test_an_unattended_run_refuses_an_approval_at_once_and_says_why(
    tmp_path, with_handler: bool
) -> None:
    asked: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        return ApprovalDecision.APPROVE

    agent = await _agent(
        tmp_path,
        "one-shot",
        approval_handler=approve if with_handler else None,
        responses=(_call(_memory_call(content="unasked")), _stop("Not saved.")),
    )
    try:
        # With a handler, unattended=True still makes the run one-shot.
        result = await agent.run("Remember this.", unattended=with_handler)
        transcript = await agent.transcript(result.run_id)
        memory = await agent.read_memory()
    finally:
        await agent.close()

    assert transcript.run.origin is RunOrigin.ONE_SHOT
    (refused,) = (
        block
        for message in transcript.messages
        for block in message.content
        if isinstance(block, ToolResultBlock)
        and block.output.get("kind")
        not in {"toolbox_load_receipt", "toolbox_search_results"}
    )
    assert _error_code(refused) == "approval_unavailable"
    error = refused.output["error"]
    assert isinstance(error, Mapping)
    assert "unattended" in str(error["message"])
    # The model saw the refusal and finished the run with its own answer.
    assert result.final_text == "Not saved."
    assert asked == [] and memory == ""


def test_a_limit_override_changes_only_the_field_it_names() -> None:
    saved = LoopLimits(
        max_steps=7,
        max_total_tokens=12_345,
        max_wall_time_seconds=42.0,
        max_estimated_cost_usd=Decimal("2"),
    )
    _model, _profile, _route, resolved, _policy = _resolve_configuration(
        AgentConfig(limits=saved),
        model=None,
        model_profile=None,
        limits={"max_estimated_cost_usd": Decimal("0.25")},
        secret_provider=None,
    )

    assert resolved.max_estimated_cost_usd == Decimal("0.25")
    assert (
        resolved.max_steps,
        resolved.max_total_tokens,
        resolved.max_wall_time_seconds,
    ) == (saved.max_steps, saved.max_total_tokens, saved.max_wall_time_seconds)
