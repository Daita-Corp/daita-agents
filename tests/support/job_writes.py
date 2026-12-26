"""The native-write fixture's agent, answered by the scripted job model."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from daita import Agent
from daita.adapters.mcp import SDKMCPClientFactory
from daita.capabilities import ApprovalHandler
from daita.llm.models import ToolCall
from tests.support.jobs import JobModel, reply
from tests.support.mcp import mock_transport
from tests.support.native_writes import create_fixture
from tests.support.workspace import workspace_for


def write_steps(batch: Mapping[str, object]) -> list[Any]:
    """Load the write tool and write the fixture's one row in one call."""

    return [
        reply(ToolCall("load", "toolbox_load", {"tool_names": ["data_write"]})),
        reply(ToolCall("write", "data_write", dict(batch))),
    ]


async def open_write_agent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: JobModel,
    approve: ApprovalHandler | None,
) -> tuple[Agent, Any, Mapping[str, object]]:
    agent, _provider, db, alpha, *_rest, batch, clock, _approvals = (
        await create_fixture(tmp_path, monkeypatch)
    )
    await agent.close()
    reopened = await Agent.open(
        "native-acceptance",
        root=tmp_path,
        workspace=workspace_for(tmp_path),
        model=model,
        model_profile=model.model_profile,
        clock=lambda: clock[0],
        mcp_client_factory=SDKMCPClientFactory(http_transport=mock_transport(alpha)),
        approval_handler=approve,
    )
    return reopened, db, batch
