from __future__ import annotations

import sqlite3
from collections import defaultdict
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import httpx2 as httpx

from daita import Agent, MCPToolSelection, SQLiteSource
from daita.adapters.mcp import SDKMCPClientFactory
from daita.artifacts.models import ArtifactAuthorship
from daita.llm.models import (
    FinishReason,
    MessageRole,
    ModelProfile,
    ModelResponse,
    ModelSensitivity,
    ToolCall,
    ToolResultBlock,
)
from daita.loop.models import Transcript
from tests.support.mcp import MCPConformanceTransport, conformance_identities
from tests.support.toolbox_model import ToolboxAwareMockModelProvider
from tests.support.workspace import workspace_for

NOW = datetime(2026, 9, 3, 12, 0, tzinfo=UTC)


def _ids():
    counts: defaultdict[str, int] = defaultdict(int)

    def create(prefix: str) -> str:
        counts[prefix] += 1
        if prefix in {"run", "conversation", "artifact", "destination"}:
            return f"{prefix}-{counts[prefix]:032x}"
        return f"{prefix}-{counts[prefix]}"

    return create


def _profile(provider: ToolboxAwareMockModelProvider) -> ModelProfile:
    return ModelProfile(
        id=provider.provider_id,
        context_window_tokens=40_000,
        max_output_tokens=4_000,
        supports_tools=True,
        supports_parallel_tools=True,
    )


def _call(call_id: str, name: str, arguments: Mapping[str, object]) -> ModelResponse:
    return ModelResponse(
        finish_reason=FinishReason.TOOL_CALLS,
        tool_calls=(ToolCall(id=call_id, name=name, arguments=arguments),),
    )


def _tool_result(output: Transcript, call_id: str) -> ToolResultBlock:
    matches = tuple(
        block
        for message in output.messages
        if message.role is MessageRole.TOOL
        for block in message.content
        if isinstance(block, ToolResultBlock) and block.call_id == call_id
    )
    assert len(matches) == 1
    return matches[0]


def _error_code(result: ToolResultBlock) -> str:
    error = result.output.get("error")
    assert isinstance(error, Mapping)
    code = error.get("code")
    assert isinstance(code, str)
    return code


async def test_mcp_result_can_feed_tabular_and_document_artifacts_with_inherited_lineage(
    tmp_path: Path,
) -> None:
    alpha, _beta = conformance_identities()
    factory = SDKMCPClientFactory(
        http_transport=httpx.MockTransport(MCPConformanceTransport(alpha))
    )
    agent = await Agent.create(
        "mcp-derived-artifacts",
        root=tmp_path,
        clock=lambda: NOW,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    status = await agent.attach_mcp_server(
        endpoint=alpha.endpoint,
        maximum_outbound_sensitivity=ModelSensitivity.CONFIDENTIAL,
        selections=(
            MCPToolSelection(
                remote_name="lookup",
                local_alias="lookup",
                description="Read one admitted fixture finding.",
                result_sensitivity=ModelSensitivity.CONFIDENTIAL,
            ),
        ),
    )
    mcp_tool_name = status.binding.tools[0].local_name
    await agent.close()

    provider = ToolboxAwareMockModelProvider(
        (
            _call("mcp-result", mcp_tool_name, {"query": "alpha"}),
            _call(
                "table",
                "file_write",
                {"name": "answer.csv", "content": "answer\nalpha\n"},
            ),
            _call(
                "document",
                "file_write",
                {
                    "name": "analysis.txt",
                    "content": "The admitted result was alpha.\n",
                },
            ),
            ModelResponse(finish_reason=FinishReason.STOP, text="done"),
        ),
        provider_id="mock:mcp-derived-artifacts",
    )
    reopened = await Agent.open(
        "mcp-derived-artifacts",
        root=tmp_path,
        clock=lambda: NOW,
        model=provider,
        model_profile=_profile(provider),
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    try:
        result = await reopened.run("Gather the finding and export it.")
        assert len(result.artifacts) == 2
        table_ref, document_ref = result.artifacts
        table_payload = await reopened.read_artifact(table_ref.artifact_id)
        transcript = await reopened.transcript(result.run_id)
    finally:
        await reopened.close()

    assert alpha.calls == [("lookup", {"query": "alpha"})]
    assert table_payload.content == b"answer\nalpha\n"
    for ref in (table_ref, document_ref):
        assert ref.provenance.authorship is ArtifactAuthorship.MODEL_AUTHORED_ANALYSIS
        assert ref.provenance.evidence_call_ids == ("mcp-result",)
        assert ref.provenance.resource_bindings == ()
        assert ref.sensitivity.value == "confidential"
    assert (
        _tool_result(transcript, "table").sensitivity is ModelSensitivity.CONFIDENTIAL
    )
    assert (
        _tool_result(transcript, "document").sensitivity
        is ModelSensitivity.CONFIDENTIAL
    )


async def test_document_evidence_is_derived_from_the_reads_before_it(
    tmp_path: Path,
) -> None:
    alpha, _beta = conformance_identities()
    factory = SDKMCPClientFactory(
        http_transport=httpx.MockTransport(MCPConformanceTransport(alpha))
    )
    agent = await Agent.create(
        "derived-document-evidence",
        root=tmp_path,
        clock=lambda: NOW,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    status = await agent.attach_mcp_server(
        endpoint=alpha.endpoint,
        maximum_outbound_sensitivity=ModelSensitivity.CONFIDENTIAL,
        selections=(
            MCPToolSelection(
                remote_name="lookup",
                local_alias="lookup",
                description="Read one admitted fixture finding.",
                result_sensitivity=ModelSensitivity.CONFIDENTIAL,
            ),
        ),
    )
    lookup = status.binding.tools[0].local_name
    await agent.close()

    document = {"name": "analysis.md", "content": "Findings.\n"}
    provider = ToolboxAwareMockModelProvider(
        (
            _call(
                "early-document",
                "file_write",
                document,
            ),
            _call("read-a", lookup, {"query": "alpha"}),
            _call("failed-read", lookup, {"query": ""}),
            _call("read-b", lookup, {"query": "beta"}),
            _call("document", "file_write", document),
            _call("read-c", lookup, {"query": "gamma"}),
            ModelResponse(finish_reason=FinishReason.STOP, text="done"),
        ),
        provider_id="mock:derived-document-evidence",
    )
    reopened = await Agent.open(
        "derived-document-evidence",
        root=tmp_path,
        clock=lambda: NOW,
        model=provider,
        model_profile=_profile(provider),
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    try:
        result = await reopened.run("Read findings and write them up.")
        transcript = await reopened.transcript(result.run_id)
    finally:
        await reopened.close()

    assert _tool_result(transcript, "failed-read").is_error
    early, late = result.artifacts
    assert early.provenance.evidence_call_ids == ()
    assert late.provenance.evidence_call_ids == ("read-a", "read-b")
    document_call = next(
        call
        for message in transcript.messages
        for call in message.tool_calls
        if call.id == "document"
    )
    assert dict(document_call.arguments) == document


async def test_relational_evidence_preserves_exact_current_resource_bindings(
    tmp_path: Path,
) -> None:
    database = tmp_path / "findings.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE findings (answer TEXT, count INTEGER)")
        connection.execute("INSERT INTO findings VALUES ('alpha', 1)")
    provider = ToolboxAwareMockModelProvider(
        (), provider_id="mock:derived-tabular-relational"
    )
    agent = await Agent.create(
        "derived-tabular-relational",
        root=tmp_path,
        model=provider,
        model_profile=_profile(provider),
        id_factory=_ids(),
        workspace=workspace_for(tmp_path),
    )
    source = await agent.attach(SQLiteSource(database))
    resource = (await agent.list_catalog_resources(source_id=source.id))[0]
    provider.replace_script(
        (
            _call(
                "query",
                "data_query",
                {
                    "source_id": source.id,
                    "resource_ids": [resource.id],
                    "sql": "SELECT answer, count FROM findings",
                },
            ),
            _call(
                "table",
                "file_write",
                {
                    "name": "findings.md",
                    "content": "| answer | count |\n| alpha | 1 |\n",
                },
            ),
            ModelResponse(finish_reason=FinishReason.STOP, text="done"),
        )
    )
    try:
        result = await agent.run("Query the source and make a findings table.")
        transcript = await agent.transcript(result.run_id)
    finally:
        await agent.close()

    assert len(result.artifacts) == 1
    (table_ref,) = result.artifacts
    query_data = _tool_result(transcript, "query").output.get("data")
    assert isinstance(query_data, Mapping)
    assert query_data["resource_ids"] == (resource.id,)
    assert len(table_ref.provenance.resource_bindings) == 1
    binding = table_ref.provenance.resource_bindings[0]
    assert binding.source_id == source.id
    assert binding.resource_id == resource.id
    assert binding.source_revision is None and binding.resource_revision is None
