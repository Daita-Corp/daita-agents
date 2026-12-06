from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pytest

import daita.domains.data.controller as data_controller
from daita import Agent
from daita.artifacts.models import ArtifactRef
from daita.capabilities import AccessMode, OperationalEffect
from daita.context import AgentContextBuilder
from daita.domains.data.export_capabilities import (
    DATA_EXPORT_TABULAR_CAPABILITY_ID,
    FILE_EDIT_TOOL_NAME,
    FILE_WRITE_CAPABILITY_ID,
    FILE_WRITE_DISK_CAPABILITY_ID,
    FILE_WRITE_TOOL_NAME,
    RESULT_SNAPSHOT_CAPABILITY_ID,
    artifact_capability_declarations,
    exact_export_capability_declarations,
)
from daita.llm.models import (
    CanonicalMessage,
    FinishReason,
    MessageRole,
    ModelProfile,
    ModelRequest,
    ModelResponse,
    ModelSensitivity,
    TextBlock,
    ToolCall,
    ToolDefinition,
    ToolResultBlock,
)
from daita.loop.models import RunInput, Transcript
from daita.storage.sqlite import SQLiteStateStore
from daita.storage.sqlite_codecs import decode_message, encode_message
from tests.support.capability_runtime import ContextToolProjectionAdapter
from tests.support.toolbox_model import (
    ToolboxAwareMockModelProvider as MockModelProvider,
    result_ref,
)
from tests.support.workspace import workspace_for


async def _prepared_request(
    builder: AgentContextBuilder,
    run: RunInput,
    messages: tuple[CanonicalMessage, ...],
    tools: tuple[ToolDefinition, ...],
    *,
    step: int,
) -> ModelRequest:
    projection = ContextToolProjectionAdapter(tools)
    catalog = await projection.prepare_run(run)
    snapshot = await builder.prepare(run, messages, catalog)
    return builder.project(
        snapshot,
        messages,
        step=step,
        tool_context=projection.project(catalog, messages),
    )


def _ids():
    counts: defaultdict[str, int] = defaultdict(int)

    def create(prefix: str) -> str:
        counts[prefix] += 1
        if prefix in {"run", "conversation", "artifact", "destination"}:
            return f"{prefix}-{counts[prefix]:032x}"
        return f"{prefix}-{counts[prefix]}"

    return create


def _profile(provider: MockModelProvider) -> ModelProfile:
    return ModelProfile(
        id=provider.provider_id,
        context_window_tokens=32_000,
        max_output_tokens=2_000,
        supports_tools=True,
        supports_parallel_tools=True,
    )


def _call(call_id: str, name: str, arguments: dict[str, object]) -> ModelResponse:
    return ModelResponse(
        finish_reason=FinishReason.TOOL_CALLS,
        tool_calls=(ToolCall(id=call_id, name=name, arguments=arguments),),
    )


def _stop(text: str = "done") -> ModelResponse:
    return ModelResponse(finish_reason=FinishReason.STOP, text=text)


def _document_call() -> ModelResponse:
    return _call(
        "create",
        "file_write",
        {
            "name": "result.txt",
            "content": "result\n",
        },
    )


def _result_error_code(result: ToolResultBlock) -> str:
    error = result.output.get("error")
    assert isinstance(error, Mapping)
    code = error.get("code")
    assert isinstance(code, str)
    return code


def _tool_result(transcript: Transcript, call_id: str) -> ToolResultBlock:
    matches = tuple(
        block
        for message in transcript.messages
        for block in message.content
        if isinstance(block, ToolResultBlock) and block.call_id == call_id
    )
    assert len(matches) == 1
    return matches[0]


def test_artifact_intent_classifiers_are_removed_and_file_write_routes_by_argument() -> (
    None
):
    assert not hasattr(data_controller, "_explicit_artifact_request")
    assert not hasattr(data_controller, "_explicit_default_location_request")
    declarations = artifact_capability_declarations()
    assert {view.name for view in declarations.tool_views} == {
        FILE_WRITE_TOOL_NAME,
        FILE_EDIT_TOOL_NAME,
    }
    (write_view,) = (
        view for view in declarations.tool_views if view.name == FILE_WRITE_TOOL_NAME
    )
    assert dict(write_view.mode_capability_ids) == {
        "outputs": FILE_WRITE_CAPABILITY_ID,
        "from_result": RESULT_SNAPSHOT_CAPABILITY_ID,
        "path": FILE_WRITE_DISK_CAPABILITY_ID,
    }


def test_artifact_and_export_capabilities_declare_their_access_and_no_effect() -> None:
    declarations = artifact_capability_declarations()
    data_declarations = exact_export_capability_declarations(
        adapter_ids=("sqlite", "postgresql")
    )
    capabilities = (*declarations.capabilities, *data_declarations.capabilities)
    by_id = {capability.id: capability for capability in capabilities}

    assert by_id[DATA_EXPORT_TABULAR_CAPABILITY_ID].access_mode is AccessMode.READ
    assert by_id[FILE_WRITE_CAPABILITY_ID].access_mode is AccessMode.NONE
    assert by_id[RESULT_SNAPSHOT_CAPABILITY_ID].access_mode is AccessMode.NONE
    assert all(
        by_id[capability_id].operational_effect is OperationalEffect.NONE
        for capability_id in (
            FILE_WRITE_CAPABILITY_ID,
            RESULT_SNAPSHOT_CAPABILITY_ID,
            DATA_EXPORT_TABULAR_CAPABILITY_ID,
        )
    )


async def test_result_snapshot_commits_exact_current_run_result_with_lineage(
    tmp_path: Path,
) -> None:
    provider = MockModelProvider(
        (
            _document_call(),
            _call(
                "snapshot",
                "file_write",
                {
                    "from_result": result_ref("create"),
                    "name": "result.json",
                },
            ),
            _stop(),
        ),
        provider_id="mock:result-snapshot",
    )
    agent = await Agent.create(
        "result-snapshot",
        root=tmp_path,
        model=provider,
        model_profile=_profile(provider),
        id_factory=_ids(),
        workspace=workspace_for(tmp_path),
    )
    try:
        result = await agent.run("Create a document, then snapshot its tool result.")
        assert len(result.artifacts) == 2
        snapshot_ref = result.artifacts[1]
    finally:
        await agent.close()
    reopened = await Agent.open(
        "result-snapshot",
        root=tmp_path,
        workspace=workspace_for(tmp_path),
    )
    try:
        payload = await reopened.read_artifact(snapshot_ref.artifact_id)
    finally:
        await reopened.close()

    assert b'"result.txt"' in payload.content
    assert snapshot_ref.capability_id == RESULT_SNAPSHOT_CAPABILITY_ID
    assert snapshot_ref.media_type == "application/json"
    binding = snapshot_ref.provenance.result_binding
    assert binding is not None
    assert binding.call_id == "create"
    assert binding.capability_id == FILE_WRITE_CAPABILITY_ID
    assert binding.executor_id == "artifact.file_write.executor"
    assert binding.result_sha256 == snapshot_ref.sha256
    assert binding.producer_provenance["run_id"] == snapshot_ref.run_id


async def test_result_snapshot_rejects_cross_run_evidence(tmp_path: Path) -> None:
    provider = MockModelProvider(
        (
            _document_call(),
            _stop("first run complete"),
            _call(
                "snapshot",
                "file_write",
                {"from_result": result_ref("create")},
            ),
            _stop("second run complete"),
        ),
        provider_id="mock:result-snapshot-cross-run",
    )
    agent = await Agent.create(
        "result-snapshot-cross-run",
        root=tmp_path,
        model=provider,
        model_profile=_profile(provider),
        id_factory=_ids(),
        workspace=workspace_for(tmp_path),
    )
    try:
        first = await agent.run("Create one artifact.")
        second = await agent.run(
            "Try to snapshot the result from the preceding run.",
            conversation_id=first.conversation_id,
        )
        snapshot = _tool_result(await agent.transcript(second.run_id), "snapshot")
    finally:
        await agent.close()

    assert second.artifacts == ()
    assert snapshot.is_error is True
    assert _result_error_code(snapshot) == "result_ref_invalid"


async def test_result_snapshot_rejects_cross_agent_evidence(tmp_path: Path) -> None:
    producer = MockModelProvider(
        (_document_call(), _stop()),
        provider_id="mock:result-snapshot-agent-one",
    )
    first = await Agent.create(
        "result-snapshot-agent-one",
        root=tmp_path,
        model=producer,
        model_profile=_profile(producer),
        id_factory=_ids(),
        workspace=workspace_for(tmp_path),
    )
    try:
        await first.run("Create one artifact in the first agent.")
    finally:
        await first.close()

    consumer = MockModelProvider(
        (
            _call(
                "snapshot",
                "file_write",
                {"from_result": result_ref("create")},
            ),
            _stop(),
        ),
        provider_id="mock:result-snapshot-agent-two",
    )
    second = await Agent.create(
        "result-snapshot-agent-two",
        root=tmp_path,
        model=consumer,
        model_profile=_profile(consumer),
        id_factory=_ids(),
        workspace=workspace_for(tmp_path),
    )
    try:
        result = await second.run("Try to snapshot another agent's result.")
        snapshot = _tool_result(await second.transcript(result.run_id), "snapshot")
    finally:
        await second.close()

    assert result.artifacts == ()
    assert snapshot.is_error is True
    assert _result_error_code(snapshot) == "result_ref_invalid"


async def test_result_snapshot_rejects_failed_call_evidence(tmp_path: Path) -> None:
    provider = MockModelProvider(
        (
            _call(
                "failed",
                "file_write",
                {"name": "../analysis.md", "content": "not admitted"},
            ),
            _call(
                "snapshot",
                "file_write",
                {"from_result": result_ref("failed")},
            ),
            _stop(),
        ),
        provider_id="mock:result-snapshot-failed-call",
    )
    agent = await Agent.create(
        "result-snapshot-failed-call",
        root=tmp_path,
        model=provider,
        model_profile=_profile(provider),
        id_factory=_ids(),
        workspace=workspace_for(tmp_path),
    )
    try:
        result = await agent.run("Try to snapshot a failed tool call.")
        transcript = await agent.transcript(result.run_id)
    finally:
        await agent.close()

    assert _tool_result(transcript, "failed").is_error is True
    snapshot = _tool_result(transcript, "snapshot")
    assert snapshot.is_error is True
    assert _result_error_code(snapshot) == "result_ref_invalid"
    assert result.artifacts == ()


class _TranscriptTamperingProvider(MockModelProvider):
    def __init__(
        self,
        tamper: Callable[[ToolResultBlock], ToolResultBlock],
        *,
        provider_id: str,
    ) -> None:
        super().__init__(
            (
                _document_call(),
                _call(
                    "snapshot",
                    "file_write",
                    {"from_result": result_ref("create")},
                ),
                _stop(),
            ),
            provider_id=provider_id,
        )
        self._tamper = tamper
        self.state_path: Path | None = None
        self.tampered = False

    async def generate(self, request: ModelRequest) -> ModelResponse:
        if not self.tampered and any(
            isinstance(block, ToolResultBlock) and block.call_id == "create"
            for message in request.messages
            for block in message.content
        ):
            assert self.state_path is not None
            with sqlite3.connect(self.state_path) as connection:
                rows = connection.execute(
                    "SELECT run_id, position, data FROM messages ORDER BY run_id, position"
                ).fetchall()
                for run_id, position, data in rows:
                    message = decode_message(data)
                    if not any(
                        isinstance(block, ToolResultBlock) and block.call_id == "create"
                        for block in message.content
                    ):
                        continue
                    tampered = replace(
                        message,
                        content=tuple(
                            (
                                self._tamper(block)
                                if isinstance(block, ToolResultBlock)
                                and block.call_id == "create"
                                else block
                            )
                            for block in message.content
                        ),
                    )
                    connection.execute(
                        "UPDATE messages SET data = ? WHERE run_id = ? AND position = ?",
                        (encode_message(tampered), run_id, position),
                    )
                    self.tampered = True
                    break
            assert self.tampered
        return await super().generate(request)


async def test_result_snapshot_rejects_tampered_execution_lineage(
    tmp_path: Path,
) -> None:
    provider = _TranscriptTamperingProvider(
        lambda block: replace(block, executor_id="tampered.executor"),
        provider_id="mock:result-snapshot-lineage-tampered",
    )
    agent = await Agent.create(
        "result-snapshot-tampered",
        root=tmp_path,
        model=provider,
        model_profile=_profile(provider),
        id_factory=_ids(),
        workspace=workspace_for(tmp_path),
    )
    assert isinstance(agent._embedded._store, SQLiteStateStore)
    provider.state_path = agent._embedded._store.path
    try:
        result = await agent.run("Create a document and snapshot its exact result.")
        snapshot = _tool_result(await agent.transcript(result.run_id), "snapshot")
    finally:
        await agent.close()

    assert provider.tampered is True
    assert len(result.artifacts) == 1
    assert snapshot.is_error is True
    assert _result_error_code(snapshot) == "artifact_snapshot_evidence_invalid"


def _tamper_result_data(block: ToolResultBlock) -> ToolResultBlock:
    output = dict(block.output)
    data = output.get("data")
    assert isinstance(data, Mapping)
    changed = dict(data)
    changed["character_count"] = 8
    output["data"] = changed
    return replace(block, output=output)


async def test_result_snapshot_rejects_schema_valid_result_data_tampering(
    tmp_path: Path,
) -> None:
    provider = _TranscriptTamperingProvider(
        _tamper_result_data,
        provider_id="mock:result-snapshot-data-tampered",
    )
    agent = await Agent.create(
        "result-snapshot-data-tampered",
        root=tmp_path,
        model=provider,
        model_profile=_profile(provider),
        id_factory=_ids(),
        workspace=workspace_for(tmp_path),
    )
    assert isinstance(agent._embedded._store, SQLiteStateStore)
    provider.state_path = agent._embedded._store.path
    try:
        result = await agent.run("Create a document and snapshot its exact result.")
        snapshot = _tool_result(await agent.transcript(result.run_id), "snapshot")
    finally:
        await agent.close()

    assert provider.tampered is True
    assert len(result.artifacts) == 1
    assert snapshot.is_error is True
    assert _result_error_code(snapshot) == "artifact_snapshot_evidence_invalid"


async def test_result_snapshot_obeys_the_existing_artifact_quota(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import daita.storage.sql_artifacts as artifact_store_module

    monkeypatch.setattr(artifact_store_module, "MAX_ARTIFACTS_PER_RUN", 1)
    provider = MockModelProvider(
        (
            _document_call(),
            _call(
                "snapshot",
                "file_write",
                {"from_result": result_ref("create")},
            ),
            _stop(),
        ),
        provider_id="mock:result-snapshot-quota",
    )
    agent = await Agent.create(
        "result-snapshot-quota",
        root=tmp_path,
        model=provider,
        model_profile=_profile(provider),
        id_factory=_ids(),
        workspace=workspace_for(tmp_path),
    )
    try:
        result = await agent.run("Create and snapshot one result.")
        snapshot = _tool_result(await agent.transcript(result.run_id), "snapshot")
    finally:
        await agent.close()

    assert len(result.artifacts) == 1
    assert snapshot.is_error is True
    assert _result_error_code(snapshot) == "artifact_quota_exceeded"


async def test_result_snapshot_cancellation_cannot_publish_a_partial_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = MockModelProvider(
        (
            _document_call(),
            _call(
                "snapshot",
                "file_write",
                {"from_result": result_ref("create")},
            ),
            _stop(),
        ),
        provider_id="mock:result-snapshot-cancelled",
    )
    agent = await Agent.create(
        "result-snapshot-cancelled",
        root=tmp_path,
        model=provider,
        model_profile=_profile(provider),
        id_factory=_ids(),
        workspace=workspace_for(tmp_path),
    )
    entered = threading.Event()
    release = threading.Event()
    store = agent._embedded._artifact_store
    original_commit = store._commit_sync

    def blocked_snapshot_commit(*args: object, **kwargs: object):
        capability_id = cast(ArtifactRef, args[1]).capability_id
        if capability_id == RESULT_SNAPSHOT_CAPABILITY_ID:
            entered.set()
            release.wait(timeout=5)
        return original_commit(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(store, "_commit_sync", blocked_snapshot_commit)
    run = asyncio.create_task(agent.run("Create and snapshot one result."))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        run.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await run
        refs = await store.list_refs()
        assert len(refs) == 1
        assert refs[0].capability_id == FILE_WRITE_CAPABILITY_ID
        assert not tuple(store.staging.iterdir())
    finally:
        release.set()
        await agent.close()


def test_file_edit_names_its_read_instead_of_copying_a_binding() -> None:
    declarations = artifact_capability_declarations(include_local_edit=True)
    view = next(
        item for item in declarations.tool_views if item.name == FILE_EDIT_TOOL_NAME
    )
    capability = next(
        item for item in declarations.capabilities if item.id == view.capability_id
    )
    properties = capability.input_schema.get("properties")
    assert isinstance(properties, Mapping)
    assert "binding" not in properties
    assert {"result_ref", "path"} <= set(properties)
    assert capability.result_ref_arguments == ("result_ref",)


async def test_context_does_not_create_artifacts_for_ordinary_analysis_or_reads(
    tmp_path: Path,
) -> None:
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    provider = MockModelProvider((_stop("analysis"),), provider_id="mock:no-artifact")
    agent = await Agent.create(
        "no-artifact",
        root=tmp_path,
        model=provider,
        model_profile=_profile(provider),
        downloads_directory=downloads,
        workspace=workspace_for(tmp_path),
    )
    try:
        result = await agent.run("Summarize the approach in chat.")
        assert result.artifacts == ()
        assert result.artifact_deliveries == ()
        assert not tuple(downloads.iterdir())
    finally:
        await agent.close()


async def test_model_artifact_tools_use_exact_pinned_surface_without_classification(
    tmp_path: Path,
) -> None:
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    provider = MockModelProvider((_stop("analysis"),), provider_id="mock:model-led")
    agent = await Agent.create(
        "artifact-model-led",
        root=tmp_path,
        model=provider,
        model_profile=_profile(provider),
        downloads_directory=downloads,
        workspace=workspace_for(tmp_path),
    )
    try:
        result = await agent.run("Show my user profile.")
        assert result.artifacts == ()
        projected = {tool.name for tool in provider.requests[0].tools}
        assert {"toolbox_search", "toolbox_load"} <= projected
        assert {
            "artifact_list",
            "artifact_read",
            "artifact_create",
            "artifact_save_local",
            "artifact_set_export_location",
        }.isdisjoint(projected)
        assert not tuple(downloads.iterdir())
    finally:
        await agent.close()


class _Catalog:
    # No live session folder source.
    session_source_id: str | None = None

    async def source_routing_facts(self, agent_id, source_ids=()):
        return ()

    async def source_read_access(self, agent_id, source_ids):
        return {
            source_id: await self.readable_resource_ids(agent_id, (source_id,))
            for source_id in source_ids
        }

    async def readable_resource_ids(
        self, agent_id, source_ids=(), resource_ids=None, first=None
    ):
        return frozenset(())

    async def resource_names(self, agent_id, source_ids=()):
        return {}

    async def admitted_model_sensitivity(
        self, agent_id: str, source_ids: tuple[str, ...] = ()
    ) -> ModelSensitivity:
        del agent_id, source_ids
        return ModelSensitivity.PUBLIC

    async def source_directory(self, agent_id, source_ids):
        return await self.source_routing_facts(agent_id, source_ids)


async def test_hosted_composition_does_not_project_local_delivery_tools_or_paths() -> (
    None
):
    profile = ModelProfile(
        id="mock:hosted",
        context_window_tokens=16_000,
        max_output_tokens=1_000,
        supports_tools=True,
    )
    builder = AgentContextBuilder(_Catalog(), profile=profile)
    request = await _prepared_request(
        builder,
        RunInput(
            id="run-hosted",
            agent_id="agent-hosted",
            message="Create a file.",
            created_at=datetime.now(UTC),
        ),
        (
            CanonicalMessage(
                role=MessageRole.USER,
                content=(TextBlock("Create a file."),),
            ),
        ),
        (),
        step=1,
    )
    assert request.tools == ()
    assert "Available local artifact destinations" not in str(request)
    assert "artifact_save_local" not in str(request)
