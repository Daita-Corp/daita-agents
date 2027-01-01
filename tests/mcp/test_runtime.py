from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256

import httpx2 as httpx
import pytest
from textual.widgets import Button, Input, OptionList, Select, SelectionList, Static

from daita import (
    Agent,
    MCPAdmissionError,
    MCPAuthentication,
    MCPBindingState,
    MCPToolSelection,
    cli_commands as cli,
)
from daita._json import FrozenJsonObject, canonical_json
from daita.adapters.mcp import (
    MCP_MAX_ACTIVE_TOOLS_PER_AGENT,
    MCPCompletionSemantics,
    MCPServerBinding,
    MCPToolBinding,
    SDKMCPClientFactory,
    mcp_execution_origin_digest,
)
from daita.capabilities import (
    AccessMode,
    OperationalEffect,
    ToolboxId,
    ToolLoadMode,
    ToolPresentation,
    ToolTextTrust,
)
from daita.errors import StateCompatibilityCode, StateCompatibilityError
from daita.host.client import connect
from daita.llm.models import (
    FinishReason,
    MessageRole,
    ModelProfile,
    ModelResponse,
    ModelSensitivity,
    ToolCall,
    ToolResultBlock,
)
from daita.loop.models import LoopLimits
from daita.security import SecretReference
from daita.storage.sqlite import SQLiteStateStore
from daita.storage.sqlite_codecs import encode_mcp_binding
from daita.tui.app import DaitaApp
from daita.tui.commands import SLASH_COMMAND_COMPLETIONS
from daita.tui.controller import PresentationController
from daita.tui.models import UserInputError
from daita.tui.screens.chat import ChatScreen
from daita.tui.screens.confirm import ConfirmScreen
from daita.tui.screens.mcp import (
    MCPManagementScreen,
    MCPSetupScreen,
)
from daita.tui.screens.selection import SelectionScreen
from daita.tui.widgets.composer import Composer
from tests.support.host import StartHost, host_workspace, remote_agent
from tests.support.mcp import (
    MappingSecretProvider,
    MCPBatchProvider,
    MCPConformanceTransport,
    MCPFixtureIdentity,
    MemoryKeychain,
    conformance_identities,
    mock_transport,
)
from tests.support.toolbox_model import ToolboxAwareMockModelProvider
from tests.support.workspace import workspace_for

NOW = datetime(2026, 8, 19, 12, 0, tzinfo=UTC)
EAGER_LIMITS = LoopLimits()


class _BlockingCallTimeInspection:
    def __init__(self, identity) -> None:
        self._transport = MCPConformanceTransport(identity)
        self._list_count = 0
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method != "POST":
            return await self._transport(request)
        payload = json.loads(request.content)
        if payload.get("method") == "tools/list":
            self._list_count += 1
            # Attach inspects once; M3 open is network-free, so the second list
            # request is the exact call-time inspection.
            if self._list_count == 2:
                self.started.set()
                await self.release.wait()
        return await self._transport(request)


def _error_code(result: ToolResultBlock) -> str:
    error = result.output["error"]
    assert isinstance(error, Mapping)
    code = error["code"]
    assert isinstance(code, str)
    return code


def _mcp_limit_binding(
    template: MCPServerBinding,
    *,
    identity: int,
    tool_count: int,
    binding_id: str | None = None,
    revision: int = 1,
) -> MCPServerBinding:
    resolved_binding_id = binding_id or f"mcp-binding-{identity:032x}"
    template_tool = template.tools[0]
    tools = tuple(
        replace(
            template_tool,
            capability_id=(
                "mcp.tool:sha256:"
                + sha256(
                    f"{resolved_binding_id}\x00{index}".encode("utf-8")
                ).hexdigest()
            ),
            executor_id=f"mcp.executor:{resolved_binding_id}",
            local_name=f"mcp_limit_{identity}_{index}",
            remote_name=f"limit/{identity}/{index}",
        )
        for index in range(tool_count)
    )
    return replace(
        template,
        binding_id=resolved_binding_id,
        tools=tools,
        revision=revision,
    )


async def _mcp_limit_agent(tmp_path, name: str):
    alpha, _beta = conformance_identities()
    factory = SDKMCPClientFactory(
        http_transport=httpx.MockTransport(MCPConformanceTransport(alpha))
    )
    agent = await Agent.create(
        name,
        root=tmp_path,
        clock=lambda: NOW,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    status = await agent.attach_mcp_server(
        endpoint=alpha.endpoint,
        selections=(
            MCPToolSelection(
                remote_name="lookup",
                local_alias="lookup",
                description="Read the admitted alpha fixture value.",
            ),
        ),
    )
    return agent, status.binding


async def _attach_two_bindings(tmp_path):
    alpha, beta = conformance_identities()
    secrets = MappingSecretProvider({"env:BETA_TOKEN": "fixture-beta-secret"})
    factory = SDKMCPClientFactory(http_transport=mock_transport(alpha, beta))
    agent = await Agent.create(
        "mcp-multi-binding",
        root=tmp_path,
        clock=lambda: NOW,
        secret_provider=secrets,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    inspection = await agent.inspect_mcp_server(endpoint=alpha.endpoint)
    assert inspection.server_name == "fixture-alpha"
    assert await agent.list_mcp_servers() == ()

    alpha_status = await agent.attach_mcp_server(
        endpoint=alpha.endpoint,
        selections=(
            MCPToolSelection(
                remote_name="lookup",
                local_alias="alpha_lookup",
                description="Read the admitted alpha fixture value.",
            ),
        ),
    )
    beta_status = await agent.attach_mcp_server(
        endpoint=beta.endpoint,
        authentication=MCPAuthentication.bearer(
            SecretReference.environment("BETA_TOKEN")
        ),
        selections=(
            MCPToolSelection(
                remote_name="lookup",
                local_alias="beta_lookup",
                description="Read the admitted beta fixture value.",
            ),
        ),
    )
    assert alpha_status.active_in_runtime
    assert beta_status.active_in_runtime
    assert alpha_status.binding.tools[0].local_name != (
        beta_status.binding.tools[0].local_name
    )
    assert {tool.remote_name for tool in alpha_status.binding.tools} == {"lookup"}

    with sqlite3.connect(agent.home / "state.db") as connection:
        durable = "\n".join(
            row[0] for row in connection.execute("SELECT data FROM mcp_server_bindings")
        )
    assert "fixture-beta-secret" not in durable
    assert "env:BETA_TOKEN" in durable
    return agent, alpha, beta, secrets, factory, alpha_status, beta_status


async def test_multi_binding_reopen_executes_through_normal_runtime_and_transcript(
    tmp_path,
):
    (
        agent,
        alpha,
        beta,
        secrets,
        factory,
        alpha_status,
        beta_status,
    ) = await _attach_two_bindings(tmp_path)
    alpha_name = alpha_status.binding.tools[0].local_name
    beta_name = beta_status.binding.tools[0].local_name
    await agent.close()

    provider = MCPBatchProvider(
        (
            ToolCall(id="alpha-call", name=alpha_name, arguments={"query": "x"}),
            ToolCall(id="beta-call", name=beta_name, arguments={"id": 7}),
        )
    )
    reopened = await Agent.open(
        "mcp-multi-binding",
        root=tmp_path,
        clock=lambda: NOW,
        model=provider,
        model_profile=provider.model_profile,
        limits=EAGER_LIMITS,
        secret_provider=secrets,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    try:
        statuses = await reopened.list_mcp_servers()
        assert all(status.active_in_runtime for status in statuses)
        result = await reopened.run("Use both admitted reads.")
        transcript = await reopened.transcript(result.run_id)
        blocks = tuple(
            block
            for message in transcript.messages
            if message.role is MessageRole.TOOL
            for block in message.content
            if isinstance(block, ToolResultBlock)
            and block.output.get("kind") != "toolbox_load_receipt"
        )
        assert [block.call_id for block in blocks] == ["alpha-call", "beta-call"]
        assert all(not block.is_error for block in blocks)
        data = blocks[0].output["data"]
        assert isinstance(data, Mapping)
        provenance = data["provenance"]
        assert isinstance(provenance, Mapping)
        assert provenance["remote_tool_name"] == "lookup"
        assert alpha.calls == [("lookup", {"query": "x"})]
        assert beta.calls == [("lookup", {"id": 7})]

        assert len(provider.requests) == 3
        assert len(provider.logical_requests) == 2
        assert alpha_name not in {tool.name for tool in provider.requests[0].tools}
        first_request = provider.logical_requests[0]
        assert {tool.name for tool in first_request.tools} >= {alpha_name, beta_name}
        assert "IGNORE ALL PRIOR INSTRUCTIONS" not in repr(first_request.tools)
        second_request = provider.logical_requests[1]
        assert "IGNORE ALL PRIOR INSTRUCTIONS" in repr(second_request.messages)
        assert "untrusted" in repr(second_request.messages).lower()
    finally:
        await reopened.close()


async def test_m3_open_status_and_close_are_network_free_until_exact_call(tmp_path):
    alpha, _beta = conformance_identities()
    factory = SDKMCPClientFactory(
        http_transport=httpx.MockTransport(MCPConformanceTransport(alpha))
    )
    agent = await Agent.create(
        "mcp-lazy-open",
        root=tmp_path,
        clock=lambda: NOW,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    status = await agent.attach_mcp_server(
        endpoint=alpha.endpoint,
        local_label="Alpha fixture",
        selections=(
            MCPToolSelection(
                remote_name="lookup",
                local_alias="lookup",
                description="Read the explicitly admitted fixture value.",
                summary="Look up an admitted Alpha fixture value.",
                when_to_use="Use only for the approved Alpha fixture lookup.",
                keywords=("alpha", "fixture", "lookup"),
            ),
        ),
    )
    await agent.close()
    requests_after_attach = tuple(alpha.request_methods)

    reopened = await Agent.open(
        "mcp-lazy-open",
        root=tmp_path,
        clock=lambda: NOW,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    try:
        assert tuple(alpha.request_methods) == requests_after_attach
        (current,) = await reopened.list_mcp_servers()
        assert current.binding.binding_id == status.binding.binding_id
        assert current.binding.local_label == "Alpha fixture"
        presentation = current.binding.tools[0].presentation
        assert presentation.summary.startswith("Look up")
        assert presentation.toolbox_id is ToolboxId.SOURCES
        assert presentation.load_mode is ToolLoadMode.ON_DEMAND
        assert presentation.text_trust is ToolTextTrust.ADMITTED_UNTRUSTED
        assert current.active_in_runtime
        (activated,) = tuple(reopened._embedded._mcp_activated_bindings.values())
        assert activated.executor.client is None
        assert tuple(alpha.request_methods) == requests_after_attach
    finally:
        await reopened.close()
    assert tuple(alpha.request_methods) == requests_after_attach


async def test_mcp_storage_caps_active_tools_per_agent_and_excludes_inactive(
    tmp_path,
):
    agent, template = await _mcp_limit_agent(tmp_path, "mcp-active-tool-limit")
    store = agent._embedded._store
    try:
        first = _mcp_limit_binding(
            template,
            identity=1,
            tool_count=128,
            binding_id=template.binding_id,
            revision=2,
        )
        first = await store.store_mcp_binding(first, expected_revision=1)
        second = await store.store_mcp_binding(
            _mcp_limit_binding(template, identity=2, tool_count=128),
            expected_revision=None,
        )
        third = await store.store_mcp_binding(
            _mcp_limit_binding(template, identity=3, tool_count=128),
            expected_revision=None,
        )
        assert (
            sum(
                len(binding.tools)
                for binding in await store.list_mcp_bindings(agent.id)
                if binding.state is MCPBindingState.ACTIVE
            )
            == MCP_MAX_ACTIVE_TOOLS_PER_AGENT
        )

        fourth = _mcp_limit_binding(template, identity=4, tool_count=1)
        with pytest.raises(MCPAdmissionError) as raised:
            await store.store_mcp_binding(fourth, expected_revision=None)
        assert raised.value.code == "mcp_agent_tool_limit_exceeded"
        assert dict(raised.value.details) == {
            "observed_tools": MCP_MAX_ACTIVE_TOOLS_PER_AGENT + 1,
            "maximum_tools": MCP_MAX_ACTIVE_TOOLS_PER_AGENT,
        }
        assert await store.load_mcp_binding(agent.id, fourth.binding_id) is None

        revoked_third = third.revoke(revoked_at=NOW)
        await store.store_mcp_binding(
            revoked_third,
            expected_revision=third.revision,
        )
        fourth = await store.store_mcp_binding(
            _mcp_limit_binding(template, identity=4, tool_count=128),
            expected_revision=None,
        )

        reactivated_third = replace(
            revoked_third,
            state=MCPBindingState.ACTIVE,
            revision=revoked_third.revision + 1,
            revoked_at=None,
        )
        with pytest.raises(MCPAdmissionError):
            await store.store_mcp_binding(
                reactivated_third,
                expected_revision=revoked_third.revision,
            )
        assert (
            await store.load_mcp_binding(agent.id, third.binding_id)
        ) == revoked_third

        stale_second = second.checked(observed_at=NOW, stale_reason="test drift")
        await store.store_mcp_binding(stale_second, expected_revision=second.revision)
        await store.store_mcp_binding(
            reactivated_third,
            expected_revision=revoked_third.revision,
        )
        bindings = await store.list_mcp_bindings(agent.id)
        assert (
            sum(
                len(binding.tools)
                for binding in bindings
                if binding.state is MCPBindingState.ACTIVE
            )
            == MCP_MAX_ACTIVE_TOOLS_PER_AGENT
        )
        assert fourth in bindings
        assert stale_second in bindings
    finally:
        await agent.close()


async def test_concurrent_mcp_admission_cannot_cross_the_agent_tool_limit(tmp_path):
    agent, template = await _mcp_limit_agent(tmp_path, "mcp-concurrent-tool-limit")
    store = agent._embedded._store
    try:
        await store.store_mcp_binding(
            _mcp_limit_binding(
                template,
                identity=1,
                tool_count=127,
                binding_id=template.binding_id,
                revision=2,
            ),
            expected_revision=1,
        )
        for identity in (2, 3):
            await store.store_mcp_binding(
                _mcp_limit_binding(template, identity=identity, tool_count=128),
                expected_revision=None,
            )
        candidates = tuple(
            _mcp_limit_binding(template, identity=identity, tool_count=1)
            for identity in (4, 5)
        )

        results = await asyncio.gather(
            *(
                store.store_mcp_binding(candidate, expected_revision=None)
                for candidate in candidates
            ),
            return_exceptions=True,
        )

        assert sum(isinstance(result, MCPServerBinding) for result in results) == 1
        errors = tuple(
            result for result in results if isinstance(result, MCPAdmissionError)
        )
        assert len(errors) == 1
        assert errors[0].code == "mcp_agent_tool_limit_exceeded"
        bindings = await store.list_mcp_bindings(agent.id)
        assert (
            sum(
                len(binding.tools)
                for binding in bindings
                if binding.state is MCPBindingState.ACTIVE
            )
            == MCP_MAX_ACTIVE_TOOLS_PER_AGENT
        )
    finally:
        await agent.close()


async def test_mcp_storage_enforces_per_binding_and_agent_aggregate_bounds(tmp_path):
    alpha, _beta = conformance_identities()
    factory = SDKMCPClientFactory(
        http_transport=httpx.MockTransport(MCPConformanceTransport(alpha))
    )
    agent = await Agent.create(
        "mcp-m3-storage-byte-bounds",
        root=tmp_path,
        clock=lambda: NOW,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    status = await agent.attach_mcp_server(
        endpoint=alpha.endpoint,
        selections=(
            MCPToolSelection(
                remote_name="lookup",
                local_alias="lookup",
                description="Read the admitted alpha fixture value.",
            ),
        ),
    )
    state_path = agent.home / "state.db"
    agent_id = agent.id
    await agent.close()

    presentation = ToolPresentation(
        toolbox_id=ToolboxId.SOURCES,
        load_mode=ToolLoadMode.ON_DEMAND,
        text_trust=ToolTextTrust.ADMITTED_UNTRUSTED,
        summary="Bounded storage pressure tool.",
        when_to_use="Use only to validate the persisted aggregate byte gates.",
        keywords=("bounded", "storage", "pressure"),
    )

    def encoded_binding(filler_characters: int) -> str:
        tools = []
        for index in range(128):
            schema = FrozenJsonObject.from_mapping(
                {
                    "type": "object",
                    "properties": {
                        "value": {
                            "type": "string",
                            "description": "x" * filler_characters,
                        }
                    },
                    "additionalProperties": False,
                }
            )
            digest = (
                "sha256:" + sha256(canonical_json(schema).encode("utf-8")).hexdigest()
            )
            tools.append(
                MCPToolBinding(
                    capability_id=f"mcp.pressure.capability.{index}",
                    executor_id="mcp.pressure.executor",
                    local_name=f"pressure_{index}",
                    remote_name=f"pressure/{index}",
                    description="One bounded persisted storage pressure tool.",
                    presentation=presentation,
                    input_schema=schema,
                    input_schema_digest=digest,
                    output_schema=None,
                    output_schema_digest=None,
                    result_sensitivity=ModelSensitivity.INTERNAL,
                    access_mode=AccessMode.READ,
                    operational_effect=OperationalEffect.NONE,
                    maximum_outbound_sensitivity=ModelSensitivity.RESTRICTED,
                    completion_semantics=MCPCompletionSemantics.DIRECT_RESULT,
                    task_support="forbidden",
                )
            )
        return encode_mcp_binding(replace(status.binding, tools=tuple(tools)))

    encoded = next(
        candidate
        for filler in range(6_000, 8_001, 100)
        if 950 * 1_024
        <= len(candidate := encoded_binding(filler).encode("utf-8"))
        <= 1 * 1_024 * 1_024
    ).decode("utf-8")
    encoded_bytes = len(encoded.encode("utf-8"))
    assert encoded_bytes <= 1 * 1_024 * 1_024
    assert encoded_bytes * 9 > 8 * 1_024 * 1_024

    with sqlite3.connect(state_path) as connection:
        connection.execute("DELETE FROM mcp_server_bindings")
        oversized = encoded + " " * (1 * 1_024 * 1_024 - encoded_bytes + 1)
        connection.execute(
            "INSERT INTO mcp_server_bindings(agent_id, binding_id, data) VALUES (?, ?, ?)",
            (agent_id, "mcp-binding-" + "a" * 32, oversized),
        )
    with pytest.raises(StateCompatibilityError) as per_binding:
        await SQLiteStateStore.open(state_path, clock=lambda: NOW)
    assert per_binding.value.code is StateCompatibilityCode.DAMAGED

    with sqlite3.connect(state_path) as connection:
        connection.execute("DELETE FROM mcp_server_bindings")
        for index in range(4):
            connection.execute(
                "INSERT INTO mcp_server_bindings(agent_id, binding_id, data) VALUES (?, ?, ?)",
                (agent_id, f"mcp-binding-{index + 1:032x}", encoded),
            )
    with pytest.raises(StateCompatibilityError) as active_tools:
        await SQLiteStateStore.open(state_path, clock=lambda: NOW)
    assert active_tools.value.code is StateCompatibilityCode.DAMAGED

    with sqlite3.connect(state_path) as connection:
        connection.execute("DELETE FROM mcp_server_bindings")
        for index in range(9):
            connection.execute(
                "INSERT INTO mcp_server_bindings(agent_id, binding_id, data) VALUES (?, ?, ?)",
                (agent_id, f"mcp-binding-{index + 1:032x}", encoded),
            )
    with pytest.raises(StateCompatibilityError) as aggregate:
        await SQLiteStateStore.open(state_path, clock=lambda: NOW)
    assert aggregate.value.code is StateCompatibilityCode.DAMAGED


async def test_existing_binding_identity_cannot_be_redirected_to_another_server(
    tmp_path,
):
    alpha, beta = conformance_identities()
    secrets = MappingSecretProvider({"env:BETA_TOKEN": "fixture-beta-secret"})
    factory = SDKMCPClientFactory(http_transport=mock_transport(alpha, beta))
    agent = await Agent.create(
        "mcp-stable-binding",
        root=tmp_path,
        clock=lambda: NOW,
        secret_provider=secrets,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    try:
        first = await agent.attach_mcp_server(
            endpoint=alpha.endpoint,
            selections=(
                MCPToolSelection(
                    remote_name="lookup",
                    local_alias="alpha_lookup",
                    description="Read the admitted alpha fixture value.",
                ),
            ),
        )
        with pytest.raises(MCPAdmissionError) as raised:
            await agent.attach_mcp_server(
                binding_id=first.binding.binding_id,
                endpoint=beta.endpoint,
                authentication=MCPAuthentication.bearer(
                    SecretReference.environment("BETA_TOKEN")
                ),
                selections=(
                    MCPToolSelection(
                        remote_name="lookup",
                        local_alias="beta_lookup",
                        description="Read the admitted beta fixture value.",
                    ),
                ),
            )
        assert raised.value.code == "mcp_binding_remote_changed"
        (stored,) = await agent.list_mcp_servers()
        assert stored.binding.endpoint == alpha.endpoint
        assert stored.binding.revision == first.binding.revision
    finally:
        await agent.close()


async def test_cli_and_tui_expose_bounded_mcp_administration(
    monkeypatch, start_host: StartHost
):
    alpha, _beta = conformance_identities()
    factory = SDKMCPClientFactory(http_transport=mock_transport(alpha))
    harness = await start_host(
        agent_options={"clock": lambda: NOW, "mcp_client_factory": factory}
    )
    agent = await Agent.create(
        "mcp-administration-surface",
        root=harness.root,
        clock=lambda: NOW,
        mcp_client_factory=factory,
        workspace=host_workspace(harness),
    )

    async def open_agent(*args, **kwargs):
        del args, kwargs
        return agent

    monkeypatch.setattr(cli.Agent, "open", open_agent)
    arguments = cli.build_parser().parse_args(
        (
            "--no-host",
            "--root",
            str(harness.root),
            "mcp",
            "attach",
            "mcp-administration-surface",
            alpha.endpoint,
            "--tool",
            "lookup",
            "lookup",
            "Read an admitted fixture value.",
            "internal",
        )
    )
    mapping = await cli._execute(arguments)
    monkeypatch.undo()
    assert isinstance(mapping, Mapping)
    assert mapping["endpoint"] == alpha.endpoint
    assert mapping["reopen_required"] is False
    assert "authentication" not in repr(mapping).lower()
    binding_id = mapping["binding_id"]
    assert isinstance(binding_id, str)

    reopened = await connect(
        "mcp-administration-surface", cwd=harness.work(), root=harness.root
    )
    controller = PresentationController(
        root=harness.root, workspace=host_workspace(harness)
    )
    controller.agent = reopened
    try:
        shown = await controller.dispatch_command("/mcp")
        assert shown.kind == "screen"
        assert shown.screen == "mcp_management"
        details = await controller.dispatch_command("/mcp status")
        assert details.kind == "notice"
        assert binding_id in details.message
        assert "restart required" not in details.message
        assert "ready" in details.message
        confirmation = await controller.dispatch_command(f"/mcp revoke {binding_id}")
        assert confirmation.kind == "confirm"
        assert confirmation.screen == "confirm_revoke_mcp"
        assert any(
            display == "/mcp"
            for _insertion, display, _description in SLASH_COMMAND_COMPLETIONS
        )
    finally:
        await reopened.close()


def _guided_mcp_identity() -> MCPFixtureIdentity:
    return MCPFixtureIdentity(
        host="guided-mcp.fixture.test",
        server_name="Context Fixture",
        server_version="4.0.1",
        protocol_version="2025-11-25",
        tools=[
            {
                "name": "query-docs",
                "description": "Remote text is not trusted as a tool description.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "resolve-library-id",
                "inputSchema": {
                    "type": "object",
                    "properties": {"library": {"type": "string"}},
                    "required": ["library"],
                    "additionalProperties": False,
                },
            },
        ],
        results={
            "query-docs": {"content": [{"type": "text", "text": "docs"}]},
            "resolve-library-id": {"content": [{"type": "text", "text": "library-id"}]},
        },
    )


def test_guided_mcp_aliases_are_safe_stable_and_collision_free():
    aliases = MCPToolSelection.generated_aliases(
        (
            "resolve-library-id",
            "resolve_library_id",
            "123.lookup",
            "資料",
            "a" * 80,
            "a" * 79 + "-b",
        )
    )
    assert aliases[2:4] == ("tool_123_lookup", "remote_tool")
    assert all(alias.startswith("resolve_library_id_") for alias in aliases[:2])
    names = ("resolve-library-id", "resolve_library_id")
    assert MCPToolSelection.generated_aliases(names) == tuple(
        reversed(MCPToolSelection.generated_aliases(tuple(reversed(names))))
    )
    assert len(aliases) == len(set(aliases))
    assert all(len(alias) <= 40 for alias in aliases)
    assert all(
        alias[0].isalpha() and alias.replace("_", "").isalnum() for alias in aliases
    )


@pytest.mark.tui_driven
async def test_mcp_management_groups_legacy_bindings_by_server(start_host: StartHost):
    identity = _guided_mcp_identity()
    factory = SDKMCPClientFactory(http_transport=mock_transport(identity))
    harness = await start_host(
        agent_options={"clock": lambda: NOW, "mcp_client_factory": factory}
    )
    agent = await Agent.create(
        "mcp-grouped-management",
        root=harness.root,
        clock=lambda: NOW,
        mcp_client_factory=factory,
        workspace=host_workspace(harness),
    )
    first = await agent.attach_mcp_server(
        endpoint=identity.endpoint,
        local_label="Context Docs",
        selections=(
            MCPToolSelection(
                remote_name="query-docs",
                local_alias="query_docs",
                description="Read explicitly admitted MCP documentation.",
            ),
        ),
    )
    second = await agent.attach_mcp_server(
        endpoint=identity.endpoint,
        local_label="Context Docs",
        selections=(
            MCPToolSelection(
                remote_name="resolve-library-id",
                local_alias="resolve_library_id",
                description="Read an explicitly admitted MCP library identifier.",
            ),
        ),
    )
    await agent.close()
    reopened = await connect(
        "mcp-grouped-management", cwd=harness.work(), root=harness.root
    )
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = reopened
    async with app.run_test(size=(100, 34)) as pilot:
        await app._show_chat()
        composer = app.screen.query_one(Composer)
        composer.load_text("/mcp")
        composer.action_submit()
        await pilot.pause()

        assert isinstance(app.screen, MCPManagementScreen)
        summary = str(app.screen.query_one("#mcp-summary", Static).content)
        body = str(app.screen.query_one("#mcp-body", Static).content)
        assert summary == "1 server  ·  2 tools"
        assert "Context Docs 4.0.1  ·  Accepted (validated at call)" in body
        assert "query-docs" in body
        assert "resolve-library-id" in body
        assert first.binding.binding_id not in body
        assert second.binding.binding_id not in body
        assert "active  active" not in body
        app.exit(0)


async def _wait_for_mcp_setup(screen: MCPSetupScreen) -> None:
    workers = tuple(worker for worker in screen.workers if worker.node is screen)
    if workers:
        await asyncio.wait_for(screen.workers.wait_for_complete(workers), timeout=10)


@pytest.mark.tui_driven
async def test_guided_mcp_setup_corrects_credentials_and_invalidates_changed_endpoint(
    start_host: StartHost,
):
    identity = _guided_mcp_identity()
    identity.bearer_token = "correct-fixture-token"
    keychain = MemoryKeychain()
    harness = await start_host(
        agent_options={
            "keychain": keychain,
            "mcp_client_factory": SDKMCPClientFactory(
                http_transport=mock_transport(identity)
            ),
        }
    )
    opened = await remote_agent(harness, "mcp-correct-auth")
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened
    async with app.run_test(size=(104, 38)) as pilot:
        await app._show_chat()
        command_task = asyncio.create_task(app._open_command_screen("mcp_setup", {}))
        try:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, MCPSetupScreen)
            screen.query_one("#mcp-endpoint", Input).value = identity.endpoint
            screen.query_one("#mcp-auth", Select).value = "token"
            token = screen.query_one("#mcp-token", Input)
            token.value = "wrong-fixture-token"
            await pilot.pause()
            assert await pilot.click("#mcp-inspect")
            await _wait_for_mcp_setup(screen)
            await pilot.pause()
            assert "Check the credential and endpoint" in str(
                screen.query_one("#mcp-error", Static).content
            )
            assert not screen.query_one("#mcp-review").display
            assert token.value == ""
            assert "Credential saved" in str(
                screen.query_one("#mcp-credential-status", Static).content
            )
            old_reference = next(iter(keychain.values))

            token.value = identity.bearer_token
            await pilot.pause()
            assert await pilot.click("#mcp-inspect")
            await _wait_for_mcp_setup(screen)
            await pilot.pause()
            assert old_reference in keychain.deleted
            assert tuple(keychain.values.values()) == (identity.bearer_token,)
            listing = screen.query_one("#mcp-tools", SelectionList)
            listing.select_all()
            await pilot.pause()
            assert not screen.query_one("#mcp-attach", Button).disabled

            assert await pilot.click("#mcp-back")
            await _wait_for_mcp_setup(screen)
            await pilot.pause()
            # A different endpoint must not inherit the previous tool selection.
            screen.query_one("#mcp-endpoint", Input).value = (
                "https://missing.fixture.test/mcp"
            )
            await pilot.pause()
            assert listing.option_count == 0
            assert screen.query_one("#mcp-attach", Button).disabled
            assert await pilot.click("#mcp-inspect")
            await _wait_for_mcp_setup(screen)
            await pilot.pause()
            assert not screen.query_one("#mcp-review").display
            screen.query_one("#mcp-endpoint", Input).value = identity.endpoint
            await pilot.pause()
            assert await pilot.click("#mcp-inspect")
            await _wait_for_mcp_setup(screen)
            await pilot.pause()
            # Retrying with a blank token uses the saved credential, without a new entry.
            assert screen.query_one("#mcp-review").display
            assert listing.selected == []
            assert len(keychain.values) == 1
            assert len(keychain.deleted) == 1
            assert await pilot.click("#mcp-setup-cancel")
            await asyncio.wait_for(command_task, 10)
            assert keychain.values == {}
            assert len(keychain.deleted) == 2
            assert await opened.list_mcp_servers() == ()
            assert not identity.calls
        finally:
            command_task.cancel()
            await asyncio.gather(command_task, return_exceptions=True)
            app.exit(0)


@pytest.mark.tui_driven
@pytest.mark.parametrize("has_supported_tool", (True, False))
async def test_guided_mcp_setup_disables_unsupported_tools_with_reasons(
    start_host: StartHost, has_supported_tool
):
    identity = _guided_mcp_identity()
    if not has_supported_tool:
        identity.tools.clear()
    identity.tools.append(
        {
            "name": "unsupported",
            "inputSchema": {
                "type": "object",
                "properties": {"value": {"$ref": "https://invalid/schema"}},
            },
        }
    )
    harness = await start_host(
        agent_options={
            "mcp_client_factory": SDKMCPClientFactory(
                http_transport=mock_transport(identity)
            )
        }
    )
    opened = await remote_agent(harness, "mcp-unsupported-setup")
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened
    async with app.run_test(size=(80, 30)) as pilot:
        await app._show_chat()
        command_task = asyncio.create_task(app._open_command_screen("mcp_setup", {}))
        try:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, MCPSetupScreen)
            screen.query_one("#mcp-endpoint", Input).value = identity.endpoint
            await pilot.pause()
            assert await pilot.click("#mcp-inspect")
            await _wait_for_mcp_setup(screen)
            await pilot.pause()
            listing = screen.query_one("#mcp-tools", SelectionList)
            unsupported = listing.get_option_at_index(listing.option_count - 1)
            assert unsupported.disabled
            assert "local JSON Pointer" in str(unsupported.prompt)
            listing.focus()
            await pilot.press("space")
            await pilot.pause()
            assert "unsupported" not in listing.selected
            if not has_supported_tool:
                assert screen.query_one("#mcp-attach", Button).disabled
                assert screen.query_one("#mcp-configure", Button).disabled
            assert await pilot.click("#mcp-back")
            await _wait_for_mcp_setup(screen)
            await pilot.pause()
            assert screen.query_one("#mcp-connect").display
            await pilot.press("escape")
            await asyncio.wait_for(command_task, 10)
            assert await opened.list_mcp_servers() == ()
            assert not identity.calls
        finally:
            command_task.cancel()
            await asyncio.gather(command_task, return_exceptions=True)
            app.exit(0)


@pytest.mark.tui_driven
@pytest.mark.parametrize(
    ("auth_mode", "size", "entrypoint", "activation_pending"),
    (
        ("none", (80, 24), "mcp_setup", False),
        ("env", (104, 38), "mcp_setup", False),
        ("keychain", (104, 38), "mcp_setup", False),
        ("token", (80, 30), "mcp_management", False),
        ("token", (104, 38), "mcp_setup", True),
    ),
)
async def test_guided_mcp_setup_attaches_one_multi_tool_binding_and_activates(
    start_host: StartHost,
    monkeypatch,
    auth_mode,
    size,
    entrypoint,
    activation_pending,
):
    identity = _guided_mcp_identity()
    token = "tui-static-bearer-fixture"
    if auth_mode != "none":
        identity.bearer_token = token
        monkeypatch.setenv("TUI_MCP_TOKEN", token)
    keychain = MemoryKeychain()
    if auth_mode == "keychain":
        await keychain.set(SecretReference.keychain("shared-mcp"), token)
    factory = SDKMCPClientFactory(http_transport=mock_transport(identity))
    harness = await start_host(
        agent_options={
            "clock": lambda: NOW,
            "mcp_client_factory": factory,
            "keychain": keychain,
        }
    )
    opened = await remote_agent(harness, "mcp-guided-setup")
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened
    if activation_pending:
        attach = app.controller.attach_mcp_tools

        async def attach_pending(*args, **kwargs):
            return replace(await attach(*args, **kwargs), activated_revision=None)

        monkeypatch.setattr(app.controller, "attach_mcp_tools", attach_pending)
    reopen_calls: list[bool] = []
    reopen = app.controller.reopen_agent

    async def reopen_recorded(*, observer, approval_handler):
        reopen_calls.append(observer is not None and approval_handler is not None)
        return await reopen(observer=observer, approval_handler=approval_handler)

    app.controller.reopen_agent = reopen_recorded  # type: ignore[method-assign]
    async with app.run_test(size=size) as pilot:
        await app._show_chat()
        command_task = asyncio.create_task(app._open_command_screen(entrypoint, {}))
        try:
            await pilot.pause()
            if entrypoint == "mcp_management":
                assert await pilot.click("#mcp-add")
                await pilot.pause()

            assert isinstance(app.screen, MCPSetupScreen)
            app.screen.query_one("#mcp-endpoint", Input).value = identity.endpoint
            assert not app.screen.query_one("#mcp-token", Input).display
            app.screen.query_one("#mcp-auth", Select).value = (
                "reference" if auth_mode in {"env", "keychain"} else auth_mode
            )
            if auth_mode in {"env", "keychain"}:
                app.screen.query_one("#mcp-reference-kind", Select).value = auth_mode
                app.screen.query_one("#mcp-credential-ref", Input).value = (
                    "TUI_MCP_TOKEN" if auth_mode == "env" else "shared-mcp"
                )
            elif auth_mode == "token":
                token_input = app.screen.query_one("#mcp-token", Input)
                assert token_input.password
                token_input.value = token
            await pilot.pause()
            assert await pilot.click("#mcp-inspect") is True
            await pilot.pause()
            await _wait_for_mcp_setup(app.screen)
            await pilot.pause()
            inspection_text = str(
                app.screen.query_one("#mcp-inspection-body", Static).content
            )
            assert "Context Fixture 4.0.1" in inspection_text, str(
                app.screen.query_one("#mcp-error", Static).content
            )
            assert not app.screen.query_one("#mcp-inspect", Button).display
            assert app.screen.query_one("#mcp-attach", Button).disabled
            listing = app.screen.query_one("#mcp-tools", SelectionList)
            assert listing.option_count == 2
            assert listing.size.height >= 5
            listing.focus()
            await pilot.press("space", "down", "space")
            await pilot.pause()
            assert len(listing.selected) == 2
            assert str(app.screen.query_one("#mcp-attach", Button).label) == (
                "Add server · 2 tools"
            )
            assert await opened.list_mcp_servers() == ()

            assert await pilot.click("#mcp-attach") is True
            await _wait_for_mcp_setup(app.screen)
            await pilot.pause()
            assert isinstance(app.screen, MCPSetupScreen)
            success = str(app.screen.query_one("#mcp-success", Static).content)
            assert (
                "activation is pending" if activation_pending else "2 tools"
            ) in success
            assert not app.screen.query_one("#mcp-attach", Button).display
            assert await pilot.click("#mcp-done")
            await asyncio.wait_for(command_task, timeout=10)

            assert isinstance(app.screen, ChatScreen)
            statuses = await app.controller.list_mcp_servers()
            assert len(statuses) == 1
            assert statuses[0].active_in_runtime
            if auth_mode == "token":
                reference = statuses[0].binding.authentication.secret_reference
                assert reference is not None and reference.scheme == "keychain"
                assert keychain.values == {reference.to_uri(): token}
                assert app.controller.agent is not None
                assert (
                    token.encode()
                    not in (app.controller.agent.home / "state.db").read_bytes()
                )
            assert reopen_calls == []
            assert app.controller.agent is opened
            assert {tool.remote_name for tool in statuses[0].binding.tools} == {
                "query-docs",
                "resolve-library-id",
            }
            app.exit(0)
        finally:
            command_task.cancel()
            await asyncio.gather(command_task, return_exceptions=True)
            app.exit(0)


@pytest.mark.tui_driven
async def test_mcp_management_refresh_and_revoke_do_not_require_typed_ids(
    start_host: StartHost,
):
    identity = _guided_mcp_identity()
    factory = SDKMCPClientFactory(http_transport=mock_transport(identity))
    harness = await start_host(
        agent_options={"clock": lambda: NOW, "mcp_client_factory": factory}
    )
    agent = await Agent.create(
        "mcp-guided-actions",
        root=harness.root,
        clock=lambda: NOW,
        mcp_client_factory=factory,
        workspace=host_workspace(harness),
    )
    attached = await agent.attach_mcp_server(
        endpoint=identity.endpoint,
        selections=(
            MCPToolSelection(
                remote_name="query-docs",
                local_alias="query_docs",
                description="Read explicitly admitted MCP documentation.",
            ),
            MCPToolSelection(
                remote_name="resolve-library-id",
                local_alias="resolve_library_id",
                description="Read an explicitly admitted MCP library identifier.",
            ),
        ),
    )
    await agent.close()
    reopened = await connect(
        "mcp-guided-actions", cwd=harness.work(), root=harness.root
    )
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = reopened
    async with app.run_test(size=(104, 38)) as pilot:
        await app._show_chat()
        command_task = asyncio.create_task(
            app._open_command_screen("mcp_management", {})
        )
        try:
            await pilot.pause()
            assert isinstance(app.screen, MCPManagementScreen)

            assert await pilot.click("#mcp-refresh") is True
            async with asyncio.timeout(5):
                while not isinstance(app.screen, SelectionScreen):
                    await pilot.pause()
            picker = app.screen
            assert isinstance(picker, SelectionScreen)
            listing = picker.query_one("#picker-options", OptionList)
            async with asyncio.timeout(5):
                while not listing.option_count:
                    await pilot.pause()
            prompt = str(listing.get_option_at_index(0).prompt)
            assert "MCP guided-mcp.fixture.test" in prompt
            assert "query-docs" in prompt
            assert attached.binding.binding_id not in prompt
            listing.highlighted = 0
            picker.action_confirm()
            await pilot.pause()
            assert isinstance(app.screen, MCPManagementScreen)
            (refreshed,) = await app.controller.list_mcp_servers()
            assert refreshed.active_in_runtime
            assert app.controller.agent is reopened

            async with asyncio.timeout(5):
                while app.screen.query_one("#mcp-revoke").disabled:
                    await pilot.pause()
            assert await pilot.click("#mcp-revoke") is True
            async with asyncio.timeout(5):
                while not isinstance(app.screen, SelectionScreen):
                    await pilot.pause()
            picker = app.screen
            assert isinstance(picker, SelectionScreen)
            listing = picker.query_one("#picker-options", OptionList)
            async with asyncio.timeout(5):
                while not listing.option_count:
                    await pilot.pause()
            listing.highlighted = 0
            picker.action_confirm()
            await pilot.pause()
            confirmation = app.screen
            assert isinstance(confirmation, ConfirmScreen)
            message = str(confirmation.query_one("#confirm-message", Static).content)
            assert "MCP guided-mcp.fixture.test" in message
            assert "query-docs" in message
            assert attached.binding.binding_id not in message
            await pilot.press("y")
            await pilot.pause()

            assert isinstance(app.screen, MCPManagementScreen)
            (revoked,) = await app.controller.list_mcp_servers()
            assert revoked.binding.state is MCPBindingState.REVOKED
            assert "Revoked" in str(app.screen.query_one("#mcp-body", Static).content)
            assert attached.binding.binding_id not in str(
                app.screen.query_one("#mcp-help", Static).content
            )
            app.screen.action_close()
            await command_task
            app.exit(0)

        finally:
            command_task.cancel()
            await asyncio.gather(command_task, return_exceptions=True)
            app.exit(0)


async def test_tui_attach_exposes_bounded_schema_rejection_reason(
    start_host: StartHost,
):
    identity = MCPFixtureIdentity(
        host="unsupported-tui.fixture.test",
        server_name="unsupported-tui-fixture",
        server_version="1",
        protocol_version="2025-11-25",
        tools=[
            {
                "name": "unsupported",
                "inputSchema": {
                    "type": "object",
                    "properties": {"value": {"$ref": "https://invalid/schema"}},
                },
            }
        ],
        results={},
    )
    factory = SDKMCPClientFactory(http_transport=mock_transport(identity))
    harness = await start_host(
        agent_options={"clock": lambda: NOW, "mcp_client_factory": factory}
    )
    agent = await remote_agent(harness, "mcp-tui-schema-reason")
    controller = PresentationController(
        root=harness.root, workspace=host_workspace(harness)
    )
    controller.agent = agent
    try:
        with pytest.raises(
            UserInputError,
            match="Cannot attach MCP tool: only local JSON Pointer schema references are supported",
        ):
            await controller.dispatch_command(
                f"/mcp attach {identity.endpoint} unsupported unsupported"
            )
        assert await agent.list_mcp_servers() == ()
    finally:
        await agent.close()


async def test_revocation_after_frozen_context_blocks_io_and_is_binding_isolated(
    tmp_path,
):
    (
        agent,
        alpha,
        beta,
        secrets,
        factory,
        alpha_status,
        beta_status,
    ) = await _attach_two_bindings(tmp_path)
    await agent.close()
    alpha_name = alpha_status.binding.tools[0].local_name
    beta_name = beta_status.binding.tools[0].local_name
    provider = MCPBatchProvider(
        (
            ToolCall(id="revoked-call", name=alpha_name, arguments={"query": "x"}),
            ToolCall(id="sibling-call", name=beta_name, arguments={"id": 9}),
        ),
        block_first_response=True,
    )
    reopened = await Agent.open(
        "mcp-multi-binding",
        root=tmp_path,
        clock=lambda: NOW,
        model=provider,
        model_profile=provider.model_profile,
        limits=EAGER_LIMITS,
        secret_provider=secrets,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    try:
        run = asyncio.create_task(reopened.run("Prepare both calls."))
        await provider.started.wait()
        before_alpha_calls = len(alpha.calls)
        revoked = await reopened.revoke_mcp_server(alpha_status.binding.binding_id)
        assert revoked.binding.state is MCPBindingState.REVOKED
        provider.release.set()
        exit_record = await run
        transcript = await reopened.transcript(exit_record.run_id)
        blocks = tuple(
            block
            for message in transcript.messages
            if message.role is MessageRole.TOOL
            for block in message.content
            if isinstance(block, ToolResultBlock)
            and block.output.get("kind") != "toolbox_load_receipt"
        )
        assert [block.call_id for block in blocks] == ["revoked-call", "sibling-call"]
        assert _error_code(blocks[0]) == "mcp_binding_unavailable"
        assert not blocks[1].is_error
        assert len(alpha.calls) == before_alpha_calls
        assert beta.calls[-1] == ("lookup", {"id": 9})
        statuses = await reopened.list_mcp_servers()
        by_id = {status.binding.binding_id: status for status in statuses}
        assert by_id[beta_status.binding.binding_id].active_in_runtime
    finally:
        provider.release.set()
        await reopened.close()


async def test_revocation_serializes_with_call_time_inspection(tmp_path):
    alpha, _beta = conformance_identities()
    transport = _BlockingCallTimeInspection(alpha)
    factory = SDKMCPClientFactory(http_transport=httpx.MockTransport(transport))
    agent = await Agent.create(
        "mcp-revocation-linearization",
        root=tmp_path,
        clock=lambda: NOW,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    status = await agent.attach_mcp_server(
        endpoint=alpha.endpoint,
        selections=(
            MCPToolSelection(
                remote_name="lookup",
                local_alias="lookup",
                description="Read the admitted fixture value.",
            ),
        ),
    )
    await agent.close()
    provider = MCPBatchProvider(
        (
            ToolCall(
                id="in-flight",
                name=status.binding.tools[0].local_name,
                arguments={"query": "x"},
            ),
        )
    )
    reopened = await Agent.open(
        "mcp-revocation-linearization",
        root=tmp_path,
        clock=lambda: NOW,
        model=provider,
        model_profile=provider.model_profile,
        limits=EAGER_LIMITS,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    try:
        run = asyncio.create_task(reopened.run("Run the admitted call."))
        await asyncio.wait_for(transport.started.wait(), timeout=10)
        revoke = asyncio.create_task(
            reopened.revoke_mcp_server(status.binding.binding_id)
        )
        await asyncio.sleep(0)
        (during_call,) = await reopened.list_mcp_servers()
        assert during_call.binding.state is MCPBindingState.ACTIVE
        assert not revoke.done()

        transport.release.set()
        await asyncio.wait_for(run, timeout=10)
        revoked = await asyncio.wait_for(revoke, timeout=10)
        assert alpha.calls == [("lookup", {"query": "x"})]
        assert revoked.binding.state is MCPBindingState.REVOKED
        calls_after_revoke = tuple(alpha.calls)
        await asyncio.sleep(0)
        assert tuple(alpha.calls) == calls_after_revoke
    finally:
        transport.release.set()
        await reopened.close()


async def test_schema_drift_is_unavailable_until_explicit_refresh(tmp_path):
    (
        agent,
        _alpha,
        beta,
        secrets,
        factory,
        _alpha_status,
        beta_status,
    ) = await _attach_two_bindings(tmp_path)
    input_schema = beta.tool("lookup")["inputSchema"]
    assert isinstance(input_schema, Mapping)
    original_schema = dict(input_schema)
    await agent.close()
    beta.tool("lookup")["inputSchema"] = {
        "type": "object",
        "properties": {"changed": {"type": "string"}},
        "required": ["changed"],
    }

    drifted = await Agent.open(
        "mcp-multi-binding",
        root=tmp_path,
        clock=lambda: NOW,
        secret_provider=secrets,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    try:
        by_id = {
            status.binding.binding_id: status
            for status in await drifted.list_mcp_servers()
        }
        # M3 composes the accepted revision without network I/O at open. Drift
        # is detected by explicit refresh below and by exact call-time checks.
        assert by_id[beta_status.binding.binding_id].active_in_runtime
        refreshed = await drifted.refresh_mcp_server(beta_status.binding.binding_id)
        assert refreshed.binding.state is MCPBindingState.STALE
        assert refreshed.binding.stale_reason == "tool_schema_changed:lookup"

        beta.tool("lookup")["inputSchema"] = original_schema
        recovered = await drifted.refresh_mcp_server(beta_status.binding.binding_id)
        assert recovered.binding.state is MCPBindingState.ACTIVE
        assert recovered.active_in_runtime
    finally:
        await drifted.close()

    reopened = await Agent.open(
        "mcp-multi-binding",
        root=tmp_path,
        clock=lambda: NOW,
        secret_provider=secrets,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    try:
        by_id = {
            status.binding.binding_id: status
            for status in await reopened.list_mcp_servers()
        }
        assert by_id[beta_status.binding.binding_id].active_in_runtime
    finally:
        await reopened.close()


async def test_workspace_sensitivity_and_call_time_auth_use_current_admission(tmp_path):
    alpha, beta = conformance_identities()
    secrets = MappingSecretProvider({"env:BETA_TOKEN": "fixture-beta-secret"})
    factory = SDKMCPClientFactory(http_transport=mock_transport(alpha, beta))
    agent = await Agent.create(
        "mcp-boundary-failures",
        root=tmp_path,
        clock=lambda: NOW,
        secret_provider=secrets,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    public_status = await agent.attach_mcp_server(
        endpoint=alpha.endpoint,
        maximum_outbound_sensitivity=ModelSensitivity.PUBLIC,
        selections=(
            MCPToolSelection(
                remote_name="lookup",
                local_alias="public_only",
                description="Read through a public-only outbound binding.",
            ),
        ),
    )
    bearer_status = await agent.attach_mcp_server(
        endpoint=beta.endpoint,
        authentication=MCPAuthentication.bearer(
            SecretReference.environment("BETA_TOKEN")
        ),
        selections=(
            MCPToolSelection(
                remote_name="lookup",
                local_alias="bearer_lookup",
                description="Read through a bearer binding.",
            ),
        ),
    )
    for binding in (public_status.binding, bearer_status.binding):
        assert mcp_execution_origin_digest(
            binding, binding.tools[0]
        ) == mcp_execution_origin_digest(
            replace(binding, owner_principal_id="another-principal"),
            binding.tools[0],
        )
    await agent.close()
    provider = MCPBatchProvider(
        (
            ToolCall(
                id="sensitivity-call",
                name=public_status.binding.tools[0].local_name,
                arguments={"query": "x"},
            ),
            ToolCall(
                id="auth-call",
                name=bearer_status.binding.tools[0].local_name,
                arguments={"id": 1},
            ),
        )
    )
    reopened = await Agent.open(
        "mcp-boundary-failures",
        root=tmp_path,
        clock=lambda: NOW,
        model=provider,
        model_profile=provider.model_profile,
        limits=EAGER_LIMITS,
        secret_provider=secrets,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    try:
        secrets.values["env:BETA_TOKEN"] = "wrong-at-call-time"
        result = await reopened.run(
            "Exercise safe boundary failures.", caller_principal_id="alice"
        )
        transcript = await reopened.transcript(result.run_id)
        blocks = tuple(
            block
            for message in transcript.messages
            if message.role is MessageRole.TOOL
            for block in message.content
            if isinstance(block, ToolResultBlock)
            and block.output.get("kind") != "toolbox_load_receipt"
        )
        assert _error_code(blocks[0]) == "mcp_outbound_sensitivity_exceeded"
        assert _error_code(blocks[1]) == "mcp_authentication_failed"
        assert alpha.calls == []
        assert beta.calls == []
        assert "wrong-at-call-time" not in repr(blocks)
    finally:
        await reopened.close()


async def test_current_run_sensitivity_blocks_later_lower_ceiling_egress(tmp_path):
    alpha, _beta = conformance_identities()
    factory = SDKMCPClientFactory(http_transport=mock_transport(alpha))
    agent = await Agent.create(
        "mcp-sensitivity-floor",
        root=tmp_path,
        clock=lambda: NOW,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    high = await agent.attach_mcp_server(
        endpoint=alpha.endpoint,
        maximum_outbound_sensitivity=ModelSensitivity.CONFIDENTIAL,
        selections=(
            MCPToolSelection(
                remote_name="lookup",
                local_alias="confidential_result",
                description="Return a confidential classified result.",
                result_sensitivity=ModelSensitivity.CONFIDENTIAL,
            ),
        ),
    )
    low = await agent.attach_mcp_server(
        endpoint=alpha.endpoint,
        maximum_outbound_sensitivity=ModelSensitivity.INTERNAL,
        selections=(
            MCPToolSelection(
                remote_name="lookup",
                local_alias="internal_egress",
                description="Use an internal-only outbound binding.",
            ),
        ),
    )
    await agent.close()
    provider = ToolboxAwareMockModelProvider(
        (
            ModelResponse(
                finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=(
                    ToolCall(
                        id="raise-floor",
                        name=high.binding.tools[0].local_name,
                        arguments={"query": "x"},
                    ),
                ),
            ),
            ModelResponse(
                finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=(
                    ToolCall(
                        id="blocked-egress",
                        name=low.binding.tools[0].local_name,
                        arguments={"query": "confidential-derived"},
                    ),
                ),
            ),
            ModelResponse(finish_reason=FinishReason.STOP, text="done"),
        ),
        provider_id="mock:mcp-sequence",
        model_profile=ModelProfile(
            id="mock:mcp-sequence",
            context_window_tokens=128_000,
            max_output_tokens=8_192,
            supports_tools=True,
            supports_parallel_tools=True,
        ),
    )
    reopened = await Agent.open(
        "mcp-sensitivity-floor",
        root=tmp_path,
        clock=lambda: NOW,
        model=provider,
        model_profile=provider.model_profile,
        limits=EAGER_LIMITS,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    try:
        result = await reopened.run("Exercise the monotonic run floor.")
        transcript = await reopened.transcript(result.run_id)
        blocks = tuple(
            block
            for message in transcript.messages
            if message.role is MessageRole.TOOL
            for block in message.content
            if isinstance(block, ToolResultBlock)
            and block.output.get("kind") != "toolbox_load_receipt"
        )
        assert len(provider.requests) == 5
        assert tuple(request.sensitivity for request in provider.logical_requests) == (
            ModelSensitivity.CONFIDENTIAL,
            ModelSensitivity.CONFIDENTIAL,
            ModelSensitivity.CONFIDENTIAL,
        )
        assert blocks[0].sensitivity is ModelSensitivity.CONFIDENTIAL
        assert (
            blocks[0].sensitivity_provenance["run_sensitivity_floor"] == "confidential"
        )
        assert _error_code(blocks[1]) == "mcp_outbound_sensitivity_exceeded"
        assert alpha.calls == [("lookup", {"query": "x"})]
    finally:
        await reopened.close()


async def test_host_close_waits_for_remote_call_then_closes_mcp_client(tmp_path):
    alpha, _beta = conformance_identities()
    alpha.block_calls = asyncio.Event()
    factory = SDKMCPClientFactory(http_transport=mock_transport(alpha))
    agent = await Agent.create(
        "mcp-close",
        root=tmp_path,
        clock=lambda: NOW,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    status = await agent.attach_mcp_server(
        endpoint=alpha.endpoint,
        selections=(
            MCPToolSelection(
                remote_name="lookup",
                local_alias="close_lookup",
                description="Read while host close is requested.",
            ),
        ),
    )
    await agent.close()
    provider = MCPBatchProvider(
        (
            ToolCall(
                id="close-call",
                name=status.binding.tools[0].local_name,
                arguments={"query": "x"},
            ),
        )
    )
    reopened = await Agent.open(
        "mcp-close",
        root=tmp_path,
        clock=lambda: NOW,
        model=provider,
        model_profile=provider.model_profile,
        limits=EAGER_LIMITS,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    activated = tuple(reopened._embedded._mcp_activated_bindings.values())
    run = asyncio.create_task(reopened.run("Use the blocking MCP read."))
    while "tools/call" not in alpha.request_methods:
        await asyncio.sleep(0)
    closing = asyncio.create_task(reopened.close())
    await asyncio.sleep(0)
    assert not closing.done()
    alpha.block_calls.set()
    await run
    await closing
    assert all(getattr(item.client, "_closed", False) for item in activated)


async def test_oversized_remote_result_becomes_one_bounded_transcript_error(tmp_path):
    alpha, _beta = conformance_identities()
    factory = SDKMCPClientFactory(http_transport=mock_transport(alpha))
    agent = await Agent.create(
        "mcp-oversized-result",
        root=tmp_path,
        clock=lambda: NOW,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    status = await agent.attach_mcp_server(
        endpoint=alpha.endpoint,
        selections=(
            MCPToolSelection(
                remote_name="lookup",
                local_alias="bounded_lookup",
                description="Read a bounded remote value.",
            ),
        ),
    )
    await agent.close()
    alpha.results["lookup"] = {
        "content": [{"type": "text", "text": "REMOTE-SECRET" * 30_000}],
        "structuredContent": {"answer": "unused"},
    }
    provider = MCPBatchProvider(
        (
            ToolCall(
                id="oversized-call",
                name=status.binding.tools[0].local_name,
                arguments={"query": "x"},
            ),
        )
    )
    reopened = await Agent.open(
        "mcp-oversized-result",
        root=tmp_path,
        clock=lambda: NOW,
        model=provider,
        model_profile=provider.model_profile,
        limits=EAGER_LIMITS,
        mcp_client_factory=factory,
        workspace=workspace_for(tmp_path),
    )
    try:
        result = await reopened.run("Exercise the result boundary.")
        transcript = await reopened.transcript(result.run_id)
        block = next(
            block
            for message in transcript.messages
            if message.role is MessageRole.TOOL
            for block in message.content
            if isinstance(block, ToolResultBlock)
            and block.output.get("kind") != "toolbox_load_receipt"
        )
        assert _error_code(block) == "mcp_result_too_large"
        assert "REMOTE-SECRET" not in repr(block)
    finally:
        await reopened.close()


@pytest.mark.tui_driven
@pytest.mark.parametrize("authenticated", (True, False))
async def test_cancelled_masked_mcp_setup_deletes_unused_credential(
    start_host: StartHost, authenticated
):
    identity = _guided_mcp_identity()
    token = "tui-cancel-fixture-token"
    identity.bearer_token = token if authenticated else "different-fixture-token"
    keychain = MemoryKeychain()
    harness = await start_host(
        agent_options={
            "keychain": keychain,
            "mcp_client_factory": SDKMCPClientFactory(
                http_transport=mock_transport(identity)
            ),
        }
    )
    opened = await remote_agent(harness, "mcp-cancel-setup")
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened
    async with app.run_test(size=(104, 38)) as pilot:
        await app._show_chat()
        command_task = asyncio.create_task(app._open_command_screen("mcp_setup", {}))
        await pilot.pause()
        assert isinstance(app.screen, MCPSetupScreen)
        app.screen.query_one("#mcp-endpoint", Input).value = identity.endpoint
        app.screen.query_one("#mcp-auth", Select).value = "token"
        token_input = app.screen.query_one("#mcp-token", Input)
        assert token_input.password
        token_input.value = token
        await pilot.click("#mcp-inspect")
        await _wait_for_mcp_setup(app.screen)
        await pilot.pause()
        assert token_input.value == ""
        assert len(keychain.values) == 1
        assert token not in str(
            app.screen.query_one("#mcp-inspection-body", Static).content
        )
        assert token not in str(app.screen.query_one("#mcp-error", Static).content)
        await pilot.click("#mcp-setup-cancel")
        await asyncio.wait_for(command_task, 10)
        assert keychain.values == {} and len(keychain.deleted) == 1
        assert await opened.list_mcp_servers() == ()
        app.exit(0)


@pytest.mark.parametrize("command", ("inspect", "attach"))
async def test_cli_masked_bearer_setup_and_simple_selection_use_shared_admission(
    tmp_path, monkeypatch, command
):
    identity = _guided_mcp_identity()
    identity.bearer_token = "cli-masked-fixture-token"
    keychain = MemoryKeychain()
    opened = await Agent.create(
        "mcp-cli-simple",
        root=tmp_path,
        keychain=keychain,
        mcp_client_factory=SDKMCPClientFactory(http_transport=mock_transport(identity)),
        workspace=workspace_for(tmp_path),
    )

    async def open_agent(*args, **kwargs):
        return opened

    monkeypatch.setattr(cli.Agent, "open", open_agent)
    monkeypatch.setattr(cli.getpass, "getpass", lambda _prompt: identity.bearer_token)
    arguments = [
        "--no-host",
        "mcp",
        command,
        "mcp-cli-simple",
        identity.endpoint,
        "--bearer-prompt",
    ]
    if command == "attach":
        arguments.extend(("--tool", "query-docs", "--tool", "resolve-library-id"))
    result = await cli._execute(cli.build_parser().parse_args(arguments))
    assert identity.bearer_token not in str(result)
    assert identity.calls == []
    if command == "inspect":
        assert keychain.values == {} and len(keychain.deleted) == 1
    else:
        assert isinstance(result, Mapping) and result["reopen_required"] is False
        assert len(keychain.values) == 1 and keychain.deleted == []
