import ast
import inspect
import re
from collections.abc import Iterable, Mapping
from functools import cache
from pathlib import Path

import daita
from daita.capabilities import AccessMode, CallTargetLane, OperationalEffect
from daita.host.protocol import CLIENT_ONLY_MEMBERS
from daita.storage.sqlite_schema import CURRENT_SCHEMA
from tests.support.workspace import workspace_for

PACKAGE = Path(daita.__file__).parent
ROOT = PACKAGE.parents[1]


def test_public_agent_facade_cannot_replace_composed_context_or_tool_runtime():
    for method in (daita.Agent.create, daita.Agent.open):
        parameters = inspect.signature(method).parameters
        assert "context_builder" not in parameters
        assert "tools" not in parameters


@cache
def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@cache
def _tree(path: Path) -> ast.Module:
    # Shared read-only parse; callers only walk the tree.
    return ast.parse(_source(path))


def _python_text(root: Path) -> str:
    return "\n".join(_source(path) for path in sorted(root.rglob("*.py")))


def _class_methods(path: Path, class_name: str) -> set[str]:
    tree = _tree(path)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {
                item.name
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
    raise AssertionError(f"missing class {class_name} in {path}")


def _class_owners(class_name: str) -> set[str]:
    owners = set()
    for path in PACKAGE.rglob("*.py"):
        tree = _tree(path)
        if any(
            isinstance(node, ast.ClassDef) and node.name == class_name
            for node in ast.walk(tree)
        ):
            owners.add(path.relative_to(PACKAGE).as_posix())
    return owners


def _imports(path: Path) -> set[str]:
    tree = _tree(path)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
    return imported


def _files_with_method_call(root: Path, method_name: str) -> set[str]:
    owners: set[str] = set()
    for path in root.rglob("*.py"):
        tree = _tree(path)
        if any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == method_name
            for node in ast.walk(tree)
        ):
            owners.add(path.relative_to(PACKAGE).as_posix())
    return owners


def _function_text(path: Path, name: str) -> str:
    source = path.read_text(encoding="utf-8")
    matches = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == name
    ]
    assert len(matches) == 1, (path, name, len(matches))
    rendered = ast.get_source_segment(source, matches[0])
    assert rendered is not None
    return rendered


def test_ratified_graph_target_has_one_execution_path_and_closed_model_origins():
    """Phase-0 guard: target boundaries may be absent, but never multiply."""

    future_owners = {
        "RunSession": {"loop/session.py"},
        "RunSessionWriter": {"loop/transcripts.py"},
        "RunAdmissionCoordinator": {"hosting/execution_governor.py"},
        "EffectCoordinator": {"hosting/execution_governor.py"},
        "ExecutionAdmissionPolicy": {"capabilities.py"},
        "GraphTaskBinding": {"capabilities.py"},
    }
    for class_name, allowed in future_owners.items():
        assert _class_owners(class_name) <= allowed

    for forbidden_parallel_owner in (
        "GraphEngine",
        "GraphRuntime",
        "GraphStore",
        "GraphScheduler",
        "GraphSupervisor",
        "JobExecutionRuntime",
        "TaskExecutionRuntime",
    ):
        assert not _class_owners(forbidden_parallel_owner)

    graph_packages = {
        path.relative_to(PACKAGE).as_posix()
        for path in PACKAGE.rglob("graph")
        if path.is_dir()
    }
    assert graph_packages <= {"jobs/graph"}

    # Provider adapters/router are below the shared request boundary. These are the
    # only host-owned places that currently originate a logical model request; graph
    # work must continue through AgentLoop rather than adding another direct caller.
    provider_internals = {
        path
        for path in _files_with_method_call(PACKAGE, "generate")
        if path == "llm/factory.py"
        or path == "llm/routing.py"
        or path.startswith("llm/providers/")
    }
    host_origins = _files_with_method_call(PACKAGE, "generate") - provider_internals
    assert host_origins == {
        "hosting/configuration.py",
        "loop/driver.py",
    }


def test_all_current_model_origins_use_admission_and_run_sessions():
    embedded_path = PACKAGE / "hosting" / "embedded.py"
    embedded = embedded_path.read_text(encoding="utf-8")
    routing = (PACKAGE / "llm" / "routing.py").read_text(encoding="utf-8")

    for origin in ("_run", "execute_routine_run", "execute_job_run"):
        body = _function_text(embedded_path, origin)
        assert "admit_execution" in body
        assert "RunSession(" in body
        assert "RunSessionWriter(" in body
    assert "return await self._run(" in _function_text(embedded_path, "learn")
    assert "_admit_owned_system_work" in _function_text(
        embedded_path, "configure_model"
    )
    assert "provider_admission=self._provider_admission" in _function_text(
        embedded_path, "configure_model"
    )
    assert "_admit_host_model(" in embedded
    assert "bind_provider_admission" in routing
    assert "async with permit" in routing


def test_cutover_removed_global_run_state_and_registered_only_revision_two():
    embedded = (PACKAGE / "hosting" / "embedded.py").read_text(encoding="utf-8")
    context = (PACKAGE / "context.py").read_text(encoding="utf-8")
    semantics = (PACKAGE / "semantics.py").read_text(encoding="utf-8")
    skills = (PACKAGE / "skills" / "capabilities.py").read_text(encoding="utf-8")
    delivery = (PACKAGE / "artifacts" / "delivery.py").read_text(encoding="utf-8")
    migrations = (PACKAGE / "storage" / "home_migrations" / "registry.py").read_text(
        encoding="utf-8"
    )

    assert "self._run_lock" not in embedded
    assert "def _run_locked" not in embedded
    assert "execution_capacity=host_capacity.execution_capacity" in embedded
    assert daita.HostCapacityLimits().execution_capacity == 5
    assert (
        "foreground_execution_reserve=host_capacity.foreground_execution_reserve"
        in embedded
    )
    assert daita.HostCapacityLimits().foreground_execution_reserve == 1
    assert "provider_capacity=host_capacity.provider_capacity" in embedded
    assert daita.HostCapacityLimits().provider_capacity == 2
    assert (
        "foreground_provider_reserve=host_capacity.foreground_provider_reserve"
        in embedded
    )
    assert daita.HostCapacityLimits().foreground_provider_reserve == 1
    assert "_files_only_runs" not in _python_text(PACKAGE)
    assert "_selected_learning_candidates" not in context
    assert "_explicit_learning_runs" not in semantics
    assert not (PACKAGE / "domains" / "data" / "profile_jobs.py").exists()
    assert "_scheduled_bindings" not in skills
    assert "self._one_time" not in delivery
    assert "_source_permission_lock" in embedded
    assignment = next(
        node
        for node in ast.parse(migrations).body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "HOME_MIGRATIONS"
    )
    assert isinstance(assignment.value, ast.Tuple)
    assert tuple(ast.unparse(item) for item in assignment.value.elts) == (
        "REVISION_1",
        "REVISION_2",
        "REVISION_3",
        "REVISION_4",
    )
    assert "jobs" in CURRENT_SCHEMA.tables
    assert "job_graphs" not in CURRENT_SCHEMA.tables
    assert "autonomous_followups" not in CURRENT_SCHEMA.tables
    assert "REVISION_2" in migrations


def test_checklist_jobs_are_registered_and_legacy_runtime_is_unreachable():
    registry = (PACKAGE / "storage" / "home_migrations" / "registry.py").read_text(
        encoding="utf-8"
    )
    codec_exports = (PACKAGE / "storage" / "sqlite_codecs" / "__init__.py").read_text(
        encoding="utf-8"
    )
    production_roots = "\n".join(
        (PACKAGE / relative).read_text(encoding="utf-8")
        for relative in (
            "agent.py",
            "hosting/embedded.py",
        )
    )
    job_supervisor = (PACKAGE / "jobs" / "supervisor.py").read_text(encoding="utf-8")

    assert "draft_revision_0002" not in registry
    assert "REVISION_2" in registry
    assert "jobs" in CURRENT_SCHEMA.tables
    assert "draft_graph" not in codec_exports
    assert "open_draft_graph" not in production_roots
    assert "JobCapabilityDomain" in production_roots
    assert "await job_supervisor.start()" in production_roots
    assert "RunOrigin.JOB" in job_supervisor
    assert "RunOrigin.JOB_TASK" not in job_supervisor
    assert "_ProcessJobCapacity" not in job_supervisor
    assert not (PACKAGE / "autonomy.py").exists()
    assert not (PACKAGE / "jobs" / "graph" / "execution.py").exists()
    assert not (PACKAGE / "storage" / "sql_graph.py").exists()


def test_common_runtime_has_one_owner_and_no_domain_dependencies():
    assert _class_owners("CapabilityRuntime") == {"capability_runtime.py"}
    # The runtime's helper modules hold the same domain-neutral boundary.
    for name in (
        "capability_runtime.py",
        "capability_domain_calls.py",
        "capability_programmatic_reads.py",
        "capability_results.py",
        "capability_toolbox.py",
    ):
        runtime_path = PACKAGE / name
        assert not {
            "adapters",
            "catalog",
            "domains.data",
            "memory",
            "semantics",
            "skills",
        } & _imports(runtime_path), name
        assert not {
            node.id
            for node in ast.walk(_tree(runtime_path))
            if isinstance(node, ast.Name) and node.id.endswith("_CAPABILITY_ID")
        }, name


def test_toolbox_catalog_and_activation_owners_are_explicit():
    runtime_path = PACKAGE / "capability_runtime.py"
    loop_path = PACKAGE / "loop" / "driver.py"

    assert _class_owners("ToolboxId") == {"capabilities.py"}
    assert _class_owners("ToolLoadMode") == {"capabilities.py"}
    assert _class_owners("ToolTextTrust") == {"capabilities.py"}
    assert _class_owners("ToolboxDefinition") == {"capabilities.py"}
    assert _class_owners("ToolPresentation") == {"capabilities.py"}
    assert _class_owners("RunToolCatalog") == {"capability_runtime.py"}
    assert _class_owners("StepToolProjection") == {"capability_runtime.py"}
    assert "definitions" not in _class_methods(loop_path, "ToolRuntime")
    assert "definitions" not in _class_methods(runtime_path, "CapabilityRuntime")
    assert "RunToolCatalog" not in _python_text(PACKAGE / "storage")
    assert "StepToolProjection" not in _python_text(PACKAGE / "storage")

    mcp_path = PACKAGE / "domains" / "mcp.py"
    mcp_tree = _tree(mcp_path)
    activation = next(
        node
        for node in mcp_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "activate_mcp_domain"
    )
    call_names = {
        node.func.attr
        for node in ast.walk(activation)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "inspect" not in call_names
    assert "create" not in call_names


def test_loop_context_and_composition_owners_are_exact():
    embedded = (PACKAGE / "hosting" / "embedded.py").read_text(encoding="utf-8")
    loop = (PACKAGE / "loop" / "driver.py").read_text(encoding="utf-8")
    assert _class_owners("AgentContextBuilder") == {"context.py"}
    assert _class_owners("ToolRuntime") == {"loop/driver.py"}
    assert "tools: ToolRuntime" in loop
    assert "_capability_runtime" in embedded
    assert "CapabilityRuntime(" in embedded
    assert "capability_runtime" not in loop


def test_local_workspace_backend_is_explicit_and_conditionally_composed():

    embedded_path = PACKAGE / "hosting" / "embedded.py"
    tree = _tree(embedded_path)
    embedded_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "EmbeddedAgent"
    )
    compose = next(
        node
        for node in embedded_class.body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "_compose"
    )
    compose_text = ast.get_source_segment(
        embedded_path.read_text(encoding="utf-8"), compose
    )
    assert compose_text is not None
    assert "LocalDirectoryReadBackend" not in compose_text
    # The session's backend reaches the model only as the live folder source.
    assert "SessionFolderSource.for_workspace(identity.id, workspace)" in compose_text
    assert "session_workspace=workspace_backend" in compose_text
    assert "SourceTypeRegistry(source_types, local_files=not hosted)" in compose_text
    assert (
        "relational_write,\n            source_files,\n            api_fetch,\n        )"
        in compose_text
    )


def test_bound_text_edit_has_one_artifact_producer_and_publication_owner():
    from daita.domains.data.export_capabilities import (
        ARTIFACT_SAVE_LOCAL_CAPABILITY_ID,
        FILE_EDIT_CAPABILITY_ID,
        artifact_capability_declarations,
    )

    declarations = artifact_capability_declarations()
    capabilities = {item.id: item for item in declarations.capabilities}
    edit_schema = capabilities[FILE_EDIT_CAPABILITY_ID].input_schema
    save_schema = capabilities[ARTIFACT_SAVE_LOCAL_CAPABILITY_ID].input_schema
    edit_properties = edit_schema.get("properties")
    edit_required = edit_schema.get("required")
    save_properties = save_schema.get("properties")
    save_required = save_schema.get("required")
    assert isinstance(edit_properties, Mapping)
    assert isinstance(edit_required, (tuple, list))
    assert isinstance(save_properties, Mapping)
    assert isinstance(save_required, (tuple, list))
    # The edit names its file_read; the binding never passes through the model.
    assert set(edit_properties) == {"result_ref", "path", "replacements"}
    assert set(edit_required) == {"replacements"}
    assert set(save_properties) == {
        "artifact_id",
        "mode",
        "destination_id",
        "filename",
    }
    assert set(save_required) == {"artifact_id", "mode"}
    # An edit names a file; its revision and bytes never pass through the model.
    assert not {
        "relative_path",
        "revision",
        "physical_revision",
        "content",
        "bytes",
    } & set(edit_properties)
    assert not {
        "path",
        "relative_path",
        "revision",
        "physical_revision",
        "content",
        "bytes",
    } & set(save_properties)

    workspace = (PACKAGE / "adapters" / "local_workspace.py").read_text(
        encoding="utf-8"
    )
    artifact_domain = (
        PACKAGE / "domains" / "data" / "export_capabilities.py"
    ).read_text(encoding="utf-8")
    delivery = (PACKAGE / "artifacts" / "delivery.py").read_text(encoding="utf-8")
    embedded = (PACKAGE / "hosting" / "embedded.py").read_text(encoding="utf-8")
    assert _class_owners("FileEditExecutor") == {"domains/data/export_capabilities.py"}
    assert _class_owners("LocalArtifactDelivery") == {"artifacts/delivery.py"}
    assert "os.replace(" not in workspace
    assert "os.replace(" not in artifact_domain
    assert "os.replace(" in delivery
    assert "subprocess" not in _imports(PACKAGE / "artifacts" / "delivery.py")
    assert "subprocess" not in _imports(
        PACKAGE / "domains" / "data" / "export_capabilities.py"
    )
    assert _class_owners("FileWriteDiskExecutor") == {
        "domains/data/export_capabilities.py"
    }
    assert "exact_target_resolver=workspace_backend" in embedded
    assert "LOCAL_ARTIFACT_EDIT_CAPABILITY_IDS" in embedded
    assert "LOCAL_ARTIFACT_EDIT_EXECUTOR_IDS" in embedded


def test_mcp_is_server_neutral_lazy_and_uses_existing_runtime_owners():
    runtime = (PACKAGE / "capability_runtime.py").read_text(encoding="utf-8")
    adapter_path = PACKAGE / "adapters" / "mcp.py"
    adapter = adapter_path.read_text(encoding="utf-8")
    domain = (PACKAGE / "domains" / "mcp.py").read_text(encoding="utf-8")
    embedded = (PACKAGE / "hosting" / "embedded.py").read_text(encoding="utf-8")
    production = _python_text(PACKAGE)

    assert "MCP" not in runtime
    assert "mcp" not in _imports(PACKAGE / "capability_runtime.py")
    adapter_tree = ast.parse(adapter)
    top_level_imports = {
        alias.name.split(".")[0]
        for node in adapter_tree.body
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "httpx" not in top_level_imports
    assert _class_owners("SDKMCPClient") == {"adapters/mcp_sdk.py"}
    assert _class_owners("MCPCapabilityDomain") == {"domains/mcp.py"}
    assert "CapabilityRuntime(" not in adapter
    assert "CapabilityRuntime(" not in domain
    assert _class_owners("MCPToolExecutor") == {"domains/mcp.py"}
    for receipt_operation in ("start_effect_receipt", "finish_effect_receipt"):
        assert receipt_operation not in domain
        assert receipt_operation not in adapter
    for action_extension in (
        "tasks/get",
        "tasks/result",
        "idempotency_endpoint",
        "preview_endpoint",
    ):
        assert action_extension not in adapter
    assert "MCP_RECEIPT_POLICY" in domain
    assert "activate_mcp_domain" in embedded
    assert "mcp_domain" in embedded
    assert "mcp_server_bindings" in CURRENT_SCHEMA.tables

    for fixture_only in (
        "alpha.fixture.test",
        "beta.fixture.test",
        "fixture-alpha",
        "fixture-beta",
    ):
        assert fixture_only not in production
    for prohibited in (
        "SupportedMCPServer",
        "MCPRuntime",
        "MCPRegistry",
        "MCPContextBuilder",
        "singleton_mcp",
        "built_in_endpoint",
    ):
        assert prohibited not in production

    public_operations = {
        "inspect_mcp_server",
        "attach_mcp_server",
        "list_mcp_servers",
        "refresh_mcp_server",
        "revoke_mcp_server",
    }
    assert public_operations <= _class_methods(PACKAGE / "agent.py", "Agent")
    assert public_operations <= _class_methods(
        PACKAGE / "hosting" / "embedded.py", "EmbeddedAgent"
    )


def test_folder_queries_stay_lazy_private_and_inside_existing_owners():
    adapter_path = PACKAGE / "adapters" / "local_file_query.py"
    workspace_path = PACKAGE / "adapters" / "local_workspace.py"
    folder_path = PACKAGE / "adapters" / "folder.py"
    capability_path = PACKAGE / "domains" / "data" / "source_files.py"
    controller_path = PACKAGE / "domains" / "data" / "controller.py"
    embedded = (PACKAGE / "hosting" / "embedded.py").read_text(encoding="utf-8")
    adapter = adapter_path.read_text(encoding="utf-8")
    workspace = workspace_path.read_text(encoding="utf-8")
    capabilities = capability_path.read_text(encoding="utf-8")
    controller = controller_path.read_text(encoding="utf-8")
    folder = folder_path.read_text(encoding="utf-8")
    tree = ast.parse(adapter)
    top_level_imports = {
        alias.name.split(".")[0]
        for node in tree.body
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        (node.module or "").split(".")[0]
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
    }
    assert "duckdb" not in top_level_imports
    assert "duckdb" not in _imports(folder_path)
    assert "subprocess" not in _imports(adapter_path)
    assert "subprocess" not in _imports(workspace_path)
    assert "shell=True" not in adapter + workspace
    assert "os.system" not in adapter + workspace
    assert _class_owners("LocalFileQueryBackend") == {"adapters/local_file_query.py"}
    assert _class_owners("PathQueryExecutor") == {"domains/data/source_files.py"}
    assert _class_owners("FolderBackend") == {"adapters/folder.py"}
    owners = adapter + workspace + folder + capabilities + controller
    assert "CapabilityRuntime(" not in owners
    assert "CapabilityRegistry(" not in owners
    # The folder backend reuses the workspace backend's DuckDB worker; the host
    # constructs exactly one more, for combined queries.
    constructions = {
        name: sum(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "LocalFileQueryBackend"
            for node in ast.walk(ast.parse(text))
        )
        for name, text in (("folder", folder), ("embedded", embedded))
    }
    assert constructions == {"folder": 0, "embedded": 1}
    for prohibited in (
        "DuckDBRuntime",
        "FileQueryRuntime",
        "FileQueryRegistry",
        "FileQueryPolicy",
        "persistent_duckdb",
        "prepared_parquet_cache",
    ):
        assert prohibited not in owners


async def test_registry_assigns_every_native_tool_to_one_static_owner(
    tmp_path,
):
    agent = await daita.Agent.create(
        "stage-m1-owners", root=tmp_path, workspace=workspace_for(tmp_path)
    )
    try:
        registry = agent._embedded._capabilities
        runtime = agent._embedded._capability_runtime
        expected_owners = {
            "analysis",
            "artifacts",
            "data",
            "distribution",
            "jobs",
            "job_runs",
            "memory",
            "routines",
            "semantics",
            "skills",
            "source_connect",
        }
        assert registry.domain_owner_ids == expected_owners
        assert set(runtime._domains) == expected_owners

        resolved = {}
        for name in registry.tool_names:
            view, capability, owner_id = registry.resolve_tool_owner(name)
            assert view.capability_id == capability.id
            assert registry.resolve_domain_owner(capability.id) == owner_id
            assert capability in runtime._domains[owner_id].declarations.capabilities
            resolved[name] = owner_id

        assert resolved["catalog_search"] == "data"
        assert resolved["data_query"] == "data"
        assert resolved["file_search"] == "data"
        assert resolved["file_read"] == "data"
        assert resolved["data_write"] == "data"
        assert resolved["memory_set"] == "memory"
        assert resolved["skill_view"] == "skills"
        assert resolved["semantic_view"] == "semantics"
        assert resolved["artifact_create"] == "artifacts"
        assert resolved["artifact_create"] == "artifacts"
        assert resolved["job_list"] == "jobs"
        assert resolved["checklist_write"] == "job_runs"
        assert resolved["routine_list"] == "routines"
        assert resolved["delivery_list"] == "distribution"
        assert resolved["delivery_inspect"] == "distribution"

        query_schema = registry.tool_definition(
            "data_query", lane=CallTargetLane.FOREGROUND
        ).input_schema
        # Each route keeps its own required arguments; the merged provider
        # schema lists them all.
        for capability_id, required in (
            ("data.query", {"source_id"}),
            ("data.query_combined", {"inputs", "sql"}),
            ("data.query_files", {"source_id", "path_pattern", "sql"}),
        ):
            route_required = registry.capability(capability_id).input_schema.get(
                "required"
            )
            assert isinstance(route_required, (tuple, list))
            assert required <= set(route_required)
        query_properties = query_schema.get("properties")
        assert isinstance(query_properties, Mapping)
        # The model names the source; the tables a read touches come from its SQL.
        assert {"source", "sql", "statements", "inputs", "path_pattern"} <= set(
            query_properties
        )
        assert not {"source_id", "resource_ids", "tables"} & set(query_properties)
    finally:
        await agent.close()


def test_final_src_layout_has_one_package_owner_and_no_replacement_alias():
    assert PACKAGE == ROOT / "src" / "daita"
    assert not (ROOT / "daita").exists()
    assert not (ROOT / "next").exists()
    packaging = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'package-dir = {"" = "src"}' in packaging
    assert 'daita = "daita.cli:main"' in packaging


def test_model_suggestions_remain_terminal_only_presentation_metadata():
    models = (PACKAGE / "tui" / "models.py").read_text(encoding="utf-8")
    assert "MODEL_SUGGESTIONS" in models
    assert _class_owners("ModelSuggestion") == {"tui/models.py"}
    for owner in ("catalog", "loop", "llm", "storage"):
        text = _python_text(PACKAGE / owner)
        assert "MODEL_SUGGESTIONS" not in text
        assert "ModelSuggestion" not in text


def test_public_surface_is_focused():
    assert set(daita.__all__) == {
        "connect",
        "EffectReceipt",
        "EffectResolution",
        "EffectResolutionDecision",
        "EffectOutcome",
        "EffectEvidenceBasis",
        "Agent",
        "AgentConfig",
        "SourceBackendContext",
        "SourceOperation",
        "SourceType",
        "SourceTypeRegistry",
        "HostCapacityLimits",
        "PostgreSQLReadLimits",
        "AgentEvent",
        "AgentEventKind",
        "AgentObserver",
        "ArtifactDeliveryReceipt",
        "ArtifactDestination",
        "ArtifactError",
        "ArtifactPayload",
        "ArtifactRef",
        "ArtifactRequirement",
        "ApprovalDecision",
        "ApprovalHandler",
        "ApprovalRequest",
        "SecretApproval",
        "AmbiguousTimePolicy",
        "CalendarDaySelector",
        "CalendarSchedule",
        "ConversationInboxTarget",
        "ConversationRun",
        "CatalogSummary",
        "Delivery",
        "DeliveryInspection",
        "DeliverySubjectKind",
        "DeliveryState",
        "DeliveryView",
        "DistributionPlan",
        "DistributionTargetBinding",
        "ChecklistItem",
        "ChecklistStatus",
        "Delegation",
        "DelegationState",
        "Job",
        "JobState",
        "IntervalSchedule",
        "LocalFileAccess",
        "LocalWorkspace",
        "LoopExit",
        "LoopExitKind",
        "LoopLimits",
        "TOOLBOX_DEFINITIONS",
        "ToolLoadMode",
        "ToolPresentation",
        "ToolboxDefinition",
        "ToolboxId",
        "ToolTextTrust",
        "MCPAdmissionError",
        "MCPAuthentication",
        "MCPAuthenticationMode",
        "MCPBindingState",
        "MCPBindingStatus",
        "MCPConnectionProvider",
        "MCPCompletionSemantics",
        "MCPError",
        "MCPInspectedTool",
        "MCPServerBinding",
        "MCPServerInspection",
        "MCPToolBinding",
        "MCPToolSelection",
        "ModelRoute",
        "ModelRouteCandidate",
        "NonexistentTimePolicy",
        "OnceSchedule",
        "OutcomeConclusionKind",
        "OutcomeArtifactReference",
        "OutcomeContract",
        "EffectRequirement",
        "OutcomeReference",
        "OutcomeState",
        "FolderSource",
        "HttpAuth",
        "HttpSource",
        "PostgreSQLSource",
        "RelationalWriteReadiness",
        "RelationalWriteScope",
        "RetryPolicy",
        "RoutineIntent",
        "RoutineState",
        "ResourceRevisionBinding",
        "SQLiteSource",
        "SemanticAnnotation",
        "SemanticAnnotationState",
        "SemanticAnnotationView",
        "SemanticDigestMismatchError",
        "SemanticEvidence",
        "SemanticEvidenceKind",
        "SemanticFieldReference",
        "SemanticKind",
        "SemanticSubject",
        "SemanticValidationError",
        "Skill",
        "SkillSummary",
        "ScheduledRoutineInspection",
        "ScheduledRoutineSummary",
        "ScheduledRoutine",
        "Transcript",
        "WorkBoard",
        "WorkCard",
        "WorkColumn",
        "WorkKind",
        "__version__",
        "create_llm_provider",
    }


def test_confirmed_dead_error_apis_do_not_return():
    errors_tree = ast.parse((PACKAGE / "errors.py").read_text(encoding="utf-8"))
    error_classes = {
        node.name for node in errors_tree.body if isinstance(node, ast.ClassDef)
    }
    assert {
        "SkillError",
        "RetryableError",
        "ValidationError",
        "FocusDSLError",
        "DataQualityError",
    }.isdisjoint(error_classes)
    daita_error = next(
        node
        for node in errors_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "DaitaError"
    )
    daita_error_methods = {
        node.name
        for node in daita_error.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert {
        "retry_hint",
        "is_transient",
        "is_retryable",
        "is_permanent",
    }.isdisjoint(daita_error_methods)

    assert {
        "SkillError",
        "RetryableError",
        "ValidationError",
        "FocusDSLError",
        "DataQualityError",
    }.isdisjoint(daita.__all__)


def test_jobs_have_one_record_and_no_parallel_execution_system():
    assert _class_owners("Job") == {"jobs/models.py"}
    assert _class_owners("JobOwner") == {"jobs/owner.py"}
    assert _class_owners("JobSupervisor") == {"jobs/supervisor.py"}
    assert _class_owners("InternalCapabilityRequest") == set()

    assert "jobs" in CURRENT_SCHEMA.tables
    for parallel_table in (
        "job_runs",
        "job_graphs",
        "job_tasks",
        "job_task_attempts",
        "job_attempts",
        "job_results",
        "job_workers",
        "job_queue",
        "job_events",
        "job_schedules",
    ):
        assert parallel_table not in CURRENT_SCHEMA.tables


def test_graph_finalization_and_distribution_have_single_current_owners():
    assert _class_owners("AutonomousFollowup") == {
        "storage/home_migrations/revision_0002_legacy_autonomy.py"
    }
    assert _class_owners("Delivery") == {"distribution/models.py"}
    assert _class_owners("DistributionOwner") == {"distribution/owner.py"}
    assert _class_owners("RunStartEnvelope") == {"loop/models.py"}
    assert _class_owners("ResultScreen") == {"tui/screens/result.py"}
    assert _class_owners("WorkBoardView") == {"tui/widgets/command_center.py"}
    assert "autonomous_followups" not in CURRENT_SCHEMA.tables
    assert "deliveries" in CURRENT_SCHEMA.tables
    production = _python_text(PACKAGE)
    assert "InboxItem" not in production
    assert "conversation_inbox" not in CURRENT_SCHEMA.tables
    assert "allowed_read_capabilities" not in production
    assert "mark_job_terminal_observed" not in production
    sqlite = (PACKAGE / "storage" / "sqlite.py").read_text(encoding="utf-8")
    distribution_owner = (PACKAGE / "distribution" / "owner.py").read_text(
        encoding="utf-8"
    )
    assert "OutcomeReference(" not in sqlite
    assert "logical_delivery_key(" not in sqlite
    assert "def construct_logical_delivery(" in distribution_owner
    for table in (
        "completion_events",
        "followup_attempts",
        "followup_claims",
        "followup_budgets",
        "delivery_attempts",
        "completion_routes",
    ):
        assert table not in CURRENT_SCHEMA.tables

    runtime = (PACKAGE / "capability_runtime.py").read_text(encoding="utf-8")
    supervisor = (PACKAGE / "jobs" / "supervisor.py").read_text(encoding="utf-8")
    loop = _python_text(PACKAGE / "loop")
    providers = _python_text(PACKAGE / "llm" / "providers")
    assert "data_profile" not in runtime
    assert "JobRun" not in runtime
    assert "JobRun" not in loop
    assert "JobRun" not in providers
    assert "execute_internal(" not in supervisor
    assert "self._execute_run(" in supervisor
    assert "executor.execute(" not in supervisor
    assert "execute_read(" not in supervisor

    result_screen = (PACKAGE / "tui" / "screens" / "result.py").read_text(
        encoding="utf-8"
    )
    work_board_view = (PACKAGE / "tui" / "widgets" / "command_center.py").read_text(
        encoding="utf-8"
    )
    tui_controller = (PACKAGE / "tui" / "controller.py").read_text(encoding="utf-8")
    tui_app = (PACKAGE / "tui" / "app.py").read_text(encoding="utf-8")
    assert "require_agent().work_board(" in tui_controller
    assert "require_agent().acknowledge_delivery(" in tui_controller
    assert "event.started_by_person" in tui_app
    for presentation in (result_screen, work_board_view):
        assert "Agent.run" not in presentation
        assert "_embedded" not in presentation

    production = _python_text(PACKAGE)
    for forbidden in (
        "class JobRegistry",
        "class JobHandler",
        "class Scheduler",
        "class Workflow",
        "class ExecutionGraph",
        "class RecoveryService",
        "class CompletionRouter",
        "class ResidentDaemon",
    ):
        assert forbidden not in production


def test_routine_records_and_supervision_have_single_owners():
    assert _class_owners("ScheduledRoutine") == {"routines/models.py"}
    assert _class_owners("RoutineOccurrence") == {"routines/models.py"}
    assert _class_owners("RoutineOwner") == {"routines/owner.py"}
    assert _class_owners("RoutineSupervisor") == {"routines/supervisor.py"}


def test_public_exports_records_without_exporting_their_owners():
    assert daita.ConversationRun.__module__ == "daita.loop.models"
    assert daita.AgentEvent.__module__ == "daita.observation"
    assert daita.AgentEventKind.__module__ == "daita.observation"
    assert daita.AgentObserver.__module__ == "daita.observation"
    assert daita.ApprovalDecision.__module__ == "daita.capabilities"
    assert daita.ApprovalRequest.__module__ == "daita.capabilities"
    assert daita.ApprovalHandler.__module__ == "daita.capabilities"
    assert daita.Skill.__module__ == "daita.skills.store"
    assert daita.SkillSummary.__module__ == "daita.skills.store"
    assert daita.SemanticAnnotation.__module__ == "daita.semantics"
    assert daita.SemanticAnnotationView.__module__ == "daita.semantics"
    assert daita.ArtifactRef.__module__ == "daita.artifacts.models"
    assert daita.ArtifactPayload.__module__ == "daita.artifacts.models"
    assert daita.ArtifactDeliveryReceipt.__module__ == "daita.artifacts.models"
    assert daita.ArtifactDestination.__module__ == "daita.artifacts.models"
    assert daita.ArtifactError.__module__ == "daita.artifacts.models"

    assert set(daita.__all__).isdisjoint(
        {
            "CapabilityRegistry",
            "AgentHomeArtifactStore",
            "ArtifactDraft",
            "ArtifactPolicy",
            "LocalArtifactDelivery",
            "MemoryStore",
            "SideEffectExecutor",
            "SkillStore",
            "_emit_safely",
        }
    )


def test_deleted_lifecycle_systems_remain_absent():
    for package_name in (
        "events",
        "extensions",
        "monitors",
        "operations",
        "telemetry",
    ):
        assert not any((PACKAGE / package_name).glob("*.py"))
    for module_name in (
        "approvals.py",
        "governance.py",
        "learning.py",
        "learning_candidates.py",
        "sessions.py",
    ):
        assert not (PACKAGE / module_name).exists()
    assert not (PACKAGE / "domains" / "learning.py").exists()


# Files that may name a built-in source type literally. Everywhere else dispatches
# through the composed SourceTypeRegistry.
_SOURCE_TYPE_LITERAL_FILES = frozenset(
    {
        # Frozen historical conversion of records that name their adapter.
        "storage/home_migrations/revision_0004.py",
        "adapters/sqlite.py",  # SQLite adapter owns its adapter id
        "adapters/sqlite_query.py",  # SQLite read/export backend checks its own type
        "adapters/postgresql.py",  # PostgreSQL adapter owns its adapter id
        "adapters/postgresql_query.py",  # PostgreSQL read backend checks its own type
        "adapters/postgresql_write.py",  # PostgreSQL write backend checks its own type
        "adapters/postgresql_write_sql.py",  # PostgreSQL write language
        "adapters/registry.py",  # built-in SourceType registrations
        "domains/data/sql/analysis.py",  # SQL dialect parsing
        "domains/data/sql/contracts.py",  # SQL dialect identifier rules
        "domains/data/sql/read_validation.py",  # SQL dialect validators and quoting
        "cli.py",  # per-type `daita attach` flow and its PostgreSQL flags
        "tui/controller.py",  # per-type source edit and probe flows
        "tui/screens/onboarding.py",  # per-type onboarding form
        "tui/screens/source_edit.py",  # per-type source edit form
        "tui/commands.py",  # postgresql:// connection-URL scheme parsing
    }
)


# Files that may name the built-in folder type literally.
_FOLDER_LITERAL_FILES = frozenset(
    {
        "adapters/folder.py",  # folder adapter owns its adapter id
        "adapters/http.py",  # HTTP source's "folder" configuration key
        "adapters/registry.py",  # built-in SourceType registration
        "catalog/models.py",  # ResourceKind.FOLDER resource vocabulary
        "cli.py",  # per-type `daita attach` flow
        "tui/screens/onboarding.py",  # per-type onboarding form
    }
)


# Files that may name a built-in type through its adapter-id constant.
_ADAPTER_ID_CONSTANT_FILES = frozenset(
    {
        "adapters/folder.py",  # folder adapter owns its adapter id
        "adapters/postgresql.py",  # PostgreSQL adapter owns its adapter id
        # PostgreSQL-only public conveniences: read diagnostics, update
        # readiness and keychain password storage.
        "hosting/embedded.py",
    }
)
_ADAPTER_ID_CONSTANTS = frozenset(
    {"SQLITE_ADAPTER_ID", "POSTGRESQL_ADAPTER_ID", "FOLDER_ADAPTER_ID"}
)


def test_source_type_dispatch_goes_through_the_registry():
    offenders: list[str] = []
    for path in sorted(PACKAGE.rglob("*.py")):
        relative = path.relative_to(PACKAGE).as_posix()
        if relative in _SOURCE_TYPE_LITERAL_FILES:
            continue
        tree = _tree(path)
        # Discovery keywords are tool presentation vocabulary, not dispatch.
        vocabulary = {
            id(node)
            for call in ast.walk(tree)
            if isinstance(call, ast.Call)
            for keyword in call.keywords
            if keyword.arg == "keywords"
            for node in ast.walk(keyword.value)
        }
        offenders.extend(
            f"{relative}:{node.lineno}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and (
                node.value in {"sqlite", "postgresql"}
                or (node.value == "folder" and relative not in _FOLDER_LITERAL_FILES)
            )
            and id(node) not in vocabulary
        )
    for path in sorted(PACKAGE.rglob("*.py")):
        relative = path.relative_to(PACKAGE).as_posix()
        if relative in _ADAPTER_ID_CONSTANT_FILES:
            continue
        offenders.extend(
            f"{relative}:{node.lineno}"
            for node in ast.walk(_tree(path))
            if (isinstance(node, ast.Name) and node.id in _ADAPTER_ID_CONSTANTS)
            or (isinstance(node, ast.alias) and node.name in _ADAPTER_ID_CONSTANTS)
        )
    assert offenders == []


def test_memory_keeps_storage_separate_from_one_fixed_write_identity():
    memory = PACKAGE / "memory"
    assert {path.name for path in memory.glob("*.py")} == {
        "__init__.py",
        "capabilities.py",
        "store.py",
    }
    store_text = (memory / "store.py").read_text(encoding="utf-8")
    capability_text = (memory / "capabilities.py").read_text(encoding="utf-8")
    assert '"MEMORY.md"' in store_text
    assert '"USER.md"' in store_text
    for term in (
        "Capability(",
        "Executor(",
        "ToolView(",
        "memory_set",
        "sqlite",
        "catalog",
        "approval",
        "policy",
        "telemetry",
    ):
        assert term not in store_text

    assert 'MEMORY_SET_TOOL_NAME = "memory_set"' in capability_text
    assert 'MEMORY_SET_CAPABILITY_ID = "memory.set"' in capability_text
    assert 'MEMORY_SET_EXECUTOR_ID = "memory.set.executor"' in capability_text
    assert 'MEMORY_SET_OUTPUT_KIND = "memory.replacement"' in capability_text
    for forbidden in ("skill_save", "skill_view", "SQLiteStateStore"):
        assert forbidden not in capability_text

    registry_text = (PACKAGE / "capabilities.py").read_text(encoding="utf-8")
    controller_text = (PACKAGE / "domains" / "data" / "controller.py").read_text(
        encoding="utf-8"
    )
    assert "daita.memory" not in registry_text
    assert "MemoryStore" not in registry_text
    assert "MemoryStore" not in controller_text

    expected = {
        "read_memory",
        "set_memory",
        "read_user_profile",
        "set_user_profile",
    }
    assert expected <= _class_methods(PACKAGE / "agent.py", "Agent")
    assert expected <= _class_methods(
        PACKAGE / "hosting" / "embedded.py", "EmbeddedAgent"
    )


def test_skills_extend_the_advisory_owner_with_two_writes():
    skills = PACKAGE / "skills"
    assert {path.name for path in skills.glob("*.py")} == {
        "__init__.py",
        "capabilities.py",
        "store.py",
    }
    store_text = (skills / "store.py").read_text(encoding="utf-8")
    capability_text = (skills / "capabilities.py").read_text(encoding="utf-8")
    assert '"skills"' in store_text
    assert '"SKILL.md"' in store_text
    assert 'SKILL_VIEW_TOOL_NAME = "skill_view"' in capability_text
    assert 'SKILL_VIEW_CAPABILITY_ID = "skill.view"' in capability_text
    assert 'SKILL_VIEW_EXECUTOR_ID = "skill.view.executor"' in capability_text
    assert 'SKILL_VIEW_OUTPUT_KIND = "skill.document"' in capability_text
    assert 'SKILL_SAVE_TOOL_NAME = "skill_save"' in capability_text
    assert 'SKILL_SAVE_CAPABILITY_ID = "skill.save"' in capability_text
    assert 'SKILL_SAVE_EXECUTOR_ID = "skill.save.executor"' in capability_text
    assert 'SKILL_SAVE_OUTPUT_KIND = "skill.saved"' in capability_text
    assert 'SKILL_SAVE_ACTION_ARGUMENT = "action"' in capability_text
    assert 'SKILL_DELETE_CAPABILITY_ID = "skill.delete"' in capability_text
    assert 'SKILL_DELETE_EXECUTOR_ID = "skill.delete.executor"' in capability_text
    assert 'SKILL_DELETE_OUTPUT_KIND = "skill.deleted"' in capability_text
    for forbidden in (
        "CapabilityRegistry",
        "CatalogResource",
        "SQLiteStateStore",
    ):
        assert forbidden not in store_text
    assert "SideEffectExecutor" not in store_text

    expected = {"list_skills", "read_skill", "save_skill", "delete_skill"}
    assert expected <= _class_methods(PACKAGE / "agent.py", "Agent")
    assert expected <= _class_methods(
        PACKAGE / "hosting" / "embedded.py", "EmbeddedAgent"
    )

    skill_capabilities = (PACKAGE / "skills" / "capabilities.py").read_text(
        encoding="utf-8"
    )
    context = (PACKAGE / "context.py").read_text(encoding="utf-8")
    assert "class SkillCapabilityDomain" in skill_capabilities
    assert "SKILL_VIEW_CAPABILITY_ID" in skill_capabilities
    assert "SKILL_SAVE_CAPABILITY_ID" in skill_capabilities
    assert "SKILL_DELETE_CAPABILITY_ID" in skill_capabilities
    assert "skill_index" in context
    assert "historical skill body redacted" in context


def test_semantics_use_existing_storage_context_and_runtime_owners():
    semantics = (PACKAGE / "semantics.py").read_text(encoding="utf-8")
    context = (PACKAGE / "context.py").read_text(encoding="utf-8")
    embedded = (PACKAGE / "hosting" / "embedded.py").read_text(encoding="utf-8")
    assert _class_owners("SemanticAnnotation") == {"semantics.py"}
    assert _class_owners("SemanticSubject") == {"semantics.py"}
    assert 'SEMANTIC_SAVE_TOOL_NAME = "semantic_save"' in semantics
    assert 'SEMANTIC_SAVE_ACTION_ARGUMENT = "action"' in semantics
    assert "semantic_annotations" in CURRENT_SCHEMA.tables
    assert "class SemanticCapabilityDomain" in semantics
    assert "semantic_resource_facts" in semantics
    assert "_annotation_issue" in semantics
    assert "_bind_current_evidence" in semantics
    assert "render_semantic_recall" in context
    assert "semantic_declarations(identity.id, store)" in embedded
    assert "owner_management_locks" in embedded
    assert "MEMORY_DOMAIN_OWNER_ID: memory_lock" in embedded
    assert "SKILL_DOMAIN_OWNER_ID: skill_lock" in embedded
    assert "_mutation_lock" not in (PACKAGE / "capability_runtime.py").read_text(
        encoding="utf-8"
    )
    controller = (PACKAGE / "tui" / "controller.py").read_text(encoding="utf-8")
    assert "/memory [show <semantic-id>|edit|delete <semantic-id>]" in controller
    assert "/knowledge" not in _python_text(PACKAGE)

    expected = {
        "list_semantic_annotations",
        "read_semantic_annotation",
        "save_semantic_annotation",
        "delete_semantic_annotation",
    }
    assert expected <= _class_methods(PACKAGE / "agent.py", "Agent")
    assert expected <= _class_methods(
        PACKAGE / "hosting" / "embedded.py", "EmbeddedAgent"
    )
    for forbidden in (
        "BackgroundAgentLoop",
        "KnowledgeGraph",
        "LearningRuntime",
        "MemoryProvider",
        "SemanticExecutorKernel",
        "VectorStore",
        "reviewed_document",
    ):
        assert forbidden not in _python_text(PACKAGE)


def test_durable_state_contract_composes_domain_owned_interfaces():
    from daita.artifacts.store import ArtifactRegistry
    from daita.catalog.protocols import CatalogStore
    from daita.jobs.owner import JobStore
    from daita.loop.driver import TranscriptStore
    from daita.routines.owner import RoutineStore, RoutineSupervisorStore
    from daita.storage.protocols import StateStore

    state_store_mro = inspect.getmro(StateStore)
    for contract in (
        ArtifactRegistry,
        CatalogStore,
        JobStore,
        TranscriptStore,
        RoutineStore,
        RoutineSupervisorStore,
    ):
        assert contract in state_store_mro
    inherited = set().union(
        *(
            {
                name
                for name, member in vars(base).items()
                if callable(member) and not name.startswith("_")
            }
            for base in state_store_mro[1:]
        )
    )
    declared = _class_methods(PACKAGE / "storage/protocols.py", "StateStore")
    assert declared & inherited == set()
    for path in ("jobs/supervisor.py", "routines/supervisor.py"):
        assert "storage.sqlite" not in _imports(PACKAGE / path)
        assert "storage.protocols" not in _imports(PACKAGE / path)
    assert "sqlite" not in _imports(PACKAGE / "storage/protocols.py")


def test_state_backends_share_domain_operations_without_driver_dependencies():
    from daita.storage.sql import SQLStateStore
    from daita.storage.sqlite import SQLiteStateStore

    assert issubclass(SQLiteStateStore, SQLStateStore)
    for name in _class_methods(PACKAGE / "storage/sql.py", "SQLStateStore"):
        if not name.startswith("_") and name != "close":
            assert getattr(SQLiteStateStore, name) is getattr(SQLStateStore, name)
    for module in ("storage/sql.py", "storage/sql_jobs.py"):
        assert not _imports(PACKAGE / module) & {
            "sqlite",
            "sqlite3",
            "psycopg",
            "psycopg_pool",
        }


def _string_literals(path: Path) -> Iterable[tuple[int, str]]:
    """Every string literal; an f-string's substitutions read as ``{}``."""
    parts: set[int] = set()
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.JoinedStr):
            parts.update(id(value) for value in node.values)
            yield node.lineno, "".join(
                str(value.value) if isinstance(value, ast.Constant) else "{}"
                for value in node.values
            )
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in parts
        ):
            yield node.lineno, node.value


def test_shared_sql_layer_leaves_sqlite_only_sql_to_the_dialect():
    # Custom adapters run this SQL unchanged; SQLite-only constructs belong to
    # the dialect hooks on SQLConnection, and conflict targets to conflict().
    sqlite_only = re.compile(
        r"\b(rowid|json_extract|pragma|insert\s+or|glob|sqlite_master)\b"
        r"|\bon\s+conflict\s*\((?!\{\})",
        re.IGNORECASE,
    )
    storage = PACKAGE / "storage"
    shared = (
        storage / "sql.py",
        storage / "catalog_rows.py",
        *storage.glob("sql_*.py"),
    )
    hits = [
        f"{path.name}:{line}: {match.group(0)}"
        for path in shared
        for line, text in _string_literals(path)
        if (match := sqlite_only.search(text))
    ]
    assert hits == []


def test_semantic_maintenance_is_read_time_and_evaluation_is_caller_owned():
    semantics = (PACKAGE / "semantics.py").read_text(encoding="utf-8")
    context = (PACKAGE / "context.py").read_text(encoding="utf-8")
    runtime = (PACKAGE / "capability_runtime.py").read_text(encoding="utf-8")
    storage = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((PACKAGE / "storage").glob("sql*.py"))
    )
    evaluation = (PACKAGE / "evaluation.py").read_text(encoding="utf-8")
    package_text = _python_text(PACKAGE)

    assert _class_owners("AgentLoop") == {"loop/driver.py"}
    assert _class_owners("CapabilityRuntime") == {"capability_runtime.py"}
    assert _class_owners("SQLiteStateStore") == {"storage/sqlite.py"}
    assert "semantic_duplicate_identity" in semantics
    assert "SEMANTIC_MAINTENANCE_MAX_NOTICES" in semantics
    assert "semantic-maintenance" in semantics
    assert "review material only" in context
    assert "_decorate_view" in semantics
    assert "select_explicit_learning_run" not in semantics
    assert "_explicit_learning_runs" not in semantics
    session = (PACKAGE / "loop" / "session.py").read_text(encoding="utf-8")
    assert "explicit_learning" in session
    assert "_maintenance_requested" in semantics
    for capability_id in (
        "semantics.list",
        "semantics.view",
        "semantics.save",
        "semantics.delete",
    ):
        assert capability_id not in runtime
    assert "semantic_annotations" in storage
    assert "learning_candidates" not in CURRENT_SCHEMA.tables
    assert "evaluation" not in storage.lower()
    assert "telemetry" not in storage.lower()
    assert "from .storage" not in evaluation
    assert "import sqlite3" not in evaluation.lower()
    assert "raw_prompt" not in evaluation.lower()
    assert "tool_arguments" not in evaluation.lower()

    for forbidden in (
        "class BackgroundReviewer",
        "class CandidateStore",
        "class LearningRuntime",
        "class ReviewScheduler",
        "class SemanticExecutorKernel",
        "class TelemetryStore",
        "class VectorRetriever",
        "CREATE TABLE telemetry",
        "/review-learning",
        "/knowledge",
    ):
        assert forbidden not in package_text


async def test_every_composed_builtin_effect_uses_preflight_and_one_runtime_branch(
    tmp_path,
):
    agent = await daita.Agent.create(
        "write-architecture", root=tmp_path, workspace=workspace_for(tmp_path)
    )
    try:
        registry = agent._embedded._capabilities
        effect_tools = set()
        for name in registry.tool_names:
            _, capability = registry.resolve_tool(name)
            if capability.operational_effect is OperationalEffect.NONE:
                continue
            effect_tools.add(name)
            _, executor = registry.resolve_execution(capability.id)
            assert callable(getattr(executor, "preflight", None))
        assert effect_tools == {
            "artifact_save_local",
            "artifact_set_export_location",
            "data_write",
            "file_edit",
            "job_cancel",
            "job_start",
            "memory_set",
            "routine_control",
            "routine_save",
            "semantic_save",
            "skill_save",
            "source_connect",
        }
    finally:
        await agent.close()


async def test_database_writes_register_only_the_relational_write_slice(
    tmp_path,
):
    agent = await daita.Agent.create(
        "database-write-phase-two",
        root=tmp_path,
        workspace=workspace_for(tmp_path),
    )
    try:
        registry = agent._embedded._capabilities
        capability_ids = {
            capability_id
            for name in registry.tool_names
            for capability_id in registry.tool_capability_ids(name)
        }
        preview_capability = "data.preview_write"
        update_tool = "data_write"
        update_capability = "data.write"
        forbidden_tools = {
            "data_preview_sqlite_update",
            "data_update_sqlite",
        }
        forbidden_capabilities = {
            "data.sqlite.update_impact",
            "data.sqlite.update",
        }

        assert "data_update_rows" not in registry.tool_names
        assert "data_upsert_rows" not in registry.tool_names
        preview = registry.resolve_tool_mode(update_tool, "preview")[1]
        assert preview.id == preview_capability
        assert preview.access_mode is AccessMode.READ
        assert preview.operational_effect is OperationalEffect.NONE
        assert update_tool in registry.tool_names
        update = registry.resolve_tool_mode(update_tool, "apply")[1]
        assert update.id == update_capability
        assert registry.resolve_tool(update_tool)[1].id == update_capability
        assert update.access_mode is AccessMode.WRITE
        assert update.operational_effect is OperationalEffect.MUTATE_DATA
        _, update_executor = registry.resolve_execution(update.id)
        assert callable(getattr(update_executor, "preflight", None))
        assert forbidden_tools.isdisjoint(registry.tool_names)
        assert forbidden_capabilities.isdisjoint(capability_ids)

        controller = (PACKAGE / "domains" / "data" / "controller.py").read_text(
            encoding="utf-8"
        )
        runtime = (PACKAGE / "capability_runtime.py").read_text(encoding="utf-8")
        package_text = _python_text(PACKAGE)
        for dormant_name in forbidden_tools | forbidden_capabilities:
            assert f'"{dormant_name}"' not in package_text
            assert f"'{dormant_name}'" not in package_text
        assert "class RelationalWriteExecutor" in package_text
        write_backend = (PACKAGE / "adapters" / "postgresql_write.py").read_text(
            encoding="utf-8"
        )
        assert "start_effect_receipt" in runtime
        assert "start_effect_receipt" not in write_backend
        assert "finish_effect_receipt" in runtime
        assert "finish_effect_receipt" not in write_backend
        assert "effect_receipts" not in write_backend
        assert "SideEffectExecutor" not in write_backend
        assert "approval_handler" not in write_backend
        assert "_execute_side_effect" in runtime
        assert "ApprovalRequest" in runtime
        capabilities_owner = (
            PACKAGE / "domains" / "data" / "capabilities.py"
        ).read_text(encoding="utf-8")
        assert "backend.apply(" in capabilities_owner
        assert "backend.apply(" not in controller
        assert ".execute_update(" not in (PACKAGE / "loop" / "driver.py").read_text(
            encoding="utf-8"
        )
        assert "pending_database_write" not in package_text
        assert "database_write_events" not in package_text
        assert "DbRuntime" not in package_text
        assert "RuntimeKernel" not in package_text
        for method in (
            "inspect_source_permissions",
            "preview_source_permissions",
            "apply_source_permissions",
        ):
            assert method in _class_methods(PACKAGE / "agent.py", "Agent")
            assert method in _class_methods(
                PACKAGE / "hosting" / "embedded.py", "EmbeddedAgent"
            )
            assert method not in controller
            assert method not in (PACKAGE / "context.py").read_text(encoding="utf-8")
    finally:
        await agent.close()


def test_database_write_control_plane_keeps_current_owners():
    agent_methods = _class_methods(PACKAGE / "agent.py", "Agent")
    embedded_methods = _class_methods(
        PACKAGE / "hosting" / "embedded.py",
        "EmbeddedAgent",
    )
    backend_methods = _class_methods(
        PACKAGE / "adapters" / "postgresql_write.py",
        "PostgreSQLWriteBackend",
    )
    controller = (PACKAGE / "domains" / "data" / "controller.py").read_text(
        encoding="utf-8"
    )
    context = (PACKAGE / "context.py").read_text(encoding="utf-8")
    cli = (PACKAGE / "cli.py").read_text(encoding="utf-8")
    terminal = (PACKAGE / "terminal.py").read_text(encoding="utf-8")
    tui_commands = (PACKAGE / "tui" / "commands.py").read_text(encoding="utf-8")
    tui_controller = (PACKAGE / "tui" / "controller.py").read_text(encoding="utf-8")

    assert "relational_write_readiness" in agent_methods
    assert "relational_write_readiness" in embedded_methods
    assert "relational_write_readiness" in backend_methods
    assert _class_owners("RelationalWriteReadiness") == {"adapters/postgresql_write.py"}
    assert "relational_write_readiness" not in controller
    assert "relational_write_readiness" not in context
    assert ".relational_write_readiness(" in cli
    assert ".relational_write_readiness(" not in terminal
    assert "inspect_source_permissions" in tui_controller
    assert "preview_source_permissions" in tui_controller
    assert "apply_source_permissions" in tui_controller
    assert '"/source permissions"' in tui_commands
    for obsolete_terminal_command in (
        "/source write inspect",
        "/source write enable",
        "/source write disable",
        "/source write readiness",
    ):
        assert obsolete_terminal_command not in terminal
        assert obsolete_terminal_command not in tui_commands
    production = _python_text(PACKAGE)
    for administration in (
        "CREATE ROLE daita_writer",
        "GRANT CONNECT ON DATABASE",
        "administrator_password",
    ):
        assert administration not in production
    for later_phase in (
        "data_insert_postgresql",
        "data_delete_postgresql",
        "execute_postgresql_sql",
        "reconcile_database_write",
    ):
        assert later_phase not in production


def test_artifact_continuity_uses_current_context_and_export_owners():
    controller = (PACKAGE / "domains" / "data" / "controller.py").read_text(
        encoding="utf-8"
    )
    context = (PACKAGE / "context.py").read_text(encoding="utf-8")
    exports = (PACKAGE / "domains" / "data" / "export_capabilities.py").read_text(
        encoding="utf-8"
    )
    for obsolete in (
        "_explicit_artifact_request",
        "_explicit_default_location_request",
        "_ARTIFACT_ACTION_WORDS",
        "_ARTIFACT_OBJECT_WORDS",
        "_intent_clauses",
    ):
        assert obsolete not in controller
    for obsolete_history_owner in (
        "ARTIFACT_DELIVERY_RECEIPT_OUTPUT_KIND",
        "DOCUMENT_CREATE_OUTPUT_KIND",
        "TABULAR_EXPORT_OUTPUT_KIND",
        "LOCAL_FILE_COPY_OUTPUT_KIND",
    ):
        assert obsolete_history_owner not in context
    assert 'ARTIFACT_LIST_TOOL_NAME = "artifact_list"' in exports
    assert 'ARTIFACT_READ_TOOL_NAME = "artifact_read"' in exports
    assert 'ARTIFACT_CREATE_TOOL_NAME = "artifact_create"' in exports
    assert "artifact_list" not in (PACKAGE / "agent.py").read_text(encoding="utf-8")
    assert "artifact_list" not in (PACKAGE / "hosting" / "embedded.py").read_text(
        encoding="utf-8"
    )
    assert "artifact_list" not in (PACKAGE / "cli.py").read_text(encoding="utf-8")


def test_job_scope_has_one_agent_owner_and_no_conversation_gate():
    capabilities = (PACKAGE / "jobs" / "capabilities.py").read_text(encoding="utf-8")
    owner = (PACKAGE / "jobs" / "owner.py").read_text(encoding="utf-8")
    models = (PACKAGE / "jobs" / "models.py").read_text(encoding="utf-8")
    embedded = (PACKAGE / "hosting" / "embedded.py").read_text(encoding="utf-8")

    for obsolete in (
        "def _conversation(",
        "_load_scoped",
        "job_owner_conversation_scope",
        "not available in this conversation scope",
    ):
        assert obsolete not in capabilities + owner
    assert "conversation_id" in capabilities
    assert "conversation_id" in models
    assert (
        "conversation_id: str | None = None"
        not in owner.split("class JobOwner:", 1)[1].split("async def inspect", 1)[1]
    )
    assert "JobCapabilityDomain(job_declaration_bundle, job_owner)" in embedded
    assert "ToolLoadMode.PINNED" in capabilities
    assert "ToolLoadMode.ON_DEMAND" in capabilities
    assert "capability.operational_effect is OperationalEffect.NONE" in capabilities


def test_exact_artifact_read_is_agent_owned_while_list_and_convert_stay_conversation_scoped():
    exports = (PACKAGE / "domains" / "data" / "export_capabilities.py").read_text(
        encoding="utf-8"
    )
    assert "payload = await self._artifacts.read(artifact_id)" in exports
    assert "exact known artifact owned by" in exports
    conversation_capabilities = exports.split(
        "_CONVERSATION_ARTIFACT_CAPABILITIES =", 1
    )[1].split("_ARTIFACT_PRODUCER_CAPABILITIES", 1)[0]
    assert "ARTIFACT_LIST_CAPABILITY_ID" in conversation_capabilities
    assert "ARTIFACT_CONVERT_CAPABILITY_ID" in conversation_capabilities
    assert "ARTIFACT_READ_CAPABILITY_ID" not in conversation_capabilities
    assert "await self._artifacts.find_ref(artifact_id)" in exports
    assert "else await self._current_ref(run, artifact_id)" in exports


def test_observation_owners_keep_tool_events_out_of_loop_and_storage():
    storage = _python_text(PACKAGE / "storage")
    runtime = (PACKAGE / "capability_runtime.py").read_text(encoding="utf-8")
    loop = (PACKAGE / "loop" / "driver.py").read_text(encoding="utf-8")

    assert "AgentEvent" not in storage
    assert "AgentEventKind.TOOL_STARTED" in runtime
    assert "AgentEventKind.TOOL_COMPLETED" in runtime
    assert "AgentEventKind.APPROVAL_REQUESTED" in runtime
    assert "AgentEventKind.APPROVAL_DECIDED" in runtime
    assert "AgentEventKind.TOOL_STARTED" not in loop
    assert "AgentEventKind.TOOL_COMPLETED" not in loop
    assert "AgentEventKind.APPROVAL_REQUESTED" not in loop
    assert "AgentEventKind.APPROVAL_DECIDED" not in loop


def test_approval_contracts_have_one_runtime_boundary_owner():
    assert _class_owners("ApprovalDecision") == {"capabilities.py"}
    assert _class_owners("ApprovalRequest") == {"capabilities.py"}
    assert _class_owners("ApprovalHandler") == {"capabilities.py"}
    assert _class_owners("SideEffectExecutor") == {"capabilities.py"}
    assert _class_owners("CapabilityRuntime") == {"capability_runtime.py"}


def test_conversations_add_grouping_without_a_runtime_or_history_system():
    text = _python_text(PACKAGE)
    for term in (
        "BackgroundWorker",
        "CompressionCheckpoint",
        "ConversationManager",
        "ConversationRuntime",
        "ConversationSearch",
        "ConversationSummary",
        "ConversationWorker",
        "EventStore",
        "PendingApproval",
        "PersistedApproval",
        "ResumeRuntime",
        "ResumeState",
        "SearchIndex",
        "SessionManager",
    ):
        assert term not in text


def test_cli_remains_a_presentation_over_the_public_agent_api():
    path = PACKAGE / "cli.py"
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)

    forbidden_import_roots = {
        "adapters",
        "capabilities",
        "catalog",
        "domains",
        "hosting",
        "loop",
        "storage",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden_import_roots
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "sqlite3" for alias in node.names)

    for forbidden in (
        "._embedded",
        "CapabilityRegistry",
        "CapabilityRuntime",
        "executor.execute(",
        "resolve_execution(",
        "SQLiteStateStore",
    ):
        assert forbidden not in text

    public_methods = {
        method
        for method in _class_methods(PACKAGE / "agent.py", "Agent")
        if not method.startswith("_")
    }
    agent_calls = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "agent"
    }
    assert agent_calls <= public_methods


def test_terminal_application_remains_a_presentation_over_the_public_agent_api():
    tui_root = PACKAGE / "tui"
    text = _python_text(tui_root)
    tree = ast.parse(text)

    forbidden_import_roots = {
        "adapters",
        "catalog",
        "domains",
        "hosting",
        "loop",
        "storage",
    }
    for path in tui_root.rglob("*.py"):
        module_tree = _tree(path)
        for node in ast.walk(module_tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if node.module.startswith("daita."):
                    root = node.module.split(".")[1]
                assert root not in forbidden_import_roots
            if isinstance(node, ast.Import):
                assert all(
                    alias.name.split(".")[0] not in {"asyncpg", "keyring", "sqlite3"}
                    for alias in node.names
                )

    for forbidden in (
        "._embedded",
        "AgentLoop",
        "CapabilityRegistry",
        "CapabilityRuntime",
        "ResourceAdapter",
        "SQLiteStateStore",
        "agent.toml",
        "state.db",
        "CommandRegistry",
        "ConversationRuntime",
        "ReadinessService",
        "SessionManager",
        "Workflow",
    ):
        assert forbidden not in text

    public_methods = {
        method
        for method in _class_methods(PACKAGE / "agent.py", "Agent")
        if not method.startswith("_")
    }
    agent_calls = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "agent"
    }
    # The host client adds only the allowlisted members Agent cannot have.
    assert agent_calls <= public_methods | CLIENT_ONLY_MEMBERS
    assert {
        "catalog_preview",
        "conversation_exists",
        "refresh_source",
    } <= public_methods
    assert not (PACKAGE / "terminal_tui.py").exists()
    assert not (PACKAGE / "terminal_selection.py").exists()
    assert not (PACKAGE / "terminal_transcript.py").exists()


def test_textual_and_rich_stay_behind_the_interactive_entry_boundary():
    owners = {
        path.relative_to(PACKAGE).as_posix()
        for path in PACKAGE.rglob("*.py")
        if "prompt_toolkit" in path.read_text(encoding="utf-8")
    }
    assert owners == set()

    textual_owners = {
        path.relative_to(PACKAGE).as_posix()
        for path in PACKAGE.rglob("*.py")
        if any(
            line.lstrip().startswith(("from textual", "import textual"))
            for line in path.read_text(encoding="utf-8").splitlines()
        )
    }
    assert textual_owners
    assert all(
        owner.startswith("tui/") or owner == "terminal.py" for owner in textual_owners
    )
    assert "cli.py" not in textual_owners
    terminal_tree = ast.parse((PACKAGE / "terminal.py").read_text(encoding="utf-8"))
    top_level = {
        node.module
        for node in terminal_tree.body
        if isinstance(node, ast.ImportFrom) and node.module
    } | {
        alias.name
        for node in terminal_tree.body
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "textual" not in top_level
    assert not any(
        module == "textual" or (module or "").startswith("textual.")
        for module in top_level
    )
    tree = ast.parse((PACKAGE / "terminal.py").read_text(encoding="utf-8"))
    assert any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "_load_textual_app"
        for node in tree.body
    )


def test_cli_has_no_legacy_interactive_chat_controller():
    tree = ast.parse((PACKAGE / "cli.py").read_text(encoding="utf-8"))
    top_level_names = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    }
    top_level_names.update(
        target.id
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    )
    assert {
        "_SKILL_DESCRIPTION_PLACEHOLDER",
        "_SKILL_INSTRUCTIONS_PLACEHOLDER",
        "_BUILTIN_CHAT_COMMANDS",
        "_SourceSummary",
        "_source_lines",
        "_resume_command",
        "_write_sources",
        "_write_resume",
        "_ChatTotals",
        "_write_startup",
        "_write_help",
        "_write_memory",
        "_write_skills",
        "_write_skill",
        "_create_skill",
        "_create_skill_wizard",
        "_confirm_skill_deletion",
        "_handle_knowledge_chat_command",
        "_skill_invocation_message",
    }.isdisjoint(top_level_names)


def test_textual_presentation_has_one_owner_per_concern():
    assert _class_owners("ClipboardResult") == {"tui/clipboard.py"}
    assert _class_owners("ToolCardState") == {"tui/models.py"}
    assert _class_owners("DaitaApp") == {"tui/app.py"}
    assert _class_owners("PresentationController") == {"tui/controller.py"}
    assert _class_owners("ApprovalPanel") == {"tui/widgets/approval.py"}
    assert _class_owners("TranscriptView") == {"tui/widgets/transcript.py"}
    assert _class_owners("RunObserver") == {"tui/observer.py"}


def test_rich_is_not_imported_outside_the_textual_boundary():
    owners = {
        path.relative_to(PACKAGE).as_posix()
        for path in PACKAGE.rglob("*.py")
        if any(
            line.lstrip().startswith(("from rich", "import rich"))
            for line in path.read_text(encoding="utf-8").splitlines()
        )
    }
    assert all(owner.startswith("tui/") for owner in owners)


def test_clipboard_stays_truthful_and_out_of_durable_owners():
    clipboard = (PACKAGE / "tui" / "clipboard.py").read_text(encoding="utf-8")
    storage = _python_text(PACKAGE / "storage")
    loop = _python_text(PACKAGE / "loop")
    assert _class_owners("ClipboardResult") == {"tui/clipboard.py"}
    assert "OSC 52" not in storage + loop
    tree = ast.parse(clipboard)
    top_level_imports = {
        node.module
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module
    } | {
        alias.name
        for node in tree.body
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "subprocess" not in top_level_imports
    pbcopy = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "copy_with_pbcopy"
    )
    assert any(
        isinstance(node, ast.Import)
        and any(alias.name == "subprocess" for alias in node.names)
        for node in ast.walk(pbcopy)
    )


def test_streaming_keeps_partial_state_disposable_and_provider_neutral():
    loop = (PACKAGE / "loop" / "driver.py").read_text(encoding="utf-8")
    app = (PACKAGE / "tui" / "app.py").read_text(encoding="utf-8")
    observation = (PACKAGE / "observation.py").read_text(encoding="utf-8")
    storage = _python_text(PACKAGE / "storage")

    assert "ModelStreamCompleted" in loop
    assert "ModelTextDelta" in loop
    assert "stream_model_calls" in loop
    assert "assistant.partial" in app
    assert "MODEL_TEXT_DELTA" in observation
    assert "assistant.partial" not in storage
    assert "MODEL_TEXT_DELTA" not in storage
    for provider in ("openai", "anthropic", "gemini", "grok", "ollama"):
        assert provider not in loop.lower()

    top_level_imports = _imports(PACKAGE / "tui" / "app.py")
    assert not any(
        module == sdk or module.startswith(f"{sdk}.")
        for module in top_level_imports
        for sdk in ("openai", "anthropic", "google", "google.genai")
    )


def test_native_stream_grammars_end_inside_provider_adapters():
    provider_root = PACKAGE / "llm" / "providers"
    owners = {
        "response.output_text.delta": (provider_root / "openai" / "stream.py",),
        "content_block_delta": (provider_root / "anthropic" / "stream.py",),
        "contentBlockDelta": (provider_root / "bedrock" / "stream.py",),
        "generate_content_stream": (
            provider_root / "gemini" / "adapter.py",
            provider_root / "gemini" / "stream.py",
        ),
        "stream_options": (
            provider_root / "openai_compatible" / "adapter.py",
            provider_root / "openai_compatible" / "stream.py",
        ),
    }
    generic_runtime = "\n".join(
        (
            (PACKAGE / "loop" / "driver.py").read_text(encoding="utf-8"),
            (PACKAGE / "llm" / "routing.py").read_text(encoding="utf-8"),
            (PACKAGE / "observation.py").read_text(encoding="utf-8"),
            _python_text(PACKAGE / "storage"),
        )
    )

    for native_marker, owner_paths in owners.items():
        owner_text = "\n".join(
            owner.read_text(encoding="utf-8") for owner in owner_paths
        )
        assert native_marker in owner_text
        assert native_marker not in generic_runtime

    for specialization in ("grok.py", "ollama.py"):
        text = (provider_root / specialization).read_text(encoding="utf-8")
        assert "OpenAICompatibleProvider" in text
        assert "async def stream(" not in text


def test_substantial_provider_families_are_cohesive_packages():
    provider_root = PACKAGE / "llm" / "providers"
    expected = {
        "openai": {"__init__.py", "adapter.py", "messages.py", "stream.py"},
        "anthropic": {
            "__init__.py",
            "adapter.py",
            "messages.py",
            "stream.py",
            "usage.py",
        },
        "gemini": {"__init__.py", "adapter.py", "messages.py", "stream.py"},
        "bedrock": {
            "__init__.py",
            "adapter.py",
            "discovery.py",
            "identity.py",
            "messages.py",
            "stream.py",
        },
        "openai_compatible": {
            "__init__.py",
            "adapter.py",
            "messages.py",
            "stream.py",
        },
        "subscription_cli": {
            "__init__.py",
            "claude.py",
            "envelope.py",
            "grok.py",
            "process.py",
        },
    }
    for family, filenames in expected.items():
        path = provider_root / family
        assert {item.name for item in path.iterdir() if item.is_file()} == filenames

    superseded = {
        "openai.py",
        "anthropic.py",
        "gemini.py",
        "openai_compatible.py",
        "subscription_cli.py",
    }
    assert not superseded & {
        item.name for item in provider_root.iterdir() if item.is_file()
    }


def test_provider_definitions_are_the_only_generic_provider_catalog():
    definitions = (PACKAGE / "llm" / "provider_definitions.py").read_text(
        encoding="utf-8"
    )
    factory = (PACKAGE / "llm" / "factory.py").read_text(encoding="utf-8")
    embedded = (PACKAGE / "hosting" / "embedded.py").read_text(encoding="utf-8")
    tui_models = (PACKAGE / "tui" / "models.py").read_text(encoding="utf-8")
    onboarding = (PACKAGE / "tui" / "screens" / "onboarding.py").read_text(
        encoding="utf-8"
    )

    assert _class_owners("ProviderDefinition") == {"llm/provider_definitions.py"}
    assert "PROVIDER_DEFINITIONS" in definitions
    assert "provider_definition(" in factory
    assert "provider_definition(" in embedded
    assert "PROVIDER_PRESENTATION" in tui_models
    assert "provider_definition(" in onboarding
    for obsolete in (
        "_BUILTIN_PROVIDERS",
        "_SUBSCRIPTION_PROVIDERS",
        "_SUBSCRIPTION_CREDENTIAL_PROVIDERS",
        "_fixed_endpoint",
        "_subscription_auth_only",
    ):
        assert obsolete not in factory + embedded + tui_models + onboarding
    for provider in (
        "openai",
        "anthropic",
        "gemini",
        "grok",
        "ollama",
        "codex",
        "claude-code",
        "grok-build",
        "bedrock",
    ):
        assert f'provider_name == "{provider}"' not in factory


def test_subscription_process_and_envelope_have_single_owners():
    process_owner = "llm/providers/subscription_cli/process.py"
    assert _class_owners("_Command") == {process_owner}
    assert _class_owners("_CompletedCommand") == {process_owner}
    assert _class_owners("_SubscriptionExecution") == {process_owner}
    facade = (
        PACKAGE / "llm" / "providers" / "subscription_cli" / "__init__.py"
    ).read_text(encoding="utf-8")
    assert "create_subprocess_exec" not in facade
    assert "_decode_model_output" not in facade


def test_schema_multi_selector_has_no_data_runtime_or_persisted_state_owner():
    selector_path = PACKAGE / "tui" / "screens" / "selection.py"
    selector_tree = _tree(selector_path)
    imported_modules = {
        node.module
        for node in ast.walk(selector_tree)
        if isinstance(node, ast.ImportFrom) and node.module
    } | {
        alias.name
        for node in ast.walk(selector_tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    forbidden_fragments = (
        "adapters",
        "capabilities",
        "catalog",
        "executors",
        "loop",
        "postgresql",
        "storage",
    )
    assert not any(
        any(fragment in module.split(".") for fragment in forbidden_fragments)
        for module in imported_modules
    )
    assert _class_owners("SelectionScreen") == {"tui/screens/selection.py"}

    storage = _python_text(PACKAGE / "storage").casefold()
    for persisted_state in (
        "checked_state",
        "highlight_position",
        "onboarding_state",
        "readiness_state",
        "selected_schema",
        "selector_position",
    ):
        assert persisted_state not in storage


def test_catalog_summary_is_not_loop_or_storage_state():
    assert _class_owners("CatalogSummary") == {"catalog/models.py"}
    loop = _python_text(PACKAGE / "loop")
    storage = _python_text(PACKAGE / "storage")
    for field_name in (
        "active_source_count",
        "latest_successful_sync_completed_at",
        "relationship_count",
    ):
        assert field_name not in loop
    assert "readiness_state" not in storage.lower()


def test_catalog_describe_extends_existing_catalog_and_capability_owners():
    assert _class_owners("CatalogSchemaRequest") == {"catalog/models.py"}
    service_methods = _class_methods(
        PACKAGE / "catalog" / "service.py",
        "CatalogService",
    )
    assert "schema_slice" in service_methods
    capabilities = (PACKAGE / "catalog" / "capabilities.py").read_text(encoding="utf-8")
    embedded = (PACKAGE / "hosting" / "embedded.py").read_text(encoding="utf-8")
    loop = _python_text(PACKAGE / "loop")
    assert 'name="catalog_describe"' in capabilities
    assert 'CATALOG_DESCRIBE_EVIDENCE_KIND = "catalog.description"' in capabilities
    for removed in ("catalog_schema", "catalog_inspect", "catalog_traverse"):
        assert f'name="{removed}"' not in capabilities
    assert "catalog_declarations(" in embedded
    assert "catalog_service = CatalogService(store, store)" in embedded
    assert "catalog_describe" not in loop
    for prohibited in (
        "CatalogSchemaCache",
        "CatalogSearchService",
        "SchemaGraph",
        "VectorStore",
    ):
        assert prohibited not in _python_text(PACKAGE)


def test_catalog_is_stored_per_resource_without_a_decoded_cache():
    protocol_methods = _class_methods(
        PACKAGE / "catalog" / "protocols.py",
        "CatalogStore",
    )
    assert {"commit_catalog", "search_catalog", "current_syncs"} <= protocol_methods
    assert (
        not {
            "commit_snapshot",
            "list_current_snapshot_refs",
            "load_current_snapshot",
        }
        & protocol_methods
    )
    storage = _python_text(PACKAGE / "storage")
    assert "_decoded_catalog_snapshots" not in storage
    for prohibited in (
        "CatalogSchemaCache",
        "CatalogSearchService",
        "SchemaGraph",
        "VectorStore",
    ):
        assert prohibited not in _python_text(PACKAGE)


def test_catalog_indexed_retrieval_is_private_and_catalog_owned():
    protocol_methods = _class_methods(
        PACKAGE / "catalog" / "protocols.py",
        "CatalogStore",
    )
    storage_methods = _class_methods(
        PACKAGE / "storage" / "sqlite.py",
        "SQLiteStateStore",
    )
    storage = (PACKAGE / "storage" / "sqlite.py").read_text(encoding="utf-8")
    loop = _python_text(PACKAGE / "loop")

    assert "search" not in protocol_methods
    assert "search" not in storage_methods
    service_class = next(
        node
        for node in _tree(PACKAGE / "catalog" / "service.py").body
        if isinstance(node, ast.ClassDef) and node.name == "CatalogService"
    )
    init = next(
        node
        for node in service_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    kept = [node.value for node in ast.walk(init) if isinstance(node, ast.Assign)]
    # The service reads the store on every call and keeps no per-source cache.
    assert not any(isinstance(value, (ast.Dict, ast.List, ast.Set)) for value in kept)
    assert "_catalog_search_reason" not in storage
    assert "CatalogSearchHit" not in storage
    assert "CatalogMatchOutcome" not in loop
    assert "TargetPosture" not in _python_text(PACKAGE)
    assert "target_posture" not in _python_text(PACKAGE)
    assert "ClarificationRequiredError" not in _python_text(PACKAGE)
    assert "clarification_required" not in _python_text(PACKAGE)
    for prohibited in (
        "CatalogSearchService",
        "SourceRouter",
        "SelectedSource",
        "SelectedSourceState",
        'name="catalog_resolve"',
    ):
        assert prohibited not in _python_text(PACKAGE)


def test_catalog_bounded_traversal_is_catalog_owned_and_not_storage_owned():
    protocol_methods = _class_methods(
        PACKAGE / "catalog" / "protocols.py",
        "CatalogStore",
    )
    storage_methods = _class_methods(
        PACKAGE / "storage" / "sqlite.py",
        "SQLiteStateStore",
    )
    service = (PACKAGE / "catalog" / "service.py").read_text(encoding="utf-8")
    storage = (PACKAGE / "storage" / "sqlite.py").read_text(encoding="utf-8")
    loop = _python_text(PACKAGE / "loop")

    assert "traverse" not in protocol_methods
    assert "traverse" not in storage_methods
    assert "load_relationships" not in protocol_methods
    assert "load_relationships" not in storage_methods
    assert "distance_by_resource" in service
    assert "parents_by_resource" in service
    assert "deque(admitted_sources)" in service
    assert "CatalogPath" not in storage
    assert "CatalogPathStep" not in storage
    assert "distance_by_resource" not in storage
    assert "CatalogTraversalRequest" not in storage
    assert "CatalogTraversalRequest" not in loop


def test_cli_adds_no_parallel_state_approval_or_observation_owner():
    cli_tree = ast.parse((PACKAGE / "cli.py").read_text(encoding="utf-8"))
    cli_classes = {
        node.name for node in ast.walk(cli_tree) if isinstance(node, ast.ClassDef)
    }
    assert cli_classes.isdisjoint(
        {
            "ApprovalService",
            "ApprovalStore",
            "CommandRegistry",
            "ConversationRuntime",
            "EventDispatcher",
            "EventStore",
            "Session",
            "SessionManager",
        }
    )

    conversation_state_fields = {
        node.target.id
        for class_node in ast.walk(cli_tree)
        if isinstance(class_node, ast.ClassDef)
        for node in class_node.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and "conversation" in node.target.id
    }
    assert conversation_state_fields <= {"conversation_id"}
    assert _class_owners("ApprovalHandler") == {"capabilities.py"}
    assert _class_owners("AgentObserver") == {"observation.py"}


def test_pricing_semantics_have_one_provider_neutral_owner():
    assert _class_owners("CostEstimate") == {"llm/pricing.py"}
    assert _class_owners("CostComponent") == {"llm/pricing.py"}
    models = (PACKAGE / "llm" / "models.py").read_text(encoding="utf-8")
    loop = _python_text(PACKAGE / "loop").lower()
    pricing = (PACKAGE / "llm" / "pricing.py").read_text(encoding="utf-8").lower()
    # Requests carry an allowance; returned usage still has one CostEstimate.
    for node in ast.walk(ast.parse(models)):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            assert node.target.id != "estimated_cost_usd"
    assert "cost_per_million" not in models
    for provider in ("openai", "anthropic", "gemini", "grok", "ollama"):
        assert provider not in loop
        assert provider not in pricing


def test_agent_home_journal_and_codecs_have_one_append_only_storage_owner():
    pragma_owners = {
        path.relative_to(PACKAGE).as_posix()
        for path in PACKAGE.rglob("*.py")
        if "PRAGMA user_version" in path.read_text(encoding="utf-8")
    }
    assert pragma_owners == set()
    migration_files = {
        path.name for path in (PACKAGE / "storage" / "home_migrations").glob("*.py")
    }
    assert migration_files == {
        "__init__.py",
        "baseline.py",
        "models.py",
        "registry.py",
        "revision_0001.py",
        "revision_0001_schema.py",
        "revision_0002.py",
        "revision_0002_conversion.py",
        "revision_0002_legacy_autonomy.py",
        "revision_0002_legacy_autonomy_codecs.py",
        "revision_0002_legacy_delivery.py",
        "revision_0002_legacy_job_codecs.py",
        "revision_0002_legacy_jobs.py",
        "revision_0003.py",
        "revision_0004.py",
    }
    assert _class_owners("SQLiteStateStore") == {"storage/sqlite.py"}

    candidates = [PACKAGE / "loop", PACKAGE / "hosting"]
    candidates.extend(
        path
        for path in (PACKAGE / "memory", PACKAGE / "skills", PACKAGE / "observation.py")
        if path.exists()
    )
    text = "\n".join(
        _python_text(path) if path.is_dir() else path.read_text(encoding="utf-8")
        for path in candidates
    ).lower()
    for term in (
        "migration framework",
        "schema_version",
        "schema-version",
        "user_version",
        "storage/sqlite_migrations",
        "sqlite_codecs",
    ):
        assert term not in text

    assert not (PACKAGE / "storage" / "sqlite_migrations").exists()
    assert (PACKAGE / "storage" / "home_migrations").is_dir()
    assert (PACKAGE / "storage" / "sqlite_codecs").is_dir()
    assert not (PACKAGE / "migrations").exists()
    production = _python_text(PACKAGE)
    for obsolete in (
        "STATE_FORMAT_VERSION",
        "_UNVERSIONED_STATE_FORMAT",
        "_StateMigration",
        "_STATE_MIGRATIONS",
        "_state_migration_path",
        "_unversioned_state_format",
        "_migrate_existing_state",
        "_migrate_v1_to_v2",
        "_migrate_v2_to_v3",
        "_require_current_source_records",
        "_UNVERSIONED_STATE_SCHEMAS",
        "_RECORD_TYPES",
        "_ENUM_TYPES",
        "def _pack(",
        "def _unpack(",
        "def _dumps(",
        "def _loads(",
    ):
        assert obsolete not in production

    for path in PACKAGE.rglob("*.py"):
        relative = path.relative_to(PACKAGE).as_posix()
        text = path.read_text(encoding="utf-8")
        if not relative.startswith("storage/"):
            assert "storage.sqlite_migrations" not in text
            # The host wire codec reuses the strict record codecs, never their storage.
            if relative != "host/codec.py":
                assert "sqlite_codecs" not in text


def test_knowledge_content_cannot_redefine_data_or_execution_authority():
    catalog_text = _python_text(PACKAGE / "catalog")
    assert "daita.memory" not in catalog_text
    assert "daita.skills" not in catalog_text
    assert "..memory" not in catalog_text
    assert "..skills" not in catalog_text

    forbidden_store_terms = (
        "Approval",
        "Capability(",
        "CapabilityRegistry",
        "CatalogResource",
        "Executor",
        "Policy",
        "ToolView(",
    )
    for package_name in ("memory", "skills"):
        store = PACKAGE / package_name / "store.py"
        if not store.exists():
            continue
        text = store.read_text(encoding="utf-8")
        for term in forbidden_store_terms:
            assert term not in text


def test_skill_save_delete_cannot_mutate_registered_execution_identities():
    registry_methods = _class_methods(PACKAGE / "capabilities.py", "CapabilityRegistry")
    assert registry_methods.isdisjoint(
        {"add", "delete", "register", "remove", "save", "unregister", "update"}
    )

    skill_store = PACKAGE / "skills" / "store.py"
    if skill_store.exists():
        text = skill_store.read_text(encoding="utf-8")
        for term in ("CapabilityRegistry", "Executor", "ToolView"):
            assert term not in text


def test_registry_and_common_runtime_keep_executor_resolution_ownership():
    resolution_owners = {
        path.relative_to(PACKAGE).as_posix()
        for path in PACKAGE.rglob("*.py")
        if "resolve_execution(" in path.read_text(encoding="utf-8")
    }
    resolved_executor_callers = {
        path.relative_to(PACKAGE).as_posix()
        for path in PACKAGE.rglob("*.py")
        if "executor.execute(" in path.read_text(encoding="utf-8")
    }
    assert resolution_owners == {"capabilities.py", "capability_runtime.py"}
    assert resolved_executor_callers == {"capability_runtime.py"}


def test_artifacts_have_one_concrete_owner_and_no_storage_renderer_or_policy_registry():
    assert _class_owners("AgentHomeArtifactStore") == {"artifacts/store.py"}
    assert _class_owners("LocalArtifactDelivery") == {"artifacts/delivery.py"}
    assert _class_owners("ArtifactPolicy") == {"capabilities.py"}
    assert _class_owners("ArtifactDraft") == {"artifacts/models.py"}
    artifact_text = _python_text(PACKAGE / "artifacts")
    for prohibited in (
        "ArtifactStoreRegistry",
        "ArtifactRendererRegistry",
        "ArtifactPolicyRegistry",
        "ArtifactProvider",
    ):
        assert prohibited not in artifact_text


def test_exact_tabular_extends_existing_adapter_capability_and_renderer_owners():
    assert _class_owners("ExactCsvRenderer") == {"artifacts/renderers.py"}
    assert _class_owners("ExactXlsxRenderer") == {"artifacts/renderers.py"}
    for adapter, class_name in (
        ("sqlite_query.py", "SQLiteQueryBackend"),
        ("postgresql_query.py", "PostgreSQLQueryBackend"),
    ):
        methods = _class_methods(PACKAGE / "adapters" / adapter, class_name)
        assert "execute_exact_tabular" in methods
        assert "execute_exact_csv" not in methods
        tree = ast.parse((PACKAGE / "adapters" / adapter).read_text(encoding="utf-8"))
        method = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.AsyncFunctionDef)
            and node.name == "execute_exact_tabular"
        )
        calls = {
            node.func.id
            for node in ast.walk(method)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert "project_result_rows" not in calls
        assert "_json_value" not in calls
        assert "_unique_columns" not in calls

    renderers = (PACKAGE / "artifacts" / "renderers.py").read_text(encoding="utf-8")
    exports = (PACKAGE / "domains" / "data" / "export_capabilities.py").read_text(
        encoding="utf-8"
    )
    assert "BoundedResultProjection" not in renderers
    assert "BoundedResultProjection" not in exports
    assert "ExactCsvRenderer" not in _python_text(PACKAGE / "loop")
    assert "ArtifactRendererRegistry" not in renderers
    package_text = _python_text(PACKAGE)
    for obsolete in (
        "ExactCsvExportBackend",
        "ExactCsvExportResult",
        "execute_exact_csv",
        "_run_exact_csv",
        "_execute_exact_csv",
        "SQLITE_CSV_EXPORT_CAPABILITY_ID",
        "POSTGRESQL_CSV_EXPORT_CAPABILITY_ID",
        "data_query_" + "sqlite",
        "data_query_" + "postgresql",
        "data_export_" + "sqlite",
        "data_export_" + "postgresql",
    ):
        assert obsolete not in package_text


def test_exact_tabular_tool_arguments_contain_query_selection_but_never_rows_or_bytes():
    from daita.domains.data.export_capabilities import (
        DATA_EXPORT_TABULAR_CAPABILITY_ID,
        exact_export_capability_declarations,
    )

    declarations = exact_export_capability_declarations(
        adapter_ids=("sqlite", "postgresql")
    )
    for capability in declarations.capabilities:
        if capability.id != DATA_EXPORT_TABULAR_CAPABILITY_ID:
            continue
        properties = capability.input_schema["properties"]
        assert isinstance(properties, Mapping)
        assert set(properties) == {
            "source_id",
            "resource_ids",
            "sql",
            "parameters",
            "output",
            "filename",
        }
        assert set(properties).isdisjoint(
            {"rows", "content", "bytes", "provenance", "sensitivity", "path"}
        )


def test_agent_loop_carries_artifact_records_but_never_imports_renderers_delivery_or_filesystem_paths():
    path = PACKAGE / "loop" / "driver.py"
    imports = _imports(path)
    assert "pathlib" not in imports
    assert "os" not in imports
    text = path.read_text(encoding="utf-8")
    assert "artifacts.models" in text
    assert "artifacts.delivery" not in text
    assert "artifacts.renderers" not in text
    assert "AgentHomeArtifactStore" not in text
    assert "LocalArtifactDelivery" not in text


def test_artifact_delivery_uses_no_bash_shell_subprocess_or_unrestricted_file_tool():
    path = PACKAGE / "artifacts" / "delivery.py"
    text = path.read_text(encoding="utf-8")
    imports = _imports(path)
    assert "subprocess" not in imports
    assert "bash" not in text.casefold()
    assert "shell=True" not in text
    assert "os.system" not in text
    assert "general_filesystem" not in text
    assert "data.file.write" not in text


def test_artifact_payloads_and_destination_grants_never_enter_sqlite_messages_or_model_requests():
    sqlite_text = (PACKAGE / "storage" / "sqlite.py").read_text(encoding="utf-8")
    context_text = (PACKAGE / "context.py").read_text(encoding="utf-8")
    assert "ArtifactPayload" not in sqlite_text
    assert "ArtifactDraft" not in sqlite_text
    assert "_DestinationGrant" not in sqlite_text
    assert "ArtifactPayload" not in context_text
    assert "_DestinationGrant" not in context_text
    assert "grant_digest" not in context_text
    assert "saved_path" not in context_text


def test_local_workspace_read_path_never_imports_or_constructs_artifact_bytes():
    for relative in (
        "adapters/local_workspace.py",
        "adapters/folder.py",
        "domains/data/source_files.py",
    ):
        text = (PACKAGE / relative).read_text(encoding="utf-8")
        assert "ToolArtifact" not in text
        assert "ArtifactDraft" not in text
        assert "artifact=" not in text
        assert "artifacts." not in text


def test_xlsx_dependencies_are_scoped_and_integrations_remain_lazy():
    import tomllib

    with (ROOT / "pyproject.toml").open("rb") as source:
        project = tomllib.load(source)["project"]
    assert "XlsxWriter>=3.2.5,<4.0.0" in project["dependencies"]
    # Workbooks are read with openpyxl, only by the file-query worker's reader.
    assert any(item.startswith("openpyxl") for item in project["dependencies"])
    assert "types-openpyxl>=3.1.0,<4.0.0" in project["optional-dependencies"]["dev"]
    assert all("pandas" not in item.casefold() for item in project["dependencies"])
    reader = _tree(PACKAGE / "adapters" / "local_documents.py")
    top_level = {
        name.split(".")[0]
        for node in reader.body
        for name in (
            [alias.name for alias in node.names]
            if isinstance(node, ast.Import)
            else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
        )
    }
    assert not {"openpyxl", "pypdf", "defusedxml"} & top_level
    assert "openpyxl" in _imports(PACKAGE / "adapters" / "local_documents.py")
    artifact_text = _python_text(PACKAGE / "artifacts")
    assert "openpyxl" not in artifact_text
    assert "xlsxwriter" in artifact_text
    renderer = PACKAGE / "artifacts" / "renderers.py"
    top_level_imports = _imports(renderer)
    assert "xlsxwriter" not in top_level_imports
    assert "ExactXlsxRenderer" not in _python_text(PACKAGE / "loop")
    assert "ArtifactRendererRegistry" not in artifact_text


def test_native_write_contracts_are_neutral_and_use_the_existing_domain():
    from dataclasses import fields

    from daita.domains.data.capabilities import (
        relational_write_capability_declarations,
    )

    declarations = (relational_write_capability_declarations(),)
    assert {view.name for bundle in declarations for view in bundle.tool_views} == {
        "data_write",
    }
    assert {
        view.name: view.mode_capability_ids
        for bundle in declarations
        for view in bundle.tool_views
    } == {
        "data_write": (
            ("preview", "data.preview_write"),
            ("apply", "data.write"),
        ),
    }
    for bundle in declarations:
        assert bundle.domain_owner_id == "data"
        for capability in bundle.capabilities:
            assert "postgresql" not in capability.id
            if capability.access_mode is AccessMode.WRITE:
                assert capability.operational_effect is OperationalEffect.MUTATE_DATA
                assert capability.effect_receipt_policy is not None
            else:
                assert capability.operational_effect is OperationalEffect.NONE
    assert {field.name for field in fields(daita.RelationalWriteScope)} == {
        "agent_id",
        "source_id",
        "resource_id",
        "table",
        "allowed_operations",
        "allowed_insert_columns",
        "allowed_update_columns",
        "max_rows",
        "authorization_fingerprint",
    }
    assert not hasattr(daita, "PostgreSQLUpdateScope")
    assert not (PACKAGE / "domains/data/sql/postgresql_update.py").exists()


def test_product_permissions_and_routines_keep_existing_execution_and_state_owners():
    for relative in (
        "tui/screens/permissions.py",
        "tui/screens/routines.py",
    ):
        tree = ast.parse((PACKAGE / relative).read_text(encoding="utf-8"))
        imports = {
            node.module or ""
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
        }
        assert not any(
            module.startswith(
                (
                    "daita.storage",
                    "daita.adapters",
                    "daita.loop.driver",
                    "daita.capability_runtime",
                )
            )
            for module in imports
        )
        calls = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        assert calls.isdisjoint(
            {
                "execute",
                "execute_internal",
                "reserve_effect_receipt",
                "resolve_effect_receipt",
                "connect",
            }
        )
    controller = (PACKAGE / "tui/controller.py").read_text(encoding="utf-8")
    for name in (
        "preview_source_permissions",
        "apply_source_permissions",
    ):
        assert f"self.require_agent().{name}(" in controller
    assert _class_owners("ApprovalPanel") == {"tui/widgets/approval.py"}
    assert _class_owners("EffectResolution") == {"storage/sqlite_records.py"}
    cli = (PACKAGE / "cli.py").read_text(encoding="utf-8")
    assert "routine_inspection_projection" in cli
    assert "def _routine_mapping" not in cli


def test_effect_receipts_have_no_textual_user_surface():
    assert not (PACKAGE / "tui/screens/effects.py").exists()
    textual_surface = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (PACKAGE / "tui").rglob("*")
        if path.is_file() and path.suffix in {".py", ".tcss"}
    )
    assert "/effects" not in textual_surface
    assert "EffectsScreen" not in textual_surface
    assert "EffectReceipt" not in textual_surface
    controller = (PACKAGE / "tui/controller.py").read_text(encoding="utf-8")
    assert "list_effects" not in controller
    assert "inspect_effect" not in controller
    assert "resolve_effect" not in controller


# Owners that need the model's exact call text: the loop, current-run context
# replay, provider adapters, durable codecs and migrations, and the registry
# and runtime that resolve it. Every other production reader of a run's calls
# reads CapabilityRegistry.executed_tool_pairs (or executed_messages).
_RAW_TOOL_CALL_OWNERS = (
    "loop/",
    "llm/",
    "context.py",
    "capabilities.py",
    "capability_runtime.py",
    "storage/sqlite_codecs/",
    "storage/home_migrations/",
)
_CALL_IDENTITY_ATTRIBUTES = {"id", "name"}


def _raw_tool_call_reads(relative: str, tree: ast.Module) -> list[str]:
    """Find raw transcript calls whose content escapes beyond their identity.

    A loop over ``.tool_calls`` or ``.tool_pairs`` may read a call's ``id`` and
    ``name``; reading ``.arguments``, passing or storing the call, or handing
    ``.tool_pairs`` itself to other code treats the model's raw text as the
    executed call.
    """

    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def is_raw(node: ast.AST) -> bool:
        return isinstance(node, ast.Attribute) and node.attr in {
            "tool_calls",
            "tool_pairs",
        }

    def call_name(target: ast.AST, iterated: ast.Attribute) -> str | None:
        if isinstance(target, ast.Name):
            return target.id
        if (
            iterated.attr == "tool_pairs"
            and isinstance(target, ast.Tuple)
            and target.elts
            and isinstance(target.elts[0], ast.Name)
        ):
            return target.elts[0].id
        return None

    def escapes(scopes: list[ast.AST], name: str) -> list[int]:
        lines = []
        for scope in scopes:
            for node in ast.walk(scope):
                if not (
                    isinstance(node, ast.Name)
                    and node.id == name
                    and isinstance(node.ctx, ast.Load)
                ):
                    continue
                parent = parents.get(node)
                if (
                    isinstance(parent, ast.Attribute)
                    and parent.attr in _CALL_IDENTITY_ATTRIBUTES
                ):
                    continue
                lines.append(node.lineno)
        return lines

    found: list[str] = []
    for node in ast.walk(tree):
        loops: list[tuple[ast.AST, ast.AST, list[ast.AST]]] = []
        if isinstance(node, (ast.For, ast.AsyncFor)):
            loops.append((node.target, node.iter, [*node.body, *node.orelse]))
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            for generator in node.generators:
                loops.append(
                    (
                        generator.target,
                        generator.iter,
                        [node.elt, *(item for g in node.generators for item in g.ifs)],
                    )
                )
        elif isinstance(node, ast.DictComp):
            for generator in node.generators:
                loops.append(
                    (
                        generator.target,
                        generator.iter,
                        [
                            node.key,
                            node.value,
                            *(item for g in node.generators for item in g.ifs),
                        ],
                    )
                )
        for target, iterated, scopes in loops:
            if not is_raw(iterated):
                continue
            assert isinstance(iterated, ast.Attribute)
            name = call_name(target, iterated)
            if name is None:
                continue
            found.extend(f"{relative}:{line}" for line in escapes(scopes, name))
        if (
            is_raw(node)
            and isinstance(node, ast.Attribute)
            and node.attr == "tool_pairs"
            and not any(
                isinstance(parent, (ast.For, ast.AsyncFor, ast.comprehension))
                and parent.iter is node
                for parent in (parents.get(node),)
            )
        ):
            found.append(f"{relative}:{node.lineno}")
    return found


def test_transcript_call_readers_use_the_executed_record():
    found: list[str] = []
    for path in sorted(PACKAGE.rglob("*.py")):
        relative = path.relative_to(PACKAGE).as_posix()
        if relative.startswith(_RAW_TOOL_CALL_OWNERS):
            continue
        found.extend(_raw_tool_call_reads(relative, _tree(path)))
    assert found == []


def test_raw_tool_call_detector_catches_each_raw_reader_form():
    sources = {
        "argument read": (
            "for message in transcript.messages:\n"
            "    for call in message.tool_calls:\n"
            "        call.arguments\n"
        ),
        "comprehension read": (
            "{c.arguments.get('name') for m in t.messages for c in m.tool_calls}\n"
        ),
        "stored call": "{c.id: c for m in t.messages for c in m.tool_calls}\n",
        "passed call": "[target(c) for m in t.messages for c in m.tool_calls]\n",
        "pair read": "for call, _ in transcript.tool_pairs:\n    call.arguments\n",
        "pairs handed on": "show(transcript.tool_pairs)\n",
    }
    for label, source in sources.items():
        assert _raw_tool_call_reads("reader.py", ast.parse(source)), label
    identity_only = (
        "{c.id for m in t.messages for c in m.tool_calls}\n"
        "for call, result in transcript.tool_pairs:\n"
        "    (call.id, call.name, result)\n"
        "for call, _ in registry.executed_tool_pairs(transcript):\n"
        "    call.arguments\n"
    )
    assert _raw_tool_call_reads("reader.py", ast.parse(identity_only)) == []


def _catalog_consumers(paths: Iterable[Path]) -> dict[str, set[str]]:
    consulting: dict[str, set[str]] = {}
    for path in paths:
        names: set[str] = set()
        for node in ast.walk(_tree(path)):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module is not None
                and "catalog" in node.module.split(".")
            ):
                names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.arg) and node.arg == "catalog":
                names.add("catalog parameter")
        consulting_names = names - {"ResourceKind", "catalog_resource_id"}
        if consulting_names:
            consulting[path.name] = consulting_names
    return consulting


def test_read_io_never_consults_the_catalog():
    """Catalog IDs can be derived from a name; catalog state is never read."""

    assert (
        _catalog_consumers(
            (
                PACKAGE / "adapters" / "postgresql_query.py",
                PACKAGE / "adapters" / "sqlite_query.py",
                PACKAGE / "domains" / "data" / "sql" / "analysis.py",
                PACKAGE / "domains" / "data" / "sql" / "contracts.py",
                PACKAGE / "domains" / "data" / "key_read.py",
                PACKAGE / "domains" / "data" / "sql" / "duckdb_read.py",
                PACKAGE / "domains" / "data" / "sql" / "read_validation.py",
            )
        )
        == {}
    )


def test_write_io_never_consults_the_catalog():
    assert (
        _catalog_consumers(
            (
                PACKAGE / "adapters" / "postgresql_write.py",
                PACKAGE / "adapters" / "postgresql_write_sql.py",
            )
        )
        == {}
    )
