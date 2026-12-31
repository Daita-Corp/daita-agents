"""Host fixtures: realistic surface values and a real in-process host server."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import AsyncIterator, Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType

import pytest

from daita import (
    Agent,
    FolderSource,
    IntervalSchedule,
    LocalWorkspace,
    MCPAuthentication,
    MCPAuthenticationMode,
    MCPBindingStatus,
    MCPServerInspection,
    MCPToolSelection,
    PostgreSQLSource,
    RoutineIntent,
    RoutineState,
    ScheduledRoutine,
    ScheduledRoutineInspection,
    ScheduledRoutineSummary,
    SQLiteSource,
)
from daita._json import FrozenJsonObject
from daita.adapters.mcp import SDKMCPClientFactory
from daita.artifacts.models import (
    ArtifactDeliveryReceipt,
    ArtifactDestination,
    ArtifactPayload,
    ArtifactRef,
)
from daita.capabilities import EffectEvidenceBasis, EffectObservation, EffectOutcome
from daita.catalog.models import (
    CatalogChange,
    CatalogChangeKind,
    CatalogChangeSide,
    CatalogFreshness,
    CatalogResource,
    CatalogStatus,
    CatalogSummary,
    ResourceKind,
)
from daita.distribution.models import (
    DeliveryInspection,
    DeliveryView,
)
from daita.grants import ActionGrant, ConversationPermission, TableWriteGrant
from daita.hosting.home_upgrade import AgentHomeStatus
from daita.hosting.sources import SourceEditResult
from daita.jobs import Job, JobState
from daita.jobs.graph.models import canonical_digest
from daita.llm.discovery import DiscoveredModel
from daita.llm.models import (
    FinishReason,
    ModelProfile,
    ModelResponse,
    ModelSensitivity,
    ModelUsage,
    ToolCall,
    ToolResultBlock,
)
from daita.llm.pricing import CostEstimate
from daita.llm.routing import ModelRoute, ModelRouteCandidate, ModelTask, RetryPolicy
from daita.loop.models import ConversationRun, LoopExit, Transcript
from daita.security import SecretReference
from daita.semantics import (
    ResourceRevisionBinding,
    SemanticAnnotation,
    SemanticAnnotationState,
    SemanticAnnotationView,
    SemanticEvidence,
    SemanticEvidenceKind,
    SemanticFieldReference,
    SemanticKind,
    SemanticSubject,
)
from daita.skills.store import Skill, SkillSummary
from daita.sources.models import LinkCheck, SourceHealth, SourceRegistration
from daita.sources.protocols import ResourceSource
from daita.sources.registry import SourceChoice, SourceTestResult
from daita.sources.types.postgresql.postgresql_write import RelationalWriteReadiness
from daita.storage.sqlite import SQLiteStateStore
from daita.storage.sqlite_records import (
    EffectReceipt,
    EffectResolutionDecision,
    SourcePermissionsInspection,
    SourcePermissionsPreview,
    SourceReadMode,
    effect_receipt_id,
)
from daita.work_board import WorkBoard, WorkCard, WorkColumn, WorkKind
from tests.support.host import StartHost, hosts
from tests.support.jobs import stored_job
from tests.support.mcp import MemoryKeychain, conformance_identities, mock_transport
from tests.support.toolbox_model import ToolboxAwareMockModelProvider
from tests.support.workspace import workspace_for

NOW = datetime(2026, 9, 16, 12, 10, tzinfo=UTC)
NAME = "surface"
USAGE = ModelUsage(
    input_tokens=100,
    output_tokens=10,
    cost_estimate=CostEstimate.complete(Decimal("0")),
)


@pytest.fixture(scope="module")
def surface_values(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[object, tuple[object, ...]]:
    """Map each surface annotation to realistic values of that type."""

    return asyncio.run(_capture(tmp_path_factory.mktemp("surface")))


def _call(call_id: str, name: str, arguments: dict[str, object]) -> ModelResponse:
    return ModelResponse(
        finish_reason=FinishReason.TOOL_CALLS,
        tool_calls=(ToolCall(id=call_id, name=name, arguments=arguments),),
        usage=USAGE,
    )


def _stop(text: str) -> ModelResponse:
    return ModelResponse(finish_reason=FinishReason.STOP, text=text, usage=USAGE)


async def _capture(tmp_path: Path) -> dict[object, tuple[object, ...]]:
    database = tmp_path / "orders.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE orders (id INTEGER PRIMARY KEY, region TEXT, amount REAL)"
        )
        connection.execute("INSERT INTO orders VALUES (1, 'EMEA', 110.5)")
    copy = tmp_path / "orders-copy.sqlite"
    copy.write_bytes(database.read_bytes())
    exports = tmp_path / "exports"
    exports.mkdir()
    provider = ToolboxAwareMockModelProvider(
        (), provider_id="mock:surface", complete_pricing=True
    )
    alpha, _beta = conformance_identities()
    workspace = workspace_for(tmp_path)
    options: dict[str, object] = {
        "root": tmp_path,
        "workspace": workspace,
        "model": provider,
        "model_profile": ModelProfile(
            id=provider.provider_id,
            context_window_tokens=128_000,
            max_output_tokens=2_000,
            supports_tools=True,
        ),
        "clock": lambda: NOW,
        "keychain": MemoryKeychain(),
        "mcp_client_factory": SDKMCPClientFactory(http_transport=mock_transport(alpha)),
    }
    created = await Agent.create(NAME, **options)  # type: ignore[arg-type]
    agent_id = created.id
    await created.close()
    await _seed_waiting_jobs(tmp_path / "agents" / NAME / "state.db", agent_id)
    home_status = await Agent.inspect_home(NAME, root=tmp_path)

    agent = await Agent.open(NAME, **options)  # type: ignore[arg-type]
    try:
        source = await agent.attach_sqlite(database, name="Orders")
        resources = await agent.list_catalog_resources(source_id=source.id)
        (resource,) = resources
        provider.replace_script(
            (
                _call(
                    "describe",
                    "catalog_describe",
                    {"source_id": source.id, "name": "main"},
                ),
                _call(
                    "note",
                    "file_write",
                    {
                        "name": "orders.txt",
                        "content": "EMEA has the largest order.\n",
                    },
                ),
                _stop("EMEA has the largest order."),
                _stop("The routine reports one order."),
            )
        )
        origin = await agent.run("Which region has the largest order?")
        assert origin.conversation_id is not None
        (artifact,) = artifacts = await agent.list_artifacts()

        intent = RoutineIntent(
            title="Order count report",
            prompt="Report the number of orders.",
            schedule=IntervalSchedule(3_600, NOW + timedelta(hours=1)),
            sources=(source.id,),
        )
        routine = await agent.create_routine(
            intent, conversation_id=origin.conversation_id
        )
        await agent.run_routine_now(
            routine.routine_id, expected_revision=routine.revision
        )
        delivery_id = await _wait_for_delivery(agent, origin.conversation_id)
        delivery = await agent.inspect_delivery(delivery_id)
        board = await agent.work_board()
        acknowledged = await agent.acknowledge_delivery(delivery_id)
        inspection = await agent.inspect_routine(routine.routine_id)
        assert inspection is not None
        paused = await agent.pause_routine(
            routine.routine_id, expected_revision=inspection.routine.revision
        )

        job = await agent.inspect_job("job-blocked")
        jobs = await agent.list_jobs()
        cancelled = await agent.cancel_job("job-cancelled")
        # The answered job's next main run finds no scripted reply and fails.
        answered = await agent.answer_job("job-blocked", "EMEA")

        await agent.save_skill("order-report", "Count orders.", "Count the rows.")
        annotation = _annotation(agent_id, source.id, resource, origin.run_id)
        await agent.save_semantic_annotation(annotation)
        selections = (
            MCPToolSelection(
                remote_name="lookup",
                local_alias="lookup",
                description="Read an admitted finding.",
            ),
        )
        mcp_inspection = await agent.inspect_mcp_server(endpoint=alpha.endpoint)
        mcp_status = await agent.attach_mcp_server(
            endpoint=alpha.endpoint, selections=selections
        )
        password = await agent.store_postgresql_password("surface-password")
        permissions = await agent.inspect_source_permissions(source.id)
        preview = await agent.preview_source_permissions(
            source_id=source.id,
            read_mode=SourceReadMode.SELECTED,
            read_resource_ids=(resource.id,),
            relational_write_scopes={},
        )

        receipt = _receipt(agent_id, origin.run_id, NOW)
        route = ModelRoute(
            candidates=(
                ModelRouteCandidate(
                    provider_id="openai:gpt-5",
                    profile=ModelProfile(
                        id="openai:gpt-5",
                        context_window_tokens=400_000,
                        max_output_tokens=128_000,
                        supports_tools=True,
                        supports_parallel_tools=True,
                    ),
                    secret_reference=SecretReference.parse(
                        "keychain:daita/model/openai"
                    ),
                ),
            ),
            retry_policy=RetryPolicy(max_attempts_per_candidate=1),
        )
        values: dict[object, tuple[object, ...]] = {
            # Scalars and arguments as a client builds them.
            type(None): (None,),
            bool: (True, False),
            int: (5432,),
            str: ("Which region has the largest order?",),
            str | None: (origin.conversation_id, None),
            int | None: (128_000, None),
            Path: (agent.home,),
            Path | None: (exports, None),
            str | Path: (str(database), database),
            timedelta: (timedelta(days=1, microseconds=7),),
            tuple[str, ...]: ((source.id, resource.id), ()),
            tuple[str, ...] | None: ((source.id,), None),
            frozenset[JobState]: (
                frozenset({JobState.RUNNING, JobState.DONE}),
                frozenset(),
            ),
            frozenset[RoutineState]: (frozenset({RoutineState.ACTIVE}), frozenset()),
            ModelSensitivity: (ModelSensitivity.RESTRICTED,),
            EffectResolutionDecision: (EffectResolutionDecision.CLOSE_WITHOUT_RETRY,),
            SourceReadMode | str: (SourceReadMode.SELECTED, "all"),
            SemanticKind | None: (SemanticKind.GLOSSARY, None),
            SemanticAnnotationState | None: (SemanticAnnotationState.ACTIVE,),
            Mapping[str, object]: ({"region": "EMEA", "limit": 5},),
            Mapping[str, Mapping[str, object]]: (
                {"public.orders": {"allowed_operations": ("update",)}},
                {},
            ),
            dict[str, object] | None: (_analysis_summary(), None),
            LocalWorkspace | None: (workspace,),
            LocalWorkspace: (agent.workspace,),
            SecretReference: (password,),
            SecretReference | None: (password, None),
            MCPAuthentication
            | None: (
                MCPAuthentication(MCPAuthenticationMode.BEARER, password),
                None,
            ),
            tuple[MCPToolSelection, ...]: (selections,),
            ResourceSource: (
                SQLiteSource(database, name="Orders"),
                FolderSource(tmp_path, subpaths=("exports",), name="Exports"),
                PostgreSQLSource(
                    host="db.internal.test",
                    database="analytics",
                    username="daita_reader",
                    credential=password,
                    schemas=("public", "sales"),
                ),
            ),
            # One typed schedule, and the JSON shape with relative timing.
            RoutineIntent: (
                intent,
                RoutineIntent(
                    prompt="Report the order count.",
                    schedule=FrozenJsonObject.from_mapping(
                        {"kind": "once", "after_seconds": 480}
                    ),
                    sources=("Orders",),
                ),
            ),
            # Results captured from the running agent.
            LoopExit: (origin,),
            Transcript: (await agent.transcript(origin.run_id),),
            tuple[ConversationRun, ...]: (
                await agent.conversation_runs(origin.conversation_id),
            ),
            tuple[ConversationPermission, ...]: (
                (
                    ConversationPermission(
                        "sha256:" + "1" * 64,
                        "Orders",
                        TableWriteGrant(
                            source.id,
                            "resource-1",
                            "public.orders",
                            ("insert", "update"),
                            "sha256:" + "2" * 64,
                        ),
                        lapsed=False,
                    ),
                    ConversationPermission(
                        "sha256:" + "3" * 64,
                        None,
                        ActionGrant(
                            "mcp.post",
                            "mcp_post",
                            "Slack",
                            "post",
                            FrozenJsonObject.from_mapping({"channel": "C1"}),
                            ("text",),
                            "sha256:" + "4" * 64,
                        ),
                        lapsed=True,
                    ),
                ),
                (),
            ),
            tuple[tuple[ToolCall, ToolResultBlock | None], ...]: (
                await agent.tool_evidence(origin.run_id),
            ),
            SourceRegistration: (source,),
            SourceHealth: (
                await agent.check_source(source.id),
                SourceHealth(
                    agent_id=agent.id,
                    source_id=source.id,
                    adapter_id="postgresql",
                    healthy=True,
                    checked_at=NOW,
                    details={
                        "role": "daita_reader",
                        "read_only": False,
                        "warnings": ("This role can create roles or databases.",),
                    },
                ),
            ),
            LinkCheck: (
                LinkCheck(
                    from_source_id=source.id,
                    from_table="orders",
                    from_columns=("customer_id", "region"),
                    to_source_id="other-source",
                    to_table="crm.customers",
                    to_columns=("id", "region"),
                    checked_at=NOW,
                    match_rate=0.98,
                    partial=True,
                    from_keys=100,
                    to_keys=120,
                    matched_from=98,
                    matched_to=98,
                    from_key_types=("int", "str"),
                    to_key_types=("Decimal", "str"),
                    from_truncated=True,
                ),
                LinkCheck(
                    from_source_id=source.id,
                    from_table="orders",
                    from_columns=("id",),
                    to_source_id=source.id,
                    to_table="missing",
                    to_columns=("id",),
                    checked_at=NOW,
                    error_code="query_invalid",
                ),
            ),
            tuple[SourceRegistration, ...]: (await agent.list_sources(),),
            tuple[CatalogResource, ...]: (resources,),
            CatalogSummary: (await agent.catalog_summary(),),
            CatalogStatus: (
                await agent.catalog_status(source.id),
                CatalogStatus(
                    source_id=source.id,
                    state=CatalogFreshness.UNREACHABLE,
                    keep_current=False,
                    checked_at=NOW,
                    changed_at=None,
                    full_check_at=NOW,
                    resources=3,
                    described=2,
                    inventory_truncated=True,
                    error_code="connection_failed",
                ),
            ),
            tuple[CatalogChange, ...]: (
                await agent.catalog_changes(source.id),
                _catalog_changes(agent.id, source.id),
            ),
            FrozenJsonObject: (await agent.inspect_catalog_resource(resource.id),),
            SourcePermissionsInspection: (permissions,),
            SourcePermissionsPreview: (preview,),
            tuple[ArtifactRef, ...]: (artifacts,),
            ArtifactPayload: (await agent.read_artifact(artifact.artifact_id),),
            ArtifactDeliveryReceipt: (
                await agent.save_artifact(artifact.artifact_id, exports),
            ),
            ArtifactDestination: (await agent.export_destination(),),
            DeliveryInspection | None: (delivery,),
            DeliveryView | None: (acknowledged,),
            tuple[DeliveryView, ...]: (
                await agent.list_deliveries(include_acknowledged=True),
            ),
            WorkBoard: (board, _review_board(board)),
            ScheduledRoutine: (routine, paused),
            tuple[ScheduledRoutineSummary, ...]: (await agent.list_routines(),),
            ScheduledRoutineInspection | None: (inspection,),
            tuple[Job, ...]: (jobs,),
            Job: (answered,),
            Job | None: (job, cancelled),
            tuple[SkillSummary, ...]: (await agent.list_skills(),),
            Skill | None: (await agent.read_skill("order-report"),),
            SemanticAnnotationView
            | None: (await agent.read_semantic_annotation(annotation.id),),
            tuple[SemanticAnnotationView, ...]: (
                await agent.list_semantic_annotations(),
            ),
            MCPServerInspection: (mcp_inspection,),
            MCPBindingStatus: (mcp_status,),
            tuple[MCPBindingStatus, ...]: (await agent.list_mcp_servers(),),
            ModelProfile | None: (agent.model_profile,),
            AgentHomeStatus: (home_status,),
            # Records that need PostgreSQL, a model login or a finished effect.
            ModelRoute: (route,),
            ModelRoute | None: (route, agent.model_route),
            ModelTask: tuple(ModelTask),
            ModelTask | None: (ModelTask.JOB, None),
            Mapping[ModelTask, ModelRoute]: (
                agent.task_routes,
                MappingProxyType({ModelTask.JOB: route}),
            ),
            tuple[ModelRouteCandidate, ...]: (route.candidates, ()),
            EffectReceipt: (receipt,),
            EffectReceipt | None: (receipt,),
            tuple[EffectReceipt, ...]: ((receipt,),),
            SourceTestResult: (
                SourceTestResult(
                    setting="schemas",
                    choices=(
                        SourceChoice("public", suggested=True),
                        SourceChoice("staging"),
                    ),
                    truncated=True,
                ),
                SourceTestResult(),
            ),
            RelationalWriteReadiness: (_readiness(source.id),),
        }

        async def accept(_preview: object) -> bool:
            return True

        values[tuple[DiscoveredModel, ...]] = (
            (
                DiscoveredModel(
                    model_id="us.anthropic.claude-opus-5-5",
                    name="US Anthropic Claude Opus 5.5",
                    vendor="Anthropic",
                    limits_from="anthropic:claude-opus-5-5",
                    context_window_tokens=1_000_000,
                    max_output_tokens=128_000,
                ),
                DiscoveredModel(
                    model_id="meta.llama3-8b-instruct-v1:0",
                    name="Llama 3 8B Instruct",
                    vendor="Meta",
                    older=True,
                ),
            ),
        )
        # Last: the edit re-keys the catalog that the reads above describe.
        values[SourceEditResult | None] = (
            await agent.edit_sqlite_source(
                source.id, copy, confirmation_handler=accept, name="Orders copy"
            ),
        )
        return values
    finally:
        await agent.close()


async def _seed_waiting_jobs(state_path: Path, agent_id: str) -> None:
    """Store two jobs waiting on the user's answer: one to answer, one to cancel."""

    store = await SQLiteStateStore.open(state_path)
    try:
        for job_id in ("job-blocked", "job-cancelled"):
            await store.admit_job(
                replace(
                    stored_job(job_id, agent_id, at=NOW - timedelta(minutes=5)),
                    state=JobState.WAITING_FOR_YOU,
                    question="Which region should the report cover?",
                )
            )
    finally:
        await store.close()


async def _wait_for_delivery(agent: Agent, conversation_id: str) -> str:
    deadline = asyncio.get_running_loop().time() + 15.0
    while asyncio.get_running_loop().time() < deadline:
        deliveries = await agent.list_deliveries(conversation_id=conversation_id)
        if deliveries:
            return deliveries[0].delivery_id
        await asyncio.sleep(0.01)
    raise AssertionError("the routine did not deliver within 15 seconds")


def _annotation(
    agent_id: str, source_id: str, resource: CatalogResource, run_id: str
) -> SemanticAnnotation:
    return SemanticAnnotation(
        id="orders-amount",
        agent_id=agent_id,
        subject=SemanticSubject(
            source_ids=(source_id,),
            resource_ids=(resource.id,),
            fields=(SemanticFieldReference(resource.id, "amount"),),
        ),
        kind=SemanticKind.GLOSSARY,
        statement="amount is the order total in euros.",
        evidence=(
            SemanticEvidence(
                SemanticEvidenceKind.USER_ASSERTION, run_id, message_position=0
            ),
        ),
        catalog_revisions=(
            ResourceRevisionBinding(resource.id, resource.current_revision),
        ),
        created_at=NOW,
        confirmed_at=NOW,
        confirmed_by="local-user",
    )


def _receipt(agent_id: str, run_id: str, started_at: datetime) -> EffectReceipt:
    operation_key = canonical_digest({"operation": "orders.update"})
    return EffectReceipt(
        receipt_id=effect_receipt_id(
            agent_id=agent_id,
            run_id=run_id,
            call_id="update-orders",
            operation_key=operation_key,
        ),
        receipt_kind="data.write",
        agent_id=agent_id,
        run_id=run_id,
        call_id="update-orders",
        capability_id="data.write",
        domain_owner_id="data",
        capability_contract_digest=operation_key,
        operation_key=operation_key,
        argument_fingerprint=operation_key,
        sensitivity=ModelSensitivity.INTERNAL,
        started_at=started_at,
    ).finish(
        EffectObservation(
            EffectOutcome.SUCCEEDED,
            EffectEvidenceBasis.ADAPTER_VERIFIED,
            FrozenJsonObject.from_mapping({"affected_rows": 1}),
        ),
        finished_at=started_at + timedelta(seconds=1),
    )


def _readiness(source_id: str) -> RelationalWriteReadiness:
    return RelationalWriteReadiness(
        source_id=source_id,
        table="public.orders",
        allowed_operations=("update",),
        daita_scope_ready=False,
        ready_for_preview=False,
        proves_execution=False,
        role_attributes=FrozenJsonObject.from_mapping(
            {
                "superuser": False,
                "bypass_rls": False,
                "create_database": False,
                "create_role": False,
                "replication": False,
            }
        ),
        privileges=FrozenJsonObject.from_mapping(
            {
                "database_connect": True,
                "schema_usage": True,
                "table_select": True,
                "requested_columns_update": None,
            }
        ),
        relation=FrozenJsonObject.from_mapping(
            {
                "exists": True,
                "base_table": True,
                "partition": False,
                "inheritance": False,
                "row_level_security": False,
                "force_row_level_security": False,
                "user_triggers": None,
                "rewrite_rules": False,
            }
        ),
        rejection_codes=("relational_write_scope_missing",),
        remediation_categories=("daita_permission",),
    )


def _analysis_summary() -> dict[str, object]:
    """The shape Agent.analysis_usage returns for one analysed run."""

    return {
        "worker_generations": 1,
        "user_cpu_seconds": 0.42,
        "system_cpu_seconds": 0.05,
        "wall_seconds": 1.3,
        "outer_tool_calls": {"analysis_execute": 1},
        "scratch_samples_incomplete": False,
        "captured_input_bytes": None,
    }


@pytest.fixture
async def start_host() -> AsyncIterator[StartHost]:
    """Start real hosts on short sockets; each is stopped and removed afterwards."""

    async with hosts() as start:
        yield start


def _catalog_changes(agent_id: str, source_id: str) -> tuple[CatalogChange, ...]:
    side = CatalogChangeSide(
        name="orders",
        kind=ResourceKind.TABLE,
        revision="sha256:" + "a" * 64,
        columns=(("id", "integer"),),
    )
    return tuple(
        CatalogChange(
            agent_id=agent_id,
            source_id=source_id,
            sequence=index,
            sync_id="sync-1",
            changed_at=NOW,
            kind=kind,
            resource_id=f"resource-{index}",
            native_identity="main.orders",
            before=None if kind is CatalogChangeKind.ADDED else side,
            after=None if kind is CatalogChangeKind.REMOVED else side,
        )
        for index, kind in enumerate(CatalogChangeKind)
    )


def _review_board(board: WorkBoard) -> WorkBoard:
    """The same board with one catalog review card in Needs you."""

    card = WorkCard(
        kind=WorkKind.CATALOG_REVIEW,
        id="resource-1",
        column=WorkColumn.NEEDS_YOU,
        title="2 notes need review after changes to sales.orders",
        status="needs_review",
        summary="",
        updated_at=NOW,
        reads_30d=4,
        reads_7d=1,
    )
    columns = dict(board.columns)
    columns[WorkColumn.NEEDS_YOU] += (card,)
    return WorkBoard(MappingProxyType(columns), board.truncated, board.generated_at)
