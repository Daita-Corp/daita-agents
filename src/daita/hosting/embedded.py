"""Compose and own the in-process runtime for one persistent agent home."""

from __future__ import annotations

import asyncio
import functools
import hmac
import logging
import re
import secrets
import shutil
import sqlite3
from collections.abc import Awaitable, Callable, Iterable, Mapping
from contextlib import (
    AbstractAsyncContextManager,
    AsyncExitStack,
    asynccontextmanager,
    nullcontext,
)
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol, Self, TypeVar, cast
from uuid import uuid4

if TYPE_CHECKING:
    from ..adapters.mcp import MCPServerBinding, MCPToolBinding

from .._json import FrozenJsonObject
from ..adapters.local_file_query import LocalFileQueryBackend, LocalFileQueryLimits
from ..adapters.local_workspace import is_source_data_folder
from ..adapters.mcp import (
    MCPAdmissionError,
    MCPAuthentication,
    MCPAuthenticationError,
    MCPAuthenticationMode,
    MCPBindingState,
    MCPBindingStatus,
    MCPClientFactory,
    MCPConnectionProvider,
    MCPPersonalConnectionClient,
    MCPServerInspection,
    MCPToolSelection,
    SDKMCPClientFactory,
    check_personal_connection,
    mcp_binding_drift_reason,
    mcp_binding_from_inspection,
    mcp_execution_origin_digest,
)
from ..adapters.session_folders import SessionFolder, SessionFolders
from ..artifacts.bytes import ArtifactByteStorage
from ..artifacts.delivery import LocalArtifactDelivery
from ..artifacts.models import (
    ArtifactDeliveryReceipt,
    ArtifactDestination,
    ArtifactPayload,
    ArtifactRef,
    ArtifactState,
)
from ..artifacts.store import AgentHomeArtifactStore
from ..capabilities import (
    SCRATCHPAD_NAME,
    SOURCE_ID_PATTERN,
    ApprovalDecision,
    ApprovalHandler,
    ApprovalRequest,
    Capability,
    CapabilityDeclarations,
    CapabilityInputError,
    CapabilityRegistry,
    EffectOutcome,
    ExecutionContractBindings,
    ExecutionContractReader,
    ExecutionScope,
    OperationalEffect,
    ToolView,
    identity_ref_paths,
    model_identity_key,
)
from ..capability_runtime import (
    CapabilityRuntime,
    MachineRunScope,
    machine_run_capability_ids,
    machine_run_connector_binding_ids,
)
from ..catalog.capabilities import (
    catalog_declarations,
)
from ..catalog.models import (
    CatalogChange,
    CatalogCommitSummary,
    CatalogEntry,
    CatalogFreshness,
    CatalogLink,
    CatalogLinkStatus,
    CatalogResource,
    CatalogSearchRequest,
    CatalogSearchResult,
    CatalogSourceState,
    CatalogStatus,
    CatalogSummary,
    CatalogSync,
    CatalogSyncStatus,
    CatalogTier,
    RelationshipFieldPair,
    ResourceBatch,
)
from ..catalog.protocols import CatalogStoreError
from ..catalog.service import CatalogService
from ..config import (
    AgentConfig,
    AnalysisLimits,
    HostCapacityLimits,
)
from ..context import (
    AgentContextBuilder,
    SessionFolderContext,
    _project_completed_history,
    run_scope_names,
)
from ..distribution import (
    DISTRIBUTION_DOMAIN_OWNER_ID,
    DeliveryInspection,
    DeliverySubjectKind,
    DeliveryView,
    DistributionCapabilityDomain,
    DistributionOwner,
    distribution_capability_declarations,
)
from ..domains.analysis import AnalysisCapabilityDomain
from ..domains.data import (
    ARTIFACT_DOMAIN_OWNER_ID,
    DATA_QUERY_CAPABILITY_ID,
    DATA_QUERY_COMBINED_CAPABILITY_ID,
    DATA_QUERY_MAX_BYTES,
    DATA_QUERY_MAX_ROWS,
    DATA_QUERY_TOOL_NAME,
    LOCAL_ARTIFACT_EDIT_CAPABILITY_IDS,
    LOCAL_ARTIFACT_EDIT_EXECUTOR_IDS,
    PATH_QUERY_CAPABILITY_ID,
    PATH_QUERY_EXECUTOR_ID,
    SOURCE_FILE_CAPABILITY_IDS,
    ArtifactCapabilityDomain,
    CatalogDataView,
    DataCapabilityDomain,
    artifact_declarations,
    data_query_declarations,
    exact_export_declarations,
    exact_export_outputs,
    relational_write_declarations,
    source_file_declarations,
)
from ..domains.data.controller import DATA_DOMAIN_OWNER_ID, FETCH_URL_CAPABILITY_ID
from ..domains.data.fetch import fetch_declarations
from ..domains.data.key_read import (
    KeyEndpoint,
    KeyRead,
    checked_key_read,
    compare_keys,
    read_keys,
)
from ..domains.data.outputs import output_executors
from ..domains.data.scratch_query import ScratchQueries
from ..domains.data.scratchpad import (
    Scratchpad,
    conversation_area,
    job_area,
    routine_area,
)
from ..domains.data.sql import WriteFacts
from ..domains.mcp import (
    MCP_DOMAIN_OWNER_ID,
    MCPActivatedBinding,
    activate_mcp_domain,
    validate_mcp_model_compatibility,
)
from ..domains.source_connect import (
    SOURCE_CONNECT_DOMAIN_OWNER_ID,
    SourceConnectDomain,
    source_connect_declarations,
)
from ..errors import DaitaError
from ..grants import ConversationPermission, TableWriteGrant, lapsed
from ..identity import AgentIdentity
from ..jobs.capabilities import (
    JOB_DOMAIN_OWNER_ID,
    JOB_RUN_DOMAIN_OWNER_ID,
    JobCapabilityDomain,
    JobRunCapabilityDomain,
    job_capability_declarations,
    job_run_capability_declarations,
)
from ..jobs.models import LIVE_JOB_STATES, TERMINAL_JOB_STATES, Job, JobState
from ..jobs.owner import JobOwner
from ..jobs.supervisor import JobRunExecutor, JobSupervisor, RunChildren
from ..llm.discovery import DiscoveredModel, discover_models, model_access_warning
from ..llm.factory import create_model_route_provider
from ..llm.models import (
    CanonicalMessage,
    ModelCallPolicy,
    ModelProfile,
    ModelSensitivity,
    ToolCall,
    ToolResultBlock,
)
from ..llm.profiles import reviewed_model_profile
from ..llm.protocols import ManagedModelProvider, ModelProvider
from ..llm.provider_definitions import (
    AuthenticationMode,
    admit_model_selection,
    provider_definition,
    tool_schema_incompatibility,
)
from ..llm.routing import (
    ModelRoute,
    ModelRouteCandidate,
    ModelTask,
)
from ..llm.subscription_auth import CodexDevicePrompt, login_codex_subscription
from ..loop.driver import (
    AgentLoop,
    ContextBuilder,
    ToolRuntime,
)
from ..loop.models import (
    ConversationRun,
    LoopExit,
    LoopExitKind,
    LoopLimits,
    RunInput,
    RunOrigin,
    RunStartEnvelope,
    Transcript,
)
from ..loop.session import (
    ApprovalPauses,
    RunCancellationToken,
    RunSession,
    RunSessionEvidence,
    RunSessionOptions,
)
from ..loop.transcripts import ConversationPredecessor, RunSessionWriter
from ..memory import MemoryStore
from ..memory.capabilities import (
    MEMORY_DOMAIN_OWNER_ID,
    MemoryCapabilityDomain,
    memory_set_declarations,
)
from ..observation import (
    AgentObserver,
    PrivateDiagnosticSink,
    SupervisorStatus,
    observe_all,
)
from ..routines.capabilities import (
    ROUTINE_DOMAIN_OWNER_ID,
    ROUTINE_SAVE_TOOL_NAME,
    RoutineCapabilityDomain,
    routine_capability_declarations,
)
from ..routines.check_reads import (
    API_READ_TOOL_NAME,
    CHECK_READS_DOMAIN_OWNER_ID,
    ApiReadExecutor,
    CheckReadsDomain,
    FinishedWorkExecutor,
    SourceChangesExecutor,
    check_read_declarations,
)
from ..routines.checks import RoutineChecker
from ..routines.models import (
    FINISHED_ROUTINE_STATES,
    LIVE_ROUTINE_STATES,
    RoutineControlAction,
    RoutineIntent,
    RoutineOccurrence,
    RoutineState,
    ScheduledRoutine,
    ScheduledRoutineInspection,
    ScheduledRoutineSummary,
)
from ..routines.owner import (
    PreparedRoutine,
    RoutineOwner,
    save_reason,
)
from ..routines.supervisor import RoutineSupervisor, routine_execution_scope
from ..run_modes import MODE_POLICIES
from ..scope import (
    EffectiveSourceScope,
    resolve_effective_source_scope,
    resolve_machine_source_scope,
)
from ..security import (
    CredentialSession,
    KeychainSecretProvider,
    KeychainStore,
    SecretProvider,
    SecretReference,
    default_secret_provider,
)
from ..semantics import (
    SEMANTIC_DOMAIN_OWNER_ID,
    SemanticAnnotation,
    SemanticAnnotationState,
    SemanticAnnotationView,
    SemanticCapabilityDomain,
    SemanticKind,
    inspect_semantic_annotations,
    semantic_declarations,
)
from ..skills import Skill, SkillStore, SkillSummary
from ..skills.capabilities import (
    SKILL_DOMAIN_OWNER_ID,
    SkillCapabilityDomain,
    skill_declarations,
)
from ..sources.errors import RelationalWriteError
from ..sources.models import (
    DiscoveryRequest,
    LinkCheck,
    SourceHealth,
    SourceRegistration,
)
from ..sources.protocols import (
    HomeBoundSource,
    ResourceAdapter,
    ResourceAdapterError,
    ResourceSource,
)
from ..sources.registry import (
    SourceBackendContext,
    SourceConnectForm,
    SourceOperation,
    SourceTestResult,
    SourceType,
    SourceTypeRegistry,
)
from ..sources.types.folder.folder import (
    FOLDER_ADAPTER_ID,
    SessionFolderSource,
    folder_source_from_registration,
)
from ..sources.types.postgresql.postgresql_query import (
    PostgreSQLReadDiagnostics,
    read_diagnostics,
)
from ..sources.write_readiness import (
    RelationalWriteReadiness,
    unwritable_source_readiness,
)
from ..storage.advisory import AdvisoryStorage
from ..storage.protocols import StateStore
from ..storage.sqlite import (
    SQLiteStateStore,
)
from ..storage.sqlite_records import (
    EffectReceipt,
    EffectResolution,
    EffectResolutionDecision,
    SourcePermissionsInspection,
    SourcePermissionsPreview,
    SourcePermissionStateError,
    SourceReadMode,
    validate_effect_receipt_id,
)
from ..work_board import (
    DEFAULT_DONE_WINDOW,
    MAX_DONE_WINDOW,
    CatalogReview,
    WorkBoard,
    count_table_reads,
    project_work_board,
)
from ..workspace import LocalWorkspace
from .agent_home import (
    _AGENT_NAME,
    _admit_agent_home,
    _candidate_agent_homes,
    _cleanup_failed_create,
    _delete_agent_home,
    _open_workspace_backend,
    _read_manifest,
    _reject_legacy_state_root,
    _require_unaliased_path,
    _resolve_state_root,
    _validate_agent_home_target,
    _validate_workspace_composition,
    _write_manifest,
    _WriterLock,
)
from .configuration import (
    _admit_host_model,
    _configuration_was_injected,
    _connection_for,
    _connection_provider,
    _credential_account,
    _credential_reference_is_owned,
    _decode_agent_config,
    _diagnostic_sink,
    _encode_agent_config,
    _encode_model_candidate,
    _injected_concurrency_key,
    _model_execution_contracts,
    _model_route,
    _owned_agent_credential_references,
    _owned_model_credential_references,
    _owned_source_credential_references,
    _read_model_configuration,
    _read_model_configuration_document,
    _resolve_configuration,
    _resolve_credential_session,
    _saved_connections,
    _saved_task_routes,
    _stage_c_model_routes,
    _usable_connections,
    _usable_task_routes,
    _validate_custom_loop,
    _validate_model_route,
    _with_login,
    _write_model_configuration,
)
from .errors import (
    AgentAlreadyExistsError,
    AgentHomeError,
    AgentIdentityMismatchError,
    AgentModelConfigurationError,
    AgentNameError,
    AgentNotConfiguredError,
    AgentNotFoundError,
    HostActiveError,
)
from .execution_governor import (
    AdmissionClosedError,
    AdmissionError,
    AdmissionLease,
    CoordinatorDiagnostics,
    RunAdmissionCoordinator,
    WorkloadClass,
)
from .home_upgrade import AgentHomeStatus, inspect_agent_home, upgrade_agent_home
from .keeper import FILL_RESOURCES, CatalogKeeper, KeeperRead, KeptSource
from .session_models import SessionModel, SessionModels
from .sources import (
    SourceEditConfirmationHandler,
    SourceEditPreview,
    SourceEditResult,
    _build_source_permissions_preview,
    _inspect_source_permissions,
    _keep_permission_with_schema,
    _resolve_source_selector,
    _source_edit_read_scope,
)

SourceBackends = Mapping[SourceOperation, Mapping[str, Any]]


async def _live_scratch_areas(
    admission: RunAdmissionCoordinator,
    jobs: JobOwner,
    routines: RoutineOwner,
) -> frozenset[str]:
    """Areas retention must keep: running conversations, live jobs, open occurrences."""

    running = admission.active_conversations
    return frozenset(
        {
            *(conversation_area(item) for item in running),
            *(job_area(item) for item in running),
            *[job_area(job.job_id) async for job in jobs.every(LIVE_JOB_STATES)],
            *(
                routine_area(item.occurrence_id)
                for item in await routines.list_active_occurrences()
            ),
        }
    )


def _backends_with(backends: SourceBackends, method: str) -> tuple[Any, ...]:
    """Each distinct source backend that implements one lifecycle method."""

    unique: dict[int, Any] = {}
    for by_adapter in backends.values():
        for backend in by_adapter.values():
            unique.setdefault(id(backend), backend)
    return tuple(
        backend
        for backend in unique.values()
        if callable(getattr(backend, method, None))
    )


_CONVERSATION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")
_MAX_DISCOVERED_AGENTS = 100
# What an event routine's check may read with, besides its own reads and MCP tools
# without effects.
# Other data tools without an effect may still save a file, such as an export.
CHECK_CAPABILITY_IDS = frozenset(
    {
        DATA_QUERY_CAPABILITY_ID,
        DATA_QUERY_COMBINED_CAPABILITY_ID,
        PATH_QUERY_CAPABILITY_ID,
    }
)
# Scheduled and job runs may use every capability except these owners'
# (invariant 6): creating, changing or running routines and jobs, and connecting
# sources, stays with a person. Check reads belong to a check alone. Local computer
# files are excluded by scope: no session folder.
MACHINE_RUN_EXCLUDED_OWNERS = frozenset(
    {
        ROUTINE_DOMAIN_OWNER_ID,
        JOB_DOMAIN_OWNER_ID,
        SOURCE_CONNECT_DOMAIN_OWNER_ID,
        CHECK_READS_DOMAIN_OWNER_ID,
    }
)
# A run's sources are fixed when it starts (invariant 6); after source_connect
# the person's request runs again with the new source, at most this many times.
_MAX_CONNECT_CONTINUATIONS = 2


def machine_run_excluded_owners(origin: RunOrigin) -> frozenset[str]:
    """The exclusions for one run; only job and routine main runs get the
    job-run tools (a routine only delegate), never a sub-run."""

    if origin in {RunOrigin.JOB, RunOrigin.SCHEDULED_ROUTINE}:
        return MACHINE_RUN_EXCLUDED_OWNERS
    return MACHINE_RUN_EXCLUDED_OWNERS | {JOB_RUN_DOMAIN_OWNER_ID}


_CREDENTIAL_CLEANUP_TIMEOUT_SECONDS = 1.0
# An event check waits this long for a source's changes; the next one sees the rest.
SOURCE_LOOK_SECONDS = 30.0
_RUN_ADMISSION_DRAIN_SECONDS = 30.0
LINK_CHECK_MAX_KEYS = 50_000
LINK_CHECK_MAX_BYTES = 16 * 1_024 * 1_024
LINK_CHECK_TIMEOUT_SECONDS = 10.0
_LOGGER = logging.getLogger("daita.hosting")
_T = TypeVar("_T")
_ModelBuilder = Callable[
    [ModelProvider | None, ModelProfile | None, ModelRoute | None], SessionModel
]


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid4().hex}"


async def _current_execution_contracts(
    store: StateStore,
    registry: CapabilityRegistry,
    model_contracts: Mapping[str, str],
    *,
    agent_id: str,
    capability_ids: tuple[str, ...],
    connector_binding_ids: tuple[str, ...],
    model_route_ids: tuple[str, ...],
) -> ExecutionContractBindings:
    """Read exact current admission references at the composition boundary."""

    identity = await store.load_identity()
    if identity is None or identity.id != agent_id:
        raise ValueError("execution contract agent identity changed")
    expected_origins = {
        view.capability_id: view.origin_revision_digest
        for name in registry.tool_names
        for view, _ in (registry.resolve_tool(name),)
        if view.origin_revision_digest is not None
        and view.capability_id in capability_ids
    }
    origins: dict[str, str] = {}
    for binding_id in connector_binding_ids:
        binding = await store.load_mcp_binding(agent_id, binding_id)
        if (
            binding is None
            or binding.agent_id != agent_id
            or binding.state is not MCPBindingState.ACTIVE
        ):
            raise ValueError("execution contract MCP binding is unavailable")
        for tool in binding.tools:
            if tool.capability_id not in capability_ids:
                continue
            origin = mcp_execution_origin_digest(binding, tool)
            if (
                expected_origins.get(tool.capability_id) != origin
                or tool.capability_id in origins
            ):
                raise ValueError("execution contract MCP origin changed")
            origins[tool.capability_id] = origin
    result = ExecutionContractBindings(
        capability_contracts={
            capability_id: registry.contract_digest(capability_id)
            for capability_id in capability_ids
        },
        tool_origins=origins,
        model_routes={
            route_id: model_contracts[route_id] for route_id in model_route_ids
        },
    )
    result.validate_coverage(
        capability_ids=capability_ids,
        route_ids=model_route_ids,
        mcp_capability_ids=expected_origins,
    )
    return result


def _mcp_model_ids(
    route: ModelRoute | None,
    profile: ModelProfile | None,
    task_routes: Mapping[ModelTask, ModelRoute],
) -> tuple[str, ...]:
    """The models that must be able to use every attached MCP tool."""

    routes = [*(() if route is None else (route,)), *task_routes.values()]
    ids = [item.provider_id for each in routes for item in each.candidates]
    if route is None and profile is not None:
        ids.append(profile.id)
    return tuple(dict.fromkeys(ids))


def _validate_conversation_id(value: str) -> None:
    if not isinstance(value, str) or _CONVERSATION_ID.fullmatch(value) is None:
        raise ValueError("conversation_id must match [A-Za-z0-9][A-Za-z0-9._:-]{0,127}")


class _Closable(Protocol):
    async def close(self) -> None: ...


class _DeclarationSet(Protocol):
    @property
    def capabilities(self) -> tuple[Capability, ...]: ...

    @property
    def tool_views(self) -> tuple[ToolView, ...]: ...


def _domain_declarations(
    domain_owner_id: str, *sets: _DeclarationSet | None
) -> CapabilityDeclarations:
    """Bundle one domain's capabilities and views from its optional declaration sets."""
    present = [item for item in sets if item is not None]
    capabilities = tuple(
        capability for item in present for capability in item.capabilities
    )
    return CapabilityDeclarations(
        domain_owner_id=domain_owner_id,
        capabilities=capabilities,
        executor_ids=tuple(capability.executor_id for capability in capabilities),
        tool_views=tuple(view for item in present for view in item.tool_views),
    )


async def _reconcile_pass(
    adapter: ResourceAdapter,
    request: DiscoveryRequest,
    clock: Callable[[], datetime],
) -> tuple[CatalogSync, tuple[ResourceBatch, ...]]:
    """Run one reconcile pass to its end; a pass that raises yields nothing."""

    batches = tuple([batch async for batch in adapter.reconcile(request)])
    detail = [batch for batch in batches if batch.tier is CatalogTier.DETAIL]
    sync = CatalogSync(
        id=request.sync_id,
        agent_id=request.agent_id,
        source_id=request.source_id,
        adapter_id=adapter.registration.adapter_id,
        status=CatalogSyncStatus.SUCCEEDED,
        started_at=request.requested_at,
        completed_at=max(clock(), request.requested_at),
        source_revision=detail[-1].source_revision if detail else None,
        resource_count=len(
            {entry.resource.id for batch in batches for entry in batch.entries}
        ),
        relationship_count=sum(len(batch.relationships) for batch in batches),
        truncated=any(batch.truncated for batch in batches),
    )
    return sync, batches


class EmbeddedAgent:
    """Identity, catalog, tools, transcript loop, and nothing else."""

    def __init__(
        self,
        *,
        identity: AgentIdentity,
        home: Path | None,
        session_folders: SessionFolders,
        writer_lock: _WriterLock | None,
        store: StateStore,
        distribution_owner: DistributionOwner,
        models: SessionModels,
        # Builds a saved model to switch to; None when a change needs a reopen.
        build_model: _ModelBuilder | None,
        transcripts: StateStore,
        capabilities: CapabilityRegistry,
        catalog_service: CatalogService,
        data_view: CatalogDataView,
        capability_runtime: CapabilityRuntime,
        approval_handler: ApprovalHandler | None,
        job_owner: JobOwner,
        routine_owner: RoutineOwner,
        routine_supervisor: RoutineSupervisor,
        job_supervisor: JobSupervisor,
        execution_contract_reader: ExecutionContractReader,
        semantic_domain: SemanticCapabilityDomain,
        memory_store: MemoryStore,
        skill_store: SkillStore,
        artifact_store: AgentHomeArtifactStore,
        artifact_delivery: LocalArtifactDelivery | None,
        admission_coordinator: RunAdmissionCoordinator,
        host_capacity: HostCapacityLimits,
        source_types: SourceTypeRegistry,
        source_backends: SourceBackends,
        combined_query_engine: LocalFileQueryBackend | None,
        scratchpad: Scratchpad | None = None,
        limits: LoopLimits,
        model_call_policy: ModelCallPolicy,
        secret_provider: SecretProvider,
        keychain: CredentialSession,
        owns_credential_session: bool,
        model_validator: ModelProvider | None,
        mcp_client_factory: MCPClientFactory,
        mcp_connection_provider: MCPConnectionProvider | None,
        mcp_activated_bindings: tuple[MCPActivatedBinding, ...],
        stage_mcp_catalog: Callable[
            [tuple[MCPServerBinding, ...], tuple[MCPActivatedBinding, ...]],
            Awaitable[tuple[tuple[MCPActivatedBinding, ...], Callable[[], None]]],
        ],
        hosted: bool,
        clock: Callable[[], datetime],
        id_factory: Callable[[str], str],
        close_state: bool = True,
    ) -> None:
        self.identity = identity
        self._home = home
        self._close_state = close_state
        self._session_folders = session_folders
        self._models = models
        self._build_model = build_model
        self._limits = limits
        self._model_call_policy = model_call_policy
        self._secret_provider = secret_provider
        # Sources source_connect attached during each run, for its follow-up run.
        self._connected_in_run: dict[str, list[SourceRegistration]] = {}
        self._keychain = keychain
        self._owns_credential_session = owns_credential_session
        self._model_validator = model_validator
        self._mcp_client_factory = mcp_client_factory
        self._mcp_connection_provider = mcp_connection_provider
        self._stage_mcp_catalog = stage_mcp_catalog
        self._hosted = hosted
        self._mcp_activated_bindings = {
            item.binding.binding_id: item for item in mcp_activated_bindings
        }
        self._retired_mcp_bindings: list[MCPActivatedBinding] = []
        self._writer_lock = writer_lock
        self._store = store
        self._distribution_owner = distribution_owner
        self._transcripts = transcripts
        self._capabilities = capabilities
        self._catalog_service = catalog_service
        self._data_view = data_view
        self._capability_runtime = capability_runtime
        self._approval_handler = approval_handler
        self._job_owner = job_owner
        self._routine_owner = routine_owner
        self._routine_supervisor = routine_supervisor
        self._job_supervisor = job_supervisor
        self._execution_contract_reader = execution_contract_reader
        self._semantic_domain = semantic_domain
        self._memory_store = memory_store
        self._skill_store = skill_store
        self._artifact_store = artifact_store
        self._artifact_delivery = artifact_delivery
        self._clock = clock
        self._id_factory = id_factory
        self._admission_coordinator = admission_coordinator
        self._host_capacity = host_capacity
        self._source_types = source_types
        self._source_backends = source_backends
        self._combined_query_engine = combined_query_engine
        self._scratchpad = scratchpad
        self._model_management_lock = asyncio.Lock()
        # (read at, wanted table -> (30-day, 7-day) reads); one scan an hour.
        self._review_reads: (
            tuple[datetime, dict[tuple[str, str], tuple[int, int]]] | None
        ) = None
        self._effect_resolution_lock = asyncio.Lock()
        self._routine_management_lock = asyncio.Lock()
        self._artifact_publication_lock = (
            artifact_delivery.publication_lock
            if artifact_delivery is not None
            else asyncio.Lock()
        )
        self._semantic_management_lock = asyncio.Lock()
        self._credential_management_lock = asyncio.Lock()
        self._mcp_management_lock = asyncio.Lock()
        self._mcp_commit_lock = asyncio.Lock()
        self._source_management_lock = asyncio.Lock()
        self._source_commit_lock = asyncio.Lock()
        self._keeper = CatalogKeeper(
            agent_id=identity.id,
            store=store,
            commit_lock=self._source_commit_lock,
            clock=clock,
            sources=self._kept_sources,
            probe_backend=lambda adapter_id: source_backends[
                SourceOperation.CHANGE_PROBE
            ].get(adapter_id),
            freshness=lambda adapter_id: source_types.require(adapter_id).freshness,
            read=self._keeper_read,
        )
        self._source_permission_lock = asyncio.Lock()
        self._source_permission_confirmation_key = secrets.token_bytes(32)
        self._source_permission_previews: dict[str, SourcePermissionsPreview] = {}
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None
        self._model_reopen_required = False

    @property
    def home(self) -> Path:
        if self._home is None:
            raise AgentHomeError(
                "externally stored agents have no local home; configuration belongs to the caller"
            )
        return self._home

    @property
    def model_profile(self) -> ModelProfile | None:
        return self._models.latest.profile

    @property
    def model_route(self) -> ModelRoute | None:
        return self._models.latest.route

    @property
    def task_routes(self) -> Mapping[ModelTask, ModelRoute]:
        """The routes of the tasks that have their own model."""

        return MappingProxyType(
            {
                task: model.route
                for task, model in self._models.assigned.items()
                if task is not None and model.route is not None
            }
        )

    def _attached_model_ids(self) -> tuple[str, ...]:
        return _mcp_model_ids(self.model_route, self.model_profile, self.task_routes)

    @property
    def _loop(self) -> AgentLoop | None:
        return self._models.latest.loop

    @property
    def _context_builder(self) -> AgentContextBuilder | None:
        builder = self._models.latest.context_builder
        return builder if isinstance(builder, AgentContextBuilder) else None

    @property
    def model_reopen_required(self) -> bool:
        """Whether a saved model change applies only once the agent reopens."""

        return self._model_reopen_required

    @property
    def session_source_id(self) -> str | None:
        """The live session folder source of this open agent, if it has one."""

        return self._data_view.session_source_id

    @property
    def workspace(self) -> LocalWorkspace:
        workspace = self._session_folders.current.workspace
        if workspace is None:
            raise AgentHomeError("hosted composition has no local file access")
        return workspace

    async def use_workspace(self, workspace: LocalWorkspace) -> None:
        self._require_open()
        _validate_workspace_composition(workspace, hosted=self._hosted)
        await self._session_folders.move(workspace)

    def _resolve_caller_principal(self, caller_principal_id: str | None) -> str:
        """Accept only host-supplied caller identity, never model content."""
        if caller_principal_id is None:
            return self.identity.id
        if (
            not isinstance(caller_principal_id, str)
            or not caller_principal_id
            or len(caller_principal_id) > 512
            or any(c in caller_principal_id for c in "\r\n\x00")
        ):
            raise ValueError("caller principal is invalid")
        return caller_principal_id

    @classmethod
    async def list(
        cls,
        *,
        root: str | Path | None = None,
    ) -> tuple[str, ...]:
        """Return a deterministic bounded view of valid local agent homes."""

        homes = await asyncio.to_thread(_candidate_agent_homes, root)
        names: list[str] = []
        for home in homes:
            try:
                manifest = await asyncio.to_thread(_read_manifest, home, home.name)
                identity = await SQLiteStateStore(home / "state.db").load_identity()
            except asyncio.CancelledError:
                raise
            except Exception:
                continue
            if identity != manifest:
                continue
            names.append(manifest.display_name)
            if len(names) == _MAX_DISCOVERED_AGENTS:
                break
        return tuple(names)

    @classmethod
    async def inspect_home(
        cls,
        name: str,
        *,
        root: str | Path | None = None,
    ) -> AgentHomeStatus:
        """Read the persisted revision and recovery state without upgrading it."""

        if not isinstance(name, str) or _AGENT_NAME.fullmatch(name) is None:
            raise AgentNameError(
                "agent name must contain 1-64 ASCII letters, digits, '_' or '-'"
            )
        state_root = _resolve_state_root(root)
        _reject_legacy_state_root(state_root)
        agents_root = state_root / "agents"
        home = agents_root / name
        if not home.is_dir():
            raise AgentNotFoundError(f"agent does not exist: {name}")
        _require_unaliased_path(agents_root, "agents directory")
        home = _require_unaliased_path(home, "agent home")
        return await asyncio.to_thread(inspect_agent_home, home)

    @classmethod
    async def delete(
        cls,
        name: str,
        *,
        root: str | Path | None = None,
        keychain: KeychainStore | None = None,
        config: AgentConfig | None = None,
    ) -> None:
        """Delete one inactive agent home after removing its owned credentials."""

        _, cancelled = await _await_async_completion(
            lambda: cls._delete_admitted_home(
                name,
                root=root,
                keychain=keychain or KeychainSecretProvider(),
                source_types=SourceTypeRegistry(
                    () if config is None else config.source_types
                ),
            )
        )
        if cancelled:
            raise asyncio.CancelledError

    @classmethod
    async def _delete_admitted_home(
        cls,
        name: str,
        *,
        root: str | Path | None,
        keychain: KeychainStore,
        source_types: SourceTypeRegistry,
    ) -> None:
        del cls
        (home, writer_lock), _cancelled = await _await_sync_completion(
            lambda: _admit_agent_home(name, root, False)
        )
        store: StateStore | None = None
        try:
            manifest, _cancelled = await _await_sync_completion(
                lambda: _read_manifest(home, name)
            )
            store = SQLiteStateStore(home / "state.db")
            try:
                (
                    identity,
                    source_configurations,
                    mcp_reference_values,
                ) = await store.load_deletion_credential_inventory(manifest.id)
            except (OSError, sqlite3.Error, TypeError, ValueError) as error:
                raise AgentHomeError(
                    "agent credential inventory is invalid; "
                    "the agent home was preserved"
                ) from error
            if identity is None or identity != manifest:
                raise AgentIdentityMismatchError(
                    "agent.toml does not match state.db identity"
                )
            model_document, _cancelled = await _await_sync_completion(
                lambda: _read_model_configuration_document(home)
            )
            references = _owned_agent_credential_references(
                identity.id,
                model_document=model_document,
                source_configurations=source_configurations,
                source_types=source_types,
                mcp_reference_values=mcp_reference_values,
            )
            failures = 0
            for reference in references:
                try:
                    await keychain.delete(reference)
                except Exception:
                    failures += 1
            if failures:
                raise AgentHomeError(
                    "agent credentials could not all be deleted; "
                    "the agent home was preserved"
                )
            await store.close()
            store = None
            await _await_sync_completion(lambda: _delete_agent_home(home))
        finally:
            if store is not None:
                await store.close()
            writer_lock.release()

    @classmethod
    async def create(
        cls,
        name: str,
        *,
        workspace: LocalWorkspace | None = None,
        hosted: bool = False,
        root: str | Path | None = None,
        config: AgentConfig | None = None,
        model: ModelProvider | None = None,
        model_profile: ModelProfile | None = None,
        context_builder: ContextBuilder | None = None,
        tools: ToolRuntime | None = None,
        limits: LoopLimits | Mapping[str, object] | None = None,
        clock: Callable[[], datetime] | None = None,
        id_factory: Callable[[str], str] | None = None,
        secret_provider: SecretProvider | None = None,
        mcp_client_factory: MCPClientFactory | None = None,
        mcp_connection_provider: MCPConnectionProvider | None = None,
        keychain: KeychainStore | None = None,
        model_validator: ModelProvider | None = None,
        observer: AgentObserver | None = None,
        approval_handler: ApprovalHandler | None = None,
        downloads_directory: Path | None = None,
        diagnostics_path: Path | None = None,
    ) -> Self:
        _validate_workspace_composition(workspace, hosted=hosted)
        if downloads_directory is not None and not isinstance(
            downloads_directory, Path
        ):
            raise TypeError("downloads_directory must be pathlib.Path or None")
        diagnostics = _diagnostic_sink(diagnostics_path)
        resolved_clock = clock or _utc_now
        resolved_ids = id_factory or _new_id
        credential_session, owns_credential_session = _resolve_credential_session(
            keychain
        )
        runtime_secrets = secret_provider or credential_session
        model, model_profile, model_route, limits, model_call_policy = (
            _resolve_configuration(
                config,
                model=model,
                model_profile=model_profile,
                limits=limits,
                secret_provider=runtime_secrets,
            )
        )
        _validate_custom_loop(model, model_profile, context_builder, tools)
        (home, writer_lock), cancelled = await _await_sync_completion(
            lambda: _admit_agent_home(name, root, True)
        )
        if cancelled:
            writer_lock.release()
            raise asyncio.CancelledError
        composition_cleanup = AsyncExitStack()
        store: StateStore | None = None
        session_folders: SessionFolders | None = None
        published = False
        try:
            session_folders = await SessionFolders.open(
                workspace,
                functools.partial(
                    _open_workspace_backend,
                    home=home,
                    clock=resolved_clock,
                    downloads_directory=downloads_directory,
                ),
            )
            if any(
                path.exists() or path.is_symlink()
                for path in (home / "agent.toml", home / "state.db")
            ):
                raise AgentAlreadyExistsError(f"agent already exists: {name}")
            identity = AgentIdentity(
                id=resolved_ids("agent"),
                display_name=name,
                created_at=resolved_clock(),
            )
            store = await SQLiteStateStore.open(home / "state.db", clock=resolved_clock)
            await store.initialize_identity(identity)
            artifact_store = await AgentHomeArtifactStore.open(
                agent_id=identity.id,
                agent_home=home,
                registry=store,
                clock=resolved_clock,
                id_factory=resolved_ids,
            )
            artifact_delivery = (
                None
                if hosted
                else await LocalArtifactDelivery.open(
                    agent_id=identity.id,
                    agent_home=home,
                    artifacts=artifact_store,
                    sources=store,
                    exact_target_resolver=session_folders.exact_target_resolver,
                    downloads_directory=downloads_directory,
                    clock=resolved_clock,
                    id_factory=resolved_ids,
                )
            )
            embedded = await cls._compose(
                identity=identity,
                home=home,
                session_folders=session_folders,
                hosted=hosted,
                writer_lock=writer_lock,
                store=store,
                model=model,
                model_profile=model_profile,
                model_route=model_route,
                context_builder=context_builder,
                tools=tools,
                limits=limits,
                analysis_limits=None if config is None else config.analysis_limits,
                host_capacity=None if config is None else config.host_capacity,
                config=config,
                task_routes={} if config is None else config.task_routes,
                source_types=() if config is None else config.source_types,
                admission_observations=(
                    False if config is None else config.admission_observations
                ),
                model_call_policy=model_call_policy,
                clock=resolved_clock,
                id_factory=resolved_ids,
                secret_provider=runtime_secrets,
                mcp_client_factory=mcp_client_factory,
                mcp_connection_provider=mcp_connection_provider,
                keychain=credential_session,
                owns_credential_session=owns_credential_session,
                model_validator=model_validator,
                observer=observer,
                diagnostics=diagnostics,
                approval_handler=approval_handler,
                artifact_store=artifact_store,
                artifact_delivery=artifact_delivery,
                admission_cleanup=composition_cleanup,
            )
            composition_cleanup.pop_all()
            _, cancelled = await _await_sync_completion(
                lambda: _write_manifest(home, identity)
            )
            published = True
            if cancelled:
                raise asyncio.CancelledError
            return embedded
        except BaseException:
            await composition_cleanup.aclose()
            try:
                if session_folders is not None:
                    await session_folders.close()
                if store is not None:
                    await store.close()
            finally:
                if not published:
                    await _await_sync_completion(lambda: _cleanup_failed_create(home))
                writer_lock.release()
            raise

    @classmethod
    async def open(
        cls,
        name: str,
        *,
        workspace: LocalWorkspace | None = None,
        hosted: bool = False,
        root: str | Path | None = None,
        config: AgentConfig | None = None,
        model: ModelProvider | None = None,
        model_profile: ModelProfile | None = None,
        context_builder: ContextBuilder | None = None,
        tools: ToolRuntime | None = None,
        limits: LoopLimits | Mapping[str, object] | None = None,
        clock: Callable[[], datetime] | None = None,
        id_factory: Callable[[str], str] | None = None,
        secret_provider: SecretProvider | None = None,
        mcp_client_factory: MCPClientFactory | None = None,
        mcp_connection_provider: MCPConnectionProvider | None = None,
        keychain: KeychainStore | None = None,
        model_validator: ModelProvider | None = None,
        observer: AgentObserver | None = None,
        approval_handler: ApprovalHandler | None = None,
        downloads_directory: Path | None = None,
        diagnostics_path: Path | None = None,
    ) -> Self:
        _validate_workspace_composition(workspace, hosted=hosted)
        if downloads_directory is not None and not isinstance(
            downloads_directory, Path
        ):
            raise TypeError("downloads_directory must be pathlib.Path or None")
        diagnostics = _diagnostic_sink(diagnostics_path)
        resolved_clock = clock or _utc_now
        resolved_ids = id_factory or _new_id
        credential_session, owns_credential_session = _resolve_credential_session(
            keychain
        )
        runtime_secrets = secret_provider or credential_session
        limit_override = limits
        task_routes = {} if config is None else config.task_routes
        explicit_configuration = _configuration_was_injected(
            config,
            model=model,
            model_profile=model_profile,
            context_builder=context_builder,
            tools=tools,
        )
        if explicit_configuration:
            model, model_profile, model_route, limits, model_call_policy = (
                _resolve_configuration(
                    config,
                    model=model,
                    model_profile=model_profile,
                    limits=limits,
                    secret_provider=runtime_secrets,
                )
            )
        else:
            model = None
            model_profile = None
            model_route = None
            # Resolved against the saved configuration once the home is open.
            limits = LoopLimits()
        _validate_custom_loop(model, model_profile, context_builder, tools)
        (home, writer_lock), cancelled = await _await_sync_completion(
            lambda: _admit_agent_home(name, root, False)
        )
        if cancelled:
            writer_lock.release()
            raise asyncio.CancelledError
        composition_cleanup = AsyncExitStack()
        store: StateStore | None = None
        session_folders: SessionFolders | None = None
        try:
            manifest, cancelled = await _await_sync_completion(
                lambda: _read_manifest(home, name)
            )
            if cancelled:
                raise asyncio.CancelledError
            _, cancelled = await _await_sync_completion(
                lambda: upgrade_agent_home(
                    home,
                    validate_home=lambda source, candidate, affected: (
                        _validate_agent_home_target(
                            manifest,
                            source,
                            candidate,
                            affected,
                        )
                    ),
                )
            )
            if cancelled:
                raise asyncio.CancelledError
            session_folders = await SessionFolders.open(
                workspace,
                functools.partial(
                    _open_workspace_backend,
                    home=home,
                    clock=resolved_clock,
                    downloads_directory=downloads_directory,
                ),
            )
            store = await SQLiteStateStore.open(
                home / "state.db",
                clock=resolved_clock,
                current_home_validated=True,
            )
            identity = await store.load_identity()
            if identity is None or identity != manifest:
                raise AgentIdentityMismatchError(
                    "agent.toml does not match state.db identity"
                )
            await store.list_sources(identity.id)
            recovery_task = asyncio.create_task(
                _recover_analysis_evidence(store, identity.id)
            )
            try:
                await asyncio.shield(recovery_task)
            except asyncio.CancelledError:
                await recovery_task
                raise
            await _recover_agent_state(store, identity.id, resolved_clock)
            if not explicit_configuration:
                persisted, cancelled = await _await_sync_completion(
                    lambda: _read_model_configuration(home, identity.id)
                )
                if cancelled:
                    raise asyncio.CancelledError
                if persisted is not None:
                    task_routes = persisted.task_routes
                model, model_profile, model_route, limits, model_call_policy = (
                    _resolve_configuration(
                        persisted,
                        model=None,
                        model_profile=None,
                        limits=limit_override,
                        secret_provider=runtime_secrets,
                    )
                )
            artifact_store = await AgentHomeArtifactStore.open(
                agent_id=identity.id,
                agent_home=home,
                registry=store,
                clock=resolved_clock,
                id_factory=resolved_ids,
            )
            artifact_delivery = (
                None
                if hosted
                else await LocalArtifactDelivery.open(
                    agent_id=identity.id,
                    agent_home=home,
                    artifacts=artifact_store,
                    sources=store,
                    exact_target_resolver=session_folders.exact_target_resolver,
                    downloads_directory=downloads_directory,
                    clock=resolved_clock,
                    id_factory=resolved_ids,
                )
            )
            embedded = await cls._compose(
                identity=identity,
                home=home,
                session_folders=session_folders,
                hosted=hosted,
                writer_lock=writer_lock,
                store=store,
                model=model,
                model_profile=model_profile,
                model_route=model_route,
                context_builder=context_builder,
                tools=tools,
                limits=limits,
                analysis_limits=None if config is None else config.analysis_limits,
                host_capacity=None if config is None else config.host_capacity,
                config=config,
                task_routes=task_routes,
                source_types=() if config is None else config.source_types,
                admission_observations=(
                    False if config is None else config.admission_observations
                ),
                model_is_saved=not explicit_configuration and model is not None,
                model_call_policy=model_call_policy,
                clock=resolved_clock,
                id_factory=resolved_ids,
                secret_provider=runtime_secrets,
                mcp_client_factory=mcp_client_factory,
                mcp_connection_provider=mcp_connection_provider,
                keychain=credential_session,
                owns_credential_session=owns_credential_session,
                model_validator=model_validator,
                observer=observer,
                diagnostics=diagnostics,
                approval_handler=approval_handler,
                artifact_store=artifact_store,
                artifact_delivery=artifact_delivery,
                admission_cleanup=composition_cleanup,
            )
            composition_cleanup.pop_all()
            return embedded
        except BaseException:
            await composition_cleanup.aclose()
            if session_folders is not None:
                await session_folders.close()
            if store is not None:
                await store.close()
            writer_lock.release()
            raise

    @classmethod
    async def from_storage(
        cls,
        *,
        agent_id: str,
        state: StateStore,
        advisory_storage: AdvisoryStorage,
        artifact_storage: ArtifactByteStorage,
        config: AgentConfig | None = None,
        model: ModelProvider | None = None,
        model_profile: ModelProfile | None = None,
        limits: LoopLimits | Mapping[str, object] | None = None,
        clock: Callable[[], datetime] | None = None,
        id_factory: Callable[[str], str] | None = None,
        secret_provider: SecretProvider | None = None,
        mcp_client_factory: MCPClientFactory | None = None,
        mcp_connection_provider: MCPConnectionProvider | None = None,
        keychain: KeychainStore | None = None,
        observer: AgentObserver | None = None,
        approval_handler: ApprovalHandler | None = None,
        diagnostics_path: Path | None = None,
    ) -> Self:
        """Compose the existing runtime over caller-admitted, borrowed storage.

        The caller must validate/upgrade all storage, initialize identity and hold
        exclusive execution ownership before this call. Recovery runs here, once
        before supervisors start. Keep supplied resources and ownership alive
        throughout admission and, on success, until close succeeds. No local
        home, configuration persistence, provisioning or lease is created here.
        """
        if not isinstance(agent_id, str) or not agent_id:
            raise ValueError("agent_id must be non-empty text")
        diagnostics = _diagnostic_sink(diagnostics_path)
        resolved_clock = clock or _utc_now
        resolved_ids = id_factory or _new_id

        async def compose() -> Self:
            credential_session, owns_credentials = _resolve_credential_session(keychain)
            runtime_secrets = secret_provider or credential_session
            async with AsyncExitStack() as cleanup:
                if owns_credentials:
                    cleanup.push_async_callback(credential_session.close)
                identity = await state.load_identity()
                if identity is None or identity.id != agent_id:
                    raise AgentIdentityMismatchError(
                        "storage does not match the requested agent identity"
                    )
                resolved_model, profile, route, resolved_limits, policy = (
                    _resolve_configuration(
                        config,
                        model=model,
                        model_profile=model_profile,
                        limits=limits,
                        secret_provider=runtime_secrets,
                    )
                )
                if route is not None:
                    assert isinstance(resolved_model, ManagedModelProvider)
                    cleanup.push_async_callback(resolved_model.close)
                await state.list_sources(identity.id)
                await _recover_agent_state(state, identity.id, resolved_clock)
                artifact_store = await AgentHomeArtifactStore.open(
                    agent_id=identity.id,
                    registry=state,
                    byte_storage=artifact_storage,
                    clock=resolved_clock,
                    id_factory=resolved_ids,
                )
                cleanup.push_async_callback(artifact_store.close)
                return await cls._compose(
                    identity=identity,
                    home=None,
                    session_folders=SessionFolders(SessionFolder(None, None)),
                    hosted=True,
                    writer_lock=None,
                    store=state,
                    close_state=False,
                    model=resolved_model,
                    model_profile=profile,
                    model_route=route,
                    context_builder=None,
                    tools=None,
                    limits=resolved_limits,
                    host_capacity=None if config is None else config.host_capacity,
                    config=config,
                    task_routes={} if config is None else config.task_routes,
                    source_types=() if config is None else config.source_types,
                    admission_observations=(
                        False if config is None else config.admission_observations
                    ),
                    model_call_policy=policy,
                    clock=resolved_clock,
                    id_factory=resolved_ids,
                    secret_provider=runtime_secrets,
                    mcp_client_factory=mcp_client_factory,
                    mcp_connection_provider=mcp_connection_provider,
                    keychain=credential_session,
                    owns_credential_session=owns_credentials,
                    model_validator=None,
                    observer=observer,
                    diagnostics=diagnostics,
                    approval_handler=approval_handler,
                    artifact_store=artifact_store,
                    artifact_delivery=None,
                    advisory_storage=advisory_storage,
                    admission_cleanup=cleanup,
                )

        embedded: Self
        embedded, cancelled = await _await_async_completion(compose)
        if cancelled:
            await embedded.close()
            raise asyncio.CancelledError
        return embedded

    @classmethod
    async def _compose(
        cls,
        *,
        identity: AgentIdentity,
        home: Path | None,
        session_folders: SessionFolders,
        hosted: bool,
        writer_lock: _WriterLock | None,
        store: StateStore,
        model: ModelProvider | None,
        model_profile: ModelProfile | None,
        model_route: ModelRoute | None,
        context_builder: ContextBuilder | None,
        tools: ToolRuntime | None,
        limits: LoopLimits,
        analysis_limits: AnalysisLimits | None = None,
        host_capacity: HostCapacityLimits | None = None,
        # Each source type reads its own limits from it.
        config: AgentConfig | None = None,
        source_types: tuple[SourceType, ...] = (),
        admission_observations: bool = False,
        model_call_policy: ModelCallPolicy,
        clock: Callable[[], datetime],
        id_factory: Callable[[str], str],
        secret_provider: SecretProvider,
        mcp_client_factory: MCPClientFactory | None,
        mcp_connection_provider: MCPConnectionProvider | None,
        keychain: CredentialSession,
        owns_credential_session: bool,
        model_validator: ModelProvider | None,
        observer: AgentObserver | None,
        approval_handler: ApprovalHandler | None,
        artifact_store: AgentHomeArtifactStore,
        diagnostics: PrivateDiagnosticSink | None = None,
        artifact_delivery: LocalArtifactDelivery | None,
        advisory_storage: AdvisoryStorage | None = None,
        close_state: bool = True,
        admission_cleanup: AsyncExitStack | None = None,
        model_is_saved: bool = False,
        task_routes: Mapping[ModelTask, ModelRoute] = MappingProxyType({}),
    ) -> Self:
        if model_route is not None and not isinstance(model, ManagedModelProvider):
            raise AgentNotConfiguredError(
                "configured model route did not produce a managed provider"
            )
        # Hosted hosts have no local file authority: no folder type, no session source.
        registry = SourceTypeRegistry(source_types, local_files=not hosted)

        def session_source() -> SessionFolderSource | None:
            folder = session_folders.current
            return (
                None
                if folder.workspace is None or folder.backend is None
                else SessionFolderSource.for_workspace(identity.id, folder.workspace)
            )

        catalog_service = CatalogService(store, store)
        data_view = CatalogDataView(
            store, catalog_service, store, registry, session_source=session_source
        )
        host_capacity = host_capacity or HostCapacityLimits()
        backend_context = SourceBackendContext(
            store=store,
            catalog=data_view,
            # The same resolution as reconstructing a source: an environment
            # variable reference works next to keychain ones.
            secret_provider=default_secret_provider(secret_provider or keychain),
            clock=clock,
            host_capacity=host_capacity,
            read_limits=None,
            deadline_reader=lambda: admission_coordinator.current_deadline(),
            observer=observer if admission_observations else None,
            home=home,
            session_folders=session_folders,
        )
        source_backends: dict[SourceOperation, dict[str, Any]] = {
            operation: {} for operation in SourceOperation
        }
        for source_type in registry.types():
            type_context = (
                backend_context
                if config is None or source_type.limits is None
                else replace(backend_context, read_limits=source_type.limits(config))
            )
            for operation, backend in source_type.backends(type_context).items():
                source_backends[operation][source_type.adapter_id] = backend

        def request_refresh(source_id: str, names: tuple[str, ...]) -> None:
            embedded.keeper.miss(source_id)

        async def schema_changed(source_id: str, facts: WriteFacts) -> None:
            await embedded._after_schema_change(source_id, facts)

        async def connect_attach(source: ResourceSource) -> SourceRegistration:
            return await embedded.attach(source)

        async def connect_store(adapter_id: str, secret: str) -> SecretReference:
            return await embedded.store_source_credential(adapter_id, secret)

        async def connect_delete(adapter_id: str, reference: SecretReference) -> None:
            await embedded.delete_source_credential(adapter_id, reference)

        def connected(run_id: str, registration: SourceRegistration) -> None:
            embedded._connected_in_run.setdefault(run_id, []).append(registration)

        source_connect = source_connect_declarations(
            registry,
            attach=connect_attach,
            store_credential=connect_store,
            delete_credential=connect_delete,
            secrets=secret_provider,
            connected=connected,
        )

        catalog = catalog_declarations(
            identity.id,
            data_view,
            source_backends[SourceOperation.LIVE_LOOKUP],
            request_refresh=request_refresh,
        )
        if admission_cleanup is not None:
            for backend in _backends_with(source_backends, "close"):
                admission_cleanup.push_async_callback(backend.close)
        from ..adapters.analytical_workspace.runtime import runtime_status

        scientific_admitted = not hosted and runtime_status()["available"] is True
        admitted_analysis_limits = analysis_limits or AnalysisLimits()
        export_arrow_bounds = (
            (
                min(100_000, admitted_analysis_limits.table_rows),
                min(256, admitted_analysis_limits.table_columns),
                min(
                    admitted_analysis_limits.file_bytes,
                    admitted_analysis_limits.input_bytes,
                    admitted_analysis_limits.decoded_bytes,
                    admitted_analysis_limits.scratch_bytes,
                ),
            )
            if scientific_admitted
            else None
        )
        # The scratchpad keeps working DuckDB tables under the agent home; a
        # homeless or hosted agent has none.
        scratchpad = (
            None
            if home is None or hosted
            else Scratchpad(
                home / "scratchpad",
                clock=clock,
                live=lambda: _live_scratch_areas(
                    admission_coordinator, job_owner, routine_owner
                ),
            )
        )
        scratch_queries = (
            None
            if scratchpad is None
            else ScratchQueries(
                scratchpad, artifact_store if artifact_store.available else None
            )
        )
        if scratchpad is not None and admission_cleanup is not None:
            admission_cleanup.push_async_callback(scratchpad.close)
        relational_export = (
            exact_export_declarations(
                identity.id,
                source_backends[SourceOperation.TABULAR_EXPORT],
                clock,
                arrow_bounds=export_arrow_bounds,
                scratch=scratch_queries,
            )
            if artifact_store.available
            else None
        )
        # Combined queries join their inputs in the same private DuckDB worker
        # as file queries; it needs local scratch, so homeless hosts omit them.
        combined_engine = (
            None
            if home is None
            else LocalFileQueryBackend(
                scratch_parent=home / "combined-query-scratch",
                limits=LocalFileQueryLimits(
                    max_result_rows=DATA_QUERY_MAX_ROWS,
                    max_result_bytes=DATA_QUERY_MAX_BYTES,
                ),
            )
        )
        if combined_engine is not None and admission_cleanup is not None:
            admission_cleanup.push_async_callback(combined_engine.close)
        relational_query = data_query_declarations(
            identity.id,
            source_backends[SourceOperation.SQL_READ],
            combined_engine=combined_engine,
            tabular_backends=source_backends[SourceOperation.TABULAR_READ],
            path_backends=source_backends[SourceOperation.PATH_QUERY],
            request_refresh=request_refresh,
            scratch=scratch_queries,
            time_limit_codes=registry.errors().time_limits,
            file_outputs=(
                exact_export_outputs(allow_arrow=export_arrow_bounds is not None)
                if relational_export is not None
                else ()
            ),
        )
        relational_write = relational_write_declarations(
            identity.id,
            source_backends[SourceOperation.RELATIONAL_WRITE],
            data_view.source_adapter_id,
            dialects=tuple(
                item.dialect
                for item in registry.types()
                if SourceOperation.RELATIONAL_WRITE in item.operations
                and item.dialect is not None
            ),
            table_creators=tuple(
                item.label for item in registry.types() if item.creates_tables
            ),
        )
        if hosted != (session_folders.current.workspace is None):
            raise AgentHomeError("workspace composition is inconsistent")
        if hosted != (artifact_delivery is None):
            raise AgentHomeError("artifact delivery composition is inconsistent")
        # file_read and file_search reach folder sources and the agent's own
        # outputs (by name); a hosted home has only its outputs.
        folder_files = bool(source_backends[SourceOperation.FILE_SEARCH]) and not hosted
        source_files = (
            source_file_declarations(
                identity.id,
                (source_backends[SourceOperation.FILE_SEARCH] if folder_files else {}),
                (source_backends[SourceOperation.TEXT_READ] if folder_files else {}),
                output_executors=(
                    output_executors(artifact_store) if artifact_store.available else ()
                ),
            )
            if folder_files or artifact_store.available
            else None
        )
        api_fetch = (
            fetch_declarations(
                identity.id,
                source_backends[SourceOperation.FETCH],
                request_refresh=request_refresh,
            )
            if source_backends[SourceOperation.FETCH]
            else None
        )
        memory_lock = asyncio.Lock()
        skill_lock = asyncio.Lock()
        available_sources = tuple(
            registration
            for registration in await store.list_sources(identity.id)
            if registration.active and registry.get(registration.adapter_id)
        )
        for registration in available_sources:
            if await store.list_relational_write_scopes(
                identity.id, registration.id
            ) and not registry.supports(
                registration.adapter_id, SourceOperation.RELATIONAL_WRITE
            ):
                raise AgentHomeError(
                    "stored relational write scope is foreign to its source type"
                )
        source_capacities = {
            f"source:{registration.id}": registry.read_capacity(
                registration.adapter_id, host_capacity
            )
            for registration in available_sources
        }
        admission_coordinator = RunAdmissionCoordinator(
            observer=observer if admission_observations else None,
            execution_capacity=host_capacity.execution_capacity,
            foreground_execution_reserve=host_capacity.foreground_execution_reserve,
            provider_capacity=host_capacity.provider_capacity,
            foreground_provider_reserve=host_capacity.foreground_provider_reserve,
            source_resource_capacities=source_capacities,
            sqlite_pressure_capacity=host_capacity.sqlite_pressure_capacity,
            analysis_worker_capacity=(
                1 if analysis_limits is None else analysis_limits.worker_count
            ),
        )
        memory_store = MemoryStore(home, memory_lock, storage=advisory_storage)
        skill_store = SkillStore(home, skill_lock, storage=advisory_storage)
        if advisory_storage is not None:
            await memory_store.read_context()
            await skill_store.list_skills()
        memory = memory_set_declarations(memory_store)
        skills = skill_declarations(skill_store)
        semantics = semantic_declarations(identity.id, store)
        artifacts = (
            artifact_declarations(
                artifact_delivery,
                artifact_store,
                folders=session_folders,
                clock=clock,
            )
            if artifact_store.available
            else None
        )
        distribution_owner = DistributionOwner(agent_id=identity.id, store=store)
        job_owner = JobOwner(
            agent_id=identity.id,
            store=store,
            clock=clock,
            id_factory=id_factory,
            per_run_max_tokens=limits.max_total_tokens,
        )
        job_lifecycle = job_capability_declarations(job_owner)
        job_run_lifecycle, delegate_executor = job_run_capability_declarations(
            job_owner
        )
        data_declarations = _domain_declarations(
            DATA_DOMAIN_OWNER_ID,
            catalog,
            relational_query,
            relational_export,
            relational_write,
            source_files,
            api_fetch,
        )
        memory_declarations = _domain_declarations(MEMORY_DOMAIN_OWNER_ID, memory)
        skill_declaration_bundle = _domain_declarations(SKILL_DOMAIN_OWNER_ID, skills)
        semantic_declaration_bundle = _domain_declarations(
            SEMANTIC_DOMAIN_OWNER_ID, semantics
        )
        artifact_declaration_bundle = (
            None
            if artifacts is None
            else _domain_declarations(ARTIFACT_DOMAIN_OWNER_ID, artifacts)
        )
        job_declaration_bundle = _domain_declarations(
            JOB_DOMAIN_OWNER_ID, job_lifecycle
        )
        job_run_declaration_bundle = _domain_declarations(
            JOB_RUN_DOMAIN_OWNER_ID, job_run_lifecycle
        )
        data_domain = DataCapabilityDomain(
            data_declarations,
            data_view,
            registry,
            relational_export_available=relational_export is not None,
            combined_query_available=combined_engine is not None,
            source_files_available=folder_files,
            outputs_available=artifact_store.available,
            path_query_available=any(
                capability.id == PATH_QUERY_CAPABILITY_ID
                for capability in relational_query.capabilities
            ),
            fetch_available=api_fetch is not None,
            approved_hosts=None if api_fetch is None else api_fetch.approved_hosts,
            write_backends=source_backends[SourceOperation.RELATIONAL_WRITE],
            schema_changed=schema_changed,
            scratchpad=scratchpad,
            artifacts=artifact_store if artifact_store.available else None,
        )
        if scratchpad is not None:
            # A job's area goes when the job ends; an occurrence's when it is final.
            job_owner.bind_ended(lambda job_id: scratchpad.delete(job_area(job_id)))
        skill_domain = SkillCapabilityDomain(
            skill_declaration_bundle, transcript_loader=store.load
        )
        semantic_domain = SemanticCapabilityDomain(
            semantic_declaration_bundle,
            data_view,
            store,
        )
        memory_domain = MemoryCapabilityDomain(
            memory_declarations,
            validate_schema_independent=semantic_domain.validate_schema_independent_memory,
        )
        artifact_domain = (
            None
            if artifact_declaration_bundle is None
            else ArtifactCapabilityDomain(
                artifact_declaration_bundle,
                data_view,
                store,
                artifact_store,
                artifact_delivery,
                session_folders,
                clock=clock,
            )
        )
        job_domain = JobCapabilityDomain(job_declaration_bundle, job_owner)
        job_run_domain = JobRunCapabilityDomain(job_run_declaration_bundle, job_owner)
        source_connect_domain = (
            None
            if source_connect is None
            else SourceConnectDomain(
                _domain_declarations(SOURCE_CONNECT_DOMAIN_OWNER_ID, source_connect),
                registry,
            )
        )
        resolved_mcp_client_factory: MCPClientFactory
        if mcp_client_factory is None:
            resolved_mcp_client_factory = SDKMCPClientFactory()
        else:
            resolved_mcp_client_factory = mcp_client_factory
        try:
            mcp_domain, mcp_activated_bindings, mcp_executors = (
                await activate_mcp_domain(
                    agent_id=identity.id,
                    store=store,
                    client_factory=resolved_mcp_client_factory,
                    secrets=secret_provider,
                    connection_provider=mcp_connection_provider,
                    clock=clock,
                    model_ids=_mcp_model_ids(model_route, model_profile, task_routes),
                )
            )
        except MCPAdmissionError as error:
            if model_route is None or error.code != "mcp_schema_unsupported":
                raise
            raise AgentModelConfigurationError(
                "The saved model route is incompatible with attached MCP tools. "
                "Choose a compatible model or update MCP access."
            ) from error
        if admission_cleanup is not None:
            for activated in mcp_activated_bindings:
                admission_cleanup.push_async_callback(activated.executor.close)
        analysis_domain = (
            None
            if hosted
            else AnalysisCapabilityDomain(
                admission_coordinator,
                artifact_domain,
                artifact_store,
                observer=observer,
                **({"limits": analysis_limits} if analysis_limits is not None else {}),
                scope_names=lambda agent_id, scope: run_scope_names(
                    data_view, agent_id, scope
                ),
                transcript_loader=store.load,
            )
        )
        base_domains = (
            *((analysis_domain,) if analysis_domain is not None else ()),
            data_domain,
            memory_domain,
            skill_domain,
            semantic_domain,
            job_domain,
            job_run_domain,
            *((artifact_domain,) if artifact_domain is not None else ()),
            *((mcp_domain,) if mcp_domain is not None else ()),
            *((source_connect_domain,) if source_connect_domain is not None else ()),
        )
        base_executors = (
            *((analysis_domain,) if analysis_domain is not None else ()),
            *catalog.executors,
            *relational_query.executors,
            *(relational_export.executors if relational_export is not None else ()),
            *relational_write.executors,
            *(source_files.executors if source_files is not None else ()),
            *(api_fetch.executors if api_fetch is not None else ()),
            *memory.executors,
            *skills.executors,
            *semantics.executors,
            *job_lifecycle.executors,
            *job_run_lifecycle.executors,
            *(artifacts.executors if artifacts is not None else ()),
            *mcp_executors,
            *(source_connect.executors if source_connect is not None else ()),
        )
        distribution_lifecycle = distribution_capability_declarations(
            distribution_owner
        )
        distribution_declaration_bundle = _domain_declarations(
            DISTRIBUTION_DOMAIN_OWNER_ID, distribution_lifecycle
        )
        distribution_domain = DistributionCapabilityDomain(
            distribution_declaration_bundle,
            distribution_owner,
        )

        async def read_execution_contracts(
            *,
            agent_id: str,
            capability_ids: tuple[str, ...],
            connector_binding_ids: tuple[str, ...],
            model_route_ids: tuple[str, ...],
        ) -> ExecutionContractBindings:
            return await _current_execution_contracts(
                store,
                capabilities,
                models.current.contracts,
                agent_id=agent_id,
                capability_ids=capability_ids,
                connector_binding_ids=connector_binding_ids,
                model_route_ids=model_route_ids,
            )

        routine_owner = RoutineOwner(agent_id=identity.id, store=store, clock=clock)
        routine_lifecycle = routine_capability_declarations(routine_owner)
        routine_declaration_bundle = _domain_declarations(
            ROUTINE_DOMAIN_OWNER_ID, routine_lifecycle
        )
        routine_domain = RoutineCapabilityDomain(
            routine_declaration_bundle,
            routine_owner,
        )

        async def look_at_source(registration: SourceRegistration) -> Path | None:
            """Bring the change log up to date, or say why it cannot be."""

            if registry.supports(registration.adapter_id, SourceOperation.FETCH):
                raise CapabilityInputError(
                    "source_operation_unsupported",
                    "Daita fills an API source's folder itself; read the API with "
                    f"{API_READ_TOOL_NAME}.",
                )
            state = await store.load_source_state(identity.id, registration.id)
            if state is not None and not state.keep_current:
                raise CapabilityInputError(
                    "source_updates_off",
                    "Keeping this source's catalog current is switched off.",
                )
            await embedded.keeper.check(registration.id, wait=SOURCE_LOOK_SECONDS)
            facts = embedded.keeper.facts(registration.id)
            if facts.failures:
                raise CapabilityInputError(
                    "source_unavailable",
                    "The source could not be read.",
                    {"reason": facts.error_code},
                )
            if registration.adapter_id != FOLDER_ADAPTER_ID:
                return None
            return Path(folder_source_from_registration(registration).root)

        check_read_executors = (
            SourceChangesExecutor(
                identity.id,
                store,
                look=look_at_source,
                list_artifacts=lambda limit: artifact_store.list_refs(
                    limit=limit, newest_first=True
                ),
                clock=clock,
            ),
            ApiReadExecutor(identity.id, source_backends[SourceOperation.FETCH]),
            FinishedWorkExecutor(
                identity.id,
                store,
                lambda: distribution_owner.list(include_acknowledged=True),
            ),
        )
        check_reads_domain = CheckReadsDomain(
            check_read_declarations(check_read_executors),
            data_view.source_outbound_sensitivity,
        )
        domains = (
            *base_domains,
            distribution_domain,
            routine_domain,
            check_reads_domain,
        )
        registered_executors = (
            *base_executors,
            *distribution_lifecycle.executors,
            *routine_lifecycle.executors,
            *check_read_executors,
        )
        if hosted:
            declared_capability_ids = {
                capability.id
                for domain in domains
                for capability in domain.declarations.capabilities
            }
            declared_view_ids = {
                view.capability_id
                for domain in domains
                for view in domain.declarations.tool_views
            }
            registered_executor_ids = {
                executor.executor_id for executor in registered_executors
            }
            if (
                declared_capability_ids & SOURCE_FILE_CAPABILITY_IDS
                or declared_view_ids & SOURCE_FILE_CAPABILITY_IDS
                or PATH_QUERY_EXECUTOR_ID in registered_executor_ids
                or session_source() is not None
                or declared_capability_ids & LOCAL_ARTIFACT_EDIT_CAPABILITY_IDS
                or declared_view_ids & LOCAL_ARTIFACT_EDIT_CAPABILITY_IDS
                or registered_executor_ids & LOCAL_ARTIFACT_EDIT_EXECUTOR_IDS
                or session_folders.current.backend is not None
                or artifact_delivery is not None
            ):
                raise AgentHomeError("hosted composition contains local file authority")
        capabilities = CapabilityRegistry(
            declarations=tuple(domain.declarations for domain in domains),
            executors=registered_executors,
        )
        if artifact_domain is not None:
            artifact_domain.bind_capability_registry(capabilities)

        async def resolve_run_sources(run: RunInput):
            scope = await resolve_effective_source_scope(run, data_view)
            # Every origin: a run is a use, so its sources are checked soon.
            embedded.keeper.use(tuple(scope.source_ids))
            return scope

        # The one loop and runtime serve foreground, routine and job runs,
        # so the host diagnostic sink sees every origin beside the caller observer.
        run_observer = observe_all(observer, diagnostics)

        capability_runtime = CapabilityRuntime(
            capabilities,
            domains,
            effect_receipts=store,
            execution_contract_reader=read_execution_contracts,
            approval_handler=approval_handler,
            admission_coordinator=admission_coordinator,
            effect_coordinator=admission_coordinator.effect_coordinator,
            owner_management_locks={
                MEMORY_DOMAIN_OWNER_ID: memory_lock,
                SKILL_DOMAIN_OWNER_ID: skill_lock,
            },
            source_scope_resolver=resolve_run_sources,
            observer=run_observer,
            clock=clock,
            artifacts=artifact_store,
            limits=limits,
        )
        native_domains = tuple(
            domain
            for domain in domains
            if domain.domain_owner_id != MCP_DOMAIN_OWNER_ID
        )
        initial_mcp_executor_ids = {item.executor_id for item in mcp_executors}
        native_executors = tuple(
            executor
            for executor in registered_executors
            if executor.executor_id not in initial_mcp_executor_ids
        )

        async def stage_mcp_catalog(
            bindings: tuple[MCPServerBinding, ...],
            existing: tuple[MCPActivatedBinding, ...],
        ) -> tuple[tuple[MCPActivatedBinding, ...], Callable[[], None]]:
            """Stage without I/O, then publish synchronously under system admission."""
            next_domain, next_bindings, next_executors = await activate_mcp_domain(
                agent_id=identity.id,
                store=store,
                client_factory=resolved_mcp_client_factory,
                secrets=secret_provider,
                connection_provider=mcp_connection_provider,
                clock=clock,
                bindings=bindings,
                existing=existing,
                model_ids=embedded._attached_model_ids(),
            )
            next_domains = (
                *native_domains,
                *((next_domain,) if next_domain is not None else ()),
            )
            next_registry = CapabilityRegistry(
                declarations=tuple(domain.declarations for domain in next_domains),
                executors=(*native_executors, *next_executors),
            )
            capability_runtime._catalog_owners(next_registry, next_domains)

            def publish() -> None:
                nonlocal capabilities
                # No await: every reader switches before another task can run.
                capability_runtime._replace_catalog(next_registry, next_domains)
                if artifact_domain is not None:
                    artifact_domain.bind_capability_registry(next_registry)
                capabilities = next_registry
                embedded._capabilities = next_registry
                embedded._mcp_activated_bindings = {
                    item.binding.binding_id: item for item in next_bindings
                }

            return next_bindings, publish

        def session_folder_context() -> SessionFolderContext | None:
            backend, source = session_folders.current.backend, session_source()
            if backend is None or source is None:
                return None
            return SessionFolderContext(
                workspace_id=backend.workspace_id,
                sensitivity=backend.sensitivity,
                facts=FrozenJsonObject.from_mapping(
                    {
                        **backend.model_context().to_dict(),
                        "source": source.display_name,
                    }
                ),
            )

        transcripts = store

        def build_model(
            model: ModelProvider | None,
            profile: ModelProfile | None,
            route: ModelRoute | None,
        ) -> SessionModel:
            """Everything a run takes from its model, for one model."""

            admitted = _admit_host_model(
                model,
                admission_coordinator,
                identity=identity.id,
                home=home,
                profile=profile,
                owned=route is not None,
            )
            if admitted is None:
                return SessionModel(profile=profile)
            model_context = context_builder
            model_tools = tools
            if model_context is None:
                assert profile is not None
                if not profile.supports_tools:
                    raise AgentNotConfiguredError(
                        "the data agent requires a tool-capable model profile"
                    )
                model_context = AgentContextBuilder(
                    data_view,
                    profile=profile,
                    user_timezone=(lambda: None) if hosted else None,
                    effect_receipts=store,
                    jobs=store,
                    memory=memory_store,
                    skills=skill_store,
                    semantics=store,
                    session_folder=session_folder_context,
                    save_folders=(
                        None
                        if artifact_delivery is None
                        else artifact_delivery.save_folders
                    ),
                    max_context_evidence_bytes=limits.max_context_evidence_bytes,
                )
                model_tools = capability_runtime
            return SessionModel(
                loop=AgentLoop(
                    model=admitted,
                    context_builder=model_context,
                    tools=_require_value(model_tools),
                    transcripts=transcripts,
                    limits=limits,
                    model_call_policy=model_call_policy,
                    clock=clock,
                    observer=run_observer,
                    stream_model_calls=(
                        profile.supports_streaming if profile is not None else False
                    ),
                    preparation_scope=lambda run: _source_snapshot(store, run.agent_id),
                ),
                context_builder=model_context,
                profile=profile,
                route=route,
                route_ids=_stage_c_model_routes(model, route),
                # The host's retry wrapper is not caller configuration; frozen
                # contracts keep describing the declared provider and profile.
                contracts=_model_execution_contracts(
                    model, profile, route, model_call_policy
                ),
                provider=(
                    None if route is None else cast(ManagedModelProvider, admitted)
                ),
            )

        models = SessionModels(
            build_model(model, model_profile, model_route),
            tasks={
                task: build_model(
                    create_model_route_provider(route, secret_provider=secret_provider),
                    route.model_profile,
                    route,
                )
                for task, route in task_routes.items()
            },
            delete_login=keychain.delete,
            close_seconds=model_call_policy.cleanup_timeout_seconds,
        )

        async def machine_run_scope(
            origin: RunOrigin,
            source_ids: tuple[str, ...],
            model_route_ids: tuple[str, ...],
            reads_for_check: bool = False,
        ) -> MachineRunScope:
            """Fix what a routine or job run may use as it starts (invariant 6)."""

            sources = await resolve_machine_source_scope(
                identity.id, source_ids, data_view
            )
            # The scope lists sources and resources together; a source with
            # nothing readable contributes nothing.
            unrestricted = tuple(sorted(sources.unrestricted_source_ids))
            source_tuple = (
                tuple(sorted(sources.source_ids))
                if sources.resource_ids or unrestricted
                else ()
            )
            resource_tuple = tuple(sorted(sources.resource_ids))
            excluded = machine_run_excluded_owners(origin)
            if reads_for_check:
                excluded -= {CHECK_READS_DOMAIN_OWNER_ID}
            capability_ids = machine_run_capability_ids(capabilities, excluded)
            if reads_for_check:
                capability_ids = tuple(
                    capability_id
                    for capability_id in capability_ids
                    if (
                        capability_id in CHECK_CAPABILITY_IDS
                        or capabilities.resolve_domain_owner(capability_id)
                        in {MCP_DOMAIN_OWNER_ID, CHECK_READS_DOMAIN_OWNER_ID}
                    )
                    and capabilities.capability(capability_id).operational_effect
                    is OperationalEffect.NONE
                )
            connector_ids = machine_run_connector_binding_ids(capabilities)
            return MachineRunScope(
                source_ids=source_tuple,
                resource_ids=resource_tuple,
                unrestricted_source_ids=unrestricted,
                capability_ids=capability_ids,
                connector_binding_ids=connector_ids,
                contract_bindings=await read_execution_contracts(
                    agent_id=identity.id,
                    capability_ids=capability_ids,
                    connector_binding_ids=connector_ids,
                    model_route_ids=model_route_ids,
                ),
            )

        async def subrun_scope(
            parent: ExecutionScope,
            source_ids: tuple[str, ...],
            scope_id: str,
            read_only: bool,
        ) -> ExecutionScope:
            """A sub-run's scope: its main run's, narrowed, never widened.

            A read-only sub-run keeps only capabilities without an effect.
            """

            excluded = machine_run_excluded_owners(RunOrigin.JOB_SUBRUN)
            capability_ids = tuple(
                capability_id
                for capability_id in parent.allowed_capability_ids
                if capability_id in capabilities.capability_ids
                and capabilities.resolve_domain_owner(capability_id) not in excluded
                and not (
                    read_only
                    and capabilities.capability(capability_id).operational_effect
                    is not OperationalEffect.NONE
                )
            )
            sources = parent.allowed_source_ids
            unrestricted = parent.unrestricted_source_ids
            # An ID hashes its source, so tables of a dropped source never match.
            resources = parent.allowed_resource_ids
            if source_ids:
                sources = tuple(sorted(set(sources) & set(source_ids)))
                unrestricted = tuple(sorted(set(unrestricted) & set(source_ids)))
                if not sources:
                    resources = ()
            bindings = parent.contract_bindings
            return replace(
                parent,
                scope_id=scope_id,
                allowed_capability_ids=capability_ids,
                allowed_operational_effects=(
                    frozenset({OperationalEffect.NONE})
                    if read_only
                    else parent.allowed_operational_effects
                ),
                allowed_source_ids=sources,
                allowed_resource_ids=resources,
                unrestricted_source_ids=unrestricted,
                contract_bindings=ExecutionContractBindings(
                    capability_contracts={
                        key: value
                        for key, value in bindings.capability_contracts.items()
                        if key in capability_ids
                    },
                    tool_origins={
                        key: value
                        for key, value in bindings.tool_origins.items()
                        if key in capability_ids
                    },
                    model_routes={
                        route_id: models.current.contracts[route_id]
                        for route_id in models.current.route_ids
                    },
                ),
                # A person chose the model sub-runs use; the run cannot.
                eligible_model_routes=models.current.route_ids,
            )

        async def execute_job_run(
            run_input: RunInput,
            *,
            requester: str,
            stop_after_input_tokens: int | None,
            main: bool,
            admitted: Callable[[], Awaitable[bool]] | None = None,
            background: RunChildren | None = None,
        ) -> LoopExit | None:
            # The model this run holds, never a newer one.
            loop = models.current.loop
            if loop is None:
                return None
            run_input = await capability_runtime.freeze_source_scope(run_input)
            conversation_id = run_input.conversation_id or run_input.id
            predecessor_run = await store.latest_terminal_conversation_run(
                identity.id, conversation_id
            )
            predecessor = (
                None
                if predecessor_run is None
                else ConversationPredecessor.from_run(predecessor_run)
            )
            options = RunSessionOptions(
                requester=requester,
                stop_after_input_tokens=stop_after_input_tokens,
                background=background,
            )
            run_seconds = MODE_POLICIES[run_input.mode].wall_seconds(
                limits.max_wall_time_seconds
            )
            deadline = asyncio.get_running_loop().time() + run_seconds

            async def execute(
                lease: AdmissionLease | None,
                until: float,
                main_pauses: ApprovalPauses | None = None,
            ) -> LoopExit | None:
                session = RunSession(
                    run=run_input,
                    writer=RunSessionWriter(store, run_input, predecessor=predecessor),
                    absolute_deadline=until,
                    cancellation=(
                        RunCancellationToken() if lease is None else lease.cancellation
                    ),
                    options=options,
                    admission_lease=lease,
                    predecessor=predecessor,
                    main_pauses=main_pauses,
                )
                prepared = await loop.prepare(session)
                try:
                    return await loop.run(session.with_prepared(prepared))
                finally:
                    # Sub-runs never outlive the run that started them.
                    if background is not None:
                        await background.stop()

            if not main:
                # A sub-run runs inside its main run's admission and deadline.
                parent = admission_coordinator.current_lease()
                if parent is None:
                    return await execute(None, deadline)
                return await execute(
                    None,
                    min(deadline, parent.absolute_deadline),
                    parent.approval_pauses,
                )
            try:
                # Waiting for a slot is bounded but does not use the run's time.
                lease = await admission_coordinator.admit_execution(
                    WorkloadClass.JOB,
                    run_input.id,
                    conversation_id=conversation_id,
                    absolute_deadline=deadline,
                    run_seconds=run_seconds,
                )
            except TimeoutError:
                return None
            async with lease, session_folders.hold():
                if admitted is not None and not await admitted():
                    return None
                return await execute(lease, lease.absolute_deadline)

        job_executor: JobRunExecutor | None = (
            execute_job_run if models.latest.loop is not None else None
        )
        job_supervisor = JobSupervisor(
            agent_id=identity.id,
            owner=job_owner,
            execute_run=job_executor,
            machine_scope=machine_run_scope,
            subrun_scope=subrun_scope,
            load_transcript=store.load,
            load_result=store.result,
            list_artifacts=lambda conversation_id, limit: artifact_store.list_refs(
                conversation_id=conversation_id, limit=limit, newest_first=True
            ),
            models=models,
            per_run_max_tokens=limits.max_total_tokens,
            per_run_max_cost_usd=limits.max_estimated_cost_usd,
            clock=clock,
            id_factory=id_factory,
            admission=admission_coordinator,
            subrun_parallelism=host_capacity.job_parallelism,
        )
        job_owner.bind_supervisor(
            wake=job_supervisor.wake, cancel=job_supervisor.cancel
        )
        delegate_executor.bind_supervisor(job_supervisor)

        async def execute_routine_run(
            occurrence: RoutineOccurrence,
            run_input: RunInput,
        ) -> LoopExit | None:
            loop = models.current.loop
            if loop is None:
                return None
            routine = await store.load_scheduled_routine(
                identity.id,
                occurrence.routine_id,
            )
            if routine is None or routine.revision != occurrence.routine_revision:
                return None
            async with _source_snapshot(store, identity.id):
                run_input = await capability_runtime.freeze_source_scope(run_input)
            run_seconds = MODE_POLICIES[run_input.mode].wall_seconds(
                limits.max_wall_time_seconds
            )
            # Waiting for a slot is bounded but does not use the run's time.
            lease = await admission_coordinator.admit_execution(
                WorkloadClass.ROUTINE,
                run_input.id,
                conversation_id=run_input.conversation_id or run_input.id,
                absolute_deadline=asyncio.get_running_loop().time() + run_seconds,
                run_seconds=run_seconds,
            )
            async with lease, session_folders.hold():
                # A routine is self-contained: its runs live in its own
                # conversation, named by its ID, and import no history. Its
                # Inbox conversation is only where results go.
                prior_messages: tuple[CanonicalMessage, ...] = ()
                predecessor_run = await store.latest_terminal_conversation_run(
                    identity.id,
                    run_input.conversation_id or run_input.id,
                )
                predecessor = (
                    None
                    if predecessor_run is None
                    else ConversationPredecessor.from_run(predecessor_run)
                )
                session = RunSession(
                    run=run_input,
                    writer=RunSessionWriter(
                        store,
                        run_input,
                        predecessor=predecessor,
                    ),
                    absolute_deadline=lease.absolute_deadline,
                    cancellation=lease.cancellation,
                    options=RunSessionOptions(
                        requester=routine.title,
                        background=job_supervisor.open_children(run_input.id),
                    ),
                    admission_lease=lease,
                    predecessor=predecessor,
                )
                try:
                    prepared = await loop.prepare(
                        session,
                        prior_messages=prior_messages,
                    )
                    assert occurrence.claim_token is not None
                    assert run_input.execution_scope is not None
                    bound = await store.bind_routine_occurrence_run(
                        identity.id,
                        occurrence.occurrence_id,
                        claim_token=occurrence.claim_token,
                        run_id=run_input.id,
                        execution_scope=run_input.execution_scope,
                        bound_at=clock(),
                    )
                    if bound is None:
                        return None
                    return await loop.run(
                        session.with_prepared(prepared),
                        prior_messages=prior_messages,
                    )
                finally:
                    # Sub-runs never outlive the run that started them.
                    await job_supervisor.close_children(run_input.id)

        def repeatable_capabilities() -> dict[str, str]:
            # Fetching a URL declares an infrastructure change only so that a new
            # host is asked about; reading it again changes nothing.
            return {
                capability_id: capabilities.contract_digest(capability_id)
                for capability_id in capabilities.capability_ids
                if capability_id == FETCH_URL_CAPABILITY_ID
                or capabilities.capability(capability_id).operational_effect
                is OperationalEffect.NONE
            }

        async def check_scope(
            routine: ScheduledRoutine, check_id: str
        ) -> ExecutionScope:
            routes = models.current.route_ids
            fixed = await machine_run_scope(
                RunOrigin.SCHEDULED_ROUTINE,
                routine.source_ids,
                routes,
                reads_for_check=True,
            )
            return replace(
                routine_execution_scope(
                    routine,
                    check_id,
                    fixed,
                    routes=routes,
                    per_run_max_cost_usd=limits.max_estimated_cost_usd,
                    per_run_max_tokens=limits.max_total_tokens,
                ),
                allowed_operational_effects=frozenset({OperationalEffect.NONE}),
            )

        def source_arguments(tool: str) -> tuple[str, ...]:
            try:
                ids = capabilities.tool_capability_ids(tool)
            except KeyError:
                return ()  # the check refuses an unknown tool
            return tuple(
                dict.fromkeys(
                    ".".join(map(model_identity_key, path.split(".")))
                    for item in ids
                    for path, pattern in identity_ref_paths(
                        capabilities.capability(item).input_schema
                    )
                    if pattern == SOURCE_ID_PATTERN
                )
            )

        check_routine = RoutineChecker(
            runtime=capability_runtime,
            scope=check_scope,
            clock=clock,
            id_factory=id_factory,
        )
        if models.latest.loop is not None:
            routine_owner.bind_check(check_routine, source_arguments)
        routine_supervisor = RoutineSupervisor(
            agent_id=identity.id,
            store=store,
            owner=routine_owner,
            runtime=capability_runtime,
            distribution=distribution_owner,
            artifacts=artifact_store,
            execute_run=(
                execute_routine_run if models.latest.loop is not None else None
            ),
            machine_scope=machine_run_scope,
            models=models,
            per_run_max_tokens=limits.max_total_tokens,
            per_run_max_cost_usd=limits.max_estimated_cost_usd,
            clock=clock,
            id_factory=id_factory,
            repeatable=repeatable_capabilities,
            check=check_routine,
        )
        routine_owner.bind_wake(routine_supervisor.wake)
        if scratchpad is not None:
            routine_supervisor.bind_ended(
                lambda occurrence_id: scratchpad.delete(routine_area(occurrence_id))
            )
        embedded = cls(
            identity=identity,
            home=home,
            session_folders=session_folders,
            writer_lock=writer_lock,
            store=store,
            distribution_owner=distribution_owner,
            models=models,
            build_model=build_model if model_is_saved else None,
            transcripts=transcripts,
            capabilities=capabilities,
            catalog_service=catalog_service,
            data_view=data_view,
            capability_runtime=capability_runtime,
            approval_handler=approval_handler,
            job_owner=job_owner,
            routine_owner=routine_owner,
            routine_supervisor=routine_supervisor,
            job_supervisor=job_supervisor,
            execution_contract_reader=read_execution_contracts,
            semantic_domain=semantic_domain,
            memory_store=memory_store,
            skill_store=skill_store,
            artifact_store=artifact_store,
            artifact_delivery=artifact_delivery,
            admission_coordinator=admission_coordinator,
            host_capacity=host_capacity,
            source_types=registry,
            source_backends=source_backends,
            combined_query_engine=combined_engine,
            scratchpad=scratchpad,
            limits=limits,
            model_call_policy=model_call_policy,
            secret_provider=secret_provider,
            keychain=keychain,
            owns_credential_session=owns_credential_session,
            model_validator=model_validator,
            mcp_client_factory=resolved_mcp_client_factory,
            mcp_connection_provider=mcp_connection_provider,
            mcp_activated_bindings=mcp_activated_bindings,
            stage_mcp_catalog=stage_mcp_catalog,
            close_state=close_state,
            hosted=hosted,
            clock=clock,
            id_factory=id_factory,
        )
        if admission_cleanup is not None:
            admission_cleanup.pop_all()  # The completed runtime now owns cleanup.
        try:
            if scratchpad is not None:
                await scratchpad.sweep()
            await job_supervisor.start()
            await routine_supervisor.start()
            embedded.keeper.start()
        except BaseException:
            await embedded.close()
            raise
        return embedded

    @staticmethod
    def model_requires_explicit_limits(*, provider: str, model: str) -> bool:
        """Project exact release-reviewed profile admission through the facade."""

        if not isinstance(provider, str) or not provider:
            raise ValueError("provider must be non-empty text")
        if not isinstance(model, str) or not model:
            raise ValueError("model must be non-empty text")
        return reviewed_model_profile(f"{provider}:{model}") is None

    @staticmethod
    async def discover_models(
        *, provider: str, base_url: str | None = None, profile: str | None = None
    ) -> tuple[DiscoveredModel, ...]:
        """List the models this computer's account reports for one endpoint."""

        return await discover_models(
            provider=provider, base_url=base_url, profile=profile
        )

    @staticmethod
    async def model_access_warning(
        *,
        provider: str,
        base_url: str | None = None,
        model: str,
        profile: str | None = None,
    ) -> str | None:
        """Warn before validation about missing access or a small local context."""

        return await model_access_warning(
            provider=provider, base_url=base_url, model=model, profile=profile
        )

    async def authenticate_model_subscription(
        self,
        *,
        provider: str,
        on_verification: Callable[[CodexDevicePrompt], None],
        on_progress: Callable[[str], None] | None = None,
    ) -> str:
        """Run one provider-owned subscription login without persisting it."""

        self._require_open()
        definition = provider_definition(provider)
        if (
            definition is None
            or definition.authentication is not AuthenticationMode.CODEX_SUBSCRIPTION
        ):
            raise ValueError(
                "integrated subscription login is available only for Codex"
            )
        return await login_codex_subscription(
            on_verification=on_verification,
            on_progress=on_progress,
        )

    async def list_model_connections(self) -> tuple[ModelRouteCandidate, ...]:
        """The saved connections, one per provider, latest used first."""

        self._require_open()
        if self._home is None:
            return ()  # The caller owns externally stored configuration.
        document = await asyncio.to_thread(
            _read_model_configuration_document, self.home
        )
        try:
            entries = _saved_connections(document)
        except AgentHomeError:
            return ()  # Unreadable settings wait for a person to replace them.
        return _usable_connections(entries, agent_id=self.identity.id)

    async def disconnect_model(self, *, provider: str) -> None:
        """Forget one saved connection and delete its key."""

        provider = provider.strip().lower()
        async with self._admit_owned_system_work(
            "model-disconnect", self._model_management_lock
        ):
            self._require_open()
            document = await asyncio.to_thread(
                _read_model_configuration_document, self.home
            )
            entries = _saved_connections(document)
            kept = [item for item in entries if _connection_provider(item) != provider]
            if len(kept) == len(entries):
                raise ValueError(f"there is no saved connection for {provider}")
            assert isinstance(document, dict)
            remaining = {**document, "connections": kept}
            before = _owned_model_credential_references(self.identity.id, document)
            after = _owned_model_credential_references(self.identity.id, remaining)
            # An agent that must reopen first still uses its open route, so the
            # saved route and that one both count as in use.
            running = () if self.model_route is None else self.model_route.candidates
            in_use = {
                _connection_provider(item)
                for item in document["model_route"]["candidates"]
            } | {item.provider_id.partition(":")[0] for item in running}
            if provider in in_use:
                raise ValueError(
                    f"{provider} is the model in use; switch to another model first"
                )
            tasks = {
                **_usable_task_routes(document, agent_id=self.identity.id),
                **self.task_routes,
            }
            users = [
                task.label
                for task, route in tasks.items()
                if any(
                    item.provider_id.partition(":")[0] == provider
                    for item in route.candidates
                )
            ]
            if users:
                raise ValueError(
                    f"{provider} is the model of {' and '.join(users)}; "
                    "choose another one for them first"
                )
            # The key goes first: if a later step fails, the connection is still
            # listed and disconnecting it again finishes the job. A key that a
            # run in progress needs goes when that run ends.
            dropped = [before[uri] for uri in before.keys() - after.keys()]
            in_runs = [item for item in dropped if self._models.uses(item)]
            for reference in dropped:
                if reference not in in_runs:
                    await self._keychain.delete(reference)
            await _await_sync_completion(
                lambda: _write_model_configuration(self.home, remaining)
            )
            self._models.retire(in_runs)
            await self._models.delete_unused()  # the runs may have ended meanwhile

    async def configure_model(
        self,
        *,
        provider: str,
        model: str | None = None,
        api_key: str | None = None,
        subscription_credential: str | None = None,
        base_url: str | None = None,
        context_window_tokens: int | None = None,
        max_output_tokens: int | None = None,
        reasoning_effort: str | None = None,
        profile: str | None = None,
        task: ModelTask | None = None,
    ) -> ModelRoute:
        """Validate and atomically persist one non-secret model route.

        ``task`` gives that work its own model and leaves the main one as it is.

        The next run uses it, and runs in progress finish on the model they
        started with. An agent opened with its own configuration, or without a
        model, uses it once it is closed and reopened.
        Omitting the credential reuses the provider's saved login, only at the
        address it was saved for. Omitting the model switches to the provider's
        saved connection as it was last used, at another reasoning level if given.
        """

        if task is not None and not isinstance(task, ModelTask):
            raise TypeError("task must be ModelTask or None")
        # "default" clears a saved level; None leaves it as it is.
        effort = None if reasoning_effort == "default" else reasoning_effort
        saved: ModelRouteCandidate | None = None
        if model is None:
            if any(
                value is not None
                for value in (
                    base_url,
                    context_window_tokens,
                    max_output_tokens,
                )
            ):
                raise ValueError("choose a model to change its settings")
            saved = _connection_for(await self.list_model_connections(), provider)
            if saved is None:
                raise ValueError(
                    f"there is no saved connection for {provider}; choose a model"
                )
            model = saved.provider_id.partition(":")[2]
            base_url = saved.base_url
        provider_name, model_name, endpoint, requires_credential = (
            admit_model_selection(
                provider,
                model,
                base_url,
            )
        )
        definition = provider_definition(provider_name)
        requires_subscription_credential = (
            definition is not None
            and definition.authentication is AuthenticationMode.CODEX_SUBSCRIPTION
        )
        if requires_subscription_credential:
            if api_key is not None:
                raise ValueError("Codex subscription login does not accept an API key")
            if subscription_credential is not None and (
                not isinstance(subscription_credential, str)
                or not subscription_credential
            ):
                raise ValueError("Codex requires a Daita subscription login")
            credential_value = subscription_credential
        elif requires_credential:
            if subscription_credential is not None:
                raise ValueError("API providers do not accept a subscription login")
            if api_key is not None and (not isinstance(api_key, str) or not api_key):
                raise ValueError("API key is required for this provider")
            credential_value = api_key
        else:
            if api_key is not None or subscription_credential is not None:
                raise ValueError(
                    "this subscription or local provider does not accept a "
                    "credential during onboarding"
                )
            credential_value = None
        if profile is not None:
            if definition is None or definition.profile_credential is None:
                raise ValueError(f"{provider_name} does not use a named profile")
            # Saved like an API key: a keychain entry this agent owns.
            credential_value = definition.profile_credential(profile)
        if (
            credential_value is not None
            and len(credential_value.encode("utf-8")) > 64 * 1_024
        ):
            raise ValueError("provider credential exceeds its 64 KiB bound")

        async with self._admit_owned_system_work(
            "model-validation", self._model_management_lock
        ):
            self._require_open()
            document = await asyncio.to_thread(
                _read_model_configuration_document, self.home
            )
            try:
                previous_keys = _owned_model_credential_references(
                    self.identity.id, document
                )
                connections = _saved_connections(document)
                tasks = _usable_task_routes(document, agent_id=self.identity.id)
            except AgentHomeError:
                # A recovery open replaces settings this release cannot read. They
                # stay untouched until the replacement is validated and committed.
                previous_keys, connections, tasks = {}, [], {}
            main: ModelRoute | None = None
            if task is not None:
                try:
                    main = _decode_agent_config(
                        document, agent_id=self.identity.id
                    ).model_route
                except Exception:
                    raise ValueError(
                        "choose the agent's main model before one for " f"{task.label}"
                    ) from None
            reference: SecretReference | None = None
            new_key = credential_value is not None
            if new_key:
                reference = SecretReference.keychain(
                    _credential_account(
                        self.identity.id,
                        provider_name,
                        self._id_factory("credential"),
                    )
                )
            elif requires_credential or saved is not None:
                current = _connection_for(
                    _usable_connections(connections, agent_id=self.identity.id),
                    provider_name,
                )
                if current is None:
                    raise ValueError(
                        "Codex requires a Daita subscription login"
                        if requires_subscription_credential
                        else "API key is required for this provider"
                    )
                if current.base_url != endpoint:
                    # A saved key goes only to the address it was entered for.
                    raise ValueError(
                        "the saved key was entered for another address; "
                        "enter the API key again to use it here"
                    )
                reference = current.secret_reference
            if saved is not None:
                if reasoning_effort is not None:
                    saved = replace(saved, reasoning_effort=effort)
                route = ModelRoute((replace(saved, secret_reference=reference),))
            else:
                route = _model_route(
                    provider_name,
                    model_name,
                    base_url=endpoint,
                    secret_reference=reference,
                    context_window_tokens=context_window_tokens,
                    max_output_tokens=max_output_tokens,
                    reasoning_effort=effort,
                )
            validate_mcp_model_compatibility(
                await self._store.list_mcp_bindings(self.identity.id),
                tuple(candidate.provider_id for candidate in route.candidates),
            )
            candidate = route.candidates[0]
            if task is None:
                main = route
            else:
                tasks[task] = route
                connections = [
                    _encode_model_candidate(candidate),
                    *(
                        entry
                        for entry in connections
                        if _connection_provider(entry) != provider_name
                    ),
                ]
            assert main is not None
            if new_key:
                # One login per provider: whatever else uses it takes the new key.
                main = _with_login(main, candidate)
                tasks = {
                    item: _with_login(own, candidate) for item, own in tasks.items()
                }
            replacement = _encode_agent_config(
                AgentConfig(
                    model_route=main,
                    task_routes=tasks,
                    limits=self._limits,
                    model_call_policy=self._model_call_policy,
                ),
                connections,
            )
            kept_keys = _owned_model_credential_references(
                self.identity.id, replacement
            )
            committed = False
            try:
                if new_key:
                    assert reference is not None and credential_value is not None
                    credential = credential_value
                    api_key = None
                    subscription_credential = None
                    try:
                        await self._keychain.set(reference, credential)
                    finally:
                        del credential
                await _validate_model_route(
                    route,
                    secret_provider=self._secret_provider or self._keychain,
                    injected_provider=self._model_validator,
                    injected_concurrency_key=(
                        None
                        if self._model_validator is None
                        else _injected_concurrency_key(
                            self._model_validator.provider_id,
                            identity=self.identity.id,
                            home=self._home,
                        )
                    ),
                    call_policy=self._model_call_policy,
                    provider_admission=self._provider_admission,
                )
                # Built before the commit: what fails here changes nothing.
                wanted: dict[ModelTask | None, ModelRoute] = {None: main}
                for item, own in tasks.items():
                    wanted[item] = own
                running = self._models.assigned
                switched = (
                    {}
                    if self._build_model is None
                    else {
                        item: self._build_model(
                            create_model_route_provider(
                                own, secret_provider=self._secret_provider
                            ),
                            own.model_profile,
                            own,
                        )
                        for item, own in wanted.items()
                        if item is task
                        or item not in running
                        or running[item].route != own
                    }
                )
                previous: list[SessionModel | None] = []
                # No MCP tool is attached between the last check and the switch.
                async with self._mcp_commit_lock:
                    validate_mcp_model_compatibility(
                        await self._store.list_mcp_bindings(self.identity.id),
                        _mcp_model_ids(route, None, {}),
                    )
                    await _await_sync_completion(
                        lambda: _write_model_configuration(self.home, replacement)
                    )
                    committed = True
                    if self._build_model is None:
                        self._model_reopen_required = True
                    else:
                        previous = [
                            self._models.switch(model, item)
                            for item, model in switched.items()
                        ]
                        self._job_supervisor.model_changed()
                        self._routine_supervisor.model_changed()
                await self._release_models(
                    previous,
                    (
                        previous_keys[uri]
                        for uri in previous_keys.keys() - kept_keys.keys()
                    ),
                )
                return route
            except BaseException:
                if reference is not None and new_key and not committed:
                    try:
                        await self._keychain.delete(reference)
                    except BaseException:
                        pass
                raise

    async def _release_models(
        self,
        previous: Iterable[SessionModel | None],
        logins: Iterable[SecretReference],
    ) -> None:
        """Clean up after a saved change; what fails is tried again at close."""

        self._models.retire(logins)
        try:
            for model in previous:
                if model is not None:
                    await self._models.release(model)
            await self._models.delete_unused()
        except BaseException:  # noqa: BLE001
            pass

    async def clear_task_model(self, *, task: ModelTask) -> None:
        """Have ``task`` use the main model again, or sub-runs their run's."""

        if not isinstance(task, ModelTask):
            raise TypeError("task must be ModelTask")
        async with self._admit_owned_system_work(
            "model-clear-task", self._model_management_lock
        ):
            self._require_open()
            document = await asyncio.to_thread(
                _read_model_configuration_document, self.home
            )
            routes = _saved_task_routes(document)
            if task.value not in routes:
                return
            assert isinstance(document, dict)
            remaining = {
                **document,
                "task_routes": {
                    name: route for name, route in routes.items() if name != task.value
                },
            }
            before = _owned_model_credential_references(self.identity.id, document)
            after = _owned_model_credential_references(self.identity.id, remaining)
            await _await_sync_completion(
                lambda: _write_model_configuration(self.home, remaining)
            )
            previous = None
            if self._build_model is None:
                self._model_reopen_required = True
            else:
                previous = self._models.switch(None, task)
                self._job_supervisor.model_changed()
                self._routine_supervisor.model_changed()
            await self._release_models(
                (previous,), (before[uri] for uri in before.keys() - after.keys())
            )

    async def run(
        self,
        message: str,
        *,
        conversation_id: str | None = None,
        source_scope_ids: tuple[str, ...] = (),
        files_only: bool = False,
        caller_principal_id: str | None = None,
        unattended: bool = False,
        workspace: LocalWorkspace | None = None,
    ) -> LoopExit:
        async with self._session_folders.hold(workspace), self._models.hold():
            return await self._run_connected(
                message,
                conversation_id=conversation_id,
                source_scope_ids=source_scope_ids,
                files_only=files_only,
                caller_principal_id=caller_principal_id,
                unattended=unattended,
            )

    async def _run_connected(
        self,
        message: str,
        *,
        conversation_id: str | None,
        source_scope_ids: tuple[str, ...],
        files_only: bool,
        caller_principal_id: str | None,
        unattended: bool,
    ) -> LoopExit:
        result = await self._run(
            message,
            conversation_id=conversation_id,
            source_scope_ids=source_scope_ids,
            files_only=files_only,
            caller_principal_id=caller_principal_id,
            unattended=unattended,
        )
        try:
            for _ in range(_MAX_CONNECT_CONTINUATIONS):
                connected = self._connected_in_run.pop(result.run_id, [])
                if not connected or result.kind is not LoopExitKind.COMPLETED:
                    break
                # The person's own request again, in a run that has the source.
                result = await self._run(
                    message,
                    conversation_id=result.conversation_id,
                    source_scope_ids=(
                        source_scope_ids + tuple(item.id for item in connected)
                        if source_scope_ids
                        else ()
                    ),
                    files_only=False,
                    caller_principal_id=caller_principal_id,
                    unattended=unattended,
                )
        finally:
            self._connected_in_run.pop(result.run_id, None)
        return result

    async def learn(
        self,
        message: str,
        *,
        conversation_id: str | None = None,
        source_scope_ids: tuple[str, ...] = (),
        caller_principal_id: str | None = None,
        unattended: bool = False,
        workspace: LocalWorkspace | None = None,
    ) -> LoopExit:
        """Run one explicit user-authorized foreground learning action."""

        async with self._session_folders.hold(workspace), self._models.hold():
            return await self._run(
                message,
                conversation_id=conversation_id,
                source_scope_ids=source_scope_ids,
                explicit_learning=True,
                caller_principal_id=caller_principal_id,
                unattended=unattended,
            )

    async def _run(
        self,
        message: str,
        *,
        conversation_id: str | None = None,
        source_scope_ids: tuple[str, ...] = (),
        explicit_learning: bool = False,
        files_only: bool = False,
        run_id: str | None = None,
        evidence: RunSessionEvidence | None = None,
        caller_principal_id: str | None = None,
        unattended: bool = False,
    ) -> LoopExit:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be a non-empty string")
        if not isinstance(unattended, bool):
            raise TypeError("unattended must be bool")
        # The entry point declares a one-shot run; without a handler nobody can
        # answer, so the run is one-shot too.
        origin = (
            RunOrigin.ONE_SHOT
            if unattended or self._approval_handler is None
            else RunOrigin.USER
        )
        principal_id = self._resolve_caller_principal(caller_principal_id)
        if not isinstance(source_scope_ids, tuple) or any(
            not isinstance(item, str) or not item.strip() for item in source_scope_ids
        ):
            raise ValueError("source_scope_ids must be a tuple of exact source IDs")
        if not isinstance(files_only, bool):
            raise TypeError("files_only must be bool")
        if files_only and source_scope_ids:
            raise ValueError("files_only and source_scope_ids are mutually exclusive")
        if self._model_reopen_required:
            raise AgentNotConfiguredError(
                "model configuration changed; close and reopen required"
            )
        loop = self._require_loop()
        self._require_open()
        supplied_conversation = conversation_id is not None
        resolved_conversation = (
            self._id_factory("conversation")
            if conversation_id is None
            else conversation_id
        )
        _validate_conversation_id(resolved_conversation)
        session_source_id = self._data_view.session_source_id
        if files_only and session_source_id is None:
            raise AgentHomeError("files_only requires admitted local file access")
        if session_source_id is not None:
            self._admission_coordinator.configure_source_resource_capacity(
                f"source:{session_source_id}",
                self._source_types.read_capacity(
                    FOLDER_ADAPTER_ID, self._host_capacity
                ),
            )
        resolved_run_id = run_id or self._id_factory("run")
        deadline = (
            asyncio.get_running_loop().time() + self._limits.max_wall_time_seconds
        )
        try:
            lease = await self._admission_coordinator.admit_execution(
                WorkloadClass.FOREGROUND,
                resolved_run_id,
                conversation_id=resolved_conversation,
                absolute_deadline=deadline,
            )
        except AdmissionClosedError as error:
            raise AgentHomeError("embedded agent is closed") from error
        async with lease:
            if self._scratchpad is not None:
                # A conversation's area stays while it is used; idle ones go.
                self._scratchpad.touch(conversation_area(resolved_conversation))
                await self._scratchpad.sweep()
            (
                conversation_exists,
                conversation,
                older_history_exists,
            ) = await self._store.completed_conversation_tail(
                self.identity.id,
                resolved_conversation,
            )
            if supplied_conversation and not conversation_exists:
                raise ValueError("unknown conversation for this agent")
            if not supplied_conversation and conversation_exists:
                raise ValueError("generated conversation id already exists")
            if conversation_exists and self._hosted:
                await self._require_conversation_caller(
                    resolved_conversation, principal_id
                )
            prior_messages = _project_completed_history(
                conversation,
                older_history_exists=older_history_exists,
                capabilities=self._capabilities,
                mcp_tool_contract=self._read_mcp_tool_contract,
            )
            run_input = RunInput(
                id=resolved_run_id,
                agent_id=self.identity.id,
                caller_principal_id=principal_id,
                caller_principal_verified=(
                    not self._hosted or caller_principal_id is not None
                ),
                message=message.strip(),
                start=RunStartEnvelope.user(message.strip(), origin),
                created_at=self._clock(),
                conversation_id=resolved_conversation,
                source_scope_ids=source_scope_ids,
                history_sensitivity=max(
                    (
                        item.result.sensitivity
                        for item in conversation
                        if item.result is not None
                    ),
                    key=lambda item: item.routing_rank,
                    default=ModelSensitivity.PUBLIC,
                ),
            )
            async with _source_snapshot(self._store, self.identity.id):
                active_ids = {
                    source.id
                    for source in await self._store.list_sources(self.identity.id)
                    if source.active
                }
                if session_source_id is not None:
                    active_ids.add(session_source_id)
                if not set(source_scope_ids) <= active_ids:
                    raise ValueError("A requested source is not active for this agent")
                # Files-only scopes the run to exactly the live session folder source.
                run_input = replace(
                    run_input,
                    resolved_source_scope=(
                        EffectiveSourceScope(
                            frozenset({cast(str, session_source_id)}), frozenset()
                        )
                        if files_only
                        else await resolve_effective_source_scope(
                            run_input, self._data_view
                        )
                    ),
                )
            predecessor_run = await self._store.latest_terminal_conversation_run(
                self.identity.id,
                resolved_conversation,
            )
            predecessor = (
                None
                if predecessor_run is None
                else ConversationPredecessor.from_run(predecessor_run)
            )
            options = RunSessionOptions(
                files_only=files_only,
                explicit_learning=explicit_learning,
            )
            session = RunSession(
                run=run_input,
                writer=RunSessionWriter(
                    self._transcripts,
                    run_input,
                    predecessor=predecessor,
                ),
                absolute_deadline=deadline,
                cancellation=lease.cancellation,
                options=options,
                admission_lease=lease,
                predecessor=predecessor,
                evidence=evidence or RunSessionEvidence(),
            )
            return await loop.run(
                session,
                prior_messages=prior_messages,
            )

    async def transcript(
        self, run_id: str, *, caller_principal_id: str | None = None
    ) -> Transcript:
        self._require_open()
        principal_id = self._resolve_caller_principal(caller_principal_id)
        transcript = await self._transcripts.load(run_id)
        if self._hosted and transcript.run.caller_principal_id != principal_id:
            raise ValueError("run is unavailable to this caller")
        return transcript

    async def tool_evidence(
        self, run_id: str, *, caller_principal_id: str | None = None
    ) -> tuple[tuple[ToolCall, ToolResultBlock | None], ...]:
        transcript = await self.transcript(
            run_id, caller_principal_id=caller_principal_id
        )
        return self._capabilities.executed_tool_pairs(transcript)

    async def analysis_evidence(
        self, run_id: str, *, caller_principal_id: str | None = None
    ):
        await self.transcript(run_id, caller_principal_id=caller_principal_id)
        return await self._store.load_analysis_evidence(self.identity.id, run_id)

    def postgresql_read_diagnostics(self) -> PostgreSQLReadDiagnostics:
        return read_diagnostics(self._source_backends)

    def admission_diagnostics(self) -> CoordinatorDiagnostics:
        return self._admission_coordinator.diagnostics()

    def analysis_runtime(self) -> dict[str, object]:
        self._require_open()
        if self._hosted:
            return {"available": False, "reason": "hosted_analysis_not_admitted"}
        from ..adapters.analytical_workspace.runtime import runtime_status

        return runtime_status()

    async def analysis_usage(
        self, run_id: str, *, caller_principal_id: str | None = None
    ) -> dict[str, object] | None:
        from ..loop.analysis import analysis_summary

        return analysis_summary(
            await self.analysis_evidence(
                run_id, caller_principal_id=caller_principal_id
            )
        )

    async def _require_conversation_caller(
        self, conversation_id: str, principal_id: str
    ) -> bool:
        exists, allowed = await self._store.conversation_access(
            self.identity.id,
            conversation_id,
            caller_principal_id=principal_id if self._hosted else None,
        )
        if exists and not allowed:
            raise ValueError("conversation is unavailable to this caller")
        return exists

    async def list_deliveries(
        self,
        *,
        conversation_id: str | None = None,
        include_acknowledged: bool = False,
        limit: int = 50,
        caller_principal_id: str | None = None,
    ) -> tuple[DeliveryView, ...]:
        """List bounded agent-owned durable deliveries."""

        self._require_open()
        principal_id = self._resolve_caller_principal(caller_principal_id)
        if conversation_id is not None:
            _validate_conversation_id(conversation_id)
            await self._require_conversation_caller(conversation_id, principal_id)
        elif self._hosted:
            raise ValueError("hosted delivery listing requires an owned conversation")
        items = await self._distribution_owner.list(
            conversation_id=conversation_id,
            include_acknowledged=include_acknowledged,
            limit=limit,
        )
        return items

    async def inspect_delivery(
        self,
        delivery_id: str,
        *,
        caller_principal_id: str | None = None,
    ) -> DeliveryInspection | None:
        """Inspect one exact agent-owned logical delivery."""

        self._require_open()
        if not isinstance(delivery_id, str) or not delivery_id.strip():
            raise ValueError("delivery_id must be non-empty text")
        principal_id = self._resolve_caller_principal(caller_principal_id)
        result = await self._distribution_owner.inspect(delivery_id.strip())
        if result is not None:
            await self._require_conversation_caller(
                result.delivery.conversation_id, principal_id
            )
        return result

    async def acknowledge_delivery(
        self, delivery_id: str, *, caller_principal_id: str | None = None
    ) -> DeliveryView | None:
        """Idempotently acknowledge one exact agent-owned delivery."""

        self._require_open()
        if not isinstance(delivery_id, str) or not delivery_id.strip():
            raise ValueError("delivery_id must be non-empty text")
        principal_id = self._resolve_caller_principal(caller_principal_id)
        inspection = await self._distribution_owner.inspect(delivery_id.strip())
        if inspection is not None:
            await self._require_conversation_caller(
                inspection.delivery.conversation_id, principal_id
            )
        return await self._distribution_owner.acknowledge(
            delivery_id.strip(),
            acknowledged_at=self._clock(),
        )

    async def work_board(
        self,
        *,
        done_window: timedelta = DEFAULT_DONE_WINDOW,
        caller_principal_id: str | None = None,
    ) -> WorkBoard:
        """Project this agent's live and recent jobs, routines and results."""

        self._require_open()
        self._resolve_caller_principal(caller_principal_id)
        if self._hosted:
            raise ValueError("hosted work board is not available yet")
        if not isinstance(done_window, timedelta) or not (
            timedelta(0) < done_window <= MAX_DONE_WINDOW
        ):
            raise ValueError("done window must be positive and at most seven days")
        now = self._clock()
        live_jobs = await self._job_owner.list(states=LIVE_JOB_STATES)
        finished_jobs = await self._job_owner.list(states=TERMINAL_JOB_STATES)
        live_routines = await self._routine_owner.list(
            states=LIVE_ROUTINE_STATES, limit=None
        )
        # Recently finished routines give their last results a title.
        finished_routines = await self._routine_owner.list(
            states=FINISHED_ROUTINE_STATES
        )
        active = await self._routine_owner.list_active_occurrences(limit=100)
        deliveries = await self._distribution_owner.list()
        results = await self._routine_owner.load_occurrences(
            tuple(
                dict.fromkeys(
                    item.subject_id
                    for item in deliveries
                    if item.subject_kind is DeliverySubjectKind.ROUTINE_OCCURRENCE
                )
            )
        )
        return project_work_board(
            jobs=(*live_jobs, *finished_jobs),
            runs_awaiting_approval=self._admission_coordinator.runs_awaiting_approval,
            routines=(*live_routines, *finished_routines),
            active_occurrences=active,
            result_occurrences=results,
            deliveries=deliveries,
            now=now,
            done_window=done_window,
            catalog_reviews=await self._catalog_reviews(now),
        )

    async def _catalog_reviews(self, now: datetime) -> tuple[CatalogReview, ...]:
        """One review per table with stale notes; reads only, and advisory."""

        try:
            views = await self._semantic_views()
            replaced = {v.annotation.supersedes_id for v in views}
            stale = [
                view
                for view in views
                if view.state is SemanticAnnotationState.STALE
                and view.annotation.id not in replaced
            ]
            if not stale:
                return ()
            notes: dict[str, list[SemanticAnnotation]] = {}
            for view in stale:
                note = view.annotation
                ids = note.subject.resource_ids
                tables = set()
                for reason in view.stale_reasons:
                    tail = reason.partition(":")[2]
                    matches = [i for i in ids if tail == i or tail.startswith(i + ".")]
                    tables.add(max(matches, key=len, default=ids[0]))
                for table in tables or {ids[0]}:
                    notes.setdefault(table, []).append(note)
            agent_id = self.identity.id
            names = await self._data_view.resource_names(
                agent_id, resource_ids=tuple(notes)
            )
            changes = await self._store.newest_catalog_changes(agent_id, tuple(notes))
            label = {
                table: names.get(table)
                or (changes[table][0] if table in changes else "a removed table")
                for table in notes
            }
            wanted = {
                (source, label[table])
                for table, found in notes.items()
                for note in found
                for source in note.subject.source_ids
            }
            cached = self._review_reads
            if (
                cached is None
                or now - cached[0] >= timedelta(hours=1)
                or not wanted <= cached[1].keys()
            ):
                statements = await self._store.tool_sql_reads(
                    agent_id, DATA_QUERY_TOOL_NAME, now - timedelta(days=30)
                )
                cached = (now, count_table_reads(statements, wanted, now))
                self._review_reads = cached
            reviews = []
            for table, found in notes.items():
                sources = {s for note in found for s in note.subject.source_ids}
                reads = [cached[1][(s, label[table])] for s in sources]
                reviews.append(
                    CatalogReview(
                        resource_id=table,
                        table=label[table],
                        notes=len(found),
                        changed_at=(
                            changes[table][1]
                            if table in changes
                            else max(note.confirmed_at for note in found).astimezone(
                                UTC
                            )
                        ),
                        reads_30d=sum(r[0] for r in reads),
                        reads_7d=sum(r[1] for r in reads),
                    )
                )
            return tuple(reviews)
        except (CatalogStoreError, TypeError, ValueError, KeyError, RuntimeError):
            return ()

    def background_status(self) -> tuple[SupervisorStatus, ...]:
        """Return payload-free health of background job and routine execution."""
        return (self._job_supervisor.status, self._routine_supervisor.status)

    async def conversation_run_page(
        self,
        conversation_id: str,
        *,
        after_turn_index: int = -1,
        limit: int = 100,
        caller_principal_id: str | None = None,
    ) -> tuple[ConversationRun, ...]:
        self._require_open()
        _validate_conversation_id(conversation_id)
        principal = self._resolve_caller_principal(caller_principal_id)
        if not await self._require_conversation_caller(conversation_id, principal):
            raise ValueError("unknown conversation for this agent")
        records = await self._store.conversation_run_page(
            self.identity.id,
            conversation_id,
            after_turn_index=after_turn_index,
            limit=limit,
        )
        if self._hosted and any(
            item.transcript.run.caller_principal_id != principal for item in records
        ):
            raise ValueError("conversation is unavailable to this caller")
        return records

    async def conversation_runs(
        self,
        conversation_id: str,
        *,
        caller_principal_id: str | None = None,
    ) -> tuple[ConversationRun, ...]:
        self._require_open()
        _validate_conversation_id(conversation_id)
        records = await self._store.conversation_runs(
            self.identity.id,
            conversation_id,
        )
        if not records:
            raise ValueError("unknown conversation for this agent")
        principal_id = self._resolve_caller_principal(caller_principal_id)
        if self._hosted and any(
            item.transcript.run.caller_principal_id != principal_id for item in records
        ):
            raise ValueError("conversation is unavailable to this caller")
        return records

    async def conversation_exists(
        self, conversation_id: str, *, caller_principal_id: str | None = None
    ) -> bool:
        """Validate and check one bounded agent-scoped conversation identity."""

        self._require_open()
        _validate_conversation_id(conversation_id)
        principal_id = self._resolve_caller_principal(caller_principal_id)
        try:
            return await self._require_conversation_caller(
                conversation_id, principal_id
            )
        except ValueError:
            return False

    async def conversation_permissions(
        self, conversation_id: str, *, caller_principal_id: str | None = None
    ) -> tuple[ConversationPermission, ...]:
        """What a person let this conversation, and jobs it starts, do unasked."""

        self._require_open()
        _validate_conversation_id(conversation_id)
        await self._require_conversation_caller(
            conversation_id, self._resolve_caller_principal(caller_principal_id)
        )
        held = await self._store.load_conversation_permissions(
            self.identity.id, conversation_id
        )
        asks_again = await lapsed(self._store, self.identity.id, held.grants)
        names = {
            item.id: item.display_name
            for item in await self._store.list_sources(self.identity.id)
        }
        return tuple(
            ConversationPermission(
                permission_id=item.digest,
                source=(
                    names.get(item.source_id, item.source_id)
                    if isinstance(item, TableWriteGrant)
                    else None
                ),
                grant=item,
                lapsed=item in asks_again,
            )
            for item in held.grants
        )

    async def revoke_conversation_permission(
        self,
        conversation_id: str,
        permission_id: str,
        *,
        caller_principal_id: str | None = None,
    ) -> bool:
        """Remove one; a write already reserved under it still finishes."""

        self._require_open()
        _validate_conversation_id(conversation_id)
        await self._require_conversation_caller(
            conversation_id, self._resolve_caller_principal(caller_principal_id)
        )
        return await self._store.revoke_conversation_permission(
            self.identity.id, conversation_id, permission_id
        )

    async def list_jobs(
        self,
        *,
        states: frozenset[JobState] = frozenset(),
        limit: int = 50,
    ) -> tuple[Job, ...]:
        """Return this agent's jobs, most recently changed first."""

        self._require_open()
        return await self._job_owner.list(states=states, limit=limit)

    async def inspect_effect(
        self, receipt_id: str, *, caller_principal_id: str | None = None
    ) -> EffectReceipt | None:
        """Read one exact bounded agent-owned observation and separate resolution."""
        self._require_open()
        validate_effect_receipt_id(receipt_id)
        principal_id = self._resolve_caller_principal(caller_principal_id)
        receipt = await self._store.load_effect_receipt(self.identity.id, receipt_id)
        if self._hosted and receipt is not None:
            transcript = await self._transcripts.load(receipt.run_id)
            if transcript.run.caller_principal_id != principal_id:
                return None
        return receipt

    async def list_effects(
        self,
        *,
        unresolved_only: bool = False,
        limit: int = 20,
        offset: int = 0,
        caller_principal_id: str | None = None,
    ) -> tuple[EffectReceipt, ...]:
        self._require_open()
        principal_id = self._resolve_caller_principal(caller_principal_id)
        return await self._store.list_effect_receipts(
            self.identity.id,
            unresolved_only=unresolved_only,
            limit=limit,
            offset=offset,
            caller_principal_id=principal_id if self._hosted else None,
        )

    async def resolve_effect(
        self,
        receipt_id: str,
        *,
        expected_digest: str,
        decision: EffectResolutionDecision,
        note: str,
        evidence_references: tuple[str, ...] = (),
        caller_principal_id: str | None = None,
    ) -> EffectReceipt:
        """Approve one exact human recovery decision; never retry an operation."""
        async with self._admit_system_work("effect-recovery"):
            self._require_open()
            principal_id = self._resolve_caller_principal(caller_principal_id)
            receipt = await self.inspect_effect(
                receipt_id, caller_principal_id=principal_id
            )
            if receipt is None or receipt.receipt_digest != expected_digest:
                raise ValueError(
                    "the exact owned receipt or expected observation digest is unavailable"
                )
            resolution = EffectResolution(
                receipt_id=receipt_id,
                receipt_digest=expected_digest,
                decision=decision,
                approving_principal_id=principal_id,
                control_id=self._id_factory("effect-recovery"),
                resolved_at=max(
                    self._clock(), receipt.finished_at or receipt.started_at
                ),
                note=note,
                evidence_references=evidence_references,
            )
            if receipt.resolution is not None:
                prior = receipt.resolution
                if (
                    prior.decision is decision
                    and prior.note == note
                    and prior.evidence_references == resolution.evidence_references
                ):
                    return receipt
                raise ValueError(
                    "this receipt already has a different immutable recovery decision"
                )
            if receipt.outcome is not EffectOutcome.UNCERTAIN:
                raise ValueError("only terminal uncertainty requires explicit recovery")
            if self._approval_handler is None:
                raise PermissionError(
                    "effect recovery requires the foreground approval handler"
                )
            evidence = await self._effect_recovery_evidence(
                resolution.evidence_references,
                caller_principal_id=principal_id,
            )
            request = ApprovalRequest(
                run_id=resolution.control_id,
                call_id=resolution.control_id,
                tool_name="resolve_effect",
                capability_id="control.resolve_effect",
                arguments=FrozenJsonObject.from_mapping(
                    {
                        "receipt": receipt.material(),
                        "receipt_digest": receipt.receipt_digest,
                        "decision": decision.value,
                        "user_note": note,
                        "evidence_references": evidence,
                        "consequence": (
                            "Disable the producing routine without retrying the operation."
                            if decision is EffectResolutionDecision.CLOSE_WITHOUT_RETRY
                            else "Accept possible duplication in future authorized work; leave the producing routine as it is."
                        ),
                        "observation_unchanged": True,
                    }
                ),
                reason="Approve this exact recovery decision? The original external outcome remains uncertain; recovery grants no connector authority and performs no retry.",
            )
            if request.render_arguments_for_review() is None:
                raise ValueError(
                    "the exact recovery document exceeds the approval display bound"
                )
            if await self._approval_handler(request) is not ApprovalDecision.APPROVE:
                raise PermissionError("the effect recovery decision was denied")
            async with self._effect_resolution_lock:
                self._require_open()
                current = await self.inspect_effect(
                    receipt_id, caller_principal_id=principal_id
                )
                if (
                    current != receipt
                    or await self._effect_recovery_evidence(
                        resolution.evidence_references,
                        caller_principal_id=principal_id,
                    )
                    != evidence
                ):
                    raise ValueError(
                        "recovery evidence changed while approval was pending"
                    )
                resolved = await self._store.resolve_effect_receipt(
                    self.identity.id, resolution
                )
            # Resolution can return a waiting job to RUNNING or unblock a routine claim.
            self._job_supervisor.wake()
            self._routine_supervisor.wake()
            return resolved

    async def _effect_recovery_evidence(
        self,
        references: tuple[str, ...],
        *,
        caller_principal_id: str | None = None,
    ) -> tuple[dict[str, object], ...]:
        evidence: list[dict[str, object]] = []
        for reference in references:
            if reference.startswith("effect-receipt:"):
                receipt = await self.inspect_effect(
                    reference, caller_principal_id=caller_principal_id
                )
                if receipt is None or receipt.outcome is EffectOutcome.STARTED:
                    raise ValueError(
                        "recovery evidence requires exact owned terminal receipts"
                    )
                evidence.append(
                    {
                        "receipt_id": receipt.receipt_id,
                        "receipt_digest": receipt.receipt_digest,
                    }
                )
            else:
                await self._require_artifact_caller(reference, caller_principal_id)
                artifact = await self._artifact_store.find_ref(reference)
                evidence.append(
                    {"artifact_id": artifact.artifact_id, "sha256": artifact.sha256}
                )
        return tuple(evidence)

    async def start_job(
        self,
        objective: str,
        *,
        sources: tuple[str, ...] | None = None,
        conversation_id: str | None = None,
    ) -> Job:
        """Start a background job; its result goes to the conversation's Inbox.

        Without a conversation, the job delivers to a new conversation of its own.
        """

        self._require_open()
        if conversation_id is None:
            conversation_id = self._id_factory("conversation")
        _validate_conversation_id(conversation_id)
        return await self._job_owner.start(
            objective, conversation_id=conversation_id, sources=sources or ()
        )

    async def inspect_job(self, job_id: str) -> Job | None:
        self._require_open()
        return await self._job_owner.inspect(job_id)

    async def answer_job(self, job_id: str, text: str) -> Job:
        """Answer a job's question, or raise the limits it stopped at; it resumes."""

        self._require_open()
        return await self._job_owner.answer(job_id, text)

    async def cancel_job(self, job_id: str) -> Job | None:
        self._require_open()
        return await self._job_owner.cancel(job_id)

    async def create_routine(
        self,
        intent: RoutineIntent,
        *,
        conversation_id: str | None = None,
        confirmation_handler: ApprovalHandler | None = None,
    ) -> ScheduledRoutine:
        """Save one routine; a confirmation handler sees its card first.

        Results go to ``conversation_id``'s Inbox; without one, the routine
        delivers to the conversation its runs live in, named by its ID.
        """

        self._require_open()
        if conversation_id is not None:
            _validate_conversation_id(conversation_id)
        return await self._save_routine(
            intent,
            "routines.create",
            confirmation_handler,
            conversation_id=conversation_id,
            identity=self._id_factory("routine"),
        )

    async def next_wake_at(self) -> datetime | None:
        self._require_open()
        return await self._routine_supervisor.next_wake_at()

    async def list_routines(
        self,
        *,
        states: frozenset[RoutineState] = frozenset(),
        limit: int | None = 50,
    ) -> tuple[ScheduledRoutineSummary, ...]:
        self._require_open()
        return await self._routine_owner.list(states=states, limit=limit)

    async def inspect_routine(
        self, routine_id: str
    ) -> ScheduledRoutineInspection | None:
        self._require_open()
        return await self._routine_owner.inspect(routine_id)

    async def update_routine(
        self,
        routine_id: str,
        intent: RoutineIntent,
        *,
        expected_revision: int | None = None,
        confirmation_handler: ApprovalHandler | None = None,
    ) -> ScheduledRoutine:
        """Change one routine; omitted intent fields keep their stored values."""

        self._require_open()
        inspection = await self._routine_owner.inspect(routine_id)
        return await self._save_routine(
            intent,
            "routines.update",
            confirmation_handler,
            conversation_id=(
                "" if inspection is None else inspection.routine.conversation_id
            ),
            identity=routine_id,
            routine_id=routine_id,
            expected_revision=expected_revision,
        )

    async def _save_routine(
        self,
        intent: RoutineIntent,
        capability_id: str,
        confirmation_handler: ApprovalHandler | None,
        **target: Any,
    ) -> ScheduledRoutine:
        shown_at = self._routine_owner.current_time()
        prepared: PreparedRoutine = await self._routine_owner.prepare(
            intent, reference_at=shown_at, **target
        )
        if confirmation_handler is not None:
            control_id = self._id_factory("routine-approval")
            request = ApprovalRequest(
                run_id=control_id,
                call_id=control_id,
                tool_name=ROUTINE_SAVE_TOOL_NAME,
                capability_id=capability_id,
                arguments=prepared.card,
                reason=save_reason(
                    prepared.card, created=capability_id == "routines.create"
                ),
            )
            if (
                request.render_arguments_for_review() is None
                or await confirmation_handler(request) is not ApprovalDecision.APPROVE
            ):
                raise PermissionError("the routine was not approved")
            # As for the tool: a named local time keeps the card's instant and
            # relative delays count from approval.
            prepared = await self._routine_owner.prepare(
                intent,
                reference_at=shown_at,
                relative_at=self._routine_owner.current_time(),
                **target,
            )
        async with self._routine_management_lock:
            self._require_open()
            return await self._routine_owner.save(prepared)

    async def pause_routine(
        self, routine_id: str, *, expected_revision: int
    ) -> ScheduledRoutine:
        return await self._control_routine(
            routine_id,
            expected_revision=expected_revision,
            action=RoutineControlAction.PAUSE,
        )

    async def resume_routine(
        self, routine_id: str, *, expected_revision: int
    ) -> ScheduledRoutine:
        return await self._control_routine(
            routine_id,
            expected_revision=expected_revision,
            action=RoutineControlAction.RESUME,
        )

    async def run_routine_now(
        self, routine_id: str, *, expected_revision: int
    ) -> ScheduledRoutine:
        return await self._control_routine(
            routine_id,
            expected_revision=expected_revision,
            action=RoutineControlAction.RUN_NOW,
        )

    async def disable_routine(
        self, routine_id: str, *, expected_revision: int
    ) -> ScheduledRoutine:
        return await self._control_routine(
            routine_id,
            expected_revision=expected_revision,
            action=RoutineControlAction.DISABLE,
        )

    async def _control_routine(
        self,
        routine_id: str,
        *,
        expected_revision: int,
        action: RoutineControlAction,
    ) -> ScheduledRoutine:
        async with self._routine_management_lock:
            self._require_open()
            return await self._routine_owner.control(
                routine_id,
                expected_revision=expected_revision,
                action=action,
                authorized_control_call_id=self._id_factory("routine-control"),
            )

    async def clear_conversations(self) -> int:
        """Delete transcripts, not approved knowledge."""

        if self._hosted:
            raise ValueError(
                "hosted callers cannot clear agent-wide conversation history"
            )

        deadline = (
            asyncio.get_running_loop().time() + self._limits.max_wall_time_seconds
        )
        lease = await self._admission_coordinator.admit_execution(
            WorkloadClass.SYSTEM,
            self._id_factory("conversation-clear"),
            absolute_deadline=deadline,
        )
        async with lease:
            self._require_open()
            return await self._store.clear_conversations(self.identity.id)

    async def list_artifacts(
        self,
        *,
        limit: int,
        offset: int,
        caller_principal_id: str | None = None,
        newest_first: bool = False,
        search: str | None = None,
    ) -> tuple[ArtifactRef, ...]:
        async with self._artifact_publication_lock:
            self._require_open()
            principal_id = self._resolve_caller_principal(caller_principal_id)
            return await self._artifact_store.list_refs(
                caller_principal_id=principal_id if self._hosted else None,
                limit=limit,
                offset=offset,
                newest_first=newest_first,
                search=search,
            )

    async def read_artifact(
        self, artifact_id: str, *, caller_principal_id: str | None = None
    ) -> ArtifactPayload:
        async with self._artifact_publication_lock:
            self._require_open()
            await self._require_artifact_caller(artifact_id, caller_principal_id)
            return await self._artifact_store.read(artifact_id)

    async def delete_artifact(
        self, artifact_id: str, *, caller_principal_id: str | None = None
    ) -> bool:
        async with self._artifact_publication_lock:
            self._require_open()
            principal_id = self._resolve_caller_principal(caller_principal_id)
            record = await self._store.get_artifact_record(artifact_id)
            if record is not None and (
                record.agent_id != self.identity.id
                or (self._hosted and record.caller_principal_id != principal_id)
            ):
                raise ValueError("artifact is unavailable to this caller")
            return await self._artifact_store.delete(artifact_id)

    async def artifact_computation_evidence(
        self, artifact_id: str, *, caller_principal_id: str | None = None
    ) -> FrozenJsonObject:
        async with self._artifact_publication_lock:
            self._require_open()
            await self._require_artifact_caller(artifact_id, caller_principal_id)
            record = await self._store.get_artifact_record(artifact_id)
            if record is None or record.state is not ArtifactState.READY:
                raise ValueError("artifact is unavailable to this caller")
            return FrozenJsonObject.from_mapping(record.computation_evidence)

    async def _require_artifact_caller(
        self, artifact_id: str, caller_principal_id: str | None
    ) -> None:
        if not self._hosted:
            return
        principal_id = self._resolve_caller_principal(caller_principal_id)
        ref = await self._artifact_store.find_ref(artifact_id)
        record = await self._store.get_artifact_record(ref.artifact_id)
        if record is None or record.caller_principal_id != principal_id:
            raise ValueError("artifact is unavailable to this caller")

    async def save_artifact(
        self,
        artifact_id: str,
        destination: Path | None = None,
        *,
        filename: str | None = None,
        caller_principal_id: str | None = None,
    ) -> ArtifactDeliveryReceipt:
        async with self._artifact_publication_lock:
            self._require_open()
            await self._require_artifact_caller(artifact_id, caller_principal_id)
            return await self._require_artifact_delivery().save_public(
                artifact_id,
                destination=destination,
                filename=filename,
            )

    async def export_destination(self) -> ArtifactDestination:
        async with self._artifact_publication_lock:
            self._require_open()
            return await self._require_artifact_delivery().export_destination()

    async def set_export_destination(
        self,
        directory: Path,
    ) -> ArtifactDestination:
        async with self._artifact_publication_lock:
            self._require_open()
            return await self._require_artifact_delivery().set_export_destination(
                directory
            )

    async def reset_export_destination(self) -> ArtifactDestination:
        async with self._artifact_publication_lock:
            self._require_open()
            return await self._require_artifact_delivery().reset_export_destination()

    async def resolve_source(self, selector: str) -> SourceRegistration:
        """Resolve one exact ID, display name, or stable display-name alias."""

        self._require_open()
        sources = tuple(
            source
            for source in await self._store.list_sources(self.identity.id)
            if source.active
        )
        return _resolve_source_selector(selector, sources)

    async def read_memory(self) -> str:
        self._require_open()
        return await self._memory_store.read_memory()

    async def set_memory(
        self, text: str, *, sensitivity: ModelSensitivity = ModelSensitivity.RESTRICTED
    ) -> None:
        self._require_open()
        await self._memory_store.set_memory(text, sensitivity=sensitivity)

    async def read_user_profile(self) -> str:
        self._require_open()
        return await self._memory_store.read_user_profile()

    async def set_user_profile(
        self, text: str, *, sensitivity: ModelSensitivity = ModelSensitivity.RESTRICTED
    ) -> None:
        self._require_open()
        await self._memory_store.set_user_profile(text, sensitivity=sensitivity)

    async def list_semantic_annotations(
        self,
        *,
        source_id: str | None = None,
        resource_id: str | None = None,
        kind: SemanticKind | None = None,
        state: SemanticAnnotationState | None = None,
    ) -> tuple[SemanticAnnotationView, ...]:
        self._require_open()
        for value, field_name in (
            (source_id, "source_id"),
            (resource_id, "resource_id"),
        ):
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"{field_name} must be non-empty text or None")
        if kind is not None and not isinstance(kind, SemanticKind):
            raise TypeError("kind must be SemanticKind or None")
        if state is not None and not isinstance(state, SemanticAnnotationState):
            raise TypeError("state must be SemanticAnnotationState or None")
        views = await self._semantic_views()
        return tuple(
            view
            for view in views
            if (source_id is None or source_id in view.annotation.subject.source_ids)
            and (
                resource_id is None
                or resource_id in view.annotation.subject.resource_ids
            )
            and (kind is None or view.annotation.kind is kind)
            and (state is None or view.state is state)
        )

    async def read_semantic_annotation(
        self,
        annotation_id: str,
    ) -> SemanticAnnotationView | None:
        self._require_open()
        if not isinstance(annotation_id, str) or not annotation_id:
            raise ValueError("annotation_id must be non-empty text")
        return next(
            (
                view
                for view in await self._semantic_views()
                if view.annotation.id == annotation_id
            ),
            None,
        )

    async def save_semantic_annotation(
        self,
        annotation: SemanticAnnotation,
        *,
        expected_sha256: str | None = None,
    ) -> bool:
        if not isinstance(annotation, SemanticAnnotation):
            raise TypeError("annotation must be SemanticAnnotation")
        async with self._semantic_management_lock:
            self._require_open()
            if annotation.agent_id != self.identity.id:
                raise ValueError("semantic annotation belongs to another agent")
            await self._semantic_domain.validate_annotation(
                self.identity.id,
                annotation,
            )
            return await self._store.save_semantic_annotation(
                self.identity.id,
                annotation,
                expected_sha256=expected_sha256,
            )

    async def delete_semantic_annotation(
        self,
        annotation_id: str,
        *,
        expected_sha256: str,
    ) -> bool:
        async with self._semantic_management_lock:
            self._require_open()
            return await self._store.delete_semantic_annotation(
                self.identity.id,
                annotation_id,
                expected_sha256=expected_sha256,
            )

    async def _semantic_views(self) -> tuple[SemanticAnnotationView, ...]:
        annotations = await self._store.list_semantic_annotations(self.identity.id)
        resource_ids = tuple(
            sorted(
                {
                    resource_id
                    for annotation in annotations
                    for resource_id in annotation.subject.resource_ids
                }
            )
        )
        facts = await self._data_view.semantic_resource_facts(
            self.identity.id,
            resource_ids,
        )
        return inspect_semantic_annotations(annotations, facts)

    async def list_skills(self) -> tuple[SkillSummary, ...]:
        self._require_open()
        return await self._skill_store.list_skills()

    async def read_skill(self, name: str) -> Skill | None:
        self._require_open()
        return await self._skill_store.read_skill(name)

    async def save_skill(
        self,
        name: str,
        description: str,
        instructions: str,
        *,
        sensitivity: ModelSensitivity = ModelSensitivity.RESTRICTED,
    ) -> bool:
        self._require_open()
        return await self._skill_store.save_skill(
            name, description, instructions, sensitivity=sensitivity
        )

    async def delete_skill(self, name: str) -> bool:
        self._require_open()
        return await self._skill_store.delete_skill(name)

    def _read_mcp_tool_contract(
        self, capability_id: str
    ) -> tuple[MCPServerBinding, MCPToolBinding] | None:
        """Inspect currently activated immutable MCP contracts without I/O."""

        for activated in self._mcp_activated_bindings.values():
            binding = activated.binding
            for tool in binding.tools:
                if tool.capability_id == capability_id:
                    return binding, tool
        return None

    async def store_mcp_bearer(self, credential: str) -> SecretReference:
        """Store a masked local setup credential under this agent's ownership."""
        if self._hosted:
            raise AgentHomeError("hosted MCP credentials require secret references")
        if (
            not isinstance(credential, str)
            or not credential
            or len(credential.encode()) > 64 * 1024
        ):
            raise ValueError("MCP credential must be non-empty and at most 64 KiB")
        async with self._credential_management_lock:
            self._require_open()
            reference = SecretReference.keychain(
                _credential_account(
                    self.identity.id, "mcp", self._id_factory("credential")
                )
            )
            try:
                await self._keychain.set(reference, credential)
            except BaseException:
                await self._keychain.delete(reference)
                raise
            finally:
                credential = ""
            return reference

    async def delete_mcp_bearer(self, reference: SecretReference) -> None:
        """Remove an unused credential created for this agent's local setup."""
        if not isinstance(
            reference, SecretReference
        ) or not _credential_reference_is_owned(
            reference, agent_id=self.identity.id, provider="mcp"
        ):
            raise ValueError("credential does not belong to this agent's MCP setup")
        async with self._admit_owned_system_work(
            "mcp-credential-delete", self._credential_management_lock
        ):
            if any(
                item.authentication.secret_reference == reference
                for item in await self._store.list_mcp_bindings(self.identity.id)
            ):
                raise ValueError("credential is retained by an MCP binding")
            self._require_open()
            await self._keychain.delete(reference)

    async def inspect_mcp_server(
        self,
        *,
        endpoint: str,
        authentication: MCPAuthentication | None = None,
        caller_principal_id: str | None = None,
    ) -> MCPServerInspection:
        """Inspect one exact endpoint without persisting execution authority."""

        async with self._admit_system_work("mcp-inspect"):
            self._require_open()
            if (
                self._hosted
                and caller_principal_id is None
                and authentication is not None
                and authentication.mode is MCPAuthenticationMode.PERSONAL_CONNECTION
            ):
                raise ValueError(
                    "personal MCP connection requires authenticated caller"
                )
            principal_id = self._resolve_caller_principal(caller_principal_id)
            return await self._inspect_mcp_endpoint(
                endpoint=endpoint,
                authentication=authentication or MCPAuthentication.no_auth(),
                principal_id=principal_id,
            )

    async def attach_mcp_server(
        self,
        *,
        endpoint: str,
        selections: tuple[MCPToolSelection, ...],
        authentication: MCPAuthentication | None = None,
        maximum_outbound_sensitivity: ModelSensitivity = ModelSensitivity.INTERNAL,
        local_label: str | None = None,
        binding_id: str | None = None,
        caller_principal_id: str | None = None,
    ) -> MCPBindingStatus:
        """Inspect, admit and activate exact tools before the next run."""

        if not isinstance(maximum_outbound_sensitivity, ModelSensitivity):
            raise TypeError("maximum_outbound_sensitivity is invalid")
        resolved_authentication = authentication or MCPAuthentication.no_auth()
        if (
            self._hosted
            and caller_principal_id is None
            and resolved_authentication.mode
            is MCPAuthenticationMode.PERSONAL_CONNECTION
        ):
            raise ValueError("personal MCP connection requires authenticated caller")
        principal_id = self._resolve_caller_principal(caller_principal_id)
        resolved_binding_id = binding_id or self._id_factory("mcp-binding")
        async with self._admit_owned_system_work(
            "mcp-attach", self._mcp_management_lock
        ):
            async with self._mcp_commit_lock:
                self._require_open()
                current = await self._store.load_mcp_binding(
                    self.identity.id,
                    resolved_binding_id,
                )
                self._require_mcp_management_owner(
                    current, principal_id, caller_principal_id
                )
            inspection = await self._inspect_mcp_endpoint(
                endpoint=endpoint,
                authentication=resolved_authentication,
                principal_id=principal_id,
            )
            binding = mcp_binding_from_inspection(
                binding_id=resolved_binding_id,
                agent_id=self.identity.id,
                authentication=resolved_authentication,
                maximum_outbound_sensitivity=maximum_outbound_sensitivity,
                selections=tuple(selections),
                inspection=inspection,
                local_label=local_label,
                prior=current,
                owner_principal_id=principal_id,
            )
            return await self._publish_mcp_binding(
                binding, expected_revision=None if current is None else current.revision
            )

    async def update_mcp_discovery(
        self,
        binding_id: str,
        *,
        summary: str,
        when_to_use: str,
        keywords: tuple[str, ...] = (),
        caller_principal_id: str | None = None,
    ) -> MCPServerBinding:
        async with self._admit_owned_system_work(
            "mcp-discovery", self._mcp_management_lock
        ):
            async with self._mcp_commit_lock:
                self._require_open()
                principal_id = self._resolve_caller_principal(caller_principal_id)
                current = await self._store.load_mcp_binding(
                    self.identity.id, binding_id
                )
                self._require_mcp_management_owner(
                    current, principal_id, caller_principal_id
                )
                if current is None:
                    raise ValueError("MCP binding does not exist")
                updated = replace(
                    current, summary=summary, when_to_use=when_to_use, keywords=keywords
                )
            return (
                await self._publish_mcp_binding(
                    updated, expected_revision=current.revision, discovery_only=True
                )
            ).binding

    async def update_source_discovery(
        self,
        source_id: str,
        *,
        summary: str,
        when_to_use: str,
        keywords: tuple[str, ...] = (),
    ) -> SourceRegistration:
        async with self._admit_owned_system_work(
            "source-discovery", self._source_management_lock
        ):
            async with self._source_commit_lock:
                self._require_open()
                return await self._store.update_source_discovery(
                    self.identity.id,
                    source_id,
                    summary=summary,
                    when_to_use=when_to_use,
                    keywords=keywords,
                )

    async def list_mcp_servers(
        self, *, caller_principal_id: str | None = None
    ) -> tuple[MCPBindingStatus, ...]:
        """Return bounded non-secret status for all independently keyed bindings."""

        self._require_open()
        principal_id = self._resolve_caller_principal(caller_principal_id)
        bindings = await self._store.list_mcp_bindings(self.identity.id)
        statuses: list[MCPBindingStatus] = []
        for binding in bindings:
            if not self._mcp_management_visible(
                binding, principal_id, caller_principal_id
            ):
                continue
            activated = self._mcp_activated_bindings.get(binding.binding_id)
            statuses.append(
                MCPBindingStatus(
                    binding,
                    None if activated is None else activated.binding.revision,
                )
            )
        return tuple(statuses)

    async def refresh_mcp_server(
        self, binding_id: str, *, caller_principal_id: str | None = None
    ) -> MCPBindingStatus:
        """Check exact remote drift and publish the checked catalog between runs."""

        async with self._admit_owned_system_work(
            "mcp-refresh", self._mcp_management_lock
        ):
            async with self._mcp_commit_lock:
                self._require_open()
                current = await self._store.load_mcp_binding(
                    self.identity.id,
                    binding_id,
                )
                if current is None:
                    raise ValueError("MCP binding does not exist")
                principal_id = self._resolve_caller_principal(caller_principal_id)
                self._require_mcp_management_owner(
                    current, principal_id, caller_principal_id
                )
                if current.state is MCPBindingState.REVOKED:
                    raise ValueError(
                        "revoked MCP binding must be explicitly reattached"
                    )
            inspection = await self._inspect_mcp_endpoint(
                endpoint=current.endpoint,
                authentication=current.authentication,
                principal_id=principal_id,
            )
            refreshed = current.checked(
                observed_at=inspection.observed_at,
                stale_reason=mcp_binding_drift_reason(current, inspection),
            )
            return await self._publish_mcp_binding(
                refreshed, expected_revision=current.revision
            )

    async def revoke_mcp_server(
        self, binding_id: str, *, caller_principal_id: str | None = None
    ) -> MCPBindingStatus:
        """Make one binding immediately unavailable without affecting siblings."""

        async with self._mcp_commit_lock:
            self._require_open()
            principal_id = self._resolve_caller_principal(caller_principal_id)
            activated = self._mcp_activated_bindings.get(binding_id)
            if activated is None:
                current = await self._store.load_mcp_binding(
                    self.identity.id,
                    binding_id,
                )
                if current is None:
                    raise ValueError("MCP binding does not exist")
                self._require_mcp_management_owner(
                    current, principal_id, caller_principal_id
                )
                if current.state is MCPBindingState.REVOKED:
                    return MCPBindingStatus(current, None)
                stored = await self._store.store_mcp_binding(
                    current.revoke(revoked_at=self._clock()),
                    expected_revision=current.revision,
                )
                return MCPBindingStatus(stored, None)

            async with activated.lock:
                current = await self._store.load_mcp_binding(
                    self.identity.id,
                    binding_id,
                )
                if current is None:
                    raise ValueError("MCP binding does not exist")
                self._require_mcp_management_owner(
                    current, principal_id, caller_principal_id
                )
                stored = (
                    current
                    if current.state is MCPBindingState.REVOKED
                    else await self._store.store_mcp_binding(
                        current.revoke(revoked_at=self._clock()),
                        expected_revision=current.revision,
                    )
                )
                client = activated.executor.client
                if client is not None:
                    await client.close()
            self._mcp_activated_bindings.pop(binding_id, None)
            return MCPBindingStatus(stored, None)

    async def _inspect_mcp_endpoint(
        self,
        *,
        endpoint: str,
        authentication: MCPAuthentication,
        principal_id: str,
    ) -> MCPServerInspection:
        await check_personal_connection(
            authentication, self._mcp_connection_provider, principal_id
        )
        client = self._mcp_client_factory.create(
            endpoint=endpoint,
            authentication=authentication,
            secrets=self._secret_provider,
        )
        try:
            if authentication.mode is MCPAuthenticationMode.PERSONAL_CONNECTION:
                if (
                    not isinstance(client, MCPPersonalConnectionClient)
                    or self._mcp_connection_provider is None
                ):
                    raise MCPAuthenticationError(
                        "account_unavailable",
                        "The MCP client cannot use a personal connection.",
                    )
                client.bind_personal_connection(
                    self._mcp_connection_provider, principal_id
                )
            inspection = await client.inspect(observed_at=self._clock())
            model_ids = self._attached_model_ids()
            return replace(
                inspection,
                tools=tuple(
                    (
                        replace(tool, supported=False, unsupported_reason=reason)
                        if tool.supported
                        and tool.input_schema is not None
                        and (
                            reason := tool_schema_incompatibility(
                                tool.input_schema, model_ids
                            )
                        )
                        is not None
                        else tool
                    )
                    for tool in inspection.tools
                ),
            )
        finally:
            await client.close()

    def _mcp_management_visible(
        self,
        binding: MCPServerBinding,
        principal_id: str,
        caller_principal_id: str | None,
    ) -> bool:
        return binding.owner_principal_id == principal_id and not (
            self._hosted
            and caller_principal_id is None
            and binding.authentication.mode is MCPAuthenticationMode.PERSONAL_CONNECTION
        )

    def _require_mcp_management_owner(
        self,
        binding: MCPServerBinding | None,
        principal_id: str,
        caller_principal_id: str | None,
    ) -> None:
        if binding is not None and not self._mcp_management_visible(
            binding, principal_id, caller_principal_id
        ):
            raise ValueError("MCP binding does not exist")

    async def _publish_mcp_binding(
        self,
        binding: MCPServerBinding,
        *,
        expected_revision: int | None,
        discovery_only: bool = False,
    ) -> MCPBindingStatus:
        """Stage first, CAS persistence, then switch every catalog reader together."""
        async with self._mcp_commit_lock:
            self._require_open()
            bindings = await self._store.list_mcp_bindings(self.identity.id)
            next_bindings = tuple(
                item for item in bindings if item.binding_id != binding.binding_id
            ) + (binding,)
            previous = tuple(self._mcp_activated_bindings.values())
            activated, publish = await self._stage_mcp_catalog(next_bindings, previous)
            retired = [item for item in previous if item not in activated]
            if discovery_only:
                current = next(
                    (
                        item
                        for item in bindings
                        if item.binding_id == binding.binding_id
                    ),
                    None,
                )
                if current is None or current.revision != expected_revision:
                    raise ValueError("MCP binding revision precondition failed")
                stored = await self._store.update_mcp_discovery(
                    self.identity.id,
                    binding.binding_id,
                    summary=binding.summary,
                    when_to_use=binding.when_to_use,
                    keywords=binding.keywords,
                )
            else:
                stored = await self._store.store_mcp_binding(
                    binding, expected_revision=expected_revision
                )
            self._retired_mcp_bindings.extend(retired)
            publish()
        for item in retired:
            await item.executor.close()
            self._retired_mcp_bindings.remove(item)
        return MCPBindingStatus(
            stored,
            stored.revision if stored.state is MCPBindingState.ACTIVE else None,
        )

    async def attach(self, source: ResourceSource) -> SourceRegistration:
        if isinstance(source, HomeBoundSource):
            if self._home is None:
                raise ValueError("this source type needs a local agent home")
            source = source.bind_home(self._home)
        return await self._attach_source(source, attached_at=self._clock())

    async def _attach_source(
        self,
        source: ResourceSource,
        *,
        attached_at: datetime,
    ) -> SourceRegistration:
        async with self._admit_owned_system_work(
            "source-attach", self._source_management_lock
        ):
            self._require_open()
            return await self._attach_source_locked(
                source,
                attached_at=attached_at,
            )

    async def _attach_source_locked(
        self,
        source: ResourceSource,
        *,
        attached_at: datetime,
        persisted_registration: SourceRegistration | None = None,
    ) -> SourceRegistration:
        registration, _ = await self._discover_locked(
            source,
            attached_at=attached_at,
            persisted_registration=persisted_registration,
        )
        return registration

    async def _discover_locked(
        self,
        source: ResourceSource,
        *,
        attached_at: datetime,
        persisted_registration: SourceRegistration | None = None,
        plan: KeeperRead | None = None,
        previous: tuple[CatalogEntry, ...] | None = None,
    ) -> tuple[SourceRegistration, CatalogCommitSummary]:
        """Discover under the management lock; only the commit takes the commit lock.

        A keeper ``plan`` narrows the pass and commits the probe tokens it matched.
        """

        adapter = await source.open(
            agent_id=self.identity.id,
            attached_at=attached_at,
            clock=self._clock,
        )
        if not isinstance(adapter, ResourceAdapter):
            raise TypeError("source open() must return ResourceAdapter")
        opened_registration = adapter.registration
        registration = opened_registration
        sync: CatalogSync | None = None
        try:
            self._source_types.require(registration.adapter_id)
            if (
                persisted_registration is None
                and registration.display_name.strip().casefold() == SCRATCHPAD_NAME
            ):
                raise ValueError(
                    f"{SCRATCHPAD_NAME} is the name of the agent's working tables; "
                    "choose another source name."
                )
            if persisted_registration is not None:
                current_identity = replace(
                    opened_registration,
                    summary=persisted_registration.summary,
                    when_to_use=persisted_registration.when_to_use,
                    keywords=persisted_registration.keywords,
                    presentation_sensitivity=persisted_registration.presentation_sensitivity,
                )
                if persisted_registration != current_identity:
                    raise ValueError(
                        "refreshed source registration disagrees with persisted identity"
                    )
                registration = persisted_registration
            sync = CatalogSync(
                id=self._id_factory("catalog-sync"),
                agent_id=self.identity.id,
                source_id=registration.id,
                adapter_id=registration.adapter_id,
                status=CatalogSyncStatus.RUNNING,
                started_at=self._clock(),
            )
            await self._store.record_sync(sync)
            plan = plan or KeeperRead(max_resources=FILL_RESOURCES)
            tokens, probed_at = plan.probe_tokens, plan.probed_at
            if tokens is None and persisted_registration is not None:
                # An explicit refresh stores the tokens it read at, so the next
                # probe does not read again. The probe goes first: a change
                # during the read only costs one more read.
                probe = await self._keeper.probe_once(
                    registration.id, registration.adapter_id
                )
                if probe is not None:
                    tokens, probed_at = probe.tokens, probe.checked_at
            succeeded, batches = await _reconcile_pass(
                adapter,
                DiscoveryRequest(
                    agent_id=self.identity.id,
                    source_id=registration.id,
                    sync_id=sync.id,
                    requested_at=sync.started_at,
                    agent_root=None if self._home is None else self._home.parent.parent,
                    agent_home=self._home,
                    scopes=plan.scopes,
                    previous=previous,
                    fill=plan.fill,
                    max_resources=plan.max_resources,
                ),
                self._clock,
            )
            async with self._source_commit_lock:
                self._require_open()
                summary = await self._store.commit_catalog(
                    succeeded,
                    batches,
                    registration=registration,
                    full=plan.full,
                    probe_tokens=tokens,
                    probed_at=probed_at,
                )
                self._admission_coordinator.configure_source_resource_capacity(
                    f"source:{registration.id}",
                    self._source_types.read_capacity(
                        registration.adapter_id, self._host_capacity
                    ),
                )
            if persisted_registration is None:
                # The first probe is stored now so the keeper never rereads this pass.
                await self._keeper.baseline(registration.id, registration.adapter_id)
            return registration, summary
        except BaseException as error:
            if isinstance(error, ResourceAdapterError):
                code = error.code
            else:
                code = "source_attach_failed"
            if sync is not None:
                try:
                    await self._store.record_sync(
                        CatalogSync(
                            id=sync.id,
                            agent_id=self.identity.id,
                            source_id=registration.id,
                            adapter_id=registration.adapter_id,
                            status=CatalogSyncStatus.FAILED,
                            started_at=sync.started_at,
                            completed_at=max(self._clock(), sync.started_at),
                            error_code=code,
                        )
                    )
                except BaseException:
                    pass
            raise
        finally:
            await adapter.close()

    async def edit_source(
        self,
        source_id: str,
        source: ResourceSource,
        *,
        confirmation_handler: SourceEditConfirmationHandler,
    ) -> SourceEditResult | None:
        """Validate, review, and atomically edit one active source connection."""

        if not isinstance(source_id, str) or not source_id:
            raise ValueError("source_id must be a non-empty string")
        if not isinstance(source, ResourceSource):
            raise TypeError("source must implement ResourceSource")
        if not callable(confirmation_handler):
            raise TypeError("confirmation_handler must be callable")
        async with self._admit_owned_system_work(
            "source-edit", self._source_management_lock
        ):
            async with self._source_commit_lock:
                self._require_open()
                current = await self._store.load_source(self.identity.id, source_id)
                if current is None or not current.active:
                    raise ValueError("source edit requires an active owned source")
                self._source_types.require(current.adapter_id)
                current_read_scope = await self._store.load_source_read_scope(
                    self.identity.id,
                    source_id,
                )
                if current_read_scope is None:
                    raise ValueError("active source is missing its read scope")
                current_resources = await self._store.list_resources(
                    self.identity.id,
                    source_id,
                )
                attached_at = self._clock()
                adapter = await source.open(
                    agent_id=self.identity.id,
                    attached_at=attached_at,
                    clock=self._clock,
                )
                if not isinstance(adapter, ResourceAdapter):
                    raise TypeError("source open() must return ResourceAdapter")
                committed = False
                try:
                    registration = adapter.registration
                    if registration.adapter_id != current.adapter_id:
                        raise ValueError("source edit cannot change source type")
                    if registration.id == current.id:
                        registration = replace(
                            registration,
                            summary=current.summary,
                            when_to_use=current.when_to_use,
                            keywords=current.keywords,
                            presentation_sensitivity=current.presentation_sensitivity,
                        )
                    if registration.id != current.id:
                        existing = await self._store.load_source(
                            self.identity.id,
                            registration.id,
                        )
                        if existing is not None and existing.active:
                            raise ValueError(
                                "replacement connection is already attached"
                            )
                    sync = CatalogSync(
                        id=self._id_factory("catalog-sync"),
                        agent_id=self.identity.id,
                        source_id=registration.id,
                        adapter_id=registration.adapter_id,
                        status=CatalogSyncStatus.RUNNING,
                        started_at=self._clock(),
                    )
                    succeeded, batches = await _reconcile_pass(
                        adapter,
                        DiscoveryRequest(
                            agent_id=self.identity.id,
                            source_id=registration.id,
                            sync_id=sync.id,
                            requested_at=sync.started_at,
                            agent_root=(
                                None if self._home is None else self._home.parent.parent
                            ),
                            agent_home=self._home,
                        ),
                        self._clock,
                    )
                    replacement = {
                        entry.resource.id: entry.resource
                        for batch in batches
                        for entry in batch.entries
                    }
                    read_scope, omitted = _source_edit_read_scope(
                        current_read_scope=current_read_scope,
                        current_resources=current_resources,
                        agent_id=succeeded.agent_id,
                        source_id=succeeded.source_id,
                        replacement_resources=tuple(replacement.values()),
                    )
                    preview = SourceEditPreview(
                        current_source_id=current.id,
                        replacement_source_id=registration.id,
                        display_name=registration.display_name,
                        adapter_id=registration.adapter_id,
                        resource_count=succeeded.resource_count,
                        relationship_count=succeeded.relationship_count,
                        read_mode=read_scope.mode,
                        preserved_read_resource_count=(
                            len(replacement)
                            if read_scope.mode is SourceReadMode.ALL
                            else len(read_scope.resource_ids)
                        ),
                        omitted_read_resources=omitted,
                    )
                    confirmed = await confirmation_handler(preview)
                    if not isinstance(confirmed, bool):
                        raise TypeError("source edit confirmation must return bool")
                    if not confirmed:
                        return None
                    await self._store.commit_source_edit(
                        succeeded,
                        batches,
                        registration=registration,
                        replaced_source_id=current.id,
                        replaced_at=max(self._clock(), current.attached_at),
                        read_scope=read_scope,
                    )
                    committed = True
                    new_references = _owned_source_credential_references(
                        registration.adapter_id,
                        registration.configuration,
                        agent_id=self.identity.id,
                        source_types=self._source_types,
                    )
                    previous_credential_deleted = True
                    for old_reference in _owned_source_credential_references(
                        current.adapter_id,
                        current.configuration,
                        agent_id=self.identity.id,
                        source_types=self._source_types,
                    ):
                        if old_reference in new_references:
                            continue
                        try:
                            await asyncio.wait_for(
                                self._keychain.delete(old_reference),
                                timeout=_CREDENTIAL_CLEANUP_TIMEOUT_SECONDS,
                            )
                        except BaseException:
                            previous_credential_deleted = False
                    return SourceEditResult(
                        source=registration,
                        identity_changed=registration.id != current.id,
                        previous_credential_deleted=previous_credential_deleted,
                    )
                finally:
                    try:
                        await adapter.close()
                    except BaseException:
                        if not committed:
                            raise

    async def store_source_credential(
        self, adapter_id: str, secret: str
    ) -> SecretReference:
        """Store one secret for a source being set up, owned by this agent.

        The source type must declare a credential field, so detaching the
        source deletes the stored secret.
        """

        source_type = self._source_types.get(adapter_id)
        if source_type is None or not source_type.credential_fields:
            raise ValueError("this source type does not take a stored credential")
        if (
            not isinstance(secret, str)
            or not secret
            or len(secret.encode("utf-8")) > 64 * 1_024
        ):
            raise ValueError("credential must be non-empty and at most 64 KiB")
        async with self._credential_management_lock:
            self._require_open()
            reference = SecretReference.keychain(
                _credential_account(
                    self.identity.id,
                    adapter_id,
                    self._id_factory("credential"),
                )
            )
            credential = secret
            secret = ""
            try:
                await self._keychain.set(reference, credential)
                return reference
            except BaseException:
                try:
                    await self._keychain.delete(reference)
                except BaseException:
                    pass
                raise
            finally:
                credential = ""

    async def delete_source_credential(
        self, adapter_id: str, reference: SecretReference
    ) -> None:
        """Delete one secret stored for this agent's setup of that source type."""

        if not isinstance(reference, SecretReference) or not (
            _credential_reference_is_owned(
                reference, agent_id=self.identity.id, provider=adapter_id
            )
        ):
            raise ValueError("credential does not belong to this agent's source setup")
        async with self._credential_management_lock:
            self._require_open()
            await self._keychain.delete(reference)

    def _connect_form(self, adapter_id: str) -> tuple[SourceType, SourceConnectForm]:
        source_type = self._source_types.require(adapter_id)
        if source_type.connect is None:
            raise ValueError(f"{source_type.label} sources have no connect form")
        return source_type, source_type.connect

    def _source_from_settings(
        self,
        adapter_id: str,
        settings: Mapping[str, object],
        credential: SecretReference | None,
        name: str | None,
    ) -> ResourceSource:
        _, form = self._connect_form(adapter_id)
        return form.source(
            settings, name, credential, self._secret_provider or self._keychain
        )

    async def connect_source(
        self,
        adapter_id: str,
        settings: Mapping[str, object],
        *,
        credential: SecretReference | None = None,
        name: str | None = None,
    ) -> SourceRegistration:
        """Attach one source from its type's form settings."""

        return await self.attach(
            self._source_from_settings(adapter_id, settings, credential, name)
        )

    async def test_source(
        self,
        adapter_id: str,
        settings: Mapping[str, object],
        *,
        credential: SecretReference | None = None,
    ) -> SourceTestResult:
        """Check a source is reachable, without storing anything."""

        self._require_open()
        _, form = self._connect_form(adapter_id)
        # Every check attaching would make on the settings, before any I/O.
        self._source_from_settings(adapter_id, settings, credential, None)
        if form.test is None:
            return SourceTestResult()
        result = await form.test(
            settings, credential, self._secret_provider or self._keychain
        )
        if not isinstance(result, SourceTestResult):
            raise TypeError("a source test must return SourceTestResult")
        return result

    async def edit_source_settings(
        self,
        source_id: str,
        adapter_id: str,
        settings: Mapping[str, object],
        *,
        confirmation_handler: SourceEditConfirmationHandler,
        credential: SecretReference | None = None,
        name: str | None = None,
    ) -> SourceEditResult | None:
        """Edit one source from its type's form settings.

        Without ``credential`` the source keeps its current one. A setting its
        form marks not editable after create must keep its current value.
        """

        if not isinstance(source_id, str) or not source_id:
            raise ValueError("source_id must be a non-empty string")
        self._require_open()
        source_type, form = self._connect_form(adapter_id)
        current = await self._store.load_source(self.identity.id, source_id)
        if current is None or not current.active:
            raise ValueError("source edit requires an active owned source")
        if current.adapter_id != adapter_id:
            raise ValueError("source edit cannot change source type")
        if form.from_configuration is not None:
            before = form.from_configuration(current.configuration)
            fixed = sorted(
                key
                for key, item in form.fields.items()
                if not item.editable_after_create
                and _comparable(settings.get(key, item.default))
                != _comparable(before.get(key, item.default))
            )
            if fixed:
                raise ValueError(
                    f"{source_type.label} cannot change {', '.join(fixed)} after "
                    "it is connected; detach it and connect it again"
                )
        if credential is None:
            credential = _current_credential(source_type, current.configuration)
        source = self._source_from_settings(adapter_id, settings, credential, name)
        if isinstance(source, HomeBoundSource):
            raise ValueError(
                f"{source_type.label} sources keep their own data folder and "
                "cannot be edited; detach it and connect it again"
            )
        return await self.edit_source(
            source_id, source, confirmation_handler=confirmation_handler
        )

    async def replace_source_credential(
        self,
        source_id: str,
        credential: SecretReference,
        *,
        confirmation_handler: SourceEditConfirmationHandler,
    ) -> SourceEditResult | None:
        """Give one source a new credential and keep its settings and name."""

        if not isinstance(credential, SecretReference):
            raise TypeError("credential must be a SecretReference")
        self._require_open()
        current = await self._store.load_source(self.identity.id, source_id)
        if current is None or not current.active:
            raise ValueError("source edit requires an active owned source")
        source_type, form = self._connect_form(current.adapter_id)
        if not source_type.credential_fields or form.from_configuration is None:
            raise ValueError(f"{source_type.label} sources take no credential")
        return await self.edit_source_settings(
            source_id,
            current.adapter_id,
            form.from_configuration(current.configuration),
            confirmation_handler=confirmation_handler,
            credential=credential,
            name=current.display_name,
        )

    async def inspect_source_permissions(
        self,
        source_id: str,
    ) -> SourcePermissionsInspection:
        """Inspect exact scopes against complete trusted current catalog truth."""

        # The picker should be current: let the keeper look first, but never
        # for long and never while holding a lock.
        await self._keeper.check(source_id, wait=2.0)
        async with self._source_commit_lock:
            self._require_open()
            return await self._inspect_source_permissions_locked(source_id)

    async def preview_source_permissions(
        self,
        *,
        source_id: str,
        read_mode: SourceReadMode,
        read_resource_ids: tuple[str, ...],
        relational_write_scopes: Mapping[str, Mapping[str, object]],
    ) -> SourcePermissionsPreview:
        """Build and retain one bounded in-process exact confirmation preview."""

        async with self._admit_owned_system_work(
            "source-permission-preview", self._source_permission_lock
        ):
            async with self._source_commit_lock:
                self._require_open()
                inspection = await self._inspect_source_permissions_locked(source_id)
                preview = await self._build_source_permissions_preview(
                    inspection,
                    read_mode=read_mode,
                    read_resource_ids=read_resource_ids,
                    relational_write_scopes=relational_write_scopes,
                )
                self._source_permission_previews[source_id] = preview
                return preview

    async def apply_source_permissions(
        self,
        *,
        source_id: str,
        confirmation_fingerprint: str,
    ) -> SourcePermissionsInspection:
        """Revalidate and atomically apply one exact in-process preview."""

        async with self._admit_owned_system_work(
            "source-permission-apply", self._source_permission_lock
        ):
            async with self._keeper.person_work(), self._source_commit_lock:
                self._require_open()
                preview = self._source_permission_previews.get(source_id)
                if preview is None or not hmac.compare_digest(
                    preview.confirmation_fingerprint,
                    confirmation_fingerprint,
                ):
                    raise ValueError(
                        "permission confirmation is unknown or expired; preview again"
                    )
                current = await self._inspect_source_permissions_locked(source_id)
                if current.state == preview.after:
                    return current
                if current.state != preview.before:
                    raise ValueError(
                        "source permissions changed after preview; preview again"
                    )

                update_mapping = {
                    scope.table: {
                        key: value
                        for key, value in scope.constraints().items()
                        if key != "table"
                    }
                    for scope in preview.after.relational_write_scopes
                }
                revalidated = await self._build_source_permissions_preview(
                    current,
                    read_mode=preview.after.read_scope.mode,
                    read_resource_ids=preview.after.read_scope.resource_ids,
                    relational_write_scopes=update_mapping,
                )
                if revalidated.after != preview.after:
                    raise ValueError(
                        "source permission facts changed after preview; preview again"
                    )
                await self._store.replace_source_permission_scopes(
                    preview.after.read_scope,
                    preview.after.relational_write_scopes,
                )
                inspection = await self._inspect_source_permissions_locked(source_id)
            await self._retire_source_backends(source_id)
            return inspection

    async def _inspect_source_permissions_locked(
        self,
        source_id: str,
    ) -> SourcePermissionsInspection:
        return await _inspect_source_permissions(
            self._store,
            self._data_view,
            self._source_types,
            self.identity.id,
            source_id,
        )

    async def _build_source_permissions_preview(
        self,
        inspection: SourcePermissionsInspection,
        *,
        read_mode: SourceReadMode,
        read_resource_ids: tuple[str, ...],
        relational_write_scopes: Mapping[str, Mapping[str, object]],
    ) -> SourcePermissionsPreview:
        return await _build_source_permissions_preview(
            self._store,
            self._source_types,
            self.identity.id,
            self._source_permission_confirmation_key,
            inspection,
            read_mode=read_mode,
            read_resource_ids=read_resource_ids,
            relational_write_scopes=relational_write_scopes,
            inspect_write_table=self._inspect_write_table,
        )

    async def _write_backend(self, source_id: str) -> Any | None:
        """The write backend of the source's own type, or None if it has none."""

        registration = await self._store.load_source(self.identity.id, source_id)
        if registration is None:
            return None
        return self._source_backends[SourceOperation.RELATIONAL_WRITE].get(
            registration.adapter_id
        )

    async def _inspect_write_table(
        self, *, agent_id: str, source_id: str, table: str
    ) -> Mapping[str, tuple[str, ...]]:
        backend = await self._write_backend(source_id)
        if backend is None:
            raise RelationalWriteError(
                "write_source_not_available",
                "The selected source is not an active writable source owned by "
                "this agent.",
            )
        return cast(
            Mapping[str, tuple[str, ...]],
            await backend.inspect_write_table(
                agent_id=agent_id, source_id=source_id, table=table
            ),
        )

    async def _after_schema_change(self, source_id: str, facts: WriteFacts) -> None:
        """Fit one table's write permission to an approved, committed change."""

        async with self._source_commit_lock:
            await _keep_permission_with_schema(
                self._store,
                self._inspect_write_table,
                self.identity.id,
                source_id,
                facts,
            )
        await self._keeper.check(source_id, wait=2.0)

    async def relational_write_readiness(
        self, source_id: str, table: str
    ) -> RelationalWriteReadiness:
        """Inspect one table's stored write scope without mutating state."""

        self._require_open()
        backend = await self._write_backend(source_id)
        if backend is None:
            return unwritable_source_readiness(source_id, table)
        return cast(
            RelationalWriteReadiness,
            await backend.relational_write_readiness(
                agent_id=self.identity.id, source_id=source_id, table=table
            ),
        )

    async def _retire_source_backends(self, source_id: str) -> None:
        for backend in _backends_with(self._source_backends, "retire_source"):
            await backend.retire_source(self.identity.id, source_id)

    async def detach(self, source_id: str) -> SourceRegistration:
        async with self._admit_owned_system_work(
            "source-detach", self._source_management_lock
        ):
            async with self._source_commit_lock:
                self._require_open()
                detached = await self._store.detach_source(
                    self.identity.id, source_id, self._clock()
                )
                references = _owned_source_credential_references(
                    detached.adapter_id,
                    detached.configuration,
                    agent_id=self.identity.id,
                    source_types=self._source_types,
                )
            self._keeper.forget(source_id)
            await self._retire_source_backends(source_id)
            # Attempt every cleanup before reporting, so one failure never leaves
            # a stored credential behind.
            left: list[str] = []
            managed = self._managed_source_folder(detached)
            if managed is not None:
                try:
                    await asyncio.to_thread(shutil.rmtree, managed)
                except FileNotFoundError:
                    pass
                except OSError:
                    left.append("its saved data")
            for reference in references:
                try:
                    await self._keychain.delete(reference)
                except Exception:
                    if "its stored credential" not in left:
                        left.append("its stored credential")
            if left:
                raise AgentHomeError(
                    f"source was detached, but {' and '.join(left)} could not be deleted"
                )
            return detached

    def _managed_source_folder(self, registration: SourceRegistration) -> Path | None:
        """The source's data folder when this agent home manages it, else None."""

        source_type = self._source_types.get(registration.adapter_id)
        if (
            source_type is None
            or source_type.owned_folder is None
            or self._home is None
        ):
            return None
        try:
            folder = source_type.owned_folder(registration)
        except ValueError:
            return None
        if folder.is_symlink() or not is_source_data_folder(folder, self._home):
            return None
        return folder

    async def refresh_source(self, source_id: str) -> SourceRegistration:
        """Refresh one active source using its exact admitted registration."""

        if not isinstance(source_id, str) or not source_id:
            raise ValueError("source_id must be a non-empty string")
        async with self._admit_owned_system_work(
            "source-refresh", self._source_management_lock
        ):
            refreshed = await self._refresh_source_locked(source_id)
            if refreshed is None:
                raise ValueError("unknown active source for this agent")
            self._keeper.wake()
            return refreshed[0]

    async def check_source(self, source_id: str) -> SourceHealth:
        """Ask the live source who Daita connects as and what that can change.

        It takes no lock and no lease, so it answers while a discovery runs. A
        source that cannot be reached is a result with an error code, not a raise.
        """

        self._require_open()
        if not isinstance(source_id, str) or not source_id:
            raise ValueError("source_id must be a non-empty string")
        registration = await self._store.load_source(self.identity.id, source_id)
        if registration is None or not registration.active:
            raise ValueError("unknown active source for this agent")

        def unhealthy(code: str) -> SourceHealth:
            try:
                return SourceHealth(
                    agent_id=self.identity.id,
                    source_id=registration.id,
                    adapter_id=registration.adapter_id,
                    healthy=False,
                    checked_at=self._clock(),
                    error_code=code,
                )
            except ValueError:
                return unhealthy("source_check_failed")

        try:
            source = self._source_types.require(
                registration.adapter_id
            ).from_registration(
                registration,
                secret_provider=default_secret_provider(
                    self._secret_provider or self._keychain
                ),
            )
            adapter = await source.open(
                agent_id=self.identity.id,
                attached_at=registration.attached_at,
                clock=self._clock,
            )
            try:
                return await adapter.health()
            finally:
                await adapter.close()
        except (
            DaitaError,
            ImportError,
            OSError,
            TimeoutError,
            TypeError,
            ValueError,
        ) as error:
            return unhealthy(
                error.error_code
                if isinstance(error, DaitaError)
                else "source_check_failed"
            )

    async def check_link(
        self,
        from_source_id: str,
        from_table: str,
        from_columns: tuple[str, ...],
        to_source_id: str,
        to_table: str,
        to_columns: tuple[str, ...],
    ) -> LinkCheck:
        """Read both columns from their live sources and report how well they join.

        Each side is one bounded read through the same policy as ``data_query``;
        no catalog is consulted. An unreachable source, unknown table or refused
        read is a result with an error code, not a raise.
        """

        self._require_open()
        endpoints = []
        for source_id, table, columns in (
            (from_source_id, from_table, from_columns),
            (to_source_id, to_table, to_columns),
        ):
            if (
                not isinstance(source_id, str)
                or not source_id
                or not isinstance(table, str)
                or not table
                or not isinstance(columns, tuple)
                or not columns
                or len(set(columns)) != len(columns)
                or any(not isinstance(item, str) or not item for item in columns)
            ):
                raise ValueError(
                    "a link side needs a source, a table and unique column names"
                )
            if (
                await self._data_view.source_adapter_id(self.identity.id, source_id)
                is None
            ):
                raise ValueError("unknown active source for this agent")
            endpoints.append(KeyEndpoint(source_id, table, columns))
        left, right = endpoints
        if len(left.columns) != len(right.columns):
            raise ValueError("both sides of a link need the same number of columns")

        def result(**fields: Any) -> LinkCheck:
            return LinkCheck(
                from_source_id=left.source_id,
                from_table=left.table,
                from_columns=left.columns,
                to_source_id=right.source_id,
                to_table=right.table,
                to_columns=right.columns,
                **fields,
            )

        try:
            # Both reads pass policy before either takes a permit or reads.
            reads = [await self._prepare_link_read(item) for item in endpoints]
            async with AsyncExitStack() as permits:
                # One permit per distinct source, in sorted order, so two checks
                # on capacity-one sources cannot deadlock.
                deadline = (
                    asyncio.get_running_loop().time() + 3 * LINK_CHECK_TIMEOUT_SECONDS
                )
                for source_id in sorted({left.source_id, right.source_id}):
                    await permits.enter_async_context(
                        await self._admission_coordinator.source_resource_permit(
                            f"source:{source_id}", deadline=deadline
                        )
                    )
                if left.source_id == right.source_id:
                    first = await reads[0]()
                    second = await reads[1]()
                else:
                    first_outcome, second_outcome = await asyncio.gather(
                        reads[0](), reads[1](), return_exceptions=True
                    )
                    if isinstance(first_outcome, BaseException):
                        raise first_outcome
                    if isinstance(second_outcome, BaseException):
                        raise second_outcome
                    first, second = first_outcome, second_outcome
        except (
            DaitaError,
            AdmissionError,
            SourcePermissionStateError,
            ImportError,
            OSError,
            TimeoutError,
            TypeError,
            ValueError,
        ) as error:
            return result(
                checked_at=self._clock(),
                error_code=(
                    error.error_code
                    if isinstance(error, DaitaError)
                    else (
                        "link_check_timeout"
                        if isinstance(error, TimeoutError)
                        else "link_check_failed"
                    )
                ),
            )
        comparison = compare_keys(first, second)
        return result(
            checked_at=min(first.read_at, second.read_at),
            match_rate=comparison.match_rate,
            partial=first.truncated or second.truncated,
            from_keys=comparison.left_keys,
            to_keys=comparison.right_keys,
            matched_from=comparison.matched_left,
            matched_to=comparison.matched_right,
            from_key_types=comparison.left_key_types,
            to_key_types=comparison.right_key_types,
            from_truncated=first.truncated,
            to_truncated=second.truncated,
        )

    async def _prepare_link_read(
        self, endpoint: KeyEndpoint
    ) -> Callable[[], Awaitable[KeyRead]]:
        """Validate one side's read against the source's scope; return it unrun."""

        agent_id, source_id = self.identity.id, endpoint.source_id
        adapter_id = await self._data_view.source_adapter_id(agent_id, source_id) or ""
        source_type = self._source_types.get(adapter_id)
        sql_backend = self._source_backends[SourceOperation.SQL_READ].get(adapter_id)
        access = await self._data_view.source_read_access(agent_id, (source_id,))
        read = checked_key_read(
            endpoint,
            source_type.dialect if source_type and sql_backend else None,
            access=access.get(source_id, frozenset()),
            schemas=await self._data_view.source_schemas(agent_id, source_id),
        )
        return functools.partial(
            read_keys,
            endpoint,
            agent_id=agent_id,
            read=read,
            sql_backend=sql_backend,
            tabular_backend=self._source_backends[SourceOperation.TABULAR_READ].get(
                adapter_id
            ),
            max_keys=LINK_CHECK_MAX_KEYS,
            max_bytes=LINK_CHECK_MAX_BYTES,
            timeout_seconds=LINK_CHECK_TIMEOUT_SECONDS,
        )

    async def check_catalog_link(self, link_id: str) -> LinkCheck:
        """Check one declared catalog link against the live sources."""

        self._require_open()
        if not isinstance(link_id, str) or not link_id:
            raise ValueError("link_id must be a non-empty string")
        status = next(
            (
                item
                for item in await self.list_catalog_links()
                if item.link.id == link_id
            ),
            None,
        )
        if status is None:
            raise ValueError("unknown catalog link for this agent")
        link = status.link
        names: Mapping[str, str] = {}
        error_code = None if status.stale_reason is None else status.stale_reason.value
        if error_code is None:
            try:
                names = await self._data_view.resource_names(
                    self.identity.id,
                    (link.from_source_id, link.to_source_id),
                    (link.from_resource_id, link.to_resource_id),
                )
            except (DaitaError, OSError, ValueError):
                error_code = "link_check_failed"
        from_table = names.get(link.from_resource_id)
        to_table = names.get(link.to_resource_id)
        if error_code is None and (from_table is None or to_table is None):
            error_code = "link_endpoint_unknown"
        if error_code is not None:
            return LinkCheck(
                from_source_id=link.from_source_id,
                from_table=from_table or link.from_resource_id,
                from_columns=tuple(item.source_field for item in link.field_pairs),
                to_source_id=link.to_source_id,
                to_table=to_table or link.to_resource_id,
                to_columns=tuple(item.target_field for item in link.field_pairs),
                checked_at=self._clock(),
                error_code=error_code,
            )
        return await self.check_link(
            link.from_source_id,
            cast(str, from_table),
            tuple(item.source_field for item in link.field_pairs),
            link.to_source_id,
            cast(str, to_table),
            tuple(item.target_field for item in link.field_pairs),
        )

    async def _refresh_source_locked(
        self, source_id: str, plan: KeeperRead | None = None
    ) -> tuple[SourceRegistration, CatalogCommitSummary] | None:
        """Refresh under the management lock; None when the source is gone.

        A keeper ``plan`` reads against the stored entries; an explicit refresh
        reads everything.
        """

        async with self._source_commit_lock:
            self._require_open()
            registration = await self._store.load_source(self.identity.id, source_id)
        if registration is None or not registration.active:
            return None
        try:
            source = self._source_types.require(
                registration.adapter_id
            ).from_registration(
                registration,
                secret_provider=default_secret_provider(
                    self._secret_provider or self._keychain
                ),
            )
        except (TypeError, ValueError) as error:
            raise AgentHomeError(str(error)) from error
        previous = (
            None
            if plan is None
            else await self._store.list_entries(self.identity.id, source_id)
        )
        return await self._discover_locked(
            source,
            attached_at=registration.attached_at,
            persisted_registration=registration,
            plan=plan,
            previous=previous,
        )

    @property
    def keeper(self) -> CatalogKeeper:
        return self._keeper

    async def _kept_sources(self) -> tuple[KeptSource, ...]:
        return tuple(
            KeptSource(item.id, item.adapter_id)
            for item in await self._store.list_sources(self.identity.id)
            if item.active and self._source_types.get(item.adapter_id) is not None
        )

    async def _keeper_read(
        self, source_id: str, plan: KeeperRead
    ) -> CatalogCommitSummary | None:
        # No admission lease: one queued on the lock would hold slots that
        # foreground runs, routines and jobs share.
        async with self._source_management_lock:
            outcome = await self._refresh_source_locked(source_id, plan)
        return None if outcome is None else outcome[1]

    async def catalog_status(
        self, source_id: str, *, check: bool = False
    ) -> CatalogStatus:
        """How current one source's catalog is; ``check`` asks the keeper to look."""

        self._require_open()
        registration = await self._active_source(source_id)
        if check:
            self._keeper.use((source_id,))
        state = await self._store.load_source_state(self.identity.id, source_id)
        resources, described = await self._store.catalog_detail_counts(
            self.identity.id, source_id
        )
        syncs = await self._store.current_syncs(self.identity.id, (source_id,))
        facts = self._keeper.facts(source_id)
        keep_current = True if state is None else state.keep_current
        checked = [
            moment
            for moment in (
                facts.last_probe,
                *(
                    ()
                    if state is None
                    else (
                        state.last_probe_at,
                        state.last_full_check_at,
                        state.last_change_at,
                    )
                ),
            )
            if moment is not None
        ]
        if state is None:
            freshness = CatalogFreshness.NOT_CHECKED
        elif not keep_current:
            freshness = CatalogFreshness.PAUSED
        elif facts.updating:
            freshness = CatalogFreshness.UPDATING
        elif facts.unreachable:
            freshness = CatalogFreshness.UNREACHABLE
        else:
            freshness = CatalogFreshness.CURRENT
        return CatalogStatus(
            source_id=registration.id,
            state=freshness,
            keep_current=keep_current,
            checked_at=max(checked, default=None),
            changed_at=None if state is None else state.last_change_at,
            full_check_at=None if state is None else state.last_full_check_at,
            resources=resources,
            described=described,
            inventory_truncated=bool(syncs) and syncs[0].truncated,
            error_code=facts.error_code
            or (None if state is None else state.last_error_code),
        )

    async def catalog_changes(
        self, source_id: str, *, limit: int = 50
    ) -> tuple[CatalogChange, ...]:
        self._require_open()
        await self._active_source(source_id)
        return await self._store.list_catalog_changes(
            self.identity.id, source_id, limit=limit
        )

    async def set_keep_current(
        self, source_id: str, keep_current: bool
    ) -> CatalogStatus:
        """Switch the keeper on or off for one source; an explicit refresh still works."""

        if not isinstance(keep_current, bool):
            raise TypeError("keep_current must be a boolean")
        self._require_open()
        await self._active_source(source_id)
        async with self._source_commit_lock:
            state = await self._store.load_source_state(self.identity.id, source_id)
            if state is None:
                syncs = await self._store.current_syncs(self.identity.id, (source_id,))
                if not syncs:
                    raise ValueError("source has not been read yet")
                state = CatalogSourceState(
                    agent_id=self.identity.id,
                    source_id=source_id,
                    current_sync_id=syncs[0].id,
                )
            if state.keep_current != keep_current:
                await self._store.save_source_state(
                    replace(state, keep_current=keep_current)
                )
        if not keep_current:
            # Off means the keeper touches this source no more once this returns.
            await self._keeper.settle()
        self._keeper.wake()
        return await self.catalog_status(source_id)

    async def _active_source(self, source_id: str) -> SourceRegistration:
        if not isinstance(source_id, str) or not source_id:
            raise ValueError("source_id must be a non-empty string")
        registration = await self._store.load_source(self.identity.id, source_id)
        if registration is None or not registration.active:
            raise ValueError("unknown active source for this agent")
        return registration

    async def list_sources(self) -> tuple[SourceRegistration, ...]:
        self._require_open()
        return await self._store.list_sources(self.identity.id)

    async def unavailable_sources(self) -> tuple[SourceRegistration, ...]:
        """Active sources whose type is not registered in this composition."""

        return tuple(
            registration
            for registration in await self.list_sources()
            if registration.active
            and self._source_types.get(registration.adapter_id) is None
        )

    async def list_catalog_resources(
        self, *, source_id: str | None = None
    ) -> tuple[CatalogResource, ...]:
        self._require_open()
        return await self._store.list_resources(self.identity.id, source_id)

    async def catalog_summary(self) -> CatalogSummary:
        """Return current committed catalog facts as one consistent projection."""

        async with self._source_commit_lock:
            self._require_open()
            return await self._catalog_service.summary(self.identity.id)

    async def catalog_preview(
        self,
        *,
        limit: int = 12,
    ) -> tuple[CatalogResource, ...]:
        """Return a bounded deterministic preview from current catalog truth."""

        async with self._source_commit_lock:
            self._require_open()
            return await self._catalog_service.preview(
                self.identity.id,
                limit=limit,
            )

    async def search_catalog(
        self, request: CatalogSearchRequest
    ) -> CatalogSearchResult:
        self._require_open()
        if request.agent_id != self.identity.id:
            raise ValueError("catalog search belongs to another agent")
        return await self._catalog_service.search(request)

    async def inspect_catalog_resource(self, resource_id: str) -> FrozenJsonObject:
        self._require_open()
        return await self._catalog_service.inspect_resource(
            self.identity.id, resource_id
        )

    async def declare_catalog_link(
        self,
        from_resource_id: str,
        to_resource_id: str,
        field_pairs: tuple[tuple[str, str], ...],
        *,
        note: str | None = None,
    ) -> CatalogLink:
        pairs = tuple(
            RelationshipFieldPair(source_field, target_field, ordinal)
            for ordinal, (source_field, target_field) in enumerate(field_pairs)
        )
        async with self._source_commit_lock:
            self._require_open()
            return await self._catalog_service.declare_link(
                self.identity.id,
                from_resource_id,
                to_resource_id,
                pairs,
                declared_at=self._clock(),
                note=note,
            )

    async def remove_catalog_link(self, link_id: str) -> bool:
        async with self._source_commit_lock:
            self._require_open()
            return await self._catalog_service.remove_link(self.identity.id, link_id)

    async def list_catalog_links(self) -> tuple[CatalogLinkStatus, ...]:
        async with self._source_commit_lock:
            self._require_open()
            return await self._catalog_service.link_statuses(self.identity.id)

    @asynccontextmanager
    async def _admit_system_work(self, label: str):
        deadline = (
            asyncio.get_running_loop().time() + self._limits.max_wall_time_seconds
        )
        try:
            lease = await self._admission_coordinator.admit_execution(
                WorkloadClass.SYSTEM,
                self._id_factory(label),
                absolute_deadline=deadline,
            )
        except AdmissionClosedError as error:
            raise AgentHomeError("embedded agent is closed") from error
        async with lease:
            yield lease

    async def _provider_admission(self, key: str, deadline: float | None):
        return await self._admission_coordinator.provider_permit(
            key,
            deadline=deadline,
        )

    @asynccontextmanager
    async def _admit_owned_system_work(
        self,
        label: str,
        owner_lock: asyncio.Lock,
    ):
        async with self._admit_system_work(label) as lease:
            if owner_lock is not self._source_management_lock:
                async with owner_lock:
                    yield lease
                return
            # A person's source action first stops a background keeper read.
            async with self._keeper.person_work():
                async with owner_lock:
                    yield lease

    async def close(self) -> None:
        if self._close_task is None:
            self._closed = True
            self._close_task = asyncio.create_task(self._finish_close())
        close_task = self._close_task
        cancelled = False
        while not close_task.done():
            try:
                await asyncio.shield(close_task)
            except asyncio.CancelledError:
                cancelled = True
        close_task.result()
        if cancelled:
            raise asyncio.CancelledError

    async def _finish_close(self) -> None:
        first_error: BaseException | None = None
        await self._keeper.close()
        await self._admission_coordinator.begin_draining()
        try:
            await self._routine_supervisor.close()
        except BaseException as error:
            first_error = error
        try:
            await self._job_supervisor.close()
        except BaseException as error:
            first_error = error
        drain_deadline = (
            asyncio.get_running_loop().time() + _RUN_ADMISSION_DRAIN_SECONDS
        )
        await self._capability_runtime.handoff_analysis_recovery()
        try:
            await self._admission_coordinator.close(deadline=drain_deadline)
        except BaseException as error:
            # Shared dependencies and the process writer lease must stay alive if
            # an admitted owner could not be cancelled and settled by the barrier.
            # A failed close is deliberately fail-closed rather than tearing the
            # provider/store out from underneath live work.
            if first_error is not None:
                raise error from first_error
            raise
        for backend in (
            *_backends_with(self._source_backends, "close"),
            *(
                ()
                if self._combined_query_engine is None
                else (self._combined_query_engine,)
            ),
            *(() if self._scratchpad is None else (self._scratchpad,)),
        ):
            try:
                await backend.close()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        try:
            await self._models.close(
                deadline=asyncio.get_running_loop().time()
                + self._model_call_policy.cleanup_timeout_seconds
            )
        except BaseException as error:
            if first_error is None:
                first_error = error
        activated_bindings = (
            *self._mcp_activated_bindings.values(),
            *self._retired_mcp_bindings,
        )
        self._mcp_activated_bindings.clear()
        self._retired_mcp_bindings.clear()
        for activated in activated_bindings:
            try:
                await activated.executor.close()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        stores: tuple[_Closable, ...] = (
            self._session_folders,
            self._memory_store,
            self._skill_store,
            *(
                (self._artifact_delivery,)
                if self._artifact_delivery is not None
                else ()
            ),
            self._artifact_store,
            *((self._store,) if self._close_state else ()),
        )
        for store in stores:
            try:
                await store.close()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if self._owns_credential_session:
            try:
                await self._keychain.close()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if self._writer_lock is not None:
            self._writer_lock.release()
        if first_error is not None:
            raise first_error

    def _require_loop(self) -> AgentLoop:
        self._require_open()
        loop = self._models.current.loop
        if loop is None:
            raise AgentNotConfiguredError("agent execution requires a model")
        return loop

    def _require_artifact_delivery(self) -> LocalArtifactDelivery:
        if self._artifact_delivery is None:
            raise AgentHomeError("hosted composition has no local artifact delivery")
        return self._artifact_delivery

    def _require_open(self) -> None:
        if self._closed:
            raise AgentHomeError("embedded agent is closed")


def _require_value(value: _T | None) -> _T:
    if value is None:
        raise AgentNotConfiguredError("agent loop is incomplete")
    return value


def _source_snapshot(
    store: StateStore, agent_id: str
) -> AbstractAsyncContextManager[object]:
    """One read of the agent's sources for a run's preparation, when supported."""

    snapshot = getattr(store, "source_snapshot", None)
    return nullcontext() if snapshot is None else snapshot(agent_id)


async def _await_sync_completion(callback: Callable[[], _T]) -> tuple[_T, bool]:
    worker = asyncio.create_task(asyncio.to_thread(callback))
    cancelled = False
    while not worker.done():
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError:
            cancelled = True
            continue
    return worker.result(), cancelled


async def _recover_analysis_evidence(store: StateStore, agent_id: str) -> None:
    """Settle analysis evidence that a crashed host left admitted or running."""
    from ..adapters.analytical_workspace.recovery import (
        dispose_generation_proof,
        recover_generation,
    )
    from ..loop.analysis import AnalysisEvidence

    after = ("", "")
    while page := await store.pending_analysis_evidence(agent_id, after=after):
        for pending in page:
            facts = pending.facts
            if pending.kind == "generation":
                if facts.get("proof_disposed") is True:
                    continue
                recovered = facts.get("recovery")
                if recovered is None and facts["status"] in {
                    "admitted",
                    "running",
                    "cleanup_failed",
                }:
                    recovery = await recover_generation(facts)
                    pending = await store.recover_analysis_evidence(
                        agent_id, pending, recovery
                    )
                elif recovered is None and facts["status"] != "closed":
                    continue
                # Closure facts are durable before proof disposal. A
                # crash on either side of unlink can repeat this step.
                dispose_generation_proof(pending.facts)
                await store.recover_analysis_evidence(
                    agent_id, pending, proof_disposed=True
                )
            elif (
                facts["status"] in {"admitted", "running"}
                and await store.result(pending.run_id) is None
            ):
                await store.record_analysis_evidence(
                    agent_id,
                    AnalysisEvidence(
                        pending.run_id,
                        pending.evidence_id,
                        pending.kind,
                        {
                            **facts,
                            "status": "interrupted",
                            "interruption": "host_crash",
                            "completion_observed": False,
                        },
                    ),
                )
        last = page[-1]
        after = (last.run_id, last.evidence_id)


async def _recover_agent_state(
    store: StateStore, agent_id: str, clock: Callable[[], datetime]
) -> None:
    _, cancelled = await _await_async_completion(
        lambda: store.recover_started_effect_receipts(agent_id, recovered_at=clock())
    )
    if cancelled:
        raise asyncio.CancelledError
    _, cancelled = await _await_async_completion(
        lambda: store.recover_unfinished_runs(agent_id, created_at=clock())
    )
    if cancelled:
        raise asyncio.CancelledError


async def _await_async_completion(
    callback: Callable[[], Awaitable[_T]],
) -> tuple[_T, bool]:
    worker = asyncio.ensure_future(callback())
    cancelled = False
    while not worker.done():
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError:
            cancelled = True
            continue
    return worker.result(), cancelled


def _comparable(value: object) -> object:
    return tuple(value) if isinstance(value, list | tuple) else value


def _current_credential(
    source_type: SourceType, configuration: Mapping[str, object]
) -> SecretReference | None:
    """The credential a source was connected with, kept by an edit."""

    for name in source_type.credential_fields:
        value = configuration.get(name)
        if isinstance(value, str):
            return SecretReference.parse(value)
    return None


__all__ = [
    "AgentAlreadyExistsError",
    "AgentHomeError",
    "AgentIdentityMismatchError",
    "AgentModelConfigurationError",
    "AgentNameError",
    "AgentNotConfiguredError",
    "AgentNotFoundError",
    "EmbeddedAgent",
    "HostActiveError",
]
