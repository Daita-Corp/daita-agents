"""Expose the public facade for configuring and running a persistent data agent."""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Self

if TYPE_CHECKING:
    from .adapters.mcp import MCPServerBinding

from ._json import FrozenJsonObject
from .adapters.mcp import (
    MCPAuthentication,
    MCPBindingStatus,
    MCPClientFactory,
    MCPConnectionProvider,
    MCPServerInspection,
    MCPToolSelection,
)
from .artifacts.bytes import ArtifactByteStorage
from .artifacts.models import (
    MAX_ARTIFACTS_PER_AGENT,
    ArtifactDeliveryReceipt,
    ArtifactDestination,
    ArtifactPayload,
    ArtifactRef,
)
from .capabilities import ApprovalHandler
from .catalog.models import (
    CatalogChange,
    CatalogLink,
    CatalogLinkStatus,
    CatalogResource,
    CatalogSearchRequest,
    CatalogSearchResult,
    CatalogStatus,
    CatalogSummary,
)
from .config import AgentConfig
from .distribution import DeliveryInspection, DeliveryView
from .grants import ConversationPermission
from .hosting.embedded import (
    AgentAlreadyExistsError,
    AgentHomeError,
    AgentIdentityMismatchError,
    AgentModelConfigurationError,
    AgentNameError,
    AgentNotConfiguredError,
    AgentNotFoundError,
    EmbeddedAgent,
    HostActiveError,
    SourceEditConfirmationHandler,
    SourceEditPreview as SourceEditPreview,
    SourceEditResult,
)
from .hosting.execution_governor import CoordinatorDiagnostics
from .hosting.home_upgrade import AgentHomeStatus
from .jobs.models import Job, JobState
from .llm.discovery import DiscoveredModel
from .llm.models import ModelProfile, ModelSensitivity, ToolCall, ToolResultBlock
from .llm.protocols import ModelProvider
from .llm.routing import ModelRoute, ModelRouteCandidate
from .llm.subscription_auth import CodexDevicePrompt
from .loop.analysis import AnalysisEvidence
from .loop.models import ConversationRun, LoopExit, LoopLimits, Transcript
from .observation import AgentObserver, SupervisorStatus
from .routines import (
    RoutineIntent,
    RoutineState,
    ScheduledRoutine,
    ScheduledRoutineInspection,
    ScheduledRoutineSummary,
)
from .security import KeychainStore, SecretProvider, SecretReference
from .semantics import (
    SemanticAnnotation,
    SemanticAnnotationState,
    SemanticAnnotationView,
    SemanticKind,
)
from .skills import Skill, SkillSummary
from .sources.models import LinkCheck, SourceHealth, SourceRegistration
from .sources.protocols import (
    ResourceAdapterError as SourceRefreshError,
    ResourceSource,
)
from .sources.registry import SourceTestResult
from .sources.types.postgresql.postgresql import (
    PostgreSQLProbeResult,
    PostgreSQLSourceError,
    postgresql_probe_result,
)
from .sources.types.postgresql.postgresql_query import PostgreSQLReadDiagnostics
from .sources.write_readiness import RelationalWriteReadiness
from .storage.advisory import AdvisoryStorage
from .storage.protocols import StateStore
from .storage.sqlite_records import (
    EffectReceipt,
    EffectResolutionDecision,
    SourcePermissionsInspection,
    SourcePermissionsPreview,
    SourceReadMode,
)
from .work_board import DEFAULT_DONE_WINDOW, WorkBoard
from .workspace import LocalWorkspace


class Agent:
    """Persistent identity with one transcript-driven run path."""

    def __init__(self, embedded: EmbeddedAgent) -> None:
        self._embedded = embedded

    @classmethod
    async def list(
        cls,
        *,
        root: str | Path | None = None,
    ) -> tuple[str, ...]:
        """Return valid agent names beneath one admitted Daita root."""

        return await EmbeddedAgent.list(root=root)

    @classmethod
    async def inspect_home(
        cls,
        name: str,
        *,
        root: str | Path | None = None,
    ) -> AgentHomeStatus:
        """Read agent-home revision diagnostics without performing an upgrade."""

        return await EmbeddedAgent.inspect_home(name, root=root)

    @classmethod
    async def delete(
        cls,
        name: str,
        *,
        root: str | Path | None = None,
        keychain: KeychainStore | None = None,
        config: AgentConfig | None = None,
    ) -> None:
        """Permanently delete one inactive agent home and its owned credentials.

        Pass the ``config`` the agent was composed with so credentials of its
        ``source_types`` are removed too.
        """

        await EmbeddedAgent.delete(name, root=root, keychain=keychain, config=config)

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
        """Create an agent; injected model providers remain caller-owned.

        An injected MCP factory retains caller ownership; its created clients
        are owned and closed by the agent. Omit it to use the built-in SDK client.
        ``diagnostics_path`` appends payload-free per-call diagnostics for every
        run origin to one private JSONL file outside any source repository.
        """

        _validate_downloads_directory(downloads_directory)
        _validate_config(config)
        return cls(
            await EmbeddedAgent.create(
                name,
                workspace=workspace,
                hosted=hosted,
                root=root,
                config=config,
                model=model,
                model_profile=model_profile,
                limits=limits,
                clock=clock,
                id_factory=id_factory,
                secret_provider=secret_provider,
                mcp_client_factory=mcp_client_factory,
                mcp_connection_provider=mcp_connection_provider,
                keychain=keychain,
                model_validator=model_validator,
                observer=observer,
                approval_handler=approval_handler,
                downloads_directory=downloads_directory,
                diagnostics_path=diagnostics_path,
            )
        )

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
        """Open an agent; injected model providers remain caller-owned.

        An injected MCP factory retains caller ownership; its created clients
        are owned and closed by the agent. Omit it to use the built-in SDK client.
        ``diagnostics_path`` appends payload-free per-call diagnostics for every
        run origin to one private JSONL file outside any source repository.
        """

        _validate_downloads_directory(downloads_directory)
        _validate_config(config)
        return cls(
            await EmbeddedAgent.open(
                name,
                workspace=workspace,
                hosted=hosted,
                root=root,
                config=config,
                model=model,
                model_profile=model_profile,
                limits=limits,
                clock=clock,
                id_factory=id_factory,
                secret_provider=secret_provider,
                mcp_client_factory=mcp_client_factory,
                mcp_connection_provider=mcp_connection_provider,
                keychain=keychain,
                model_validator=model_validator,
                observer=observer,
                approval_handler=approval_handler,
                downloads_directory=downloads_directory,
                diagnostics_path=diagnostics_path,
            )
        )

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
        """Open an admitted agent with caller-owned storage and execution ownership.

        The caller initializes identity, upgrades/validates storage and fences
        previous writers first. This method recovers state and starts the normal
        runtime. Close the agent successfully before releasing ownership or any
        supplied storage; state, document and byte transports remain borrowed.
        Configuration is supplied for each open. Local files and persisted model
        configuration controls are unavailable; ``home`` raises AgentHomeError.
        """
        _validate_config(config)
        return cls(
            await EmbeddedAgent.from_storage(
                agent_id=agent_id,
                state=state,
                advisory_storage=advisory_storage,
                artifact_storage=artifact_storage,
                config=config,
                model=model,
                model_profile=model_profile,
                limits=limits,
                clock=clock,
                id_factory=id_factory,
                secret_provider=secret_provider,
                mcp_client_factory=mcp_client_factory,
                mcp_connection_provider=mcp_connection_provider,
                keychain=keychain,
                observer=observer,
                approval_handler=approval_handler,
                diagnostics_path=diagnostics_path,
            )
        )

    @property
    def id(self) -> str:
        return self._embedded.identity.id

    @property
    def name(self) -> str:
        return self._embedded.identity.display_name

    @property
    def home(self) -> Path:
        return self._embedded.home

    @property
    def workspace(self) -> LocalWorkspace:
        return self._embedded.workspace

    async def use_workspace(self, workspace: LocalWorkspace) -> None:
        """Work in another folder from now on, without reopening the agent.

        Runs in progress finish in the folder they started in.
        """

        await self._embedded.use_workspace(workspace)

    @property
    def session_source_id(self) -> str | None:
        """The live session folder source's ID, never stored; None when hosted.

        Include it in ``source_scope_ids`` to keep local files in a narrowed run.
        """

        return self._embedded.session_source_id

    @property
    def model_profile(self) -> ModelProfile | None:
        return self._embedded.model_profile

    @property
    def model_route(self) -> ModelRoute | None:
        return self._embedded.model_route

    @property
    def model_reopen_required(self) -> bool:
        """Whether a model change waits until this agent is closed and reopened."""

        return self._embedded.model_reopen_required

    def model_requires_explicit_limits(self, *, provider: str, model: str) -> bool:
        """Return whether onboarding must collect hard token limits."""

        return self._embedded.model_requires_explicit_limits(
            provider=provider,
            model=model,
        )

    async def discover_models(
        self, *, provider: str, base_url: str | None = None, profile: str | None = None
    ) -> tuple[DiscoveredModel, ...]:
        """List the models the account on this computer can choose.

        Results are untrusted display data and never grant a profile.
        """

        return await self._embedded.discover_models(
            provider=provider, base_url=base_url, profile=profile
        )

    async def model_access_warning(
        self,
        *,
        provider: str,
        base_url: str | None = None,
        model: str,
        profile: str | None = None,
    ) -> str | None:
        """Warn when the platform reports no access agreement, or a local server
        runs the model with a small context window, which loads the model.
        """

        return await self._embedded.model_access_warning(
            provider=provider, base_url=base_url, model=model, profile=profile
        )

    async def authenticate_model_subscription(
        self,
        *,
        provider: str,
        on_verification: Callable[[CodexDevicePrompt], None],
        on_progress: Callable[[str], None] | None = None,
    ) -> str:
        """Return an opaque subscription credential for model configuration."""

        return await self._embedded.authenticate_model_subscription(
            provider=provider,
            on_verification=on_verification,
            on_progress=on_progress,
        )

    async def list_model_connections(self) -> tuple[ModelRouteCandidate, ...]:
        """List the saved model connections, one per provider, latest used first."""

        return await self._embedded.list_model_connections()

    async def disconnect_model(self, *, provider: str) -> None:
        """Forget one saved connection and delete its key from the keychain.

        Refused for the model in use: switch to another one first.
        """

        await self._embedded.disconnect_model(provider=provider)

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
    ) -> ModelRoute:
        """Validate and persist one model route, and use it from the next run on.

        Runs in progress finish on the model they started with. An agent opened
        without a model, or with its own ``AgentConfig`` or model, uses the new
        route only after it is closed and reopened.

        Omit the API key or subscription_credential to reuse the provider's saved
        login, at the address it was saved for; supply one to replace it. Omit
        the model to switch to the provider's saved connection as it was last
        used, with its model, limits, address, reasoning level and login.
        reasoning_effort pins a provider-native reasoning level for every run, and
        "default" leaves it to the provider. When omitted, a saved connection keeps
        its level and a newly chosen model uses the provider's default. profile names a local platform
        profile, such as an AWS profile, for providers that use one.
        """

        credential = api_key
        subscription_secret = subscription_credential
        api_key = None
        subscription_credential = None
        try:
            return await self._embedded.configure_model(
                provider=provider,
                model=model,
                api_key=credential,
                subscription_credential=subscription_secret,
                base_url=base_url,
                context_window_tokens=context_window_tokens,
                max_output_tokens=max_output_tokens,
                reasoning_effort=reasoning_effort,
                profile=profile,
            )
        finally:
            credential = None
            subscription_secret = None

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
        """Run one request. ``unattended`` (or opening the agent without an
        approval handler) makes it one-shot: approvals are refused at once.
        ``workspace`` is this run's folder; without it, the agent's own."""

        return await self._embedded.run(
            message,
            conversation_id=conversation_id,
            source_scope_ids=source_scope_ids,
            files_only=files_only,
            caller_principal_id=caller_principal_id,
            unattended=unattended,
            workspace=workspace,
        )

    async def outside_read(
        self,
        tool: str,
        arguments: Mapping[str, object],
        *,
        requester: str,
        conversation_id: str | None = None,
    ) -> tuple[str, tuple[ToolResultBlock, ...]]:
        """Run ``catalog_search``, ``catalog_describe`` or ``data_query`` for an
        outside agent, which does its own thinking; no model is called.

        It is an ordinary one-shot run, so the usual checks and records apply, and
        data above internal sensitivity is withheld. ``names`` describes several
        tables and ``sql`` may hold several statements; each gets its own result.
        ``requester`` names who asked, for the history. Returns the conversation
        ID and the results in order."""

        return await self._embedded.outside_read(
            tool,
            arguments,
            requester=requester,
            conversation_id=conversation_id,
        )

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

        return await self._embedded.learn(
            message,
            conversation_id=conversation_id,
            source_scope_ids=source_scope_ids,
            caller_principal_id=caller_principal_id,
            unattended=unattended,
            workspace=workspace,
        )

    async def transcript(
        self, run_id: str, *, caller_principal_id: str | None = None
    ) -> Transcript:
        return await self._embedded.transcript(
            run_id, caller_principal_id=caller_principal_id
        )

    async def tool_evidence(
        self, run_id: str, *, caller_principal_id: str | None = None
    ) -> tuple[tuple[ToolCall, ToolResultBlock | None], ...]:
        """Return one run's ordered tool calls as they executed, with results.

        This is ``transcript(run_id).tool_pairs`` with each call's run-scoped
        result refs and source/resource handles replaced by the call IDs and
        full IDs they named, which are the arguments approvals, receipts and
        executors saw. ``transcript`` keeps the model's exact call text.
        """

        return await self._embedded.tool_evidence(
            run_id, caller_principal_id=caller_principal_id
        )

    async def list_deliveries(
        self,
        *,
        conversation_id: str | None = None,
        include_acknowledged: bool = False,
        limit: int = 50,
        caller_principal_id: str | None = None,
    ) -> tuple[DeliveryView, ...]:
        """Inspect bounded durable autonomous results for this agent."""

        return await self._embedded.list_deliveries(
            conversation_id=conversation_id,
            include_acknowledged=include_acknowledged,
            limit=limit,
            caller_principal_id=caller_principal_id,
        )

    async def inspect_delivery(
        self,
        delivery_id: str,
        *,
        caller_principal_id: str | None = None,
    ) -> DeliveryInspection | None:
        """Inspect immutable safe facts for one exact logical delivery."""

        return await self._embedded.inspect_delivery(
            delivery_id, caller_principal_id=caller_principal_id
        )

    async def acknowledge_delivery(
        self, delivery_id: str, *, caller_principal_id: str | None = None
    ) -> DeliveryView | None:
        """Idempotently acknowledge one exact delivery."""

        return await self._embedded.acknowledge_delivery(
            delivery_id, caller_principal_id=caller_principal_id
        )

    async def work_board(
        self,
        *,
        done_window: timedelta = DEFAULT_DONE_WINDOW,
        caller_principal_id: str | None = None,
    ) -> WorkBoard:
        """Show live and recent work as Scheduled, Running, Needs you and Done."""

        return await self._embedded.work_board(
            done_window=done_window, caller_principal_id=caller_principal_id
        )

    async def next_wake_at(self) -> datetime | None:
        """Earliest UTC instant at which background work is due, or ``None``.

        Read-only. Lets a host that stops idle processes start this agent again
        only when needed. Covers an active routine's next due slot (pushed back
        to the end of a quota hold), and the lease end of a stale routine claim.
        An instant at or before now means work is due immediately. Catalog
        upkeep and jobs never set it; see ``docs/SCHEDULED_ROUTINES.md``.
        """
        return await self._embedded.next_wake_at()

    def background_status(self) -> tuple[SupervisorStatus, ...]:
        """Return payload-free health of background job and routine execution."""
        return self._embedded.background_status()

    async def conversation_run_page(
        self,
        conversation_id: str,
        *,
        after_turn_index: int = -1,
        limit: int = 100,
        caller_principal_id: str | None = None,
    ) -> tuple[ConversationRun, ...]:
        """Read up to 100 turns; continue after the last returned turn_index."""
        return await self._embedded.conversation_run_page(
            conversation_id,
            after_turn_index=after_turn_index,
            limit=limit,
            caller_principal_id=caller_principal_id,
        )

    async def conversation_runs(
        self,
        conversation_id: str,
        *,
        caller_principal_id: str | None = None,
    ) -> tuple[ConversationRun, ...]:
        return await self._embedded.conversation_runs(
            conversation_id, caller_principal_id=caller_principal_id
        )

    async def conversation_exists(
        self, conversation_id: str, *, caller_principal_id: str | None = None
    ) -> bool:
        """Return whether one conversation ID belongs to this agent."""

        return await self._embedded.conversation_exists(
            conversation_id, caller_principal_id=caller_principal_id
        )

    async def conversation_permissions(
        self, conversation_id: str, *, caller_principal_id: str | None = None
    ) -> tuple[ConversationPermission, ...]:
        """What a person let one conversation, and jobs it starts, do without asking."""

        return await self._embedded.conversation_permissions(
            conversation_id, caller_principal_id=caller_principal_id
        )

    async def revoke_conversation_permission(
        self,
        conversation_id: str,
        permission_id: str,
        *,
        caller_principal_id: str | None = None,
    ) -> bool:
        """Make one of them ask again; False when the conversation does not hold it."""

        return await self._embedded.revoke_conversation_permission(
            conversation_id, permission_id, caller_principal_id=caller_principal_id
        )

    async def list_jobs(
        self,
        *,
        states: frozenset[JobState] = frozenset(),
        limit: int = 50,
    ) -> tuple[Job, ...]:
        return await self._embedded.list_jobs(states=states, limit=limit)

    async def inspect_effect(
        self, receipt_id: str, *, caller_principal_id: str | None = None
    ) -> EffectReceipt | None:
        """Inspect one exact agent-owned external-effect receipt."""
        return await self._embedded.inspect_effect(
            receipt_id, caller_principal_id=caller_principal_id
        )

    async def list_effects(
        self,
        *,
        unresolved_only: bool = False,
        limit: int = 20,
        offset: int = 0,
        caller_principal_id: str | None = None,
    ) -> tuple[EffectReceipt, ...]:
        """Read one bounded page of external-effect evidence."""
        return await self._embedded.list_effects(
            unresolved_only=unresolved_only,
            limit=limit,
            offset=offset,
            caller_principal_id=caller_principal_id,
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
        """Request exact foreground recovery approval without retrying any action."""
        return await self._embedded.resolve_effect(
            receipt_id,
            expected_digest=expected_digest,
            decision=decision,
            note=note,
            evidence_references=evidence_references,
            caller_principal_id=caller_principal_id,
        )

    async def analysis_evidence(
        self, run_id: str, *, caller_principal_id: str | None = None
    ) -> tuple[AnalysisEvidence, ...]:
        """Read host-authenticated computation, child and cleanup evidence for a run."""
        return await self._embedded.analysis_evidence(
            run_id, caller_principal_id=caller_principal_id
        )

    def analysis_runtime(self) -> dict[str, object]:
        """Inspect scientific runtime availability without launching a worker."""
        return self._embedded.analysis_runtime()

    def postgresql_read_diagnostics(self) -> PostgreSQLReadDiagnostics:
        """Read bounded payload-free metrics for the default PostgreSQL backend."""
        return self._embedded.postgresql_read_diagnostics()

    def admission_diagnostics(self) -> CoordinatorDiagnostics:
        """Read bounded, payload-free host counters and the applied capacities."""
        return self._embedded.admission_diagnostics()

    async def analysis_usage(
        self, run_id: str, *, caller_principal_id: str | None = None
    ) -> dict[str, object] | None:
        """Read the bounded host summary used by local frontends."""
        return await self._embedded.analysis_usage(
            run_id, caller_principal_id=caller_principal_id
        )

    async def start_job(
        self,
        objective: str,
        sources: tuple[str, ...] | None = None,
        *,
        conversation_id: str | None = None,
    ) -> Job:
        """Start a background job that keeps going in the host.

        The job plans with a checklist, hands pieces to sub-runs, asks when it
        needs you and delivers its result to the conversation's Inbox (a new
        conversation when none is given). ``sources`` are names or ids.
        """
        return await self._embedded.start_job(
            objective, sources=sources, conversation_id=conversation_id
        )

    async def inspect_job(self, job_id: str) -> Job | None:
        return await self._embedded.inspect_job(job_id)

    async def answer_job(self, job_id: str, text: str) -> Job:
        """Answer a waiting job's question, or raise the limits it stopped at."""
        return await self._embedded.answer_job(job_id, text)

    async def cancel_job(self, job_id: str) -> Job | None:
        return await self._embedded.cancel_job(job_id)

    async def create_routine(
        self,
        intent: RoutineIntent,
        *,
        conversation_id: str | None = None,
        confirmation_handler: ApprovalHandler | None = None,
    ) -> ScheduledRoutine:
        """Save a routine: a title, a prompt and a schedule, optionally named sources.

        Each occurrence runs the agent normally and delivers to the
        conversation's Inbox (a new conversation when none is given). A
        confirmation handler sees the routine before it is saved.
        """
        return await self._embedded.create_routine(
            intent,
            conversation_id=conversation_id,
            confirmation_handler=confirmation_handler,
        )

    async def list_routines(
        self,
        *,
        states: frozenset[RoutineState] = frozenset(),
        limit: int | None = 50,
    ) -> tuple[ScheduledRoutineSummary, ...]:
        """List routines, unfinished ones first; ``limit=None`` returns them all."""

        return await self._embedded.list_routines(states=states, limit=limit)

    async def inspect_routine(
        self, routine_id: str
    ) -> ScheduledRoutineInspection | None:
        return await self._embedded.inspect_routine(routine_id)

    async def update_routine(
        self,
        routine_id: str,
        intent: RoutineIntent,
        *,
        expected_revision: int | None = None,
        confirmation_handler: ApprovalHandler | None = None,
    ) -> ScheduledRoutine:
        """Change a routine; fields the intent omits keep their stored values."""
        return await self._embedded.update_routine(
            routine_id,
            intent,
            expected_revision=expected_revision,
            confirmation_handler=confirmation_handler,
        )

    async def pause_routine(
        self, routine_id: str, *, expected_revision: int
    ) -> ScheduledRoutine:
        return await self._embedded.pause_routine(
            routine_id,
            expected_revision=expected_revision,
        )

    async def resume_routine(
        self, routine_id: str, *, expected_revision: int
    ) -> ScheduledRoutine:
        return await self._embedded.resume_routine(
            routine_id,
            expected_revision=expected_revision,
        )

    async def run_routine_now(
        self, routine_id: str, *, expected_revision: int
    ) -> ScheduledRoutine:
        return await self._embedded.run_routine_now(
            routine_id,
            expected_revision=expected_revision,
        )

    async def disable_routine(
        self, routine_id: str, *, expected_revision: int
    ) -> ScheduledRoutine:
        return await self._embedded.disable_routine(
            routine_id,
            expected_revision=expected_revision,
        )

    async def clear_conversations(self) -> int:
        """Delete transcripts and candidate records, not approved knowledge."""

        return await self._embedded.clear_conversations()

    async def list_artifacts(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        caller_principal_id: str | None = None,
        newest_first: bool = False,
        search: str | None = None,
    ) -> tuple[ArtifactRef, ...]:
        """List a page of stored artifacts, including after history is cleared.

        Local owners can browse the whole home. Hosted callers see only artifacts
        produced under their authenticated principal. Pages use creation order;
        newest_first reverses that order for bounded recent inventory views.
        search keeps the files whose name contains every word in it, in any case.
        """
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 100
        ):
            raise ValueError("artifact list limit must be between 1 and 100")
        if (
            isinstance(offset, bool)
            or not isinstance(offset, int)
            or not 0 <= offset <= MAX_ARTIFACTS_PER_AGENT
        ):
            raise ValueError(
                f"artifact list offset must be between 0 and {MAX_ARTIFACTS_PER_AGENT}"
            )
        if not isinstance(newest_first, bool):
            raise ValueError("artifact newest_first must be a boolean")
        if search is not None and (not isinstance(search, str) or len(search) > 256):
            raise ValueError("artifact search must be text of at most 256 characters")
        return await self._embedded.list_artifacts(
            limit=limit,
            offset=offset,
            caller_principal_id=caller_principal_id,
            newest_first=newest_first,
            search=search,
        )

    async def read_artifact(
        self, artifact_id: str, *, caller_principal_id: str | None = None
    ) -> ArtifactPayload:
        _validate_artifact_id(artifact_id)
        return await self._embedded.read_artifact(
            artifact_id, caller_principal_id=caller_principal_id
        )

    async def delete_artifact(
        self, artifact_id: str, *, caller_principal_id: str | None = None
    ) -> bool:
        """Delete active home bytes; return whether this call first marked deletion.

        Repeated calls finish incomplete cleanup. Historical evidence and copies
        already exported outside this home are retained.
        """
        _validate_artifact_id(artifact_id)
        return await self._embedded.delete_artifact(
            artifact_id, caller_principal_id=caller_principal_id
        )

    async def artifact_computation_evidence(
        self, artifact_id: str, *, caller_principal_id: str | None = None
    ) -> FrozenJsonObject:
        """Inspect retained bounded computation lineage, including after history deletion."""
        _validate_artifact_id(artifact_id)
        return await self._embedded.artifact_computation_evidence(
            artifact_id, caller_principal_id=caller_principal_id
        )

    async def save_artifact(
        self,
        artifact_id: str,
        destination: Path | None = None,
        *,
        filename: str | None = None,
        caller_principal_id: str | None = None,
    ) -> ArtifactDeliveryReceipt:
        _validate_artifact_id(artifact_id)
        if destination is not None and not isinstance(destination, Path):
            raise TypeError("destination must be pathlib.Path or None")
        if filename is not None and (
            not isinstance(filename, str) or not filename or len(filename) > 120
        ):
            raise ValueError("filename must be 1 through 120 characters or None")
        return await self._embedded.save_artifact(
            artifact_id,
            destination,
            filename=filename,
            caller_principal_id=caller_principal_id,
        )

    async def export_destination(self) -> ArtifactDestination:
        return await self._embedded.export_destination()

    async def set_export_destination(self, directory: Path) -> ArtifactDestination:
        if not isinstance(directory, Path):
            raise TypeError("directory must be pathlib.Path")
        return await self._embedded.set_export_destination(directory)

    async def reset_export_destination(self) -> ArtifactDestination:
        return await self._embedded.reset_export_destination()

    async def resolve_source(self, selector: str) -> SourceRegistration:
        """Resolve one active source ID, display name, or display-name alias."""

        return await self._embedded.resolve_source(selector)

    async def read_memory(self) -> str:
        return await self._embedded.read_memory()

    async def set_memory(
        self, text: str, *, sensitivity: ModelSensitivity = ModelSensitivity.RESTRICTED
    ) -> None:
        await self._embedded.set_memory(text, sensitivity=sensitivity)

    async def read_user_profile(self) -> str:
        return await self._embedded.read_user_profile()

    async def set_user_profile(
        self, text: str, *, sensitivity: ModelSensitivity = ModelSensitivity.RESTRICTED
    ) -> None:
        await self._embedded.set_user_profile(text, sensitivity=sensitivity)

    async def list_semantic_annotations(
        self,
        *,
        source_id: str | None = None,
        resource_id: str | None = None,
        kind: SemanticKind | None = None,
        state: SemanticAnnotationState | None = None,
    ) -> tuple[SemanticAnnotationView, ...]:
        return await self._embedded.list_semantic_annotations(
            source_id=source_id,
            resource_id=resource_id,
            kind=kind,
            state=state,
        )

    async def read_semantic_annotation(
        self,
        annotation_id: str,
    ) -> SemanticAnnotationView | None:
        return await self._embedded.read_semantic_annotation(annotation_id)

    async def save_semantic_annotation(
        self,
        annotation: SemanticAnnotation,
        *,
        expected_sha256: str | None = None,
    ) -> bool:
        return await self._embedded.save_semantic_annotation(
            annotation,
            expected_sha256=expected_sha256,
        )

    async def delete_semantic_annotation(
        self,
        annotation_id: str,
        *,
        expected_sha256: str,
    ) -> bool:
        return await self._embedded.delete_semantic_annotation(
            annotation_id,
            expected_sha256=expected_sha256,
        )

    async def list_skills(self) -> tuple[SkillSummary, ...]:
        return await self._embedded.list_skills()

    async def read_skill(self, name: str) -> Skill | None:
        return await self._embedded.read_skill(name)

    async def save_skill(
        self,
        name: str,
        description: str,
        instructions: str,
        *,
        sensitivity: ModelSensitivity = ModelSensitivity.RESTRICTED,
    ) -> bool:
        return await self._embedded.save_skill(
            name, description, instructions, sensitivity=sensitivity
        )

    async def delete_skill(self, name: str) -> bool:
        return await self._embedded.delete_skill(name)

    async def store_mcp_bearer(self, credential: str) -> SecretReference:
        """Store a local MCP bearer credential; return only its secret reference."""
        return await self._embedded.store_mcp_bearer(credential)

    async def delete_mcp_bearer(self, reference: SecretReference) -> None:
        await self._embedded.delete_mcp_bearer(reference)

    async def inspect_mcp_server(
        self,
        *,
        endpoint: str,
        authentication: MCPAuthentication | None = None,
        caller_principal_id: str | None = None,
    ) -> MCPServerInspection:
        return await self._embedded.inspect_mcp_server(
            endpoint=endpoint,
            authentication=authentication,
            caller_principal_id=caller_principal_id,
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
        """Admit exact locally classified tools; actions default to per-call approval.

        Remote metadata never supplies authority. Every action asks a person
        at the time; runs that cannot ask (one-shot runs, a routine's sub-runs,
        runs with no approval handler) refuse it.
        """
        return await self._embedded.attach_mcp_server(
            endpoint=endpoint,
            selections=selections,
            authentication=authentication,
            maximum_outbound_sensitivity=maximum_outbound_sensitivity,
            local_label=local_label,
            binding_id=binding_id,
            caller_principal_id=caller_principal_id,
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
        """Edit local hints without changing the execution admission revision."""
        return await self._embedded.update_mcp_discovery(
            binding_id,
            summary=summary,
            when_to_use=when_to_use,
            keywords=keywords,
            caller_principal_id=caller_principal_id,
        )

    async def update_source_discovery(
        self,
        source_id: str,
        *,
        summary: str,
        when_to_use: str,
        keywords: tuple[str, ...] = (),
    ) -> SourceRegistration:
        return await self._embedded.update_source_discovery(
            source_id, summary=summary, when_to_use=when_to_use, keywords=keywords
        )

    async def list_mcp_servers(
        self, *, caller_principal_id: str | None = None
    ) -> tuple[MCPBindingStatus, ...]:
        return await self._embedded.list_mcp_servers(
            caller_principal_id=caller_principal_id
        )

    async def refresh_mcp_server(
        self, binding_id: str, *, caller_principal_id: str | None = None
    ) -> MCPBindingStatus:
        return await self._embedded.refresh_mcp_server(
            binding_id, caller_principal_id=caller_principal_id
        )

    async def revoke_mcp_server(
        self, binding_id: str, *, caller_principal_id: str | None = None
    ) -> MCPBindingStatus:
        return await self._embedded.revoke_mcp_server(
            binding_id, caller_principal_id=caller_principal_id
        )

    async def attach(self, source: ResourceSource) -> SourceRegistration:
        return await self._embedded.attach(source)

    async def edit_source(
        self,
        source_id: str,
        source: ResourceSource,
        *,
        confirmation_handler: SourceEditConfirmationHandler,
    ) -> SourceEditResult | None:
        """Validate, review, and atomically edit one active source connection."""

        return await self._embedded.edit_source(
            source_id,
            source,
            confirmation_handler=confirmation_handler,
        )

    async def store_source_credential(
        self, adapter_id: str, secret: str
    ) -> SecretReference:
        """Store a source secret in the keychain; detaching the source deletes it."""

        return await self._embedded.store_source_credential(adapter_id, secret)

    async def delete_source_credential(
        self, adapter_id: str, reference: SecretReference
    ) -> None:
        await self._embedded.delete_source_credential(adapter_id, reference)

    async def connect_source(
        self,
        adapter_id: str,
        settings: Mapping[str, object],
        *,
        credential: SecretReference | None = None,
        name: str | None = None,
    ) -> SourceRegistration:
        """Attach one source of any type from the settings its connect form takes.

        A credential is a reference, never a setting: store a secret first with
        ``store_source_credential``.
        """

        return await self._embedded.connect_source(
            adapter_id, settings, credential=credential, name=name
        )

    async def test_source(
        self,
        adapter_id: str,
        settings: Mapping[str, object],
        *,
        credential: SecretReference | None = None,
    ) -> SourceTestResult:
        """Check a source is reachable and list the choices it offers; stores nothing."""

        return await self._embedded.test_source(
            adapter_id, settings, credential=credential
        )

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
        """Review and edit one source from new settings; no credential keeps its own."""

        return await self._embedded.edit_source_settings(
            source_id,
            adapter_id,
            settings,
            confirmation_handler=confirmation_handler,
            credential=credential,
            name=name,
        )

    async def replace_source_credential(
        self,
        source_id: str,
        credential: SecretReference,
        *,
        confirmation_handler: SourceEditConfirmationHandler,
    ) -> SourceEditResult | None:
        """Review and give one source a new credential, keeping its settings."""

        return await self._embedded.replace_source_credential(
            source_id, credential, confirmation_handler=confirmation_handler
        )

    # Per-type wrappers over the generic source API, kept for existing callers.

    async def attach_sqlite(
        self,
        path: str | Path,
        *,
        name: str | None = None,
    ) -> SourceRegistration:
        return await self.connect_source(
            "sqlite", {"path": os.path.abspath(path)}, name=name
        )

    async def edit_sqlite_source(
        self,
        source_id: str,
        path: str | Path,
        *,
        confirmation_handler: SourceEditConfirmationHandler,
        name: str | None = None,
    ) -> SourceEditResult | None:
        return await self.edit_source_settings(
            source_id,
            "sqlite",
            {"path": os.path.abspath(path)},
            confirmation_handler=confirmation_handler,
            name=name,
        )

    async def store_postgresql_password(self, password: str) -> SecretReference:
        return await self.store_source_credential("postgresql", password)

    async def delete_postgresql_password(
        self,
        reference: SecretReference,
    ) -> None:
        await self.delete_source_credential("postgresql", reference)

    async def probe_postgresql(
        self,
        *,
        host: str,
        database: str,
        username: str,
        credential: SecretReference,
        port: int = 5432,
        ssl_mode: str = "require",
        public_network_only: bool = False,
    ) -> PostgreSQLProbeResult:
        result = await self.test_source(
            "postgresql",
            {
                "host": host,
                "port": port,
                "database": database,
                "username": username,
                "ssl_mode": ssl_mode,
                "public_network_only": public_network_only,
            },
            credential=credential,
        )
        return postgresql_probe_result(result)

    async def attach_postgresql(
        self,
        *,
        host: str,
        database: str,
        username: str,
        credential: SecretReference,
        schemas: tuple[str, ...],
        port: int = 5432,
        ssl_mode: str = "require",
        public_network_only: bool = False,
        name: str | None = None,
    ) -> SourceRegistration:
        """Attach PostgreSQL with all reads and zero exact update scopes."""

        return await self.connect_source(
            "postgresql",
            {
                "host": host,
                "port": port,
                "database": database,
                "username": username,
                "schemas": _as_tuple(schemas),
                "ssl_mode": ssl_mode,
                "public_network_only": public_network_only,
            },
            credential=credential,
            name=name,
        )

    async def edit_postgresql_source(
        self,
        source_id: str,
        *,
        host: str,
        database: str,
        username: str,
        credential: SecretReference,
        schemas: tuple[str, ...],
        confirmation_handler: SourceEditConfirmationHandler,
        port: int = 5432,
        ssl_mode: str = "require",
        public_network_only: bool = False,
        name: str | None = None,
    ) -> SourceEditResult | None:
        """Edit PostgreSQL with a reviewed atomic connection handoff."""

        return await self.edit_source_settings(
            source_id,
            "postgresql",
            {
                "host": host,
                "port": port,
                "database": database,
                "username": username,
                "schemas": _as_tuple(schemas),
                "ssl_mode": ssl_mode,
                "public_network_only": public_network_only,
            },
            confirmation_handler=confirmation_handler,
            credential=credential,
            name=name,
        )

    async def inspect_source_permissions(
        self,
        source_id: str,
    ) -> SourcePermissionsInspection:
        """Return exact scopes and safe complete-catalog permission choices."""

        if not isinstance(source_id, str) or not source_id:
            raise ValueError("source_id must be a non-empty string")
        return await self._embedded.inspect_source_permissions(source_id)

    async def preview_source_permissions(
        self,
        *,
        source_id: str,
        read_mode: SourceReadMode | str,
        read_resource_ids: tuple[str, ...],
        relational_write_scopes: Mapping[str, Mapping[str, object]],
    ) -> SourcePermissionsPreview:
        """Preview one exact final scope state without changing durable state."""

        if not isinstance(source_id, str) or not source_id:
            raise ValueError("source_id must be a non-empty string")
        if isinstance(read_mode, str):
            try:
                read_mode = SourceReadMode(read_mode)
            except ValueError:
                raise ValueError("read_mode must be all, selected, or none") from None
        if not isinstance(read_mode, SourceReadMode):
            raise TypeError("read_mode must be SourceReadMode or string")
        if not isinstance(read_resource_ids, tuple) or any(
            not isinstance(resource_id, str) or not resource_id
            for resource_id in read_resource_ids
        ):
            raise TypeError("read_resource_ids must be a tuple of non-empty strings")
        if not isinstance(relational_write_scopes, Mapping):
            raise TypeError("relational_write_scopes must be a mapping")
        if any(
            not isinstance(table, str) or not isinstance(value, Mapping)
            for table, value in relational_write_scopes.items()
        ):
            raise TypeError(
                "relational_write_scopes must map full table names to explicit write constraints"
            )
        return await self._embedded.preview_source_permissions(
            source_id=source_id,
            read_mode=read_mode,
            read_resource_ids=read_resource_ids,
            relational_write_scopes=relational_write_scopes,
        )

    async def apply_source_permissions(
        self,
        *,
        source_id: str,
        confirmation_fingerprint: str,
    ) -> SourcePermissionsInspection:
        """Apply one exact confirmed preview after locked current-state checks."""

        if not isinstance(source_id, str) or not source_id:
            raise ValueError("source_id must be a non-empty string")
        if not isinstance(confirmation_fingerprint, str) or not (
            confirmation_fingerprint.startswith("sha256:")
            and len(confirmation_fingerprint) == 71
        ):
            raise ValueError("confirmation_fingerprint must be a sha256 fingerprint")
        return await self._embedded.apply_source_permissions(
            source_id=source_id,
            confirmation_fingerprint=confirmation_fingerprint,
        )

    async def relational_write_readiness(
        self, source_id: str, table: str
    ) -> RelationalWriteReadiness:
        """Return bounded non-mutating readiness for one table's write scope."""

        if not isinstance(source_id, str) or not source_id:
            raise ValueError("source_id must be a non-empty string")
        if not isinstance(table, str) or not table:
            raise ValueError("table must be a non-empty string")
        return await self._embedded.relational_write_readiness(source_id, table)

    async def detach(self, source_id: str) -> SourceRegistration:
        return await self._embedded.detach(source_id)

    async def refresh_source(self, source_id: str) -> SourceRegistration:
        """Refresh one registered source through its persisted admitted config."""

        return await self._embedded.refresh_source(source_id)

    async def catalog_status(
        self, source_id: str, *, check: bool = False
    ) -> CatalogStatus:
        """How current one source's catalog is; ``check`` also asks for a look now."""

        return await self._embedded.catalog_status(source_id, check=check)

    async def catalog_changes(
        self, source_id: str, *, limit: int = 50
    ) -> tuple[CatalogChange, ...]:
        """The latest recorded catalog changes of one source, newest first."""

        return await self._embedded.catalog_changes(source_id, limit=limit)

    async def set_keep_current(
        self, source_id: str, keep_current: bool
    ) -> CatalogStatus:
        """Turn automatic catalog upkeep on or off for one source."""

        return await self._embedded.set_keep_current(source_id, keep_current)

    async def check_source(self, source_id: str) -> SourceHealth:
        """Check the live source: reachability, role and whether it is read-only.

        An unreachable source is an unhealthy result with an error code; only an
        unknown or detached source raises ``ValueError``.
        """

        return await self._embedded.check_source(source_id)

    async def check_link(
        self,
        from_source_id: str,
        from_table: str,
        from_columns: tuple[str, ...],
        to_source_id: str,
        to_table: str,
        to_columns: tuple[str, ...],
    ) -> LinkCheck:
        """Read two columns from their live sources and report how well they join.

        ``match_rate`` is the share of distinct ``from`` keys found on the ``to``
        side. It is ``partial`` when a read hit its bound: the ``from`` side is
        then a sample, and matches can be under-counted. An unreachable source,
        an unknown table or a refused read is a result with an error code; only
        an unknown or detached source raises ``ValueError``.
        """

        return await self._embedded.check_link(
            from_source_id, from_table, from_columns, to_source_id, to_table, to_columns
        )

    async def check_catalog_link(self, link_id: str) -> LinkCheck:
        """Check a declared catalog link the way ``check_link`` checks two columns.

        An unknown link id raises ``ValueError``; a link whose endpoints cannot
        be named or are stale is a result with an error code.
        """

        return await self._embedded.check_catalog_link(link_id)

    async def list_sources(self) -> tuple[SourceRegistration, ...]:
        return await self._embedded.list_sources()

    async def unavailable_sources(self) -> tuple[SourceRegistration, ...]:
        """Active sources whose type is not registered; they get no tools."""

        return await self._embedded.unavailable_sources()

    async def list_catalog_resources(
        self, *, source_id: str | None = None
    ) -> tuple[CatalogResource, ...]:
        return await self._embedded.list_catalog_resources(source_id=source_id)

    async def catalog_summary(self) -> CatalogSummary:
        """Return compact facts from active current committed catalog snapshots."""

        return await self._embedded.catalog_summary()

    async def catalog_preview(
        self,
        *,
        limit: int = 12,
    ) -> tuple[CatalogResource, ...]:
        """Return a bounded deterministic preview of current catalog resources."""

        return await self._embedded.catalog_preview(limit=limit)

    async def search_catalog(
        self, request: CatalogSearchRequest
    ) -> CatalogSearchResult:
        return await self._embedded.search_catalog(request)

    async def inspect_catalog_resource(self, resource_id: str) -> FrozenJsonObject:
        return await self._embedded.inspect_catalog_resource(resource_id)

    async def declare_catalog_link(
        self,
        from_resource_id: str,
        to_resource_id: str,
        field_pairs: tuple[tuple[str, str], ...],
        *,
        note: str | None = None,
    ) -> CatalogLink:
        """Declare that fields of one resource reference fields of another.

        Each pair is ``(from_field, to_field)``. The resources may be in
        different sources. Both endpoints and every field must exist in the
        current catalog; catalog traversal and join selection then follow
        the link while it stays current.
        """

        if (
            not isinstance(field_pairs, tuple)
            or not field_pairs
            or any(
                not isinstance(pair, tuple)
                or len(pair) != 2
                or not all(isinstance(name, str) for name in pair)
                for pair in field_pairs
            )
        ):
            raise TypeError("field_pairs must be a non-empty tuple of (from, to) names")
        return await self._embedded.declare_catalog_link(
            from_resource_id,
            to_resource_id,
            field_pairs,
            note=note,
        )

    async def remove_catalog_link(self, link_id: str) -> bool:
        return await self._embedded.remove_catalog_link(link_id)

    async def list_catalog_links(self) -> tuple[CatalogLinkStatus, ...]:
        """Return every declared link, current or stale with its reason."""

        return await self._embedded.list_catalog_links()

    async def close(self) -> None:
        await self._embedded.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()


def _validate_artifact_id(value: str) -> None:
    if (
        not isinstance(value, str)
        or re.fullmatch(r"artifact-[0-9a-f]{32}", value) is None
    ):
        raise ValueError("artifact_id must use artifact-<32 lowercase hex>")


def _validate_downloads_directory(value: Path | None) -> None:
    if value is not None and not isinstance(value, Path):
        raise TypeError("downloads_directory must be pathlib.Path or None")


def _validate_config(config: AgentConfig | None) -> None:
    if config is not None:
        if not isinstance(config, AgentConfig):
            raise TypeError("config must be AgentConfig or None")
        config.__post_init__()


def _as_tuple(value: object) -> object:
    # A list setting crosses the host socket as a tuple; text stays text, so
    # the form refuses it rather than splitting it into characters.
    return tuple(value) if isinstance(value, tuple | list) else value


__all__ = [
    "Agent",
    "AgentAlreadyExistsError",
    "AgentHomeError",
    "AgentIdentityMismatchError",
    "AgentModelConfigurationError",
    "AgentNameError",
    "AgentNotConfiguredError",
    "AgentNotFoundError",
    "CatalogSummary",
    "DeliveryView",
    "HostActiveError",
    "Job",
    "JobState",
    "PostgreSQLProbeResult",
    "PostgreSQLSourceError",
    "SourceRefreshError",
]
