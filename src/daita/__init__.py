"""Export the public APIs for configuring and running a Daita agent."""

from importlib import import_module
from typing import TYPE_CHECKING

from ._version import __version__

if TYPE_CHECKING:
    from ._exports import *


def __getattr__(name: str) -> object:
    """Load the public names on first use.

    Together they take over half a second, which a command that only asks the
    running host (``outside.py``) must not wait for.
    """

    if name in __all__:
        return getattr(import_module("._exports", __name__), name)
    if not name.startswith("_"):
        try:
            return import_module(f".{name}", __name__)
        except ModuleNotFoundError:
            pass
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "EffectReceipt",
    "EffectResolution",
    "EffectResolutionDecision",
    "EffectOutcome",
    "EffectEvidenceBasis",
    "Agent",
    "connect",
    "AgentConfig",
    "SourceBackendContext",
    "SourceOperation",
    "SourceType",
    "SourceTypeRegistry",
    "HostCapacityLimits",
    "MySQLReadLimits",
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
    "AlwaysAllow",
    "ApprovalDecision",
    "ApprovalHandler",
    "ApprovalRequest",
    "SecretApproval",
    "AmbiguousTimePolicy",
    "Becomes",
    "CalendarDaySelector",
    "CalendarSchedule",
    "ConversationPermission",
    "ConversationRun",
    "CatalogSummary",
    "LocalFileAccess",
    "LocalWorkspace",
    "ConversationInboxTarget",
    "Delivery",
    "DeliveryInspection",
    "DeliveryState",
    "DeliverySubjectKind",
    "DeliveryView",
    "DistributionPlan",
    "DistributionTargetBinding",
    "EventSchedule",
    "IntervalSchedule",
    "ChecklistItem",
    "ChecklistStatus",
    "Delegation",
    "DelegationState",
    "Job",
    "JobState",
    "LoopExit",
    "LoopExitKind",
    "LoopLimits",
    "TOOLBOX_DEFINITIONS",
    "ToolboxDefinition",
    "ToolboxId",
    "ToolLoadMode",
    "ToolPresentation",
    "ToolTextTrust",
    "MCPAdmissionError",
    "MCPAuthentication",
    "MCPAuthenticationMode",
    "MCPBindingState",
    "MCPBindingStatus",
    "MCPConnectionProvider",
    "MCPError",
    "MCPInspectedTool",
    "MCPServerBinding",
    "MCPServerInspection",
    "MCPToolBinding",
    "MCPToolSelection",
    "MCPCompletionSemantics",
    "ModelRoute",
    "ModelRouteCandidate",
    "NewItems",
    "NonexistentTimePolicy",
    "OnceSchedule",
    "OutcomeConclusionKind",
    "OutcomeArtifactReference",
    "OutcomeContract",
    "EffectRequirement",
    "OutcomeReference",
    "OutcomeState",
    "PostgreSQLSource",
    "RelationalWriteReadiness",
    "RetryPolicy",
    "RoutineEvent",
    "RoutineIntent",
    "RoutineState",
    "ResourceRevisionBinding",
    "FolderSource",
    "HttpAuth",
    "HttpSource",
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
    "RelationalWriteScope",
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
]
