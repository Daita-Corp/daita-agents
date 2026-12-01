"""Export source adapter contracts, records, and built-in implementations."""

# Import order is intentional: the shared records initialize catalog models before
# source modules import the capability registry, avoiding a package-init cycle.
# isort: off
from .models import (
    DiscoveryRequest,
    ResourceRef,
    ResourceSnapshot,
    LinkCheck,
    SourceHealth,
    SourceProbe,
    SourceRegistration,
    source_registration_id,
)
from .protocols import (
    ChangeProbeBackend,
    ResourceAdapter,
    ResourceAdapterError,
    ResourceNotFoundError,
    ResourceSource,
    SourceClosedError,
    SourceStore,
    StaleResourceError,
)
from .mcp import (
    MCPAdmissionError,
    MCPAuthentication,
    MCPAuthenticationMode,
    MCPBindingState,
    MCPBindingStatus,
    MCPConnectionProvider,
    MCPError,
    MCPInspectedTool,
    MCPServerBinding,
    MCPServerInspection,
    MCPToolBinding,
    MCPToolSelection,
    MCPCompletionSemantics,
    MCP_SUPPORTED_PROTOCOL_VERSIONS,
)
from .folder import FolderSource
from .http import HttpAuth, HttpFetchLimits, HttpSource
from .sqlite import SQLiteResourceAdapter, SQLiteSource, SQLiteSourceError
from .sqlite_query import SQLiteQueryBackend, SQLiteQueryError
from .postgresql import (
    PostgreSQLProbeResult,
    PostgreSQLProbeSchema,
    PostgreSQLResourceAdapter,
    PostgreSQLSource,
    PostgreSQLSourceError,
)
from .postgresql_query import PostgreSQLQueryBackend, PostgreSQLQueryError

# isort: on

__all__ = [
    "ChangeProbeBackend",
    "DiscoveryRequest",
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
    "MCP_SUPPORTED_PROTOCOL_VERSIONS",
    "ResourceAdapter",
    "ResourceAdapterError",
    "ResourceNotFoundError",
    "ResourceSource",
    "ResourceRef",
    "ResourceSnapshot",
    "PostgreSQLResourceAdapter",
    "PostgreSQLProbeResult",
    "PostgreSQLProbeSchema",
    "PostgreSQLQueryBackend",
    "PostgreSQLQueryError",
    "PostgreSQLSource",
    "PostgreSQLSourceError",
    "SQLiteQueryBackend",
    "SQLiteQueryError",
    "SQLiteResourceAdapter",
    "FolderSource",
    "HttpAuth",
    "HttpFetchLimits",
    "HttpSource",
    "SQLiteSource",
    "SQLiteSourceError",
    "SourceClosedError",
    "LinkCheck",
    "SourceHealth",
    "SourceProbe",
    "SourceRegistration",
    "SourceStore",
    "StaleResourceError",
    "source_registration_id",
]
