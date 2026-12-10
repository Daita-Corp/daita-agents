"""Export MCP and local workspace adapters.

Source types moved to ``daita.sources``; their old names here are aliases.
"""

from importlib import import_module
from typing import Any

# Import order is intentional: the source records initialize catalog models before
# MCP imports the capability registry, avoiding a package-init cycle.
# isort: off
from .. import sources as _sources  # noqa: F401
from .mcp import (
    MCP_SUPPORTED_PROTOCOL_VERSIONS,
    MCPAdmissionError,
    MCPAuthentication,
    MCPAuthenticationMode,
    MCPBindingState,
    MCPBindingStatus,
    MCPCompletionSemantics,
    MCPConnectionProvider,
    MCPError,
    MCPInspectedTool,
    MCPServerBinding,
    MCPServerInspection,
    MCPToolBinding,
    MCPToolSelection,
)

# isort: on

# Old names for source records and types, resolved on first use so this package
# never imports a source type (the types import local workspace modules here).
_SOURCE_ALIASES = {
    "DiscoveryRequest": "daita.sources.models",
    "ResourceRef": "daita.sources.models",
    "ResourceSnapshot": "daita.sources.models",
    "LinkCheck": "daita.sources.models",
    "SourceHealth": "daita.sources.models",
    "SourceProbe": "daita.sources.models",
    "SourceRegistration": "daita.sources.models",
    "source_registration_id": "daita.sources.models",
    "ChangeProbeBackend": "daita.sources.protocols",
    "ResourceAdapter": "daita.sources.protocols",
    "ResourceAdapterError": "daita.sources.protocols",
    "ResourceNotFoundError": "daita.sources.protocols",
    "ResourceSource": "daita.sources.protocols",
    "SourceClosedError": "daita.sources.protocols",
    "SourceStore": "daita.sources.protocols",
    "StaleResourceError": "daita.sources.protocols",
    "FolderSource": "daita.sources.types.folder.folder",
    "HttpAuth": "daita.sources.types.http.http",
    "HttpFetchLimits": "daita.sources.types.http.http",
    "HttpSource": "daita.sources.types.http.http",
    "SQLiteResourceAdapter": "daita.sources.types.sqlite.sqlite",
    "SQLiteSource": "daita.sources.types.sqlite.sqlite",
    "SQLiteSourceError": "daita.sources.types.sqlite.sqlite",
    "SQLiteQueryBackend": "daita.sources.types.sqlite.sqlite_query",
    "SQLiteQueryError": "daita.sources.types.sqlite.sqlite_query",
    "PostgreSQLProbeResult": "daita.sources.types.postgresql.postgresql",
    "PostgreSQLProbeSchema": "daita.sources.types.postgresql.postgresql",
    "PostgreSQLResourceAdapter": "daita.sources.types.postgresql.postgresql",
    "PostgreSQLSource": "daita.sources.types.postgresql.postgresql",
    "PostgreSQLSourceError": "daita.sources.types.postgresql.postgresql",
    "PostgreSQLQueryBackend": "daita.sources.types.postgresql.postgresql_query",
    "PostgreSQLQueryError": "daita.sources.types.postgresql.postgresql_query",
}


def __getattr__(name: str) -> Any:
    module = _SOURCE_ALIASES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module), name)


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
