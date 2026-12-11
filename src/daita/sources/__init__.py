"""Source types: records, protocols, the type registry and the built-in types.

Each built-in type lives in its own package under ``types/``. This module never
imports a type package, so importing it loads no database driver. The request
and result types the backend protocols name belong to the data domain; they are
reachable here by name and imported on first use.
"""

from importlib import import_module
from typing import Any

# Import order is intentional: the shared records initialize catalog models before
# the protocols and registry that use them, avoiding a package-init cycle.
# isort: off
from .models import (
    DiscoveryRequest,
    LinkCheck,
    ResourceRef,
    ResourceSnapshot,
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
from .registry import (
    SourceBackendContext,
    SourceChoice,
    SourceConnectForm,
    SourceErrors,
    SourceFieldKind,
    SourceFormField,
    SourceFreshness,
    SourceOperation,
    SourceRequirements,
    SourceTestResult,
    SourceType,
    SourceTypeRegistry,
    UnknownSourceTypeError,
)
from .backends import (
    OPERATION_BACKENDS,
    ExactTabularExportBackend,
    FetchBackend,
    FileSearchBackend,
    LiveLookup,
    PathPatternReadBackend,
    RelationalWriteBackend,
    SourceBackend,
    SqlReadBackend,
    TabularReadBackend,
    TextReadBackend,
    WriteDescriber,
)

# isort: on

_DOMAIN_TYPES = {
    "BoundedResultProjection": "daita.domains.data.results",
    "CheckedRead": "daita.domains.data.sql.contracts",
    "ExactTabularExportResult": "daita.domains.data.export_capabilities",
    "FileSearchRequest": "daita.domains.data.source_files",
    "PathPatternQueryRequest": "daita.domains.data.source_files",
    "ReadTabularRequest": "daita.domains.data.capabilities",
    "SourceFileResult": "daita.domains.data.source_files",
    "SqlDialect": "daita.sources.dialects",
    "SqlReadResult": "daita.domains.data.capabilities",
    "TabularFilter": "daita.domains.data.capabilities",
    "TextReadRequest": "daita.domains.data.source_files",
    "VerifiedEffect": "daita.domains.data.capabilities",
    "WriteFacts": "daita.domains.data.sql.contracts",
    "WritePreview": "daita.domains.data.sql.contracts",
}


def __getattr__(name: str) -> Any:
    module = _DOMAIN_TYPES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module), name)


__all__ = [
    "OPERATION_BACKENDS",
    "BoundedResultProjection",
    "ChangeProbeBackend",
    "CheckedRead",
    "ExactTabularExportBackend",
    "ExactTabularExportResult",
    "FetchBackend",
    "FileSearchBackend",
    "FileSearchRequest",
    "LiveLookup",
    "PathPatternQueryRequest",
    "PathPatternReadBackend",
    "ReadTabularRequest",
    "RelationalWriteBackend",
    "SourceBackend",
    "SourceFileResult",
    "SqlDialect",
    "SqlReadBackend",
    "SqlReadResult",
    "TabularFilter",
    "TabularReadBackend",
    "TextReadBackend",
    "TextReadRequest",
    "VerifiedEffect",
    "WriteDescriber",
    "WriteFacts",
    "WritePreview",
    "DiscoveryRequest",
    "LinkCheck",
    "ResourceAdapter",
    "ResourceAdapterError",
    "ResourceNotFoundError",
    "ResourceRef",
    "ResourceSnapshot",
    "ResourceSource",
    "SourceBackendContext",
    "SourceChoice",
    "SourceClosedError",
    "SourceConnectForm",
    "SourceErrors",
    "SourceFieldKind",
    "SourceFormField",
    "SourceFreshness",
    "SourceHealth",
    "SourceOperation",
    "SourceProbe",
    "SourceRegistration",
    "SourceRequirements",
    "SourceStore",
    "SourceTestResult",
    "SourceType",
    "SourceTypeRegistry",
    "StaleResourceError",
    "UnknownSourceTypeError",
    "source_registration_id",
]
