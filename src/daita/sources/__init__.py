"""Source types: records, protocols, the type registry and the built-in types.

Each built-in type lives in its own package under ``types/``. This module never
imports a type package, so importing it loads no database driver.
"""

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
    SourceConnectForm,
    SourceFreshness,
    SourceOperation,
    SourceType,
    SourceTypeRegistry,
    UnknownSourceTypeError,
)

# isort: on

__all__ = [
    "ChangeProbeBackend",
    "DiscoveryRequest",
    "LinkCheck",
    "ResourceAdapter",
    "ResourceAdapterError",
    "ResourceNotFoundError",
    "ResourceRef",
    "ResourceSnapshot",
    "ResourceSource",
    "SourceBackendContext",
    "SourceClosedError",
    "SourceConnectForm",
    "SourceFreshness",
    "SourceHealth",
    "SourceOperation",
    "SourceProbe",
    "SourceRegistration",
    "SourceStore",
    "SourceType",
    "SourceTypeRegistry",
    "StaleResourceError",
    "UnknownSourceTypeError",
    "source_registration_id",
]
