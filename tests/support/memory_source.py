"""The kit's in-memory source type with one table, ``regions``, and no SQL.

It stands in for third-party source types in tests.
"""

from __future__ import annotations

from daita.security import SecretProvider
from daita.sources.models import SourceRegistration
from daita.sources.testing import (
    CONTRACT_NOW,
    MEMORY_ADAPTER_ID,
    MemorySource as _MemorySource,
    MemoryTable,
    memory_source_type,
)

MEMORY_NOW = CONTRACT_NOW

REGION_ROWS = (
    {"region": "north", "revenue": 15},
    {"region": "south", "revenue": 7},
    {"region": "east", "revenue": 15},
    {"region": "west", "revenue": 3},
)
_REGIONS = (
    MemoryTable("regions", (("region", "text"), ("revenue", "integer")), REGION_ROWS),
)

MEMORY_TYPE = memory_source_type(_REGIONS, label="In-memory table")


def MemorySource(name: str, credential_ref: str | None = None) -> _MemorySource:
    """A source of the one regions table."""

    return _MemorySource(name, _REGIONS, credential_ref)


def memory_from_registration(
    registration: SourceRegistration, *, secret_provider: SecretProvider
) -> _MemorySource:
    return MEMORY_TYPE.from_registration(  # type: ignore[return-value]
        registration, secret_provider=secret_provider
    )


__all__ = [
    "MEMORY_ADAPTER_ID",
    "MEMORY_NOW",
    "MEMORY_TYPE",
    "REGION_ROWS",
    "MemorySource",
    "memory_from_registration",
]
