"""The SQLite source type's declaration."""

from __future__ import annotations

from collections.abc import Mapping

from ...backends import SourceBackend
from ...dialects import SQLITE
from ...registry import (
    SourceBackendContext,
    SourceErrors,
    SourceFreshness,
    SourceOperation,
    SourceType,
)
from .sqlite import sqlite_source_from_registration


def _backends(context: SourceBackendContext) -> Mapping[SourceOperation, SourceBackend]:
    from .sqlite_query import SQLiteQueryBackend

    backend = SQLiteQueryBackend(context.store)
    return {
        SourceOperation.SQL_READ: backend,
        SourceOperation.TABULAR_EXPORT: backend,
        SourceOperation.LIVE_LOOKUP: backend,
        SourceOperation.CHANGE_PROBE: backend,
    }


SOURCE_TYPE = SourceType(
    adapter_id="sqlite",
    label="SQLite",
    from_registration=sqlite_source_from_registration,
    dialect=SQLITE,
    operations=frozenset(
        {
            SourceOperation.SQL_READ,
            SourceOperation.TABULAR_EXPORT,
            SourceOperation.LIVE_LOOKUP,
            SourceOperation.CHANGE_PROBE,
        }
    ),
    create_backends=_backends,
    freshness=SourceFreshness(5.0, 300.0, 86_400.0),
    errors=SourceErrors(
        guidance={
            "sqlite_open_failed": (
                "The saved SQLite source could not be opened read-only. "
                "Check that it is a valid SQLite database, then retry."
            ),
            "sqlite_path_invalid": (
                "The saved SQLite file is unavailable or its path is no longer "
                "safe. Check that the source is available at its original path, "
                "then retry."
            ),
        },
        time_limits=frozenset({"sqlite_query_timeout"}),
    ),
)
