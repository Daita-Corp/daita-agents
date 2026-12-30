"""The SQLite source type's declaration."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from ....security import SecretProvider, SecretReference
from ...backends import SourceBackend
from ...dialects import SQLITE
from ...registry import (
    SourceBackendContext,
    SourceConnectForm,
    SourceErrors,
    SourceFieldKind,
    SourceFormField,
    SourceFreshness,
    SourceOperation,
    SourceTestResult,
    SourceType,
)
from .sqlite import (
    SQLiteSource,
    SQLiteSourceError,
    _open_read_only,
    _safe_source_path,
    sqlite_source_from_registration,
)


def _backends(context: SourceBackendContext) -> Mapping[SourceOperation, SourceBackend]:
    from .sqlite_query import SQLiteQueryBackend
    from .sqlite_write import SQLiteWriteBackend

    backend = SQLiteQueryBackend(context.store)
    return {
        SourceOperation.SQL_READ: backend,
        SourceOperation.TABULAR_EXPORT: backend,
        SourceOperation.LIVE_LOOKUP: backend,
        SourceOperation.CHANGE_PROBE: backend,
        SourceOperation.RELATIONAL_WRITE: SQLiteWriteBackend(
            context.store, agent_home=context.home, clock=context.clock
        ),
    }


def _connect(
    settings: Mapping[str, object],
    name: str | None,
    credential: SecretReference | None,
    secrets: SecretProvider,
) -> SQLiteSource:
    del credential, secrets
    return SQLiteSource(path=cast(str | Path, settings["path"]), name=name)


def _open_and_close(path: Path) -> None:
    _open_read_only(path).close()


async def _test(
    settings: Mapping[str, object],
    credential: SecretReference | None,
    secrets: SecretProvider,
) -> SourceTestResult:
    """Open the file read-only, as attaching it would."""

    del credential, secrets
    path = _safe_source_path(cast(str | Path, settings["path"]))
    try:
        await asyncio.to_thread(_open_and_close, path)
    except sqlite3.Error:
        raise SQLiteSourceError(
            "sqlite_open_failed",
            "SQLite source could not be opened as a read-only database.",
        ) from None
    return SourceTestResult()


CONNECT_FORM = SourceConnectForm(
    settings={"path": {"type": "string", "minLength": 1, "maxLength": 4_096}},
    required=("path",),
    build=_connect,
    agent=False,
    fields={
        "path": SourceFormField(
            "Database file",
            SourceFieldKind.PATH,
            help="An existing SQLite file. Its tables are read-only until you enable writing.",
            placeholder="~/data/orders.sqlite",
        )
    },
    test=_test,
    from_configuration=lambda configuration: {"path": configuration["path"]},
)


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
            SourceOperation.RELATIONAL_WRITE,
        }
    ),
    create_backends=_backends,
    creates_tables=True,
    freshness=SourceFreshness(5.0, 300.0, 86_400.0),
    connect=CONNECT_FORM,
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
            "sqlite_path_private_state": (
                "The saved SQLite file is inside a Daita agent home, which is "
                "Daita's own state and never a source. Detach this source."
            ),
        },
        time_limits=frozenset({"sqlite_query_timeout"}),
    ),
)
