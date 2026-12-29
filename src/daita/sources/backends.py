"""The backend shape each source operation takes.

A source type's ``create_backends`` returns one backend per declared
``SourceOperation``; :data:`OPERATION_BACKENDS` names the protocol each must
satisfy, and :meth:`SourceType.backends` checks it when the agent is composed.
Request and result types stay with the domain that owns the tool; this module
imports none of them at run time.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from .protocols import ChangeProbeBackend
from .registry import SourceOperation

if TYPE_CHECKING:
    from ..capabilities import ToolExecution
    from ..domains.data.capabilities import (
        ReadTabularRequest,
        SqlReadResult,
        VerifiedEffect,
    )
    from ..domains.data.export_capabilities import ExactTabularExportResult
    from ..domains.data.results import BoundedResultProjection
    from ..domains.data.source_files import (
        FileSearchRequest,
        PathPatternQueryRequest,
        SourceFileResult,
        TextReadRequest,
    )
    from ..domains.data.sql import CheckedRead, SqlValidationIssue
    from ..domains.data.sql.contracts import WriteFacts, WritePreview


@runtime_checkable
class SqlReadBackend(Protocol):
    """Run one read the policy already checked, within row, byte and time bounds."""

    async def execute_read(
        self,
        *,
        agent_id: str,
        source_id: str,
        read: CheckedRead,
        max_rows: int,
        max_bytes: int,
        timeout_seconds: float | None = None,
    ) -> SqlReadResult: ...


@runtime_checkable
class TabularReadBackend(Protocol):
    """Read named columns of one cataloged resource, filtered, without SQL."""

    async def read_tabular(
        self, request: ReadTabularRequest
    ) -> BoundedResultProjection: ...


ExactTabularProgress = Callable[[int, int, int], None]


@runtime_checkable
class ExactTabularExportBackend(Protocol):
    """Write one checked read's complete result to a file, or fail."""

    async def execute_exact_tabular(
        self,
        *,
        agent_id: str,
        source_id: str,
        read: CheckedRead,
        format_name: str,
        parameters_sha256: str,
        created_at: datetime,
        max_rows: int,
        max_columns: int,
        max_bytes: int,
        timeout_seconds: float,
        progress: ExactTabularProgress | None = None,
    ) -> ExactTabularExportResult: ...


@runtime_checkable
class WriteDescriber(Protocol):
    """A source's parse of one write, before any source I/O."""

    def describe(
        self,
        sql: str,
        *,
        source_id: str,
        parameters: Sequence[object],
        allowed_resource_ids: frozenset[str] | None,
        schemas: tuple[str, ...],
    ) -> WriteFacts | tuple[SqlValidationIssue, ...]: ...


@runtime_checkable
class RelationalWriteBackend(WriteDescriber, Protocol):
    """The seam: everything about a source's language stays behind these."""

    async def preview(
        self, *, agent_id: str, source_id: str, facts: WriteFacts
    ) -> WritePreview: ...

    async def apply(
        self,
        *,
        agent_id: str,
        source_id: str,
        execution: ToolExecution,
        facts: WriteFacts,
        preview_fingerprint: str,
        expected_affected_rows: int,
    ) -> VerifiedEffect: ...


@runtime_checkable
class FileSearchBackend(Protocol):
    async def search_files(self, request: FileSearchRequest) -> SourceFileResult: ...


@runtime_checkable
class TextReadBackend(Protocol):
    async def read_text(self, request: TextReadRequest) -> SourceFileResult: ...


@runtime_checkable
class PathPatternReadBackend(Protocol):
    async def query_path_pattern(
        self, request: PathPatternQueryRequest
    ) -> SourceFileResult: ...


@runtime_checkable
class FetchBackend(Protocol):
    # Each type takes its own request type.
    async def fetch(self, request: Any) -> SourceFileResult: ...

    async def read_json(
        self,
        *,
        agent_id: str,
        source_id: str,
        path: str,
        query: Mapping[str, object],
    ) -> SourceFileResult:
        """One GET whose JSON comes back as ``body``; nothing is saved."""
        ...


@runtime_checkable
class LiveLookup(Protocol):
    """Bounded name search and description one source type answers itself.

    ``search_names`` with no words lists every table, view or file.
    """

    async def search_names(
        self, *, agent_id: str, source_id: str, words: tuple[str, ...], limit: int
    ) -> tuple[Mapping[str, object], ...]: ...

    async def describe_name(
        self, *, agent_id: str, source_id: str, name: str
    ) -> Mapping[str, object] | None: ...


SourceBackend = (
    SqlReadBackend
    | TabularReadBackend
    | ExactTabularExportBackend
    | RelationalWriteBackend
    | FileSearchBackend
    | TextReadBackend
    | PathPatternReadBackend
    | FetchBackend
    | LiveLookup
    | ChangeProbeBackend
)

# The protocol a backend for each operation must satisfy.
OPERATION_BACKENDS: Mapping[SourceOperation, type[Protocol]] = {  # type: ignore[valid-type]
    SourceOperation.SQL_READ: SqlReadBackend,
    SourceOperation.TABULAR_EXPORT: ExactTabularExportBackend,
    SourceOperation.RELATIONAL_WRITE: RelationalWriteBackend,
    SourceOperation.TABULAR_READ: TabularReadBackend,
    SourceOperation.FILE_SEARCH: FileSearchBackend,
    SourceOperation.TEXT_READ: TextReadBackend,
    SourceOperation.PATH_QUERY: PathPatternReadBackend,
    SourceOperation.LIVE_LOOKUP: LiveLookup,
    SourceOperation.CHANGE_PROBE: ChangeProbeBackend,
    SourceOperation.FETCH: FetchBackend,
}


__all__ = [
    "OPERATION_BACKENDS",
    "ChangeProbeBackend",
    "ExactTabularExportBackend",
    "ExactTabularProgress",
    "FetchBackend",
    "FileSearchBackend",
    "LiveLookup",
    "PathPatternReadBackend",
    "RelationalWriteBackend",
    "SourceBackend",
    "SqlReadBackend",
    "TabularReadBackend",
    "TextReadBackend",
    "WriteDescriber",
]
