"""Declare and execute artifact creation, conversion, continuity, and delivery tools."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from typing import Protocol, cast

from ..._json import FrozenJsonObject, canonical_json
from ...adapters.local_workspace import LocalWorkspaceBackend, LocalWorkspaceError
from ...artifacts.delivery import LocalArtifactDelivery
from ...artifacts.models import (
    MAX_DOCUMENT_BYTES,
    MAX_DOCUMENT_CHARACTERS,
    MAX_TEXT_EDIT_OPERATIONS,
    ArtifactAuthorship,
    ArtifactDeliveryMode,
    ArtifactDraft,
    ArtifactError,
    ArtifactLocalFileBinding,
    ArtifactPayload,
    ArtifactProvenance,
    ArtifactRef,
    ArtifactResourceBinding,
    ArtifactResultBinding,
    ArtifactTextChangeSummary,
    artifact_delivery_receipt_to_mapping,
    artifact_destination_to_mapping,
    canonical_artifact_filename,
)
from ...artifacts.renderers import (
    ARROW_ALLOWED_EXTENSIONS,
    ARROW_MEDIA_TYPE,
    CSV_ALLOWED_EXTENSIONS,
    DOCUMENT_ALLOWED_EXTENSIONS,
    FILE_WRITE_ALLOWED_EXTENSIONS,
    HTML_ALLOWED_EXTENSIONS,
    HTML_MEDIA_TYPE,
    MAX_CSV_BYTES,
    MAX_CSV_COLUMNS,
    MAX_CSV_ROWS,
    MAX_CSV_SECONDS,
    MAX_MODEL_TABULAR_BYTES,
    MAX_MODEL_TABULAR_CELL_CHARACTERS,
    MAX_MODEL_TABULAR_COLUMNS,
    MAX_MODEL_TABULAR_ROWS,
    MAX_TEXT_EDIT_ANCHOR_BYTES,
    MAX_TEXT_EDIT_BYTES,
    MAX_TEXT_EDIT_OCCURRENCES,
    MAX_TEXT_EDIT_REPLACEMENT_BYTES,
    MAX_XLSX_BYTES,
    MAX_XLSX_SECONDS,
    TEXT_EDIT_ALLOWED_EXTENSIONS,
    TEXT_EDIT_MEDIA_TYPES,
    XLSX_ALLOWED_EXTENSIONS,
    XLSX_MEDIA_TYPE,
    apply_bounded_text_edits,
    file_write_media_type,
    read_exact_xlsx_data,
    render_exact_csv,
    render_model_document,
    render_model_file,
    render_model_tabular,
    text_edit_media_type,
)
from ...artifacts.result_snapshot import (
    MAX_RESULT_SNAPSHOT_BYTES,
    RESULT_SNAPSHOT_ALLOWED_EXTENSIONS,
    RESULT_SNAPSHOT_MEDIA_TYPE,
    serialize_result_snapshot,
)
from ...artifacts.store import AgentHomeArtifactStore
from ...capabilities import (
    TOOL_MODE_ARGUMENT,
    AccessMode,
    ArtifactPolicy,
    CallProvenance,
    Capability,
    CapabilityDeclarations,
    CapabilityInputError,
    CapabilityRegistry,
    Executor,
    OperationalEffect,
    ToolboxId,
    ToolExecution,
    ToolLoadMode,
    ToolOutput,
    ToolOutputValidationError,
    ToolPresentation,
    ToolTextTrust,
    ToolView,
    resource_id_schema,
    source_id_schema,
)
from ...capability_runtime import CapabilityFailure, SideEffectPlan
from ...catalog.models import Sensitivity
from ...llm.models import (
    CanonicalMessage,
    MessageRole,
    ModelSensitivity,
    ToolCall,
    ToolResultBlock,
)
from ...loop.analysis import AnalysisEvidence
from ...loop.models import USER_ORIGINS, RunInput, Transcript
from ...loop.session import RunSession
from ...scope import (
    EffectiveSourceScope,
    SourceScopeCatalog,
    narrowed_read_access,
    resolve_effective_source_scope,
    run_read_narrowings,
)
from .controller import DATA_EXPORT_TABULAR_CAPABILITY_ID, TEXT_READ_CAPABILITY_ID
from .scratch_query import SCRATCH_RESULT_KEYS, ScratchQueries
from .scratchpad import SCRATCH_ADAPTER_ID
from .sql import (
    MAX_SQL_CHARACTERS,
    MAX_SQL_PARAMETERS,
    CheckedRead,
    ResourceSchema,
    checked_reads,
)

DOCUMENT_CREATE_CAPABILITY_ID = "artifact.create_document"
DOCUMENT_CREATE_EXECUTOR_ID = "artifact.create_document.executor"
DOCUMENT_CREATE_OUTPUT_KIND = "artifact.document"

ARTIFACT_CREATE_TABULAR_CAPABILITY_ID = "artifact.create_tabular"
ARTIFACT_CREATE_TABULAR_EXECUTOR_ID = "artifact.create_tabular.executor"
ARTIFACT_CREATE_TABULAR_OUTPUT_KIND = "artifact.tabular"

RESULT_SNAPSHOT_CAPABILITY_ID = "artifact.snapshot_result"
RESULT_SNAPSHOT_EXECUTOR_ID = "artifact.snapshot_result.executor"
RESULT_SNAPSHOT_OUTPUT_KIND = "artifact.result_snapshot"

DATA_EXPORT_TABULAR_EXECUTOR_ID = "data.export_tabular.executor"
TABULAR_EXPORT_OUTPUT_KIND = "artifact.tabular_export"

ARTIFACT_CREATE_TOOL_NAME = "artifact_create"
ARTIFACT_CREATE_SOURCE_ARGUMENT = "from"
ARTIFACT_CREATE_DESCRIPTION = (
    "Create one artifact; from selects the input. table: bounded derived "
    "findings (columns, rows, format csv|xlsx|html, evidence_refs = result_refs "
    "it derives from), not an exact source export. document: format "
    "markdown|txt with content. tool_result: canonical JSON of one earlier "
    "successful result (result_ref). artifact: convert a Daita XLSX snapshot "
    "(artifact_id) to format=csv without rerunning its source. filename is "
    "optional. Never put artifact bytes in arguments."
)

ARTIFACT_LIST_CAPABILITY_ID = "artifact.list"
ARTIFACT_LIST_EXECUTOR_ID = "artifact.list.executor"
ARTIFACT_LIST_TOOL_NAME = "artifact_list"
ARTIFACT_LIST_OUTPUT_KIND = "artifact.list_result"
MAX_MODEL_ARTIFACT_LIST_ITEMS = 50

ARTIFACT_READ_CAPABILITY_ID = "artifact.read"
ARTIFACT_READ_EXECUTOR_ID = "artifact.read.executor"
ARTIFACT_READ_TOOL_NAME = "artifact_read"
ARTIFACT_READ_OUTPUT_KIND = "artifact.read_result"
MAX_MODEL_ARTIFACT_TEXT_BYTES = 16 * 1024
MAX_MODEL_ARTIFACT_XLSX_ROWS = 50

ARTIFACT_CONVERT_CAPABILITY_ID = "artifact.convert"
ARTIFACT_CONVERT_EXECUTOR_ID = "artifact.convert.executor"
ARTIFACT_CONVERT_OUTPUT_KIND = "artifact.conversion"

# Retired tool; its ID stays so earlier edit artifacts still publish and decode.
ARTIFACT_EDIT_TEXT_CAPABILITY_ID = "artifact.edit_text"

FILE_EDIT_CAPABILITY_ID = "artifact.file_edit"
FILE_EDIT_EXECUTOR_ID = "artifact.file_edit.executor"
FILE_EDIT_TOOL_NAME = "file_edit"
# The approval card shows the replacements themselves up to this size.
MAX_FILE_EDIT_REVIEW_BYTES = 64 * 1024

FILE_WRITE_CAPABILITY_ID = "artifact.file_write"
FILE_WRITE_EXECUTOR_ID = "artifact.file_write.executor"
FILE_WRITE_OUTPUT_KIND = "artifact.file"
FILE_WRITE_DISK_CAPABILITY_ID = "artifact.file_write_disk"
FILE_WRITE_DISK_EXECUTOR_ID = "artifact.file_write_disk.executor"
FILE_WRITE_TOOL_NAME = "file_write"
FILE_WRITE_DESCRIPTION = (
    "Write a UTF-8 text file of any text extension. With name, a flat filename "
    "like report.md, it is one of your outputs: no approval, delivered with your "
    "answer, and writing the same name again in this conversation makes a new "
    "version."
)
_FILE_WRITE_DISK_NOTE = (
    " With path instead of name, it writes that file on the person's computer. "
    "The folder must exist and an existing file needs overwrite=true. The person "
    "approves the write, except a new file in Downloads or a saved export folder."
)

ARTIFACT_SAVE_LOCAL_CAPABILITY_ID = "artifact.save_local"
ARTIFACT_SAVE_LOCAL_EXECUTOR_ID = "artifact.save_local.executor"
ARTIFACT_SAVE_LOCAL_TOOL_NAME = "artifact_save_local"
ARTIFACT_DELIVERY_RECEIPT_OUTPUT_KIND = "artifact.delivery_receipt"

ARTIFACT_SET_EXPORT_LOCATION_CAPABILITY_ID = "artifact.set_export_location"
ARTIFACT_SET_EXPORT_LOCATION_EXECUTOR_ID = "artifact.set_export_location.executor"
ARTIFACT_SET_EXPORT_LOCATION_TOOL_NAME = "artifact_set_export_location"
ARTIFACT_EXPORT_LOCATION_OUTPUT_KIND = "artifact.export_location"
ARTIFACT_DOMAIN_OWNER_ID = "artifacts"


# Result kinds that carry catalog-bound relational lineage; a combined query
# carries one lineage entry per input.
_RELATIONAL_EVIDENCE_KINDS = frozenset(
    {"data.query_result", "data.query_combined_result"}
)


def relational_lineage(data: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    """Return each source lineage a relational result binds."""

    inputs = data.get("inputs")
    if isinstance(inputs, tuple):
        return tuple(item for item in inputs if isinstance(item, Mapping))
    return (data,)


@dataclass(frozen=True, slots=True)
class ArtifactCapabilityDeclarations:
    capabilities: tuple[Capability, ...]
    executors: tuple[Executor, ...]
    tool_views: tuple[ToolView, ...]


@dataclass(frozen=True, slots=True)
class DataExportTabularDeclarations:
    capabilities: tuple[Capability, ...]
    executors: tuple[Executor, ...]
    tool_views: tuple[ToolView, ...]


@dataclass(frozen=True, slots=True)
class ExactTabularExportResult:
    """One complete typed-source export after its selected fixed renderer."""

    format: str
    adapter_id: str
    source_id: str
    sql_fingerprint: str
    resource_ids: tuple[str, ...]
    columns: tuple[str, ...]
    row_count: int
    content: bytes
    sensitivity: Sensitivity
    column_types: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.format not in {"csv", "xlsx", "arrow"}:
            raise ValueError("exact tabular format is invalid")
        for value, name in (
            (self.adapter_id, "adapter_id"),
            (self.source_id, "source_id"),
            (self.sql_fingerprint, "sql_fingerprint"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"exact tabular {name} must be non-empty text")
        if not self.sql_fingerprint.startswith("sha256:"):
            raise ValueError("exact tabular sql_fingerprint must use sha256")
        resource_ids = tuple(sorted(self.resource_ids))
        if not resource_ids or len(resource_ids) > 64:
            raise ValueError("exact tabular resources exceed their bound")
        if len(set(resource_ids)) != len(resource_ids) or not all(resource_ids):
            raise ValueError("exact tabular resources are invalid")
        columns = tuple(self.columns)
        if (
            not 1 <= len(columns) <= MAX_CSV_COLUMNS
            or len(columns) != len(set(columns))
            or any(
                not isinstance(column, str) or not column.strip() or len(column) > 256
                for column in columns
            )
        ):
            raise ValueError("exact tabular columns are invalid")
        if (
            not isinstance(self.row_count, int)
            or isinstance(self.row_count, bool)
            or not 0 <= self.row_count <= MAX_CSV_ROWS
        ):
            raise ValueError("exact tabular row_count is outside its bound")
        if (
            not isinstance(self.content, bytes)
            or not self.content
            or len(self.content) > MAX_CSV_BYTES
        ):
            raise ValueError("exact tabular content is outside its byte bound")
        if (
            not isinstance(self.sensitivity, Sensitivity)
            or self.sensitivity is Sensitivity.UNKNOWN
        ):
            raise ValueError("exact tabular sensitivity must be resolved")
        object.__setattr__(self, "resource_ids", resource_ids)
        object.__setattr__(self, "columns", columns)
        types = tuple(self.column_types)
        if self.format == "arrow" and (
            len(types) != len(columns)
            or any(
                not isinstance(item, str) or not 1 <= len(item) <= 256 for item in types
            )
        ):
            raise ValueError("exact Arrow column types are invalid")
        if self.format != "arrow" and types:
            raise ValueError("column types require Arrow")
        object.__setattr__(self, "column_types", types)


ExactTabularProgress = Callable[[int, int, int], None]


class ExactTabularExportBackend(Protocol):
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


def resolved_exact_export_sensitivity(
    values: tuple[str | Sensitivity, ...],
) -> Sensitivity:
    """Resolve current resource labels at the exact-artifact trust boundary."""

    order = {
        Sensitivity.PUBLIC: 0,
        Sensitivity.INTERNAL: 1,
        Sensitivity.CONFIDENTIAL: 2,
        Sensitivity.RESTRICTED: 3,
        Sensitivity.UNKNOWN: 3,
    }
    resolved: list[Sensitivity] = []
    for value in values:
        try:
            resolved.append(
                value if isinstance(value, Sensitivity) else Sensitivity(value)
            )
        except ValueError:
            resolved.append(Sensitivity.RESTRICTED)
    selected = max(resolved or [Sensitivity.RESTRICTED], key=order.__getitem__)
    return Sensitivity.RESTRICTED if selected is Sensitivity.UNKNOWN else selected


class DocumentArtifactExecutor:
    executor_id = DOCUMENT_CREATE_EXECUTOR_ID

    async def execute(self, request: ToolExecution) -> ToolOutput:
        content = request.arguments["content"]
        format_name = request.arguments["format"]
        filename = request.arguments.get("filename")
        assert isinstance(content, str)
        assert isinstance(format_name, str)
        assert filename is None or isinstance(filename, str)
        draft = render_model_document(
            content=content,
            format=format_name,
            filename=filename,
            evidence_call_ids=request.provenance.evidence_call_ids,
        )
        return ToolOutput(
            kind=DOCUMENT_CREATE_OUTPUT_KIND,
            data={"format": format_name, "character_count": len(content)},
            artifact=draft,
        )


class ModelTabularArtifactExecutor:
    executor_id = ARTIFACT_CREATE_TABULAR_EXECUTOR_ID

    def __init__(self, *, clock: Callable[[], datetime]) -> None:
        self._clock = clock

    async def execute(self, request: ToolExecution) -> ToolOutput:
        columns = request.arguments["columns"]
        rows = request.arguments["rows"]
        format_name = request.arguments["format"]
        filename = request.arguments.get("filename")
        # The runtime resolved each result_ref to its canonical call.
        evidence = request.arguments["evidence_refs"]
        assert isinstance(columns, tuple)
        assert isinstance(rows, tuple)
        assert isinstance(format_name, str)
        assert filename is None or isinstance(filename, str)
        assert isinstance(evidence, tuple)
        assert all(isinstance(item, str) for item in columns)
        assert all(isinstance(row, tuple) for row in rows)
        assert all(isinstance(item, str) for item in evidence)
        draft = render_model_tabular(
            columns=cast(tuple[str, ...], columns),
            rows=cast(tuple[tuple[object, ...], ...], rows),
            format=format_name,
            filename=filename,
            evidence_call_ids=cast(tuple[str, ...], evidence),
            created_at=self._clock(),
        )
        return ToolOutput(
            kind=ARTIFACT_CREATE_TABULAR_OUTPUT_KIND,
            data={
                "format": format_name,
                "filename": draft.suggested_filename,
                "row_count": len(rows),
                "column_count": len(columns),
                "evidence_call_ids": evidence,
            },
            artifact=draft,
        )


class ResultSnapshotExecutor:
    executor_id = RESULT_SNAPSHOT_EXECUTOR_ID

    async def execute(self, request: ToolExecution) -> ToolOutput:
        filename = request.arguments.get("filename")
        result_data = request.arguments["_result_data"]
        producer_provenance = request.arguments["_producer_provenance"]
        assert filename is None or isinstance(filename, str)
        assert isinstance(result_data, Mapping)
        assert isinstance(producer_provenance, Mapping)
        snapshot = serialize_result_snapshot(result_data)
        expected_digest = request.arguments["_result_sha256"]
        if snapshot.sha256 != expected_digest:
            raise ToolOutputValidationError(
                "result snapshot content changed after evidence validation"
            )
        observed_at = request.arguments["_observed_at"]
        sensitivity = request.arguments["_result_sensitivity"]
        assert isinstance(observed_at, str)
        assert isinstance(sensitivity, str)
        binding = ArtifactResultBinding(
            capability_id=str(request.arguments["_producer_capability_id"]),
            executor_id=str(request.arguments["_producer_executor_id"]),
            call_id=str(request.arguments["result_ref"]),
            capability_contract_digest=str(
                request.arguments["_capability_contract_digest"]
            ),
            output_schema_digest=str(request.arguments["_output_schema_digest"]),
            arguments_sha256=str(request.arguments["_arguments_sha256"]),
            result_sha256=snapshot.sha256,
            observed_at=datetime.fromisoformat(observed_at).astimezone(UTC),
            result_sensitivity=Sensitivity(sensitivity),
            producer_provenance=producer_provenance,
        )
        safe_filename = canonical_artifact_filename(
            filename or "result.json",
            RESULT_SNAPSHOT_MEDIA_TYPE,
            RESULT_SNAPSHOT_ALLOWED_EXTENSIONS,
        )
        draft = ArtifactDraft(
            content=snapshot.content,
            suggested_filename=safe_filename,
            media_type=RESULT_SNAPSHOT_MEDIA_TYPE,
            sensitivity=binding.result_sensitivity,
            provenance=ArtifactProvenance(
                authorship=ArtifactAuthorship.VALIDATED_TOOL_RESULT,
                evidence_call_ids=(binding.call_id,),
                result_binding=binding,
            ),
        )
        return ToolOutput(
            kind=RESULT_SNAPSHOT_OUTPUT_KIND,
            data={
                "filename": safe_filename,
                "byte_size": len(snapshot.content),
                "source_call_id": binding.call_id,
                "result_sha256": snapshot.sha256,
            },
            artifact=draft,
            sensitivity=ModelSensitivity(sensitivity),
            sensitivity_provenance={
                "authority": "validated_current_run_tool_result",
                "source_call_id": binding.call_id,
                "producer_capability_id": binding.capability_id,
                "result_sha256": binding.result_sha256,
            },
        )


class DataExportTabularExecutor:
    """Dispatch one trusted catalog-bound relational export to one backend."""

    executor_id = DATA_EXPORT_TABULAR_EXECUTOR_ID

    def __init__(
        self,
        agent_id: str,
        backends: Mapping[str, ExactTabularExportBackend],
        *,
        clock: Callable[[], datetime],
        max_seconds: float = MAX_CSV_SECONDS,
        arrow_bounds: tuple[int, int, int] | None = None,
        scratch: ScratchQueries | None = None,
    ) -> None:
        self._agent_id = agent_id
        self._scratch = scratch
        self._backends = dict(backends)
        self._clock = clock
        self._max_seconds = max_seconds
        self._arrow_bounds = arrow_bounds

    async def execute(self, request: ToolExecution) -> ToolOutput:
        source_id = request.arguments["source_id"]
        parameters = request.arguments.get("parameters", ())
        adapter_id = request.arguments["_adapter_id"]
        format_name = request.arguments["output"]
        filename = request.arguments.get("filename")
        assert isinstance(source_id, str)
        assert isinstance(parameters, tuple)
        assert isinstance(adapter_id, str)
        assert isinstance(format_name, str) and format_name in {"csv", "xlsx", "arrow"}
        assert filename is None or isinstance(filename, str)
        if format_name == "arrow" and self._arrow_bounds is None:
            raise ValueError("Arrow is not admitted by this runtime")
        bounds = self._arrow_bounds if format_name == "arrow" else None
        if adapter_id == SCRATCH_ADAPTER_ID:
            if self._scratch is None:
                raise ValueError("scratchpad exports need the scratchpad")
            return await self._scratch.export(
                request,
                kind=TABULAR_EXPORT_OUTPUT_KIND,
                max_rows=(
                    MAX_CSV_ROWS if bounds is None else min(MAX_CSV_ROWS, bounds[0])
                ),
                max_columns=(
                    MAX_CSV_COLUMNS
                    if bounds is None
                    else min(MAX_CSV_COLUMNS, bounds[1])
                ),
                max_bytes=(
                    MAX_CSV_BYTES if bounds is None else min(MAX_CSV_BYTES, bounds[2])
                ),
                max_seconds=self._max_seconds,
            )
        (read,) = checked_reads(request.arguments)
        completed = {"rows": 0, "columns": 0, "bytes": 0}
        backend = self._backends.get(adapter_id)
        if backend is None:
            raise ValueError("relational export adapter binding is unsupported")

        def progress(rows: int, columns: int, byte_count: int) -> None:
            completed.update(rows=rows, columns=columns, bytes=byte_count)

        parameters_sha256 = (
            "sha256:" + sha256(canonical_json(parameters).encode("utf-8")).hexdigest()
        )
        try:
            async with asyncio.timeout(self._max_seconds):
                result = await backend.execute_exact_tabular(
                    agent_id=self._agent_id,
                    source_id=source_id,
                    read=read,
                    format_name=format_name,
                    parameters_sha256=parameters_sha256,
                    created_at=self._clock(),
                    max_rows=(
                        MAX_CSV_ROWS if bounds is None else min(MAX_CSV_ROWS, bounds[0])
                    ),
                    max_columns=(
                        MAX_CSV_COLUMNS
                        if bounds is None
                        else min(MAX_CSV_COLUMNS, bounds[1])
                    ),
                    max_bytes=(
                        MAX_CSV_BYTES
                        if bounds is None
                        else min(MAX_CSV_BYTES, bounds[2])
                    ),
                    timeout_seconds=self._max_seconds,
                    progress=progress,
                )
        except TimeoutError as error:
            raise ArtifactError(
                "artifact_incomplete_export",
                "The exact tabular export exceeded its execution-time limit.",
                {
                    "reason": "time_limit",
                    "completed_rows": completed["rows"],
                    "completed_columns": completed["columns"],
                    "completed_bytes": completed["bytes"],
                },
            ) from error
        if (
            result.adapter_id != adapter_id
            or result.source_id != source_id
            or result.format != format_name
        ):
            raise ValueError("exact tabular backend returned different execution facts")
        media_type = {
            "csv": "text/csv",
            "xlsx": XLSX_MEDIA_TYPE,
            "arrow": ARROW_MEDIA_TYPE,
        }[format_name]
        extensions = {
            "csv": CSV_ALLOWED_EXTENSIONS,
            "xlsx": XLSX_ALLOWED_EXTENSIONS,
            "arrow": ARROW_ALLOWED_EXTENSIONS,
        }[format_name]
        safe_filename = canonical_artifact_filename(
            filename or f"export.{format_name}",
            media_type,
            extensions,
        )
        bindings = tuple(
            ArtifactResourceBinding(source_id=result.source_id, resource_id=resource_id)
            for resource_id in result.resource_ids
        )
        draft = ArtifactDraft(
            content=result.content,
            suggested_filename=safe_filename,
            media_type=media_type,
            sensitivity=result.sensitivity,
            provenance=ArtifactProvenance(
                authorship=ArtifactAuthorship.EXACT_SOURCE_DATA,
                resource_bindings=bindings,
                sql_fingerprint=result.sql_fingerprint,
                parameters_sha256=parameters_sha256,
                columns=result.columns,
                row_count=result.row_count,
            ),
        )
        return ToolOutput(
            kind=TABULAR_EXPORT_OUTPUT_KIND,
            data={
                "adapter_id": adapter_id,
                "format": format_name,
                "filename": safe_filename,
                "source_id": result.source_id,
                "resource_ids": result.resource_ids,
                "row_count": result.row_count,
                "column_count": len(result.columns),
                **(
                    {
                        "columns": result.columns,
                        "column_types": result.column_types,
                        "byte_size": len(result.content),
                        "complete": True,
                        "coverage": "complete_query_result",
                        "sql_fingerprint": result.sql_fingerprint,
                        "parameters_sha256": parameters_sha256,
                    }
                    if format_name == "arrow"
                    else {}
                ),
            },
            artifact=draft,
        )


class ArtifactListExecutor:
    executor_id = ARTIFACT_LIST_EXECUTOR_ID

    def __init__(self, artifacts: AgentHomeArtifactStore) -> None:
        self._artifacts = artifacts

    async def execute(self, request: ToolExecution) -> ToolOutput:
        conversation_id = request.conversation_id or request.run_id
        refs = await self._artifacts.list_refs(conversation_id=conversation_id)
        selected = tuple(reversed(refs[-MAX_MODEL_ARTIFACT_LIST_ITEMS:]))
        return ToolOutput(
            kind=ARTIFACT_LIST_OUTPUT_KIND,
            sensitivity=ModelSensitivity(
                _resolved_sensitivity(
                    tuple(ref.sensitivity for ref in selected) or (Sensitivity.PUBLIC,)
                ).value
            ),
            sensitivity_provenance={
                "authority": "committed_artifact_metadata",
                "conversation_id": conversation_id,
            },
            data={
                "artifacts": tuple(_model_artifact_summary(ref) for ref in selected),
                "returned_count": len(selected),
                "truncated": len(refs) > len(selected),
            },
        )


class ArtifactReadExecutor:
    executor_id = ARTIFACT_READ_EXECUTOR_ID

    def __init__(self, artifacts: AgentHomeArtifactStore) -> None:
        self._artifacts = artifacts

    async def execute(self, request: ToolExecution) -> ToolOutput:
        artifact_id = request.arguments["artifact_id"]
        assert isinstance(artifact_id, str)
        payload = await self._artifacts.read(artifact_id)
        summary = _model_artifact_summary(payload.ref)
        if payload.ref.media_type == XLSX_MEDIA_TYPE:
            data = await asyncio.to_thread(
                read_exact_xlsx_data,
                payload.content,
                expected_authorship=payload.ref.provenance.authorship,
            )
            rows = data.rows[:MAX_MODEL_ARTIFACT_XLSX_ROWS]
            return ToolOutput(
                kind=ARTIFACT_READ_OUTPUT_KIND,
                sensitivity=ModelSensitivity(
                    _resolved_sensitivity((payload.ref.sensitivity,)).value
                ),
                sensitivity_provenance={
                    "authority": "committed_artifact",
                    "artifact_id": payload.ref.artifact_id,
                },
                data={
                    "artifact": summary,
                    "representation": "xlsx_data",
                    "columns": data.columns,
                    "rows": tuple(
                        tuple(_model_cell(value) for value in row) for row in rows
                    ),
                    "total_rows": len(data.rows),
                    "returned_rows": len(rows),
                    "truncated": len(rows) < len(data.rows),
                },
            )
        if payload.ref.media_type not in {*TEXT_EDIT_MEDIA_TYPES, HTML_MEDIA_TYPE}:
            raise ArtifactError(
                "artifact_invalid_format",
                "This artifact format does not support a model preview.",
                {"media_type": payload.ref.media_type},
            )
        try:
            payload.content.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ArtifactError(
                "artifact_invalid_format",
                "This artifact is not valid UTF-8 text.",
                {"media_type": payload.ref.media_type},
            ) from error
        preview_bytes = payload.content[:MAX_MODEL_ARTIFACT_TEXT_BYTES]
        try:
            preview = preview_bytes.decode("utf-8")
        except UnicodeDecodeError as error:
            preview_bytes = preview_bytes[: error.start]
            preview = preview_bytes.decode("utf-8")
        return ToolOutput(
            kind=ARTIFACT_READ_OUTPUT_KIND,
            sensitivity=ModelSensitivity(
                _resolved_sensitivity((payload.ref.sensitivity,)).value
            ),
            sensitivity_provenance={
                "authority": "committed_artifact",
                "artifact_id": payload.ref.artifact_id,
            },
            data={
                "artifact": summary,
                "representation": "utf8_text",
                "text": preview,
                "total_utf8_bytes": len(payload.content),
                "returned_utf8_bytes": len(preview_bytes),
                "truncated": len(preview_bytes) < len(payload.content),
            },
        )


class ArtifactConvertExecutor:
    executor_id = ARTIFACT_CONVERT_EXECUTOR_ID

    def __init__(self, artifacts: AgentHomeArtifactStore) -> None:
        self._artifacts = artifacts

    async def execute(self, request: ToolExecution) -> ToolOutput:
        artifact_id = request.arguments["artifact_id"]
        format_name = request.arguments["format"]
        filename = request.arguments.get("filename")
        assert isinstance(artifact_id, str)
        assert format_name == "csv"
        assert filename is None or isinstance(filename, str)
        payload = await _read_conversation_artifact(
            self._artifacts,
            request.conversation_id or request.run_id,
            artifact_id,
        )
        if (
            payload.ref.media_type != XLSX_MEDIA_TYPE
            or payload.ref.capability_id != DATA_EXPORT_TABULAR_CAPABILITY_ID
            or payload.ref.provenance.authorship
            is not ArtifactAuthorship.EXACT_SOURCE_DATA
        ):
            raise ArtifactError(
                "artifact_invalid_format",
                "Only a Daita-generated exact XLSX artifact can be converted to CSV.",
                {
                    "media_type": payload.ref.media_type,
                    "allowed_extensions": (".xlsx",),
                },
            )
        try:
            async with asyncio.timeout(MAX_XLSX_SECONDS):
                data = await asyncio.to_thread(read_exact_xlsx_data, payload.content)
                content = await asyncio.to_thread(
                    render_exact_csv,
                    data.columns,
                    data.rows,
                )
        except TimeoutError as error:
            raise ArtifactError(
                "artifact_incomplete_export",
                "The artifact conversion exceeded its execution-time limit.",
                {
                    "reason": "time_limit",
                    "completed_rows": 0,
                    "completed_columns": 0,
                    "completed_bytes": 0,
                },
            ) from error
        suggested = filename or payload.ref.filename.rsplit(".", 1)[0] + ".csv"
        safe_filename = canonical_artifact_filename(
            suggested,
            "text/csv",
            CSV_ALLOWED_EXTENSIONS,
        )
        source_provenance = payload.ref.provenance
        draft = ArtifactDraft(
            content=content,
            suggested_filename=safe_filename,
            media_type="text/csv",
            sensitivity=payload.ref.sensitivity,
            provenance=ArtifactProvenance(
                authorship=ArtifactAuthorship.EXACT_SOURCE_DATA,
                derived_from_artifact_id=payload.ref.artifact_id,
                resource_bindings=source_provenance.resource_bindings,
                sql_fingerprint=source_provenance.sql_fingerprint,
                parameters_sha256=source_provenance.parameters_sha256,
                columns=data.columns,
                row_count=len(data.rows),
            ),
        )
        return ToolOutput(
            kind=ARTIFACT_CONVERT_OUTPUT_KIND,
            data={
                "source_artifact_id": payload.ref.artifact_id,
                "format": "csv",
                "filename": safe_filename,
                "row_count": len(data.rows),
                "column_count": len(data.columns),
            },
            artifact=draft,
        )


FILE_WRITE_ARTIFACT_POLICY = ArtifactPolicy(
    allowed_media_types=TEXT_EDIT_MEDIA_TYPES,
    allowed_authorships=frozenset({ArtifactAuthorship.MODEL_AUTHORED_ANALYSIS}),
    allowed_extensions=FILE_WRITE_ALLOWED_EXTENSIONS,
    artifact_required=True,
    max_artifact_count=1,
    max_bytes_per_artifact=MAX_DOCUMENT_BYTES,
    max_total_bytes_per_call=MAX_DOCUMENT_BYTES,
)


class FileWriteExecutor:
    """Write one text file to the outputs area: an ordinary artifact draft."""

    executor_id = FILE_WRITE_EXECUTOR_ID

    async def execute(self, request: ToolExecution) -> ToolOutput:
        name = request.arguments["name"]
        content = request.arguments["content"]
        assert isinstance(name, str)
        assert isinstance(content, str)
        draft = render_model_file(
            content=content,
            filename=name,
            evidence_call_ids=request.provenance.evidence_call_ids,
        )
        return ToolOutput(
            kind=FILE_WRITE_OUTPUT_KIND,
            data={"name": draft.suggested_filename, "byte_size": len(draft.content)},
            artifact=draft,
        )


class FileWriteDiskExecutor:
    """Write one text file on the person's computer, new or a reviewed overwrite.

    Like file_edit it commits its artifact itself before publishing, since an
    effect cannot return a draft, so the receipt names exactly what was written.
    """

    executor_id = FILE_WRITE_DISK_EXECUTOR_ID

    def __init__(
        self,
        workspace: LocalWorkspaceBackend,
        artifacts: AgentHomeArtifactStore,
        delivery: LocalArtifactDelivery,
    ) -> None:
        self._workspace = workspace
        self._artifacts = artifacts
        self._delivery = delivery

    async def _target(self, request: ToolExecution) -> tuple[str, Path, ArtifactDraft]:
        path = request.arguments["path"]
        content = request.arguments["content"]
        assert isinstance(path, str)
        assert isinstance(content, str)
        parent, filename = await asyncio.to_thread(
            self._workspace.resolve_write_target, path
        )
        draft = render_model_file(
            content=content, filename=filename, evidence_call_ids=()
        )
        # The text is the model's own, so it is as sensitive as what it has seen.
        sensitivity = _resolved_sensitivity(
            (draft.sensitivity, Sensitivity(request.request_sensitivity.value))
        )
        return filename, parent, replace(draft, sensitivity=sensitivity)

    async def _observe_existing(
        self, request: ToolExecution, content: bytes
    ) -> ArtifactLocalFileBinding:
        path = request.arguments["path"]
        assert isinstance(path, str)
        token = (await self._workspace.read(run_id=request.run_id, path=path)).binding
        observation = await self._workspace.observe_bound_text(
            run_id=request.run_id, token=token
        )
        return ArtifactLocalFileBinding(
            workspace_id=observation.binding.workspace_id,
            relative_path=observation.binding.relative_path,
            original_physical_revision=observation.binding.physical_revision,
            observed_content_sha256=observation.content_sha256,
            source_byte_size=len(observation.content),
            change_summary=ArtifactTextChangeSummary(
                operation_count=1,
                replacement_count=1,
                insertion_count=0,
                deletion_count=0,
                occurrence_count=1,
                bytes_removed=len(observation.content),
                bytes_added=len(content),
                description="Replace the whole file",
            ),
        )

    async def preflight(self, request: ToolExecution) -> FrozenJsonObject:
        filename, parent, draft = await self._target(request)
        exists = await asyncio.to_thread(os.path.lexists, parent / filename)
        if exists and request.arguments.get("overwrite") is True:
            binding = await self._observe_existing(request, draft.content)
            target = await self._delivery.preflight_bound_target(binding)
        else:
            target = await self._delivery.preflight_new_file(parent, filename)
            if (
                target.get("requires_approval") is False
                and draft.sensitivity is Sensitivity.RESTRICTED
            ):
                raise ArtifactError(
                    "artifact_sensitivity_restricted",
                    "Restricted content is written only with the person's approval; "
                    "choose a folder other than Downloads or a saved export folder.",
                )
        size = len(draft.content)
        half = MAX_FILE_EDIT_REVIEW_BYTES // 2
        preview = (
            {"content": draft.content.decode("utf-8")}
            if size <= MAX_FILE_EDIT_REVIEW_BYTES
            else {
                "content_head": draft.content[:half].decode("utf-8", "ignore"),
                "content_tail": draft.content[-half:].decode("utf-8", "ignore"),
            }
        )
        return FrozenJsonObject.from_mapping(
            {
                **target.to_dict(),
                "path": request.arguments["path"],
                "sensitivity": draft.sensitivity.value,
                "result_sha256": "sha256:" + sha256(draft.content).hexdigest(),
                "result_byte_size": size,
                **preview,
            }
        )

    async def execute(self, request: ToolExecution) -> ToolOutput:
        filename, parent, draft = await self._target(request)
        approved = request.approved_preflight
        if (
            approved is None
            or approved.get("result_sha256")
            != "sha256:" + sha256(draft.content).hexdigest()
        ):
            raise ArtifactError(
                "artifact_replacement_drift",
                "The written content differs from what was reviewed.",
            )
        overwrite = (
            approved.get("mode") == ArtifactDeliveryMode.REPLACE_BOUND_FILE.value
        )
        if overwrite:
            binding = await self._observe_existing(request, draft.content)
            if binding.observed_content_sha256 != approved.get(
                "observed_content_sha256"
            ):
                raise ArtifactError(
                    "artifact_replacement_drift",
                    "The file changed after it was reviewed; nothing was written.",
                )
            draft = replace(
                draft,
                provenance=ArtifactProvenance(
                    authorship=ArtifactAuthorship.MODEL_AUTHORED_ANALYSIS,
                    local_file_binding=binding,
                ),
            )
        ref = await self._artifacts.commit(
            draft,
            FILE_WRITE_ARTIFACT_POLICY,
            run_id=request.run_id,
            conversation_id=request.conversation_id or request.run_id,
            call_id=request.call_id,
            capability_id=FILE_WRITE_DISK_CAPABILITY_ID,
            caller_principal_id=request.caller_principal_id,
        )
        if overwrite:
            receipt = await self._delivery.save_committed(
                run_id=request.run_id,
                artifact_id=ref.artifact_id,
                mode=ArtifactDeliveryMode.REPLACE_BOUND_FILE.value,
            )
        else:
            receipt = await self._delivery.save_new_file(
                ref.artifact_id,
                parent,
                filename,
                parent_identity=(
                    cast(int, approved.get("parent_device")),
                    cast(int, approved.get("parent_inode")),
                ),
            )
        return ToolOutput(
            kind=ARTIFACT_DELIVERY_RECEIPT_OUTPUT_KIND,
            data=artifact_delivery_receipt_to_mapping(receipt),
        )


FILE_EDIT_ARTIFACT_POLICY = ArtifactPolicy(
    allowed_media_types=TEXT_EDIT_MEDIA_TYPES,
    allowed_authorships=frozenset({ArtifactAuthorship.MODEL_AUTHORED_ANALYSIS}),
    allowed_extensions=TEXT_EDIT_ALLOWED_EXTENSIONS,
    artifact_required=True,
    max_artifact_count=1,
    max_bytes_per_artifact=MAX_TEXT_EDIT_BYTES,
    max_total_bytes_per_call=MAX_TEXT_EDIT_BYTES,
)


class FileEditExecutor:
    """Edit one bound local text file: preview for approval, then replace it.

    The edited text is committed as an artifact before the replacement, so the
    receipt names exactly what was written. This executor is the one commit
    caller besides the runtime: an effect cannot return an artifact draft.
    """

    executor_id = FILE_EDIT_EXECUTOR_ID

    def __init__(
        self,
        workspace: LocalWorkspaceBackend,
        artifacts: AgentHomeArtifactStore,
        delivery: LocalArtifactDelivery,
    ) -> None:
        self._workspace = workspace
        self._artifacts = artifacts
        self._delivery = delivery

    async def _edit(
        self, request: ToolExecution
    ) -> tuple[ArtifactLocalFileBinding, bytes, str]:
        token = request.arguments["binding"]
        replacements = request.arguments["replacements"]
        assert isinstance(token, str)
        assert isinstance(replacements, tuple)
        observation = await self._workspace.observe_bound_text(
            run_id=request.run_id,
            token=token,
        )
        transformed = await asyncio.to_thread(
            apply_bounded_text_edits,
            source=observation.content,
            relative_path=observation.binding.relative_path,
            replacements=tuple(
                item for item in replacements if isinstance(item, Mapping)
            ),
        )
        binding = ArtifactLocalFileBinding(
            workspace_id=observation.binding.workspace_id,
            relative_path=observation.binding.relative_path,
            original_physical_revision=observation.binding.physical_revision,
            observed_content_sha256=observation.content_sha256,
            source_byte_size=len(observation.content),
            change_summary=transformed.summary,
        )
        return binding, transformed.content, transformed.media_type

    def _sensitivity(self, request: ToolExecution) -> Sensitivity:
        return _resolved_sensitivity(
            (
                Sensitivity(self._workspace.sensitivity.value),
                Sensitivity(request.request_sensitivity.value),
            )
        )

    async def preflight(self, request: ToolExecution) -> FrozenJsonObject:
        binding, content, _media_type = await self._edit(request)
        target = await self._delivery.preflight_bound_target(binding)
        replacements = request.arguments["replacements"]
        review = (
            {"replacements": replacements}
            if len(canonical_json(replacements).encode("utf-8"))
            <= MAX_FILE_EDIT_REVIEW_BYTES
            else {}
        )
        return FrozenJsonObject.from_mapping(
            {
                **target.to_dict(),
                "sensitivity": self._sensitivity(request).value,
                "result_sha256": "sha256:" + sha256(content).hexdigest(),
                "result_byte_size": len(content),
                **review,
            }
        )

    async def execute(self, request: ToolExecution) -> ToolOutput:
        binding, content, media_type = await self._edit(request)
        approved = request.approved_preflight
        if (
            approved is None
            or approved.get("result_sha256") != "sha256:" + sha256(content).hexdigest()
        ):
            raise ArtifactError(
                "artifact_replacement_drift",
                "The bound local file changed; read it again before editing.",
            )
        draft = ArtifactDraft(
            content=content,
            suggested_filename=binding.relative_path.rsplit("/", 1)[-1],
            media_type=media_type,
            sensitivity=self._sensitivity(request),
            provenance=ArtifactProvenance(
                authorship=ArtifactAuthorship.MODEL_AUTHORED_ANALYSIS,
                local_file_binding=binding,
            ),
        )
        ref = await self._artifacts.commit(
            draft,
            FILE_EDIT_ARTIFACT_POLICY,
            run_id=request.run_id,
            conversation_id=request.conversation_id or request.run_id,
            call_id=request.call_id,
            capability_id=FILE_EDIT_CAPABILITY_ID,
            caller_principal_id=request.caller_principal_id,
        )
        receipt = await self._delivery.save_committed(
            run_id=request.run_id,
            artifact_id=ref.artifact_id,
            mode=ArtifactDeliveryMode.REPLACE_BOUND_FILE.value,
        )
        return ToolOutput(
            kind=ARTIFACT_DELIVERY_RECEIPT_OUTPUT_KIND,
            data=artifact_delivery_receipt_to_mapping(receipt),
        )


async def _read_conversation_artifact(
    artifacts: AgentHomeArtifactStore,
    conversation_id: str,
    artifact_id: str,
) -> ArtifactPayload:
    ref = next(
        (
            item
            for item in await artifacts.list_refs(conversation_id=conversation_id)
            if item.artifact_id == artifact_id
        ),
        None,
    )
    if ref is None:
        raise ArtifactError(
            "artifact_missing",
            "The requested artifact is not available in the current conversation.",
            {"artifact_id": artifact_id},
        )
    return await artifacts.read_ref(ref)


def _model_artifact_summary(ref: ArtifactRef) -> dict[str, object]:
    summary: dict[str, object] = {
        "artifact_id": ref.artifact_id,
        "filename": ref.filename,
        "media_type": ref.media_type,
        "byte_size": ref.byte_size,
        "sha256": ref.sha256,
        "created_at": ref.created_at.isoformat().replace("+00:00", "Z"),
    }
    if ref.provenance.derived_from_artifact_id is not None:
        summary["derived_from_artifact_id"] = ref.provenance.derived_from_artifact_id
    return summary


def _model_cell(value: object) -> object:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


class ArtifactSaveLocalExecutor:
    executor_id = ARTIFACT_SAVE_LOCAL_EXECUTOR_ID

    def __init__(self, delivery: LocalArtifactDelivery) -> None:
        self._delivery = delivery

    async def preflight(self, request: ToolExecution) -> FrozenJsonObject:
        artifact_id = request.arguments["artifact_id"]
        mode = request.arguments["mode"]
        destination_id = request.arguments.get("destination_id")
        filename = request.arguments.get("filename")
        assert isinstance(artifact_id, str)
        assert isinstance(mode, str)
        assert destination_id is None or isinstance(destination_id, str)
        assert filename is None or isinstance(filename, str)
        return await self._delivery.preflight_save(
            run_id=request.run_id,
            artifact_id=artifact_id,
            mode=mode,
            destination_id=destination_id,
            filename=filename,
        )

    async def execute(self, request: ToolExecution) -> ToolOutput:
        artifact_id = request.arguments["artifact_id"]
        mode = request.arguments["mode"]
        destination_id = request.arguments.get("destination_id")
        filename = request.arguments.get("filename")
        assert isinstance(artifact_id, str)
        assert isinstance(mode, str)
        assert destination_id is None or isinstance(destination_id, str)
        assert filename is None or isinstance(filename, str)
        receipt = await self._delivery.save_committed(
            run_id=request.run_id,
            artifact_id=artifact_id,
            mode=mode,
            destination_id=destination_id,
            filename=filename,
        )
        return ToolOutput(
            kind=ARTIFACT_DELIVERY_RECEIPT_OUTPUT_KIND,
            data=artifact_delivery_receipt_to_mapping(receipt),
        )


class ArtifactSetExportLocationExecutor:
    executor_id = ARTIFACT_SET_EXPORT_LOCATION_EXECUTOR_ID

    def __init__(self, delivery: LocalArtifactDelivery) -> None:
        self._delivery = delivery

    async def preflight(self, request: ToolExecution) -> FrozenJsonObject:
        destination_id = request.arguments["destination_id"]
        assert isinstance(destination_id, str)
        return await self._delivery.preflight_set_default(destination_id)

    async def execute(self, request: ToolExecution) -> ToolOutput:
        destination_id = request.arguments["destination_id"]
        assert isinstance(destination_id, str)
        destination = await self._delivery.set_default_by_id(destination_id)
        return ToolOutput(
            kind=ARTIFACT_EXPORT_LOCATION_OUTPUT_KIND,
            data=artifact_destination_to_mapping(destination),
        )


def exact_export_declarations(
    agent_id: str,
    backends: Mapping[str, ExactTabularExportBackend],
    clock: Callable[[], datetime],
    *,
    arrow_bounds: tuple[int, int, int] | None = None,
    scratch: ScratchQueries | None = None,
) -> DataExportTabularDeclarations:
    declarations = exact_export_capability_declarations(
        adapter_ids=(
            *backends,
            *((SCRATCH_ADAPTER_ID,) if scratch is not None else ()),
        ),
        allow_arrow=arrow_bounds is not None,
    )
    return DataExportTabularDeclarations(
        capabilities=declarations.capabilities,
        executors=(
            DataExportTabularExecutor(
                agent_id,
                backends,
                clock=clock,
                arrow_bounds=arrow_bounds,
                scratch=scratch,
            ),
        ),
        tool_views=declarations.tool_views,
    )


def artifact_declarations(
    delivery: LocalArtifactDelivery | None,
    artifacts: AgentHomeArtifactStore,
    *,
    workspace: LocalWorkspaceBackend | None,
    clock: Callable[[], datetime],
) -> ArtifactCapabilityDeclarations:
    include_local_delivery = delivery is not None
    declarations = artifact_capability_declarations(
        include_local_delivery=include_local_delivery,
        include_local_edit=workspace is not None and delivery is not None,
    )
    delivery_executors: tuple[Executor, ...] = ()
    if delivery is not None:
        delivery_executors = (
            ArtifactSaveLocalExecutor(delivery),
            ArtifactSetExportLocationExecutor(delivery),
        )
    return ArtifactCapabilityDeclarations(
        capabilities=declarations.capabilities,
        executors=(
            DocumentArtifactExecutor(),
            ModelTabularArtifactExecutor(clock=clock),
            ResultSnapshotExecutor(),
            ArtifactListExecutor(artifacts),
            ArtifactReadExecutor(artifacts),
            ArtifactConvertExecutor(artifacts),
            FileWriteExecutor(),
            *(
                (
                    FileEditExecutor(workspace, artifacts, delivery),
                    FileWriteDiskExecutor(workspace, artifacts, delivery),
                )
                if workspace is not None and delivery is not None
                else ()
            ),
            *delivery_executors,
        ),
        tool_views=declarations.tool_views,
    )


def exact_export_capability_declarations(
    *, adapter_ids: tuple[str, ...], allow_arrow: bool = False
) -> CapabilityDeclarations:
    """Declare the exact export; data_query's file outputs are its only view."""

    capability = _tabular_export_capability(
        adapter_ids=adapter_ids, allow_arrow=allow_arrow
    )
    return CapabilityDeclarations(
        domain_owner_id="data",
        capabilities=(capability,),
        executor_ids=(DATA_EXPORT_TABULAR_EXECUTOR_ID,),
        tool_views=(),
    )


def exact_export_outputs(*, allow_arrow: bool = False) -> tuple[str, ...]:
    """The data_query output values the exact export serves."""

    return ("csv", "xlsx", *(("arrow",) if allow_arrow else ()))


def artifact_capability_declarations(
    *,
    include_local_delivery: bool = True,
    include_local_edit: bool = True,
) -> CapabilityDeclarations:
    document = Capability(
        id=DOCUMENT_CREATE_CAPABILITY_ID,
        description=(
            "Package one bounded model-authored Markdown or TXT document as a "
            "durable internal artifact."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "format": {"type": "string", "enum": ["markdown", "txt"]},
                "filename": {"type": "string", "minLength": 1, "maxLength": 120},
                "content": {"type": "string", "minLength": 1, "maxLength": 200_000},
            },
            "required": ["format", "content"],
            "additionalProperties": False,
        },
        output_kind=DOCUMENT_CREATE_OUTPUT_KIND,
        output_schema={
            "type": "object",
            "properties": {
                "format": {"type": "string"},
                "character_count": {"type": "integer"},
            },
            "required": ["format", "character_count"],
            "additionalProperties": False,
        },
        executor_id=DOCUMENT_CREATE_EXECUTOR_ID,
        derives_call_provenance=True,
        artifact_policy=ArtifactPolicy(
            allowed_media_types=frozenset({"text/markdown", "text/plain"}),
            allowed_authorships=frozenset({ArtifactAuthorship.MODEL_AUTHORED_ANALYSIS}),
            allowed_extensions=DOCUMENT_ALLOWED_EXTENSIONS,
            artifact_required=True,
            max_artifact_count=1,
            max_bytes_per_artifact=MAX_DOCUMENT_BYTES,
            max_total_bytes_per_call=MAX_DOCUMENT_BYTES,
        ),
    )
    tabular = Capability(
        id=ARTIFACT_CREATE_TABULAR_CAPABILITY_ID,
        description=(
            "Create one bounded model-authored CSV, XLSX, or HTML table derived "
            "from authenticated earlier successful tool results in the current "
            "run. This does not claim an exact or complete source export."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "columns": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_MODEL_TABULAR_COLUMNS,
                    "uniqueItems": True,
                    "items": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 256,
                    },
                },
                "rows": {
                    "type": "array",
                    "maxItems": MAX_MODEL_TABULAR_ROWS,
                    "items": {
                        "type": "array",
                        "maxItems": MAX_MODEL_TABULAR_COLUMNS,
                        "items": {
                            "type": ["string", "number", "boolean", "null"],
                            "maxLength": MAX_MODEL_TABULAR_CELL_CHARACTERS,
                        },
                    },
                },
                "format": {
                    "type": "string",
                    "enum": ["csv", "xlsx", "html"],
                },
                "filename": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 120,
                },
                "evidence_refs": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1, "maxLength": 256},
                    "minItems": 1,
                    "maxItems": 16,
                    "uniqueItems": True,
                    "description": "result_ref values (like r3) of the earlier "
                    "successful results the table is derived from.",
                },
            },
            "required": [
                "columns",
                "rows",
                "format",
                "evidence_refs",
            ],
            "additionalProperties": False,
        },
        output_kind=ARTIFACT_CREATE_TABULAR_OUTPUT_KIND,
        output_schema={
            "type": "object",
            "properties": {
                "format": {
                    "type": "string",
                    "enum": ["csv", "xlsx", "html"],
                },
                "filename": {"type": "string"},
                "row_count": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": MAX_MODEL_TABULAR_ROWS,
                },
                "column_count": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_MODEL_TABULAR_COLUMNS,
                },
                "evidence_call_ids": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 16,
                    "uniqueItems": True,
                    "items": {"type": "string"},
                },
            },
            "required": [
                "format",
                "filename",
                "row_count",
                "column_count",
                "evidence_call_ids",
            ],
            "additionalProperties": False,
        },
        executor_id=ARTIFACT_CREATE_TABULAR_EXECUTOR_ID,
        result_ref_arguments=("evidence_refs[]",),
        artifact_policy=ArtifactPolicy(
            allowed_media_types=frozenset(
                {"text/csv", XLSX_MEDIA_TYPE, HTML_MEDIA_TYPE}
            ),
            allowed_authorships=frozenset({ArtifactAuthorship.MODEL_AUTHORED_ANALYSIS}),
            allowed_extensions=(
                CSV_ALLOWED_EXTENSIONS
                + XLSX_ALLOWED_EXTENSIONS
                + HTML_ALLOWED_EXTENSIONS
            ),
            artifact_required=True,
            max_artifact_count=1,
            max_bytes_per_artifact=MAX_MODEL_TABULAR_BYTES,
            max_total_bytes_per_call=MAX_MODEL_TABULAR_BYTES,
        ),
    )
    result_snapshot = Capability(
        id=RESULT_SNAPSHOT_CAPABILITY_ID,
        description=(
            "Create one canonical JSON artifact from the exact validated output "
            "data of one earlier successful tool result in the current run."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "result_ref": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 256,
                    "description": "The result_ref (like r3) of that result.",
                },
                "filename": {"type": "string", "minLength": 1, "maxLength": 120},
            },
            "required": ["result_ref"],
            "additionalProperties": False,
        },
        output_kind=RESULT_SNAPSHOT_OUTPUT_KIND,
        output_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string"},
                "byte_size": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_RESULT_SNAPSHOT_BYTES,
                },
                "source_call_id": {"type": "string"},
                "result_sha256": {
                    "type": "string",
                    "pattern": "^sha256:[0-9a-f]{64}$",
                },
            },
            "required": [
                "filename",
                "byte_size",
                "source_call_id",
                "result_sha256",
            ],
            "additionalProperties": False,
        },
        executor_id=RESULT_SNAPSHOT_EXECUTOR_ID,
        result_ref_arguments=("result_ref",),
        artifact_policy=ArtifactPolicy(
            allowed_media_types=frozenset({RESULT_SNAPSHOT_MEDIA_TYPE}),
            allowed_authorships=frozenset({ArtifactAuthorship.VALIDATED_TOOL_RESULT}),
            allowed_extensions=RESULT_SNAPSHOT_ALLOWED_EXTENSIONS,
            artifact_required=True,
            max_artifact_count=1,
            max_bytes_per_artifact=MAX_RESULT_SNAPSHOT_BYTES,
            max_total_bytes_per_call=MAX_RESULT_SNAPSHOT_BYTES,
        ),
    )
    artifact_list = Capability(
        id=ARTIFACT_LIST_CAPABILITY_ID,
        description=(
            "List a bounded newest-first set of safe artifact metadata from only "
            "the current conversation."
        ),
        input_schema={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        output_kind=ARTIFACT_LIST_OUTPUT_KIND,
        output_schema={
            "type": "object",
            "properties": {
                "artifacts": {
                    "type": "array",
                    "items": _artifact_summary_schema(),
                    "maxItems": MAX_MODEL_ARTIFACT_LIST_ITEMS,
                },
                "returned_count": {"type": "integer", "minimum": 0},
                "truncated": {"type": "boolean"},
            },
            "required": ["artifacts", "returned_count", "truncated"],
            "additionalProperties": False,
        },
        executor_id=ARTIFACT_LIST_EXECUTOR_ID,
    )
    artifact_read = Capability(
        id=ARTIFACT_READ_CAPABILITY_ID,
        description=(
            "Read one bounded truthful preview of an exact known artifact owned by "
            "the current agent, including the fixed Data sheet of a Daita-generated "
            "XLSX workbook."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "artifact_id": {
                    "type": "string",
                    "pattern": "^artifact-[0-9a-f]{32}$",
                }
            },
            "required": ["artifact_id"],
            "additionalProperties": False,
        },
        output_kind=ARTIFACT_READ_OUTPUT_KIND,
        output_schema={
            "type": "object",
            "properties": {
                "artifact": _artifact_summary_schema(),
                "representation": {
                    "type": "string",
                    "enum": ["utf8_text", "xlsx_data"],
                },
                "text": {"type": "string"},
                "columns": {"type": "array", "items": {"type": "string"}},
                "rows": {"type": "array", "items": {"type": "array"}},
                "total_rows": {"type": "integer", "minimum": 0},
                "returned_rows": {"type": "integer", "minimum": 0},
                "total_utf8_bytes": {"type": "integer", "minimum": 0},
                "returned_utf8_bytes": {"type": "integer", "minimum": 0},
                "truncated": {"type": "boolean"},
            },
            "required": ["artifact", "representation", "truncated"],
            "additionalProperties": False,
        },
        executor_id=ARTIFACT_READ_EXECUTOR_ID,
    )
    convert = Capability(
        id=ARTIFACT_CONVERT_CAPABILITY_ID,
        description=(
            "Convert one current-conversation Daita-generated XLSX snapshot to "
            "exact CSV without rerunning its source or routing bytes through the model."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "artifact_id": {
                    "type": "string",
                    "pattern": "^artifact-[0-9a-f]{32}$",
                },
                "format": {"type": "string", "enum": ["csv"]},
                "filename": {"type": "string", "minLength": 1, "maxLength": 120},
            },
            "required": ["artifact_id", "format"],
            "additionalProperties": False,
        },
        output_kind=ARTIFACT_CONVERT_OUTPUT_KIND,
        output_schema={
            "type": "object",
            "properties": {
                "source_artifact_id": {"type": "string"},
                "format": {"type": "string", "enum": ["csv"]},
                "filename": {"type": "string"},
                "row_count": {"type": "integer", "minimum": 0},
                "column_count": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_CSV_COLUMNS,
                },
            },
            "required": [
                "source_artifact_id",
                "format",
                "filename",
                "row_count",
                "column_count",
            ],
            "additionalProperties": False,
        },
        executor_id=ARTIFACT_CONVERT_EXECUTOR_ID,
        artifact_policy=ArtifactPolicy(
            allowed_media_types=frozenset({"text/csv"}),
            allowed_authorships=frozenset({ArtifactAuthorship.EXACT_SOURCE_DATA}),
            allowed_extensions=CSV_ALLOWED_EXTENSIONS,
            artifact_required=True,
            max_artifact_count=1,
            max_bytes_per_artifact=MAX_CSV_BYTES,
            max_total_bytes_per_call=MAX_CSV_BYTES,
        ),
    )
    file_edit = Capability(
        id=FILE_EDIT_CAPABILITY_ID,
        description=(
            "Change a local UTF-8 text file by exact text replacements, applied in "
            "order. Name the file by path, or by the result_ref of a file_read in "
            "this run to edit exactly the version you read. Each old_text must "
            "occur expected_occurrences times (default 1). The person approves the "
            "change before the file is replaced; if the file changed since, read "
            "it again rather than retrying."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "result_ref": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 256,
                    "description": "A file_read result of this file, like r3.",
                },
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 4096,
                    "description": "Or the file's path.",
                },
                "replacements": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_TEXT_EDIT_OPERATIONS,
                    "items": {
                        "type": "object",
                        "properties": {
                            "old_text": {
                                "type": "string",
                                "minLength": 1,
                                "maxLength": MAX_TEXT_EDIT_ANCHOR_BYTES,
                            },
                            "new_text": {
                                "type": "string",
                                "maxLength": MAX_TEXT_EDIT_REPLACEMENT_BYTES,
                            },
                            "expected_occurrences": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": MAX_TEXT_EDIT_OCCURRENCES,
                            },
                        },
                        "required": ["old_text", "new_text"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["replacements"],
            "additionalProperties": False,
        },
        output_kind=ARTIFACT_DELIVERY_RECEIPT_OUTPUT_KIND,
        output_schema=_receipt_schema(),
        executor_id=FILE_EDIT_EXECUTOR_ID,
        access_mode=AccessMode.NONE,
        operational_effect=OperationalEffect.CHANGE_INFRASTRUCTURE,
        result_ref_arguments=("result_ref",),
    )
    content_schema = {
        "type": "string",
        "minLength": 1,
        "maxLength": MAX_DOCUMENT_CHARACTERS,
        "description": "The whole file, as UTF-8 text.",
    }
    file_write = Capability(
        id=FILE_WRITE_CAPABILITY_ID,
        description=FILE_WRITE_DESCRIPTION,
        input_schema={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 120,
                    "description": "A flat filename with its extension, like report.md.",
                },
                "content": content_schema,
            },
            "required": ["name", "content"],
            "additionalProperties": False,
        },
        output_kind=FILE_WRITE_OUTPUT_KIND,
        output_schema={
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "byte_size": {"type": "integer"},
            },
            "required": ["name", "byte_size"],
            "additionalProperties": False,
        },
        executor_id=FILE_WRITE_EXECUTOR_ID,
        derives_call_provenance=True,
        artifact_policy=FILE_WRITE_ARTIFACT_POLICY,
    )
    file_write_disk = Capability(
        id=FILE_WRITE_DISK_CAPABILITY_ID,
        description=(
            "Write one UTF-8 text file on the person's computer."
            + _FILE_WRITE_DISK_NOTE
        ),
        input_schema={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 4096,
                    "description": (
                        "The file's path: relative to the working folder, "
                        "or absolute."
                    ),
                },
                "content": content_schema,
                "overwrite": {
                    "type": "boolean",
                    "description": "Replace an existing file at path.",
                },
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
        output_kind=ARTIFACT_DELIVERY_RECEIPT_OUTPUT_KIND,
        output_schema=_receipt_schema(),
        executor_id=FILE_WRITE_DISK_EXECUTOR_ID,
        access_mode=AccessMode.NONE,
        operational_effect=OperationalEffect.CHANGE_INFRASTRUCTURE,
    )
    save = Capability(
        id=ARTIFACT_SAVE_LOCAL_CAPABILITY_ID,
        description=(
            "Publish one committed artifact either as a collision-safe new file in "
            "an authorized destination or as an atomic replacement of only the exact "
            "unchanged local file bound into a text-edit artifact. Use only when the "
            "user explicitly asks for a download or local copy; a created artifact "
            "is already the deliverable."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "artifact_id": {
                    "type": "string",
                    "pattern": "^artifact-[0-9a-f]{32}$",
                },
                "mode": {
                    "type": "string",
                    "enum": ["create_new", "replace_bound_file"],
                },
                "destination_id": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                },
                "filename": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 120,
                },
            },
            "required": ["artifact_id", "mode"],
            "additionalProperties": False,
        },
        output_kind=ARTIFACT_DELIVERY_RECEIPT_OUTPUT_KIND,
        output_schema=_receipt_schema(),
        executor_id=ARTIFACT_SAVE_LOCAL_EXECUTOR_ID,
        access_mode=AccessMode.NONE,
        operational_effect=OperationalEffect.CHANGE_INFRASTRUCTURE,
    )
    set_location = Capability(
        id=ARTIFACT_SET_EXPORT_LOCATION_CAPABILITY_ID,
        description=(
            "Set one already authorized persistent destination as the default for "
            "future artifact exports."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "destination_id": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                }
            },
            "required": ["destination_id"],
            "additionalProperties": False,
        },
        output_kind=ARTIFACT_EXPORT_LOCATION_OUTPUT_KIND,
        output_schema=_destination_schema(),
        executor_id=ARTIFACT_SET_EXPORT_LOCATION_EXECUTOR_ID,
        access_mode=AccessMode.NONE,
        operational_effect=OperationalEffect.CHANGE_INFRASTRUCTURE,
    )
    capabilities = (
        document,
        tabular,
        result_snapshot,
        artifact_list,
        artifact_read,
        convert,
        file_write,
        *((file_edit, file_write_disk) if include_local_edit else ()),
        *((save, set_location) if include_local_delivery else ()),
    )
    views = (
        ToolView(
            name=ARTIFACT_CREATE_TOOL_NAME,
            capability_id=tabular.id,
            description=ARTIFACT_CREATE_DESCRIPTION,
            presentation=ToolPresentation(
                toolbox_id=ToolboxId.ARTIFACTS,
                load_mode=ToolLoadMode.ON_DEMAND,
                text_trust=ToolTextTrust.CODE,
                summary=(
                    "Create a derived findings table (CSV, XLSX, HTML), a Markdown "
                    "or text report document, a JSON result snapshot, or a CSV "
                    "conversion of a Daita XLSX artifact."
                ),
                when_to_use=(
                    "Use for a requested deliverable built from current-run results "
                    "or authored text, not a complete exact source export."
                ),
                keywords=(
                    "artifact",
                    "create",
                    "document",
                    "markdown",
                    "text",
                    "report",
                    "table",
                    "findings",
                    "export",
                    "csv",
                    "xlsx",
                    "html",
                    "snapshot",
                    "result",
                    "json",
                    "convert",
                ),
            ),
            mode_capability_ids=(
                ("table", tabular.id),
                ("document", document.id),
                ("tool_result", result_snapshot.id),
                ("artifact", convert.id),
            ),
            mode_argument=ARTIFACT_CREATE_SOURCE_ARGUMENT,
        ),
        ToolView(
            name=ARTIFACT_LIST_TOOL_NAME,
            capability_id=artifact_list.id,
            description=artifact_list.description,
            presentation=ToolPresentation(
                toolbox_id=ToolboxId.ARTIFACTS,
                load_mode=ToolLoadMode.PINNED,
                text_trust=ToolTextTrust.CODE,
                summary="List bounded safe metadata for current-conversation artifacts.",
                when_to_use="Use to identify an artifact created earlier in the conversation.",
                keywords=("artifact", "list", "conversation", "file"),
            ),
        ),
        ToolView(
            name=ARTIFACT_READ_TOOL_NAME,
            capability_id=artifact_read.id,
            description=artifact_read.description,
            presentation=ToolPresentation(
                toolbox_id=ToolboxId.ARTIFACTS,
                load_mode=ToolLoadMode.PINNED,
                text_trust=ToolTextTrust.CODE,
                summary="Read a bounded safe preview of one exact agent-owned artifact.",
                when_to_use=("Use with an exact known artifact ID."),
                keywords=("artifact", "read", "preview", "file"),
            ),
        ),
        ToolView(
            name=FILE_WRITE_TOOL_NAME,
            capability_id=file_write.id,
            description=FILE_WRITE_DESCRIPTION,
            presentation=ToolPresentation(
                toolbox_id=ToolboxId.FILES,
                load_mode=ToolLoadMode.PINNED,
                text_trust=ToolTextTrust.CODE,
                summary="Write a text file to your outputs, or to a path.",
                when_to_use=(
                    "Use to create or rewrite a report, notes, code or any text file."
                ),
                keywords=("file", "write", "create", "save", "text", "report"),
            ),
            # A call without path writes an output; with path, a file on disk.
            mode_capability_ids=(
                (("outputs", file_write.id), ("disk", file_write_disk.id))
                if include_local_edit
                else ()
            ),
            mode_argument="path" if include_local_edit else TOOL_MODE_ARGUMENT,
            mode_by_presence=include_local_edit,
            route_notes=(
                ((file_write_disk.id, _FILE_WRITE_DISK_NOTE),)
                if include_local_edit
                else ()
            ),
        ),
        *(
            (
                ToolView(
                    name=FILE_EDIT_TOOL_NAME,
                    capability_id=file_edit.id,
                    description=file_edit.description,
                    presentation=ToolPresentation(
                        toolbox_id=ToolboxId.FILES,
                        load_mode=ToolLoadMode.PINNED,
                        text_trust=ToolTextTrust.CODE,
                        summary="Change a local text file by exact replacements, with approval.",
                        when_to_use="Use to change, fix or update a local text file.",
                        keywords=("file", "edit", "text", "replace", "change"),
                    ),
                ),
            )
            if include_local_edit
            else ()
        ),
        *(
            (
                ToolView(
                    name=ARTIFACT_SAVE_LOCAL_TOOL_NAME,
                    capability_id=save.id,
                    description=save.description,
                    presentation=ToolPresentation(
                        toolbox_id=ToolboxId.ARTIFACTS,
                        load_mode=ToolLoadMode.ON_DEMAND,
                        text_trust=ToolTextTrust.CODE,
                        summary="Save a committed artifact locally or replace its bound local file.",
                        when_to_use=(
                            "Use only when the user explicitly asks to download or "
                            "save an artifact locally; creating one needs no save."
                        ),
                        keywords=("artifact", "save", "deliver", "local"),
                    ),
                ),
                ToolView(
                    name=ARTIFACT_SET_EXPORT_LOCATION_TOOL_NAME,
                    capability_id=set_location.id,
                    description=set_location.description,
                    presentation=ToolPresentation(
                        toolbox_id=ToolboxId.ARTIFACTS,
                        load_mode=ToolLoadMode.ON_DEMAND,
                        text_trust=ToolTextTrust.CODE,
                        summary="Set an authorized destination as the future export default.",
                        when_to_use="Use only when the user explicitly changes the persistent default.",
                        keywords=("artifact", "destination", "export", "default"),
                    ),
                ),
            )
            if include_local_delivery
            else ()
        ),
    )
    return CapabilityDeclarations(
        domain_owner_id="artifacts",
        capabilities=capabilities,
        executor_ids=tuple(item.executor_id for item in capabilities),
        tool_views=views,
    )


_EXACT_TABULAR_CAPABILITIES = frozenset({DATA_EXPORT_TABULAR_CAPABILITY_ID})
_CONVERSATION_ARTIFACT_CAPABILITIES = frozenset(
    {
        ARTIFACT_LIST_CAPABILITY_ID,
        ARTIFACT_CONVERT_CAPABILITY_ID,
    }
)
_ARTIFACT_PRODUCER_CAPABILITIES = frozenset(
    {
        DOCUMENT_CREATE_CAPABILITY_ID,
        ARTIFACT_CREATE_TABULAR_CAPABILITY_ID,
        RESULT_SNAPSHOT_CAPABILITY_ID,
        ARTIFACT_CONVERT_CAPABILITY_ID,
        FILE_EDIT_CAPABILITY_ID,
        FILE_WRITE_CAPABILITY_ID,
        FILE_WRITE_DISK_CAPABILITY_ID,
    }
)
_BASE_ARTIFACT_CAPABILITIES = frozenset(
    {
        DOCUMENT_CREATE_CAPABILITY_ID,
        ARTIFACT_CREATE_TABULAR_CAPABILITY_ID,
        RESULT_SNAPSHOT_CAPABILITY_ID,
        ARTIFACT_LIST_CAPABILITY_ID,
        ARTIFACT_READ_CAPABILITY_ID,
        ARTIFACT_CONVERT_CAPABILITY_ID,
        FILE_WRITE_CAPABILITY_ID,
    }
)
_LOCAL_DELIVERY_CAPABILITIES = frozenset(
    {ARTIFACT_SAVE_LOCAL_CAPABILITY_ID, ARTIFACT_SET_EXPORT_LOCATION_CAPABILITY_ID}
)
# Local file effects: declared only with a workspace, never in a hosted home.
LOCAL_ARTIFACT_EDIT_CAPABILITY_IDS = frozenset(
    {FILE_EDIT_CAPABILITY_ID, FILE_WRITE_DISK_CAPABILITY_ID}
)
LOCAL_ARTIFACT_EDIT_EXECUTOR_IDS = frozenset(
    {FILE_EDIT_EXECUTOR_ID, FILE_WRITE_DISK_EXECUTOR_ID}
)


class ArtifactDomainCatalog(SourceScopeCatalog, Protocol):
    async def resource_schemas(
        self,
        agent_id: str,
        source_id: str,
    ) -> tuple[ResourceSchema, ...]: ...

    async def readable_resource_ids(
        self,
        agent_id: str,
        source_ids: tuple[str, ...] = (),
    ) -> frozenset[str]: ...

    async def resource_identity(
        self,
        agent_id: str,
        resource_id: str,
    ) -> tuple[str, str, str] | None: ...

    async def admitted_model_sensitivity(
        self,
        agent_id: str,
        source_ids: tuple[str, ...] = (),
    ) -> ModelSensitivity | None: ...


class ArtifactTranscriptReader(Protocol):
    async def load(self, run_id: str) -> Transcript: ...
    async def load_analysis_evidence(
        self, agent_id: str, run_id: str
    ) -> tuple[AnalysisEvidence, ...]: ...


@dataclass(frozen=True, slots=True)
class _ValidatedArtifactEvidence:
    call: ToolCall
    block: ToolResultBlock
    capability: Capability
    output_kind: str
    data: Mapping[str, object]


def _same_current_call(
    registry: CapabilityRegistry,
    executed: ToolCall,
    current: ToolCall,
    messages: tuple[CanonicalMessage, ...],
    source_scope: EffectiveSourceScope | None,
) -> bool:
    """Match a persisted call's executed record to the call executing now.

    The executing call is either already resolved or the runtime's routed call
    before resolution; the latter is resolved by the same registry resolver,
    against the same current-run ``messages`` before the persisted call.
    """

    if executed.name != current.name:
        return False
    try:
        capability = registry.call_capability(executed.name, executed.arguments)
        expected = (
            FrozenJsonObject.from_mapping(executed.arguments),
            FrozenJsonObject.from_mapping(
                registry.target_arguments(executed.name, executed.arguments)
            ),
        )
    except KeyError:
        return False
    resolved = registry.executed_call(
        current, messages=messages, source_scope=source_scope, capability=capability
    )
    return any(
        FrozenJsonObject.from_mapping(candidate.arguments) in expected
        for candidate in (current, resolved)
    )


class ArtifactCapabilityDomain:
    """Own artifact availability, provenance, conversion, and delivery rules."""

    domain_owner_id = ARTIFACT_DOMAIN_OWNER_ID
    # These local inventory/preview contracts intentionally have AccessMode.NONE:
    # they do not grant catalog-source access. They are explicit effect-free reads.
    programmatic_read_capability_ids = frozenset(
        {ARTIFACT_LIST_CAPABILITY_ID, ARTIFACT_READ_CAPABILITY_ID}
    )

    def __init__(
        self,
        declarations: CapabilityDeclarations,
        catalog: ArtifactDomainCatalog,
        transcripts: ArtifactTranscriptReader,
        artifacts: AgentHomeArtifactStore,
        delivery: LocalArtifactDelivery | None,
        workspace: LocalWorkspaceBackend | None,
        *,
        clock: Callable[[], datetime],
    ) -> None:
        if declarations.domain_owner_id != self.domain_owner_id:
            raise ValueError("artifact declarations have the wrong domain owner")
        declared_ids = {item.id for item in declarations.capabilities}
        expected_ids = _BASE_ARTIFACT_CAPABILITIES
        if delivery is not None:
            expected_ids |= _LOCAL_DELIVERY_CAPABILITIES
        local_edit = workspace is not None and delivery is not None
        if local_edit:
            expected_ids |= LOCAL_ARTIFACT_EDIT_CAPABILITY_IDS
        if declared_ids != expected_ids:
            raise ValueError("artifact domain requires its exact capabilities")
        if bool(declared_ids & _LOCAL_DELIVERY_CAPABILITIES) != (delivery is not None):
            raise ValueError("artifact local delivery composition is inconsistent")
        if bool(declared_ids & LOCAL_ARTIFACT_EDIT_CAPABILITY_IDS) != local_edit:
            raise ValueError("artifact local edit composition is inconsistent")
        self._declarations = declarations
        self._catalog = catalog
        self._transcripts = transcripts
        self._artifacts = artifacts
        self._delivery = delivery
        self._workspace = workspace
        self._clock = clock
        self._registry: CapabilityRegistry | None = None
        self._views = tuple(declarations.tool_views)
        self._capabilities = {item.id: item for item in declarations.capabilities}

    @property
    def declarations(self) -> CapabilityDeclarations:
        return self._declarations

    def bind_capability_registry(self, registry: CapabilityRegistry) -> None:
        """Bind the host's current immutable registry between executions."""

        if not isinstance(registry, CapabilityRegistry):
            raise TypeError("artifact capability registry is invalid")
        registry.validate_declarations(self._declarations)
        self._registry = registry

    async def project(
        self,
        run: RunInput,
        session: RunSession | None = None,
    ) -> tuple[str, ...]:
        all_refs = await self._artifacts.list_refs()
        conversation_id = run.conversation_id or run.id
        refs = tuple(
            item for item in all_refs if item.conversation_id == conversation_id
        )
        has_current = any(item.run_id == run.id for item in refs)
        has_prior = any(item.run_id != run.id for item in refs)
        candidates = list(self._views)
        may_have_current_artifact = (
            has_current
            or has_prior
            or any(
                self._capabilities[view.capability_id].id
                in _ARTIFACT_PRODUCER_CAPABILITIES
                for view in candidates
            )
        )
        may_have_agent_artifact = bool(all_refs) or may_have_current_artifact
        names: list[str] = []
        for view in candidates:
            capability = self._capabilities[view.capability_id]
            if capability.id in LOCAL_ARTIFACT_EDIT_CAPABILITY_IDS and (
                self._workspace is None
                or run.origin not in USER_ORIGINS
                or run.execution_scope is not None
            ):
                continue
            if capability.id in _LOCAL_DELIVERY_CAPABILITIES and (
                run.origin not in USER_ORIGINS or run.execution_scope is not None
            ):
                continue
            if (
                capability.id in _CONVERSATION_ARTIFACT_CAPABILITIES
                and not may_have_current_artifact
            ):
                continue
            if (
                capability.id == ARTIFACT_READ_CAPABILITY_ID
                and not may_have_agent_artifact
            ):
                continue
            if (
                capability.id == ARTIFACT_SAVE_LOCAL_CAPABILITY_ID
                and not may_have_agent_artifact
            ):
                continue
            names.append(view.name)
        return tuple(names)

    project_session = project

    def normalize_arguments(
        self,
        capability: Capability,
        arguments: Mapping[str, object],
    ) -> Mapping[str, object]:
        del capability
        return arguments

    async def prepare_call(
        self,
        run: RunInput,
        call: ToolCall,
        capability: Capability,
        arguments: FrozenJsonObject,
        *,
        request_sensitivity: ModelSensitivity,
        session: RunSession | None = None,
    ) -> FrozenJsonObject:
        if capability.id == RESULT_SNAPSHOT_CAPABILITY_ID:
            return await self._prepare_result_snapshot(
                run,
                call,
                arguments,
                request_sensitivity=request_sensitivity,
            )
        del request_sensitivity
        if capability.id == FILE_WRITE_DISK_CAPABILITY_ID:
            # Every local run may write; approval follows the run's own rule, so
            # only a new file in Downloads or an export folder runs unattended.
            if self._workspace is None or self._delivery is None:
                raise CapabilityInputError(
                    "workspace_unavailable",
                    "Writing local files is unavailable for this run.",
                )
            return arguments
        if capability.id == FILE_EDIT_CAPABILITY_ID:
            if (
                self._workspace is None
                or run.origin not in USER_ORIGINS
                or run.execution_scope is not None
            ):
                raise CapabilityInputError(
                    "workspace_unavailable",
                    "Local text editing is unavailable for this run.",
                )
            token = await self._read_binding(run, arguments)
            arguments = FrozenJsonObject.from_mapping(
                {
                    **arguments.to_dict(),
                    "binding": token,
                    "replacements": [
                        {"expected_occurrences": 1, **item}
                        for item in cast(
                            tuple[Mapping[str, object], ...], arguments["replacements"]
                        )
                    ],
                }
            )
            try:
                binding = self._workspace.authenticate_file_binding(
                    run_id=run.id,
                    token=token,
                )
                text_edit_media_type(binding.relative_path)
            except LocalWorkspaceError as error:
                raise CapabilityInputError(
                    "artifact_edit_binding_invalid",
                    "The file binding is invalid or no longer available.",
                ) from error
            except ArtifactError as error:
                raise CapabilityInputError(
                    error.code, error.message, error.details
                ) from error
            return arguments
        scope = await resolve_effective_source_scope(run, self._catalog)
        supplied_source_id = arguments.get("source_id")
        if (
            supplied_source_id is not None
            and supplied_source_id not in scope.source_ids
        ):
            raise CapabilityInputError(
                "source_scope_violation",
                "This run can only access the source selected by the user.",
                {
                    "allowed_source_ids": tuple(sorted(scope.source_ids)),
                    "requested_source_id": supplied_source_id,
                },
            )
        if capability.id in {
            ARTIFACT_READ_CAPABILITY_ID,
            ARTIFACT_CONVERT_CAPABILITY_ID,
        }:
            artifact_id = arguments.get("artifact_id")
            ref = None
            if isinstance(artifact_id, str):
                ref = (
                    await self._artifacts.find_ref(artifact_id)
                    if capability.id == ARTIFACT_READ_CAPABILITY_ID
                    else await self._current_ref(run, artifact_id)
                )
            if ref is None:
                raise CapabilityInputError(
                    "artifact_missing",
                    (
                        "The requested artifact is not owned by this agent."
                        if capability.id == ARTIFACT_READ_CAPABILITY_ID
                        else "The requested artifact is not available in the current conversation."
                    ),
                    {"artifact_id": artifact_id},
                )
            if capability.id == ARTIFACT_READ_CAPABILITY_ID and ref.media_type not in {
                *TEXT_EDIT_MEDIA_TYPES,
                XLSX_MEDIA_TYPE,
                HTML_MEDIA_TYPE,
            }:
                raise CapabilityInputError(
                    "artifact_invalid_format",
                    "This artifact format does not support a model preview.",
                    {"media_type": ref.media_type},
                )
            if capability.id == ARTIFACT_CONVERT_CAPABILITY_ID and (
                ref.capability_id not in _EXACT_TABULAR_CAPABILITIES
                or ref.media_type != XLSX_MEDIA_TYPE
                or ref.provenance.authorship is not ArtifactAuthorship.EXACT_SOURCE_DATA
            ):
                raise CapabilityInputError(
                    "artifact_invalid_format",
                    "Only a Daita-generated exact XLSX artifact can be converted "
                    "to CSV.",
                    {"media_type": ref.media_type, "allowed_extensions": (".xlsx",)},
                )
        if capability.id == ARTIFACT_SAVE_LOCAL_CAPABILITY_ID:
            mode = arguments.get("mode")
            names = set(arguments)
            if mode == "create_new":
                if "destination_id" not in names or names - {
                    "artifact_id",
                    "mode",
                    "destination_id",
                    "filename",
                }:
                    raise CapabilityInputError(
                        "artifact_delivery_invalid",
                        "create_new requires one authorized destination and optional filename.",
                    )
            elif mode == "replace_bound_file":
                if names != {"artifact_id", "mode"}:
                    raise CapabilityInputError(
                        "artifact_edit_binding_invalid",
                        "replace_bound_file accepts only the committed artifact ID.",
                    )
                artifact_id = arguments.get("artifact_id")
                ref = (
                    await self._artifacts.find_ref(artifact_id)
                    if isinstance(artifact_id, str)
                    else None
                )
                if (
                    ref is None
                    or ref.capability_id != ARTIFACT_EDIT_TEXT_CAPABILITY_ID
                    or ref.provenance.local_file_binding is None
                ):
                    raise CapabilityInputError(
                        "artifact_edit_binding_invalid",
                        "replace_bound_file requires one committed bound edit artifact.",
                    )
            else:
                raise CapabilityInputError(
                    "artifact_delivery_invalid", "Artifact delivery mode is invalid."
                )
        return arguments

    async def authenticate_analysis_inputs(
        self, run: RunInput, call: ToolCall, call_ids: tuple[str, ...]
    ):
        """Authenticate source evidence without publishing or dispatching anything."""
        validated = await self._validated_current_run_evidence(
            run,
            call,
            call_ids,
            error_code="analysis_input_invalid",
            error_message="Analysis inputs require exact earlier successful owned results.",
        )
        for evidence in validated:
            for lineage in relational_lineage(evidence.data):
                source_id = lineage.get("source_id")
                if not isinstance(source_id, str):
                    continue
                current = await self._catalog.source_read_access(
                    run.agent_id, (source_id,)
                )
                access = narrowed_read_access(
                    source_id,
                    current.get(source_id, frozenset()),
                    run_read_narrowings(run),
                )
                resource_id = lineage.get("resource_id")
                touched = (
                    (resource_id,)
                    if isinstance(resource_id, str)
                    else lineage.get("resource_ids", ())
                )
                if not isinstance(touched, (list, tuple)):
                    raise CapabilityInputError(
                        "analysis_input_invalid",
                        "Input resource lineage is invalid.",
                    )
                if access is not None and any(item not in access for item in touched):
                    raise CapabilityInputError(
                        "analysis_input_revoked",
                        "Permission to read an input table was revoked.",
                    )
        return validated

    async def _validated_current_run_evidence(
        self,
        run: RunInput,
        current_call: ToolCall,
        evidence_call_ids: tuple[str, ...],
        *,
        error_code: str,
        error_message: str,
    ) -> tuple[_ValidatedArtifactEvidence, ...]:
        registry = self._registry
        if registry is None:
            raise CapabilityInputError(
                error_code,
                "Artifact evidence validation is unavailable in this runtime.",
            )
        if (
            not evidence_call_ids
            or len(evidence_call_ids) > 16
            or len(evidence_call_ids) != len(set(evidence_call_ids))
        ):
            raise CapabilityInputError(
                error_code,
                error_message,
                {"evidence_call_ids": evidence_call_ids},
            )
        try:
            transcript = await self._transcripts.load(run.id)
        except KeyError as error:
            raise CapabilityInputError(
                error_code,
                error_message,
                {"run_id": run.id},
            ) from error
        if transcript.run.agent_id != run.agent_id or transcript.run.id != run.id:
            raise CapabilityInputError(error_code, error_message)

        try:
            executed = {
                call.id: call
                for call, _ in registry.executed_tool_pairs(
                    transcript, source_scope=run.resolved_source_scope
                )
            }
        except ValueError as error:
            raise CapabilityInputError(error_code, error_message) from error
        current_positions = tuple(
            message_index
            for message_index, message in enumerate(transcript.messages)
            if message.role is MessageRole.ASSISTANT
            for candidate in message.tool_calls
            if candidate.id == current_call.id
        )
        if len(current_positions) != 1 or not _same_current_call(
            registry,
            executed[current_call.id],
            current_call,
            transcript.messages[: current_positions[0]],
            run.resolved_source_scope,
        ):
            raise CapabilityInputError(error_code, error_message)
        current_index = current_positions[0]

        validated: list[_ValidatedArtifactEvidence] = []
        for evidence_call_id in evidence_call_ids:
            evidence_calls = tuple(
                message_index
                for message_index, message in enumerate(transcript.messages)
                if message.role is MessageRole.ASSISTANT
                for candidate in message.tool_calls
                if candidate.id == evidence_call_id
            )
            evidence_results = tuple(
                (message_index, block)
                for message_index, message in enumerate(transcript.messages)
                if message.role is MessageRole.TOOL
                for block in message.content
                if isinstance(block, ToolResultBlock)
                and block.call_id == evidence_call_id
            )
            ordered = (
                len(evidence_calls) == 1
                and len(evidence_results) == 1
                and evidence_calls[0] < evidence_results[0][0] < current_index
            )
            block = evidence_results[0][1] if len(evidence_results) == 1 else None
            producer_call = executed[evidence_call_id] if evidence_calls else None
            if not evidence_calls:
                children = await self._transcripts.load_analysis_evidence(
                    run.agent_id, run.id
                )
                child = next(
                    (
                        record
                        for record in children
                        if record.kind == "child"
                        and record.evidence_id == evidence_call_id
                    ),
                    None,
                )
                if child is not None and child.facts.get("status") == "succeeded":
                    parent_id = child.facts.get("parent_call_id")
                    parent_calls = [
                        index
                        for index, message in enumerate(transcript.messages)
                        for candidate in message.tool_calls
                        if candidate.id == parent_id
                    ]
                    parent_results = [
                        (index, candidate)
                        for index, message in enumerate(transcript.messages)
                        for candidate in message.content
                        if isinstance(candidate, ToolResultBlock)
                        and candidate.call_id == parent_id
                    ]
                    ordered = (
                        len(parent_calls) == len(parent_results) == 1
                        and parent_calls[0] < parent_results[0][0] < current_index
                    )
                    facts = child.facts
                    producer_call = ToolCall(
                        id=child.evidence_id,
                        name=str(facts["tool_name"]),
                        arguments=cast(Mapping[str, object], facts["arguments"]),
                    )
                    block = ToolResultBlock(
                        call_id=child.evidence_id,
                        output=cast(Mapping[str, object], facts["result"]),
                        sensitivity=ModelSensitivity(str(facts["result_sensitivity"])),
                        sensitivity_provenance=cast(
                            Mapping[str, object], facts["sensitivity_provenance"]
                        ),
                        capability_id=str(facts["capability_id"]),
                        executor_id=str(facts["executor_id"]),
                        output_sha256=str(facts["result_digest"]),
                    )
            if (
                not ordered
                or block is None
                or block.is_error
                or block.capability_id is None
                or block.executor_id is None
                or block.output_sha256 is None
                or block.sensitivity is None
                or not block.sensitivity_provenance
            ):
                raise CapabilityInputError(
                    error_code,
                    error_message,
                    {"call_id": evidence_call_id},
                )
            assert producer_call is not None
            try:
                _view, producer_capability = registry.resolve_tool(
                    producer_call.name, capability_id=block.capability_id
                )
                if (
                    producer_capability.id != block.capability_id
                    or producer_capability.executor_id != block.executor_id
                    or block.output_sha256 != _sha256_json(block.output)
                ):
                    raise ValueError("result execution lineage differs")
                await registry.validate_arguments_async(
                    producer_capability.id,
                    registry.target_arguments(
                        producer_call.name, producer_call.arguments
                    ),
                )
                if set(block.output) not in (
                    {"kind", "data"},
                    {"kind", "data", "artifact", "delivery_status"},
                ):
                    raise ValueError("result envelope shape differs")
                output_kind = block.output.get("kind")
                result_data = block.output.get("data")
                if not isinstance(output_kind, str) or not isinstance(
                    result_data, Mapping
                ):
                    raise ValueError("result data is unavailable")
                registry.validate_output(
                    producer_capability.id,
                    ToolOutput(
                        kind=output_kind,
                        data=result_data,
                        sensitivity=block.sensitivity,
                        sensitivity_provenance=block.sensitivity_provenance,
                    ),
                )
            except (KeyError, TypeError, ValueError) as error:
                raise CapabilityInputError(
                    error_code,
                    error_message,
                    {"call_id": evidence_call_id},
                ) from error
            validated.append(
                _ValidatedArtifactEvidence(
                    call=producer_call,
                    block=block,
                    capability=producer_capability,
                    output_kind=output_kind,
                    data=result_data,
                )
            )
        return tuple(validated)

    async def _read_binding(
        self, run: RunInput, arguments: Mapping[str, object]
    ) -> str:
        """Return the binding of the file_read the edit names, or of a fresh read.

        A path with no earlier read in this run is read now; exact anchors and
        their expected counts guard the edit, and the approval rechecks drift.
        """

        call_id, path = arguments.get("result_ref"), arguments.get("path")
        if (call_id is None) == (path is None):
            raise CapabilityInputError(
                "artifact_edit_binding_invalid",
                "Name the file by result_ref or by path, not both.",
            )
        transcript = await self._transcripts.load(run.id)
        bindings = [
            data["binding"]
            for message in transcript.messages
            for block in message.content
            if isinstance(block, ToolResultBlock)
            and not block.is_error
            and block.capability_id == TEXT_READ_CAPABILITY_ID
            and isinstance(data := block.output.get("data"), Mapping)
            and isinstance(data.get("binding"), str)
            and (
                block.call_id == call_id
                if call_id is not None
                else path in (data.get("path"), data.get("qualified_path"))
            )
        ]
        if bindings:
            return cast(str, bindings[-1])
        if not isinstance(path, str):
            raise CapabilityInputError(
                "artifact_edit_binding_invalid",
                "That result_ref is not a file_read of an editable file in this run.",
            )
        assert self._workspace is not None
        try:
            # Refuse a format before reading it: a fresh read of a PDF parses it.
            text_edit_media_type(path)
            return (await self._workspace.read(run_id=run.id, path=path)).binding
        except ArtifactError as error:
            raise CapabilityInputError(
                error.code, error.message, error.details
            ) from error
        except LocalWorkspaceError as error:
            raise CapabilityInputError(
                error.code, error.message, error.details
            ) from error

    async def _prepare_result_snapshot(
        self,
        run: RunInput,
        call: ToolCall,
        arguments: FrozenJsonObject,
        *,
        request_sensitivity: ModelSensitivity,
    ) -> FrozenJsonObject:
        registry = self._registry
        if registry is None:
            raise CapabilityInputError(
                "artifact_snapshot_unavailable",
                "Result snapshot validation is unavailable in this runtime.",
            )
        evidence_call_id = arguments.get("result_ref")
        if not isinstance(evidence_call_id, str):
            raise CapabilityInputError(
                "artifact_snapshot_evidence_invalid",
                "A result snapshot requires one exact earlier call ID.",
            )
        (evidence,) = await self._validated_current_run_evidence(
            run,
            call,
            (evidence_call_id,),
            error_code="artifact_snapshot_evidence_invalid",
            error_message=(
                "Result snapshot evidence must be one earlier successful "
                "current-run result with validated execution lineage."
            ),
        )
        producer_call = evidence.call
        block = evidence.block
        producer_capability = evidence.capability
        output_kind = evidence.output_kind
        result_data = evidence.data
        assert block.sensitivity is not None
        output_provenance = result_data.get("provenance")
        if output_kind == "mcp.tool.result" and (
            not isinstance(output_provenance, Mapping)
            or output_provenance.get("output_schema_digest") == "none"
            or not isinstance(result_data.get("structured"), Mapping)
        ):
            raise CapabilityInputError(
                "artifact_snapshot_schema_unavailable",
                "The selected remote result has no admitted structured output schema.",
                {"call_id": evidence_call_id},
            )
        snapshot = serialize_result_snapshot(result_data)
        observed_at = self._clock().astimezone(UTC)
        raw_observed_at = (
            output_provenance.get("observed_at")
            if isinstance(output_provenance, Mapping)
            else result_data.get("observed_at")
        )
        if raw_observed_at is not None:
            if not isinstance(raw_observed_at, str):
                raise CapabilityInputError(
                    "artifact_snapshot_evidence_invalid",
                    "The selected result has an invalid observation time.",
                )
            try:
                observed_at = datetime.fromisoformat(raw_observed_at).astimezone(UTC)
            except ValueError as error:
                raise CapabilityInputError(
                    "artifact_snapshot_evidence_invalid",
                    "The selected result has an invalid observation time.",
                ) from error
        effective_sensitivity = max(
            block.sensitivity,
            request_sensitivity,
            key=lambda item: item.routing_rank,
        )
        prepared: dict[str, object] = dict(arguments)
        prepared.update(
            {
                "_result_data": result_data,
                "_producer_capability_id": producer_capability.id,
                "_producer_executor_id": producer_capability.executor_id,
                "_capability_contract_digest": registry.contract_digest(
                    producer_capability.id
                ),
                "_output_schema_digest": _sha256_json(
                    producer_capability.output_schema
                ),
                "_arguments_sha256": _sha256_json(producer_call.arguments),
                "_result_sha256": snapshot.sha256,
                "_observed_at": observed_at.isoformat(),
                "_result_sensitivity": effective_sensitivity.value,
                "_producer_provenance": {
                    "agent_id": run.agent_id,
                    "run_id": run.id,
                    "result_sensitivity_provenance": block.sensitivity_provenance,
                    "result_output_provenance": (
                        output_provenance
                        if isinstance(output_provenance, Mapping)
                        else {}
                    ),
                },
            }
        )
        return FrozenJsonObject.from_mapping(prepared)

    prepare_session_call = prepare_call

    async def derive_call_provenance(
        self,
        run: RunInput,
        call: ToolCall,
        capability: Capability,
        arguments: FrozenJsonObject,
        *,
        session: RunSession | None = None,
    ) -> CallProvenance:
        """Derive document evidence from this run's earlier authenticated reads."""

        del arguments, session
        registry = self._registry
        if (
            capability.id
            not in {DOCUMENT_CREATE_CAPABILITY_ID, FILE_WRITE_CAPABILITY_ID}
            or registry is None
        ):
            return CallProvenance()
        try:
            transcript = await self._transcripts.load(run.id)
        except KeyError:
            return CallProvenance()
        current = next(
            (
                index
                for index, message in enumerate(transcript.messages)
                if any(candidate.id == call.id for candidate in message.tool_calls)
            ),
            None,
        )
        if current is None:
            return CallProvenance()
        candidates: list[str] = []
        for message in transcript.messages[:current]:
            for block in message.content:
                if (
                    not isinstance(block, ToolResultBlock)
                    or block.is_error
                    or block.capability_id is None
                    or block.call_id in candidates
                ):
                    continue
                try:
                    producer = registry.capability(block.capability_id)
                except KeyError:
                    continue
                if producer.access_mode is AccessMode.READ:
                    candidates.append(block.call_id)
        selected = tuple(candidates[-16:])
        if not selected:
            return CallProvenance()
        error = "artifact_evidence_invalid"
        try:
            await self._validated_current_run_evidence(
                run, call, selected, error_code=error, error_message=error
            )
            return CallProvenance(selected)
        except CapabilityInputError:
            pass
        # One stale or revoked read must not hide the others.
        valid: list[str] = []
        for call_id in selected:
            try:
                await self._validated_current_run_evidence(
                    run, call, (call_id,), error_code=error, error_message=error
                )
            except CapabilityInputError:
                continue
            valid.append(call_id)
        return CallProvenance(tuple(valid))

    async def side_effect_plan(
        self,
        run: RunInput,
        call: ToolCall,
        capability: Capability,
        execution: ToolExecution,
        fingerprint: FrozenJsonObject,
    ) -> SideEffectPlan:
        if capability.id == FILE_WRITE_DISK_CAPABILITY_ID:
            path = fingerprint.get("path")
            size = fingerprint.get("result_byte_size")
            reason = (
                f"Replace the file “{path}” with new content ({size} bytes)?"
                if fingerprint.get("mode")
                == ArtifactDeliveryMode.REPLACE_BOUND_FILE.value
                else f"Write the new file “{path}” ({size} bytes)?"
            )
            return SideEffectPlan(
                approval_required=fingerprint.get("requires_approval") is not False,
                approval_arguments=fingerprint,
                approval_reason=reason,
            )
        if capability.id == FILE_EDIT_CAPABILITY_ID:
            assert self._delivery is not None
            return SideEffectPlan(
                approval_arguments=fingerprint,
                approval_reason=self._delivery.approval_prompt_for_bound_replacement(
                    fingerprint
                ),
            )
        if capability.id == ARTIFACT_SAVE_LOCAL_CAPABILITY_ID:
            if fingerprint.get("mode") == "replace_bound_file":
                assert self._delivery is not None
                return SideEffectPlan(
                    approval_required=True,
                    approval_arguments=fingerprint,
                    approval_reason=self._delivery.approval_prompt_for_bound_replacement(
                        fingerprint
                    ),
                )
            return SideEffectPlan(
                approval_required=fingerprint.get("requires_approval") is not False,
                approval_arguments=fingerprint,
            )
        if capability.id == ARTIFACT_SET_EXPORT_LOCATION_CAPABILITY_ID:
            assert self._delivery is not None
            return SideEffectPlan(
                approval_arguments=fingerprint,
                approval_reason=self._delivery.approval_prompt_for_default(fingerprint),
            )
        raise ValueError("artifact domain received an unsupported side effect")

    async def finalize_output(
        self,
        run: RunInput,
        call: ToolCall,
        capability: Capability,
        arguments: FrozenJsonObject,
        output: ToolOutput,
        *,
        request_sensitivity: ModelSensitivity,
        session: RunSession | None = None,
    ) -> ToolOutput:
        if output.artifact is not None:
            self._validate_artifact_summary(capability, output)
            bound_artifact = await self._bind_provenance(
                run,
                call,
                capability,
                arguments,
                output.artifact,
            )
            if (
                bound_artifact.provenance.authorship
                is ArtifactAuthorship.MODEL_AUTHORED_ANALYSIS
            ):
                bound_artifact = replace(
                    bound_artifact,
                    sensitivity=_resolved_sensitivity(
                        (
                            bound_artifact.sensitivity,
                            Sensitivity(request_sensitivity.value),
                        )
                    ),
                )
            output = replace(output, artifact=bound_artifact)
            if bound_artifact.provenance.authorship in {
                ArtifactAuthorship.MODEL_AUTHORED_ANALYSIS,
                ArtifactAuthorship.EXACT_SOURCE_DATA,
            }:
                artifact_sensitivity = ModelSensitivity(
                    bound_artifact.sensitivity.value
                )
                if output.sensitivity is None:
                    output = replace(
                        output,
                        sensitivity=artifact_sensitivity,
                        sensitivity_provenance={
                            "authority": "artifact_domain_bound_provenance",
                            "capability_id": capability.id,
                            "authorship": bound_artifact.provenance.authorship.value,
                            "evidence_call_ids": (
                                bound_artifact.provenance.evidence_call_ids
                            ),
                        },
                    )
                elif (
                    output.sensitivity.routing_rank < artifact_sensitivity.routing_rank
                ):
                    output = replace(output, sensitivity=artifact_sensitivity)
        if output.sensitivity is not None:
            return output
        # Remaining outputs describe local management state and reflect the
        # current request. An empty machine ceiling cannot query ambient sources.
        return replace(
            output,
            sensitivity=request_sensitivity,
            sensitivity_provenance={
                "authority": "artifact_domain_request_context",
                "capability_id": capability.id,
            },
        )

    finalize_session_output = finalize_output

    def normalize_error(
        self,
        call: ToolCall,
        error: BaseException,
    ) -> CapabilityFailure | None:
        if isinstance(error, LocalWorkspaceError):
            code = error.code
            if code in {"file_binding_invalid", "file_binding_expired"}:
                code = "artifact_edit_binding_invalid"
            elif code in {"file_too_large", "file_edit_timeout"}:
                code = "artifact_edit_limited"
            return CapabilityFailure(code, error.message, error.details)
        if isinstance(error, ArtifactError):
            return CapabilityFailure(error.code, error.message, error.details)
        return None

    def _validate_artifact_summary(
        self,
        capability: Capability,
        output: ToolOutput,
    ) -> None:
        draft = output.artifact
        assert draft is not None
        if draft.provenance.authorship is ArtifactAuthorship.VALIDATED_TOOL_RESULT:
            result_binding = draft.provenance.result_binding
            valid = (
                capability.id == RESULT_SNAPSHOT_CAPABILITY_ID
                and result_binding is not None
                and output.data.get("filename") == draft.suggested_filename
                and output.data.get("byte_size") == len(draft.content)
                and output.data.get("source_call_id") == result_binding.call_id
                and output.data.get("result_sha256") == result_binding.result_sha256
                and "sha256:" + sha256(draft.content).hexdigest()
                == result_binding.result_sha256
            )
            if not valid:
                raise ToolOutputValidationError(
                    "result snapshot summary differs from its execution provenance"
                )
            return
        if draft.provenance.authorship is not ArtifactAuthorship.EXACT_SOURCE_DATA:
            if capability.id == FILE_WRITE_CAPABILITY_ID and (
                output.data.get("name") != draft.suggested_filename
                or output.data.get("byte_size") != len(draft.content)
                or draft.media_type != file_write_media_type(draft.suggested_filename)
            ):
                raise ToolOutputValidationError(
                    "written file summary differs from its artifact"
                )
            if capability.id == ARTIFACT_CREATE_TABULAR_CAPABILITY_ID:
                format_name = output.data.get("format")
                expected_media_type = (
                    {
                        "csv": "text/csv",
                        "xlsx": XLSX_MEDIA_TYPE,
                        "html": HTML_MEDIA_TYPE,
                    }.get(format_name)
                    if isinstance(format_name, str)
                    else None
                )
                if (
                    expected_media_type != draft.media_type
                    or output.data.get("filename") != draft.suggested_filename
                    or output.data.get("evidence_call_ids")
                    != draft.provenance.evidence_call_ids
                ):
                    raise ToolOutputValidationError(
                        "model-authored table summary differs from its artifact"
                    )
            return
        if capability.id == ARTIFACT_CONVERT_CAPABILITY_ID:
            valid = (
                output.data.get("source_artifact_id")
                == draft.provenance.derived_from_artifact_id
                and output.data.get("format") == "csv"
                and output.data.get("filename") == draft.suggested_filename
                and output.data.get("row_count") == draft.provenance.row_count
                and output.data.get("column_count") == len(draft.provenance.columns)
            )
        else:
            raise ToolOutputValidationError(
                "exact-source artifact came from a non-export capability"
            )
        if not valid:
            raise ToolOutputValidationError(
                "artifact summary differs from its execution provenance"
            )

    async def _bind_provenance(
        self,
        run: RunInput,
        call: ToolCall,
        capability: Capability,
        arguments: Mapping[str, object],
        draft: ArtifactDraft,
    ) -> ArtifactDraft:
        provenance = draft.provenance
        if provenance.authorship is ArtifactAuthorship.VALIDATED_TOOL_RESULT:
            if capability.id != RESULT_SNAPSHOT_CAPABILITY_ID:
                raise ToolOutputValidationError(
                    "validated-result artifact came from another capability"
                )
            binding = provenance.result_binding
            result_data = arguments.get("_result_data")
            producer_provenance = arguments.get("_producer_provenance")
            if (
                binding is None
                or not isinstance(result_data, Mapping)
                or not isinstance(producer_provenance, Mapping)
                or draft.content != canonical_json(result_data).encode("utf-8")
                or draft.sensitivity is not binding.result_sensitivity
                or binding.call_id != arguments.get("result_ref")
                or binding.capability_id != arguments.get("_producer_capability_id")
                or binding.executor_id != arguments.get("_producer_executor_id")
                or binding.capability_contract_digest
                != arguments.get("_capability_contract_digest")
                or binding.output_schema_digest
                != arguments.get("_output_schema_digest")
                or binding.arguments_sha256 != arguments.get("_arguments_sha256")
                or binding.result_sha256 != arguments.get("_result_sha256")
                or binding.result_sensitivity.value
                != arguments.get("_result_sensitivity")
                or binding.producer_provenance
                != FrozenJsonObject.from_mapping(producer_provenance)
            ):
                raise ToolOutputValidationError(
                    "result snapshot differs from its validated evidence binding"
                )
            return draft
        if provenance.authorship is ArtifactAuthorship.EXACT_SOURCE_DATA:
            if capability.id == ARTIFACT_CONVERT_CAPABILITY_ID:
                return await self._bind_conversion(run, arguments, draft)
            raise ToolOutputValidationError(
                "exact-source artifact came from a non-export capability"
            )
        if provenance.authorship is not ArtifactAuthorship.MODEL_AUTHORED_ANALYSIS:
            raise ToolOutputValidationError("artifact authorship is not supported")
        # Writing an output name again makes a new version of that output (D3).
        derived_from = (
            await self._previous_output(run, draft.suggested_filename)
            if capability.id == FILE_WRITE_CAPABILITY_ID
            else None
        )
        if not provenance.evidence_call_ids:
            return replace(
                draft,
                sensitivity=_resolved_sensitivity((draft.sensitivity,)),
                provenance=ArtifactProvenance(
                    authorship=ArtifactAuthorship.MODEL_AUTHORED_ANALYSIS,
                    derived_from_artifact_id=derived_from,
                ),
            )
        evidence_results = await self._validated_current_run_evidence(
            run,
            call,
            provenance.evidence_call_ids,
            error_code="artifact_evidence_invalid",
            error_message=(
                "Artifact evidence must reference earlier successful current-run "
                "results with validated execution lineage."
            ),
        )
        bindings: dict[tuple[str, str], ArtifactResourceBinding] = {}
        sensitivities = [draft.sensitivity]
        for evidence in evidence_results:
            call_id = evidence.call.id
            block = evidence.block
            data = evidence.data
            assert block.sensitivity is not None
            sensitivities.append(Sensitivity(block.sensitivity.value))
            if evidence.output_kind not in _RELATIONAL_EVIDENCE_KINDS:
                continue
            for lineage in relational_lineage(data):
                source_id = lineage.get("source_id")
                touched = lineage.get("resource_ids")
                if not isinstance(source_id, str) or not isinstance(touched, tuple):
                    raise CapabilityInputError(
                        "invalid_argument_value",
                        "Artifact evidence source identity is unavailable.",
                        {"name": "evidence_call_ids", "call_id": call_id},
                    )
                for resource_id in touched:
                    if isinstance(resource_id, str):
                        bindings[(source_id, resource_id)] = ArtifactResourceBinding(
                            source_id=source_id, resource_id=resource_id
                        )
        return replace(
            draft,
            sensitivity=_resolved_sensitivity(tuple(sensitivities)),
            provenance=ArtifactProvenance(
                authorship=ArtifactAuthorship.MODEL_AUTHORED_ANALYSIS,
                evidence_call_ids=provenance.evidence_call_ids,
                resource_bindings=tuple(bindings[key] for key in sorted(bindings)),
                derived_from_artifact_id=derived_from,
            ),
        )

    async def _bind_conversion(
        self,
        run: RunInput,
        arguments: Mapping[str, object],
        draft: ArtifactDraft,
    ) -> ArtifactDraft:
        artifact_id = arguments.get("artifact_id")
        if not isinstance(artifact_id, str):
            raise ToolOutputValidationError(
                "artifact conversion input identity is unavailable"
            )
        source = await self._current_ref(run, artifact_id)
        if source is None:
            raise ArtifactError(
                "artifact_missing",
                "The requested artifact is not available in the current conversation.",
                {"artifact_id": artifact_id},
            )
        await self._artifacts.read_ref(source)
        provenance = draft.provenance
        parent = source.provenance
        if (
            provenance.derived_from_artifact_id != source.artifact_id
            or provenance.resource_bindings != parent.resource_bindings
            or provenance.sql_fingerprint != parent.sql_fingerprint
            or provenance.parameters_sha256 != parent.parameters_sha256
            or provenance.columns != parent.columns
            or provenance.row_count != parent.row_count
            or draft.sensitivity is not source.sensitivity
            or draft.media_type != "text/csv"
        ):
            raise ToolOutputValidationError(
                "artifact conversion differs from its verified source snapshot"
            )
        return draft

    async def _previous_output(self, run: RunInput, filename: str) -> str | None:
        """The newest ready artifact named ``filename`` in the run's unit of work:
        its conversation (a job's is its own), or a routine occurrence's run."""

        scope = run.execution_scope
        # shortcut: an occurrence is matched by its run; if occurrences ever
        # retry in new runs, list by occurrence instead.
        refs = (
            await self._artifacts.list_refs(run_id=run.id, newest_first=True)
            if scope is not None and scope.occurrence_id
            else await self._artifacts.list_refs(
                conversation_id=run.conversation_id or run.id, newest_first=True
            )
        )
        return next((ref.artifact_id for ref in refs if ref.filename == filename), None)

    async def _current_ref(self, run: RunInput, artifact_id: str) -> ArtifactRef | None:
        return next(
            (
                item
                for item in await self._artifacts.list_refs(
                    conversation_id=run.conversation_id or run.id
                )
                if item.artifact_id == artifact_id
            ),
            None,
        )


def _resolved_sensitivity(values: tuple[Sensitivity, ...]) -> Sensitivity:
    ordered = {
        Sensitivity.PUBLIC: 0,
        Sensitivity.INTERNAL: 1,
        Sensitivity.CONFIDENTIAL: 2,
        Sensitivity.RESTRICTED: 3,
        Sensitivity.UNKNOWN: 3,
    }
    selected = max(values, key=lambda item: ordered[item])
    return Sensitivity.RESTRICTED if selected is Sensitivity.UNKNOWN else selected


def _sha256_json(value: object) -> str:
    return "sha256:" + sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _tabular_export_capability(
    *, adapter_ids: tuple[str, ...], allow_arrow: bool = False
) -> Capability:
    if not adapter_ids:
        raise ValueError("exact export requires at least one source type")
    formats = ["csv", "xlsx", *(["arrow"] if allow_arrow else [])]
    return Capability(
        id=DATA_EXPORT_TABULAR_CAPABILITY_ID,
        description=(
            "Run one fresh validated read-only relational query and create one "
            + (
                "complete exact CSV, XLSX or Arrow artifact without routing rows through the "
                if allow_arrow
                else "complete exact CSV or XLSX artifact without routing rows through the "
            )
            + "model."
        ),
        input_schema={
            "type": "object",
            # Shared arguments keep data_query's exact rules: this capability
            # is data_query's file output.
            "properties": {
                "source_id": source_id_schema(),
                "resource_ids": {
                    "type": "array",
                    "items": resource_id_schema(),
                    "maxItems": 64,
                    "uniqueItems": True,
                    "readOnly": True,
                },
                "sql": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_SQL_CHARACTERS,
                },
                "parameters": {
                    "type": "array",
                    "maxItems": MAX_SQL_PARAMETERS,
                    "description": "SQLite ? values follow SQL occurrence order; PostgreSQL $1, $2, ... by index. Verify filter bindings.",
                },
                "output": {"type": "string", "enum": formats},
                "filename": {"type": "string", "minLength": 1, "maxLength": 120},
            },
            "required": ["source_id", "sql", "output"],
            "additionalProperties": False,
        },
        output_kind=TABULAR_EXPORT_OUTPUT_KIND,
        output_schema={
            "type": "object",
            "properties": {
                **(
                    {
                        "columns": {
                            "type": "array",
                            "items": {"type": "string"},
                            "maxItems": MAX_CSV_COLUMNS,
                        },
                        "column_types": {
                            "type": "array",
                            "items": {"type": "string"},
                            "maxItems": MAX_CSV_COLUMNS,
                        },
                        "byte_size": {"type": "integer", "minimum": 1},
                        "complete": {"type": "boolean"},
                        "coverage": {
                            "type": "string",
                            "enum": ["complete_query_result"],
                        },
                        "sql_fingerprint": {"type": "string"},
                        "parameters_sha256": {"type": "string"},
                    }
                    if allow_arrow
                    else {}
                ),
                "format": {"type": "string", "enum": formats},
                "adapter_id": {"type": "string", "enum": list(adapter_ids)},
                "filename": {"type": "string"},
                "source_id": {"type": "string"},
                "resource_ids": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 64,
                    "items": {"type": "string"},
                },
                # Exports stored before reads stopped binding revisions.
                "source_revision": {"type": "string"},
                "resource_revisions": {"type": "array"},
                "row_count": {"type": "integer", "minimum": 0},
                "column_count": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_CSV_COLUMNS,
                },
                **(
                    {"scratch": SCRATCH_RESULT_KEYS["scratch"]}
                    if SCRATCH_ADAPTER_ID in adapter_ids
                    else {}
                ),
            },
            "required": [
                "adapter_id",
                "format",
                "filename",
                "source_id",
                "row_count",
                "column_count",
            ],
            "additionalProperties": False,
        },
        executor_id=DATA_EXPORT_TABULAR_EXECUTOR_ID,
        access_mode=AccessMode.READ,
        artifact_policy=ArtifactPolicy(
            allowed_media_types=frozenset(
                {
                    "text/csv",
                    XLSX_MEDIA_TYPE,
                    *({ARROW_MEDIA_TYPE} if allow_arrow else set()),
                }
            ),
            allowed_authorships=frozenset({ArtifactAuthorship.EXACT_SOURCE_DATA}),
            allowed_extensions=CSV_ALLOWED_EXTENSIONS
            + XLSX_ALLOWED_EXTENSIONS
            + (ARROW_ALLOWED_EXTENSIONS if allow_arrow else ()),
            artifact_required=True,
            max_artifact_count=1,
            max_bytes_per_artifact=max(MAX_CSV_BYTES, MAX_XLSX_BYTES),
            max_total_bytes_per_call=max(MAX_CSV_BYTES, MAX_XLSX_BYTES),
        ),
    )


def _receipt_schema() -> dict[str, object]:
    types = {
        "artifact_id": "string",
        "destination_id": "string",
        "filename": "string",
        "saved_path": "string",
        "byte_size": "integer",
        "sha256": "string",
        "renamed_for_collision": "boolean",
        "delivered_at": "string",
        "mode": "string",
        "outcome": "string",
    }
    optional_types = {
        "workspace_id": "string",
        "relative_path": "string",
        "prior_physical_revision": "string",
        "result_physical_revision": "string",
        "failure_code": "string",
    }
    return {
        "type": "object",
        "properties": {
            name: {"type": kind} for name, kind in {**types, **optional_types}.items()
        },
        "required": list(types),
        "additionalProperties": False,
    }


def _artifact_summary_schema() -> dict[str, object]:
    return {
        "type": "object",
        "properties": {
            "artifact_id": {"type": "string"},
            "filename": {"type": "string"},
            "media_type": {"type": "string"},
            "byte_size": {"type": "integer", "minimum": 0},
            "sha256": {"type": "string"},
            "created_at": {"type": "string"},
            "derived_from_artifact_id": {"type": "string"},
        },
        "required": [
            "artifact_id",
            "filename",
            "media_type",
            "byte_size",
            "sha256",
            "created_at",
        ],
        "additionalProperties": False,
    }


def _destination_schema() -> dict[str, object]:
    types = {
        "destination_id": "string",
        "display_name": "string",
        "kind": "string",
        "authorization": "string",
        "availability": "string",
        "is_default": "boolean",
    }
    return {
        "type": "object",
        "properties": {name: {"type": kind} for name, kind in types.items()},
        "required": list(types),
        "additionalProperties": False,
    }


__all__ = [
    "ARTIFACT_CREATE_TABULAR_CAPABILITY_ID",
    "ARTIFACT_CREATE_TABULAR_EXECUTOR_ID",
    "ARTIFACT_CREATE_TABULAR_OUTPUT_KIND",
    "ARTIFACT_CONVERT_CAPABILITY_ID",
    "ARTIFACT_CONVERT_EXECUTOR_ID",
    "ARTIFACT_CONVERT_OUTPUT_KIND",
    "ARTIFACT_DELIVERY_RECEIPT_OUTPUT_KIND",
    "ARTIFACT_DOMAIN_OWNER_ID",
    "ARTIFACT_EXPORT_LOCATION_OUTPUT_KIND",
    "ARTIFACT_CREATE_DESCRIPTION",
    "ARTIFACT_CREATE_SOURCE_ARGUMENT",
    "ARTIFACT_CREATE_TOOL_NAME",
    "ARTIFACT_LIST_CAPABILITY_ID",
    "ARTIFACT_LIST_EXECUTOR_ID",
    "ARTIFACT_LIST_OUTPUT_KIND",
    "ARTIFACT_LIST_TOOL_NAME",
    "ARTIFACT_READ_CAPABILITY_ID",
    "ARTIFACT_READ_EXECUTOR_ID",
    "ARTIFACT_READ_OUTPUT_KIND",
    "ARTIFACT_READ_TOOL_NAME",
    "ARTIFACT_SAVE_LOCAL_CAPABILITY_ID",
    "ARTIFACT_SAVE_LOCAL_EXECUTOR_ID",
    "ARTIFACT_SAVE_LOCAL_TOOL_NAME",
    "ARTIFACT_SET_EXPORT_LOCATION_CAPABILITY_ID",
    "ARTIFACT_SET_EXPORT_LOCATION_EXECUTOR_ID",
    "ARTIFACT_SET_EXPORT_LOCATION_TOOL_NAME",
    "ArtifactCapabilityDomain",
    "ArtifactDomainCatalog",
    "DATA_EXPORT_TABULAR_EXECUTOR_ID",
    "DataExportTabularDeclarations",
    "DataExportTabularExecutor",
    "TABULAR_EXPORT_OUTPUT_KIND",
    "DOCUMENT_CREATE_CAPABILITY_ID",
    "DOCUMENT_CREATE_EXECUTOR_ID",
    "DOCUMENT_CREATE_OUTPUT_KIND",
    "ExactTabularExportBackend",
    "ExactTabularProgress",
    "ExactTabularExportResult",
    "ModelTabularArtifactExecutor",
    "RESULT_SNAPSHOT_CAPABILITY_ID",
    "RESULT_SNAPSHOT_EXECUTOR_ID",
    "RESULT_SNAPSHOT_OUTPUT_KIND",
    "ResultSnapshotExecutor",
    "artifact_capability_declarations",
    "artifact_declarations",
    "exact_export_capability_declarations",
    "exact_export_declarations",
    "resolved_exact_export_sensitivity",
]
