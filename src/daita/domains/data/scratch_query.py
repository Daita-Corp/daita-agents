"""data_query over the scratchpad: reads, saves and exports of scratch tables.

The controller prepares every call (area, readable tables, sensitivity and the
lineage of what it reads); this module runs it in that area and shapes the
result. Saves need no approval: a scratch table is working data inside Daita,
not an external effect (invariant 5).
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from hashlib import sha256
from typing import cast

from ..._json import FrozenJsonObject, canonical_json
from ...adapters.local_file_query import (
    LocalFileQueryLimits,
    QueryFile,
    QueryRelation,
)
from ...artifacts.models import (
    ArtifactAuthorship,
    ArtifactDraft,
    ArtifactError,
    ArtifactProvenance,
    ArtifactResourceBinding,
    Sensitivity,
    canonical_artifact_filename,
)
from ...artifacts.renderers import (
    ARROW_ALLOWED_EXTENSIONS,
    ARROW_MEDIA_TYPE,
    CSV_ALLOWED_EXTENSIONS,
    XLSX_ALLOWED_EXTENSIONS,
    XLSX_MEDIA_TYPE,
    ExactArrowRenderer,
    ExactCsvRenderer,
    ExactXlsxProvenance,
    ExactXlsxRenderer,
)
from ...artifacts.store import AgentHomeArtifactStore
from ...capabilities import SCRATCHPAD_SOURCE_ID, ToolExecution, ToolOutput
from ...llm.models import ModelSensitivity
from ...run_modes import MODE_POLICIES
from .controller import DATA_QUERY_EVIDENCE_KIND
from .scratchpad import (
    MAX_LINEAGE,
    SCRATCH_ADAPTER_ID,
    TABLE_NAME_PATTERN,
    Scratchpad,
    merged_lineage,
    table_record,
)

SAVE_AS_RULE: dict[str, object] = {
    "type": "string",
    "pattern": TABLE_NAME_PATTERN,
    "description": (
        "Keep the complete result as a scratchpad table of this name, "
        "replacing one of the same name; the result shows a preview."
    ),
}
# A save reports the table it kept; a scratchpad read names each table it read
# and when that table's data was read from its sources.
SCRATCH_RESULT_KEYS: dict[str, object] = {
    "saved": {"type": "object"},
    "scratch": {"type": "array", "items": {"type": "object"}},
}
# Rows a save shows; the table holds all of them.
SAVE_PREVIEW_ROWS = 10
_SAVE_PREVIEW_BYTES = 8_192
_READ_ROWS = 100
_READ_BYTES = 16_384
# Saved source rows enter the area as this relation.
SOURCE_ROWS = "source_rows"


def scratch_limits(
    request: ToolExecution, rows: int, size: int
) -> LocalFileQueryLimits:
    return LocalFileQueryLimits(
        max_query_seconds=MODE_POLICIES[request.run_mode].query_statement_seconds,
        max_result_rows=rows,
        max_result_bytes=size,
    )


def save_budget(request: ToolExecution) -> tuple[int, int]:
    """Rows and bytes one save may read from a source in this run's mode."""

    policy = MODE_POLICIES[request.run_mode]
    return policy.scratch_save_rows, policy.scratch_save_bytes


class ScratchQueries:
    """Run prepared scratchpad calls in their area."""

    def __init__(
        self, scratchpad: Scratchpad, artifacts: AgentHomeArtifactStore | None = None
    ):
        self._scratchpad = scratchpad
        self._artifacts = artifacts

    @property
    def scratchpad(self) -> Scratchpad:
        return self._scratchpad

    async def read(self, request: ToolExecution) -> ToolOutput:
        """One data_query (output=rows) on the scratchpad, saved when save_as is set."""

        arguments = request.arguments
        if "save_as" in arguments:
            payload = await self.save(
                request,
                relations=(),
                canonical_sql=cast(str, arguments["sql"]),
                sql_fingerprint=cast(str, arguments["_sql_fingerprint"]),
                lineage=(),
            )
        else:
            payload = await self._scratchpad.run(
                cast(str, arguments["_scratch_area"]),
                relations=(),
                canonical_sql=cast(str, arguments["sql"]),
                sql_fingerprint=cast(str, arguments["_sql_fingerprint"]),
                readable=cast(tuple[str, ...], arguments["_scratch_tables"]),
                limits=scratch_limits(request, _READ_ROWS, _READ_BYTES),
                max_bytes=MODE_POLICIES[request.run_mode].scratch_area_bytes,
            )
        data = {
            "adapter_id": SCRATCH_ADAPTER_ID,
            "source_id": SCRATCHPAD_SOURCE_ID,
            "canonical_sql": payload["canonical_sql"],
            "columns": payload["columns"],
            "rows": payload["rows"],
            "returned_rows": payload["returned_rows"],
            "total_rows": payload["observed_rows"],
            "row_limit": payload["row_limit"],
            "byte_limit": payload["byte_limit"],
            "utf8_bytes": payload["utf8_bytes"],
            "truncated": payload["truncated"],
            "truncation_reasons": payload["truncation_reasons"],
            "sql_fingerprint": payload["sql_fingerprint"],
            "resource_ids": (),
            "tables_touched": (),
            "timing": {
                "statement_timeout_ms": int(
                    MODE_POLICIES[request.run_mode].query_statement_seconds * 1_000
                )
            },
            "trust_classification": "untrusted_external_data",
            **self.result_facts(request, payload),
        }
        read_at = [
            item["read_at"]
            for item in cast(list[dict[str, object]], data.get("scratch", []))
        ]
        data["read_at"] = (
            min(cast(list[str], read_at))
            if read_at
            else self._scratchpad.now().isoformat()
        )
        return ToolOutput(kind=DATA_QUERY_EVIDENCE_KIND, data=data)

    async def query(
        self,
        request: ToolExecution,
        relations: tuple[QueryRelation | QueryFile, ...],
        canonical_sql: str,
        sql_fingerprint: str,
    ) -> FrozenJsonObject:
        """One bounded SELECT over ``relations`` and the area's readable tables."""

        arguments = request.arguments
        return await self._scratchpad.run(
            cast(str, arguments["_scratch_area"]),
            relations=relations,
            canonical_sql=canonical_sql,
            sql_fingerprint=sql_fingerprint,
            readable=cast(tuple[str, ...], arguments["_scratch_tables"]),
            limits=scratch_limits(request, _READ_ROWS, _READ_BYTES),
            max_bytes=MODE_POLICIES[request.run_mode].scratch_area_bytes,
        )

    async def artifact_file(self, alias: str, item: Mapping[str, object]) -> QueryFile:
        """One CSV, Parquet or XLSX artifact input, as a relation named by alias."""

        if self._artifacts is None:
            raise ArtifactError(
                "artifact_missing", "Artifacts are unavailable to this agent."
            )
        ref = await self._artifacts.find_ref(cast(str, item["artifact_id"]))
        payload = await self._artifacts.read_ref(ref)
        return QueryFile(
            alias,
            cast(str, item["_format"]),
            payload.content,
            cast(str | None, item.get("_sheet")),
            ref.filename,
        )

    def result_facts(
        self, request: ToolExecution, payload: Mapping[str, object]
    ) -> dict[str, object]:
        """What a result adds: the table it saved, and each table it read with its read time."""

        arguments = request.arguments
        key = cast(str, arguments["_scratch_area"])
        known = self._scratchpad.cached(key)
        facts: dict[str, object] = {}
        read = cast(tuple[str, ...], arguments.get("_scratch_read", ()))
        if read:
            facts["scratch"] = [known[name].summary() for name in read if name in known]
        else:
            facts["scratch"] = []
        if "saved" in payload:
            saved = dict(cast(Mapping[str, object], payload["saved"]))
            table = known.get(cast(str, saved["table"]))
            if table is not None:
                saved["read_at"] = table.record["read_at"]
            facts["saved"] = saved
        if not facts["scratch"]:
            del facts["scratch"]
        return facts

    async def save(
        self,
        request: ToolExecution,
        *,
        relations: tuple[QueryRelation | QueryFile, ...],
        canonical_sql: str,
        sql_fingerprint: str,
        lineage: tuple[Mapping[str, object], ...],
    ) -> FrozenJsonObject:
        """Save one SELECT over ``relations`` and the readable tables as save_as."""

        arguments = request.arguments
        merged = merged_lineage(
            cast(
                tuple[Mapping[str, object], ...], arguments.get("_scratch_lineage", ())
            ),
            tuple(lineage),
        )
        record = table_record(
            created_at=self._scratchpad.now(),
            lineage=merged,
            sensitivity=ModelSensitivity(cast(str, arguments["_scratch_sensitivity"])),
            sources=cast(tuple[str, ...], arguments.get("_scratch_sources", ())),
            run_id=request.run_id,
            call_id=request.call_id,
            sql=canonical_sql,
        )
        return await self._scratchpad.run(
            cast(str, arguments["_scratch_area"]),
            relations=relations,
            canonical_sql=canonical_sql,
            sql_fingerprint=sql_fingerprint,
            readable=cast(tuple[str, ...], arguments["_scratch_tables"]),
            limits=scratch_limits(request, SAVE_PREVIEW_ROWS, _SAVE_PREVIEW_BYTES),
            max_bytes=MODE_POLICIES[request.run_mode].scratch_area_bytes,
            save=cast(str, arguments["save_as"]),
            record=record,
        )

    def record(
        self, request: ToolExecution, lineage: tuple[Mapping[str, object], ...]
    ) -> dict[str, object]:
        """The record of a table saved by a worker this module does not run."""

        arguments = request.arguments
        return table_record(
            created_at=self._scratchpad.now(),
            lineage=merged_lineage(
                cast(
                    tuple[Mapping[str, object], ...],
                    arguments.get("_scratch_lineage", ()),
                ),
                lineage,
            ),
            sensitivity=ModelSensitivity(cast(str, arguments["_scratch_sensitivity"])),
            sources=cast(tuple[str, ...], arguments.get("_scratch_sources", ())),
            run_id=request.run_id,
            call_id=request.call_id,
            sql=cast(str, arguments["sql"]),
        )

    async def export(
        self,
        request: ToolExecution,
        *,
        kind: str,
        max_rows: int,
        max_columns: int,
        max_bytes: int,
        max_seconds: float,
    ) -> ToolOutput:
        """Export one scratchpad SELECT in full as a CSV, XLSX or Arrow artifact."""

        arguments = request.arguments
        format_name = cast(str, arguments["output"])
        filename = cast(str | None, arguments.get("filename"))
        key = cast(str, arguments["_scratch_area"])
        payload = await self._scratchpad.run(
            key,
            relations=(),
            canonical_sql=cast(str, arguments["sql"]),
            sql_fingerprint=cast(str, arguments["_sql_fingerprint"]),
            readable=cast(tuple[str, ...], arguments["_scratch_tables"]),
            limits=LocalFileQueryLimits(
                max_query_seconds=MODE_POLICIES[
                    request.run_mode
                ].query_statement_seconds,
                max_result_rows=max_rows,
                max_result_bytes=min(max_bytes, 64 * 1_024 * 1_024),
                max_result_columns=max_columns,
            ),
            max_bytes=MODE_POLICIES[request.run_mode].scratch_area_bytes,
        )
        columns = cast(tuple[str, ...], payload["columns"])
        rows = cast(tuple[Mapping[str, object], ...], payload["rows"])
        if payload["truncated"]:
            reason = cast(tuple[str, ...], payload["truncation_reasons"])[0]
            raise ArtifactError(
                "artifact_incomplete_export",
                "The scratchpad export passed its row or byte bound; nothing "
                "was exported.",
                {
                    "reason": reason,
                    "limit": payload[reason],
                    "completed_rows": len(rows),
                    "completed_columns": len(columns),
                    "completed_bytes": cast(int, payload["utf8_bytes"]),
                },
            )
        sensitivity = ModelSensitivity(cast(str, arguments["_scratch_sensitivity"]))
        bindings = self._bindings(key, arguments)
        parameters_sha256 = "sha256:" + sha256(canonical_json(()).encode()).hexdigest()
        sql_fingerprint = cast(str, payload["sql_fingerprint"])
        renderer: ExactCsvRenderer | ExactArrowRenderer | ExactXlsxRenderer
        if format_name == "csv":
            renderer = ExactCsvRenderer(
                columns,
                max_rows=max_rows,
                max_columns=max_columns,
                max_bytes=max_bytes,
                max_seconds=max_seconds,
            )
        elif format_name == "arrow":
            renderer = ExactArrowRenderer(
                columns,
                max_rows=max_rows,
                max_columns=max_columns,
                max_bytes=max_bytes,
                max_seconds=max_seconds,
            )
        else:
            renderer = ExactXlsxRenderer(
                columns,
                provenance=ExactXlsxProvenance(
                    source_id=SCRATCHPAD_SOURCE_ID,
                    resource_ids=tuple(item.resource_id for item in bindings),
                    sql_fingerprint=sql_fingerprint,
                    parameters_sha256=parameters_sha256,
                    sensitivity=Sensitivity(sensitivity.value),
                    created_at=self._scratchpad.now(),
                ),
                max_rows=max_rows,
                max_columns=max_columns,
                max_bytes=max_bytes,
                max_seconds=max_seconds,
            )
        for row in rows:
            renderer.append(tuple(row[name] for name in columns))
        content = renderer.finish()
        media_type, extensions = {
            "csv": ("text/csv", CSV_ALLOWED_EXTENSIONS),
            "xlsx": (XLSX_MEDIA_TYPE, XLSX_ALLOWED_EXTENSIONS),
            "arrow": (ARROW_MEDIA_TYPE, ARROW_ALLOWED_EXTENSIONS),
        }[format_name]
        safe_filename = canonical_artifact_filename(
            filename or f"export.{format_name}", media_type, extensions
        )
        draft = ArtifactDraft(
            content=content,
            suggested_filename=safe_filename,
            media_type=media_type,
            sensitivity=Sensitivity(sensitivity.value),
            provenance=ArtifactProvenance(
                authorship=ArtifactAuthorship.EXACT_SOURCE_DATA,
                resource_bindings=bindings,
                sql_fingerprint=sql_fingerprint,
                parameters_sha256=parameters_sha256,
                columns=columns,
                row_count=len(rows),
            ),
        )
        data: dict[str, object] = {
            "adapter_id": SCRATCH_ADAPTER_ID,
            "format": format_name,
            "filename": safe_filename,
            "source_id": SCRATCHPAD_SOURCE_ID,
            "resource_ids": tuple(item.resource_id for item in bindings),
            "row_count": len(rows),
            "column_count": len(columns),
            **self.result_facts(request, payload),
        }
        if format_name == "arrow":
            assert isinstance(renderer, ExactArrowRenderer)
            data.update(
                {
                    "columns": columns,
                    "column_types": renderer.column_types,
                    "byte_size": len(content),
                    "complete": True,
                    "coverage": "complete_query_result",
                    "sql_fingerprint": sql_fingerprint,
                    "parameters_sha256": parameters_sha256,
                }
            )
        return ToolOutput(
            kind=kind,
            data=data,
            artifact=draft,
            sensitivity=sensitivity,
            sensitivity_provenance={
                "authority": "scratchpad_tables",
                "tables": cast(tuple[str, ...], arguments.get("_scratch_read", ())),
            },
        )

    def _bindings(
        self, key: str, arguments: Mapping[str, object]
    ) -> tuple[ArtifactResourceBinding, ...]:
        """The tables an export read, and the source tables those came from."""

        known = self._scratchpad.cached(key)
        pairs: set[tuple[str, str]] = set()
        for name in cast(tuple[str, ...], arguments.get("_scratch_read", ())):
            pairs.add(
                (
                    SCRATCHPAD_SOURCE_ID,
                    "resource:sha256:" + sha256(f"{key}/{name}".encode()).hexdigest(),
                )
            )
            table = known.get(name)
            for item in () if table is None else table.lineage:
                for resource_id in cast(tuple[str, ...], item.get("resource_ids", ())):
                    pairs.add((str(item["source_id"]), str(resource_id)))
        if not pairs:
            pairs.add(
                (
                    SCRATCHPAD_SOURCE_ID,
                    "resource:sha256:" + sha256(key.encode()).hexdigest(),
                )
            )
        return tuple(
            ArtifactResourceBinding(source_id, resource_id)
            for source_id, resource_id in sorted(pairs)[:MAX_LINEAGE]
        )


def artifact_lineage(
    bindings: tuple[ArtifactResourceBinding, ...], created_at: datetime
) -> tuple[Mapping[str, object], ...]:
    """An artifact input's sources, as the lineage of a table saved from it."""

    by_source: dict[str, list[str]] = {}
    for item in bindings:
        if item.source_id != SCRATCHPAD_SOURCE_ID:
            by_source.setdefault(item.source_id, []).append(item.resource_id)
    return tuple(
        {
            "source_id": source_id,
            "read_at": created_at.isoformat(),
            "resource_ids": tuple(sorted(resources)),
        }
        for source_id, resources in sorted(by_source.items())
    )
