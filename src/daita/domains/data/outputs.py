"""Read and search the agent's own outputs by name: the ``name`` routes of
``file_read`` and ``file_search``.

Outputs are committed artifacts of the run's unit of work (its conversation,
or a routine occurrence's run). A name means the newest output with that
filename (D2). The data domain owns these routes because one tool's routes
share one domain, and it already owns ``file_read`` and ``file_search``; the
artifact store stays the owner of the bytes.
"""

from __future__ import annotations

import asyncio
from typing import cast

from ..._filenames import filename_matches, filename_patterns
from ...artifacts.models import ArtifactError, ArtifactRef
from ...artifacts.renderers import (
    HTML_MEDIA_TYPE,
    TEXT_EDIT_MEDIA_TYPES,
    XLSX_MEDIA_TYPE,
    read_exact_xlsx_data,
)
from ...artifacts.store import AgentHomeArtifactStore
from ...capabilities import (
    AccessMode,
    Capability,
    ToolExecution,
    ToolOutput,
    output_name_schema,
)
from ...catalog.models import Sensitivity
from ...llm.models import ModelSensitivity
from .controller import (
    OUTPUT_READ_CAPABILITY_ID,
    OUTPUT_SEARCH_CAPABILITY_ID,
    ArtifactReader,
)
from .export_capabilities import (
    ARTIFACT_READ_OUTPUT_KIND,
    MAX_MODEL_ARTIFACT_LIST_ITEMS,
    MAX_MODEL_ARTIFACT_TEXT_BYTES,
    MAX_MODEL_ARTIFACT_XLSX_ROWS,
    _artifact_summary_schema,
    _model_artifact_summary,
    _model_cell,
    _resolved_sensitivity,
)

OUTPUT_READ_EXECUTOR_ID = "data.read_output.executor"
OUTPUT_SEARCH_EXECUTOR_ID = "data.search_outputs.executor"
OUTPUT_SEARCH_OUTPUT_KIND = "data.output_search_result"
# Text a content search reads from each output.
_SEARCH_BYTES = 1024 * 1024
_EXCERPT_CHARACTERS = 200

OUTPUT_READ_NOTE = (
    " With name instead of source and path, it reads one of your outputs (a "
    "file you or a tool saved in this conversation): text up to 16 KB, or the "
    "Data sheet of a Daita workbook. Query a CSV, Parquet or XLSX output with "
    "data_query inputs {alias, name}."
)
OUTPUT_SEARCH_NOTE = (
    " With name instead of source, it lists your outputs (files saved in this "
    "conversation) whose filename matches name, a glob like *.csv or *; query "
    "then keeps those whose text contains it."
)
_READABLE = frozenset({*TEXT_EDIT_MEDIA_TYPES, HTML_MEDIA_TYPE, XLSX_MEDIA_TYPE})


def output_read_capability() -> Capability:
    return Capability(
        id=OUTPUT_READ_CAPABILITY_ID,
        description=(
            "Read one of your outputs by name: a file saved in this conversation, "
            "the newest with that name. Text up to 16 KB, or the Data sheet of a "
            "Daita workbook. Query a CSV, Parquet or XLSX output with data_query "
            "inputs {alias, name}."
        ),
        input_schema={
            "type": "object",
            "properties": {"name": output_name_schema()},
            "required": ["name"],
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
        executor_id=OUTPUT_READ_EXECUTOR_ID,
        # Reading the agent's own outputs grants no source access.
        access_mode=AccessMode.NONE,
    )


def output_search_capability() -> Capability:
    return Capability(
        id=OUTPUT_SEARCH_CAPABILITY_ID,
        description=(
            "List your outputs (files saved in this conversation), newest first, "
            "whose filename matches name, a glob like *.csv or *; query keeps "
            "those whose text contains it."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "name": {
                    **output_name_schema(),
                    "description": "A filename or glob, like *.md or *.",
                },
                "query": {"type": "string", "minLength": 1, "maxLength": 512},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
        output_kind=OUTPUT_SEARCH_OUTPUT_KIND,
        output_schema={
            "type": "object",
            "properties": {
                "outputs": {
                    "type": "array",
                    "maxItems": MAX_MODEL_ARTIFACT_LIST_ITEMS,
                    "items": {
                        "type": "object",
                        "properties": {
                            "artifact": _artifact_summary_schema(),
                            "line": {"type": "integer", "minimum": 1},
                            "excerpt": {"type": "string"},
                        },
                        "required": ["artifact"],
                        "additionalProperties": False,
                    },
                },
                "returned_count": {"type": "integer", "minimum": 0},
                "truncated": {"type": "boolean"},
            },
            "required": ["outputs", "returned_count", "truncated"],
            "additionalProperties": False,
        },
        executor_id=OUTPUT_SEARCH_EXECUTOR_ID,
        access_mode=AccessMode.NONE,
    )


async def prepare_output_call(
    artifacts: ArtifactReader | None,
    run: object,
    capability_id: str,
    arguments: dict[str, object],
) -> dict[str, object]:
    """Bind a name to exact artifacts of the run's unit of work before I/O."""

    from ...capabilities import CapabilityInputError
    from ...loop.models import RunInput

    assert isinstance(run, RunInput)
    if artifacts is None:
        raise CapabilityInputError(
            "artifact_missing", "Outputs are unavailable to this agent."
        )
    name = cast(str, arguments["name"])
    if capability_id == OUTPUT_READ_CAPABILITY_ID:
        ref = await artifacts.find_output(name, run)
        if ref is None:
            raise CapabilityInputError(
                "artifact_missing",
                f"No output named {name} in this conversation; file_search with "
                "name=* lists them.",
                {"name": name},
            )
        if ref.media_type not in _READABLE:
            raise CapabilityInputError(
                "artifact_invalid_format",
                f"{name} is {ref.media_type}, which file_read does not show; "
                "query tabular outputs with data_query inputs {alias, name}.",
                {"media_type": ref.media_type},
            )
        return {**arguments, "_artifact_id": ref.artifact_id}
    try:
        filename_patterns(name)
    except ValueError as error:
        raise CapabilityInputError(
            "artifact_missing", f"That name is too broad: {error}.", {"name": name}
        ) from None
    newest: dict[str, ArtifactRef] = {}
    for ref in await artifacts.list_outputs(run):
        if filename_matches(ref.filename, name):
            newest.setdefault(ref.filename, ref)
    selected = tuple(newest.values())
    return {
        **arguments,
        "_artifact_ids": tuple(ref.artifact_id for ref in selected),
    }


class OutputReadExecutor:
    executor_id = OUTPUT_READ_EXECUTOR_ID

    def __init__(self, artifacts: AgentHomeArtifactStore) -> None:
        self._artifacts = artifacts

    async def execute(self, request: ToolExecution) -> ToolOutput:
        payload = await self._artifacts.read(
            cast(str, request.arguments["_artifact_id"])
        )
        ref = payload.ref
        sensitivity = ModelSensitivity(_resolved_sensitivity((ref.sensitivity,)).value)
        provenance = {"authority": "committed_artifact", "artifact_id": ref.artifact_id}
        summary = _model_artifact_summary(ref)
        if ref.media_type == XLSX_MEDIA_TYPE:
            try:
                data = await asyncio.to_thread(
                    read_exact_xlsx_data,
                    payload.content,
                    expected_authorship=ref.provenance.authorship,
                )
            except ArtifactError as error:
                raise ArtifactError(
                    "artifact_invalid_format",
                    "Only a Daita workbook has a Data sheet to show; query this "
                    "workbook with data_query inputs {alias, name}.",
                    {"media_type": ref.media_type},
                ) from error
            rows = data.rows[:MAX_MODEL_ARTIFACT_XLSX_ROWS]
            return ToolOutput(
                kind=ARTIFACT_READ_OUTPUT_KIND,
                sensitivity=sensitivity,
                sensitivity_provenance=provenance,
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
        try:
            payload.content.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ArtifactError(
                "artifact_invalid_format",
                "This output is not valid UTF-8 text.",
                {"media_type": ref.media_type},
            ) from error
        preview_bytes = payload.content[:MAX_MODEL_ARTIFACT_TEXT_BYTES]
        try:
            preview = preview_bytes.decode("utf-8")
        except UnicodeDecodeError as error:
            preview_bytes = preview_bytes[: error.start]
            preview = preview_bytes.decode("utf-8")
        return ToolOutput(
            kind=ARTIFACT_READ_OUTPUT_KIND,
            sensitivity=sensitivity,
            sensitivity_provenance=provenance,
            data={
                "artifact": summary,
                "representation": "utf8_text",
                "text": preview,
                "total_utf8_bytes": len(payload.content),
                "returned_utf8_bytes": len(preview_bytes),
                "truncated": len(preview_bytes) < len(payload.content),
            },
        )


def output_executors(
    artifacts: AgentHomeArtifactStore,
) -> tuple[OutputSearchExecutor, OutputReadExecutor]:
    """The executors of the name routes, kept out of the folder read path."""

    return OutputSearchExecutor(artifacts), OutputReadExecutor(artifacts)


class OutputSearchExecutor:
    executor_id = OUTPUT_SEARCH_EXECUTOR_ID

    def __init__(self, artifacts: AgentHomeArtifactStore) -> None:
        self._artifacts = artifacts

    async def execute(self, request: ToolExecution) -> ToolOutput:
        query = cast(str | None, request.arguments.get("query"))
        matches: list[dict[str, object]] = []
        seen: list[Sensitivity] = []
        truncated = False
        for artifact_id in cast(tuple[str, ...], request.arguments["_artifact_ids"]):
            if len(matches) == MAX_MODEL_ARTIFACT_LIST_ITEMS:
                truncated = True
                break
            ref = await self._artifacts.find_ref(artifact_id)
            match: dict[str, object] = {"artifact": _model_artifact_summary(ref)}
            if query is not None:
                if ref.media_type not in {*TEXT_EDIT_MEDIA_TYPES, HTML_MEDIA_TYPE}:
                    continue
                content = (await self._artifacts.read_ref(ref)).content
                text = content[:_SEARCH_BYTES].decode("utf-8", "ignore")
                found = next(
                    (
                        (number, line)
                        for number, line in enumerate(text.splitlines(), 1)
                        if query in line
                    ),
                    None,
                )
                if found is None:
                    continue
                match["line"] = found[0]
                match["excerpt"] = found[1][:_EXCERPT_CHARACTERS]
            seen.append(ref.sensitivity)
            matches.append(match)
        return ToolOutput(
            kind=OUTPUT_SEARCH_OUTPUT_KIND,
            sensitivity=ModelSensitivity(
                _resolved_sensitivity(tuple(seen) or (Sensitivity.PUBLIC,)).value
            ),
            sensitivity_provenance={
                "authority": "committed_artifact_metadata",
                "conversation_id": request.conversation_id or request.run_id,
            },
            data={
                "outputs": tuple(matches),
                "returned_count": len(matches),
                "truncated": truncated,
            },
        )
