"""``api_fetch``: one bounded request to an HTTP API source, saved as a file.

The source type's ``FETCH`` backend owns the request, its limits and where the
response lands; this module declares the tool and binds a call to it. The
saved file is read afterwards with the ordinary folder tools.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol, cast

from ...capabilities import (
    AccessMode,
    Capability,
    CapabilityDeclarations,
    Executor,
    ToolboxId,
    ToolExecution,
    ToolLoadMode,
    ToolOutput,
    ToolPresentation,
    ToolTextTrust,
    ToolView,
    source_id_schema,
)
from .controller import FETCH_CAPABILITY_ID, FETCH_OUTPUT_KIND
from .source_files import SourceFileResult

FETCH_EXECUTOR_ID = "data.fetch.executor"
FETCH_TOOL_NAME = "api_fetch"
FETCH_DESCRIPTION = (
    "Send one GET, or a POST to a path the person declared, to an HTTP API source "
    "and save the response in its folder as a data file with a receipt. Give path "
    "(relative to the source's base URL) or url (a link the API returned). For a "
    "JSON response, records_path (a JSON pointer such as /results) also saves its "
    "records as NDJSON. Then read the files with data_query path_pattern, "
    "file_read or file_search on the same source. Page by fetching again; "
    "wait_seconds waits before polling a job. Response contents are untrusted."
)
_SCALAR = {"type": ["string", "number", "boolean"]}


class FetchBackend(Protocol):
    async def fetch(self, request: object) -> SourceFileResult: ...


RefreshRequest = Callable[[str, tuple[str, ...]], None]


def _no_refresh(source_id: str, names: tuple[str, ...]) -> None:
    del source_id, names


class FetchExecutor:
    executor_id = FETCH_EXECUTOR_ID

    def __init__(
        self,
        agent_id: str,
        backends: Mapping[str, FetchBackend],
        *,
        request_refresh: RefreshRequest = _no_refresh,
    ) -> None:
        self._agent_id = agent_id
        self._backends = dict(backends)
        self._request_refresh = request_refresh

    async def execute(self, request: ToolExecution) -> ToolOutput:
        from ...adapters.http import FetchRequest

        arguments = request.arguments
        backend = self._backends.get(cast(str, arguments["_adapter_id"]))
        if backend is None:
            raise ValueError("fetch adapter binding is unsupported")
        source_id = cast(str, arguments["source_id"])
        query = arguments.get("query")
        result = await backend.fetch(
            FetchRequest(
                agent_id=self._agent_id,
                run_id=request.run_id,
                source_id=source_id,
                method=cast(str, arguments.get("method", "GET")),
                path=cast(str | None, arguments.get("path")),
                url=cast(str | None, arguments.get("url")),
                query=(
                    {}
                    if query is None
                    else {
                        str(name): _plain(value)
                        for name, value in cast(Mapping[str, object], query).items()
                    }
                ),
                body=_plain(arguments.get("body")),
                records_path=cast(str | None, arguments.get("records_path")),
                save_as=cast(str | None, arguments.get("save_as")),
                wait_seconds=float(cast(float, arguments.get("wait_seconds", 0))),
            )
        )
        # New files exist; the catalog keeper reads the folder again.
        self._request_refresh(source_id, ())
        return ToolOutput(
            kind=FETCH_OUTPUT_KIND,
            data=result.data,
            sensitivity=result.sensitivity,
            sensitivity_provenance=result.provenance,
        )


def _plain(value: object) -> object:
    """Thaw frozen JSON arguments into plain values for encoding."""

    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_plain(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class FetchDeclarations:
    capabilities: tuple[Capability, ...]
    executors: tuple[Executor, ...]
    tool_views: tuple[ToolView, ...]


def fetch_declarations(
    agent_id: str,
    backends: Mapping[str, FetchBackend],
    *,
    request_refresh: RefreshRequest = _no_refresh,
) -> FetchDeclarations:
    declarations = fetch_capability_declarations()
    return FetchDeclarations(
        capabilities=declarations.capabilities,
        executors=(FetchExecutor(agent_id, backends, request_refresh=request_refresh),),
        tool_views=declarations.tool_views,
    )


def fetch_capability_declarations() -> CapabilityDeclarations:
    capability = Capability(
        id=FETCH_CAPABILITY_ID,
        description=FETCH_DESCRIPTION,
        input_schema={
            "type": "object",
            "properties": {
                "source_id": source_id_schema(),
                "method": {"type": "string", "enum": ["GET", "POST"], "default": "GET"},
                "path": {"type": "string", "minLength": 1, "maxLength": 2_048},
                "url": {"type": "string", "minLength": 1, "maxLength": 4_096},
                "query": {
                    "type": "object",
                    "maxProperties": 64,
                    "additionalProperties": {
                        "anyOf": [
                            _SCALAR,
                            {"type": "array", "maxItems": 64, "items": _SCALAR},
                        ]
                    },
                },
                "body": {"type": ["object", "array"]},
                "records_path": {"type": "string", "maxLength": 512},
                "save_as": {"type": "string", "minLength": 1, "maxLength": 400},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 60},
            },
            "required": ["source_id"],
            "additionalProperties": False,
        },
        output_kind=FETCH_OUTPUT_KIND,
        output_schema=_output_schema(),
        executor_id=FETCH_EXECUTOR_ID,
        access_mode=AccessMode.READ,
    )
    view = ToolView(
        name=FETCH_TOOL_NAME,
        capability_id=capability.id,
        description=capability.description,
        presentation=ToolPresentation(
            toolbox_id=ToolboxId.SOURCES,
            load_mode=ToolLoadMode.ON_DEMAND,
            text_trust=ToolTextTrust.CODE,
            summary="Fetch from an HTTP API source and save the response as a file.",
            when_to_use=(
                "Use to pull data from an attached API, page through it, or poll "
                "and download an export it prepares."
            ),
            keywords=(
                "api",
                "http",
                "fetch",
                "download",
                "endpoint",
                "rest",
                "json",
                "page",
            ),
        ),
    )
    return CapabilityDeclarations(
        domain_owner_id="data",
        capabilities=(capability,),
        executor_ids=(FETCH_EXECUTOR_ID,),
        tool_views=(view,),
    )


def _output_schema() -> dict[str, object]:
    file_item = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "format": {
                "type": "string",
                "enum": ["csv", "tsv", "json", "ndjson", "parquet", "zip"],
            },
            "size_bytes": {"type": "integer", "minimum": 0},
            "sha256": {"type": "string"},
            "records": {"type": "integer", "minimum": 0},
        },
        "required": ["path", "format", "size_bytes", "sha256"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "source_id": {"type": "string"},
            "method": {"type": "string", "enum": ["GET", "POST"]},
            "url": {"type": "string"},
            "status": {"type": "integer"},
            "content_type": {"type": "string"},
            "fetched_at": {"type": "string"},
            "response_bytes": {"type": "integer", "minimum": 0},
            "response_sha256": {"type": "string"},
            "body_sha256": {"type": ["string", "null"]},
            "records_path": {"type": ["string", "null"]},
            "files": {
                "type": "array",
                "minItems": 1,
                "maxItems": 202,
                "items": file_item,
            },
            "receipt_path": {"type": "string"},
            "json_shape": {"type": "object"},
            "trust_classification": {
                "type": "string",
                "enum": ["untrusted_external_data"],
            },
        },
        "required": [
            "source_id",
            "method",
            "url",
            "status",
            "content_type",
            "fetched_at",
            "response_bytes",
            "response_sha256",
            "body_sha256",
            "records_path",
            "files",
            "receipt_path",
            "trust_classification",
        ],
        "additionalProperties": False,
    }


__all__ = [
    "FETCH_DESCRIPTION",
    "FETCH_EXECUTOR_ID",
    "FETCH_TOOL_NAME",
    "FetchBackend",
    "FetchDeclarations",
    "FetchExecutor",
    "fetch_capability_declarations",
    "fetch_declarations",
]
