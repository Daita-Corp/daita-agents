"""Run one bounded DuckDB local-file query in one private child process."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import ctypes
import json
import math
import multiprocessing
import os
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime, time as datetime_time, timedelta
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from uuid import UUID

from .._installation import repair_guidance
from .._json import FrozenJsonObject, canonical_json
from ..run_modes import MAX_QUERY_STATEMENT_SECONDS
from .local_documents import DocumentReadError

if TYPE_CHECKING:
    from multiprocessing.connection import _ConnectionBase
    from typing import TypeAlias

    _PipeEndpoint: TypeAlias = _ConnectionBase[Any, Any]

    from .local_workspace import LocalFileQueryManifest

_MIB = 1_024 * 1_024
_GIB = 1_024 * _MIB
_PROTOCOL = "daita.local_file_query.v1"
_DUCKDB_VERSION = "1.5.5"
_MAX_REQUEST_BYTES = 512 * 1_024
# The worker message envelope beyond the result rows' own byte limit.
_RESPONSE_OVERHEAD_BYTES = 16 * 1_024
# Internal source reads (combined-query inputs, catalog discovery) may return
# more rows than one model-visible result; they are never shown to a model.
_MAX_READ_ROWS = 100_000
_MAX_READ_BYTES = 64 * _MIB
# describe() bounds only its schema output.
_MAX_DESCRIBE_BYTES = 4 * _MIB
_JOIN_CHECK_SECONDS = 5.0
# Starting the worker and binding its inputs, before the query's own time starts.
_WORKER_START_SECONDS = 30.0
_MAX_COLUMN_NAME_BYTES = 256
_MAX_VALUE_DEPTH = 16
_POLL_SECONDS = 0.01


class LocalFileQueryError(RuntimeError):
    """One normalized query-boundary failure without engine path leakage."""

    def __init__(
        self,
        code: str,
        message: str,
        details: dict[str, object] | None = None,
    ) -> None:
        if not isinstance(code, str) or not code:
            raise ValueError("file-query error code must be non-empty text")
        if not isinstance(message, str) or not message:
            raise ValueError("file-query error message must be non-empty text")
        self.code = code
        self.message = message
        self.details = FrozenJsonObject.from_mapping(details or {})
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class LocalFileQueryLimits:
    """Code-owned worker, engine, spill, and model-projection limits."""

    max_query_seconds: float = 30.0
    max_result_rows: int = 100
    max_result_bytes: int = 48 * 1_024
    max_result_columns: int = 128
    duckdb_memory_bytes: int = 256 * _MIB
    max_spill_bytes: int = 2 * _GIB
    max_worker_rss_bytes: int = 1_536 * _MIB
    duckdb_threads: int = 2

    def __post_init__(self) -> None:
        integer_bounds = (
            (self.max_result_rows, "max_result_rows", 1, _MAX_READ_ROWS),
            (self.max_result_bytes, "max_result_bytes", 2, _MAX_READ_BYTES),
            (self.max_result_columns, "max_result_columns", 1, 512),
            (
                self.duckdb_memory_bytes,
                "duckdb_memory_bytes",
                64 * _MIB,
                512 * _MIB,
            ),
            (self.max_spill_bytes, "max_spill_bytes", _MIB, 2 * _GIB),
            (
                self.max_worker_rss_bytes,
                "max_worker_rss_bytes",
                256 * _MIB,
                2 * _GIB,
            ),
            (self.duckdb_threads, "duckdb_threads", 1, 4),
        )
        for value, name, minimum, maximum in integer_bounds:
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or not minimum <= value <= maximum
            ):
                raise ValueError(f"{name} is outside its code-owned bound")
        if (
            not isinstance(self.max_query_seconds, (int, float))
            or isinstance(self.max_query_seconds, bool)
            or not 0.01 <= float(self.max_query_seconds) <= MAX_QUERY_STATEMENT_SECONDS
        ):
            raise ValueError("max_query_seconds is outside its code-owned bound")


def _response_bound(max_result_bytes: int) -> int:
    return max_result_bytes + _RESPONSE_OVERHEAD_BYTES


@dataclass(frozen=True, slots=True)
class QueryRelation:
    """One named in-memory input relation: its columns and bounded JSON rows."""

    name: str
    columns: tuple[str, ...]
    rows: tuple[Mapping[str, object], ...]


@dataclass(frozen=True, slots=True)
class QueryFile:
    """One named input relation read from file bytes: csv or parquet by DuckDB,
    or one sheet of an xlsx workbook (the only sheet when ``sheet`` is None)."""

    name: str
    format: str
    content: bytes
    sheet: str | None = None
    # How a workbook's errors name it, like report.xlsx; the alias otherwise.
    display: str | None = None


# The database file inside one scratchpad area directory.
AREA_DATABASE = "area.duckdb"
# The layout of the records inside an area file. An area of another layout is
# unreadable and is removed, never migrated: it is working space.
AREA_FORMAT = 1


@dataclass(frozen=True, slots=True)
class ScratchArea:
    """One scratchpad area a worker opens, and what this call does in it.

    The worker opens ``directory / AREA_DATABASE`` instead of an in-memory
    database. ``tables`` are the stored tables this call may read; ``save``
    replaces that table with the query's complete result and stores
    ``provenance`` with it; ``listing`` returns the stored table records.
    """

    directory: Path
    tables: tuple[str, ...]
    max_bytes: int
    save: str | None = None
    provenance: Mapping[str, object] | None = None
    listing: bool = False

    def request_mapping(self) -> dict[str, object]:
        return {
            "database": os.fspath(self.directory / AREA_DATABASE),
            "tables": list(self.tables),
            "max_bytes": self.max_bytes,
            "save": self.save,
            "provenance": None if self.provenance is None else dict(self.provenance),
            "listing": self.listing,
        }


@dataclass(frozen=True, slots=True)
class LocalFileQueryResult:
    data: FrozenJsonObject
    sensitivity_provenance: FrozenJsonObject


class LocalFileQueryBackend:
    """One-agent admission and lifecycle owner for private query workers."""

    def __init__(
        self,
        *,
        scratch_parent: Path,
        limits: LocalFileQueryLimits | None = None,
        serial: bool = True,
    ) -> None:
        if not isinstance(scratch_parent, Path) or not scratch_parent.is_absolute():
            raise TypeError("scratch_parent must be one absolute pathlib.Path")
        self._scratch_parent = scratch_parent
        self._limits = limits or LocalFileQueryLimits()
        # One worker at a time; later queries wait their turn rather than fail.
        # A caller that serializes its own work (one scratchpad area at a
        # time) runs its workers side by side.
        self._serial = serial
        self._turn = asyncio.Lock()
        self._active: dict[asyncio.Task[dict[str, object]], threading.Event] = {}
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None

    @property
    def limits(self) -> LocalFileQueryLimits:
        return self._limits

    async def query(
        self,
        *,
        manifest: LocalFileQueryManifest,
        canonical_sql: str,
        sql_fingerprint: str,
        limits: LocalFileQueryLimits | None = None,
        area: ScratchArea | None = None,
    ) -> LocalFileQueryResult:
        if manifest.format == "pdf":
            raise LocalFileQueryError(
                "format_unsupported",
                "PDF files are page text, not tables; they cannot be queried.",
                {"next": "Read a PDF's page text with file_read."},
            )
        payload = await self._run(
            manifest, None, canonical_sql, sql_fingerprint, limits=limits, area=area
        )
        manifest.revalidate()
        data = {
            **payload,
            "path_pattern": manifest.qualified_path_pattern,
            "format": manifest.format,
            "input_file_count": len(manifest.bindings),
            "input_bytes": manifest.input_bytes,
            "manifest_bytes": manifest.encoded_bytes,
            "manifest_sha256": manifest.manifest_sha256,
            "input_bindings": tuple(
                item.result_mapping() for item in manifest.bindings
            ),
        }
        return LocalFileQueryResult(
            data=FrozenJsonObject.from_mapping(data),
            sensitivity_provenance=FrozenJsonObject.from_mapping(
                manifest.provenance_mapping()
            ),
        )

    async def query_relations(
        self,
        *,
        relations: tuple[QueryRelation | QueryFile, ...],
        canonical_sql: str,
        sql_fingerprint: str,
        area: ScratchArea | None = None,
        limits: LocalFileQueryLimits | None = None,
    ) -> FrozenJsonObject:
        """Run one validated SELECT over named in-memory input relations.

        Each relation is written to this call's private scratch and bound under
        its name with column types derived from its values; the worker, its
        locked security profile and its result bounds are those of file query.
        With ``area`` the query runs in that scratchpad area's database, where
        it may also read the area's tables; there the relations may be empty.
        """

        if (not relations and area is None) or any(
            not isinstance(item, (QueryRelation, QueryFile)) for item in relations
        ):
            raise TypeError("relations must be QueryRelation or QueryFile values")
        payload = await self._run(
            None, relations, canonical_sql, sql_fingerprint, limits=limits, area=area
        )
        return FrozenJsonObject.from_mapping(payload)

    async def describe(
        self, *, manifest: LocalFileQueryManifest
    ) -> tuple[tuple[tuple[str, str], ...] | None, ...]:
        """Read each bound file's logical schema without running a query.

        Files of one manifest may differ in schema; a malformed file yields
        None rather than failing the others.
        """

        from ..domains.data.sql.duckdb_read import validate_duckdb_read

        placeholder = validate_duckdb_read("SELECT * FROM data")
        payload = await self._run(
            manifest,
            None,
            placeholder.canonical_sql,
            placeholder.sql_fingerprint,
            limits=replace(self._limits, max_result_bytes=_MAX_DESCRIBE_BYTES),
            describe=True,
        )
        schemas = cast(list[object], payload["schemas"])
        if len(schemas) != len(manifest.bindings):
            raise LocalFileQueryError(
                "folder_query_invalid",
                "The private file-query worker returned an invalid result.",
            )
        return tuple(
            (
                None
                if item is None
                else tuple(
                    (str(column["name"]), str(column["type"]))
                    for column in cast(list[dict[str, object]], item)
                )
            )
            for item in schemas
        )

    async def describe_sheets(
        self, *, manifest: LocalFileQueryManifest
    ) -> tuple[Mapping[str, object], ...]:
        """Each sheet of one workbook: its name, data rows and typed columns."""

        payload = await self._placeholder_run(manifest, describe=True)
        (sheets,) = cast(list[list[Mapping[str, object]]], payload["schemas"])
        return tuple(sheets)

    async def read_pdf(
        self,
        *,
        manifest: LocalFileQueryManifest,
        first_page: int | None,
        from_end: bool,
    ) -> Mapping[str, object]:
        """Text of consecutive pages of one PDF, with their page numbers."""

        return await self._placeholder_run(
            manifest, pages={"first": first_page, "from_end": from_end}
        )

    async def _placeholder_run(
        self,
        manifest: LocalFileQueryManifest,
        *,
        describe: bool = False,
        pages: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        """Run the worker for what is not a query: it reads files, not SQL."""

        from ..domains.data.sql.duckdb_read import validate_duckdb_read
        from .local_documents import PARSE_SECONDS

        placeholder = validate_duckdb_read("SELECT * FROM data")
        return await self._run(
            manifest,
            None,
            placeholder.canonical_sql,
            placeholder.sql_fingerprint,
            limits=replace(
                self._limits,
                max_result_bytes=_MAX_DESCRIBE_BYTES,
                # The readers stop themselves at PARSE_SECONDS.
                max_query_seconds=PARSE_SECONDS + 5.0,
            ),
            describe=describe,
            pages=pages,
        )

    async def _run(
        self,
        manifest: LocalFileQueryManifest | None,
        relations: tuple[QueryRelation | QueryFile, ...] | None,
        canonical_sql: str,
        sql_fingerprint: str,
        *,
        limits: LocalFileQueryLimits | None = None,
        describe: bool = False,
        area: ScratchArea | None = None,
        pages: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        if self._closed:
            raise LocalFileQueryError(
                "workspace_unavailable", "The local file-query backend is closed."
            )
        if not isinstance(canonical_sql, str) or not canonical_sql:
            raise TypeError("canonical_sql must be non-empty text")
        if not isinstance(sql_fingerprint, str) or not sql_fingerprint.startswith(
            "sha256:"
        ):
            raise TypeError("sql_fingerprint must use sha256")
        async with self._turn if self._serial else contextlib.nullcontext():
            if self._closed:
                raise LocalFileQueryError(
                    "workspace_unavailable",
                    "The local file-query backend is closed.",
                )
            cancellation = threading.Event()
            worker: asyncio.Task[dict[str, object]] = asyncio.create_task(
                asyncio.to_thread(
                    _run_private_worker,
                    manifest,
                    relations,
                    canonical_sql,
                    sql_fingerprint,
                    self._scratch_parent,
                    limits or self._limits,
                    cancellation,
                    describe,
                    area,
                    pages,
                )
            )
            self._active[worker] = cancellation
            try:
                try:
                    return await asyncio.shield(worker)
                except asyncio.CancelledError:
                    cancellation.set()
                    await _settle_worker(worker)
                    raise
            finally:
                self._active.pop(worker, None)

    async def close(self) -> None:
        if self._close_task is None:
            self._closed = True
            self._close_task = asyncio.create_task(self._close_once())
        await asyncio.shield(self._close_task)

    async def _close_once(self) -> None:
        for cancellation in tuple(self._active.values()):
            cancellation.set()
        for worker in tuple(self._active):
            await _settle_worker(worker)
        self._active.clear()
        try:
            self._scratch_parent.rmdir()
        except FileNotFoundError:
            pass
        except OSError:
            # A crash-created non-empty directory is not deleted as part of
            # ordinary close; each live call still removes its exact scratch.
            pass


async def _settle_worker(worker: asyncio.Task[object]) -> None:
    while not worker.done():
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError:
            continue
        except BaseException:  # noqa: BLE001 - settling must absorb worker failure
            break


def _run_private_worker(
    manifest: LocalFileQueryManifest | None,
    relations: tuple[QueryRelation | QueryFile, ...] | None,
    canonical_sql: str,
    sql_fingerprint: str,
    scratch_parent: Path,
    limits: LocalFileQueryLimits,
    cancellation: threading.Event,
    describe: bool = False,
    area: ScratchArea | None = None,
    pages: Mapping[str, object] | None = None,
) -> dict[str, object]:
    scratch = _create_private_scratch(scratch_parent)
    context = multiprocessing.get_context("spawn")
    parent: _PipeEndpoint | None = None
    process: Any | None = None
    termination: str | None = None
    peak_spill = 0
    peak_rss = 0
    # An area may hold up to its bound; a call that grows it past twice that
    # is stopped, and a save that leaves it past the bound is undone.
    area_ceiling = None if area is None else 2 * area.max_bytes
    received: dict[str, Any] = {}
    try:
        if manifest is not None:
            manifest.revalidate()
        if not (sys.platform == "darwin" or sys.platform.startswith("linux")):
            raise LocalFileQueryError(
                "dependency_unavailable",
                "This platform cannot monitor private file-query worker RSS.",
            )
        request = (
            _request_mapping(
                manifest, canonical_sql, sql_fingerprint, limits, describe=describe
            )
            if manifest is not None
            else _relations_request_mapping(
                cast(tuple[QueryRelation | QueryFile, ...], relations),
                scratch,
                canonical_sql,
                sql_fingerprint,
                limits,
            )
        )
        if area is not None:
            request["area"] = area.request_mapping()
        if pages is not None:
            request["pages"] = dict(pages)
        request_bytes = canonical_json(request).encode("utf-8")
        if len(request_bytes) > _MAX_REQUEST_BYTES:
            raise LocalFileQueryError(
                "file_pattern_too_broad",
                "The complete private file-query request exceeds its byte bound.",
                {"limit": _MAX_REQUEST_BYTES, "observed": len(request_bytes)},
            )
        live_parent, child = context.Pipe(duplex=True)
        parent = live_parent
        process = context.Process(
            target=_private_worker_entry,
            args=(child, os.fspath(scratch)),
            name="daita-local-file-query",
        )
        started = time.monotonic()
        process.start()
        child.close()
        live_parent.send_bytes(request_bytes)
        from multiprocessing.reduction import send_handle

        assert process.pid is not None
        for binding in () if manifest is None else manifest.bindings:
            send_handle(live_parent, binding.descriptor, process.pid)
        while process.is_alive():
            now = time.monotonic()
            peak_spill = max(peak_spill, _directory_bytes(scratch))
            observed_rss = _process_rss_bytes(process.pid)
            if observed_rss is not None:
                peak_rss = max(peak_rss, observed_rss)
            _receive_messages(live_parent, received, limits)
            final = received.get("final")
            if cancellation.is_set():
                termination = "cancelled"
            elif final is not None and final.get("status") == "success":
                # The result is in hand: only the optional join checks remain,
                # and they may never turn it into a failure.
                if (
                    now - received["final_at"] > _JOIN_CHECK_SECONDS + 1.0
                    or peak_spill > limits.max_spill_bytes
                    or peak_rss > limits.max_worker_rss_bytes
                ):
                    termination = "after_result"
            elif (
                now - received.get("ready_at", started + _WORKER_START_SECONDS)
                >= limits.max_query_seconds
            ):
                termination = "timeout"
            elif peak_spill > limits.max_spill_bytes:
                termination = "spill_limit"
            elif peak_rss > limits.max_worker_rss_bytes:
                termination = "rss_limit"
            elif (
                area_ceiling is not None
                and _directory_bytes(area.directory) > area_ceiling  # type: ignore[union-attr]
            ):
                termination = "area_limit"
            if termination is not None:
                process.terminate()
                break
            process.join(timeout=_POLL_SECONDS)
        if process.is_alive():
            process.join(timeout=1.0)
        if process.is_alive():
            process.kill()
            process.join(timeout=1.0)
        process.join()
        _receive_messages(live_parent, received, limits)
        final = received.get("final")
        peak_spill = max(peak_spill, _directory_bytes(scratch))
        if termination == "cancelled":
            raise _WorkerCancelled()
        if termination == "timeout":
            raise LocalFileQueryError(
                "folder_query_timeout",
                "The local structured-file query exceeded its bounded wall time.",
                {"limit_seconds": limits.max_query_seconds},
            )
        if termination == "spill_limit":
            raise LocalFileQueryError(
                "folder_query_limited",
                "The local structured-file query exceeded its private spill bound.",
                {"spill_limit_bytes": limits.max_spill_bytes},
            )
        if termination == "area_limit":
            assert area is not None
            raise LocalFileQueryError(
                "scratchpad_full",
                "The scratchpad area reached its size limit; nothing was saved.",
                {"limit_bytes": area.max_bytes},
            )
        if termination == "rss_limit":
            raise LocalFileQueryError(
                "folder_query_limited",
                "The private file-query worker exceeded its monitored RSS bound.",
                {"rss_limit_bytes": limits.max_worker_rss_bytes},
            )
        if peak_rss <= 0:
            raise LocalFileQueryError(
                "dependency_unavailable",
                "Private file-query worker RSS monitoring is unavailable.",
            )
        if final is None:
            raise LocalFileQueryError(
                "folder_query_invalid",
                "The private file-query worker ended without a bounded result.",
            )
        if final.get("status") != "success":
            code = final.get("code")
            message = final.get("message")
            details = final.get("details")
            raise LocalFileQueryError(
                code if isinstance(code, str) else "folder_query_invalid",
                (
                    message
                    if isinstance(message, str)
                    else "The local structured-file query could not be executed safely."
                ),
                dict(details) if isinstance(details, dict) else None,
            )
        payload = final.get("data")
        if not isinstance(payload, dict):
            raise LocalFileQueryError(
                "folder_query_invalid",
                "The private file-query worker returned an invalid result.",
            )
        if manifest is not None:
            manifest.revalidate()
        if relations and not describe:
            checks = received.get("join_checks")
            payload = {
                **payload,
                "join_checks": [] if checks is None else checks["checks"],
                "join_checks_status": (
                    "unavailable" if checks is None else checks["status"]
                ),
            }
        return payload
    except _WorkerCancelled as error:
        raise asyncio.CancelledError from error
    except LocalFileQueryError:
        raise
    except (EOFError, OSError, ValueError) as error:
        raise LocalFileQueryError(
            "folder_query_invalid",
            "The private file-query worker could not complete safely.",
        ) from error
    finally:
        if process is not None:
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)
            if process.is_alive():
                process.kill()
                process.join(timeout=1.0)
            try:
                process.close()
            except (OSError, ValueError):
                pass
        if parent is not None:
            parent.close()
        _remove_private_scratch(scratch)


class _WorkerCancelled(RuntimeError):
    pass


class _WorkerFailure(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        details: dict[str, object] | None = None,
    ) -> None:
        self.code = code
        self.message = message
        self.details = details or {}
        super().__init__(message)


def _reported_failure(
    error: BaseException, request: Mapping[str, object]
) -> _WorkerFailure | DocumentReadError:
    """What the parent is told: memory exhaustion by name, else a sanitized failure."""

    # By name, since DuckDB may be what failed to import.
    if type(error.__cause__ or error).__name__ == "OutOfMemoryException":
        return _WorkerFailure(
            "folder_query_out_of_memory",
            "The query needed more working memory than one query may use, so it "
            "did not finish.",
            {"memory_limit_bytes": request["memory_bytes"]},
        )
    if isinstance(error, (_WorkerFailure, DocumentReadError)):
        return error
    return _WorkerFailure(
        "folder_query_invalid",
        "The local structured-file query could not be executed safely.",
    )


def _private_worker_entry(
    connection: _PipeEndpoint,
    scratch_text: str,
) -> None:
    descriptors: list[int] = []
    duckdb_connection: Any | None = None
    final: dict[str, object]
    final_sent = False
    request: dict[str, Any] = {}
    response_bound = _response_bound(LocalFileQueryLimits().max_result_bytes)
    try:
        request = _validate_request(connection.recv_bytes(maxlength=_MAX_REQUEST_BYTES))
        documents = request.get("format") in _DOCUMENT_FORMATS
        # Workbooks and PDFs are parsed in Python before the query's own time.
        _set_worker_limits(
            float(request["query_seconds"]) + (_PARSE_CPU_SECONDS if documents else 0)
        )
        _revalidate_canonical_sql(request)
        from multiprocessing.reduction import recv_handle

        relations = request.get("relations")
        bindings = request["bindings"] if relations is None else []
        for _binding in bindings:
            descriptors.append(int(recv_handle(cast(Any, connection))))
        descriptor_paths = tuple(_descriptor_path(item) for item in descriptors)
        _revalidate_descriptors(descriptors, bindings)
        if "pages" in request:
            from .local_documents import read_pdf_pages

            response_bound = _response_bound(int(request["max_result_bytes"]))
            _send_message(connection, {"kind": "ready"}, response_bound)
            pages = read_pdf_pages(
                descriptor_paths[0],
                str(bindings[0]["path"]),
                request["pages"]["first"],
                request["pages"]["from_end"],
            )
            _revalidate_descriptors(descriptors, bindings)
            final = {"kind": "final", "status": "success", "data": pages}
            return
        duckdb = _load_duckdb()
        area = request.get("area")
        if area is None:
            duckdb_connection = duckdb.connect(":memory:")
        else:
            try:
                duckdb_connection = duckdb.connect(str(area["database"]))
            except BaseException as error:
                raise _WorkerFailure(
                    "scratch_area_unreadable",
                    "The scratchpad area could not be opened.",
                ) from error
        _apply_security_profile(
            duckdb_connection,
            descriptor_paths,
            Path(scratch_text),
            request,
            database=None if area is None else Path(area["database"]),
        )
        if area is not None:
            _open_area(duckdb_connection, area)
        schema = (
            _bind_data(
                duckdb_connection,
                format_name=str(request["format"]),
                descriptor_paths=descriptor_paths,
                describe=request.get("describe") is True,
                request=request,
                scratch=Path(scratch_text),
            )
            if relations is None
            else _bind_relations(duckdb_connection, relations, Path(scratch_text))
        )
        response_bound = _response_bound(int(request["max_result_bytes"]))
        _send_message(
            connection,
            {
                "kind": "ready",
                "duckdb_version": duckdb.__version__,
                "schema": schema,
            },
            response_bound,
        )
        if request.get("describe") is True:
            data: dict[str, object] = {"schemas": schema}
        elif area is not None and area["listing"]:
            data = {"tables": _area_tables(duckdb_connection)}
        elif area is not None and area["save"] is not None:
            data = _save_table(duckdb_connection, request, area)
        else:
            data = _execute_bounded_query(
                duckdb_connection,
                str(request["canonical_sql"]),
                str(request["sql_fingerprint"]),
                max_rows=int(request["max_result_rows"]),
                max_bytes=int(request["max_result_bytes"]),
                max_columns=int(request["max_result_columns"]),
            )
        _revalidate_descriptors(descriptors, bindings)
        final = {"kind": "final", "status": "success", "data": data}
        if relations and request.get("describe") is not True:
            # The rows go out before any optional join diagnostics run.
            _send_message(connection, final, response_bound)
            final_sent = True
            try:
                from ..domains.data.sql.duckdb_read import equality_joins

                _send_join_checks(
                    connection,
                    duckdb_connection,
                    equality_joins(
                        str(request["canonical_sql"]),
                        {
                            item["name"]: frozenset(
                                c["name"] for c in item.get("columns", ())
                            )
                            for item in relations
                        },
                    ),
                    response_bound,
                )
            except BaseException:  # noqa: BLE001,S110 - checks are optional
                pass
    except ImportError as error:
        final = {
            "kind": "final",
            "status": "error",
            "code": "dependency_unavailable",
            "message": str(error),
            "details": {},
        }
    except BaseException as error:  # noqa: BLE001 - errors leave sanitized
        failure = _reported_failure(error, request)
        final = {
            "kind": "final",
            "status": "error",
            "code": failure.code,
            "message": failure.message,
            "details": failure.details,
        }
    finally:
        if duckdb_connection is not None:
            try:
                duckdb_connection.close()
            except BaseException:  # noqa: BLE001,S110 - best-effort child cleanup
                pass
        for descriptor in descriptors:
            try:
                os.close(descriptor)
            except OSError:
                pass
        if not final_sent:
            try:
                _send_message(connection, final, response_bound)
            except (BrokenPipeError, EOFError, OSError):
                pass
        connection.close()


def _send_join_checks(
    connection: _PipeEndpoint,
    duckdb_connection: Any,
    joins: tuple[Any, ...],
    response_bound: int,
) -> None:
    """Measure each equality join within one shared time budget; send the result."""

    deadline = time.monotonic() + _JOIN_CHECK_SECONDS
    timer = threading.Timer(_JOIN_CHECK_SECONDS, duckdb_connection.interrupt)
    timer.daemon = True
    timer.start()

    def scalar(sql: str, column: int = 0) -> object:
        if time.monotonic() >= deadline:
            return None
        try:
            return duckdb_connection.execute(sql).fetchall()[0][column]
        except BaseException:  # noqa: BLE001 - a failed check leaves a gap
            return None

    def near(unmatched: object, sql: str) -> object:
        # Only unmatched rows can be near matches.
        return scalar(sql) if unmatched else unmatched

    checks: list[dict[str, object]] = []
    try:
        for join in joins:
            left_rows = scalar(join.left_rows_sql)
            right_rows = scalar(join.right_rows_sql)
            left_unmatched = scalar(join.left_unmatched_sql)
            right_unmatched = scalar(join.right_unmatched_sql)
            checks.append(
                {
                    "left": join.left,
                    "right": join.right,
                    "left_type": scalar("DESCRIBE " + join.left_key_sql, 1),
                    "right_type": scalar("DESCRIBE " + join.right_key_sql, 1),
                    "left_rows": left_rows,
                    "right_rows": right_rows,
                    "left_unmatched": left_unmatched,
                    "right_unmatched": right_unmatched,
                    "left_near_matches": near(left_unmatched, join.left_near_sql),
                    "right_near_matches": near(right_unmatched, join.right_near_sql),
                }
            )
    finally:
        timer.cancel()
    partial = any(value is None for check in checks for value in check.values())
    encoded = canonical_json(
        {
            "kind": "join_checks",
            "status": "partial" if partial else "complete",
            "checks": checks,
        }
    ).encode("utf-8")
    if len(encoded) > response_bound:
        encoded = canonical_json(
            {"kind": "join_checks", "status": "partial", "checks": []}
        ).encode("utf-8")
    connection.send_bytes(encoded)


def _request_mapping(
    manifest: LocalFileQueryManifest,
    canonical_sql: str,
    sql_fingerprint: str,
    limits: LocalFileQueryLimits,
    *,
    describe: bool = False,
) -> dict[str, object]:
    return {
        "protocol": _PROTOCOL,
        "duckdb_version": _DUCKDB_VERSION,
        "describe": describe,
        "format": manifest.format,
        "workspace_id": manifest.workspace_id,
        "path_pattern": manifest.path_pattern,
        "canonical_sql": canonical_sql,
        "sql_fingerprint": sql_fingerprint,
        "manifest_sha256": manifest.manifest_sha256,
        "manifest_bytes": manifest.encoded_bytes,
        "bindings": [item.provenance_mapping() for item in manifest.bindings],
        "query_seconds": float(limits.max_query_seconds),
        "max_result_rows": limits.max_result_rows,
        "max_result_bytes": limits.max_result_bytes,
        "max_result_columns": limits.max_result_columns,
        "memory_bytes": limits.duckdb_memory_bytes,
        "spill_bytes": limits.max_spill_bytes,
        "rss_bytes": limits.max_worker_rss_bytes,
        "threads": limits.duckdb_threads,
    }


_RELATION_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")
_RELATION_TYPES = frozenset({"NULL", "BOOLEAN", "BIGINT", "DOUBLE", "VARCHAR", "JSON"})
_DECIMAL_TYPE = re.compile(r"DECIMAL\(38,([0-9]|[12][0-9]|3[0-7])\)")
_MAX_RELATIONS = 16
_MAX_RELATION_COLUMNS = 512
_FILE_RELATION_FORMATS = frozenset({"csv", "parquet", "xlsx"})
# Files the worker parses itself, in Python, rather than through DuckDB.
_DOCUMENT_FORMATS = frozenset({"xlsx", "pdf"})
# CPU the worker may spend parsing them, on top of the query's own.
_PARSE_CPU_SECONDS = 30.0
_TABLE_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")


def _relations_request_mapping(
    relations: tuple[QueryRelation | QueryFile, ...],
    scratch: Path,
    canonical_sql: str,
    sql_fingerprint: str,
    limits: LocalFileQueryLimits,
) -> dict[str, object]:
    """Write each relation as typed NDJSON in private scratch; describe it.

    A file relation is written as its own bytes for DuckDB to read.
    """

    described: list[dict[str, object]] = []
    for index, relation in enumerate(relations):
        if isinstance(relation, QueryFile):
            if relation.format not in _FILE_RELATION_FORMATS:
                raise LocalFileQueryError(
                    "format_unsupported", "The input file format is unsupported."
                )
            path = scratch / f"input-{index}.{relation.format}"
            with path.open("xb") as binary:
                binary.write(relation.content)
            described.append(
                {
                    "name": relation.name,
                    "format": relation.format,
                    **({} if relation.sheet is None else {"sheet": relation.sheet}),
                    **(
                        {}
                        if relation.display is None
                        else {"display": relation.display}
                    ),
                }
            )
            continue
        types = tuple(
            _relation_column_type(tuple(row.get(column) for row in relation.rows))
            for column in relation.columns
        )
        with (scratch / f"input-{index}.ndjson").open("x", encoding="utf-8") as file:
            for row in relation.rows:
                file.write(
                    canonical_json(
                        {
                            column: _relation_value(row.get(column), kind)
                            for column, kind in zip(
                                relation.columns, types, strict=True
                            )
                        }
                    )
                    + "\n"
                )
        described.append(
            {
                "name": relation.name,
                "columns": [
                    {"name": column, "type": kind}
                    for column, kind in zip(relation.columns, types, strict=True)
                ],
            }
        )
    return {
        "protocol": _PROTOCOL,
        "duckdb_version": _DUCKDB_VERSION,
        "relations": described,
        "canonical_sql": canonical_sql,
        "sql_fingerprint": sql_fingerprint,
        "query_seconds": float(limits.max_query_seconds),
        "max_result_rows": limits.max_result_rows,
        "max_result_bytes": limits.max_result_bytes,
        "max_result_columns": limits.max_result_columns,
        "memory_bytes": limits.duckdb_memory_bytes,
        "spill_bytes": limits.max_spill_bytes,
        "rss_bytes": limits.max_worker_rss_bytes,
        "threads": limits.duckdb_threads,
    }


def _decimal_text(value: object) -> str | None:
    """The exact text of a source's tagged decimal value, if it is one."""

    if (
        isinstance(value, Mapping)
        and set(value) == {"type", "value"}
        and value["type"] == "decimal"
        and isinstance(value["value"], str)
    ):
        return value["value"]
    return None


def _relation_column_type(values: tuple[object, ...]) -> str:
    """One deterministic DuckDB type for a column, from its JSON values."""

    present = tuple(item for item in values if item is not None)
    if not present:
        # No value fixes a type; NULL casts to whatever the join or aggregate needs.
        return "NULL"
    if all(isinstance(item, bool) for item in present):
        return "BOOLEAN"
    if all(isinstance(item, int) and not isinstance(item, bool) for item in present):
        if all(-(2**63) <= cast(int, item) < 2**63 for item in present):
            return "BIGINT"
        return "VARCHAR"
    if all(
        isinstance(item, (int, float)) and not isinstance(item, bool)
        for item in present
    ):
        return "DOUBLE"
    if all(
        (isinstance(item, int) and not isinstance(item, bool))
        or _decimal_text(item) is not None
        for item in present
    ):
        digits = [
            Decimal(
                str(item) if isinstance(item, int) else cast(str, _decimal_text(item))
            ).as_tuple()
            for item in present
        ]
        scale = max(max(0, -cast(int, item.exponent)) for item in digits)
        whole = max(len(item.digits) + cast(int, item.exponent) for item in digits)
        # Exact text is kept when DECIMAL(38, scale) cannot hold every value.
        return (
            f"DECIMAL(38,{scale})" if scale <= 37 and whole <= 38 - scale else "VARCHAR"
        )
    if all(isinstance(item, str) for item in present):
        return "VARCHAR"
    return "JSON"


def _relation_value(value: object, kind: str) -> object:
    if value is None:
        return None
    if kind.startswith("DECIMAL") or (kind == "VARCHAR" and not isinstance(value, str)):
        return _decimal_text(value) or str(value)
    return value


def _validate_relations(value: object, *, in_area: bool = False) -> None:
    if (
        not isinstance(value, list)
        or not (0 if in_area else 1) <= len(value) <= _MAX_RELATIONS
    ):
        raise _WorkerFailure(
            "folder_query_invalid", "The query input relations are invalid."
        )
    names: set[str] = set()
    for relation in value:
        if (
            isinstance(relation, dict)
            and set(relation) - {"sheet", "display"} == {"name", "format"}
            and isinstance(relation["name"], str)
            and _RELATION_NAME.fullmatch(relation["name"]) is not None
            and relation["name"] not in names
            and relation["format"] in _FILE_RELATION_FORMATS
            and (relation["format"] == "xlsx" or "sheet" not in relation)
            and all(
                isinstance(relation[key], str)
                for key in ("sheet", "display")
                if key in relation
            )
        ):
            names.add(relation["name"])
            continue
        if (
            not isinstance(relation, dict)
            or set(relation) != {"name", "columns"}
            or not isinstance(relation["name"], str)
            or _RELATION_NAME.fullmatch(relation["name"]) is None
            or relation["name"] in names
            or not isinstance(relation["columns"], list)
            or not 1 <= len(relation["columns"]) <= _MAX_RELATION_COLUMNS
        ):
            raise _WorkerFailure(
                "folder_query_invalid", "The query input relations are invalid."
            )
        names.add(relation["name"])
        columns: set[str] = set()
        for column in relation["columns"]:
            if (
                not isinstance(column, dict)
                or set(column) != {"name", "type"}
                or not isinstance(column["name"], str)
                or not column["name"]
                or len(column["name"].encode("utf-8")) > _MAX_COLUMN_NAME_BYTES
                or column["name"] in columns
                or not isinstance(column["type"], str)
                or (
                    column["type"] not in _RELATION_TYPES
                    and _DECIMAL_TYPE.fullmatch(column["type"]) is None
                )
            ):
                raise _WorkerFailure(
                    "folder_query_invalid", "The query input relations are invalid."
                )
            columns.add(column["name"])


def _bind_workbook_relation(
    source: Path, relation: dict[str, Any], rows: Path
) -> tuple[str, str]:
    """Write one workbook sheet as typed NDJSON; return its path and reader."""

    from .local_documents import load_sheets

    columns = load_sheets(
        (os.fspath(source),),
        (str(relation.get("display", relation["name"])),),
        relation.get("sheet"),
        rows,
    )
    types = ",".join(
        f"{_sql_string(key)}:{_sql_string(kind)}" for key, _, kind in columns
    )
    names = ", ".join(
        '"{}" AS "{}"'.format(key, name.replace('"', '""')) for key, name, _ in columns
    )
    path = _sql_string(os.fspath(rows))
    return path, (
        f"(SELECT {names} FROM read_json({path}, format='newline_delimited', "
        f"columns={{{types}}}))"
    )


def _bind_relations(
    connection: Any, relations: list[dict[str, Any]], scratch: Path
) -> tuple[dict[str, str], ...]:
    schema: list[dict[str, str]] = []
    for index, relation in enumerate(relations):
        if "format" in relation:
            source = scratch / f"input-{index}.{relation['format']}"
            path = _sql_string(os.fspath(source))
            if relation["format"] == "xlsx":
                path, reader = _bind_workbook_relation(
                    source, relation, scratch / f"input-{index}.ndjson"
                )
            elif relation["format"] == "csv":
                reader = f"read_csv({path}, header=true)"
            else:
                reader = f"read_parquet({path})"
            try:
                connection.execute(
                    f'CREATE TEMP VIEW "{relation["name"]}" AS SELECT * FROM {reader}'
                )
                described = connection.execute(
                    f'SELECT * FROM "{relation["name"]}" LIMIT 0'
                ).description
            except BaseException as error:
                raise _WorkerFailure(
                    "folder_query_invalid",
                    "A query input file could not be read as " f"{relation['format']}.",
                    {"stage": "binding", "relation": relation["name"]},
                ) from error
            schema.extend(
                {"name": f"{relation['name']}.{item[0]}", "type": str(item[1])}
                for item in described
            )
            continue
        columns = (
            "{"
            + ",".join(
                f"{_sql_string(item['name'])}:{_sql_string(item['type'])}"
                for item in relation["columns"]
            )
            + "}"
        )
        reader = (
            f"read_json({_sql_string(os.fspath(scratch / f'input-{index}.ndjson'))}, "
            f"format='newline_delimited', columns={columns})"
        )
        try:
            connection.execute(
                f'CREATE TEMP VIEW "{relation["name"]}" AS SELECT * FROM {reader}'
            )
        except BaseException as error:
            raise _WorkerFailure(
                "folder_query_invalid",
                "A query input relation could not be bound safely.",
                {"stage": "binding", "relation": relation["name"]},
            ) from error
        schema.extend(
            {"name": f"{relation['name']}.{item['name']}", "type": item["type"]}
            for item in relation["columns"]
        )
    return tuple(schema)


# The relation listing the readable tables of an area, with their provenance.
SCRATCH_TABLES_RELATION = "scratch_tables"
_AREA_RECORD_FIELDS = frozenset(
    {"created_at", "read_at", "sensitivity", "sources", "lineage", "origin"}
)


def _validate_area(value: object) -> None:
    if (
        not isinstance(value, dict)
        or set(value)
        != {"database", "tables", "max_bytes", "save", "provenance", "listing"}
        or not isinstance(value["database"], str)
        or not value["database"].startswith("/")
        or not value["database"].endswith("/" + AREA_DATABASE)
        or not isinstance(value["tables"], list)
        or len(value["tables"]) > 1_024
        or any(
            not isinstance(item, str)
            or _TABLE_NAME.fullmatch(item) is None
            or item == SCRATCH_TABLES_RELATION
            for item in value["tables"]
        )
        or not isinstance(value["max_bytes"], int)
        or isinstance(value["max_bytes"], bool)
        or value["max_bytes"] < 1
        or not isinstance(value["listing"], bool)
        or (
            value["save"] is not None
            and (
                not isinstance(value["save"], str)
                or _TABLE_NAME.fullmatch(value["save"]) is None
                or value["save"] == SCRATCH_TABLES_RELATION
                or not isinstance(value["provenance"], dict)
                or set(value["provenance"]) != _AREA_RECORD_FIELDS
            )
        )
        or (value["save"] is None and value["provenance"] is not None)
    ):
        raise _WorkerFailure(
            "folder_query_invalid", "The scratchpad area request is invalid."
        )


def _open_area(connection: Any, area: dict[str, Any]) -> None:
    """Admit the area's record layout and expose its readable table listing."""

    try:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS main._daita_scratch (format INTEGER NOT NULL)"
        )
        formats = connection.execute(
            "SELECT format FROM main._daita_scratch"
        ).fetchall()
        if not formats:
            connection.execute(
                f"INSERT INTO main._daita_scratch VALUES ({AREA_FORMAT})"
            )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS main._daita_tables ("
            "name VARCHAR PRIMARY KEY, created_at VARCHAR NOT NULL, "
            "read_at VARCHAR, row_count BIGINT NOT NULL, columns VARCHAR NOT NULL, "
            "sensitivity VARCHAR NOT NULL, sources VARCHAR NOT NULL, "
            "provenance VARCHAR NOT NULL)"
        )
    except BaseException as error:
        raise _WorkerFailure(
            "scratch_area_unreadable", "The scratchpad area could not be opened."
        ) from error
    if formats and formats != [(AREA_FORMAT,)]:
        raise _WorkerFailure(
            "scratch_area_unreadable",
            "The scratchpad area was written in another layout.",
        )
    readable = ", ".join(_sql_string(item) for item in area["tables"])
    connection.execute(
        f"CREATE TEMP VIEW {SCRATCH_TABLES_RELATION} AS SELECT name, row_count, "
        "columns, read_at, sources, created_at FROM main._daita_tables "
        + (f"WHERE name IN ({readable})" if readable else "WHERE false")
    )


def _area_tables(connection: Any) -> list[dict[str, object]]:
    rows = connection.execute(
        "SELECT name, provenance, row_count, columns FROM main._daita_tables "
        "ORDER BY name"
    ).fetchall()
    return [
        {
            "name": name,
            "record": json.loads(provenance),
            "row_count": row_count,
            "columns": columns,
        }
        for name, provenance, row_count, columns in rows
    ]


def _area_used_bytes(connection: Any) -> int:
    row = connection.execute(
        "SELECT used_blocks * block_size FROM pragma_database_size() "
        "WHERE database_name = current_database()"
    ).fetchone()
    return 0 if row is None else int(row[0])


def _save_table(
    connection: Any, request: dict[str, Any], area: dict[str, Any]
) -> dict[str, object]:
    """Replace one area table with the query's complete result, with its record.

    The result is built under a working name first, so a save that fails or
    leaves the area past its bound keeps the table it would have replaced.
    """

    name = str(area["save"])
    record = dict(area["provenance"])
    pending = f"_daita_saving_{name}"
    try:
        connection.execute(f'DROP TABLE IF EXISTS main."{pending}"')
        connection.execute(
            f'CREATE TABLE main."{pending}" AS {request["canonical_sql"]}'
        )
        connection.execute("CHECKPOINT")
    except BaseException as error:
        connection.execute(f'DROP TABLE IF EXISTS main."{pending}"')
        raise _WorkerFailure(
            "folder_query_invalid",
            "The query could not be saved to the scratchpad.",
            {"stage": "query"},
        ) from error
    if _area_used_bytes(connection) > int(area["max_bytes"]):
        connection.execute(f'DROP TABLE main."{pending}"')
        connection.execute("CHECKPOINT")
        raise _WorkerFailure(
            "scratchpad_full",
            "Saving this result would pass the scratchpad area's size limit; "
            "nothing was saved.",
            {"limit_bytes": int(area["max_bytes"])},
        )
    described = connection.execute(
        f'SELECT * FROM main."{pending}" LIMIT 0'
    ).description
    count = int(
        connection.execute(f'SELECT count(*) FROM main."{pending}"').fetchone()[0]
    )
    columns = [{"name": str(item[0]), "type": str(item[1])} for item in described]
    connection.execute("BEGIN TRANSACTION")
    try:
        connection.execute(f'DROP TABLE IF EXISTS main."{name}"')
        connection.execute(f'ALTER TABLE main."{pending}" RENAME TO "{name}"')
        # Literals, not parameters, which would load pandas (0.5 s) in this worker.
        values = ", ".join(
            "NULL" if value is None else _sql_string(str(value))
            for value in (
                name,
                record["created_at"],
                record["read_at"],
                count,
                ", ".join(item["name"] for item in columns),
                record["sensitivity"],
                record["sources"],
                canonical_json(record),
            )
        )
        connection.execute(
            f"DELETE FROM main._daita_tables WHERE name = {_sql_string(name)}"
        )
        connection.execute(f"INSERT INTO main._daita_tables VALUES ({values})")
        connection.execute("COMMIT")
    except BaseException as error:
        connection.execute("ROLLBACK")
        raise _WorkerFailure(
            "folder_query_invalid",
            "The query could not be saved to the scratchpad.",
            {"stage": "commit"},
        ) from error
    connection.execute("CHECKPOINT")
    preview = _execute_bounded_query(
        connection,
        f'SELECT * FROM main."{name}"',
        str(request["sql_fingerprint"]),
        max_rows=int(request["max_result_rows"]),
        max_bytes=int(request["max_result_bytes"]),
        max_columns=int(request["max_result_columns"]),
    )
    return {
        **preview,
        "canonical_sql": str(request["canonical_sql"]),
        "observed_rows": count,
        "saved": {"table": name, "rows": count, "columns": columns},
    }


def _validate_request(raw: bytes) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise _WorkerFailure(
            "folder_query_invalid", "The private file-query request is malformed."
        ) from error
    common = {
        "protocol",
        "duckdb_version",
        "canonical_sql",
        "sql_fingerprint",
        "query_seconds",
        "max_result_rows",
        "max_result_bytes",
        "max_result_columns",
        "memory_bytes",
        "spill_bytes",
        "rss_bytes",
        "threads",
    }
    file_fields = {
        "describe",
        "format",
        "workspace_id",
        "path_pattern",
        "manifest_sha256",
        "manifest_bytes",
        "bindings",
    }
    if not isinstance(value, dict) or set(value) - {"area", "pages"} not in (
        common | file_fields,
        common | {"relations"},
    ):
        raise _WorkerFailure(
            "folder_query_invalid", "The private file-query request is invalid."
        )
    if "area" in value:
        _validate_area(value["area"])
    if value["protocol"] != _PROTOCOL or value["duckdb_version"] != _DUCKDB_VERSION:
        raise _WorkerFailure(
            "dependency_unavailable",
            "The local structured-file query protocol is incompatible.",
        )
    if "relations" in value:
        _validate_relations(value["relations"], in_area="area" in value)
    else:
        if not isinstance(value["describe"], bool):
            raise _WorkerFailure(
                "folder_query_invalid", "The private file-query request is invalid."
            )
        if value["format"] not in {
            "csv",
            "tsv",
            "json_records",
            "ndjson",
            "parquet",
            *_DOCUMENT_FORMATS,
        }:
            raise _WorkerFailure(
                "format_unsupported", "The structured-file format is unsupported."
            )
        # A PDF is only ever read as pages, and pages come only from one PDF.
        pages = value.get("pages")
        if (value["format"] == "pdf") != (pages is not None) or (
            pages is not None
            and (
                "area" in value
                or value["describe"] is not False
                or len(value["bindings"]) != 1
                or not isinstance(pages, dict)
                or set(pages) != {"first", "from_end"}
                or not isinstance(pages["from_end"], bool)
                or not (
                    pages["first"] is None
                    or (
                        isinstance(pages["first"], int)
                        and not isinstance(pages["first"], bool)
                        and pages["first"] >= 1
                    )
                )
            )
        ):
            raise _WorkerFailure(
                "format_unsupported", "PDF files are read as page text only."
            )
        if (
            not isinstance(value["workspace_id"], str)
            or not value["workspace_id"].startswith("workspace:sha256:")
            or not isinstance(value["path_pattern"], str)
            or not value["path_pattern"]
            or value["path_pattern"].startswith("/")
            or "\\" in value["path_pattern"]
            or "\x00" in value["path_pattern"]
        ):
            raise _WorkerFailure(
                "folder_query_invalid", "The bound file-query manifest is invalid."
            )
        bindings = value["bindings"]
        if not isinstance(bindings, list) or not 1 <= len(bindings) <= 1_000:
            raise _WorkerFailure(
                "file_pattern_too_broad", "The bound file-query manifest is invalid."
            )
        required_binding = {
            "path",
            "format",
            "physical_revision",
            "device",
            "inode",
            "mode",
            "uid",
            "gid",
            "link_count",
            "size_bytes",
            "modified_ns",
            "changed_ns",
            "observed_at",
        }
        if any(
            not isinstance(item, dict)
            or set(item) != required_binding
            or item.get("format") != value["format"]
            for item in bindings
        ):
            raise _WorkerFailure(
                "folder_query_invalid", "The bound file-query manifest is invalid."
            )
        manifest_material = {
            "protocol": "daita.local_file_query_manifest.v1",
            "workspace_id": value["workspace_id"],
            "path_pattern": value["path_pattern"],
            "format": value["format"],
            "bindings": bindings,
        }
        encoded_manifest = canonical_json(manifest_material).encode("utf-8")
        if (
            not isinstance(value["manifest_bytes"], int)
            or isinstance(value["manifest_bytes"], bool)
            or value["manifest_bytes"] != len(encoded_manifest)
            or value["manifest_sha256"]
            != "sha256:" + sha256(encoded_manifest).hexdigest()
        ):
            raise _WorkerFailure(
                "folder_query_invalid", "The bound file-query manifest changed."
            )
    integer_names = (
        "max_result_rows",
        "max_result_bytes",
        "max_result_columns",
        "memory_bytes",
        "spill_bytes",
        "rss_bytes",
        "threads",
    )
    if any(
        not isinstance(value[name], int) or isinstance(value[name], bool)
        for name in integer_names
    ) or (
        not isinstance(value["query_seconds"], (int, float))
        or isinstance(value["query_seconds"], bool)
    ):
        raise _WorkerFailure(
            "folder_query_invalid", "The private file-query limits are invalid."
        )
    try:
        LocalFileQueryLimits(
            max_query_seconds=value["query_seconds"],
            max_result_rows=value["max_result_rows"],
            max_result_bytes=value["max_result_bytes"],
            max_result_columns=value["max_result_columns"],
            duckdb_memory_bytes=value["memory_bytes"],
            max_spill_bytes=value["spill_bytes"],
            max_worker_rss_bytes=value["rss_bytes"],
            duckdb_threads=value["threads"],
        )
    except (TypeError, ValueError) as error:
        raise _WorkerFailure(
            "folder_query_invalid", "The private file-query limits are invalid."
        ) from error
    canonical_sql = value["canonical_sql"]
    if not isinstance(canonical_sql, str) or not 1 <= len(canonical_sql) <= 8 * 1_024:
        raise _WorkerFailure(
            "folder_query_invalid", "The canonical file query is invalid."
        )
    fingerprint = "sha256:" + sha256(canonical_sql.encode("utf-8")).hexdigest()
    if value["sql_fingerprint"] != fingerprint:
        raise _WorkerFailure(
            "folder_query_invalid", "The canonical file-query fingerprint changed."
        )
    return value


def _load_duckdb() -> Any:
    try:
        import duckdb
    except ImportError as error:
        raise ImportError(
            "Daita's local structured-file query dependency is unavailable. "
            f"{repair_guidance()}"
        ) from error
    if duckdb.__version__ != _DUCKDB_VERSION:
        raise ImportError(
            "Daita's local structured-file query dependency is incompatible. "
            f"{repair_guidance()}"
        )
    return duckdb


def _revalidate_canonical_sql(request: dict[str, Any]) -> None:
    from ..domains.data.sql.duckdb_read import (
        DuckDBReadValidationError,
        validate_duckdb_read,
    )

    relations = request.get("relations")
    names = (
        ("data",) if relations is None else tuple(item["name"] for item in relations)
    )
    area = request.get("area")
    optional = () if area is None else (*area["tables"], SCRATCH_TABLES_RELATION)
    try:
        validated = validate_duckdb_read(str(request["canonical_sql"]), names, optional)
    except DuckDBReadValidationError as error:
        raise _WorkerFailure(
            "folder_query_invalid",
            "The private worker rejected non-canonical file-query SQL.",
            {"reason": error.reason},
        ) from error
    if (
        validated.canonical_sql != request["canonical_sql"]
        or validated.sql_fingerprint != request["sql_fingerprint"]
    ):
        raise _WorkerFailure(
            "folder_query_invalid",
            "The private worker rejected changed file-query SQL.",
        )


def _apply_security_profile(
    connection: Any,
    descriptor_paths: tuple[str, ...],
    scratch: Path,
    request: dict[str, Any],
    *,
    database: Path | None = None,
) -> None:
    """Lock DuckDB to the bound files, private scratch and, if given, one database.

    With external access off, DuckDB itself admits an open database file's own
    files (the database, its WAL files and its ``.tmp`` directory); those and
    nothing else may appear beside the call's own paths.
    """

    own_paths = (
        frozenset()
        if database is None
        else frozenset(
            os.fspath(database.resolve()) + suffix
            for suffix in ("", ".wal", ".wal.checkpoint", ".wal.recovery")
        )
    )
    own_directories = (
        frozenset()
        if database is None
        else frozenset({os.fspath(database.resolve()) + ".tmp"})
    )
    extension = connection.execute(
        "SELECT loaded, installed FROM duckdb_extensions() "
        "WHERE extension_name = 'httpfs'"
    ).fetchone()
    if extension is None or bool(extension[0]) or bool(extension[1]):
        raise _WorkerFailure(
            "dependency_unavailable",
            "DuckDB's network filesystem extension is not safely absent.",
        )
    settings = {
        str(name): value
        for name, value in connection.execute(
            "SELECT name, value FROM duckdb_settings()"
        ).fetchall()
    }
    required = {
        "allowed_paths",
        "allowed_directories",
        "threads",
        "memory_limit",
        "temp_directory",
        "max_temp_directory_size",
        "autoinstall_known_extensions",
        "autoload_known_extensions",
        "allow_community_extensions",
        "allow_persistent_secrets",
        "enable_external_access",
        "allowed_configs",
        "lock_configuration",
    }
    if not required <= set(settings):
        raise _WorkerFailure(
            "dependency_unavailable",
            "DuckDB cannot provide Daita's required locked security profile.",
        )
    _set(connection, "allowed_paths", _sql_list(descriptor_paths))
    configured_paths = connection.execute(
        "SELECT current_setting('allowed_paths')"
    ).fetchone()
    if (
        configured_paths is None
        or not isinstance(configured_paths[0], list)
        or len(configured_paths[0]) != len(descriptor_paths)
        or not all(isinstance(item, str) for item in configured_paths[0])
        or not _allowed_paths_match_descriptors(
            tuple(configured_paths[0]), descriptor_paths
        )
    ):
        raise _WorkerFailure(
            "dependency_unavailable",
            "DuckDB did not admit the exact file-query descriptor set.",
        )
    expected_paths = tuple(configured_paths[0])
    _set(connection, "allowed_directories", _sql_list((os.fspath(scratch),)))
    _set(connection, "threads", str(request["threads"]))
    _set(
        connection,
        "memory_limit",
        _sql_string(f"{int(request['memory_bytes']) // _MIB}MiB"),
    )
    _set(connection, "temp_directory", _sql_string(os.fspath(scratch)))
    _set(
        connection,
        "max_temp_directory_size",
        _sql_string(f"{int(request['spill_bytes']) // _MIB}MiB"),
    )
    if "preserve_insertion_order" in settings:
        _set(connection, "preserve_insertion_order", "false")
    if "secret_directory" in settings:
        _set(
            connection,
            "secret_directory",
            _sql_string(os.fspath(scratch / "secrets-disabled")),
        )
    _set(connection, "autoinstall_known_extensions", "false")
    _set(connection, "autoload_known_extensions", "false")
    _set(connection, "allow_community_extensions", "false")
    if "allow_unsigned_extensions" in settings:
        _set(connection, "allow_unsigned_extensions", "false")
    _set(connection, "allow_persistent_secrets", "false")
    if "enable_global_s3_configuration" in settings:
        _set(connection, "enable_global_s3_configuration", "false")
    elif bool(extension[0]) or bool(extension[1]):  # pragma: no cover - guarded above
        raise _WorkerFailure(
            "dependency_unavailable",
            "DuckDB's network filesystem extension is not safely absent.",
        )
    _set(connection, "enable_external_access", "false")
    _set(connection, "allowed_configs", "[]")
    _set(connection, "lock_configuration", "true")

    expected = {
        "threads": int(request["threads"]),
        "autoinstall_known_extensions": False,
        "autoload_known_extensions": False,
        "allow_community_extensions": False,
        "allow_persistent_secrets": False,
        "enable_external_access": False,
        "allowed_configs": [],
        "lock_configuration": True,
    }
    for name, value in expected.items():
        # Not a parameter: DuckDB loads pandas for the first one, which takes 0.5 s.
        observed = connection.execute(
            f"SELECT current_setting({_sql_string(name)})"
        ).fetchone()
        if observed is None or observed[0] != value:
            raise _WorkerFailure(
                "dependency_unavailable",
                "DuckDB did not retain Daita's locked security profile.",
                {"setting": name},
            )
    observed_memory = connection.execute(
        "SELECT current_setting('memory_limit')"
    ).fetchone()
    observed_temp = connection.execute(
        "SELECT current_setting('temp_directory')"
    ).fetchone()
    observed_spill = connection.execute(
        "SELECT current_setting('max_temp_directory_size')"
    ).fetchone()
    if (
        observed_memory is None
        or _duckdb_size_bytes(observed_memory[0]) != int(request["memory_bytes"])
        or observed_temp is None
        or Path(str(observed_temp[0])).resolve() != scratch.resolve()
        or observed_spill is None
        or _duckdb_size_bytes(observed_spill[0]) != int(request["spill_bytes"])
    ):
        raise _WorkerFailure(
            "dependency_unavailable",
            "DuckDB did not retain Daita's bounded execution settings.",
        )
    if "enable_global_s3_configuration" in settings:
        observed_s3 = connection.execute(
            "SELECT current_setting('enable_global_s3_configuration')"
        ).fetchone()
        if observed_s3 is None or observed_s3[0] is not False:
            raise _WorkerFailure(
                "dependency_unavailable",
                "DuckDB did not disable global S3 configuration.",
            )
    observed_paths = connection.execute(
        "SELECT current_setting('allowed_paths')"
    ).fetchone()
    observed_directories = connection.execute(
        "SELECT current_setting('allowed_directories')"
    ).fetchone()
    observed_path_values = observed_paths[0] if observed_paths is not None else None
    # DuckDB may reorder the list once it admits the open database's own files.
    paths_match = isinstance(observed_path_values, list) and sorted(
        item for item in observed_path_values if item not in own_paths
    ) == sorted(expected_paths)
    observed_directory_values = (
        observed_directories[0] if observed_directories is not None else None
    )
    if (
        not paths_match
        or not isinstance(observed_directory_values, list)
        or {
            Path(str(item)).resolve()
            for item in observed_directory_values
            if str(item).rstrip("/") not in own_directories
        }
        != {scratch.resolve()}
    ):
        raise _WorkerFailure(
            "dependency_unavailable",
            "DuckDB did not retain the exact file-query path restrictions.",
        )


def _allowed_path_matches_descriptor(
    configured_path: str,
    descriptor_path: str,
) -> bool:
    descriptor_roots = ("/dev/fd/", "/proc/self/fd/")
    if not descriptor_path.startswith(descriptor_roots):
        return False
    if configured_path.startswith(descriptor_roots):
        return True
    descriptor_name = descriptor_path.rsplit("/", 1)[-1]
    if not descriptor_name.isdecimal():
        return False
    try:
        descriptor_facts = os.fstat(int(descriptor_name))
        configured_facts = os.stat(configured_path)
    except (OSError, ValueError):
        return False
    return (
        stat.S_ISREG(descriptor_facts.st_mode)
        and stat.S_ISREG(configured_facts.st_mode)
        and int(configured_facts.st_dev) == int(descriptor_facts.st_dev)
        and int(configured_facts.st_ino) == int(descriptor_facts.st_ino)
    )


def _allowed_paths_match_descriptors(
    configured_paths: tuple[str, ...],
    descriptor_paths: tuple[str, ...],
) -> bool:
    if len(configured_paths) != len(descriptor_paths) or len(
        set(configured_paths)
    ) != len(configured_paths):
        return False
    remaining = list(descriptor_paths)
    for configured_path in configured_paths:
        for index, descriptor_path in enumerate(remaining):
            if _allowed_path_matches_descriptor(configured_path, descriptor_path):
                del remaining[index]
                break
        else:
            return False
    return not remaining


def _set(connection: Any, name: str, value: str) -> None:
    try:
        connection.execute(f"SET {name} = {value}")
    except BaseException as error:
        raise _WorkerFailure(
            "dependency_unavailable",
            "DuckDB cannot provide Daita's required locked security profile.",
            {"setting": name},
        ) from error


def _duckdb_size_bytes(value: object) -> int | None:
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?) ([KMGT]iB)", value)
    if match is None:
        return None
    multipliers = {
        "KiB": 1_024,
        "MiB": _MIB,
        "GiB": _GIB,
        "TiB": 1_024 * _GIB,
    }
    return int(float(match.group(1)) * multipliers[match.group(2)])


def _bind_data(
    connection: Any,
    *,
    format_name: str,
    descriptor_paths: tuple[str, ...],
    describe: bool = False,
    request: dict[str, Any],
    scratch: Path,
) -> Any:
    """Bind one homogeneous relation ``data``, or only describe each file."""

    if format_name == "xlsx":
        return _bind_workbooks(
            connection,
            descriptor_paths,
            tuple(str(item["path"]) for item in request["bindings"]),
            str(request["path_pattern"]),
            scratch,
            describe=describe,
        )
    schemas: list[tuple[tuple[object, ...], ...]] = []
    described: list[list[dict[str, str]] | None] = []
    for path in descriptor_paths:
        reader = _reader_sql(format_name, (path,))
        try:
            schema = tuple(
                tuple(item)
                for item in connection.execute(
                    f"DESCRIBE SELECT * FROM {reader}"
                ).fetchall()
            )
        except BaseException as error:
            if describe:
                described.append(None)
                continue
            raise _WorkerFailure(
                "folder_query_invalid",
                "A matched structured file is malformed or unreadable.",
                {"stage": "schema"},
            ) from error
        schemas.append(schema)
        described.append(
            [{"name": str(item[0]), "type": str(item[1])} for item in schema]
        )
    if describe:
        return described
    if any(item != schemas[0] for item in schemas[1:]):
        raise _WorkerFailure(
            "folder_query_invalid",
            "Matched files do not have one compatible logical schema.",
            {"stage": "schema_compatibility"},
        )
    try:
        connection.execute(
            "CREATE TEMP VIEW data AS SELECT * FROM "
            + _reader_sql(format_name, descriptor_paths)
        )
    except BaseException as error:
        raise _WorkerFailure(
            "folder_query_invalid",
            "The homogeneous structured dataset could not be bound safely.",
            {"stage": "binding"},
        ) from error
    return tuple({"name": str(item[0]), "type": str(item[1])} for item in schemas[0])


def _bind_workbooks(
    connection: Any,
    descriptor_paths: tuple[str, ...],
    displays: tuple[str, ...],
    path_pattern: str,
    scratch: Path,
    *,
    describe: bool,
) -> Any:
    """Bind one sheet of every workbook as ``data``, or describe each workbook.

    The rows are written as typed NDJSON in private scratch for DuckDB to read.
    """

    from .local_documents import describe_workbook, load_sheets, split_sheet

    if describe:
        return [
            describe_workbook(path, display)
            for path, display in zip(descriptor_paths, displays, strict=True)
        ]
    rows = scratch / "sheet.ndjson"
    columns = load_sheets(
        descriptor_paths, displays, split_sheet(path_pattern)[1], rows
    )
    types = ",".join(
        f"{_sql_string(key)}:{_sql_string(kind)}" for key, _, kind in columns
    )
    names = ", ".join(
        '"{}" AS "{}"'.format(key, name.replace('"', '""')) for key, name, _ in columns
    )
    try:
        connection.execute(
            f"CREATE TEMP VIEW data AS SELECT {names} FROM read_json("
            f"{_sql_string(os.fspath(rows))}, format='newline_delimited', "
            f"columns={{{types}}})"
        )
    except BaseException as error:
        raise _WorkerFailure(
            "folder_query_invalid",
            "The workbook rows could not be bound safely.",
            {"stage": "binding"},
        ) from error
    return tuple({"name": name, "type": kind} for _, name, kind in columns)


def _reader_sql(format_name: str, paths: tuple[str, ...]) -> str:
    encoded = _sql_list(paths)
    if format_name == "csv":
        return (
            f"read_csv({encoded}, header=true, auto_detect=true, sample_size=-1, "
            "union_by_name=false)"
        )
    if format_name == "tsv":
        return (
            f"read_csv({encoded}, header=true, delim='\\t', auto_detect=true, "
            "sample_size=-1, union_by_name=false)"
        )
    if format_name == "json_records":
        return f"read_json({encoded}, format='array', union_by_name=false)"
    if format_name == "ndjson":
        return f"read_json({encoded}, format='newline_delimited', union_by_name=false)"
    if format_name == "parquet":
        return f"read_parquet({encoded}, union_by_name=false)"
    raise _WorkerFailure(
        "format_unsupported", "The structured-file format is unsupported."
    )


def _execute_bounded_query(
    connection: Any,
    sql: str,
    sql_fingerprint: str,
    *,
    max_rows: int,
    max_bytes: int,
    max_columns: int,
) -> dict[str, object]:
    try:
        cursor = connection.execute(sql)
        if cursor.description is None:
            raise _WorkerFailure(
                "folder_query_invalid", "The validated file query returned no rows."
            )
        raw_names = tuple(str(item[0]) for item in cursor.description)
        if len(raw_names) > max_columns:
            raise _WorkerFailure(
                "folder_query_limited",
                "The file query returned too many columns.",
                {"column_limit": max_columns},
            )
        if any(
            not name or len(name.encode("utf-8")) > _MAX_COLUMN_NAME_BYTES
            for name in raw_names
        ):
            raise _WorkerFailure(
                "folder_query_limited",
                "A file-query result column name exceeded its bound.",
            )
        columns = _unique_columns(raw_names)
        column_types = tuple(str(item[1]) for item in cursor.description)
        raw_rows = cursor.fetchmany(max_rows + 1)
    except _WorkerFailure:
        raise
    except BaseException as error:
        raise _WorkerFailure(
            "folder_query_invalid",
            "The validated local structured-file query failed.",
            {"stage": "query"},
        ) from error

    rows: list[dict[str, object]] = []
    byte_limited = False
    # The canonical JSON array's size: brackets, rows and separating commas.
    encoded_size = 2
    for raw in raw_rows[:max_rows]:
        row = {
            column: _json_value(value)
            for column, value in zip(columns, raw, strict=True)
        }
        row_size = len(canonical_json(row).encode("utf-8")) + (1 if rows else 0)
        if encoded_size + row_size > max_bytes:
            byte_limited = True
            break
        rows.append(row)
        encoded_size += row_size
    reasons: list[str] = []
    if len(raw_rows) > max_rows:
        reasons.append("row_limit")
    if byte_limited:
        reasons.append("byte_limit")
    encoded_rows = encoded_size
    data = {
        "canonical_sql": sql,
        "sql_fingerprint": sql_fingerprint,
        "columns": columns,
        "column_types": column_types,
        "rows": rows,
        "observed_rows": len(raw_rows),
        "returned_rows": len(rows),
        "utf8_bytes": encoded_rows,
        "row_limit": max_rows,
        "byte_limit": max_bytes,
        "truncated": bool(reasons),
        "truncation_reasons": reasons,
        "trust_classification": "untrusted_external_data",
    }
    probe = canonical_json({"kind": "final", "status": "success", "data": data}).encode(
        "utf-8"
    )
    if len(probe) > _response_bound(max_bytes):
        raise _WorkerFailure(
            "folder_query_limited", "The file-query result exceeded its byte bound."
        )
    return data


def _json_value(value: object, *, depth: int = 0) -> object:
    if depth > _MAX_VALUE_DEPTH:
        raise _WorkerFailure(
            "folder_query_limited",
            "A file-query value exceeded the bounded JSON projection.",
        )
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _WorkerFailure(
                "folder_query_limited",
                "A file-query value exceeded the bounded JSON projection.",
            )
        return value
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise _WorkerFailure(
                "folder_query_limited",
                "A file-query value exceeded the bounded JSON projection.",
            )
        return {"type": "decimal", "value": str(value)}
    if isinstance(value, (datetime, date, datetime_time)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return {
            "type": "interval",
            "days": value.days,
            "seconds": value.seconds,
            "microseconds": value.microseconds,
        }
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, bytes):
        return {
            "encoding": "base64",
            "value": base64.b64encode(value).decode("ascii"),
        }
    if isinstance(value, (tuple, list)):
        if len(value) > 1_024:
            raise _WorkerFailure(
                "folder_query_limited",
                "A file-query value exceeded the bounded JSON projection.",
            )
        return [_json_value(item, depth=depth + 1) for item in value]
    if isinstance(value, dict):
        if len(value) > 1_024 or any(not isinstance(key, str) for key in value):
            raise _WorkerFailure(
                "folder_query_limited",
                "A file-query value exceeded the bounded JSON projection.",
            )
        return {key: _json_value(item, depth=depth + 1) for key, item in value.items()}
    raise _WorkerFailure(
        "folder_query_limited",
        "A file-query value exceeded the bounded JSON projection.",
    )


def _unique_columns(values: tuple[str, ...]) -> tuple[str, ...]:
    reserved = set(values)
    result: list[str] = []
    used: set[str] = set()
    for base in values:
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}__{suffix}"
            suffix += 1
            while candidate in reserved and candidate != base:
                candidate = f"{base}__{suffix}"
                suffix += 1
        used.add(candidate)
        result.append(candidate)
    return tuple(result)


def _revalidate_descriptors(
    descriptors: list[int], bindings: list[dict[str, Any]]
) -> None:
    for descriptor, binding in zip(descriptors, bindings, strict=True):
        try:
            facts = os.fstat(descriptor)
        except OSError as error:
            raise _WorkerFailure(
                "file_changed", "A bound local file became unavailable."
            ) from error
        if not stat.S_ISREG(facts.st_mode) or _physical_revision(facts) != binding.get(
            "physical_revision"
        ):
            raise _WorkerFailure(
                "file_changed", "A bound local file changed during the query."
            )


def _physical_revision(value: os.stat_result) -> str:
    material = {
        "device": int(value.st_dev),
        "inode": int(value.st_ino),
        "mode": int(value.st_mode),
        "uid": int(value.st_uid),
        "gid": int(value.st_gid),
        "link_count": int(value.st_nlink),
        "size_bytes": int(value.st_size),
        "modified_ns": int(value.st_mtime_ns),
        "changed_ns": int(value.st_ctime_ns),
        "flags": int(getattr(value, "st_flags", 0)),
    }
    return "sha256:" + sha256(canonical_json(material).encode("utf-8")).hexdigest()


def _descriptor_path(descriptor: int) -> str:
    for root in ("/dev/fd", "/proc/self/fd"):
        if os.path.isdir(root):
            return f"{root}/{descriptor}"
    raise _WorkerFailure(
        "dependency_unavailable",
        "This platform cannot expose exact descriptors to the private query worker.",
    )


def _sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _sql_list(values: tuple[str, ...]) -> str:
    return "[" + ",".join(_sql_string(item) for item in values) + "]"


def _send_message(
    connection: _PipeEndpoint, value: dict[str, object], bound: int
) -> None:
    encoded = canonical_json(value).encode("utf-8")
    if len(encoded) > bound:
        encoded = canonical_json(
            {
                "kind": "final",
                "status": "error",
                "code": "folder_query_limited",
                "message": "The private file-query result exceeded its byte bound.",
                "details": {},
            }
        ).encode("utf-8")
    connection.send_bytes(encoded)


def _receive_messages(
    connection: _PipeEndpoint,
    received: dict[str, Any],
    limits: LocalFileQueryLimits,
) -> None:
    """Record the worker's last ``final`` and ``join_checks`` in ``received``."""

    while connection.poll(0):
        try:
            raw = connection.recv_bytes(
                maxlength=_response_bound(limits.max_result_bytes)
            )
        except (EOFError, ConnectionResetError):
            break
        try:
            message = json.loads(raw)
        except (UnicodeError, json.JSONDecodeError) as error:
            raise LocalFileQueryError(
                "folder_query_invalid",
                "The private file-query worker returned a malformed result.",
            ) from error
        if not isinstance(message, dict) or message.get("kind") not in {
            "ready",
            "final",
            "join_checks",
        }:
            raise LocalFileQueryError(
                "folder_query_invalid",
                "The private file-query worker returned an invalid result.",
            )
        if message.get("kind") == "ready":
            received.setdefault("ready_at", time.monotonic())
        elif message.get("kind") == "final":
            received["final"] = message
            received.setdefault("final_at", time.monotonic())
        elif message.get("kind") == "join_checks":
            # Optional diagnostics: a malformed report is dropped, not fatal.
            if message.get("status") in {"complete", "partial"} and isinstance(
                message.get("checks"), list
            ):
                received["join_checks"] = message


def _create_private_scratch(parent: Path) -> Path:
    try:
        parent.mkdir(mode=0o700, parents=False, exist_ok=True)
        facts = parent.lstat()
        if (
            not stat.S_ISDIR(facts.st_mode)
            or stat.S_ISLNK(facts.st_mode)
            or int(facts.st_uid) != os.getuid()
        ):
            raise OSError("unsafe scratch parent")
        path = Path(tempfile.mkdtemp(prefix="query-", dir=parent))
        path.chmod(0o700)
        return path
    except OSError as error:
        raise LocalFileQueryError(
            "workspace_unavailable",
            "Private file-query scratch space is unavailable.",
        ) from error


def _remove_private_scratch(path: Path) -> None:
    try:
        facts = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(facts.st_mode) or stat.S_ISLNK(facts.st_mode):
        raise LocalFileQueryError(
            "workspace_unavailable",
            "Private file-query scratch state changed unexpectedly.",
        )
    shutil.rmtree(path)


def _directory_bytes(path: Path) -> int:
    total = 0
    pending = [path]
    while pending:
        directory = pending.pop()
        try:
            entries = tuple(os.scandir(directory))
        except FileNotFoundError:
            continue
        for entry in entries:
            try:
                facts = entry.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            if stat.S_ISREG(facts.st_mode):
                total += int(facts.st_size)
            elif stat.S_ISDIR(facts.st_mode) and not stat.S_ISLNK(facts.st_mode):
                pending.append(Path(entry.path))
    return total


def _process_rss_bytes(pid: int | None) -> int | None:
    if pid is None:
        return None
    if sys.platform.startswith("linux"):
        try:
            fields = Path(f"/proc/{pid}/statm").read_text(encoding="ascii").split()
            return int(fields[1]) * int(os.sysconf("SC_PAGE_SIZE"))
        except (FileNotFoundError, OSError, ValueError, IndexError):
            return None
    if sys.platform == "darwin":
        return _darwin_process_rss_bytes(pid)
    return None


class _ProcTaskInfo(ctypes.Structure):
    _fields_ = [
        ("virtual_size", ctypes.c_uint64),
        ("resident_size", ctypes.c_uint64),
        ("total_user", ctypes.c_uint64),
        ("total_system", ctypes.c_uint64),
        ("threads_user", ctypes.c_uint64),
        ("threads_system", ctypes.c_uint64),
        ("policy", ctypes.c_int32),
        ("faults", ctypes.c_int32),
        ("pageins", ctypes.c_int32),
        ("cow_faults", ctypes.c_int32),
        ("messages_sent", ctypes.c_int32),
        ("messages_received", ctypes.c_int32),
        ("syscalls_mach", ctypes.c_int32),
        ("syscalls_unix", ctypes.c_int32),
        ("csw", ctypes.c_int32),
        ("threadnum", ctypes.c_int32),
        ("numrunning", ctypes.c_int32),
        ("priority", ctypes.c_int32),
    ]


def _darwin_process_rss_bytes(pid: int) -> int | None:
    function = _darwin_proc_pidinfo()
    if function is None:
        return None
    try:
        info = _ProcTaskInfo()
        size = ctypes.sizeof(info)
        returned = function(pid, 4, 0, ctypes.byref(info), size)
        return int(info.resident_size) if returned == size else None
    except (AttributeError, OSError):
        return None


@lru_cache(maxsize=1)
def _darwin_proc_pidinfo() -> Any | None:
    try:
        library = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        function = library.proc_pidinfo
        function.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        function.restype = ctypes.c_int
        return function
    except (AttributeError, OSError):
        return None


def _set_worker_limits(query_seconds: float) -> None:
    try:
        import resource
    except ImportError:
        return
    cpu = math.ceil(query_seconds) + 5
    requested = {
        "RLIMIT_CPU": (cpu, cpu + 1),
        "RLIMIT_FSIZE": (2 * _GIB, 2 * _GIB),
        "RLIMIT_NOFILE": (2_048, 2_048),
        "RLIMIT_CORE": (0, 0),
    }
    for name, desired in requested.items():
        resource_id = getattr(resource, name, None)
        if resource_id is None:
            continue
        try:
            current = resource.getrlimit(resource_id)
            hard = (
                desired[1]
                if current[1] == resource.RLIM_INFINITY
                else min(desired[1], current[1])
            )
            soft = min(desired[0], hard)
            resource.setrlimit(resource_id, (soft, hard))
        except (OSError, ValueError):
            if name in {"RLIMIT_CPU", "RLIMIT_FSIZE", "RLIMIT_CORE"}:
                raise _WorkerFailure(
                    "dependency_unavailable",
                    "The private file-query worker limits are unavailable.",
                    {"limit": name},
                )


__all__ = [
    "LocalFileQueryBackend",
    "LocalFileQueryError",
    "LocalFileQueryLimits",
    "LocalFileQueryResult",
]
