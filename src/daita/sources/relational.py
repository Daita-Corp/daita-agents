"""Catalog structure from information_schema rows, and a shared SQL read backend.

A relational engine supplies the SQL and the driver; this module owns what every
such source must do the same way: what one discovery pass describes and how its
revision is formed, and how one admitted read is bounded, projected, exported
and reported without driver text crossing.
"""

from __future__ import annotations

import asyncio
import base64
import math
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from hashlib import sha256
from typing import Any, Protocol
from urllib.parse import quote
from uuid import UUID

from .._json import canonical_json
from ..artifacts.models import ArtifactError
from ..artifacts.renderers import (
    ExactArrowRenderer,
    ExactCsvRenderer,
    ExactXlsxProvenance,
    ExactXlsxRenderer,
    arrow_schema,
)
from ..catalog.models import (
    CatalogFacet,
    CatalogRelationship,
    CatalogTier,
    RelationshipFieldPair,
    ResourceBatch,
    ResourceKind,
    TabularColumn,
    TabularFacet,
    TabularIndex,
    catalog_resource_id,
)
from ..domains.data.capabilities import SqlReadResult
from ..domains.data.export_capabilities import (
    ExactTabularExportResult,
    ExactTabularProgress,
    resolved_exact_export_sensitivity,
)
from ..domains.data.results import project_result_rows
from ..domains.data.sql import CheckedRead, denied_relations
from ..errors import DaitaError, ErrorRetryability
from ..run_modes import MAX_QUERY_STATEMENT_SECONDS
from ..security import SecretProvider, default_secret_provider
from ..storage.sqlite_records import (
    SourcePermissionStateError,
    SourceReadMode,
    SourceReadScope,
)
from .discovery import detailed_entry, linked_revisions, plan_detail, references
from .models import DiscoveryRequest, SourceProbe, SourceRegistration
from .protocols import SourceReadScopeStore

TableKey = tuple[str, str]

MAX_QUERY_ROWS = 100_000
MAX_QUERY_BYTES = 64 * 1_024 * 1_024
MAX_RESULT_COLUMNS = 512
LOOKUP_SECONDS = 5.0
_MAX_VALUE_DEPTH = 32
_PERMANENT_QUERY_ERRORS = frozenset(
    {
        "not_permitted",
        "query_invalid",
        "query_data_error",
        "query_result_too_wide",
        "query_value_unsupported",
        "read_only_violation",
        "resource_read_not_allowed",
        "source_adapter_mismatch",
        "source_not_available",
    }
)


class RelationalQueryError(DaitaError):
    """A read's failure by category; driver and server text never cross."""

    def __init__(
        self,
        code: str,
        message: str,
        details: Mapping[str, object] | None = None,
        *,
        undefined_object: bool = False,
    ) -> None:
        self.code = code
        self.details = dict(details or {})
        # The source says a table or column is missing; the catalog may be stale.
        self.undefined_object = undefined_object
        super().__init__(
            message,
            error_code=code,
            retryability=(
                ErrorRetryability.PERMANENT
                if code in _PERMANENT_QUERY_ERRORS
                else ErrorRetryability.UNKNOWN
            ),
        )


# --- Discovery --------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RelationalReference:
    """One declared foreign key, its columns in key order."""

    name: str
    source: TableKey
    target: TableKey
    source_columns: tuple[str, ...]
    target_columns: tuple[str, ...]
    on_update: str
    on_delete: str


class InformationSchemaReader(Protocol):
    """An engine's information_schema queries, read within one discovery pass."""

    async def relations(
        self, schemas: tuple[str, ...], limit: int
    ) -> Sequence[tuple[str, str, ResourceKind]]: ...

    async def columns(
        self, tables: Sequence[TableKey]
    ) -> Mapping[TableKey, Sequence[TabularColumn]]: ...

    async def indexes(
        self, tables: Sequence[TableKey]
    ) -> Mapping[TableKey, Sequence[TabularIndex]]: ...

    async def references(
        self, schemas: tuple[str, ...], limit: int
    ) -> Sequence[RelationalReference]: ...

    async def estimates(
        self, tables: Sequence[TableKey]
    ) -> Mapping[TableKey, int | None]: ...


@dataclass(frozen=True, slots=True)
class _Table:
    schema: str
    name: str
    kind: ResourceKind
    columns: tuple[TabularColumn, ...]
    indexes: tuple[TabularIndex, ...]

    def payload(self) -> dict[str, object]:
        return {
            "columns": tuple(column.to_payload() for column in self.columns),
            "indexes": tuple(index.to_payload() for index in self.indexes),
            "kind": self.kind.value,
            "name": self.name,
            "schema": self.schema,
        }


@dataclass(frozen=True, slots=True)
class InformationSchemaReconciler:
    """Builds one pass's inventory and detail from an engine's information_schema.

    Resources are ``schema.table``; a table whose columns or indexes a limit cut
    marks the pass truncated, and the revision hashes only structure.
    """

    uri_scheme: str

    def external_uri(self, source_id: str, schema: str, name: str) -> str:
        return (
            f"{self.uri_scheme}://{source_id}/"
            f"{quote(schema, safe='')}/{quote(name, safe='')}"
        )

    async def reconcile(
        self,
        request: DiscoveryRequest,
        reader: InformationSchemaReader,
        schemas: tuple[str, ...],
    ) -> tuple[ResourceBatch, ResourceBatch]:
        listed = list(await reader.relations(schemas, request.max_inventory + 1))
        inventory_truncated = len(listed) > request.max_inventory
        listed = listed[: request.max_inventory]
        plan = plan_detail(
            tuple(
                (catalog_resource_id(request.source_id, kind, f"{s}.{n}"), s)
                for s, n, kind in listed
            ),
            request.previous,
            max_resources=request.max_resources,
            scopes=request.scopes,
            fill=request.fill,
        )
        truncated = plan.truncated
        max_columns = request.max_columns_per_resource
        max_indexes = request.max_indexes_per_resource
        wanted = [
            listed[position][:2] for position, tabular in plan.chosen if tabular is None
        ]
        read_columns = await reader.columns(wanted) if wanted else {}
        read_indexes = await reader.indexes(wanted) if wanted else {}
        tables: list[_Table] = []
        for position, tabular in plan.chosen:
            schema, name, kind = listed[position]
            if tabular is not None:
                # The previous read may have been cut at these limits.
                truncated |= (
                    len(tabular.columns) >= max_columns
                    or len(tabular.indexes) >= max_indexes
                )
                columns, indexes = tabular.columns, tabular.indexes
            else:
                found = tuple(read_columns.get((schema, name), ()))
                columns = _cut_columns(found, max_columns)
                known = {column.name for column in columns}
                found_indexes = tuple(read_indexes.get((schema, name), ()))
                indexes = tuple(
                    index
                    for index in found_indexes[:max_indexes]
                    if set(index.columns) <= known
                )
                truncated |= (
                    len(found) > max_columns or len(found_indexes) > max_indexes
                )
            tables.append(_Table(schema, name, kind, columns, indexes))
        found_references = list(
            await reader.references(schemas, request.max_relationships + 1)
        )
        truncated |= len(found_references) > request.max_relationships
        known_columns = {
            (table.schema, table.name): {column.name for column in table.columns}
            for table in tables
        }
        kept_references = sorted(
            (
                item
                for item in found_references[: request.max_relationships]
                if item.source in known_columns
                and item.target in known_columns
                and item.source_columns
                and len(item.source_columns) == len(item.target_columns)
                and set(item.source_columns) <= known_columns[item.source]
                and set(item.target_columns) <= known_columns[item.target]
            ),
            key=lambda item: (*item.source, item.name),
        )
        tables.sort(key=lambda item: (item.schema, item.name))
        revision = (
            "catalog:sha256:"
            + sha256(
                canonical_json(
                    {
                        "relationships": tuple(
                            _reference_payload(item) for item in kept_references
                        ),
                        "tables": tuple(item.payload() for item in tables),
                    }
                ).encode("utf-8")
            ).hexdigest()
        )
        estimates = (
            await reader.estimates([(t.schema, t.name) for t in tables])
            if tables
            else {}
        )
        return self._batches(
            request,
            listed,
            inventory_truncated,
            tables,
            kept_references,
            estimates,
            revision,
            truncated,
        )

    def _batches(
        self,
        request: DiscoveryRequest,
        listed: Sequence[tuple[str, str, ResourceKind]],
        inventory_truncated: bool,
        tables: Sequence[_Table],
        kept_references: Sequence[RelationalReference],
        estimates: Mapping[TableKey, int | None],
        revision: str,
        truncated: bool,
    ) -> tuple[ResourceBatch, ResourceBatch]:
        inventory = ResourceBatch(
            tier=CatalogTier.INVENTORY,
            entries=tuple(
                request.inventory_entry(
                    kind=kind,
                    native_identity=f"{schema}.{name}",
                    name=name,
                    external_uri=self.external_uri(request.source_id, schema, name),
                )
                for schema, name, kind in listed
            ),
            truncated=inventory_truncated,
        )
        ids = {
            (table.schema, table.name): catalog_resource_id(
                request.source_id, table.kind, f"{table.schema}.{table.name}"
            )
            for table in tables
        }
        relationships: list[CatalogRelationship] = [
            references(
                request,
                from_resource_id=ids[item.source],
                to_resource_id=ids[item.target],
                field_pairs=tuple(
                    RelationshipFieldPair(
                        source_field=source, target_field=target, ordinal=index
                    )
                    for index, (source, target) in enumerate(
                        zip(item.source_columns, item.target_columns, strict=True)
                    )
                ),
                attributes={
                    "constraint_name": item.name,
                    "on_delete": item.on_delete,
                    "on_update": item.on_update,
                },
            )
            for item in kept_references
        ]
        ordered = tuple(sorted(relationships, key=lambda item: item.id))
        linked = linked_revisions(ordered)
        entries = tuple(
            detailed_entry(
                request,
                kind=table.kind,
                native_identity=f"{table.schema}.{table.name}",
                name=table.name,
                external_uri=self.external_uri(
                    request.source_id, table.schema, table.name
                ),
                facets=(
                    CatalogFacet.from_tabular(
                        resource_id=ids[(table.schema, table.name)],
                        sync_id=request.sync_id,
                        observed_at=request.requested_at,
                        facet=TabularFacet(
                            columns=table.columns,
                            indexes=table.indexes,
                            row_count_estimate=estimates.get(
                                (table.schema, table.name)
                            ),
                        ),
                    ),
                ),
                relationship_revisions=linked.get(ids[(table.schema, table.name)], ()),
                source_revision=revision,
            )
            for table in tables
        )
        detail = ResourceBatch(
            tier=CatalogTier.DETAIL,
            entries=entries,
            relationships=ordered,
            truncated=truncated,
            source_revision=revision,
        )
        return inventory, detail


def _cut_columns(
    columns: tuple[TabularColumn, ...], limit: int
) -> tuple[TabularColumn, ...]:
    """The first ``limit`` columns; a primary key the cut splits shows not at all."""

    kept = columns[:limit]
    if any(column.primary_key_ordinal for column in columns[limit:]):
        return tuple(replace(column, primary_key_ordinal=None) for column in kept)
    return kept


def _reference_payload(item: RelationalReference) -> dict[str, object]:
    return {
        "name": item.name,
        "on_delete": item.on_delete,
        "on_update": item.on_update,
        "source": ".".join(item.source),
        "source_columns": item.source_columns,
        "target": ".".join(item.target),
        "target_columns": item.target_columns,
    }


# --- Reads ------------------------------------------------------------------


class RelationalSession(Protocol):
    """One read-only transaction with the server's own time limit set."""

    async def read(
        self, sql: str, parameters: tuple[object, ...]
    ) -> tuple[tuple[str, ...], AsyncIterator[tuple[object, ...]]]:
        """Stream a checked read written in the dialect's parameter style."""

    async def fetch(
        self, sql: str, parameters: tuple[object, ...] = ()
    ) -> list[tuple[object, ...]]:
        """Run code-owned SQL written in the driver's parameter style."""


class RelationalEngine(Protocol):
    """What one SQL engine contributes to :class:`RelationalReadBackend`."""

    adapter_id: str
    label: str

    def session(
        self,
        registration: SourceRegistration,
        secrets: SecretProvider,
        timeout_seconds: float,
    ) -> AbstractAsyncContextManager[RelationalSession]: ...

    def classify(
        self, error: Exception, read: CheckedRead | None, timeout_seconds: float
    ) -> RelationalQueryError: ...

    async def search(
        self,
        session: RelationalSession,
        schemas: tuple[str, ...],
        words: tuple[str, ...],
        limit: int,
    ) -> tuple[Mapping[str, object], ...]: ...

    async def describe(
        self, session: RelationalSession, schemas: tuple[str, ...], name: str
    ) -> Mapping[str, object] | None: ...

    async def probe(
        self, session: RelationalSession, schemas: tuple[str, ...]
    ) -> dict[str, str]: ...


class RelationalReadBackend:
    """Bounded reads, exact exports, live lookup and change probes for one engine.

    Each call rechecks the source and its read scope, opens one connection in a
    read-only transaction with a server-side time limit, and closes it after.
    """

    def __init__(
        self,
        engine: RelationalEngine,
        sources: SourceReadScopeStore,
        secret_provider: SecretProvider | None = None,
        *,
        statement_timeout_seconds: float = 5.0,
        deadline_reader: Callable[[], float | None] | None = None,
    ) -> None:
        if not isinstance(sources, SourceReadScopeStore):
            raise TypeError("sources must implement SourceReadScopeStore")
        if not 0 < float(statement_timeout_seconds) <= MAX_QUERY_STATEMENT_SECONDS:
            raise ValueError("statement_timeout_seconds is out of range")
        self._engine = engine
        self._sources = sources
        self._secrets = default_secret_provider(secret_provider)
        self._statement_timeout = float(statement_timeout_seconds)
        self._deadline_reader = deadline_reader

    def _until(self, seconds: float) -> float:
        """The loop time a step must end by: its own limit or the run's, sooner."""

        deadline = asyncio.get_running_loop().time() + seconds
        run = None if self._deadline_reader is None else self._deadline_reader()
        return deadline if run is None else min(deadline, run)

    async def retire_source(self, agent_id: str, source_id: str) -> None:
        """Nothing is pooled, so nothing outlives a read."""

    async def close(self) -> None:
        """Nothing is pooled, so nothing outlives a read."""

    async def _current_source(
        self, agent_id: str, source_id: str
    ) -> tuple[SourceRegistration, SourceReadScope | None]:
        label = self._engine.label
        registration = await self._sources.load_source(agent_id, source_id)
        if (
            registration is None
            or registration.agent_id != agent_id
            or registration.id != source_id
            or not registration.active
        ):
            raise RelationalQueryError(
                "source_not_available",
                f"The {label} source is not attached to this agent.",
            )
        if registration.adapter_id != self._engine.adapter_id:
            raise RelationalQueryError(
                "source_adapter_mismatch",
                f"The selected source is not a {label} source.",
            )
        try:
            scope = await self._sources.load_source_read_scope(agent_id, source_id)
        except SourcePermissionStateError:
            raise RelationalQueryError(
                "source_permission_state_invalid",
                "Stored source permission state is missing or invalid.",
            ) from None
        return registration, scope

    async def _admit(
        self, agent_id: str, source_id: str, read: CheckedRead
    ) -> SourceRegistration:
        """Recheck current permission, since a read can queue after it was prepared."""

        registration, scope = await self._current_source(agent_id, source_id)
        denied = denied_relations(read, scope)
        if denied is None or denied:
            raise RelationalQueryError(
                "resource_read_not_allowed",
                f"{', '.join(denied or ('This source',))} is not available for "
                "reading in this run.",
            )
        return registration

    def _timeout(self, timeout_seconds: float | None) -> float:
        if timeout_seconds is None:
            return self._statement_timeout
        if not 0 < float(timeout_seconds) <= MAX_QUERY_STATEMENT_SECONDS:
            raise ValueError(
                "timeout_seconds must be from 0 through "
                f"{MAX_QUERY_STATEMENT_SECONDS:g}"
            )
        return float(timeout_seconds)

    async def execute_read(
        self,
        *,
        agent_id: str,
        source_id: str,
        read: CheckedRead,
        max_rows: int,
        max_bytes: int,
        timeout_seconds: float | None = None,
    ) -> SqlReadResult:
        timeout = self._timeout(timeout_seconds)
        if type(max_rows) is not int or not 1 <= max_rows <= MAX_QUERY_ROWS:
            raise ValueError("max_rows must be from one through 100000")
        if type(max_bytes) is not int or not 2 <= max_bytes <= MAX_QUERY_BYTES:
            raise ValueError("max_bytes must be from two through 67108864")
        registration = await self._admit(agent_id, source_id, read)
        failure: RelationalQueryError | None = None
        rows: list[Mapping[str, object]] = []
        columns: tuple[str, ...] = ()
        try:
            async with asyncio.timeout_at(self._until(timeout + 1.0)):
                async with self._engine.session(
                    registration, self._secrets, timeout
                ) as session:
                    raw_columns, stream = await session.read(
                        read.canonical_sql, read.parameters
                    )
                    columns = _wide_checked(unique_columns(raw_columns))
                    projected = 2
                    async for values in stream:
                        row = {
                            column: json_value(value)
                            for column, value in zip(columns, values, strict=True)
                        }
                        rows.append(row)
                        projected += len(canonical_json(row).encode("utf-8")) + 1
                        if len(rows) > max_rows or projected > max_bytes:
                            break
        except (asyncio.CancelledError, ImportError, RelationalQueryError):
            raise
        except Exception as error:
            # Driver and server errors can carry bound values or credentials;
            # only their category crosses, after the original context ends.
            failure = self._engine.classify(error, read, timeout)
        if failure is not None:
            raise failure
        projection = await asyncio.to_thread(
            project_result_rows, tuple(rows), max_rows=max_rows, max_bytes=max_bytes
        )
        return SqlReadResult(
            source_id=source_id,
            canonical_sql=read.canonical_sql,
            sql_fingerprint=read.sql_fingerprint,
            resource_ids=read.resource_ids,
            columns=columns,
            projection=projection,
            resource_names=read.resource_names,
        )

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
    ) -> ExactTabularExportResult:
        """Run one fresh read through the selected exact renderer."""

        registration = await self._admit(agent_id, source_id, read)
        sensitivity = resolved_exact_export_sensitivity(
            (registration.presentation_sensitivity.value,)
        )
        completed = {"rows": 0, "columns": 0, "bytes": 0}
        failure: RelationalQueryError | None = None
        content = b""
        columns: tuple[str, ...] = ()
        row_count = 0
        try:
            async with asyncio.timeout_at(self._until(timeout_seconds)):
                async with self._engine.session(
                    registration, self._secrets, timeout_seconds
                ) as session:
                    raw_columns, stream = await session.read(
                        read.canonical_sql, read.parameters
                    )
                    renderer = _renderer(
                        format_name,
                        raw_columns,
                        ExactXlsxProvenance(
                            source_id=source_id,
                            resource_ids=read.resource_ids,
                            sql_fingerprint=read.sql_fingerprint,
                            parameters_sha256=parameters_sha256,
                            sensitivity=sensitivity,
                            created_at=created_at,
                        ),
                        max_rows=max_rows,
                        max_columns=max_columns,
                        max_bytes=max_bytes,
                        max_seconds=timeout_seconds,
                    )
                    async for values in stream:
                        renderer.append(_export_values(values))
                        completed.update(
                            rows=renderer.row_count,
                            columns=len(renderer.columns),
                            bytes=renderer.byte_count,
                        )
                        if progress is not None:
                            progress(
                                renderer.row_count,
                                len(renderer.columns),
                                renderer.byte_count,
                            )
                    content = renderer.finish()
                    columns, row_count = renderer.columns, renderer.row_count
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
        except (
            asyncio.CancelledError,
            ImportError,
            ArtifactError,
            RelationalQueryError,
        ):
            raise
        except Exception as error:
            failure = self._engine.classify(error, read, timeout_seconds)
        if failure is not None:
            raise failure
        return ExactTabularExportResult(
            format=format_name,
            adapter_id=self._engine.adapter_id,
            source_id=source_id,
            sql_fingerprint=read.sql_fingerprint,
            resource_ids=read.resource_ids,
            columns=columns,
            row_count=row_count,
            content=content,
            sensitivity=sensitivity,
            column_types=arrow_schema(content)[1] if format_name == "arrow" else (),
        )

    async def _lookup(self, agent_id: str, source_id: str, work: Any) -> Any:
        """Run code-owned catalog queries in one bounded read-only transaction."""

        registration, scope = await self._current_source(agent_id, source_id)
        if scope is None or scope.mode is SourceReadMode.NONE:
            raise RelationalQueryError(
                "resource_read_not_allowed",
                "This source is not available for reading in this run.",
            )
        failed = False
        try:
            async with asyncio.timeout_at(self._until(LOOKUP_SECONDS + 1.0)):
                async with self._engine.session(
                    registration, self._secrets, LOOKUP_SECONDS
                ) as session:
                    return await work(session, configured_schemas(registration))
        except (asyncio.CancelledError, ImportError, RelationalQueryError):
            raise
        except Exception:
            failed = True
        if failed:
            # Driver and server text can carry addresses; none of it crosses.
            raise RelationalQueryError(
                "source_unreachable",
                f"The {self._engine.label} source could not be inspected.",
            )
        raise AssertionError("lookup finished without a result")

    async def search_names(
        self, *, agent_id: str, source_id: str, words: tuple[str, ...], limit: int
    ) -> tuple[Mapping[str, object], ...]:
        """Match words against table and column names; no words lists every one."""

        async def work(
            session: RelationalSession, schemas: tuple[str, ...]
        ) -> tuple[Mapping[str, object], ...]:
            return await self._engine.search(session, schemas, words, limit)

        result: tuple[Mapping[str, object], ...] = await self._lookup(
            agent_id, source_id, work
        )
        return result

    async def describe_name(
        self, *, agent_id: str, source_id: str, name: str
    ) -> Mapping[str, object] | None:
        """Describe one table or one configured schema live; None when absent."""

        async def work(
            session: RelationalSession, schemas: tuple[str, ...]
        ) -> Mapping[str, object] | None:
            return await self._engine.describe(session, schemas, name)

        result: Mapping[str, object] | None = await self._lookup(
            agent_id, source_id, work
        )
        return result

    async def probe(
        self, *, agent_id: str, source_id: str, cursor: str | None
    ) -> SourceProbe:
        """One token per configured schema the account can see.

        Not bound by the read scope: it reports hashes of names and structure.
        """

        del cursor
        from .protocols import ResourceAdapterError

        code = f"{self._engine.adapter_id}_probe_failed"
        try:
            registration, _ = await self._current_source(agent_id, source_id)
            async with asyncio.timeout_at(self._until(LOOKUP_SECONDS + 1.0)):
                async with self._engine.session(
                    registration, self._secrets, LOOKUP_SECONDS
                ) as session:
                    tokens = await self._engine.probe(
                        session, configured_schemas(registration)
                    )
            return SourceProbe(checked_at=datetime.now(UTC), tokens=tokens)
        except asyncio.CancelledError:
            raise
        except RelationalQueryError as error:
            code = error.code
        except TimeoutError:
            code = f"{self._engine.adapter_id}_probe_timeout"
        except Exception:
            pass
        raise ResourceAdapterError(
            source_id, code, f"The {self._engine.label} source could not be probed."
        )


def configured_schemas(registration: SourceRegistration) -> tuple[str, ...]:
    schemas = registration.configuration.get("schemas")
    if not isinstance(schemas, tuple | list) or not all(
        isinstance(item, str) for item in schemas
    ):
        raise RelationalQueryError(
            "source_configuration_invalid", "The source's schemas are invalid."
        )
    return tuple(schemas)


def _wide_checked(columns: tuple[str, ...]) -> tuple[str, ...]:
    if len(columns) > MAX_RESULT_COLUMNS:
        raise RelationalQueryError(
            "query_result_too_wide", "The result exceeds the bounded column limit."
        )
    return columns


def _renderer(
    format_name: str,
    columns: tuple[str, ...],
    provenance: ExactXlsxProvenance,
    **bounds: Any,
) -> ExactArrowRenderer | ExactCsvRenderer | ExactXlsxRenderer:
    if format_name == "csv":
        return ExactCsvRenderer(columns, **bounds)
    if format_name == "arrow":
        return ExactArrowRenderer(columns, **bounds)
    if format_name == "xlsx":
        return ExactXlsxRenderer(columns, provenance=provenance, **bounds)
    raise ValueError("exact tabular format is invalid")


def _export_values(values: tuple[object, ...]) -> tuple[object, ...]:
    # Renderers take plain scalars; sets (MySQL SET) become sorted text.
    return tuple(
        ",".join(sorted(value)) if isinstance(value, set | frozenset) else value
        for value in values
    )


def unique_columns(values: Sequence[str]) -> tuple[str, ...]:
    """Result names as JSON keys: blanks named by position, duplicates suffixed."""

    bases = tuple(
        value.strip() if value.strip() else f"column_{index}"
        for index, value in enumerate(values)
    )
    reserved = set(bases)
    result: list[str] = []
    used: set[str] = set()
    for base in bases:
        candidate = base
        suffix = 2
        while candidate in used or (candidate != base and candidate in reserved):
            candidate = f"{base}__{suffix}"
            suffix += 1
        used.add(candidate)
        result.append(candidate)
    return tuple(result)


def _unsupported() -> RelationalQueryError:
    return RelationalQueryError(
        "query_value_unsupported",
        "The source returned a value outside the bounded JSON projection.",
    )


def json_value(value: object, *, _depth: int = 0) -> object:
    """One driver value as JSON, exact decimals and binary tagged."""

    if _depth > _MAX_VALUE_DEPTH:
        raise _unsupported()
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _unsupported()
        return value
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise _unsupported()
        # JSON numbers cannot keep exact decimal precision.
        return {"type": "decimal", "value": str(value)}
    if isinstance(value, datetime | date | time):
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
    if isinstance(value, bytes | bytearray):
        return {"encoding": "base64", "value": base64.b64encode(value).decode("ascii")}
    if isinstance(value, set | frozenset):
        return sorted(str(item) for item in value)
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise _unsupported()
        return {key: json_value(item, _depth=_depth + 1) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [json_value(item, _depth=_depth + 1) for item in value]
    raise _unsupported()


__all__ = [
    "InformationSchemaReader",
    "InformationSchemaReconciler",
    "RelationalEngine",
    "RelationalQueryError",
    "RelationalReadBackend",
    "RelationalReference",
    "RelationalSession",
    "configured_schemas",
    "json_value",
    "unique_columns",
]
