"""Discover and inspect read-only SQLite resources."""

from __future__ import annotations

import asyncio
import os
import re
import sqlite3
import stat
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ....catalog.models import (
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
from ...discovery import (
    DiscoveryAdapter,
    detailed_entry,
    linked_revisions,
    plan_detail,
    references,
)
from ...models import (
    DiscoveryRequest,
    SourceHealth,
    SourceRegistration,
)
from ...protocols import ResourceAdapterError

# Closing any descriptor of a file drops every POSIX lock this process holds on it,
# including those of a write in progress. A write holds this lock for its whole
# transaction, and a read takes it to close the descriptor it opened itself.
# shortcut: one lock for all files, split it per file if writes ever delay reads.
SOURCE_FILE_LOCKS = threading.Lock()


def close_source_descriptor(descriptor: int) -> None:
    with SOURCE_FILE_LOCKS:
        os.close(descriptor)


def _native_identity(name: str) -> str:
    """SQLite treats names case-insensitively, so one table has one identity."""

    from ....domains.data.sql import sqlite_identifier_key

    return f"main.{sqlite_identifier_key(name)}"


class SQLiteSourceError(ResourceAdapterError):
    def __init__(self, code: str, message: str, *, source_id: str = "sqlite:unopened"):
        super().__init__(source_id, code, message)


@dataclass(frozen=True, slots=True)
class SQLiteSource:
    path: str | Path
    name: str | None = None

    async def open(
        self,
        *,
        agent_id: str,
        attached_at: datetime,
        clock: Callable[[], datetime],
    ) -> SQLiteResourceAdapter:
        path = _safe_source_path(self.path)
        display_name = self.name or path.stem
        configuration: dict[str, object] = {"path": str(path)}
        registration = SourceRegistration.build(
            agent_id=agent_id,
            adapter_id="sqlite",
            native_identity=str(path),
            display_name=display_name,
            configuration=configuration,
            attached_at=attached_at,
        )
        try:
            connection = await asyncio.to_thread(_open_read_only, path)
        except sqlite3.Error as error:
            raise SQLiteSourceError(
                "sqlite_open_failed",
                "SQLite source could not be opened as a read-only database.",
                source_id=registration.id,
            ) from error
        return SQLiteResourceAdapter(
            registration=registration,
            connection=connection,
            clock=clock,
        )


def sqlite_source_from_registration(
    registration: SourceRegistration,
    *,
    secret_provider: object = None,
) -> SQLiteSource:
    """Reconstruct one admitted SQLite source from its exact stored configuration."""

    del secret_provider
    configuration = registration.configuration
    if set(configuration) != {"path"}:
        raise ValueError("source configuration fields are invalid")
    path = configuration["path"]
    if not isinstance(path, str) or not path:
        raise ValueError("source configuration text is invalid")
    return SQLiteSource(path=path, name=registration.display_name)


class SQLiteResourceAdapter(DiscoveryAdapter):
    def __init__(
        self,
        *,
        registration: SourceRegistration,
        connection: sqlite3.Connection,
        clock: Callable[[], datetime],
    ) -> None:
        super().__init__(registration=registration, clock=clock)
        self._connection = connection

    async def _discover(
        self, request: DiscoveryRequest
    ) -> tuple[ResourceBatch, ResourceBatch]:
        require_outside_agent_homes(
            Path(str(self._registration.configuration["path"])),
            request.agent_home,
            source_id=self._registration.id,
        )
        cancellation = threading.Event()
        worker = asyncio.create_task(
            asyncio.to_thread(
                _discover,
                self._connection,
                self._registration,
                request,
                cancellation,
            )
        )
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            cancellation.set()
            while not worker.done():
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    continue
                except BaseException:
                    break
            raise

    async def health(self) -> SourceHealth:
        async with self._lock:
            checked_at = self._clock()
            if self._closed:
                return self._health(
                    checked_at, healthy=False, error_code="source_closed"
                )
            try:
                schema_version, query_only = await asyncio.to_thread(
                    _health,
                    self._connection,
                )
            except sqlite3.Error:
                return self._health(
                    checked_at, healthy=False, error_code="sqlite_health_failed"
                )
            return self._health(
                checked_at,
                healthy=True,
                source_revision=f"schema_version:{schema_version}",
                details={"read_only": bool(query_only)},
            )

    async def _release(self) -> None:
        await asyncio.to_thread(self._connection.close)


@dataclass(frozen=True, slots=True)
class _TableFacts:
    name: str
    kind: ResourceKind
    facet: CatalogFacet
    columns: frozenset[str]


def _safe_source_path(
    value: str | Path,
) -> Path:
    lexical = Path(os.path.abspath(os.fspath(value)))
    try:
        resolved = lexical.resolve(strict=True)
        mode = os.lstat(resolved).st_mode
    except OSError as error:
        raise SQLiteSourceError(
            "sqlite_path_invalid",
            "SQLite source must be an existing unaliased regular file.",
        ) from error
    if lexical != resolved or not stat.S_ISREG(mode):
        raise SQLiteSourceError(
            "sqlite_path_invalid",
            "SQLite source must be an existing unaliased regular file.",
        )
    return resolved


def require_outside_agent_homes(
    path: Path, agent_home: Path | None, *, source_id: str = "sqlite:unopened"
) -> None:
    """Refuse a file in an agent home: that is Daita's own state, never a source.

    The folder of agent homes is refused, not the whole state root, because
    `daita demo` keeps its sample database beside it.
    """

    homes = [Path.home() / ".daita" / "agents"]
    if agent_home is not None:
        homes.append(agent_home.parent)
    resolved = path.resolve()
    if any(folder.resolve() in resolved.parents for folder in homes):
        raise SQLiteSourceError(
            "sqlite_path_private_state",
            "A file inside a Daita agent home is Daita's own state and cannot "
            "be a source.",
            source_id=source_id,
        )


def _open_read_only(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(
        f"{path.as_uri()}?mode=ro",
        uri=True,
        check_same_thread=False,
        timeout=5.0,
    )
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        connection.execute("PRAGMA trusted_schema = OFF")
        connection.execute(
            "SELECT schema_version FROM pragma_schema_version"
        ).fetchone()
        return connection
    except BaseException:
        connection.close()
        raise


def _health(connection: sqlite3.Connection) -> tuple[int, int]:
    schema_version = connection.execute("PRAGMA schema_version").fetchone()[0]
    query_only = connection.execute("PRAGMA query_only").fetchone()[0]
    return int(schema_version), int(query_only)


def _discover(
    connection: sqlite3.Connection,
    registration: SourceRegistration,
    request: DiscoveryRequest,
    cancellation: threading.Event,
) -> tuple[ResourceBatch, ResourceBatch]:
    connection.set_progress_handler(lambda: int(cancellation.is_set()), 500)
    try:
        connection.execute("BEGIN")
        schema_version = int(connection.execute("PRAGMA schema_version").fetchone()[0])
        rows = connection.execute("PRAGMA table_list").fetchall()
        visible = tuple(
            sorted(
                (
                    row
                    for row in rows
                    if row["schema"] == "main"
                    and row["type"] in {"table", "view"}
                    and not str(row["name"]).startswith("sqlite_")
                ),
                key=lambda row: (str(row["name"]), str(row["type"])),
            )
        )
        inventory = ResourceBatch(
            tier=CatalogTier.INVENTORY,
            entries=tuple(
                request.inventory_entry(
                    kind=(
                        ResourceKind.TABLE
                        if row["type"] == "table"
                        else ResourceKind.VIEW
                    ),
                    native_identity=_native_identity(str(row["name"])),
                    name=str(row["name"]),
                    external_uri=f"sqlite://{request.source_id}/main/{row['name']}",
                )
                for row in visible[: request.max_inventory]
            ),
            truncated=len(visible) > request.max_inventory,
        )
        plan = plan_detail(
            tuple(
                (
                    catalog_resource_id(
                        registration.id,
                        (
                            ResourceKind.TABLE
                            if row["type"] == "table"
                            else ResourceKind.VIEW
                        ),
                        _native_identity(str(row["name"])),
                    ),
                    None,
                )
                for row in visible
            ),
            request.previous,
            max_resources=request.max_resources,
            scopes=request.scopes,
            fill=request.fill,
        )
        truncated = plan.truncated

        facts: list[_TableFacts] = []
        for position, previous_facet in plan.chosen:
            row = visible[position]
            name = str(row["name"])
            kind = ResourceKind.TABLE if row["type"] == "table" else ResourceKind.VIEW
            resource_id = catalog_resource_id(
                registration.id,
                kind,
                _native_identity(name),
            )
            if previous_facet is not None:
                columns, indexes = previous_facet.columns, previous_facet.indexes
            else:
                columns, columns_cut = _columns(connection, name, request)
                indexes, indexes_cut = _indexes(
                    connection,
                    name,
                    {column.name for column in columns},
                    request,
                )
                truncated |= columns_cut or indexes_cut
            facet = CatalogFacet.from_tabular(
                resource_id=resource_id,
                sync_id=request.sync_id,
                observed_at=request.requested_at,
                facet=TabularFacet(columns=columns, indexes=indexes),
            )
            facts.append(
                _TableFacts(
                    name=name,
                    kind=kind,
                    facet=facet,
                    columns=frozenset(column.name.casefold() for column in columns),
                )
            )

        facts_by_name = {fact.name: fact for fact in facts}
        relationships, relationships_cut = _relationships(
            connection,
            registration,
            request,
            facts_by_name,
        )
        truncated |= relationships_cut
        source_revision = f"schema_version:{schema_version}"
        linked = linked_revisions(relationships)
        entries = [
            detailed_entry(
                request,
                kind=fact.kind,
                native_identity=_native_identity(fact.name),
                name=fact.name,
                external_uri=f"sqlite://{request.source_id}/main/{fact.name}",
                facets=(fact.facet,),
                relationship_revisions=linked.get(fact.facet.resource_id, ()),
                source_revision=source_revision,
            )
            for fact in facts
        ]
        return inventory, ResourceBatch(
            tier=CatalogTier.DETAIL,
            entries=tuple(entries),
            relationships=relationships,
            truncated=truncated,
            source_revision=source_revision,
        )
    finally:
        connection.set_progress_handler(None, 0)
        if connection.in_transaction:
            connection.execute("ROLLBACK")


def _columns(
    connection: sqlite3.Connection,
    table: str,
    request: DiscoveryRequest,
) -> tuple[tuple[TabularColumn, ...], bool]:
    rows = connection.execute(
        'SELECT cid, name, type, "notnull", dflt_value, pk, hidden '
        "FROM pragma_table_xinfo(?) ORDER BY cid",
        (table,),
    ).fetchall()
    visible_rows = tuple(row for row in rows if int(row["hidden"]) != 1)
    kept = visible_rows[: request.max_columns_per_resource]
    # A primary key the cut splits shows not at all.
    whole_key = sum(1 for row in kept if row["pk"]) == sum(
        1 for row in visible_rows if row["pk"]
    )
    columns = tuple(
        TabularColumn(
            name=str(row["name"]),
            native_type=str(row["type"] or "UNKNOWN"),
            ordinal=int(row["cid"]),
            nullable=not bool(row["notnull"]) and not bool(row["pk"]),
            primary_key_ordinal=(int(row["pk"]) or None) if whole_key else None,
            default_expression=(
                None if row["dflt_value"] is None else str(row["dflt_value"])
            ),
        )
        for row in kept
    )
    return columns, len(kept) < len(visible_rows)


def _indexes(
    connection: sqlite3.Connection,
    table: str,
    known_columns: set[str],
    request: DiscoveryRequest,
) -> tuple[tuple[TabularIndex, ...], bool]:
    rows = connection.execute(
        'SELECT seq, name, "unique", origin, partial '
        "FROM pragma_index_list(?) ORDER BY name",
        (table,),
    ).fetchall()
    indexes: list[TabularIndex] = []
    for row in rows[: request.max_indexes_per_resource]:
        name = str(row["name"])
        column_rows = connection.execute(
            "SELECT seqno, cid, name FROM pragma_index_info(?) ORDER BY seqno",
            (name,),
        ).fetchall()
        columns = tuple(
            str(column["name"]) for column in column_rows if column["name"] is not None
        )
        if not columns or len(columns) != len(column_rows):
            continue
        if any(column not in known_columns for column in columns):
            continue
        sql_row = connection.execute(
            "SELECT sql FROM sqlite_schema WHERE type = 'index' AND name = ?",
            (name,),
        ).fetchone()
        predicate = _index_predicate(None if sql_row is None else sql_row["sql"])
        indexes.append(
            TabularIndex(
                name=name,
                kind="btree",
                columns=columns,
                unique=bool(row["unique"]),
                predicate=predicate,
            )
        )
    return tuple(indexes), len(rows) > request.max_indexes_per_resource


def _index_predicate(sql: object) -> str | None:
    if not isinstance(sql, str):
        return None
    match = re.search(r"\bWHERE\s+(.+)\Z", sql.strip(), re.IGNORECASE | re.DOTALL)
    return None if match is None else match.group(1).strip()


def _relationships(
    connection: sqlite3.Connection,
    registration: SourceRegistration,
    request: DiscoveryRequest,
    facts_by_name: dict[str, _TableFacts],
) -> tuple[tuple[CatalogRelationship, ...], bool]:
    relationships: list[CatalogRelationship] = []
    for table, fact in sorted(facts_by_name.items()):
        if fact.kind is not ResourceKind.TABLE:
            continue
        rows = connection.execute(
            'SELECT id, seq, "table", "from", "to", on_update, '
            "on_delete, match FROM pragma_foreign_key_list(?) ORDER BY id, seq",
            (table,),
        ).fetchall()
        grouped: dict[int, list[sqlite3.Row]] = {}
        for row in rows:
            grouped.setdefault(int(row["id"]), []).append(row)
        for group in grouped.values():
            target_name = str(group[0]["table"])
            target = facts_by_name.get(target_name)
            if target is None or target.kind is not ResourceKind.TABLE:
                continue
            target_fields = [row["to"] for row in group]
            if any(field is None for field in target_fields):
                primary = _primary_key_columns(connection, target_name)
                if len(primary) != len(group):
                    continue
                target_fields = list(primary)
            pairs = tuple(
                RelationshipFieldPair(
                    source_field=str(row["from"]),
                    target_field=str(target_field),
                    ordinal=index,
                )
                for index, (row, target_field) in enumerate(
                    zip(group, target_fields, strict=True)
                )
            )
            # A key naming a column the column limit cut would point outside its table.
            if any(
                pair.source_field.casefold() not in fact.columns
                or pair.target_field.casefold() not in target.columns
                for pair in pairs
            ):
                continue
            if len(relationships) == request.max_relationships:
                return tuple(sorted(relationships, key=lambda item: item.id)), True
            relationships.append(
                references(
                    request,
                    from_resource_id=fact.facet.resource_id,
                    to_resource_id=target.facet.resource_id,
                    field_pairs=pairs,
                    attributes={
                        "match": str(group[0]["match"]),
                        "on_delete": str(group[0]["on_delete"]),
                        "on_update": str(group[0]["on_update"]),
                    },
                )
            )
    return tuple(sorted(relationships, key=lambda item: item.id)), False


def _primary_key_columns(
    connection: sqlite3.Connection,
    table: str,
) -> tuple[str, ...]:
    rows = connection.execute(
        "SELECT name, pk FROM pragma_table_xinfo(?) WHERE pk > 0 ORDER BY pk",
        (table,),
    ).fetchall()
    return tuple(str(row["name"]) for row in rows)


__all__ = [
    "SQLiteResourceAdapter",
    "SQLiteSource",
    "SQLiteSourceError",
    "sqlite_source_from_registration",
]
