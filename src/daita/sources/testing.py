"""Conformance kit for source types: one call checks every declared operation.

``assert_source_type(source_type, factory)`` attaches a source seeded with the
standard dataset (``customers``, ``orders``, one foreign key and one view) to a
throwaway agent and runs the contract of each operation the type declares. An
operation without a contract fails here, not in production. Contracts check
behaviour only: a correct implementation never fails them.

Importing this module contacts no service, resolves no credential and loads no
database driver. It needs no test framework; a failed check raises
``AssertionError``.
"""

from __future__ import annotations

import csv
import sqlite3
import tempfile
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, cast

from .._json import canonical_json
from ..catalog.models import (
    CatalogEntry,
    CatalogFacet,
    CatalogRelationship,
    CatalogResource,
    CatalogTier,
    FacetKind,
    RelationshipFieldPair,
    RelationshipKind,
    ResourceBatch,
    ResourceKind,
    TabularColumn,
    TabularFacet,
    catalog_resource_id,
)
from ..errors import DaitaError
from ..security import SecretProvider, SecretReference
from .discovery import DiscoveryAdapter, detailed_entry, linked_revisions, references
from .models import DiscoveryRequest, ResourceRef, SourceHealth, SourceRegistration
from .protocols import (
    ResourceAdapter,
    ResourceSource,
    SourceClosedError,
    StaleResourceError,
)
from .registry import (
    SourceBackendContext,
    SourceConnectForm,
    SourceFormField,
    SourceOperation,
    SourceType,
    SourceTypeRegistry,
)

if TYPE_CHECKING:
    from ..agent import Agent
    from ..domains.data.capabilities import ReadTabularRequest, TabularFilter
    from ..domains.data.results import BoundedResultProjection

CONTRACT_AGENT_ID = "agent-source-contract"
CONTRACT_NOW = datetime(2026, 10, 19, 12, 0, tzinfo=UTC)
_RUN_ID = "contract-run"


def _expect(condition: object, message: str) -> None:
    if not condition:
        raise AssertionError(message)


async def _raises(
    error: type[BaseException] | tuple[type[BaseException], ...],
    call: Awaitable[object],
    message: str,
) -> BaseException:
    try:
        await call
    except error as raised:
        return raised
    raise AssertionError(message)


# --- The standard dataset ----------------------------------------------------

STANDARD_CUSTOMERS: tuple[Mapping[str, object], ...] = (
    {"id": 1, "name": "Ada", "region": "north"},
    {"id": 2, "name": "Grace", "region": "south"},
    {"id": 3, "name": "Linus", "region": "east"},
    {"id": 4, "name": "Barbara", "region": "west"},
)
STANDARD_ORDERS: tuple[Mapping[str, object], ...] = (
    {"id": 1, "customer_id": 1, "total": 12.5},
    {"id": 2, "customer_id": 1, "total": 7.0},
    {"id": 3, "customer_id": 2, "total": 30.0},
    {"id": 4, "customer_id": 3, "total": 3.25},
    {"id": 5, "customer_id": 4, "total": 18.0},
)
STANDARD_VIEW = "customer_totals"


def standard_sql(schema: str | None = None) -> tuple[str, ...]:
    """Statements that create and fill the dataset; valid SQLite and PostgreSQL."""

    prefix = "" if schema is None else f'"{schema}".'
    rows = [
        f"INSERT INTO {prefix}customers VALUES "
        + ", ".join(
            f"({row['id']}, '{row['name']}', '{row['region']}')"
            for row in STANDARD_CUSTOMERS
        ),
        f"INSERT INTO {prefix}orders VALUES "
        + ", ".join(
            f"({row['id']}, {row['customer_id']}, {row['total']})"
            for row in STANDARD_ORDERS
        ),
    ]
    return (
        f"CREATE TABLE {prefix}customers "
        "(id INTEGER PRIMARY KEY, name TEXT NOT NULL, region TEXT NOT NULL)",
        f"CREATE TABLE {prefix}orders (id INTEGER PRIMARY KEY, customer_id "
        f"INTEGER NOT NULL REFERENCES {prefix}customers (id), total REAL NOT NULL)",
        f"CREATE VIEW {prefix}{STANDARD_VIEW} AS SELECT customer_id, "
        f"SUM(total) AS total FROM {prefix}orders GROUP BY customer_id",
        *rows,
    )


def seed_sqlite(path: Path) -> Path:
    """Write the dataset to a new SQLite database at ``path``."""

    with sqlite3.connect(path) as connection:
        for statement in standard_sql():
            connection.execute(statement)
    connection.close()
    return path


def seed_folder(path: Path) -> Path:
    """Write the dataset's two tables as ``customers.csv`` and ``orders.csv``."""

    path.mkdir(parents=True, exist_ok=True)
    for name, rows in (("customers", STANDARD_CUSTOMERS), ("orders", STANDARD_ORDERS)):
        with (path / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return path


# --- Fixtures ---------------------------------------------------------------


@dataclass(frozen=True)
class ProbeMutation:
    """One scripted change to a source and the scopes whose token must move.

    ``exact`` also requires the catalog to change in those scopes and nowhere
    else; a mutation a probe may treat as a change the catalog never shows
    (a file replaced by an identical one) sets it False.
    """

    name: str
    apply: Callable[[], Awaitable[None]]
    moves: frozenset[str] = frozenset()
    exact: bool = True


def _whole_source(entry: CatalogEntry) -> str:
    del entry
    return "main"


@dataclass(frozen=True)
class SourceFixture:
    """A source holding the standard dataset, and what the contracts need of it.

    ``tables`` names ``customers`` and ``orders`` as the catalog names them
    (``schema.table``, a file path, or a plain table name). ``relational``
    says the source also holds the foreign key and the view. A type that
    declares ``CHANGE_PROBE`` supplies ``mutations`` and ``probe_scope`` (the
    probe scope a catalog entry belongs to); one that declares ``FETCH``
    supplies ``fetch``, building one request from agent and source ids.
    """

    source: ResourceSource
    secret_provider: SecretProvider
    tables: Mapping[str, str]
    relational: bool = True
    mutations: tuple[ProbeMutation, ...] = ()
    probe_scope: Callable[[CatalogEntry], str] = _whole_source
    fetch: Callable[[str, str], object] | None = None

    def __post_init__(self) -> None:
        if set(self.tables) != {"customers", "orders"}:
            raise ValueError("a source fixture names its customers and orders")


SourceFactory = Callable[[Path], Awaitable[SourceFixture]]


# --- Discovery --------------------------------------------------------------


def _request(
    adapter: ResourceAdapter, sync_id: str, agent_home: Path | None = None
) -> DiscoveryRequest:
    return DiscoveryRequest(
        agent_id=adapter.registration.agent_id,
        source_id=adapter.registration.id,
        sync_id=sync_id,
        requested_at=CONTRACT_NOW,
        agent_root=None if agent_home is None else agent_home.parent.parent,
        agent_home=agent_home,
    )


@dataclass(frozen=True)
class ReconcilePass:
    """One reconcile pass: the inventory batch, then the single detail batch."""

    inventory: ResourceBatch
    detail: ResourceBatch

    @property
    def resources(self) -> list[CatalogResource]:
        return [entry.resource for entry in self.detail.entries]

    @property
    def facets(self) -> list[CatalogFacet]:
        return [facet for entry in self.detail.entries for facet in entry.facets]

    @property
    def relationships(self) -> tuple[CatalogRelationship, ...]:
        return self.detail.relationships

    @property
    def truncated(self) -> bool:
        return self.inventory.truncated or self.detail.truncated


async def reconcile_pass(
    adapter: ResourceAdapter, request: DiscoveryRequest
) -> ReconcilePass:
    inventory, detail = [batch async for batch in adapter.reconcile(request)]
    _expect(inventory.tier is CatalogTier.INVENTORY, "first batch is the inventory")
    _expect(detail.tier is CatalogTier.DETAIL, "second batch is the detail")
    return ReconcilePass(inventory, detail)


async def _reconcile(
    adapter: ResourceAdapter, request: DiscoveryRequest
) -> tuple[CatalogEntry, ...]:
    """Run one pass, check each batch against the request, return the detail."""

    batches = [batch async for batch in adapter.reconcile(request)]
    _expect(
        batches and batches[0].tier is CatalogTier.INVENTORY,
        "a pass starts with its inventory",
    )
    _expect(
        [b.tier for b in batches].count(CatalogTier.INVENTORY) == 1,
        "a pass has one inventory batch",
    )
    _expect(batches[-1].tier is CatalogTier.DETAIL, "a pass ends with its detail")
    inventory, *details = batches
    detailed: list[CatalogEntry] = []
    for batch in batches:
        # Reconstruction reruns the batch's own structural validation.
        _expect(replace(batch) == batch, "a batch survives its own validation")
        for entry in batch.entries:
            _expect(
                (entry.resource.agent_id, entry.resource.source_id)
                == (request.agent_id, request.source_id),
                "every resource belongs to the requested source",
            )
            for facet in entry.facets:
                if facet.kind is FacetKind.TABULAR:
                    tabular = TabularFacet.from_payload(facet.payload)
                    _expect(
                        len(tabular.columns) <= request.max_columns_per_resource,
                        "columns stay within the request",
                    )
                    _expect(
                        len(tabular.indexes) <= request.max_indexes_per_resource,
                        "indexes stay within the request",
                    )
        _expect(
            len(batch.relationships) <= request.max_relationships,
            "relationships stay within the request",
        )
    _expect(
        len(inventory.entries) <= request.max_inventory,
        "the inventory stays within the request",
    )
    for batch in details:
        detailed.extend(batch.entries)
    _expect(len(detailed) <= request.max_resources, "detail stays within the request")
    _expect(
        {e.resource.id for e in detailed} <= {e.resource.id for e in inventory.entries},
        "every described resource is in the inventory",
    )
    return tuple(detailed)


async def assert_source_type_contract(
    source_type: SourceType,
    source: ResourceSource,
    *,
    secret_provider: SecretProvider,
    agent_home: Path | None = None,
) -> None:
    """Open, reconcile, inspect, health-check, close and rebuild one source.

    A filesystem source receives ``agent_home`` as the private state it must
    never catalog.
    """

    adapter = await source.open(
        agent_id=CONTRACT_AGENT_ID,
        attached_at=CONTRACT_NOW,
        clock=lambda: CONTRACT_NOW,
    )
    registration = adapter.registration
    try:
        _expect(
            registration.adapter_id == source_type.adapter_id,
            "the source opens as its own type",
        )
        first = await _reconcile(
            adapter, _request(adapter, "sync-contract-first", agent_home)
        )
        _expect(first, "the contract needs at least one resource")
        second = await _reconcile(
            adapter, _request(adapter, "sync-contract-second", agent_home)
        )
        _expect(
            {item.resource.id for item in second}
            == {item.resource.id for item in first},
            "an unchanged source discovers the same resources again",
        )

        resource = first[0].resource
        await _raises(
            StaleResourceError,
            adapter.inspect(
                ResourceRef(
                    agent_id=registration.agent_id,
                    source_id=registration.id,
                    resource_id=resource.id,
                    native_identity=resource.native_identity,
                    kind=resource.kind,
                    revision="sha256:" + "0" * 64,
                )
            ),
            "inspecting an old revision is refused as stale",
        )

        health = await adapter.health()
        _expect(
            (health.source_id, health.adapter_id)
            == (registration.id, registration.adapter_id),
            "health names its source",
        )
        # What a person sees at attach: the role, read-only status and warnings.
        _expect(health.healthy, "an open source is healthy")
        _expect(isinstance(health.details.get("role", ""), str), "role is text")
        _expect(
            isinstance(health.details.get("read_only", True), bool),
            "read_only is a flag",
        )
        _expect(
            all(
                isinstance(item, str)
                for item in cast(Sequence[object], health.details.get("warnings", ()))
            ),
            "warnings are text",
        )

        rebuilt = source_type.from_registration(
            registration, secret_provider=secret_provider
        )
        rebuilt_adapter = await rebuilt.open(
            agent_id=CONTRACT_AGENT_ID,
            attached_at=CONTRACT_NOW,
            clock=lambda: CONTRACT_NOW,
        )
        try:
            _expect(
                rebuilt_adapter.registration == registration,
                "a source rebuilt from its registration registers the same way",
            )
        finally:
            await rebuilt_adapter.close()
    finally:
        await adapter.close()

    await adapter.close()
    await _raises(
        SourceClosedError,
        _reconcile(adapter, _request(adapter, "sync-contract-closed", agent_home)),
        "a closed source refuses discovery",
    )
    await _raises(
        SourceClosedError,
        adapter.inspect(
            ResourceRef(
                agent_id=registration.agent_id,
                source_id=registration.id,
                resource_id=resource.id,
                native_identity=resource.native_identity,
                kind=resource.kind,
            )
        ),
        "a closed source refuses inspection",
    )


async def _assert_standard_dataset(
    fixture: SourceFixture, agent_id: str, agent_home: Path | None
) -> None:
    adapter = await fixture.source.open(
        agent_id=agent_id, attached_at=CONTRACT_NOW, clock=lambda: CONTRACT_NOW
    )
    try:
        found = await reconcile_pass(
            adapter, _request(adapter, "sync-dataset", agent_home)
        )
    finally:
        await adapter.close()
    by_identity = {
        entry.resource.native_identity: entry for entry in found.detail.entries
    }
    for name, identity in fixture.tables.items():
        _expect(identity in by_identity, f"discovery describes {name} as {identity}")
    if not fixture.relational:
        return
    customers = by_identity[fixture.tables["customers"]].resource.id
    orders = by_identity[fixture.tables["orders"]].resource.id
    _expect(
        any(
            (item.kind, item.from_resource_id, item.to_resource_id)
            == (RelationshipKind.REFERENCES, orders, customers)
            for item in found.relationships
        ),
        "the foreign key from orders to customers is a REFERENCES relationship",
    )
    _expect(
        any(entry.resource.kind is ResourceKind.VIEW for entry in found.detail.entries),
        "the view is discovered as a view",
    )


# --- Operation contracts ----------------------------------------------------


@dataclass
class _Run:
    """One contract run: the agent, the attached source and its fixture."""

    agent: Agent
    source_type: SourceType
    registration: SourceRegistration
    fixture: SourceFixture

    @property
    def source_id(self) -> str:
        return self.registration.id

    def backend(self, operation: SourceOperation) -> Any:
        backends = self.agent._embedded._source_backends
        return backends[operation][self.source_type.adapter_id]

    async def resource_ids(self) -> frozenset[str]:
        return frozenset(
            item.id
            for item in await self.agent.list_catalog_resources(
                source_id=self.source_id
            )
        )

    async def resource_id(self, table: str) -> str:
        identity = self.fixture.tables[table]
        (found,) = [
            item.id
            for item in await self.agent.list_catalog_resources(
                source_id=self.source_id
            )
            if item.native_identity == identity
        ]
        return found

    async def key_read(self, access: frozenset[str] | None) -> Any:
        from ..domains.data.key_read import KeyEndpoint, checked_key_read

        view = self.agent._embedded._data_view
        return checked_key_read(
            KeyEndpoint(self.source_id, self.fixture.tables["orders"], ("id",)),
            self.source_type.dialect,
            access=access,
            schemas=await view.source_schemas(self.agent.id, self.source_id),
        )


_ORDER_IDS = frozenset(row["id"] for row in STANDARD_ORDERS)


async def _sql_read(run: _Run) -> None:
    """A checked read returns the rows, honours its row bound and its scope."""

    backend = run.backend(SourceOperation.SQL_READ)

    async def read(access: frozenset[str] | None, max_rows: int) -> Any:
        return await backend.execute_read(
            agent_id=run.agent.id,
            source_id=run.source_id,
            read=await run.key_read(access),
            max_rows=max_rows,
            max_bytes=65_536,
            timeout_seconds=10.0,
        )

    result = await read(None, 100)
    _expect(result.source_id == run.source_id, "the result names its source")
    ids = {row.to_dict()["id"] for row in result.projection.rows}
    _expect(ids == _ORDER_IDS, "a read returns every order id")
    _expect(not result.projection.truncated, "a read within its bounds is whole")
    cut = await read(None, 2)
    _expect(
        cut.projection.truncated and len(cut.projection.rows) <= 2,
        "a read beyond its row bound is cut and says so",
    )
    await _raises(
        DaitaError,
        read(frozenset(), 100),
        "a read with nothing in scope is refused",
    )


async def _tabular_export(run: _Run) -> None:
    """An exact export holds every row, or fails past its bounds."""

    backend = run.backend(SourceOperation.TABULAR_EXPORT)

    async def export(max_rows: int) -> Any:
        return await backend.execute_exact_tabular(
            agent_id=run.agent.id,
            source_id=run.source_id,
            read=await run.key_read(None),
            format_name="csv",
            parameters_sha256="sha256:" + "0" * 64,
            created_at=CONTRACT_NOW,
            max_rows=max_rows,
            max_columns=16,
            max_bytes=1_048_576,
            timeout_seconds=10.0,
        )

    result = await export(100)
    _expect(result.source_id == run.source_id, "the export names its source")
    _expect(result.row_count == len(STANDARD_ORDERS), "an export holds every row")
    await _raises(Exception, export(2), "an export past its row bound fails")


async def _live_lookup(run: _Run) -> None:
    """The source finds a table by a word in its name and describes it."""

    backend = run.backend(SourceOperation.LIVE_LOOKUP)
    found = await backend.search_names(
        agent_id=run.agent.id, source_id=run.source_id, words=("orders",), limit=5
    )
    _expect(found, "a name search finds orders")
    _expect(len(found) <= 5, "a name search honours its limit")
    listed = await backend.search_names(
        agent_id=run.agent.id, source_id=run.source_id, words=(), limit=100
    )
    _expect(
        len(listed) >= len(run.fixture.tables), "a search with no words lists them all"
    )
    name = found[0].get("name")
    _expect(isinstance(name, str), "each match carries its name")
    described = await backend.describe_name(
        agent_id=run.agent.id, source_id=run.source_id, name=cast(str, name)
    )
    _expect(described is not None, "a found name can be described")


async def _tabular_read(run: _Run) -> None:
    await assert_tabular_read_contract(
        run.agent,
        source_id=run.source_id,
        resource_id=await run.resource_id("orders"),
        columns=("id", "customer_id", "total"),
        key_column="id",
        range_column="total",
    )


async def _file_search(run: _Run) -> None:
    """A search finds a data file by name."""

    from ..domains.data.source_files import FileSearchRequest

    result = await run.backend(SourceOperation.FILE_SEARCH).search_files(
        FileSearchRequest(
            agent_id=run.agent.id,
            run_id=_RUN_ID,
            source_id=run.source_id,
            query=PurePosixPath(run.fixture.tables["orders"]).name,
            path=None,
            paths=None,
            mode="paths",
            glob=None,
            order_by="path",
            resource_ids=await run.resource_ids(),
        )
    )
    _expect(result.data["source_id"] == run.source_id, "the result names its source")
    matches = cast(Sequence[Mapping[str, str]], result.data["matches"])
    _expect(
        any(item["path"].endswith(run.fixture.tables["orders"]) for item in matches),
        "a search finds the orders file",
    )


async def _text_read(run: _Run) -> None:
    """A text read returns a data file's content."""

    from ..domains.data.source_files import TextReadRequest

    result = await run.backend(SourceOperation.TEXT_READ).read_text(
        TextReadRequest(
            agent_id=run.agent.id,
            run_id=_RUN_ID,
            source_id=run.source_id,
            path=run.fixture.tables["orders"],
            cursor=None,
            position=None,
            resource_ids=await run.resource_ids(),
        )
    )
    _expect(result.data["source_id"] == run.source_id, "the result names its source")
    _expect(
        "customer_id" in cast(str, result.data["content"]),
        "a text read returns the file's content",
    )


async def _path_query(run: _Run) -> None:
    """SQL over files matched by a path pattern counts their rows."""

    from ..domains.data.source_files import PathPatternQueryRequest
    from ..domains.data.sql import validate_duckdb_read

    validated = validate_duckdb_read("SELECT COUNT(*) AS n FROM data")
    result = await run.backend(SourceOperation.PATH_QUERY).query_path_pattern(
        PathPatternQueryRequest(
            agent_id=run.agent.id,
            run_id=_RUN_ID,
            source_id=run.source_id,
            path_pattern=run.fixture.tables["orders"],
            canonical_sql=validated.canonical_sql,
            sql_fingerprint=validated.sql_fingerprint,
            resource_ids=await run.resource_ids(),
        )
    )
    _expect(result.data["source_id"] == run.source_id, "the result names its source")
    rows = cast(Sequence[Mapping[str, object]], result.data["rows"])
    _expect(
        [row["n"] for row in rows] == [len(STANDARD_ORDERS)],
        "a path query reads every row of the matched file",
    )


async def _relational_write(run: _Run) -> None:
    """A write is parsed before any I/O, and refused outside its scope."""

    backend = run.backend(SourceOperation.RELATIONAL_WRITE)
    view = run.agent._embedded._data_view
    schemas = await view.source_schemas(run.agent.id, run.source_id)
    sql = f"UPDATE {run.fixture.tables['orders']} SET total = 1 WHERE id = 1"
    facts = backend.describe(
        sql,
        source_id=run.source_id,
        parameters=(),
        allowed_resource_ids=None,
        schemas=schemas,
    )
    _expect(not isinstance(facts, tuple), "a write within scope is described")
    refused = backend.describe(
        sql,
        source_id=run.source_id,
        parameters=(),
        allowed_resource_ids=frozenset(),
        schemas=schemas,
    )
    _expect(isinstance(refused, tuple) and refused, "a write out of scope is refused")


async def _fetch(run: _Run) -> None:
    """One declared request is answered and saved for its source."""

    _expect(run.fixture.fetch is not None, "a FETCH type's fixture supplies fetch")
    build = cast(Callable[[str, str], object], run.fixture.fetch)
    result = await run.backend(SourceOperation.FETCH).fetch(
        build(run.agent.id, run.source_id)
    )
    _expect(result.data["source_id"] == run.source_id, "the result names its source")


async def _change_probe(run: _Run) -> None:
    """The probe moves exactly with what a catalog read would record."""

    _expect(run.fixture.mutations, "a CHANGE_PROBE type's fixture supplies mutations")
    backend = run.backend(SourceOperation.CHANGE_PROBE)
    adapter = await run.fixture.source.open(
        agent_id=run.agent.id, attached_at=CONTRACT_NOW, clock=lambda: CONTRACT_NOW
    )
    try:
        await assert_change_detection_contract(
            lambda: backend.probe(
                agent_id=run.agent.id, source_id=run.source_id, cursor=None
            ),
            run.fixture.mutations,
            revisions=lambda: scoped_revisions(
                adapter,
                _request(adapter, "sync-probe", run.agent.home),
                run.fixture.probe_scope,
            ),
        )
    finally:
        await adapter.close()


# The probe contract changes the source, so it runs last.
_CONTRACTS: Mapping[SourceOperation, Callable[[_Run], Awaitable[None]]] = {
    SourceOperation.SQL_READ: _sql_read,
    SourceOperation.TABULAR_EXPORT: _tabular_export,
    SourceOperation.TABULAR_READ: _tabular_read,
    SourceOperation.LIVE_LOOKUP: _live_lookup,
    SourceOperation.FILE_SEARCH: _file_search,
    SourceOperation.TEXT_READ: _text_read,
    SourceOperation.PATH_QUERY: _path_query,
    SourceOperation.RELATIONAL_WRITE: _relational_write,
    SourceOperation.FETCH: _fetch,
    SourceOperation.CHANGE_PROBE: _change_probe,
}


async def assert_source_type(source_type: SourceType, factory: SourceFactory) -> None:
    """Check one source type: discovery, then the contract of each operation.

    ``factory`` receives an empty directory the kit owns and deletes, and
    returns a :class:`SourceFixture` seeded with the standard dataset.
    """

    missing = source_type.operations - _CONTRACTS.keys()
    if missing:
        raise AssertionError(
            f"no contract checks {', '.join(sorted(item.value for item in missing))}"
        )
    from .. import Agent, AgentConfig, LocalWorkspace

    builtin = SourceTypeRegistry().get(source_type.adapter_id)
    if builtin is not None and builtin != source_type:
        raise AssertionError(f"{source_type.adapter_id} is a built-in type's id")
    _assert_settings(source_type, builtin=builtin is not None)
    with tempfile.TemporaryDirectory() as directory:
        # Agent homes refuse path aliases, such as macOS's /var -> /private/var.
        root = Path(directory).resolve()
        (root / "data").mkdir()
        (root / "workspace").mkdir()
        fixture = await factory(root / "data")
        agent = await Agent.create(
            "source-contract",
            root=root / "agent",
            config=AgentConfig(source_types=() if builtin else (source_type,)),
            clock=lambda: CONTRACT_NOW,
            workspace=LocalWorkspace(root / "workspace"),
        )
        try:
            await assert_source_type_contract(
                source_type,
                fixture.source,
                secret_provider=fixture.secret_provider,
                agent_home=agent.home,
            )
            await _assert_standard_dataset(fixture, agent.id, agent.home)
            run = _Run(
                agent=agent,
                source_type=source_type,
                registration=await agent.attach(fixture.source),
                fixture=fixture,
            )
            for operation, contract in _CONTRACTS.items():
                if operation in source_type.operations:
                    await contract(run)
            await _connect_form(run)
        finally:
            await agent.close()


async def _connect_form(run: _Run) -> None:
    """Settings prefilled from a stored source connect it again, and its test runs.

    A type without a connect form can only be attached from Python.
    """

    from .protocols import HomeBoundSource
    from .registry import SourceTestResult

    form = run.source_type.connect
    if form is None:
        return
    prefill = form.from_configuration
    if prefill is None:
        raise AssertionError(
            "a connect form prefills an edit from the stored configuration"
        )
    stored = run.registration
    settings = prefill(stored.configuration)
    credential = next(
        (
            SecretReference.parse(value)
            for name in run.source_type.credential_fields
            if isinstance(value := stored.configuration.get(name), str)
        ),
        None,
    )
    secrets = run.fixture.secret_provider
    source = form.source(settings, stored.display_name, credential, secrets)
    if isinstance(source, HomeBoundSource):
        # Its data folder is the agent's to choose, so only the settings recur.
        source = source.bind_home(run.agent.home)
    adapter = await source.open(
        agent_id=run.agent.id, attached_at=CONTRACT_NOW, clock=lambda: CONTRACT_NOW
    )
    try:
        reopened = adapter.registration
    finally:
        await adapter.close()
    _expect(
        prefill(reopened.configuration) == settings,
        "connecting from the form's prefill must keep every setting",
    )
    if not isinstance(run.fixture.source, HomeBoundSource):
        _expect(
            (reopened.id, reopened.configuration) == (stored.id, stored.configuration),
            "connecting from the form's prefill must reproduce the stored source",
        )
    if form.test is not None:
        result = await form.test(settings, credential, secrets)
        _expect(
            isinstance(result, SourceTestResult)
            and (result.setting is None or result.setting in form.settings),
            "a form's test returns choices for one of its settings",
        )


def _assert_settings(source_type: SourceType, *, builtin: bool) -> None:
    """The type's drivers import, its limits resolve and hosting honours local files."""

    from .. import AgentConfig, HostCapacityLimits

    for module in source_type.requires.modules:
        try:
            source_type.driver(module)
        except ImportError as error:
            raise AssertionError(str(error)) from error
    capacity = source_type.read_capacity(HostCapacityLimits())
    _expect(type(capacity) is int and capacity >= 1, "read capacity must be positive")
    if source_type.limits is not None:
        source_type.limits(AgentConfig())
    hosted = SourceTypeRegistry(() if builtin else (source_type,), local_files=False)
    _expect(
        (hosted.get(source_type.adapter_id) is None) == source_type.local_files,
        "a host without local files must omit exactly the types that read them",
    )


# --- Contracts usable on their own ------------------------------------------


def _rows(projection: BoundedResultProjection) -> list[str]:
    """Rows as an order-free multiset of canonical JSON text."""

    return sorted(canonical_json(row.to_dict()) for row in projection.rows)


async def assert_tabular_read_contract(
    agent: Agent,
    *,
    source_id: str,
    resource_id: str,
    columns: tuple[str, ...],
    key_column: str,
    range_column: str,
) -> None:
    """Read one attached resource through its type's TABULAR_READ backend.

    The resource needs at least three rows, a ``key_column`` and a numeric
    ``range_column``. Expected filtered rows are computed here from the
    unfiltered read, independently of the backend's implementation.
    """

    from ..domains.data.capabilities import ReadTabularRequest, TabularFilter
    from ..domains.data.results import BoundedResultProjection

    (registration,) = [
        item for item in await agent.list_sources() if item.id == source_id
    ]
    backends = agent._embedded._source_backends[SourceOperation.TABULAR_READ]
    backend = backends[registration.adapter_id]

    async def read(
        *filters: TabularFilter,
        limit: int = 10_000,
        max_bytes: int = 4 * 1_024 * 1_024,
    ) -> BoundedResultProjection:
        projection = await backend.read_tabular(
            ReadTabularRequest(
                agent_id=agent.id,
                source_id=source_id,
                resource_id=resource_id,
                columns=columns,
                filters=filters,
                limit=limit,
                max_bytes=max_bytes,
                timeout_seconds=5.0,
            )
        )
        _expect(
            isinstance(projection, BoundedResultProjection),
            "a tabular read returns a bounded projection",
        )
        _expect(
            all(set(row) == set(columns) for row in projection.rows),
            "a tabular read returns exactly the named columns",
        )
        return cast(BoundedResultProjection, projection)

    full = await read()
    _expect(not full.truncated, "an unbounded read is whole")
    rows = [cast(Mapping[str, object], row.to_dict()) for row in full.rows]
    _expect(len(rows) >= 3, "the tabular contract needs at least three rows")

    def expect(predicate: Callable[[Mapping[str, object]], bool]) -> list[str]:
        return sorted(canonical_json(row) for row in rows if predicate(row))

    def check(got: BoundedResultProjection, wanted: list[str], label: str) -> None:
        _expect(_rows(got) == wanted, f"the {label} filter keeps the matching rows")

    key = rows[0][key_column]
    check(
        await read(TabularFilter(key_column, "eq", key)),
        expect(lambda row: row[key_column] == key),
        "eq",
    )
    keys = (key, next(row[key_column] for row in rows if row[key_column] != key))
    check(
        await read(TabularFilter(key_column, "in", keys)),
        expect(lambda row: row[key_column] in keys),
        "in",
    )
    values = sorted(cast(float, row[range_column]) for row in rows)
    low, high = values[len(values) // 2], values[-1]
    check(
        await read(
            TabularFilter(range_column, "gte", low),
            TabularFilter(range_column, "lt", high),
        ),
        expect(lambda row: low <= cast(float, row[range_column]) < high),
        "range",
    )
    check(
        await read(TabularFilter(range_column, "gt", low)),
        expect(lambda row: cast(float, row[range_column]) > low),
        "gt",
    )
    check(
        await read(TabularFilter(range_column, "lte", low)),
        expect(lambda row: cast(float, row[range_column]) <= low),
        "lte",
    )
    by_rows = await read(limit=len(rows) - 1)
    _expect(
        by_rows.truncated and "row_limit" in by_rows.truncation_reasons,
        "a read past its row limit is cut and says so",
    )
    by_bytes = await read(max_bytes=2)
    _expect(
        by_bytes.truncated and "byte_limit" in by_bytes.truncation_reasons,
        "a read past its byte limit is cut and says so",
    )


class StaticSources:
    """A source store holding one registration, enough to build a probe backend."""

    def __init__(self, registration: SourceRegistration) -> None:
        self._registration = registration

    async def load_source(
        self, agent_id: str, source_id: str
    ) -> SourceRegistration | None:
        registration = self._registration
        return (
            registration
            if (agent_id, source_id) == (registration.agent_id, registration.id)
            else None
        )

    async def load_source_read_scope(self, agent_id: str, source_id: str) -> None:
        return None

    async def register_source(
        self, registration: SourceRegistration
    ) -> SourceRegistration:
        raise NotImplementedError

    async def list_sources(self, agent_id: str) -> tuple[SourceRegistration, ...]:
        return (self._registration,)

    async def detach_source(
        self, agent_id: str, source_id: str, detached_at: datetime
    ) -> SourceRegistration:
        raise NotImplementedError


async def assert_change_detection_contract(
    probe: Callable[[], Awaitable[Any]],
    mutations: Sequence[ProbeMutation],
    *,
    revisions: Callable[[], Awaitable[Mapping[str, Mapping[str, str]]]],
) -> None:
    """A probe moves exactly with what a catalog read would record.

    ``revisions`` reads the catalog now: scope -> resource -> revision. Before
    each mutation an unchanged source must give the same tokens twice. After
    it, the scopes whose token moved must be the ones expected, and the catalog
    must change in no scope the probe left still (a miss); with ``exact`` it
    must also change in every scope the probe moved.
    """

    for mutation in mutations:
        before, again = await probe(), await probe()
        _expect(before.tokens == again.tokens, f"{mutation.name}: tokens hold still")
        catalog_before = await revisions()
        await mutation.apply()
        after = await probe()
        moved = {
            scope
            for scope in {*before.tokens, *after.tokens}
            if before.tokens.get(scope) != after.tokens.get(scope)
        }
        _expect(
            moved == mutation.moves,
            f"{mutation.name}: moved {sorted(moved)}, "
            f"expected {sorted(mutation.moves)}",
        )
        catalog_after = await revisions()
        changed = {
            scope
            for scope in {*catalog_before, *catalog_after}
            if catalog_before.get(scope) != catalog_after.get(scope)
        }
        _expect(
            changed <= moved, f"{mutation.name}: the probe missed {changed - moved}"
        )
        if mutation.exact:
            _expect(changed == moved, f"{mutation.name}: moved without a change")


async def scoped_revisions(
    adapter: ResourceAdapter,
    request: DiscoveryRequest,
    scope_of: Callable[[CatalogEntry], str],
) -> dict[str, dict[str, str]]:
    """What a full read records now, per scope: resource -> revision."""

    inventory, detail = [batch async for batch in adapter.reconcile(request)]
    result: dict[str, dict[str, str]] = {}
    for entry in (*inventory.entries, *detail.entries):
        if entry.detailed:
            result.setdefault(scope_of(entry), {})[
                entry.resource.native_identity
            ] = entry.revision.revision
        else:
            result.setdefault(scope_of(entry), {}).setdefault(
                entry.resource.native_identity, "inventory"
            )
    return result


# --- An in-memory source type -------------------------------------------------


@dataclass(frozen=True)
class MemoryTable:
    """One in-memory table: its rows, its columns, and the keys it declares.

    ``references`` holds (column, target table, target column) foreign keys.
    """

    name: str
    columns: tuple[tuple[str, str], ...]
    rows: tuple[Mapping[str, object], ...]
    view: bool = False
    references: tuple[tuple[str, str, str], ...] = ()


STANDARD_MEMORY_TABLES = (
    MemoryTable(
        "customers",
        (("id", "integer"), ("name", "text"), ("region", "text")),
        STANDARD_CUSTOMERS,
    ),
    MemoryTable(
        "orders",
        (("id", "integer"), ("customer_id", "integer"), ("total", "real")),
        STANDARD_ORDERS,
        references=(("customer_id", "customers", "id"),),
    ),
    MemoryTable(
        STANDARD_VIEW,
        (("customer_id", "integer"), ("total", "real")),
        tuple(
            {
                "customer_id": customer["id"],
                "total": sum(
                    cast(float, order["total"])
                    for order in STANDARD_ORDERS
                    if order["customer_id"] == customer["id"]
                ),
            }
            for customer in STANDARD_CUSTOMERS
        ),
        view=True,
    ),
)
MEMORY_ADAPTER_ID = "memory-table"


class _MemoryAdapter(DiscoveryAdapter):
    """Catalog the tables; no SQL, no external I/O."""

    def __init__(
        self,
        registration: SourceRegistration,
        tables: tuple[MemoryTable, ...],
        clock: Callable[[], datetime],
    ) -> None:
        super().__init__(registration=registration, clock=clock)
        self._tables = tables

    async def _discover(
        self, request: DiscoveryRequest
    ) -> tuple[ResourceBatch, ResourceBatch]:
        def kind(table: MemoryTable) -> ResourceKind:
            return ResourceKind.VIEW if table.view else ResourceKind.TABLE

        def resource_id(table: MemoryTable) -> str:
            return catalog_resource_id(request.source_id, kind(table), table.name)

        inventory = ResourceBatch(
            tier=CatalogTier.INVENTORY,
            entries=tuple(
                request.inventory_entry(
                    kind=kind(table),
                    native_identity=table.name,
                    name=table.name,
                    external_uri=f"memory://{table.name}",
                )
                for table in self._tables
            ),
        )
        by_name = {table.name: table for table in self._tables}
        relationships = tuple(
            sorted(
                (
                    references(
                        request,
                        from_resource_id=resource_id(table),
                        to_resource_id=resource_id(by_name[target]),
                        field_pairs=(RelationshipFieldPair(column, target_column, 0),),
                        attributes={},
                    )
                    for table in self._tables
                    for column, target, target_column in table.references
                ),
                key=lambda item: item.id,
            )
        )
        linked = linked_revisions(relationships)
        entries = tuple(
            detailed_entry(
                request,
                kind=kind(table),
                native_identity=table.name,
                name=table.name,
                external_uri=f"memory://{table.name}",
                facets=(
                    CatalogFacet.from_tabular(
                        resource_id=resource_id(table),
                        sync_id=request.sync_id,
                        observed_at=request.requested_at,
                        facet=TabularFacet(
                            columns=tuple(
                                TabularColumn(
                                    name=name,
                                    native_type=native_type,
                                    ordinal=ordinal,
                                    nullable=False,
                                )
                                for ordinal, (name, native_type) in enumerate(
                                    table.columns
                                )
                            )
                        ),
                    ),
                ),
                relationship_revisions=linked.get(resource_id(table), ()),
                source_revision="memory:v1",
            )
            for table in self._tables
        )
        return inventory, ResourceBatch(
            tier=CatalogTier.DETAIL,
            entries=entries,
            relationships=relationships,
            source_revision="memory:v1",
        )

    async def health(self) -> SourceHealth:
        return self._health(
            self._clock(),
            healthy=not self._closed,
            error_code="source_closed" if self._closed else None,
        )


@dataclass(frozen=True, slots=True)
class MemorySource:
    """A named set of in-memory tables, attached as one source."""

    name: str
    tables: tuple[MemoryTable, ...] = STANDARD_MEMORY_TABLES
    # A stored secret reference, for types that declare credential fields.
    credential_ref: str | None = None
    adapter_id: str = MEMORY_ADAPTER_ID

    async def open(
        self,
        *,
        agent_id: str,
        attached_at: datetime,
        clock: Callable[[], datetime],
    ) -> _MemoryAdapter:
        return _MemoryAdapter(
            SourceRegistration.build(
                agent_id=agent_id,
                adapter_id=self.adapter_id,
                native_identity=f"memory:{self.name}",
                display_name=self.name,
                configuration={
                    "name": self.name,
                    **(
                        {}
                        if self.credential_ref is None
                        else {"credential_ref": self.credential_ref}
                    ),
                },
                attached_at=attached_at,
            ),
            self.tables,
            clock,
        )


_COMPARE: dict[str, Callable[[object, object], bool]] = {
    "eq": lambda value, bound: value == bound,
    "in": lambda value, bound: value in cast(tuple[object, ...], bound),
    "lt": lambda value, bound: cast(float, value) < cast(float, bound),
    "lte": lambda value, bound: cast(float, value) <= cast(float, bound),
    "gt": lambda value, bound: cast(float, value) > cast(float, bound),
    "gte": lambda value, bound: cast(float, value) >= cast(float, bound),
}


@dataclass
class MemoryTabularBackend:
    """Read in-memory rows by column name; the type has no SQL at all."""

    tables: tuple[MemoryTable, ...]
    requests: list[ReadTabularRequest] = field(default_factory=list)

    async def read_tabular(
        self, request: ReadTabularRequest
    ) -> BoundedResultProjection:
        from ..domains.data.results import project_result_rows

        self.requests.append(request)
        wanted = {
            catalog_resource_id(request.source_id, kind, item.name): item
            for item in self.tables
            for kind in (ResourceKind.TABLE, ResourceKind.VIEW)
        }
        # A one-table source serves its table under any name, as a source that
        # does not consult the catalog would.
        table = wanted.get(request.resource_id) or (
            self.tables[0] if len(self.tables) == 1 else None
        )
        if table is None:
            raise LookupError("no in-memory table has this resource id")

        def matches(row: Mapping[str, object], item: TabularFilter) -> bool:
            return _COMPARE[item.operator](row[item.column], item.value)

        return project_result_rows(
            tuple(
                {column: row[column] for column in request.columns}
                for row in table.rows
                if all(matches(row, item) for item in request.filters)
            ),
            max_rows=request.limit,
            max_bytes=request.max_bytes,
        )


def memory_source_type(
    tables: tuple[MemoryTable, ...] = STANDARD_MEMORY_TABLES,
    *,
    adapter_id: str = MEMORY_ADAPTER_ID,
    label: str = "In-memory tables",
) -> SourceType:
    """A source type whose sources hold ``tables`` and answer tabular reads."""

    def from_registration(
        registration: SourceRegistration, *, secret_provider: SecretProvider
    ) -> MemorySource:
        del secret_provider
        credential = registration.configuration.get("credential_ref")
        return MemorySource(
            str(registration.configuration["name"]),
            tables,
            None if credential is None else str(credential),
            adapter_id,
        )

    def backends(context: SourceBackendContext) -> Mapping[SourceOperation, Any]:
        del context
        return {SourceOperation.TABULAR_READ: MemoryTabularBackend(tables)}

    def connect(
        settings: Mapping[str, object],
        name: str | None,
        credential: SecretReference | None,
        secrets: SecretProvider,
    ) -> MemorySource:
        del name, secrets
        return MemorySource(
            str(settings["name"]),
            tables,
            None if credential is None else credential.to_uri(),
            adapter_id,
        )

    return SourceType(
        adapter_id=adapter_id,
        label=label,
        from_registration=from_registration,
        operations=frozenset({SourceOperation.TABULAR_READ}),
        create_backends=backends,
        connect=SourceConnectForm(
            settings={"name": {"type": "string", "minLength": 1}},
            required=("name",),
            build=connect,
            agent=False,
            fields={"name": SourceFormField("Name")},
            from_configuration=lambda configuration: {"name": configuration["name"]},
        ),
    )


async def memory_fixture(directory: Path) -> SourceFixture:
    """A factory for :func:`assert_source_type` over the default memory type."""

    from ..security import EmptySecretProvider

    del directory
    return SourceFixture(
        source=MemorySource("Standard"),
        secret_provider=EmptySecretProvider(),
        tables={"customers": "customers", "orders": "orders"},
    )


__all__ = [
    "CONTRACT_AGENT_ID",
    "CONTRACT_NOW",
    "MEMORY_ADAPTER_ID",
    "STANDARD_CUSTOMERS",
    "STANDARD_MEMORY_TABLES",
    "STANDARD_ORDERS",
    "STANDARD_VIEW",
    "MemorySource",
    "MemoryTable",
    "MemoryTabularBackend",
    "ProbeMutation",
    "ReconcilePass",
    "SourceFactory",
    "SourceFixture",
    "StaticSources",
    "assert_change_detection_contract",
    "assert_source_type",
    "assert_source_type_contract",
    "assert_tabular_read_contract",
    "memory_fixture",
    "memory_source_type",
    "reconcile_pass",
    "scoped_revisions",
    "seed_folder",
    "seed_sqlite",
    "standard_sql",
]
