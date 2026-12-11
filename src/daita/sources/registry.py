"""Register source types: identity, reconstruction and declared operations.

Every dispatch on a source's ``adapter_id`` outside the type's own adapter
modules goes through one composed :class:`SourceTypeRegistry`. Built-in types are
always registered; callers add their own types explicitly at agent composition.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

from ..config import HostCapacityLimits, PostgreSQLReadLimits
from ..security import SecretProvider, SecretReference
from .models import SourceRegistration
from .protocols import ResourceSource, SourcePermissionStore

if TYPE_CHECKING:
    from ..adapters.local_workspace import LocalWorkspaceBackend
    from ..domains.data.catalog import CatalogDataView
    from ..observation import AgentObserver
    from .backends import SourceBackend
    from .dialects import SqlDialect


class SourceOperation(str, Enum):
    """One data operation a source type implements through its own backend."""

    SQL_READ = "sql_read"
    TABULAR_EXPORT = "tabular_export"
    RELATIONAL_WRITE = "relational_write"
    TABULAR_READ = "tabular_read"
    FILE_SEARCH = "file_search"
    TEXT_READ = "text_read"
    # SQL over files a live folder matches by path pattern, not by catalog.
    PATH_QUERY = "path_query"
    # Bounded name search and description straight from the source.
    LIVE_LOOKUP = "live_lookup"
    # A cheap read that says whether the catalog may be out of date.
    CHANGE_PROBE = "change_probe"
    # One bounded request to a declared API whose response the source saves.
    FETCH = "fetch"


# Operations whose validation and execution depend on the type's SQL dialect.
_SQL_OPERATIONS = frozenset(SourceOperation) - {
    SourceOperation.TABULAR_READ,
    SourceOperation.FILE_SEARCH,
    SourceOperation.TEXT_READ,
    SourceOperation.LIVE_LOOKUP,
    SourceOperation.CHANGE_PROBE,
    SourceOperation.FETCH,
}


@dataclass(frozen=True, slots=True)
class SourceBackendContext:
    """Host-owned dependencies a source type may use to build its backends."""

    store: SourcePermissionStore
    catalog: CatalogDataView
    secret_provider: SecretProvider
    clock: Callable[[], datetime]
    host_capacity: HostCapacityLimits
    postgresql_reads: PostgreSQLReadLimits | None
    deadline_reader: Callable[[], float | None]
    observer: AgentObserver | None
    # The local agent home, and the session's live folder, when the host has them.
    home: Path | None = None
    session_workspace: LocalWorkspaceBackend | None = None
    session_source_id: str | None = None


class SourceReconstructor(Protocol):
    """Rebuild one source from its stored registration, validating its config."""

    def __call__(
        self, registration: SourceRegistration, *, secret_provider: SecretProvider
    ) -> ResourceSource: ...


def _one_read(_: HostCapacityLimits) -> int:
    return 1


def _no_backends(_: SourceBackendContext) -> Mapping[SourceOperation, SourceBackend]:
    return {}


BackendFactory = Callable[
    [SourceBackendContext], Mapping[SourceOperation, "SourceBackend"]
]


@dataclass(frozen=True, slots=True)
class SourceFreshness:
    """How often a source's catalog is probed and fully rechecked, in seconds."""

    min_probe_seconds: float
    max_probe_seconds: float
    full_check_seconds: float | None

    def __post_init__(self) -> None:
        if not 0 < self.min_probe_seconds <= self.max_probe_seconds:
            raise ValueError("probe seconds must satisfy 0 < min <= max")
        if self.full_check_seconds is not None and self.full_check_seconds <= 0:
            raise ValueError("full_check_seconds must be positive or None")


_DAY = 86_400.0


ConnectBuilder = Callable[
    [Mapping[str, object], str | None, SecretReference | None, SecretProvider],
    ResourceSource,
]


@dataclass(frozen=True, slots=True)
class SourceConnectForm:
    """The settings an agent may declare to connect one source of this type.

    ``settings`` maps each setting to a JSON schema; the model fills them from
    the person's request and a person approves the result. A credential is never
    a setting: ``build`` receives it as a reference to a secret the person
    entered on the approval card, or to an environment variable they named.
    """

    settings: Mapping[str, Mapping[str, object]]
    required: tuple[str, ...]
    # (settings, display name, credential, secret provider) -> source
    build: ConnectBuilder
    # The secret the card asks for, e.g. "API key"; None when the type takes none.
    credential_label: str | None = None
    # Whether these settings need that secret; by default the type always does.
    needs_credential: Callable[[Mapping[str, object]], bool] | None = None
    # One short model-facing note on filling the settings.
    hint: str | None = None

    def __post_init__(self) -> None:
        if not self.settings or not set(self.required) <= set(self.settings):
            raise ValueError("connect form requires declared settings")
        if not callable(self.build):
            raise TypeError("connect form build must be callable")
        if self.needs_credential is not None and self.credential_label is None:
            raise ValueError("a connect form that needs a credential must label it")

    def credential_needed(self, settings: Mapping[str, object]) -> bool:
        if self.credential_label is None:
            return False
        return self.needs_credential is None or self.needs_credential(settings)


@dataclass(frozen=True, slots=True)
class SourceType:
    """One source adapter's identity, factory and declared operations."""

    adapter_id: str
    label: str
    from_registration: SourceReconstructor
    credential_fields: tuple[str, ...] = ()
    read_capacity: Callable[[HostCapacityLimits], int] = _one_read
    # A built-in dialect's name; kept as an alias of ``dialect``.
    sql_dialect: str | None = None
    operations: frozenset[SourceOperation] = field(default_factory=frozenset)
    create_backends: BackendFactory = _no_backends
    # Only meaningful with CHANGE_PROBE; a type without one is just fully rechecked.
    freshness: SourceFreshness = SourceFreshness(300.0, 3_600.0, None)
    # The folder a source's data lives in; deleted on detach when the agent
    # home manages it (inside <home>/source-data).
    owned_folder: Callable[[SourceRegistration], Path] | None = None
    # How an agent may connect one of these from a request; None means only a
    # person can attach it, through the CLI, TUI or Python.
    connect: SourceConnectForm | None = None
    # The SQL rules the read policy applies; None for a type without SQL.
    dialect: SqlDialect | None = None

    def __post_init__(self) -> None:
        for text, name in ((self.adapter_id, "adapter_id"), (self.label, "label")):
            if not isinstance(text, str) or not text.strip() or len(text) > 128:
                raise ValueError(f"source type {name} must be bounded non-empty text")
        for function, name in (
            (self.from_registration, "from_registration"),
            (self.read_capacity, "read_capacity"),
            (self.create_backends, "create_backends"),
        ):
            if not callable(function):
                raise TypeError(f"source type {name} must be callable")
        if not isinstance(self.credential_fields, tuple) or any(
            not isinstance(item, str) or not item for item in self.credential_fields
        ):
            raise TypeError("source type credential_fields must be a tuple of names")
        operations = frozenset(self.operations)
        if any(not isinstance(item, SourceOperation) for item in operations):
            raise TypeError("source type operations must be SourceOperation values")
        if self.sql_dialect is not None and (
            not isinstance(self.sql_dialect, str) or not self.sql_dialect
        ):
            raise ValueError("source type sql_dialect must be non-empty text or None")
        if self.dialect is not None or self.sql_dialect is not None:
            from .dialects import SQL_DIALECTS, SqlDialect

            if self.dialect is None:
                # An unknown name stays unresolved; the registry refuses it.
                object.__setattr__(
                    self, "dialect", SQL_DIALECTS.get(cast(str, self.sql_dialect))
                )
            elif not isinstance(self.dialect, SqlDialect):
                raise TypeError("source type dialect must be a SqlDialect or None")
            elif self.sql_dialect not in (None, self.dialect.name):
                raise ValueError("source type sql_dialect must name its dialect")
            else:
                object.__setattr__(self, "sql_dialect", self.dialect.name)
        if operations & _SQL_OPERATIONS and self.sql_dialect is None:
            raise ValueError("source type SQL operations require an sql_dialect")
        object.__setattr__(self, "operations", operations)
        if self.owned_folder is not None and not callable(self.owned_folder):
            raise TypeError("source type owned_folder must be callable or None")
        if self.connect is not None and not isinstance(self.connect, SourceConnectForm):
            raise TypeError("source type connect must be SourceConnectForm or None")

    def backends(
        self, context: SourceBackendContext
    ) -> Mapping[SourceOperation, SourceBackend]:
        """Build exactly one backend of the right shape for each declared operation."""

        from .backends import OPERATION_BACKENDS

        created = dict(self.create_backends(context))
        if frozenset(created) != self.operations:
            raise ValueError(
                f"source type {self.adapter_id} must supply one backend per operation"
            )
        for operation, backend in created.items():
            if not isinstance(backend, OPERATION_BACKENDS[operation]):
                raise TypeError(
                    f"source type {self.adapter_id} {operation.value} backend lacks "
                    f"the {OPERATION_BACKENDS[operation].__name__} methods"
                )
        return created


class UnknownSourceTypeError(ValueError):
    """A stored or requested source type is not registered in this composition."""


class SourceTypeRegistry:
    """The composed set of source types, keyed by ``adapter_id``."""

    def __init__(
        self, types: Iterable[SourceType] = (), *, local_files: bool = True
    ) -> None:
        """Register the built-ins, then ``types``.

        Hosts without local file authority (``local_files=False``) omit the
        built-in folder type, so a stored folder source stays unavailable.
        """

        self._types: dict[str, SourceType] = {}
        for source_type in (*_builtin_source_types(local_files), *types):
            self.register(source_type)

    def register(self, source_type: SourceType) -> None:
        if not isinstance(source_type, SourceType):
            raise TypeError("source type registration requires SourceType")
        if source_type.adapter_id in self._types:
            raise ValueError(
                f"source type {source_type.adapter_id} is already registered"
            )
        # An SQL type the read policy cannot check would be offered SQL and refused.
        if source_type.sql_dialect is not None and source_type.dialect is None:
            raise ValueError(
                f"source type {source_type.adapter_id} uses unsupported SQL "
                f"dialect {source_type.sql_dialect}"
            )
        self._types[source_type.adapter_id] = source_type

    def get(self, adapter_id: str) -> SourceType | None:
        return self._types.get(adapter_id)

    def require(self, adapter_id: str) -> SourceType:
        source_type = self._types.get(adapter_id)
        if source_type is None:
            raise UnknownSourceTypeError(
                f"source type {adapter_id} is not registered in this agent"
            )
        return source_type

    def types(self) -> tuple[SourceType, ...]:
        return tuple(self._types.values())

    def supports(self, adapter_id: str, operation: SourceOperation) -> bool:
        source_type = self._types.get(adapter_id)
        return source_type is not None and operation in source_type.operations

    def read_capacity(self, adapter_id: str, host_capacity: HostCapacityLimits) -> int:
        source_type = self._types.get(adapter_id)
        return 1 if source_type is None else source_type.read_capacity(host_capacity)


def _sqlite_operations(
    context: SourceBackendContext,
) -> Mapping[SourceOperation, SourceBackend]:
    from .types.sqlite.sqlite_query import SQLiteQueryBackend

    backend = SQLiteQueryBackend(context.store)
    return {
        SourceOperation.SQL_READ: backend,
        SourceOperation.TABULAR_EXPORT: backend,
        SourceOperation.LIVE_LOOKUP: backend,
        SourceOperation.CHANGE_PROBE: backend,
    }


def _postgresql_operations(
    context: SourceBackendContext,
) -> Mapping[SourceOperation, SourceBackend]:
    from .types.postgresql.postgresql_query import PostgreSQLQueryBackend
    from .types.postgresql.postgresql_write import PostgreSQLWriteBackend

    reads = PostgreSQLQueryBackend(
        context.store,
        context.secret_provider,
        read_limits=context.postgresql_reads,
        source_capacity=context.host_capacity.postgresql_read_capacity,
        deadline_reader=context.deadline_reader,
        observer=context.observer,
    )
    writes = PostgreSQLWriteBackend(
        context.store,
        context.secret_provider,
        clock=context.clock,
    )
    return {
        SourceOperation.SQL_READ: reads,
        SourceOperation.TABULAR_EXPORT: reads,
        SourceOperation.LIVE_LOOKUP: reads,
        SourceOperation.CHANGE_PROBE: reads,
        SourceOperation.RELATIONAL_WRITE: writes,
    }


def _folder_operations(
    context: SourceBackendContext,
) -> Mapping[SourceOperation, SourceBackend]:
    from .types.folder.folder import FolderBackend

    backend = FolderBackend(context)
    return {
        SourceOperation.SQL_READ: backend,
        SourceOperation.PATH_QUERY: backend,
        SourceOperation.FILE_SEARCH: backend,
        SourceOperation.TEXT_READ: backend,
        SourceOperation.LIVE_LOOKUP: backend,
        SourceOperation.CHANGE_PROBE: backend,
    }


def _folder_read_capacity(host_capacity: HostCapacityLimits) -> int:
    # Local file reads are independent descriptor reads; only execution
    # capacity bounds them, as it did before folders were sources.
    return host_capacity.execution_capacity


def _postgresql_read_capacity(host_capacity: HostCapacityLimits) -> int:
    return host_capacity.postgresql_read_capacity


def _http_operations(
    context: SourceBackendContext,
) -> Mapping[SourceOperation, SourceBackend]:
    from .types.http.http import http_backends

    return http_backends(context)


def _builtin_source_types(local_files: bool) -> tuple[SourceType, ...]:
    from .dialects import DUCKDB, POSTGRESQL, SQLITE
    from .types.folder.folder import folder_source_from_registration
    from .types.http.http import (
        HTTP_CONNECT_FORM,
        http_owned_folder,
        http_source_from_registration,
    )
    from .types.postgresql.postgresql import (
        POSTGRESQL_CONNECT_FORM,
        postgresql_source_from_registration,
    )
    from .types.sqlite.sqlite import sqlite_source_from_registration

    # Registration order fixes declared enums such as the export adapter list.
    return (
        SourceType(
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
                }
            ),
            create_backends=_sqlite_operations,
            freshness=SourceFreshness(5.0, 300.0, _DAY),
        ),
        SourceType(
            adapter_id="postgresql",
            label="PostgreSQL",
            from_registration=postgresql_source_from_registration,
            credential_fields=("credential_ref",),
            read_capacity=_postgresql_read_capacity,
            dialect=POSTGRESQL,
            operations=frozenset(
                {
                    SourceOperation.SQL_READ,
                    SourceOperation.TABULAR_EXPORT,
                    SourceOperation.LIVE_LOOKUP,
                    SourceOperation.CHANGE_PROBE,
                    SourceOperation.RELATIONAL_WRITE,
                }
            ),
            create_backends=_postgresql_operations,
            freshness=SourceFreshness(20.0, 900.0, _DAY),
            connect=POSTGRESQL_CONNECT_FORM,
        ),
        *(
            (
                SourceType(
                    adapter_id="folder",
                    label="Folder",
                    from_registration=folder_source_from_registration,
                    read_capacity=_folder_read_capacity,
                    dialect=DUCKDB,
                    operations=frozenset(
                        {
                            SourceOperation.SQL_READ,
                            SourceOperation.PATH_QUERY,
                            SourceOperation.FILE_SEARCH,
                            SourceOperation.TEXT_READ,
                            SourceOperation.LIVE_LOOKUP,
                            SourceOperation.CHANGE_PROBE,
                        }
                    ),
                    create_backends=_folder_operations,
                    freshness=SourceFreshness(5.0, 300.0, _DAY),
                ),
                # An API whose responses are saved to, and read from, a folder.
                SourceType(
                    adapter_id="http",
                    label="HTTP API",
                    from_registration=http_source_from_registration,
                    credential_fields=("credential_ref",),
                    read_capacity=_folder_read_capacity,
                    dialect=DUCKDB,
                    operations=frozenset(
                        {
                            SourceOperation.SQL_READ,
                            SourceOperation.PATH_QUERY,
                            SourceOperation.FILE_SEARCH,
                            SourceOperation.TEXT_READ,
                            SourceOperation.LIVE_LOOKUP,
                            SourceOperation.CHANGE_PROBE,
                            SourceOperation.FETCH,
                        }
                    ),
                    create_backends=_http_operations,
                    freshness=SourceFreshness(5.0, 300.0, _DAY),
                    owned_folder=http_owned_folder,
                    connect=HTTP_CONNECT_FORM,
                ),
            )
            if local_files
            else ()
        ),
    )


__all__ = [
    "SourceBackendContext",
    "SourceConnectForm",
    "SourceFreshness",
    "SourceOperation",
    "SourceReconstructor",
    "SourceType",
    "SourceTypeRegistry",
    "UnknownSourceTypeError",
]
