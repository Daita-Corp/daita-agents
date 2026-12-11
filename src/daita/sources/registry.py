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
from importlib import import_module
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import TYPE_CHECKING, Protocol, cast

from .._installation import repair_guidance
from ..config import HostCapacityLimits
from ..security import SecretProvider, SecretReference
from .models import SourceRegistration
from .protocols import ResourceSource, SourcePermissionStore

if TYPE_CHECKING:
    from ..adapters.local_workspace import LocalWorkspaceBackend
    from ..config import AgentConfig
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
    # The building type's own read limits (``SourceType.limits``); None means
    # the type's defaults.
    read_limits: object | None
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
class SourceErrors:
    """What a person is told about a source type's error codes."""

    # Code -> what to check or do, shown when a refresh or check fails.
    guidance: Mapping[str, str] = field(default_factory=dict)
    # Code -> a short title for a failed tool call's card.
    headings: Mapping[str, str] = field(default_factory=dict)
    # Codes meaning a read ran out of time; a chat offers to continue as a job.
    time_limits: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for table in (self.guidance, self.headings):
            if not isinstance(table, Mapping) or any(
                not isinstance(item, str) or not item
                for pair in table.items()
                for item in pair
            ):
                raise TypeError("source error tables map codes to non-empty text")
        object.__setattr__(self, "guidance", MappingProxyType(dict(self.guidance)))
        object.__setattr__(self, "headings", MappingProxyType(dict(self.headings)))
        object.__setattr__(self, "time_limits", frozenset(self.time_limits))
        if any(not isinstance(item, str) or not item for item in self.time_limits):
            raise TypeError("source error time_limits must be codes")


@dataclass(frozen=True, slots=True)
class SourceRequirements:
    """The driver modules a source type imports, and how a person installs them."""

    modules: tuple[str, ...] = ()
    # The extra that installs them, e.g. "daita-agents[mysql]"; None when they
    # ship with Daita itself, so a missing one means a damaged installation.
    extra: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.modules, tuple) or any(
            not isinstance(item, str) or not item for item in self.modules
        ):
            raise TypeError("source requirements modules must be a tuple of names")
        if self.extra is not None and (
            not isinstance(self.extra, str) or not self.extra
        ):
            raise ValueError("source requirements extra must be non-empty text")

    def install_hint(self) -> str:
        if self.extra is None:
            return repair_guidance()
        return f"Install it with: pip install '{self.extra}'"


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
    # The type's read limits from the agent's configuration; its backends get
    # them as ``context.read_limits``. None: the type has no configurable limits.
    limits: Callable[[AgentConfig], object] | None = None
    errors: SourceErrors = SourceErrors()
    requires: SourceRequirements = SourceRequirements()
    # Reads the local computer's files; a host without local file authority
    # (hosted mode) does not register it.
    local_files: bool = False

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
        if self.limits is not None and not callable(self.limits):
            raise TypeError("source type limits must be callable or None")
        if not isinstance(self.errors, SourceErrors):
            raise TypeError("source type errors must be SourceErrors")
        if not isinstance(self.requires, SourceRequirements):
            raise TypeError("source type requires must be SourceRequirements")
        if type(self.local_files) is not bool:
            raise TypeError("source type local_files must be bool")

    def driver(self, module: str) -> ModuleType:
        """Import one declared driver; a missing one says how to install it."""

        if module not in self.requires.modules:
            raise ValueError(f"source type {self.adapter_id} does not require {module}")
        try:
            return import_module(module)
        except ImportError as error:
            raise ImportError(
                f"Daita's {self.label} runtime dependency is unavailable. "
                f"{self.requires.install_hint()}"
            ) from error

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

        Hosts without local file authority (``local_files=False``) omit every
        type that reads local files, so a stored source of one stays unavailable.
        """

        self._types: dict[str, SourceType] = {}
        self._local_files = local_files
        for source_type in (*_builtin_source_types(), *types):
            self.register(source_type)

    def register(self, source_type: SourceType) -> None:
        if not isinstance(source_type, SourceType):
            raise TypeError("source type registration requires SourceType")
        if source_type.local_files and not self._local_files:
            return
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

    def errors(self) -> SourceErrors:
        """Every registered type's error guidance, headings and time-limit codes."""

        types = self._types.values()
        return SourceErrors(
            guidance={
                code: text
                for item in types
                for code, text in item.errors.guidance.items()
            },
            headings={
                code: text
                for item in types
                for code, text in item.errors.headings.items()
            },
            time_limits=frozenset().union(*(item.errors.time_limits for item in types)),
        )


def _builtin_source_types() -> tuple[SourceType, ...]:
    from .types.folder.source_type import SOURCE_TYPE as FOLDER
    from .types.http.source_type import SOURCE_TYPE as HTTP
    from .types.postgresql.source_type import SOURCE_TYPE as POSTGRESQL
    from .types.sqlite.source_type import SOURCE_TYPE as SQLITE

    # Registration order fixes declared enums such as the export adapter list.
    return (SQLITE, POSTGRESQL, FOLDER, HTTP)


__all__ = [
    "SourceBackendContext",
    "SourceConnectForm",
    "SourceErrors",
    "SourceFreshness",
    "SourceOperation",
    "SourceReconstructor",
    "SourceRequirements",
    "SourceType",
    "SourceTypeRegistry",
    "UnknownSourceTypeError",
]
