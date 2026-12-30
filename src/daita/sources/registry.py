"""Register source types: identity, reconstruction and declared operations.

Every dispatch on a source's ``adapter_id`` outside the type's own adapter
modules goes through one composed :class:`SourceTypeRegistry`. Built-in types are
always registered; callers add their own types explicitly at agent composition.
"""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import TYPE_CHECKING, Protocol, cast

from .._installation import extra_install_guidance, repair_guidance
from ..config import HostCapacityLimits
from ..security import SecretProvider, SecretReference
from .models import SourceRegistration
from .protocols import ResourceSource, SourcePermissionStore

if TYPE_CHECKING:
    from ..adapters.session_folders import SessionFolders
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
    # The local agent home, and each run's live folder, when the host has them.
    home: Path | None = None
    session_folders: SessionFolders | None = None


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


class SourceFieldKind(str, Enum):
    """How a person enters one form field."""

    TEXT = "text"
    PATH = "path"
    # The credential: entered privately and kept as a reference, never a setting.
    SECRET = "secret"
    ENUM = "enum"
    LIST = "list"
    NUMBER = "number"
    BOOLEAN = "boolean"


@dataclass(frozen=True, slots=True)
class SourceFormField:
    """What a person sees for one setting: its label, help and how to enter it."""

    title: str
    kind: SourceFieldKind = SourceFieldKind.TEXT
    help: str | None = None
    placeholder: str | None = None
    default: object = None
    # Shown only while each named setting has one of the listed values.
    visible_when: Mapping[str, tuple[object, ...]] = field(default_factory=dict)
    # False: an edit keeps the value the source was connected with.
    editable_after_create: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", SourceFieldKind(self.kind))
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("form field title must be non-empty text")
        for text in (self.help, self.placeholder):
            if text is not None and (not isinstance(text, str) or not text):
                raise ValueError("form field help and placeholder must be text")
        if not isinstance(self.visible_when, Mapping) or any(
            not isinstance(values, tuple) or not values
            for values in self.visible_when.values()
        ):
            raise TypeError("form field visible_when maps settings to value tuples")
        object.__setattr__(
            self, "visible_when", MappingProxyType(dict(self.visible_when))
        )
        if type(self.editable_after_create) is not bool:
            raise TypeError("form field editable_after_create must be bool")


@dataclass(frozen=True, slots=True)
class SourceChoice:
    """One value a test offers for a setting, e.g. a schema to read."""

    value: str
    # Offered first or preselected, e.g. a schema that contains tables.
    suggested: bool = False


@dataclass(frozen=True, slots=True)
class SourceTestResult:
    """A reachable source, and the values it offers for one of its settings."""

    # The setting ``choices`` fill; None when the test offers none.
    setting: str | None = None
    choices: tuple[SourceChoice, ...] = ()
    truncated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.choices, tuple) or any(
            not isinstance(item, SourceChoice) for item in self.choices
        ):
            raise TypeError("source test choices must be a tuple of SourceChoice")
        if self.choices and self.setting is None:
            raise ValueError("source test choices must name the setting they fill")


SourceTester = Callable[
    [Mapping[str, object], SecretReference | None, SecretProvider],
    Awaitable[SourceTestResult],
]


@dataclass(frozen=True, slots=True)
class SourceConnectForm:
    """The settings that connect one source of this type, for people and agents.

    ``settings`` maps each setting an agent may declare to a JSON schema; the
    model fills them from the person's request and a person approves the
    result. ``fields`` describes every setting a person can give, including
    ones only people set, which the agent never sees. A credential is never a
    setting: ``build`` receives it as a reference to a secret the person
    entered on a card or the keychain, or to an environment variable they named.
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
    # Whether source_connect offers this type to the agent.
    agent: bool = True
    # Person-facing fields, keyed by setting; a SECRET field describes the
    # credential and is never a setting.
    fields: Mapping[str, SourceFormField] = field(default_factory=dict)
    # A pasted connection URL -> (settings, secret it carried or None).
    shortcut: Callable[[str], tuple[dict[str, object], str | None]] | None = None
    # What an accepted pasted URL asked for that the type does not do, or None.
    shortcut_note: Callable[[str], str | None] | None = None
    # Checks the source is reachable; may offer choices for one setting.
    test: SourceTester | None = None
    # A stored configuration -> the settings that connected it, to prefill an
    # edit. The credential is not a setting; an edit keeps the current one.
    from_configuration: Callable[[Mapping[str, object]], dict[str, object]] | None = (
        None
    )

    def __post_init__(self) -> None:
        if not self.settings or not set(self.required) <= set(self.settings):
            raise ValueError("connect form requires declared settings")
        if not callable(self.build):
            raise TypeError("connect form build must be callable")
        if self.needs_credential is not None and self.credential_label is None:
            raise ValueError("a connect form that needs a credential must label it")
        if type(self.agent) is not bool:
            raise TypeError("connect form agent must be bool")
        if not isinstance(self.fields, Mapping) or any(
            not isinstance(item, SourceFormField) for item in self.fields.values()
        ):
            raise TypeError("connect form fields must be SourceFormField values")
        object.__setattr__(self, "fields", MappingProxyType(dict(self.fields)))
        secrets = [
            name
            for name, item in self.fields.items()
            if item.kind is SourceFieldKind.SECRET
        ]
        if len(secrets) > 1 or secrets and self.credential_label is None:
            raise ValueError("a form's one secret field describes its credential")
        if set(secrets) & set(self.settings):
            raise ValueError("a secret is never a setting")
        if self.fields and not set(self.settings) <= set(self.fields):
            raise ValueError("connect form fields must describe every setting")
        for name, item in self.fields.items():
            if not set(item.visible_when) <= set(self.fields) - {name}:
                raise ValueError(f"form field {name} is visible after unknown fields")
            if item.kind is SourceFieldKind.ENUM and not self._options(name):
                raise ValueError(f"enum form field {name} needs options in settings")
        for hook in (
            self.shortcut,
            self.shortcut_note,
            self.test,
            self.from_configuration,
        ):
            if hook is not None and not callable(hook):
                raise TypeError("connect form hooks must be callable")

    # What surfaces use to turn typed input into settings, so the TUI and the
    # CLI need no code per type. The host checks the result again.

    def parse_text(self, name: str, text: str | Iterable[str]) -> object:
        """One field's value from typed text; a list field also takes many items.

        Blank text is ``None``: the field is left out and gets its default.
        """

        item = self.fields[name]
        if item.kind is SourceFieldKind.LIST:
            parts = text.split(",") if isinstance(text, str) else list(text)
            items = tuple(part.strip() for part in parts if part.strip())
            return items or None
        if not isinstance(text, str):
            raise ValueError(f"{item.title} takes one value")
        value = text.strip()
        if not value:
            return None
        if item.kind is SourceFieldKind.PATH:
            return os.path.abspath(os.path.expanduser(value))
        if item.kind is SourceFieldKind.NUMBER:
            for number in (int, float):
                try:
                    return number(value)
                except ValueError:
                    pass
            raise ValueError(f"{item.title} must be a number")
        if item.kind is SourceFieldKind.BOOLEAN:
            if value.lower() in {"true", "yes", "on", "1"}:
                return True
            if value.lower() in {"false", "no", "off", "0"}:
                return False
            raise ValueError(f"{item.title} must be true or false")
        if item.kind is SourceFieldKind.ENUM and value not in self._options(name):
            raise ValueError(f"{item.title} must be one of the offered values")
        return value

    def visible(self, name: str, values: Mapping[str, object]) -> bool:
        """Whether a field shows, given the current values (defaults for blanks)."""

        return all(
            self._value(key, values) in allowed
            for key, allowed in self.fields[name].visible_when.items()
        )

    def settings_from(
        self,
        entered: Mapping[str, object],
        *,
        base: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        """Entered values over ``base`` (e.g. a pasted URL's) over each default.

        A field left blank sends its default; a hidden field and the secret are
        never sent. Lists come out as tuples, which the host wire carries.
        """

        values = {
            **{
                key: item.default
                for key, item in self.fields.items()
                if item.default is not None
            },
            **(base or {}),
            **{key: value for key, value in entered.items() if value is not None},
        }
        return {
            key: tuple(value) if isinstance(value, list) else value
            for key, value in values.items()
            if key in self.fields
            and not _is_secret(self.fields[key])
            and self.visible(key, values)
        }

    def missing(self, settings: Mapping[str, object]) -> tuple[str, ...]:
        return tuple(key for key in self.required if key not in settings)

    def preselected(
        self, result: SourceTestResult, settings: Mapping[str, object]
    ) -> tuple[str, ...]:
        """Which of a test's choices start ticked.

        The suggested ones while the entry still equals the field's default;
        otherwise the entered values the test offers, falling back to the
        suggested ones and then to everything offered.
        """

        offered = tuple(item.value for item in result.choices)
        suggested = tuple(item.value for item in result.choices if item.suggested)
        if result.setting is None:
            return ()
        entered = settings.get(result.setting)
        default = self.fields[result.setting].default if self.fields else None
        if _same(entered, default) and suggested:
            return suggested
        wanted = entered if isinstance(entered, list | tuple) else (entered,)
        return tuple(item for item in wanted if item in offered) or suggested or offered

    def _value(self, key: str, values: Mapping[str, object]) -> object:
        value = values.get(key)
        return self.fields[key].default if value is None else value

    def credential_needed(self, settings: Mapping[str, object]) -> bool:
        if self.credential_label is None:
            return False
        return self.needs_credential is None or self.needs_credential(settings)

    def _options(self, name: str) -> tuple[object, ...]:
        return tuple(cast(list[object], self.settings.get(name, {}).get("enum", ())))

    def source(
        self,
        settings: Mapping[str, object],
        name: str | None,
        credential: SecretReference | None,
        secrets: SecretProvider,
    ) -> ResourceSource:
        """Check settings a person gave against the fields, then build the source.

        Values are checked by kind here; the source itself checks the rest.
        """

        if not isinstance(settings, Mapping):
            raise TypeError("source settings must be a mapping")
        fields = self.fields or {
            key: SourceFormField(key) for key in self.settings
        }  # a form with no person-facing fields takes its agent settings
        secret = next(
            (key for key in settings if key in fields and _is_secret(fields[key])),
            None,
        )
        if secret is not None:
            raise ValueError(
                f"{secret} is a secret, never a setting: store it and pass "
                "its credential reference"
            )
        unknown = sorted(set(settings) - set(fields))
        missing = sorted(set(self.required) - set(settings))
        if unknown or missing:
            raise ValueError(
                "source settings are invalid: "
                + "; ".join(
                    part
                    for part in (
                        unknown and "unknown " + ", ".join(unknown),
                        missing and "missing " + ", ".join(missing),
                    )
                    if part
                )
            )
        for key, value in settings.items():
            _check_kind(key, value, fields[key].kind, self._options(key))
        if credential is not None and not isinstance(credential, SecretReference):
            raise TypeError("credential must be a SecretReference or None")
        try:
            return self.build(
                settings,
                name,
                credential,
                secrets,
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"source settings are invalid: {error}") from None


def _is_secret(item: SourceFormField) -> bool:
    return item.kind is SourceFieldKind.SECRET


def _same(left: object, right: object) -> bool:
    if isinstance(left, list | tuple) and isinstance(right, list | tuple):
        return list(left) == list(right)
    return left == right


def _check_kind(
    key: str, value: object, kind: SourceFieldKind, options: tuple[object, ...]
) -> None:
    if kind is SourceFieldKind.BOOLEAN:
        valid = type(value) is bool
    elif kind is SourceFieldKind.NUMBER:
        valid = isinstance(value, int | float) and not isinstance(value, bool)
    elif kind is SourceFieldKind.LIST:
        valid = isinstance(value, list | tuple) and all(
            isinstance(item, str) for item in value
        )
    elif kind is SourceFieldKind.ENUM:
        valid = value in options
    elif kind is SourceFieldKind.PATH:
        # A host serves clients in other folders, so it never guesses one.
        if isinstance(value, str | Path) and not Path(value).is_absolute():
            raise ValueError(f"source setting {key} must be an absolute path")
        valid = isinstance(value, str | Path)
    else:
        valid = isinstance(value, str)
    if not valid:
        raise ValueError(f"source setting {key} is not a valid {kind.value}")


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
        return extra_install_guidance(self.extra)

    def missing(self) -> tuple[str, ...]:
        """Declared driver modules that are not installed, found without importing."""

        return tuple(
            module for module in self.modules if find_spec(module.split(".")[0]) is None
        )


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
    # Its write backend also creates tables, so writing is offered before any table
    # has write permission.
    creates_tables: bool = False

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
        if type(self.creates_tables) is not bool:
            raise TypeError("source type creates_tables must be bool")
        if self.creates_tables and SourceOperation.RELATIONAL_WRITE not in operations:
            raise ValueError("a source type that creates tables needs RELATIONAL_WRITE")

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
        # Types whose optional driver extra is not installed, with what is missing.
        self._unavailable: dict[str, tuple[SourceType, tuple[str, ...]]] = {}
        self._local_files = local_files
        for source_type in (*_builtin_source_types(), *types):
            self.register(source_type)

    def register(self, source_type: SourceType) -> None:
        if not isinstance(source_type, SourceType):
            raise TypeError("source type registration requires SourceType")
        if source_type.local_files and not self._local_files:
            return
        if (
            source_type.adapter_id in self._types
            or source_type.adapter_id in self._unavailable
        ):
            raise ValueError(
                f"source type {source_type.adapter_id} is already registered"
            )
        # An SQL type the read policy cannot check would be offered SQL and refused.
        if source_type.sql_dialect is not None and source_type.dialect is None:
            raise ValueError(
                f"source type {source_type.adapter_id} uses unsupported SQL "
                f"dialect {source_type.sql_dialect}"
            )
        # A type whose driver extra is not installed stays known but unavailable:
        # its stored sources get no tools and no read capacity, and say why.
        missing = (
            () if source_type.requires.extra is None else source_type.requires.missing()
        )
        if missing:
            self._unavailable[source_type.adapter_id] = (source_type, missing)
            return
        self._types[source_type.adapter_id] = source_type

    def unavailable(self) -> tuple[str, ...]:
        """Adapter ids of known types whose driver extra is not installed."""

        return tuple(self._unavailable)

    def unavailable_reason(self, adapter_id: str) -> str | None:
        """Why a known type cannot be used here and the exact fix, or None."""

        entry = self._unavailable.get(adapter_id)
        if entry is None:
            return None
        source_type, missing = entry
        return (
            f"{source_type.label} needs {', '.join(missing)}, which is not "
            f"installed. {source_type.requires.install_hint()}"
        )

    def get(self, adapter_id: str) -> SourceType | None:
        return self._types.get(adapter_id)

    def require(self, adapter_id: str) -> SourceType:
        source_type = self._types.get(adapter_id)
        if source_type is None:
            raise UnknownSourceTypeError(
                self.unavailable_reason(adapter_id)
                or f"source type {adapter_id} is not registered in this agent"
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
    from .types.mysql.source_type import SOURCE_TYPE as MYSQL
    from .types.postgresql.source_type import SOURCE_TYPE as POSTGRESQL
    from .types.sqlite.source_type import SOURCE_TYPE as SQLITE

    # Registration order fixes declared enums such as the export adapter list.
    return (SQLITE, POSTGRESQL, FOLDER, HTTP, MYSQL)


__all__ = [
    "SourceBackendContext",
    "SourceChoice",
    "SourceConnectForm",
    "SourceFieldKind",
    "SourceFormField",
    "SourceErrors",
    "SourceFreshness",
    "SourceOperation",
    "SourceReconstructor",
    "SourceRequirements",
    "SourceTestResult",
    "SourceType",
    "SourceTypeRegistry",
    "UnknownSourceTypeError",
]
