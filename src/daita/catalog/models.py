"""Define normalized catalog identity, schema, relationship, and freshness records."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from hashlib import sha256
from types import MappingProxyType
from typing import ClassVar, TypeVar, cast

from .._json import FrozenJsonObject, canonical_json

_SHA256 = re.compile(r"sha256:[0-9a-f]{64}\Z")
_RESOURCE_ID = re.compile(r"catalog-resource:sha256:[0-9a-f]{64}\Z")
_RELATIONSHIP_ID = re.compile(r"catalog-relationship:sha256:[0-9a-f]{64}\Z")

CATALOG_MAX_LIMIT = 50
CATALOG_MAX_LINKS = 1_000
CATALOG_RESOURCE_ID_MAX_CHARACTERS = 256
CATALOG_SEARCH_REQUEST_DEFAULT_LIMIT = 20
CATALOG_SEARCH_REQUEST_MAX_QUERY_CHARACTERS = 4_000
CATALOG_SCHEMA_DEFAULT_JOIN_DEPTH = 3
CATALOG_SCHEMA_MAX_RELATIONSHIPS = 200
CATALOG_SCHEMA_TOOL_DEFAULT_RELATIONSHIPS = 8
CATALOG_SCHEMA_MAX_RESOURCE_IDS = 50
CATALOG_SOURCE_ID_MAX_CHARACTERS = 256
# The catalog_search query that lists everything instead of matching words.
CATALOG_LIST_ALL_QUERY = "*"
CATALOG_TOOL_DEFAULT_LIMIT = 12
CATALOG_TOOL_QUERY_MAX_CHARACTERS = 1_024
CATALOG_TRAVERSAL_DEFAULT_DEPTH = 4
CATALOG_TRAVERSAL_DEFAULT_EDGES = 200
CATALOG_TRAVERSAL_DEFAULT_NODES = 100
CATALOG_TRAVERSAL_DEFAULT_PATHS = 5
CATALOG_TRAVERSAL_MAX_DEPTH = 6
CATALOG_TRAVERSAL_MAX_EDGES = 2_000
CATALOG_TRAVERSAL_MAX_NODES = 1_000
CATALOG_TRAVERSAL_MAX_PATHS = 8
CATALOG_TRAVERSAL_MAX_RESOURCE_IDS = 16


_TABULAR_REPORTED_ESTIMATE_FIELDS = frozenset(
    {"size_bytes_estimate", "statistics_as_of"}
)

_RecordT = TypeVar("_RecordT")


def _required_text(value: str, field_name: str, *, maximum: int = 512) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    if value != value.strip():
        raise ValueError(f"{field_name} cannot have surrounding whitespace")
    if len(value) > maximum:
        raise ValueError(f"{field_name} exceeds {maximum} characters")


def _optional_text(
    value: str | None,
    field_name: str,
    *,
    maximum: int = 512,
) -> None:
    if value is not None:
        _required_text(value, field_name, maximum=maximum)


def _aware(value: datetime, field_name: str) -> None:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    if value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")


def _non_negative_int(value: int, field_name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")


def _positive_int(value: int, field_name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{field_name} must be a positive integer")


def _bounded_float(
    value: float,
    field_name: str,
    *,
    minimum: float,
    maximum: float,
) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or not minimum <= float(value) <= maximum
    ):
        raise ValueError(
            f"{field_name} must be a finite number from {minimum} through {maximum}"
        )


def _hash(value: object) -> str:
    return "sha256:" + sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _require_hash(value: str, field_name: str) -> None:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{field_name} must be a canonical lowercase sha256 hash")


def _record_tuple(
    values: Iterable[_RecordT],
    expected_type: type[_RecordT],
    field_name: str,
) -> tuple[_RecordT, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{field_name} must be a sequence of records")
    result = tuple(values)
    if any(not isinstance(value, expected_type) for value in result):
        raise TypeError(f"{field_name} must contain {expected_type.__name__} records")
    return result


def _exact_payload_fields(
    payload: Mapping[str, object],
    expected: frozenset[str],
    field_name: str,
) -> Mapping[str, object]:
    if not isinstance(payload, Mapping):
        raise TypeError(f"{field_name} must be an object")
    actual = frozenset(payload)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        details: list[str] = []
        if missing:
            details.append("missing " + ", ".join(missing))
        if extra:
            details.append("unexpected " + ", ".join(extra))
        raise ValueError(
            f"{field_name} must contain the exact current fields"
            + (f" ({'; '.join(details)})" if details else "")
        )
    return payload


def _text_tuple(
    values: Iterable[str],
    field_name: str,
    *,
    maximum_items: int,
    maximum_characters: int = 256,
    allow_empty: bool = True,
    unique: bool = True,
) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{field_name} must be a sequence of strings")
    result = tuple(values)
    if not allow_empty and not result:
        raise ValueError(f"{field_name} cannot be empty")
    if len(result) > maximum_items:
        raise ValueError(f"{field_name} exceeds {maximum_items} items")
    for value in result:
        _required_text(value, field_name, maximum=maximum_characters)
    if unique and len(result) != len(set(result)):
        raise ValueError(f"{field_name} cannot contain duplicates")
    return result


class ResourceKind(str, Enum):
    DATABASE = "database"
    SCHEMA = "schema"
    TABLE = "table"
    VIEW = "view"
    FILE = "file"
    FOLDER = "folder"
    DOCUMENT = "document"
    CLOUD_RESOURCE = "cloud_resource"


class Sensitivity(str, Enum):
    UNKNOWN = "unknown"
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


class FacetKind(str, Enum):
    FILE = "file"
    TABULAR = "tabular"


class RelationshipKind(str, Enum):
    CONTAINS = "contains"
    REFERENCES = "references"
    DERIVED_FROM = "derived_from"
    PRODUCES = "produces"
    WRITES_TO = "writes_to"
    READS_FROM = "reads_from"
    OBSERVES = "observes"


class RelationshipProvenance(str, Enum):
    CONNECTOR = "connector"
    DECLARED = "declared"
    INFERRED = "inferred"


class CatalogSyncStatus(str, Enum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    PARTIAL = "partial"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class CatalogSummary:
    """Compact current-catalog facts for non-model public presentation."""

    active_source_count: int
    resource_count: int
    relationship_count: int
    latest_successful_sync_completed_at: datetime | None
    is_empty: bool

    def __post_init__(self) -> None:
        _non_negative_int(self.active_source_count, "summary active_source_count")
        _non_negative_int(self.resource_count, "summary resource_count")
        _non_negative_int(
            self.relationship_count,
            "summary relationship_count",
        )
        if self.latest_successful_sync_completed_at is not None:
            _aware(
                self.latest_successful_sync_completed_at,
                "summary latest_successful_sync_completed_at",
            )
        if not isinstance(self.is_empty, bool):
            raise TypeError("summary is_empty must be a boolean")
        if self.is_empty != (self.resource_count == 0):
            raise ValueError("summary is_empty must reflect resource_count")


class RelationshipDirection(str, Enum):
    FORWARD = "forward"
    REVERSE = "reverse"


class CatalogTraversalTruncationReason(str, Enum):
    DEPTH = "depth"
    NODES = "nodes"
    EDGES = "edges"
    PATHS = "paths"


def catalog_resource_id(
    source_id: str,
    kind: ResourceKind,
    native_identity: str,
) -> str:
    """Return the stable source-scoped identity for one native resource."""

    _required_text(source_id, "resource source_id")
    if not isinstance(kind, ResourceKind):
        raise TypeError("resource kind must be a ResourceKind")
    _required_text(native_identity, "resource native_identity")
    digest = _hash(
        {
            "kind": kind.value,
            "native_identity": native_identity,
            "source_id": source_id,
        }
    ).removeprefix("sha256:")
    return f"catalog-resource:sha256:{digest}"


@dataclass(frozen=True, slots=True)
class TabularColumn:
    name: str
    native_type: str
    ordinal: int
    nullable: bool
    primary_key_ordinal: int | None = None
    default_expression: str | None = None
    native_type_namespace: str | None = None
    native_type_name: str | None = None
    collation: str | None = None
    identity: bool = False
    generated: bool = False
    updatable: bool = False
    comment: str | None = None

    def __post_init__(self) -> None:
        _required_text(self.name, "column name", maximum=256)
        _required_text(self.native_type, "column native_type", maximum=256)
        _non_negative_int(self.ordinal, "column ordinal")
        if not isinstance(self.nullable, bool):
            raise TypeError("column nullable must be a boolean")
        if self.primary_key_ordinal is not None:
            _positive_int(self.primary_key_ordinal, "column primary_key_ordinal")
        _optional_text(
            self.default_expression,
            "column default_expression",
            maximum=2_048,
        )
        _optional_text(
            self.native_type_namespace,
            "column native_type_namespace",
            maximum=128,
        )
        _optional_text(
            self.native_type_name,
            "column native_type_name",
            maximum=128,
        )
        if (self.native_type_namespace is None) is not (self.native_type_name is None):
            raise ValueError(
                "column native type namespace and name must be provided together"
            )
        _optional_text(self.collation, "column collation", maximum=256)
        _optional_text(self.comment, "column comment", maximum=2_048)
        for value, name in (
            (self.identity, "column identity"),
            (self.generated, "column generated"),
            (self.updatable, "column updatable"),
        ):
            if not isinstance(value, bool):
                raise TypeError(f"{name} must be a boolean")

    def to_payload(self) -> dict[str, object]:
        return {
            "collation": self.collation,
            "default_expression": self.default_expression,
            "name": self.name,
            "native_type": self.native_type,
            "native_type_name": self.native_type_name,
            "native_type_namespace": self.native_type_namespace,
            "nullable": self.nullable,
            "ordinal": self.ordinal,
            "primary_key_ordinal": self.primary_key_ordinal,
            "identity": self.identity,
            "generated": self.generated,
            "updatable": self.updatable,
            # Omitted when absent, so facets without comments keep their revision.
            **({} if self.comment is None else {"comment": self.comment}),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> TabularColumn:
        """Strictly decode one current tabular-column payload."""

        value = _exact_payload_fields(
            payload,
            frozenset(
                {
                    "collation",
                    "default_expression",
                    "generated",
                    "identity",
                    "name",
                    "native_type",
                    "native_type_name",
                    "native_type_namespace",
                    "nullable",
                    "ordinal",
                    "primary_key_ordinal",
                    "updatable",
                    *(("comment",) if "comment" in payload else ()),
                }
            ),
            "tabular column payload",
        )
        return cls(
            name=cast(str, value["name"]),
            native_type=cast(str, value["native_type"]),
            ordinal=cast(int, value["ordinal"]),
            nullable=cast(bool, value["nullable"]),
            primary_key_ordinal=cast(int | None, value["primary_key_ordinal"]),
            collation=cast(str | None, value["collation"]),
            default_expression=cast(str | None, value["default_expression"]),
            native_type_namespace=cast(
                str | None,
                value["native_type_namespace"],
            ),
            native_type_name=cast(str | None, value["native_type_name"]),
            identity=cast(bool, value["identity"]),
            generated=cast(bool, value["generated"]),
            updatable=cast(bool, value["updatable"]),
            comment=cast("str | None", value.get("comment")),
        )


@dataclass(frozen=True, slots=True)
class TabularIndex:
    name: str
    kind: str
    columns: tuple[str, ...]
    unique: bool
    predicate: str | None = None
    write_conflict_supported: bool = False

    def __post_init__(self) -> None:
        _required_text(self.name, "index name", maximum=256)
        _required_text(self.kind, "index kind", maximum=128)
        columns = _text_tuple(
            self.columns,
            "index columns",
            maximum_items=64,
            allow_empty=False,
        )
        if not isinstance(self.write_conflict_supported, bool):
            raise TypeError("index write_conflict_supported must be boolean")
        if not isinstance(self.unique, bool):
            raise TypeError("index unique must be a boolean")
        _optional_text(self.predicate, "index predicate", maximum=4_096)
        object.__setattr__(self, "columns", columns)

    def to_payload(self) -> dict[str, object]:
        return {
            "columns": self.columns,
            "kind": self.kind,
            "name": self.name,
            "predicate": self.predicate,
            "unique": self.unique,
            "write_conflict_supported": self.write_conflict_supported,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> TabularIndex:
        """Strictly decode one current tabular-index payload."""

        value = _exact_payload_fields(
            payload,
            frozenset(
                {
                    "columns",
                    "kind",
                    "name",
                    "predicate",
                    "unique",
                    "write_conflict_supported",
                }
            ),
            "tabular index payload",
        )
        raw_columns = value["columns"]
        if not isinstance(raw_columns, tuple):
            raise TypeError("tabular index payload columns must be an array")
        return cls(
            name=cast(str, value["name"]),
            kind=cast(str, value["kind"]),
            columns=cast(tuple[str, ...], raw_columns),
            unique=cast(bool, value["unique"]),
            write_conflict_supported=cast(bool, value["write_conflict_supported"]),
            predicate=cast(str | None, value["predicate"]),
        )


@dataclass(frozen=True, slots=True)
class TabularFacet:
    """Typed structural table facts plus separate nonstructural estimates.

    Estimates are approximate discovery-time statistics reported by the
    connector. They never change structural revisions and are never exact
    counts.
    """

    columns: tuple[TabularColumn, ...]
    indexes: tuple[TabularIndex, ...] = ()
    row_count_estimate: int | None = None
    size_bytes_estimate: int | None = None
    statistics_as_of: datetime | None = None

    def __post_init__(self) -> None:
        columns = _record_tuple(self.columns, TabularColumn, "tabular columns")
        indexes = _record_tuple(self.indexes, TabularIndex, "tabular indexes")
        if self.row_count_estimate is not None:
            _non_negative_int(self.row_count_estimate, "tabular row_count_estimate")
        if self.size_bytes_estimate is not None:
            _non_negative_int(self.size_bytes_estimate, "tabular size_bytes_estimate")
        if self.statistics_as_of is not None:
            if not isinstance(self.statistics_as_of, datetime):
                raise TypeError("tabular statistics_as_of must be a datetime")
            _aware(self.statistics_as_of, "tabular statistics_as_of")

        column_names = [column.name for column in columns]
        column_ordinals = [column.ordinal for column in columns]
        if len(column_names) != len(set(column_names)):
            raise ValueError("tabular columns cannot contain duplicate names")
        if len(column_ordinals) != len(set(column_ordinals)):
            raise ValueError("tabular columns cannot contain duplicate ordinals")
        primary_ordinals = [
            column.primary_key_ordinal
            for column in columns
            if column.primary_key_ordinal is not None
        ]
        if len(primary_ordinals) != len(set(primary_ordinals)):
            raise ValueError("primary-key ordinals cannot contain duplicates")
        if primary_ordinals and sorted(primary_ordinals) != list(
            range(1, len(primary_ordinals) + 1)
        ):
            raise ValueError("primary-key ordinals must be contiguous from one")

        index_names = [index.name for index in indexes]
        if len(index_names) != len(set(index_names)):
            raise ValueError("tabular indexes cannot contain duplicate names")
        known_columns = set(column_names)
        for index in indexes:
            missing = sorted(set(index.columns) - known_columns)
            if missing:
                raise ValueError(
                    f"index {index.name} references unknown columns: "
                    f"{', '.join(missing)}"
                )

        object.__setattr__(
            self,
            "columns",
            tuple(sorted(columns, key=lambda column: (column.ordinal, column.name))),
        )
        object.__setattr__(
            self,
            "indexes",
            tuple(sorted(indexes, key=lambda index: index.name)),
        )

    def structural_payload(self) -> dict[str, object]:
        """Return facts that change structural resource revision."""

        return {
            "columns": tuple(column.to_payload() for column in self.columns),
            "indexes": tuple(index.to_payload() for index in self.indexes),
        }

    def to_payload(self) -> dict[str, object]:
        """Return the typed facet projection, including nonstructural estimates.

        Size and statistics-freshness estimates are present only when the
        connector reported them, so payloads without them keep their shape.
        """

        payload: dict[str, object] = {
            **self.structural_payload(),
            "row_count_estimate": self.row_count_estimate,
        }
        if self.size_bytes_estimate is not None:
            payload["size_bytes_estimate"] = self.size_bytes_estimate
        if self.statistics_as_of is not None:
            payload["statistics_as_of"] = self.statistics_as_of.isoformat()
        return payload

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> TabularFacet:
        """Strictly decode one current catalog tabular-facet payload."""

        if not isinstance(payload, Mapping):
            raise TypeError("tabular facet payload must be an object")
        reported = frozenset(payload) & _TABULAR_REPORTED_ESTIMATE_FIELDS
        value = _exact_payload_fields(
            payload,
            frozenset({"columns", "indexes", "row_count_estimate"}) | reported,
            "tabular facet payload",
        )
        raw_as_of = value.get("statistics_as_of")
        if raw_as_of is not None and not isinstance(raw_as_of, str):
            raise TypeError("tabular facet payload statistics_as_of must be text")
        if any(value[name] is None for name in reported):
            raise ValueError("tabular facet payload omits unreported estimates")
        raw_columns = value["columns"]
        raw_indexes = value["indexes"]
        if not isinstance(raw_columns, tuple):
            raise TypeError("tabular facet payload columns must be an array")
        if not isinstance(raw_indexes, tuple):
            raise TypeError("tabular facet payload indexes must be an array")
        if any(not isinstance(item, Mapping) for item in raw_columns):
            raise TypeError("tabular facet payload columns must contain objects")
        if any(not isinstance(item, Mapping) for item in raw_indexes):
            raise TypeError("tabular facet payload indexes must contain objects")
        return cls(
            columns=tuple(
                TabularColumn.from_payload(cast(Mapping[str, object], item))
                for item in raw_columns
            ),
            indexes=tuple(
                TabularIndex.from_payload(cast(Mapping[str, object], item))
                for item in raw_indexes
            ),
            row_count_estimate=cast(int | None, value["row_count_estimate"]),
            size_bytes_estimate=cast(int | None, value.get("size_bytes_estimate")),
            statistics_as_of=(
                None if raw_as_of is None else datetime.fromisoformat(raw_as_of)
            ),
        )

    def estimates_payload(self, observed_at: datetime) -> dict[str, object] | None:
        """Project labeled approximate statistics, or None when none were reported."""

        if self.row_count_estimate is None and self.size_bytes_estimate is None:
            return None
        return {
            "approximate_row_count": self.row_count_estimate,
            "approximate_size_bytes": self.size_bytes_estimate,
            "statistics_as_of": (
                None
                if self.statistics_as_of is None
                else self.statistics_as_of.isoformat()
            ),
            "discovered_at": observed_at.isoformat(),
        }


# The folder data formats, plus plain text and binary files.
_FILE_FACET_FORMATS = frozenset(
    {"csv", "tsv", "json_records", "ndjson", "parquet", "xlsx", "pdf", "text", "binary"}
)


@dataclass(frozen=True, slots=True)
class FileFacet:
    """Typed local-file facts with freshness kept outside structural identity.

    ``physical_revision`` is the stat-derived revision of the observed file, so
    discovery never hashes file content.
    """

    format: str
    media_type: str
    encoding: str | None
    size_bytes: int
    physical_revision: str
    modified_at: datetime

    def __post_init__(self) -> None:
        if self.format not in _FILE_FACET_FORMATS:
            raise ValueError("file format is unsupported")
        _required_text(self.media_type, "file media_type", maximum=256)
        if self.encoding not in {None, "utf-8", "utf-8-sig"}:
            raise ValueError("file encoding must be 'utf-8', 'utf-8-sig' or None")
        _non_negative_int(self.size_bytes, "file size_bytes")
        _require_hash(self.physical_revision, "file physical_revision")
        _aware(self.modified_at, "file modified_at")

    def structural_payload(self) -> dict[str, object]:
        """Return facts whose changes create a new structural file revision."""

        return {
            "encoding": self.encoding,
            "format": self.format,
            "media_type": self.media_type,
            "physical_revision": self.physical_revision,
            "size_bytes": self.size_bytes,
        }

    def to_payload(self) -> dict[str, object]:
        """Return the typed projection, including nonstructural freshness."""

        return {
            **self.structural_payload(),
            "modified_at": self.modified_at.isoformat(),
        }


def catalog_facet_revision(
    kind: FacetKind,
    structural_payload: Mapping[str, object],
) -> str:
    if not isinstance(kind, FacetKind):
        raise TypeError("facet kind must be a FacetKind")
    payload = FrozenJsonObject.from_mapping(structural_payload)
    return _hash({"kind": kind.value, "payload": payload})


@dataclass(frozen=True, slots=True)
class CatalogFacet:
    resource_id: str
    sync_id: str
    kind: FacetKind
    revision: str
    payload: Mapping[str, object]
    observed_at: datetime

    def __post_init__(self) -> None:
        _required_text(self.resource_id, "facet resource_id")
        _required_text(self.sync_id, "facet sync_id")
        if not isinstance(self.kind, FacetKind):
            raise TypeError("facet kind must be a FacetKind")
        _require_hash(self.revision, "facet revision")
        _aware(self.observed_at, "facet observed_at")
        payload = FrozenJsonObject.from_mapping(self.payload)
        object.__setattr__(self, "payload", payload)

    @classmethod
    def from_tabular(
        cls,
        *,
        resource_id: str,
        sync_id: str,
        observed_at: datetime,
        facet: TabularFacet,
    ) -> CatalogFacet:
        if not isinstance(facet, TabularFacet):
            raise TypeError("facet must be a TabularFacet")
        return cls(
            resource_id=resource_id,
            sync_id=sync_id,
            kind=FacetKind.TABULAR,
            revision=catalog_facet_revision(
                FacetKind.TABULAR,
                facet.structural_payload(),
            ),
            payload=facet.to_payload(),
            observed_at=observed_at,
        )

    @classmethod
    def from_file(
        cls,
        *,
        resource_id: str,
        sync_id: str,
        observed_at: datetime,
        facet: FileFacet,
    ) -> CatalogFacet:
        if not isinstance(facet, FileFacet):
            raise TypeError("facet must be a FileFacet")
        return cls(
            resource_id=resource_id,
            sync_id=sync_id,
            kind=FacetKind.FILE,
            revision=catalog_facet_revision(
                FacetKind.FILE,
                facet.structural_payload(),
            ),
            payload=facet.to_payload(),
            observed_at=observed_at,
        )


@dataclass(frozen=True, slots=True)
class RelationshipFieldPair:
    source_field: str
    target_field: str
    ordinal: int

    def __post_init__(self) -> None:
        _required_text(self.source_field, "relationship source_field", maximum=256)
        _required_text(self.target_field, "relationship target_field", maximum=256)
        _non_negative_int(self.ordinal, "relationship field-pair ordinal")

    def to_payload(self) -> dict[str, object]:
        return {
            "ordinal": self.ordinal,
            "source_field": self.source_field,
            "target_field": self.target_field,
        }


def _ordered_field_pairs(
    values: Iterable[RelationshipFieldPair],
    owner: str,
) -> tuple[RelationshipFieldPair, ...]:
    pairs = _record_tuple(values, RelationshipFieldPair, f"{owner} field_pairs")
    pairs = tuple(sorted(pairs, key=lambda pair: pair.ordinal))
    if len(pairs) > 64:
        raise ValueError(f"{owner} field_pairs exceed 64 items")
    if len({pair.ordinal for pair in pairs}) != len(pairs):
        raise ValueError(f"{owner} field-pair ordinals cannot repeat")
    if len({(pair.source_field, pair.target_field) for pair in pairs}) != len(pairs):
        raise ValueError(f"{owner} field pairs cannot repeat")
    if pairs and [pair.ordinal for pair in pairs] != list(range(len(pairs))):
        raise ValueError(f"{owner} field-pair ordinals must be contiguous")
    return pairs


def catalog_relationship_id(
    *,
    source_id: str,
    from_resource_id: str,
    to_resource_id: str,
    kind: RelationshipKind,
    provenance: RelationshipProvenance,
    field_pairs: Iterable[RelationshipFieldPair] = (),
) -> str:
    _required_text(source_id, "relationship source_id")
    _required_text(from_resource_id, "relationship from_resource_id")
    _required_text(to_resource_id, "relationship to_resource_id")
    if not isinstance(kind, RelationshipKind):
        raise TypeError("relationship kind must be a RelationshipKind")
    if not isinstance(provenance, RelationshipProvenance):
        raise TypeError("relationship provenance must be RelationshipProvenance")
    pairs = _record_tuple(
        field_pairs,
        RelationshipFieldPair,
        "relationship field_pairs",
    )
    ordered = tuple(sorted(pairs, key=lambda pair: pair.ordinal))
    digest = _hash(
        {
            "field_pairs": tuple(pair.to_payload() for pair in ordered),
            "from_resource_id": from_resource_id,
            "kind": kind.value,
            "provenance": provenance.value,
            "source_id": source_id,
            "to_resource_id": to_resource_id,
        }
    ).removeprefix("sha256:")
    return f"catalog-relationship:sha256:{digest}"


def _relationship_revision(
    *,
    relationship_id: str,
    confidence: float,
    attributes: Mapping[str, object],
) -> str:
    return _hash(
        {
            "attributes": FrozenJsonObject.from_mapping(attributes),
            "confidence": float(confidence),
            "relationship_id": relationship_id,
        }
    )


@dataclass(frozen=True, slots=True)
class CatalogRelationship:
    id: str
    revision: str
    source_id: str
    from_resource_id: str
    to_resource_id: str
    kind: RelationshipKind
    provenance: RelationshipProvenance
    confidence: float
    sync_id: str
    observed_at: datetime
    field_pairs: tuple[RelationshipFieldPair, ...] = ()
    attributes: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or _RELATIONSHIP_ID.fullmatch(self.id) is None:
            raise ValueError("relationship id must be a canonical catalog sha256 id")
        _require_hash(self.revision, "relationship revision")
        _required_text(self.source_id, "relationship source_id")
        _required_text(self.from_resource_id, "relationship from_resource_id")
        _required_text(self.to_resource_id, "relationship to_resource_id")
        if not isinstance(self.kind, RelationshipKind):
            raise TypeError("relationship kind must be a RelationshipKind")
        if not isinstance(self.provenance, RelationshipProvenance):
            raise TypeError("relationship provenance must be RelationshipProvenance")
        _bounded_float(
            self.confidence,
            "relationship confidence",
            minimum=0.0,
            maximum=1.0,
        )
        if (
            self.provenance is RelationshipProvenance.CONNECTOR
            and float(self.confidence) != 1.0
        ):
            raise ValueError("connector relationships require confidence 1.0")
        _required_text(self.sync_id, "relationship sync_id")
        _aware(self.observed_at, "relationship observed_at")

        pairs = _ordered_field_pairs(self.field_pairs, "relationship")
        if self.kind is RelationshipKind.REFERENCES and not pairs:
            raise ValueError("reference relationships require field pairs")
        if self.kind is not RelationshipKind.REFERENCES and pairs:
            raise ValueError("only reference relationships may contain field pairs")

        attributes = FrozenJsonObject.from_mapping(self.attributes)
        expected_id = catalog_relationship_id(
            source_id=self.source_id,
            from_resource_id=self.from_resource_id,
            to_resource_id=self.to_resource_id,
            kind=self.kind,
            provenance=self.provenance,
            field_pairs=pairs,
        )
        if self.id != expected_id:
            raise ValueError("relationship id does not match its stable identity")
        expected_revision = _relationship_revision(
            relationship_id=self.id,
            confidence=float(self.confidence),
            attributes=attributes,
        )
        if self.revision != expected_revision:
            raise ValueError("relationship revision does not match its structure")
        object.__setattr__(self, "confidence", float(self.confidence))
        object.__setattr__(self, "field_pairs", pairs)
        object.__setattr__(self, "attributes", attributes)

    @classmethod
    def build(
        cls,
        *,
        source_id: str,
        from_resource_id: str,
        to_resource_id: str,
        kind: RelationshipKind,
        provenance: RelationshipProvenance,
        confidence: float,
        sync_id: str,
        observed_at: datetime,
        field_pairs: Iterable[RelationshipFieldPair] = (),
        attributes: Mapping[str, object] = FrozenJsonObject(()),
    ) -> CatalogRelationship:
        pairs = tuple(field_pairs)
        relationship_id = catalog_relationship_id(
            source_id=source_id,
            from_resource_id=from_resource_id,
            to_resource_id=to_resource_id,
            kind=kind,
            provenance=provenance,
            field_pairs=pairs,
        )
        revision = _relationship_revision(
            relationship_id=relationship_id,
            confidence=float(confidence),
            attributes=attributes,
        )
        return cls(
            id=relationship_id,
            revision=revision,
            source_id=source_id,
            from_resource_id=from_resource_id,
            to_resource_id=to_resource_id,
            kind=kind,
            provenance=provenance,
            confidence=confidence,
            sync_id=sync_id,
            observed_at=observed_at,
            field_pairs=pairs,
            attributes=attributes,
        )


def catalog_link_id(
    *,
    from_resource_id: str,
    to_resource_id: str,
    field_pairs: Iterable[RelationshipFieldPair],
) -> str:
    pairs = _ordered_field_pairs(field_pairs, "catalog link")
    digest = _hash(
        {
            "field_pairs": tuple(pair.to_payload() for pair in pairs),
            "from_resource_id": from_resource_id,
            "to_resource_id": to_resource_id,
        }
    ).removeprefix("sha256:")
    return f"catalog-link:sha256:{digest}"


@dataclass(frozen=True, slots=True)
class CatalogLink:
    """One agent-owned declared reference between fields of two resources.

    Unlike a ``CatalogRelationship``, a link is owned by the agent rather than
    one source snapshot, so its endpoints may live in different sources.
    Whether it is current is computed from the catalog, never stored.
    """

    kind: ClassVar[RelationshipKind] = RelationshipKind.REFERENCES
    provenance: ClassVar[RelationshipProvenance] = RelationshipProvenance.DECLARED
    confidence: ClassVar[float] = 1.0

    id: str
    agent_id: str
    from_source_id: str
    from_resource_id: str
    to_source_id: str
    to_resource_id: str
    field_pairs: tuple[RelationshipFieldPair, ...]
    declared_at: datetime
    # Both endpoint revisions when declared, for audit only; currency is
    # computed from fields so unrelated column changes keep a link current.
    declared_revisions: tuple[str, str]
    note: str | None = None

    def __post_init__(self) -> None:
        _required_text(self.agent_id, "catalog link agent_id")
        _required_text(self.from_source_id, "catalog link from_source_id")
        _required_text(self.to_source_id, "catalog link to_source_id")
        for value, name in (
            (self.from_resource_id, "from_resource_id"),
            (self.to_resource_id, "to_resource_id"),
        ):
            if not isinstance(value, str) or _RESOURCE_ID.fullmatch(value) is None:
                raise ValueError(f"catalog link {name} must be a catalog resource id")
        if self.from_resource_id == self.to_resource_id:
            raise ValueError("catalog link endpoints must be distinct resources")
        pairs = _ordered_field_pairs(self.field_pairs, "catalog link")
        if not pairs:
            raise ValueError("catalog link requires field pairs")
        _aware(self.declared_at, "catalog link declared_at")
        revisions = tuple(self.declared_revisions)
        if len(revisions) != 2:
            raise ValueError("catalog link declared_revisions must have two items")
        for revision in revisions:
            _require_hash(revision, "catalog link declared revision")
        _optional_text(self.note, "catalog link note", maximum=1_024)
        expected_id = catalog_link_id(
            from_resource_id=self.from_resource_id,
            to_resource_id=self.to_resource_id,
            field_pairs=pairs,
        )
        if self.id != expected_id:
            raise ValueError("catalog link id does not match its stable identity")
        object.__setattr__(self, "field_pairs", pairs)
        object.__setattr__(self, "declared_revisions", revisions)


class CatalogLinkStaleReason(str, Enum):
    SOURCE_INACTIVE = "source_inactive"
    RESOURCE_MISSING = "resource_missing"
    FIELD_MISSING = "field_missing"


@dataclass(frozen=True, slots=True)
class CatalogLinkStatus:
    """One declared link and whether the current catalog still supports it."""

    link: CatalogLink
    stale_reason: CatalogLinkStaleReason | None

    @property
    def current(self) -> bool:
        return self.stale_reason is None


def catalog_resource_revision(
    *,
    resource_id: str,
    facet_revisions: Iterable[str],
    relationship_revisions: Iterable[str],
) -> str:
    _required_text(resource_id, "revision resource_id")
    facets = tuple(sorted(facet_revisions))
    relationships = tuple(sorted(relationship_revisions))
    for value in (*facets, *relationships):
        _require_hash(value, "component revision")
    if len(facets) != len(set(facets)):
        raise ValueError("facet revisions cannot contain duplicates")
    if len(relationships) != len(set(relationships)):
        raise ValueError("relationship revisions cannot contain duplicates")
    return _hash(
        {
            "facet_revisions": facets,
            "relationship_revisions": relationships,
            "resource_id": resource_id,
        }
    )


@dataclass(frozen=True, slots=True)
class CatalogResourceRevision:
    resource_id: str
    revision: str
    sync_id: str
    observed_at: datetime
    facet_revisions: tuple[str, ...] = ()
    relationship_revisions: tuple[str, ...] = ()
    source_revision: str | None = None

    def __post_init__(self) -> None:
        _required_text(self.resource_id, "revision resource_id")
        _require_hash(self.revision, "resource revision")
        _required_text(self.sync_id, "revision sync_id")
        _aware(self.observed_at, "revision observed_at")
        facets = tuple(sorted(self.facet_revisions))
        relationships = tuple(sorted(self.relationship_revisions))
        _optional_text(self.source_revision, "source revision", maximum=1_024)
        expected = catalog_resource_revision(
            resource_id=self.resource_id,
            facet_revisions=facets,
            relationship_revisions=relationships,
        )
        if self.revision != expected:
            raise ValueError("resource revision does not match component revisions")
        object.__setattr__(self, "facet_revisions", facets)
        object.__setattr__(self, "relationship_revisions", relationships)

    @classmethod
    def build(
        cls,
        *,
        resource_id: str,
        sync_id: str,
        observed_at: datetime,
        facet_revisions: Iterable[str] = (),
        relationship_revisions: Iterable[str] = (),
        source_revision: str | None = None,
    ) -> CatalogResourceRevision:
        facets = tuple(facet_revisions)
        relationships = tuple(relationship_revisions)
        return cls(
            resource_id=resource_id,
            revision=catalog_resource_revision(
                resource_id=resource_id,
                facet_revisions=facets,
                relationship_revisions=relationships,
            ),
            sync_id=sync_id,
            observed_at=observed_at,
            facet_revisions=facets,
            relationship_revisions=relationships,
            source_revision=source_revision,
        )


@dataclass(frozen=True, slots=True)
class CatalogResource:
    id: str
    agent_id: str
    source_id: str
    native_identity: str
    external_uri: str
    kind: ResourceKind
    name: str
    sensitivity: Sensitivity
    current_revision: str
    current_sync_id: str
    first_observed_at: datetime
    last_observed_at: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or _RESOURCE_ID.fullmatch(self.id) is None:
            raise ValueError("resource id must be a canonical catalog sha256 id")
        _required_text(self.agent_id, "resource agent_id")
        _required_text(self.source_id, "resource source_id")
        _required_text(self.native_identity, "resource native_identity")
        _required_text(self.external_uri, "resource external_uri", maximum=2_048)
        if not isinstance(self.kind, ResourceKind):
            raise TypeError("resource kind must be a ResourceKind")
        _required_text(self.name, "resource name")
        if not isinstance(self.sensitivity, Sensitivity):
            raise TypeError("resource sensitivity must be a Sensitivity")
        _require_hash(self.current_revision, "resource current_revision")
        _required_text(self.current_sync_id, "resource current_sync_id")
        _aware(self.first_observed_at, "resource first_observed_at")
        _aware(self.last_observed_at, "resource last_observed_at")
        if self.last_observed_at < self.first_observed_at:
            raise ValueError(
                "resource last_observed_at cannot precede first observation"
            )
        expected = catalog_resource_id(
            self.source_id,
            self.kind,
            self.native_identity,
        )
        if self.id != expected:
            raise ValueError("resource id does not match its stable identity")

    @classmethod
    def build(
        cls,
        *,
        agent_id: str,
        source_id: str,
        native_identity: str,
        external_uri: str,
        kind: ResourceKind,
        name: str,
        sensitivity: Sensitivity,
        revision: CatalogResourceRevision,
        first_observed_at: datetime,
        last_observed_at: datetime,
    ) -> CatalogResource:
        if not isinstance(revision, CatalogResourceRevision):
            raise TypeError("revision must be a CatalogResourceRevision")
        resource_id = catalog_resource_id(source_id, kind, native_identity)
        if revision.resource_id != resource_id:
            raise ValueError("resource revision belongs to another resource")
        return cls(
            id=resource_id,
            agent_id=agent_id,
            source_id=source_id,
            native_identity=native_identity,
            external_uri=external_uri,
            kind=kind,
            name=name,
            sensitivity=sensitivity,
            current_revision=revision.revision,
            current_sync_id=revision.sync_id,
            first_observed_at=first_observed_at,
            last_observed_at=last_observed_at,
        )


@dataclass(frozen=True, slots=True)
class CatalogSync:
    id: str
    agent_id: str
    source_id: str
    adapter_id: str
    status: CatalogSyncStatus
    started_at: datetime
    completed_at: datetime | None = None
    source_revision: str | None = None
    resource_count: int = 0
    relationship_count: int = 0
    error_code: str | None = None
    # A bounded discovery that omitted resources beyond its request limits.
    truncated: bool = False

    def __post_init__(self) -> None:
        _required_text(self.id, "catalog sync id")
        _required_text(self.agent_id, "catalog sync agent_id")
        _required_text(self.source_id, "catalog sync source_id")
        _required_text(self.adapter_id, "catalog sync adapter_id")
        if not isinstance(self.status, CatalogSyncStatus):
            raise TypeError("catalog sync status must be a CatalogSyncStatus")
        _aware(self.started_at, "catalog sync started_at")
        if self.completed_at is not None:
            _aware(self.completed_at, "catalog sync completed_at")
            if self.completed_at < self.started_at:
                raise ValueError("catalog sync cannot complete before it starts")
        _optional_text(
            self.source_revision, "catalog sync source_revision", maximum=1_024
        )
        _non_negative_int(self.resource_count, "catalog sync resource_count")
        _non_negative_int(
            self.relationship_count,
            "catalog sync relationship_count",
        )
        _optional_text(self.error_code, "catalog sync error_code", maximum=128)
        if not isinstance(self.truncated, bool):
            raise TypeError("catalog sync truncated must be a boolean")
        if self.truncated and self.status is not CatalogSyncStatus.SUCCEEDED:
            raise ValueError("only a successful catalog sync can be truncated")

        if self.status is CatalogSyncStatus.RUNNING:
            if self.completed_at is not None or self.error_code is not None:
                raise ValueError("running catalog sync cannot be completed or errored")
            if self.resource_count or self.relationship_count:
                raise ValueError("running catalog sync cannot claim committed counts")
        else:
            if self.completed_at is None:
                raise ValueError("terminal catalog sync requires completed_at")
            if (
                self.status is CatalogSyncStatus.SUCCEEDED
                and self.error_code is not None
            ):
                raise ValueError("successful catalog sync cannot have an error_code")
            if self.status in {
                CatalogSyncStatus.PARTIAL,
                CatalogSyncStatus.FAILED,
            } and (self.error_code is None):
                raise ValueError("partial or failed catalog sync requires error_code")


@dataclass(frozen=True, slots=True)
class SourceCatalogSnapshot:
    """One complete source snapshot suitable for one atomic catalog commit."""

    sync: CatalogSync
    resources: tuple[CatalogResource, ...]
    revisions: tuple[CatalogResourceRevision, ...]
    facets: tuple[CatalogFacet, ...] = ()
    relationships: tuple[CatalogRelationship, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.sync, CatalogSync):
            raise TypeError("catalog snapshot sync must be a CatalogSync")
        if self.sync.status is not CatalogSyncStatus.SUCCEEDED:
            raise ValueError("only a successful sync can commit a source snapshot")
        resources = _record_tuple(
            self.resources,
            CatalogResource,
            "catalog snapshot resources",
        )
        revisions = _record_tuple(
            self.revisions,
            CatalogResourceRevision,
            "catalog snapshot revisions",
        )
        facets = _record_tuple(self.facets, CatalogFacet, "catalog snapshot facets")
        relationships = _record_tuple(
            self.relationships,
            CatalogRelationship,
            "catalog snapshot relationships",
        )
        if len(resources) != self.sync.resource_count:
            raise ValueError("catalog sync resource_count does not match snapshot")
        if len(relationships) != self.sync.relationship_count:
            raise ValueError("catalog sync relationship_count does not match snapshot")

        def _unique(records: tuple[object, ...], field_name: str) -> None:
            ids = [getattr(record, "id", None) for record in records]
            if len(ids) != len(set(ids)):
                raise ValueError(f"catalog snapshot has duplicate {field_name}")

        _unique(resources, "resource ids")
        _unique(relationships, "relationship ids")
        resource_by_id = {resource.id: resource for resource in resources}
        revision_by_resource: dict[str, CatalogResourceRevision] = {}
        for revision in revisions:
            if revision.resource_id in revision_by_resource:
                raise ValueError("catalog snapshot has duplicate current revisions")
            revision_by_resource[revision.resource_id] = revision

        for resource in resources:
            if resource.agent_id != self.sync.agent_id:
                raise ValueError("catalog resource belongs to another agent")
            if resource.source_id != self.sync.source_id:
                raise ValueError("catalog resource belongs to another source")
            if resource.current_sync_id != self.sync.id:
                raise ValueError("catalog resource belongs to another sync")
            current_revision = revision_by_resource.get(resource.id)
            if (
                current_revision is None
                or current_revision.revision != resource.current_revision
            ):
                raise ValueError("catalog resource lacks its exact current revision")

        if set(revision_by_resource) != set(resource_by_id):
            raise ValueError("catalog snapshot revisions do not match resources")
        for revision in revisions:
            if revision.sync_id != self.sync.id:
                raise ValueError("catalog revision belongs to another sync")

        facet_revisions_by_resource: dict[str, set[str]] = {
            resource_id: set() for resource_id in resource_by_id
        }
        for facet in facets:
            if facet.resource_id not in resource_by_id:
                raise ValueError("catalog facet references an unknown resource")
            if facet.sync_id != self.sync.id:
                raise ValueError("catalog facet belongs to another sync")
            facet_revisions_by_resource[facet.resource_id].add(facet.revision)

        relationship_revisions_by_resource: dict[str, set[str]] = {
            resource_id: set() for resource_id in resource_by_id
        }
        for relationship in relationships:
            if relationship.source_id != self.sync.source_id:
                raise ValueError("catalog relationship belongs to another source")
            if relationship.sync_id != self.sync.id:
                raise ValueError("catalog relationship belongs to another sync")
            if relationship.from_resource_id not in resource_by_id:
                raise ValueError("catalog relationship has an unknown source endpoint")
            if relationship.to_resource_id not in resource_by_id:
                raise ValueError("catalog relationship has an unknown target endpoint")
            relationship_revisions_by_resource[relationship.from_resource_id].add(
                relationship.revision
            )
            relationship_revisions_by_resource[relationship.to_resource_id].add(
                relationship.revision
            )

        for resource_id, revision in revision_by_resource.items():
            if (
                set(revision.facet_revisions)
                != facet_revisions_by_resource[resource_id]
            ):
                raise ValueError("resource revision does not link its exact facets")
            if (
                set(revision.relationship_revisions)
                != relationship_revisions_by_resource[resource_id]
            ):
                raise ValueError(
                    "resource revision does not link its exact relationships"
                )

        object.__setattr__(self, "resources", resources)
        object.__setattr__(self, "revisions", revisions)
        object.__setattr__(self, "facets", facets)
        object.__setattr__(self, "relationships", relationships)


@dataclass(frozen=True, slots=True)
class CatalogEntry:
    """One resource with its current revision and facets, stored as one row."""

    resource: CatalogResource
    revision: CatalogResourceRevision
    facets: tuple[CatalogFacet, ...]
    detailed: bool
    # Set only when the source's identifier survives a rename; column ordinals
    # keep their identity (so a rename is provable) while it holds.
    source_object_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.resource, CatalogResource):
            raise TypeError("catalog entry resource must be a CatalogResource")
        if not isinstance(self.revision, CatalogResourceRevision):
            raise TypeError("catalog entry revision must be a CatalogResourceRevision")
        facets = _record_tuple(self.facets, CatalogFacet, "catalog entry facets")
        if not isinstance(self.detailed, bool):
            raise TypeError("catalog entry detailed must be a boolean")
        _optional_text(self.source_object_id, "catalog entry source_object_id")
        if self.revision.resource_id != self.resource.id:
            raise ValueError("catalog entry revision belongs to another resource")
        if self.revision.revision != self.resource.current_revision:
            raise ValueError("catalog entry revision is not the current revision")
        if any(facet.resource_id != self.resource.id for facet in facets):
            raise ValueError("catalog entry facet belongs to another resource")
        if tuple(sorted(facet.revision for facet in facets)) != (
            self.revision.facet_revisions
        ):
            raise ValueError("catalog entry facets do not match its revision")
        if facets and not self.detailed:
            raise ValueError("an inventory-only catalog entry cannot carry facets")
        object.__setattr__(self, "facets", facets)


class CatalogTier(str, Enum):
    INVENTORY = "inventory"
    DETAIL = "detail"


@dataclass(frozen=True, slots=True)
class ResourceBatch:
    """One tier of one discovery pass over a single source."""

    tier: CatalogTier
    entries: tuple[CatalogEntry, ...]
    relationships: tuple[CatalogRelationship, ...] = ()
    truncated: bool = False
    source_revision: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.tier, CatalogTier):
            raise TypeError("resource batch tier must be a CatalogTier")
        entries = _record_tuple(self.entries, CatalogEntry, "resource batch entries")
        relationships = _record_tuple(
            self.relationships, CatalogRelationship, "resource batch relationships"
        )
        if not isinstance(self.truncated, bool):
            raise TypeError("resource batch truncated must be a boolean")
        _optional_text(self.source_revision, "batch source_revision", maximum=1_024)
        if len({entry.resource.id for entry in entries}) != len(entries):
            raise ValueError("resource batch has duplicate resource ids")
        if len({(e.resource.agent_id, e.resource.source_id) for e in entries}) > 1:
            raise ValueError("resource batch spans more than one agent or source")
        sources = {entry.resource.source_id for entry in entries} | {
            relationship.source_id for relationship in relationships
        }
        if len(sources) > 1:
            raise ValueError("resource batch spans more than one source")
        if self.tier is CatalogTier.INVENTORY:
            if any(entry.detailed for entry in entries):
                raise ValueError("an inventory batch cannot carry detailed entries")
            if relationships:
                raise ValueError("an inventory batch cannot carry relationships")
        elif any(not entry.detailed for entry in entries):
            raise ValueError("a detail batch can carry only detailed entries")
        object.__setattr__(self, "entries", entries)
        object.__setattr__(self, "relationships", relationships)


@dataclass(frozen=True, slots=True)
class CatalogSourceState:
    agent_id: str
    source_id: str
    current_sync_id: str
    probe_tokens: Mapping[str, str] = field(default_factory=dict)
    probe_cursor: str | None = None
    last_probe_at: datetime | None = None
    last_change_at: datetime | None = None
    last_full_check_at: datetime | None = None
    last_missed: int | None = None
    last_error_code: str | None = None
    keep_current: bool = True

    def __post_init__(self) -> None:
        _required_text(self.agent_id, "source state agent_id")
        _required_text(self.source_id, "source state source_id")
        _required_text(self.current_sync_id, "source state current_sync_id")
        if not isinstance(self.probe_tokens, Mapping):
            raise TypeError("source state probe_tokens must be a mapping")
        for key, value in self.probe_tokens.items():
            _required_text(key, "source state probe token name", maximum=256)
            _required_text(value, "source state probe token", maximum=1_024)
        _optional_text(self.probe_cursor, "source state probe_cursor", maximum=1_024)
        for moment, name in (
            (self.last_probe_at, "last_probe_at"),
            (self.last_change_at, "last_change_at"),
            (self.last_full_check_at, "last_full_check_at"),
        ):
            if moment is not None:
                _aware(moment, f"source state {name}")
        if self.last_missed is not None:
            _non_negative_int(self.last_missed, "source state last_missed")
        _optional_text(
            self.last_error_code, "source state last_error_code", maximum=128
        )
        if not isinstance(self.keep_current, bool):
            raise TypeError("source state keep_current must be a boolean")
        object.__setattr__(
            self,
            "probe_tokens",
            MappingProxyType(dict(sorted(self.probe_tokens.items()))),
        )


class CatalogFreshness(str, Enum):
    CURRENT = "current"
    UPDATING = "updating"
    UNREACHABLE = "unreachable"
    PAUSED = "paused"
    NOT_CHECKED = "not_checked"


@dataclass(frozen=True, slots=True)
class CatalogStatus:
    """How current one source's catalog is; derived from stored state, never stored."""

    source_id: str
    state: CatalogFreshness
    keep_current: bool
    checked_at: datetime | None
    changed_at: datetime | None
    full_check_at: datetime | None
    resources: int
    described: int
    inventory_truncated: bool
    error_code: str | None = None

    def __post_init__(self) -> None:
        _required_text(self.source_id, "catalog status source_id")
        if not isinstance(self.state, CatalogFreshness):
            raise TypeError("catalog status state must be a CatalogFreshness")
        for flag, name in (
            (self.keep_current, "keep_current"),
            (self.inventory_truncated, "inventory_truncated"),
        ):
            if not isinstance(flag, bool):
                raise TypeError(f"catalog status {name} must be a boolean")
        for moment, name in (
            (self.checked_at, "checked_at"),
            (self.changed_at, "changed_at"),
            (self.full_check_at, "full_check_at"),
        ):
            if moment is not None:
                _aware(moment, f"catalog status {name}")
        _non_negative_int(self.resources, "catalog status resources")
        _non_negative_int(self.described, "catalog status described")
        if self.described > self.resources:
            raise ValueError("catalog status described exceeds resources")
        _optional_text(self.error_code, "catalog status error_code", maximum=128)


class CatalogChangeKind(str, Enum):
    ADDED = "added"
    CHANGED = "changed"
    REMOVED = "removed"


CATALOG_CHANGE_MAX_COLUMNS = 4_096


@dataclass(frozen=True, slots=True)
class CatalogChangeSide:
    name: str
    kind: ResourceKind
    revision: str
    columns: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _required_text(self.name, "change side name")
        if not isinstance(self.kind, ResourceKind):
            raise TypeError("change side kind must be a ResourceKind")
        _require_hash(self.revision, "change side revision")
        columns = tuple(tuple(column) for column in self.columns)
        if len(columns) > CATALOG_CHANGE_MAX_COLUMNS:
            raise ValueError(
                f"change side exceeds {CATALOG_CHANGE_MAX_COLUMNS} columns"
            )
        for column in columns:
            if len(column) != 2:
                raise ValueError("change side columns must be name and type pairs")
            _required_text(column[0], "change side column name", maximum=256)
            _required_text(column[1], "change side column type", maximum=256)
        object.__setattr__(
            self, "columns", cast("tuple[tuple[str, str], ...]", columns)
        )


@dataclass(frozen=True, slots=True)
class CatalogChange:
    agent_id: str
    source_id: str
    sequence: int
    sync_id: str
    changed_at: datetime
    kind: CatalogChangeKind
    resource_id: str
    native_identity: str
    before: CatalogChangeSide | None
    after: CatalogChangeSide | None

    def __post_init__(self) -> None:
        _required_text(self.agent_id, "change agent_id")
        _required_text(self.source_id, "change source_id")
        _non_negative_int(self.sequence, "change sequence")
        _required_text(self.sync_id, "change sync_id")
        _aware(self.changed_at, "change changed_at")
        if not isinstance(self.kind, CatalogChangeKind):
            raise TypeError("change kind must be a CatalogChangeKind")
        _required_text(self.resource_id, "change resource_id")
        _required_text(self.native_identity, "change native_identity")
        for side in (self.before, self.after):
            if side is not None and not isinstance(side, CatalogChangeSide):
                raise TypeError("change sides must be CatalogChangeSide records")
        expected = {
            CatalogChangeKind.ADDED: (False, True),
            CatalogChangeKind.CHANGED: (True, True),
            CatalogChangeKind.REMOVED: (True, False),
        }[self.kind]
        if (self.before is not None, self.after is not None) != expected:
            raise ValueError("change sides do not match the change kind")


@dataclass(frozen=True, slots=True)
class SearchPosting:
    field_kind: str
    field_name: str
    value: str

    def __post_init__(self) -> None:
        _required_text(self.field_kind, "posting field_kind", maximum=64)
        _required_text(self.field_name, "posting field_name", maximum=2_048)
        _required_text(self.value, "posting value", maximum=2_048)


@dataclass(frozen=True, slots=True)
class CatalogSearchRow:
    resource_id: str
    source_id: str
    name: str
    native_identity: str
    kind: ResourceKind
    revision: str
    detailed: bool
    postings: tuple[SearchPosting, ...]

    def __post_init__(self) -> None:
        _required_text(self.resource_id, "search row resource_id")
        _required_text(self.source_id, "search row source_id")
        _required_text(self.name, "search row name")
        _required_text(self.native_identity, "search row native_identity")
        if not isinstance(self.kind, ResourceKind):
            raise TypeError("search row kind must be a ResourceKind")
        _require_hash(self.revision, "search row revision")
        if not isinstance(self.detailed, bool):
            raise TypeError("search row detailed must be a boolean")
        object.__setattr__(
            self,
            "postings",
            _record_tuple(self.postings, SearchPosting, "search row postings"),
        )


@dataclass(frozen=True, slots=True)
class CatalogCommitSummary:
    added: int
    changed: int
    removed: int

    def __post_init__(self) -> None:
        _non_negative_int(self.added, "commit summary added")
        _non_negative_int(self.changed, "commit summary changed")
        _non_negative_int(self.removed, "commit summary removed")


@dataclass(frozen=True, slots=True)
class CatalogSchemaRequest:
    """Bounded selection criteria for one current structural schema projection."""

    agent_id: str
    query: str | None = None
    resource_ids: tuple[str, ...] = ()
    source_id: str | None = None
    limit: int = CATALOG_TOOL_DEFAULT_LIMIT
    include_relationships: bool = True
    max_join_depth: int = CATALOG_SCHEMA_DEFAULT_JOIN_DEPTH
    relationship_limit: int = CATALOG_SCHEMA_MAX_RELATIONSHIPS

    def __post_init__(self) -> None:
        _required_text(self.agent_id, "catalog schema agent_id")
        if self.query is not None:
            if not isinstance(self.query, str):
                raise TypeError("catalog schema query must be a string")
            if not self.query.strip():
                raise ValueError("catalog schema query must be non-empty")
            if len(self.query) > CATALOG_TOOL_QUERY_MAX_CHARACTERS:
                raise ValueError(
                    "catalog schema query exceeds "
                    f"{CATALOG_TOOL_QUERY_MAX_CHARACTERS} characters"
                )
        resource_ids = _text_tuple(
            self.resource_ids,
            "catalog schema resource_ids",
            maximum_items=CATALOG_SCHEMA_MAX_RESOURCE_IDS,
            maximum_characters=CATALOG_RESOURCE_ID_MAX_CHARACTERS,
        )
        _optional_text(
            self.source_id,
            "catalog schema source_id",
            maximum=CATALOG_SOURCE_ID_MAX_CHARACTERS,
        )
        if self.query is None and not resource_ids:
            raise ValueError(
                "catalog schema requires a non-empty query or explicit resource IDs"
            )
        if (
            not isinstance(self.limit, int)
            or isinstance(self.limit, bool)
            or not 1 <= self.limit <= CATALOG_MAX_LIMIT
        ):
            raise ValueError(
                f"catalog schema limit must be from 1 through {CATALOG_MAX_LIMIT}"
            )
        if not isinstance(self.include_relationships, bool):
            raise TypeError("catalog schema include_relationships must be a boolean")
        if (
            not isinstance(self.relationship_limit, int)
            or isinstance(self.relationship_limit, bool)
            or not 1 <= self.relationship_limit <= CATALOG_SCHEMA_MAX_RELATIONSHIPS
        ):
            raise ValueError(
                "catalog schema relationship_limit must be from 1 through "
                f"{CATALOG_SCHEMA_MAX_RELATIONSHIPS}"
            )
        if (
            not isinstance(self.max_join_depth, int)
            or isinstance(self.max_join_depth, bool)
            or not 1 <= self.max_join_depth <= CATALOG_TRAVERSAL_MAX_DEPTH
        ):
            raise ValueError(
                "catalog schema max_join_depth must be from 1 through "
                f"{CATALOG_TRAVERSAL_MAX_DEPTH}"
            )
        object.__setattr__(self, "resource_ids", resource_ids)


@dataclass(frozen=True, slots=True)
class CatalogSearchRequest:
    agent_id: str
    query: str
    source_ids: tuple[str, ...] = ()
    resource_kinds: tuple[ResourceKind, ...] = ()
    limit: int = CATALOG_SEARCH_REQUEST_DEFAULT_LIMIT
    cursor: str | None = None
    run_id: str | None = None

    def __post_init__(self) -> None:
        _required_text(self.agent_id, "catalog search agent_id")
        _optional_text(self.cursor, "catalog search cursor", maximum=80)
        _optional_text(self.run_id, "catalog search run_id", maximum=256)
        if not isinstance(self.query, str):
            raise TypeError("catalog search query must be a string")
        if not self.query.strip():
            raise ValueError("catalog search query must be non-empty")
        if len(self.query) > CATALOG_SEARCH_REQUEST_MAX_QUERY_CHARACTERS:
            raise ValueError(
                "catalog search query exceeds "
                f"{CATALOG_SEARCH_REQUEST_MAX_QUERY_CHARACTERS} characters"
            )
        sources = _text_tuple(
            self.source_ids,
            "catalog search source_ids",
            maximum_items=64,
        )
        if isinstance(self.resource_kinds, (str, bytes)):
            raise TypeError("catalog search resource_kinds must be a sequence")
        kinds = tuple(self.resource_kinds)
        if any(not isinstance(kind, ResourceKind) for kind in kinds):
            raise TypeError("catalog search resource_kinds must contain ResourceKind")
        if len(kinds) != len(set(kinds)):
            raise ValueError("catalog search resource_kinds cannot contain duplicates")
        if len(kinds) > len(ResourceKind):
            raise ValueError("catalog search has too many resource kinds")
        if (
            not isinstance(self.limit, int)
            or isinstance(self.limit, bool)
            or not 1 <= self.limit <= CATALOG_MAX_LIMIT
        ):
            raise ValueError(
                f"catalog search limit must be from 1 through {CATALOG_MAX_LIMIT}"
            )
        object.__setattr__(self, "source_ids", sources)
        object.__setattr__(self, "resource_kinds", kinds)


@dataclass(frozen=True, slots=True)
class CatalogSearchHit:
    resource_id: str
    source_id: str
    kind: ResourceKind
    name: str
    revision: str
    sensitivity: Sensitivity
    score: float
    matched_fields: tuple[str, ...] = ()
    match_reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _required_text(self.resource_id, "catalog search hit resource_id")
        _required_text(self.source_id, "catalog search hit source_id")
        if not isinstance(self.kind, ResourceKind):
            raise TypeError("catalog search hit kind must be ResourceKind")
        _required_text(self.name, "catalog search hit name")
        _require_hash(self.revision, "catalog search hit revision")
        if not isinstance(self.sensitivity, Sensitivity):
            raise TypeError("catalog search hit sensitivity must be Sensitivity")
        _bounded_float(
            self.score,
            "catalog search hit score",
            minimum=0.0,
            maximum=1_000_000.0,
        )
        matched_fields = _text_tuple(
            self.matched_fields,
            "catalog search hit matched_fields",
            maximum_items=32,
        )
        match_reasons = _text_tuple(
            self.match_reasons,
            "catalog search hit match_reasons",
            maximum_items=32,
        )
        object.__setattr__(self, "score", float(self.score))
        object.__setattr__(self, "matched_fields", matched_fields)
        object.__setattr__(self, "match_reasons", match_reasons)


@dataclass(frozen=True, slots=True)
class CatalogSearchResult:
    request: CatalogSearchRequest
    hits: tuple[CatalogSearchHit, ...]
    total_matches: int
    returned_count: int
    truncated: bool
    total_candidates: int
    position: int = 0
    next_cursor: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.request, CatalogSearchRequest):
            raise TypeError(
                "catalog search result request must be CatalogSearchRequest"
            )
        hits = _record_tuple(self.hits, CatalogSearchHit, "catalog search hits")
        _non_negative_int(self.total_matches, "catalog search total_matches")
        _non_negative_int(self.returned_count, "catalog search returned_count")
        _non_negative_int(self.total_candidates, "catalog search total_candidates")
        _non_negative_int(self.position, "catalog search position")
        _optional_text(self.next_cursor, "catalog search next cursor", maximum=80)
        if not isinstance(self.truncated, bool):
            raise TypeError("catalog search truncated must be a boolean")
        if len(hits) > self.request.limit:
            raise ValueError("catalog search result exceeds request limit")
        if self.total_candidates < max(self.total_matches, self.position + len(hits)):
            raise ValueError(
                "catalog candidate count cannot be below matches or page bounds"
            )
        if self.returned_count != len(hits):
            raise ValueError("catalog search returned_count disagrees with hit count")
        if self.truncated != (
            self.total_candidates > self.position + self.returned_count
        ):
            raise ValueError(
                "catalog search truncated disagrees with remaining candidates"
            )
        if self.truncated != (self.next_cursor is not None):
            raise ValueError(
                "catalog search continuation must cover remaining candidates"
            )
        resource_ids = [hit.resource_id for hit in hits]
        if len(resource_ids) != len(set(resource_ids)):
            raise ValueError("catalog search hits cannot repeat a resource")
        if self.request.source_ids and any(
            hit.source_id not in self.request.source_ids for hit in hits
        ):
            raise ValueError("catalog search hit is outside requested source scope")
        if self.request.resource_kinds and any(
            hit.kind not in self.request.resource_kinds for hit in hits
        ):
            raise ValueError("catalog search hit is outside requested kind scope")
        object.__setattr__(self, "hits", hits)


@dataclass(frozen=True, slots=True)
class CatalogTraversalRequest:
    agent_id: str
    from_resource_ids: tuple[str, ...]
    to_resource_ids: tuple[str, ...]
    relationship_kinds: tuple[RelationshipKind, ...] = ()
    max_depth: int = CATALOG_TRAVERSAL_DEFAULT_DEPTH
    max_paths: int = CATALOG_TRAVERSAL_DEFAULT_PATHS
    max_nodes: int = CATALOG_TRAVERSAL_DEFAULT_NODES
    max_edges: int = CATALOG_TRAVERSAL_DEFAULT_EDGES

    def __post_init__(self) -> None:
        _required_text(self.agent_id, "catalog traversal agent_id")
        from_ids = _text_tuple(
            self.from_resource_ids,
            "catalog traversal from_resource_ids",
            maximum_items=CATALOG_TRAVERSAL_MAX_RESOURCE_IDS,
            maximum_characters=CATALOG_RESOURCE_ID_MAX_CHARACTERS,
            allow_empty=False,
        )
        to_ids = _text_tuple(
            self.to_resource_ids,
            "catalog traversal to_resource_ids",
            maximum_items=CATALOG_TRAVERSAL_MAX_RESOURCE_IDS,
            maximum_characters=CATALOG_RESOURCE_ID_MAX_CHARACTERS,
            allow_empty=False,
        )
        if isinstance(self.relationship_kinds, (str, bytes)):
            raise TypeError("catalog traversal relationship_kinds must be a sequence")
        kinds = tuple(self.relationship_kinds)
        if any(not isinstance(kind, RelationshipKind) for kind in kinds):
            raise TypeError(
                "catalog traversal relationship_kinds must contain RelationshipKind"
            )
        if len(kinds) != len(set(kinds)):
            raise ValueError("catalog traversal relationship kinds cannot repeat")
        for value, name, maximum in (
            (self.max_depth, "max_depth", CATALOG_TRAVERSAL_MAX_DEPTH),
            (self.max_paths, "max_paths", CATALOG_TRAVERSAL_MAX_PATHS),
            (self.max_nodes, "max_nodes", CATALOG_TRAVERSAL_MAX_NODES),
            (self.max_edges, "max_edges", CATALOG_TRAVERSAL_MAX_EDGES),
        ):
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or not 1 <= value <= maximum
            ):
                raise ValueError(
                    f"catalog traversal {name} must be from 1 through {maximum}"
                )
        object.__setattr__(self, "from_resource_ids", from_ids)
        object.__setattr__(self, "to_resource_ids", to_ids)
        object.__setattr__(self, "relationship_kinds", kinds)


@dataclass(frozen=True, slots=True)
class CatalogPathStep:
    relationship_id: str
    from_resource_id: str
    to_resource_id: str
    direction: RelationshipDirection

    def __post_init__(self) -> None:
        _required_text(self.relationship_id, "catalog path relationship_id")
        _required_text(self.from_resource_id, "catalog path from_resource_id")
        _required_text(self.to_resource_id, "catalog path to_resource_id")
        if not isinstance(self.direction, RelationshipDirection):
            raise TypeError("catalog path direction must be RelationshipDirection")


@dataclass(frozen=True, slots=True)
class CatalogPath:
    resource_ids: tuple[str, ...]
    steps: tuple[CatalogPathStep, ...]

    def __post_init__(self) -> None:
        resource_ids = _text_tuple(
            self.resource_ids,
            "catalog path resource_ids",
            maximum_items=7,
            allow_empty=False,
            unique=False,
        )
        steps = _record_tuple(self.steps, CatalogPathStep, "catalog path steps")
        if len(resource_ids) != len(steps) + 1:
            raise ValueError("catalog path resources must bracket every step")
        if len(resource_ids) != len(set(resource_ids)):
            raise ValueError("catalog path cannot contain a resource cycle")
        for index, step in enumerate(steps):
            if step.from_resource_id != resource_ids[index]:
                raise ValueError("catalog path step source does not match path order")
            if step.to_resource_id != resource_ids[index + 1]:
                raise ValueError("catalog path step target does not match path order")
        relationship_ids = [step.relationship_id for step in steps]
        if len(relationship_ids) != len(set(relationship_ids)):
            raise ValueError("catalog path cannot repeat a relationship")
        object.__setattr__(self, "resource_ids", resource_ids)
        object.__setattr__(self, "steps", steps)


@dataclass(frozen=True, slots=True)
class CatalogTraversalResult:
    request: CatalogTraversalRequest
    paths: tuple[CatalogPath, ...]
    reachable: bool
    visited_nodes: int
    visited_edges: int
    truncated: bool
    truncation_reason: CatalogTraversalTruncationReason | None

    def __post_init__(self) -> None:
        if not isinstance(self.request, CatalogTraversalRequest):
            raise TypeError(
                "catalog traversal result request must be CatalogTraversalRequest"
            )
        paths = _record_tuple(self.paths, CatalogPath, "catalog traversal paths")
        if not isinstance(self.reachable, bool):
            raise TypeError("catalog traversal reachable must be a boolean")
        if not isinstance(self.truncated, bool):
            raise TypeError("catalog traversal truncated must be a boolean")
        if self.truncation_reason is not None and not isinstance(
            self.truncation_reason,
            CatalogTraversalTruncationReason,
        ):
            raise TypeError(
                "catalog traversal truncation_reason must be a "
                "CatalogTraversalTruncationReason"
            )
        _non_negative_int(self.visited_nodes, "catalog traversal visited_nodes")
        _non_negative_int(self.visited_edges, "catalog traversal visited_edges")
        if len(paths) > self.request.max_paths:
            raise ValueError("catalog traversal result exceeds max_paths")
        if any(len(path.steps) > self.request.max_depth for path in paths):
            raise ValueError("catalog traversal path exceeds max_depth")
        if self.visited_nodes > self.request.max_nodes:
            raise ValueError("catalog traversal result exceeds max_nodes")
        if self.visited_edges > self.request.max_edges:
            raise ValueError("catalog traversal result exceeds max_edges")
        if self.reachable != bool(paths):
            raise ValueError("catalog traversal reachable disagrees with paths")
        if self.truncated != (self.truncation_reason is not None):
            raise ValueError(
                "catalog traversal truncated disagrees with truncation_reason"
            )
        object.__setattr__(self, "paths", paths)


__all__ = [
    "CatalogFacet",
    "CatalogFreshness",
    "CatalogLink",
    "CatalogLinkStaleReason",
    "CatalogLinkStatus",
    "CatalogPath",
    "CatalogPathStep",
    "CatalogRelationship",
    "CatalogResource",
    "CatalogResourceRevision",
    "CatalogSchemaRequest",
    "CatalogSearchHit",
    "CatalogSearchRequest",
    "CatalogSearchResult",
    "CatalogStatus",
    "CatalogSync",
    "CatalogSyncStatus",
    "CatalogTraversalRequest",
    "CatalogTraversalResult",
    "CatalogTraversalTruncationReason",
    "FacetKind",
    "FileFacet",
    "RelationshipDirection",
    "RelationshipFieldPair",
    "RelationshipKind",
    "RelationshipProvenance",
    "ResourceKind",
    "Sensitivity",
    "SourceCatalogSnapshot",
    "TabularColumn",
    "TabularFacet",
    "TabularIndex",
    "catalog_facet_revision",
    "catalog_link_id",
    "catalog_relationship_id",
    "catalog_resource_id",
    "catalog_resource_revision",
]
