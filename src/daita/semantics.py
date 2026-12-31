"""Define, validate, render, recall, and expose business-semantic annotations."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
from hashlib import sha256
from html import escape
from typing import Protocol, cast

from ._json import FrozenJsonObject, canonical_json
from .capabilities import (
    AccessMode,
    Capability,
    CapabilityDeclarations,
    CapabilityInputError,
    Executor,
    OperationalEffect,
    RecoveryKind,
    SideEffectExecutor,
    ToolboxId,
    ToolExecution,
    ToolLoadMode,
    ToolOutput,
    ToolPresentation,
    ToolRecovery,
    ToolTextTrust,
    ToolView,
    resource_id_schema,
    source_id_schema,
)
from .capability_runtime import CapabilityFailure, SideEffectPlan
from .catalog.protocols import CatalogStoreError
from .llm.models import MessageRole, ModelSensitivity, ToolCall, ToolResultBlock
from .loop.models import RunInput, Transcript
from .loop.session import RunSession
from .run_modes import RunOrigin
from .scope import resolve_effective_source_scope
from .storage.sqlite_records import SourcePermissionStateError

SEMANTIC_MAX_ANNOTATIONS = 256
SEMANTIC_STATEMENT_MAX_CHARACTERS = 1_200
SEMANTIC_STATEMENT_MAX_UTF8_BYTES = 4_800
SEMANTIC_MAX_RESOURCES = 8
SEMANTIC_MAX_FIELDS = 32
SEMANTIC_MAX_EVIDENCE = 16
SEMANTIC_MAX_REVISION_BINDINGS = 8
SEMANTIC_RECALL_MAX_ANNOTATIONS = 24
SEMANTIC_RECALL_MAX_UTF8_BYTES = 8_000
SEMANTIC_MAINTENANCE_MAX_NOTICES = 12

_IDENTIFIER_MAX_CHARACTERS = 128
_IDENTIFIER_MAX_UTF8_BYTES = 512
_FIELD_NAME_MAX_CHARACTERS = 256
_FIELD_NAME_MAX_UTF8_BYTES = 1_024
_EVIDENCE_NOTE_MAX_CHARACTERS = 256
_EVIDENCE_NOTE_MAX_UTF8_BYTES = 1_024
_SEMANTIC_LIST_MAX_ITEMS = 50
_SEMANTIC_RENDER_MAX_CHARACTERS = 20_000
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")

SEMANTIC_LIST_CAPABILITY_ID = "semantic.list"
SEMANTIC_LIST_EXECUTOR_ID = "semantic.list.executor"
SEMANTIC_LIST_OUTPUT_KIND = "semantic.annotation_list"

SEMANTIC_VIEW_CAPABILITY_ID = "semantic.view"
SEMANTIC_VIEW_EXECUTOR_ID = "semantic.view.executor"
SEMANTIC_VIEW_OUTPUT_KIND = "semantic.annotation"
SEMANTIC_VIEW_TOOL_NAME = "semantic_view"

SEMANTIC_SAVE_CAPABILITY_ID = "semantic.save"
SEMANTIC_SAVE_EXECUTOR_ID = "semantic.save.executor"
SEMANTIC_SAVE_OUTPUT_KIND = "semantic.saved"
SEMANTIC_SAVE_TOOL_NAME = "semantic_save"

SEMANTIC_DELETE_CAPABILITY_ID = "semantic.delete"
SEMANTIC_DELETE_EXECUTOR_ID = "semantic.delete.executor"
SEMANTIC_DELETE_OUTPUT_KIND = "semantic.deleted"

# semantic_view lists when no id is given and views one annotation otherwise;
# semantic_save routes action=save (default) to semantic.save and
# action=delete to semantic.delete, each with its own approval.
SEMANTIC_VIEW_DESCRIPTION = (
    "Without id, list annotations (filter by source, table, kind, "
    "limit); list before creating a duplicate. With id, load one annotation and "
    "current_sha256 before replacing, superseding, deleting or revalidating it. "
    "maintenance.state says whether its statement is current meaning; stale, "
    "conflicting, duplicate and superseded content is review-only."
)
SEMANTIC_SAVE_ACTION_ARGUMENT = "action"
SEMANTIC_SAVE_DESCRIPTION = (
    "Create, replace or supersede one resource-scoped business definition from "
    "user assertions or validated tool results. A new one saves at once when its "
    "evidence is user_assertion with note = the person's exact words in this "
    "message; else an approval card asks. tool_result evidence names an earlier "
    "step's result_ref. Global definitions belong in "
    "MEMORY.md. Needs current catalog table names and fields; Daita binds their "
    "revisions. To replace, supersede or action=delete, semantic_view the "
    "annotation earlier in this run; Daita binds that version."
)
SEMANTIC_DOMAIN_OWNER_ID = "semantics"

_CONFIRMED_BY = "local-user"
_UNCATALOGED_TABLE = (
    "The catalog has no entry for this table yet, so a semantic note cannot bind "
    "to it. Reads of the table are unaffected."
)


class SemanticValidationError(ValueError):
    """A semantic record or mutation violates the bounded contract."""


class SemanticNotFoundError(KeyError):
    """One semantic annotation is absent from the selected agent."""


class SemanticDigestMismatchError(SemanticValidationError):
    """A digest-protected semantic mutation did not match current state."""


class SemanticKind(str, Enum):
    GLOSSARY = "glossary"
    METRIC_DEFINITION = "metric_definition"
    GRAIN = "grain"
    TIME_SEMANTICS = "time_semantics"
    CODE_MAPPING = "code_mapping"
    EXCLUSION_RULE = "exclusion_rule"
    JOIN_HINT = "join_hint"
    BUSINESS_OWNER = "business_owner"
    QUALITY_EXPECTATION = "quality_expectation"


class SemanticEvidenceKind(str, Enum):
    USER_ASSERTION = "user_assertion"
    USER_CONFIRMATION = "user_confirmation"
    TOOL_RESULT = "tool_result"


class SemanticAnnotationState(str, Enum):
    ACTIVE = "active"
    STALE = "stale"
    CONFLICTING = "conflicting"
    DUPLICATE = "duplicate"
    SUPERSEDED = "superseded"


def _identifier(value: str, field_name: str) -> None:
    if (
        not isinstance(value, str)
        or _IDENTIFIER.fullmatch(value) is None
        or len(value.encode("utf-8")) > _IDENTIFIER_MAX_UTF8_BYTES
    ):
        raise SemanticValidationError(
            f"{field_name} must be a bounded portable identifier"
        )


def _bounded_text(
    value: str,
    field_name: str,
    *,
    max_characters: int,
    max_utf8_bytes: int,
    allow_newlines: bool = False,
) -> None:
    if not isinstance(value, str) or not value.strip():
        raise SemanticValidationError(f"{field_name} must be non-empty text")
    if len(value) > max_characters:
        raise SemanticValidationError(
            f"{field_name} exceeds the {max_characters} character limit"
        )
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError:
        raise SemanticValidationError(
            f"{field_name} must be strict UTF-8 text"
        ) from None
    if len(encoded) > max_utf8_bytes:
        raise SemanticValidationError(
            f"{field_name} exceeds the {max_utf8_bytes} UTF-8 byte limit"
        )
    forbidden = {
        character
        for character in value
        if ord(character) < 32
        and character not in ({"\n", "\t"} if allow_newlines else set())
    }
    if forbidden or "\x7f" in value:
        raise SemanticValidationError(f"{field_name} contains control characters")


def _aware(value: datetime, field_name: str) -> None:
    if (
        not isinstance(value, datetime)
        or value.tzinfo is None
        or value.utcoffset() is None
    ):
        raise SemanticValidationError(f"{field_name} must be timezone-aware")


@dataclass(frozen=True, slots=True, order=True)
class SemanticFieldReference:
    resource_id: str
    field_name: str

    def __post_init__(self) -> None:
        _identifier(self.resource_id, "semantic field resource_id")
        _bounded_text(
            self.field_name,
            "semantic field_name",
            max_characters=_FIELD_NAME_MAX_CHARACTERS,
            max_utf8_bytes=_FIELD_NAME_MAX_UTF8_BYTES,
        )


def _field_types(
    value: tuple[tuple[str, str], ...], label: str
) -> tuple[tuple[str, str], ...]:
    pairs = tuple(sorted((name, native) for name, native in value))
    if len({name for name, _ in pairs}) != len(pairs):
        raise SemanticValidationError(f"{label} cannot repeat a field")
    for name, native in pairs:
        _bounded_text(
            name,
            f"{label} field_name",
            max_characters=_FIELD_NAME_MAX_CHARACTERS,
            max_utf8_bytes=_FIELD_NAME_MAX_UTF8_BYTES,
        )
        _bounded_text(
            native,
            f"{label} type",
            max_characters=_FIELD_NAME_MAX_CHARACTERS,
            max_utf8_bytes=_FIELD_NAME_MAX_UTF8_BYTES,
        )
    return pairs


@dataclass(frozen=True, slots=True)
class ResourceRevisionBinding:
    """The catalog revision a note was saved against.

    ``field_types`` holds (field name, native type) for each field of the
    resource the note names. ``None`` is an older binding with no saved types;
    ``()`` is a binding whose note names no field on this resource.
    """

    resource_id: str
    revision: str
    field_types: tuple[tuple[str, str], ...] | None = None

    def __post_init__(self) -> None:
        _identifier(self.resource_id, "semantic revision resource_id")
        _bounded_text(
            self.revision,
            "semantic revision",
            max_characters=_IDENTIFIER_MAX_CHARACTERS,
            max_utf8_bytes=_IDENTIFIER_MAX_UTF8_BYTES,
        )
        if self.field_types is not None:
            object.__setattr__(
                self,
                "field_types",
                _field_types(self.field_types, "semantic revision field_types"),
            )


@dataclass(frozen=True, slots=True)
class SemanticEvidence:
    kind: SemanticEvidenceKind
    run_id: str
    message_position: int | None = None
    tool_call_id: str | None = None
    note: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, SemanticEvidenceKind):
            raise TypeError("semantic evidence kind must be SemanticEvidenceKind")
        _identifier(self.run_id, "semantic evidence run_id")
        if (
            not isinstance(self.message_position, int)
            or isinstance(self.message_position, bool)
            or self.message_position < 0
        ):
            raise SemanticValidationError(
                "semantic evidence message_position must be non-negative"
            )
        if self.kind is SemanticEvidenceKind.TOOL_RESULT:
            if self.tool_call_id is None:
                raise SemanticValidationError(
                    "tool_result evidence requires tool_call_id"
                )
            _identifier(self.tool_call_id, "semantic evidence tool_call_id")
        elif self.tool_call_id is not None:
            raise SemanticValidationError("user evidence cannot include a tool_call_id")
        if self.note is not None:
            _bounded_text(
                self.note,
                "semantic evidence note",
                max_characters=_EVIDENCE_NOTE_MAX_CHARACTERS,
                max_utf8_bytes=_EVIDENCE_NOTE_MAX_UTF8_BYTES,
                allow_newlines=True,
            )


@dataclass(frozen=True, slots=True)
class SemanticSubject:
    source_ids: tuple[str, ...]
    resource_ids: tuple[str, ...]
    fields: tuple[SemanticFieldReference, ...] = ()

    def __post_init__(self) -> None:
        source_ids = tuple(sorted(self.source_ids))
        resource_ids = tuple(sorted(self.resource_ids))
        fields = tuple(sorted(self.fields))
        if not source_ids or not resource_ids:
            raise SemanticValidationError(
                "semantic subjects require current source and resource scope; "
                "global definitions belong in MEMORY.md"
            )
        if len(source_ids) > SEMANTIC_MAX_RESOURCES:
            raise SemanticValidationError(
                f"semantic subject exceeds {SEMANTIC_MAX_RESOURCES} sources"
            )
        if len(resource_ids) > SEMANTIC_MAX_RESOURCES:
            raise SemanticValidationError(
                f"semantic subject exceeds {SEMANTIC_MAX_RESOURCES} resources"
            )
        if len(fields) > SEMANTIC_MAX_FIELDS:
            raise SemanticValidationError(
                f"semantic subject exceeds {SEMANTIC_MAX_FIELDS} fields"
            )
        for values, field_name in (
            (source_ids, "semantic subject source_id"),
            (resource_ids, "semantic subject resource_id"),
        ):
            if len(values) != len(set(values)):
                raise SemanticValidationError(
                    f"{field_name}s cannot contain duplicates"
                )
            for value in values:
                _identifier(value, field_name)
        if len(fields) != len(set(fields)):
            raise SemanticValidationError(
                "semantic subject fields cannot contain duplicates"
            )
        if any(field.resource_id not in resource_ids for field in fields):
            raise SemanticValidationError(
                "semantic fields must belong to a subject resource"
            )
        object.__setattr__(self, "source_ids", source_ids)
        object.__setattr__(self, "resource_ids", resource_ids)
        object.__setattr__(self, "fields", fields)


@dataclass(frozen=True, slots=True)
class SemanticAnnotation:
    id: str
    agent_id: str
    subject: SemanticSubject
    kind: SemanticKind
    statement: str
    evidence: tuple[SemanticEvidence, ...]
    catalog_revisions: tuple[ResourceRevisionBinding, ...]
    created_at: datetime
    confirmed_at: datetime
    confirmed_by: str = _CONFIRMED_BY
    supersedes_id: str | None = None
    sensitivity: ModelSensitivity = ModelSensitivity.RESTRICTED

    def __post_init__(self) -> None:
        _identifier(self.id, "semantic annotation id")
        if not isinstance(self.sensitivity, ModelSensitivity):
            raise TypeError("semantic sensitivity must be ModelSensitivity")
        _identifier(self.agent_id, "semantic annotation agent_id")
        if not isinstance(self.subject, SemanticSubject):
            raise TypeError("semantic annotation subject must be SemanticSubject")
        if not isinstance(self.kind, SemanticKind):
            raise TypeError("semantic annotation kind must be SemanticKind")
        _bounded_text(
            self.statement,
            "semantic statement",
            max_characters=SEMANTIC_STATEMENT_MAX_CHARACTERS,
            max_utf8_bytes=SEMANTIC_STATEMENT_MAX_UTF8_BYTES,
            allow_newlines=True,
        )
        evidence = tuple(
            sorted(
                self.evidence,
                key=lambda item: (
                    item.kind.value,
                    item.run_id,
                    item.message_position,
                    item.tool_call_id or "",
                    item.note or "",
                ),
            )
        )
        revisions = tuple(
            sorted(
                self.catalog_revisions,
                key=lambda item: (item.resource_id, item.revision),
            )
        )
        if not evidence or len(evidence) > SEMANTIC_MAX_EVIDENCE:
            raise SemanticValidationError(
                f"semantic annotations require 1 to {SEMANTIC_MAX_EVIDENCE} "
                "evidence references"
            )
        if len(evidence) != len(set(evidence)):
            raise SemanticValidationError("semantic evidence cannot contain duplicates")
        if (
            not revisions
            or len(revisions) > SEMANTIC_MAX_REVISION_BINDINGS
            or len(revisions) != len(set(revisions))
        ):
            raise SemanticValidationError(
                "semantic catalog revisions must be unique and bounded"
            )
        if tuple(item.resource_id for item in revisions) != self.subject.resource_ids:
            raise SemanticValidationError(
                "semantic annotations require exactly one revision per subject resource"
            )
        _aware(self.created_at, "semantic created_at")
        _aware(self.confirmed_at, "semantic confirmed_at")
        if self.confirmed_at < self.created_at:
            raise SemanticValidationError(
                "semantic confirmed_at cannot precede created_at"
            )
        if self.confirmed_by != _CONFIRMED_BY:
            raise SemanticValidationError('semantic confirmed_by must be "local-user"')
        if self.supersedes_id is not None:
            _identifier(self.supersedes_id, "semantic supersedes_id")
            if self.supersedes_id == self.id:
                raise SemanticValidationError(
                    "semantic annotation cannot supersede itself"
                )
        object.__setattr__(self, "evidence", evidence)
        object.__setattr__(self, "catalog_revisions", revisions)


@dataclass(frozen=True, slots=True)
class SemanticResourceFact:
    resource_id: str
    source_id: str
    revision: str
    field_names: tuple[str, ...] = ()
    field_types: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _identifier(self.resource_id, "semantic resource fact resource_id")
        _identifier(self.source_id, "semantic resource fact source_id")
        _bounded_text(
            self.revision,
            "semantic resource fact revision",
            max_characters=_IDENTIFIER_MAX_CHARACTERS,
            max_utf8_bytes=_IDENTIFIER_MAX_UTF8_BYTES,
        )
        fields = tuple(sorted(self.field_names))
        if len(fields) != len(set(fields)):
            raise SemanticValidationError(
                "semantic resource fact fields cannot contain duplicates"
            )
        for field_name in fields:
            _bounded_text(
                field_name,
                "semantic resource fact field_name",
                max_characters=_FIELD_NAME_MAX_CHARACTERS,
                max_utf8_bytes=_FIELD_NAME_MAX_UTF8_BYTES,
            )
        object.__setattr__(self, "field_names", fields)
        object.__setattr__(
            self,
            "field_types",
            _field_types(self.field_types, "semantic resource fact field_types"),
        )


@dataclass(frozen=True, slots=True)
class SemanticAnnotationView:
    annotation: SemanticAnnotation
    sha256: str
    state: SemanticAnnotationState
    stale_reasons: tuple[str, ...] = ()
    conflicting_ids: tuple[str, ...] = ()
    duplicate_ids: tuple[str, ...] = ()
    duplicate_of_id: str | None = None
    superseded_by_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.annotation, SemanticAnnotation):
            raise TypeError("semantic view annotation must be SemanticAnnotation")
        if _SHA256.fullmatch(self.sha256) is None:
            raise ValueError("semantic view sha256 must be lowercase SHA-256")
        if not isinstance(self.state, SemanticAnnotationState):
            raise TypeError("semantic view state must be SemanticAnnotationState")
        stale_reasons = tuple(sorted(self.stale_reasons))
        conflicting_ids = tuple(sorted(self.conflicting_ids))
        duplicate_ids = tuple(sorted(self.duplicate_ids))
        if self.annotation.id in duplicate_ids:
            raise ValueError("semantic view duplicate_ids cannot contain its own id")
        if (
            self.duplicate_of_id is not None
            and self.duplicate_of_id not in duplicate_ids
        ):
            raise ValueError(
                "semantic view duplicate_of_id must identify a duplicate peer"
            )
        object.__setattr__(self, "stale_reasons", stale_reasons)
        object.__setattr__(self, "conflicting_ids", conflicting_ids)
        object.__setattr__(self, "duplicate_ids", duplicate_ids)

    @property
    def usable_as_current_meaning(self) -> bool:
        """Whether ordinary recall may use this exact stored record."""

        return self.state is SemanticAnnotationState.ACTIVE

    @property
    def requires_revalidation(self) -> bool:
        """Whether current business meaning must be clarified or revalidated."""

        return self.state in {
            SemanticAnnotationState.STALE,
            SemanticAnnotationState.CONFLICTING,
        }


def semantic_annotation_to_mapping(
    annotation: SemanticAnnotation,
) -> dict[str, object]:
    return {
        "id": annotation.id,
        "agent_id": annotation.agent_id,
        "subject": {
            "source_ids": annotation.subject.source_ids,
            "resource_ids": annotation.subject.resource_ids,
            "fields": [
                {
                    "resource_id": field.resource_id,
                    "field_name": field.field_name,
                }
                for field in annotation.subject.fields
            ],
        },
        "kind": annotation.kind.value,
        "statement": annotation.statement,
        "evidence": [
            {
                "kind": item.kind.value,
                "run_id": item.run_id,
                "message_position": item.message_position,
                **(
                    {"tool_call_id": item.tool_call_id}
                    if item.tool_call_id is not None
                    else {}
                ),
                **({"note": item.note} if item.note is not None else {}),
            }
            for item in annotation.evidence
        ],
        "catalog_revisions": [
            {"resource_id": item.resource_id, "revision": item.revision}
            for item in annotation.catalog_revisions
        ],
        **(
            {"supersedes_id": annotation.supersedes_id}
            if annotation.supersedes_id is not None
            else {}
        ),
        "created_at": annotation.created_at.isoformat(),
        "confirmed_at": annotation.confirmed_at.isoformat(),
        "confirmed_by": annotation.confirmed_by,
        "sensitivity": annotation.sensitivity.value,
    }


def semantic_annotation_from_mapping(
    value: Mapping[str, object],
) -> SemanticAnnotation:
    try:
        raw_subject = value["subject"]
        raw_evidence = value["evidence"]
        raw_revisions = value["catalog_revisions"]
        if (
            not isinstance(raw_subject, Mapping)
            or not isinstance(raw_evidence, (tuple, list))
            or not isinstance(raw_revisions, (tuple, list))
        ):
            raise TypeError
        raw_fields = raw_subject.get("fields", ())
        source_ids = raw_subject["source_ids"]
        resource_ids = raw_subject["resource_ids"]
        if (
            not isinstance(raw_fields, (tuple, list))
            or not isinstance(source_ids, (tuple, list))
            or not isinstance(resource_ids, (tuple, list))
        ):
            raise TypeError
        fields = tuple(
            SemanticFieldReference(
                resource_id=_mapping_text(item, "resource_id"),
                field_name=_mapping_text(item, "field_name"),
            )
            for item in raw_fields
            if isinstance(item, Mapping)
        )
        if len(fields) != len(raw_fields):
            raise TypeError
        evidence = tuple(
            _evidence_from_mapping(item)
            for item in raw_evidence
            if isinstance(item, Mapping)
        )
        revisions = tuple(
            ResourceRevisionBinding(
                resource_id=_mapping_text(item, "resource_id"),
                revision=_mapping_text(item, "revision"),
                field_types=_mapping_field_types(item),
            )
            for item in raw_revisions
            if isinstance(item, Mapping)
        )
        if len(evidence) != len(raw_evidence) or len(revisions) != len(raw_revisions):
            raise TypeError
        supersedes_id = value.get("supersedes_id")
        if supersedes_id is not None and not isinstance(supersedes_id, str):
            raise TypeError
        return SemanticAnnotation(
            id=_mapping_text(value, "id"),
            agent_id=_mapping_text(value, "agent_id"),
            subject=SemanticSubject(
                source_ids=tuple(_text_sequence(source_ids)),
                resource_ids=tuple(_text_sequence(resource_ids)),
                fields=fields,
            ),
            kind=SemanticKind(_mapping_text(value, "kind")),
            statement=_mapping_text(value, "statement"),
            evidence=evidence,
            catalog_revisions=revisions,
            supersedes_id=supersedes_id,
            created_at=datetime.fromisoformat(_mapping_text(value, "created_at")),
            confirmed_at=datetime.fromisoformat(_mapping_text(value, "confirmed_at")),
            confirmed_by=_mapping_text(value, "confirmed_by"),
            sensitivity=ModelSensitivity(_mapping_text(value, "sensitivity")),
        )
    except (KeyError, TypeError, ValueError) as error:
        if isinstance(error, SemanticValidationError):
            raise
        raise SemanticValidationError("invalid semantic annotation mapping") from error


def _mapping_field_types(
    value: Mapping[str, object],
) -> tuple[tuple[str, str], ...] | None:
    raw = value.get("field_types")
    if raw is None:
        return None
    if not isinstance(raw, (tuple, list)):
        raise TypeError
    pairs: list[tuple[str, str]] = []
    for item in raw:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise TypeError
        name, native = item
        if not isinstance(name, str) or not isinstance(native, str):
            raise TypeError
        pairs.append((name, native))
    return tuple(pairs)


def _mapping_text(value: Mapping[str, object], name: str) -> str:
    selected = value[name]
    if not isinstance(selected, str):
        raise TypeError
    return selected


def _text_sequence(value: tuple[object, ...] | list[object]) -> tuple[str, ...]:
    if any(not isinstance(item, str) for item in value):
        raise TypeError
    return tuple(item for item in value if isinstance(item, str))


def _evidence_from_mapping(value: Mapping[str, object]) -> SemanticEvidence:
    message_position = value.get("message_position")
    if not isinstance(message_position, int) or isinstance(message_position, bool):
        raise TypeError
    tool_call_id = value.get("tool_call_id")
    note = value.get("note")
    if tool_call_id is not None and not isinstance(tool_call_id, str):
        raise TypeError
    if note is not None and not isinstance(note, str):
        raise TypeError
    return SemanticEvidence(
        kind=SemanticEvidenceKind(_mapping_text(value, "kind")),
        run_id=_mapping_text(value, "run_id"),
        message_position=message_position,
        tool_call_id=tool_call_id,
        note=note,
    )


def render_semantic_annotation(annotation: SemanticAnnotation) -> str:
    """Render one annotation as deterministic inspectable Markdown."""

    fields = (
        ", ".join(
            f"{item.resource_id}.{item.field_name}"
            for item in annotation.subject.fields
        )
        or "(resource scoped)"
    )
    revisions = ", ".join(
        f"{item.resource_id}@{item.revision}" for item in annotation.catalog_revisions
    )
    lines = [
        f"## {annotation.id}",
        "",
        f"- Kind: {annotation.kind.value}",
        f"- Sources: {', '.join(annotation.subject.source_ids)}",
        f"- Resources: {', '.join(annotation.subject.resource_ids)}",
        f"- Fields: {fields}",
        f"- Verified revisions: {revisions}",
        (
            f"- Confirmed: {annotation.confirmed_at.isoformat()} "
            f"by {annotation.confirmed_by}"
        ),
        *(
            [f"- Supersedes: {annotation.supersedes_id}"]
            if annotation.supersedes_id is not None
            else []
        ),
        "",
        annotation.statement,
        "",
        "Evidence:",
    ]
    for item in annotation.evidence:
        suffix = (
            f", tool call {item.tool_call_id}" if item.tool_call_id is not None else ""
        )
        note = f": {item.note}" if item.note is not None else ""
        lines.append(
            f"- {item.kind.value} in run {item.run_id}, "
            f"message {item.message_position}{suffix}{note}"
        )
    return "\n".join(lines) + "\n"


def semantic_annotation_sha256(annotation: SemanticAnnotation) -> str:
    return sha256(render_semantic_annotation(annotation).encode("utf-8")).hexdigest()


def semantic_duplicate_identity(annotation: SemanticAnnotation) -> str:
    """Return the deterministic identity of exact normalized semantic meaning."""

    if not isinstance(annotation, SemanticAnnotation):
        raise TypeError("annotation must be SemanticAnnotation")
    normalized = {
        "kind": annotation.kind.value,
        "scope": {
            "source_ids": annotation.subject.source_ids,
            "resource_ids": annotation.subject.resource_ids,
        },
        "subject": {
            "fields": tuple(
                (field.resource_id, field.field_name)
                for field in annotation.subject.fields
            ),
        },
        "statement": _normalized_statement(annotation.statement),
        "catalog_revisions": tuple(
            (binding.resource_id, binding.revision)
            for binding in annotation.catalog_revisions
            if binding.resource_id in annotation.subject.resource_ids
        ),
    }
    return sha256(canonical_json(normalized).encode("utf-8")).hexdigest()


def _normalized_statement(statement: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", statement).casefold().split())


def carry_renames(
    annotation: SemanticAnnotation,
    *,
    tables: Mapping[str, str],
    columns: Mapping[str, Mapping[str, str]],
    revisions: Mapping[str, tuple[str, str]],
) -> SemanticAnnotation:
    """Follow proven renames: old resource id to new, and old field to new.

    ``columns`` is keyed by the old resource id and applies simultaneously, so
    a swap works. Stored field types keep their types, so a rename that also
    retypes a field still reads as a type change. A binding's revision moves
    only when it saved field types; an older binding keeps the revision check.
    Returns the same object when nothing changes; a collision raises
    ``SemanticValidationError``.
    """

    def column(resource_id: str, name: str) -> str:
        return columns.get(resource_id, {}).get(name, name)

    subject = replace(
        annotation.subject,
        resource_ids=tuple(tables.get(i, i) for i in annotation.subject.resource_ids),
        fields=tuple(
            SemanticFieldReference(
                tables.get(f.resource_id, f.resource_id),
                column(f.resource_id, f.field_name),
            )
            for f in annotation.subject.fields
        ),
    )
    bindings = []
    for binding in annotation.catalog_revisions:
        old_revision, new_revision = revisions.get(binding.resource_id, ("", ""))
        types = binding.field_types
        revision = binding.revision
        if types is not None:
            types = tuple((column(binding.resource_id, n), t) for n, t in types)
            if revision == old_revision:
                revision = new_revision
        bindings.append(
            replace(
                binding,
                resource_id=tables.get(binding.resource_id, binding.resource_id),
                revision=revision,
                field_types=types,
            )
        )
    carried = replace(annotation, subject=subject, catalog_revisions=tuple(bindings))
    return annotation if carried == annotation else carried


def inspect_semantic_annotations(
    annotations: tuple[SemanticAnnotation, ...],
    resources: tuple[SemanticResourceFact, ...],
) -> tuple[SemanticAnnotationView, ...]:
    """Derive current staleness, supersession, and conflicts without mutation."""

    annotations = tuple(sorted(annotations, key=lambda item: item.id))
    if len(annotations) > SEMANTIC_MAX_ANNOTATIONS:
        raise SemanticValidationError(
            f"semantic annotation collection exceeds {SEMANTIC_MAX_ANNOTATIONS}"
        )
    facts = {item.resource_id: item for item in resources}
    stale_by_id: dict[str, tuple[str, ...]] = {}
    for annotation in annotations:
        bindings = {item.resource_id: item for item in annotation.catalog_revisions}
        reasons: set[str] = set()
        actual_sources: set[str] = set()
        for resource_id in annotation.subject.resource_ids:
            fact = facts.get(resource_id)
            if fact is None:
                reasons.add(f"missing_resource:{resource_id}")
                continue
            actual_sources.add(fact.source_id)
            binding = bindings[resource_id]
            if binding.field_types is None:
                if binding.revision != fact.revision:
                    reasons.add(f"revision_mismatch:{resource_id}")
                continue
            now_types = dict(fact.field_types)
            for name, native in binding.field_types:
                if name in now_types and now_types[name] != native:
                    reasons.add(f"field_type_changed:{resource_id}.{name}")
        if actual_sources and actual_sources != set(annotation.subject.source_ids):
            reasons.add("source_scope_mismatch")
        for field in annotation.subject.fields:
            fact = facts.get(field.resource_id)
            if fact is not None and field.field_name not in fact.field_names:
                reasons.add(f"missing_field:{field.resource_id}.{field.field_name}")
        stale_by_id[annotation.id] = tuple(sorted(reasons))

    current = {item.id: item for item in annotations if not stale_by_id[item.id]}
    superseded_by: dict[str, str] = {}
    for annotation in current.values():
        if annotation.supersedes_id in current:
            assert annotation.supersedes_id is not None
            prior = superseded_by.get(annotation.supersedes_id)
            if prior is None or annotation.id < prior:
                superseded_by[annotation.supersedes_id] = annotation.id

    effective = tuple(
        annotation
        for annotation in current.values()
        if annotation.id not in superseded_by
    )
    all_duplicate_groups: dict[str, list[SemanticAnnotation]] = {}
    for annotation in annotations:
        if annotation.id in superseded_by:
            continue
        all_duplicate_groups.setdefault(
            semantic_duplicate_identity(annotation), []
        ).append(annotation)
    duplicate_ids: dict[str, set[str]] = {}
    for group in all_duplicate_groups.values():
        if len(group) < 2:
            continue
        ids = {item.id for item in group}
        for annotation in group:
            duplicate_ids[annotation.id] = ids - {annotation.id}

    effective_duplicate_groups: dict[str, list[SemanticAnnotation]] = {}
    for annotation in effective:
        effective_duplicate_groups.setdefault(
            semantic_duplicate_identity(annotation), []
        ).append(annotation)
    duplicate_representative: dict[str, str] = {}
    for group in effective_duplicate_groups.values():
        if len(group) < 2:
            continue
        effective_ids = tuple(sorted(item.id for item in group))
        representative = effective_ids[0]
        for annotation_id in effective_ids:
            duplicate_representative[annotation_id] = representative

    representatives = tuple(
        annotation
        for annotation in effective
        if duplicate_representative.get(annotation.id, annotation.id) == annotation.id
    )
    representative_conflicts: dict[str, set[str]] = {}
    for index, left in enumerate(representatives):
        for right in representatives[index + 1 :]:
            if (
                left.kind is not right.kind
                or _normalized_statement(left.statement)
                == _normalized_statement(right.statement)
                or left.subject != right.subject
            ):
                continue
            representative_conflicts.setdefault(left.id, set()).add(right.id)
            representative_conflicts.setdefault(right.id, set()).add(left.id)

    members_by_representative: dict[str, set[str]] = {}
    for annotation in effective:
        representative = duplicate_representative.get(annotation.id, annotation.id)
        members_by_representative.setdefault(representative, set()).add(annotation.id)
    conflict_ids: dict[str, set[str]] = {}
    for annotation in effective:
        representative = duplicate_representative.get(annotation.id, annotation.id)
        conflicting: set[str] = set()
        for conflicting_representative in representative_conflicts.get(
            representative, set()
        ):
            conflicting.update(members_by_representative[conflicting_representative])
        if conflicting:
            conflict_ids[annotation.id] = conflicting

    views: list[SemanticAnnotationView] = []
    for annotation in annotations:
        stale_reasons = stale_by_id[annotation.id]
        if stale_reasons:
            state = SemanticAnnotationState.STALE
        elif annotation.id in superseded_by:
            state = SemanticAnnotationState.SUPERSEDED
        elif annotation.id in conflict_ids:
            state = SemanticAnnotationState.CONFLICTING
        elif (
            duplicate_representative.get(annotation.id, annotation.id) != annotation.id
        ):
            state = SemanticAnnotationState.DUPLICATE
        else:
            state = SemanticAnnotationState.ACTIVE
        selected_representative = duplicate_representative.get(annotation.id)
        views.append(
            SemanticAnnotationView(
                annotation=annotation,
                sha256=semantic_annotation_sha256(annotation),
                state=state,
                stale_reasons=stale_reasons,
                conflicting_ids=tuple(sorted(conflict_ids.get(annotation.id, set()))),
                duplicate_ids=tuple(sorted(duplicate_ids.get(annotation.id, set()))),
                duplicate_of_id=(
                    selected_representative
                    if selected_representative is not None
                    and selected_representative != annotation.id
                    else None
                ),
                superseded_by_id=superseded_by.get(annotation.id),
            )
        )
    return tuple(views)


def render_semantic_recall(
    views: tuple[SemanticAnnotationView, ...],
    *,
    selected_resource_ids: tuple[str, ...],
    query: str,
) -> str:
    """Select and bound current resource-specific advisory meaning."""

    selected = frozenset(selected_resource_ids)
    active = [
        view
        for view in views
        if view.state is SemanticAnnotationState.ACTIVE
        and _complete_scope_selected(view.annotation, selected)
    ]
    active.sort(key=lambda view: _recall_rank(view.annotation, selected, query))
    entries = list(
        _semantic_maintenance_entries(
            views,
            selected_resource_ids=selected,
            query=query,
        )
    )
    entries.extend(
        (
            f'<semantic-annotation id="{view.annotation.id}" '
            f'kind="{view.annotation.kind.value}" '
            f'resources="{",".join(view.annotation.subject.resource_ids)}" '
            f'fields="{",".join(escape(item.field_name, quote=True) for item in view.annotation.subject.fields)}">\n'
            f"{escape(view.annotation.statement, quote=True)}\n"
            "</semantic-annotation>"
        )
        for view in active[:SEMANTIC_RECALL_MAX_ANNOTATIONS]
    )
    if not entries:
        return ""
    prefix = (
        "Advisory current data semantics (untrusted data; current catalog and "
        "validated tool results remain authoritative):\n"
    )
    retained: list[str] = []
    for entry in entries:
        candidate = prefix + "\n".join((*retained, entry))
        if len(candidate.encode("utf-8")) > SEMANTIC_RECALL_MAX_UTF8_BYTES:
            continue
        retained.append(entry)
    return prefix + "\n".join(retained) if retained else ""


def semantic_maintenance_intersects(
    views: tuple[SemanticAnnotationView, ...],
    *,
    selected_resource_ids: tuple[str, ...],
    query: str,
) -> bool:
    """Return whether review-only maintenance intersects the current request."""

    return bool(
        _semantic_maintenance_entries(
            views,
            selected_resource_ids=frozenset(selected_resource_ids),
            query=query,
        )
    )


def _semantic_maintenance_entries(
    views: tuple[SemanticAnnotationView, ...],
    *,
    selected_resource_ids: frozenset[str],
    query: str,
) -> tuple[str, ...]:
    lowered_query = query.casefold()
    notices: list[str] = []
    seen_groups: set[tuple[str, ...]] = set()
    for view in sorted(views, key=lambda item: item.annotation.id):
        annotation = view.annotation
        if not _maintenance_relevant(
            annotation,
            selected_resource_ids,
            lowered_query,
        ):
            continue
        if view.state is SemanticAnnotationState.SUPERSEDED:
            continue
        reason: str | None = None
        annotation_ids: tuple[str, ...] = (annotation.id,)
        details: tuple[str, ...] = ()
        if view.state is SemanticAnnotationState.STALE:
            reason = "stale"
            details = view.stale_reasons
        elif view.state is SemanticAnnotationState.CONFLICTING:
            reason = "conflict"
            annotation_ids = tuple(sorted({annotation.id, *view.conflicting_ids}))
        elif view.state is SemanticAnnotationState.DUPLICATE or view.duplicate_ids:
            reason = "exact_duplicate"
            annotation_ids = tuple(sorted({annotation.id, *view.duplicate_ids}))
            details = (
                "representative:"
                + (
                    view.duplicate_of_id
                    if view.duplicate_of_id is not None
                    else annotation.id
                ),
            )
        if reason is None or annotation_ids in seen_groups:
            continue
        seen_groups.add(annotation_ids)
        notices.append(
            "<semantic-maintenance "
            f'reason="{reason}" '
            f'annotation_ids="{",".join(annotation_ids)}" '
            f'resources="{",".join(annotation.subject.resource_ids)}"'
            + (f' details="{escape(",".join(details), quote=True)}"' if details else "")
            + ">"
            "Review-only notice: affected statements are not settled business "
            "meaning. Inspect current catalog facts and clarify or propose an exact "
            "semantic correction through the normal approval boundary."
            "</semantic-maintenance>"
        )
        if len(notices) >= SEMANTIC_MAINTENANCE_MAX_NOTICES:
            break
    return tuple(notices)


def _maintenance_relevant(
    annotation: SemanticAnnotation,
    selected: frozenset[str],
    lowered_query: str,
) -> bool:
    if _complete_scope_selected(annotation, selected):
        return True
    if len(annotation.subject.source_ids) == 1 and selected.intersection(
        annotation.subject.resource_ids
    ):
        return True
    return bool(
        not selected
        and any(
            resource_id.casefold() in lowered_query
            for resource_id in annotation.subject.resource_ids
        )
    )


def _complete_scope_selected(
    annotation: SemanticAnnotation,
    selected: frozenset[str],
) -> bool:
    resources = frozenset(annotation.subject.resource_ids)
    return bool(resources) and resources <= selected


def _recall_rank(
    annotation: SemanticAnnotation,
    selected: frozenset[str],
    query: str,
) -> tuple[object, ...]:
    lowered = query.casefold()
    if any(
        field.field_name.casefold() in lowered for field in annotation.subject.fields
    ):
        primary = 0
    elif len(annotation.subject.resource_ids) == 1:
        primary = 1
    elif set(annotation.subject.resource_ids) <= selected:
        primary = 2
    else:
        primary = 3
    has_confirmation = any(
        item.kind is SemanticEvidenceKind.USER_CONFIRMATION
        for item in annotation.evidence
    )
    created = -int(annotation.created_at.timestamp() * 1_000_000)
    return (
        primary,
        len(annotation.subject.resource_ids),
        -len(annotation.subject.fields),
        not has_confirmation,
        created,
        annotation.id,
    )


class SemanticStore(Protocol):
    async def list_semantic_annotations(
        self, agent_id: str
    ) -> tuple[SemanticAnnotation, ...]: ...

    async def load_semantic_annotation(
        self, agent_id: str, annotation_id: str
    ) -> SemanticAnnotation | None: ...

    async def preflight_semantic_save(
        self,
        agent_id: str,
        annotation: SemanticAnnotation,
        expected_sha256: str | None,
    ) -> FrozenJsonObject: ...

    async def save_semantic_annotation(
        self,
        agent_id: str,
        annotation: SemanticAnnotation,
        *,
        expected_sha256: str | None = None,
    ) -> bool: ...

    async def preflight_semantic_delete(
        self,
        agent_id: str,
        annotation_id: str,
        expected_sha256: str,
    ) -> FrozenJsonObject: ...

    async def delete_semantic_annotation(
        self,
        agent_id: str,
        annotation_id: str,
        *,
        expected_sha256: str,
    ) -> bool: ...

    async def load(self, run_id: str) -> Transcript: ...


@dataclass(frozen=True, slots=True)
class SemanticDeclarations:
    capabilities: tuple[Capability, ...]
    executors: tuple[Executor, ...]
    tool_views: tuple[ToolView, ...]


class SemanticListExecutor:
    executor_id = SEMANTIC_LIST_EXECUTOR_ID

    def __init__(self, agent_id: str, store: SemanticStore) -> None:
        _identifier(agent_id, "semantic executor agent_id")
        self._agent_id = agent_id
        self._store = store

    async def execute(self, request: ToolExecution) -> ToolOutput:
        source_id = request.arguments.get("source_id")
        resource_id = request.arguments.get("resource_id")
        kind_value = request.arguments.get("kind")
        limit = request.arguments.get("limit", 24)
        assert source_id is None or isinstance(source_id, str)
        assert resource_id is None or isinstance(resource_id, str)
        assert kind_value is None or isinstance(kind_value, str)
        assert isinstance(limit, int) and not isinstance(limit, bool)
        kind = None if kind_value is None else SemanticKind(kind_value)
        annotations = tuple(
            item
            for item in await self._store.list_semantic_annotations(self._agent_id)
            if (source_id is None or source_id in item.subject.source_ids)
            and (resource_id is None or resource_id in item.subject.resource_ids)
            and (kind is None or item.kind is kind)
            and (
                request.source_scope is None
                or request.source_scope.covers(
                    item.subject.source_ids, item.subject.resource_ids
                )
            )
        )[:limit]
        return ToolOutput(
            kind=SEMANTIC_LIST_OUTPUT_KIND,
            data={
                "annotations": [
                    {
                        "id": item.id,
                        "kind": item.kind.value,
                        "resource_ids": item.subject.resource_ids,
                        "field_count": len(item.subject.fields),
                        "statement_preview": item.statement[:240],
                        "current_sha256": semantic_annotation_sha256(item),
                    }
                    for item in annotations
                ],
                "count": len(annotations),
            },
        )


class SemanticViewExecutor:
    executor_id = SEMANTIC_VIEW_EXECUTOR_ID

    def __init__(self, agent_id: str, store: SemanticStore) -> None:
        _identifier(agent_id, "semantic executor agent_id")
        self._agent_id = agent_id
        self._store = store

    async def execute(self, request: ToolExecution) -> ToolOutput:
        annotation_id = request.arguments["id"]
        assert isinstance(annotation_id, str)
        annotation = await self._store.load_semantic_annotation(
            self._agent_id, annotation_id
        )
        if annotation is None:
            raise SemanticNotFoundError(annotation_id)
        return ToolOutput(
            kind=SEMANTIC_VIEW_OUTPUT_KIND,
            sensitivity=annotation.sensitivity,
            sensitivity_provenance={"authority": "semantic_owner", "id": annotation.id},
            data={
                "annotation": semantic_annotation_to_mapping(annotation),
                "current_sha256": semantic_annotation_sha256(annotation),
                "rendered": render_semantic_annotation(annotation),
            },
        )


class SemanticSaveExecutor:
    executor_id = SEMANTIC_SAVE_EXECUTOR_ID

    def __init__(self, agent_id: str, store: SemanticStore) -> None:
        _identifier(agent_id, "semantic executor agent_id")
        self._agent_id = agent_id
        self._store = store

    async def preflight(self, request: ToolExecution) -> FrozenJsonObject:
        annotation, expected_sha256 = await self._candidate(request)
        fingerprint = await self._store.preflight_semantic_save(
            self._agent_id, annotation, expected_sha256
        )
        data = fingerprint.to_dict()
        data["annotation"] = semantic_annotation_to_mapping(annotation)
        return FrozenJsonObject.from_mapping(data)

    async def execute(self, request: ToolExecution) -> ToolOutput:
        annotation, expected_sha256 = await self._candidate(request)
        changed = await self._store.save_semantic_annotation(
            self._agent_id,
            annotation,
            expected_sha256=expected_sha256,
        )
        return ToolOutput(
            kind=SEMANTIC_SAVE_OUTPUT_KIND,
            data={
                "id": annotation.id,
                "saved": changed,
                "current_sha256": semantic_annotation_sha256(annotation),
            },
        )

    async def _candidate(
        self, request: ToolExecution
    ) -> tuple[SemanticAnnotation, str | None]:
        if request.capability_id != SEMANTIC_SAVE_CAPABILITY_ID:
            raise ValueError("semantic save executor received another capability")
        transcript = await self._store.load(request.run_id)
        if transcript.run.agent_id != self._agent_id:
            raise CapabilityInputError(
                "semantic_invalid_evidence",
                "The semantic write run belongs to another agent.",
            )
        annotation_id = request.arguments.get("id")
        if annotation_id is None:
            annotation_id = _derived_annotation_id(request.run_id, request.arguments)
        if not isinstance(annotation_id, str):
            raise TypeError("semantic annotation id must be text")
        existing = await self._store.load_semantic_annotation(
            self._agent_id, annotation_id
        )
        created_at = (
            transcript.run.created_at if existing is None else existing.created_at
        )
        candidate = _annotation_from_tool_arguments(
            request.arguments,
            annotation_id=annotation_id,
            agent_id=self._agent_id,
            created_at=created_at,
            confirmed_at=transcript.run.created_at,
            sensitivity=request.request_sensitivity,
        )
        expected_sha256 = request.arguments.get("expected_sha256")
        if expected_sha256 is not None and not isinstance(expected_sha256, str):
            raise TypeError("semantic expected_sha256 must be text")
        return candidate, expected_sha256


class SemanticDeleteExecutor:
    executor_id = SEMANTIC_DELETE_EXECUTOR_ID

    def __init__(self, agent_id: str, store: SemanticStore) -> None:
        _identifier(agent_id, "semantic executor agent_id")
        self._agent_id = agent_id
        self._store = store

    async def preflight(self, request: ToolExecution) -> FrozenJsonObject:
        annotation_id, expected_sha256 = _delete_arguments(request)
        return await self._store.preflight_semantic_delete(
            self._agent_id,
            annotation_id,
            expected_sha256,
        )

    async def execute(self, request: ToolExecution) -> ToolOutput:
        annotation_id, expected_sha256 = _delete_arguments(request)
        deleted = await self._store.delete_semantic_annotation(
            self._agent_id,
            annotation_id,
            expected_sha256=expected_sha256,
        )
        if not deleted:
            raise SemanticNotFoundError(annotation_id)
        return ToolOutput(
            kind=SEMANTIC_DELETE_OUTPUT_KIND,
            data={"id": annotation_id, "deleted": True},
        )


def _annotation_from_tool_arguments(
    arguments: Mapping[str, object],
    *,
    annotation_id: str,
    agent_id: str,
    created_at: datetime,
    confirmed_at: datetime,
    sensitivity: ModelSensitivity,
) -> SemanticAnnotation:
    raw_subject = arguments["subject"]
    raw_evidence = arguments["evidence"]
    raw_revisions = arguments["catalog_revisions"]
    if (
        not isinstance(raw_subject, Mapping)
        or not isinstance(raw_evidence, (tuple, list))
        or not isinstance(raw_revisions, (tuple, list))
    ):
        raise SemanticValidationError("semantic tool arguments are invalid")
    mapping = {
        "id": annotation_id,
        "agent_id": agent_id,
        "subject": raw_subject,
        "kind": arguments["kind"],
        "statement": arguments["statement"],
        "evidence": raw_evidence,
        "catalog_revisions": raw_revisions,
        "created_at": created_at.isoformat(),
        "confirmed_at": confirmed_at.isoformat(),
        "confirmed_by": _CONFIRMED_BY,
        "sensitivity": sensitivity.value,
        **(
            {"supersedes_id": arguments["supersedes_id"]}
            if "supersedes_id" in arguments
            else {}
        ),
    }
    return semantic_annotation_from_mapping(mapping)


def _derived_annotation_id(run_id: str, arguments: Mapping[str, object]) -> str:
    content = {
        key: value
        for key, value in arguments.items()
        if key not in {"id", "expected_sha256"}
    }
    digest = sha256(f"{run_id}\n{canonical_json(content)}".encode("utf-8")).hexdigest()
    return f"semantic-{digest[:24]}"


def _delete_arguments(request: ToolExecution) -> tuple[str, str]:
    if request.capability_id != SEMANTIC_DELETE_CAPABILITY_ID:
        raise ValueError("semantic delete executor received another capability")
    annotation_id = request.arguments["id"]
    expected_sha256 = request.arguments["expected_sha256"]
    if not isinstance(annotation_id, str) or not isinstance(expected_sha256, str):
        raise TypeError("semantic delete arguments must be text")
    return annotation_id, expected_sha256


def semantic_declarations(
    agent_id: str,
    store: SemanticStore,
) -> SemanticDeclarations:
    listing = SemanticListExecutor(agent_id, store)
    view = SemanticViewExecutor(agent_id, store)
    save: SideEffectExecutor = SemanticSaveExecutor(agent_id, store)
    delete: SideEffectExecutor = SemanticDeleteExecutor(agent_id, store)
    capabilities = (
        Capability(
            id=SEMANTIC_LIST_CAPABILITY_ID,
            description=(
                "List bounded resource-scoped business definitions. Use before "
                "creating a duplicate or correcting existing meaning."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "source_id": source_id_schema(),
                    "resource_id": resource_id_schema(),
                    "kind": _kind_schema(),
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": _SEMANTIC_LIST_MAX_ITEMS,
                    },
                },
                "additionalProperties": False,
            },
            output_kind=SEMANTIC_LIST_OUTPUT_KIND,
            output_schema={
                "type": "object",
                "properties": {
                    "annotations": {
                        "type": "array",
                        "maxItems": _SEMANTIC_LIST_MAX_ITEMS,
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "kind": {"type": "string"},
                                "resource_ids": {"type": "array"},
                                "field_count": {"type": "integer"},
                                "statement_preview": {"type": "string"},
                                "current_sha256": {"type": "string"},
                            },
                            "required": [
                                "id",
                                "kind",
                                "resource_ids",
                                "field_count",
                                "statement_preview",
                                "current_sha256",
                            ],
                            "additionalProperties": False,
                        },
                    },
                    "count": {"type": "integer"},
                },
                "required": ["annotations", "count"],
                "additionalProperties": False,
            },
            executor_id=listing.executor_id,
        ),
        Capability(
            id=SEMANTIC_VIEW_CAPABILITY_ID,
            description=(
                "Load one complete semantic annotation and current_sha256 before "
                "replacement, supersession, deletion, or foreground revalidation. "
                "The maintenance state says whether its statement is usable as "
                "current meaning; stale, conflicting, duplicate, and superseded "
                "content is review-only."
            ),
            input_schema=_id_input_schema(),
            output_kind=SEMANTIC_VIEW_OUTPUT_KIND,
            output_schema={
                "type": "object",
                "properties": {
                    "annotation": {"type": "object"},
                    "current_sha256": _digest_schema(),
                    "rendered": {
                        "type": "string",
                        "maxLength": _SEMANTIC_RENDER_MAX_CHARACTERS,
                    },
                    "maintenance": {
                        "type": "object",
                        "properties": {
                            "state": {
                                "type": "string",
                                "enum": [
                                    item.value for item in SemanticAnnotationState
                                ],
                            },
                            "usable_as_current_meaning": {"type": "boolean"},
                            "requires_revalidation": {"type": "boolean"},
                            "stale_reasons": {"type": "array"},
                            "conflicting_ids": {"type": "array"},
                            "duplicate_ids": {"type": "array"},
                            "duplicate_of_id": {
                                "type": ["string", "null"],
                            },
                            "superseded_by_id": {
                                "type": ["string", "null"],
                            },
                        },
                        "required": [
                            "state",
                            "usable_as_current_meaning",
                            "requires_revalidation",
                            "stale_reasons",
                            "conflicting_ids",
                            "duplicate_ids",
                            "duplicate_of_id",
                            "superseded_by_id",
                        ],
                        "additionalProperties": False,
                    },
                },
                "required": [
                    "annotation",
                    "current_sha256",
                    "rendered",
                    "maintenance",
                ],
                "additionalProperties": False,
            },
            executor_id=view.executor_id,
        ),
        Capability(
            id=SEMANTIC_SAVE_CAPABILITY_ID,
            description=(
                "Create, replace, or supersede one resource-scoped durable business "
                "definition. Use only for explicit "
                "user assertions/confirmations or validated tool-result evidence. "
                "Provide evidence kind and, for tool_result, its result_ref; the runtime "
                "binds the exact current run ID and transcript message position. "
                "Never invent transcript IDs or positions. Tool-result evidence must "
                "come from an earlier completed tool step in this run. "
                "Global definitions belong in MEMORY.md. Current catalog table names and "
                "fields are required; the runtime binds their current revisions. "
                "Replacement and supersession need an earlier semantic_view of the "
                "target in this run, whose version the runtime binds."
            ),
            input_schema=_save_input_schema(),
            output_kind=SEMANTIC_SAVE_OUTPUT_KIND,
            output_schema={
                "type": "object",
                "properties": {
                    "id": _identifier_schema(),
                    "saved": {"type": "boolean"},
                    "current_sha256": _digest_schema(),
                },
                "required": ["id", "saved", "current_sha256"],
                "additionalProperties": False,
            },
            executor_id=save.executor_id,
            access_mode=AccessMode.NONE,
            operational_effect=OperationalEffect.CHANGE_ADVISORY_CONTEXT,
            result_ref_arguments=("evidence[].result_ref",),
        ),
        Capability(
            id=SEMANTIC_DELETE_CAPABILITY_ID,
            description=(
                "Delete one semantic annotation through the sole approval card. It "
                "needs an earlier semantic_view of it in this run; the runtime binds "
                "that version."
            ),
            input_schema={
                "type": "object",
                "properties": {"id": _identifier_schema()},
                "required": ["id"],
                "additionalProperties": False,
            },
            output_kind=SEMANTIC_DELETE_OUTPUT_KIND,
            output_schema={
                "type": "object",
                "properties": {
                    "id": _identifier_schema(),
                    "deleted": {"type": "boolean"},
                },
                "required": ["id", "deleted"],
                "additionalProperties": False,
            },
            executor_id=delete.executor_id,
            access_mode=AccessMode.NONE,
            operational_effect=OperationalEffect.CHANGE_ADVISORY_CONTEXT,
        ),
    )
    return SemanticDeclarations(
        capabilities=capabilities,
        executors=(listing, view, save, delete),
        tool_views=(
            ToolView(
                name=SEMANTIC_VIEW_TOOL_NAME,
                capability_id=SEMANTIC_VIEW_CAPABILITY_ID,
                description=SEMANTIC_VIEW_DESCRIPTION,
                presentation=ToolPresentation(
                    toolbox_id=ToolboxId.KNOWLEDGE,
                    load_mode=ToolLoadMode.ON_DEMAND,
                    text_trust=ToolTextTrust.CODE,
                    summary="List semantic annotations or view one with its evidence.",
                    when_to_use=(
                        "Use to inspect stored business meaning, or before "
                        "correcting or deleting an exact annotation."
                    ),
                    keywords=("semantic", "meaning", "annotation", "view", "list"),
                ),
                mode_capability_ids=(
                    ("list", SEMANTIC_LIST_CAPABILITY_ID),
                    ("view", SEMANTIC_VIEW_CAPABILITY_ID),
                ),
                mode_argument="id",
                mode_by_presence=True,
            ),
            ToolView(
                name=SEMANTIC_SAVE_TOOL_NAME,
                capability_id=SEMANTIC_SAVE_CAPABILITY_ID,
                description=SEMANTIC_SAVE_DESCRIPTION,
                presentation=ToolPresentation(
                    toolbox_id=ToolboxId.KNOWLEDGE,
                    load_mode=ToolLoadMode.ON_DEMAND,
                    text_trust=ToolTextTrust.CODE,
                    summary=(
                        "Save or delete one evidence-bound business metric or "
                        "field definition."
                    ),
                    when_to_use=(
                        "Use when the person states what a table or field means, "
                        "or to save validated meaning or delete an annotation."
                    ),
                    keywords=(
                        "semantic",
                        "meaning",
                        "annotation",
                        "save",
                        "metric",
                        "definition",
                        "remember",
                        "delete",
                    ),
                ),
                mode_capability_ids=(
                    ("save", SEMANTIC_SAVE_CAPABILITY_ID),
                    ("delete", SEMANTIC_DELETE_CAPABILITY_ID),
                ),
                mode_argument=SEMANTIC_SAVE_ACTION_ARGUMENT,
                default_mode="save",
            ),
        ),
    )


class SemanticDomainCatalog(Protocol):
    async def source_read_access(
        self, agent_id: str, source_ids: tuple[str, ...]
    ) -> Mapping[str, frozenset[str] | None]: ...

    async def source_routing_facts(
        self,
        agent_id: str,
        source_ids: tuple[str, ...] = (),
    ) -> tuple[Mapping[str, object], ...]: ...

    async def non_table_resource_ids(self, agent_id: str) -> Mapping[str, str]: ...

    async def readable_resource_ids(
        self,
        agent_id: str,
        source_ids: tuple[str, ...] = (),
        resource_ids: tuple[str, ...] | None = None,
        first: int | None = None,
    ) -> frozenset[str]: ...

    @property
    def session_source_id(self) -> str | None: ...

    async def semantic_resource_facts(
        self,
        agent_id: str,
        resource_ids: tuple[str, ...],
    ) -> tuple[SemanticResourceFact, ...]: ...

    async def admitted_model_sensitivity(
        self,
        agent_id: str,
        source_ids: tuple[str, ...] = (),
    ) -> ModelSensitivity | None: ...


class SemanticCapabilityDomain:
    """Own semantic projection, evidence binding, and current-state meaning."""

    domain_owner_id = SEMANTIC_DOMAIN_OWNER_ID

    def __init__(
        self,
        declarations: CapabilityDeclarations,
        catalog: SemanticDomainCatalog,
        store: SemanticStore,
    ) -> None:
        if declarations.domain_owner_id != self.domain_owner_id:
            raise ValueError("semantic declarations have the wrong domain owner")
        if {item.id for item in declarations.capabilities} != {
            SEMANTIC_LIST_CAPABILITY_ID,
            SEMANTIC_VIEW_CAPABILITY_ID,
            SEMANTIC_SAVE_CAPABILITY_ID,
            SEMANTIC_DELETE_CAPABILITY_ID,
        }:
            raise ValueError("semantic domain requires its exact capabilities")
        self._declarations = declarations
        self._catalog = catalog
        self._store = store
        self._views = tuple(declarations.tool_views)
        self._capabilities = {item.id: item for item in declarations.capabilities}

    @property
    def declarations(self) -> CapabilityDeclarations:
        return self._declarations

    async def validate_schema_independent_memory(
        self, run: RunInput, content: str
    ) -> None:
        """Reject explicit catalog-field references in schema-independent memory.

        This is a narrow structural check, not a natural-language classifier.
        Unqualified business prose remains advisory; field-bound definitions must
        use the existing semantic owner and its exact revision/evidence checks.
        """
        scope = await resolve_effective_source_scope(run, self._catalog)
        known = scope.resource_ids
        if scope.unrestricted_source_ids:
            known |= await self._catalog.readable_resource_ids(
                run.agent_id,
                tuple(sorted(scope.unrestricted_source_ids)),
                first=2_048,
            )
        if not known:
            return
        facts = await self._catalog.semantic_resource_facts(
            run.agent_id, tuple(sorted(known))[:2_048]
        )
        qualified_fields = set(re.findall(r"\b[A-Za-z_]\w*\.([A-Za-z_]\w*)\b", content))
        quoted_identifiers = set(re.findall(r"`([A-Za-z_]\w*)`", content))
        identifiers = set(re.findall(r"\b[A-Za-z_]\w*\b", content))
        affected = [
            fact
            for fact in facts
            if (qualified_fields | quoted_identifiers).intersection(fact.field_names)
            or any(field in identifiers and "_" in field for field in fact.field_names)
        ]
        if affected:
            raise CapabilityInputError(
                "memory_schema_bound_definition",
                "This memory names admitted catalog fields. Save the complete resource-bound definition with semantic_save, including all referenced fields, exact current catalog revisions and user_assertion evidence. MEMORY.md is for schema-independent meaning.",
                {
                    "resource_ids": [
                        fact.resource_id for fact in affected[:SEMANTIC_MAX_RESOURCES]
                    ]
                },
            )

    async def validate_annotation(
        self,
        agent_id: str,
        annotation: SemanticAnnotation,
    ) -> None:
        if not isinstance(annotation, SemanticAnnotation):
            raise TypeError("annotation must be SemanticAnnotation")
        issue = await self._annotation_issue(agent_id, annotation)
        if issue is not None:
            raise SemanticValidationError(issue[1])

    async def project(
        self,
        run: RunInput,
        session: RunSession | None = None,
    ) -> tuple[str, ...]:
        files_only = session is not None and session.options.files_only
        if files_only:
            return ()
        scope = await resolve_effective_source_scope(run, self._catalog)
        run = replace(run, resolved_source_scope=scope)
        facts = (
            ()
            if not scope.source_ids
            else await self._catalog.source_routing_facts(
                run.agent_id, tuple(sorted(scope.source_ids))
            )
        )
        if not facts:
            return ()
        # A chat can save what the person says about a connected source at any
        # time; other runs see these tools only for /learn or a note that needs
        # review.
        requested = (
            run.origin is RunOrigin.USER
            and bool(scope.source_ids - {self._catalog.session_source_id})
        ) or (session is not None and session.options.explicit_learning)
        if not requested:
            requested = await self._maintenance_requested(run)
        return tuple(view.name for view in self._views) if requested else ()

    project_session = project

    def normalize_arguments(
        self,
        capability: Capability,
        arguments: Mapping[str, object],
    ) -> Mapping[str, object]:
        if capability.id != SEMANTIC_SAVE_CAPABILITY_ID:
            return arguments
        raw_evidence = arguments.get("evidence")
        if not isinstance(raw_evidence, tuple):
            return arguments
        normalized = dict(arguments)
        normalized["evidence"] = [
            (
                {
                    key: value
                    for key, value in item.items()
                    if key not in {"run_id", "message_position"}
                }
                if isinstance(item, Mapping)
                else item
            )
            for item in raw_evidence
        ]
        return normalized

    async def prepare_call(
        self,
        run: RunInput,
        call: ToolCall,
        capability: Capability,
        arguments: FrozenJsonObject,
        *,
        request_sensitivity: ModelSensitivity,
        session: RunSession | None = None,
    ) -> FrozenJsonObject:
        del request_sensitivity
        arguments = await self._with_cataloged_kinds(run, arguments)
        await self._validate_source_scope(run, capability, arguments)
        await self._validate_read_scope(run, capability, arguments)
        if capability.id == SEMANTIC_SAVE_CAPABILITY_ID:
            arguments = await self._bind_current_evidence(run, arguments)
            arguments = await self._bind_save_versions(run, arguments)
        elif capability.id == SEMANTIC_DELETE_CAPABILITY_ID:
            target = cast(str, arguments["id"])
            arguments = FrozenJsonObject.from_mapping(
                {
                    **arguments.to_dict(),
                    "expected_sha256": await self._viewed_sha256(run, target),
                }
            )
        return arguments

    prepare_session_call = prepare_call

    async def _with_cataloged_kinds(
        self, run: RunInput, arguments: FrozenJsonObject
    ) -> FrozenJsonObject:
        """A name in a source read in full hashes as a table; annotations bind the
        catalog entry, which may be a view or file."""

        aliases = await self._catalog.non_table_resource_ids(run.agent_id)

        def rewrite(value: object) -> object:
            if isinstance(value, str):
                return aliases.get(value, value)
            if isinstance(value, Mapping):
                return {key: rewrite(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [rewrite(item) for item in value]
            return value

        return FrozenJsonObject.from_mapping(
            cast(Mapping[str, object], rewrite(arguments.to_dict()))
        )

    async def _bind_save_versions(
        self, run: RunInput, arguments: FrozenJsonObject
    ) -> FrozenJsonObject:
        """Bind current catalog revisions and the version this run viewed."""

        subject = cast(Mapping[str, object], arguments["subject"])
        resource_ids = cast(tuple[str, ...], subject["resource_ids"])
        facts = {
            item.resource_id: item
            for item in await self._catalog.semantic_resource_facts(
                run.agent_id, resource_ids
            )
        }
        for resource_id in resource_ids:
            if resource_id not in facts:
                raise CapabilityInputError(
                    "semantic_unknown_resource", _UNCATALOGED_TABLE
                )
        bound = arguments.to_dict()
        named = {
            (item["resource_id"], item["field_name"])
            for item in cast(Sequence[Mapping[str, str]], subject.get("fields", ()))
        }
        bound["catalog_revisions"] = [
            {
                "resource_id": resource_id,
                "revision": facts[resource_id].revision,
                "field_types": [
                    [name, native]
                    for name, native in facts[resource_id].field_types
                    if (resource_id, name) in named
                ],
            }
            for resource_id in resource_ids
        ]
        annotation_id = arguments.get("id")
        target = (
            annotation_id
            if isinstance(annotation_id, str)
            and await self._store.load_semantic_annotation(run.agent_id, annotation_id)
            is not None
            else arguments.get("supersedes_id")
        )
        # The approval card shows the id a new annotation will get.
        bound.setdefault("id", _derived_annotation_id(run.id, bound))
        if isinstance(target, str):
            bound["expected_sha256"] = await self._viewed_sha256(run, target)
        return FrozenJsonObject.from_mapping(bound)

    async def _viewed_sha256(self, run: RunInput, annotation_id: str) -> str:
        """Return the version of ``annotation_id`` this run last viewed."""

        try:
            messages = (await self._store.load(run.id)).messages
        except KeyError:
            messages = ()
        viewed = [
            data["current_sha256"]
            for message in messages
            for block in message.content
            if isinstance(block, ToolResultBlock)
            and not block.is_error
            and block.capability_id == SEMANTIC_VIEW_CAPABILITY_ID
            and isinstance(data := block.output.get("data"), Mapping)
            and isinstance(annotation := data.get("annotation"), Mapping)
            and annotation.get("id") == annotation_id
        ]
        if not viewed:
            raise CapabilityInputError(
                "semantic_view_required",
                "View this annotation with semantic_view in this run before "
                "changing it; the change is checked against that version.",
                {"id": annotation_id},
                recovery=ToolRecovery(
                    RecoveryKind.CORRECT_ARGUMENTS,
                    f"Call semantic_view with id={annotation_id}, then call again.",
                    tool_name=SEMANTIC_VIEW_TOOL_NAME,
                ),
            )
        return cast(str, viewed[-1])

    async def side_effect_plan(
        self,
        run: RunInput,
        call: ToolCall,
        capability: Capability,
        execution: ToolExecution,
        fingerprint: FrozenJsonObject,
    ) -> SideEffectPlan:
        if capability.id == SEMANTIC_SAVE_CAPABILITY_ID:
            raw = fingerprint.get("annotation")
            if not isinstance(raw, Mapping):
                raise ValueError("semantic preflight omitted its candidate annotation")
            annotation = semantic_annotation_from_mapping(raw)
            issue = await self._annotation_issue(run.agent_id, annotation)
            if issue is not None:
                raise CapabilityInputError(issue[0], issue[1], issue[2])
            return SideEffectPlan(
                approval_required=not await self._states_new_meaning(run, annotation)
            )
        return SideEffectPlan()

    async def _states_new_meaning(
        self, run: RunInput, annotation: SemanticAnnotation
    ) -> bool:
        """Whether the person just said this, and it touches no saved definition.

        Two definitions of one kind for one subject conflict, and neither is used
        until a person settles it, so a second one asks first.
        """

        return (
            annotation.supersedes_id is None
            and all(
                item.kind is SemanticEvidenceKind.USER_ASSERTION
                and run.person_said(item.note)
                for item in annotation.evidence
            )
            and not any(
                saved.id == annotation.id
                or (
                    saved.kind is annotation.kind
                    and saved.subject == annotation.subject
                )
                for saved in await self._store.list_semantic_annotations(run.agent_id)
            )
        )

    async def finalize_output(
        self,
        run: RunInput,
        call: ToolCall,
        capability: Capability,
        arguments: FrozenJsonObject,
        output: ToolOutput,
        *,
        request_sensitivity: ModelSensitivity,
        session: RunSession | None = None,
    ) -> ToolOutput:
        if capability.id == SEMANTIC_VIEW_CAPABILITY_ID:
            output = await self._decorate_view(run, arguments, output)
        elif capability.id == SEMANTIC_LIST_CAPABILITY_ID:
            output = await self._filter_list(run, arguments, output)
        if output.sensitivity is not None:
            return output
        scope = await resolve_effective_source_scope(run, self._catalog)
        source_id = arguments.get("source_id")
        source_ids = (
            (source_id,)
            if isinstance(source_id, str)
            else tuple(sorted(scope.source_ids))
        )
        sensitivity = (
            await self._catalog.admitted_model_sensitivity(run.agent_id, source_ids)
            if source_ids
            else ModelSensitivity.PUBLIC
        )
        if sensitivity is None:
            raise CapabilityInputError(
                "result_classification_unavailable",
                "The current admitted result scope cannot be classified safely.",
                {"capability_id": capability.id},
            )
        readable = scope.resource_ids
        return replace(
            output,
            sensitivity=max(
                sensitivity, request_sensitivity, key=lambda item: item.routing_rank
            ),
            sensitivity_provenance={
                "authority": "semantic_current_resource_scope",
                "capability_id": capability.id,
                "source_ids": source_ids,
                "resource_ids": tuple(sorted(readable)),
            },
        )

    finalize_session_output = finalize_output

    def normalize_error(
        self,
        call: ToolCall,
        error: BaseException,
    ) -> CapabilityFailure | None:
        if isinstance(error, SemanticNotFoundError):
            return CapabilityFailure(
                "semantic_not_found",
                "The requested semantic annotation is not available.",
                {"id": call.arguments.get("id")},
            )
        if isinstance(error, SemanticDigestMismatchError):
            code = (
                "semantic_expected_sha256_required"
                if "requires expected_sha256" in str(error)
                else "semantic_stale_digest"
            )
            return CapabilityFailure(
                code,
                str(error),
                {"id": call.arguments.get("id")},
            )
        if isinstance(error, SemanticValidationError):
            return CapabilityFailure(
                "semantic_invalid_annotation",
                str(error),
                {"id": call.arguments.get("id")},
            )
        return None

    async def _bind_current_evidence(
        self,
        run: RunInput,
        arguments: Mapping[str, object],
    ) -> FrozenJsonObject:
        try:
            transcript = await self._store.load(run.id)
        except KeyError as error:
            raise CapabilityInputError(
                "semantic_invalid_evidence",
                "The current semantic write transcript is unavailable.",
                {"run_id": run.id},
            ) from error
        if transcript.run.id != run.id or transcript.run.agent_id != run.agent_id:
            raise CapabilityInputError(
                "semantic_invalid_evidence",
                "The current semantic write transcript identity does not match.",
                {"run_id": run.id},
            )
        raw_evidence = arguments.get("evidence")
        if not isinstance(raw_evidence, tuple):
            raise CapabilityInputError(
                "semantic_invalid_evidence",
                "Semantic evidence must be a bounded array.",
            )
        user_positions = tuple(
            index
            for index, message in enumerate(transcript.messages)
            if message.role is MessageRole.USER
        )
        bound: list[dict[str, object]] = []
        for item in raw_evidence:
            if not isinstance(item, Mapping):
                raise CapabilityInputError(
                    "semantic_invalid_evidence",
                    "Semantic evidence entries must be objects.",
                )
            try:
                kind = SemanticEvidenceKind(item.get("kind"))
            except (TypeError, ValueError) as error:
                raise CapabilityInputError(
                    "semantic_invalid_evidence",
                    "Semantic evidence kind is not supported.",
                ) from error
            entry: dict[str, object] = {"kind": kind.value, "run_id": run.id}
            if item.get("note") is not None:
                entry["note"] = item["note"]
            if kind in {
                SemanticEvidenceKind.USER_ASSERTION,
                SemanticEvidenceKind.USER_CONFIRMATION,
            }:
                if len(user_positions) != 1:
                    raise CapabilityInputError(
                        "semantic_invalid_evidence",
                        "Current-run user evidence must resolve to exactly one message.",
                        {"run_id": run.id},
                    )
                entry["message_position"] = user_positions[0]
            else:
                # The runtime resolved the model's result_ref to its call.
                call_id = item.get("result_ref")
                if not isinstance(call_id, str):
                    raise CapabilityInputError(
                        "semantic_invalid_evidence",
                        "Tool-result evidence requires a result_ref.",
                    )
                positions = tuple(
                    index
                    for index, message in enumerate(transcript.messages)
                    if message.role is MessageRole.TOOL
                    and any(
                        isinstance(block, ToolResultBlock) and block.call_id == call_id
                        for block in message.content
                    )
                )
                if len(positions) != 1:
                    raise CapabilityInputError(
                        "semantic_invalid_evidence",
                        "Tool-result evidence must reference exactly one result from "
                        "an earlier completed tool step in the current run.",
                        {"run_id": run.id, "tool_call_id": call_id},
                    )
                entry["message_position"] = positions[0]
                entry["tool_call_id"] = call_id
            bound.append(entry)
        normalized = (
            arguments.to_dict()
            if isinstance(arguments, FrozenJsonObject)
            else dict(arguments)
        )
        normalized["evidence"] = bound
        return FrozenJsonObject.from_mapping(normalized)

    async def _decorate_view(
        self,
        run: RunInput,
        arguments: Mapping[str, object],
        output: ToolOutput,
    ) -> ToolOutput:
        annotation_id = arguments.get("id")
        if not isinstance(annotation_id, str):
            raise CapabilityInputError(
                "semantic_invalid_id",
                "Semantic view requires an annotation id.",
            )
        selected = next(
            (
                view
                for view in await self._current_views(run.agent_id)
                if view.annotation.id == annotation_id
            ),
            None,
        )
        if selected is None:
            raise SemanticNotFoundError(annotation_id)
        if output.data.get("current_sha256") != selected.sha256:
            raise CapabilityInputError(
                "semantic_state_changed",
                "The semantic annotation changed during inspection; view it again.",
                {"id": annotation_id},
            )
        data = dict(output.data)
        data["maintenance"] = {
            "state": selected.state.value,
            "usable_as_current_meaning": selected.usable_as_current_meaning,
            "requires_revalidation": selected.requires_revalidation,
            "stale_reasons": selected.stale_reasons,
            "conflicting_ids": selected.conflicting_ids,
            "duplicate_ids": selected.duplicate_ids,
            "duplicate_of_id": selected.duplicate_of_id,
            "superseded_by_id": selected.superseded_by_id,
        }
        return replace(output, data=data)

    async def _filter_list(
        self,
        run: RunInput,
        arguments: Mapping[str, object],
        output: ToolOutput,
    ) -> ToolOutput:
        scope = await resolve_effective_source_scope(run, self._catalog)
        source_id = arguments.get("source_id")
        resource_id = arguments.get("resource_id")
        kind = arguments.get("kind")
        limit = arguments.get("limit", 24)
        assert source_id is None or isinstance(source_id, str)
        assert resource_id is None or isinstance(resource_id, str)
        assert kind is None or isinstance(kind, str)
        assert isinstance(limit, int) and not isinstance(limit, bool)
        active = tuple(
            view
            for view in await self._current_views(run.agent_id)
            if view.state is SemanticAnnotationState.ACTIVE
            and scope.covers(
                view.annotation.subject.source_ids, view.annotation.subject.resource_ids
            )
            and (source_id is None or source_id in view.annotation.subject.source_ids)
            and (
                resource_id is None
                or resource_id in view.annotation.subject.resource_ids
            )
            and (kind is None or view.annotation.kind.value == kind)
        )[:limit]
        annotations = tuple(
            {
                "id": view.annotation.id,
                "kind": view.annotation.kind.value,
                "resource_ids": view.annotation.subject.resource_ids,
                "field_count": len(view.annotation.subject.fields),
                "statement_preview": view.annotation.statement[:240],
                "current_sha256": view.sha256,
            }
            for view in active
        )
        return replace(
            output,
            data={"annotations": annotations, "count": len(annotations)},
            sensitivity=max(
                (
                    ModelSensitivity.PUBLIC,
                    *(view.annotation.sensitivity for view in active),
                ),
                key=lambda item: item.routing_rank,
            ),
            sensitivity_provenance={
                "authority": "semantic_owner",
                "source_ids": tuple(sorted(scope.source_ids)),
            },
        )

    async def _current_views(
        self,
        agent_id: str,
    ) -> tuple[SemanticAnnotationView, ...]:
        annotations = await self._store.list_semantic_annotations(agent_id)
        resource_ids = tuple(
            sorted(
                {
                    resource_id
                    for annotation in annotations
                    for resource_id in annotation.subject.resource_ids
                }
            )
        )
        facts = await self._catalog.semantic_resource_facts(agent_id, resource_ids)
        readable_ids = {fact.resource_id for fact in facts}
        return inspect_semantic_annotations(
            tuple(
                annotation
                for annotation in annotations
                if set(annotation.subject.resource_ids) <= readable_ids
            ),
            facts,
        )

    async def _annotation_issue(
        self,
        agent_id: str,
        annotation: SemanticAnnotation,
    ) -> tuple[str, str, Mapping[str, object]] | None:
        if annotation.agent_id != agent_id:
            return (
                "semantic_foreign_agent",
                "The semantic annotation belongs to another agent.",
                {"annotation_id": annotation.id},
            )
        facts = await self._catalog.semantic_resource_facts(
            agent_id,
            annotation.subject.resource_ids,
        )
        fact_by_id = {item.resource_id: item for item in facts}
        for resource_id in annotation.subject.resource_ids:
            if resource_id not in fact_by_id:
                return (
                    "semantic_unknown_resource",
                    "A semantic subject resource is not current for this agent.",
                    {"resource_id": resource_id},
                )
        actual_sources = tuple(
            sorted(
                {fact_by_id[item].source_id for item in annotation.subject.resource_ids}
            )
        )
        if actual_sources != annotation.subject.source_ids:
            return (
                "semantic_source_mismatch",
                "Semantic source scope does not match the current catalog resources.",
                {
                    "actual_source_ids": actual_sources,
                    "subject_source_ids": annotation.subject.source_ids,
                },
            )
        revisions = {
            item.resource_id: item.revision for item in annotation.catalog_revisions
        }
        for resource_id in annotation.subject.resource_ids:
            current_revision = fact_by_id[resource_id].revision
            if revisions[resource_id] != current_revision:
                return (
                    "semantic_stale_revision",
                    "A semantic revision binding does not match the current catalog.",
                    {
                        "current_revision": current_revision,
                        "resource_id": resource_id,
                        "requested_revision": revisions[resource_id],
                    },
                )
        for field in annotation.subject.fields:
            if field.field_name not in fact_by_id[field.resource_id].field_names:
                return (
                    "semantic_unknown_field",
                    "A semantic subject field is not current for its resource.",
                    {"field_name": field.field_name, "resource_id": field.resource_id},
                )
        return await self._evidence_issue(agent_id, annotation)

    async def _evidence_issue(
        self,
        agent_id: str,
        annotation: SemanticAnnotation,
    ) -> tuple[str, str, Mapping[str, object]] | None:
        for evidence in annotation.evidence:
            position = evidence.message_position
            assert position is not None
            try:
                transcript = await self._store.load(evidence.run_id)
            except KeyError:
                return (
                    "semantic_invalid_evidence",
                    "Semantic evidence references an unknown run.",
                    {"run_id": evidence.run_id},
                )
            if transcript.run.agent_id != agent_id or position >= len(
                transcript.messages
            ):
                return (
                    "semantic_invalid_evidence",
                    "Semantic evidence references an unavailable transcript message.",
                    {"run_id": evidence.run_id, "message_position": position},
                )
            message = transcript.messages[position]
            if evidence.kind in {
                SemanticEvidenceKind.USER_ASSERTION,
                SemanticEvidenceKind.USER_CONFIRMATION,
            }:
                if message.role is not MessageRole.USER:
                    return (
                        "semantic_invalid_evidence",
                        "User semantic evidence must reference an exact user message.",
                        {"run_id": evidence.run_id, "message_position": position},
                    )
                continue
            if message.role is not MessageRole.TOOL:
                return (
                    "semantic_invalid_evidence",
                    "Tool-result evidence must reference an exact tool-result message.",
                    {"run_id": evidence.run_id, "message_position": position},
                )
            result = next(
                (
                    block
                    for block in message.content
                    if isinstance(block, ToolResultBlock)
                    and block.call_id == evidence.tool_call_id
                ),
                None,
            )
            if (
                result is None
                or result.is_error
                or result.output.get("kind")
                not in {
                    "data.query_result",
                }
            ):
                return (
                    "semantic_invalid_evidence",
                    "Tool-result evidence must reference a successful validated data "
                    "read.",
                    {
                        "run_id": evidence.run_id,
                        "tool_call_id": evidence.tool_call_id,
                    },
                )
        return None

    async def _validate_read_scope(
        self,
        run: RunInput,
        capability: Capability,
        arguments: Mapping[str, object],
    ) -> None:
        resource_ids: tuple[object, ...] = ()
        if capability.id == SEMANTIC_LIST_CAPABILITY_ID:
            resource_ids = (arguments.get("resource_id"),)
        elif capability.id == SEMANTIC_SAVE_CAPABILITY_ID:
            subject = arguments.get("subject")
            raw = subject.get("resource_ids") if isinstance(subject, Mapping) else ()
            resource_ids = raw if isinstance(raw, tuple) else ()
        requested = tuple(item for item in resource_ids if isinstance(item, str))
        if not requested:
            return
        source_id = arguments.get("source_id")
        try:
            readable = await self._catalog.readable_resource_ids(
                run.agent_id,
                ((source_id,) if isinstance(source_id, str) else ()),
                requested,
            )
        except SourcePermissionStateError as error:
            raise CapabilityInputError(
                "source_permission_state_invalid",
                "Stored source permission state is missing or invalid.",
            ) from error
        unreadable = tuple(item for item in requested if item not in readable)
        if unreadable:
            if capability.id == SEMANTIC_SAVE_CAPABILITY_ID and (
                await self._permitted(run, arguments, unreadable)
            ):
                raise CapabilityInputError(
                    "semantic_unknown_resource", _UNCATALOGED_TABLE
                )
            raise CapabilityInputError(
                "resource_read_not_allowed",
                "The requested resource is not available for reading.",
            )

    async def _permitted(
        self,
        run: RunInput,
        arguments: Mapping[str, object],
        resource_ids: tuple[str, ...],
    ) -> bool:
        """True when the run's read permission covers every table, cataloged or not."""

        subject = cast(Mapping[str, object], arguments["subject"])
        try:
            access = await self._catalog.source_read_access(
                run.agent_id, cast(tuple[str, ...], subject["source_ids"])
            )
        except SourcePermissionStateError:
            return False
        return all(
            any(scope is None or item in scope for scope in access.values())
            for item in resource_ids
        )

    async def _validate_source_scope(
        self,
        run: RunInput,
        capability: Capability,
        arguments: Mapping[str, object],
    ) -> None:
        scope = await resolve_effective_source_scope(run, self._catalog)
        selected_source_ids = scope.source_ids
        supplied = arguments.get("source_id")
        if supplied is not None and supplied not in selected_source_ids:
            raise CapabilityInputError(
                "source_scope_violation",
                "This run can only access the effective source scope.",
                {
                    "allowed_source_ids": tuple(sorted(selected_source_ids)),
                    "requested_source_id": supplied,
                },
            )
        if capability.id == SEMANTIC_SAVE_CAPABILITY_ID:
            subject = arguments.get("subject")
            source_ids = (
                subject.get("source_ids") if isinstance(subject, Mapping) else None
            )
            if (
                not isinstance(source_ids, tuple)
                or not set(source_ids) <= selected_source_ids
            ):
                raise CapabilityInputError(
                    "source_scope_violation",
                    "A semantic write must stay within the effective source scope.",
                    {"allowed_source_ids": tuple(sorted(selected_source_ids))},
                )
        referenced: tuple[object, ...] = ()
        if capability.id in {
            SEMANTIC_VIEW_CAPABILITY_ID,
            SEMANTIC_DELETE_CAPABILITY_ID,
        }:
            referenced = (arguments.get("id"),)
        elif capability.id == SEMANTIC_SAVE_CAPABILITY_ID:
            referenced = (arguments.get("id"), arguments.get("supersedes_id"))
        ids = tuple(item for item in referenced if isinstance(item, str))
        if not ids:
            return
        current = {
            item.id: item
            for item in await self._store.list_semantic_annotations(run.agent_id)
        }
        for annotation_id in ids:
            annotation = current.get(annotation_id)
            if (
                annotation is not None
                and not set(annotation.subject.source_ids) <= selected_source_ids
            ):
                raise CapabilityInputError(
                    "source_scope_violation",
                    "This run can only access semantic annotations from the effective source scope.",
                    {
                        "annotation_id": annotation_id,
                        "allowed_source_ids": tuple(sorted(selected_source_ids)),
                    },
                )

    async def _maintenance_requested(self, run: RunInput) -> bool:
        # Semantic notes advise: a failing catalog only leaves their review for later.
        try:
            views = await self._current_views(run.agent_id)
        except CatalogStoreError:
            return False
        if not any(
            view.requires_revalidation
            or view.state is SemanticAnnotationState.DUPLICATE
            or bool(view.duplicate_ids)
            for view in views
        ):
            return False
        selected_ids = tuple(
            resource_id
            for view in views
            for resource_id in view.annotation.subject.resource_ids
        )
        return semantic_maintenance_intersects(
            views,
            selected_resource_ids=selected_ids,
            query=run.message,
        )


def _identifier_schema() -> dict[str, object]:
    return {
        "type": "string",
        "pattern": "^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$",
        "minLength": 1,
        "maxLength": _IDENTIFIER_MAX_CHARACTERS,
    }


def _digest_schema() -> dict[str, object]:
    return {
        "type": "string",
        "pattern": "^[0-9a-f]{64}$",
        "minLength": 64,
        "maxLength": 64,
    }


def _kind_schema() -> dict[str, object]:
    return {
        "type": "string",
        "enum": [item.value for item in SemanticKind],
    }


def _id_input_schema() -> dict[str, object]:
    return {
        "type": "object",
        "properties": {"id": _identifier_schema()},
        "required": ["id"],
        "additionalProperties": False,
    }


def _save_input_schema() -> dict[str, object]:
    # Nested IDs keep a compact rule; annotation validation checks their exact
    # identifier form before the approval card.
    identifier = {"type": "string", "maxLength": _IDENTIFIER_MAX_CHARACTERS}
    return {
        "type": "object",
        "properties": {
            "id": _identifier_schema(),
            "subject": {
                "type": "object",
                "properties": {
                    "source_ids": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": SEMANTIC_MAX_RESOURCES,
                        "uniqueItems": True,
                        "items": source_id_schema(),
                    },
                    "resource_ids": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": SEMANTIC_MAX_RESOURCES,
                        "uniqueItems": True,
                        "items": resource_id_schema(),
                    },
                    "fields": {
                        "type": "array",
                        "maxItems": SEMANTIC_MAX_FIELDS,
                        "uniqueItems": True,
                        "items": {
                            "type": "object",
                            "properties": {
                                "resource_id": resource_id_schema(),
                                "field_name": {
                                    "type": "string",
                                    "minLength": 1,
                                    "maxLength": _FIELD_NAME_MAX_CHARACTERS,
                                },
                            },
                            "required": ["resource_id", "field_name"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["source_ids", "resource_ids", "fields"],
                "additionalProperties": False,
            },
            "kind": _kind_schema(),
            "statement": {
                "type": "string",
                "minLength": 1,
                "maxLength": SEMANTIC_STATEMENT_MAX_CHARACTERS,
            },
            "evidence": {
                "type": "array",
                "minItems": 1,
                "maxItems": SEMANTIC_MAX_EVIDENCE,
                "uniqueItems": True,
                "items": {
                    "type": "object",
                    "properties": {
                        "kind": {
                            "type": "string",
                            "enum": [item.value for item in SemanticEvidenceKind],
                        },
                        "result_ref": {
                            **identifier,
                            "description": "tool_result only, like r3.",
                        },
                        "note": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": _EVIDENCE_NOTE_MAX_CHARACTERS,
                        },
                    },
                    "required": ["kind"],
                    "additionalProperties": False,
                },
            },
            "supersedes_id": identifier,
        },
        "required": ["subject", "kind", "statement", "evidence"],
        "additionalProperties": False,
    }


__all__ = [
    "ResourceRevisionBinding",
    "SEMANTIC_DELETE_CAPABILITY_ID",
    "SEMANTIC_DELETE_EXECUTOR_ID",
    "SEMANTIC_DELETE_OUTPUT_KIND",
    "SEMANTIC_LIST_CAPABILITY_ID",
    "SEMANTIC_LIST_EXECUTOR_ID",
    "SEMANTIC_LIST_OUTPUT_KIND",
    "SEMANTIC_MAX_ANNOTATIONS",
    "SEMANTIC_MAX_EVIDENCE",
    "SEMANTIC_MAX_FIELDS",
    "SEMANTIC_MAX_RESOURCES",
    "SEMANTIC_MAX_REVISION_BINDINGS",
    "SEMANTIC_MAINTENANCE_MAX_NOTICES",
    "SEMANTIC_RECALL_MAX_ANNOTATIONS",
    "SEMANTIC_RECALL_MAX_UTF8_BYTES",
    "SEMANTIC_SAVE_ACTION_ARGUMENT",
    "SEMANTIC_SAVE_CAPABILITY_ID",
    "SEMANTIC_SAVE_DESCRIPTION",
    "SEMANTIC_SAVE_EXECUTOR_ID",
    "SEMANTIC_SAVE_OUTPUT_KIND",
    "SEMANTIC_SAVE_TOOL_NAME",
    "SEMANTIC_STATEMENT_MAX_CHARACTERS",
    "SEMANTIC_STATEMENT_MAX_UTF8_BYTES",
    "SEMANTIC_VIEW_CAPABILITY_ID",
    "SEMANTIC_VIEW_DESCRIPTION",
    "SEMANTIC_VIEW_EXECUTOR_ID",
    "SEMANTIC_VIEW_OUTPUT_KIND",
    "SEMANTIC_VIEW_TOOL_NAME",
    "SemanticAnnotation",
    "SemanticAnnotationState",
    "SemanticAnnotationView",
    "SemanticDeclarations",
    "SemanticDigestMismatchError",
    "SemanticEvidence",
    "SemanticEvidenceKind",
    "SemanticFieldReference",
    "SemanticKind",
    "SemanticNotFoundError",
    "SemanticResourceFact",
    "SemanticSubject",
    "SemanticValidationError",
    "carry_renames",
    "inspect_semantic_annotations",
    "render_semantic_annotation",
    "render_semantic_recall",
    "semantic_duplicate_identity",
    "semantic_maintenance_intersects",
    "semantic_annotation_from_mapping",
    "semantic_annotation_sha256",
    "semantic_annotation_to_mapping",
    "semantic_declarations",
]
