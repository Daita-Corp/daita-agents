"""One table's write readiness: secret-free facts any writable source type reports."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .._json import FrozenJsonObject

READINESS_ROLE_KEYS = (
    "superuser",
    "bypass_rls",
    "create_database",
    "create_role",
    "replication",
)
READINESS_PRIVILEGE_KEYS = (
    "database_connect",
    "schema_usage",
    "table_select",
    "requested_columns_insert",
    "requested_columns_update",
    "table_delete",
)
READINESS_RELATION_KEYS = (
    "exists",
    "base_table",
    "partition",
    "inheritance",
    "row_level_security",
    "force_row_level_security",
    "user_triggers",
    "rewrite_rules",
)
# A published remediation value, kept as it was when PostgreSQL was the only writer.
UNWRITABLE_SOURCE_REMEDIATION = "attach_active_postgresql_source"


@dataclass(frozen=True, slots=True)
class RelationalWriteReadiness:
    """Bounded, secret-free readiness facts for one table's stored write scope."""

    source_id: str
    table: str
    allowed_operations: tuple[str, ...]
    daita_scope_ready: bool
    ready_for_preview: bool
    proves_execution: bool
    role_attributes: FrozenJsonObject
    privileges: FrozenJsonObject
    relation: FrozenJsonObject
    rejection_codes: tuple[str, ...]
    remediation_categories: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.proves_execution:
            raise ValueError("readiness can never prove a future execution")
        if self.ready_for_preview != (not self.rejection_codes):
            raise ValueError("readiness status must agree with rejection codes")

    def to_mapping(self) -> dict[str, object]:
        """Return the one safe representation shared by API, CLI, and TUI."""

        return {
            "source_id": self.source_id,
            "table": self.table,
            "allowed_operations": self.allowed_operations,
            "daita_scope_ready": self.daita_scope_ready,
            "ready_for_preview": self.ready_for_preview,
            "proves_execution": self.proves_execution,
            "role_attributes": self.role_attributes.to_dict(),
            "privileges": self.privileges.to_dict(),
            "relation": self.relation.to_dict(),
            "rejection_codes": self.rejection_codes,
            "remediation_categories": self.remediation_categories,
        }


def write_readiness(
    source_id: str,
    table: str,
    operations: tuple[str, ...],
    *,
    scope_ready: bool = False,
    role: Mapping[str, object] | None = None,
    privileges: Mapping[str, object] | None = None,
    relation: Mapping[str, object] | None = None,
    rejections: tuple[str, ...],
    remediation: tuple[str, ...],
) -> RelationalWriteReadiness:
    """Build a readiness record; a ``relation`` given means the table was found."""

    role_facts: dict[str, object] = dict.fromkeys(READINESS_ROLE_KEYS)
    privilege_facts: dict[str, object] = dict.fromkeys(READINESS_PRIVILEGE_KEYS)
    relation_facts: dict[str, object] = dict.fromkeys(READINESS_RELATION_KEYS)
    relation_facts["exists"] = relation is not None
    role_facts.update(role or {})
    privilege_facts.update(privileges or {})
    relation_facts.update(relation or {})
    return RelationalWriteReadiness(
        source_id=source_id,
        table=table,
        allowed_operations=operations,
        daita_scope_ready=scope_ready,
        ready_for_preview=not rejections,
        proves_execution=False,
        role_attributes=FrozenJsonObject.from_mapping(role_facts),
        privileges=FrozenJsonObject.from_mapping(privilege_facts),
        relation=FrozenJsonObject.from_mapping(relation_facts),
        rejection_codes=tuple(dict.fromkeys(rejections)),
        remediation_categories=tuple(dict.fromkeys(remediation)),
    )


def unwritable_source_readiness(source_id: str, table: str) -> RelationalWriteReadiness:
    """The record for a source that no write backend can write."""

    return write_readiness(
        source_id,
        table,
        (),
        rejections=("write_source_not_available",),
        remediation=(UNWRITABLE_SOURCE_REMEDIATION,),
    )


__all__ = [
    "RelationalWriteReadiness",
    "unwritable_source_readiness",
    "write_readiness",
]
