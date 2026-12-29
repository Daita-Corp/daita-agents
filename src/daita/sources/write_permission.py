"""The stored permission every relational write backend rechecks before it writes."""

from __future__ import annotations

from ..domains.data.sql import WriteFacts, denied_relations, write_permission_issue
from ..storage.sqlite_records import (
    RelationalWriteScope,
    SourcePermissionStateError,
    relational_write_authorization_fingerprint,
)
from .errors import RelationalWriteError
from .models import SourceRegistration
from .protocols import SourcePermissionStore


async def writable_source(
    sources: SourcePermissionStore,
    agent_id: str,
    source_id: str,
    *,
    adapter_id: str,
    label: str,
) -> SourceRegistration:
    registration = await sources.load_source(agent_id, source_id)
    if (
        registration is None
        or registration.agent_id != agent_id
        or registration.id != source_id
        or not registration.active
        or registration.adapter_id != adapter_id
    ):
        raise RelationalWriteError(
            "write_source_not_available",
            f"The selected source is not an active {label} source owned by this agent.",
        )
    return registration


async def current_write_scope(
    sources: SourcePermissionStore,
    registration: SourceRegistration,
    facts: WriteFacts,
) -> RelationalWriteScope:
    """Recheck stored permission: it can change while a write waits."""

    try:
        scopes = await sources.list_relational_write_scopes(
            registration.agent_id, registration.id
        )
        read_scope = await sources.load_source_read_scope(
            registration.agent_id, registration.id
        )
    except SourcePermissionStateError:
        raise RelationalWriteError(
            "source_permission_state_invalid",
            "Stored source permission state is missing or invalid.",
        ) from None
    scope = next(
        (item for item in scopes if item.resource_id == facts.resource_id), None
    )
    denied = denied_relations(facts, read_scope)  # type: ignore[arg-type]
    if scope is None or denied is None or denied:
        raise RelationalWriteError(
            "resource_write_not_allowed",
            f"{facts.table} no longer has the permission this write needs.",
        )
    if scope.authorization_fingerprint != relational_write_authorization_fingerprint(
        source=registration, scope=scope
    ):
        raise RelationalWriteError(
            "source_permission_state_invalid",
            "Stored source permission state is missing or invalid.",
        )
    if write_permission_issue(scope, facts) is not None:
        raise RelationalWriteError(
            "resource_write_not_allowed",
            f"{facts.table} no longer has the permission this write needs.",
        )
    return scope


__all__ = ["current_write_scope", "writable_source"]
