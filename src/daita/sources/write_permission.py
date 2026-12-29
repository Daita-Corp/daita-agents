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


def _not_allowed(facts: WriteFacts) -> RelationalWriteError:
    return RelationalWriteError(
        "resource_write_not_allowed",
        f"{facts.table} no longer has the permission this write needs.",
    )


async def readable_write_scopes(
    sources: SourcePermissionStore,
    registration: SourceRegistration,
    facts: WriteFacts,
) -> tuple[RelationalWriteScope, ...]:
    """The source's write scopes, once every table this write names is readable."""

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
    denied = denied_relations(facts, read_scope)  # type: ignore[arg-type]
    if denied is None or denied:
        raise _not_allowed(facts)
    return scopes


async def current_write_scope(
    sources: SourcePermissionStore,
    registration: SourceRegistration,
    facts: WriteFacts,
) -> RelationalWriteScope:
    """Recheck stored permission: it can change while a write waits."""

    scope = next(
        (
            item
            for item in await readable_write_scopes(sources, registration, facts)
            if item.resource_id == facts.resource_id
        ),
        None,
    )
    if scope is None:
        raise _not_allowed(facts)
    if scope.authorization_fingerprint != relational_write_authorization_fingerprint(
        source=registration, scope=scope
    ):
        raise RelationalWriteError(
            "source_permission_state_invalid",
            "Stored source permission state is missing or invalid.",
        )
    if write_permission_issue(scope, facts) is not None:
        raise _not_allowed(facts)
    return scope


__all__ = ["current_write_scope", "readable_write_scopes", "writable_source"]
