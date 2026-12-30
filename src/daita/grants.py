"""What a person let a routine or a conversation do without asking.

One set of types, matching, checks and card text for both. A grant adds no
permission: the table's or action's own permission still decides, and a grant
applies only while that permission is the one it was given under.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, cast

from ._json import FrozenJsonObject, canonical_json
from .adapters.mcp import (
    MCPBindingState,
    MCPServerBinding,
    MCPToolBinding,
    mcp_action_fingerprint,
)
from .capabilities import OperationalEffect
from .llm.models import ModelSensitivity

if TYPE_CHECKING:
    from .storage.sqlite_records import RelationalWriteScope

WRITE_OPERATIONS = ("insert", "update", "delete")
# The most one routine or conversation holds.
MAX_GRANTS = 64
# The size of the largest approval card, so whatever a card showed can be allowed.
MAX_ACTION_GRANT_BYTES = 64 * 1024
# Half of what a run's payload may hold.
# shortcut: a run allowed more than this is not told which actions; its grants
# still apply. List the tool names alone if anyone ever gets there.
_MAX_TOLD_ACTIONS_BYTES = 32 * 1024
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}\Z")


def bounded_text(
    value: str,
    name: str,
    *,
    maximum: int = 1_024,
    single_line: bool = True,
) -> None:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or len(value) > maximum
        or "\x00" in value
        or (single_line and any(character in "\r\n" for character in value))
    ):
        raise ValueError(f"{name} must be bounded non-empty text")


def require_digest(value: str, name: str) -> None:
    if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
        raise ValueError(f"{name} must be a canonical sha256 digest")


def text_digest(value: str) -> str:
    """Return the canonical digest of one text."""

    return "sha256:" + sha256(value.encode("utf-8")).hexdigest()


def write_operations(value: object, name: str) -> tuple[str, ...]:
    if (
        not isinstance(value, (list, tuple))
        or not value
        or len(set(value)) != len(value)
        or not set(value) <= set(WRITE_OPERATIONS)
    ):
        raise ValueError(f"{name} must list insert, update or delete once each")
    return tuple(item for item in WRITE_OPERATIONS if item in value)


def action_arguments(
    fixed: object, may_change: object
) -> tuple[FrozenJsonObject, tuple[str, ...]]:
    if not isinstance(fixed, Mapping):
        raise ValueError("an action's fixed arguments must be an object")
    if not isinstance(may_change, (list, tuple)) or any(
        not isinstance(name, str) or not name for name in may_change
    ):
        raise ValueError("an action's may_change must list argument names")
    if len(set(may_change)) != len(may_change) or set(may_change) & set(fixed):
        raise ValueError("an action's arguments are either fixed or may change, once")
    frozen = FrozenJsonObject.from_mapping(fixed)
    size = len(canonical_json((frozen, tuple(may_change))).encode("utf-8"))
    if size > MAX_ACTION_GRANT_BYTES:
        raise ValueError("an action's fixed arguments are too large")
    return frozen, tuple(sorted(may_change))


@dataclass(frozen=True, slots=True)
class TableWriteGrant:
    """Writes to one table that a person let be made without asking.

    It adds no permission: the table's own write permission still decides, and
    the grant applies only while that permission is the one it was given under.
    """

    source_id: str
    resource_id: str
    table: str
    operations: tuple[str, ...]
    permission_fingerprint: str

    def __post_init__(self) -> None:
        bounded_text(self.source_id, "grant source_id")
        bounded_text(self.resource_id, "grant resource_id")
        bounded_text(self.table, "grant table")
        require_digest(self.permission_fingerprint, "grant permission_fingerprint")
        object.__setattr__(
            self, "operations", write_operations(self.operations, "grant operations")
        )

    @property
    def label(self) -> str:
        return self.table

    @property
    def digest(self) -> str:
        """The identity a receipt records for the grant that allowed its write."""

        return text_digest(
            canonical_json({name: getattr(self, name) for name in self.__slots__})
        )

    def covers(self, facts: Mapping[str, object]) -> bool:
        """Whether this grant allows the write a domain described as ``facts``."""

        operations = set(cast(Iterable[str], facts.get("operations", ())))
        return (
            facts.get("source_id") == self.source_id
            and facts.get("resource_id") == self.resource_id
            and facts.get("permission_fingerprint") == self.permission_fingerprint
            and bool(operations)
            and operations <= set(self.operations)
        )


@dataclass(frozen=True, slots=True)
class ActionGrant:
    """Calls to one MCP action that a person let be made without asking.

    A call must send every ``fixed`` argument with exactly that value, and any
    other argument only when ``may_change`` names it. It adds no permission: the
    action must still be enabled, and the grant applies only while the server
    and the tool are the ones it was given for.
    """

    capability_id: str
    # The name the model calls it by, then what a person knows it as.
    tool_name: str
    server: str
    tool: str
    fixed: FrozenJsonObject
    may_change: tuple[str, ...]
    permission_fingerprint: str

    def __post_init__(self) -> None:
        bounded_text(self.capability_id, "grant capability_id")
        bounded_text(self.tool_name, "grant tool_name")
        bounded_text(self.server, "grant server")
        bounded_text(self.tool, "grant tool")
        require_digest(self.permission_fingerprint, "grant permission_fingerprint")
        fixed, may_change = action_arguments(self.fixed, self.may_change)
        object.__setattr__(self, "fixed", fixed)
        object.__setattr__(self, "may_change", may_change)

    @property
    def label(self) -> str:
        return f"{self.server}, {self.tool}"

    @property
    def digest(self) -> str:
        """The identity a receipt records for the grant that allowed its call."""

        return text_digest(
            canonical_json({name: getattr(self, name) for name in self.__slots__})
        )

    def covers(self, facts: Mapping[str, object]) -> bool:
        """Whether this grant allows the call a domain described as ``facts``."""

        arguments = facts.get("arguments")
        return (
            facts.get("capability_id") == self.capability_id
            and facts.get("permission_fingerprint") == self.permission_fingerprint
            and isinstance(arguments, Mapping)
            and not self.differing(arguments)
        )

    def differing(self, arguments: Mapping[str, object]) -> tuple[str, ...]:
        """The arguments that keep a call from being the one allowed, by name."""

        return (
            *(
                name
                for name, value in self.fixed.items()
                # As JSON, so that 1 and true stay different values.
                if name not in arguments
                or canonical_json(arguments[name]) != canonical_json(value)
            ),
            *sorted(set(arguments) - {*self.fixed, *self.may_change}),
        )


Grant: TypeAlias = TableWriteGrant | ActionGrant


def grant_target(grant: Grant) -> tuple[str, str]:
    """What a routine or conversation holds at most one grant for."""

    if isinstance(grant, TableWriteGrant):
        return grant.resource_id, ""
    return grant.capability_id, canonical_json(grant.fixed)


def sorted_grants(grants: Iterable[Grant]) -> tuple[Grant, ...]:
    return tuple(sorted(grants, key=grant_target))


def covering(grants: Iterable[Grant], facts: Mapping[str, object]) -> str | None:
    """The digest of the first grant that covers the write, if any does."""

    return next((item.digest for item in grants if item.covers(facts)), None)


def _asked_grant(facts: Mapping[str, object]) -> Grant:
    values = cast(dict[str, Any], dict(facts))
    if "arguments" not in values:
        return TableWriteGrant(**values)
    arguments = values.pop("arguments")
    may_change = values.pop("may_change", ())
    return ActionGrant(
        **values,
        fixed=FrozenJsonObject.from_mapping(
            {name: item for name, item in arguments.items() if name not in may_change}
        ),
        may_change=may_change,
    )


def why_asked(grants: Iterable[Grant], facts: Mapping[str, object]) -> str | None:
    """Why an action that was allowed asks again, for its card."""

    held = [
        item
        for item in grants
        if isinstance(item, ActionGrant)
        # By name: a server connected again has new IDs.
        and (item.server, item.tool) == (facts.get("server"), facts.get("tool"))
    ]
    arguments = facts.get("arguments")
    if not held or not isinstance(arguments, Mapping):
        return None
    current = [
        item.differing(arguments)
        for item in held
        if item.permission_fingerprint == facts.get("permission_fingerprint")
    ]
    if not current:
        return "Asking because the action or its server changed since you allowed it."
    names = min(current, key=len)
    # Quoted and cut: a call may name an argument whatever it likes.
    shown = ", ".join(canonical_json(name[:40]) for name in names[:3])
    if len(names) > 3:
        shown += f" and {len(names) - 3} more"
    verb = "is" if len(names) == 1 else "are"
    return f"Asking because {shown} {verb} different from what you allowed."


def always_allow_offer(
    facts: Mapping[str, object],
) -> tuple[str, tuple[str, ...]]:
    """What a card's "always allow" says it covers, and the arguments to mark."""

    if "arguments" in facts:
        names = tuple(cast(Mapping[str, object], facts["arguments"]))
        return (
            f"call {facts['tool']} on {facts['server']}"
            + (" with the values you keep fixed" if names else ""),
            names,
        )
    verbs = " and ".join(cast(tuple[str, ...], facts["operations"]))
    return f"{verbs} rows in {facts['table']}", ()


def allowing(
    grants: tuple[Grant, ...], facts: Mapping[str, object]
) -> tuple[Grant, ...]:
    """``grants`` with one that also covers what ``facts`` describe.

    An action's facts also carry ``may_change``, the arguments the person let
    later calls vary. A grant for the same target keeps what it allowed only
    while its permission is still the current one; a lapsed one is replaced by
    what was just shown.
    """

    asked = _asked_grant(facts)
    held = next(
        (item for item in grants if grant_target(item) == grant_target(asked)), None
    )
    if held is not None and held.permission_fingerprint == asked.permission_fingerprint:
        if isinstance(asked, TableWriteGrant):
            assert isinstance(held, TableWriteGrant)
            asked = replace(
                asked, operations=tuple({*held.operations, *asked.operations})
            )
        else:
            assert isinstance(held, ActionGrant)
            asked = replace(
                asked, may_change=tuple({*held.may_change, *asked.may_change})
            )
    return sorted_grants((*(item for item in grants if item is not held), asked))


def without_table(
    grants: tuple[Grant, ...], source_id: str, resource_id: str
) -> tuple[Grant, ...]:
    """``grants`` less any for writing this one table."""

    return tuple(
        item
        for item in grants
        if not isinstance(item, TableWriteGrant)
        or (item.source_id, item.resource_id) != (source_id, resource_id)
    )


class GrantStore(Protocol):
    async def list_relational_write_scopes(
        self, agent_id: str, source_id: str
    ) -> tuple[RelationalWriteScope, ...]: ...

    async def list_mcp_bindings(
        self, agent_id: str
    ) -> tuple[MCPServerBinding, ...]: ...


WriteScopes: TypeAlias = Mapping[str, "RelationalWriteScope"]
Actions: TypeAlias = Mapping[str, tuple[MCPServerBinding, MCPToolBinding]]


async def enabled_writes(
    store: GrantStore, agent_id: str, source_ids: Iterable[str]
) -> dict[str, RelationalWriteScope]:
    """The tables a person enabled for writing in these sources, by table ID."""

    return {
        scope.resource_id: scope
        for source_id in source_ids
        for scope in await store.list_relational_write_scopes(agent_id, source_id)
    }


async def enabled_actions(
    store: GrantStore, agent_id: str
) -> dict[str, tuple[MCPServerBinding, MCPToolBinding]]:
    """The MCP actions a person enabled, by the name the model calls them."""

    return {
        tool.local_name: (binding, tool)
        for binding in await store.list_mcp_bindings(agent_id)
        if binding.state is MCPBindingState.ACTIVE
        for tool in binding.tools
        if tool.operational_effect is not OperationalEffect.NONE
    }


def applies(grant: Grant, scopes: WriteScopes, actions: Actions) -> bool:
    """Whether the permission a grant was given under is still the current one."""

    if isinstance(grant, TableWriteGrant):
        scope = scopes.get(grant.resource_id)
        return (
            scope is not None
            and scope.authorization_fingerprint == grant.permission_fingerprint
        )
    current = actions.get(grant.tool_name)
    return (
        current is not None
        and mcp_action_fingerprint(*current) == grant.permission_fingerprint
    )


async def lapsed(
    store: GrantStore, agent_id: str, grants: tuple[Grant, ...]
) -> tuple[Grant, ...]:
    """The grants that ask again, because a permission they rest on changed."""

    scopes = await enabled_writes(
        store,
        agent_id,
        sorted(
            {item.source_id for item in grants if isinstance(item, TableWriteGrant)}
        ),
    )
    actions = (
        await enabled_actions(store, agent_id)
        if any(isinstance(item, ActionGrant) for item in grants)
        else {}
    )
    return tuple(item for item in grants if not applies(item, scopes, actions))


def write_text(
    grant: TableWriteGrant, names: Mapping[str, str], scopes: WriteScopes
) -> str:
    text = (
        f"{names.get(grant.source_id, grant.source_id)}, {grant.table}: "
        + ", ".join(grant.operations)
    )
    if not applies(grant, scopes, {}):
        return text + " (asks: the table's write permission changed)"
    return text + f", up to {scopes[grant.resource_id].max_rows} rows per write"


def action_card(grant: ActionGrant, actions: Actions) -> dict[str, object]:
    return {
        "action": grant.label
        + (
            ""
            if applies(grant, {}, actions)
            else " (asks: the server or the action changed)"
        ),
        "always": grant.fixed or "Nothing is fixed",
        "may_change": grant.may_change or "Nothing else",
    }


def actions_projection(grants: Iterable[Grant]) -> tuple[dict[str, object], ...]:
    """The MCP actions taken unasked, in the shape ``allow_actions`` takes."""

    return tuple(
        {"tool": grant.tool_name, "fixed": grant.fixed, "may_change": grant.may_change}
        for grant in grants
        if isinstance(grant, ActionGrant)
    )


def actions_to_tell(grants: Iterable[Grant]) -> dict[str, object]:
    """The actions as a run's payload names them, or nothing.

    A run needs the exact fixed values, or it would ask for want of them. This
    only informs it: the grants themselves decide.
    """

    actions = actions_projection(grants)
    if (
        not actions
        or len(canonical_json(actions).encode("utf-8")) > _MAX_TOLD_ACTIONS_BYTES
    ):
        return {}
    return {"actions_without_asking": actions}


@dataclass(frozen=True, slots=True)
class ConversationPermissions:
    """What a person allowed in one conversation, for its chat, jobs and sub-runs."""

    agent_id: str
    conversation_id: str
    grants: tuple[Grant, ...] = ()
    # The highest of the calls the fixed values came from: a run told them
    # must be at least this sensitive.
    sensitivity: ModelSensitivity = ModelSensitivity.PUBLIC

    def __post_init__(self) -> None:
        bounded_text(self.agent_id, "permissions agent_id")
        bounded_text(self.conversation_id, "permissions conversation_id")
        grants = tuple(self.grants)
        if any(not isinstance(item, (TableWriteGrant, ActionGrant)) for item in grants):
            raise TypeError("conversation permissions are invalid")
        if len(grants) > MAX_GRANTS or len({grant_target(item) for item in grants}) != (
            len(grants)
        ):
            raise ValueError("permissions repeat a target or exceed their bound")
        if not isinstance(self.sensitivity, ModelSensitivity):
            raise TypeError("permissions sensitivity is invalid")
        object.__setattr__(self, "grants", grants)

    def allowing(
        self, facts: Mapping[str, object], sensitivity: ModelSensitivity
    ) -> ConversationPermissions:
        return replace(
            self,
            grants=allowing(self.grants, facts),
            sensitivity=(
                max(self.sensitivity, sensitivity, key=lambda item: item.routing_rank)
                if "arguments" in facts
                else self.sensitivity
            ),
        )

    def without(self, digest: str) -> ConversationPermissions:
        return replace(
            self, grants=tuple(item for item in self.grants if item.digest != digest)
        )


@dataclass(frozen=True, slots=True)
class ConversationPermission:
    """One thing a conversation does without asking, as a person sees and revokes it."""

    permission_id: str
    # The table's source, by name; None for an MCP action, which names its server.
    source: str | None
    grant: Grant
    # It asks again: the table's or action's own permission changed.
    lapsed: bool
