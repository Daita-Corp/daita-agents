"""Encode and decode what a person allowed without asking."""

from __future__ import annotations

from ..._json import FrozenJsonObject
from ...grants import (
    ActionGrant,
    ConversationPermissions,
    Grant,
    TableWriteGrant,
)
from ...llm.models import ModelSensitivity
from .common import (
    JsonValue,
    dump_payload,
    load_payload,
    mapping,
    plain_encode,
    record,
    record_fields,
    sequence,
    text,
)


def encode_grant(value: Grant) -> dict[str, JsonValue]:
    if isinstance(value, ActionGrant):
        return record(
            "ActionGrant",
            {
                "capability_id": value.capability_id,
                "tool_name": value.tool_name,
                "server": value.server,
                "tool": value.tool,
                "fixed": plain_encode(value.fixed),
                "may_change": list(value.may_change),
                "permission_fingerprint": value.permission_fingerprint,
            },
        )
    return record(
        "TableWriteGrant",
        {
            "source_id": value.source_id,
            "resource_id": value.resource_id,
            "table": value.table,
            "operations": list(value.operations),
            "permission_fingerprint": value.permission_fingerprint,
        },
    )


def decode_grant(value: JsonValue) -> Grant:
    if isinstance(value, dict) and value.get("__record__") == "ActionGrant":
        fields = record_fields(
            value,
            "ActionGrant",
            (
                "capability_id",
                "tool_name",
                "server",
                "tool",
                "fixed",
                "may_change",
                "permission_fingerprint",
            ),
        )
        return ActionGrant(
            capability_id=text(fields["capability_id"], "grant capability"),
            tool_name=text(fields["tool_name"], "grant tool name"),
            server=text(fields["server"], "grant server"),
            tool=text(fields["tool"], "grant tool"),
            fixed=FrozenJsonObject.from_mapping(
                mapping(fields["fixed"], "grant fixed arguments")
            ),
            may_change=_text_sequence(fields["may_change"], "grant may_change"),
            permission_fingerprint=text(
                fields["permission_fingerprint"], "grant permission"
            ),
        )
    fields = record_fields(
        value,
        "TableWriteGrant",
        ("source_id", "resource_id", "table", "operations", "permission_fingerprint"),
    )
    return TableWriteGrant(
        source_id=text(fields["source_id"], "grant source"),
        resource_id=text(fields["resource_id"], "grant resource"),
        table=text(fields["table"], "grant table"),
        operations=_text_sequence(fields["operations"], "grant operations"),
        permission_fingerprint=text(
            fields["permission_fingerprint"], "grant permission"
        ),
    )


def _text_sequence(value: JsonValue, name: str) -> tuple[str, ...]:
    return tuple(text(item, name) for item in sequence(value, name))


def encode_conversation_permissions(value: ConversationPermissions) -> str:
    if not isinstance(value, ConversationPermissions):
        raise TypeError("permissions codec requires ConversationPermissions")
    return dump_payload(
        record(
            "ConversationPermissions",
            {
                "grants": [encode_grant(item) for item in value.grants],
                "sensitivity": value.sensitivity.value,
            },
        )
    )


def decode_conversation_permissions(
    value: str, *, agent_id: str, conversation_id: str
) -> ConversationPermissions:
    fields = record_fields(
        load_payload(value), "ConversationPermissions", ("grants", "sensitivity")
    )
    return ConversationPermissions(
        agent_id=agent_id,
        conversation_id=conversation_id,
        grants=tuple(
            decode_grant(item)
            for item in sequence(fields["grants"], "conversation permissions")
        ),
        sensitivity=ModelSensitivity(
            text(fields["sensitivity"], "permissions sensitivity")
        ),
    )
