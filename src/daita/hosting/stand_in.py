"""Run one command from an outside agent without calling a model.

An outside agent (any program that runs ``daita query``) does its own thinking.
Its command still runs as an ordinary run, so every check, limit and record is
the usual one; this stand-in takes the model's place and asks for exactly the
tool calls the command named.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from typing import TYPE_CHECKING, cast

from ..catalog.models import ResourceKind, catalog_resource_id
from ..context import RequestSensitivityUnavailable
from ..domains.data.scratchpad import TABLE_NAME_PATTERN
from ..llm.errors import ModelProviderError, ProviderErrorCode
from ..llm.models import (
    CanonicalMessage,
    FinishReason,
    ModelProfile,
    ModelRequest,
    ModelResponse,
    ModelSensitivity,
    ModelUsage,
    ToolCall,
    ToolResultBlock,
)
from ..llm.pricing import CostEstimate
from ..semantics import SEMANTIC_RECALL_MAX_ANNOTATIONS

if TYPE_CHECKING:
    from ..context import CatalogContextReader
    from ..loop.models import RunInput
    from ..semantics import SemanticAnnotationView
    from ..sources.models import SourceRegistration

# What an outside agent may ask for. Each only reads the sources; data_query may
# also keep a result in the scratchpad of the agent's own conversation.
OUTSIDE_TOOLS = frozenset({"catalog_search", "catalog_describe", "data_query"})
# The results go to another model, so they get the limit a model has by default.
OUTSIDE_SENSITIVITY = ModelSensitivity.INTERNAL
STAND_IN_PROFILE = ModelProfile(
    id="outside:agent",
    context_window_tokens=1_000_000,
    max_output_tokens=4_096,
    supports_tools=True,
    supports_parallel_tools=True,
)
# No model ran: the tokens and the cost are known to be zero.
_NO_MODEL_USED = ModelUsage(cost_estimate=CostEstimate.complete(Decimal(0)))


class StandInModel:
    """Request the given calls of one tool, then stop."""

    provider_id = STAND_IN_PROFILE.id

    def __init__(self, tool: str, arguments: Sequence[Mapping[str, object]]) -> None:
        if tool not in OUTSIDE_TOOLS:
            raise ValueError(f"an outside agent cannot use {tool}")
        self._calls = tuple(
            ToolCall(id=f"outside-{index}", name=tool, arguments=item)
            for index, item in enumerate(arguments, start=1)
        )
        self._asked = False
        # Set when the run held data an outside agent may not receive.
        self.withheld = False

    def supports_request_policy(self, request: ModelRequest) -> bool:
        return True

    def has_complete_pricing(self, request: ModelRequest) -> bool:
        return True

    async def generate(self, request: ModelRequest) -> ModelResponse:
        # Checked before the calls and again with their results in the request.
        if request.sensitivity.routing_rank > OUTSIDE_SENSITIVITY.routing_rank:
            self.withheld = True
            raise ModelProviderError(
                ProviderErrorCode.INVALID_REQUEST, provider_id=self.provider_id
            )
        if self._asked:
            return ModelResponse(
                finish_reason=FinishReason.STOP, text="Done.", usage=_NO_MODEL_USED
            )
        self._asked = True
        return ModelResponse(
            finish_reason=FinishReason.TOOL_CALLS,
            tool_calls=self._calls,
            usage=_NO_MODEL_USED,
        )


class StandInContext:
    """Build requests for the stand-in, which reads only their sensitivity.

    No prompt, history or memory is gathered, so none of it can hold a command
    back or slow it down.
    """

    def __init__(self, catalog: CatalogContextReader) -> None:
        self._catalog = catalog

    async def prepare(
        self,
        run: RunInput,
        messages: tuple[CanonicalMessage, ...],
        tool_context: object,
        *,
        max_total_tokens: int | None = None,
    ) -> ModelSensitivity:
        assert run.resolved_source_scope is not None
        classified = await self._catalog.admitted_model_sensitivity(
            run.agent_id, tuple(sorted(run.resolved_source_scope.source_ids))
        )
        if classified is None:
            raise RequestSensitivityUnavailable()
        return classified

    def project(
        self,
        snapshot: object,
        messages: tuple[CanonicalMessage, ...],
        *,
        step: int,
        tool_context: object,
        previous_request_input_tokens: int | None = None,
        remaining_tokens: int | None = None,
        remaining_steps: int | None = None,
    ) -> ModelRequest:
        results = (
            block.sensitivity
            for message in messages
            for block in message.content
            if isinstance(block, ToolResultBlock) and block.sensitivity is not None
        )
        return ModelRequest(
            messages=messages,
            sensitivity=max(
                (cast(ModelSensitivity, snapshot), *results),
                key=lambda item: item.routing_rank,
            ),
        )


def outside_source(
    name: str, sources: tuple[SourceRegistration, ...]
) -> SourceRegistration:
    """The source a command names, or an error that lists the names to use."""

    from .sources import _resolve_source_selector

    try:
        return _resolve_source_selector(name, sources)
    except ValueError:
        known = ", ".join(sorted(source.display_name for source in sources))
        raise ValueError(f"No source is named {name!r}. Sources: {known}.") from None


def outside_conversation(requester: str) -> str:
    """The one conversation of a requester.

    Named after it, so its saved tables are found again after a restart.
    """

    return "outside-" + sha256(requester.encode("utf-8")).hexdigest()[:32]


def outside_calls(
    tool: str,
    arguments: Mapping[str, object],
    dialect: str | None,
    *,
    limit: int,
) -> tuple[Mapping[str, object], ...]:
    """One tool call per statement or table, so each gets its own result."""

    if tool == "catalog_describe":
        rest = {key: value for key, value in arguments.items() if key != "names"}
        names = cast(Sequence[str], arguments["names"])
        calls = tuple({**rest, "name": name} for name in names)
    else:
        if dialect is None:
            raise ValueError("This source does not answer SQL.")
        statements = split_statements(str(arguments["sql"]), dialect)
        calls = tuple({**arguments, "sql": sql} for sql in statements)
    if not calls:
        raise ValueError("The command holds no SQL statement.")
    if len(calls) > 1 and arguments.get("output") == "csv":
        raise ValueError("A CSV file holds the result of one statement.")
    if "save_as" in arguments:
        if len(calls) > 1:
            raise ValueError("A saved table holds the result of one statement.")
        if re.fullmatch(TABLE_NAME_PATTERN, str(arguments["save_as"])) is None:
            raise ValueError(
                "A saved table's name is up to 32 lowercase letters, digits and "
                "underscores, and starts with a letter."
            )
    if len(calls) > limit:
        raise ValueError(f"One command takes at most {limit} statements or tables.")
    return calls


def with_meanings(
    block: ToolResultBlock,
    views: tuple[SemanticAnnotationView, ...] | None,
    source_ids: frozenset[str],
) -> ToolResultBlock:
    """Add what the person told Daita one described table and its columns mean.

    Daita's own model gets these in its context, which an outside agent never
    sees. ``views`` is None when they could not be read.
    """

    data = None if block.is_error else block.output.get("data")
    if not isinstance(data, Mapping) or "columns" not in data:
        return block
    if views is None:
        found: dict[str, object] = {"meanings_unavailable": True}
    else:
        # A live description may call a view a table; the note's ID has one kind.
        table_ids = {
            catalog_resource_id(str(data["source_id"]), kind, str(data["name"]))
            for kind in ResourceKind
        }
        about = [
            view
            for view in views
            if table_ids.intersection(view.annotation.subject.resource_ids)
            and (view.usable_as_current_meaning or view.requires_revalidation)
        ]
        shown = [
            view.annotation
            for view in about
            if view.usable_as_current_meaning
            and view.annotation.sensitivity.routing_rank
            <= OUTSIDE_SENSITIVITY.routing_rank
            and source_ids.issuperset(view.annotation.subject.source_ids)
        ][:SEMANTIC_RECALL_MAX_ANNOTATIONS]
        found = {
            "meanings": [
                {
                    "kind": item.kind.value,
                    "statement": item.statement,
                    "fields": [
                        {"resource_id": field.resource_id, "name": field.field_name}
                        for field in item.subject.fields
                    ],
                    "resource_ids": item.subject.resource_ids,
                }
                for item in shown
            ],
            "meanings_not_shown": len(about) - len(shown),
        }
    return replace(block, output={**block.output, "data": {**data, **found}})


def split_statements(sql: str, dialect: str) -> tuple[str, ...]:
    """Split at the semicolons between statements, not those inside them.

    Text the dialect cannot tokenize stays whole, for the read check to refuse.
    """

    from sqlglot import Dialect, TokenType
    from sqlglot.errors import SqlglotError

    try:
        tokens = Dialect.get_or_raise(dialect).tokenize(sql)
    except SqlglotError:
        return (sql,)
    statements: list[str] = []
    start = 0
    empty = True
    for token in tokens:
        if token.token_type is not TokenType.SEMICOLON:
            empty = False
            continue
        if not empty:
            statements.append(sql[start : token.start].strip())
        start, empty = token.end + 1, True
    if not empty:
        statements.append(sql[start:].strip())
    return tuple(statements)


__all__ = [
    "OUTSIDE_SENSITIVITY",
    "OUTSIDE_TOOLS",
    "STAND_IN_PROFILE",
    "StandInContext",
    "StandInModel",
    "outside_calls",
    "outside_conversation",
    "outside_source",
    "split_statements",
    "with_meanings",
]
