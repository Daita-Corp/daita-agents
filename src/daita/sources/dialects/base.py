"""SqlDialect: every rule the read policy takes from one SQL engine.

The read policy (``domains/data/sql``) names no engine. It parses, checks the
statement, functions, parameters and name scope, and asks the dialect each
engine-specific question through the fields below. Every field is required, so
a dialect cannot be half-defined.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ...domains.data.sql.contracts import (
    SqlAnalysis,
    SqlTableReference,
    SqlValidationIssue,
)

# (table, source ID, allowed IDs or None, configured schemas) -> its (ID, full
# name), the issue refusing it, or None when only the source can place it.
RelationCheck = Callable[
    [SqlTableReference, str, frozenset[str] | None, tuple[str, ...]],
    tuple[str, str] | SqlValidationIssue | None,
]


@dataclass(frozen=True, slots=True, kw_only=True)
class ParameterStyle:
    """How a dialect binds parameters: model hint, placeholder count, checks."""

    # Model-facing text after the dialect's display name; empty when none bind.
    hint: str
    # (anonymous placeholders, sorted $n ordinals) -> positional parameter count.
    count: Callable[[int, tuple[int, ...]], int]
    # (analysis, supplied values, display name) -> issues.
    issues: Callable[
        [SqlAnalysis, Sequence[object], str], tuple[SqlValidationIssue, ...]
    ]


@dataclass(frozen=True, slots=True, kw_only=True)
class SqlDialect:
    """One SQL engine's names, limits, model text and rule hooks."""

    # The configuration alias (``SourceType(sql_dialect=...)``), shown to the model.
    name: str
    display_name: str
    sqlglot_name: str
    max_sql_characters: int
    # Identifier quote character for SQL that code builds.
    quote: str
    # (name, quoted) -> the catalog spelling scope checks hash forward.
    fold: Callable[[str, bool], str]
    # (name, quoted) -> the key that dedupes references and matches CTE names.
    reference_key: Callable[[str, bool], str]
    # Relations every read names instead of catalog tables; empty for catalog scope.
    fixed_relations: tuple[str, ...]
    allow_explain: bool
    parameters: ParameterStyle
    # (sql, dialect) -> facts; raises SqlAnalysisError for a refused statement.
    analyze: Callable[[str, SqlDialect], SqlAnalysis]
    # The text the parser reads; the statement itself is never rewritten.
    prepare_parse: Callable[[str], str]
    # (function node, upper name, namespace, is anonymous, exp) -> needs a lookup.
    unresolved_function: Callable[[Any, str, str | None, bool, Any], bool]
    # (root, exp, sqlglot, parsed text) -> (explicit operators, x.name reads,
    # written calls): names the live server resolves at read time.
    server_resolved: Callable[
        [Any, Any, Any, str],
        tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]],
    ]
    check_relation: RelationCheck
    function_issues: Callable[[SqlAnalysis], tuple[SqlValidationIssue, ...]]
    # Called names the read transaction checks against the live server.
    function_lookups: Callable[[SqlAnalysis], tuple[str, ...]]

    def __post_init__(self) -> None:
        for value, field_name in (
            (self.name, "name"),
            (self.display_name, "display_name"),
            (self.sqlglot_name, "sqlglot_name"),
            (self.quote, "quote"),
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(f"SQL dialect {field_name} must be non-empty text")
        if not isinstance(self.max_sql_characters, int) or self.max_sql_characters < 1:
            raise ValueError("SQL dialect max_sql_characters must be positive")
        # Code builds SQL from these names unquoted.
        if not isinstance(self.fixed_relations, tuple) or any(
            not isinstance(name, str) or not name.isidentifier()
            for name in self.fixed_relations
        ):
            raise ValueError("SQL dialect fixed_relations must be plain identifiers")
        if not isinstance(self.allow_explain, bool):
            raise TypeError("SQL dialect allow_explain must be a boolean")
        if not isinstance(self.parameters, ParameterStyle):
            raise TypeError("SQL dialect parameters must be a ParameterStyle")

    @property
    def parameter_hint(self) -> str:
        """Model-facing binding rule, or empty when the dialect takes no values."""

        hint = self.parameters.hint
        return f"{self.display_name} {hint}" if hint else ""


def unchanged(sql: str) -> str:
    return sql


def no_server_names(
    root: Any, exp: Any, sqlglot: Any, sql: str
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    return (), (), ()


def no_lookups(analysis: SqlAnalysis) -> tuple[str, ...]:
    return ()


def _positional_issues(
    analysis: SqlAnalysis, parameters: Sequence[object], display_name: str
) -> tuple[SqlValidationIssue, ...]:
    if analysis.positional_parameter_count == len(parameters):
        return ()
    return (
        SqlValidationIssue(
            "parameter_count_mismatch",
            f"{display_name} positional parameter count does not match the SQL "
            "placeholders.",
            {
                "expected": analysis.positional_parameter_count,
                "received": len(parameters),
            },
        ),
    )


def _numbered_issues(
    analysis: SqlAnalysis, parameters: Sequence[object], display_name: str
) -> tuple[SqlValidationIssue, ...]:
    issues = []
    if analysis.anonymous_parameter_count:
        issues.append(
            SqlValidationIssue(
                "parameter_style_invalid",
                f"{display_name} query parameters must use numbered $1 placeholders.",
                {"anonymous_placeholders": analysis.anonymous_parameter_count},
            )
        )
    expected = tuple(range(1, len(parameters) + 1))
    if analysis.invalid_parameter_count or analysis.parameter_ordinals != expected:
        issues.append(
            SqlValidationIssue(
                "parameter_index_mismatch",
                f"{display_name} parameter indexes must be contiguous and match the "
                "supplied values.",
                {
                    "expected": expected,
                    "received": analysis.parameter_ordinals,
                    "invalid": analysis.invalid_parameter_count,
                },
            )
        )
    return tuple(issues)


# ``?`` placeholders, bound in the order they occur.
QMARK = ParameterStyle(
    hint="? values follow SQL occurrence order",
    count=lambda placeholders, ordinals: placeholders,
    issues=_positional_issues,
)
# ``$1``, ``$2``, ... bound by index.
DOLLAR_NUMERIC = ParameterStyle(
    hint="$1, $2, ... by index",
    count=lambda placeholders, ordinals: max(ordinals, default=0),
    issues=_numbered_issues,
)
# No bound values at all.
NO_PARAMETERS = ParameterStyle(
    hint="",
    count=lambda placeholders, ordinals: 0,
    issues=_positional_issues,
)
