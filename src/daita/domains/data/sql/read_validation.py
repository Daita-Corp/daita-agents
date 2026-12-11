"""One read policy: parse once, then check statement, functions and name scope.

The source resolves names and reports what does not exist. Scope needs no catalog:
a name is folded and hashed forward to the ID stored permissions list. Every
engine-specific rule comes from the ``SqlDialect``; this module names none.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from ....catalog.models import ResourceKind, catalog_resource_id
from .analysis import sql_dialect
from .contracts import (
    MAX_SQL_PARAMETERS,
    SqlAnalysis,
    SqlAnalysisError,
    SqlTableReference,
    SqlValidationIssue,
    SqlValidationResult,
    _required_text,
)

if TYPE_CHECKING:
    from ....sources.dialects import SqlDialect

# Names this module used to define; they live with the PostgreSQL dialect now.
_MOVED = frozenset(
    {"check_postgresql_relation", "fold_postgresql", "postgresql_function_lookups"}
)


def __getattr__(name: str) -> object:
    if name in _MOVED:
        from ....sources.dialects import postgresql

        return getattr(postgresql, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_MAX_ISSUES = 32
MAX_ISSUE_CANDIDATES = 8


def validate_read(
    sql: str,
    *,
    dialect: SqlDialect | str,
    source_id: str,
    parameters: Sequence[object] = (),
    allowed_resource_ids: frozenset[str] | None = None,
    schemas: tuple[str, ...] = (),
) -> SqlValidationResult:
    """Check one SELECT before any source I/O, using only the SQL and the run's scope.

    ``allowed_resource_ids`` of None means the run may read the source in full;
    ``schemas`` are the source's configured schemas. A dialect name such as
    "sqlite" still works in place of the dialect object.
    """

    dialect = sql_dialect(dialect)
    display_name = dialect.display_name
    source_id = _required_text(source_id, "source_id")
    try:
        analysis = dialect.analyze(sql, dialect)
    except SqlAnalysisError as error:
        return SqlValidationResult(
            valid=False,
            source_id=source_id,
            analysis=None,
            resource_ids=(),
            issues=(SqlValidationIssue(error.code, str(error)),),
        )

    issues: list[SqlValidationIssue] = []
    if len(parameters) > MAX_SQL_PARAMETERS:
        issues.append(
            SqlValidationIssue(
                "parameter_count_exceeded",
                f"SQL reads accept at most {MAX_SQL_PARAMETERS} bound parameters.",
                {"received": len(parameters)},
            )
        )
    if analysis.statement_count != 1:
        issues.append(
            SqlValidationIssue(
                "multiple_statements",
                "Exactly one SQL statement is allowed.",
                {"statement_count": analysis.statement_count},
            )
        )
    if analysis.mutation_types:
        issues.append(
            SqlValidationIssue(
                "mutation_not_allowed",
                f"{display_name} data queries must be read-only.",
                {"mutation_types": list(analysis.mutation_types)},
            )
        )
    elif not analysis.is_read:
        issues.append(
            SqlValidationIssue(
                "read_statement_required",
                f"{display_name} data queries require a read statement.",
                {"statement_type": analysis.statement_type},
            )
        )
    if not dialect.allow_explain and analysis.statement_type == "explain":
        issues.append(
            SqlValidationIssue(
                "explain_not_allowed",
                f"{display_name} EXPLAIN statements cannot use the bounded "
                "tabular execution path.",
            )
        )
    issues.extend(dialect.function_issues(analysis))
    issues.extend(dialect.parameters.issues(analysis, parameters, display_name))

    selected: dict[str, str] = {}
    unqualified: list[str] = []
    for table in analysis.tables:
        if table.is_cte:
            continue
        check = dialect.check_relation(table, source_id, allowed_resource_ids, schemas)
        if isinstance(check, SqlValidationIssue):
            issues.append(check)
        elif check is None:
            unqualified.append(dialect.fold(table.name, table.name_quoted))
        else:
            selected.setdefault(check[0], check[1])

    bounded_issues = tuple(issues[:_MAX_ISSUES])
    return SqlValidationResult(
        valid=not bounded_issues,
        source_id=source_id,
        analysis=analysis,
        resource_ids=tuple(selected),
        issues=bounded_issues,
        resource_names=tuple(selected.items()),
        function_lookups=dialect.function_lookups(analysis),
        attribute_lookups=analysis.attribute_names,
        written_calls=analysis.written_call_names,
        unqualified_relations=tuple(dict.fromkeys(unqualified)),
    )


def function_issues(
    analysis: SqlAnalysis, dialect: SqlDialect | str
) -> tuple[SqlValidationIssue, ...]:
    """The dialect's refusals of the functions and operators a statement calls."""

    return sql_dialect(dialect).function_issues(analysis)


def parameter_issues(
    analysis: SqlAnalysis, parameters: Sequence[object], dialect: SqlDialect | str
) -> tuple[SqlValidationIssue, ...]:
    """The dialect's checks of the supplied values against the placeholders."""

    dialect = sql_dialect(dialect)
    return dialect.parameters.issues(analysis, parameters, dialect.display_name)


def function_not_allowed(refused: tuple[str, ...]) -> tuple[SqlValidationIssue, ...]:
    if not refused:
        return ()
    return (
        SqlValidationIssue(
            "function_not_allowed",
            f"Reads cannot call {', '.join(refused[:MAX_ISSUE_CANDIDATES])}.",
            {"functions": refused[:MAX_ISSUE_CANDIDATES]},
        ),
    )


def resource_id_in_scope(
    source_id: str,
    native_name: str,
    allowed: frozenset[str] | None,
) -> str | None:
    """Hash a folded name forward: its ID if readable, with no catalog lookup."""

    table_id = catalog_resource_id(source_id, ResourceKind.TABLE, native_name)
    if allowed is None or table_id in allowed:
        return table_id
    view_id = catalog_resource_id(source_id, ResourceKind.VIEW, native_name)
    return view_id if view_id in allowed else None


def out_of_scope(table: SqlTableReference) -> SqlValidationIssue:
    return SqlValidationIssue(
        "resource_out_of_scope",
        f"{table.qualified_name} is not available for reading in this run.",
        {"relation": table.qualified_name},
    )


def introspection_refused(table: SqlTableReference) -> SqlValidationIssue:
    # System catalogs would show names outside this run's scope.
    return SqlValidationIssue(
        "resource_out_of_scope",
        f"{table.qualified_name} is not available in this run, which can read only "
        "some tables of this source. Use catalog_search or catalog_describe.",
        {"relation": table.qualified_name},
    )
