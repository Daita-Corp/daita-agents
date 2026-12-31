"""DuckDB over files: fixed relation names, an allow-list of functions, canonical SQL.

A folder source's read and a combined read name code-owned relations (``data``,
input aliases, scratch tables), never catalog tables, and run the canonical SQL
this module returns, not the text as written.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, cast

from ...domains.data.sql.contracts import (
    SqlAnalysis,
    SqlAnalysisError,
    SqlTableReference,
    SqlValidationIssue,
)
from ...domains.data.sql.duckdb_read import (
    MAX_FILE_QUERY_SQL_CHARACTERS,
    DuckDBReadValidationError,
    ValidatedDuckDBRead,
    _load_sqlglot,
)
from ...domains.data.sql.read_validation import function_not_allowed, out_of_scope
from .base import NO_PARAMETERS, SqlDialect, no_lookups, no_server_names, unchanged

_ALLOWED_FUNCTIONS = frozenset(
    {
        "ABS",
        "AVG",
        # CASE parses to CASE with IF branches.
        "CASE",
        "CAST",
        "CEIL",
        "CEILING",
        "COALESCE",
        "CONCAT",
        "COUNT",
        "DATE_TRUNC",
        "DAY",
        "DAY_OF_WEEK",
        "DENSE_RANK",
        "EXTRACT",
        "FIRST_VALUE",
        "FLOOR",
        "GREATEST",
        "HOUR",
        "IF",
        "LAG",
        "LAST_VALUE",
        "LEAD",
        "LEAST",
        "LENGTH",
        "LOWER",
        "MAX",
        "MEDIAN",
        "MIN",
        "MONTH",
        "NTILE",
        "NULLIF",
        "PERCENT_RANK",
        # quantile_cont parses to this name.
        "PERCENTILE_CONT",
        "QUARTER",
        "RANK",
        # regexp_matches parses to this name.
        "REGEXP_LIKE",
        "REPLACE",
        "ROUND",
        "ROW_NUMBER",
        "SIGN",
        "STDDEV",
        "STDDEV_POP",
        "STDDEV_SAMP",
        "SUBSTRING",
        "SUM",
        # strftime and date_trunc parse to these names.
        "TIME_TO_STR",
        "TIMESTAMP_TRUNC",
        "TRIM",
        "TRY_CAST",
        "UPPER",
        "VAR_POP",
        "VAR_SAMP",
        "VARIANCE",
        "WEEK",
        "YEAR",
    }
)
_SCHEME_OR_ABSOLUTE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9+.-]*://|/|\\\\)")


def check_duckdb_read(
    sql: str,
    relations: tuple[str, ...],
    optional: tuple[str, ...],
) -> ValidatedDuckDBRead:
    """Accept one canonical SELECT (or UNION) reading every code-owned relation."""

    return _checked(sql, relations, optional)[0]


def _checked(
    sql: str,
    relations: tuple[str, ...],
    optional: tuple[str, ...],
) -> tuple[ValidatedDuckDBRead, str]:

    required = frozenset(item.casefold() for item in relations)
    names = required | frozenset(item.casefold() for item in optional)
    if not names or len(names) != len(relations) + len(optional):
        raise ValueError("DuckDB read relations must be unique non-empty names")

    if (
        not isinstance(sql, str)
        or not sql.strip()
        or len(sql) > DUCKDB.max_sql_characters
    ):
        raise DuckDBReadValidationError(
            "sql_size",
            "SQL must be bounded non-empty text of at most "
            f"{DUCKDB.max_sql_characters // 1_024} KiB.",
        )
    sqlglot, exp, traverse_scope = _load_sqlglot()
    try:
        parsed = tuple(sqlglot.parse(sql, read="duckdb"))
    except Exception as error:
        errors = getattr(sqlglot, "errors", None)
        parse_errors = tuple(
            item
            for item in (
                getattr(errors, "ParseError", None),
                getattr(errors, "TokenError", None),
                # sqlglot raises ValueError for some malformed statements, such
                # as a bare GRANT.
                ValueError,
            )
            if isinstance(item, type)
        )
        if not parse_errors or not isinstance(error, parse_errors):
            raise
        raise DuckDBReadValidationError(
            "parse_error",
            "SQL could not be parsed safely.",
        ) from error
    if len(parsed) != 1 or parsed[0] is None:
        raise DuckDBReadValidationError(
            "statement_count",
            "The query requires exactly one SELECT statement.",
        )
    root = cast(Any, parsed[0])
    if not isinstance(root, (exp.Select, exp.Union)):
        raise DuckDBReadValidationError(
            "select_only",
            "The query accepts only one SELECT statement.",
        )
    expression = cast(Any, root)
    forbidden_nodes = tuple(
        item
        for item in (
            getattr(exp, name, None)
            for name in (
                "Alter",
                "Analyze",
                "Attach",
                "Cache",
                "Command",
                "Copy",
                "Create",
                "Delete",
                "Detach",
                "Drop",
                "Execute",
                "Export",
                "Grant",
                "Insert",
                "Install",
                "Into",
                "LoadData",
                "Merge",
                "Pragma",
                "Set",
                "Transaction",
                "TruncateTable",
                "Update",
                "Use",
            )
        )
        if isinstance(item, type)
    )
    if forbidden_nodes and any(
        isinstance(node, forbidden_nodes) for node in expression.walk()
    ):
        raise DuckDBReadValidationError(
            "operation_forbidden",
            "SQL contains a prohibited operation.",
        )
    if any(
        isinstance(node, (exp.Values, exp.Placeholder, exp.Parameter))
        for node in expression.walk()
    ):
        raise DuckDBReadValidationError(
            "source_forbidden",
            "SQL cannot introduce values, parameters, or another source.",
        )
    for with_clause in expression.find_all(exp.With):
        if bool(with_clause.args.get("recursive", False)):
            raise DuckDBReadValidationError(
                "recursive_cte",
                "Recursive queries are not supported.",
            )
    for cte in expression.find_all(exp.CTE):
        if str(cte.alias_or_name).casefold() in names:
            raise DuckDBReadValidationError(
                "data_shadowed",
                "A code-owned relation cannot be shadowed.",
            )

    references = dict.fromkeys(names, 0)
    try:
        scopes = tuple(traverse_scope(expression))
        # Sources resolve lazily, and a repeated alias fails only then.
        for scope in scopes:
            _ = scope.selected_sources
    except Exception as error:
        errors = getattr(sqlglot, "errors", None)
        optimize_error = getattr(errors, "OptimizeError", None)
        if not isinstance(optimize_error, type) or not isinstance(
            error, optimize_error
        ):
            raise
        raise DuckDBReadValidationError(
            "scope_error",
            "SQL scope could not be resolved safely.",
        ) from error
    for scope in scopes:
        if isinstance(scope.expression, exp.Union):
            # A UNION selects nothing itself; each side is its own scope.
            continue
        if not scope.selected_sources:
            raise DuckDBReadValidationError(
                "source_forbidden",
                "Every relation must derive from a code-owned relation.",
            )
        for _node, source in scope.selected_sources.values():
            if isinstance(source, exp.Table):
                if not isinstance(source.this, exp.Identifier):
                    raise DuckDBReadValidationError(
                        "table_function",
                        "SQL cannot invoke a table or filesystem function.",
                    )
                if source.catalog or source.db or source.name.casefold() not in names:
                    raise DuckDBReadValidationError(
                        "relation_forbidden",
                        "SQL can reference only the relations "
                        + ", ".join((*relations, *optional))
                        + ".",
                    )
                references[source.name.casefold()] += 1
            elif not hasattr(source, "expression"):
                raise DuckDBReadValidationError(
                    "source_unknown",
                    "SQL contains an unsupported relation source.",
                )
    if any(references[name] < 1 for name in required):
        raise DuckDBReadValidationError(
            "data_reference_count",
            "SQL must reference each of " + ", ".join(relations) + ".",
        )

    # sqlglot models AND/OR as functions; they are boolean operators.
    called = {
        _function_name(node): node
        for node in expression.find_all(exp.Func)
        if not isinstance(node, exp.Connector)
    }
    functions = tuple(sorted(called))
    refused = tuple(
        _duckdb_name(called[name], name)
        for name in functions
        if name not in _ALLOWED_FUNCTIONS
    )
    if refused:
        raise DuckDBReadValidationError(
            "function_forbidden", function_not_allowed(refused)[0].message
        )
    for literal in expression.find_all(exp.Literal):
        if literal.is_string and _SCHEME_OR_ABSOLUTE.match(str(literal.this)):
            raise DuckDBReadValidationError(
                "external_literal",
                "SQL cannot contain an external URL or absolute path.",
            )

    canonical = expression.sql(dialect="duckdb", pretty=False)
    try:
        reparsed = tuple(sqlglot.parse(canonical, read="duckdb"))
    except Exception as error:  # pragma: no cover - sqlglot invariant
        raise DuckDBReadValidationError(
            "canonicalization",
            "SQL could not be canonicalized safely.",
        ) from error
    if (
        len(reparsed) != 1
        or reparsed[0] is None
        or cast(Any, reparsed[0]).sql(dialect="duckdb", pretty=False) != canonical
    ):
        raise DuckDBReadValidationError(
            "canonicalization",
            "SQL could not be canonicalized safely.",
        )
    read = ValidatedDuckDBRead(
        canonical_sql=canonical,
        sql_fingerprint=(
            "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        ),
        functions=functions,
        references=tuple(sorted(name for name, count in references.items() if count)),
    )
    return read, type(root).__name__.lower()


def _function_name(node: Any) -> str:
    name = node.sql_name()
    if name == "ANONYMOUS":
        name = getattr(node, "name", "")
    return str(name).upper()


def _duckdb_name(node: Any, name: str) -> str:
    """The function as DuckDB SQL spells it; the parser's own name may differ."""

    spelled = str(node.sql(dialect="duckdb")).partition("(")[0]
    return spelled if spelled.isidentifier() else name


def _analyze(sql: str, dialect: SqlDialect) -> SqlAnalysis:
    """The read as analysis facts; its relations were checked against fixed names."""

    try:
        read, statement_type = _checked(sql, dialect.fixed_relations, ())
    except DuckDBReadValidationError as error:
        raise SqlAnalysisError(error.reason, error.message) from None
    return SqlAnalysis(
        sql=sql,
        canonical_sql=read.canonical_sql,
        sql_fingerprint=read.sql_fingerprint,
        statement_type=statement_type,
        statement_count=1,
        is_read=True,
        mutation_types=(),
        tables=(),
        positional_parameter_count=0,
        function_names=read.functions,
    )


def _no_catalog_relation(
    table: SqlTableReference,
    source_id: str,
    allowed: frozenset[str] | None,
    schemas: tuple[str, ...],
) -> SqlValidationIssue:
    # Relations are the fixed names the analysis already checked; nothing else.
    return out_of_scope(table)


DUCKDB = SqlDialect(
    name="duckdb",
    display_name="DuckDB",
    sqlglot_name="duckdb",
    max_sql_characters=MAX_FILE_QUERY_SQL_CHARACTERS,
    quote='"',
    fold=lambda name, quoted: name.casefold(),
    reference_key=lambda name, quoted: name.casefold(),
    fixed_relations=("data",),
    allow_explain=False,
    parameters=NO_PARAMETERS,
    analyze=_analyze,
    prepare_parse=unchanged,
    # The allow-list in the analysis refuses every other function.
    unresolved_function=lambda function, name, namespace, anonymous, exp: True,
    server_resolved=no_server_names,
    check_relation=_no_catalog_relation,
    function_issues=lambda analysis: (),
    function_lookups=no_lookups,
)
