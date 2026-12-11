"""PostgreSQL: quoted names keep case, server-resolved names, numbered parameters."""

from __future__ import annotations

import re
from typing import Any

from ...domains.data.sql.analysis import analyze_sql
from ...domains.data.sql.contracts import (
    _ASCII_IDENTIFIER_CASE_TRANSLATION,
    MAX_SQL_CHARACTERS,
    SqlAnalysis,
    SqlTableReference,
    SqlValidationIssue,
)
from ...domains.data.sql.read_validation import (
    MAX_ISSUE_CANDIDATES,
    function_not_allowed,
    introspection_refused,
    out_of_scope,
    resource_id_in_scope,
)
from .base import DOLLAR_NUMERIC, SqlDialect

# Literals, quoted names and comments match whole, so only real parameters change.
_POSTGRESQL_TOKENS = re.compile(
    r"""
    (?<![A-Za-z0-9_])[eE]'(?:[^'\\]|\\.|'')*'
    | '(?:[^']|'')*'
    | "(?:[^"]|"")*"
    | --[^\n]*
    | /\*.*?\*/
    | \$(?P<tag>(?:[A-Za-z_][A-Za-z0-9_]*)?)\$.*?\$(?P=tag)\$
    | (?P<parameter>\$\d+)(?=[^\s\d])
    """,
    re.DOTALL | re.VERBOSE,
)
_SYSTEM_SCHEMAS = frozenset({"pg_catalog", "information_schema", "pg_toast"})
# These run SQL or read whole tables from arguments the parser cannot see, and
# several are STABLE, so a volatility check alone would admit them.
_REFUSED_FUNCTIONS = re.compile(
    r"^(?:.*_to_xml|.*_to_xmlschema|.*_to_xml_and_xmlschema|cursor_to_.*"
    r"|ts_stat|ts_rewrite)$"
)
# Parser keywords, not pg_proc entries: no schema can shadow them.
_GRAMMAR_FORMS = frozenset(
    {
        "CAST",
        "COALESCE",
        "COLLATION",
        "CURRENT_CATALOG",
        "CURRENT_DATE",
        "CURRENT_ROLE",
        "CURRENT_SCHEMA",
        "CURRENT_TIME",
        "CURRENT_TIMESTAMP",
        "CURRENT_USER",
        "EXTRACT",
        "GREATEST",
        "GROUPING",
        "LEAST",
        "LOCALTIME",
        "LOCALTIMESTAMP",
        "NULLIF",
        "OVERLAY",
        "POSITION",
        "ROW",
        "SESSION_USER",
        "SUBSTRING",
        "SYSTEM_USER",
        "TREAT",
        "TRIM",
        "USER",
        "XMLCONCAT",
        "XMLELEMENT",
        "XMLEXISTS",
        "XMLFOREST",
        "XMLPARSE",
        "XMLPI",
        "XMLROOT",
        "XMLSERIALIZE",
        "XMLTABLE",
    }
)


def fold_postgresql(name: str, quoted: bool) -> str:
    return name if quoted else name.translate(_ASCII_IDENTIFIER_CASE_TRANSLATION)


def _reference_key(name: str, quoted: bool) -> str:
    normalized = name.strip().strip('"`[]')
    if quoted:
        return f"quoted:{normalized}"
    return normalized.translate(_ASCII_IDENTIFIER_CASE_TRANSLATION)


def _prepare_parse(sql: str) -> str:
    # sqlglot reads the "$1,$" of "$1,$2" as a dollar-quote opener, though PostgreSQL's
    # tags cannot start with a digit. Only the parser sees this spaced copy.
    return _POSTGRESQL_TOKENS.sub(_space_parameter, sql)


def _space_parameter(match: re.Match[str]) -> str:
    return match.group(0) + " " if match.group("parameter") else match.group(0)


def _written_calls(sqlglot: Any, sql: str) -> tuple[str, ...]:
    """Unqualified names written before "(", as the server will read them.

    The tree cannot say: it renames some calls (ceiling is CEIL), hides others (mod is
    an operator) and reads "LOWER"(1) as lower(1). A quoted name keeps its case. Names
    that turn out not to be functions are harmless.
    """

    tokens = sqlglot.Dialect.get_or_raise("postgres").tokenize(
        _POSTGRESQL_TOKENS.sub(_space_parameter, sql)
    )
    return tuple(
        sorted(
            {
                (
                    token.text
                    if token.token_type is sqlglot.TokenType.IDENTIFIER
                    else token.text.lower()
                )[:256]
                for before, token, after in zip(
                    (None, *tokens), tokens, tokens[1:], strict=False
                )
                if token.token_type
                in (sqlglot.TokenType.VAR, sqlglot.TokenType.IDENTIFIER)
                and after.token_type is sqlglot.TokenType.L_PAREN
                and (before is None or before.token_type is not sqlglot.TokenType.DOT)
            }
        )
    )


def stash_escape_strings(sql: str) -> tuple[str, dict[str, str]]:
    """Swap each E'...' for a plain placeholder a tree can render unharmed.

    sqlglot decodes E'\\\\' to one backslash and renders it unescaped, which closes the
    string early and turns its remainder into SQL.
    """

    stashed: dict[str, str] = {}

    def stash(match: re.Match[str]) -> str:
        text = match.group(0)
        if text[0] not in "eE" or text[1] != "'":
            return text
        placeholder = f"'__daita_escape_string_{len(stashed)}__'"
        stashed[placeholder] = text
        return placeholder

    return _POSTGRESQL_TOKENS.sub(stash, sql), stashed


def _unresolved_function(
    function: Any, name: str, namespace: str | None, anonymous: bool, exp: Any
) -> bool:
    # An explicit namespace other than pg_catalog is never admitted, and
    # a quoted name keeps its case, which the lookup's folded name would miss.
    return (namespace is not None and not name.startswith("PG_CATALOG.")) or (
        isinstance(function.this, exp.Identifier)
        and bool(function.this.args.get("quoted", False))
    )


def _server_resolved(
    root: Any, exp: Any, sqlglot: Any, sql: str
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    return (
        _explicit_operators(root, exp),
        _attribute_names(root, exp),
        _written_calls(sqlglot, sql),
    )


def _explicit_operators(root: Any, exp: Any) -> tuple[str, ...]:
    operator_type = getattr(exp, "Operator", None)
    if operator_type is None:
        return ()
    return tuple(
        sorted(
            {
                str(operator.args.get("operator") or "invalid").upper()[:256]
                for operator in root.find_all(operator_type)
            }
        )
    )


def _attribute_names(root: Any, exp: Any) -> tuple[str, ...]:
    """Names read as ``x.name`` or ``(x).name``, in server spelling.

    PostgreSQL resolves either form to ``name(x)`` when no such column exists,
    so what parses as a column can be a function call.
    """

    identifiers = (
        *(
            column.this
            for column in root.find_all(exp.Column)
            if str(column.table or "").strip()
        ),
        *(dot.expression for dot in root.find_all(exp.Dot)),
    )
    return tuple(
        sorted(
            {
                (
                    str(item.name)
                    if item.args.get("quoted", False)
                    else str(item.name).lower()
                )[:256]
                for item in identifiers
                if isinstance(item, exp.Identifier) and str(item.name).strip()
            }
        )
    )


def check_postgresql_relation(
    table: SqlTableReference,
    source_id: str,
    allowed: frozenset[str] | None,
    schemas: tuple[str, ...],
) -> tuple[str, str] | SqlValidationIssue | None:
    """A relation's (ID, full name), the issue refusing it, or None when unqualified."""

    parts = tuple(
        fold_postgresql(name, quoted) for name, quoted in table.qualified_parts
    )
    if len(parts) == 1:
        # pg_catalog is searched first, so an unqualified pg_ name is a system
        # catalog even when a configured schema has a table of that name.
        if parts[0].startswith("pg_"):
            parts = ("pg_catalog", parts[0])
        elif len(schemas) == 1:
            parts = (schemas[0], parts[0])
        else:
            return None
    if len(parts) != 2:
        return out_of_scope(table)
    schema, name = parts
    full_name = f"{schema}.{name}"
    if schema in _SYSTEM_SCHEMAS:
        if allowed is not None:
            return introspection_refused(table)
    elif schema not in schemas:
        return SqlValidationIssue(
            "schema_not_configured",
            f"{table.qualified_name} is in schema {schema}, which is not attached "
            "to this source. Add the schema to the source to read it.",
            {"relation": table.qualified_name, "schema": schema},
        )
    resource_id = resource_id_in_scope(source_id, full_name, allowed)
    return out_of_scope(table) if resource_id is None else (resource_id, full_name)


def _function_issues(analysis: SqlAnalysis) -> tuple[SqlValidationIssue, ...]:
    refused = tuple(
        sorted(
            {
                *analysis.unresolved_function_names,
                *(
                    name
                    for name in analysis.function_names
                    if _REFUSED_FUNCTIONS.match(
                        name.removeprefix("PG_CATALOG.").lower()
                    )
                ),
            }
        )
    )
    issues = list(function_not_allowed(refused))
    operators = tuple(
        name
        for name in analysis.explicit_operator_names
        if not name.startswith("PG_CATALOG.")
    )
    if operators:
        issues.append(
            SqlValidationIssue(
                "operator_not_allowed",
                "Explicit PostgreSQL operators must resolve from pg_catalog.",
                {"operators": operators[:MAX_ISSUE_CANDIDATES]},
            )
        )
    return tuple(issues)


def postgresql_function_lookups(analysis: SqlAnalysis) -> tuple[str, ...]:
    """The called names the server must place; grammar forms are not functions."""

    return tuple(
        name
        for name in analysis.function_names
        if name.removeprefix("PG_CATALOG.") not in _GRAMMAR_FORMS
    )


POSTGRESQL = SqlDialect(
    name="postgresql",
    display_name="PostgreSQL",
    sqlglot_name="postgres",
    max_sql_characters=MAX_SQL_CHARACTERS,
    quote='"',
    fold=fold_postgresql,
    reference_key=_reference_key,
    fixed_relations=(),
    allow_explain=False,
    parameters=DOLLAR_NUMERIC,
    analyze=analyze_sql,
    prepare_parse=_prepare_parse,
    unresolved_function=_unresolved_function,
    server_resolved=_server_resolved,
    check_relation=check_postgresql_relation,
    function_issues=_function_issues,
    function_lookups=postgresql_function_lookups,
)
