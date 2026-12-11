"""SQLite: ASCII case folding, one ``main`` schema, the engine authorizer."""

from __future__ import annotations

from ...domains.data.sql.analysis import analyze_sql
from ...domains.data.sql.contracts import (
    MAX_SQL_CHARACTERS,
    SqlAnalysis,
    SqlTableReference,
    SqlValidationIssue,
    _identifier_key,
    sqlite_identifier_key,
)
from ...domains.data.sql.read_validation import (
    function_not_allowed,
    introspection_refused,
    out_of_scope,
    resource_id_in_scope,
)
from .base import QMARK, SqlDialect, no_lookups, no_server_names, unchanged

_SYSTEM_TABLES = frozenset(
    {"sqlite_schema", "sqlite_master", "sqlite_temp_schema", "sqlite_temp_master"}
)


def _check_relation(
    table: SqlTableReference,
    source_id: str,
    allowed: frozenset[str] | None,
    schemas: tuple[str, ...],
) -> tuple[str, str] | SqlValidationIssue:
    parts = tuple(sqlite_identifier_key(name) for name, _ in table.qualified_parts)
    if len(parts) > 2 or not parts or (len(parts) == 2 and parts[0] != "main"):
        return out_of_scope(table)
    name = parts[-1]
    # A pragma table reads connection state, such as file paths, not source data.
    if name.startswith("pragma_"):
        return out_of_scope(table)
    if name in _SYSTEM_TABLES and allowed is not None:
        return introspection_refused(table)
    full_name = f"main.{name}"
    resource_id = resource_id_in_scope(source_id, full_name, allowed)
    return out_of_scope(table) if resource_id is None else (resource_id, full_name)


def _function_issues(analysis: SqlAnalysis) -> tuple[SqlValidationIssue, ...]:
    # The authorizer owns SQLite's scalar functions; a relation-position call
    # such as pragma_table_info reads outside the name scope.
    return function_not_allowed(analysis.table_function_names)


SQLITE = SqlDialect(
    name="sqlite",
    display_name="SQLite",
    sqlglot_name="sqlite",
    max_sql_characters=MAX_SQL_CHARACTERS,
    quote='"',
    fold=lambda name, quoted: sqlite_identifier_key(name),
    reference_key=lambda name, quoted: _identifier_key(name.strip().strip('"`[]')),
    fixed_relations=(),
    allow_explain=True,
    parameters=QMARK,
    analyze=analyze_sql,
    prepare_parse=unchanged,
    unresolved_function=lambda function, name, namespace, anonymous, exp: anonymous,
    server_resolved=no_server_names,
    check_relation=_check_relation,
    function_issues=_function_issues,
    function_lookups=no_lookups,
)
