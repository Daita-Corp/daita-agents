"""SQLite's write language: early refusals, before any source I/O.

The backend runs the exact statement and rolls it back to preview it, so this
module only names the target and its columns and refuses what no permission covers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ...._json import canonical_json
from ....catalog.models import ResourceKind, catalog_resource_id
from ....domains.data.sql.analysis import _load_sqlglot, parsed_analysis
from ....domains.data.sql.contracts import (
    SqlAnalysis,
    SqlAnalysisError,
    SqlValidationIssue,
    WriteFacts,
    sqlite_identifier_key,
)
from ....domains.data.sql.read_validation import resource_id_in_scope

WRITE_MAX_BYTES = 64 * 1_024
WRITE_MAX_VALUES_ROWS = 1_000
# Names the backend's temporary row log uses inside the write transaction.
RESERVED_PREFIX = "__daita"


class _Refused(Exception):
    def __init__(self, code: str, message: str, details: Mapping[str, object] = {}):
        super().__init__(message)
        self.issue = SqlValidationIssue(code, message, details)


def _unsupported(message: str) -> _Refused:
    return _Refused("write_preview_failed", f"This write is not supported. {message}")


@dataclass(frozen=True, slots=True)
class SQLiteStatement:
    """What the backend needs to run one write; only this adapter reads it."""

    canonical_sql: str
    parameters: tuple[object, ...]
    matches_all: bool

    @classmethod
    def of(cls, facts: WriteFacts) -> SQLiteStatement:
        return cls(**facts.statement)  # type: ignore[arg-type]


def describe_write(
    sql: str,
    *,
    source_id: str,
    parameters: Sequence[object] = (),
    allowed_resource_ids: frozenset[str] | None = None,
    schemas: tuple[str, ...] = (),
) -> WriteFacts | tuple[SqlValidationIssue, ...]:
    """Parse for early errors and report the write's target, operation and columns."""

    from ...dialects.sqlite import SQLITE

    try:
        analysis, root = parsed_analysis(sql, SQLITE)
    except SqlAnalysisError as error:
        return (SqlValidationIssue(error.code, str(error)),)
    _, exp = _load_sqlglot(SQLITE)
    try:
        if RESERVED_PREFIX in sql.lower():
            raise _unsupported(f"Names containing {RESERVED_PREFIX} are reserved.")
        operation, table = _target(root, analysis, exp)
        insert_columns, assignments = _written(root, operation, exp)
        update_columns = _assigned_columns(assignments, exp)
    except _Refused as error:
        return (error.issue,)

    issues = [
        *SQLITE.function_issues(analysis),
        *SQLITE.parameters.issues(analysis, tuple(parameters), "SQLite"),
    ]
    size = len(
        canonical_json(
            {"sql": analysis.canonical_sql, "parameters": parameters}
        ).encode("utf-8")
    )
    if size > WRITE_MAX_BYTES:
        issues.append(
            SqlValidationIssue(
                "write_too_large",
                "A write's SQL and parameters must fit in 64 KiB.",
                {"utf8_bytes": size},
            )
        )
    selected: dict[str, str] = {}
    for reference in analysis.tables:
        if reference.is_cte:
            continue
        check = SQLITE.check_relation(
            reference, source_id, allowed_resource_ids, schemas
        )
        if isinstance(check, SqlValidationIssue):
            issues.append(check)
        elif check is not None:
            selected.setdefault(check[0], check[1])
    if resource_id_in_scope(source_id, table, allowed_resource_ids) is None:
        issues.append(
            SqlValidationIssue(
                "resource_out_of_scope",
                f"{table} is not available for reading in this run.",
                {"relation": table},
            )
        )
    if issues:
        return tuple(issues)
    resource_id = catalog_resource_id(source_id, ResourceKind.TABLE, table)
    selected.setdefault(resource_id, table)
    where = root.args.get("where")
    return WriteFacts(
        table=table,
        resource_id=resource_id,
        operation=operation,
        insert_columns=insert_columns,
        update_columns=update_columns,
        statement={
            "canonical_sql": analysis.canonical_sql,
            "parameters": tuple(parameters),
            "matches_all": operation != "insert"
            and (
                where is None
                or where.find(exp.Column, exp.Subquery, exp.Placeholder) is None
            ),
        },
        resource_ids=tuple(selected),
        resource_names=tuple(selected.items()),
        allowed_resource_ids=(
            None
            if allowed_resource_ids is None
            else tuple(sorted(allowed_resource_ids))
        ),
    )


def _target(root: Any, analysis: SqlAnalysis, exp: Any) -> tuple[str, str]:
    if analysis.statement_count != 1:
        raise _Refused(
            "multiple_statements",
            "Exactly one SQL statement is allowed.",
            {"statement_count": analysis.statement_count},
        )
    operation = {exp.Insert: "insert", exp.Update: "update", exp.Delete: "delete"}.get(
        type(root)
    )
    # EXPLAIN parses to the statement it explains, so the type is compared too.
    if operation is None or analysis.statement_type != operation:
        raise _Refused(
            "write_statement_required",
            "data_write runs one INSERT, UPDATE or DELETE. Schema changes, REPLACE, "
            "PRAGMA, ATTACH and other statements are refused; use data_query to read.",
            {"statement_type": analysis.statement_type},
        )
    if root.args.get("returning") is not None:
        raise _unsupported("RETURNING is not supported in writes.")
    if root.args.get("alternative"):
        raise _unsupported(
            "INSERT OR ... can delete or skip rows silently; use ON CONFLICT (key) "
            "DO UPDATE or DO NOTHING."
        )
    table = root.this.this if isinstance(root.this, exp.Schema) else root.this
    if not isinstance(table, exp.Table) or not isinstance(table.this, exp.Identifier):
        raise _Refused("write_target_invalid", "The write target must be one table.")
    parts = tuple(sqlite_identifier_key(part.name) for part in table.parts)
    if (
        len(parts) > 2
        or (len(parts) == 2 and parts[0] != "main")
        or parts[-1].startswith("sqlite_")
    ):
        raise _Refused(
            "write_target_invalid", "The write target must be one table in this file."
        )
    return operation, f"main.{parts[-1]}"


def _written(
    root: Any, operation: str, exp: Any
) -> tuple[tuple[str, ...], Sequence[Any]]:
    """The listed insert columns, and the SET items of an update or upsert."""

    if operation != "insert":
        return (), root.expressions if operation == "update" else ()
    if not isinstance(root.this, exp.Schema) or not root.this.expressions:
        raise _Refused(
            "insert_columns_required", "INSERT must list the columns it writes."
        )
    source = root.expression
    if isinstance(source, exp.Values) and (
        len(source.expressions) > WRITE_MAX_VALUES_ROWS
    ):
        raise _Refused(
            "write_too_large",
            f"A batch can insert at most {WRITE_MAX_VALUES_ROWS} rows.",
            {"rows": len(source.expressions)},
        )
    conflict = root.args.get("conflict")
    return (
        tuple(item.name for item in root.this.expressions),
        () if conflict is None else conflict.expressions,
    )


def _assigned_columns(items: Sequence[Any], exp: Any) -> tuple[str, ...]:
    for item in items:
        if not isinstance(item, exp.EQ) or not isinstance(item.this, exp.Column):
            raise _unsupported("SET must assign columns one at a time, by name.")
    return tuple(dict.fromkeys(item.this.name for item in items))


__all__ = ["RESERVED_PREFIX", "SQLiteStatement", "describe_write"]
