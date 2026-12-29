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
    SCHEMA_OPERATIONS,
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
        insert_columns: tuple[str, ...] = ()
        update_columns: tuple[str, ...] = ()
        if operation in SCHEMA_OPERATIONS:
            # The parser respells types, so SQLite gets the text as written.
            text = sql.strip()
            if operation == "add_column":
                insert_columns = (root.args["actions"][0].name,)
        else:
            text = analysis.canonical_sql
            insert_columns, assignments = _written(root, operation, exp)
            update_columns = _assigned_columns(assignments, exp)
    except _Refused as error:
        return (error.issue,)

    issues = [
        *SQLITE.function_issues(analysis),
        *SQLITE.parameters.issues(analysis, tuple(parameters), "SQLite"),
    ]
    size = len(canonical_json({"sql": text, "parameters": parameters}).encode("utf-8"))
    if size > WRITE_MAX_BYTES:
        issues.append(
            SqlValidationIssue(
                "write_too_large",
                "A write's SQL and parameters must fit in 64 KiB.",
                {"utf8_bytes": size},
            )
        )
    selected: dict[str, str] = {}
    creates = operation == "create_table"
    for reference in analysis.tables:
        if reference.is_cte or (
            creates
            and sqlite_identifier_key(reference.name) == table.removeprefix("main.")
        ):
            continue
        check = SQLITE.check_relation(
            reference, source_id, allowed_resource_ids, schemas
        )
        if isinstance(check, SqlValidationIssue):
            issues.append(check)
        elif check is not None:
            selected.setdefault(check[0], check[1])
    if creates and allowed_resource_ids is not None:
        issues.append(
            SqlValidationIssue(
                "create_requires_full_read",
                "Creating a table needs permission to read this whole source in this "
                "run.",
                {"table": table},
            )
        )
    elif resource_id_in_scope(source_id, table, allowed_resource_ids) is None:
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
            "canonical_sql": text,
            "parameters": tuple(parameters),
            "matches_all": operation in ("update", "delete")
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
    schema_change = _schema_change(root, analysis, exp)
    if schema_change is not None:
        return schema_change[0], _main_table(schema_change[1], exp)
    operation = {exp.Insert: "insert", exp.Update: "update", exp.Delete: "delete"}.get(
        type(root)
    )
    # EXPLAIN parses to the statement it explains, so the type is compared too.
    if operation is None or analysis.statement_type != operation:
        raise _Refused(
            "write_statement_required",
            "data_write runs one INSERT, UPDATE, DELETE, CREATE TABLE, ALTER TABLE ... "
            "ADD COLUMN, CREATE INDEX or DROP TABLE. Other schema changes, WITHOUT "
            "ROWID, REPLACE, PRAGMA, ATTACH and other statements are refused; use data_query to read.",
            {"statement_type": analysis.statement_type},
        )
    if root.args.get("returning") is not None:
        raise _unsupported("RETURNING is not supported in writes.")
    if root.args.get("alternative"):
        raise _unsupported(
            "INSERT OR ... can delete or skip rows silently; use ON CONFLICT (key) "
            "DO UPDATE or DO NOTHING."
        )
    return operation, _main_table(root.this, exp)


def _schema_change(
    root: Any, analysis: SqlAnalysis, exp: Any
) -> tuple[str, Any] | None:
    """Which supported schema statement this is and its table, or None."""

    statement = (analysis.statement_type, str(root.args.get("kind") or "").upper())
    if statement == ("create", "TABLE"):
        if root.args.get("expression") is not None:
            raise _unsupported(
                "Create the table with its columns first, then INSERT ... SELECT into it."
            )
        properties = root.args.get("properties")
        if not isinstance(root.this, exp.Schema) or any(
            not isinstance(item, exp.StrictProperty)
            for item in (properties.expressions if properties else ())
        ):
            raise _unsupported(
                "CREATE TABLE makes a plain, permanent table with listed columns."
            )
        return "create_table", root.this
    if statement == ("create", "INDEX"):
        params = root.this.args.get("params")
        if params is not None and params.args.get("on") is not None:
            # The parser reads main.name ON papers as an index on a table "name".
            raise _unsupported("Write CREATE INDEX name ON table (...), without main.")
        return "create_index", root.this.args.get("table")
    if statement == ("alter", "TABLE"):
        actions = root.args.get("actions") or []
        if len(actions) == 1 and isinstance(actions[0], exp.ColumnDef):
            return "add_column", root.this
    if statement == ("drop", "TABLE"):
        return "drop_table", root.this
    return None


def _main_table(target: Any, exp: Any) -> str:
    table = target.this if isinstance(target, exp.Schema) else target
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
    return f"main.{parts[-1]}"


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
