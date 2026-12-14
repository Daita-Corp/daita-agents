"""MySQL's write language: early refusals and the preview SELECT.

MySQL has no RETURNING and no row versions, so the derived ``SELECT`` reads whole
rows, and their content ties preview to apply. It runs read-only, so no trigger
fires; at apply the same ``SELECT`` runs as a locking read.
"""

from __future__ import annotations

import re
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
)
from ....domains.data.sql.read_validation import resource_id_in_scope

# The MySQL dialect is imported where it is used, so importing daita loads no
# dialect module.
WRITE_MAX_BYTES = 64 * 1_024
WRITE_MAX_VALUES_ROWS = 1_000
COLUMN_DEFAULT = "(column default)"
COMPUTED_AT_WRITE = "(computed when written)"
_MARKER = re.compile(r":__daita_p(\d+)")
_INCOMING = "`__daita_incoming`"
_TARGET = "`__daita_target`"
# Results that differ between preview and apply.
_VARYING = frozenset(
    {
        "CURDATE",
        "CURRENT_DATE",
        "CURRENT_TIME",
        "CURRENT_TIMESTAMP",
        "CURTIME",
        "LOCALTIME",
        "LOCALTIMESTAMP",
        "NOW",
        "RAND",
        "SYSDATE",
        "SYS_GUID",
        "UNIX_TIMESTAMP",
        "UTC_DATE",
        "UTC_TIME",
        "UTC_TIMESTAMP",
        "UUID",
        "UUID_SHORT",
    }
)
_VARYING_NODES = ("CurrentDate", "CurrentTime", "CurrentTimestamp", "Rand", "Uuid")


class _Refused(Exception):
    def __init__(self, code: str, message: str, details: Mapping[str, object] = {}):
        super().__init__(message)
        self.issue = SqlValidationIssue(code, message, details)


def _cannot_preview(message: str) -> _Refused:
    return _Refused(
        "write_preview_failed", f"This write cannot be previewed. {message}"
    )


@dataclass(frozen=True, slots=True)
class MySQLStatement:
    """What the backend needs to run one write; only this adapter reads it."""

    canonical_sql: str
    parameters: tuple[object, ...]
    matches_all: bool
    varies: bool
    upsert: bool

    @classmethod
    def of(cls, facts: WriteFacts) -> MySQLStatement:
        return cls(**facts.statement)  # type: ignore[arg-type]


def describe_write(
    sql: str,
    *,
    source_id: str,
    parameters: Sequence[object] = (),
    allowed_resource_ids: frozenset[str] | None = None,
    schemas: tuple[str, ...] = (),
) -> WriteFacts | tuple[SqlValidationIssue, ...]:
    """Parse for early errors, before any source I/O, and report the write's facts."""

    from ...dialects.mysql import MYSQL

    try:
        analysis, root = parsed_analysis(sql, MYSQL)
    except SqlAnalysisError as error:
        return (SqlValidationIssue(error.code, str(error)),)
    _, exp = _load_sqlglot(MYSQL)
    try:
        if "__daita" in sql.lower():
            raise _cannot_preview("Names containing __daita are reserved.")
        shape = _statement_shape(root, analysis, exp)
        full_name, resource_id = _target_identity(shape.table, source_id, schemas)
    except _Refused as error:
        return (error.issue,)

    issues = [
        *MYSQL.function_issues(analysis),
        *MYSQL.parameters.issues(analysis, tuple(parameters), "MySQL"),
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
    for table in analysis.tables:
        if table.is_cte:
            continue
        check = MYSQL.check_relation(table, source_id, allowed_resource_ids, schemas)
        if isinstance(check, SqlValidationIssue):
            issues.append(check)
        elif check is not None:
            selected.setdefault(check[0], check[1])
    if resource_id_in_scope(source_id, full_name, allowed_resource_ids) is None:
        issues.append(
            SqlValidationIssue(
                "resource_out_of_scope",
                f"{full_name} is not available for reading in this run.",
                {"relation": full_name},
            )
        )
    if issues:
        return tuple(issues)
    selected.setdefault(resource_id, full_name)
    varying = {type_.__name__ for type_ in _varying_types(exp)}
    statement = MySQLStatement(
        canonical_sql=analysis.canonical_sql,
        parameters=tuple(parameters),
        matches_all=shape.matches_all,
        varies=bool(_VARYING.intersection(analysis.written_call_names))
        or any(type(node).__name__ in varying for node in root.walk()),
        upsert=shape.upsert,
    )
    return WriteFacts(
        table=full_name,
        resource_id=resource_id,
        operation=shape.operation,
        insert_columns=shape.insert_columns,
        update_columns=shape.update_columns,
        statement={name: getattr(statement, name) for name in statement.__slots__},
        resource_ids=tuple(selected),
        resource_names=tuple(selected.items()),
        allowed_resource_ids=(
            None
            if allowed_resource_ids is None
            else tuple(sorted(allowed_resource_ids))
        ),
    )


def _varying_types(exp: Any) -> tuple[type, ...]:
    return tuple(getattr(exp, name) for name in _VARYING_NODES if hasattr(exp, name))


class _Shape:
    """What the policy and the derived SELECT read from one parsed statement."""

    def __init__(self, operation: str, root: Any, table: Any) -> None:
        self.operation = operation
        self.root = root
        self.table = table
        self.insert_columns: tuple[str, ...] = ()
        self.update_columns: tuple[str, ...] = ()
        # (column as written, value expression) for every assignment.
        self.assignments: tuple[tuple[Any, Any], ...] = ()
        self.values_alias: str | None = None
        self.upsert = False
        self.matches_all = False


def _statement_shape(root: Any, analysis: SqlAnalysis, exp: Any) -> _Shape:
    if analysis.statement_count != 1:
        raise _Refused(
            "multiple_statements",
            "Exactly one SQL statement is allowed.",
            {"statement_count": analysis.statement_count},
        )
    operations = {exp.Insert: "insert", exp.Update: "update", exp.Delete: "delete"}
    operation = operations.get(type(root))
    if operation is None:
        raise _Refused(
            "write_statement_required",
            "data_write runs one INSERT, UPDATE or DELETE. DDL, REPLACE, LOAD DATA "
            "and other statements are refused; use data_query to read.",
            {"statement_type": analysis.statement_type},
        )
    mutations = (
        exp.Insert,
        exp.Update,
        exp.Delete,
        exp.Merge,
        exp.Create,
        exp.Drop,
        exp.Alter,
        exp.TruncateTable,
        exp.Into,
        exp.Lock,
        exp.Command,
    )
    nested = sorted(
        {
            type(node).__name__.upper()
            for node in root.walk()
            if node is not root and isinstance(node, mutations)
        }
    )
    if nested:
        raise _Refused(
            "nested_write_not_allowed",
            "A write is one statement: SELECT INTO and locking clauses are refused.",
            {"found": nested},
        )
    if root.args.get("returning") is not None:
        raise _cannot_preview("RETURNING is not supported in writes.")
    if root.args.get("ignore"):
        raise _cannot_preview(
            "IGNORE turns errors into warnings and skips rows; remove it."
        )
    set_operation = getattr(exp, "SetOperation", exp.Union)
    if root.find(set_operation) is not None:
        raise _cannot_preview(
            "UNION, INTERSECT and EXCEPT are not supported in writes."
        )
    table = root.this.this if isinstance(root.this, exp.Schema) else root.this
    if (
        operation == "update"
        and (table.args.get("joins") or root.args.get("from_"))
        or operation == "delete"
        and (root.args.get("tables") or root.args.get("using"))
    ):
        raise _Refused(
            "multiple_write_targets",
            "A write changes one table: multi-table UPDATE and DELETE are refused.",
        )
    if not isinstance(table, exp.Table) or not isinstance(table.this, exp.Identifier):
        raise _Refused("write_target_invalid", "The write target must be one table.")

    shape = _Shape(operation, root, table)
    if operation == "insert":
        _read_insert(shape, exp)
        return shape
    if root.args.get("order") is not None or root.args.get("limit") is not None:
        raise _cannot_preview(
            "ORDER BY and LIMIT pick rows by position; name the rows in WHERE."
        )
    if root.args.get("with_") is not None:
        raise _cannot_preview("Use a subquery in WHERE instead of WITH.")
    where = root.args.get("where")
    shape.matches_all = (
        where is None or where.find(exp.Column, exp.Subquery, exp.Placeholder) is None
    )
    if operation == "update":
        shape.assignments = _assignments(root.expressions, shape, exp)
        shape.update_columns = _distinct_columns(shape.assignments)
    return shape


def _read_insert(shape: _Shape, exp: Any) -> None:
    root = shape.root
    if not isinstance(root.this, exp.Schema) or not root.this.expressions:
        raise _Refused(
            "insert_columns_required", "INSERT must list the columns it writes."
        )
    shape.insert_columns = tuple(item.name for item in root.this.expressions)
    source = root.expression
    if isinstance(source, exp.Values):
        rows = tuple(source.expressions)
        if len(rows) > WRITE_MAX_VALUES_ROWS:
            raise _Refused(
                "write_too_large",
                f"A batch can insert at most {WRITE_MAX_VALUES_ROWS} rows.",
                {"rows": len(rows)},
            )
        if any(
            not isinstance(row, exp.Tuple)
            or len(row.expressions) != len(shape.insert_columns)
            for row in rows
        ):
            raise _cannot_preview("Each VALUES row needs one value per listed column.")
        alias = source.args.get("alias")
        if alias is not None:
            if alias.args.get("columns"):
                raise _cannot_preview("Name the row alias without a column list.")
            shape.values_alias = alias.name
    elif not isinstance(source, exp.Select):
        raise _cannot_preview("INSERT here needs VALUES or one SELECT.")
    conflict = root.args.get("conflict")
    if conflict is None:
        return
    if not conflict.args.get("duplicate") or not isinstance(source, exp.Values):
        raise _cannot_preview(
            "An upsert is INSERT ... VALUES ... ON DUPLICATE KEY UPDATE."
        )
    shape.upsert = True
    shape.assignments = _assignments(conflict.expressions, shape, exp)
    shape.update_columns = _distinct_columns(shape.assignments)


def _assignments(
    items: Sequence[Any], shape: _Shape, exp: Any
) -> tuple[tuple[Any, Any], ...]:
    """Each assigned column with its value, read as MySQL reads them: in order."""

    pairs: list[tuple[Any, Any]] = []
    assigned: set[str] = set()
    for item in items:
        target, value = item.this, item.expression
        if not isinstance(target, exp.Column) or str(target.table or ""):
            raise _cannot_preview("SET must assign whole columns by name.")
        if target.name.lower() in assigned:
            raise _cannot_preview(f"SET assigns {target.name} more than once.")
        read = {
            column.name.lower()
            for column in value.find_all(exp.Column)
            if shape.values_alias is None
            or str(column.table or "") != shape.values_alias
        }
        # MySQL gives a later assignment the earlier one's new value.
        if read & assigned:
            raise _cannot_preview(
                "A value reads a column assigned earlier in the same SET, which "
                "MySQL would read after assigning it; write it from the original "
                "columns."
            )
        assigned.add(target.name.lower())
        pairs.append((target, value))
    return tuple(pairs)


def _distinct_columns(pairs: Sequence[tuple[Any, Any]]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(target.name for target, _value in pairs))


def _target_identity(
    table: Any, source_id: str, schemas: tuple[str, ...]
) -> tuple[str, str]:
    from ...dialects.mysql import SYSTEM_SCHEMAS

    parts = tuple(part.name for part in table.parts)
    if len(parts) == 1 and schemas:
        parts = (schemas[0], parts[0])
    if len(parts) != 2 or parts[0].lower() in SYSTEM_SCHEMAS:
        raise _Refused("write_target_invalid", "The write target must be one table.")
    if parts[0] not in schemas:
        raise _Refused(
            "schema_not_configured",
            f"{'.'.join(parts)} is in database {parts[0]}, which is not attached to "
            "this source. Add the database to the source to write it.",
            {"relation": ".".join(parts), "schema": parts[0]},
        )
    full_name = ".".join(parts)
    return full_name, catalog_resource_id(source_id, ResourceKind.TABLE, full_name)


# --- The derived SELECT ------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DerivedScan:
    """The preview SELECT, its driver-ready values, and what each column is.

    Rows are ``target columns, new values`` for UPDATE, ``target columns`` for
    DELETE, the incoming values for INSERT, and ``position, matched, incoming
    values, target columns, new values`` for an upsert.
    """

    sql: str
    parameters: tuple[object, ...]
    # Per incoming VALUES row: which values are DEFAULT.
    defaults: tuple[tuple[bool, ...], ...]
    # Per assignment: whether it assigns DEFAULT.
    default_assignments: tuple[bool, ...]


def derived_scan(
    statement: MySQLStatement,
    columns: Sequence[str],
    conflict_keys: Sequence[Sequence[str]],
    *,
    mode: str,
) -> DerivedScan:
    """Build the scan: ``preview`` reads, ``lock`` locks, ``after`` rereads an upsert.

    Column names and the upsert's conflict keys are only known live, so this runs
    after the source described the statement. Each ``?`` is renamed first, so the
    values follow the derived text's order rather than the statement's.
    """

    from ...dialects.mysql import MYSQL, scan

    sql = statement.canonical_sql
    marked = sql
    for index, offset in reversed(tuple(enumerate(scan(sql)))):
        marked = f"{marked[:offset]}:__daita_p{index}{marked[offset + 1:]}"
    analysis, root = parsed_analysis(marked, MYSQL)
    _, exp = _load_sqlglot(MYSQL)
    shape = _statement_shape(root, analysis, exp)
    if mode != "preview":
        # A locking read locks only its own query block's rows.
        for select in root.find_all(exp.Select):
            select.set("locks", [exp.Var(this="LOCK IN SHARE MODE")])
    text, defaults, default_assignments = _derived_text(
        shape, tuple(columns), tuple(tuple(key) for key in conflict_keys), mode, exp
    )
    text = text.replace("%", "%%")
    values: list[object] = []

    def bind(match: re.Match[str]) -> str:
        values.append(statement.parameters[int(match.group(1))])
        return "%s"

    return DerivedScan(
        _MARKER.sub(bind, text), tuple(values), defaults, default_assignments
    )


def _derived_text(
    shape: _Shape,
    columns: tuple[str, ...],
    conflict_keys: tuple[tuple[str, ...], ...],
    mode: str,
    exp: Any,
) -> tuple[str, tuple[tuple[bool, ...], ...], tuple[bool, ...]]:
    root, table = shape.root, shape.table
    alias = table.args.get("alias")
    bare = table.copy()
    bare.set("alias", None)
    relation = _sql(bare)
    name = _quoted(alias.name if alias is not None and alias.name else table.name)
    if alias is not None and alias.name:
        relation += f" AS {name}"
    head = "/* daita:mysql.write_scan */ SELECT "
    lock = " FOR UPDATE" if mode == "lock" else ""

    if shape.operation in {"update", "delete"}:
        cells = [f"{name}.{_quoted(column)}" for column in columns]
        assigned = tuple(
            _is_default(value, exp) for _target, value in shape.assignments
        )
        cells += [
            "NULL" if default else _sql(value)
            for (_target, value), default in zip(
                shape.assignments, assigned, strict=True
            )
        ]
        where = root.args.get("where")
        tail = "" if where is None else " " + _sql(where)
        return f"{head}{', '.join(cells)} FROM {relation}{tail}{lock}", (), assigned

    source = root.expression
    if not isinstance(source, exp.Values):
        return head.removesuffix("SELECT ") + _sql(source), (), ()
    defaults = tuple(
        tuple(_is_default(value, exp) for value in row.expressions)
        for row in source.expressions
    )
    selects = []
    for position, (row, row_defaults) in enumerate(
        zip(source.expressions, defaults, strict=True)
    ):
        cells = [
            "NULL" if default else _sql(value)
            for value, default in zip(row.expressions, row_defaults, strict=True)
        ]
        if position == 0:
            cells = [
                f"{cell} AS `__daita_in_{index}`" for index, cell in enumerate(cells)
            ]
        if shape.upsert:
            cells.insert(
                0, f"{position} AS `__daita_ord`" if position == 0 else str(position)
            )
        selects.append("SELECT " + ", ".join(cells))
    incoming = " UNION ALL ".join(selects)
    if not shape.upsert:
        return head.removesuffix("SELECT ") + incoming, defaults, ()

    positions = {
        column.lower(): index for index, column in enumerate(shape.insert_columns)
    }
    matched = " OR ".join(
        "("
        + " AND ".join(
            f"{_TARGET}.{_quoted(column)} = {_INCOMING}.`__daita_in_{positions[column.lower()]}`"
            for column in key
        )
        + ")"
        for key in conflict_keys
    )
    assigned = tuple(_is_default(value, exp) for _target, value in shape.assignments)
    after = [
        "NULL" if default else _sql(_upsert_value(value, shape, positions, exp))
        for (_target, value), default in zip(shape.assignments, assigned, strict=True)
    ]
    cells = [
        f"{_INCOMING}.`__daita_ord`",
        *(() if mode == "after" else (f"({matched})",)),
        *(
            ()
            if mode == "after"
            else (
                f"{_INCOMING}.`__daita_in_{index}`"
                for index in range(len(shape.insert_columns))
            )
        ),
        *(f"{_TARGET}.{_quoted(column)}" for column in columns),
        *(() if mode == "after" else after),
    ]
    join = "JOIN" if mode == "after" else "LEFT JOIN"
    tail = " LOCK IN SHARE MODE" if mode == "after" else lock
    return (
        f"{head}{', '.join(cells)} FROM ({incoming}) AS {_INCOMING} {join} "
        f"{_sql(bare)} AS {_TARGET} ON {matched}{tail}",
        defaults,
        assigned,
    )


def _upsert_value(
    value: Any, shape: _Shape, positions: Mapping[str, int], exp: Any
) -> Any:
    """An upsert's new value over the derived rows: incoming values and old ones."""

    target = shape.table.name

    def incoming(column: str) -> Any:
        if column.lower() not in positions:
            raise _cannot_preview(
                f"VALUES({column}) names a column the INSERT does not list."
            )
        return exp.column(
            f"__daita_in_{positions[column.lower()]}",
            table="__daita_incoming",
            quoted=True,
        )

    def swap(node: Any) -> Any:
        if isinstance(node, exp.Anonymous) and node.name.upper() == "VALUES":
            if len(node.expressions) != 1:
                raise _cannot_preview("VALUES() takes one column.")
            return incoming(node.expressions[0].name)
        if not isinstance(node, exp.Column) or node.find_ancestor(exp.Select):
            return node
        qualifier = str(node.table or "")
        if shape.values_alias is not None and qualifier == shape.values_alias:
            return incoming(node.name)
        if qualifier in {"", target}:
            return exp.column(node.name, table="__daita_target", quoted=True)
        return node

    return value.copy().transform(swap)


def _sql(node: Any) -> str:
    return str(node.sql(dialect="mysql", comments=False))


def _quoted(name: str) -> str:
    return "`" + name.replace("`", "``") + "`"


def _is_default(value: Any, exp: Any) -> bool:
    if isinstance(value, exp.Var):
        return str(value.this).upper() == "DEFAULT"
    return (
        isinstance(value, exp.Column)
        and not str(value.table or "")
        and not value.this.args.get("quoted")
        and value.name.upper() == "DEFAULT"
    )


def server_affected_rows(
    operation: str,
    *,
    inserted: int,
    updated: int,
    deleted: int,
    changed: int,
    found_rows: bool,
    upsert: bool,
) -> int:
    """The count MySQL reports (ROW_COUNT()) for rows Daita expects to touch.

    With the FOUND_ROWS client flag an UPDATE reports rows matched, otherwise rows
    whose values changed. ON DUPLICATE KEY UPDATE reports 1 per insert, 2 per
    changed update, and per unchanged update 1 with the flag or 0 without.
    """

    if operation == "delete":
        return deleted
    if not upsert:
        if operation == "update":
            return updated if found_rows else changed
        return inserted
    return inserted + 2 * changed + ((updated - changed) if found_rows else 0)


__all__ = [
    "COLUMN_DEFAULT",
    "COMPUTED_AT_WRITE",
    "DerivedScan",
    "MySQLStatement",
    "derived_scan",
    "describe_write",
    "server_affected_rows",
]
