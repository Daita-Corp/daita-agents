"""Validate the narrow DuckDB read contract of the private query worker.

A folder-source ``data_query`` exposes one relation, ``data``; a combined
``data_query`` exposes its input aliases.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from ...._installation import repair_guidance

MAX_FILE_QUERY_SQL_CHARACTERS = 8 * 1_024

_MAX_JOIN_CHECKS = 16
_MAX_JOIN_LABEL = 128


class DuckDBReadValidationError(RuntimeError):
    """One bounded rejection of model-authored local-file SQL."""

    def __init__(self, reason: str, message: str) -> None:
        if not isinstance(reason, str) or not reason:
            raise ValueError("DuckDB validation reason must be non-empty text")
        if not isinstance(message, str) or not message:
            raise ValueError("DuckDB validation message must be non-empty text")
        self.reason = reason
        self.message = message
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class ValidatedDuckDBRead:
    canonical_sql: str
    sql_fingerprint: str
    functions: tuple[str, ...]
    # The relations the SQL reads, case-folded.
    references: tuple[str, ...] = ()


def validate_duckdb_read(
    sql: str,
    relations: tuple[str, ...] = ("data",),
    optional: tuple[str, ...] = (),
) -> ValidatedDuckDBRead:
    """Accept one canonical SELECT (or UNION) reading every code-owned relation.

    ``optional`` relations (scratchpad tables) may be read but need not be. The
    rules are the DuckDB dialect's; ``validate_read`` applies the same rules to
    a folder source's fixed relation.
    """

    from ....sources.dialects.duckdb import check_duckdb_read

    return check_duckdb_read(sql, relations, optional)


@dataclass(frozen=True, slots=True)
class EqualityJoin:
    """One equality join with code-built diagnostic SQL (all read-only)."""

    left: str
    right: str
    left_key_sql: str
    right_key_sql: str
    left_unmatched_sql: str
    right_unmatched_sql: str
    left_rows_sql: str
    right_rows_sql: str
    left_near_sql: str
    right_near_sql: str


def equality_joins(
    canonical_sql: str, columns: Mapping[str, frozenset[str]]
) -> tuple[EqualityJoin, ...]:
    """Find each column-to-column equality join of a validated SELECT.

    ``columns`` maps each input relation to its column names. Anything that is
    not a plain equality between two different from-items is skipped; this
    never raises, so a diagnostic gap cannot affect a query result.
    """

    try:
        return _equality_joins(canonical_sql, columns)
    except Exception:  # noqa: BLE001 - diagnostics must not fail a valid query
        return ()


def _conjuncts(node: Any, exp: Any) -> Iterator[Any]:
    if isinstance(node, exp.Paren):
        yield from _conjuncts(node.this, exp)
    elif isinstance(node, exp.And):
        yield from _conjuncts(node.this, exp)
        yield from _conjuncts(node.expression, exp)
    elif node is not None:
        yield node


def _side_item(
    side: Any,
    items: list[Any],
    names: list[str],
    known: Mapping[str, set[str]],
    exp: Any,
) -> int | None:
    if side.find(exp.Subquery, exp.Select) is not None:
        return None
    owners: set[int] = set()
    for column in side.find_all(exp.Column):
        if column.table:
            matches = [
                i
                for i, n in enumerate(names)
                if n.casefold() == column.table.casefold()
            ]
        else:
            # Unqualified names resolve only when every from-item is a
            # known input relation and exactly one has the column.
            if any(
                not isinstance(i, exp.Table) or i.name.casefold() not in known
                for i in items
            ):
                return None
            matches = [
                i
                for i, item in enumerate(items)
                if column.name.casefold() in known[item.name.casefold()]
            ]
        if len(matches) != 1:
            return None
        owners.add(matches[0])
    return next(iter(owners)) if len(owners) == 1 else None


def select_equalities(
    root: Any, exp: Any, known: Mapping[str, set[str]]
) -> Iterator[tuple[Any, list[Any], list[str], Any, int, int]]:
    """Yield each equality between two different from-items of every SELECT.

    Each item is (select, from-items, their aliases, the EQ node, left item
    index, right item index). ``known`` maps lower-cased relation names to
    lower-cased column names; an empty map resolves only qualified columns.
    """

    for select in root.find_all(exp.Select):
        source = select.args.get("from_") or select.args.get("from")
        joins = select.args.get("joins") or []
        if source is None:
            continue
        items = [source.this, *(j.this for j in joins)]
        names = [i.alias_or_name for i in items]
        if not all(names):
            continue
        candidates: list[Any] = []
        for position, join in enumerate(joins, start=1):
            candidates.extend(_conjuncts(join.args.get("on"), exp))
            for using in join.args.get("using") or []:
                name = using.name.casefold()
                holders = [
                    i
                    for i in range(position + 1)
                    if isinstance(items[i], exp.Table)
                    and name in known.get(items[i].name.casefold(), ())
                ]
                if not known and position == 1:
                    # Without column facts, a two-item USING join is unambiguous.
                    holders = [0, 1]
                if position in holders and len(holders) == 2:
                    other = next(i for i in holders if i != position)
                    candidates.append(
                        exp.EQ(
                            this=exp.column(using.name, names[other]),
                            expression=exp.column(using.name, names[position]),
                        )
                    )
        candidates.extend(
            _conjuncts(
                select.args["where"].this if select.args.get("where") else None, exp
            )
        )
        for eq in candidates:
            if not isinstance(eq, exp.EQ):
                continue
            li = _side_item(eq.this, items, names, known, exp)
            ri = _side_item(eq.expression, items, names, known, exp)
            if li is not None and ri is not None and li != ri:
                yield select, items, names, eq, li, ri


def _equality_joins(
    canonical_sql: str, columns: Mapping[str, frozenset[str]]
) -> tuple[EqualityJoin, ...]:
    sqlglot, exp, _ = _load_sqlglot()
    known = {
        name.casefold(): {c.casefold() for c in cs} for name, cs in columns.items()
    }
    root = sqlglot.parse_one(canonical_sql, read="duckdb")
    with_clause = root.args.get("with_") or root.args.get("with")
    prefix = with_clause.sql(dialect="duckdb") + " " if with_clause else ""
    found: dict[tuple[str, str], EqualityJoin] = {}

    for _select, items, names, eq, li, ri in select_equalities(root, exp, known):
        left, right = eq.this, eq.expression
        label = (left.sql(dialect="duckdb"), right.sql(dialect="duckdb"))
        sides = []
        for side, index in ((left, li), (right, ri)):
            side = side.copy()
            for column in side.find_all(exp.Column):
                column.set("table", exp.to_identifier(names[index]))
            sides.append(side.sql(dialect="duckdb"))
        lexpr, rexpr = sides
        litem, ritem = (
            items[li].sql(dialect="duckdb"),
            items[ri].sql(dialect="duckdb"),
        )
        condition = f"{lexpr} = {rexpr}"
        near = (
            f"lower(trim(CAST({lexpr} AS VARCHAR))) = "
            f"lower(trim(CAST({rexpr} AS VARCHAR)))"
        )
        join = EqualityJoin(
            left=label[0][:_MAX_JOIN_LABEL],
            right=label[1][:_MAX_JOIN_LABEL],
            left_key_sql=f"{prefix}SELECT {lexpr} AS k FROM {litem}",
            right_key_sql=f"{prefix}SELECT {rexpr} AS k FROM {ritem}",
            left_unmatched_sql=(
                f"{prefix}SELECT count(*) FROM {litem} WHERE NOT EXISTS "
                f"(SELECT 1 FROM {ritem} WHERE {condition})"
            ),
            right_unmatched_sql=(
                f"{prefix}SELECT count(*) FROM {ritem} WHERE NOT EXISTS "
                f"(SELECT 1 FROM {litem} WHERE {condition})"
            ),
            left_rows_sql=f"{prefix}SELECT count(*) FROM {litem}",
            right_rows_sql=f"{prefix}SELECT count(*) FROM {ritem}",
            # Unmatched rows that would match if case and padding were ignored.
            left_near_sql=(
                f"{prefix}SELECT count(*) FROM {litem} WHERE NOT EXISTS "
                f"(SELECT 1 FROM {ritem} WHERE {condition}) AND EXISTS "
                f"(SELECT 1 FROM {ritem} WHERE {near})"
            ),
            right_near_sql=(
                f"{prefix}SELECT count(*) FROM {ritem} WHERE NOT EXISTS "
                f"(SELECT 1 FROM {litem} WHERE {condition}) AND EXISTS "
                f"(SELECT 1 FROM {litem} WHERE {near})"
            ),
        )
        found.setdefault((join.left_unmatched_sql, join.right_unmatched_sql), join)
    return tuple(found.values())[:_MAX_JOIN_CHECKS]


def _load_sqlglot() -> tuple[Any, Any, Any]:
    try:
        import sqlglot
        from sqlglot import exp
        from sqlglot.optimizer.scope import traverse_scope
    except ImportError as error:
        raise ImportError(
            "Daita's local file SQL validation dependency is unavailable. "
            f"{repair_guidance()}"
        ) from error
    return sqlglot, exp, traverse_scope


__all__ = [
    "MAX_FILE_QUERY_SQL_CHARACTERS",
    "DuckDBReadValidationError",
    "EqualityJoin",
    "ValidatedDuckDBRead",
    "equality_joins",
    "validate_duckdb_read",
]
