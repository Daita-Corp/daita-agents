"""The MySQL engine behind the shared relational read backend."""

from __future__ import annotations

import math
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any, cast

from ....domains.data.capabilities import refused_read_details
from ....domains.data.sql import CheckedRead
from ....security import SecretProvider
from ...dialects.mysql import driver_sql
from ...models import SourceRegistration
from ...protocols import (
    DESCRIBE_MAX_COLUMNS,
    DESCRIBE_MAX_LISTED_TABLES,
    ResourceAdapterError,
    column_summary,
)
from ...relational import RelationalQueryError, RelationalSession
from .mysql import (
    MYSQL_ADAPTER_ID,
    connect,
    errno,
    execute,
    placeholders,
    table_columns,
    table_indexes,
)

_MAX_SERVER_TEXT = 1_024
_SUMMARY_COLUMNS = 12
_SEARCH_CANDIDATES = 500
# Statement time limits: MySQL's max_execution_time, MariaDB's
# max_statement_time, and an interrupted query.
_TIME_LIMITS = frozenset({3024, 1969, 1317})
_DENIED = frozenset({1044, 1045, 1142, 1143, 1227, 1370})
_UNDEFINED = frozenset({1049, 1054, 1146})
_INVALID = frozenset({1052, 1055, 1064, 1305, 1630})
_CONNECTION_LOST = frozenset({2003, 2006, 2013, 2055})
_TABLE_TYPES = "('BASE TABLE', 'VIEW', 'SYSTEM VERSIONED')"


async def set_time_limit(connection: Any, seconds: float) -> None:
    """Bound every statement on this connection on the server itself.

    Whichever variable the server knows is set: a capability check, so a fork
    that names its limit either way works without knowing the vendor.
    """

    try:
        await execute(
            connection,
            "SET SESSION max_execution_time = %s",
            (max(1, int(seconds * 1_000)),),
        )
    except Exception as error:
        if errno(error) != 1193:  # unknown system variable
            raise
        await execute(
            connection, "SET SESSION max_statement_time = %s", (float(seconds),)
        )
    # Metadata locks wait a year by default.
    await execute(
        connection, "SET SESSION lock_wait_timeout = %s", (max(1, math.ceil(seconds)),)
    )


class _Session:
    def __init__(self, connection: Any) -> None:
        self._connection = connection

    async def read(
        self, sql: str, parameters: tuple[object, ...]
    ) -> tuple[tuple[str, ...], AsyncIterator[tuple[object, ...]]]:
        import aiomysql  # type: ignore[import-untyped]

        cursor = await self._connection.cursor(aiomysql.SSCursor)
        # Without values PyMySQL leaves % alone; with them it formats %s.
        if parameters:
            await cursor.execute(driver_sql(sql), tuple(parameters))
        else:
            await cursor.execute(sql)
        names = tuple(str(item[0]) for item in cursor.description or ())

        async def rows() -> AsyncIterator[tuple[object, ...]]:
            while batch := await cursor.fetchmany(256):
                for row in batch:
                    yield tuple(row)

        return names, rows()

    async def fetch(
        self, sql: str, parameters: tuple[object, ...] = ()
    ) -> list[tuple[object, ...]]:
        return await execute(self._connection, sql, parameters or None)

    @property
    def connection(self) -> Any:
        return self._connection


class MySQLEngine:
    adapter_id = MYSQL_ADAPTER_ID
    label = "MySQL"

    @asynccontextmanager
    async def session(
        self,
        registration: SourceRegistration,
        secrets: SecretProvider,
        timeout_seconds: float,
    ) -> AsyncIterator[RelationalSession]:
        connection = await connect(
            registration.configuration, secrets, source_id=registration.id
        )
        try:
            await set_time_limit(connection, timeout_seconds)
            await execute(connection, "START TRANSACTION READ ONLY")
            yield _Session(connection)
        finally:
            # Closing ends the read-only transaction without draining a stream.
            connection.close()

    def classify(
        self, error: Exception, read: CheckedRead | None, timeout_seconds: float
    ) -> RelationalQueryError:
        """Sort one failure by server error number; only safe text crosses."""

        if isinstance(error, RelationalQueryError):
            return error
        if isinstance(error, ResourceAdapterError):
            return RelationalQueryError(error.code, str(error))
        number = errno(error)
        state = getattr(error, "sqlstate", None) or ""
        details: dict[str, object] = {"mysql_error": number} if number else {}
        if isinstance(error, TimeoutError) or number in _TIME_LIMITS:
            return RelationalQueryError(
                "mysql_query_timeout",
                f"The bounded MySQL read exceeded its deadline of "
                f"{timeout_seconds:g} seconds.",
                details,
            )
        if number in _DENIED:
            return RelationalQueryError(
                "not_permitted",
                "The MySQL account lacks a privilege this read needs.",
                details,
            )
        if number == 1792 or state == "25006":
            return RelationalQueryError(
                "read_only_violation", "A read cannot modify data.", details
            )
        if number in _UNDEFINED or number in _INVALID or state.startswith("42"):
            args: tuple[object, ...] = tuple(getattr(error, "args", ()))
            message = str(args[1])[:_MAX_SERVER_TEXT] if len(args) > 1 else ""
            if read is not None:
                details["canonical_sql"] = read.canonical_sql
            return RelationalQueryError(
                "query_invalid",
                message or "MySQL refused the query.",
                refused_read_details(details),
                undefined_object=number in _UNDEFINED,
            )
        if state.startswith("22"):
            return RelationalQueryError(
                "query_data_error",
                f"MySQL could not process a value in the query (error {number}).",
                details,
            )
        if number in _CONNECTION_LOST or state.startswith("08"):
            return RelationalQueryError(
                "mysql_connection_failed",
                "The connection to MySQL failed during the read.",
                details,
            )
        return RelationalQueryError(
            "mysql_query_failed",
            "MySQL could not complete the bounded read"
            + (f" (error {number})." if number else "."),
            details,
        )

    async def search(
        self,
        session: RelationalSession,
        schemas: tuple[str, ...],
        words: tuple[str, ...],
        limit: int,
    ) -> tuple[Mapping[str, object], ...]:
        if not words:
            return ()
        patterns = [f"%{_like_literal(word)}%" for word in words]
        matches = ", ".join(
            "(LOWER(t.TABLE_NAME) LIKE LOWER(%s)), EXISTS (SELECT 1 FROM information_schema.COLUMNS "
            "AS c WHERE c.TABLE_SCHEMA = t.TABLE_SCHEMA "
            "AND c.TABLE_NAME = t.TABLE_NAME AND LOWER(c.COLUMN_NAME) LIKE LOWER(%s))"
            for _ in words
        )
        rows = await session.fetch(
            "SELECT t.TABLE_SCHEMA, t.TABLE_NAME, t.TABLE_TYPE, t.TABLE_ROWS, "
            f"t.TABLE_COMMENT, {matches} FROM information_schema.TABLES AS t "
            f"WHERE t.TABLE_SCHEMA IN ({placeholders(len(schemas))}) "
            f"AND t.TABLE_TYPE IN {_TABLE_TYPES} LIMIT 100000",
            (*[item for pattern in patterns for item in (pattern, pattern)], *schemas),
        )
        lowered = {word.lower() for word in words}
        ranked = []
        for row in rows:
            flags = [bool(item) for item in row[5:]]
            named, columned = sum(flags[0::2]), sum(flags[1::2])
            if named + columned == 0:
                continue
            exact = int(str(row[1]).lower() in lowered)
            estimate = _estimate(row)
            ranked.append(
                ((-exact, -named, -columned, -(estimate or -1), row[0], row[1]), row)
            )
        chosen = [row for _, row in sorted(ranked)[: min(limit, _SEARCH_CANDIDATES)]]
        if not chosen:
            return ()
        keys = [(str(row[0]), str(row[1])) for row in chosen]
        columns = await table_columns(_connection(session), keys)
        inbound = await _inbound_counts(session, keys, schemas)
        return tuple(
            {
                "name": f"{schema}.{table}",
                "kind": _kind(row[2]),
                "columns": column_summary(
                    ", ".join(
                        f"{column.name} {column.native_type}"
                        for column in columns.get((schema, table), [])[
                            :_SUMMARY_COLUMNS
                        ]
                    ),
                    len(columns.get((schema, table), [])),
                ),
                "row_estimate": _estimate(row),
                **({"comment": comment} if (comment := _comment(row)) else {}),
                "inbound_foreign_keys": inbound.get((schema, table), 0),
            }
            for row, (schema, table) in zip(chosen, keys, strict=True)
        )

    async def describe(
        self, session: RelationalSession, schemas: tuple[str, ...], name: str
    ) -> Mapping[str, object] | None:
        parts = tuple(part.strip("`") for part in name.split(".", 1))
        bare = parts[-1]
        searched = (
            tuple(item for item in schemas if item == parts[0])
            or tuple(item for item in schemas if item.lower() == parts[0].lower())
            if len(parts) == 2
            else schemas
        )
        rows = (
            await session.fetch(
                "SELECT TABLE_SCHEMA, TABLE_NAME, TABLE_TYPE, TABLE_ROWS, TABLE_COMMENT "
                "FROM information_schema.TABLES "
                f"WHERE TABLE_SCHEMA IN ({placeholders(len(searched))}) "
                f"AND TABLE_TYPE IN {_TABLE_TYPES} AND LOWER(TABLE_NAME) = LOWER(%s) "
                "LIMIT 8",
                (*searched, bare),
            )
            if searched and bare
            else []
        )
        if rows:
            exact = [row for row in rows if row[1] == bare] or rows
            if len({row[0] for row in exact}) > 1 or len(exact) > 1:
                return {
                    "name": name,
                    "kind": "ambiguous",
                    "tables": [
                        {
                            "name": f"{row[0]}.{row[1]}",
                            "kind": _kind(row[2]),
                            "row_estimate": _estimate(row),
                        }
                        for row in exact
                    ],
                }
            return await _describe_table(session, exact[0], schemas)
        schema = next((item for item in schemas if item == name), None) or next(
            (item for item in schemas if item.lower() == name.lower()), None
        )
        if schema is None:
            return None
        listed = await session.fetch(
            "SELECT TABLE_SCHEMA, TABLE_NAME, TABLE_TYPE, TABLE_ROWS, "
            "COUNT(*) OVER () FROM information_schema.TABLES "
            f"WHERE TABLE_SCHEMA = %s AND TABLE_TYPE IN {_TABLE_TYPES} "
            "ORDER BY CAST(TABLE_NAME AS BINARY) LIMIT %s",
            (schema, DESCRIBE_MAX_LISTED_TABLES),
        )
        return {
            "name": schema,
            "kind": "schema",
            "tables": [
                {
                    "name": f"{row[0]}.{row[1]}",
                    "kind": _kind(row[2]),
                    "row_estimate": _estimate(row),
                }
                for row in listed
            ],
            "total_tables": int(cast(int, listed[0][4])) if listed else 0,
        }

    async def probe(
        self, session: RelationalSession, schemas: tuple[str, ...]
    ) -> dict[str, str]:
        sql = probe_sql(len(schemas))
        # The statement lists the databases once per part of its union.
        rows = await session.fetch(sql, schemas * (sql.count("%s") // len(schemas)))
        return {str(schema): str(token) for schema, token in rows}


def probe_sql(count: int) -> str:
    """One statement: a token per database that moves with tables, columns, keys.

    Each structural item hashes to 128 bits; the token sums them, order-free,
    so it needs no sort and no GROUP_CONCAT length. Row counts, statistics and
    UPDATE_TIME are never read.
    """

    listed = placeholders(count)

    def digest(*fields: str) -> str:
        return "MD5(CONCAT_WS(0x1f, " + ", ".join(fields) + "))"

    items = (
        "SELECT TABLE_SCHEMA AS s, "
        + digest("'t'", "TABLE_NAME", "TABLE_TYPE")
        + " AS d "
        f"FROM information_schema.TABLES WHERE TABLE_SCHEMA IN ({listed}) "
        f"AND TABLE_TYPE IN {_TABLE_TYPES}",
        "SELECT TABLE_SCHEMA, "
        + digest(
            "'c'",
            "TABLE_NAME",
            "COLUMN_NAME",
            "ORDINAL_POSITION",
            "COLUMN_TYPE",
            "IS_NULLABLE",
            "IFNULL(CONCAT('=', COLUMN_DEFAULT), '-')",
            "EXTRA",
            "IFNULL(COLLATION_NAME, '-')",
            "COLUMN_COMMENT",
        )
        + f" FROM information_schema.COLUMNS WHERE TABLE_SCHEMA IN ({listed})",
        "SELECT TABLE_SCHEMA, "
        + digest(
            "'i'",
            "TABLE_NAME",
            "INDEX_NAME",
            "SEQ_IN_INDEX",
            "IFNULL(COLUMN_NAME, '-')",
            "NON_UNIQUE",
            "INDEX_TYPE",
            "IFNULL(SUB_PART, '-')",
        )
        + f" FROM information_schema.STATISTICS WHERE TABLE_SCHEMA IN ({listed})",
        "SELECT TABLE_SCHEMA, "
        + digest("'v'", "TABLE_NAME", "IS_UPDATABLE")
        + f" FROM information_schema.VIEWS WHERE TABLE_SCHEMA IN ({listed})",
    )
    key_fields = (
        "'f'",
        "k.CONSTRAINT_NAME",
        "k.TABLE_SCHEMA",
        "k.TABLE_NAME",
        "k.COLUMN_NAME",
        "k.ORDINAL_POSITION",
        "k.REFERENCED_TABLE_SCHEMA",
        "k.REFERENCED_TABLE_NAME",
        "k.REFERENCED_COLUMN_NAME",
        "IFNULL(r.UPDATE_RULE, 'unknown')",
        "IFNULL(r.DELETE_RULE, 'unknown')",
    )
    keys_from = (
        "FROM information_schema.KEY_COLUMN_USAGE AS k "
        "LEFT JOIN information_schema.REFERENTIAL_CONSTRAINTS AS r "
        "ON r.CONSTRAINT_SCHEMA = k.CONSTRAINT_SCHEMA "
        "AND r.CONSTRAINT_NAME = k.CONSTRAINT_NAME AND r.TABLE_NAME = k.TABLE_NAME "
    )
    # A foreign key counts in the databases at both of its ends.
    keys = (
        f"SELECT k.TABLE_SCHEMA, {digest(*key_fields)} {keys_from}"
        f"WHERE k.TABLE_SCHEMA IN ({listed}) AND k.REFERENCED_TABLE_NAME IS NOT NULL",
        f"SELECT k.REFERENCED_TABLE_SCHEMA, {digest(*key_fields)} {keys_from}"
        f"WHERE k.REFERENCED_TABLE_SCHEMA IN ({listed}) "
        "AND k.REFERENCED_TABLE_SCHEMA <> k.TABLE_SCHEMA",
    )
    union = " UNION ALL ".join((*items, *keys))
    half = "CAST(CONV(SUBSTRING(x.d, {start}, 16), 16, 10) AS UNSIGNED)"
    return (
        "/* daita:mysql.change_probe */ SELECT sc.SCHEMA_NAME, CONCAT(COUNT(x.d), ':', "
        f"COALESCE(SUM({half.format(start=1)}), 0), ':', "
        f"COALESCE(SUM({half.format(start=17)}), 0)) "
        "FROM information_schema.SCHEMATA AS sc "
        f"LEFT JOIN ({union}) AS x ON x.s = sc.SCHEMA_NAME "
        f"WHERE sc.SCHEMA_NAME IN ({listed}) GROUP BY sc.SCHEMA_NAME"
    )


async def _describe_table(
    session: RelationalSession, row: Sequence[object], schemas: tuple[str, ...]
) -> Mapping[str, object]:
    schema, table = str(row[0]), str(row[1])
    connection = _connection(session)
    key = (schema, table)
    columns = (await table_columns(connection, [key])).get(key, [])
    indexes = (await table_indexes(connection, [key])).get(key, [])
    enum_types = await session.fetch(
        "SELECT COLUMN_NAME, COLUMN_TYPE FROM information_schema.COLUMNS "
        "WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s AND DATA_TYPE IN ('enum', 'set')",
        (schema, table),
    )
    enums = {str(name): _enum_values(str(kind)) for name, kind in enum_types}
    partitions = await session.fetch(
        "SELECT COUNT(*) FROM information_schema.PARTITIONS WHERE TABLE_SCHEMA = %s "
        "AND TABLE_NAME = %s AND PARTITION_NAME IS NOT NULL",
        (schema, table),
    )
    listed = placeholders(len(schemas))
    keys = await session.fetch(
        "SELECT k.TABLE_SCHEMA, k.TABLE_NAME, k.CONSTRAINT_NAME, k.COLUMN_NAME, "
        "k.REFERENCED_TABLE_SCHEMA, k.REFERENCED_TABLE_NAME, k.REFERENCED_COLUMN_NAME "
        "FROM information_schema.KEY_COLUMN_USAGE AS k "
        "WHERE k.REFERENCED_TABLE_NAME IS NOT NULL "
        f"AND k.TABLE_SCHEMA IN ({listed}) AND k.REFERENCED_TABLE_SCHEMA IN ({listed}) "
        "AND ((k.TABLE_SCHEMA = %s AND k.TABLE_NAME = %s) OR "
        "(k.REFERENCED_TABLE_SCHEMA = %s AND k.REFERENCED_TABLE_NAME = %s)) "
        "ORDER BY k.TABLE_SCHEMA, k.TABLE_NAME, k.CONSTRAINT_NAME, k.ORDINAL_POSITION "
        "LIMIT 2048",
        (*schemas, *schemas, schema, table, schema, table),
    )
    grouped: dict[tuple[str, str, str], list[Sequence[object]]] = {}
    for item in keys:
        grouped.setdefault((str(item[0]), str(item[1]), str(item[2])), []).append(item)
    sources = sorted({(s, t) for s, t, _ in grouped})
    unique_keys = {
        source: [set(index.columns) for index in found if index.unique]
        for source, found in (await table_indexes(connection, sources)).items()
    }
    primary_key = [
        column.name
        for column in sorted(
            (item for item in columns if item.primary_key_ordinal),
            key=lambda item: cast(int, item.primary_key_ordinal),
        )
    ]
    shown = columns[:DESCRIBE_MAX_COLUMNS]
    return {
        "name": f"{schema}.{table}",
        "kind": _kind(row[2]),
        "comment": _comment(row) or None,
        "row_estimate": _estimate(row),
        "partitions": int(cast(int, partitions[0][0])) if partitions else 0,
        "columns": [
            {
                "name": column.name,
                "type": column.native_type,
                "nullable": column.nullable,
                **({"comment": column.comment} if column.comment else {}),
                **(
                    {"enum_values": enums[column.name]}
                    if enums.get(column.name)
                    else {}
                ),
            }
            for column in shown
        ],
        "columns_truncated": len(columns) > DESCRIBE_MAX_COLUMNS,
        "primary_key": primary_key,
        "unique_keys": [
            list(index.columns)
            for index in indexes
            if index.unique and list(index.columns) != primary_key
        ],
        "relationships": [
            {
                "from": f"{source_schema}.{source_table}",
                "to": f"{items[0][4]}.{items[0][5]}",
                "columns": [[str(item[3]), str(item[6])] for item in items][:32],
                "cardinality": (
                    "one_to_one"
                    if any(
                        found <= {str(item[3]) for item in items}
                        for found in unique_keys.get((source_schema, source_table), [])
                    )
                    else "many_to_one"
                ),
            }
            for (source_schema, source_table, _), items in list(grouped.items())[:32]
        ],
    }


async def _inbound_counts(
    session: RelationalSession,
    keys: Sequence[tuple[str, str]],
    schemas: tuple[str, ...],
) -> dict[tuple[str, str], int]:
    targets = {f"{schema}.{table}" for schema, table in keys}
    rows = await session.fetch(
        "SELECT REFERENCED_TABLE_SCHEMA, REFERENCED_TABLE_NAME, "
        "COUNT(DISTINCT TABLE_SCHEMA, TABLE_NAME, CONSTRAINT_NAME) "
        "FROM information_schema.KEY_COLUMN_USAGE "
        f"WHERE REFERENCED_TABLE_NAME IS NOT NULL "
        f"AND TABLE_SCHEMA IN ({placeholders(len(schemas))}) "
        "GROUP BY REFERENCED_TABLE_SCHEMA, REFERENCED_TABLE_NAME",
        schemas,
    )
    return {
        (str(row[0]), str(row[1])): int(cast(int, row[2]))
        for row in rows
        if f"{row[0]}.{row[1]}" in targets
    }


def _connection(session: RelationalSession) -> Any:
    return cast(_Session, session).connection


def _like_literal(word: str) -> str:
    return word.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _kind(table_type: object) -> str:
    return "view" if table_type == "VIEW" else "table"


def _estimate(row: Sequence[object]) -> int | None:
    value = row[3]
    return int(value) if row[2] != "VIEW" and isinstance(value, int) else None


def _comment(row: Sequence[object]) -> str:
    # A view's comment is the word VIEW, which says nothing.
    return "" if row[2] == "VIEW" else str(row[4] or "")


def _enum_values(column_type: str) -> list[str]:
    inner = column_type[column_type.find("(") + 1 : column_type.rfind(")")]
    values: list[str] = []
    current: list[str] = []
    quoted = False
    index = 0
    while index < len(inner):
        character = inner[index]
        if character == "'":
            if quoted and inner[index + 1 : index + 2] == "'":
                current.append("'")
                index += 1
            else:
                quoted = not quoted
        elif character == "," and not quoted:
            values.append("".join(current))
            current = []
        elif quoted:
            current.append(character)
        index += 1
    values.append("".join(current))
    return values[:64]


__all__ = ["MySQLEngine", "probe_sql", "set_time_limit"]
