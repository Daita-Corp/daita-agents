"""MySQL and MariaDB: backtick names kept as written, the source's databases, ``?``.

The server reads a statement differently from sqlglot in a few places, so a scan of
the raw text refuses what the parse cannot be trusted with before anything else:
``--`` not followed by whitespace (``1--SLEEP(5)`` runs on the server), executable
``/*! */`` and ``/*M! */`` comments, optimizer hints ``/*+ */`` and user or system
variables. Every called name, as written, must be a built-in on the allow-list
below: an unqualified name the server does not know resolves to a stored function
in the current database, and a qualified call always names a stored routine.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from ...domains.data.sql.analysis import analyze_sql
from ...domains.data.sql.contracts import (
    MAX_SQL_CHARACTERS,
    SqlAnalysis,
    SqlAnalysisError,
    SqlTableReference,
    SqlValidationIssue,
)
from ...domains.data.sql.read_validation import (
    function_not_allowed,
    introspection_refused,
    out_of_scope,
    resource_id_in_scope,
)
from .base import ParameterStyle, SqlDialect, no_lookups, unchanged

# Whole literals, quoted names and comments, as the server lexes them with the
# session's sql_mode (backslash escapes on, no ANSI_QUOTES).
_TOKENS = re.compile(
    r"""
    '(?:[^'\\]|\\.|'')*'
    | "(?:[^"\\]|\\.|"")*"
    | `(?:[^`]|``)*`
    | (?P<comment>/\*.*?\*/)
    | \#[^\n]*
    | --[\s][^\n]*
    | --$
    """,
    re.DOTALL | re.VERBOSE,
)
SYSTEM_SCHEMAS = frozenset({"mysql", "sys", "performance_schema", "information_schema"})
# Locks, waits and file reads: never callable, with a message that says so.
_REFUSED_FUNCTIONS = frozenset(
    {
        "BENCHMARK",
        "GET_LOCK",
        "IS_FREE_LOCK",
        "IS_USED_LOCK",
        "LAST_INSERT_ID",
        "LASTVAL",
        "LOAD_FILE",
        "MASTER_GTID_WAIT",
        "MASTER_POS_WAIT",
        "NEXTVAL",
        "RELEASE_ALL_LOCKS",
        "RELEASE_LOCK",
        "SETVAL",
        "SLEEP",
        "SOURCE_POS_WAIT",
        "WAIT_FOR_EXECUTED_GTID_SET",
        "WAIT_UNTIL_SQL_THREAD_AFTER_GTIDS",
    }
)
# Built-in functions both servers share or one of them has; each reads only its
# arguments or the session's own harmless facts.
_BUILTIN_FUNCTIONS = frozenset("""
    ABS ACOS ADDDATE ADDTIME AES_DECRYPT AES_ENCRYPT ANY_VALUE ASCII ASIN ATAN ATAN2
    AVG BIN BIN_TO_UUID BIT_AND BIT_COUNT BIT_LENGTH BIT_OR BIT_XOR CAN_ACCESS_COLUMN
    CAST CEIL CEILING CHAR CHAR_LENGTH CHARACTER_LENGTH CHARSET CHR COALESCE
    COERCIBILITY COLLATION COMPRESS CONCAT CONCAT_WS CONNECTION_ID CONV CONVERT
    CONVERT_TZ COS COT COUNT CRC32 CUME_DIST CURDATE CURRENT_DATE CURRENT_ROLE
    CURRENT_TIME CURRENT_TIMESTAMP CURRENT_USER CURTIME DATABASE DATE DATE_ADD
    DATE_FORMAT DATE_SUB DATEDIFF DAY DAYNAME DAYOFMONTH DAYOFWEEK DAYOFYEAR DECODE
    DEGREES DENSE_RANK ELT ENCODE EXP EXPORT_SET EXTRACT EXTRACTVALUE FIELD
    FIND_IN_SET FIRST_VALUE FLOOR FORMAT FORMAT_BYTES FORMAT_PICO_TIME FROM_BASE64
    FROM_DAYS FROM_UNIXTIME GREATEST GROUP_CONCAT GROUPING HEX HOUR ICU_VERSION IF
    IFNULL INET6_ATON INET6_NTOA INET_ATON INET_NTOA INSERT INSTR INTERVAL IS_IPV4
    IS_IPV4_COMPAT IS_IPV4_MAPPED IS_IPV6 IS_UUID ISNULL JSON_ARRAY JSON_ARRAYAGG
    JSON_ARRAY_APPEND JSON_ARRAY_INSERT JSON_ARRAY_INTERSECT JSON_COMPACT
    JSON_CONTAINS JSON_CONTAINS_PATH JSON_DEPTH JSON_DETAILED JSON_EQUALS JSON_EXISTS
    JSON_EXTRACT JSON_INSERT JSON_KEYS JSON_LENGTH JSON_LOOSE JSON_MERGE
    JSON_MERGE_PATCH JSON_MERGE_PRESERVE JSON_NORMALIZE JSON_OBJECT JSON_OBJECTAGG
    JSON_OBJECT_FILTER_KEYS JSON_OBJECT_TO_ARRAY JSON_OVERLAPS JSON_PRETTY JSON_QUERY
    JSON_QUOTE JSON_REMOVE JSON_REPLACE JSON_SCHEMA_VALID
    JSON_SCHEMA_VALIDATION_REPORT JSON_SEARCH JSON_SET JSON_STORAGE_FREE
    JSON_STORAGE_SIZE JSON_TABLE JSON_TYPE JSON_UNQUOTE JSON_VALID JSON_VALUE LAG
    LAST_DAY LAST_VALUE LCASE LEAD LEAST LEFT LENGTH LENGTHB LN LOCALTIME
    LOCALTIMESTAMP LOCATE LOG LOG10 LOG2 LOWER LPAD LTRIM MAKE_SET MAKEDATE MAKETIME
    MATCH MAX MD5 MEDIAN MICROSECOND MID MIN MINUTE MOD MONTH MONTHNAME
    NATURAL_SORT_KEY NOW NTH_VALUE NTILE NULLIF NVL NVL2 OCT OCTET_LENGTH ORD
    PERCENT_RANK PERCENTILE_CONT PERCENTILE_DISC PERIOD_ADD PERIOD_DIFF PI POSITION
    POW POWER QUARTER QUOTE RADIANS RAND RANDOM_BYTES RANK REGEXP_INSTR REGEXP_LIKE
    REGEXP_REPLACE REGEXP_SUBSTR REPEAT REPLACE REVERSE RIGHT ROLES_GRAPHML ROUND
    ROW_NUMBER RPAD RTRIM SCHEMA SEC_TO_TIME SECOND SESSION_USER SFORMAT SHA SHA1
    SHA2 SIGN SIN SOUNDEX SPACE SQRT STATEMENT_DIGEST STATEMENT_DIGEST_TEXT STD
    STDDEV STDDEV_POP STDDEV_SAMP STR_TO_DATE STRCMP SUBDATE SUBSTR SUBSTRING
    SUBSTRING_INDEX SUBTIME SUM SYSDATE SYSTEM_USER TAN TIME TIME_FORMAT TIME_TO_SEC
    TIMEDIFF TIMESTAMP TIMESTAMPADD TIMESTAMPDIFF TO_BASE64 TO_CHAR TO_DAYS
    TO_SECONDS TRIM TRUNCATE UCASE UNCOMPRESS UNCOMPRESSED_LENGTH UNHEX
    UNIX_TIMESTAMP UPDATEXML UPPER USER UTC_DATE UTC_TIME UTC_TIMESTAMP UUID
    UUID_SHORT UUID_TO_BIN VALUES VAR_POP VAR_SAMP VARIANCE VERSION WEEK WEEKDAY
    WEEKOFYEAR WEIGHT_STRING YEAR YEARWEEK
    """.split())
# Spatial functions are pure and many; both servers name them ST_ and MBR.
_BUILTIN_PREFIXES = ("ST_", "MBR")
# Reserved words and type names that can stand before "(" without being a call.
_GRAMMAR = frozenset("""
    AGAINST ALL AND ANY AS BETWEEN BIGINT BINARY BY CASE CHARACTER COLUMNS DATETIME
    DEC DECIMAL DISTINCT DIV DOUBLE ELSE END ESCAPE EXCEPT EXISTS FLOAT FOR FORCE
    FROM GROUP HAVING IGNORE IN INDEX INT INTEGER INTERSECT INTO IS JOIN KEY LATERAL
    LIKE LIMIT NCHAR NESTED NOT NUMERIC OFFSET ON OR ORDER OVER PARTITION PATH REAL
    RECURSIVE REGEXP RLIKE ROW SELECT SET SIGNED SMALLINT SOME TABLE THEN UNION
    UNSIGNED UPDATE USE USING VARBINARY VARCHAR WHEN WHERE WINDOW WITH XOR
    """.split())
# Names before "(" that define rather than call: INSERT INTO t (a), AS x (a).
_DEFINING = frozenset({"AS", "INTO", "INSERT", "IGNORE", "TABLE", "WITH", "RECURSIVE"})


def _refusal(code: str, message: str) -> SqlAnalysisError:
    return SqlAnalysisError(code, message)


def scan(sql: str) -> tuple[int, ...]:
    """Refuse what the parser cannot be trusted with; return each ``?``'s offset."""

    placeholders: list[int] = []
    position = 0
    for match in _TOKENS.finditer(sql):
        _check_gap(sql[position : match.start()], position, placeholders)
        comment = match.group("comment")
        if comment is not None and (
            comment[2:3] in {"!", "+"} or comment.startswith("/*M!")
        ):
            raise _refusal(
                "sql_comment_not_allowed",
                "MySQL executable comments (/*! */) and optimizer hints (/*+ */) "
                "are not allowed.",
            )
        position = match.end()
    _check_gap(sql[position:], position, placeholders)
    return tuple(placeholders)


def _check_gap(text: str, offset: int, placeholders: list[int]) -> None:
    if "--" in text:
        raise _refusal(
            "sql_comment_not_allowed",
            "In MySQL '--' starts a comment only before a space; write "
            "'- -' for two minus signs.",
        )
    if "/*" in text:
        raise _refusal("sql_parse_error", "SQL has an unterminated comment.")
    if "@" in text:
        raise _refusal(
            "variable_not_allowed",
            "MySQL user and system variables (@name, @@name) are not allowed.",
        )
    placeholders.extend(
        offset + index for index, char in enumerate(text) if char == "?"
    )


def driver_sql(sql: str) -> str:
    """The text for a driver that formats ``%s``: ``?`` becomes ``%s``, ``%`` doubles."""

    placeholders = set(scan(sql))
    return "".join(
        "%s" if index in placeholders else ("%%" if char == "%" else char)
        for index, char in enumerate(sql)
    )


def _analyze(sql: str, dialect: SqlDialect) -> SqlAnalysis:
    if isinstance(sql, str) and len(sql) <= dialect.max_sql_characters:
        scan(sql)
    return analyze_sql(sql, dialect)


def _identifier(name: str) -> str:
    return name.strip().strip("`")


def _check_relation(
    table: SqlTableReference,
    source_id: str,
    allowed: frozenset[str] | None,
    schemas: tuple[str, ...],
) -> tuple[str, str] | SqlValidationIssue | None:
    """Names keep their case: a spelling the catalog does not hold matches nothing."""

    parts = tuple(_identifier(name) for name, _quoted in table.qualified_parts)
    if len(parts) == 1:
        if not table.name_quoted and parts[0].upper() == "DUAL":
            return None
        if not schemas:
            return out_of_scope(table)
        parts = (schemas[0], parts[0])
    if len(parts) != 2:
        return out_of_scope(table)
    schema, name = parts
    full_name = f"{schema}.{name}"
    if schema.lower() in SYSTEM_SCHEMAS:
        if allowed is not None:
            return introspection_refused(table)
    elif schema not in schemas:
        return SqlValidationIssue(
            "schema_not_configured",
            f"{table.qualified_name} is in database {schema}, which is not attached "
            "to this source. Add the database to the source to read it.",
            {"relation": table.qualified_name, "schema": schema},
        )
    resource_id = resource_id_in_scope(source_id, full_name, allowed)
    return out_of_scope(table) if resource_id is None else (resource_id, full_name)


def _written_calls(sqlglot: Any, sql: str) -> tuple[str, ...]:
    """Every name written before "(" that is a call, upper-cased, qualified ones
    prefixed with their qualifier."""

    tokens = sqlglot.Dialect.get_or_raise("mysql").tokenize(sql)
    types = sqlglot.TokenType
    calls: set[str] = set()
    for index, token in enumerate(tokens[:-1]):
        if tokens[index + 1].token_type is not types.L_PAREN:
            continue
        if token.token_type in (types.STRING, types.NUMBER, types.R_PAREN):
            continue
        if not re.fullmatch(r"[A-Za-z0-9_$\x80-\U0010ffff]+", token.text):
            continue
        name = token.text.upper()[:256]
        before = tokens[index - 1] if index else None
        if before is not None and before.token_type is types.DOT:
            # INSERT INTO db.t (a): a qualified table, not a call.
            if index > 2 and tokens[index - 3].text.upper() in _DEFINING:
                continue
            qualifier = tokens[index - 2].text if index > 1 else ""
            calls.add(f"{qualifier.upper()[:128]}.{name}")
            continue
        quoted = token.token_type is types.IDENTIFIER
        if not quoted and name in _GRAMMAR:
            continue
        if before is not None and before.text.upper() in _DEFINING:
            continue
        if (
            before is not None
            and before.token_type is types.COMMA
            and (_defines_cte(tokens, index + 1, types))
        ):
            continue
        calls.add(f"`{token.text}`" if quoted else name)
    return tuple(sorted(calls))


def _defines_cte(tokens: Sequence[Any], open_index: int, types: Any) -> bool:
    """``, name (a, b) AS (`` inside WITH: a column list, not a call."""

    depth = 0
    for index in range(open_index, len(tokens)):
        kind = tokens[index].token_type
        if kind is types.L_PAREN:
            depth += 1
        elif kind is types.R_PAREN:
            depth -= 1
            if depth == 0:
                after = tokens[index + 1] if index + 1 < len(tokens) else None
                return after is not None and after.text.upper() == "AS"
    return False


def _server_resolved(
    root: Any, exp: Any, sqlglot: Any, sql: str
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    return (), (), _written_calls(sqlglot, sql)


def _allowed_call(name: str) -> bool:
    return name in _BUILTIN_FUNCTIONS or name.startswith(_BUILTIN_PREFIXES)


def _function_issues(analysis: SqlAnalysis) -> tuple[SqlValidationIssue, ...]:
    refused = tuple(
        sorted(
            name
            for name in analysis.written_call_names
            if name in _REFUSED_FUNCTIONS or not _allowed_call(name)
        )
    )
    return function_not_allowed(refused)


def _parameter_issues(
    analysis: SqlAnalysis, parameters: Sequence[object], display_name: str
) -> tuple[SqlValidationIssue, ...]:
    issues = []
    if analysis.invalid_parameter_count or analysis.parameter_ordinals:
        issues.append(
            SqlValidationIssue(
                "parameter_style_invalid",
                f"{display_name} query parameters must use ? placeholders.",
            )
        )
    if analysis.positional_parameter_count != len(parameters):
        issues.append(
            SqlValidationIssue(
                "parameter_count_mismatch",
                f"{display_name} positional parameter count does not match the SQL "
                "placeholders.",
                {
                    "expected": analysis.positional_parameter_count,
                    "received": len(parameters),
                },
            )
        )
    if any(isinstance(value, (list, tuple, dict, set)) for value in parameters):
        issues.append(
            SqlValidationIssue(
                "parameter_value_invalid",
                f"{display_name} parameters must be single values, not lists or "
                "objects.",
            )
        )
    return tuple(issues)


MYSQL_PARAMETERS = ParameterStyle(
    hint="? values follow SQL occurrence order",
    count=lambda placeholders, ordinals: placeholders,
    issues=_parameter_issues,
)


MYSQL = SqlDialect(
    name="mysql",
    display_name="MySQL",
    sqlglot_name="mysql",
    max_sql_characters=MAX_SQL_CHARACTERS,
    quote="`",
    # Identity: discovery records names exactly as information_schema reports them.
    fold=lambda name, quoted: _identifier(name),
    reference_key=lambda name, quoted: _identifier(name),
    fixed_relations=(),
    allow_explain=False,
    parameters=MYSQL_PARAMETERS,
    analyze=_analyze,
    prepare_parse=unchanged,
    unresolved_function=lambda function, name, namespace, anonymous, exp: (
        namespace is not None
    ),
    server_resolved=_server_resolved,
    check_relation=_check_relation,
    function_issues=_function_issues,
    function_lookups=no_lookups,
)
