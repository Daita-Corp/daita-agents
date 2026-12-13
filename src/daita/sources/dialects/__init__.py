"""Built-in SQL dialects and the lookup that keeps ``sql_dialect`` names working.

Pure Python and loaded on first use; no module here imports sqlglot until a
statement is parsed.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from .base import DOLLAR_NUMERIC, NO_PARAMETERS, QMARK, ParameterStyle, SqlDialect
from .duckdb import DUCKDB
from .mysql import MYSQL
from .postgresql import POSTGRESQL
from .sqlite import SQLITE

SQL_DIALECTS: Mapping[str, SqlDialect] = MappingProxyType(
    {dialect.name: dialect for dialect in (SQLITE, POSTGRESQL, DUCKDB, MYSQL)}
)


def resolve_dialect(value: SqlDialect | str) -> SqlDialect:
    """The dialect object for an object or a built-in dialect name."""

    if isinstance(value, SqlDialect):
        return value
    dialect = SQL_DIALECTS.get(value) if isinstance(value, str) else None
    if dialect is None:
        raise ValueError(f"unsupported SQL dialect {value}")
    return dialect


def parameter_hints() -> str:
    """How each built-in dialect binds values, for tool schema descriptions."""

    return "; ".join(
        dialect.parameter_hint
        for dialect in SQL_DIALECTS.values()
        if dialect.parameter_hint
    )


__all__ = [
    "DOLLAR_NUMERIC",
    "DUCKDB",
    "MYSQL",
    "NO_PARAMETERS",
    "POSTGRESQL",
    "QMARK",
    "SQLITE",
    "SQL_DIALECTS",
    "ParameterStyle",
    "SqlDialect",
    "parameter_hints",
    "resolve_dialect",
]
