"""Export SQL analysis and read and write policy APIs for the data domain."""

from .analysis import (
    _load_sqlglot as _load_sqlglot,
    analyze_postgresql_sql,
    analyze_sqlite_sql,
)
from .contracts import (
    MAX_SQL_CHARACTERS,
    MAX_SQL_PARAMETERS,
    NEW_TABLE_MAX_ROWS,
    SCHEMA_OPERATIONS,
    WRITE_OPERATIONS,
    CheckedRead,
    ResourceSchema,
    SqlAnalysis,
    SqlAnalysisError,
    SqlTableReference,
    SqlValidationIssue,
    SqlValidationResult,
    WriteFacts,
    WritePreview,
    checked_reads,
    denied_relations,
    normalize_sql,
    shown_row_key,
    sqlite_declared_type_affinity,
    sqlite_identifier_key,
    write_facts,
    write_permission_issue,
)
from .duckdb_read import (
    MAX_FILE_QUERY_SQL_CHARACTERS,
    DuckDBReadValidationError,
    ValidatedDuckDBRead,
    validate_duckdb_read,
)
from .read_validation import resource_id_in_scope, validate_read


def __getattr__(name: str) -> frozenset[str]:
    # The dialect names live with the dialects, loaded on first use.
    if name == "SQL_READ_DIALECTS":
        from ....sources.dialects import SQL_DIALECTS

        return frozenset(SQL_DIALECTS)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CheckedRead",
    "MAX_SQL_CHARACTERS",
    "MAX_SQL_PARAMETERS",
    "MAX_FILE_QUERY_SQL_CHARACTERS",
    "NEW_TABLE_MAX_ROWS",
    "SCHEMA_OPERATIONS",
    "SQL_READ_DIALECTS",
    "DuckDBReadValidationError",
    "ResourceSchema",
    "SqlAnalysis",
    "SqlAnalysisError",
    "SqlTableReference",
    "SqlValidationIssue",
    "SqlValidationResult",
    "ValidatedDuckDBRead",
    "WRITE_OPERATIONS",
    "WriteFacts",
    "WritePreview",
    "analyze_postgresql_sql",
    "analyze_sqlite_sql",
    "checked_reads",
    "denied_relations",
    "normalize_sql",
    "resource_id_in_scope",
    "shown_row_key",
    "sqlite_declared_type_affinity",
    "sqlite_identifier_key",
    "validate_read",
    "validate_duckdb_read",
    "write_facts",
    "write_permission_issue",
]
