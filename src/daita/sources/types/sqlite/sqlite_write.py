"""Preview and transactionally execute one policy-checked SQLite write.

Preview runs the exact statement in a transaction and rolls it back, so SQLite
itself says which rows it touches. Apply runs it again, commits only if it touched
the same rows, and otherwise rolls back. Temporary triggers log each row before and
after; ``RETURNING`` says which logged rows the statement touched itself, as opposed
to the file's own triggers and cascades. A schema statement runs the same way, without
the row log.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, TypeVar

from ...._json import FrozenJsonObject, canonical_json
from ....capabilities import (
    EffectEvidenceBasis,
    EffectObservation,
    EffectOutcome,
    ToolExecution,
)
from ....catalog.models import ResourceKind, catalog_resource_id
from ....domains.data.capabilities import VerifiedEffect
from ....domains.data.sql import (
    SqlValidationIssue,
    WriteFacts,
    WritePreview,
    shown_row_key,
)
from ....domains.data.sql.contracts import SCHEMA_OPERATIONS, sqlite_identifier_key
from ....storage.sqlite_records import (
    RelationalWriteScope,
    SourcePermissionStateError,
)
from ...errors import RelationalWriteCancelled, RelationalWriteError
from ...models import SourceRegistration
from ...protocols import SourcePermissionStore
from ...write_permission import (
    current_write_scope,
    readable_write_scopes,
    writable_source,
)
from ...write_readiness import (
    RelationalWriteReadiness,
    unwritable_source_readiness,
    write_readiness,
)
from .sqlite import SOURCE_FILE_LOCKS, SQLiteSourceError, require_outside_agent_homes
from .sqlite_query import (
    SQLiteQueryError,
    _AdmittedSQLiteFile,
    _json_value,
    _regular_unaliased_path,
    _reject_wal_format,
    _require_admitted_identity,
)
from .sqlite_write_sql import RESERVED_PREFIX, SQLiteStatement, describe_write

_T = TypeVar("_T")
_MINIMUM_SQLITE = (3, 37, 0)  # RETURNING needs 3.35, PRAGMA table_list 3.37.
_COMPUTED_AT_WRITE = "(computed when written)"
_MAX_SAMPLE_ROWS = 5
_MAX_SAMPLE_BYTES = 64 * 1_024
_MAX_LISTED_NAMES = 16
_SAMPLE_CELL_CHARACTERS = 1_024
# Logged rows per allowed row: a trigger may touch the target table again.
_LOGGED_ROWS_PER_ROW = 10
_LOG = f"{RESERVED_PREFIX}_log"
_ROW_LIMIT = f"{RESERVED_PREFIX}_row_limit"
# Results that can differ between preview and apply.
_VARYING = frozenset(
    {
        "changes",
        "current_date",
        "current_time",
        "current_timestamp",
        "date",
        "datetime",
        "julianday",
        "last_insert_rowid",
        "random",
        "randomblob",
        "strftime",
        "time",
        "timediff",
        "total_changes",
        "unixepoch",
    }
)
_CASCADING = frozenset({"CASCADE", "SET NULL", "SET DEFAULT"})
_CONFLICT_REPLACE = re.compile(r"\bON\s+CONFLICT\s+REPLACE\b", re.IGNORECASE)


class _CommitUnknown(Exception):
    """COMMIT failed and the transaction could not be rolled back."""


@dataclass(frozen=True, slots=True)
class _Column:
    name: str
    required: bool
    primary_key: int
    generated: bool


@dataclass(frozen=True, slots=True)
class _LiveTable:
    """What the file says about one table: columns, keys and what a write reaches."""

    name: str
    columns: tuple[_Column, ...]
    # The unshadowed rowid alias, or None for a WITHOUT ROWID table.
    rowid: str | None
    # Each unique index over whole columns, primary key first.
    unique_keys: tuple[tuple[str, ...], ...]
    # Tables whose foreign keys change when this table's rows do.
    cascades: frozenset[str]
    # Storage tables of virtual tables, written when a trigger feeds one.
    shadows: frozenset[str]
    replaces_on_conflict: bool
    structure_sha256: str

    @property
    def identity(self) -> tuple[str, ...]:
        if self.rowid is not None:
            return (self.rowid,)
        keyed = sorted(
            (item for item in self.columns if item.primary_key),
            key=lambda item: item.primary_key,
        )
        return tuple(_quoted(item.name) for item in keyed)


@dataclass(slots=True)
class _Reached:
    """What SQLite's authorizer reports while it compiles the statement."""

    triggers: dict[str, None] = field(default_factory=dict)
    cascades: dict[str, None] = field(default_factory=dict)
    varies: bool = False


class SQLiteWriteBackend:
    """Own the one write flow: inspection, preview and the bounded transaction."""

    def __init__(
        self,
        sources: SourcePermissionStore,
        *,
        agent_home: Path | None = None,
        clock: Callable[[], datetime] | None = None,
        statement_timeout_seconds: float = 5.0,
        lock_timeout_seconds: float = 5.0,
    ) -> None:
        self._sources = sources
        self._agent_home = agent_home
        self._clock = clock or (lambda: datetime.now(UTC))
        self._statement_timeout_seconds = float(statement_timeout_seconds)
        self._lock_timeout_seconds = float(lock_timeout_seconds)

    def describe(
        self,
        sql: str,
        *,
        source_id: str,
        parameters: Sequence[object] = (),
        allowed_resource_ids: frozenset[str] | None = None,
        schemas: tuple[str, ...] = (),
    ) -> WriteFacts | tuple[SqlValidationIssue, ...]:
        """Parse for early errors; the live table is checked in each transaction."""

        return describe_write(
            sql,
            source_id=source_id,
            parameters=parameters,
            allowed_resource_ids=allowed_resource_ids,
            schemas=schemas,
        )

    async def _registration(self, agent_id: str, source_id: str) -> SourceRegistration:
        return await writable_source(
            self._sources, agent_id, source_id, adapter_id="sqlite", label="SQLite"
        )

    async def _permission(
        self, registration: SourceRegistration, facts: WriteFacts
    ) -> RelationalWriteScope | None:
        """The table's write permission; a table still to be created has none."""

        if facts.operation == "create_table":
            await readable_write_scopes(self._sources, registration, facts)
            return None
        return await current_write_scope(self._sources, registration, facts)

    # --- Inspection and readiness -------------------------------------------

    async def inspect_write_table(
        self, *, agent_id: str, source_id: str, table: str
    ) -> Mapping[str, tuple[str, ...]]:
        """Read one table live for enabling writes: what can be written, by name."""

        registration = await self._registration(agent_id, source_id)
        live = await self._inspect(registration, table)
        writable = tuple(item.name for item in live.columns if not item.generated)
        return {
            "columns": writable,
            "update_columns": writable,
            "insert_columns": writable,
            "operations": ("update", "insert", "delete"),
        }

    async def relational_write_readiness(
        self, *, agent_id: str, source_id: str, table: str
    ) -> RelationalWriteReadiness:
        """Inspect one table's stored scope without granting or mutating anything."""

        try:
            registration = await self._registration(agent_id, source_id)
        except RelationalWriteError:
            return unwritable_source_readiness(source_id, table)
        resource_id = catalog_resource_id(source_id, ResourceKind.TABLE, table)
        rejection = "resource_write_not_allowed"
        scope: RelationalWriteScope | None = None
        try:
            scopes = await self._sources.list_relational_write_scopes(
                agent_id, source_id
            )
            scope = next(
                (item for item in scopes if item.resource_id == resource_id), None
            )
        except SourcePermissionStateError:
            rejection = "source_permission_state_invalid"
        if scope is None:
            return write_readiness(
                source_id,
                table,
                (),
                rejections=(rejection,),
                remediation=("configure_source_permissions",),
            )
        try:
            await self._inspect(registration, table)
        except RelationalWriteError as error:
            return write_readiness(
                source_id,
                table,
                scope.allowed_operations,
                scope_ready=True,
                rejections=(error.error_code,),
                remediation=("check_file_and_table",),
            )
        return write_readiness(
            source_id,
            table,
            scope.allowed_operations,
            scope_ready=True,
            relation={"base_table": True},
            rejections=(),
            remediation=(),
        )

    async def _inspect(
        self, registration: SourceRegistration, table: str
    ) -> _LiveTable:
        """The live table, from a transaction that proves the file takes writes."""

        def work(stop: threading.Event) -> _LiveTable:
            return self._transaction(
                registration, stop, lambda connection: _live_table(connection, table)
            )

        return await _in_thread(work)

    # --- Preview and apply ---------------------------------------------------

    async def preview(
        self, *, agent_id: str, source_id: str, facts: WriteFacts
    ) -> WritePreview:
        """Run the statement in a transaction and roll it back."""

        registration = await self._registration(agent_id, source_id)
        scope = await self._permission(registration, facts)

        def work(stop: threading.Event) -> WritePreview:
            return self._transaction(
                registration,
                stop,
                lambda connection: _run_statement(
                    connection, registration, facts, scope
                ),
            )

        return await _in_thread(work)

    async def apply(
        self,
        *,
        agent_id: str,
        source_id: str,
        execution: ToolExecution,
        facts: WriteFacts,
        preview_fingerprint: str,
        expected_affected_rows: int,
    ) -> VerifiedEffect:
        """Execute one receipt-backed write and classify commit certainty."""

        if execution.effect_receipt_id is None:
            raise RelationalWriteError(
                "write_receipt_unavailable",
                "Runtime receipt reservation is required before native execution.",
            )
        not_dispatched = EffectObservation(
            EffectOutcome.NOT_APPLIED, EffectEvidenceBasis.LOCAL_NOT_DISPATCHED
        )
        try:
            registration = await self._registration(agent_id, source_id)
            scope = await self._permission(registration, facts)
        except asyncio.CancelledError as error:
            raise RelationalWriteCancelled(not_dispatched) from error
        except RelationalWriteError as error:
            raise RelationalWriteError(
                error.error_code, str(error), effect_observation=not_dispatched
            ) from None

        def run(connection: sqlite3.Connection) -> WritePreview:
            again = _run_statement(connection, registration, facts, scope)
            if (
                again.preview_fingerprint != preview_fingerprint
                or again.affected_rows != expected_affected_rows
            ):
                raise RelationalWriteError(
                    "write_state_changed",
                    "The target rows or the table changed after approval.",
                )
            return again

        loop = asyncio.get_running_loop()
        ended = False

        def end_permission() -> None:
            # A name's permission ends before its table comes or goes, so nothing that
            # interrupts this write can leave one behind for the next table.
            nonlocal ended
            try:
                asyncio.run_coroutine_threadsafe(
                    self._sources.end_table_writes(
                        agent_id, source_id, facts.resource_id
                    ),
                    loop,
                ).result(self._lock_timeout_seconds)
            except Exception:
                raise RelationalWriteError(
                    "write_permission_not_ended",
                    f"The write permission for {facts.table} could not be ended first.",
                ) from None
            ended = True

        stop = threading.Event()
        worker = asyncio.create_task(
            asyncio.to_thread(
                self._transaction,
                registration,
                stop,
                run,
                commit=True,
                before_commit=(
                    end_permission
                    if facts.operation in ("create_table", "drop_table")
                    else None
                ),
            )
        )
        # The thread always ends by itself, so its answer is final even when this
        # call was cancelled.
        cancelled = await _settle(worker, stop)
        failure = worker.exception()
        outcome, code, message = EffectOutcome.SUCCEEDED, None, ""
        if isinstance(failure, _CommitUnknown):
            outcome, code = EffectOutcome.UNCERTAIN, "write_outcome_unknown"
            message = "SQLite commit certainty was lost; do not retry automatically."
        elif failure is not None:
            outcome, code = EffectOutcome.NOT_APPLIED, "write_not_committed"
            if isinstance(failure, RelationalWriteError):
                code = failure.error_code
            message = f"SQLite did not commit the approved write. {failure}"
            if ended and facts.operation == "drop_table":
                message += (
                    f" {facts.table} is still there, but its write permission has "
                    "ended. A person can set it again with /sources."
                )
        written = None if failure is not None else worker.result()
        observation = EffectObservation(
            outcome,
            EffectEvidenceBasis.ADAPTER_VERIFIED,
            FrozenJsonObject.from_mapping(
                {
                    "source_id": source_id,
                    "resource_id": facts.resource_id,
                    "table": facts.table,
                    "operation": facts.operation,
                    "intent_sha256": _intent_sha256(facts),
                    "preview_fingerprint": preview_fingerprint,
                    "target_set_sha256": (
                        None if written is None else written.target_set_sha256
                    ),
                    "expected_affected_rows": expected_affected_rows,
                    "affected_rows": (
                        written.affected_rows
                        if written is not None
                        else 0 if outcome is EffectOutcome.NOT_APPLIED else None
                    ),
                    "normalized_error_code": code,
                }
            ),
        )
        if cancelled is not None:
            raise RelationalWriteCancelled(observation) from cancelled
        if written is None:
            assert code is not None
            raise RelationalWriteError(
                code,
                message,
                {
                    "receipt_id": execution.effect_receipt_id,
                    "outcome": outcome.value,
                    "affected_rows": (
                        0 if outcome is EffectOutcome.NOT_APPLIED else None
                    ),
                },
                effect_observation=observation,
            )
        return VerifiedEffect(
            receipt_id=execution.effect_receipt_id,
            source_id=source_id,
            table=facts.table,
            operation=facts.operation,
            canonical_sql=written.sql,
            preview_fingerprint=preview_fingerprint,
            intent_sha256=written.intent_sha256,
            target_set_sha256=written.target_set_sha256,
            affected_rows=written.affected_rows,
            inserted_rows=written.inserted_rows,
            updated_rows=written.updated_rows,
            deleted_rows=written.deleted_rows,
            skipped_rows=written.skipped_rows,
            committed_at=self._clock().isoformat(),
            effect_observation=observation,
        )

    def _transaction(
        self,
        registration: SourceRegistration,
        stop: threading.Event,
        work: Callable[[sqlite3.Connection], _T],
        *,
        commit: bool = False,
        before_commit: Callable[[], None] | None = None,
    ) -> _T:
        """Run ``work`` holding the write lock; roll back unless ``commit``."""

        admitted = self._admit(registration)
        if not SOURCE_FILE_LOCKS.acquire(timeout=self._lock_timeout_seconds):
            raise RelationalWriteError(
                "write_lock_timeout", "Another write kept this SQLite file busy."
            )
        try:
            _refuse_wal(admitted)
            connection = sqlite3.connect(
                f"{admitted.path.as_uri()}?mode=rw",
                uri=True,
                timeout=self._lock_timeout_seconds,
                isolation_level=None,
                check_same_thread=False,
            )
            try:
                for pragma in (
                    "foreign_keys = ON",
                    "trusted_schema = OFF",
                    "temp_store = MEMORY",
                ):
                    connection.execute(f"PRAGMA {pragma}")
                # EXCLUSIVE keeps readers out from the start, so that none of them
                # can hold up the COMMIT once ``before_commit`` has run.
                connection.execute(
                    "BEGIN IMMEDIATE" if before_commit is None else "BEGIN EXCLUSIVE"
                )
                deadline = time.monotonic() + self._statement_timeout_seconds
                connection.set_progress_handler(
                    lambda: int(stop.is_set() or time.monotonic() >= deadline), 500
                )
                result = work(connection)
                # The write lock is on the opened file, so its path must still name it.
                _require_admitted_identity(admitted)
                connection.set_progress_handler(None, 0)
                if commit:
                    if stop.is_set():
                        raise RelationalWriteError(
                            "write_not_committed", "The write was cancelled."
                        )
                    if before_commit is not None:
                        before_commit()
                    _commit(connection)
                return result
            finally:
                connection.set_authorizer(None)
                connection.set_progress_handler(None, 0)
                if connection.in_transaction:
                    # Closing an unfinished transaction also rolls it back.
                    with contextlib.suppress(sqlite3.Error):
                        connection.execute("ROLLBACK")
                connection.close()
        except (sqlite3.Error, OverflowError) as error:
            raise _write_failure(error, self._statement_timeout_seconds) from None
        except SQLiteQueryError as error:
            raise RelationalWriteError(error.error_code, str(error)) from None
        finally:
            SOURCE_FILE_LOCKS.release()

    def _admit(self, registration: SourceRegistration) -> _AdmittedSQLiteFile:
        if sqlite3.sqlite_version_info < _MINIMUM_SQLITE:
            raise RelationalWriteError(
                "write_source_not_available",
                f"Writing SQLite needs SQLite 3.37; this is {sqlite3.sqlite_version}.",
            )
        path = str(registration.configuration["path"])
        try:
            require_outside_agent_homes(
                Path(path), self._agent_home, source_id=registration.id
            )
            return _regular_unaliased_path(path)
        except (SQLiteQueryError, SQLiteSourceError) as error:
            raise RelationalWriteError(
                getattr(error, "error_code", None) or "write_source_not_available",
                str(error),
            ) from None


async def _settle(
    worker: asyncio.Task[Any], stop: threading.Event
) -> asyncio.CancelledError | None:
    """Wait for the thread to end; a cancellation interrupts it and is returned."""

    cancelled: asyncio.CancelledError | None = None
    while not worker.done():
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError as error:
            cancelled = cancelled or error
            stop.set()
        except Exception:
            break
    return cancelled


async def _in_thread(work: Callable[[threading.Event], _T]) -> _T:
    stop = threading.Event()
    worker = asyncio.create_task(asyncio.to_thread(work, stop))
    cancelled = await _settle(worker, stop)
    if cancelled is not None:
        worker.exception()
        raise cancelled
    return worker.result()


def _refuse_wal(admitted: _AdmittedSQLiteFile) -> None:
    try:
        descriptor = os.open(admitted.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        raise RelationalWriteError(
            "write_source_not_available", "The SQLite file could not be opened."
        ) from None
    try:
        _reject_wal_format(descriptor)
    finally:
        os.close(descriptor)


def _commit(connection: sqlite3.Connection) -> None:
    try:
        connection.execute("COMMIT")
    except sqlite3.Error as error:
        # A refused COMMIT, such as a busy reader, leaves the transaction open.
        if connection.in_transaction:
            try:
                connection.execute("ROLLBACK")
            except sqlite3.Error:
                raise _CommitUnknown from error
            raise
        raise _CommitUnknown from error


# --- The live table ----------------------------------------------------------


def _live_table(connection: sqlite3.Connection, table: str) -> _LiveTable:
    """Read one plain table's structure, or refuse it as a write target."""

    key = sqlite_identifier_key(table.removeprefix("main."))
    listed = [
        (str(name), str(kind), bool(without_rowid))
        for schema, name, kind, _columns, without_rowid, *_ in connection.execute(
            "PRAGMA main.table_list"
        )
        if schema == "main"
    ]
    found = next(
        (item for item in listed if sqlite_identifier_key(item[0]) == key), None
    )
    if found is None:
        raise RelationalWriteError(
            "write_state_changed", f"{table} no longer exists in this file."
        )
    name, kind, without_rowid = found
    if kind != "table":
        raise RelationalWriteError(
            "write_relation_not_base_table",
            f"{table} is not a plain table, so it cannot be written.",
        )
    columns = tuple(
        _Column(str(column), bool(required), int(position), int(hidden) != 0)
        for _cid, column, _type, required, _default, position, hidden in (
            connection.execute(f"PRAGMA main.table_xinfo({_quoted(name)})")
        )
    )
    taken = {item.name.lower() for item in columns}
    rowid = next(
        (item for item in ("rowid", "oid", "_rowid_") if item not in taken), ""
    )
    if not without_rowid and not rowid:
        raise RelationalWriteError(
            "write_preview_failed",
            f"{table} hides every name of its row identity, so its rows cannot be "
            "compared.",
        )
    objects = connection.execute(
        "SELECT type, name, sql FROM main.sqlite_schema "
        "WHERE tbl_name = ? COLLATE NOCASE ORDER BY type, name",
        (name,),
    ).fetchall()
    references = {
        sqlite_identifier_key(other): connection.execute(
            f"PRAGMA main.foreign_key_list({_quoted(other)})"
        ).fetchall()
        for other, other_kind, _ in sorted(listed)
        if other_kind == "table"
    }
    # A cascade goes on into the children's own children, so follow every level.
    children: dict[str, list[list[object]]] = {}
    parents = [key]
    for parent in parents:
        for other, items in references.items():
            keys = [
                list(item)
                for item in items
                if sqlite_identifier_key(str(item[2])) == parent
                and _CASCADING.intersection((item[5], item[6]))
            ]
            if keys:
                children.setdefault(other, []).extend(sorted(keys, key=str))
                if other not in parents:
                    parents.append(other)
    return _LiveTable(
        name=name,
        columns=columns,
        rowid=None if without_rowid else rowid,
        unique_keys=_unique_keys(connection, name, columns, without_rowid),
        cascades=frozenset(children),
        shadows=frozenset(
            sqlite_identifier_key(other)
            for other, other_kind, _ in listed
            if other_kind == "shadow"
        ),
        replaces_on_conflict=any(
            _CONFLICT_REPLACE.search(str(sql or "")) for _type, _name, sql in objects
        ),
        structure_sha256=_sha256_json([list(map(list, objects)), children]),
    )


def _unique_keys(
    connection: sqlite3.Connection,
    name: str,
    columns: tuple[_Column, ...],
    without_rowid: bool,
) -> tuple[tuple[str, ...], ...]:
    """Unique column sets that cannot hold NULL, so each names one row."""

    primary = sorted(
        (item for item in columns if item.primary_key), key=lambda i: i.primary_key
    )
    required = {item.name for item in columns if item.required}
    indexes = connection.execute(f"PRAGMA main.index_list({_quoted(name)})").fetchall()
    keys: list[tuple[str, ...]] = []
    # An INTEGER PRIMARY KEY has no index of its own and is never NULL.
    if primary and (without_rowid or all(item[3] != "pk" for item in indexes)):
        keys.append(tuple(item.name for item in primary))
    for _seq, index, unique, _origin, partial, *_ in sorted(
        indexes, key=lambda item: (item[3] != "pk", str(item[1]))
    ):
        parts = tuple(
            row[2]
            for row in connection.execute(f"PRAGMA main.index_info({_quoted(index)})")
        )
        if unique and not partial and parts and required.issuperset(parts):
            keys.append(parts)
    return tuple(dict.fromkeys(keys))


# --- Running the statement ---------------------------------------------------


def _run_statement(
    connection: sqlite3.Connection,
    registration: SourceRegistration,
    facts: WriteFacts,
    scope: RelationalWriteScope | None,
) -> WritePreview:
    """Run the exact statement in the open transaction and report what it touched."""

    if scope is None or facts.operation in SCHEMA_OPERATIONS:
        return _run_schema_change(connection, registration, facts, scope)
    statement = SQLiteStatement.of(facts)
    live = _live_table(connection, facts.table)
    if live.replaces_on_conflict:
        raise RelationalWriteError(
            "write_guardrail_rejected",
            f"{facts.table} is declared ON CONFLICT REPLACE, which deletes rows "
            "without reporting them.",
        )
    _install_log(connection, live, scope.max_rows)
    reached = _Reached()
    connection.set_authorizer(_authorizer(facts, live, reached))
    try:
        cursor = connection.execute(
            f"{statement.canonical_sql}\nRETURNING {', '.join(live.identity)}",
            statement.parameters,
        )
        touched = cursor.fetchmany(scope.max_rows + 1)
    finally:
        connection.set_authorizer(None)
    if len(touched) > scope.max_rows:
        raise _too_many_rows(facts, scope)
    # changes() counts the statement's own rows: not a trigger's, not a cascade's.
    (changed,) = connection.execute("SELECT changes()").fetchone()
    if changed != len(touched):
        raise RelationalWriteError(
            "write_preview_failed", "SQLite did not report the rows this write touches."
        )
    if len(set(touched)) != len(touched):
        raise RelationalWriteError(
            "write_preview_failed",
            "This write touches the same row more than once; give each row once.",
        )
    return _preview(connection, registration, facts, scope, live, reached, touched)


def _run_schema_change(
    connection: sqlite3.Connection,
    registration: SourceRegistration,
    facts: WriteFacts,
    scope: RelationalWriteScope | None,
) -> WritePreview:
    """Run one schema statement in the open transaction and report what it did."""

    statement = SQLiteStatement.of(facts)
    before: _LiveTable | None = None
    rows = 0
    if facts.operation == "create_table":
        # IF NOT EXISTS would succeed here, and approving it would then allow writes
        # to a table that was already in the file.
        if connection.execute(
            "SELECT 1 FROM main.sqlite_schema WHERE name = ? COLLATE NOCASE",
            (facts.table.removeprefix("main."),),
        ).fetchone():
            raise RelationalWriteError(
                "write_target_exists", f"{facts.table} already exists in this file."
            )
    else:
        before = _live_table(connection, facts.table)
    if facts.operation == "drop_table":
        assert before is not None
        (rows,) = connection.execute(
            f"SELECT count(*) FROM main.{_quoted(before.name)}"
        ).fetchone()
    reached = _Reached()
    connection.set_authorizer(_schema_authorizer(facts, before, reached))
    try:
        connection.execute(statement.canonical_sql, statement.parameters)
    finally:
        connection.set_authorizer(None)
    after = (
        None
        if facts.operation == "drop_table"
        else _live_table(connection, facts.table)
    )
    if (
        before is not None
        and after is not None
        and before.structure_sha256 == after.structure_sha256
    ):
        raise RelationalWriteError(
            "write_target_exists", "This index already exists, so nothing would change."
        )
    triggers = tuple(reached.triggers)[:_MAX_LISTED_NAMES]
    cascades = tuple(reached.cascades)[:_MAX_LISTED_NAMES]
    warnings = {
        "triggers_not_previewed": bool(triggers),
        "cascades_not_previewed": bool(cascades),
    }
    structure = (before or after).structure_sha256  # type: ignore[union-attr]
    result = _sha256_json(
        [None if after is None else after.structure_sha256, rows, triggers, cascades]
    )
    return WritePreview(
        source_id=registration.id,
        table=facts.table,
        operation=facts.operation,
        sql=statement.canonical_sql,
        columns_changed=(
            tuple(item.name for item in after.columns)
            if after is not None and before is None
            else facts.insert_columns
        ),
        affected_rows=rows,
        inserted_rows=0,
        updated_rows=0,
        deleted_rows=rows,
        skipped_rows=0,
        samples=(),
        triggers=triggers,
        cascades=cascades,
        warnings=tuple(name for name, present in warnings.items() if present),
        verification="count",
        intent_sha256=_intent_sha256(facts),
        target_set_sha256=result,
        structure_sha256=structure,
        preview_fingerprint=_preview_fingerprint(
            registration, facts, scope, structure, result, rows
        ),
    )


def _schema_authorizer(
    facts: WriteFacts, live: _LiveTable | None, reached: _Reached
) -> Callable[[int, str | None, str | None, str | None, str | None], int]:
    """Admit the described change to the described table, and SQLite's own steps."""

    target = sqlite_identifier_key(facts.table.removeprefix("main."))
    operation = facts.operation

    def authorize(
        action: int,
        first: str | None,
        second: str | None,
        database: str | None,
        trigger: str | None,
    ) -> int:
        name = sqlite_identifier_key(first or "")
        other = sqlite_identifier_key(second or "")
        own = name.startswith("sqlite_")
        if action in (
            sqlite3.SQLITE_SELECT,
            sqlite3.SQLITE_READ,
            sqlite3.SQLITE_RECURSIVE,
        ):
            allowed = True
        elif action == sqlite3.SQLITE_FUNCTION:
            allowed = other != "load_extension"
        elif database not in ("main", None):
            allowed = False
        elif action in (
            sqlite3.SQLITE_INSERT,
            sqlite3.SQLITE_UPDATE,
            sqlite3.SQLITE_DELETE,
        ):
            # Dropping a table first deletes its rows, which foreign keys follow.
            allowed = own or operation == "drop_table"
            if allowed and trigger is not None:
                reached.triggers[f"{trigger} writes {first}"] = None
            elif allowed and not own and name != target:
                allowed = live is not None and name in live.cascades
                reached.cascades[str(first)] = None
        elif action == sqlite3.SQLITE_CREATE_TABLE:
            allowed = operation == "create_table" and (own or name == target)
        elif action == sqlite3.SQLITE_CREATE_INDEX:
            # A UNIQUE column of a new table makes an index too.
            allowed = operation in ("create_table", "create_index") and other == target
        elif action == sqlite3.SQLITE_REINDEX:
            allowed = operation == "create_index"
        elif action == sqlite3.SQLITE_ALTER_TABLE:
            allowed = operation == "add_column" and (name, other) == ("main", target)
        elif action == sqlite3.SQLITE_PRAGMA:
            # How SQLite checks existing rows against a new column's constraint.
            allowed = operation == "add_column" and (name, other) == (
                "quick_check",
                target,
            )
        elif action == sqlite3.SQLITE_DROP_TABLE:
            allowed = operation == "drop_table" and name == target
        elif action in (sqlite3.SQLITE_DROP_INDEX, sqlite3.SQLITE_DROP_TRIGGER):
            allowed = operation == "drop_table" and other == target
        else:
            allowed = False
        return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY

    return authorize


def _install_log(
    connection: sqlite3.Connection, live: _LiveTable, max_rows: int
) -> None:
    """Log every change to the target table, before and after, for this transaction."""

    size = len(live.columns)
    parts = len(live.identity)
    names = [
        *(f"{side}key{index}" for side in "on" for index in range(parts)),
        *(f"{side}{index}" for side in "on" for index in range(size)),
    ]
    connection.execute(
        f"CREATE TEMP TABLE {_LOG} (seq INTEGER PRIMARY KEY, action TEXT, "
        f"{', '.join(names)}, CONSTRAINT {_ROW_LIMIT} "
        f"CHECK (seq <= {max_rows * _LOGGED_ROWS_PER_ROW + 1}))"
    )

    def side(row: str, columns: Iterable[str]) -> list[str]:
        return [f"{row}.{column}" if row else "NULL" for column in columns]

    cells = [_quoted(item.name) for item in live.columns]
    for event, action, old, new in (
        # Fires for each offered row, including one ON CONFLICT leaves alone.
        ("BEFORE INSERT", "offer", "", ""),
        ("AFTER INSERT", "insert", "", "NEW"),
        ("AFTER UPDATE", "update", "OLD", "NEW"),
        ("AFTER DELETE", "delete", "OLD", ""),
    ):
        values = [
            *side(old, live.identity),
            *side(new, live.identity),
            *side(old, cells),
            *side(new, cells),
        ]
        connection.execute(
            f"CREATE TEMP TRIGGER {RESERVED_PREFIX}_{action} {event} "
            f"ON main.{_quoted(live.name)} BEGIN INSERT INTO {_LOG} "
            f"(action, {', '.join(names)}) VALUES ('{action}', {', '.join(values)}); "
            "END"
        )


def _authorizer(
    facts: WriteFacts, live: _LiveTable, reached: _Reached
) -> Callable[[int, str | None, str | None, str | None, str | None], int]:
    """Admit the described operation on the described table, and what it sets off."""

    target = sqlite_identifier_key(live.name)
    update_columns = {sqlite_identifier_key(item) for item in facts.update_columns}
    writes = {
        sqlite3.SQLITE_INSERT: "insert",
        sqlite3.SQLITE_UPDATE: "update",
        sqlite3.SQLITE_DELETE: "delete",
    }

    def authorize(
        action: int,
        first: str | None,
        second: str | None,
        database: str | None,
        trigger: str | None,
    ) -> int:
        if action in (
            sqlite3.SQLITE_SELECT,
            sqlite3.SQLITE_READ,
            sqlite3.SQLITE_RECURSIVE,
        ):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION:
            function = (second or "").lower()
            if function == "load_extension":
                return sqlite3.SQLITE_DENY
            if trigger is None and function in _VARYING:
                reached.varies = True
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_PRAGMA:
            # A full-text table reads this when a trigger writes it.
            return sqlite3.SQLITE_OK if first == "data_version" else sqlite3.SQLITE_DENY
        operation = writes.get(action)
        table = sqlite_identifier_key(first or "")
        if operation is None or table.startswith("sqlite_"):
            return sqlite3.SQLITE_DENY
        if database == "temp" and (trigger or "").startswith(RESERVED_PREFIX):
            return sqlite3.SQLITE_OK
        if trigger is not None:
            reached.triggers[f"{trigger} writes {first}"] = None
            return sqlite3.SQLITE_OK
        if (
            table == target
            and operation in facts.operations
            and (
                operation != "update"
                or sqlite_identifier_key(second or "") in update_columns
            )
        ):
            return sqlite3.SQLITE_OK
        if table in live.cascades:
            reached.cascades[str(first)] = None
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_OK if table in live.shadows else sqlite3.SQLITE_DENY

    return authorize


def _preview(
    connection: sqlite3.Connection,
    registration: SourceRegistration,
    facts: WriteFacts,
    scope: RelationalWriteScope,
    live: _LiveTable,
    reached: _Reached,
    touched: list[tuple[object, ...]],
) -> WritePreview:
    statement = SQLiteStatement.of(facts)
    parts, size = len(live.identity), len(live.columns)
    names = tuple(item.name for item in live.columns)
    positions = {sqlite_identifier_key(name): index for index, name in enumerate(names)}
    shown_key = shown_row_key(live.unique_keys, facts)
    pending = set(touched)
    counts = {"offer": 0, "insert": 0, "update": 0, "delete": 0}
    samples: list[Mapping[str, object]] = []
    digest = 0
    for _seq, action, *cells in connection.execute(
        f"SELECT * FROM {_LOG} ORDER BY seq"
    ):
        if action == "offer":
            counts["offer"] += 1
            continue
        old_id, new_id = tuple(cells[:parts]), tuple(cells[parts : 2 * parts])
        identity = old_id if action == "delete" else new_id
        # A trigger's or a self-referencing cascade's later change is not the
        # statement's own.
        if action not in facts.operations or identity not in pending:
            continue
        pending.remove(identity)
        counts[action] += 1
        old = tuple(map(_json_value, cells[2 * parts : 2 * parts + size]))
        new = tuple(map(_json_value, cells[2 * parts + size :]))
        written = {
            "insert": facts.insert_columns,
            "update": facts.update_columns,
            "delete": (),
        }[action]
        after = {name: new[positions[sqlite_identifier_key(name)]] for name in written}
        # A sum, so the digest does not depend on the order rows arrive in.
        digest += int(
            _sha256_json([action, old, None if reached.varies else after]).removeprefix(
                "sha256:"
            ),
            16,
        )
        if len(samples) >= _MAX_SAMPLE_ROWS:
            continue
        before = {name: _cell(value) for name, value in zip(names, old, strict=True)}
        shown = {
            name: _COMPUTED_AT_WRITE if reached.varies else _cell(value)
            for name, value in after.items()
        }
        if action == "insert":
            samples.append({"action": action, "values": shown})
        elif action == "delete":
            samples.append({"action": action, "row": before})
        else:
            samples.append(
                {
                    "action": action,
                    "key": (
                        {name: before[name] for name in shown_key}
                        or {"rowid": old_id[0]}
                    ),
                    "before": {
                        name: before[names[positions[sqlite_identifier_key(name)]]]
                        for name in written
                    },
                    "after": shown,
                }
            )
    if pending:
        raise RelationalWriteError(
            "write_preview_failed",
            "A trigger in this file moves the rows this write touches, so they "
            "cannot be compared.",
        )
    affected = len(touched)
    omitted = len(canonical_json(samples).encode("utf-8")) > _MAX_SAMPLE_BYTES
    triggers = tuple(reached.triggers)[:_MAX_LISTED_NAMES]
    cascades = tuple(reached.cascades)[:_MAX_LISTED_NAMES]
    warnings = {
        "target_not_found": affected == 0,
        "where_matches_every_row": statement.matches_all,
        "triggers_not_previewed": bool(triggers),
        "cascades_not_previewed": bool(cascades),
        "oversized_samples_omitted": omitted,
        "values_can_change": reached.varies,
    }
    intent = _intent_sha256(facts)
    target_set = _sha256_json([counts, f"{digest % 2**256:064x}"])
    return WritePreview(
        source_id=registration.id,
        table=facts.table,
        operation=facts.operation,
        sql=statement.canonical_sql,
        columns_changed=facts.columns,
        affected_rows=affected,
        inserted_rows=counts["insert"],
        updated_rows=counts["update"],
        deleted_rows=counts["delete"],
        skipped_rows=(
            max(0, counts["offer"] - affected) if facts.operation == "insert" else 0
        ),
        samples=() if omitted else tuple(samples),
        triggers=triggers,
        cascades=cascades,
        warnings=tuple(name for name, present in warnings.items() if present),
        verification="rows",
        intent_sha256=intent,
        target_set_sha256=target_set,
        structure_sha256=live.structure_sha256,
        preview_fingerprint=_preview_fingerprint(
            registration, facts, scope, live.structure_sha256, target_set, affected
        ),
    )


def _preview_fingerprint(
    registration: SourceRegistration,
    facts: WriteFacts,
    scope: RelationalWriteScope | None,
    structure: str,
    target_set: str,
    affected: int,
) -> str:
    return _sha256_json(
        {
            "agent_id": registration.agent_id,
            "source_id": registration.id,
            "resource_id": facts.resource_id,
            "intent_sha256": _intent_sha256(facts),
            "structure_sha256": structure,
            "target_set_sha256": target_set,
            "affected_rows": affected,
            "permission_fingerprint": (
                None if scope is None else scope.authorization_fingerprint
            ),
        }
    )


# --- Small helpers -----------------------------------------------------------


def _too_many_rows(
    facts: WriteFacts, scope: RelationalWriteScope
) -> RelationalWriteError:
    return RelationalWriteError(
        "write_row_limit",
        f"This write touches more than the {scope.max_rows} rows allowed on "
        f"{facts.table}. Narrow it, or ask a person to raise the limit.",
        {"max_rows": scope.max_rows},
    )


def _write_failure(error: Exception, timeout_seconds: float) -> RelationalWriteError:
    """Sort one SQLite failure; names and syntax text cross, never row values."""

    name = str(getattr(error, "sqlite_errorname", "") or "")
    text = str(error)[:1_024]
    if _ROW_LIMIT in text:
        return RelationalWriteError(
            "write_row_limit",
            "This write touches more rows than the table's write permission allows. "
            "Narrow it, or ask a person to raise the limit.",
        )
    if name == "SQLITE_CONSTRAINT_TRIGGER":
        return RelationalWriteError(
            "write_constraint_violation", "A trigger in this file refused the write."
        )
    if name.startswith("SQLITE_CONSTRAINT"):
        return RelationalWriteError("write_constraint_violation", f"{text}.")
    if name.startswith(("SQLITE_BUSY", "SQLITE_LOCKED")):
        return RelationalWriteError(
            "write_lock_timeout", "Another program kept this SQLite file busy."
        )
    if name == "SQLITE_INTERRUPT":
        return RelationalWriteError(
            "write_statement_timeout",
            f"The write exceeded its limit of {timeout_seconds:g} seconds.",
        )
    if name.startswith(("SQLITE_READONLY", "SQLITE_CANTOPEN", "SQLITE_PERM")):
        return RelationalWriteError(
            "write_permission_denied",
            "This SQLite file or its folder cannot be written by this user.",
        )
    if name.startswith(("SQLITE_IOERR", "SQLITE_FULL", "SQLITE_CORRUPT")):
        return RelationalWriteError(
            "write_not_committed", f"SQLite could not write the file ({name})."
        )
    return RelationalWriteError(
        "write_preview_failed",
        f"SQLite could not run this write: {text}",
        {"sqlite_error": name} if name else {},
    )


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _cell(value: object) -> object:
    if isinstance(value, str) and len(value) > _SAMPLE_CELL_CHARACTERS:
        return value[:_SAMPLE_CELL_CHARACTERS]
    return value


def _intent_sha256(facts: WriteFacts) -> str:
    statement = SQLiteStatement.of(facts)
    return _sha256_json(
        {"sql": statement.canonical_sql, "parameters": statement.parameters}
    )


def _sha256_json(value: object) -> str:
    return "sha256:" + sha256(canonical_json(value).encode("utf-8")).hexdigest()


__all__ = ["SQLiteWriteBackend"]
