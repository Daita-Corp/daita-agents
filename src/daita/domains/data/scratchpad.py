"""The agent's scratchpad: working DuckDB tables for one unit of work.

The scratchpad is split into areas, one directory with one DuckDB file per unit
of work: a conversation (chat and one-shot runs), a job (its runs and sub-runs)
or a routine occurrence. An area is created on first use and is never the only
copy of anything: what is worth keeping becomes an artifact. Each table's
record (which call made it, its SQL, its sources and when they were read) lives
inside the area's own file, so areas are disposable working files, not home
records: an area Daita cannot read is removed, never migrated.

Every DuckDB operation runs in the private file-query worker with its locked
security profile. One lock per area makes a job's runs and sub-runs take turns
in their shared area; the agent's single writer (invariant 1) owns every lock.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import stat
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, cast
from uuid import uuid4

from ..._json import FrozenJsonObject
from ...adapters.local_file_query import (
    AREA_DATABASE,
    LocalFileQueryBackend,
    LocalFileQueryError,
    LocalFileQueryLimits,
    QueryFile,
    QueryRelation,
    ScratchArea,
)
from ...capabilities import ExecutionScope
from ...llm.models import ModelSensitivity
from ...run_modes import SCRATCH_IDLE_SECONDS, SCRATCH_TOTAL_BYTES

if TYPE_CHECKING:
    from ...scope import EffectiveSourceScope

# Readable and saved table names: the input alias rule.
TABLE_NAME_PATTERN = r"^[a-z][a-z0-9_]{0,31}$"
# Tables a record lists as its lineage, at most.
MAX_LINEAGE = 64
# The adapter id the controller routes scratchpad reads to.
SCRATCH_ADAPTER_ID = "scratchpad"
_TOMBSTONE = ".deleting-"
_WORK = ".work"


def conversation_area(conversation_id: str) -> str:
    return "chat-" + _digest(conversation_id)


def job_area(job_id: str) -> str:
    return "job-" + _digest(job_id)


def routine_area(occurrence_id: str) -> str:
    return "routine-" + _digest(occurrence_id)


def area_key(conversation_id: str | None, scope: ExecutionScope | None) -> str:
    """The area of one run's unit of work: occurrence, then job, then conversation.

    A routine run delivers to a conversation but works in its occurrence's own
    area, so every occurrence starts clean from its sources.
    """

    if scope is not None and scope.occurrence_id:
        return routine_area(scope.occurrence_id)
    if scope is not None and scope.job_id:
        return job_area(scope.job_id)
    if not conversation_id:
        raise ValueError("a scratchpad area needs a conversation")
    return conversation_area(conversation_id)


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()[:32]


@dataclass(frozen=True, slots=True)
class ScratchTable:
    """One stored table and its record, as the area's file holds them."""

    name: str
    row_count: int
    columns: str
    record: FrozenJsonObject

    @property
    def lineage(self) -> tuple[Mapping[str, object], ...]:
        return cast(tuple[Mapping[str, object], ...], self.record["lineage"])

    @property
    def sensitivity(self) -> ModelSensitivity:
        try:
            return ModelSensitivity(str(self.record["sensitivity"]))
        except ValueError:
            return ModelSensitivity.RESTRICTED

    def readable_in(self, scope: EffectiveSourceScope | None) -> bool:
        """Whether a run of ``scope`` may read it: every source it came from is in scope."""

        if scope is None:
            return not self.source_ids()
        return scope.covers(self.source_ids(), self.resource_ids())

    def source_ids(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    str(item["source_id"])
                    for item in self.lineage
                    if isinstance(item.get("source_id"), str)
                }
            )
        )

    def resource_ids(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    str(resource)
                    for item in self.lineage
                    for resource in cast(
                        tuple[object, ...], item.get("resource_ids", ())
                    )
                }
            )
        )

    def summary(self) -> dict[str, object]:
        return {
            "table": self.name,
            "rows": self.row_count,
            "read_at": self.record["read_at"],
            "sources": self.record["sources"],
        }


def merged_lineage(
    *parts: tuple[Mapping[str, object], ...],
) -> tuple[Mapping[str, object], ...]:
    merged: dict[str, Mapping[str, object]] = {}
    for part in parts:
        for item in part:
            merged.setdefault(str(sorted(item.items())), item)
    return tuple(merged.values())[:MAX_LINEAGE]


def table_record(
    *,
    created_at: datetime,
    lineage: tuple[Mapping[str, object], ...],
    sensitivity: ModelSensitivity,
    sources: tuple[str, ...],
    run_id: str,
    call_id: str,
    sql: str,
) -> dict[str, object]:
    """The record stored with one saved table: its origin, sources and read time."""

    read_times = sorted(
        str(item["read_at"]) for item in lineage if isinstance(item.get("read_at"), str)
    )
    return {
        "created_at": created_at.isoformat(),
        # The oldest read of any input: how stale the copy may be. Data from
        # no source (an artifact without sources) is as old as the table.
        "read_at": read_times[0] if read_times else created_at.isoformat(),
        "sensitivity": sensitivity.value,
        "sources": ", ".join(sorted(set(sources))),
        "lineage": [dict(item) for item in lineage],
        "origin": {"run_id": run_id, "call_id": call_id, "sql": sql},
    }


class ScratchpadUnavailable(RuntimeError):
    pass


class Scratchpad:
    """Owns the agent home's scratchpad areas, their locks and their retention.

    ``live`` returns the areas a running run, a live job or an open routine
    occurrence is using; retention never removes those. Times come from
    ``clock``, so retention follows the agent's own clock.
    """

    def __init__(
        self,
        root: Path,
        *,
        clock: Callable[[], datetime],
        live: Callable[[], Awaitable[frozenset[str]]] | None = None,
        total_bytes: int = SCRATCH_TOTAL_BYTES,
        idle_seconds: float = SCRATCH_IDLE_SECONDS,
    ) -> None:
        if not isinstance(root, Path) or not root.is_absolute():
            raise TypeError("scratchpad root must be one absolute pathlib.Path")
        self._root = root
        self._clock = clock
        self._live = live
        self._total_bytes = total_bytes
        self._idle_seconds = idle_seconds
        self._backend = LocalFileQueryBackend(scratch_parent=root / _WORK, serial=False)
        self._locks: dict[str, asyncio.Lock] = {}
        self._busy: dict[str, int] = {}
        self._tables: dict[str, dict[str, ScratchTable]] = {}

    @property
    def backend(self) -> LocalFileQueryBackend:
        return self._backend

    def now(self) -> datetime:
        return self._clock()

    def cached(self, key: str) -> dict[str, ScratchTable]:
        """The tables of one area as last loaded or saved; {} if not loaded."""

        return dict(self._tables.get(key, {}))

    def directory(self, key: str) -> Path:
        return self._root / key

    async def close(self) -> None:
        await self._backend.close()

    @asynccontextmanager
    async def using(self, key: str) -> AsyncIterator[Path]:
        """Hold one area's lock; it exists and its use time is now inside."""

        lock = self._locks.setdefault(key, asyncio.Lock())
        self._busy[key] = self._busy.get(key, 0) + 1
        try:
            async with lock:
                directory = self.directory(key)
                if not directory.is_dir():
                    await asyncio.to_thread(self._create, directory)
                self._touch(directory)
                try:
                    yield directory
                finally:
                    # Writing files moved the directory's time; use is now.
                    if directory.is_dir():
                        self._touch(directory)
        finally:
            self._busy[key] -= 1
            if not self._busy[key]:
                del self._busy[key]

    async def tables(self, key: str) -> dict[str, ScratchTable]:
        """Every stored table of one area, with its record; {} for no area."""

        if key in self._tables:
            return dict(self._tables[key])
        if not self.directory(key).is_dir():
            return {}
        async with self.using(key) as directory:
            return dict(await self._load(key, directory))

    async def _load(self, key: str, directory: Path) -> dict[str, ScratchTable]:
        if key not in self._tables:
            from .sql.duckdb_read import validate_duckdb_read

            listing = validate_duckdb_read(
                "SELECT * FROM scratch_tables", (), ("scratch_tables",)
            )
            try:
                payload = await self._backend.query_relations(
                    relations=(),
                    canonical_sql=listing.canonical_sql,
                    sql_fingerprint=listing.sql_fingerprint,
                    limits=_LISTING_LIMITS,
                    area=ScratchArea(directory, (), _UNBOUNDED, listing=True),
                )
            except LocalFileQueryError as error:
                if error.code != "scratch_area_unreadable":
                    raise
                await asyncio.to_thread(self._retire, directory)
                await asyncio.to_thread(self._create, directory)
                payload = FrozenJsonObject.from_mapping({"tables": ()})
            self._tables[key] = {
                str(item["name"]): ScratchTable(
                    name=str(item["name"]),
                    row_count=int(cast(int, item["row_count"])),
                    columns=str(item["columns"]),
                    record=cast(FrozenJsonObject, item["record"]),
                )
                for item in cast(tuple[Mapping[str, object], ...], payload["tables"])
            }
        return self._tables[key]

    async def run(
        self,
        key: str,
        *,
        relations: tuple[QueryRelation | QueryFile, ...],
        canonical_sql: str,
        sql_fingerprint: str,
        readable: tuple[str, ...],
        limits: LocalFileQueryLimits,
        max_bytes: int,
        save: str | None = None,
        record: Mapping[str, object] | None = None,
    ) -> FrozenJsonObject:
        """Query one area (reading ``readable``), or save the result as ``save``."""

        async with self.area(
            key, readable=readable, max_bytes=max_bytes, save=save, record=record
        ) as area:
            payload = await self._backend.query_relations(
                relations=relations,
                canonical_sql=canonical_sql,
                sql_fingerprint=sql_fingerprint,
                limits=limits,
                area=area,
            )
            if save is not None:
                self.saved(key, payload, record)
        if save is not None:
            await self.enforce_total()
        return payload

    @asynccontextmanager
    async def area(
        self,
        key: str,
        *,
        readable: tuple[str, ...],
        max_bytes: int,
        save: str | None = None,
        record: Mapping[str, object] | None = None,
    ) -> AsyncIterator[ScratchArea]:
        """One area for a worker another backend runs, held for that worker's run.

        A caller that saves records the table with ``saved`` before leaving.
        """

        async with self.using(key) as directory:
            known = await self._load(key, directory)
            yield ScratchArea(
                directory,
                tuple(name for name in readable if name in known),
                max_bytes,
                save=save,
                provenance=record,
            )

    def saved(
        self,
        key: str,
        payload: Mapping[str, object],
        record: Mapping[str, object] | None,
    ) -> None:
        """Record a table a worker just saved in ``key``'s area."""

        saved = cast(Mapping[str, object], payload["saved"])
        columns = cast(tuple[Mapping[str, object], ...], saved["columns"])
        name = str(saved["table"])
        self._tables.setdefault(key, {})[name] = ScratchTable(
            name=name,
            row_count=int(cast(int, saved["rows"])),
            columns=", ".join(str(item["name"]) for item in columns),
            record=FrozenJsonObject.from_mapping(record or {}),
        )

    def touch(self, key: str) -> None:
        """Mark one area used now; a conversation's area stays while it is used."""

        directory = self.directory(key)
        if directory.is_dir():
            self._touch(directory)

    async def delete(self, key: str) -> None:
        """Remove one area whose unit of work ended.

        The removal finishes before a caller's cancellation propagates: the end
        is already stored, and retention keeps job and occurrence areas until
        the total cap, so nothing else would remove it soon.
        """

        worker = asyncio.ensure_future(self._remove(key, only_unused=False))
        cancelled = False
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                cancelled = True
        if cancelled:
            if not worker.cancelled():
                worker.exception()  # Retrieve it so the loop does not report it.
            raise asyncio.CancelledError
        worker.result()

    async def _remove(self, key: str, *, only_unused: bool) -> bool:
        directory = self.directory(key)
        if not directory.exists():
            self._tables.pop(key, None)
            return False
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            # Checked again under the lock: a run may have started meanwhile.
            if only_unused and (self._busy.get(key) or key in await self._live_areas()):
                return False
            self._tables.pop(key, None)
            await asyncio.to_thread(self._retire, directory)
        if not self._busy.get(key):
            self._locks.pop(key, None)
        return True

    async def clear_conversations(self) -> None:
        """Remove every conversation's area that no run is using."""

        for key, _, _ in await asyncio.to_thread(self._inventory):
            if key.startswith("chat-"):
                await self._remove(key, only_unused=True)

    async def sweep(self) -> None:
        """Finish interrupted removals, drop idle conversations, keep the total cap."""

        now = self._clock().timestamp()
        live = await self._live_areas()
        for key, used_at, _ in await asyncio.to_thread(self._inventory):
            if (
                key.startswith("chat-")
                and now - used_at > self._idle_seconds
                and key not in live
                and not self._busy.get(key)
            ):
                await self._remove(key, only_unused=True)
        await self.enforce_total(live)

    async def enforce_total(self, live: frozenset[str] | None = None) -> None:
        """Past the total cap, remove the least recently used areas not in use."""

        inventory = await asyncio.to_thread(self._inventory)
        total = sum(size for _, _, size in inventory)
        if total <= self._total_bytes:
            return
        live = await self._live_areas() if live is None else live
        for key, _, size in sorted(inventory, key=lambda item: item[1]):
            if total <= self._total_bytes:
                break
            if key in live or self._busy.get(key):
                continue
            if await self._remove(key, only_unused=True):
                total -= size

    async def _live_areas(self) -> frozenset[str]:
        return frozenset() if self._live is None else await self._live()

    def _inventory(self) -> list[tuple[str, float, int]]:
        """Each area with its last use time and size; finishes tombstones."""

        if not self._root.is_dir():
            return []
        found: list[tuple[str, float, int]] = []
        with os.scandir(self._root) as entries:
            for entry in entries:
                if entry.name.startswith(_TOMBSTONE):
                    shutil.rmtree(entry.path, ignore_errors=True)
                    continue
                if entry.name.startswith(".") or not entry.is_dir(
                    follow_symlinks=False
                ):
                    continue
                found.append(
                    (
                        entry.name,
                        entry.stat(follow_symlinks=False).st_mtime,
                        _directory_size(Path(entry.path)),
                    )
                )
        return found

    def _create(self, directory: Path) -> None:
        self._root.mkdir(mode=0o700, exist_ok=True)
        if self._root.is_symlink() or not self._root.is_dir():
            raise ScratchpadUnavailable("the scratchpad directory is not usable")
        directory.mkdir(mode=0o700, exist_ok=True)

    def _touch(self, directory: Path) -> None:
        now = self._clock().timestamp()
        os.utime(directory, (now, now))

    def _retire(self, directory: Path) -> None:
        # One rename retires the area atomically; a crash before the removal
        # finishes leaves a tombstone the next sweep removes.
        tombstone = directory.with_name(f"{_TOMBSTONE}{directory.name}-{uuid4().hex}")
        try:
            os.replace(directory, tombstone)
        except OSError:
            # Gone already, or not removable now: a later sweep retries.
            return
        shutil.rmtree(tombstone, ignore_errors=True)


def _directory_size(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                facts = os.lstat(os.path.join(root, name))
            except OSError:
                continue
            if stat.S_ISREG(facts.st_mode):
                total += facts.st_size
    return total


_UNBOUNDED = 1 << 62
_LISTING_LIMITS = LocalFileQueryLimits(max_result_bytes=4 * 1_024 * 1_024)

__all__ = [
    "AREA_DATABASE",
    "MAX_LINEAGE",
    "SCRATCH_ADAPTER_ID",
    "Scratchpad",
    "ScratchTable",
    "ScratchpadUnavailable",
    "TABLE_NAME_PATTERN",
    "area_key",
    "conversation_area",
    "job_area",
    "merged_lineage",
    "routine_area",
    "table_record",
]
