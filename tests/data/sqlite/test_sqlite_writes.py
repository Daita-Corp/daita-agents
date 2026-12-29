"""SQLite row writes against real files: what a card shows and what is committed."""

from __future__ import annotations

import asyncio
import sqlite3
import subprocess
import sys
import threading
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest

from daita import Agent, SQLiteSource
from daita._json import FrozenJsonObject
from daita.capabilities import ApprovalDecision, EffectOutcome, ToolExecution
from daita.domains.data.sql import SqlValidationIssue, WriteFacts, WritePreview
from daita.llm.models import ToolCall
from daita.sources.errors import RelationalWriteCancelled, RelationalWriteError
from daita.sources.registry import SourceOperation
from daita.sources.types.sqlite.sqlite_query import _run_query
from daita.sources.types.sqlite.sqlite_write import SQLiteWriteBackend
from daita.sources.types.sqlite.sqlite_write_sql import describe_write
from tests.support.native_writes import ScriptedResearchModel, response
from tests.support.workspace import workspace_for

SCHEMA = """
CREATE TABLE papers (
    id INTEGER PRIMARY KEY, doi TEXT NOT NULL UNIQUE, title TEXT, year INTEGER,
    updated_at TEXT
);
CREATE TABLE notes (
    id INTEGER PRIMARY KEY, paper INTEGER REFERENCES papers(id) ON DELETE CASCADE,
    body TEXT
);
CREATE TABLE tags (name TEXT PRIMARY KEY, colour TEXT) WITHOUT ROWID;
INSERT INTO papers (id, doi, title, year) VALUES
    (1, '10/a', 'Alpha', 2020), (2, '10/b', 'Beta', 2021), (3, '10/c', 'Gamma', 2022);
INSERT INTO notes (paper, body) VALUES (1, 'read'), (1, 'cite');
INSERT INTO tags VALUES ('ml', 'red');
"""


@dataclass
class _File:
    agent: Agent
    source_id: str
    path: Path

    @property
    def backend(self) -> SQLiteWriteBackend:
        return cast(
            SQLiteWriteBackend,
            self.agent._embedded._source_backends[SourceOperation.RELATIONAL_WRITE][
                "sqlite"
            ],
        )

    def facts(self, sql: str, *parameters: object) -> WriteFacts:
        described = self.backend.describe(
            sql, source_id=self.source_id, parameters=parameters
        )
        assert isinstance(described, WriteFacts), described
        return described

    async def preview(self, sql: str, *parameters: object) -> WritePreview:
        return await self.backend.preview(
            agent_id=self.agent.id,
            source_id=self.source_id,
            facts=self.facts(sql, *parameters),
        )

    async def apply(self, shown: WritePreview, *parameters: object):
        return await self.backend.apply(
            agent_id=self.agent.id,
            source_id=self.source_id,
            execution=_EXECUTION,
            facts=self.facts(shown.sql, *parameters),
            preview_fingerprint=shown.preview_fingerprint,
            expected_affected_rows=shown.affected_rows,
        )

    async def write(self, sql: str, *parameters: object):
        return await self.apply(await self.preview(sql, *parameters), *parameters)

    def run(self, script: str) -> None:
        with sqlite3.connect(self.path) as connection:
            connection.executescript(script)

    def rows(self, sql: str) -> list[tuple[object, ...]]:
        with sqlite3.connect(self.path) as connection:
            return connection.execute(sql).fetchall()

    async def allow(self, *tables: str, max_rows: int = 100) -> None:
        await _allow(self.agent, self.source_id, tables, max_rows)


_EXECUTION = cast(ToolExecution, type("E", (), {"effect_receipt_id": "receipt"})())


async def _allow(
    agent: Agent, source_id: str, tables: Sequence[str], max_rows: int = 100
) -> None:
    preview = await agent.preview_source_permissions(
        source_id=source_id,
        read_mode="all",
        read_resource_ids=(),
        relational_write_scopes={
            f"main.{table}": {
                "allowed_operations": ("insert", "update", "delete"),
                "max_rows": max_rows,
            }
            for table in tables
        },
    )
    await agent.apply_source_permissions(
        source_id=source_id,
        confirmation_fingerprint=preview.confirmation_fingerprint,
    )


@pytest.fixture
async def file(tmp_path: Path) -> AsyncIterator[_File]:
    path = tmp_path / "research.sqlite"
    with sqlite3.connect(path) as connection:
        connection.executescript(SCHEMA)
    state = tmp_path / "state"
    agent = await Agent.create("writes", root=state, workspace=workspace_for(state))
    try:
        source = await agent.attach(SQLiteSource(path))
        await _allow(agent, source.id, ("papers", "notes", "tags"))
        yield _File(agent, source.id, path)
    finally:
        await agent.close()


async def test_insert_update_upsert_and_delete_commit_what_the_card_showed(
    file: _File,
) -> None:
    insert = await file.preview(
        "INSERT INTO papers (doi, title) VALUES (?, ?)", "10/d", "Delta"
    )
    assert (insert.inserted_rows, insert.samples) == (
        1,
        ({"action": "insert", "values": {"doi": "10/d", "title": "Delta"}},),
    )
    # The preview left nothing behind.
    assert file.rows("SELECT count(*) FROM papers") == [(3,)]
    assert (await file.apply(insert, "10/d", "Delta")).affected_rows == 1

    update = await file.preview("UPDATE papers SET year = year + 1 WHERE id = 1")
    (sample,) = update.samples
    assert (sample["key"], sample["before"], sample["after"]) == (
        {"id": 1},
        {"year": 2020},
        {"year": 2021},
    )
    await file.apply(update)

    upsert = await file.write(
        "INSERT INTO papers (doi, title) VALUES ('10/a', 'A2'), ('10/e', 'E') "
        "ON CONFLICT (doi) DO UPDATE SET title = excluded.title"
    )
    assert (upsert.inserted_rows, upsert.updated_rows) == (1, 1)
    kept = await file.preview(
        "INSERT INTO papers (doi) VALUES ('10/a'), ('10/f') ON CONFLICT DO NOTHING"
    )
    assert (kept.inserted_rows, kept.skipped_rows) == (1, 1)

    assert (await file.write("DELETE FROM papers WHERE id = 3")).deleted_rows == 1
    assert file.rows("SELECT doi, title, year FROM papers ORDER BY doi") == [
        ("10/a", "A2", 2021),
        ("10/b", "Beta", 2021),
        ("10/d", "Delta", None),
        ("10/e", "E", None),
    ]


async def test_a_table_without_a_rowid_is_written_by_its_key(file: _File) -> None:
    written = await file.write(
        "INSERT INTO tags (name, colour) VALUES ('ml', 'blue'), ('nlp', 'green') "
        "ON CONFLICT (name) DO UPDATE SET colour = excluded.colour"
    )
    assert (written.inserted_rows, written.updated_rows) == (1, 1)
    assert file.rows("SELECT * FROM tags") == [("ml", "blue"), ("nlp", "green")]


@pytest.mark.parametrize(
    "change",
    [
        "UPDATE papers SET title = 'Edited' WHERE id = 1",
        "DELETE FROM papers WHERE id = 1",
        "ALTER TABLE papers ADD COLUMN venue TEXT",
    ],
)
async def test_a_change_after_approval_is_refused_and_nothing_is_written(
    file: _File, change: str
) -> None:
    shown = await file.preview("UPDATE papers SET year = 1999 WHERE id < 3")
    file.run(change)
    with pytest.raises(RelationalWriteError) as refused:
        await file.apply(shown)
    assert refused.value.error_code == "write_state_changed"
    assert refused.value.effect_observation is not None
    assert refused.value.effect_observation.outcome is EffectOutcome.NOT_APPLIED
    assert file.rows("SELECT count(*) FROM papers WHERE year = 1999") == [(0,)]


async def test_triggers_and_cascades_are_named_and_run(file: _File) -> None:
    # A common pair: a timestamp trigger on the same table, and a search index.
    file.run("""
        CREATE VIRTUAL TABLE found USING fts5(title, content='papers', content_rowid='id');
        CREATE TRIGGER stamp AFTER UPDATE ON papers BEGIN
            UPDATE papers SET updated_at = strftime('%f', 'now') WHERE id = NEW.id;
        END;
        CREATE TRIGGER indexed AFTER INSERT ON papers BEGIN
            INSERT INTO found (rowid, title) VALUES (NEW.id, NEW.title);
        END;
        """)
    update = await file.preview("UPDATE papers SET title = 'New' WHERE id = 1")
    assert update.updated_rows == 1 and any("stamp" in t for t in update.triggers)
    assert cast(Mapping[str, object], update.samples[0]["before"])["title"] == "Alpha"
    await file.apply(update)
    assert file.rows("SELECT title, updated_at IS NULL FROM papers WHERE id = 1") == [
        ("New", 0)
    ]
    await file.write("INSERT INTO papers (doi, title) VALUES ('10/z', 'Zeta')")
    assert file.rows("SELECT count(*) FROM found WHERE found MATCH 'zeta'") == [(1,)]

    delete = await file.preview("DELETE FROM papers WHERE id = 1")
    assert (delete.deleted_rows, delete.cascades) == (1, ("notes",))
    await file.apply(delete)
    assert file.rows("SELECT count(*) FROM notes") == [(0,)]


async def test_a_value_that_changes_with_time_can_still_be_written(file: _File) -> None:
    shown = await file.preview(
        "UPDATE papers SET updated_at = strftime('%f', 'now') WHERE id = 1"
    )
    assert "values_can_change" in shown.warnings
    await asyncio.sleep(0.01)
    assert (await file.apply(shown)).updated_rows == 1


async def test_a_write_past_the_row_limit_is_refused(file: _File) -> None:
    await file.allow("papers", max_rows=2)
    for sql in (
        "UPDATE papers SET year = 1",
        "INSERT INTO papers (doi) WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL "
        "SELECT i + 1 FROM n WHERE i < 5000) SELECT 'x' || i FROM n",
    ):
        with pytest.raises(RelationalWriteError) as refused:
            await file.preview(sql)
        assert refused.value.error_code == "write_row_limit"


async def test_failures_of_the_file_are_reported_without_writing(file: _File) -> None:
    with pytest.raises(RelationalWriteError) as refused:
        await file.preview("INSERT INTO papers (doi) VALUES ('10/a')")
    assert refused.value.error_code == "write_constraint_violation"

    shown = await file.preview("UPDATE papers SET year = 5 WHERE id = 1")
    impatient = SQLiteWriteBackend(file.backend._sources, lock_timeout_seconds=0.05)
    other = sqlite3.connect(file.path, isolation_level=None)
    try:
        other.execute("BEGIN IMMEDIATE")
        with pytest.raises(RelationalWriteError) as busy:
            await impatient.preview(
                agent_id=file.agent.id,
                source_id=file.source_id,
                facts=file.facts(shown.sql),
            )
        assert busy.value.error_code == "write_lock_timeout"
        other.execute("ROLLBACK")
        # A reader blocks the commit, which SQLite then refuses as a whole.
        other.execute("BEGIN")
        other.execute("SELECT * FROM papers").fetchone()
        with pytest.raises(RelationalWriteError) as blocked:
            await impatient.apply(
                agent_id=file.agent.id,
                source_id=file.source_id,
                execution=_EXECUTION,
                facts=file.facts(shown.sql),
                preview_fingerprint=shown.preview_fingerprint,
                expected_affected_rows=1,
            )
        assert blocked.value.error_code == "write_lock_timeout"
        assert blocked.value.effect_observation is not None
        assert blocked.value.effect_observation.outcome is EffectOutcome.NOT_APPLIED
    finally:
        other.close()
    assert file.rows("SELECT year FROM papers WHERE id = 1") == [(2020,)]

    file.run("PRAGMA journal_mode = WAL")
    with pytest.raises(RelationalWriteError) as wal:
        await file.preview("UPDATE papers SET year = 5 WHERE id = 1")
    assert wal.value.error_code == "source_wal_not_supported"


async def test_a_read_that_ends_during_a_write_keeps_the_write_lock(
    file: _File,
) -> None:
    """POSIX drops a process's locks on a file when it closes any descriptor to it."""

    admitted = file.backend._admit(
        await file.backend._registration(file.agent.id, file.source_id)
    )
    script = (
        "import sqlite3, sys\n"
        "c = sqlite3.connect(sys.argv[1], timeout=0, isolation_level=None)\n"
        "try:\n    c.execute('BEGIN IMMEDIATE'); print('took')\n"
        "except sqlite3.OperationalError:\n    print('locked')\n"
    )
    seen: list[str] = []
    loop = asyncio.get_running_loop()

    def while_locked(connection: sqlite3.Connection) -> None:
        read = asyncio.run_coroutine_threadsafe(
            _run_query(
                admitted, "SELECT id FROM papers", (), max_rows=5, max_bytes=999
            ),
            loop,
        )
        try:
            read.result(timeout=0.5)
        except TimeoutError:
            pass  # The read waits to close its descriptor until this write ends.
        result = subprocess.run(
            [sys.executable, "-c", script, str(file.path)],
            capture_output=True,
            text=True,
            check=True,
        )
        seen.append(result.stdout.strip())

    registration = await file.backend._registration(file.agent.id, file.source_id)
    await asyncio.to_thread(
        file.backend._transaction, registration, threading.Event(), while_locked
    )
    assert seen == ["locked"]


async def test_a_cancelled_write_reports_what_really_happened(file: _File) -> None:
    sql = (
        "UPDATE papers SET year = (WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL "
        "SELECT i + 1 FROM n WHERE i < 300000) SELECT max(i) FROM n) WHERE id = 1"
    )
    shown = await file.preview(sql)
    task = asyncio.create_task(file.apply(shown))
    await asyncio.sleep(0.005)
    task.cancel()
    try:
        await task
        committed = True
    except RelationalWriteCancelled as error:
        committed = error.effect_observation.outcome is EffectOutcome.SUCCEEDED
    year = file.rows("SELECT year FROM papers WHERE id = 1")
    assert year == [(300000,)] if committed else year == [(2020,)]


@pytest.mark.parametrize(
    ("sql", "code"),
    [
        ("CREATE TABLE x (a)", "write_statement_required"),
        ("ATTACH 'other.db' AS other", "write_statement_required"),
        ("PRAGMA foreign_keys = OFF", "write_statement_required"),
        ("REPLACE INTO papers (doi) VALUES ('1')", "write_statement_required"),
        ("EXPLAIN DELETE FROM papers", "write_statement_required"),
        ("INSERT OR REPLACE INTO papers (doi) VALUES ('1')", "write_preview_failed"),
        ("DELETE FROM papers RETURNING id", "write_preview_failed"),
        ("UPDATE papers SET (doi, year) = (1, 2)", "write_preview_failed"),
        ("INSERT INTO papers VALUES (1, 2, 3, 4, 5)", "insert_columns_required"),
        ("DELETE FROM papers; DELETE FROM notes", "multiple_statements"),
        ("DELETE FROM sqlite_master", "write_target_invalid"),
        ("UPDATE temp.papers SET year = 1", "write_target_invalid"),
        ("UPDATE papers SET year = ?", "parameter_count_mismatch"),
    ],
)
def test_statements_no_permission_covers_are_refused(sql: str, code: str) -> None:
    described = describe_write(sql, source_id="source")
    assert not isinstance(described, WriteFacts)
    assert code in [cast(SqlValidationIssue, issue).code for issue in described]


async def test_only_plain_tables_can_be_enabled(file: _File) -> None:
    file.run(
        "CREATE VIEW recent AS SELECT * FROM papers;"
        "CREATE VIRTUAL TABLE found USING fts5(title);"
        "CREATE TABLE sums (a INTEGER, b INTEGER AS (a * 2))"
    )
    for table in ("recent", "found", "found_data"):
        with pytest.raises(RelationalWriteError) as refused:
            await file.backend.inspect_write_table(
                agent_id=file.agent.id, source_id=file.source_id, table=f"main.{table}"
            )
        assert refused.value.error_code == "write_relation_not_base_table"
    live = await file.backend.inspect_write_table(
        agent_id=file.agent.id, source_id=file.source_id, table="main.sums"
    )
    assert live["columns"] == ("a",)
    readiness = await file.agent.relational_write_readiness(
        file.source_id, "main.papers"
    )
    assert readiness.ready_for_preview


async def test_the_agent_writes_a_row_a_person_approved(tmp_path: Path) -> None:
    path = tmp_path / "research.sqlite"
    with sqlite3.connect(path) as connection:
        connection.executescript(SCHEMA)
    state = tmp_path / "state"
    model = ScriptedResearchModel()
    cards = []

    async def approve(request):
        cards.append(request)
        return ApprovalDecision.APPROVE

    agent = await Agent.create(
        "writer",
        root=state,
        workspace=workspace_for(state),
        model=model,
        model_profile=model.model_profile,
        approval_handler=approve,
    )
    try:
        source = await agent.attach(SQLiteSource(path))
        await _allow(agent, source.id, ("papers",))
        call = ToolCall(
            id="write",
            name="data_write",
            arguments=FrozenJsonObject.from_mapping(
                {
                    "source_id": source.id,
                    "sql": "INSERT INTO papers (doi, title) VALUES (?, ?)",
                    "parameters": ("10/new", "New"),
                }
            ),
        )
        load = ToolCall("load", "toolbox_load", {"tool_names": ["data_write"]})
        model.replace_script((response(load), response(call), response(text="Saved.")))
        await agent.run("Track this paper.")
        assert len(cards) == 1
    finally:
        await agent.close()
    with sqlite3.connect(path) as connection:
        assert connection.execute(
            "SELECT title FROM papers WHERE doi = '10/new'"
        ).fetchall() == [("New",)]
