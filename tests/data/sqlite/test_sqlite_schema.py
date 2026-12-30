"""SQLite schema statements: what a card shows, what is changed and who may write."""

from __future__ import annotations

import sqlite3
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import cast

import pytest

from daita import Agent, SQLiteSource
from daita._json import FrozenJsonObject
from daita.capabilities import ApprovalDecision, ApprovalRequest, ToolExecution
from daita.domains.data.sql import SqlValidationIssue, WriteFacts
from daita.llm.models import ToolCall
from daita.sources.errors import RelationalWriteError
from daita.sources.registry import SourceOperation
from daita.sources.types.sqlite import sqlite_write
from daita.sources.types.sqlite.sqlite_write import SQLiteWriteBackend
from daita.sources.types.sqlite.sqlite_write_sql import describe_write
from daita.storage.sqlite_records import RelationalWriteScope, SourceReadMode
from tests.support.native_writes import ScriptedResearchModel, response
from tests.support.workspace import workspace_for


@dataclass
class _Chat:
    """An agent with one SQLite file, driven through its public run."""

    agent: Agent
    model: ScriptedResearchModel
    source_id: str
    path: Path
    cards: list[ApprovalRequest] = field(default_factory=list)
    answer: ApprovalDecision = ApprovalDecision.APPROVE
    conversation_id: str | None = None

    @property
    def backend(self) -> SQLiteWriteBackend:
        backends = self.agent._embedded._source_backends
        return cast(
            SQLiteWriteBackend, backends[SourceOperation.RELATIONAL_WRITE]["sqlite"]
        )

    async def write(self, *statements: str) -> list[dict[str, object]]:
        """Send each statement as one data_write; return what each call returned."""

        load = ToolCall("load", "toolbox_load", {"tool_names": ["data_write"]})
        calls = [
            ToolCall(
                id=f"write-{index}",
                name="data_write",
                arguments=FrozenJsonObject.from_mapping(
                    {"source_id": self.source_id, "sql": sql}
                ),
            )
            for index, sql in enumerate(statements)
        ]
        self.model.replace_script(
            (response(load), *map(response, calls), response(text="Done."))
        )
        result = await self.agent.run(
            "Keep my reading list.", conversation_id=self.conversation_id
        )
        self.conversation_id = result.conversation_id
        return [
            {"is_error": output.is_error, **output.output}
            for call, output in await self.agent.tool_evidence(result.run_id)
            if call.name == "data_write" and output is not None
        ]

    def rows(self, sql: str) -> list[tuple[object, ...]]:
        with sqlite3.connect(self.path) as connection:
            return connection.execute(sql).fetchall()

    async def permission(self, table: str) -> RelationalWriteScope | None:
        state = (await self.agent.inspect_source_permissions(self.source_id)).state
        return next(
            (item for item in state.relational_write_scopes if item.table == table),
            None,
        )


@pytest.fixture
async def chat(tmp_path: Path) -> AsyncIterator[_Chat]:
    path = tmp_path / "research.sqlite"
    path.touch()
    state = tmp_path / "state"
    model = ScriptedResearchModel()
    held: list[_Chat] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        held[0].cards.append(request)
        return held[0].answer

    agent = await Agent.create(
        "schema",
        root=state,
        workspace=workspace_for(state),
        model=model,
        model_profile=model.model_profile,
        approval_handler=approve,
    )
    try:
        source = await agent.attach(SQLiteSource(path))
        held.append(_Chat(agent, model, source.id, path))
        yield held[0]
    finally:
        await agent.close()


CREATE = (
    "CREATE TABLE IF NOT EXISTS papers (id INTEGER PRIMARY KEY AUTOINCREMENT, "
    "doi TEXT UNIQUE, price DECIMAL(10, 2), added TEXT DEFAULT CURRENT_TIMESTAMP)"
)


async def test_an_empty_file_gets_a_table_the_agent_can_then_write(chat: _Chat) -> None:
    created, inserted = await chat.write(
        CREATE, "INSERT INTO papers (doi) VALUES ('10/a')"
    )

    assert not created["is_error"] and not inserted["is_error"], (created, inserted)
    assert chat.rows("SELECT id, doi FROM papers") == [(1, "10/a")]
    # The file holds the statement as written, not as the parser respells it.
    assert chat.rows("SELECT sql FROM sqlite_schema WHERE name = 'papers'") == [
        (CREATE.replace("IF NOT EXISTS ", ""),)
    ]
    # Both asked, and the first card was the permission for the second.
    assert len(chat.cards) == 2
    permission = await chat.permission("main.papers")
    assert permission is not None
    assert set(permission.allowed_operations) == {"insert", "update", "delete"}


async def test_a_column_and_an_index_change_the_table_and_its_permission(
    chat: _Chat,
) -> None:
    await chat.write(CREATE)
    done = await chat.write(
        "ALTER TABLE papers ADD COLUMN rating INTEGER NOT NULL DEFAULT 0 "
        "CHECK (rating >= 0)",
        "CREATE UNIQUE INDEX by_doi ON papers (lower(doi)) WHERE doi IS NOT NULL",
        "INSERT INTO papers (doi, rating) VALUES ('10/a', 5)",
        "INSERT INTO papers (doi) VALUES ('10/A')",
    )

    # The added column can be written, and the new index refuses the repeated value.
    assert [item["is_error"] for item in done] == [False, False, False, True]
    assert chat.rows("SELECT doi, rating FROM papers") == [("10/a", 5)]
    permission = await chat.permission("main.papers")
    assert permission is not None and "rating" in permission.allowed_insert_columns


async def test_dropping_a_table_names_the_rows_it_takes_and_ends_its_permission(
    chat: _Chat,
) -> None:
    await chat.write(
        CREATE,
        "CREATE TABLE notes (id INTEGER PRIMARY KEY, "
        "paper INTEGER REFERENCES papers(id) ON DELETE CASCADE)",
        "INSERT INTO papers (doi) VALUES ('10/a'), ('10/b')",
        "INSERT INTO notes (paper) VALUES (1)",
    )
    chat.cards.clear()
    (dropped,) = await chat.write("DROP TABLE papers")

    assert not dropped["is_error"], dropped
    (card,) = chat.cards
    shown = cast(Mapping[str, object], card.arguments["preview"])
    assert (shown["deleted_rows"], shown["cascades"]) == (2, ("notes",))
    assert chat.rows("SELECT count(*) FROM notes") == [(0,)]
    assert await chat.permission("main.papers") is None
    assert await chat.permission("main.notes") is not None


async def test_a_cascade_is_followed_through_every_level(chat: _Chat) -> None:
    await chat.write(
        CREATE,
        "CREATE TABLE notes (id INTEGER PRIMARY KEY, "
        "paper INTEGER REFERENCES papers(id) ON DELETE CASCADE)",
        "CREATE TABLE tags (note INTEGER REFERENCES notes(id) ON DELETE CASCADE)",
        "INSERT INTO papers (doi) VALUES ('10/a'), ('10/b')",
        "INSERT INTO notes (paper) VALUES (1), (2)",
        "INSERT INTO tags (note) VALUES (1), (2)",
    )
    chat.cards.clear()
    done = await chat.write("DELETE FROM papers WHERE id = 1", "DROP TABLE papers")

    assert [item["is_error"] for item in done] == [False, False], done
    for card in chat.cards:
        shown = cast(Mapping[str, object], card.arguments["preview"])
        assert set(cast(tuple[str, ...], shown["cascades"])) == {"notes", "tags"}
    assert chat.rows("SELECT count(*) FROM tags") == [(0,)]


async def test_a_change_nobody_approved_leaves_the_file_and_permission_alone(
    chat: _Chat,
) -> None:
    chat.answer = ApprovalDecision.DENY
    (refused,) = await chat.write(CREATE)

    assert refused["is_error"]
    assert chat.rows("SELECT count(*) FROM sqlite_schema") == [(0,)]
    assert await chat.permission("main.papers") is None


async def test_no_card_can_open_a_table_that_was_already_in_the_file(
    chat: _Chat,
) -> None:
    with sqlite3.connect(chat.path) as connection:
        connection.executescript(
            "CREATE TABLE customers (id INTEGER PRIMARY KEY);"
            "INSERT INTO customers VALUES (1);"
        )
    results = await chat.write(
        "CREATE TABLE IF NOT EXISTS customers (id INTEGER)",
        "ALTER TABLE customers ADD COLUMN seen TEXT",
        "CREATE INDEX by_id ON customers (id)",
        "DROP TABLE customers",
    )

    assert all(item["is_error"] for item in results)
    assert chat.cards == []
    assert chat.rows("SELECT * FROM customers") == [(1,)]
    assert await chat.permission("main.customers") is None


async def test_a_table_needs_the_whole_source_to_be_readable(chat: _Chat) -> None:
    await chat.write(CREATE)
    permission = await chat.permission("main.papers")
    assert permission is not None
    preview = await chat.agent.preview_source_permissions(
        source_id=chat.source_id,
        read_mode=SourceReadMode.SELECTED,
        read_resource_ids=(permission.resource_id,),
        relational_write_scopes={
            "main.papers": {
                "allowed_operations": ("insert", "delete"),
                "max_rows": 10,
            }
        },
    )
    await chat.agent.apply_source_permissions(
        source_id=chat.source_id,
        confirmation_fingerprint=preview.confirmation_fingerprint,
    )
    refused, added = await chat.write(
        "CREATE TABLE notes (id INTEGER)", "ALTER TABLE papers ADD COLUMN note TEXT"
    )

    assert refused["is_error"] and not added["is_error"], (refused, added)
    # An added column joins only what the person already allowed.
    permission = await chat.permission("main.papers")
    assert permission is not None
    assert (permission.allowed_operations, permission.max_rows) == (
        ("delete", "insert"),
        10,
    )
    assert "note" in permission.allowed_insert_columns
    assert permission.allowed_update_columns == ()


@pytest.mark.parametrize(
    ("sql", "code"),
    [
        ("CREATE TABLE a (b TEXT); DROP TABLE papers", "multiple_statements"),
        ("CREATE TABLE a AS SELECT * FROM papers", "write_preview_failed"),
        ("CREATE TEMP TABLE a (b TEXT)", "write_preview_failed"),
        ("CREATE VIRTUAL TABLE a USING fts5(b)", "write_preview_failed"),
        ("CREATE TABLE temp.a (b TEXT)", "write_target_invalid"),
        ("CREATE TABLE sqlite_a (b TEXT)", "write_target_invalid"),
        ("CREATE VIEW a AS SELECT 1", "write_statement_required"),
        ("ALTER TABLE papers RENAME TO a", "write_statement_required"),
        ("ALTER TABLE papers DROP COLUMN year", "write_statement_required"),
        ("DROP INDEX by_doi", "write_statement_required"),
        ("CREATE INDEX main.by_year ON papers (year)", "write_preview_failed"),
        ("EXPLAIN DROP TABLE papers", "write_statement_required"),
        ("DROP TABLE sqlite_sequence", "write_target_invalid"),
    ],
)
def test_other_schema_changes_are_refused(sql: str, code: str) -> None:
    described = describe_write(sql, source_id="source")
    assert not isinstance(described, WriteFacts)
    assert code in [cast(SqlValidationIssue, issue).code for issue in described]


async def test_rows_added_while_a_drop_waits_stop_it(chat: _Chat) -> None:
    await chat.write(CREATE)
    backend = chat.backend
    facts = cast(
        WriteFacts, backend.describe("DROP TABLE papers", source_id=chat.source_id)
    )
    shown = await backend.preview(
        agent_id=chat.agent.id, source_id=chat.source_id, facts=facts
    )
    with sqlite3.connect(chat.path) as connection:
        connection.execute("INSERT INTO papers (doi) VALUES ('10/late')")
    with pytest.raises(RelationalWriteError) as changed:
        await backend.apply(
            agent_id=chat.agent.id,
            source_id=chat.source_id,
            execution=cast(
                ToolExecution, type("E", (), {"effect_receipt_id": "receipt"})()
            ),
            facts=facts,
            preview_fingerprint=shown.preview_fingerprint,
            expected_affected_rows=shown.affected_rows,
        )

    assert changed.value.error_code == "write_state_changed"
    assert chat.rows("SELECT doi FROM papers") == [("10/late",)]


async def test_sqlite_itself_must_agree_on_what_a_statement_changes(
    chat: _Chat,
) -> None:
    await chat.write(CREATE, "CREATE TABLE notes (id INTEGER)")
    backend = chat.backend
    facts = cast(
        WriteFacts, backend.describe("DROP TABLE notes", source_id=chat.source_id)
    )
    for sql in ("DROP TABLE papers", "CREATE TABLE other (a)", "PRAGMA user_version=9"):
        # As if the parser had read this statement as the described one.
        misread = replace(facts, statement={**facts.statement, "canonical_sql": sql})
        with pytest.raises(RelationalWriteError):
            await backend.preview(
                agent_id=chat.agent.id, source_id=chat.source_id, facts=misread
            )


async def test_always_allow_ends_with_the_table_it_was_given_for(chat: _Chat) -> None:
    insert = "INSERT INTO papers (doi) VALUES ('10/a')"
    await chat.write(CREATE, "CREATE TABLE notes (id INTEGER)")
    chat.answer = ApprovalDecision.ALWAYS_ALLOW
    await chat.write(insert, "INSERT INTO notes (id) VALUES (1)")
    chat.answer = ApprovalDecision.APPROVE
    chat.cards.clear()
    await chat.write("DELETE FROM papers", insert)
    assert len(chat.cards) == 1  # Only the delete asked.

    await chat.write("DROP TABLE papers", CREATE)
    chat.cards.clear()
    await chat.write(insert, "INSERT INTO notes (id) VALUES (2)")
    # The new table asks again; the other table's always allow is untouched.
    (card,) = chat.cards
    assert "INTO papers" in str(card.render_arguments_for_review())


async def test_an_interrupted_drop_leaves_no_permission_behind(
    chat: _Chat, monkeypatch: pytest.MonkeyPatch
) -> None:
    await chat.write(CREATE)

    def killed(connection: sqlite3.Connection) -> None:
        raise RuntimeError("the process stopped here")

    monkeypatch.setattr("daita.sources.types.sqlite.sqlite_write._commit", killed)
    (stopped,) = await chat.write("DROP TABLE papers")

    assert stopped["is_error"]
    assert chat.rows("SELECT count(*) FROM papers") == [(0,)]
    assert await chat.permission("main.papers") is None


async def test_a_drop_waits_until_its_permission_can_end(
    chat: _Chat, monkeypatch: pytest.MonkeyPatch
) -> None:
    await chat.write(CREATE)

    async def full(*ids: str) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(chat.backend._sources, "end_table_writes", full)
    (refused,) = await chat.write("DROP TABLE papers")

    assert refused["is_error"]
    assert chat.rows("SELECT count(*) FROM papers") == [(0,)]
    assert await chat.permission("main.papers") is not None


async def test_a_drop_sqlite_refuses_to_commit_says_the_permission_ended(
    chat: _Chat,
) -> None:
    await chat.write(
        CREATE,
        "CREATE TABLE notes (paper INTEGER "
        "REFERENCES papers(id) DEFERRABLE INITIALLY DEFERRED)",
        "INSERT INTO papers (doi) VALUES ('10/a')",
        "INSERT INTO notes (paper) VALUES (1)",
    )
    (refused,) = await chat.write("DROP TABLE papers")

    assert refused["is_error"] and "/sources" in str(refused["error"]), refused
    assert chat.rows("SELECT doi FROM papers") == [("10/a",)]


async def test_a_lost_commit_asks_again_for_that_table_only(
    chat: _Chat, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper = "INSERT INTO papers (doi) VALUES ('{}')"
    note = "INSERT INTO notes (id) VALUES ({})"
    await chat.write(CREATE, "CREATE TABLE notes (id INTEGER)")
    chat.answer = ApprovalDecision.ALWAYS_ALLOW
    await chat.write(paper.format("10/a"), note.format(1))

    def lost(connection: sqlite3.Connection) -> None:
        connection.execute("COMMIT")
        raise sqlite_write._CommitUnknown

    with monkeypatch.context() as patch:
        patch.setattr(sqlite_write, "_commit", lost)
        (unknown,) = await chat.write(paper.format("10/b"))
    assert unknown["is_error"]
    chat.cards.clear()

    await chat.write(note.format(2))
    assert chat.cards == []
    chat.answer = ApprovalDecision.APPROVE  # The card offers no "always allow".
    await chat.write(paper.format("10/c"))
    (card,) = chat.cards
    assert "already have gone through" in card.reason
    assert chat.rows("SELECT count(*) FROM papers") == [(3,)]
    assert chat.rows("SELECT count(*) FROM notes") == [(2,)]
