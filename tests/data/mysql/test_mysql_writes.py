"""MySQL writes without a server: parsing, scope, the preview scan and counting."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import pytest

from daita.catalog.models import ResourceKind, catalog_resource_id
from daita.domains.data.sql.analysis import parsed_analysis
from daita.domains.data.sql.contracts import (
    SqlValidationIssue,
    WriteFacts,
    WritePreview,
)
from daita.security import EnvironmentSecretProvider
from daita.sources.dialects.mysql import MYSQL
from daita.sources.models import SourceRegistration
from daita.sources.types.mysql import mysql_write as native
from daita.sources.types.mysql.mysql_write_sql import (
    MySQLStatement,
    derived_scan,
    describe_write,
    server_affected_rows,
)
from daita.storage.sqlite_records import (
    RelationalWriteScope,
    SourceReadScope,
    relational_write_authorization_fingerprint,
)
from daita.tui.projection import approval_summary

_SCHEMAS = ("shop", "other")


def _describe(
    sql: str, *parameters: object
) -> WriteFacts | tuple[SqlValidationIssue, ...]:
    return describe_write(
        sql, source_id="source-mysql", parameters=parameters, schemas=_SCHEMAS
    )


def _codes(sql: str, *parameters: object) -> list[str]:
    result = _describe(sql, *parameters)
    assert isinstance(result, tuple), result
    return [issue.code for issue in result]


@pytest.mark.parametrize(
    ("sql", "operation"),
    (
        ("UPDATE items SET name = 'a' WHERE id = 1", "update"),
        ("DELETE FROM shop.items WHERE id = 1", "delete"),
        ("INSERT INTO items (id, name) VALUES (1, 'a')", "insert"),
        (
            "INSERT INTO items (id, name) VALUES (1, 'a') "
            "ON DUPLICATE KEY UPDATE name = VALUES(name)",
            "insert",
        ),
        (
            "INSERT INTO items (id, name) VALUES (1, 'a') AS incoming "
            "ON DUPLICATE KEY UPDATE name = incoming.name",
            "insert",
        ),
        ("INSERT INTO items (id, name) SELECT id, name FROM other.items", "insert"),
    ),
)
def test_one_write_statement_within_scope_is_described(
    sql: str, operation: str
) -> None:
    facts = _describe(sql)
    assert not isinstance(facts, tuple), facts
    assert facts.operation == operation
    # Unqualified names resolve to the source's database.
    assert facts.table == "shop.items"


@pytest.mark.parametrize(
    "sql",
    (
        "REPLACE INTO items (id, name) VALUES (1, 'a')",
        "INSERT IGNORE INTO items (id, name) VALUES (1, 'a')",
        "DELETE FROM items WHERE id = 1 RETURNING id",
        "UPDATE items, other.items AS o SET items.name = o.name WHERE items.id = o.id",
        "DELETE FROM items ORDER BY id LIMIT 1",
        # MySQL assigns left to right, so a later assignment reads the new value.
        "UPDATE items SET qty = 1, name = qty WHERE id = 1",
        "UPDATE items SET name = 'a', name = 'b' WHERE id = 1",
        "INSERT INTO items (id, name) SELECT 1, 'a' UNION SELECT 2, 'b'",
        "DROP TABLE items",
        "CREATE TABLE shop.t (id int)",
        "UPDATE items SET name = 'a' WHERE id = 1; DELETE FROM items",
        "UPDATE elsewhere.items SET name = 'a'",
        "UPDATE items SET name = sleep(1) WHERE id = 1",
        "UPDATE items SET name = '__daita_x' WHERE id = 1",
    ),
)
def test_statements_daita_cannot_preview_exactly_are_refused(sql: str) -> None:
    assert _codes(sql)


def test_parameters_must_match_the_markers() -> None:
    assert _codes("UPDATE items SET name = ? WHERE id = ?", "only one")


def test_the_scan_binds_values_in_the_order_its_text_uses_them() -> None:
    facts = _describe(
        "INSERT INTO items (id, name) VALUES (?, ?) "
        "ON DUPLICATE KEY UPDATE name = CONCAT(name, ?)",
        1,
        "a",
        "-again",
    )
    assert not isinstance(facts, tuple)
    statement = MySQLStatement.of(facts)
    for mode in ("preview", "lock"):
        scan = derived_scan(statement, ("id", "name"), (("id",),), mode=mode)
        assert scan.sql.count("%s") == 3
        # The new value is selected before the incoming rows it reads from.
        assert scan.parameters == ("-again", 1, "a")
    assert (
        "FOR UPDATE"
        in derived_scan(statement, ("id", "name"), (("id",),), mode="lock").sql
    )
    assert (
        "FOR UPDATE"
        not in derived_scan(statement, ("id", "name"), (("id",),), mode="preview").sql
    )


def test_a_locked_scan_shares_locks_on_every_rows_it_reads_elsewhere() -> None:
    facts = _describe(
        "UPDATE items SET qty = (SELECT max(qty) FROM other.items) WHERE id = 1"
    )
    assert not isinstance(facts, tuple)
    scan = derived_scan(MySQLStatement.of(facts), ("id", "qty"), (), mode="lock")
    assert "LOCK IN SHARE MODE" in scan.sql and "FOR UPDATE" in scan.sql


def test_a_literal_percent_reaches_the_driver_escaped() -> None:
    facts = _describe("UPDATE items SET name = '50%' WHERE id = ?", 1)
    assert not isinstance(facts, tuple)
    scan = derived_scan(MySQLStatement.of(facts), ("id", "name"), (), mode="preview")
    assert "50%%" in scan.sql and scan.parameters == (1,)


@pytest.mark.parametrize(
    ("operation", "upsert", "rows", "found_rows", "expected"),
    (
        ("delete", False, {"deleted": 3}, True, 3),
        # An UPDATE reports matched rows with FOUND_ROWS, changed rows without.
        ("update", False, {"updated": 3, "changed": 1}, True, 3),
        ("update", False, {"updated": 3, "changed": 1}, False, 1),
        ("insert", False, {"inserted": 2}, True, 2),
        # ON DUPLICATE KEY UPDATE: 1 per insert, 2 per changed update, and per
        # unchanged update 1 with FOUND_ROWS or 0 without.
        ("insert", True, {"inserted": 1, "updated": 2, "changed": 1}, True, 4),
        ("insert", True, {"inserted": 1, "updated": 2, "changed": 1}, False, 3),
        ("insert", True, {"inserted": 0, "updated": 1, "changed": 0}, False, 0),
    ),
)
def test_server_row_counts_follow_mysql_rules(
    operation: str,
    upsert: bool,
    rows: dict[str, int],
    found_rows: bool,
    expected: int,
) -> None:
    counts = {"inserted": 0, "updated": 0, "deleted": 0, "changed": 0, **rows}
    assert (
        server_affected_rows(operation, found_rows=found_rows, upsert=upsert, **counts)
        == expected
    )


def test_a_qualified_insert_target_is_a_table_not_a_call() -> None:
    def issues(sql: str) -> object:
        return MYSQL.function_issues(parsed_analysis(sql, MYSQL)[0])

    assert not issues("INSERT INTO shop.items (id) VALUES (1)")
    assert issues("SELECT shop.evil(1)")


def _card(preview: dict[str, object]) -> str:
    document = {
        "target": {"source_name": "Shop", "name": "shop.items"},
        "preview": {
            "sql": "DELETE FROM shop.items WHERE id = 1",
            "columns_changed": [],
            "affected_rows": 1,
            **preview,
        },
    }
    return approval_summary(json.dumps(document), "data.write")


def test_the_card_warns_when_the_account_cannot_see_triggers_or_cascades() -> None:
    plain = _card({"triggers": [], "cascades": [], "warnings": []})
    unseen = _card(
        {
            "triggers": [],
            "cascades": [],
            "warnings": ["triggers_not_previewed", "cascades_not_previewed"],
        }
    )
    assert unseen.count("WARNING") >= plain.count("WARNING") + 2


_COLUMNS = ("region", "number", "token", "status")


class _Server:
    """A connection that answers the preview's queries for one ``shop.orders``."""

    def __init__(
        self,
        keys: Sequence[tuple[str, ...]],
        rows: Sequence[tuple[object, ...]],
        nullable: frozenset[str],
    ) -> None:
        self.answers: dict[str, Sequence[tuple[object, ...]]] = {
            "write_table": [("BASE TABLE", "InnoDB")],
            "write_columns": [
                (name, "text", "YES" if name in nullable else "NO", None, "")
                for name in _COLUMNS
            ],
            "write_indexes": [
                (f"key_{index}", 0, column, None)
                for index, key in enumerate(keys)
                for column in key
            ],
            "write_grants": [
                ("table", privilege, None)
                for privilege in ("SELECT", "INSERT", "UPDATE")
            ],
            "write_scan": rows,
        }

    async def cursor(self, *_kind: object) -> _Cursor:
        return _Cursor(self)

    def close(self) -> None: ...

    async def commit(self) -> None: ...

    async def rollback(self) -> None: ...


class _Cursor:
    description = True

    def __init__(self, server: _Server) -> None:
        self.answers = server.answers
        self.pending: list[tuple[object, ...]] = []

    async def execute(self, sql: str, *_parameters: object) -> None:
        self.pending = [
            row
            for marker, rows in self.answers.items()
            if f"daita:mysql.{marker} " in sql
            for row in rows
        ]

    async def fetchall(self) -> list[tuple[object, ...]]:
        return self.pending

    async def fetchmany(self, _size: int) -> list[tuple[object, ...]]:
        rows, self.pending = self.pending, []
        return rows

    async def close(self) -> None: ...


class _Store:
    def __init__(self, source: SourceRegistration, scope: RelationalWriteScope) -> None:
        self.source, self.scope = source, scope

    async def load_source(self, *_ids: str) -> SourceRegistration:
        return self.source

    async def list_relational_write_scopes(
        self, *_ids: str
    ) -> tuple[RelationalWriteScope, ...]:
        return (self.scope,)

    async def load_source_read_scope(self, *_ids: str) -> SourceReadScope:
        return SourceReadScope.allow_all(agent_id="agent", source_id=self.source.id)


async def _preview(
    monkeypatch: pytest.MonkeyPatch,
    sql: str,
    keys: Sequence[tuple[str, ...]],
    rows: Sequence[tuple[object, ...]],
    nullable: frozenset[str] = frozenset(),
) -> WritePreview:
    pytest.importorskip("aiomysql")
    source = SourceRegistration.build(
        agent_id="agent",
        adapter_id="mysql",
        native_identity="mysql:test",
        display_name="Shop",
        configuration={"schemas": ("shop",)},
        attached_at=datetime(2026, 12, 1, tzinfo=UTC),
    )
    scope = RelationalWriteScope(
        agent_id="agent",
        source_id=source.id,
        resource_id=catalog_resource_id(source.id, ResourceKind.TABLE, "shop.orders"),
        table="shop.orders",
        allowed_operations=("insert", "update"),
        allowed_insert_columns=_COLUMNS,
        allowed_update_columns=("region", "number", "status"),
        max_rows=10,
        authorization_fingerprint="sha256:" + "0" * 64,
    )
    scope = replace(
        scope,
        authorization_fingerprint=relational_write_authorization_fingerprint(
            source=source, scope=scope
        ),
    )

    async def connect(*_arguments: object, **_options: object) -> _Server:
        return _Server(keys, rows, nullable)

    monkeypatch.setattr(native, "connect", connect)
    store: Any = _Store(source, scope)
    backend = native.MySQLWriteBackend(store, EnvironmentSecretProvider())
    facts = backend.describe(sql, source_id=source.id, schemas=("shop",))
    assert isinstance(facts, WriteFacts), facts
    return await backend.preview(agent_id="agent", source_id=source.id, facts=facts)


_ROW = ("eu", 7, "t-1", "new")
_SET_STATUS = "UPDATE orders SET status = 'active' WHERE number = 7"


@pytest.mark.parametrize(
    ("sql", "keys", "after", "expected"),
    (
        (
            _SET_STATUS,
            [("region", "number")],
            ("active",),
            {"region": "eu", "number": 7},
        ),
        # The key as it is now, even when every key is being changed.
        (
            "UPDATE orders SET number = 8 WHERE number = 7",
            [("region", "number")],
            (8,),
            {"region": "eu", "number": 7},
        ),
        # A key named like a credential is passed over for one that can be shown.
        (_SET_STATUS, [("token",), ("number",)], ("active",), {"number": 7}),
    ),
)
async def test_an_updated_row_is_named_by_its_key(
    monkeypatch: pytest.MonkeyPatch,
    sql: str,
    keys: list[tuple[str, ...]],
    after: tuple[object, ...],
    expected: Mapping[str, object],
) -> None:
    preview = await _preview(monkeypatch, sql, keys, [(*_ROW, *after)])
    (sample,) = preview.samples
    assert sample["key"] == expected
    assert "updated_rows_not_identified" not in preview.warnings


async def test_an_upsert_names_only_the_row_it_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    incoming = ("active",)
    preview = await _preview(
        monkeypatch,
        "INSERT INTO orders (region, number, token, status) VALUES "
        "('eu', 7, 'x', 'active'), ('us', 9, 'x', 'active') "
        "ON DUPLICATE KEY UPDATE status = VALUES(status)",
        [("region", "number")],
        [
            (0, 1, "eu", 7, "x", "active", *_ROW, *incoming),
            (1, 0, "us", 9, "x", "active", None, None, None, None, *incoming),
        ],
    )
    updated, inserted = preview.samples
    assert updated["key"] == {"region": "eu", "number": 7}
    assert inserted["action"] == "insert" and "key" not in inserted


@pytest.mark.parametrize(
    ("keys", "nullable"),
    (
        ([], frozenset()),
        ([("token",)], frozenset()),
        # Several rows can hold NULL in a nullable unique key.
        ([("number",)], frozenset({"number"})),
    ),
)
async def test_an_update_no_key_can_name_still_previews_and_says_so(
    monkeypatch: pytest.MonkeyPatch,
    keys: list[tuple[str, ...]],
    nullable: frozenset[str],
) -> None:
    preview = await _preview(
        monkeypatch, _SET_STATUS, keys, [(*_ROW, "active")], nullable
    )
    assert preview.affected_rows == 1
    assert "t-1" not in json.dumps(preview.samples)
    assert "updated_rows_not_identified" in preview.warnings
    unnamed = _card({"triggers": [], "cascades": [], "warnings": preview.warnings})
    others = [w for w in preview.warnings if w != "updated_rows_not_identified"]
    named = _card({"triggers": [], "cascades": [], "warnings": others})
    assert unnamed.count("WARNING") == named.count("WARNING") + 1
