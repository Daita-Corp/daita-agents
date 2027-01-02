"""Outside agents' commands: their own socket, no model, and only what it serves."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import stat
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from daita import SQLiteSource
from daita.host.protocol import VERSION_HEADER
from daita.host.server import AREAS
from daita.hosting.stand_in import split_statements
from daita.llm.models import ModelSensitivity
from tests.host.conftest import StartHost
from tests.support.host import (
    VERSION_HEADERS,
    HostHarness,
    bounded,
    error_code,
)

pytestmark = pytest.mark.integration

# Never ends by itself, so only a cancelled command or its time limit stops it.
ENDLESS = (
    "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) "
    "SELECT count(*) FROM n"
)


def _database(harness: HostHarness, name: str) -> Path:
    path = harness.work("data") / f"{name}.db"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, total REAL)")
        connection.executemany("INSERT INTO orders (total) VALUES (?)", [(1.5,)] * 150)
    return path


class _ConfidentialSource(SQLiteSource):
    """A source type that classifies its data; the built-in ones do not."""

    async def open(self, **composition: Any) -> Any:
        adapter = await SQLiteSource.open(self, **composition)
        adapter._registration = replace(
            adapter.registration,
            presentation_sensitivity=ModelSensitivity.CONFIDENTIAL,
        )
        return adapter


async def _attached(
    harness: HostHarness, name: str, kind: type[SQLiteSource] = SQLiteSource
) -> None:
    agent = await harness.host.registry.get("sales")
    await agent.attach(kind(_database(harness, name), name=name))


def _outside(harness: HostHarness, **headers: str) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.AsyncHTTPTransport(uds=str(harness.paths.outside_socket)),
        base_url="http://daita-host",
        headers={**VERSION_HEADERS, **headers},
        timeout=30,
    )


async def _ask(
    harness: HostHarness, command: str, *, folder: str = "a", **body: Any
) -> httpx.Response:
    async with _outside(harness) as http:
        return await http.post(
            f"/v1/{command}", json={"cwd": f"/projects/{folder}", **body}
        )


async def test_an_agent_without_a_model_finds_describes_and_queries(
    start_host: StartHost,
) -> None:
    harness = await start_host()
    await harness.create_agent()
    await _attached(harness, "Shop")

    found = await _ask(harness, "tables", query="orders")
    described = await _ask(harness, "describe", source="Shop", names=["orders", "nope"])
    queried = await _ask(
        harness,
        "query",
        source="Shop",
        sql="SELECT count(*) AS n FROM orders; DELETE FROM orders; SELECT 2 AS n",
    )

    (hits,) = found.json()["results"]
    assert [(hit["source"], hit["name"]) for hit in hits["output"]["data"]["hits"]] == [
        ("Shop", "main.orders")
    ]
    known, unknown = described.json()["results"]
    assert [item["name"] for item in known["output"]["data"]["columns"]] == [
        "id",
        "total",
    ]
    assert unknown["is_error"]
    count, refused, two = queried.json()["results"]
    assert count["output"]["data"]["rows"] == [{"n": 150}]
    assert refused["is_error"]
    assert two["output"]["data"]["rows"] == [{"n": 2}]
    # The longer limit of an outside command, not a chat's few seconds.
    assert count["output"]["data"]["timing"]["statement_timeout_ms"] == 60_000


async def _rows(
    harness: HostHarness, source: str, sql: str, **body: Any
) -> list[dict[str, Any]] | str:
    """One statement's rows, or the code of its refusal."""

    answer = await _ask(harness, "query", source=source, sql=sql, **body)
    assert answer.status_code == 200, answer.text
    (result,) = answer.json()["results"]
    output = result["output"]
    return output["error"]["code"] if result["is_error"] else output["data"]["rows"]


async def test_a_folder_joins_its_saved_tables_after_a_restart_until_cleared(
    start_host: StartHost,
) -> None:
    harness = await start_host()
    await harness.create_agent()
    await _attached(harness, "Shop")
    await _attached(harness, "Bob's; Depot")
    join = "SELECT count(*) AS n FROM sold JOIN shipped USING (id)"

    await _rows(harness, "Shop", "SELECT * FROM orders", save_as="sold")
    await _rows(
        harness, "Bob's; Depot", "SELECT * FROM orders WHERE id < 9", save_as="shipped"
    )
    await harness.stop()
    harness = await start_host(root=harness.root)

    assert await _rows(harness, "scratchpad", join) == [{"n": 8}]
    listed = await _rows(
        harness, "scratchpad", "SELECT sources FROM scratch_tables WHERE name='shipped'"
    )
    assert listed == [{"sources": "Bob's; Depot"}]
    # Another folder is another conversation, with its own tables.
    assert await _rows(harness, "scratchpad", join, folder="b") == (
        "scratchpad_query_invalid"
    )
    # A table may be replaced by a read of another source.
    await _rows(harness, "Shop", "SELECT * FROM orders WHERE id < 4", save_as="shipped")
    assert await _rows(harness, "scratchpad", join) == [{"n": 3}]

    agent = await harness.host.registry.get("sales")
    await agent.clear_conversations()
    assert await _rows(harness, "scratchpad", "SELECT * FROM scratch_tables") == []


async def test_the_outside_socket_serves_only_its_commands(
    start_host: StartHost,
) -> None:
    harness = await start_host()
    await harness.create_agent()
    mode = os.lstat(harness.paths.outside_socket).st_mode
    assert stat.S_ISSOCK(mode) and stat.S_IMODE(mode) == 0o600

    async with _outside(harness) as http:
        for area in AREAS:
            for route in area.ROUTES:
                for method in route.methods or ():
                    path = route.path.replace("{agent}", "sales")
                    response = await http.request(method, path)
                    assert response.status_code == 404, (method, path)
    assert harness.host.registry.open_names() == ("sales",)


async def test_an_outside_agent_gets_no_other_tool(start_host: StartHost) -> None:
    harness = await start_host()
    await harness.create_agent()
    await _attached(harness, "Shop")
    agent = await harness.host.registry.get("sales")

    for tool in ("python_execute", "data_write", "file_write"):
        with pytest.raises(ValueError, match="cannot use"):
            await agent.outside_read(tool, {}, requester="/a")


async def test_data_above_internal_is_withheld_and_hides_nothing_else(
    start_host: StartHost,
) -> None:
    harness = await start_host()
    await harness.create_agent()
    await _attached(harness, "Shop")
    await _attached(harness, "Payroll", _ConfidentialSource)

    found = await _ask(harness, "tables", query="*")
    described = await _ask(harness, "describe", source="Payroll", names=["orders"])
    queried = await _ask(harness, "query", source="Payroll", sql="SELECT 1 AS n")
    saved = await _ask(
        harness, "query", source="Payroll", sql="SELECT 1 AS n", save_as="kept"
    )
    allowed = await _ask(harness, "query", source="Shop", sql="SELECT 1 AS n")

    hits = found.json()["results"][0]["output"]["data"]["hits"]
    assert {hit["source"] for hit in hits} == {"Shop"}
    for response in (described, queried, saved):
        assert error_code(response) == "permission_denied"
        assert "results" not in response.json()
    assert allowed.json()["results"][0]["output"]["data"]["rows"] == [{"n": 1}]


async def test_a_program_that_leaves_stops_its_command_and_blocks_no_other_folder(
    start_host: StartHost,
) -> None:
    harness = await start_host()
    await harness.create_agent()
    await _attached(harness, "Shop")
    registry = harness.host.registry

    endless = asyncio.create_task(_ask(harness, "query", source="Shop", sql=ENDLESS))
    await bounded(lambda: registry._busy("sales"))
    other = await _ask(harness, "tables", folder="b", query="orders")
    assert other.status_code == 200, other.text
    assert not endless.done()

    endless.cancel()
    await asyncio.gather(endless, return_exceptions=True)
    await bounded(lambda: not registry._busy("sales"), timeout=20)
    after = await _ask(harness, "query", source="Shop", sql="SELECT 1 AS n")
    assert after.status_code == 200, after.text


async def test_a_client_of_another_version_is_told_so(start_host: StartHost) -> None:
    harness = await start_host()

    async with _outside(harness, **{VERSION_HEADER: "0.0.1"}) as http:
        response = await http.post("/v1/tables", json={"cwd": "/a", "query": "*"})

    assert error_code(response) == "version_mismatch"


@pytest.mark.unit
def test_statements_split_only_between_statements() -> None:
    sql = "SELECT 'a;b'; -- c; d\n SELECT \"x;y\" FROM t;;\n-- end;"

    assert split_statements(sql, "sqlite") == (
        "SELECT 'a;b'",
        '-- c; d\n SELECT "x;y" FROM t',
    )
    assert split_statements("  -- nothing\n", "sqlite") == ()
