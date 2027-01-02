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


async def test_a_folder_keeps_one_conversation_and_survives_clearing_it(
    start_host: StartHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = await start_host()
    await harness.create_agent()
    await _attached(harness, "Shop")
    agent = harness.host.registry.opened("sales")
    assert agent is not None

    conversations = []
    original = agent.outside_read

    async def recorded(*arguments: Any, **options: Any) -> Any:
        answer = await original(*arguments, **options)
        conversations.append(answer[0])
        return answer

    monkeypatch.setattr(agent, "outside_read", recorded)
    for folder in ("a", "a", "b"):
        answer = await _ask(
            harness, "query", folder=folder, source="Shop", sql="SELECT 1 AS n"
        )
        assert answer.status_code == 200, answer.text
    first, second, other = conversations
    assert first == second != other

    await agent.clear_conversations()
    again = await _ask(harness, "query", source="Shop", sql="SELECT 1 AS n")
    assert again.status_code == 200, again.text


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


async def test_python_and_the_scratchpad_are_out_of_reach(
    start_host: StartHost,
) -> None:
    harness = await start_host()
    await harness.create_agent()
    await _attached(harness, "Shop")
    agent = await harness.host.registry.get("sales")

    scratch = await _ask(harness, "query", source="scratchpad", sql="SELECT 1 AS n")
    saved = await _ask(
        harness, "query", source="Shop", sql="SELECT 1 AS n", save_as="kept"
    )

    assert error_code(scratch) == error_code(saved) == "invalid_value"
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
    allowed = await _ask(harness, "query", source="Shop", sql="SELECT 1 AS n")

    hits = found.json()["results"][0]["output"]["data"]["hits"]
    assert {hit["source"] for hit in hits} == {"Shop"}
    for response in (described, queried):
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
