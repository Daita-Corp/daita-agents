"""The scratchpad: saved working tables, their provenance, scope and retention."""

from __future__ import annotations

import asyncio
import csv
import io
import platform
import sqlite3
import sys
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import pytest

from daita import Agent, FolderSource, SQLiteSource
from daita.adapters.local_file_query import (
    LocalFileQueryError,
    LocalFileQueryLimits,
    QueryRelation,
)
from daita.capability_runtime import CapabilityRuntime
from daita.domains.data.scratchpad import (
    AREA_DATABASE,
    Scratchpad,
    conversation_area,
    job_area,
    table_record,
)
from daita.domains.data.sql import validate_duckdb_read
from daita.jobs import JobState
from daita.llm.models import (
    FinishReason,
    ModelProfile,
    ModelRequest,
    ModelResponse,
    ModelSensitivity,
    ToolCall,
    ToolResultBlock,
)
from daita.llm.providers.mock import MockModelProvider
from daita.loop.models import RunInput
from tests.artifacts._public_surface_support import _tool
from tests.support.capability_runtime import execute_projected
from tests.support.jobs import (
    JobModel,
    in_state,
    open_job_agent,
    reply,
    tool_result,
    wait_for_job,
)
from tests.support.toolbox_model import ToolboxAwareMockModelProvider
from tests.support.workspace import workspace_for

pytestmark = pytest.mark.integration

_START = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
_DAY = 86_400.0


class _Clock:
    def __init__(self) -> None:
        self.now = _START

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def _databases(root: Path) -> tuple[Path, Path]:
    orders, customers = root / "orders.sqlite", root / "customers.sqlite"
    with sqlite3.connect(orders) as connection:
        connection.execute(
            "CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, "
            "total REAL)"
        )
        connection.executemany(
            "INSERT INTO orders VALUES (?, ?, ?)",
            ((1, 1, 10.5), (2, 2, 4.0), (3, 3, 2.25), (4, 1, 1.25)),
        )
    with sqlite3.connect(customers) as connection:
        connection.execute(
            "CREATE TABLE customers (id INTEGER PRIMARY KEY, region TEXT)"
        )
        connection.executemany(
            "INSERT INTO customers VALUES (?, ?)",
            ((1, "north"), (2, "south"), (3, "north")),
        )
    return orders, customers


async def _agent(
    root: Path,
    provider: MockModelProvider | ToolboxAwareMockModelProvider | None = None,
) -> tuple[Agent, str, str]:
    provider = provider or MockModelProvider(())
    agent = await Agent.create(
        "scratch",
        root=root,
        clock=_Clock(),
        model=provider,
        model_profile=ModelProfile(
            id=provider.provider_id,
            context_window_tokens=80_000,
            max_output_tokens=2_000,
            supports_tools=True,
        ),
        workspace=workspace_for(root),
    )
    orders, customers = _databases(root)
    first = await agent.attach(SQLiteSource(orders, name="Orders"))
    second = await agent.attach(SQLiteSource(customers, name="Customers"))
    return agent, first.id, second.id


async def _call(
    agent: Agent, arguments: Mapping[str, object], scope: tuple[str, ...]
) -> Mapping[str, object]:
    loop = agent._embedded._loop
    assert loop is not None
    (result,) = await execute_projected(
        cast(CapabilityRuntime, loop._tools),
        RunInput(
            id="run-" + "0" * 32,
            agent_id=agent.id,
            message="work in the scratchpad",
            created_at=_START,
            conversation_id="scratch-conversation",
            source_scope_ids=scope,
        ),
        (ToolCall(id="call", name="data_query", arguments=arguments),),
    )
    return cast(ToolResultBlock, result).output


def _data(output: Mapping[str, object]) -> Mapping[str, object]:
    assert "error" not in output, output
    return cast(Mapping[str, object], output["data"])


def _rows(output: Mapping[str, object]) -> list[dict[str, object]]:
    rows = cast(tuple[Mapping[str, object], ...], _data(output)["rows"])
    return [dict(row) for row in rows]


async def test_saved_tables_keep_provenance_join_and_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, orders, customers = await _agent(tmp_path.resolve())
    both = (orders, customers)
    try:
        saved = _data(
            await _call(
                agent,
                {
                    "source": "Orders",
                    "sql": "SELECT customer_id, SUM(total) AS revenue FROM orders "
                    "GROUP BY customer_id",
                    "save_as": "revenue",
                },
                both,
            )
        )
        assert saved["saved"]["table"] == "revenue"  # type: ignore[index]
        assert saved["saved"]["rows"] == 3  # type: ignore[index]
        assert saved["saved"]["read_at"] == saved["read_at"]  # type: ignore[index]

        read = await _call(
            agent,
            {"source": "scratchpad", "sql": "SELECT * FROM revenue ORDER BY 1"},
            both,
        )
        assert _rows(read)[0] == {"customer_id": 1, "revenue": 11.75}
        (table,) = cast(tuple[Mapping[str, object], ...], _data(read)["scratch"])
        assert table["sources"] == "Orders"
        assert table["read_at"] == saved["read_at"]

        listing = await _call(
            agent,
            {
                "source": "scratchpad",
                "sql": "SELECT name, row_count, sources FROM scratch_tables",
            },
            both,
        )
        assert _rows(listing) == [
            {"name": "revenue", "row_count": 3, "sources": "Orders"}
        ]

        joined = _data(
            await _call(
                agent,
                {
                    "inputs": [
                        {
                            "alias": "c",
                            "source": "Customers",
                            "sql": "SELECT id, region FROM customers",
                        }
                    ],
                    "sql": "SELECT c.region, SUM(r.revenue) AS revenue FROM revenue r "
                    "JOIN c ON c.id = r.customer_id GROUP BY c.region",
                    "save_as": "by_region",
                },
                both,
            )
        )
        assert joined["saved"]["rows"] == 2  # type: ignore[index]

        exported = await _call(
            agent,
            {
                "source": "scratchpad",
                "sql": "SELECT * FROM by_region ORDER BY region",
                "output": "csv",
            },
            both,
        )
        assert exported["kind"] == "artifact.tabular_export", exported
        (artifact,) = await agent.list_artifacts()
        content = (await agent.read_artifact(artifact.artifact_id)).content
        assert list(csv.reader(io.StringIO(content.decode()))) == [
            ["region", "revenue"],
            ["north", "14.0"],
            ["south", "4.0"],
        ]

        # An export that is too large says which limit stopped it.
        with monkeypatch.context() as patch:
            patch.setattr("daita.domains.data.export_capabilities.MAX_CSV_BYTES", 16)
            large = await _call(
                agent,
                {
                    "source": "scratchpad",
                    "sql": "SELECT * FROM by_region",
                    "output": "csv",
                },
                both,
            )
        assert large["error"]["details"]["reason"] == "byte_limit", large  # type: ignore[index]

        # An artifact comes back in as an input.
        again = await _call(
            agent,
            {
                "inputs": [{"alias": "a", "artifact_id": artifact.artifact_id}],
                "sql": "SELECT region FROM a WHERE revenue > 10",
                "save_as": "big_regions",
            },
            both,
        )
        assert _data(again)["saved"]["rows"] == 1  # type: ignore[index]
    finally:
        await agent.close()


async def test_folder_files_save_straight_into_the_scratchpad(
    tmp_path: Path,
) -> None:
    """Several files at once; four folders, as DuckDB's path order varies by path."""

    folder = tmp_path / "refunds"
    for part in "abcd":
        (folder / part).mkdir(parents=True)
        for week in range(3):
            (folder / part / f"week_{week}.csv").write_text(
                "order_id,refund\n"
                + "".join(f"{week * 10 + n},{n}\n" for n in range(4)),
                encoding="utf-8",
            )
    agent, orders, _ = await _agent(tmp_path / "home")
    try:
        files = await agent.attach(FolderSource(folder, name="Refunds"))
        for part in "abcd":
            saved = _data(
                await _call(
                    agent,
                    {
                        "source": "Refunds",
                        "path_pattern": f"{part}/*.csv",
                        "sql": "SELECT order_id, refund FROM data",
                        "save_as": f"refunds_{part}",
                    },
                    (files.id, orders),
                )
            )
            assert saved["saved"]["rows"] == 12  # type: ignore[index]
        totals = _rows(
            await _call(
                agent,
                {
                    "source": "scratchpad",
                    "sql": "SELECT count(*) AS n, sum(refund) AS total FROM "
                    "(SELECT * FROM refunds_a UNION ALL SELECT * FROM refunds_d)",
                },
                (files.id, orders),
            )
        )
        assert totals == [{"n": 24, "total": 36}]
        # A folder input reads all of its files' data unless it says otherwise.
        counted = await _call(
            agent,
            {
                "inputs": [
                    {"alias": "f", "source": "Refunds", "path_pattern": "b/*.csv"}
                ],
                "sql": "SELECT count(*) AS n FROM f",
            },
            (files.id, orders),
        )
        assert _rows(counted) == [{"n": 12}]
        # One input joins a saved table, which the SQL reads by name.
        joined: dict[str, object] = {
            "inputs": [{"alias": "f", "source": "Refunds", "path_pattern": "a/*.csv"}],
            "sql": "SELECT count(*) AS n FROM f JOIN refunds_a USING (order_id)",
        }
        assert _rows(await _call(agent, joined, (files.id, orders))) == [{"n": 12}]
        saved_input = {"alias": "r", "source": "scratchpad", "sql": "SELECT 1"}
        joined["inputs"] = [*cast(list[object], joined["inputs"]), saved_input]
        refused = await _call(agent, joined, (files.id, orders))
        error = cast(Mapping[str, object], refused["error"])
        assert error["code"] == "combined_query_invalid"
        assert "scratchpad" in cast(str, error["message"])
        # Everyday date, regular expression and statistics functions run.
        everyday = await _call(
            agent,
            {
                "source": "scratchpad",
                "sql": "SELECT median(refund) AS mid, stddev(refund) AS spread, "
                "variance(refund) AS var, quantile_cont(refund, 0.5) AS half, "
                "count(*) FILTER (WHERE regexp_matches("
                "CAST(order_id AS VARCHAR), '^2')) AS twos, "
                "max(year(d)) AS y, max(quarter(d)) AS q, max(month(d)) AS m, "
                "max(week(d)) AS w, max(day(d)) AS dd, max(dayofweek(d)) AS wd, "
                "max(hour(d)) AS h FROM (SELECT *, "
                "CAST('2025-03-04 05:00:00' AS TIMESTAMP) AS d FROM refunds_a)",
            },
            (files.id, orders),
        )
        (row,) = cast(list[dict[str, object]], _rows(everyday))
        assert (row["mid"], row["half"], row["twos"]) == (1.5, 1.5, 5)
        assert [row[name] for name in ("y", "q", "m", "w", "dd", "wd", "h")] == [
            2025,
            1,
            3,
            10,
            4,
            2,
            5,
        ]
        bare = await _call(
            agent,
            {
                "inputs": [{"alias": "o", "source": "Orders"}],
                "sql": "SELECT count(*) AS n FROM o",
            },
            (files.id, orders),
        )
        assert bare["error"]["code"] == "combined_query_invalid"  # type: ignore[index]
    finally:
        await agent.close()


@pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64",
    reason="Native analysis first delivery supports macOS ARM64 only",
)
async def test_python_artifacts_name_the_sources_behind_what_they_read(
    tmp_path: Path,
) -> None:
    code = (
        "import csv\n"
        "r = tools.call('data_query', {'source': 'scratchpad', "
        "'sql': 'SELECT * FROM revenue ORDER BY 1'})\n"
        "with open('revenue.csv', 'w', newline='') as f:\n"
        "    w = csv.writer(f)\n"
        "    w.writerow(['customer_id', 'revenue'])\n"
        "    w.writerows([r['customer_id'], r['revenue']] "
        "for r in r['output']['data']['rows'])\n"
        "outputs.add('revenue', 'revenue.csv')"
    )
    model = ToolboxAwareMockModelProvider(
        (
            _tool(
                "save",
                "data_query",
                {
                    "source": "Orders",
                    "sql": "SELECT customer_id, SUM(total) AS revenue FROM orders "
                    "GROUP BY customer_id",
                    "save_as": "revenue",
                },
            ),
            _tool("cell", "python_execute", {"code": code, "save_output": "revenue"}),
            ModelResponse(finish_reason=FinishReason.STOP, text="Saved."),
        )
    )
    agent, orders, customers = await _agent(tmp_path.resolve(), model)
    try:
        result = await agent.run("Keep revenue, then save it with Python.")
        (artifact,) = result.artifacts
        record = await agent._embedded._store.get_artifact_record(artifact.artifact_id)
        assert record is not None
        assert {item.source_id for item in record.ref.provenance.resource_bindings} == {
            orders
        }
        # Reloaded into the scratchpad, it keeps its source's scope.
        reload = {
            "inputs": [{"alias": "a", "artifact_id": artifact.artifact_id}],
            "sql": "SELECT count(*) AS n FROM a",
        }
        refused = await _call(agent, reload, (customers,))
        assert refused["error"]["code"] == "resource_read_not_allowed"  # type: ignore[index]
        assert _rows(await _call(agent, reload, (orders, customers))) == [{"n": 3}]
    finally:
        await agent.close()


async def test_running_out_of_memory_is_reported_and_keeps_the_saved_table(
    tmp_path: Path,
) -> None:
    scratchpad = Scratchpad(tmp_path.resolve() / "scratchpad", clock=_Clock())
    key = job_area("job-memory")
    notes = QueryRelation(
        "data",
        ("id", "note"),
        tuple({"id": n, "note": "x" * 1_000} for n in range(2_000)),
    )

    async def save(sql: str, limits: LocalFileQueryLimits) -> None:
        query = validate_duckdb_read(sql)
        await scratchpad.run(
            key,
            relations=(notes,),
            canonical_sql=query.canonical_sql,
            sql_fingerprint=query.sql_fingerprint,
            readable=(),
            limits=limits,
            max_bytes=64 * 1_048_576,
            save="notes",
            record=table_record(
                created_at=_START,
                lineage=(),
                sensitivity=ModelSensitivity.PUBLIC,
                sources=(),
                run_id="run-1",
                call_id="save",
                sql=query.canonical_sql,
            ),
        )

    try:
        await save("SELECT id FROM data", LocalFileQueryLimits())
        with pytest.raises(LocalFileQueryError) as failure:
            # One window over 4 GB of text.
            await save(
                "SELECT max(n) AS n FROM (SELECT first_value(a.note) OVER ("
                "PARTITION BY a.id - a.id ORDER BY b.id) AS n FROM data a, data b)",
                LocalFileQueryLimits(duckdb_memory_bytes=64 * 1_048_576),
            )
        assert failure.value.code == "folder_query_out_of_memory"
    finally:
        await scratchpad.close()
    reopened = Scratchpad(tmp_path.resolve() / "scratchpad", clock=_Clock())
    try:
        assert (await reopened.tables(key))["notes"].row_count == 2_000
    finally:
        await reopened.close()


async def test_tables_from_sources_outside_the_run_scope_are_not_readable(
    tmp_path: Path,
) -> None:
    agent, orders, customers = await _agent(tmp_path.resolve())
    try:
        _data(
            await _call(
                agent,
                {"source": "Orders", "sql": "SELECT id FROM orders", "save_as": "ids"},
                (orders, customers),
            )
        )
        refused = await _call(
            agent, {"source": "scratchpad", "sql": "SELECT * FROM ids"}, (customers,)
        )
        assert refused["error"]["code"] == "scratchpad_query_invalid"  # type: ignore[index]
        listing = await _call(
            agent,
            {"source": "scratchpad", "sql": "SELECT name FROM scratch_tables"},
            (customers,),
        )
        assert _rows(listing) == []
        taken = await _call(
            agent,
            {
                "source": "Customers",
                "sql": "SELECT id FROM customers",
                "save_as": "ids",
            },
            (customers,),
        )
        assert taken["error"]["code"] == "scratchpad_name_taken"  # type: ignore[index]
        with pytest.raises(ValueError, match="choose another source name"):
            await agent.attach(
                SQLiteSource(tmp_path.resolve() / "orders.sqlite", name="Scratchpad")
            )
    finally:
        await agent.close()


async def test_a_job_shares_one_area_and_it_goes_when_the_job_ends(
    tmp_path: Path,
) -> None:
    orders, _ = _databases(tmp_path)
    model = JobModel()
    counted: dict[str, object] = {}

    def count(request: ModelRequest) -> ModelResponse:
        return reply(
            ToolCall(
                "count",
                "data_query",
                {"source": "scratchpad", "sql": "SELECT COUNT(*) AS n FROM ids"},
            )
        )

    def answer(request: ModelRequest) -> ModelResponse:
        counted.update(tool_result(request, "count").output)
        return reply(text="Counted.")

    steps = iter((count, answer))
    model.script(
        main=[
            reply(
                ToolCall(
                    "save",
                    "data_query",
                    {
                        "source": "Orders",
                        "sql": "SELECT id FROM orders",
                        "save_as": "ids",
                    },
                )
            ),
            reply(ToolCall("sub", "delegate", {"goal": "Count", "context": ""})),
            reply(text="Done."),
        ],
        subruns={"Count": lambda request: next(steps)(request)},
    )
    agent = await open_job_agent(tmp_path, model)
    try:
        await agent.attach(SQLiteSource(orders, name="Orders"))
        job = await agent.start_job("Count the orders.", sources=("Orders",))
        # Each run starts DuckDB workers; allow for a heavily loaded machine.
        await wait_for_job(
            agent, job.job_id, in_state(JobState.DONE), model=model, timeout=120.0
        )
        scratchpad = agent._embedded._scratchpad
        assert scratchpad is not None
    finally:
        await agent.close()

    rows = counted["data"]["rows"]  # type: ignore[index]
    assert [dict(row) for row in rows] == [{"n": 4}]
    assert not scratchpad.directory(job_area(job.job_id)).exists()


async def _area(scratchpad: Scratchpad, key: str, size: int = 0) -> None:
    async with scratchpad.using(key) as directory:
        if size:
            (directory / "padding").write_bytes(b"x" * size)


async def test_an_ended_area_goes_even_when_close_cancels_the_removal(
    tmp_path: Path,
) -> None:
    scratchpad = Scratchpad(tmp_path.resolve() / "scratchpad", clock=_Clock())
    key = job_area("job-ended")
    try:
        await _area(scratchpad, key)
        async with scratchpad.using(key):
            removal = asyncio.create_task(scratchpad.delete(key))
            await asyncio.sleep(0)  # One loop turn: the removal waits on the area.
            removal.cancel()  # Closing the agent cancels the job's worker here.
        with pytest.raises(asyncio.CancelledError):
            await removal
        assert not scratchpad.directory(key).exists()
    finally:
        await scratchpad.close()


async def test_retention_follows_the_agent_clock(tmp_path: Path) -> None:
    clock = _Clock()
    live: set[str] = set()

    async def in_use() -> frozenset[str]:
        return frozenset(live)

    scratchpad = Scratchpad(tmp_path.resolve() / "scratchpad", clock=clock, live=in_use)
    old, recent, running = (conversation_area(name) for name in ("a", "b", "c"))
    job = job_area("job-1")
    try:
        for key in (old, running, job):
            await _area(scratchpad, key)
        clock.advance(6 * _DAY)
        await _area(scratchpad, recent)
        live.add(running)
        clock.advance(2 * _DAY)
        await scratchpad.sweep()
        # Idle past seven days goes, unless a run is in it; a job's area waits
        # for its job.
        assert not scratchpad.directory(old).exists()
        assert scratchpad.directory(recent).exists()
        assert scratchpad.directory(running).exists()
        assert scratchpad.directory(job).exists()

        small = Scratchpad(
            tmp_path.resolve() / "capped", clock=clock, live=in_use, total_bytes=2_500
        )
        first, second, third = (conversation_area(name) for name in ("x", "y", "z"))
        live.add(first)
        for key in (first, second, third):
            await _area(small, key, 1_000)
            clock.advance(60)
        await small.sweep()
        # Past the cap the least recently used area not in use goes first.
        assert small.directory(first).exists()
        assert not small.directory(second).exists()
        assert small.directory(third).exists()
        await small.close()
    finally:
        await scratchpad.close()


async def test_an_unreadable_area_is_replaced_and_saves_take_turns(
    tmp_path: Path,
) -> None:
    clock = _Clock()
    scratchpad = Scratchpad(tmp_path.resolve() / "scratchpad", clock=clock)
    key = job_area("job-2")
    try:
        await _area(scratchpad, key)
        (scratchpad.directory(key) / AREA_DATABASE).write_bytes(b"not duckdb")
        assert await scratchpad.tables(key) == {}

        async def save(name: str) -> None:
            query = validate_duckdb_read(
                f"SELECT count(*) AS {name} FROM scratch_tables",
                (),
                ("scratch_tables",),
            )
            await scratchpad.run(
                key,
                relations=(),
                canonical_sql=query.canonical_sql,
                sql_fingerprint=query.sql_fingerprint,
                readable=(),
                limits=LocalFileQueryLimits(),
                max_bytes=64 * 1_048_576,
                save=name,
                record=table_record(
                    created_at=clock(),
                    lineage=(),
                    sensitivity=ModelSensitivity.PUBLIC,
                    sources=(),
                    run_id="run-1",
                    call_id=name,
                    sql=query.canonical_sql,
                ),
            )

        # Runs of one job write their shared area one at a time.
        await asyncio.gather(save("first"), save("second"))
        fresh = Scratchpad(tmp_path.resolve() / "scratchpad", clock=clock)
        try:
            assert set(await fresh.tables(key)) == {"first", "second"}
        finally:
            await fresh.close()
    finally:
        await scratchpad.close()
