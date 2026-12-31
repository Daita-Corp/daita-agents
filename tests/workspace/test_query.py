"""Phase 4 contracts for bounded structured local-file queries."""

from __future__ import annotations

import asyncio
import builtins
import json
import multiprocessing
import os
import subprocess
import sys
import time
from collections.abc import Mapping
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, cast

import pytest

from daita import Agent, LocalFileAccess, LocalWorkspace
from daita._json import FrozenJsonObject, thaw_json
from daita.adapters import local_file_query as query_module
from daita.adapters.local_file_query import (
    LocalFileQueryBackend,
    LocalFileQueryError,
    LocalFileQueryLimits,
    QueryRelation,
)
from daita.adapters.local_workspace import (
    LocalWorkspaceBackend,
    LocalWorkspaceError,
    LocalWorkspaceLimits,
)
from daita.domains.data import PATH_QUERY_CAPABILITY_ID, PATH_QUERY_EXECUTOR_ID
from daita.domains.data.sql import (
    DuckDBReadValidationError,
    validate_duckdb_read,
)
from daita.domains.data.sql.duckdb_read import equality_joins
from daita.llm.models import (
    FinishReason,
    MessageRole,
    ModelProfile,
    ModelResponse,
    ToolCall,
    ToolResultBlock,
)
from daita.llm.providers.mock import MockModelProvider


def _call(call_id: str, name: str, arguments: dict[str, object]) -> ModelResponse:
    return ModelResponse(
        finish_reason=FinishReason.TOOL_CALLS,
        tool_calls=(ToolCall(id=call_id, name=name, arguments=arguments),),
    )


def _stop(text: str = "done") -> ModelResponse:
    return ModelResponse(finish_reason=FinishReason.STOP, text=text)


def _profile(provider: MockModelProvider) -> ModelProfile:
    return ModelProfile(
        id=provider.provider_id,
        context_window_tokens=64_000,
        max_output_tokens=2_000,
        supports_tools=True,
        supports_parallel_tools=True,
    )


async def _backend(
    tmp_path: Path,
    *,
    workspace_limits: LocalWorkspaceLimits | None = None,
    query_limits: LocalFileQueryLimits | None = None,
) -> tuple[LocalWorkspaceBackend, Path, Path]:
    workspace = tmp_path / "workspace"
    state = tmp_path / "state"
    home = state / "agent"
    workspace.mkdir(parents=True)
    home.mkdir(parents=True)
    backend = await LocalWorkspaceBackend.open(
        LocalWorkspace(workspace),
        agent_root=state,
        agent_home=home,
        limits=workspace_limits,
        query_limits=query_limits,
    )
    return backend, workspace, home


async def _query(
    backend: LocalWorkspaceBackend,
    pattern: str,
    sql: str = (
        "SELECT region, SUM(amount) AS total FROM data "
        "GROUP BY region ORDER BY region"
    ),
):
    validated = validate_duckdb_read(sql)
    return await backend.query(
        run_id="phase4-query",
        path_pattern=pattern,
        canonical_sql=validated.canonical_sql,
        sql_fingerprint=validated.sql_fingerprint,
    )


def _frozen_objects(value: object) -> tuple[FrozenJsonObject, ...]:
    assert isinstance(value, tuple)
    assert all(isinstance(item, FrozenJsonObject) for item in value)
    return cast(tuple[FrozenJsonObject, ...], value)


@pytest.mark.parametrize(
    ("sql", "accepted"),
    (
        ("SELECT region, SUM(amount) FROM data GROUP BY region", True),
        ("SELECT * FROM data WHERE amount > 10 ORDER BY amount LIMIT 5", True),
        (
            "SELECT * FROM data WHERE amount > 1 AND (region = 'n' OR region = 's')",
            True,
        ),
        (
            "WITH filtered AS (SELECT * FROM data WHERE amount > 0) SELECT COUNT(*) FROM filtered",
            True,
        ),
        ("SELECT AVG(amount) FROM (SELECT amount FROM data) AS selected", True),
        (
            "SELECT CASE WHEN amount > 1 THEN 'big' ELSE 'small' END AS size, "
            "TRY_CAST(amount AS INTEGER), DATE_TRUNC('month', day), "
            "STRFTIME(day, '%Y') FROM data",
            True,
        ),
        ("ATTACH '/tmp/evil.db' AS evil", False),
        ("COPY data TO '/tmp/evil.csv'", False),
        ("EXPORT DATABASE '/tmp/evil'", False),
        ("IMPORT DATABASE '/tmp/evil'", False),
        ("PRAGMA version", False),
        ("INSTALL httpfs", False),
        ("LOAD httpfs", False),
        ("CREATE TABLE evil AS SELECT * FROM data", False),
        ("CREATE PERSISTENT SECRET x (TYPE s3, KEY_ID 'x')", False),
        ("INSERT INTO data VALUES (1)", False),
        ("UPDATE data SET amount = 0", False),
        ("DELETE FROM data", False),
        ("SET enable_external_access = true", False),
        ("SELECT * FROM data; SELECT 1", False),
        ("SELECT * FROM other", False),
        ("SELECT * FROM main.data", False),
        ("SELECT * FROM data a JOIN data b USING (id)", True),
        ("SELECT * FROM read_csv('/etc/hosts')", False),
        ("SELECT * FROM read_json('https://example.test/a.json')", False),
        ("SELECT * FROM parquet_scan('/tmp/a.parquet')", False),
        ("SELECT * FROM glob('/tmp/*')", False),
        ("SELECT * FROM range(10)", False),
        ("SELECT * FROM query_table('data')", False),
        ("SELECT * FROM data JOIN (VALUES (1)) v(x) ON true", False),
        ("SELECT * FROM data JOIN (SELECT 1) v ON true", False),
        ("SELECT * FROM data UNION ALL SELECT * FROM data", True),
        ("SELECT region FROM data EXCEPT SELECT region FROM data", False),
        ("SELECT * FROM data UNION ALL SELECT * FROM read_csv('/etc/hosts')", False),
        ("SELECT * FROM data UNION ALL SELECT 1", False),
        ("SELECT * FROM data WHERE region = 'https://example.test'", False),
        ("SELECT * FROM data WHERE region = '/etc/passwd'", False),
        ("SELECT 1", False),
    ),
)
def test_duckdb_sql_validator_accepts_only_one_canonical_data_read(
    sql: str, accepted: bool
) -> None:
    if accepted:
        result = validate_duckdb_read(sql)
        assert result.canonical_sql
        assert result.sql_fingerprint.startswith("sha256:")
        assert validate_duckdb_read(result.canonical_sql) == result
    else:
        with pytest.raises(DuckDBReadValidationError):
            validate_duckdb_read(sql)


def test_a_refused_function_is_named_as_duckdb_spells_it() -> None:
    with pytest.raises(DuckDBReadValidationError) as refused:
        validate_duckdb_read("SELECT max(id), starts_with(region, 'n') FROM data")
    assert refused.value.reason == "function_forbidden"
    assert "STARTS_WITH" in refused.value.message
    assert "MAX" not in refused.value.message


def test_production_query_limits_lock_the_selected_buffer_and_product_bounds() -> None:
    limits = LocalFileQueryLimits()
    assert limits.duckdb_memory_bytes == 256 * 1_024 * 1_024
    assert limits.max_query_seconds == 30.0
    assert limits.max_result_rows == 100
    assert limits.max_result_bytes == 48 * 1_024
    assert limits.max_spill_bytes == 2 * 1_024 * 1_024 * 1_024
    assert limits.max_worker_rss_bytes == 1_536 * 1_024 * 1_024
    assert limits.duckdb_threads == 2


async def test_exact_manifest_is_descriptor_bound_complete_and_bounded(
    tmp_path: Path,
) -> None:
    backend, workspace, _home = await _backend(tmp_path)
    parts = workspace / "parts"
    parts.mkdir()
    for index in range(300):
        (parts / f"orders-{index:03d}.csv").write_text(
            f"id,region,amount\n{index},north,{index}.5\n", encoding="utf-8"
        )
    try:
        manifest = await backend.bind_query_manifest(
            run_id="manifest", path_pattern="parts/orders-*.csv"
        )
        try:
            assert len(manifest.bindings) == 300
            assert manifest.input_bytes == sum(
                item.size_bytes for item in manifest.bindings
            )
            assert manifest.encoded_bytes <= 256 * 1_024
            assert len({item.relative_path for item in manifest.bindings}) == 300
            assert all(item.descriptor >= 0 for item in manifest.bindings)
            assert all(
                item.physical_revision.startswith("sha256:")
                for item in manifest.bindings
            )
            assert str(workspace) not in canonical_manifest(manifest)
            manifest.revalidate()
            validated = validate_duckdb_read("SELECT COUNT(*) AS rows FROM data")
            request = query_module._request_mapping(
                manifest,
                validated.canonical_sql,
                validated.sql_fingerprint,
                LocalFileQueryLimits(),
            )
            assert (
                query_module._validate_request(
                    json.dumps(request, separators=(",", ":")).encode("utf-8")
                )["manifest_sha256"]
                == manifest.manifest_sha256
            )
            request["manifest_sha256"] = "sha256:" + "0" * 64
            with pytest.raises(RuntimeError):
                query_module._validate_request(
                    json.dumps(request, separators=(",", ":")).encode("utf-8")
                )
        finally:
            manifest.close()
    finally:
        await backend.close()


def canonical_manifest(manifest) -> str:
    return json.dumps(manifest.provenance_mapping(), default=list, sort_keys=True)


async def test_manifest_rejects_empty_mixed_unsupported_symlink_and_bounds(
    tmp_path: Path,
) -> None:
    limits = LocalWorkspaceLimits(
        max_query_files=2,
        max_query_input_bytes=128,
        max_query_manifest_bytes=1_024,
    )
    backend, workspace, _home = await _backend(tmp_path, workspace_limits=limits)
    mixed = workspace / "mixed"
    many = workspace / "many"
    links = workspace / "links"
    mixed.mkdir()
    many.mkdir()
    links.mkdir()
    (mixed / "one.csv").write_text("id\n1\n", encoding="utf-8")
    (mixed / "two.json").write_text('[{"id":2}]', encoding="utf-8")
    for index in range(3):
        (many / f"part-{index}.csv").write_text(f"id\n{index}\n", encoding="utf-8")
    (workspace / "notes.txt").write_text("not structured", encoding="utf-8")
    big = workspace / "big.csv"
    big.write_bytes(b"id\n" + b"1" * 129)
    long = workspace / "long"
    long.mkdir()
    for index in range(2):
        (long / (f"part-{index}-" + "x" * 180 + ".csv")).write_text(
            "id\n1\n", encoding="utf-8"
        )
    (links / "target.csv").write_text("id\n1\n", encoding="utf-8")
    (links / "link.csv").symlink_to(links / "target.csv")
    try:
        cases = (
            ("missing-*.csv", "file_pattern_empty"),
            ("mixed/*", "format_unsupported"),
            ("notes.txt", "format_unsupported"),
            ("links/link.csv", "symlink_not_allowed"),
            ("many/*.csv", "file_pattern_too_broad"),
            ("big.csv", "file_pattern_too_broad"),
            ("long/*.csv", "file_pattern_too_broad"),
        )
        for pattern, code in cases:
            with pytest.raises(LocalWorkspaceError) as failure:
                await backend.bind_query_manifest(
                    run_id="manifest-failure", path_pattern=pattern
                )
            assert failure.value.code == code
        with pytest.raises(LocalWorkspaceError) as absolute:
            await backend.bind_query_manifest(
                run_id="manifest-failure", path_pattern="/etc/*.csv"
            )
        assert absolute.value.code == "path_invalid"
    finally:
        await backend.close()


async def test_manifest_revision_drift_fails_before_query_execution(
    tmp_path: Path,
) -> None:
    backend, workspace, _home = await _backend(tmp_path)
    target = workspace / "orders.csv"
    target.write_text("id\n1\n", encoding="utf-8")
    manifest = await backend.bind_query_manifest(
        run_id="revision-drift", path_pattern="orders.csv"
    )
    try:
        target.write_text("id\n1\n2\n", encoding="utf-8")
        with pytest.raises(LocalWorkspaceError) as failure:
            manifest.revalidate()
        assert failure.value.code == "file_changed"
    finally:
        manifest.close()
        await backend.close()


async def test_csv_tsv_json_ndjson_and_parquet_aggregate_in_private_workers(
    tmp_path: Path,
) -> None:
    import duckdb

    backend, workspace, _home = await _backend(tmp_path)
    fixtures = {
        "csv": "region,amount\nnorth,10\nsouth,20\n",
        "tsv": "region\tamount\nnorth\t10\nsouth\t20\n",
        "json": '[{"region":"north","amount":10},{"region":"south","amount":20}]',
        "ndjson": (
            '{"region":"north","amount":10}\n' '{"region":"south","amount":20}\n'
        ),
    }
    for suffix, content in fixtures.items():
        (workspace / f"orders.{suffix}").write_text(content, encoding="utf-8")
    parquet = workspace / "orders.parquet"
    generator = duckdb.connect(":memory:")
    try:
        generator.execute(
            "COPY (SELECT * FROM VALUES ('north', 10), ('south', 20) "
            "orders(region, amount)) TO ? (FORMAT PARQUET)",
            [str(parquet)],
        )
    finally:
        generator.close()
    try:
        for suffix in ("csv", "tsv", "json", "ndjson", "parquet"):
            result = await _query(backend, f"orders.{suffix}")
            rows = result.data["rows"]
            assert isinstance(rows, tuple)
            regions: list[object] = []
            totals: list[object] = []
            for row in rows:
                assert isinstance(row, FrozenJsonObject)
                regions.append(row["region"])
                totals.append(row["total"])
            assert regions == ["north", "south"]
            assert totals == [10, 20]
            assert result.data["input_file_count"] == 1
            assert result.data["truncated"] is False
            provenance = result.sensitivity_provenance
            assert provenance["authority"] == "local_workspace_binding"
            bindings = provenance["bindings"]
            assert isinstance(bindings, tuple)
            assert len(bindings) == 1
    finally:
        await backend.close()


async def test_computer_query_reads_an_absolute_dataset_outside_the_working_directory(
    tmp_path: Path,
) -> None:
    working = tmp_path / "project"
    user_home = tmp_path / "home"
    documents = user_home / "Documents"
    downloads = user_home / "Downloads"
    state = user_home / ".daita"
    agent_home = state / "agent"
    for directory in (working, documents, downloads, agent_home):
        directory.mkdir(parents=True)
    dataset = documents / "sales.csv"
    dataset.write_text("region,amount\nnorth,7\nsouth,11\nnorth,5\n", encoding="utf-8")
    downloaded = downloads / "sales.csv"
    downloaded.write_text("region,amount\nnorth,2\nsouth,4\n", encoding="utf-8")
    backend = await LocalWorkspaceBackend.open(
        LocalWorkspace(working, access=LocalFileAccess.COMPUTER),
        agent_root=state,
        agent_home=agent_home,
        user_home=user_home,
    )
    try:
        result = await _query(backend, str(dataset))
        rows = tuple(dict(row) for row in _frozen_objects(result.data["rows"]))
        assert rows == (
            {"region": "north", "total": 12},
            {"region": "south", "total": 11},
        )
        bindings = tuple(
            dict(item) for item in _frozen_objects(result.data["input_bindings"])
        )
        assert bindings == (
            {
                "path": "Documents/sales.csv",
                "qualified_path": str(dataset),
                "physical_revision": bindings[0]["physical_revision"],
            },
        )
        comparison = await _query(backend, "~/Downloads/sales.csv")
        assert tuple(dict(row) for row in _frozen_objects(comparison.data["rows"])) == (
            {"region": "north", "total": 2},
            {"region": "south", "total": 4},
        )
        assert comparison.data["path_pattern"] == str(downloaded)
    finally:
        await backend.close()


async def test_incompatible_partition_schema_is_rejected_and_scratch_is_cleaned(
    tmp_path: Path,
) -> None:
    backend, workspace, home = await _backend(tmp_path)
    (workspace / "one.csv").write_text("id,amount\n1,2\n", encoding="utf-8")
    (workspace / "two.csv").write_text("id,amount,extra\n2,3,x\n", encoding="utf-8")
    try:
        with pytest.raises(LocalFileQueryError) as failure:
            await _query(backend, "*.csv", "SELECT COUNT(*) AS rows FROM data")
        assert failure.value.code == "folder_query_invalid"
        scratch = home / "file-query-scratch"
        assert not scratch.exists() or not tuple(scratch.iterdir())
    finally:
        await backend.close()


async def test_malformed_csv_json_and_parquet_fail_as_bounded_results(
    tmp_path: Path,
) -> None:
    backend, workspace, home = await _backend(tmp_path)
    (workspace / "broken.csv").write_bytes(b"value\n\xff\xfe\n")
    (workspace / "broken.json").write_text('[{"value": 1}', encoding="utf-8")
    (workspace / "broken.parquet").write_bytes(b"not-a-parquet-file")
    try:
        for name in ("broken.csv", "broken.json", "broken.parquet"):
            with pytest.raises(LocalFileQueryError) as failure:
                await _query(backend, name, "SELECT COUNT(*) AS rows FROM data")
            assert failure.value.code == "folder_query_invalid"
            assert str(workspace) not in failure.value.message
        scratch = home / "file-query-scratch"
        assert not scratch.exists() or not tuple(scratch.iterdir())
    finally:
        await backend.close()


async def test_result_row_byte_and_column_bounds_are_enforced(tmp_path: Path) -> None:
    backend, workspace, _home = await _backend(tmp_path)
    rows = "id,payload\n" + "".join(f"{index},{'x' * 800}\n" for index in range(150))
    (workspace / "rows.csv").write_text(rows, encoding="utf-8")
    wide_columns = [f"column_{index}" for index in range(129)]
    (workspace / "wide.csv").write_text(
        ",".join(wide_columns) + "\n" + ",".join("1" for _ in wide_columns) + "\n",
        encoding="utf-8",
    )
    try:
        limited = await _query(
            backend,
            "rows.csv",
            "SELECT id, payload FROM data ORDER BY id",
        )
        assert limited.data["truncated"] is True
        truncation_reasons = limited.data["truncation_reasons"]
        returned_rows = limited.data["returned_rows"]
        utf8_bytes = limited.data["utf8_bytes"]
        assert isinstance(truncation_reasons, tuple)
        assert isinstance(returned_rows, int)
        assert isinstance(utf8_bytes, int)
        assert "byte_limit" in truncation_reasons
        assert returned_rows < 100
        assert utf8_bytes <= 48 * 1_024
        with pytest.raises(LocalFileQueryError) as columns:
            await _query(backend, "wide.csv", "SELECT * FROM data")
        assert columns.value.code == "folder_query_limited"
    finally:
        await backend.close()


def test_security_profile_is_ordered_locked_local_only_and_httpfs_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import duckdb

    allowed = tmp_path / "allowed.csv"
    blocked = tmp_path / "blocked.csv"
    scratch = tmp_path / "scratch"
    allowed.write_text("value\n1\n", encoding="utf-8")
    blocked.write_text("value\n2\n", encoding="utf-8")
    scratch.mkdir()
    descriptor = os.open(allowed, os.O_RDONLY)
    path = f"/dev/fd/{descriptor}"
    request = {
        "threads": 2,
        "memory_bytes": 256 * 1_024 * 1_024,
        "spill_bytes": 2 * 1_024 * 1_024 * 1_024,
    }
    observed_order: list[str] = []
    original = query_module._set

    def record(connection, name: str, value: str) -> None:
        observed_order.append(name)
        original(connection, name, value)

    monkeypatch.setattr(query_module, "_set", record)
    connection = duckdb.connect(":memory:")
    try:
        query_module._apply_security_profile(connection, (path,), scratch, request)
        assert observed_order.index("allowed_paths") < observed_order.index("threads")
        assert observed_order.index("allowed_directories") < observed_order.index(
            "memory_limit"
        )
        assert observed_order.index("allow_persistent_secrets") < observed_order.index(
            "enable_external_access"
        )
        assert observed_order[-2:] == ["allowed_configs", "lock_configuration"]
        observed_paths = connection.execute(
            "SELECT current_setting('allowed_paths')"
        ).fetchone()
        assert observed_paths is not None
        assert isinstance(observed_paths[0], list)
        assert len(observed_paths[0]) == 1
        assert query_module._allowed_path_matches_descriptor(observed_paths[0][0], path)
        assert query_module._allowed_path_matches_descriptor(str(allowed), path)
        assert not query_module._allowed_path_matches_descriptor(str(blocked), path)
        assert connection.execute("SELECT * FROM read_csv(?)", [path]).fetchall() == [
            (1,)
        ]
        prohibited: tuple[tuple[str, list[str]], ...] = (
            ("SELECT * FROM read_csv(?)", [str(blocked)]),
            ("SELECT * FROM read_text('/etc/hosts')", []),
            ("SELECT * FROM read_csv('https://example.test/a.csv')", []),
            ("INSTALL httpfs", []),
            ("LOAD httpfs", []),
            (
                "CREATE PERSISTENT SECRET phase4 (TYPE HTTP, BEARER_TOKEN 'x')",
                [],
            ),
            ("SET enable_external_access = true", []),
            ("SET lock_configuration = false", []),
        )
        for sql, parameters in prohibited:
            with pytest.raises(duckdb.Error):
                connection.execute(sql, parameters).fetchall()
    finally:
        connection.close()
        os.close(descriptor)


def test_security_profile_rejects_any_extra_retained_allowed_path(
    tmp_path: Path,
) -> None:
    import duckdb

    allowed = tmp_path / "allowed.csv"
    extra = tmp_path / "extra.csv"
    scratch = tmp_path / "scratch"
    allowed.write_text("value\n1\n", encoding="utf-8")
    extra.write_text("value\n2\n", encoding="utf-8")
    scratch.mkdir()
    descriptor = os.open(allowed, os.O_RDONLY)
    path = f"/dev/fd/{descriptor}"
    connection = duckdb.connect(":memory:")

    class ExtraAllowedPathCursor:
        def __init__(self, row: tuple[object, ...]) -> None:
            self._row = row

        def fetchone(self) -> tuple[object, ...]:
            return self._row

    class ExtraAllowedPathConnection:
        def __init__(self) -> None:
            self._allowed_path_reads = 0

        def execute(self, sql: str, parameters: list[object] | None = None) -> object:
            cursor = (
                connection.execute(sql)
                if parameters is None
                else connection.execute(sql, parameters)
            )
            if sql == "SELECT current_setting('allowed_paths')":
                self._allowed_path_reads += 1
                if self._allowed_path_reads == 1:
                    return cursor
                observed = cursor.fetchone()
                assert observed is not None
                assert isinstance(observed[0], list)
                return ExtraAllowedPathCursor(([*observed[0], str(extra)],))
            return cursor

    request = {
        "threads": 2,
        "memory_bytes": 256 * 1_024 * 1_024,
        "spill_bytes": 2 * 1_024 * 1_024 * 1_024,
    }
    try:
        with pytest.raises(query_module._WorkerFailure) as failure:
            query_module._apply_security_profile(
                ExtraAllowedPathConnection(), (path,), scratch, request
            )
        assert failure.value.code == "dependency_unavailable"
    finally:
        connection.close()
        os.close(descriptor)


def test_worker_pipe_connection_reset_is_a_closed_stream() -> None:
    class ResetConnection:
        def poll(self, _timeout: float) -> bool:
            return True

        def recv_bytes(self, *, maxlength: int) -> bytes:
            del maxlength
            raise ConnectionResetError

    final: dict[str, object] = {
        "kind": "final",
        "status": "success",
        "data": {},
    }
    received: dict[str, object] = {"final": final}
    connection = cast(Connection, ResetConnection())
    query_module._receive_messages(connection, received, LocalFileQueryLimits())
    assert received["final"] is final


async def test_concurrent_queries_wait_for_the_worker_instead_of_failing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, workspace, _home = await _backend(tmp_path)
    (workspace / "orders.csv").write_text("region,amount\nnorth,1\n", encoding="utf-8")
    running: list[int] = []
    peak: list[int] = []
    worker = query_module._run_private_worker

    def slow_worker(*args: object) -> object:
        running.append(1)
        peak.append(len(running))
        try:
            time.sleep(0.2)
            return worker(*args)  # type: ignore[arg-type]
        finally:
            running.pop()

    monkeypatch.setattr(query_module, "_run_private_worker", slow_worker)
    try:
        first, second = await asyncio.gather(
            _query(backend, "orders.csv"), _query(backend, "orders.csv")
        )
    finally:
        await backend.close()

    assert first.data["rows"] == second.data["rows"]
    assert max(peak) == 1


@pytest.mark.parametrize(
    ("observer_name", "limit_name", "detail_name"),
    (
        ("_process_rss_bytes", "max_worker_rss_bytes", "rss_limit_bytes"),
        ("_directory_bytes", "max_spill_bytes", "spill_limit_bytes"),
    ),
)
async def test_rss_and_spill_overruns_reap_worker_clean_scratch_and_allow_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    observer_name: str,
    limit_name: str,
    detail_name: str,
) -> None:
    limits = LocalFileQueryLimits()
    backend, workspace, home = await _backend(tmp_path, query_limits=limits)
    (workspace / "orders.csv").write_text("region,amount\nnorth,1\n", encoding="utf-8")
    before = {child.pid for child in multiprocessing.active_children()}
    limit = getattr(limits, limit_name)
    try:
        with monkeypatch.context() as overrun:
            overrun.setattr(query_module, observer_name, lambda _value: limit + 1)
            with pytest.raises(LocalFileQueryError) as failure:
                await _query(backend, "orders.csv")
        assert failure.value.code == "folder_query_limited"
        assert failure.value.details[detail_name] == limit
        scratch = home / "file-query-scratch"
        assert not scratch.exists() or not tuple(scratch.iterdir())
        assert {child.pid for child in multiprocessing.active_children()} <= before

        recovered = await _query(backend, "orders.csv")
        recovered_rows = recovered.data["rows"]
        assert isinstance(recovered_rows, tuple)
        assert len(recovered_rows) == 1
        recovered_row = recovered_rows[0]
        assert isinstance(recovered_row, FrozenJsonObject)
        assert recovered_row["region"] == "north"
        assert recovered_row["total"] == 1
    finally:
        await backend.close()
    assert {child.pid for child in multiprocessing.active_children()} <= before


async def test_a_query_that_runs_out_of_memory_says_so(tmp_path: Path) -> None:
    limits = LocalFileQueryLimits(duckdb_memory_bytes=64 * 1_024 * 1_024)
    backend, workspace, _ = await _backend(tmp_path, query_limits=limits)
    (workspace / "notes.csv").write_text(
        "id,note\n" + "".join(f"{n},{'x' * 1_000}\n" for n in range(2_000)),
        encoding="utf-8",
    )
    try:
        with pytest.raises(LocalFileQueryError) as failure:
            # One window over 4 GB of text.
            await _query(
                backend,
                "notes.csv",
                "SELECT max(n) AS n FROM (SELECT first_value(a.note) OVER ("
                "PARTITION BY a.id - a.id ORDER BY b.id) AS n FROM data a, data b)",
            )
        assert failure.value.code == "folder_query_out_of_memory"
        assert failure.value.details["memory_limit_bytes"] == limits.duckdb_memory_bytes
    finally:
        await backend.close()


# Far longer than either case allows, on any machine.
_SLOW_SQL = (
    "SELECT count(*) FROM data a, data b, data c "
    "WHERE a.amount + b.amount + c.amount > 0"
)


async def test_timeout_and_cancellation_terminate_workers_and_remove_scratch(
    tmp_path: Path,
) -> None:
    timeout_limits = LocalFileQueryLimits(max_query_seconds=0.01)
    backend, workspace, home = await _backend(
        tmp_path / "timeout", query_limits=timeout_limits
    )
    # The query's time starts once the worker is ready, so it must be slow itself.
    (workspace / "orders.csv").write_text(
        "region,amount\n" + "north,1\n" * 2_000, encoding="utf-8"
    )
    before = {child.pid for child in multiprocessing.active_children()}
    try:
        with pytest.raises(LocalFileQueryError) as timeout:
            await _query(backend, "orders.csv", _SLOW_SQL)
        assert timeout.value.code == "folder_query_timeout"
        scratch = home / "file-query-scratch"
        assert not scratch.exists() or not tuple(scratch.iterdir())
    finally:
        await backend.close()

    cancelled_backend, cancelled_workspace, cancelled_home = await _backend(
        tmp_path / "cancelled"
    )
    # Cancel a query that can't finish first, however slowly the worker starts.
    (cancelled_workspace / "orders.csv").write_text(
        "region,amount\n" + "north,1\n" * 2_000, encoding="utf-8"
    )
    task = asyncio.create_task(_query(cancelled_backend, "orders.csv", _SLOW_SQL))
    await asyncio.sleep(0.01)
    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await task
        scratch = cancelled_home / "file-query-scratch"
        assert not scratch.exists() or not tuple(scratch.iterdir())
    finally:
        await cancelled_backend.close()
    assert {child.pid for child in multiprocessing.active_children()} <= before


def test_duckdb_is_lazy_and_missing_dependency_has_repair_guidance(
    tmp_path: Path,
) -> None:
    script = """
import asyncio, sys
from pathlib import Path
from daita.hosting.embedded import EmbeddedAgent
readers = ('duckdb', 'openpyxl', 'pypdf', 'defusedxml')
assert not set(readers) & set(sys.modules)
async def check():
    root = Path(sys.argv[1])
    agent = await EmbeddedAgent.create('hosted-lazy', hosted=True, root=root)
    try:
        assert not set(readers) & set(sys.modules)
        assert 'data.query_files' not in agent._capabilities._capabilities
    finally:
        await agent.close()
asyncio.run(check())
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "hosted")],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr

    original_import = builtins.__import__

    def unavailable(name: str, *args, **kwargs):
        if name == "duckdb":
            raise ImportError("injected missing DuckDB")
        return original_import(name, *args, **kwargs)

    try:
        builtins.__import__ = unavailable
        with pytest.raises(ImportError, match="pipx reinstall daita-agents"):
            query_module._load_duckdb()
    finally:
        builtins.__import__ = original_import


async def test_public_agent_queries_folder_files_through_data_query_route(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "orders.csv").write_text(
        "region,amount\nnorth,10\nsouth,20\nnorth,5\n", encoding="utf-8"
    )
    provider = MockModelProvider(
        (
            _call(
                "query",
                "data_query",
                {
                    "source": "Working folder",
                    "path_pattern": "orders.csv",
                    "sql": (
                        "SELECT region, SUM(amount) AS total FROM data "
                        "GROUP BY region ORDER BY region"
                    ),
                },
            ),
            _stop("north totals 15"),
        ),
        provider_id="mock:phase4-public",
    )
    agent = await Agent.create(
        "phase4-public",
        workspace=LocalWorkspace(workspace),
        root=tmp_path / "state",
        model=provider,
        model_profile=_profile(provider),
    )
    try:
        result = await agent.run("Total sales by region in orders.csv")
        assert result.final_text == "north totals 15"
        assert "data_query" in {tool.name for tool in provider.requests[0].tools}
        _view, capability, owner = agent._embedded._capabilities.resolve_tool_owner(
            "data_query"
        )
        assert owner == "data"
        routed = agent._embedded._capabilities.call_capability(
            "data_query", {"source": "Working folder", "path_pattern": "x", "sql": "x"}
        )
        assert routed.id == PATH_QUERY_CAPABILITY_ID
        assert routed.executor_id == PATH_QUERY_EXECUTOR_ID
        transcript = await agent.transcript(result.run_id)
        query_result = next(
            block
            for message in transcript.messages
            if message.role is MessageRole.TOOL
            for block in message.content
            if isinstance(block, ToolResultBlock) and block.call_id == "query"
        )
        assert not query_result.is_error
        data = query_result.output["data"]
        assert isinstance(data, Mapping)
        assert data["input_file_count"] == 1
        assert data["returned_rows"] == 2
        assert query_result.sensitivity_provenance["authority"] == (
            "local_workspace_binding"
        )
        bindings = query_result.sensitivity_provenance["bindings"]
        assert isinstance(bindings, tuple)
        assert len(bindings) == 1
    finally:
        await agent.close()


async def test_invalid_folder_query_sql_fails_before_workspace_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "orders.csv").write_text("id\n1\n", encoding="utf-8")
    provider = MockModelProvider(
        (
            _call(
                "invalid-query",
                "data_query",
                {
                    "source": "Working folder",
                    "path_pattern": "orders.csv",
                    "sql": "SELECT * FROM read_csv('/etc/hosts')",
                },
            ),
            _stop(),
        ),
        provider_id="mock:phase4-invalid-sql",
    )
    agent = await Agent.create(
        "phase4-invalid-sql",
        workspace=LocalWorkspace(workspace),
        root=tmp_path / "state",
        model=provider,
        model_profile=_profile(provider),
    )

    async def unexpected_binding(**_arguments):
        raise AssertionError("invalid SQL reached workspace manifest binding")

    assert agent._embedded._session_folders.current.backend is not None
    monkeypatch.setattr(
        agent._embedded._session_folders.current.backend,
        "bind_query_manifest",
        unexpected_binding,
    )
    try:
        result = await agent.run("Read an arbitrary host file")
        transcript = await agent.transcript(result.run_id)
        rejected = next(
            block
            for message in transcript.messages
            if message.role is MessageRole.TOOL
            for block in message.content
            if isinstance(block, ToolResultBlock) and block.call_id == "invalid-query"
        )
        assert rejected.is_error
        error = rejected.output["error"]
        assert isinstance(error, Mapping)
        assert error["code"] == "folder_query_invalid"
    finally:
        await agent.close()


async def test_hosted_registry_contains_no_folder_query_authority(
    tmp_path: Path,
) -> None:
    from daita.hosting.embedded import EmbeddedAgent

    hosted = await EmbeddedAgent.create("phase4-hosted", hosted=True, root=tmp_path)
    try:
        assert PATH_QUERY_CAPABILITY_ID not in hosted._capabilities._capabilities
        assert PATH_QUERY_EXECUTOR_ID not in hosted._capabilities._executors
    finally:
        await hosted.close()


def _thawed(payload: FrozenJsonObject) -> dict[str, Any]:
    return cast(dict[str, Any], thaw_json(payload))


def _relation_query(
    sql: str, relations: tuple[query_module.QueryRelation, ...]
) -> tuple[str, str]:
    names = tuple(item.name for item in relations)
    checked = validate_duckdb_read(sql, names)
    return checked.canonical_sql, checked.sql_fingerprint


async def test_combined_query_reports_planted_join_mismatches_and_key_types(
    tmp_path: Path,
) -> None:
    backend = LocalFileQueryBackend(scratch_parent=tmp_path / "scratch")
    orders = QueryRelation(
        "orders",
        ("id", "customer_id", "tag"),
        (
            {"id": 1, "customer_id": 1, "tag": "acc-1"},
            {"id": 2, "customer_id": 2, "tag": "ACC-1 "},
            {"id": 3, "customer_id": 99, "tag": "x"},
            {"id": 4, "customer_id": None, "tag": "y"},
        ),
    )
    customers = QueryRelation(
        "customers",
        ("id", "name", "tag"),
        (
            {"id": 1, "name": "a", "tag": "acc-1"},
            {"id": 2, "name": "b", "tag": "acc-2"},
            {"id": 7, "name": "c", "tag": "ACC-1"},
        ),
    )
    sql, fingerprint = _relation_query(
        "SELECT o.id, c.name FROM orders AS o JOIN customers AS c "
        "ON o.customer_id = c.id AND o.tag = c.tag",
        (orders, customers),
    )
    try:
        payload = _thawed(
            await backend.query_relations(
                relations=(orders, customers),
                canonical_sql=sql,
                sql_fingerprint=fingerprint,
            )
        )
    finally:
        await backend.close()

    assert payload["join_checks_status"] == "complete"
    assert payload["join_checks"] == [
        {
            "left": "o.customer_id",
            "right": "c.id",
            "left_type": "BIGINT",
            "right_type": "BIGINT",
            "left_rows": 4,
            "right_rows": 3,
            # 99 and the NULL key have no customer; customer 7 has no order.
            "left_unmatched": 2,
            "right_unmatched": 1,
            "left_near_matches": 0,
            "right_near_matches": 0,
        },
        {
            "left": "o.tag",
            "right": "c.tag",
            "left_type": "VARCHAR",
            "right_type": "VARCHAR",
            "left_rows": 4,
            "right_rows": 3,
            "left_unmatched": 3,
            "right_unmatched": 2,
            # Only 'ACC-1 ' (padded, upper) and 'ACC-1' (upper) differ in format.
            "left_near_matches": 1,
            "right_near_matches": 1,
        },
    ]
    assert len(payload["rows"]) == 1


async def test_combined_query_of_sixteen_relations_without_a_join_has_no_checks(
    tmp_path: Path,
) -> None:
    backend = LocalFileQueryBackend(scratch_parent=tmp_path / "scratch")
    relations = tuple(
        QueryRelation(f"t{index}", ("v",), ({"v": index},)) for index in range(16)
    )
    sql, fingerprint = _relation_query(
        " UNION ALL ".join(f"SELECT v FROM t{index}" for index in range(16)),
        relations,
    )
    try:
        payload = _thawed(
            await backend.query_relations(
                relations=relations, canonical_sql=sql, sql_fingerprint=fingerprint
            )
        )
    finally:
        await backend.close()

    assert payload["join_checks"] == []
    assert payload["join_checks_status"] == "complete"
    assert len(payload["rows"]) == 16


async def test_combined_query_keeps_its_rows_when_a_join_check_cannot_run(
    tmp_path: Path,
) -> None:
    backend = LocalFileQueryBackend(scratch_parent=tmp_path / "scratch")
    left = QueryRelation("a", ("k",), ({"k": "1"}, {"k": "abc"}))
    right = QueryRelation("b", ("id",), ({"id": 1},))
    # The filter keeps the unparseable key away from the query's own cast, which
    # the diagnostic count (it has no WHERE) still has to evaluate.
    sql, fingerprint = _relation_query(
        "SELECT a.k FROM a JOIN b ON CAST(a.k AS BIGINT) = b.id WHERE a.k <> 'abc'",
        (left, right),
    )
    try:
        payload = _thawed(
            await backend.query_relations(
                relations=(left, right), canonical_sql=sql, sql_fingerprint=fingerprint
            )
        )
    finally:
        await backend.close()

    assert len(payload["rows"]) == 1
    assert payload["join_checks_status"] == "partial"
    (check,) = payload["join_checks"]
    assert check["left_unmatched"] is None
    assert check["right_rows"] == 1


def test_join_checks_that_run_out_of_time_report_what_they_could_not_measure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import duckdb

    from daita.domains.data.sql.duckdb_read import EqualityJoin

    class Sent:
        messages: list[bytes] = []

        def send_bytes(self, value: bytes) -> None:
            self.messages.append(value)

    slow = "SELECT count(*) FROM range(100000000000)"
    quick = "SELECT 3"
    joins = (
        EqualityJoin(
            "a.x", "b.y", quick, quick, slow, quick, quick, quick, quick, quick
        ),
        EqualityJoin(
            "a.x", "b.z", quick, quick, quick, quick, quick, quick, quick, quick
        ),
    )
    monkeypatch.setattr(query_module, "_JOIN_CHECK_SECONDS", 0.3)
    sent = Sent()
    connection = duckdb.connect(":memory:")
    started = time.monotonic()
    query_module._send_join_checks(cast(Connection, sent), connection, joins, 1_000_000)

    assert time.monotonic() - started < 5
    message = json.loads(sent.messages[0])
    assert message["status"] == "partial"
    assert message["checks"][0]["left_unmatched"] is None
    assert message["checks"][0]["left_rows"] == 3


async def test_combined_query_result_survives_a_join_check_step_that_never_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(query_module, "_private_worker_entry", _result_then_hang)
    monkeypatch.setattr(query_module, "_JOIN_CHECK_SECONDS", 0.2)
    backend = LocalFileQueryBackend(scratch_parent=tmp_path / "scratch")
    relation = QueryRelation("t", ("v",), ({"v": 1},))
    sql, fingerprint = _relation_query("SELECT v FROM t", (relation,))
    started = time.monotonic()
    try:
        payload = _thawed(
            await backend.query_relations(
                relations=(relation,), canonical_sql=sql, sql_fingerprint=fingerprint
            )
        )
    finally:
        await backend.close()

    assert payload["rows"] == [{"v": 1}]
    assert payload["join_checks_status"] == "unavailable"
    assert payload["join_checks"] == []
    assert time.monotonic() - started < 10


def _result_then_hang(connection: Connection, scratch_text: str) -> None:
    del scratch_text
    connection.recv_bytes()
    connection.send_bytes(
        json.dumps(
            {"kind": "final", "status": "success", "data": {"rows": [{"v": 1}]}}
        ).encode("utf-8")
    )
    time.sleep(60)


_JOIN_COLUMNS = {
    "orders": frozenset({"id", "customer_id", "code"}),
    "customers": frozenset({"cid", "name", "code"}),
}


def _joins(sql: str) -> tuple[object, ...]:
    return equality_joins(
        validate_duckdb_read(sql, ("orders", "customers")).canonical_sql,
        _JOIN_COLUMNS,
    )


@pytest.mark.parametrize(
    ("sql", "labels"),
    (
        (
            "SELECT 1 FROM orders o JOIN customers c ON o.customer_id = c.cid",
            [("o.customer_id", "c.cid")],
        ),
        (
            "SELECT 1 FROM orders JOIN customers ON customer_id = cid",
            [("customer_id", "cid")],
        ),
        (
            "SELECT 1 FROM orders o JOIN customers c USING (code)",
            [("o.code", "c.code")],
        ),
        (
            "SELECT 1 FROM orders o, customers c WHERE o.customer_id = c.cid AND o.id > 1",
            [("o.customer_id", "c.cid")],
        ),
        (
            "WITH big AS (SELECT * FROM orders WHERE id > 1) "
            "SELECT 1 FROM big b JOIN (SELECT cid FROM customers) d ON b.customer_id = d.cid",
            [("b.customer_id", "d.cid")],
        ),
        (
            "SELECT 1 FROM orders o JOIN customers c "
            "ON CAST(o.customer_id AS VARCHAR) = TRIM(c.cid)",
            [("CAST(o.customer_id AS TEXT)", "TRIM(c.cid)")],
        ),
        (
            "SELECT 1 FROM orders o JOIN customers c ON o.customer_id > c.cid "
            "AND (o.id = 1 OR o.code = c.code) AND o.id = o.customer_id "
            "AND o.code = (SELECT max(code) FROM customers)",
            [],
        ),
    ),
)
def test_equality_joins_find_only_plain_column_to_column_equalities(
    sql: str, labels: list[tuple[str, str]]
) -> None:
    assert [(item.left, item.right) for item in _joins(sql)] == labels  # type: ignore[attr-defined]


def test_equality_join_diagnostics_run_and_count_null_keys_as_unmatched() -> None:
    import duckdb

    connection = duckdb.connect(":memory:")
    connection.execute(
        "CREATE TABLE orders AS SELECT * FROM (VALUES (1, 1), (2, NULL), (3, 9)) t(id, customer_id)"
    )
    connection.execute(
        "CREATE TABLE customers AS SELECT * FROM (VALUES (1, 'a'), (5, 'b')) t(cid, name)"
    )
    (join,) = _joins(
        "WITH o2 AS (SELECT * FROM orders) "
        "SELECT 1 FROM o2 o JOIN customers c ON o.customer_id = c.cid"
    )

    def value(sql: str, column: int = 0) -> object:
        return connection.execute(sql).fetchall()[0][column]

    assert value("DESCRIBE " + join.left_key_sql, 1) == "INTEGER"  # type: ignore[attr-defined]
    assert value(join.left_rows_sql) == 3  # type: ignore[attr-defined]
    assert value(join.right_rows_sql) == 2  # type: ignore[attr-defined]
    assert value(join.left_unmatched_sql) == 2  # type: ignore[attr-defined]
    assert value(join.right_unmatched_sql) == 1  # type: ignore[attr-defined]
    assert value(join.left_near_sql) == 0  # type: ignore[attr-defined]
    assert value(join.right_near_sql) == 0  # type: ignore[attr-defined]


def test_near_match_diagnostics_see_case_and_padding_through_alias_cte_and_cast() -> (
    None
):
    import duckdb

    connection = duckdb.connect(":memory:")
    connection.execute(
        "CREATE TABLE orders AS SELECT * FROM (VALUES "
        "(1, 'ACC-1 '), (2, 'acc-1'), (3, 'ACC-2'), (4, NULL)) t(id, code)"
    )
    connection.execute(
        "CREATE TABLE customers AS SELECT * FROM (VALUES "
        "(10, 'acc-1'), (11, 'acc-9')) t(cid, code)"
    )

    def counts(sql: str, columns: dict[str, frozenset[str]]) -> tuple[object, ...]:
        (join,) = equality_joins(
            validate_duckdb_read(sql, ("orders", "customers")).canonical_sql, columns
        )
        return tuple(
            connection.execute(text).fetchall()[0][0]
            for text in (
                join.left_unmatched_sql,
                join.left_near_sql,
                join.right_unmatched_sql,
                join.right_near_sql,
            )
        )

    # 'ACC-1 ' is near the customer's 'acc-1'; 'ACC-2' and NULL are not.
    assert counts(
        "WITH o2 AS (SELECT * FROM orders) "
        "SELECT 1 FROM o2 o JOIN customers c ON o.code = c.code",
        _JOIN_COLUMNS,
    ) == (3, 1, 1, 0)
    assert counts(
        "SELECT 1 FROM orders o JOIN customers c "
        "ON CAST(o.code AS VARCHAR) = CAST(c.code AS VARCHAR)",
        _JOIN_COLUMNS,
    ) == (3, 1, 1, 0)


def test_equality_joins_never_raise_and_are_capped() -> None:
    assert equality_joins("not sql at all (", {}) == ()
    many = " ".join(
        f"JOIN customers c{n} ON o.customer_id = c{n}.cid" for n in range(20)
    )
    assert len(equality_joins(f"SELECT 1 FROM orders o {many}", _JOIN_COLUMNS)) == 16
