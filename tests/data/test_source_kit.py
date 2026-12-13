"""Every offline source type passes the shipped kit, and the kit catches a broken one."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import threading
from collections.abc import Iterator, Mapping
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from daita import Agent, AgentConfig, FolderSource, HttpSource, SQLiteSource
from daita.catalog.models import CatalogEntry
from daita.security import EmptySecretProvider
from daita.sources import (
    SourceOperation,
    SourceRequirements,
    SourceType,
    SourceTypeRegistry,
)
from daita.sources.testing import (
    STANDARD_MEMORY_TABLES,
    MemorySource,
    MemoryTabularBackend,
    ProbeMutation,
    SourceFixture,
    assert_source_type,
    memory_fixture,
    memory_source_type,
    seed_folder,
    seed_sqlite,
)
from daita.sources.types.http.http import FetchRequest
from tests.support.workspace import workspace_for

pytestmark = pytest.mark.contract


def _sqlite_run(database: Path, *statements: str):
    async def apply() -> None:
        with sqlite3.connect(database) as connection:
            for statement in statements:
                connection.execute(statement)
        connection.close()

    return apply


async def _sqlite(directory: Path) -> SourceFixture:
    database = seed_sqlite(directory / "shop.sqlite")
    main = frozenset({"main"})
    return SourceFixture(
        SQLiteSource(database, name="Shop"),
        EmptySecretProvider(),
        {"customers": "main.customers", "orders": "main.orders"},
        mutations=(
            ProbeMutation(
                "rows written",
                _sqlite_run(database, "INSERT INTO orders VALUES (9, 1, 1.0)"),
            ),
            ProbeMutation(
                "table added", _sqlite_run(database, "CREATE TABLE extra (x INT)"), main
            ),
            ProbeMutation(
                "column added",
                _sqlite_run(database, "ALTER TABLE extra ADD COLUMN y TEXT"),
                main,
            ),
        ),
    )


def _folder_scope(entry: CatalogEntry) -> str:
    del entry
    return "."


def _file_added(folder: Path):
    async def apply() -> None:
        (folder / "returns.csv").write_text("id,order_id\n1,3\n", encoding="utf-8")

    return apply


async def _folder(directory: Path) -> SourceFixture:
    folder = seed_folder(directory / "files")
    return SourceFixture(
        FolderSource(folder, name="Files"),
        EmptySecretProvider(),
        {"customers": "customers.csv", "orders": "orders.csv"},
        relational=False,
        mutations=(ProbeMutation("file added", _file_added(folder), frozenset({"."})),),
        probe_scope=_folder_scope,
    )


@pytest.fixture
def api() -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            del args

        def do_GET(self) -> None:
            body = b"id,amount\n1,10\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/csv")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/api"
    finally:
        server.shutdown()
        server.server_close()


def _fetch_refunds(agent_id: str, source_id: str) -> FetchRequest:
    return FetchRequest(
        agent_id=agent_id,
        run_id="contract-run",
        source_id=source_id,
        path="/refunds.csv",
    )


async def test_sqlite_passes_the_source_kit() -> None:
    await assert_source_type(SourceTypeRegistry().require("sqlite"), _sqlite)


async def test_folder_passes_the_source_kit() -> None:
    await assert_source_type(SourceTypeRegistry().require("folder"), _folder)


async def test_http_passes_the_source_kit(api: str) -> None:
    async def http(directory: Path) -> SourceFixture:
        folder = seed_folder(directory / "responses")
        return SourceFixture(
            HttpSource(api, folder, name="Refunds API"),
            EmptySecretProvider(),
            {"customers": "customers.csv", "orders": "orders.csv"},
            relational=False,
            mutations=(
                ProbeMutation("file added", _file_added(folder), frozenset({"."})),
            ),
            probe_scope=_folder_scope,
            fetch=_fetch_refunds,
        )

    await assert_source_type(SourceTypeRegistry().require("http"), http)


async def test_the_in_memory_type_passes_the_source_kit() -> None:
    await assert_source_type(memory_source_type(), memory_fixture)


class _IgnoresFilters(MemoryTabularBackend):
    async def read_tabular(self, request):
        from dataclasses import replace

        return await super().read_tabular(replace(request, filters=()))


async def test_the_kit_fails_a_type_whose_reads_ignore_their_filters() -> None:
    honest = memory_source_type()

    def backends(context: object) -> Mapping[SourceOperation, object]:
        del context
        return {SourceOperation.TABULAR_READ: _IgnoresFilters(STANDARD_MEMORY_TABLES)}

    broken = SourceType(
        adapter_id=honest.adapter_id,
        label=honest.label,
        from_registration=honest.from_registration,
        operations=honest.operations,
        create_backends=backends,  # type: ignore[arg-type]
    )
    with pytest.raises(AssertionError):
        await assert_source_type(broken, memory_fixture)


async def test_the_kit_fails_a_form_whose_prefill_connects_another_source() -> None:
    honest = memory_source_type()
    assert honest.connect is not None
    broken = replace(
        honest,
        connect=replace(
            honest.connect, from_configuration=lambda configuration: {"name": "other"}
        ),
    )
    with pytest.raises(AssertionError):
        await assert_source_type(broken, memory_fixture)


async def test_the_kit_fails_a_type_whose_driver_is_missing() -> None:
    missing = replace(
        memory_source_type(),
        requires=SourceRequirements(("daita_missing_driver",), "daita-agents[missing]"),
    )
    with pytest.raises(AssertionError) as raised:
        await assert_source_type(missing, memory_fixture)
    # The failure names what installs the driver.
    assert "daita-agents[missing]" in str(raised.value)


def test_a_missing_extra_names_the_install_command_for_this_installation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from daita import _installation

    requirements = SourceRequirements(("daita_missing_driver",), "daita-agents[mysql]")
    assert requirements.missing() == ("daita_missing_driver",)
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    assert "pip install 'daita-agents[mysql]'" in requirements.install_hint()
    (tmp_path / "pipx_metadata.json").write_text("{}", encoding="utf-8")
    assert "pipx runpip daita-agents install" in requirements.install_hint()
    monkeypatch.setattr(_installation, "_is_trusted_managed_runtime", lambda: True)
    assert requirements.install_hint() == _installation.MANAGED_REPAIR_GUIDANCE


async def test_a_backend_without_its_operations_methods_is_refused_at_composition(
    tmp_path: Path,
) -> None:
    honest = memory_source_type()
    wrong = SourceType(
        adapter_id=honest.adapter_id,
        label=honest.label,
        from_registration=honest.from_registration,
        operations=honest.operations,
        create_backends=lambda context: {SourceOperation.TABULAR_READ: object()},  # type: ignore[dict-item]
    )
    with pytest.raises(TypeError):
        agent = await Agent.create(
            "wrong-backend",
            root=tmp_path,
            config=AgentConfig(source_types=(wrong,)),
            workspace=workspace_for(tmp_path),
        )
        await agent.attach(MemorySource("Regions"))
        await agent.close()


def test_importing_the_kit_loads_no_driver_and_contacts_nothing() -> None:
    probe = (
        "import sys, daita.sources.testing; "
        "print(sorted(m for m in ('asyncpg', 'duckdb', 'httpx') if m in sys.modules))"
    )
    loaded = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert loaded.stdout.strip() == "[]"
