"""Outputs by name: file_search and file_read list and read them, data_query and
python_execute take them as inputs, and file_write copies one to disk."""

from __future__ import annotations

import platform
import sqlite3
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

from daita import Agent, LocalFileAccess, LocalWorkspace, SQLiteSource
from daita.artifacts.renderers import XLSX_MEDIA_TYPE
from daita.llm.models import FinishReason, ModelResponse, ToolResultBlock
from tests.artifacts._public_surface_support import _profile, _tool
from tests.support.toolbox_model import ToolboxAwareMockModelProvider


def _stop(text: str = "done") -> ModelResponse:
    return ModelResponse(finish_reason=FinishReason.STOP, text=text)


async def _result(agent: Agent, run_id: str, call_id: str) -> ToolResultBlock:
    return next(
        block
        for message in (await agent.transcript(run_id)).messages
        for block in message.content
        if isinstance(block, ToolResultBlock) and block.call_id == call_id
    )


def _data(block: ToolResultBlock) -> Mapping[str, object]:
    assert block.is_error is False, block.output
    data = block.output["data"]
    assert isinstance(data, Mapping)
    return data


def _error_code(block: ToolResultBlock) -> object:
    assert block.is_error, block.output
    error = block.output["error"]
    assert isinstance(error, Mapping)
    return error["code"]


def _records(tmp_path: Path) -> Path:
    database = tmp_path / "records.sqlite"
    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE records (label TEXT NOT NULL, number INTEGER)")
    connection.executemany(
        "INSERT INTO records VALUES (?, ?)", (("alpha", 1), ("beta", 2))
    )
    connection.commit()
    connection.close()
    return database


async def _agent(tmp_path: Path, model: ToolboxAwareMockModelProvider) -> Agent:
    """A local agent that may write anywhere on this computer."""

    working, downloads = tmp_path / "project", tmp_path / "downloads"
    working.mkdir()
    downloads.mkdir()
    return await Agent.create(
        "outputs-by-name",
        root=tmp_path / "state",
        model=model,
        model_profile=_profile(model),
        downloads_directory=downloads,
        workspace=LocalWorkspace(working, access=LocalFileAccess.COMPUTER),
    )


async def test_an_output_is_found_read_and_queried_by_name_in_its_conversation(
    tmp_path: Path,
) -> None:
    database = _records(tmp_path)
    model = ToolboxAwareMockModelProvider((), provider_id="mock:outputs-by-name")
    agent = await _agent(tmp_path, model)
    try:
        source = await agent.attach(SQLiteSource(database))
        (resource,) = await agent.list_catalog_resources(source_id=source.id)
        model.replace_script(
            (
                _tool(
                    "export",
                    "data_query",
                    {
                        "source_id": source.id,
                        "resource_ids": [resource.id],
                        "sql": "SELECT label, number FROM records ORDER BY number",
                        "output": "xlsx",
                        "filename": "records.xlsx",
                    },
                ),
                _stop("exported"),
                _tool("search", "file_search", {"name": "*.xlsx"}),
                _tool("read", "file_read", {"name": "records.xlsx"}),
                _tool(
                    "query",
                    "data_query",
                    {
                        "inputs": [{"alias": "r", "name": "records.xlsx#Data"}],
                        "sql": "SELECT label, number FROM r WHERE number > 1",
                        "save_as": "beta",
                    },
                ),
                _tool(
                    "export-csv",
                    "data_query",
                    {
                        "source": "scratchpad",
                        "sql": "SELECT * FROM beta",
                        "output": "csv",
                        "filename": "beta.csv",
                    },
                ),
                _stop("converted"),
                _tool("elsewhere", "file_read", {"name": "records.xlsx"}),
                _stop("not here"),
            )
        )
        first = await agent.run("Export the records as a workbook.")
        (workbook,) = first.artifacts
        assert workbook.media_type == XLSX_MEDIA_TYPE

        follow_up = await agent.run(
            "Read that workbook back and save the rows above 1 as CSV.",
            conversation_id=first.conversation_id,
        )
        found = _data(await _result(agent, follow_up.run_id, "search"))["outputs"]
        assert isinstance(found, tuple)
        assert [item["artifact"]["filename"] for item in found] == ["records.xlsx"]
        read = _data(await _result(agent, follow_up.run_id, "read"))
        assert read["rows"] == (("alpha", 1), ("beta", 2))
        (csv,) = follow_up.artifacts
        assert csv.filename == "beta.csv"
        content = (await agent.read_artifact(csv.artifact_id)).content
        assert b"beta" in content and b"alpha" not in content

        # A name means an output of this conversation only.
        other = await agent.run("Read records.xlsx.")
        assert other.conversation_id != first.conversation_id
        assert _error_code(await _result(agent, other.run_id, "elsewhere")) == (
            "artifact_missing"
        )
    finally:
        await agent.close()


async def test_file_write_copies_an_output_to_a_new_file_and_never_overwrites_with_it(
    tmp_path: Path,
) -> None:
    database = _records(tmp_path)
    model = ToolboxAwareMockModelProvider((), provider_id="mock:output-copy")
    agent = await _agent(tmp_path, model)
    target = tmp_path / "downloads" / "records.xlsx"
    try:
        source = await agent.attach(SQLiteSource(database))
        (resource,) = await agent.list_catalog_resources(source_id=source.id)
        model.replace_script(
            (
                _tool(
                    "export",
                    "data_query",
                    {
                        "source_id": source.id,
                        "resource_ids": [resource.id],
                        "sql": "SELECT label, number FROM records",
                        "output": "xlsx",
                        "filename": "records.xlsx",
                    },
                ),
                _tool(
                    "copy",
                    "file_write",
                    {"path": str(target), "from_output": "records.xlsx"},
                ),
                _tool(
                    "again",
                    "file_write",
                    {
                        "path": str(target),
                        "from_output": "records.xlsx",
                        "overwrite": True,
                    },
                ),
                _stop("saved"),
            )
        )
        result = await agent.run("Export the records and put them in Downloads.")
        workbook = next(
            ref for ref in result.artifacts if ref.media_type == XLSX_MEDIA_TYPE
        )
        stored = (await agent.read_artifact(workbook.artifact_id)).content
        assert target.read_bytes() == stored
        assert (await _result(agent, result.run_id, "again")).is_error
        assert target.read_bytes() == stored
    finally:
        await agent.close()


@pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64",
    reason="python_execute supports macOS ARM64 only",
)
async def test_python_saves_a_workbook_output_and_reads_an_output_by_name(
    tmp_path: Path,
) -> None:
    model = ToolboxAwareMockModelProvider(
        (
            _tool(
                "book",
                "python_execute",
                {
                    "code": "from openpyxl import Workbook\n"
                    "book = Workbook()\n"
                    "book.active.append(['n'])\n"
                    "book.active.append([42])\n"
                    "book.save('book.xlsx')\n"
                    "outputs.add('book', 'book.xlsx')",
                    "save_output": "book",
                },
            ),
            _tool(
                "load",
                "python_execute",
                {
                    "code": "from openpyxl import load_workbook\n"
                    "print(load_workbook(inputs.path('b')).active['A2'].value)",
                    "inputs": {"b": {"kind": "artifact", "name": "book.xlsx"}},
                },
            ),
            _stop("42"),
        ),
        provider_id="mock:python-workbook",
    )
    agent = await _agent(tmp_path, model)
    try:
        result = await agent.run("Make a workbook, then read it back.")
        (book,) = result.artifacts
        assert (book.filename, book.media_type) == ("book.xlsx", XLSX_MEDIA_TYPE)
        loaded = await _result(agent, result.run_id, "load")
        assert loaded.is_error is False, loaded.output
        assert "42" in str(loaded.output)
    finally:
        await agent.close()


async def test_a_hosted_home_turns_a_workbook_export_into_an_exact_csv(
    tmp_path: Path,
) -> None:
    database = _records(tmp_path)
    model = ToolboxAwareMockModelProvider((), provider_id="mock:hosted-convert")
    agent = await Agent.create(
        "hosted-convert",
        root=tmp_path / "state",
        hosted=True,
        model=model,
        model_profile=_profile(model),
    )
    try:
        source = await agent.attach(SQLiteSource(database))
        (resource,) = await agent.list_catalog_resources(source_id=source.id)
        model.replace_script(
            (
                _tool(
                    "export",
                    "data_query",
                    {
                        "source_id": source.id,
                        "resource_ids": [resource.id],
                        "sql": "SELECT label, number FROM records ORDER BY number",
                        "output": "xlsx",
                        "filename": "records.xlsx",
                    },
                ),
                _tool(
                    "convert",
                    "file_write",
                    {"name": "records.csv", "from_output": "records.xlsx"},
                ),
                _tool(
                    "not-a-csv",
                    "file_write",
                    {"name": "records.md", "from_output": "records.xlsx"},
                ),
                _stop("converted"),
            )
        )
        result = await agent.run("Export the records as a workbook, then as CSV.")
        workbook, csv = result.artifacts
        assert csv.filename == "records.csv"
        assert csv.provenance.derived_from_artifact_id == workbook.artifact_id
        content = (await agent.read_artifact(csv.artifact_id)).content
        assert b"alpha" in content and b"beta" in content
        assert _error_code(await _result(agent, result.run_id, "not-a-csv")) == (
            "artifact_invalid_format"
        )
    finally:
        await agent.close()


async def test_file_write_makes_a_workbook_from_csv_content_in_a_hosted_home(
    tmp_path: Path,
) -> None:
    model = ToolboxAwareMockModelProvider(
        (
            _tool(
                "book",
                "file_write",
                {
                    "name": "totals.xlsx",
                    "content": "region,total\nNorth,10\nSouth,20\n",
                },
            ),
            _tool("read", "file_read", {"name": "totals.xlsx"}),
            _stop("made"),
        ),
        provider_id="mock:hosted-workbook",
    )
    agent = await Agent.create(
        "hosted-workbook",
        root=tmp_path,
        hosted=True,
        model=model,
        model_profile=_profile(model),
    )
    try:
        result = await agent.run("Make totals.xlsx with North 10 and South 20.")
        (book,) = result.artifacts
        assert (book.filename, book.media_type) == ("totals.xlsx", XLSX_MEDIA_TYPE)
        read = _data(await _result(agent, result.run_id, "read"))
        assert read["rows"] == (("North", 10), ("South", 20))
    finally:
        await agent.close()


async def test_text_content_is_never_written_to_a_workbook_path(tmp_path: Path) -> None:
    model = ToolboxAwareMockModelProvider(
        (
            _tool(
                "disk",
                "file_write",
                {"path": "totals.xlsx", "content": "region,total\nNorth,10\n"},
            ),
            _stop("refused"),
        ),
        provider_id="mock:workbook-path",
    )
    agent = await _agent(tmp_path, model)
    try:
        result = await agent.run("Save totals.xlsx here.")
        assert _error_code(await _result(agent, result.run_id, "disk")) == (
            "artifact_invalid_format"
        )
        assert not (tmp_path / "project" / "totals.xlsx").exists()
    finally:
        await agent.close()


async def test_data_query_offers_file_exports_only_when_the_run_has_them(
    tmp_path: Path,
) -> None:
    def exports_offered(model: ToolboxAwareMockModelProvider) -> bool:
        (data_query,) = (t for t in model.requests[-1].tools if t.name == "data_query")
        return "output=" in data_query.description

    model = ToolboxAwareMockModelProvider(
        (_stop("none"), _stop("some")), provider_id="mock:export-note"
    )
    agent = await _agent(tmp_path, model)
    try:
        await agent.run("Anything to export?")
        assert not exports_offered(model)
        await agent.attach(SQLiteSource(_records(tmp_path)))
        await agent.run("Anything to export now?")
        assert exports_offered(model)
    finally:
        await agent.close()


async def test_a_workspace_only_agent_saves_an_output_to_its_export_folder(
    tmp_path: Path,
) -> None:
    working, exports = tmp_path / "project", tmp_path / "exports"
    working.mkdir()
    exports.mkdir()
    model = ToolboxAwareMockModelProvider(
        (
            _tool("write", "file_write", {"name": "notes.txt", "content": "hi\n"}),
            _tool(
                "save",
                "file_write",
                {"path": str(exports / "notes.txt"), "from_output": "notes.txt"},
            ),
            _tool(
                "secret",
                "file_write",
                {"path": str(exports / ".env"), "content": "KEY=1\n"},
            ),
            _stop("saved"),
        ),
        provider_id="mock:export-folder",
    )
    agent = await Agent.create(
        "export-folder",
        root=tmp_path / "state",
        model=model,
        model_profile=_profile(model),
        downloads_directory=tmp_path,
        workspace=LocalWorkspace(working),
    )
    try:
        await agent.set_export_destination(exports)
        result = await agent.run("Write notes and save them to my export folder.")
        assert (exports / "notes.txt").read_text() == "hi\n"
        assert len(result.artifact_deliveries) == 1
        assert _error_code(await _result(agent, result.run_id, "secret")) == (
            "path_restricted"
        )
        assert not (exports / ".env").exists()
        # The model is told where it may save, since it cannot list the folder.
        assert str(exports.resolve()) in str(model.requests[0])
    finally:
        await agent.close()
