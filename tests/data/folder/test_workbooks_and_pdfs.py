"""Folder sources read XLSX sheets as tables and PDFs as page text."""

from __future__ import annotations

import zipfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pytest
import xlsxwriter  # type: ignore[import-untyped]

from daita import Agent, FolderSource
from daita.capability_runtime import CapabilityRuntime
from daita.llm.models import ModelProfile, ToolCall, ToolResultBlock
from daita.llm.providers.mock import MockModelProvider
from daita.loop.models import RunInput
from tests.support.capability_runtime import execute_projected
from tests.support.documents import minimal_pdf
from tests.support.workspace import workspace_for

pytestmark = pytest.mark.integration

_START = datetime(2026, 12, 4, 9, 0, tzinfo=UTC)


def _workbook(path: Path, sheets: Mapping[str, list[list[object]]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    book = xlsxwriter.Workbook(path)
    for name, rows in sheets.items():
        sheet = book.add_worksheet(name)
        for index, row in enumerate(rows):
            sheet.write_row(index, 0, row)
    book.close()
    return path


def _sales(folder: Path) -> None:
    """Orders with a merged header over two columns, a mixed column and formulas."""

    book = xlsxwriter.Workbook(folder / "sales.xlsx")
    orders = book.add_worksheet("Orders")
    orders.write_row(0, 0, ["order_id", "region"])
    orders.merge_range("C1:D1", "amount")
    orders.write(0, 4, "total")
    for row, (order_id, region, net, tax) in enumerate(
        ((1, "north", 10, 2), (2, "south", 20, 4), (3, "north", "n/a", 5)), start=1
    ):
        orders.write_row(row, 0, [order_id, region, net, tax])
        # Stored results are read; formulas are never evaluated.
        total = (net if isinstance(net, int) else 0) + tax
        orders.write_formula(row, 4, f"=SUM(C{row + 1}:D{row + 1})", None, total)
    customers = book.add_worksheet("Customers")
    customers.write_row(0, 0, ["region", "manager"])
    customers.write_row(1, 0, ["north", "Ana"])
    customers.write_row(2, 0, ["south", "Bo"])
    book.add_worksheet("Empty")
    book.close()


async def _agent(root: Path, folder: Path) -> tuple[Agent, str]:
    provider = MockModelProvider(())
    agent = await Agent.create(
        "books",
        root=root,
        model=provider,
        model_profile=ModelProfile(
            id=provider.provider_id,
            context_window_tokens=80_000,
            max_output_tokens=2_000,
            supports_tools=True,
        ),
        workspace=workspace_for(root),
    )
    source = await agent.attach(FolderSource(folder, name="Files"))
    return agent, source.id


async def _call(
    agent: Agent, source_id: str, tool: str, arguments: Mapping[str, object]
) -> Mapping[str, object]:
    loop = agent._embedded._loop
    assert loop is not None
    (result,) = await execute_projected(
        cast(CapabilityRuntime, loop._tools),
        RunInput(
            id="run-" + "0" * 32,
            agent_id=agent.id,
            message="read the files",
            created_at=_START,
            conversation_id="books-conversation",
            source_scope_ids=(source_id,),
        ),
        (ToolCall(id="call", name=tool, arguments=arguments),),
    )
    return cast(ToolResultBlock, result).output


def _data(output: Mapping[str, object]) -> Mapping[str, object]:
    assert "error" not in output, output
    return cast(Mapping[str, object], output["data"])


def _error(output: Mapping[str, object]) -> str:
    return cast(str, cast(Mapping[str, object], output["error"])["code"])


async def _query(
    agent: Agent, source_id: str, pattern: str, sql: str, **extra: object
) -> Mapping[str, object]:
    return await _call(
        agent,
        source_id,
        "data_query",
        {"source": "Files", "path_pattern": pattern, "sql": sql, **extra},
    )


def _rows(output: Mapping[str, object]) -> list[dict[str, object]]:
    return [
        dict(row) for row in cast(list[Mapping[str, object]], _data(output)["rows"])
    ]


async def test_a_workbook_sheet_is_queried_described_and_saved(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "files"
    folder.mkdir()
    _sales(folder)
    agent, source = await _agent(tmp_path / "state", folder)
    try:
        described = _data(
            await _call(
                agent,
                source,
                "catalog_describe",
                {"source": "Files", "name": "sales.xlsx"},
            )
        )
        sheets = cast(list[Mapping[str, object]], described["sheets"])
        assert {item["sheet"] for item in sheets} == {"Orders", "Customers", "Empty"}

        orders = await _query(
            agent,
            source,
            "sales.xlsx#Orders",
            "SELECT region, sum(total) AS total, count(*) AS n FROM data "
            "GROUP BY region ORDER BY region",
        )
        assert _rows(orders) == [
            {"region": "north", "total": 17, "n": 2},
            {"region": "south", "total": 24, "n": 1},
        ]
        everything = await _query(
            agent, source, "sales.xlsx#Orders", "SELECT * FROM data"
        )
        names = cast(list[str], _data(everything)["columns"])
        # The merged "amount" header labels both of its columns.
        assert len(names) == 5
        assert sum(name.startswith("amount") for name in names) == 2
        # A column holding numbers and text is read as text.
        mixed = await _query(
            agent,
            source,
            "sales.xlsx#Orders",
            f"SELECT count(*) AS n FROM data WHERE \"{names[2]}\" = 'n/a'",
        )
        assert _rows(mixed) == [{"n": 1}]

        assert _error(
            await _query(agent, source, "sales.xlsx", "SELECT * FROM data")
        ) == ("sheet_required")
        assert _error(
            await _query(agent, source, "sales.xlsx#Empty", "SELECT * FROM data")
        ) == ("sheet_empty")

        # Two sheets joined as folder inputs, then kept in the scratchpad.
        inputs = await _call(
            agent,
            source,
            "data_query",
            {
                "inputs": [
                    {
                        "alias": "o",
                        "source": "Files",
                        "path_pattern": "sales.xlsx#Orders",
                    },
                    {
                        "alias": "c",
                        "source": "Files",
                        "path_pattern": "sales.xlsx#Customers",
                    },
                ],
                "sql": "SELECT c.manager, count(*) AS n FROM o JOIN c USING (region) "
                "GROUP BY c.manager ORDER BY 1",
            },
        )
        assert _rows(inputs) == [{"manager": "Ana", "n": 2}, {"manager": "Bo", "n": 1}]
        for sheet, table in (("Orders", "orders"), ("Customers", "customers")):
            saved = _data(
                await _query(
                    agent,
                    source,
                    f"sales.xlsx#{sheet}",
                    "SELECT * FROM data",
                    save_as=table,
                )
            )
            assert saved["saved"]
        joined = await _call(
            agent,
            source,
            "data_query",
            {
                "source": "scratchpad",
                "sql": "SELECT c.manager, sum(o.total) AS total FROM orders o "
                "JOIN customers c USING (region) GROUP BY c.manager ORDER BY 1",
            },
        )
        assert _rows(joined) == [
            {"manager": "Ana", "total": 17},
            {"manager": "Bo", "total": 24},
        ]
    finally:
        await agent.close()


async def test_a_folder_of_workbooks_reads_one_sheet_from_each(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "files"
    header: list[object] = ["day", "units"]
    _workbook(folder / "regions" / "east.xlsx", {"Orders": [header, [1, 5], [2, 7]]})
    _workbook(
        folder / "regions" / "west.xlsx",
        {"Notes": [["memo"], ["late"]], "Orders": [header, [1, 3]]},
    )
    agent, source = await _agent(tmp_path / "state", folder)
    try:
        total = await _query(
            agent,
            source,
            "regions/*.xlsx#Orders",
            "SELECT count(*) AS n, sum(units) AS units FROM data",
        )
        assert _rows(total) == [{"n": 3, "units": 15}]
        assert _data(total)["input_file_count"] == 2
        assert (
            _error(
                await _query(
                    agent, source, "regions/*.xlsx#Notes", "SELECT 1 FROM data"
                )
            )
            == "sheet_not_found"
        )
    finally:
        await agent.close()


async def test_oversized_legacy_and_hostile_workbooks_are_refused(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "files"
    _workbook(folder / "wide.xlsx", {"Sheet1": [[f"c{n}" for n in range(600)]]})
    (folder / "old.xls").write_bytes(b"\xd0\xcf\x11\xe0legacy")
    good = _workbook(folder / "plain.xlsx", {"Sheet1": [["a"], [1]]})
    # The same workbook with a billion-laughs entity in its sheet XML.
    hostile = folder / "hostile.xlsx"
    with zipfile.ZipFile(good) as book, zipfile.ZipFile(hostile, "w") as target:
        for item in book.infolist():
            body = book.read(item)
            if item.filename == "xl/worksheets/sheet1.xml":
                body = body.replace(
                    b"<worksheet",
                    b'<!DOCTYPE w [<!ENTITY a "aaaaaaaaaa">'
                    b'<!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">]><worksheet',
                    1,
                ).replace(b"<v>1</v>", b"<v>&b;</v>")
            target.writestr(item, body)
    agent, source = await _agent(tmp_path / "state", folder)
    try:
        assert _rows(
            await _query(agent, source, "plain.xlsx", "SELECT a FROM data")
        ) == [{"a": 1}]
        for pattern, code in (
            ("wide.xlsx", "workbook_too_large"),
            ("hostile.xlsx", "workbook_unsafe"),
            ("old.xls", "format_unsupported"),
        ):
            assert (
                _error(await _query(agent, source, pattern, "SELECT * FROM data"))
                == code
            ), pattern
    finally:
        await agent.close()


async def test_pdf_pages_are_read_with_their_page_numbers(tmp_path: Path) -> None:
    folder = tmp_path / "files"
    folder.mkdir()
    (folder / "report.pdf").write_bytes(
        minimal_pdf(("Revenue grew in March", "", "Costs fell in April"))
    )
    agent, source = await _agent(tmp_path / "state", folder)
    try:
        read = _data(
            await _call(
                agent, source, "file_read", {"source": "Files", "path": "report.pdf"}
            )
        )
        assert read["page_count"] == 3
        pages = cast(list[Mapping[str, object]], read["pages"])
        assert [(item["page"], item["text_layer"]) for item in pages] == [
            (1, True),
            (2, False),
            (3, True),
        ]
        content = cast(str, read["content"])
        assert "Revenue grew in March" in content
        assert content.index("March") < content.index("April")

        third = _data(
            await _call(
                agent,
                source,
                "file_read",
                {"source": "Files", "path": "report.pdf", "page": 3},
            )
        )
        assert [
            item["page"] for item in cast(list[Mapping[str, object]], third["pages"])
        ] == [3]
        assert "April" in cast(str, third["content"])
        assert "March" not in cast(str, third["content"])

        # PDFs are not tables.
        assert (
            _error(await _query(agent, source, "report.pdf", "SELECT * FROM data"))
            == "format_unsupported"
        )
    finally:
        await agent.close()
