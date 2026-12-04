"""Read XLSX sheets and PDF page text inside the private file-query worker.

Workbooks and PDFs are untrusted input. These readers run only in that worker
process, whose wall time, CPU, memory and scratch space are bounded and which is
killed when it passes them; the readers bound their own work again in code.
Workbook XML is parsed through defusedxml, formulas are never evaluated (a cell
gives the result stored in the file), and PDFs get no OCR.

openpyxl and pypdf are imported lazily, inside the worker (invariant 11).
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import zipfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, time as datetime_time, timedelta
from pathlib import Path
from typing import Any, BinaryIO

from .._installation import repair_guidance

_MIB = 1_024 * 1_024

# Workbooks. A sheet is read whole into the query; these bound what one call reads.
XLSX_MAX_FILE_BYTES = 64 * _MIB
XLSX_MAX_UNPACKED_BYTES = 512 * _MIB
XLSX_MAX_PARTS = 10_000
XLSX_MAX_SHEETS = 256
XLSX_MAX_ROWS = 1_048_576  # Excel's own row limit
XLSX_MAX_COLUMNS = 512
XLSX_MAX_CELLS = 2_000_000  # every sheet one call reads, together
# PDFs. One call returns at most this much page text.
PDF_MAX_FILE_BYTES = 64 * _MIB
PDF_PAGES_PER_CALL = 20
PDF_PAGE_CHARACTERS = 10_000
PDF_CALL_CHARACTERS = 40_000
# Parsing one call's workbooks or PDF pages; the worker is killed soon after.
PARSE_SECONDS = 20.0

_SHEET_SUFFIX = re.compile(r"(.+\.xlsx)#(.+)", re.IGNORECASE | re.DOTALL)
_MAX_HEADER_CHARACTERS = 128


class DocumentReadError(RuntimeError):
    """A factual refusal to read one workbook or PDF."""

    def __init__(
        self, code: str, message: str, details: dict[str, object] | None = None
    ) -> None:
        self.code = code
        self.message = message
        self.details = details or {}
        super().__init__(message)


def split_sheet(path_pattern: str) -> tuple[str, str | None]:
    """Split ``book.xlsx#Sheet`` into the file pattern and the sheet name."""

    match = _SHEET_SUFFIX.fullmatch(path_pattern)
    return (path_pattern, None) if match is None else (match[1], match[2])


@dataclass(slots=True)
class _Budget:
    deadline: float
    cells: int = XLSX_MAX_CELLS

    def check(self) -> None:
        if time.monotonic() > self.deadline:
            raise DocumentReadError(
                "document_parse_timeout",
                f"Reading the files took longer than {PARSE_SECONDS:.0f} seconds.",
                {"limit_seconds": PARSE_SECONDS},
            )


@dataclass(slots=True)
class _Sheet:
    """One read sheet: its header names by column, and kinds seen per column."""

    names: dict[int, str]
    kinds: dict[int, set[str]] = field(default_factory=dict)
    rows: int = 0


def _load_openpyxl() -> Any:
    # Every XML part goes through defusedxml, whatever the environment says.
    os.environ["OPENPYXL_DEFUSEDXML"] = "True"
    os.environ["OPENPYXL_LXML"] = "False"
    try:
        import openpyxl
        from openpyxl import xml as openpyxl_xml
    except ImportError as error:
        raise ImportError(
            f"Daita's workbook reader is unavailable. {repair_guidance()}"
        ) from error
    if not openpyxl_xml.DEFUSEDXML or openpyxl_xml.LXML:
        raise ImportError(
            f"Daita's workbook reader cannot parse XML safely. {repair_guidance()}"
        )
    return openpyxl


@contextmanager
def _workbook(path: str, display: str) -> Iterator[Any]:
    """Open one workbook read-only; openpyxl reads the open file, not its name."""

    with open(path, "rb") as handle:
        workbook = _open_workbook(handle, display)
        try:
            yield workbook
        finally:
            workbook.close()


def _open_workbook(handle: BinaryIO, display: str) -> Any:
    openpyxl = _load_openpyxl()
    size = os.fstat(handle.fileno()).st_size
    if size > XLSX_MAX_FILE_BYTES:
        raise DocumentReadError(
            "workbook_too_large",
            f"{display} is {size:,} bytes; a workbook may be at most "
            f"{XLSX_MAX_FILE_BYTES:,}.",
            {"path": display, "limit_bytes": XLSX_MAX_FILE_BYTES},
        )
    try:
        with zipfile.ZipFile(handle) as package:
            parts = package.infolist()
    except (OSError, zipfile.BadZipFile, ValueError) as error:
        raise _unreadable_workbook(display) from error
    unpacked = sum(item.file_size for item in parts)
    if len(parts) > XLSX_MAX_PARTS or unpacked > XLSX_MAX_UNPACKED_BYTES:
        raise DocumentReadError(
            "workbook_too_large",
            f"{display} unpacks to {unpacked:,} bytes in {len(parts):,} parts; a "
            f"workbook may unpack to at most {XLSX_MAX_UNPACKED_BYTES:,} bytes.",
            {"path": display, "limit_bytes": XLSX_MAX_UNPACKED_BYTES},
        )
    with _parsing(display):
        handle.seek(0)
        return openpyxl.load_workbook(
            handle, read_only=True, data_only=True, keep_links=False
        )


@contextmanager
def _parsing(display: str) -> Iterator[None]:
    """Turn a parser failure into a factual refusal naming the workbook."""

    from defusedxml import DefusedXmlException

    try:
        yield
    except DocumentReadError:
        raise
    except Exception as error:  # noqa: BLE001 - any parser failure is unreadable
        # openpyxl wraps the XML parser's refusal in its own error.
        cause: BaseException | None = error
        while cause is not None and not isinstance(cause, DefusedXmlException):
            cause = cause.__cause__ or cause.__context__
        if cause is not None:
            raise _unsafe_workbook(display) from error
        raise _unreadable_workbook(display) from error


def _unreadable_workbook(display: str) -> DocumentReadError:
    return DocumentReadError(
        "workbook_unreadable",
        f"{display} is not a readable .xlsx workbook.",
        {"path": display},
    )


def _unsafe_workbook(display: str) -> DocumentReadError:
    return DocumentReadError(
        "workbook_unsafe",
        f"{display} contains XML Daita refuses to parse (DTD or entity "
        "declarations).",
        {"path": display},
    )


def _worksheets(workbook: Any, display: str) -> dict[str, Any]:
    names = list(workbook.sheetnames)
    if len(names) > XLSX_MAX_SHEETS:
        raise DocumentReadError(
            "workbook_too_large",
            f"{display} has {len(names):,} sheets; a workbook may have at most "
            f"{XLSX_MAX_SHEETS}.",
            {"path": display, "limit": XLSX_MAX_SHEETS},
        )
    # Chart sheets hold no cells.
    return {
        name: sheet for name in names if hasattr(sheet := workbook[name], "_get_source")
    }


def _pick_sheet(
    sheets: Mapping[str, Any], sheet: str | None, display: str
) -> tuple[str, Any]:
    listed = list(sheets)[:50]
    if sheet is None:
        if len(sheets) == 1:
            return next(iter(sheets.items()))
        raise DocumentReadError(
            "sheet_required",
            f"{display} has {len(sheets)} sheets; name one as "
            f"{display}#<sheet>: {', '.join(listed)}.",
            {"path": display, "sheets": listed},
        )
    if sheet not in sheets:
        raise DocumentReadError(
            "sheet_not_found",
            f"{display} has no sheet named {sheet!r}; its sheets are "
            f"{', '.join(listed)}.",
            {"path": display, "sheets": listed},
        )
    return sheet, sheets[sheet]


def _read_sheet(
    workbook: Any,
    worksheet: Any,
    budget: _Budget,
    where: str,
    emit: Callable[[dict[int, object]], None] | None,
) -> _Sheet | None:
    """Stream one sheet's rows: the first non-blank row is the header.

    Each data row goes to ``emit`` as {column: value} without blank cells;
    blank rows are skipped. Returns None for an empty sheet.
    """

    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet._reader import WorkSheetParser

    header: dict[int, object] | None = None
    header_row = 0
    widest = 0
    result: _Sheet | None = None
    with worksheet._get_source() as source:
        parser = WorkSheetParser(
            source,
            worksheet._shared_strings,
            data_only=True,
            epoch=workbook.epoch,
            date_formats=workbook._date_formats,
            timedelta_formats=workbook._timedelta_formats,
        )
        for index, cells in parser.parse():
            budget.check()
            budget.cells -= len(cells)
            if budget.cells < 0:
                raise DocumentReadError(
                    "workbook_too_large",
                    f"The sheets read hold more than {XLSX_MAX_CELLS:,} cells.",
                    {"limit_cells": XLSX_MAX_CELLS},
                )
            values = {
                int(cell["column"]): cell["value"]
                for cell in cells
                if cell["value"] is not None and cell["value"] != ""
            }
            if not values:
                continue
            widest = max(widest, max(values))
            if widest > XLSX_MAX_COLUMNS:
                raise DocumentReadError(
                    "workbook_too_large",
                    f"{where} uses more than {XLSX_MAX_COLUMNS} columns.",
                    {"limit_columns": XLSX_MAX_COLUMNS},
                )
            if header is None:
                header, header_row = values, index
                continue
            if result is None:
                result = _Sheet(names={})
            result.rows += 1
            if result.rows > XLSX_MAX_ROWS:
                raise DocumentReadError(
                    "workbook_too_large",
                    f"{where} has more than {XLSX_MAX_ROWS:,} rows.",
                    {"limit_rows": XLSX_MAX_ROWS},
                )
            for column, value in values.items():
                result.kinds.setdefault(column, set()).add(_kind(value))
            if emit is not None:
                emit(values)
        merges = (
            ()
            if parser.merged_cells is None
            else tuple(str(item.ref) for item in parser.merged_cells.mergeCell)
        )
    if header is None:
        return None
    if result is None:
        result = _Sheet(names={})
    # A header cell inside a merged range takes the range's label.
    spans: dict[int, object] = {}
    for reference in merges:
        low, _, high = reference.partition(":")
        first_column, first_row = _cell_position(low)
        last_column, last_row = _cell_position(high or low)
        if first_row <= header_row <= last_row and first_row == header_row:
            for column in range(first_column + 1, last_column + 1):
                if first_column in header:
                    spans[column] = header[first_column]
    used: set[str] = set()
    for column in range(1, widest + 1):
        label = header.get(column, spans.get(column))
        base = (
            _header_text(label) if label is not None else ""
        ) or f"column_{get_column_letter(column)}"
        name, suffix = base, 2
        while name in used:
            name, suffix = f"{base}_{suffix}", suffix + 1
        used.add(name)
        result.names[column] = name
    return result


def _cell_position(reference: str) -> tuple[int, int]:
    from openpyxl.utils.cell import column_index_from_string, coordinate_from_string

    letters, row = coordinate_from_string(reference)
    return column_index_from_string(letters), row


def _header_text(value: object) -> str:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    text = (
        value.isoformat()
        if isinstance(value, (datetime, date, datetime_time))
        else str(value)
    )
    return " ".join(text.split())[:_MAX_HEADER_CHARACTERS]


def _kind(value: object) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int" if -(2**63) <= value < 2**63 else "text"
    if isinstance(value, float):
        return "float" if math.isfinite(value) else "text"
    if isinstance(value, datetime):
        return "datetime"
    if isinstance(value, date):
        return "date"
    if isinstance(value, datetime_time):
        return "time"
    return "text"


def _column_type(kinds: set[str]) -> str:
    """One DuckDB type per column; a mixed column is text."""

    if not kinds or kinds == {"text"}:
        return "VARCHAR"
    if kinds == {"bool"}:
        return "BOOLEAN"
    if kinds == {"int"}:
        return "BIGINT"
    if kinds <= {"int", "float"}:
        return "DOUBLE"
    if kinds == {"date"}:
        return "DATE"
    if kinds <= {"date", "datetime"}:
        return "TIMESTAMP"
    if kinds == {"time"}:
        return "TIME"
    return "VARCHAR"


def _json_value(value: object) -> object:
    if isinstance(value, (datetime, date, datetime_time)):
        return value.isoformat()
    if isinstance(value, timedelta) or (
        isinstance(value, float) and not math.isfinite(value)
    ):
        return str(value)
    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and _kind(value) == "text"
    ):
        return str(value)
    return value


def load_sheets(
    paths: tuple[str, ...],
    displays: tuple[str, ...],
    sheet: str | None,
    rows_file: Path,
) -> tuple[tuple[str, str, str], ...]:
    """Write one sheet of every workbook to ``rows_file`` as NDJSON.

    Every workbook's sheet must have the same column names in the same order.
    Returns (key in rows_file, column name, DuckDB type) for each column.
    """

    budget = _Budget(time.monotonic() + PARSE_SECONDS)
    columns: tuple[str, ...] | None = None
    kinds: dict[int, set[str]] = {}
    first: str | None = None
    with rows_file.open("x", encoding="utf-8") as output:

        def emit(values: dict[int, object]) -> None:
            # Keyed by column number: sheets with equal columns share them.
            row = {f"c{column}": _json_value(item) for column, item in values.items()}
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

        for path, display in zip(paths, displays, strict=True):
            budget.check()
            with _workbook(path, display) as workbook:
                name, worksheet = _pick_sheet(
                    _worksheets(workbook, display), sheet, display
                )
                where = f"Sheet {name!r} of {display}"
                with _parsing(display):
                    read = _read_sheet(workbook, worksheet, budget, where, emit)
            if read is None:
                continue  # an empty sheet adds no rows
            names = tuple(read.names[index] for index in sorted(read.names))
            if columns is None:
                columns, first = names, display
            elif names != columns:
                raise DocumentReadError(
                    "sheet_columns_differ",
                    f"{where} has columns ({', '.join(names[:20])}) unlike "
                    f"{first} ({', '.join(columns[:20])}); query them separately.",
                    {"path": display},
                )
            for column, seen in read.kinds.items():
                kinds.setdefault(column, set()).update(seen)
    if columns is None:
        label = displays[0] if len(displays) == 1 else f"{len(displays)} workbooks"
        raise DocumentReadError(
            "sheet_empty",
            f"The sheet read from {label} has no cells.",
            {"sheet": sheet},
        )
    return tuple(
        (f"c{column}", name, _column_type(kinds.get(column, set())))
        for column, name in enumerate(columns, start=1)
    )


def describe_workbook(path: str, display: str) -> list[dict[str, object]]:
    """Each sheet's name, data row count and typed columns (None if empty)."""

    budget = _Budget(time.monotonic() + PARSE_SECONDS)
    with _workbook(path, display) as workbook:
        described: list[dict[str, object]] = []
        for name, worksheet in _worksheets(workbook, display).items():
            with _parsing(display):
                read = _read_sheet(
                    workbook, worksheet, budget, f"Sheet {name!r} of {display}", None
                )
            described.append(
                {
                    "sheet": name,
                    "rows": 0 if read is None else read.rows,
                    "columns": (
                        []
                        if read is None
                        else [
                            {
                                "name": read.names[column],
                                "type": _column_type(read.kinds.get(column, set())),
                            }
                            for column in sorted(read.names)
                        ]
                    ),
                }
            )
        return described


def _load_pypdf() -> Any:
    try:
        import pypdf
    except ImportError as error:
        raise ImportError(
            f"Daita's PDF reader is unavailable. {repair_guidance()}"
        ) from error
    return pypdf


def read_pdf_pages(
    path: str, display: str, first_page: int | None, from_end: bool
) -> dict[str, object]:
    """Text of consecutive pages, each with its 1-based page number.

    Starts at ``first_page`` (or the first page), or ends at the last page with
    ``from_end``; stops at the per-call page and character limits.
    """

    pypdf = _load_pypdf()
    deadline = time.monotonic() + PARSE_SECONDS
    size = os.stat(path).st_size
    if size > PDF_MAX_FILE_BYTES:
        raise DocumentReadError(
            "pdf_too_large",
            f"{display} is {size:,} bytes; a PDF may be at most "
            f"{PDF_MAX_FILE_BYTES:,}.",
            {"path": display, "limit_bytes": PDF_MAX_FILE_BYTES},
        )
    try:
        with open(path, "rb") as handle:
            reader = pypdf.PdfReader(handle, strict=False)
            if reader.is_encrypted and not reader.decrypt(""):
                raise DocumentReadError(
                    "pdf_encrypted",
                    f"{display} is encrypted; Daita reads only PDFs that open "
                    "without a password.",
                    {"path": display},
                )
            count = len(reader.pages)
            if count == 0:
                return {"page_count": 0, "pages": []}
            start = (
                max(1, count - PDF_PAGES_PER_CALL + 1)
                if from_end
                else (first_page or 1)
            )
            if start > count:
                raise DocumentReadError(
                    "page_out_of_range",
                    f"{display} has {count} pages.",
                    {"path": display, "page_count": count},
                )
            pages: list[dict[str, object]] = []
            total = 0
            for number in range(start, min(count, start + PDF_PAGES_PER_CALL - 1) + 1):
                if time.monotonic() > deadline:
                    if pages:
                        break
                    raise DocumentReadError(
                        "document_parse_timeout",
                        f"Reading {display} took longer than {PARSE_SECONDS:.0f} "
                        "seconds.",
                        {"limit_seconds": PARSE_SECONDS},
                    )
                text = (reader.pages[number - 1].extract_text() or "").strip()
                room = min(PDF_PAGE_CHARACTERS, PDF_CALL_CHARACTERS - total)
                if pages and len(text) > room:
                    break  # the next call starts at this page
                pages.append(
                    {
                        "page": number,
                        "text": text[:room],
                        "characters": len(text),
                        "text_layer": bool(text),
                        "truncated": len(text) > room,
                    }
                )
                total += min(len(text), room)
                if from_end and number == count:
                    break
            return {"page_count": count, "pages": pages}
    except DocumentReadError:
        raise
    except Exception as error:  # noqa: BLE001 - any parser failure is unreadable
        raise DocumentReadError(
            "pdf_unreadable", f"{display} is not a readable PDF.", {"path": display}
        ) from error


__all__ = [
    "DocumentReadError",
    "PDF_CALL_CHARACTERS",
    "PDF_PAGES_PER_CALL",
    "PDF_PAGE_CHARACTERS",
    "PARSE_SECONDS",
    "XLSX_MAX_CELLS",
    "XLSX_MAX_COLUMNS",
    "XLSX_MAX_FILE_BYTES",
    "XLSX_MAX_ROWS",
    "XLSX_MAX_SHEETS",
    "describe_workbook",
    "load_sheets",
    "read_pdf_pages",
    "split_sheet",
]
