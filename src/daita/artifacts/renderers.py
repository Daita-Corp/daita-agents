"""Render and verify model documents, CSV data, and provenance-bearing XLSX files."""

from __future__ import annotations

import base64
import math
import mimetypes
import re
import stat
import sys
import time as time_module
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from functools import cache
from hashlib import sha256
from html import escape as html_escape
from importlib import import_module
from io import BytesIO
from typing import Any, NoReturn, cast
from uuid import UUID
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from .._installation import repair_guidance
from .._json import canonical_json
from ..catalog.models import Sensitivity
from .models import (
    ANY_EXTENSION,
    MAX_ARTIFACT_BYTES,
    MAX_DOCUMENT_BYTES,
    MAX_DOCUMENT_CHARACTERS,
    MAX_TEXT_EDIT_OPERATIONS,
    ArtifactAuthorship,
    ArtifactDraft,
    ArtifactError,
    ArtifactProvenance,
    ArtifactTextChangeSummary,
    canonical_artifact_filename,
)

DOCUMENT_ALLOWED_EXTENSIONS = (
    ("text/markdown", (".md",)),
    ("text/plain", (".txt",)),
)
CSV_ALLOWED_EXTENSIONS = (("text/csv", (".csv",)),)
HTML_MEDIA_TYPE = "text/html"
HTML_ALLOWED_EXTENSIONS = ((HTML_MEDIA_TYPE, (".html",)),)
XLSX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
XLSX_ALLOWED_EXTENSIONS = ((XLSX_MEDIA_TYPE, (".xlsx",)),)
ARROW_MEDIA_TYPE = "application/vnd.apache.arrow.file"
ARROW_ALLOWED_EXTENSIONS = ((ARROW_MEDIA_TYPE, (".arrow",)),)
TEXT_EDIT_ALLOWED_EXTENSIONS = (
    (
        "text/plain",
        (
            ".c",
            ".cfg",
            ".conf",
            ".cpp",
            ".css",
            ".go",
            ".h",
            ".hpp",
            ".html",
            ".ini",
            ".java",
            ".js",
            ".jsx",
            ".log",
            ".py",
            ".rs",
            ".sh",
            ".sql",
            ".toml",
            ".ts",
            ".tsx",
            ".txt",
            ".xml",
            ".yaml",
            ".yml",
        ),
    ),
    ("text/markdown", (".md",)),
    ("text/csv", (".csv",)),
    ("text/tab-separated-values", (".tsv",)),
    ("application/json", (".json", ".jsonl", ".ndjson")),
)
TEXT_EDIT_MEDIA_TYPES = frozenset(
    media_type for media_type, _extensions in TEXT_EDIT_ALLOWED_EXTENSIONS
)
# file_write takes any extension; file_write_media_type pairs it with a text type.
FILE_WRITE_ALLOWED_EXTENSIONS = tuple(
    (media_type, (ANY_EXTENSION,)) for media_type in sorted(TEXT_EDIT_MEDIA_TYPES)
)
MAX_TEXT_EDIT_BYTES = 4 * 1024 * 1024
MAX_TEXT_EDIT_ANCHOR_BYTES = 16 * 1024
MAX_TEXT_EDIT_REPLACEMENT_BYTES = 64 * 1024
MAX_TEXT_EDIT_OCCURRENCES = 100
MAX_TEXT_EDIT_SECONDS = 10.0
MAX_CSV_ROWS = 100_000
MAX_CSV_COLUMNS = 256
MAX_CSV_BYTES = MAX_ARTIFACT_BYTES
MAX_CSV_SECONDS = 60.0
MAX_MODEL_TABULAR_ROWS = 1_000
MAX_MODEL_TABULAR_COLUMNS = 64
MAX_MODEL_TABULAR_CELL_CHARACTERS = 16_000
MAX_MODEL_TABULAR_INPUT_BYTES = 2 * 1024 * 1024
MAX_MODEL_TABULAR_BYTES = 16 * 1024 * 1024
MAX_XLSX_ROWS = 100_000
MAX_XLSX_COLUMNS = 256
MAX_XLSX_BYTES = MAX_ARTIFACT_BYTES
MAX_XLSX_UNCOMPRESSED_BYTES = 256 * 1024 * 1024
MAX_XLSX_MEMBERS = 64
MAX_XLSX_SECONDS = 60.0
MAX_XLSX_TEXT_UTF16_UNITS = 32_767

_FORMULA_DANGEROUS = re.compile(r"^'*[ \t\r\n]*[=+\-@]")
_XLSX_MEMBER_ORDER = (
    "[Content_Types].xml",
    "_rels/.rels",
    "xl/_rels/workbook.xml.rels",
    "xl/worksheets/sheet1.xml",
    "xl/worksheets/sheet2.xml",
    "xl/workbook.xml",
    "xl/sharedStrings.xml",
    "xl/styles.xml",
    "xl/theme/theme1.xml",
    "docProps/core.xml",
    "docProps/app.xml",
)
_XLSX_TIMESTAMP = (1980, 1, 1, 0, 0, 0)
_SPREADSHEET_NAMESPACE = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_RELATIONSHIP_NAMESPACE = "http://schemas.openxmlformats.org/package/2006/relationships"
_EXTENDED_PROPERTIES_NAMESPACE = (
    "http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"
)
_CORE_NAMESPACE = (
    "http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
)
_DC_NAMESPACE = "http://purl.org/dc/elements/1.1/"
_DCTERMS_NAMESPACE = "http://purl.org/dc/terms/"
_PROHIBITED_WORKSHEET_ELEMENTS = frozenset(
    {
        "dataValidations",
        "drawing",
        "extLst",
        "hyperlinks",
        "legacyDrawing",
        "legacyDrawingHF",
        "mergeCells",
        "oleObjects",
        "picture",
        "tableParts",
    }
)
_XLSX_RELATIONSHIPS = {
    "_rels/.rels": (
        (
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument",
            "xl/workbook.xml",
        ),
        (
            "http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties",
            "docProps/core.xml",
        ),
        (
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties",
            "docProps/app.xml",
        ),
    ),
    "xl/_rels/workbook.xml.rels": (
        (
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet",
            "worksheets/sheet1.xml",
        ),
        (
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet",
            "worksheets/sheet2.xml",
        ),
        (
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme",
            "theme/theme1.xml",
        ),
        (
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles",
            "styles.xml",
        ),
        (
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings",
            "sharedStrings.xml",
        ),
    ),
}


@dataclass(frozen=True, slots=True)
class BoundedTextEditResult:
    content: bytes
    media_type: str
    summary: ArtifactTextChangeSummary


def apply_bounded_text_edits(
    *,
    source: bytes,
    relative_path: str,
    replacements: Sequence[Mapping[str, object]],
    clock: Callable[[], float] = time_module.monotonic,
) -> BoundedTextEditResult:
    """Apply one atomic ordered exact-replacement family to bounded UTF-8 bytes."""

    if not isinstance(source, bytes) or len(source) > MAX_TEXT_EDIT_BYTES:
        raise ArtifactError(
            "artifact_edit_limited",
            "The workspace text file exceeds the edit byte limit.",
            {"limit": MAX_TEXT_EDIT_BYTES, "observed": len(source)},
        )
    media_type = text_edit_media_type(relative_path)
    try:
        current = source.decode("utf-8", errors="strict")
    except UnicodeError as error:
        raise ArtifactError(
            "encoding_unsupported", "The bound file is not valid UTF-8 text."
        ) from error
    edits = tuple(replacements)
    if not 1 <= len(edits) <= MAX_TEXT_EDIT_OPERATIONS:
        raise ArtifactError(
            "artifact_edit_limited",
            "The ordered text edit count is outside its bound.",
            {"limit": MAX_TEXT_EDIT_OPERATIONS, "observed": len(edits)},
        )
    deadline = clock() + MAX_TEXT_EDIT_SECONDS
    newline = _newline_convention(current)
    normalized_edits: list[tuple[str, str, int]] = []
    for index, edit in enumerate(edits):
        if clock() >= deadline:
            raise ArtifactError(
                "artifact_edit_limited",
                "The text transformation exceeded its time limit.",
            )
        if not isinstance(edit, Mapping) or set(edit) != {
            "old_text",
            "new_text",
            "expected_occurrences",
        }:
            raise ArtifactError(
                "artifact_edit_invalid",
                "Each ordered edit must contain only old_text, new_text, and expected_occurrences.",
                {"operation_index": index},
            )
        old_text = edit.get("old_text")
        new_text = edit.get("new_text")
        expected = edit.get("expected_occurrences")
        if (
            not isinstance(old_text, str)
            or not old_text
            or not isinstance(new_text, str)
            or not isinstance(expected, int)
            or isinstance(expected, bool)
            or not 1 <= expected <= MAX_TEXT_EDIT_OCCURRENCES
        ):
            raise ArtifactError(
                "artifact_edit_invalid",
                "One ordered text edit has invalid bounded values.",
                {"operation_index": index},
            )
        old_text = _normalize_edit_newlines(old_text, newline)
        new_text = _normalize_edit_newlines(new_text, newline)
        try:
            old_bytes = old_text.encode("utf-8", errors="strict")
            new_bytes = new_text.encode("utf-8", errors="strict")
        except UnicodeError as error:
            raise ArtifactError(
                "artifact_edit_invalid",
                "One ordered text edit is not valid UTF-8 text.",
                {"operation_index": index},
            ) from error
        if (
            len(old_bytes) > MAX_TEXT_EDIT_ANCHOR_BYTES
            or len(new_bytes) > MAX_TEXT_EDIT_REPLACEMENT_BYTES
        ):
            raise ArtifactError(
                "artifact_edit_limited",
                "One ordered text edit exceeds its anchor or replacement byte limit.",
                {"operation_index": index},
            )
        if old_text == new_text:
            raise ArtifactError(
                "artifact_edit_invalid",
                "An ordered text edit cannot be a no-op.",
                {"operation_index": index},
            )
        for prior_old, _prior_new, _prior_expected in normalized_edits:
            if old_text == prior_old or old_text in prior_old or prior_old in old_text:
                raise ArtifactError(
                    "artifact_edit_invalid",
                    "Ordered text edits contain conflicting anchors.",
                    {"operation_index": index},
                )
        normalized_edits.append((old_text, new_text, expected))

    replacement_count = insertion_count = deletion_count = occurrence_count = 0
    bytes_removed = bytes_added = 0
    for index, (old_text, new_text, expected) in enumerate(normalized_edits):
        if clock() >= deadline:
            raise ArtifactError(
                "artifact_edit_limited",
                "The text transformation exceeded its time limit.",
            )
        observed = current.count(old_text)
        if observed == 0:
            raise ArtifactError(
                "artifact_edit_anchor_missing",
                "An exact text-edit anchor is missing.",
                {"operation_index": index, "expected_occurrences": expected},
            )
        if observed != expected:
            raise ArtifactError(
                "artifact_edit_anchor_ambiguous",
                "An exact text-edit anchor has an unexpected occurrence count.",
                {
                    "operation_index": index,
                    "expected_occurrences": expected,
                    "observed_occurrences": observed,
                },
            )
        current = current.replace(old_text, new_text)
        if clock() >= deadline:
            raise ArtifactError(
                "artifact_edit_limited",
                "The text transformation exceeded its time limit.",
            )
        occurrence_count += observed
        bytes_removed += len(old_text.encode("utf-8")) * observed
        bytes_added += len(new_text.encode("utf-8")) * observed
        if not new_text:
            deletion_count += 1
        elif (
            new_text.startswith(old_text)
            and (
                old_text.endswith(("\n", "\r\n"))
                or new_text[len(old_text) :].startswith(("\n", "\r\n"))
            )
        ) or (
            new_text.endswith(old_text)
            and (
                old_text.startswith(("\n", "\r\n"))
                or new_text[: -len(old_text)].endswith(("\n", "\r\n"))
            )
        ):
            insertion_count += 1
        else:
            replacement_count += 1
        encoded_size = len(current.encode("utf-8"))
        if encoded_size > MAX_TEXT_EDIT_BYTES:
            raise ArtifactError(
                "artifact_edit_limited",
                "The edited text exceeds the output byte limit.",
                {"limit": MAX_TEXT_EDIT_BYTES, "observed": encoded_size},
            )
    encoded = current.encode("utf-8")
    if clock() >= deadline:
        raise ArtifactError(
            "artifact_edit_limited",
            "The text transformation exceeded its time limit.",
        )
    if encoded == source:
        raise ArtifactError(
            "artifact_edit_invalid", "The ordered text edits produced no change."
        )
    summary = ArtifactTextChangeSummary(
        operation_count=len(normalized_edits),
        replacement_count=replacement_count,
        insertion_count=insertion_count,
        deletion_count=deletion_count,
        occurrence_count=occurrence_count,
        bytes_removed=bytes_removed,
        bytes_added=bytes_added,
        description=(
            f"{len(normalized_edits)} ordered edit"
            f"{'s' if len(normalized_edits) != 1 else ''}: "
            f"{replacement_count} replacement, {insertion_count} insertion, "
            f"{deletion_count} deletion; +{bytes_added}/-{bytes_removed} UTF-8 bytes"
        ),
    )
    return BoundedTextEditResult(
        content=encoded,
        media_type=media_type,
        summary=summary,
    )


def text_edit_media_type(relative_path: str) -> str:
    folded = relative_path.casefold()
    extension = "." + folded.rsplit(".", 1)[-1] if "." in folded else ""
    for media_type, extensions in TEXT_EDIT_ALLOWED_EXTENSIONS:
        if extension in extensions:
            return media_type
    raise ArtifactError(
        "artifact_edit_invalid",
        "This file format does not support bounded text editing.",
        {
            "reason": "format_unsupported",
            "allowed_extensions": tuple(
                extension
                for _media_type, extensions in TEXT_EDIT_ALLOWED_EXTENSIONS
                for extension in extensions
            ),
        },
    )


def _newline_convention(value: str) -> str:
    without_crlf = value.replace("\r\n", "")
    if "\r" in without_crlf:
        raise ArtifactError(
            "artifact_edit_invalid",
            "The file uses an unsupported or mixed newline convention.",
        )
    if "\r\n" in value and "\n" in without_crlf:
        raise ArtifactError(
            "artifact_edit_invalid",
            "The file uses an unsupported or mixed newline convention.",
        )
    return "\r\n" if "\r\n" in value else "\n"


def _normalize_edit_newlines(value: str, newline: str) -> str:
    normalized = value.replace("\r\n", "\n").replace("\r", "\n")
    return normalized if newline == "\n" else normalized.replace("\n", "\r\n")


def _model_text_bytes(content: object) -> bytes:
    """Bound one model-authored text and encode it as UTF-8 with LF newlines."""

    if not isinstance(content, str):
        raise ArtifactError(
            "artifact_invalid_format",
            "Document content must be Unicode text.",
            {"media_type": "text/plain", "allowed_extensions": (".txt", ".md")},
        )
    if not content:
        raise ArtifactError(
            "artifact_invalid_format",
            "Document content must be non-empty.",
            {"media_type": "text/plain", "allowed_extensions": (".txt", ".md")},
        )
    if len(content) > MAX_DOCUMENT_CHARACTERS:
        raise ArtifactError(
            "artifact_quota_exceeded",
            "The model-authored document exceeds its character limit.",
            {
                "scope": "call",
                "limit_kind": "characters",
                "limit": MAX_DOCUMENT_CHARACTERS,
                "attempted": len(content),
            },
        )
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    try:
        encoded = normalized.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ArtifactError(
            "artifact_invalid_format",
            "Document content is not valid UTF-8 text.",
            {"media_type": "text/plain", "allowed_extensions": (".txt", ".md")},
        ) from error
    if len(encoded) > MAX_DOCUMENT_BYTES:
        raise ArtifactError(
            "artifact_quota_exceeded",
            "The model-authored document exceeds its byte limit.",
            {
                "scope": "call",
                "limit_kind": "bytes",
                "limit": MAX_DOCUMENT_BYTES,
                "attempted": len(encoded),
            },
        )
    return encoded


@cache
def _builtin_media_types() -> mimetypes.MimeTypes:
    # Python's built-in table only: system mime files would vary by machine.
    return mimetypes.MimeTypes()


def file_write_media_type(filename: str) -> str:
    """The text media type of a written file: Daita's text formats first, then
    Python's table when it names one of them, otherwise text/plain."""

    try:
        return text_edit_media_type(filename)
    except ArtifactError:
        pass
    guessed = _builtin_media_types().guess_type(filename, strict=True)[0]
    return guessed if guessed in TEXT_EDIT_MEDIA_TYPES else "text/plain"


def render_model_file(
    *,
    content: str,
    filename: str,
    evidence_call_ids: tuple[str, ...],
) -> ArtifactDraft:
    """Render one bounded UTF-8 text file of any extension, LF newlines."""

    media_type = file_write_media_type(filename)
    return ArtifactDraft(
        content=_model_text_bytes(content),
        suggested_filename=canonical_artifact_filename(
            filename, media_type, FILE_WRITE_ALLOWED_EXTENSIONS
        ),
        media_type=media_type,
        sensitivity=Sensitivity.INTERNAL,
        provenance=ArtifactProvenance(
            authorship=ArtifactAuthorship.MODEL_AUTHORED_ANALYSIS,
            evidence_call_ids=evidence_call_ids,
        ),
    )


def render_model_document(
    *,
    content: str,
    format: str,
    filename: str | None,
    evidence_call_ids: tuple[str, ...],
) -> ArtifactDraft:
    """Render one bounded UTF-8 narrative with normalized LF newlines."""

    encoded = _model_text_bytes(content)
    if format == "markdown":
        media_type = "text/markdown"
        requested_filename = filename or "analysis.md"
    elif format == "txt":
        media_type = "text/plain"
        requested_filename = filename or "analysis.txt"
    else:
        raise ArtifactError(
            "artifact_invalid_format",
            "The requested document format is not supported.",
            {
                "media_type": str(format),
                "allowed_extensions": (".md", ".txt"),
            },
        )
    safe_filename = canonical_artifact_filename(
        requested_filename,
        media_type,
        DOCUMENT_ALLOWED_EXTENSIONS,
    )
    return ArtifactDraft(
        content=encoded,
        suggested_filename=safe_filename,
        media_type=media_type,
        sensitivity=Sensitivity.INTERNAL,
        provenance=ArtifactProvenance(
            authorship=ArtifactAuthorship.MODEL_AUTHORED_ANALYSIS,
            evidence_call_ids=evidence_call_ids,
        ),
    )


def render_model_tabular(
    *,
    columns: Sequence[str],
    rows: Sequence[Sequence[object]],
    format: str,
    filename: str | None,
    evidence_call_ids: tuple[str, ...],
    created_at: datetime,
) -> ArtifactDraft:
    """Render one bounded model-authored table without claiming exact-source data."""

    validated_columns = _validated_tabular_columns(
        tuple(columns),
        MAX_MODEL_TABULAR_COLUMNS,
        format_name="model-authored table",
    )
    validated_rows = _validated_model_tabular_rows(validated_columns, rows)
    attempted_input_bytes = len(
        canonical_json({"columns": validated_columns, "rows": validated_rows}).encode(
            "utf-8"
        )
    )
    if attempted_input_bytes > MAX_MODEL_TABULAR_INPUT_BYTES:
        raise ArtifactError(
            "artifact_quota_exceeded",
            "The model-authored table exceeds its input byte limit.",
            {
                "scope": "call",
                "limit_kind": "input_bytes",
                "limit": MAX_MODEL_TABULAR_INPUT_BYTES,
                "attempted": attempted_input_bytes,
            },
        )
    if format == "csv":
        media_type = "text/csv"
        requested_filename = filename or "findings.csv"
        content = render_exact_csv(
            validated_columns,
            validated_rows,
            max_rows=MAX_MODEL_TABULAR_ROWS,
            max_columns=MAX_MODEL_TABULAR_COLUMNS,
            max_bytes=MAX_MODEL_TABULAR_BYTES,
        )
    elif format == "xlsx":
        media_type = XLSX_MEDIA_TYPE
        requested_filename = filename or "findings.xlsx"
        content = render_exact_xlsx(
            validated_columns,
            validated_rows,
            provenance=_ModelXlsxProvenance(
                evidence_call_ids=evidence_call_ids,
                created_at=created_at,
            ),
            max_rows=MAX_MODEL_TABULAR_ROWS,
            max_columns=MAX_MODEL_TABULAR_COLUMNS,
            max_bytes=MAX_MODEL_TABULAR_BYTES,
        )
    elif format == "html":
        media_type = HTML_MEDIA_TYPE
        requested_filename = filename or "findings.html"
        content = _render_model_tabular_html(validated_columns, validated_rows)
    else:
        raise ArtifactError(
            "artifact_invalid_format",
            "The requested model-authored tabular format is not supported.",
            {"allowed_extensions": (".csv", ".xlsx", ".html")},
        )
    if len(content) > MAX_MODEL_TABULAR_BYTES:
        raise ArtifactError(
            "artifact_quota_exceeded",
            "The model-authored table exceeds its artifact byte limit.",
            {
                "scope": "call",
                "limit_kind": "bytes",
                "limit": MAX_MODEL_TABULAR_BYTES,
                "attempted": len(content),
            },
        )
    safe_filename = canonical_artifact_filename(
        requested_filename,
        media_type,
        CSV_ALLOWED_EXTENSIONS + XLSX_ALLOWED_EXTENSIONS + HTML_ALLOWED_EXTENSIONS,
    )
    return ArtifactDraft(
        content=content,
        suggested_filename=safe_filename,
        media_type=media_type,
        sensitivity=Sensitivity.INTERNAL,
        provenance=ArtifactProvenance(
            authorship=ArtifactAuthorship.MODEL_AUTHORED_ANALYSIS,
            evidence_call_ids=evidence_call_ids,
        ),
    )


def _validated_model_tabular_rows(
    columns: tuple[str, ...],
    rows: Sequence[Sequence[object]],
) -> tuple[tuple[object, ...], ...]:
    if isinstance(rows, (str, bytes, bytearray, memoryview)) or not isinstance(
        rows, Sequence
    ):
        raise ArtifactError(
            "artifact_unsupported_value",
            "The model-authored table rows must be a bounded array.",
            {"reason": "not_rows"},
        )
    if len(rows) > MAX_MODEL_TABULAR_ROWS:
        raise ArtifactError(
            "artifact_quota_exceeded",
            "The model-authored table exceeds its row limit.",
            {
                "scope": "call",
                "limit_kind": "rows",
                "limit": MAX_MODEL_TABULAR_ROWS,
                "attempted": len(rows),
            },
        )
    validated: list[tuple[object, ...]] = []
    for row_index, row in enumerate(rows):
        if isinstance(row, (str, bytes, bytearray, memoryview)) or not isinstance(
            row, Sequence
        ):
            raise ArtifactError(
                "artifact_unsupported_value",
                "A model-authored table row is not an array.",
                {"row_index": row_index, "reason": "not_row"},
            )
        values = tuple(row)
        if len(values) != len(columns):
            raise ArtifactError(
                "artifact_unsupported_value",
                "A model-authored table row has an invalid shape.",
                {
                    "row_index": row_index,
                    "reason": "row_shape",
                    "expected_columns": len(columns),
                    "observed_columns": len(values),
                },
            )
        for column_index, value in enumerate(values):
            valid_type = value is None or type(value) in {str, bool, int, float}
            valid_float = type(value) is not float or math.isfinite(value)
            valid_text = type(value) is not str or (
                len(value) <= MAX_MODEL_TABULAR_CELL_CHARACTERS and _valid_utf8(value)
            )
            if not valid_type or not valid_float or not valid_text:
                raise ArtifactError(
                    "artifact_unsupported_value",
                    "A model-authored table contains an unsupported cell value.",
                    {
                        "row_index": row_index,
                        "column_index": column_index,
                        "column_name": columns[column_index],
                        "runtime_type": _safe_runtime_type(value),
                    },
                )
        validated.append(values)
    return tuple(validated)


def _valid_utf8(value: str) -> bool:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _render_model_tabular_html(
    columns: tuple[str, ...],
    rows: tuple[tuple[object, ...], ...],
) -> bytes:
    lines = [
        "<!doctype html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'">',
        "<title>Daita findings</title>",
        "</head>",
        "<body>",
        "<table>",
        "<thead><tr>"
        + "".join(f'<th scope="col">{html_escape(item)}</th>' for item in columns)
        + "</tr></thead>",
        "<tbody>",
    ]
    for row in rows:
        cells: list[str] = []
        for value in row:
            if value is None:
                cells.append('<td data-daita-null="true"></td>')
            elif type(value) is bool:
                cells.append(f"<td>{str(value).lower()}</td>")
            else:
                cells.append(f"<td>{html_escape(str(value))}</td>")
        lines.append("<tr>" + "".join(cells) + "</tr>")
    lines.extend(("</tbody>", "</table>", "</body>", "</html>", ""))
    return "\n".join(lines).encode("utf-8")


class ExactArrowRenderer:
    """Bounded Arrow IPC files with a strict, lossless scalar encoding contract."""

    def __init__(
        self,
        columns: Sequence[str],
        *,
        max_rows: int = MAX_CSV_ROWS,
        max_columns: int = MAX_CSV_COLUMNS,
        max_bytes: int = 16 * 1024 * 1024,
        max_seconds: float = MAX_CSV_SECONDS,
        clock: Callable[[], float] = time_module.monotonic,
        projected_types: Sequence[str | None] | None = None,
    ) -> None:
        for value in (max_rows, max_columns, max_bytes):
            if type(value) is not int or value < 1:
                raise ValueError("Arrow bounds must be positive integers")
        if (
            isinstance(max_seconds, bool)
            or not isinstance(max_seconds, (int, float))
            or not math.isfinite(max_seconds)
            or max_seconds <= 0
        ):
            raise ValueError("Arrow time bound must be finite and positive")
        self.columns = _validated_tabular_columns(
            tuple(columns), max_columns, format_name="Arrow"
        )
        self.row_count = 0
        self.byte_count = 0
        self.column_types: tuple[str, ...] = ()
        self._values: list[list[object]] = [[] for _ in self.columns]
        self._types: list[type | None] = [None for _ in self.columns]
        self._qualifiers: list[object] = [None for _ in self.columns]
        self._decoded_bytes = 0
        self._max_bytes = max_bytes
        self._max_rows = max_rows
        self._clock = clock
        self._deadline = clock() + max_seconds
        self._projected_types = tuple(projected_types or (None for _ in self.columns))
        if len(self._projected_types) != len(self.columns):
            raise ValueError("Arrow projected type metadata must match query columns")

    def _check_time(self) -> None:
        if self._clock() >= self._deadline:
            self.incomplete("time_limit")

    def incomplete(self, reason: str) -> NoReturn:
        raise ArtifactError(
            "artifact_incomplete_export",
            "The exact Arrow export could not be completed within its fixed bounds.",
            {
                "reason": reason,
                "completed_rows": self.row_count,
                "completed_columns": len(self.columns),
                "completed_bytes": self.byte_count,
            },
        )

    def _unsupported(self, value: object, index: int, reason: str) -> NoReturn:
        raise ArtifactError(
            "artifact_unsupported_value",
            "The source contains an unsupported or ambiguous Arrow scalar.",
            {
                "row_index": self.row_count,
                "column_index": index,
                "column_name": self.columns[index],
                "runtime_type": _safe_runtime_type(value),
                "reason": reason,
            },
        )

    def append(self, row: Sequence[object]) -> None:
        self._check_time()
        if self.row_count >= self._max_rows:
            self.incomplete("row_limit")
        if isinstance(row, (str, bytes, bytearray, memoryview)) or len(row) != len(
            self.columns
        ):
            raise ArtifactError(
                "artifact_unsupported_value",
                "The source returned an invalid Arrow row.",
                {"reason": "row_shape"},
            )
        for index, value in enumerate(row):
            if value is not None:
                kind = type(value)
                if kind not in {
                    str,
                    bytes,
                    bool,
                    int,
                    float,
                    Decimal,
                    date,
                    datetime,
                    time,
                }:
                    self._unsupported(value, index, "scalar_type")
                if self._types[index] is not None and self._types[index] is not kind:
                    self._unsupported(value, index, "mixed_scalar_types")
                self._types[index] = kind
                if kind is int and not -(2**63) <= cast(int, value) < 2**63:
                    self._unsupported(value, index, "integer_range")
                if kind is float and not math.isfinite(cast(float, value)):
                    self._unsupported(value, index, "nonfinite_float")
                if kind is str and not _valid_utf8(cast(str, value)):
                    self._unsupported(value, index, "invalid_unicode")
                if kind is Decimal:
                    decimal = cast(Decimal, value)
                    if not decimal.is_finite():
                        self._unsupported(value, index, "nonfinite_decimal")
                    exponent = cast(int, decimal.as_tuple().exponent)
                    if abs(exponent) > 76 or len(decimal.as_tuple().digits) > 76:
                        self._unsupported(value, index, "decimal_range")
                    prior = self._qualifiers[index]
                    if prior is not None and prior != exponent:
                        self._unsupported(value, index, "mixed_decimal_scales")
                    self._qualifiers[index] = exponent
                if kind is time and cast(time, value).tzinfo is not None:
                    self._unsupported(value, index, "timezone_time")
                if kind is datetime:
                    stamp = cast(datetime, value)
                    zone: str | None = None
                    if stamp.tzinfo is not None:
                        key = getattr(stamp.tzinfo, "key", None)
                        offset = stamp.utcoffset()
                        if offset is None:
                            self._unsupported(value, index, "timezone_undefined")
                        offset_seconds = offset.total_seconds()
                        if offset_seconds % 60:
                            self._unsupported(value, index, "timezone_precision")
                        seconds = int(offset_seconds)
                        zone = (
                            key
                            if isinstance(key, str)
                            else (
                                "UTC"
                                if seconds == 0
                                else f"{'+' if seconds > 0 else '-'}{abs(seconds)//3600:02d}:{abs(seconds)%3600//60:02d}"
                            )
                        )
                    qualifier = (zone,)
                    if (
                        self._qualifiers[index] is not None
                        and self._qualifiers[index] != qualifier
                    ):
                        self._unsupported(value, index, "mixed_timezones")
                    self._qualifiers[index] = qualifier
            self._decoded_bytes += sys.getsizeof(value) + 16
            # This includes conservative Python container/scalar residency,
            # independently of the bounded, uncompressed IPC publication.
            if self._decoded_bytes > 128 * 1024 * 1024:
                self.incomplete("decoded_byte_limit")
            self._values[index].append(value)
        self.row_count += 1

    def finish(self) -> bytes:
        self._check_time()
        try:
            pa = import_module("pyarrow")
            ipc = import_module("pyarrow.ipc")
        except ImportError:
            raise ImportError(
                "Exact Arrow exports require the admitted scientific runtime."
            ) from None
        arrays = []
        for index, (values, kind) in enumerate(
            zip(self._values, self._types, strict=True)
        ):
            declared = self._projected_types[index]
            expected = {
                "bool": bool,
                "int2": int,
                "int4": int,
                "int8": int,
                "float4": float,
                "float8": float,
                "numeric": Decimal,
                "text": str,
                "varchar": str,
                "bpchar": str,
                "name": str,
                "bytea": bytes,
                "date": date,
                "time": time,
                "timestamp": datetime,
                "timestamptz": datetime,
            }
            if declared is not None:
                if (
                    declared not in expected
                    or kind is not None
                    and kind is not expected[declared]
                ):
                    self._unsupported(
                        None, index, "projected_type_unsupported_or_inconsistent"
                    )
                kind = expected[declared]
                if declared == "numeric" and self._types[index] is None:
                    self._unsupported(None, index, "decimal_scale_unknown")
                if declared in {"timestamp", "timestamptz"}:
                    qualifier = self._qualifiers[index]
                    if qualifier is None:
                        self._qualifiers[index] = (
                            "UTC" if declared == "timestamptz" else None,
                        )
                    elif (cast(tuple[object], qualifier)[0] is not None) != (
                        declared == "timestamptz"
                    ):
                        self._unsupported(None, index, "timestamp_timezone_mismatch")
            if kind is None:
                data_type = pa.null()
            elif kind is str:
                data_type = pa.string()
            elif kind is bytes:
                data_type = pa.binary()
            elif kind is bool:
                data_type = pa.bool_()
            elif kind is int:
                data_type = {"int2": pa.int16(), "int4": pa.int32()}.get(
                    declared or "", pa.int64()
                )
            elif kind is float:
                data_type = pa.float32() if declared == "float4" else pa.float64()
            elif kind is date:
                data_type = pa.date32()
            elif kind is time:
                data_type = pa.time64("us")
            elif kind is datetime:
                data_type = pa.timestamp(
                    "us", tz=cast(tuple[str | None], self._qualifiers[index])[0]
                )
            elif kind is Decimal:
                scale = -cast(int, self._qualifiers[index])
                precision = max(
                    1,
                    scale,
                    *(
                        len(cast(Decimal, value).as_tuple().digits)
                        for value in values
                        if value is not None
                    ),
                )
                data_type = (
                    pa.decimal128(precision, scale)
                    if precision <= 38 and abs(scale) <= 38
                    else pa.decimal256(precision, scale)
                )
            else:
                raise AssertionError("unqualified Arrow scalar")
            try:
                array = pa.array(values, type=data_type, from_pandas=False, safe=True)
            except (pa.ArrowException, ValueError, OverflowError):
                self._unsupported(None, index, "scalar_encoding")
            if (
                kind in {bool, int, float, Decimal, str, bytes, date, time}
                and array.to_pylist() != values
            ):
                self._unsupported(None, index, "scalar_encoding_loss")
            arrays.append(array)
        table = pa.Table.from_arrays(
            arrays, names=self.columns
        ).replace_schema_metadata({b"daita.scalar_encoding": b"1"})
        if table.nbytes > self._max_bytes:
            self.incomplete("byte_limit")
        self.column_types = tuple(str(field.type) for field in table.schema)
        owner = self

        class BoundedBuffer(BytesIO):
            def write(self, data) -> int:
                if self.tell() + len(data) > owner._max_bytes:
                    owner.incomplete("byte_limit")
                return super().write(data)

        buffer = BoundedBuffer()
        with ipc.new_file(buffer, table.schema) as writer:
            writer.write_table(table, max_chunksize=4096)
        self._check_time()
        content = buffer.getvalue()
        self.byte_count = len(content)
        if self.byte_count > self._max_bytes:
            self.incomplete("byte_limit")
        return content


def arrow_schema(content: bytes) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Inspect metadata from a framework-rendered IPC file without projecting rows."""
    pa = import_module("pyarrow")
    ipc = import_module("pyarrow.ipc")
    with ipc.open_file(pa.BufferReader(content)) as reader:
        return tuple(reader.schema.names), tuple(
            str(field.type) for field in reader.schema
        )


class ExactCsvRenderer:
    """Incrementally render one complete typed result into the frozen CSV dialect."""

    def __init__(
        self,
        columns: Sequence[str],
        *,
        max_rows: int = MAX_CSV_ROWS,
        max_columns: int = MAX_CSV_COLUMNS,
        max_bytes: int = MAX_CSV_BYTES,
        max_seconds: float = MAX_CSV_SECONDS,
        clock: Callable[[], float] = time_module.monotonic,
    ) -> None:
        for value, name in (
            (max_rows, "max_rows"),
            (max_columns, "max_columns"),
            (max_bytes, "max_bytes"),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            not isinstance(max_seconds, (int, float))
            or isinstance(max_seconds, bool)
            or not math.isfinite(float(max_seconds))
            or float(max_seconds) <= 0
        ):
            raise ValueError("max_seconds must be finite and positive")
        if not callable(clock):
            raise TypeError("clock must be callable")

        self._clock = clock
        self._deadline = clock() + float(max_seconds)
        self._max_rows = max_rows
        self._max_bytes = max_bytes
        self._columns = _validated_csv_columns(tuple(columns), max_columns)
        self._rows = 0
        self._content = bytearray()
        self._check_time()
        self._append_record(
            tuple(
                _quoted_csv_text(column, protect_backslash=False)
                for column in self._columns
            ),
            reason="byte_limit",
        )

    @property
    def columns(self) -> tuple[str, ...]:
        return self._columns

    @property
    def row_count(self) -> int:
        return self._rows

    @property
    def byte_count(self) -> int:
        return len(self._content)

    def append(self, row: Sequence[object]) -> None:
        """Append one complete source row or fail without returning partial bytes."""

        self._check_time()
        if self._rows >= self._max_rows:
            self.incomplete("row_limit")
        if isinstance(row, (str, bytes, bytearray, memoryview)) or not isinstance(
            row, Sequence
        ):
            raise ArtifactError(
                "artifact_unsupported_value",
                "The source returned a non-tabular CSV row.",
                {
                    "row_index": self._rows,
                    "column_index": 0,
                    "column_name": self._columns[0],
                    "runtime_type": _safe_runtime_type(row),
                },
            )
        values = tuple(row)
        if len(values) != len(self._columns):
            raise ArtifactError(
                "artifact_unsupported_value",
                "The source returned a CSV row with an invalid shape.",
                {
                    "row_index": self._rows,
                    "column_index": 0,
                    "column_name": self._columns[0],
                    "runtime_type": _safe_runtime_type(row),
                },
            )
        fields = tuple(
            _csv_scalar(
                value,
                row_index=self._rows,
                column_index=index,
                column_name=self._columns[index],
            )
            for index, value in enumerate(values)
        )
        self._check_time()
        self._append_record(fields, reason="byte_limit")
        self._rows += 1

    def incomplete(self, reason: str) -> None:
        """Report that source completion could not be proven."""

        raise ArtifactError(
            "artifact_incomplete_export",
            "The exact CSV export could not be completed within its fixed bounds.",
            {
                "reason": reason,
                "completed_rows": self._rows,
                "completed_columns": len(self._columns),
                "completed_bytes": len(self._content),
            },
        )

    def finish(self) -> bytes:
        """Return bytes only after the caller has exhausted the source cursor."""

        self._check_time()
        return bytes(self._content)

    def _append_record(self, fields: tuple[str, ...], *, reason: str) -> None:
        try:
            encoded = (",".join(fields) + "\r\n").encode("utf-8")
        except UnicodeEncodeError as error:
            raise ArtifactError(
                "artifact_unsupported_value",
                "The source returned text that cannot be encoded losslessly as UTF-8.",
                {
                    "row_index": self._rows,
                    "column_index": 0,
                    "column_name": self._columns[0],
                    "runtime_type": "str",
                },
            ) from error
        attempted = len(self._content) + len(encoded)
        if attempted > self._max_bytes:
            self.incomplete(reason)
        self._content.extend(encoded)

    def _check_time(self) -> None:
        if self._clock() >= self._deadline:
            self.incomplete("time_limit")


@dataclass(frozen=True, slots=True)
class ExactXlsxProvenance:
    """Runtime-owned safe facts used by the fixed XLSX provenance sheet."""

    source_id: str
    resource_ids: tuple[str, ...]
    sql_fingerprint: str
    parameters_sha256: str
    sensitivity: Sensitivity
    created_at: datetime

    def __post_init__(self) -> None:
        for value, name in (
            (self.source_id, "source_id"),
            (self.sql_fingerprint, "sql_fingerprint"),
            (self.parameters_sha256, "parameters_sha256"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"XLSX provenance {name} must be non-empty text")
        if not self.sql_fingerprint.startswith("sha256:"):
            raise ValueError("XLSX provenance sql_fingerprint must use sha256")
        if not self.parameters_sha256.startswith("sha256:"):
            raise ValueError("XLSX provenance parameters_sha256 must use sha256")
        resource_ids = tuple(sorted(self.resource_ids))
        if not resource_ids or len(resource_ids) > 64:
            raise ValueError("XLSX provenance resources exceed their bound")
        if len(set(resource_ids)) != len(resource_ids) or not all(resource_ids):
            raise ValueError("XLSX provenance resources are invalid")
        if not isinstance(self.sensitivity, Sensitivity):
            raise TypeError("XLSX provenance sensitivity must be Sensitivity")
        if self.sensitivity is Sensitivity.UNKNOWN:
            raise ValueError("XLSX provenance sensitivity must be resolved")
        if (
            not isinstance(self.created_at, datetime)
            or self.created_at.tzinfo is None
            or self.created_at.utcoffset() is None
        ):
            raise ValueError("XLSX provenance created_at must be timezone-aware")
        object.__setattr__(self, "resource_ids", resource_ids)
        object.__setattr__(
            self,
            "created_at",
            self.created_at.astimezone(UTC).replace(microsecond=0),
        )


@dataclass(frozen=True, slots=True)
class _ModelXlsxProvenance:
    """Runtime-owned facts embedded in one model-authored tabular workbook."""

    evidence_call_ids: tuple[str, ...]
    created_at: datetime

    def __post_init__(self) -> None:
        evidence = tuple(self.evidence_call_ids)
        if (
            not evidence
            or len(evidence) > 16
            or len(evidence) != len(set(evidence))
            or any(
                not isinstance(item, str)
                or not item
                or len(item) > 256
                or any(character in "\r\n\x00" for character in item)
                for item in evidence
            )
        ):
            raise ValueError("model XLSX evidence call IDs are invalid")
        if (
            not isinstance(self.created_at, datetime)
            or self.created_at.tzinfo is None
            or self.created_at.utcoffset() is None
        ):
            raise ValueError("model XLSX created_at must be timezone-aware")
        object.__setattr__(self, "evidence_call_ids", evidence)
        object.__setattr__(
            self,
            "created_at",
            self.created_at.astimezone(UTC).replace(microsecond=0),
        )


@dataclass(frozen=True, slots=True)
class ExactXlsxData:
    """Typed values from the one fixed Daita XLSX Data worksheet."""

    columns: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]


class ExactXlsxRenderer:
    """Render one literal-only deterministic workbook with fixed provenance."""

    def __init__(
        self,
        columns: Sequence[str],
        *,
        provenance: ExactXlsxProvenance | _ModelXlsxProvenance,
        max_rows: int = MAX_XLSX_ROWS,
        max_columns: int = MAX_XLSX_COLUMNS,
        max_bytes: int = MAX_XLSX_BYTES,
        max_uncompressed_bytes: int = MAX_XLSX_UNCOMPRESSED_BYTES,
        max_members: int = MAX_XLSX_MEMBERS,
        max_seconds: float = MAX_XLSX_SECONDS,
        clock: Callable[[], float] = time_module.monotonic,
    ) -> None:
        for value, name in (
            (max_rows, "max_rows"),
            (max_columns, "max_columns"),
            (max_bytes, "max_bytes"),
            (max_uncompressed_bytes, "max_uncompressed_bytes"),
            (max_members, "max_members"),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            not isinstance(max_seconds, (int, float))
            or isinstance(max_seconds, bool)
            or not math.isfinite(float(max_seconds))
            or float(max_seconds) <= 0
        ):
            raise ValueError("max_seconds must be finite and positive")
        if not callable(clock):
            raise TypeError("clock must be callable")
        if not isinstance(provenance, (ExactXlsxProvenance, _ModelXlsxProvenance)):
            raise TypeError("provenance must be a supported XLSX provenance record")

        self._clock = clock
        self._deadline = clock() + float(max_seconds)
        self._max_rows = max_rows
        self._max_bytes = max_bytes
        self._max_uncompressed_bytes = max_uncompressed_bytes
        self._max_members = max_members
        self._columns = _validated_tabular_columns(
            tuple(columns), max_columns, format_name="XLSX"
        )
        self._provenance = provenance
        self._rows = 0
        self._content = b""
        self._closed = False
        self._check_time()

        xlsxwriter = _load_xlsxwriter()
        self._buffer = BytesIO()
        self._workbook = xlsxwriter.Workbook(
            self._buffer,
            {
                "in_memory": True,
                "strings_to_formulas": False,
                "strings_to_urls": False,
            },
        )
        exact_source = isinstance(provenance, ExactXlsxProvenance)
        self._authorship = (
            ArtifactAuthorship.EXACT_SOURCE_DATA
            if exact_source
            else ArtifactAuthorship.MODEL_AUTHORED_ANALYSIS
        )
        self._workbook.set_properties(
            {
                "title": (
                    "Daita exact tabular export"
                    if exact_source
                    else "Daita model-authored table"
                ),
                "subject": "Exact source data" if exact_source else "Derived analysis",
                "author": "Daita",
                "company": "Daita",
                "comments": "Deterministic literal-only workbook",
                "created": provenance.created_at,
                "modified": provenance.created_at,
            }
        )
        self._data = self._workbook.add_worksheet("Data")
        self._provenance_sheet = self._workbook.add_worksheet("Provenance")
        self._date_format = self._workbook.add_format({"num_format": "yyyy-mm-dd"})
        for column_index, column in enumerate(self._columns):
            _write_xlsx_text(
                self._data,
                0,
                column_index,
                column,
                row_index=-1,
                column_name=column,
            )

    @property
    def columns(self) -> tuple[str, ...]:
        return self._columns

    @property
    def row_count(self) -> int:
        return self._rows

    @property
    def byte_count(self) -> int:
        return len(self._content)

    def append(self, row: Sequence[object]) -> None:
        self._check_open()
        self._check_time()
        if self._rows >= self._max_rows:
            self.incomplete("row_limit")
        if isinstance(row, (str, bytes, bytearray, memoryview)) or not isinstance(
            row, Sequence
        ):
            raise _unsupported_xlsx_value(
                row,
                self._rows,
                0,
                self._columns[0],
                message="The source returned a non-tabular XLSX row.",
            )
        values = tuple(row)
        if len(values) != len(self._columns):
            raise _unsupported_xlsx_value(
                row,
                self._rows,
                0,
                self._columns[0],
                message="The source returned an XLSX row with an invalid shape.",
            )
        for column_index, value in enumerate(values):
            _write_xlsx_scalar(
                self._data,
                self._rows + 1,
                column_index,
                value,
                date_format=self._date_format,
                row_index=self._rows,
                column_name=self._columns[column_index],
            )
        self._rows += 1
        self._check_time()

    def incomplete(self, reason: str) -> None:
        raise ArtifactError(
            "artifact_incomplete_export",
            "The exact XLSX export could not be completed within its fixed bounds.",
            {
                "reason": reason,
                "completed_rows": self._rows,
                "completed_columns": len(self._columns),
                "completed_bytes": len(self._content),
            },
        )

    def finish(self) -> bytes:
        self._check_open()
        self._check_time()
        columns_json = canonical_json(self._columns)
        if isinstance(self._provenance, ExactXlsxProvenance):
            provenance_rows: tuple[tuple[str, object], ...] = (
                ("Key", "Value"),
                ("Authorship", ArtifactAuthorship.EXACT_SOURCE_DATA.value),
                ("Source ID", self._provenance.source_id),
                ("Resources", canonical_json(self._provenance.resource_ids)),
                ("SQL Fingerprint", self._provenance.sql_fingerprint),
                ("Parameters SHA-256", self._provenance.parameters_sha256),
                (
                    "Columns SHA-256",
                    "sha256:" + sha256(columns_json.encode("utf-8")).hexdigest(),
                ),
                ("Column Count", len(self._columns)),
                ("Row Count", self._rows),
                ("Sensitivity", self._provenance.sensitivity.value),
                ("Created At", _utc_z(self._provenance.created_at)),
            )
        else:
            provenance_rows = (
                ("Key", "Value"),
                ("Authorship", ArtifactAuthorship.MODEL_AUTHORED_ANALYSIS.value),
                (
                    "Evidence Call IDs",
                    canonical_json(self._provenance.evidence_call_ids),
                ),
                (
                    "Columns SHA-256",
                    "sha256:" + sha256(columns_json.encode("utf-8")).hexdigest(),
                ),
                ("Column Count", len(self._columns)),
                ("Row Count", self._rows),
                ("Created At", _utc_z(self._provenance.created_at)),
            )
        for row_index, (key, value) in enumerate(provenance_rows):
            _write_xlsx_text(
                self._provenance_sheet,
                row_index,
                0,
                key,
                row_index=row_index,
                column_name="Key",
            )
            if type(value) is int:
                self._provenance_sheet.write_number(row_index, 1, value)
            else:
                assert isinstance(value, str)
                _write_xlsx_text(
                    self._provenance_sheet,
                    row_index,
                    1,
                    value,
                    row_index=row_index,
                    column_name="Value",
                )
        self._workbook.close()
        self._closed = True
        self._content = self._buffer.getvalue()
        if len(self._content) > self._max_bytes:
            self.incomplete("byte_limit")
        self._check_time()
        try:
            verify_exact_xlsx(
                self._content,
                max_bytes=self._max_bytes,
                max_uncompressed_bytes=self._max_uncompressed_bytes,
                max_members=self._max_members,
                expected_authorship=self._authorship,
            )
        except ArtifactError as error:
            reason = error.details.get("reason")
            raise ArtifactError(
                "artifact_incomplete_export",
                "The exact XLSX package failed bounded verification.",
                {
                    "reason": reason if isinstance(reason, str) else "invalid_package",
                    "completed_rows": self._rows,
                    "completed_columns": len(self._columns),
                    "completed_bytes": len(self._content),
                },
            ) from error
        self._check_time()
        return self._content

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("exact XLSX renderer is already closed")

    def _check_time(self) -> None:
        if self._clock() >= self._deadline:
            self.incomplete("time_limit")


def render_exact_xlsx(
    columns: Sequence[str],
    rows: Iterable[Sequence[object]],
    *,
    provenance: ExactXlsxProvenance | _ModelXlsxProvenance,
    max_rows: int = MAX_XLSX_ROWS,
    max_columns: int = MAX_XLSX_COLUMNS,
    max_bytes: int = MAX_XLSX_BYTES,
    max_uncompressed_bytes: int = MAX_XLSX_UNCOMPRESSED_BYTES,
    max_members: int = MAX_XLSX_MEMBERS,
    max_seconds: float = MAX_XLSX_SECONDS,
    clock: Callable[[], float] = time_module.monotonic,
) -> bytes:
    """Render an exhausted typed iterable as one verified deterministic workbook."""

    renderer = ExactXlsxRenderer(
        columns,
        provenance=provenance,
        max_rows=max_rows,
        max_columns=max_columns,
        max_bytes=max_bytes,
        max_uncompressed_bytes=max_uncompressed_bytes,
        max_members=max_members,
        max_seconds=max_seconds,
        clock=clock,
    )
    for row in rows:
        renderer.append(row)
    return renderer.finish()


def verify_exact_xlsx(
    content: bytes,
    *,
    max_bytes: int = MAX_XLSX_BYTES,
    max_uncompressed_bytes: int = MAX_XLSX_UNCOMPRESSED_BYTES,
    max_members: int = MAX_XLSX_MEMBERS,
    expected_authorship: ArtifactAuthorship = ArtifactAuthorship.EXACT_SOURCE_DATA,
) -> None:
    """Fail closed unless bytes match Daita's fixed safe XLSX package."""

    if expected_authorship not in {
        ArtifactAuthorship.EXACT_SOURCE_DATA,
        ArtifactAuthorship.MODEL_AUTHORED_ANALYSIS,
    }:
        raise ValueError("expected XLSX authorship is unsupported")
    if not isinstance(content, bytes) or not content:
        _invalid_xlsx("invalid_package", completed_bytes=0)
    if len(content) > max_bytes:
        _invalid_xlsx("byte_limit", completed_bytes=len(content))
    try:
        with ZipFile(BytesIO(content), "r") as archive:
            infos = archive.infolist()
            names = tuple(item.filename for item in infos)
            if len(infos) > max_members:
                _invalid_xlsx("member_limit", completed_bytes=len(content))
            if len(names) != len(set(names)):
                _invalid_xlsx("duplicate_member", completed_bytes=len(content))
            if names != _XLSX_MEMBER_ORDER:
                _invalid_xlsx("unexpected_members", completed_bytes=len(content))
            if archive.comment:
                _invalid_xlsx("archive_comment", completed_bytes=len(content))
            uncompressed = 0
            parsed: dict[str, ElementTree.Element] = {}
            for info in infos:
                if _unsafe_zip_name(info.filename):
                    _invalid_xlsx("unsafe_member_name", completed_bytes=len(content))
                if info.is_dir() or info.compress_type != ZIP_DEFLATED:
                    _invalid_xlsx("invalid_member_type", completed_bytes=len(content))
                if info.flag_bits & 0x1:
                    _invalid_xlsx("encrypted_member", completed_bytes=len(content))
                if info.date_time != _XLSX_TIMESTAMP or info.extra or info.comment:
                    _invalid_xlsx(
                        "nondeterministic_member", completed_bytes=len(content)
                    )
                mode = info.external_attr >> 16
                if stat.S_IFMT(mode) == stat.S_IFLNK:
                    _invalid_xlsx("symlink_member", completed_bytes=len(content))
                uncompressed += info.file_size
                if uncompressed > max_uncompressed_bytes:
                    _invalid_xlsx(
                        "uncompressed_byte_limit", completed_bytes=len(content)
                    )
                raw = archive.read(info)
                if info.filename.endswith((".xml", ".rels")):
                    upper = raw.upper()
                    if b"<!DOCTYPE" in upper or b"<!ENTITY" in upper:
                        _invalid_xlsx("unsafe_xml", completed_bytes=len(content))
                    try:
                        parsed[info.filename] = ElementTree.fromstring(raw)
                    except ElementTree.ParseError:
                        _invalid_xlsx("invalid_xml", completed_bytes=len(content))
    except (BadZipFile, OSError, RuntimeError, ValueError) as error:
        if isinstance(error, ArtifactError):
            raise
        raise ArtifactError(
            "artifact_incomplete_export",
            "The exact XLSX package failed bounded verification.",
            {
                "reason": "invalid_package",
                "completed_rows": 0,
                "completed_columns": 0,
                "completed_bytes": len(content) if isinstance(content, bytes) else 0,
            },
        ) from error

    workbook = parsed["xl/workbook.xml"]
    sheets = workbook.find(f"{{{_SPREADSHEET_NAMESPACE}}}sheets")
    sheet_nodes = () if sheets is None else tuple(sheets)
    if tuple(node.get("name") for node in sheet_nodes) != ("Data", "Provenance"):
        _invalid_xlsx("invalid_sheets", completed_bytes=len(content))
    if any(node.get("state", "visible") != "visible" for node in sheet_nodes):
        _invalid_xlsx("hidden_sheet", completed_bytes=len(content))
    if workbook.find(f"{{{_SPREADSHEET_NAMESPACE}}}definedNames") is not None:
        _invalid_xlsx("defined_names", completed_bytes=len(content))

    for name in ("xl/worksheets/sheet1.xml", "xl/worksheets/sheet2.xml"):
        for node in parsed[name].iter():
            local_name = node.tag.rsplit("}", 1)[-1]
            if local_name == "f" or local_name in _PROHIBITED_WORKSHEET_ELEMENTS:
                _invalid_xlsx("unsafe_worksheet", completed_bytes=len(content))

    for name, expected in _XLSX_RELATIONSHIPS.items():
        relationships = parsed[name].findall(
            f"{{{_RELATIONSHIP_NAMESPACE}}}Relationship"
        )
        actual = tuple(
            (relationship.get("Type"), relationship.get("Target"))
            for relationship in relationships
        )
        for relationship in relationships:
            relation_type = relationship.get("Type", "").casefold()
            if relationship.get("TargetMode", "").casefold() == "external" or any(
                prohibited in relation_type
                for prohibited in ("hyperlink", "externallink", "oleobject")
            ):
                _invalid_xlsx("external_relationship", completed_bytes=len(content))
        if actual != expected:
            _invalid_xlsx("unexpected_relationship", completed_bytes=len(content))

    content_types = parsed["[Content_Types].xml"]
    for node in content_types:
        content_type = node.get("ContentType", "").casefold()
        if any(
            prohibited in content_type
            for prohibited in ("macro", "vba", "activex", "oleobject")
        ):
            _invalid_xlsx("unsafe_content_type", completed_bytes=len(content))

    core = parsed["docProps/core.xml"]
    expected_title, expected_subject = (
        ("Daita exact tabular export", "Exact source data")
        if expected_authorship is ArtifactAuthorship.EXACT_SOURCE_DATA
        else ("Daita model-authored table", "Derived analysis")
    )
    if (
        core.findtext(f"{{{_DC_NAMESPACE}}}title") != expected_title
        or core.findtext(f"{{{_DC_NAMESPACE}}}subject") != expected_subject
        or core.findtext(f"{{{_DC_NAMESPACE}}}creator") != "Daita"
        or core.findtext(f"{{{_DC_NAMESPACE}}}description")
        != "Deterministic literal-only workbook"
        or core.findtext(f"{{{_CORE_NAMESPACE}}}lastModifiedBy") != "Daita"
    ):
        _invalid_xlsx("workbook_properties", completed_bytes=len(content))
    created = core.findtext(f"{{{_DCTERMS_NAMESPACE}}}created")
    modified = core.findtext(f"{{{_DCTERMS_NAMESPACE}}}modified")
    if (
        created != modified
        or not isinstance(created, str)
        or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", created)
    ):
        _invalid_xlsx("workbook_time", completed_bytes=len(content))

    app = parsed["docProps/app.xml"]
    if (
        app.findtext(f"{{{_EXTENDED_PROPERTIES_NAMESPACE}}}Application")
        != "Microsoft Excel"
        or app.findtext(f"{{{_EXTENDED_PROPERTIES_NAMESPACE}}}Company") != "Daita"
        or app.findtext(f"{{{_EXTENDED_PROPERTIES_NAMESPACE}}}DocSecurity") != "0"
    ):
        _invalid_xlsx("extended_properties", completed_bytes=len(content))

    styles = parsed["xl/styles.xml"]
    number_formats = styles.find(f"{{{_SPREADSHEET_NAMESPACE}}}numFmts")
    format_codes = (
        ()
        if number_formats is None
        else tuple(item.get("formatCode") for item in number_formats)
    )
    if format_codes not in {(), ("yyyy-mm-dd",)}:
        _invalid_xlsx("locale_sensitive_format", completed_bytes=len(content))

    shared_root = parsed["xl/sharedStrings.xml"]
    shared_strings = tuple(
        "".join(node.itertext())
        for node in shared_root.findall(f"{{{_SPREADSHEET_NAMESPACE}}}si")
    )
    provenance_values = _xlsx_provenance_values(
        parsed["xl/worksheets/sheet2.xml"],
        shared_strings,
    )
    if provenance_values.get("Authorship") != expected_authorship.value:
        _invalid_xlsx("authorship_mismatch", completed_bytes=len(content))


def read_exact_xlsx_data(
    content: bytes,
    *,
    max_rows: int = MAX_XLSX_ROWS,
    max_columns: int = MAX_XLSX_COLUMNS,
    max_seconds: float = MAX_XLSX_SECONDS,
    clock: Callable[[], float] = time_module.monotonic,
    expected_authorship: ArtifactAuthorship = ArtifactAuthorship.EXACT_SOURCE_DATA,
) -> ExactXlsxData:
    """Read only the fixed, verified Daita XLSX Data worksheet."""

    if (
        not isinstance(max_rows, int)
        or isinstance(max_rows, bool)
        or max_rows < 1
        or not isinstance(max_columns, int)
        or isinstance(max_columns, bool)
        or max_columns < 1
    ):
        raise ValueError("XLSX read bounds must be positive integers")
    if (
        not isinstance(max_seconds, (int, float))
        or isinstance(max_seconds, bool)
        or not math.isfinite(float(max_seconds))
        or float(max_seconds) <= 0
    ):
        raise ValueError("XLSX read time bound must be finite and positive")
    deadline = clock() + float(max_seconds)
    verify_exact_xlsx(content, expected_authorship=expected_authorship)
    if clock() >= deadline:
        _xlsx_read_failed("time_limit")
    try:
        with ZipFile(BytesIO(content), "r") as archive:
            shared_root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
            sheet_root = ElementTree.fromstring(
                archive.read("xl/worksheets/sheet1.xml")
            )
            provenance_root = ElementTree.fromstring(
                archive.read("xl/worksheets/sheet2.xml")
            )
    except (BadZipFile, KeyError, OSError, ElementTree.ParseError) as error:
        raise ArtifactError(
            "artifact_invalid_format",
            "The XLSX artifact does not match Daita's fixed workbook format.",
            {"media_type": XLSX_MEDIA_TYPE, "reason": "invalid_package"},
        ) from error
    shared_strings = tuple(
        "".join(node.itertext())
        for node in shared_root.findall(f"{{{_SPREADSHEET_NAMESPACE}}}si")
    )
    sheet_data = sheet_root.find(f"{{{_SPREADSHEET_NAMESPACE}}}sheetData")
    if sheet_data is None:
        _xlsx_read_failed("missing_data_sheet")
    total_rows = _xlsx_provenance_row_count(provenance_root, shared_strings)
    if total_rows > max_rows:
        _xlsx_read_failed("row_limit")
    parsed_rows: dict[int, tuple[object, ...]] = {}
    for row_node in sheet_data.findall(f"{{{_SPREADSHEET_NAMESPACE}}}row"):
        if clock() >= deadline:
            _xlsx_read_failed("time_limit")
        raw_row_number = row_node.get("r")
        if raw_row_number is None or not raw_row_number.isdecimal():
            _xlsx_read_failed("invalid_row_reference")
        row_number = int(raw_row_number)
        if not 1 <= row_number <= total_rows + 1 or row_number in parsed_rows:
            _xlsx_read_failed("invalid_row_reference")
        values: dict[int, object] = {}
        for cell in row_node.findall(f"{{{_SPREADSHEET_NAMESPACE}}}c"):
            reference = cell.get("r", "")
            column_index = _xlsx_column_index(reference)
            if _xlsx_row_index(reference) != row_number:
                _xlsx_read_failed("invalid_cell_reference")
            if column_index >= max_columns:
                _xlsx_read_failed("column_limit")
            if column_index in values:
                _xlsx_read_failed("duplicate_cell")
            values[column_index] = _xlsx_cell_value(cell, shared_strings)
        width = max(values, default=-1) + 1
        parsed_rows[row_number] = tuple(values.get(index) for index in range(width))
    if 1 not in parsed_rows:
        _xlsx_read_failed("missing_header")
    raw_columns = parsed_rows[1]
    if not raw_columns or any(not isinstance(item, str) for item in raw_columns):
        _xlsx_read_failed("invalid_header")
    columns = _validated_tabular_columns(
        cast(tuple[str, ...], raw_columns),
        max_columns,
        format_name="XLSX",
    )
    rows = tuple(
        tuple((*row, *(None for _ in range(len(columns) - len(row)))))
        for row_number in range(2, total_rows + 2)
        for row in (parsed_rows.get(row_number, ()),)
    )
    if any(len(row) > len(columns) for row in rows):
        _xlsx_read_failed("invalid_row_shape")
    return ExactXlsxData(columns=columns, rows=rows)


def _xlsx_cell_value(
    cell: ElementTree.Element,
    shared_strings: tuple[str, ...],
) -> object:
    value = cell.findtext(f"{{{_SPREADSHEET_NAMESPACE}}}v")
    cell_type = cell.get("t")
    if value is None:
        return None
    if cell_type == "s":
        try:
            return shared_strings[int(value)]
        except (IndexError, ValueError) as error:
            raise ArtifactError(
                "artifact_invalid_format",
                "The XLSX artifact contains an invalid shared-string reference.",
                {"media_type": XLSX_MEDIA_TYPE, "reason": "invalid_shared_string"},
            ) from error
    if cell_type == "b":
        if value not in {"0", "1"}:
            _xlsx_read_failed("invalid_boolean")
        return value == "1"
    if cell_type not in {None, "n"}:
        _xlsx_read_failed("unsupported_cell_type")
    try:
        number: int | float = (
            int(value) if re.fullmatch(r"-?[0-9]+", value) else float(value)
        )
    except ValueError as error:
        raise ArtifactError(
            "artifact_invalid_format",
            "The XLSX artifact contains an invalid numeric cell.",
            {"media_type": XLSX_MEDIA_TYPE, "reason": "invalid_number"},
        ) from error
    if isinstance(number, float) and not math.isfinite(number):
        _xlsx_read_failed("invalid_number")
    if cell.get("s") == "1":
        if isinstance(number, float) and not number.is_integer():
            _xlsx_read_failed("invalid_date")
        try:
            return date(1899, 12, 30) + timedelta(days=int(number))
        except (OverflowError, ValueError) as error:
            raise ArtifactError(
                "artifact_invalid_format",
                "The XLSX artifact contains an invalid date cell.",
                {"media_type": XLSX_MEDIA_TYPE, "reason": "invalid_date"},
            ) from error
    return number


def _xlsx_column_index(reference: str) -> int:
    match = re.fullmatch(r"([A-Z]+)[1-9][0-9]*", reference)
    if match is None:
        _xlsx_read_failed("invalid_cell_reference")
    result = 0
    for character in match.group(1):
        result = result * 26 + ord(character) - ord("A") + 1
    return result - 1


def _xlsx_row_index(reference: str) -> int:
    match = re.fullmatch(r"[A-Z]+([1-9][0-9]*)", reference)
    if match is None:
        _xlsx_read_failed("invalid_cell_reference")
    return int(match.group(1))


def _xlsx_provenance_row_count(
    root: ElementTree.Element,
    shared_strings: tuple[str, ...],
) -> int:
    values = _xlsx_provenance_values(root, shared_strings)
    row_count = values.get("Row Count")
    if type(row_count) is not int or row_count < 0:
        _xlsx_read_failed("invalid_provenance_row_count")
    return cast(int, row_count)


def _xlsx_provenance_values(
    root: ElementTree.Element,
    shared_strings: tuple[str, ...],
) -> dict[str, object]:
    sheet_data = root.find(f"{{{_SPREADSHEET_NAMESPACE}}}sheetData")
    if sheet_data is None:
        _xlsx_read_failed("missing_provenance_sheet")
    values_by_key: dict[str, object] = {}
    for row in sheet_data.findall(f"{{{_SPREADSHEET_NAMESPACE}}}row"):
        cells = row.findall(f"{{{_SPREADSHEET_NAMESPACE}}}c")
        values = tuple(_xlsx_cell_value(cell, shared_strings) for cell in cells)
        if values == ("Key", "Value"):
            continue
        if (
            len(values) != 2
            or not isinstance(values[0], str)
            or not values[0]
            or values[0] in values_by_key
        ):
            _xlsx_read_failed("invalid_provenance_shape")
        values_by_key[values[0]] = values[1]
    return values_by_key


def _xlsx_read_failed(reason: str) -> NoReturn:
    raise ArtifactError(
        "artifact_invalid_format",
        "The XLSX artifact does not match Daita's fixed workbook format.",
        {"media_type": XLSX_MEDIA_TYPE, "reason": reason},
    )


def _load_xlsxwriter() -> Any:
    try:
        module = import_module("xlsxwriter")
    except (ImportError, AttributeError) as error:
        raise ImportError(
            "Daita's XLSX runtime dependency is unavailable. " f"{repair_guidance()}"
        ) from error
    if not callable(getattr(module, "Workbook", None)) or not str(
        getattr(module, "__version__", "")
    ).startswith("3."):
        raise ImportError(
            "Daita's XLSX runtime dependency is unavailable. " f"{repair_guidance()}"
        )
    return module


def _write_xlsx_scalar(
    worksheet: Any,
    row: int,
    column: int,
    value: object,
    *,
    date_format: Any,
    row_index: int,
    column_name: str,
) -> None:
    if value is None:
        return
    if type(value) is str:
        _write_xlsx_text(
            worksheet,
            row,
            column,
            value,
            row_index=row_index,
            column_name=column_name,
        )
        return
    if type(value) is bool:
        worksheet.write_boolean(row, column, value)
        return
    if type(value) is int:
        digits = len(str(abs(value)))
        if digits <= 15 and abs(value) <= 9_007_199_254_740_991:
            worksheet.write_number(row, column, value)
        else:
            _write_xlsx_text(
                worksheet,
                row,
                column,
                str(value),
                row_index=row_index,
                column_name=column_name,
            )
        return
    if type(value) is float:
        if math.isfinite(value):
            worksheet.write_number(row, column, value)
            return
        raise _unsupported_xlsx_value(value, row_index, column, column_name)
    if type(value) is Decimal:
        if value.is_finite():
            _write_xlsx_text(
                worksheet,
                row,
                column,
                format(value, "f"),
                row_index=row_index,
                column_name=column_name,
            )
            return
        raise _unsupported_xlsx_value(value, row_index, column, column_name)
    if type(value) is datetime:
        _write_xlsx_text(
            worksheet,
            row,
            column,
            value.isoformat(timespec="microseconds"),
            row_index=row_index,
            column_name=column_name,
        )
        return
    if type(value) is date:
        worksheet.write_datetime(row, column, value, date_format)
        return
    if type(value) is time:
        _write_xlsx_text(
            worksheet,
            row,
            column,
            value.isoformat(timespec="microseconds"),
            row_index=row_index,
            column_name=column_name,
        )
        return
    if type(value) in {bytes, bytearray, memoryview}:
        binary = bytes(cast(bytes | bytearray | memoryview, value))
        _write_xlsx_text(
            worksheet,
            row,
            column,
            r"\B" + base64.b64encode(binary).decode("ascii"),
            row_index=row_index,
            column_name=column_name,
        )
        return
    if type(value) is UUID:
        _write_xlsx_text(
            worksheet,
            row,
            column,
            str(value).lower(),
            row_index=row_index,
            column_name=column_name,
        )
        return
    raise _unsupported_xlsx_value(value, row_index, column, column_name)


def _write_xlsx_text(
    worksheet: Any,
    row: int,
    column: int,
    value: str,
    *,
    row_index: int,
    column_name: str,
) -> None:
    try:
        units = len(value.encode("utf-16-le")) // 2
    except UnicodeEncodeError:
        raise _unsupported_xlsx_value(value, row_index, column, column_name) from None
    if units > MAX_XLSX_TEXT_UTF16_UNITS:
        raise _unsupported_xlsx_value(value, row_index, column, column_name)
    worksheet.write_string(row, column, value)


def _unsupported_xlsx_value(
    value: object,
    row_index: int,
    column_index: int,
    column_name: str,
    *,
    message: str = (
        "The source returned a value without a lossless exact XLSX representation."
    ),
) -> ArtifactError:
    return ArtifactError(
        "artifact_unsupported_value",
        message,
        {
            "row_index": row_index,
            "column_index": column_index,
            "column_name": column_name,
            "runtime_type": _safe_runtime_type(value),
        },
    )


def _invalid_xlsx(reason: str, *, completed_bytes: int) -> None:
    raise ArtifactError(
        "artifact_incomplete_export",
        "The exact XLSX package failed bounded verification.",
        {
            "reason": reason,
            "completed_rows": 0,
            "completed_columns": 0,
            "completed_bytes": completed_bytes,
        },
    )


def _unsafe_zip_name(value: str) -> bool:
    if not value or value.startswith(("/", "\\")) or "\\" in value:
        return True
    parts = value.split("/")
    return any(part in {"", ".", ".."} for part in parts)


def _utc_z(value: datetime) -> str:
    return (
        value.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    )


def render_exact_csv(
    columns: Sequence[str],
    rows: Iterable[Sequence[object]],
    *,
    max_rows: int = MAX_CSV_ROWS,
    max_columns: int = MAX_CSV_COLUMNS,
    max_bytes: int = MAX_CSV_BYTES,
    max_seconds: float = MAX_CSV_SECONDS,
    clock: Callable[[], float] = time_module.monotonic,
) -> bytes:
    """Render an exhausted finite iterable as one deterministic exact CSV file."""

    renderer = ExactCsvRenderer(
        columns,
        max_rows=max_rows,
        max_columns=max_columns,
        max_bytes=max_bytes,
        max_seconds=max_seconds,
        clock=clock,
    )
    for row in rows:
        renderer.append(row)
    return renderer.finish()


def _validated_csv_columns(
    columns: tuple[str, ...],
    max_columns: int,
) -> tuple[str, ...]:
    return _validated_tabular_columns(columns, max_columns, format_name="CSV")


def _validated_tabular_columns(
    columns: tuple[str, ...],
    max_columns: int,
    *,
    format_name: str,
) -> tuple[str, ...]:
    if not columns:
        raise ArtifactError(
            "artifact_unsupported_value",
            f"The exact {format_name} result must contain at least one named column.",
            {"column_index": 0, "reason": "missing_columns", "runtime_type": "str"},
        )
    if len(columns) > max_columns:
        raise ArtifactError(
            "artifact_quota_exceeded",
            f"The exact {format_name} result exceeds its column limit.",
            {
                "scope": "artifact",
                "limit_kind": "columns",
                "limit": max_columns,
                "attempted": len(columns),
            },
        )
    seen: set[str] = set()
    for index, column in enumerate(columns):
        reason: str | None = None
        if not isinstance(column, str):
            reason = "not_text"
        elif not column.strip():
            reason = "empty"
        elif len(column) > 256:
            reason = "too_long"
        elif column in seen:
            reason = "duplicate"
        else:
            try:
                column.encode("utf-8")
            except UnicodeEncodeError:
                reason = "invalid_unicode"
        if reason is not None:
            raise ArtifactError(
                "artifact_unsupported_value",
                f"The exact {format_name} result contains an unsupported column name.",
                {
                    "column_index": index,
                    "reason": reason,
                    "runtime_type": _safe_runtime_type(column),
                },
            )
        seen.add(column)
    return columns


def _csv_scalar(
    value: object,
    *,
    row_index: int,
    column_index: int,
    column_name: str,
) -> str:
    if value is None:
        return r"\N"
    if type(value) is str:
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return _unsupported_csv_value(value, row_index, column_index, column_name)
        return _quoted_csv_text(value, protect_backslash=True)
    if type(value) is bool:
        return "TRUE" if value else "FALSE"
    if type(value) is int:
        return str(value)
    if type(value) is float:
        if math.isfinite(value):
            return repr(value)
        return _unsupported_csv_value(value, row_index, column_index, column_name)
    if type(value) is Decimal:
        if value.is_finite():
            return format(value, "f")
        return _unsupported_csv_value(value, row_index, column_index, column_name)
    if type(value) is datetime:
        return _quoted_csv_text(
            value.isoformat(timespec="microseconds"), protect_backslash=False
        )
    if type(value) is date:
        return value.isoformat()
    if type(value) is time:
        return _quoted_csv_text(
            value.isoformat(timespec="microseconds"), protect_backslash=False
        )
    if type(value) in {bytes, bytearray, memoryview}:
        binary = bytes(cast(bytes | bytearray | memoryview, value))
        return r"\B" + base64.b64encode(binary).decode("ascii")
    if type(value) is UUID:
        return _quoted_csv_text(str(value).lower(), protect_backslash=False)
    return _unsupported_csv_value(value, row_index, column_index, column_name)


def _quoted_csv_text(value: str, *, protect_backslash: bool) -> str:
    escaped = ("\\" + value) if protect_backslash and value.startswith("\\") else value
    if _FORMULA_DANGEROUS.match(escaped):
        escaped = "'" + escaped
    return '"' + escaped.replace('"', '""') + '"'


def _unsupported_csv_value(
    value: object,
    row_index: int,
    column_index: int,
    column_name: str,
) -> str:
    raise ArtifactError(
        "artifact_unsupported_value",
        "The source returned a value without a lossless exact CSV representation.",
        {
            "row_index": row_index,
            "column_index": column_index,
            "column_name": column_name,
            "runtime_type": _safe_runtime_type(value),
        },
    )


def _safe_runtime_type(value: object) -> str:
    name = type(value).__name__
    return name if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]{0,127}", name) else "unknown"


__all__ = [
    "CSV_ALLOWED_EXTENSIONS",
    "DOCUMENT_ALLOWED_EXTENSIONS",
    "ExactCsvRenderer",
    "ExactXlsxProvenance",
    "ExactXlsxRenderer",
    "HTML_ALLOWED_EXTENSIONS",
    "HTML_MEDIA_TYPE",
    "MAX_CSV_BYTES",
    "MAX_CSV_COLUMNS",
    "MAX_CSV_ROWS",
    "MAX_CSV_SECONDS",
    "MAX_MODEL_TABULAR_BYTES",
    "MAX_MODEL_TABULAR_CELL_CHARACTERS",
    "MAX_MODEL_TABULAR_COLUMNS",
    "MAX_MODEL_TABULAR_INPUT_BYTES",
    "MAX_MODEL_TABULAR_ROWS",
    "MAX_XLSX_BYTES",
    "MAX_XLSX_COLUMNS",
    "MAX_XLSX_MEMBERS",
    "MAX_XLSX_ROWS",
    "MAX_XLSX_SECONDS",
    "MAX_XLSX_TEXT_UTF16_UNITS",
    "MAX_XLSX_UNCOMPRESSED_BYTES",
    "XLSX_ALLOWED_EXTENSIONS",
    "XLSX_MEDIA_TYPE",
    "render_exact_csv",
    "render_exact_xlsx",
    "render_model_document",
    "render_model_tabular",
    "verify_exact_xlsx",
]
