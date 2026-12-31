"""Redact, bound, and project tools, transcripts, conversations, and artifacts."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from functools import cache
from typing import Any

from daita import (
    ConversationRun,
    LoopExit,
    LoopExitKind,
    SourceTypeRegistry,
    Transcript,
)
from daita._json import FrozenJsonObject
from daita.capabilities import DEFAULT_APPROVAL_REASON, looks_secret_shaped
from daita.distribution import DeliveryState, DeliveryView
from daita.jobs import Job, JobState
from daita.llm.errors import TOOL_DEFINITION_REJECTED
from daita.llm.models import MessageRole, ToolCall, ToolResultBlock

from .models import ToolCardDetails, ToolCardState, ToolTablePreview, TranscriptBlock
from .sanitization import (
    MAX_DISPLAY_CHARACTERS,
    MAX_RENDER_CHARACTERS,
    one_logical_line,
    safe_display,
    sanitize_terminal_text,
    truncate_display_text,
)

_MAX_DETAIL_UTF8_BYTES = 16 * 1_024
_MAX_CODE_VISIBLE_LINES = 80
_EXPANDED_TABLE_COLUMNS = 20
_EXPANDED_TABLE_ROWS = 50
_MAX_CELL_DISPLAY_CHARACTERS = 240
SENSITIVE_KEY_PARTS = (
    "api_key",
    "authorization",
    "credential",
    "password",
    "private_key",
    "secret",
    "token",
)
CAPABILITY_LABELS = {
    "toolbox_search": "Search toolboxes",
    "toolbox_load": "Load selected tools",
    "catalog_search": "Search catalog",
    "catalog_describe": "Describe catalog",
    "data_query": "Query data",
    "data_write": "Write data",
    "python_execute": "Run Python",
    "api_fetch": "Fetch from API",
    "api_read": "Read from API",
    "file_search": "Search files",
    "file_read": "Read file",
    "artifact_create": "Create artifact",
    "file_edit": "Edit local file",
    "file_write": "Write file",
    "artifact_save_local": "Save artifact locally",
    "artifact_set_export_location": "Set export location",
    "memory_set": "Update memory",
    "skill_view": "Read skill",
    "skill_save": "Save or delete skill",
    "routine_save": "Save routine",
    "routine_control": "Control routine",
}


@cache
def _tool_error_headings() -> Mapping[str, str]:
    # The built-in source types' titles for their error codes.
    return SourceTypeRegistry().errors().headings


def redact_presentation_value(value: object, *, key: str = "") -> object:
    normalized_key = key.casefold().replace("-", "_")
    if key and any(part in normalized_key for part in SENSITIVE_KEY_PARTS):
        return "[redacted]"
    if isinstance(value, Mapping):
        return {
            str(item_key): redact_presentation_value(item, key=str(item_key))
            for item_key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_presentation_value(item) for item in value]
    if isinstance(value, tuple):
        return [redact_presentation_value(item) for item in value]
    return value


def bound_utf8_detail(value: str) -> str:
    encoded = value.encode("utf-8")
    if len(encoded) <= _MAX_DETAIL_UTF8_BYTES:
        return value
    indicator = f"\n… detail truncated at {_MAX_DETAIL_UTF8_BYTES // 1_024} KiB"
    indicator_bytes = indicator.encode("utf-8")
    prefix = encoded[: _MAX_DETAIL_UTF8_BYTES - len(indicator_bytes)].decode(
        "utf-8",
        errors="ignore",
    )
    return prefix + indicator


def bounded_json_text(value: object) -> str:
    try:
        rendered = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
    except (TypeError, ValueError):
        rendered = json.dumps(
            sanitize_terminal_text(
                str(value),
                maximum=_MAX_DETAIL_UTF8_BYTES,
                preserve_lines=True,
                fallback="",
            ),
            ensure_ascii=False,
        )
    safe = sanitize_terminal_text(
        rendered,
        maximum=max(1, len(rendered) + 1),
        preserve_lines=True,
        fallback="{}",
    )
    return bound_utf8_detail(safe)


def project_tool_details(call: ToolCall, result: ToolResultBlock) -> ToolCardDetails:
    arguments = dict(call.arguments)
    # Tool outputs are frozen; thaw them so nested objects read as plain dicts.
    output = FrozenJsonObject.from_mapping(result.output).to_dict()

    code_value = arguments.get("sql")
    code_language = "sql"
    if not isinstance(code_value, str):
        code_value = arguments.get("code")
        code_language = "text"

    presented_arguments = redact_presentation_value(arguments)
    assert isinstance(presented_arguments, dict)
    presented_arguments.pop("sql", None)
    presented_arguments.pop("code", None)
    arguments_text = (
        bounded_json_text(presented_arguments) if presented_arguments else None
    )

    if result.is_error:
        error = output.get("error")
        error_mapping = error if isinstance(error, dict) else {}
        error_code = sanitize_terminal_text(
            error_mapping.get("code"),
            maximum=128,
            preserve_lines=False,
            fallback="tool_failed",
        )
        error_message = bound_utf8_detail(
            sanitize_terminal_text(
                error_mapping.get("message"),
                maximum=max(1, _MAX_DETAIL_UTF8_BYTES),
                preserve_lines=True,
                fallback="Tool execution failed.",
            )
        )
        error_details = error_mapping.get("details")
        result_text = (
            bounded_json_text(redact_presentation_value(error_details))
            if error_details not in (None, {}, [])
            else None
        )
        error_heading = _tool_error_headings().get(error_code, error_code)
        summary = one_logical_line(f"{error_heading} · {error_message}")
        evidence = tool_outcome_summary(result)
        if evidence is not None:
            summary += " " + evidence
        return ToolCardDetails(
            summary=sanitize_terminal_text(
                summary,
                maximum=MAX_RENDER_CHARACTERS,
                preserve_lines=False,
                fallback="Failed.",
            ),
            code=_bounded_code_text(code_value),
            code_language=code_language if isinstance(code_value, str) else None,
            arguments_text=arguments_text,
            result_text=result_text,
            error_message=error_message,
        )

    data = output.get("data")
    data_mapping = dict(data) if isinstance(data, Mapping) else None
    if not isinstance(code_value, str) and data_mapping is not None:
        canonical_sql = data_mapping.get("canonical_sql")
        if isinstance(canonical_sql, str):
            code_value = canonical_sql
            code_language = "sql"

    table = project_table_preview(data_mapping)
    result_kind = sanitize_terminal_text(
        output.get("kind"),
        maximum=256,
        preserve_lines=False,
        fallback="Tool result",
    )
    if table is not None:
        assert data_mapping is not None
        result_projection = {
            key: value
            for key, value in data_mapping.items()
            if key not in {"rows", "columns", "canonical_sql"}
        }
        result_text = (
            bounded_json_text(redact_presentation_value(result_projection))
            if result_projection
            else None
        )
        summary = (
            f"{table.recorded_rows} recorded rows · {table.recorded_columns} columns"
        )
    else:
        result_text = (
            bounded_json_text(redact_presentation_value(data))
            if data is not None
            else None
        )
        summary = result_kind
    summary = tool_outcome_summary(result) or summary
    if isinstance(code_value, str):
        summary = one_logical_line(code_value)
    elif result_text is not None and summary == "Tool result":
        summary = one_logical_line(result_text)
    return ToolCardDetails(
        summary=sanitize_terminal_text(
            summary,
            maximum=MAX_RENDER_CHARACTERS,
            preserve_lines=False,
            fallback="Completed.",
        ),
        code=_bounded_code_text(code_value),
        code_language=code_language if isinstance(code_value, str) else None,
        arguments_text=arguments_text,
        result_text=result_text,
        table=table,
    )


def project_table_preview(data: dict[str, object] | None) -> ToolTablePreview | None:
    if data is None:
        return None
    raw_rows = data.get("rows")
    if not isinstance(raw_rows, (list, tuple)):
        return None
    raw_columns = data.get("columns")
    if isinstance(raw_columns, (list, tuple)) and all(
        isinstance(column, str) for column in raw_columns
    ):
        columns = list(raw_columns)
    elif raw_rows and isinstance(raw_rows[0], Mapping):
        columns = list(raw_rows[0])
    else:
        return None

    projected_columns: list[str] = []
    for column in columns[:_EXPANDED_TABLE_COLUMNS]:
        projected, _truncated = truncate_display_text(
            sanitize_terminal_text(
                column,
                maximum=_MAX_CELL_DISPLAY_CHARACTERS * 2,
                preserve_lines=False,
                fallback="column",
            ),
            _MAX_CELL_DISPLAY_CHARACTERS,
        )
        projected_columns.append(projected)

    rows: list[tuple[str, ...]] = []
    cells_truncated = False
    for raw_row in raw_rows[:_EXPANDED_TABLE_ROWS]:
        if not isinstance(raw_row, Mapping):
            continue
        row: list[str] = []
        for column in columns[:_EXPANDED_TABLE_COLUMNS]:
            cell, truncated = _cell_text(raw_row.get(column))
            row.append(cell)
            cells_truncated = cells_truncated or truncated
        rows.append(tuple(row))

    total_rows = data.get("total_rows")
    if (
        not isinstance(total_rows, int)
        or isinstance(total_rows, bool)
        or total_rows < len(raw_rows)
    ):
        total_rows = None
    return ToolTablePreview(
        columns=tuple(projected_columns),
        rows=tuple(rows),
        recorded_rows=len(raw_rows),
        recorded_columns=len(columns),
        total_rows=total_rows,
        cells_truncated=cells_truncated,
    )


def _cell_text(value: object) -> tuple[str, bool]:
    if isinstance(value, str):
        rendered = value
    else:
        try:
            rendered = json.dumps(
                value,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            )
        except (TypeError, ValueError):
            rendered = str(value)
    safe = sanitize_terminal_text(
        rendered,
        maximum=max(1, min(len(rendered) + 1, 4 * _MAX_CELL_DISPLAY_CHARACTERS)),
        preserve_lines=False,
        fallback="",
    )
    truncated_before_display = len(safe) < len(rendered)
    projected, display_truncated = truncate_display_text(
        safe,
        _MAX_CELL_DISPLAY_CHARACTERS,
    )
    return projected, truncated_before_display or display_truncated


def _bounded_code_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    return sanitize_terminal_text(
        value,
        maximum=_MAX_CODE_VISIBLE_LINES * MAX_RENDER_CHARACTERS,
        preserve_lines=True,
        fallback="",
    )


def tool_result_error_code(result: ToolResultBlock) -> str:
    error = result.output.get("error")
    if isinstance(error, Mapping):
        return sanitize_terminal_text(
            error.get("code"),
            maximum=128,
            preserve_lines=False,
            fallback="tool_failed",
        )
    return "tool_failed"


def _remembered_blocks(
    run_id: str, pairs: tuple[tuple[ToolCall, ToolResultBlock | None], ...]
) -> tuple[TranscriptBlock, ...]:
    """What one run added to memory, in full, and how to remove it.

    Most of these saves showed no card, so a stopped or failed run says it too.
    """

    blocks: list[TranscriptBlock] = []
    for call, result in pairs:
        if result is None or result.is_error:
            continue
        data = result.output.get("data")
        if not isinstance(data, Mapping):
            continue
        if call.name == "memory_set" and call.arguments.get("action") == "add":
            text = call.arguments.get("content")
            remove = "/user edit" if data.get("target") == "user" else "/memory edit"
        elif call.name == "semantic_save" and data.get("saved") is True:
            text = call.arguments.get("statement")
            remove = "/memory delete " + safe_display(data.get("id"), fallback="<id>")
        else:
            continue
        shown = safe_display(text, fallback="entry", maximum=MAX_DISPLAY_CHARACTERS)
        blocks.append(
            TranscriptBlock(
                "notice",
                f"{run_id}:remembered:{call.id}",
                f"Remembered: {shown}\nTo remove it: {remove}",
            )
        )
    return tuple(blocks)


def artifact_delivery_messages(
    pairs: tuple[tuple[ToolCall, ToolResultBlock | None], ...],
) -> tuple[str, ...]:
    """Summarize deliveries from one run's executed tool evidence."""

    messages: list[str] = []
    created_artifact_ids: list[str] = []
    local_save_artifact_ids: set[str] = set()
    for call, result in pairs:
        if result is not None and not result.is_error:
            artifact = result.output.get("artifact")
            if isinstance(artifact, Mapping):
                artifact_id = artifact.get("artifact_id")
                if (
                    isinstance(artifact_id, str)
                    and artifact_id not in created_artifact_ids
                ):
                    created_artifact_ids.append(artifact_id)
        if call.name != "artifact_save_local" or result is None:
            continue
        artifact_id = call.arguments.get("artifact_id")
        if isinstance(artifact_id, str):
            local_save_artifact_ids.add(artifact_id)
        if not result.is_error:
            data = result.output.get("data")
            if not isinstance(data, Mapping):
                continue
            if data.get("mode") != "replace_bound_file":
                continue
            outcome = data.get("outcome")
            relative_path = sanitize_terminal_text(
                data.get("relative_path"),
                maximum=512,
                preserve_lines=False,
                fallback="the bound local file",
            )
            if outcome == "failed":
                messages.append(
                    f"Local file {relative_path} was not updated; the committed edit artifact remains available."
                )
            elif outcome == "uncertain":
                messages.append(
                    f"The update outcome for local file {relative_path} is uncertain; re-read the target before any further edit."
                )
            continue
        error = result.output.get("error")
        if not isinstance(artifact_id, str) or not isinstance(error, Mapping):
            continue
        code = sanitize_terminal_text(
            error.get("code"),
            maximum=128,
            preserve_lines=False,
            fallback="artifact_delivery_failed",
        )
        detail = sanitize_terminal_text(
            error.get("message"),
            maximum=512,
            preserve_lines=False,
            fallback="The artifact was not saved locally.",
        )
        safe_id = sanitize_terminal_text(
            artifact_id,
            maximum=64,
            preserve_lines=False,
            fallback="the internal artifact",
        )
        messages.append(
            f"Artifact {safe_id} remains available; local delivery failed: "
            f"{code}: {detail}"
        )
    for artifact_id in created_artifact_ids:
        if artifact_id in local_save_artifact_ids:
            continue
        safe_id = sanitize_terminal_text(
            artifact_id,
            maximum=64,
            preserve_lines=False,
            fallback="The internal artifact",
        )
        messages.append(
            f"Artifact {safe_id} was created internally but was not saved locally; "
            "no delivery completed."
        )
    return tuple(messages)


ToolPairs = tuple[tuple[ToolCall, ToolResultBlock | None], ...]


def project_transcript(
    transcript: Transcript,
    *,
    run_id: str,
    tool_pairs: ToolPairs,
    tools_expanded: bool = False,
    show_thinking: bool = False,
    source_names: Mapping[str, str] | None = None,
) -> tuple[TranscriptBlock, ...]:
    """Project one run; ``tool_pairs`` is its executed evidence, in call order."""

    blocks: list[TranscriptBlock] = []
    pairs = tool_pairs
    tool_index = 0
    for message in transcript.messages:
        if message.role is MessageRole.USER:
            text_parts = [
                getattr(block, "text", "")
                for block in message.content
                if getattr(block, "text", None)
            ]
            text = sanitize_terminal_text(
                "\n".join(part for part in text_parts if isinstance(part, str)),
                maximum=MAX_RENDER_CHARACTERS,
                preserve_lines=True,
                fallback="",
            )
            if text:
                blocks.append(
                    TranscriptBlock("user", f"{run_id}:user:{len(blocks)}", text)
                )
        elif message.role is MessageRole.ASSISTANT:
            if show_thinking:
                thinking = _saved_thinking(message.provider_metadata)
                if thinking:
                    blocks.append(
                        TranscriptBlock(
                            "notice",
                            f"{run_id}:thinking:{len(blocks)}",
                            sanitize_terminal_text(
                                f"Thinking: {thinking}",
                                maximum=MAX_RENDER_CHARACTERS,
                                preserve_lines=True,
                                fallback="",
                            ),
                        )
                    )
            text_parts = [
                getattr(block, "text", "")
                for block in message.content
                if getattr(block, "text", None)
            ]
            text = sanitize_terminal_text(
                "\n".join(part for part in text_parts if isinstance(part, str)),
                maximum=MAX_RENDER_CHARACTERS,
                preserve_lines=True,
                fallback="",
            )
            if text:
                blocks.append(
                    TranscriptBlock(
                        "assistant", f"{run_id}:assistant:{len(blocks)}", text
                    )
                )
            for _ in message.tool_calls:
                # Present the call as it executed, with full identities.
                call, result = pairs[tool_index]
                tool_index += 1
                details = (
                    ToolCardDetails(
                        summary="No terminal result recorded; execution outcome is unknown."
                    )
                    if result is None
                    else project_tool_details(call, result)
                )
                card = ToolCardState(
                    run_id=run_id,
                    call_id=call.id,
                    capability_id=getattr(call, "name", None),
                    label=step_label(call, source_names or {}),
                    state=(
                        "unknown"
                        if result is None
                        else "failed" if result.is_error else "done"
                    ),
                    outcome=_step_outcome(result, details),
                    details=details,
                    expanded=tools_expanded,
                )
                blocks.append(
                    TranscriptBlock("tool", f"{run_id}:tool:{call.id}", "", card)
                )
    return tuple(blocks)


def step_label(call: object, source_names: Mapping[str, str]) -> str:
    """What a step did, naming the source a query read when it is known."""

    name = getattr(call, "name", "")
    source = source_names.get(getattr(call, "arguments", {}).get("source_id", ""))
    if name == "data_query" and source:
        return f"Query {safe_display(source, fallback='data', maximum=48)}"
    return capability_label(name)


def capability_label(name: str) -> str:
    """A tool's name for a person; one without a label is its name in plain words."""

    words = name.replace("_", " ").strip()
    return CAPABILITY_LABELS.get(name) or sanitize_terminal_text(
        words[:1].upper() + words[1:],
        maximum=64,
        preserve_lines=False,
        fallback="tool",
    )


def _step_outcome(result: ToolResultBlock | None, details: ToolCardDetails) -> str:
    if result is None:
        return "outcome unknown"
    if result.is_error:
        return truncate_display_text(details.summary, 96)[0]
    if details.table is not None:
        rows = details.table.total_rows or details.table.recorded_rows
        return f"{rows:,} {'row' if rows == 1 else 'rows'}"
    return ""


def _saved_thinking(metadata: Mapping[str, object]) -> str:
    """Join the thinking an adapter kept apart from a model's answer."""

    value = metadata.get("thinking")
    if isinstance(value, str) or not isinstance(value, Sequence):
        return ""
    return "\n\n".join(item for item in value if isinstance(item, str) and item)


def project_conversation(
    runs: Sequence[ConversationRun],
    *,
    tool_pairs: Mapping[str, ToolPairs],
    jobs: Sequence[Job] = (),
    routine_results: Sequence[DeliveryView] = (),
    tools_expanded: bool = False,
    show_thinking: bool = False,
    source_names: Mapping[str, str] | None = None,
) -> tuple[TranscriptBlock, ...]:
    """Project every persisted run in one conversation in turn order.

    ``tool_pairs`` maps each run ID to its executed tool evidence. Jobs this
    conversation started, and routines delivering to it, show their result
    where they finished.
    """

    blocks: list[TranscriptBlock] = []
    run_ids = {run.transcript.run.id for run in runs}
    finished = sorted(
        [
            *(
                (job.updated_at, job_result_blocks(job))
                for job in jobs
                if job.state in {JobState.DONE, JobState.FAILED}
            ),
            *(
                (item.created_at, routine_result_blocks(item))
                for item in routine_results
                # Older routine runs were turns of this chat and show inline.
                if item.resulting_run_id not in run_ids
            ),
        ],
        key=lambda entry: entry[0],
    )
    for run in runs:
        while finished and finished[0][0] < run.transcript.run.created_at:
            blocks.extend(finished.pop(0)[1])
        blocks.extend(
            project_transcript(
                run.transcript,
                run_id=run.transcript.run.id,
                tool_pairs=tool_pairs[run.transcript.run.id],
                tools_expanded=tools_expanded,
                show_thinking=show_thinking,
                source_names=source_names,
            )
        )
        blocks.extend(
            _remembered_blocks(run.transcript.run.id, tool_pairs[run.transcript.run.id])
        )
        if run.result is not None and run.result.kind is not LoopExitKind.COMPLETED:
            blocks.append(
                TranscriptBlock(
                    "notice",
                    f"{run.result.run_id}:terminal",
                    run_failure_notice(run.result, run.transcript),
                )
            )
        elif run.result is not None:
            blocks.append(
                TranscriptBlock(
                    "summary",
                    f"{run.result.run_id}:summary",
                    run_summary_text(run.result, run.transcript),
                )
            )
    for _finished_at, result_blocks in finished:
        blocks.extend(result_blocks)
    return tuple(blocks)


def routine_result_blocks(delivery: DeliveryView) -> tuple[TranscriptBlock, ...]:
    """A routine's result, shown in the chat its Inbox belongs to."""

    key = f"{delivery.delivery_id}:result"
    if delivery.state is DeliveryState.BLOCKED:
        return (
            TranscriptBlock(
                "notice", key, "A routine result is withheld here. Open /work."
            ),
        )
    if delivery.failure_code is not None:
        reason = safe_display(delivery.failure_code, fallback="failed", maximum=128)
        return (
            TranscriptBlock(
                "notice", key, f"Routine stopped ({reason}). Open /work for details."
            ),
        )
    blocks = [TranscriptBlock("notice", key, "Routine finished.")]
    if delivery.conclusion_preview:
        blocks.append(
            TranscriptBlock(
                "assistant",
                f"{delivery.delivery_id}:summary",
                delivery.conclusion_preview,
            )
        )
    return tuple(blocks)


def job_result_blocks(job: Job) -> tuple[TranscriptBlock, ...]:
    """A finished job's result, shown in the chat that started it."""

    # The objective's first line; later lines carry the chat's hand-off context.
    title, _cut = truncate_display_text(
        one_logical_line(job.objective.split("\n", 1)[0]), 100
    )
    if job.state is JobState.FAILED:
        reason = job.failure_code or "failed"
        return (
            TranscriptBlock(
                "notice",
                f"{job.job_id}:result",
                f"Job stopped ({reason}): {title} Open /work for details.",
            ),
        )
    blocks = [
        TranscriptBlock("notice", f"{job.job_id}:result", f"Job finished: {title}")
    ]
    if job.final_summary:
        blocks.append(
            TranscriptBlock("assistant", f"{job.job_id}:summary", job.final_summary)
        )
    return tuple(blocks)


def format_token_count(value: int) -> str:
    """Format a non-negative token count without obscuring its scale."""

    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("token count must be a non-negative integer")
    if value < 1_000:
        return str(value)
    if value < 10_000:
        return f"{value / 1_000:.1f}K"
    if value < 1_000_000:
        return f"{value // 1_000}K"
    if value < 10_000_000:
        return f"{value / 1_000_000:.1f}M"
    return f"{value // 1_000_000}M"


def run_summary_text(result: LoopExit, transcript: Transcript) -> str:
    """How long a completed answer took and what it cost; its steps say the rest."""

    seconds = max(0.0, (result.created_at - transcript.run.created_at).total_seconds())
    parts = [f"{seconds:.1f}s"]
    if result.usage.total_tokens:
        parts.append(f"{format_token_count(result.usage.total_tokens)} tokens")
    return " · ".join(parts)


def tool_outcome_summary(result: ToolResultBlock) -> str | None:
    """Present code-owned receipt facts without returning arguments or full records."""
    reference = result.output.get("effect_receipt")
    if isinstance(reference, Mapping):
        basis = reference.get("evidence_basis")
        meaning = (
            "server-reported invocation; downstream outcome unverified"
            if basis == "server_reported"
            else str(basis)
        )
        return sanitize_terminal_text(
            f"Effect receipt {reference.get('receipt_id')}: {reference.get('outcome')} ({meaning}).",
            maximum=768,
            preserve_lines=False,
            fallback="Effect evidence retained.",
        )
    data = result.output.get("data")
    if (
        not result.is_error
        and result.output.get("kind") == "routine.receipt"
        and result.capability_id
        in {"routines.create", "routines.update", "routines.control"}
        and result.output_sha256 is not None
        and isinstance(data, Mapping)
        and isinstance(data.get("routine"), Mapping)
    ):
        routine = data["routine"]
        assert isinstance(routine, Mapping)
        return sanitize_terminal_text(
            f"Routine {data.get('action')} committed: {routine.get('routine_id')} "
            f"(revision {routine.get('revision')}, {routine.get('state')}). "
            "Scheduled execution is reported separately on the work board.",
            maximum=1600,
            preserve_lines=False,
            fallback="Routine mutation recorded.",
        )
    return None


def run_failure_notice(result: LoopExit, transcript: Transcript | None = None) -> str:
    """Describe a stopped run without treating completed tools as rolled back."""
    if result.reason == "timeout":
        diagnostic = result.provider_failure
        if diagnostic is not None and diagnostic.code == "first_progress":
            reason = "The model provider timed out before returning a response."
        elif diagnostic is not None and diagnostic.code == "idle_progress":
            reason = (
                "The model provider stopped responding before completing its response."
            )
        else:
            reason = "The model provider timed out."
    elif result.reason == "wall_time_exhausted":
        reason = "The run reached its overall time limit."
    elif result.reason == "token_limit_reached":
        reason = (
            "The run reached its cumulative model-token limit "
            f"({result.usage.budget_tokens:,} tokens charged, cache reads at a "
            "tenth) before completing its answer."
        )
    elif result.reason == "token_budget_insufficient":
        reason = "The remaining token budget was too small for the next model request."
    elif result.reason == "cost_limit_reached":
        reason = "The run reached its model cost limit before completing its answer."
    elif (
        result.provider_failure is not None
        and result.provider_failure.code == TOOL_DEFINITION_REJECTED
    ):
        reason = (
            "The model provider refused the definition of one of the tools it was "
            f"offered ({result.reason}). Another model may accept it."
        )
    else:
        reason = f"{result.kind.value}: {result.reason}."
    notice = (
        reason + " Completed tool results remain recorded; completed actions were not "
        "rolled back. Check their receipts before repeating the request. "
    )
    if transcript is not None:
        for _call, outcome in transcript.tool_pairs:
            if outcome is not None:
                summary = tool_outcome_summary(outcome)
                if summary is not None:
                    notice += "\n" + summary
    return sanitize_terminal_text(
        notice,
        maximum=MAX_RENDER_CHARACTERS,
        preserve_lines=True,
        fallback="Run stopped.",
    )


def connection_facts(health: Any) -> dict[str, object]:
    """What a person should know about a live connection check, safe to print.

    Keys the source did not report are left out. The role is server text, so it
    is sanitized here for every surface.
    """

    facts: dict[str, object] = {"reachable": health.healthy}
    if health.error_code is not None:
        facts["error_code"] = health.error_code
    role = health.details.get("role")
    if isinstance(role, str):
        facts["role"] = sanitize_terminal_text(
            role, maximum=64, preserve_lines=False, fallback="unknown role"
        )
    read_only = health.details.get("read_only")
    if isinstance(read_only, bool):
        facts["read_only"] = read_only
    warnings = health.details.get("warnings")
    if isinstance(warnings, tuple):
        facts["warnings"] = [
            sanitize_terminal_text(
                warning, maximum=512, preserve_lines=False, fallback=""
            )
            for warning in warnings
            if isinstance(warning, str)
        ]
    return facts


def connection_lines(facts: Mapping[str, object]) -> list[str]:
    """The connection facts as short lines: what it is, then each warning."""

    if not facts.get("reachable"):
        return [
            "Not reachable",
            str(facts.get("guidance") or "The source could not be reached."),
        ]
    head = "Connected"
    if facts.get("role"):
        head += f" as {facts['role']}"
    if facts.get("read_only") is not None:
        head += " · read-only" if facts["read_only"] else " · can change data"
    warnings = facts.get("warnings")
    return [head, *(warnings if isinstance(warnings, list) else [])]


def connection_notice(facts: Mapping[str, object]) -> tuple[str, bool]:
    """The one-line notice after attaching, and whether it deserves attention."""

    if not facts.get("reachable"):
        return (
            "Source attached, but the connection could not be confirmed. "
            + str(facts.get("guidance") or ""),
            True,
        )
    head, *warnings = connection_lines(facts)
    needs_attention = bool(warnings) or facts.get("read_only") is False
    return " ".join(["Source attached. " + head + ".", *warnings]), needs_attention


def format_status_label(
    *,
    agent: str,
    model: str,
    source: str,
    running: bool,
    run_status: str,
    activity: str | None,
) -> str:
    state = activity or ("working" if running else run_status or "ready")
    parts = [safe_part(agent, "agent"), safe_part(model, "model")]
    if source:
        parts.append(safe_part(source, "source"))
    parts.append(safe_part(state, "ready"))
    return " · ".join(parts)


def safe_part(value: object, fallback: str) -> str:
    return sanitize_terminal_text(
        value,
        maximum=64,
        preserve_lines=False,
        fallback=fallback,
    )


def approval_review_document(
    *,
    tool_name: str,
    capability_id: str,
    arguments_text: str | None,
    reason: str | None = None,
    requester: str | None = None,
    always_allow: str | None = None,
    always_allow_scope: str = "routine",
    name_tool: bool = True,
) -> tuple[str | None, bool]:
    """Return the review document and whether it is reviewable.

    ``requester`` names the routine or job that asked; a person's own run has none.
    ``name_tool`` is False where a title above the document already says the action.
    """

    if arguments_text is None:
        return None, False
    asked_by = (
        "Asked by: "
        + sanitize_terminal_text(
            requester, maximum=256, preserve_lines=False, fallback="a routine"
        )
        + "\n"
        if requester is not None
        else ""
    )
    # The default reason is boilerplate; a tool's own reason says what changes.
    said = (
        sanitize_terminal_text(
            reason, maximum=768, preserve_lines=False, fallback="Review this change."
        )
        + "\n"
        if reason is not None and reason != DEFAULT_APPROVAL_REASON
        else ""
    )
    standing = (
        "Always allow would let this "
        + (
            "routine "
            if always_allow_scope == "routine"
            else "conversation and its jobs "
        )
        + sanitize_terminal_text(
            always_allow, maximum=1_024, preserve_lines=False, fallback="write"
        )
        + " without asking.\n"
        if always_allow is not None
        else ""
    )
    summary = (
        approval_summary(arguments_text, capability_id)
        if capability_id in {"control.resolve_effect", "data.write"}
        else ""
    )
    tool = sanitize_terminal_text(
        tool_name, maximum=128, preserve_lines=False, fallback="tool"
    )
    # What changes comes first; what always allow would add comes after it.
    lead = summary.rstrip("\n") + "\n" + standing + "\n" if summary else standing
    # Arguments sit indented under the tool, so none can pose as a header line.
    document = (
        asked_by
        + said
        + lead
        + (tool + "\n" if name_tool else "")
        + readable_arguments(arguments_text, indent="  ")
    )
    if looks_secret_shaped(arguments_text):
        return document, False
    return document, True


def _plain(value: object) -> str:
    """A string bare only when it cannot be read as another JSON value."""

    if isinstance(value, str) and value.isascii() and value.isprintable():
        try:
            json.loads(value)
        except ValueError:
            if value == value.strip() and value:
                return value
    return json.dumps(value, ensure_ascii=True)


# A value longer than this is prose (a prompt, a message); it reads last.
_LONG_VALUE = 120


def readable_arguments(arguments_text: str, indent: str = "") -> str:
    """Show exact approval JSON as indented lines a person can read.

    Strings appear bare only when ASCII-printable and not readable as another JSON
    value; anything else stays JSON-quoted, so escapes and lookalikes stay visible.
    """

    try:
        document = json.loads(arguments_text)
    except ValueError:
        return arguments_text

    scalar = _plain

    def label(key: str) -> str:
        text = scalar(key)
        return text[:1].upper() + text[1:].replace("_", " ") if text == key else text

    def lines(value: dict[str, object] | list[object], indent: str) -> list[str]:
        items = (
            [
                (label(key), child)
                # What it is called first, long text last: short facts stay together.
                for key, child in sorted(
                    value.items(),
                    key=lambda item: (
                        item[0] not in ("title", "name"),
                        isinstance(item[1], str) and len(item[1]) > _LONG_VALUE,
                    ),
                )
            ]
            if isinstance(value, dict)
            else [("-", child) for child in value]
        )
        rendered: list[str] = []
        for name, child in items:
            mark = name if name == "-" else name + ":"
            if isinstance(child, (dict, list)) and child:
                rendered += [indent + mark, *lines(child, indent + "  ")]
            elif (
                isinstance(child, str)
                and "\n" in child
                and all(
                    part.isascii() and part.isprintable() for part in child.split("\n")
                )
            ):
                # Text blocks sit deeper than their label, so no line can pose as a field.
                rendered += [indent + mark + " |"]
                rendered += [indent + "    " + part for part in child.split("\n")]
            else:
                rendered.append(
                    f"{indent}{mark} {'[]' if child == [] else '{}' if child == {} else scalar(child)}"
                )
        return rendered

    if not isinstance(document, (dict, list)) or not document:
        return indent + scalar(document)
    return "\n".join(lines(document, indent))


def _delivery_targets(plan: object) -> str:
    targets = plan.get("targets") if isinstance(plan, dict) else None
    names = [
        f"{target.get('kind')} {target.get('destination_id')}"
        for target in (targets if isinstance(targets, list) else ())
        if isinstance(target, dict)
    ]
    return (
        ", ".join(names) + " (Daita Inbox, not a connector argument)"
        if names
        else "the originating conversation inbox"
    )


_PLAIN_WORDS = re.compile(r"[A-Za-z0-9_.@/+-]+( [A-Za-z0-9_.@/+-]+)*")


def _cell(value: object) -> str:
    """A sampled name or value: bare when plain words, JSON otherwise.

    Anything with ``=``, ``:`` or an arrow stays quoted, so no value can pose as
    another field of its row.
    """

    text = _plain(value)
    if text != value or _PLAIN_WORDS.fullmatch(text):
        return text
    return json.dumps(value, ensure_ascii=True)


def _fields(values: object) -> str:
    if not isinstance(values, dict):
        return _cell(values)
    return "  ".join(f"{_cell(name)}={_cell(value)}" for name, value in values.items())


def _sample_row(sample: object) -> str:
    """One sampled row as a person would say it: what it is, and what it becomes."""

    if isinstance(sample, dict):
        before, after = sample.get("before"), sample.get("after")
        if isinstance(before, dict) and isinstance(after, dict):
            changes = "  ".join(
                f"{_cell(name)}: {_cell(before.get(name))} → {_cell(value)}"
                for name, value in after.items()
            )
            return f"{_fields(sample.get('key', {}))}   {changes}".strip()
        if sample.get("action") == "insert" and "values" in sample:
            return "+ " + _fields(sample["values"])
        if sample.get("action") == "delete" and "row" in sample:
            return "− " + _fields(sample["row"])
    return json.dumps(sample, ensure_ascii=True)


def _rows(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _changed_rows(preview: dict[str, object]) -> list[str]:
    counts = ", ".join(
        f"{_rows(preview.get(key)):,} {word}"
        for key, word in (
            ("updated_rows", "updated"),
            ("inserted_rows", "added"),
            ("deleted_rows", "deleted"),
            ("skipped_rows", "left as they are"),
        )
        if _rows(preview.get(key))
    )
    samples = preview.get("samples")
    shown = samples if isinstance(samples, list) else []
    lines = [
        "Columns changed: "
        + json.dumps(preview.get("columns_changed"), ensure_ascii=True),
        f"Rows: {counts or 'none change'}.",
    ]
    if shown:
        lines.append(f"{len(shown)} of {_rows(preview.get('affected_rows')):,} shown:")
        # Indented, so no sampled value can pose as a line of this review.
        lines += ["  " + _sample_row(sample) for sample in shown]
    lines.append(
        "Before committing, Daita compares "
        + (
            "the rows the statement touched with these rows."
            if preview.get("verification") == "rows"
            else "only the number of rows the statement touched, not which rows."
        )
    )
    return lines


def approval_headline(
    arguments_text: str | None, capability_id: str, tool_name: str = ""
) -> str:
    """Say what is asked in one line; a table write says how much changes and where.

    Empty for a tool without a display name: its exact name stays in the document.
    """

    label = CAPABILITY_LABELS.get(tool_name, "")
    try:
        document = json.loads(arguments_text or "")
    except ValueError:
        return label
    target = document.get("target") if isinstance(document, dict) else None
    preview = document.get("preview") if isinstance(document, dict) else None
    if (
        capability_id != "data.write"
        or not isinstance(target, dict)
        or not isinstance(preview, dict)
    ):
        return label
    table = f"{target.get('name')} · {target.get('source_name')}"
    schema_change = {
        "create_table": "Create table",
        "add_column": "Add a column to",
        "create_index": "Add an index to",
        "drop_table": "Delete table",
    }.get(str(preview.get("operation")))
    if schema_change is not None:
        headline = f"{schema_change} {table}"
    else:
        added, updated, deleted = (
            _rows(preview.get(key))
            for key in ("inserted_rows", "updated_rows", "deleted_rows")
        )
        rows = _rows(preview.get("affected_rows"))
        verb, where = (
            ("Add", "to")
            if added and not updated and not deleted
            else (
                ("Delete", "from")
                if deleted and not added and not updated
                else ("Change", "in")
            )
        )
        headline = f"{verb} {rows:,} {'row' if rows == 1 else 'rows'} {where} {table}"
    return sanitize_terminal_text(
        headline, maximum=200, preserve_lines=False, fallback=""
    )


def approval_summary(arguments_text: str, capability_id: str) -> str:
    """Summarize only the frozen document handed to the approval handler."""
    try:
        document = json.loads(arguments_text)
    except ValueError:
        return ""
    if not isinstance(document, dict):
        return ""
    if capability_id == "data.write":
        target, preview = document.get("target"), document.get("preview")
        if not all(isinstance(item, dict) for item in (target, preview)):
            return ""
        assert isinstance(target, dict)
        assert isinstance(preview, dict)
        warnings = preview.get("warnings") or ()
        columns = json.dumps(preview.get("columns_changed"), ensure_ascii=True)
        change = {
            "create_table": f"Creates a new table with these columns: {columns}",
            "add_column": f"Adds this column to the table: {columns}",
            "create_index": "Adds an index to the table. No rows change.",
            "drop_table": (
                "WARNING: deletes the table, its indexes and triggers, and its "
                f"{preview.get('deleted_rows')} row(s)."
            ),
        }.get(str(preview.get("operation")))
        lines = [
            f"Connection: {target.get('source_name')} · Table: {target.get('name')}",
            f"SQL: {preview.get('sql')}",
        ]
        if change is not None:
            lines.append(change)
        else:
            lines += _changed_rows(preview)
        if "updated_rows_not_identified" in warnings:
            lines.append(
                "WARNING: this table has no key Daita can show, so the sample cannot "
                "say which rows are updated."
            )
        if "where_matches_every_row" in warnings:
            lines.append("WARNING: this statement touches every row in the table.")
        if "values_can_change" in warnings:
            lines.append(
                "WARNING: this statement uses the time, randomness or a function whose "
                "result can change, so its new values are computed when written. If "
                "the rows differ, Daita rolls back."
            )
        if "row_matched_more_than_once" in warnings:
            lines.append(
                "WARNING: a row matches more than once with different new values, so "
                "PostgreSQL picks one of them."
            )
        if preview.get("triggers"):
            lines.append(
                "WARNING: these triggers will fire and are not previewed: "
                + json.dumps(preview.get("triggers"), ensure_ascii=True)
            )
        if preview.get("cascades"):
            lines.append(
                "WARNING: foreign keys cascade from this table and are not previewed: "
                + json.dumps(preview.get("cascades"), ensure_ascii=True)
            )
        # A source that cannot see every trigger or cascade says so without names.
        if "triggers_not_previewed" in warnings and not preview.get("triggers"):
            lines.append(
                "WARNING: this account cannot see this table's triggers; any that "
                "exist will fire and are not previewed."
            )
        if "cascades_not_previewed" in warnings and not preview.get("cascades"):
            lines.append(
                "WARNING: foreign keys in tables this account cannot see may cascade "
                "from this change and are not previewed."
            )
        lines.append(
            "Approval permits this exact statement once; Daita runs it only if the "
            "table is still as shown."
            if change is not None
            else "Check that these are the intended entities and values. Samples are not a complete inventory or proof of business meaning. Approval permits this exact operation once; changed state is rechecked before execution."
        )
        return (
            sanitize_terminal_text(
                "\n".join(lines),
                maximum=12000,
                preserve_lines=True,
                fallback="Native write review",
            )
            + "\n\n"
        )
    if "receipt" in document and "decision" in document:
        return (
            "Recovery: " + str(document.get("consequence", document["decision"])) + "\n"
            "The original observation stays unchanged. This records a human decision, performs no action, "
            "and grants no connector permission.\n\n"
        )
    return ""
