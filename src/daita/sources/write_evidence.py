"""What every relational write backend shows and reports in the same way.

A backend decides what one statement does and whether it committed. The fingerprint
an approval is bound to, and the evidence a receipt keeps, are built here.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from hashlib import sha256

from .._json import FrozenJsonObject, canonical_json
from ..capabilities import (
    EffectEvidenceBasis,
    EffectObservation,
    EffectOutcome,
    ToolExecution,
)
from ..domains.data.capabilities import VerifiedEffect
from ..domains.data.sql import SqlValidationIssue, WriteFacts, WritePreview
from ..storage.sqlite_records import RelationalWriteScope
from .errors import RelationalWriteCancelled, RelationalWriteError

_SAMPLE_CELL_CHARACTERS = 1_024


class WriteRefused(Exception):
    """One reason a statement cannot be a write, as an issue the agent can fix."""

    def __init__(self, code: str, message: str, details: Mapping[str, object] = {}):
        super().__init__(message)
        self.issue = SqlValidationIssue(code, message, details)


def cannot_preview(message: str) -> WriteRefused:
    return WriteRefused(
        "write_preview_failed", f"This write cannot be previewed. {message}"
    )


# --- Fingerprints ------------------------------------------------------------


def json_sha256(value: object) -> str:
    return "sha256:" + sha256(canonical_json(value).encode("utf-8")).hexdigest()


def intent_sha256(sql: str, parameters: Sequence[object]) -> str:
    return json_sha256({"sql": sql, "parameters": parameters})


def row_digest(*parts: object) -> int:
    return int(sha256(canonical_json(parts).encode("utf-8")).hexdigest(), 16)


def sum_text(total: int) -> str:
    # A sum, so the digest does not depend on the order rows arrive in.
    return f"{total % 2**256:064x}"


def bound_fingerprint(
    *,
    agent_id: str,
    source_id: str,
    facts: WriteFacts,
    scope: RelationalWriteScope | None,
    intent: str,
    structure: str,
    target_set: str,
    affected_rows: int,
) -> str:
    """What an approval is bound to; any difference at apply refuses the write."""

    return json_sha256(
        {
            "agent_id": agent_id,
            "source_id": source_id,
            "resource_id": facts.resource_id,
            "intent_sha256": intent,
            "structure_sha256": structure,
            "target_set_sha256": target_set,
            "affected_rows": affected_rows,
            "permission_fingerprint": (
                None if scope is None else scope.authorization_fingerprint
            ),
        }
    )


def sample_cell(value: object) -> object:
    if isinstance(value, str) and len(value) > _SAMPLE_CELL_CHARACTERS:
        return value[:_SAMPLE_CELL_CHARACTERS]
    return value


# --- Reporting one approved write --------------------------------------------


@contextmanager
def before_dispatch(execution: ToolExecution) -> Iterator[str]:
    """Yield the reserved receipt's ID; any failure inside means nothing was sent."""

    if execution.effect_receipt_id is None:
        raise RelationalWriteError(
            "write_receipt_unavailable",
            "Runtime receipt reservation is required before native execution.",
        )
    not_dispatched = EffectObservation(
        EffectOutcome.NOT_APPLIED, EffectEvidenceBasis.LOCAL_NOT_DISPATCHED
    )
    try:
        yield execution.effect_receipt_id
    except asyncio.CancelledError as error:
        raise RelationalWriteCancelled(not_dispatched) from error
    except RelationalWriteError as error:
        raise RelationalWriteError(
            error.error_code, str(error), effect_observation=not_dispatched
        ) from None
    except Exception:
        raise RelationalWriteError(
            "write_not_dispatched",
            "Native write admission failed before write dispatch.",
            effect_observation=not_dispatched,
        ) from None


def conclude_write(
    *,
    label: str,
    source_id: str,
    receipt_id: str,
    facts: WriteFacts,
    intent: str,
    approved_fingerprint: str,
    expected_affected_rows: int,
    seen: WritePreview | None,
    outcome: EffectOutcome,
    code: str | None,
    finished_at: datetime,
    cancelled: asyncio.CancelledError | None = None,
    detail: str = "",
) -> VerifiedEffect:
    """Return a committed write, or raise what is known about one that was not.

    ``seen`` is what the write's own transaction found, if it got that far.
    """

    affected_rows: int | None = None  # Unknown while the commit is uncertain.
    if outcome is EffectOutcome.NOT_APPLIED:
        affected_rows = 0
    elif outcome is EffectOutcome.SUCCEEDED:
        assert seen is not None
        affected_rows = seen.affected_rows
    observation = EffectObservation(
        outcome,
        EffectEvidenceBasis.ADAPTER_VERIFIED,
        FrozenJsonObject.from_mapping(
            {
                "source_id": source_id,
                "resource_id": facts.resource_id,
                "table": facts.table,
                "operation": facts.operation,
                "intent_sha256": intent,
                "preview_fingerprint": approved_fingerprint,
                "target_set_sha256": None if seen is None else seen.target_set_sha256,
                "expected_affected_rows": expected_affected_rows,
                "affected_rows": affected_rows,
                "normalized_error_code": code,
            }
        ),
    )
    if cancelled is not None:
        raise RelationalWriteCancelled(observation) from cancelled
    if outcome is not EffectOutcome.SUCCEEDED:
        assert code is not None
        raise RelationalWriteError(
            code,
            (
                f"{label} could not confirm whether the approved write was applied."
                if outcome is EffectOutcome.UNCERTAIN
                else f"{label} did not commit the approved write.{detail}"
            ),
            {
                "receipt_id": receipt_id,
                "outcome": outcome.value,
                "affected_rows": affected_rows,
            },
            effect_observation=observation,
        )
    assert seen is not None
    return VerifiedEffect(
        receipt_id=receipt_id,
        source_id=source_id,
        table=facts.table,
        operation=facts.operation,
        canonical_sql=seen.sql,
        preview_fingerprint=approved_fingerprint,
        intent_sha256=intent,
        target_set_sha256=seen.target_set_sha256,
        affected_rows=seen.affected_rows,
        inserted_rows=seen.inserted_rows,
        updated_rows=seen.updated_rows,
        deleted_rows=seen.deleted_rows,
        skipped_rows=seen.skipped_rows,
        committed_at=finished_at.isoformat(),
        effect_observation=observation,
    )


__all__ = [
    "WriteRefused",
    "before_dispatch",
    "bound_fingerprint",
    "cannot_preview",
    "conclude_write",
    "intent_sha256",
    "json_sha256",
    "row_digest",
    "sample_cell",
    "sum_text",
]
