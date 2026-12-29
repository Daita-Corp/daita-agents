"""Reads only an event routine's check may make; no model run is offered them."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Protocol, cast

from .._json import FrozenJsonObject, canonical_json
from ..artifacts.models import ArtifactRef
from ..capabilities import (
    AccessMode,
    Capability,
    CapabilityDeclarations,
    CapabilityInputError,
    Executor,
    ToolboxId,
    ToolExecution,
    ToolLoadMode,
    ToolOutput,
    ToolPresentation,
    ToolTextTrust,
    ToolView,
    source_id_schema,
)
from ..capability_runtime import CapabilityFailure, SideEffectPlan
from ..catalog.models import CatalogChange, CatalogChangeKind, ResourceKind
from ..distribution.models import DeliverySubjectKind, DeliveryView
from ..llm.models import ModelSensitivity, ToolCall
from ..loop.models import RunInput
from ..sources.backends import FetchBackend
from ..sources.models import SourceRegistration
from .models import (
    OWN,
    SETTLING,
    EventSchedule,
    RoutineOccurrence,
    ScheduledRoutine,
    routine_subrun_occurrence,
)

CHECK_READS_DOMAIN_OWNER_ID = "check_reads"
SOURCE_CHANGES_TOOL_NAME = "source_changes"
API_READ_TOOL_NAME = "api_read"
FINISHED_WORK_TOOL_NAME = "finished_work"

_MAX_CHANGES = 500
# Below the fixed bound on one tool result; the oldest changes are left out.
_MAX_CHANGES_BYTES = 200_000
_MAX_COLUMNS = 20
# A file must be the same in two looks this far apart: a copy may still be going on.
_SETTLE_TIME = timedelta(seconds=10)
_MAX_OWN_ARTIFACTS = 500


class CheckReadStore(Protocol):
    async def load_source(
        self, agent_id: str, source_id: str
    ) -> SourceRegistration | None: ...

    async def list_catalog_changes(
        self, agent_id: str, source_id: str, *, limit: int = ...
    ) -> tuple[CatalogChange, ...]: ...

    async def load_scheduled_routine(
        self, agent_id: str, routine_id: str
    ) -> ScheduledRoutine | None: ...

    async def load_routine_occurrence(
        self, agent_id: str, occurrence_id: str
    ) -> RoutineOccurrence | None: ...


class SourceChangesExecutor:
    """List a source's logged changes after ``look`` brought the log up to date.

    ``look`` returns where a folder's files are, and raises when it cannot look.
    """

    executor_id = "check_reads.source_changes.executor"

    def __init__(
        self,
        agent_id: str,
        store: CheckReadStore,
        *,
        look: Callable[[SourceRegistration], Awaitable[Path | None]],
        list_artifacts: Callable[[int], Awaitable[tuple[ArtifactRef, ...]]],
        clock: Callable[[], datetime],
    ) -> None:
        self._agent_id = agent_id
        self._store = store
        self._look = look
        self._list_artifacts = list_artifacts
        self._clock = clock

    async def execute(self, request: ToolExecution) -> ToolOutput:
        source_id = cast(str, request.arguments["source_id"])
        scope = request.source_scope
        registration = await self._store.load_source(self._agent_id, source_id)
        if (
            registration is None
            or not registration.active
            or scope is None
            or source_id not in scope.source_ids
        ):
            raise CapabilityInputError(
                "source_scope_violation", "This routine may not read that source."
            )
        started = self._clock()
        root = await self._look(registration)
        listed: dict[str, CatalogChange] = {}
        for change in await self._store.list_catalog_changes(
            self._agent_id, source_id, limit=_MAX_CHANGES
        ):
            if (
                source_id in scope.unrestricted_source_ids
                or change.resource_id in scope.resource_ids
            ) and _counts(change):
                # A file's newest change stands for the ones before it.
                key = change.resource_id if _is_file(change) else str(change.sequence)
                listed.setdefault(key, change)
        assert request.execution_scope is not None
        own = await self._own(
            root, tuple(listed.values()), request.execution_scope.routine_id
        )
        rows: list[dict[str, object]] = []
        size = 0
        for change in listed.values():
            row = _change_row(change)
            if change.resource_id in own:
                row["state"] = OWN
            elif _is_file(change) and change.changed_at > started - _SETTLE_TIME:
                row["state"] = SETTLING
            size += len(canonical_json(row).encode("utf-8"))
            if size > _MAX_CHANGES_BYTES:
                break
            rows.append(row)
        return ToolOutput(
            kind="check_reads.source_changes",
            data={"changes": rows},
            sensitivity=registration.presentation_sensitivity,
            sensitivity_provenance={"source_id": source_id},
        )

    async def _own(
        self,
        root: Path | None,
        changes: tuple[CatalogChange, ...],
        routine_id: str | None,
    ) -> frozenset[str]:
        """The changed files that still hold what this routine itself saved."""

        files = {
            change.resource_id: change.native_identity
            for change in changes
            if change.kind is not CatalogChangeKind.REMOVED and _is_file(change)
        }
        if root is None or not files or routine_id is None:
            return frozenset()
        # shortcut: an older output copied back in counts as a person's file;
        # look artifacts up by hash if routines ever keep more than this.
        saved = await self._list_artifacts(_MAX_OWN_ARTIFACTS)
        found = await asyncio.to_thread(
            _digests, root, files, frozenset(ref.byte_size for ref in saved)
        )
        digests = set(found.values())
        own = {
            ref.sha256
            for ref in saved
            if ref.sha256 in digests and await self._saved_by(ref, routine_id)
        }
        return frozenset(item for item, digest in found.items() if digest in own)

    async def _saved_by(self, ref: ArtifactRef, routine_id: str) -> bool:
        if ref.conversation_id == routine_id:
            return True
        # A helper run of one of its occurrences.
        occurrence_id = routine_subrun_occurrence(ref.conversation_id)
        if occurrence_id is None:
            return False
        occurrence = await self._store.load_routine_occurrence(
            self._agent_id, occurrence_id
        )
        return occurrence is not None and occurrence.routine_id == routine_id


def _digests(
    root: Path, files: Mapping[str, str], sizes: frozenset[int]
) -> dict[str, str]:
    found: dict[str, str] = {}
    for resource_id, path in files.items():
        try:
            if (root / path).stat().st_size in sizes:
                content = (root / path).read_bytes()
                found[resource_id] = "sha256:" + sha256(content).hexdigest()
        except OSError:
            continue
    return found


def _side_kind(change: CatalogChange) -> ResourceKind:
    side = change.after or change.before
    assert side is not None
    return side.kind


def _is_file(change: CatalogChange) -> bool:
    return _side_kind(change) is ResourceKind.FILE


def _counts(change: CatalogChange) -> bool:
    if _is_file(change):
        # Office keeps such a file beside an open workbook.
        return not Path(change.native_identity).name.startswith("~$")
    return _side_kind(change) in {ResourceKind.TABLE, ResourceKind.VIEW}


def _change_row(change: CatalogChange) -> dict[str, object]:
    row: dict[str, object] = {
        "sequence": change.sequence,
        "change": change.kind.value,
        "kind": _side_kind(change).value,
        "name": change.native_identity,
        "changed_at": change.changed_at.isoformat(),
    }
    if change.before is not None and change.after is not None:
        before, after = dict(change.before.columns), dict(change.after.columns)
        for name, columns in (
            ("columns_added", after.keys() - before.keys()),
            ("columns_removed", before.keys() - after.keys()),
            (
                "columns_retyped",
                {c for c in after.keys() & before.keys() if after[c] != before[c]},
            ),
        ):
            if columns:
                row[name] = sorted(columns)[:_MAX_COLUMNS]
    return row


class ApiReadExecutor:
    executor_id = "check_reads.api_read.executor"

    def __init__(self, agent_id: str, backends: Mapping[str, FetchBackend]) -> None:
        self._agent_id = agent_id
        self._backends = dict(backends)

    async def execute(self, request: ToolExecution) -> ToolOutput:
        source_id = cast(str, request.arguments["source_id"])
        scope = request.source_scope
        label = None if scope is None else scope.source_labels.get(source_id)
        backend = None if label is None else self._backends.get(label[1])
        if scope is None or source_id not in scope.unrestricted_source_ids:
            raise CapabilityInputError(
                "fetch_requires_full_read",
                "Reading an API needs permission to read this whole source.",
            )
        if backend is None:
            raise CapabilityInputError(
                "source_operation_unsupported",
                "The selected source is not an API source.",
            )
        result = await backend.read_json(
            agent_id=self._agent_id,
            source_id=source_id,
            path=cast(str, request.arguments["path"]),
            query=cast(Mapping[str, object], request.arguments.get("query", {})),
        )
        return ToolOutput(
            kind="check_reads.api_read",
            data=result.data,
            sensitivity=result.sensitivity,
            sensitivity_provenance=result.provenance,
        )


class FinishedWorkExecutor:
    executor_id = "check_reads.finished_work.executor"

    def __init__(
        self,
        agent_id: str,
        store: CheckReadStore,
        list_deliveries: Callable[[], Awaitable[tuple[DeliveryView, ...]]],
    ) -> None:
        self._agent_id = agent_id
        self._store = store
        self._list_deliveries = list_deliveries

    async def execute(self, request: ToolExecution) -> ToolOutput:
        assert request.execution_scope is not None
        watching = request.execution_scope.routine_id
        wanted = request.arguments.get("routine_id")
        if wanted is not None and (
            wanted == watching
            or await self._store.load_scheduled_routine(
                self._agent_id, cast(str, wanted)
            )
            is None
        ):
            raise CapabilityInputError(
                "routine_not_found", "There is no other routine with that routine_id."
            )
        rows: list[dict[str, object]] = []
        levels = [ModelSensitivity.INTERNAL]
        for item in await self._list_deliveries():
            row = _finished_row(item)
            if item.subject_kind is DeliverySubjectKind.ROUTINE_OCCURRENCE:
                occurrence = await self._store.load_routine_occurrence(
                    self._agent_id, item.subject_id
                )
                routine = (
                    None
                    if occurrence is None
                    else await self._store.load_scheduled_routine(
                        self._agent_id, occurrence.routine_id
                    )
                )
                if (
                    routine is None
                    or routine.routine_id == watching
                    or wanted not in (None, routine.routine_id)
                    # Two routines that watch all work would start each other.
                    or (wanted is None and _watches_work(routine))
                ):
                    continue
                row |= {"routine_id": routine.routine_id, "title": routine.title}
            elif wanted is not None:
                continue
            else:
                row["job_id"] = item.subject_id
            rows.append(row)
            levels.append(item.effective_sensitivity)
        return ToolOutput(
            kind="check_reads.finished_work",
            data={"finished": rows},
            sensitivity=max(levels, key=lambda level: level.routing_rank),
            sensitivity_provenance={"authority": "distribution_owner"},
        )


def _finished_row(item: DeliveryView) -> dict[str, object]:
    return {
        "delivery_id": item.delivery_id,
        "result": item.conclusion_state.value,
        "summary": item.conclusion_preview,
        "files": len(item.artifact_references),
        "finished_at": item.created_at.isoformat(),
    }


def _watches_work(routine: ScheduledRoutine) -> bool:
    schedule = routine.schedule
    return (
        isinstance(schedule, EventSchedule) and schedule.tool == FINISHED_WORK_TOOL_NAME
    )


class CheckReadsDomain:
    """Offer these reads to a scope that names them, which only a check's does."""

    domain_owner_id = CHECK_READS_DOMAIN_OWNER_ID

    def __init__(
        self,
        declarations: CapabilityDeclarations,
        outbound_sensitivity: Callable[[str, str], Awaitable[ModelSensitivity | None]],
    ) -> None:
        self._declarations = declarations
        self._outbound_sensitivity = outbound_sensitivity

    @property
    def declarations(self) -> CapabilityDeclarations:
        return self._declarations

    async def project(self, run: RunInput) -> tuple[str, ...]:
        scope = run.execution_scope
        return tuple(
            view.name
            for view in self._declarations.tool_views
            if scope is not None and view.capability_id in scope.allowed_capability_ids
        )

    def normalize_arguments(
        self, capability: Capability, arguments: Mapping[str, object]
    ) -> Mapping[str, object]:
        del capability
        return arguments

    async def prepare_call(
        self,
        run: RunInput,
        call: ToolCall,
        capability: Capability,
        arguments: FrozenJsonObject,
        *,
        request_sensitivity: ModelSensitivity,
    ) -> FrozenJsonObject:
        del call
        scope = run.execution_scope
        if scope is None or capability.id not in scope.allowed_capability_ids:
            raise ValueError("only an event routine's check may make this read")
        if capability.executor_id == ApiReadExecutor.executor_id:
            ceiling = await self._outbound_sensitivity(
                run.agent_id, cast(str, arguments["source_id"])
            )
            if (
                ceiling is None
                or request_sensitivity.routing_rank > ceiling.routing_rank
            ):
                raise CapabilityInputError(
                    "fetch_outbound_sensitivity_exceeded",
                    "This conversation holds data more sensitive than this API may "
                    "receive, so no request is sent.",
                )
        return arguments

    async def side_effect_plan(
        self,
        run: RunInput,
        call: ToolCall,
        capability: Capability,
        execution: ToolExecution,
        fingerprint: FrozenJsonObject,
    ) -> SideEffectPlan:
        del run, call, capability, execution, fingerprint
        raise ValueError("check reads are effect-free")

    async def finalize_output(
        self,
        run: RunInput,
        call: ToolCall,
        capability: Capability,
        arguments: FrozenJsonObject,
        output: ToolOutput,
        *,
        request_sensitivity: ModelSensitivity,
    ) -> ToolOutput:
        del run, call, capability, arguments, request_sensitivity
        return output

    def normalize_error(
        self, call: ToolCall, error: BaseException
    ) -> CapabilityFailure | None:
        del call
        from ..adapters.local_workspace import LocalWorkspaceError
        from ..sources.types.http.http import HttpFetchError

        if isinstance(error, (HttpFetchError, LocalWorkspaceError)):
            return CapabilityFailure(error.code, error.message, error.details)
        return None


def check_read_declarations(
    executors: tuple[Executor, ...],
) -> CapabilityDeclarations:
    """Declare the reads this host has an executor for."""

    source = {"source_id": source_id_schema()}
    declared = (
        (
            SOURCE_CHANGES_TOOL_NAME,
            "Files, tables and views added, changed or removed in a source.",
            source,
            ("source_id",),
            "changes",
            AccessMode.READ,
        ),
        (
            API_READ_TOOL_NAME,
            "The JSON an API source answers to one GET; nothing is saved.",
            {
                **source,
                "path": {"type": "string", "minLength": 1, "maxLength": 2_048},
                "query": {
                    "type": "object",
                    "maxProperties": 64,
                    "additionalProperties": {"type": ["string", "number", "boolean"]},
                },
            },
            ("source_id", "path"),
            "body",
            AccessMode.READ,
        ),
        (
            FINISHED_WORK_TOOL_NAME,
            "Jobs and other routines' runs that finished.",
            {"routine_id": {"type": "string", "minLength": 1, "maxLength": 128}},
            (),
            "finished",
            AccessMode.NONE,
        ),
    )
    available = {item.executor_id for item in executors}
    capabilities = tuple(
        Capability(
            id=f"check_reads.{name}",
            description=description,
            input_schema={
                "type": "object",
                "properties": properties,
                "required": list(required),
                "additionalProperties": False,
            },
            output_kind=f"check_reads.{name}",
            output_schema={
                "type": "object",
                "properties": {field: {}},
                "required": [field],
                "additionalProperties": True,
            },
            executor_id=f"check_reads.{name}.executor",
            access_mode=access,
        )
        for name, description, properties, required, field, access in declared
        if f"check_reads.{name}.executor" in available
    )
    return CapabilityDeclarations(
        domain_owner_id=CHECK_READS_DOMAIN_OWNER_ID,
        capabilities=capabilities,
        executor_ids=tuple(item.executor_id for item in capabilities),
        tool_views=tuple(
            ToolView(
                name=item.id.removeprefix("check_reads."),
                capability_id=item.id,
                description=item.description,
                presentation=ToolPresentation(
                    toolbox_id=ToolboxId.ROUTINES,
                    load_mode=ToolLoadMode.ON_DEMAND,
                    text_trust=ToolTextTrust.CODE,
                    summary=item.description,
                    when_to_use="Only as an event routine's check.",
                    keywords=("event", "check"),
                ),
            )
            for item in capabilities
        ),
    )


__all__ = [
    "API_READ_TOOL_NAME",
    "CHECK_READS_DOMAIN_OWNER_ID",
    "FINISHED_WORK_TOOL_NAME",
    "SOURCE_CHANGES_TOOL_NAME",
    "ApiReadExecutor",
    "CheckReadStore",
    "CheckReadsDomain",
    "FinishedWorkExecutor",
    "SourceChangesExecutor",
    "check_read_declarations",
]
