"""An event routine's check: one fixed read made by code, and what it found."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime
from hashlib import sha256

from .._json import FrozenJsonObject, canonical_json, json_child, json_pointer
from ..capabilities import ExecutionScope, OperationalEffect
from ..capability_runtime import CapabilityRuntime
from ..llm.models import (
    CanonicalMessage,
    MessageRole,
    ModelSensitivity,
    ToolCall,
    ToolResultBlock,
)
from .check_reads import (
    API_READ_TOOL_NAME,
    FINISHED_WORK_TOOL_NAME,
    SOURCE_CHANGES_TOOL_NAME,
)
from .models import (
    MAX_CHECK_ITEMS,
    MAX_EVENT_FACT_BYTES,
    MAX_EVENT_KEY_BYTES,
    NEW,
    Becomes,
    CheckItem,
    CheckResult,
    EventSchedule,
    NewItems,
    ScheduledRoutine,
)
from .owner import RoutineCheckError
from .supervisor import machine_run_input

CHECK_TIMEOUT_SECONDS = 60.0
_LOAD_TOOL_NAME = "toolbox_load"
_FACT_TEXT_CHARACTERS = 200


class RoutineChecker:
    """Make a routine's check in the scope its own runs get, reads only."""

    def __init__(
        self,
        *,
        runtime: CapabilityRuntime,
        scope: Callable[[ScheduledRoutine, str], Awaitable[ExecutionScope]],
        clock: Callable[[], datetime],
        id_factory: Callable[[str], str],
    ) -> None:
        self._runtime = runtime
        self._scope = scope
        self._clock = clock
        self._id_factory = id_factory

    async def __call__(
        self,
        routine: ScheduledRoutine,
        request_sensitivity: ModelSensitivity = ModelSensitivity.PUBLIC,
    ) -> CheckResult:
        schedule = routine.schedule
        if not isinstance(schedule, EventSchedule):
            raise TypeError("only an event routine has a check")
        try:
            async with asyncio.timeout(CHECK_TIMEOUT_SECONDS):
                result = await self._read(routine, schedule, request_sensitivity)
        except TimeoutError as error:
            raise RoutineCheckError(
                "check_timeout",
                f"It took longer than {CHECK_TIMEOUT_SECONDS:.0f} seconds.",
            ) from error
        if result.is_error:
            reported = result.output.get("error")
            facts = reported if isinstance(reported, Mapping) else {}
            details = facts.get("details")
            raise RoutineCheckError(
                str(facts.get("code") or "check_failed"),
                str(facts.get("message") or "The read returned an error."),
                details if isinstance(details, Mapping) else None,
            )
        return CheckResult(
            _found(schedule, result.output.get("data")),
            result.sensitivity or ModelSensitivity.RESTRICTED,
        )

    async def _read(
        self,
        routine: ScheduledRoutine,
        schedule: EventSchedule,
        request_sensitivity: ModelSensitivity,
    ) -> ToolResultBlock:
        run_id = self._id_factory("run")
        scope = await self._scope(routine, f"check:{run_id}")
        if scope.allowed_operational_effects != {OperationalEffect.NONE}:
            raise ValueError("a check's scope must allow reads only")
        run = await self._runtime.freeze_source_scope(
            machine_run_input(
                routine, scope, run_id=run_id, created_at=self._clock(), payload={}
            )
        )
        catalog = await self._runtime.prepare_run(run)
        messages: tuple[CanonicalMessage, ...] = (run.start_message(),)
        if all(entry.view.name != schedule.tool for entry in catalog.entries):
            raise RoutineCheckError(
                "check_tool_unavailable",
                f"{schedule.tool} is not a read this routine can use. A check takes "
                f"data_query, {SOURCE_CHANGES_TOOL_NAME}, {API_READ_TOOL_NAME}, "
                f"{FINISHED_WORK_TOOL_NAME} or a read-only MCP tool.",
            )

        async def call(request: ToolCall) -> ToolResultBlock:
            outcome = await self._runtime.execute_all(
                run,
                (request,),
                projection=self._runtime.project(catalog, messages),
                messages=messages,
                sensitivity=request_sensitivity,
            )
            return outcome.ordered_results[0]

        if all(
            entry.view.name != schedule.tool
            for entry in self._runtime.project(catalog, messages).callable_entries
        ):
            # Most reads are offered on demand: load it as a model would.
            load = ToolCall("load", _LOAD_TOOL_NAME, {"tool_names": (schedule.tool,)})
            loaded = await call(load)
            if loaded.is_error:
                return loaded
            messages = (
                *messages,
                CanonicalMessage(MessageRole.ASSISTANT, tool_calls=(load,)),
                CanonicalMessage(MessageRole.TOOL, content=(loaded,)),
            )
        return await call(ToolCall("check", schedule.tool, schedule.arguments))


def _found(schedule: EventSchedule, data: object) -> tuple[CheckItem, ...]:
    rule = schedule.rule
    if isinstance(rule, Becomes):
        value = _at(data, rule.value)
        return (
            (CheckItem("reached", _facts({"value": value})),)
            if _reached(rule, value)
            else ()
        )
    listed = _parsed(_at(data, rule.items))
    if not isinstance(listed, (list, tuple)):
        raise RoutineCheckError(
            "check_result_shape", f"{rule.items} is not a list in the result."
        )
    if len(listed) > MAX_CHECK_ITEMS:
        raise RoutineCheckError(
            "check_too_many_items",
            f"It returned {len(listed)} items; at most {MAX_CHECK_ITEMS} are allowed.",
        )
    items: dict[str, CheckItem] = {}
    for item in listed:
        if not isinstance(item, Mapping):
            raise RoutineCheckError(
                "check_result_shape", f"{rule.items} does not list objects."
            )
        key = _key(rule, item)
        state = NEW
        if schedule.tool == SOURCE_CHANGES_TOOL_NAME and "state" in item:
            state = str(item["state"])
        items.setdefault(key, CheckItem(key, _facts(item), state))
    return tuple(items.values())


def _key(rule: NewItems, item: Mapping[str, object]) -> str:
    values = [_at(item, field) for field in rule.id_fields]
    if values[0] is None:
        raise RoutineCheckError(
            "check_result_shape", f"An item has no {rule.id_fields[0]}."
        )
    key = canonical_json(values)
    if len(key.encode("utf-8")) > MAX_EVENT_KEY_BYTES:
        key = "sha256:" + sha256(key.encode("utf-8")).hexdigest()
    return key


def _at(value: object, path: str) -> object:
    """The value a path names; past the end of a list there is none yet."""

    # An identity field is usually a plain name; a nested one needs a pointer.
    for step in json_pointer(path) if path.startswith("/") else (path,):
        value = _parsed(value)
        if value is None:
            return None
        try:
            value = json_child(value, step)
        except IndexError:
            return None
        except KeyError as error:
            inside = (
                ", ".join(sorted(map(str, value))[:20])
                if isinstance(value, Mapping)
                else ""
            )
            raise RoutineCheckError(
                "check_result_shape",
                f"The result has no {path}: {step!r} is not one of "
                f"{inside or 'its fields; there are none'}.",
            ) from error
    return value


def _parsed(value: object) -> object:
    """Many MCP servers return their JSON as text."""

    if not isinstance(value, str) or not value.lstrip().startswith(("{", "[")):
        return value
    try:
        return json.loads(value, parse_constant=lambda _: None)
    except ValueError:
        return value


def _reached(rule: Becomes, value: object) -> bool:
    if rule.operator == "equals":
        if isinstance(value, bool) or isinstance(rule.target, bool):
            return value is rule.target
        if isinstance(rule.target, (int, float)):
            return _number(value) == rule.target
        return value == rule.target
    if value is None:
        return False
    number = _number(value)
    if number is None:
        raise RoutineCheckError("check_result_shape", f"{rule.value} is not a number.")
    assert isinstance(rule.target, (int, float))
    return number > rule.target if rule.operator == "above" else number < rule.target


def _number(value: object) -> float | None:
    """Exact decimals arrive as text."""

    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _facts(item: Mapping[str, object]) -> FrozenJsonObject:
    """What a run is told of one item; it reads the rest itself."""

    if len(canonical_json(item).encode("utf-8")) <= MAX_EVENT_FACT_BYTES:
        return FrozenJsonObject.from_mapping(item)
    facts: dict[str, object] = {}
    size = 0
    for name, value in item.items():
        if isinstance(value, (Mapping, list, tuple)):
            value = canonical_json(value)
        if isinstance(value, str) and len(value) > _FACT_TEXT_CHARACTERS:
            value = value[:_FACT_TEXT_CHARACTERS] + "…"
        size += len(canonical_json({name: value}).encode("utf-8"))
        if size > MAX_EVENT_FACT_BYTES:
            break
        facts[name] = value
    return FrozenJsonObject.from_mapping(facts)


__all__ = ["RoutineChecker"]
