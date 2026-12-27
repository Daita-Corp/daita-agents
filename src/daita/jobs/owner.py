"""Own checklist-job records: start, answer, cancel and the model's job tools."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from typing import Protocol, cast

from .._json import canonical_json
from ..capabilities import EffectOutcome, RecoveryKind, ToolRecovery
from ..distribution.models import (
    Delivery,
    DeliverySubjectKind,
    OutcomeArtifactReference,
    OutcomeConclusionKind,
    OutcomeState,
    conclusion_preview_projection,
)
from ..distribution.owner import construct_logical_delivery, conversation_inbox_target
from ..grants import ActionGrant, ConversationPermissions, Grant
from ..llm.models import ModelSensitivity
from ..routines.owner import RoutineError, _resolve_sources
from ..scope import ScopeRefs
from ..sources.models import SourceRegistration
from ..storage.errors import JobStoreConflictError
from ..storage.sqlite_records import EffectReceipt
from .models import (
    JOB_LIMIT_FAILURES,
    JOB_RUN_LIMIT,
    JOB_TOKEN_LIMIT_RUNS,
    LIVE_JOB_STATES,
    MAX_ANSWER_CHARACTERS,
    MAX_ANSWERS,
    MAX_DELEGATIONS,
    MAX_FINAL_SUMMARY_CHARACTERS,
    MAX_GOAL_CHARACTERS,
    MAX_JOB_LIST_PAGE_SIZE,
    MAX_OBJECTIVE_CHARACTERS,
    MAX_QUESTION_CHARACTERS,
    MAX_SUMMARY_CHARACTERS,
    UNCERTAIN_WRITE_QUESTION,
    ChecklistStatus,
    Delegation,
    DelegationState,
    Job,
    JobError,
    JobState,
    UserAnswer,
    clean_text,
    require_startable,
    with_item_status,
    written_checklist,
)

# Every job result goes to its conversation's Inbox, with no ceiling of its own.
JOB_INBOX_SENSITIVITY = ModelSensitivity.RESTRICTED
_LIMIT_QUESTION = "The job reached its limits. Raise them and continue?"
_CONFLICT_RETRIES = 8
# Ten totals with names this long stay well inside a sub-run's summary.
_SUMMARY_TOTALS = 10
_NAME_CHARACTERS = 128
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
# Separates a job's objective from the conversation context it started with.
JOB_CONTEXT_HEADING = "\n\nContext from the conversation that started this job:\n"
_OPEN_ITEMS = frozenset({ChecklistStatus.PENDING, ChecklistStatus.IN_PROGRESS})


class JobStore(Protocol):
    async def list_sources(self, agent_id: str) -> tuple[SourceRegistration, ...]: ...

    async def admit_job(self, job: Job) -> Job: ...

    async def load_job(self, agent_id: str, job_id: str) -> Job | None: ...

    async def list_jobs(
        self,
        agent_id: str,
        *,
        states: frozenset[JobState],
        limit: int,
        created_after: tuple[datetime, str] | None = None,
    ) -> tuple[Job, ...]: ...

    async def replace_job(self, job: Job) -> Job: ...

    async def finish_job(self, job: Job, delivery: Delivery | None) -> Job: ...

    async def job_effect_receipts(
        self, agent_id: str, job_id: str
    ) -> tuple[EffectReceipt, ...]: ...

    async def load_conversation_permissions(
        self, agent_id: str, conversation_id: str
    ) -> ConversationPermissions: ...


class JobOwner:
    """The one writer of job records in this process.

    Record changes are serialized here and compare-and-set in the store, so a
    receipt that holds a job for a person is never overwritten.
    """

    def __init__(
        self,
        *,
        agent_id: str,
        store: JobStore,
        clock: Callable[[], datetime],
        id_factory: Callable[[str], str],
        per_run_max_tokens: int,
    ) -> None:
        if not isinstance(agent_id, str) or not agent_id:
            raise ValueError("job owner agent_id must be non-empty text")
        if per_run_max_tokens < 1:
            raise ValueError("job owner needs the agent's run limits")
        self.agent_id = agent_id
        self._store = store
        self._clock = clock
        self._id_factory = id_factory
        self._token_allowance = JOB_TOKEN_LIMIT_RUNS * per_run_max_tokens
        self._lock = asyncio.Lock()
        self._wake: Callable[[], None] | None = None
        self._cancel: Callable[[str], None] | None = None
        self._ended: Callable[[str], Awaitable[None]] | None = None

    def bind_supervisor(
        self, *, wake: Callable[[], None], cancel: Callable[[str], None]
    ) -> None:
        if self._wake is not None:
            raise RuntimeError("job owner is already bound to a supervisor")
        self._wake = wake
        self._cancel = cancel

    def bind_ended(self, ended: Callable[[str], Awaitable[None]]) -> None:
        """Call ``ended`` with a job's id once it finishes for good.

        A job stopped by its run or token limit is not ended: an answer can
        resume it.
        """

        self._ended = ended

    # People and foreground runs.

    async def start(
        self,
        objective: str,
        *,
        conversation_id: str,
        sources: Iterable[str] = (),
        refs: ScopeRefs | None = None,
        within: frozenset[str] | None = None,
        context: str = "",
    ) -> Job:
        """Start a job; ``within`` is the scope of the run asking, when one is.

        ``context`` is what the conversation settled, written by the model
        that started the job. It is kept after the objective, inside the
        objective's bound, so every run of the job reads it.
        """

        text = clean_text(objective, MAX_OBJECTIVE_CHARACTERS, lines=True)
        if not text:
            raise JobError("job_objective_required", "A job needs an objective.")
        room = MAX_OBJECTIVE_CHARACTERS - len(text) - len(JOB_CONTEXT_HEADING)
        background = clean_text(context, max(room, 0), lines=True) if room > 1 else ""
        if background:
            text += JOB_CONTEXT_HEADING + background
        source_ids = await self.resolve_sources(tuple(sources), refs, within=within)
        if not source_ids and within is not None:
            # A job naming no source reads every current one, unless the run
            # asking reads fewer: model text never widens that run's scope.
            active = {
                item.id
                for item in await self._store.list_sources(self.agent_id)
                if item.active
            }
            if active - within:
                source_ids = tuple(sorted(active & within))
                if not source_ids:
                    raise JobError(
                        "job_source_outside_run",
                        "This run reads no source a job can read.",
                    )
        now = self._clock()
        job = Job(
            job_id=self._id_factory("job"),
            agent_id=self.agent_id,
            conversation_id=conversation_id,
            objective=text,
            source_ids=source_ids,
            state=JobState.RUNNING,
            created_at=now,
            updated_at=now,
            run_limit=JOB_RUN_LIMIT,
            token_limit=self._token_allowance,
        )
        admitted = await self._store.admit_job(job)
        self._notify()
        return admitted

    async def source_names(self, source_ids: tuple[str, ...]) -> tuple[str, ...]:
        """Display names of current sources, in ``source_ids`` order."""

        names = {
            item.id: item.display_name
            for item in await self._store.list_sources(self.agent_id)
        }
        return tuple(names.get(source_id, source_id) for source_id in source_ids)

    async def resolve_sources(
        self,
        requested: tuple[str, ...],
        refs: ScopeRefs | None = None,
        *,
        within: frozenset[str] | None = None,
    ) -> tuple[str, ...]:
        """Resolve source names or ids (or a stored run's handles) to current sources.

        With ``within``, a source outside it is as unknown as one that does not
        exist, and a refusal lists only the sources inside.
        """

        if not requested:
            return ()
        registrations = tuple(
            item
            for item in await self._store.list_sources(self.agent_id)
            if item.active and (within is None or item.id in within)
        )
        try:
            return _resolve_sources(requested, registrations, refs)
        except RoutineError as error:
            raise JobError(
                (
                    error.code
                    if error.code == "source_ambiguous"
                    else "job_source_unknown"
                ),
                str(error),
                _recovery(error.details),
            ) from None

    async def list(
        self, *, states: frozenset[JobState] = frozenset(), limit: int = 50
    ) -> tuple[Job, ...]:
        if not 1 <= limit <= MAX_JOB_LIST_PAGE_SIZE:
            raise ValueError("job list limit is outside its bound")
        return await self._store.list_jobs(self.agent_id, states=states, limit=limit)

    async def every(self, states: frozenset[JobState]) -> AsyncIterator[Job]:
        """Every job in ``states``, page by page in creation order."""

        after = (_EPOCH, "")
        while True:
            page = await self._store.list_jobs(
                self.agent_id,
                states=states,
                limit=MAX_JOB_LIST_PAGE_SIZE,
                created_after=after,
            )
            for job in page:
                yield job
            if len(page) < MAX_JOB_LIST_PAGE_SIZE:
                return
            after = (page[-1].created_at, page[-1].job_id)

    async def inspect(self, job_id: str) -> Job | None:
        return await self._store.load_job(self.agent_id, job_id)

    async def committed_writes(self, job_id: str) -> tuple[EffectReceipt, ...]:
        return await self._store.job_effect_receipts(self.agent_id, job_id)

    async def permissions(self, job: Job) -> ConversationPermissions:
        """What the person allowed in the conversation that started the job."""

        return await self._store.load_conversation_permissions(
            self.agent_id, job.conversation_id
        )

    async def write_totals(
        self,
        receipts: Iterable[EffectReceipt],
        *,
        grants: Iterable[Grant] = (),
        limit: int,
    ) -> tuple[Mapping[str, object], ...]:
        """Writes totalled by table and operation, or by tool for an MCP action.

        An action allowed in advance is told apart by the values its permission
        in ``grants`` fixes; once revoked, a permission no longer says them.
        The latest written come first; one last entry counts those past ``limit``.
        """

        names = {
            item.id: item.display_name
            for item in await self._store.list_sources(self.agent_id)
        }
        fixed = {
            item.digest: _name(canonical_json(item.fixed))
            for item in grants
            if isinstance(item, ActionGrant) and item.fixed
        }
        totals: dict[tuple[object, ...], dict[str, object]] = {}
        for receipt in receipts:
            facts: Mapping[str, object] = receipt.payload or {}
            table, source_id = facts.get("table"), facts.get("source_id")
            operation = facts.get("operation")
            tool = facts.get("remote_tool_name", receipt.capability_id)
            values = fixed.get(receipt.capability_grant_digest or "")
            key = (receipt.capability_id, source_id, table or tool, operation, values)
            # Reinserted, so the latest written comes last.
            total = totals.pop(key, None) or (
                {
                    "tool": _name(tool),
                    **({"fixed": values} if values else {}),
                    "writes": 0,
                }
                if table is None
                else {
                    "operation": operation,
                    "table": _name(table),
                    "source": _name(names.get(str(source_id), source_id)),
                    "rows": 0,
                    "writes": 0,
                }
            )
            total["writes"] = cast(int, total["writes"]) + 1
            if table is not None:
                # A write with an unknown outcome has only the rows it was to change.
                rows = facts.get("affected_rows")
                if rows is None:
                    rows = facts.get("expected_affected_rows")
                total["rows"] = cast(int, total["rows"]) + cast(int, rows or 0)
            totals[key] = total
        latest = tuple(reversed(totals.values()))
        if others := latest[limit:]:
            count = sum(cast(int, item["writes"]) for item in others)
            rest = {"other_tables_or_tools": len(others), "writes": count}
            return (*latest[:limit], rest)
        return latest

    async def _written(self, job_id: str, delegation_id: str) -> str:
        """What a sub-run wrote, one line per certainty, or empty text."""

        job = await self.inspect(job_id)
        run_ids = {
            item.run_id
            for item in (() if job is None else job.delegations)
            if item.id == delegation_id
        }
        receipts = [
            item
            for item in await self.committed_writes(job_id)
            if item.run_id in run_ids
        ]
        grants = () if job is None else (await self.permissions(job)).grants
        lines = []
        for label, outcomes in (
            ("Written with the person's approval", {EffectOutcome.SUCCEEDED}),
            (
                "Outcome unknown, may have been written",
                {EffectOutcome.STARTED, EffectOutcome.UNCERTAIN},
            ),
        ):
            totals = await self.write_totals(
                (item for item in receipts if item.outcome in outcomes),
                grants=grants,
                limit=_SUMMARY_TOTALS,
            )
            if totals:
                lines.append(f"{label}: " + "; ".join(map(_total_text, totals)) + ".")
        return "\n".join(lines)

    async def answer(self, job_id: str, text: str) -> Job:
        """Answer a job's question, or raise a limit it stopped at, and resume."""

        answer = clean_text(text, MAX_ANSWER_CHARACTERS, lines=True)
        if not answer:
            raise JobError("job_answer_required", "An answer needs some text.")

        def change(job: Job) -> Job:
            now = max(self._clock(), job.updated_at)
            if job.state is JobState.WAITING_FOR_YOU:
                assert job.question is not None
                if job.question == UNCERTAIN_WRITE_QUESTION:
                    raise JobError(
                        "job_write_uncertain",
                        "Resolve the uncertain write under Effects first; the job "
                        "continues once nothing is uncertain.",
                    )
                return replace(
                    job,
                    state=JobState.RUNNING,
                    question=None,
                    answers=_answers(job, job.question, answer, now),
                    updated_at=now,
                )
            if job.state is JobState.FAILED and job.failure_code in JOB_LIMIT_FAILURES:
                return replace(
                    job,
                    state=JobState.RUNNING,
                    failure_code=None,
                    run_limit=job.run_limit + JOB_RUN_LIMIT,
                    token_limit=job.token_limit + self._token_allowance,
                    answers=_answers(job, _LIMIT_QUESTION, answer, now),
                    updated_at=now,
                )
            raise JobError(
                "job_not_waiting",
                "This job is not waiting for you.",
                ToolRecovery(RecoveryKind.TERMINAL, f"The job is {job.state.value}."),
            )

        answered = await self._required_update(job_id, change)
        self._notify()
        return answered

    async def cancel(self, job_id: str) -> Job | None:
        def change(job: Job) -> Job | None:
            if job.state not in LIVE_JOB_STATES:
                return None
            return replace(
                job,
                state=JobState.CANCELLED,
                question=None,
                delegations=tuple(
                    (
                        replace(item, state=DelegationState.CANCELLED)
                        if item.state is DelegationState.RUNNING
                        else item
                    )
                    for item in job.delegations
                ),
                updated_at=max(self._clock(), job.updated_at),
            )

        current = await self._update(job_id, change)
        if current is not None and self._cancel is not None:
            self._cancel(job_id)
        return current

    # The job's own runs.

    async def write_checklist(
        self, job_id: str, items: Iterable[Mapping[str, object]], *, merge: bool
    ) -> Job:
        raw = tuple(items)
        return await self._required_update(
            job_id,
            lambda job: replace(
                _running(job),
                checklist=written_checklist(job.checklist, raw, merge=merge),
                updated_at=max(self._clock(), job.updated_at),
            ),
        )

    async def ask(self, job_id: str, question: str) -> Job:
        text = clean_text(question, MAX_QUESTION_CHARACTERS, lines=True)
        if not text:
            raise JobError("job_question_required", "A question needs some text.")
        asked = await self._required_update(
            job_id,
            lambda job: replace(
                _running(job),
                state=JobState.WAITING_FOR_YOU,
                question=text,
                updated_at=max(self._clock(), job.updated_at),
            ),
        )
        self._notify()
        return asked

    async def begin_delegation(
        self, job_id: str, *, run_id: str, goal: str, item: str | None
    ) -> tuple[Job, Delegation]:
        delegation = Delegation(
            id=self._id_factory("delegation"),
            goal=clean_text(goal, MAX_GOAL_CHARACTERS, lines=True) or "Sub-run",
            state=DelegationState.RUNNING,
            run_id=run_id,
            item=item,
        )

        def change(job: Job) -> Job:
            _running(job)
            if job.tokens_used >= job.token_limit:
                raise JobError(
                    "job_token_limit_reached",
                    f"The job has used its token budget ({job.tokens_used:,} of "
                    f"{job.token_limit:,} tokens); no new sub-run can start.",
                )
            if len(job.delegations) >= MAX_DELEGATIONS:
                raise JobError(
                    "job_delegation_limit",
                    f"A job delegates at most {MAX_DELEGATIONS} times.",
                )
            checklist = job.checklist
            if item is not None:
                if item not in {entry.id for entry in checklist}:
                    raise JobError(
                        "checklist_item_unknown", f"No checklist item {item}."
                    )
                current = next(entry for entry in checklist if entry.id == item)
                if current.status in {
                    ChecklistStatus.DONE,
                    ChecklistStatus.CANCELLED,
                }:
                    raise JobError(
                        "checklist_item_finished",
                        f"Item {item} is already {current.status.value}.",
                    )
                require_startable(checklist, item)
                checklist = with_item_status(
                    checklist, item, ChecklistStatus.IN_PROGRESS
                )
            return replace(
                job,
                checklist=checklist,
                delegations=(*job.delegations, delegation),
                updated_at=max(self._clock(), job.updated_at),
            )

        return await self._required_update(job_id, change), delegation

    async def end_delegation(
        self,
        job_id: str,
        delegation_id: str,
        *,
        state: DelegationState,
        summary: str,
        tokens: int,
        sensitivity: ModelSensitivity = ModelSensitivity.PUBLIC,
    ) -> Job | None:
        """Record a sub-run's end; its item is done, or pending again.

        The summary opens with what the sub-run wrote, from its receipts, so
        no length limit cuts it off.
        """

        written = await self._written(job_id, delegation_id)
        text = (
            clean_text(
                f"{written}\n\n{summary}" if written else summary,
                MAX_SUMMARY_CHARACTERS,
                lines=True,
            )
            or None
        )

        def change(job: Job) -> Job | None:
            current = next(
                (item for item in job.delegations if item.id == delegation_id), None
            )
            if current is None:
                return None
            checklist = job.checklist
            if (
                current.item is not None
                and current.state is DelegationState.RUNNING
                and current.item in {entry.id for entry in checklist}
            ):
                checklist = with_item_status(
                    checklist,
                    current.item,
                    (
                        ChecklistStatus.DONE
                        if state is DelegationState.DONE
                        else ChecklistStatus.PENDING
                    ),
                )
            ended = replace(
                current,
                state=(
                    current.state
                    if current.state is not DelegationState.RUNNING
                    else state
                ),
                summary=text,
            )
            return replace(
                job,
                checklist=checklist,
                delegations=tuple(
                    ended if item.id == delegation_id else item
                    for item in job.delegations
                ),
                tokens_used=job.tokens_used + tokens,
                sensitivity=_higher(job.sensitivity, sensitivity),
                updated_at=max(self._clock(), job.updated_at),
            )

        return await self._update(job_id, change)

    # The supervisor.

    async def begin_run(self, job_id: str, run_id: str) -> Job | None:
        """Count one more main run, or stop the job at its limits."""

        def change(job: Job) -> Job | None:
            if job.state is not JobState.RUNNING:
                return None
            now = max(self._clock(), job.updated_at)
            if job.run_count >= job.run_limit or job.tokens_used >= job.token_limit:
                return replace(
                    job,
                    state=JobState.FAILED,
                    failure_code=(
                        "job_run_limit_reached"
                        if job.run_count >= job.run_limit
                        else "job_token_limit_reached"
                    ),
                    updated_at=now,
                )
            return replace(
                job,
                current_run_id=run_id,
                run_count=job.run_count + 1,
                updated_at=now,
            )

        return await self._update(job_id, change)

    async def end_run(
        self,
        job_id: str,
        run_id: str,
        *,
        tokens: int,
        state: JobState | None = None,
        question: str | None = None,
        failure_code: str | None = None,
        final_text: str | None = None,
        sensitivity: ModelSensitivity = ModelSensitivity.PUBLIC,
        refund_run: bool = False,
        outputs: tuple[OutcomeArtifactReference, ...] = (),
    ) -> Job | None:
        """Charge one main run and apply its outcome; ``done`` delivers it
        with ``outputs``, the files the job made.

        ``refund_run`` gives back the run ``begin_run`` counted, for a run the
        provider refused rather than one the job spent.
        """

        def change(job: Job) -> Job | None:
            if job.current_run_id != run_id:
                return None
            charged = replace(
                job,
                run_count=job.run_count - 1 if refund_run else job.run_count,
                tokens_used=job.tokens_used + tokens,
                sensitivity=_higher(job.sensitivity, sensitivity),
                updated_at=max(self._clock(), job.updated_at),
            )
            if job.state is not JobState.RUNNING or state is None:
                return charged
            if state is JobState.DONE:
                if any(item.status in _OPEN_ITEMS for item in job.checklist):
                    # A reply with open items ends only this run; the next run
                    # sees them and this reply as the previous run's message.
                    return charged
                return replace(
                    charged,
                    state=JobState.DONE,
                    final_summary=clean_text(
                        final_text or "", MAX_FINAL_SUMMARY_CHARACTERS, lines=True
                    ),
                )
            return replace(
                charged, state=state, question=question, failure_code=failure_code
            )

        def delivery(job: Job) -> Delivery | None:
            if job.state is not JobState.DONE or final_text is None:
                return None
            return _done_delivery(
                job,
                run_id,
                final_text,
                outputs,
                delivery_id=self._id_factory("delivery"),
            )

        ended = await self._update(job_id, change, delivery=delivery)
        if ended is not None and ended.state is not JobState.RUNNING:
            self._notify()
        return ended

    async def interrupt_delegations(
        self,
        reason: str,
        spent: Callable[[str], Awaitable[tuple[int, ModelSensitivity]]],
    ) -> None:
        """Sub-runs left running by a restart failed; the model sees why.

        ``spent`` gives what a sub-run's run used, which the job is charged.
        """

        interrupted = [
            (job.job_id, item)
            async for job in self.every(LIVE_JOB_STATES)
            for item in job.running_delegations
        ]
        for job_id, item in interrupted:
            tokens, sensitivity = await spent(item.run_id)
            await self.end_delegation(
                job_id,
                item.id,
                state=DelegationState.FAILED,
                summary=reason,
                tokens=tokens,
                sensitivity=sensitivity,
            )

    # Record mechanics.

    async def _required_update(
        self, job_id: str, change: Callable[[Job], Job | None]
    ) -> Job:
        updated = await self._update(job_id, change)
        if updated is None:
            raise JobError("job_not_found", "The job is not owned by this agent.")
        return updated

    async def _update(
        self,
        job_id: str,
        change: Callable[[Job], Job | None],
        *,
        delivery: Callable[[Job], Delivery | None] | None = None,
    ) -> Job | None:
        async with self._lock:
            for _ in range(_CONFLICT_RETRIES):
                current = await self._store.load_job(self.agent_id, job_id)
                if current is None:
                    return None
                changed = change(current)
                if changed is None:
                    return current
                if changed == current:
                    return current
                written = replace(changed, revision=current.revision + 1)
                try:
                    if delivery is None:
                        result = await self._store.replace_job(written)
                    else:
                        result = await self._store.finish_job(
                            written, delivery(written)
                        )
                except JobStoreConflictError:
                    continue
                break
            else:
                raise JobError("job_busy", "The job kept changing; try again.")
        if self._ended is not None and _ended(result) and not _ended(current):
            await self._ended(result.job_id)
        return result

    def _notify(self) -> None:
        if self._wake is not None:
            self._wake()


def _name(value: object) -> str:
    return clean_text(str(value), _NAME_CHARACTERS)


def _total_text(total: Mapping[str, object]) -> str:
    writes = f"{total['writes']:,} write" + ("" if total["writes"] == 1 else "s")
    if "tool" in total:
        fixed = f" with {total['fixed']}" if "fixed" in total else ""
        return f"{total['tool']}{fixed}, {writes}"
    if "table" not in total:
        return f"{total['other_tables_or_tools']} other tables or tools, {writes}"
    rows = f"{total['rows']:,} row" + ("" if total["rows"] == 1 else "s")
    return (
        f"{total['operation']}, {total['table']} on {total['source']}, "
        f"{rows} in {writes}"
    )


def _ended(job: Job) -> bool:
    """Finished for good: no answer can resume it."""

    return job.state not in LIVE_JOB_STATES and not (
        job.state is JobState.FAILED and job.failure_code in JOB_LIMIT_FAILURES
    )


def _higher(left: ModelSensitivity, right: ModelSensitivity) -> ModelSensitivity:
    return max(left, right, key=lambda item: item.routing_rank)


def _running(job: Job) -> Job:
    if job.state is not JobState.RUNNING:
        raise JobError(
            "job_not_running",
            f"The job is {job.state.value}; it takes no more changes.",
        )
    return job


def _answers(
    job: Job, question: str, text: str, at: datetime
) -> tuple[UserAnswer, ...]:
    answer = UserAnswer(question=question, text=text, answered_at=at)
    return (*job.answers, answer)[-MAX_ANSWERS:]


def _recovery(details: Mapping[str, object]) -> ToolRecovery | None:
    recovery = details.get("recovery")
    if not isinstance(recovery, Mapping):
        return None
    constraint = recovery.get("constraint")
    return (
        ToolRecovery(RecoveryKind(recovery["kind"]), constraint)
        if isinstance(constraint, str) and constraint
        else None
    )


def _done_delivery(
    job: Job,
    run_id: str,
    final_text: str,
    outputs: tuple[OutcomeArtifactReference, ...],
    *,
    delivery_id: str,
) -> Delivery:
    digest, preview, truncated = conclusion_preview_projection(final_text)
    # The card is at least as sensitive as any file it carries.
    sensitivity = job.sensitivity
    for output in outputs:
        sensitivity = _higher(sensitivity, output.sensitivity)
    observed_at = job.updated_at
    return construct_logical_delivery(
        delivery_id=delivery_id,
        agent_id=job.agent_id,
        conversation_id=job.conversation_id,
        subject_kind=DeliverySubjectKind.JOB,
        subject_id=job.job_id,
        target=conversation_inbox_target(
            job.conversation_id, sensitivity_ceiling=JOB_INBOX_SENSITIVITY
        ),
        conclusion_kind=OutcomeConclusionKind.TERMINAL_RUN,
        conclusion_state=OutcomeState.SUCCEEDED,
        conclusion_id=run_id,
        conclusion_digest=digest,
        conclusion_preview=preview,
        conclusion_preview_truncated=truncated,
        resulting_run_id=run_id,
        artifact_references=outputs,
        effective_sensitivity=sensitivity,
        provenance_digest="sha256:"
        + sha256(
            canonical_json(
                {"job_id": job.job_id, "run_id": run_id, "result": digest}
            ).encode("utf-8")
        ).hexdigest(),
        failure_code=None,
        observed_at=observed_at,
    )


__all__ = ["JOB_CONTEXT_HEADING", "JOB_INBOX_SENSITIVITY", "JobOwner", "JobStore"]
