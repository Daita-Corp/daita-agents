"""Run modes: what a run does when it needs a person, and the limits that go with it.

A run's mode is worked out from its stored origin when it starts; the model never
chooses or changes it. ``MODE_POLICIES`` is the one table of per-mode limits.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum


class RunMode(str, Enum):
    # A person is watching: approvals ask, and the run's clock pauses meanwhile.
    CHAT = "chat"
    # Nobody will answer: `daita run`, an unattended host run, Agent.run without
    # an approval handler.
    ONE_SHOT = "one_shot"
    # A person started it and left; it continues in new runs until done, and
    # its approvals ask that person, who may not be watching.
    JOB = "job"
    # A schedule started it; nobody is there.
    ROUTINE = "routine"
    # The tool calls of an outside agent's command. Never worked out from an
    # origin: such a run is stored as one-shot, and its session names this mode.
    OUTSIDE = "outside"


class RunOrigin(str, Enum):
    """How a run started, as stored with it; its mode follows from this."""

    USER = "user"
    # JOB_EVENT and JOB_TASK are decoded from stored runs only; no new run uses them.
    JOB_EVENT = "job_event"
    JOB_TASK = "job_task"
    SCHEDULED_ROUTINE = "scheduled_routine"
    JOB = "job"
    JOB_SUBRUN = "job_subrun"
    # A person's own message with nobody to answer approvals: the entry point
    # declares it (daita run, an unattended host run, no approval handler).
    ONE_SHOT = "one_shot"


# Daita writes this message for a bare /learn, so it holds no statement of the
# person's to quote.
LEARN_FROM_ANSWER = "/learn The approach and facts behind my question "

# Runs that start from a person's own message.
USER_ORIGINS = frozenset({RunOrigin.USER, RunOrigin.ONE_SHOT})
ORIGIN_MODES = {
    RunOrigin.USER: RunMode.CHAT,
    RunOrigin.ONE_SHOT: RunMode.ONE_SHOT,
    RunOrigin.SCHEDULED_ROUTINE: RunMode.ROUTINE,
    # A sub-run inherits its main run's mode; legacy job origins are unattended.
    RunOrigin.JOB: RunMode.JOB,
    RunOrigin.JOB_SUBRUN: RunMode.JOB,
    RunOrigin.JOB_EVENT: RunMode.JOB,
    RunOrigin.JOB_TASK: RunMode.JOB,
}


@dataclass(frozen=True, slots=True)
class ApprovalRule:
    """What a run does when an action needs a person's approval."""

    # True opens a card and stops the run's clock while it is open.
    asks_person: bool
    # How long a card may stay open; unanswered by then, the run ends as
    # approval_unanswered. None waits until it is answered or expires.
    card_seconds: float | None
    # Whether refusing at once (the rule cannot ask, or no handler is set)
    # ends the run, so its outcome reflects the refusal. Otherwise the run
    # goes on and the model reports it.
    refusal_ends_run: bool
    # The factual reason the model is given for a refusal at once.
    refusal: str
    # Whether a person denying the card ends the run as approval_denied, so its
    # outcome reflects the denial. Otherwise the model is told and goes on.
    denial_ends_run: bool = False
    # When set, only external writes (actions with an effect receipt) ask; a
    # local save or note that needs approval is refused with this text and
    # the run goes on, since a local save never holds the run (invariant 5).
    local_refusal: str | None = None


@dataclass(frozen=True, slots=True)
class ModePolicy:
    """Code-owned approval rules and limits for one mode.

    Every mode runs with the agent's own step, token and cost limits per run
    (``LoopLimits``); the fields here are what differs by mode. Waiting for an
    execution slot never uses a run's time, in any mode.
    """

    approval: ApprovalRule
    # Sub-runs this mode's runs delegate to, or None where there are none.
    subrun_approval: ApprovalRule | None
    # Total time for one run, or None for the agent's configured run limit.
    run_seconds: float | None
    # A run ends when one model call or tool batch makes no progress this long.
    idle_seconds: float | None
    # Share of run_seconds after which the model is told how much time is left.
    warn_at_share: float | None
    # data_query: each statement, the whole call, and tables named per call.
    # Rows and bytes the model sees are the same in every mode.
    query_statement_seconds: float
    query_call_seconds: float
    query_tables_per_call: int
    # Scratchpad: rows and bytes one save may read through Daita (folder files
    # load straight into DuckDB instead), and the size of one area. Scratch
    # queries take query_statement_seconds.
    scratch_save_rows: int
    scratch_save_bytes: int
    scratch_area_bytes: int

    def wall_seconds(self, configured: float) -> float:
        """This mode's total run time, given the agent's configured run limit."""
        return configured if self.run_seconds is None else self.run_seconds


def _policy(
    approval: ApprovalRule,
    *,
    subrun_approval: ApprovalRule | None = None,
    run_seconds: float | None,
    idle_seconds: float | None,
    statement_seconds: float,
    call_seconds: float,
    tables_per_call: int,
    scratch: tuple[int, int, int],
) -> ModePolicy:
    return ModePolicy(
        approval=approval,
        subrun_approval=subrun_approval,
        run_seconds=run_seconds,
        idle_seconds=idle_seconds,
        warn_at_share=None if run_seconds is None else 0.8,
        query_statement_seconds=statement_seconds,
        query_call_seconds=call_seconds,
        query_tables_per_call=tables_per_call,
        scratch_save_rows=scratch[0],
        scratch_save_bytes=scratch[1],
        scratch_area_bytes=scratch[2],
    )


_MIB = 1_024 * 1_024
# Scratchpad (save rows, save bytes, area bytes): small where a person waits,
# larger for background work.
_SCRATCH_FOREGROUND = (50_000, 32 * _MIB, 256 * _MIB)
_SCRATCH_BACKGROUND = (100_000, 64 * _MIB, 1_024 * _MIB)

# A job's sub-run asks as its main run does. Unanswered, the main run ends too;
# with nobody to ask it reports the refusal, and the main run holds the job.
_JOB_SUBRUN_APPROVAL = ApprovalRule(
    asks_person=True,
    card_seconds=None,
    refusal_ends_run=False,
    refusal=(
        "No approval handler is available to this job, so this action was not "
        "performed."
    ),
)
# A routine's cards are short because its next run is coming; its main run asks.
_ROUTINE_SUBRUN_APPROVAL = ApprovalRule(
    asks_person=False,
    card_seconds=None,
    refusal_ends_run=False,
    refusal=(
        "A routine's sub-run cannot ask for approval; this action was not "
        "performed. The routine's main run can ask for it."
    ),
)


# Jobs and routines share one call lane, so their query limits must be equal.
MODE_POLICIES: dict[RunMode, ModePolicy] = {
    RunMode.CHAT: _policy(
        ApprovalRule(
            asks_person=True,
            card_seconds=None,
            refusal_ends_run=False,
            refusal="No approval path exists in this run; the action was not performed.",
        ),
        run_seconds=None,
        idle_seconds=None,
        tables_per_call=64,
        statement_seconds=5.0,
        call_seconds=15.0,
        scratch=_SCRATCH_FOREGROUND,
    ),
    RunMode.ONE_SHOT: _policy(
        ApprovalRule(
            asks_person=False,
            card_seconds=None,
            refusal_ends_run=False,
            refusal=(
                "This run is unattended (one-shot), so nobody can approve this "
                "action; it was not performed."
            ),
        ),
        run_seconds=None,
        idle_seconds=None,
        tables_per_call=64,
        statement_seconds=5.0,
        call_seconds=15.0,
        scratch=_SCRATCH_FOREGROUND,
    ),
    RunMode.JOB: _policy(
        ApprovalRule(
            asks_person=True,
            # The host closes a card after its own limit (DEFAULT_EXPIRY).
            card_seconds=None,
            refusal_ends_run=True,
            refusal=(
                "No approval handler is available to this job, so this action "
                "was not performed and the job now waits for you."
            ),
        ),
        subrun_approval=_JOB_SUBRUN_APPROVAL,
        run_seconds=30 * 60.0,
        idle_seconds=600.0,
        tables_per_call=16,
        statement_seconds=120.0,
        call_seconds=300.0,
        scratch=_SCRATCH_BACKGROUND,
    ),
    RunMode.ROUTINE: _policy(
        # Asks at the time, as a job's main run does, unless one of the
        # routine's grants covers the write.
        ApprovalRule(
            asks_person=True,
            card_seconds=600.0,
            refusal_ends_run=True,
            refusal=(
                "No approval handler is available to this routine run, so this "
                "action was not performed and the occurrence counts as failed."
            ),
            denial_ends_run=True,
            local_refusal=(
                "A routine run asks only before external writes; this save "
                "needs approval, so it was not made."
            ),
        ),
        subrun_approval=_ROUTINE_SUBRUN_APPROVAL,
        run_seconds=15 * 60.0,
        idle_seconds=600.0,
        tables_per_call=16,
        statement_seconds=120.0,
        call_seconds=300.0,
        scratch=_SCRATCH_BACKGROUND,
    ),
}

# An outside agent waits on its own terms, so its reads get longer than a chat's.
MODE_POLICIES[RunMode.OUTSIDE] = replace(
    MODE_POLICIES[RunMode.ONE_SHOT],
    query_statement_seconds=60.0,
    query_call_seconds=120.0,
)

# Work across runs. A job fails after this many runs, or this many times the
# per-run token limit in total; raising its limits grants the same again.
JOB_RUN_LIMIT = 20
JOB_TOKEN_LIMIT_RUNS = 10
# A routine goes to Needs you after this many consecutive failed occurrences,
# denied, unanswered and refused approvals included.
ROUTINE_FAILURE_LIMIT = 3

# Scratchpad areas of all work units together, per agent home; past it the
# least recently used areas not in use are removed.
SCRATCH_TOTAL_BYTES = 2 * 1_024 * _MIB
# A conversation's area is removed after this long without a run in it.
SCRATCH_IDLE_SECONDS = 7 * 24 * 3_600.0

# The longest any read backend is asked to run one statement.
MAX_QUERY_STATEMENT_SECONDS = max(
    policy.query_statement_seconds for policy in MODE_POLICIES.values()
)


def query_times(mode: RunMode, unit: str = "statement") -> str:
    """The data_query time limits of ``mode`` as tool descriptions state them."""

    policy = MODE_POLICIES[mode]
    return (
        f"{policy.query_statement_seconds:g}s per {unit}, "
        f"{policy.query_call_seconds:g}s total"
    )


def scratch_sizes(mode: RunMode) -> str:
    """The scratchpad size limits of ``mode`` as tool descriptions state them."""

    policy = MODE_POLICIES[mode]
    return (
        f"saves {policy.scratch_save_rows:,} rows or "
        f"{policy.scratch_save_bytes // _MIB} MiB from a database or "
        "inputs, folder files (path_pattern) with no row limit, "
        f"{policy.scratch_area_bytes // _MIB} MiB per scratchpad"
    )


APPROVAL_DENIED = "approval_denied"
APPROVAL_UNAVAILABLE = "approval_unavailable"
APPROVAL_UNANSWERED = "approval_unanswered"
IDLE_TIMEOUT = "idle_timeout"


def time_warning(seconds_left: float) -> str:
    return (
        "Run status from Daita: most of this run's time is used; about "
        f"{max(0, round(seconds_left))} seconds remain. Save progress and finish."
    )


__all__ = [
    "ApprovalRule",
    "APPROVAL_DENIED",
    "APPROVAL_UNANSWERED",
    "APPROVAL_UNAVAILABLE",
    "IDLE_TIMEOUT",
    "JOB_RUN_LIMIT",
    "JOB_TOKEN_LIMIT_RUNS",
    "LEARN_FROM_ANSWER",
    "MAX_QUERY_STATEMENT_SECONDS",
    "MODE_POLICIES",
    "ORIGIN_MODES",
    "ModePolicy",
    "ROUTINE_FAILURE_LIMIT",
    "SCRATCH_IDLE_SECONDS",
    "SCRATCH_TOTAL_BYTES",
    "RunMode",
    "RunOrigin",
    "USER_ORIGINS",
    "query_times",
    "scratch_sizes",
    "time_warning",
]
