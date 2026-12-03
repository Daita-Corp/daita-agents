"""Run modes: what a run does when it needs a person, and the limits that go with it.

A run's mode is worked out from its stored origin when it starts; the model never
chooses or changes it. ``MODE_POLICIES`` is the one table of per-mode limits.
"""

from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True, slots=True)
class ModePolicy:
    """Code-owned limits for one mode.

    Every mode runs with the agent's own step, token and cost limits per run
    (``LoopLimits``); the fields here are what differs by mode. Waiting for an
    execution slot never uses a run's time, in any mode.
    """

    # True asks a person and stops the run's clock while they decide; with an
    # idle limit, a card unanswered that long ends the run. False refuses at
    # once inside the run, and a job or routine run then ends.
    asks_person: bool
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

    def wall_seconds(self, configured: float) -> float:
        """This mode's total run time, given the agent's configured run limit."""
        return configured if self.run_seconds is None else self.run_seconds


def _policy(
    asks_person: bool,
    run_seconds: float | None,
    idle_seconds: float | None,
    statement_seconds: float,
    call_seconds: float,
    tables_per_call: int,
) -> ModePolicy:
    return ModePolicy(
        asks_person=asks_person,
        run_seconds=run_seconds,
        idle_seconds=idle_seconds,
        warn_at_share=None if run_seconds is None else 0.8,
        query_statement_seconds=statement_seconds,
        query_call_seconds=call_seconds,
        query_tables_per_call=tables_per_call,
    )


# asks, run s, idle s, statement s, call s, tables per call. Jobs and routines
# share one call lane, so their query limits must stay equal.
MODE_POLICIES: dict[RunMode, ModePolicy] = {
    RunMode.CHAT: _policy(True, None, None, 5.0, 15.0, 64),
    RunMode.ONE_SHOT: _policy(False, None, None, 5.0, 15.0, 64),
    RunMode.JOB: _policy(True, 30 * 60.0, 600.0, 120.0, 300.0, 16),
    RunMode.ROUTINE: _policy(False, 15 * 60.0, 600.0, 120.0, 300.0, 16),
}

# Work across runs. A job fails after this many runs, or this many times the
# per-run token limit in total; raising its limits grants the same again.
JOB_RUN_LIMIT = 20
JOB_TOKEN_LIMIT_RUNS = 10
# A routine goes to Needs you after this many consecutive failed occurrences,
# refused approvals included.
ROUTINE_FAILURE_LIMIT = 3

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


APPROVAL_UNAVAILABLE = "approval_unavailable"
APPROVAL_UNANSWERED = "approval_unanswered"
IDLE_TIMEOUT = "idle_timeout"


def approval_refusal(mode: RunMode) -> str:
    """The factual reason an approval is refused at once in ``mode``."""

    return {
        RunMode.ONE_SHOT: (
            "This run is unattended (one-shot), so nobody can approve this "
            "action; it was not performed."
        ),
        RunMode.JOB: (
            "No approval handler is available to this job, so this action "
            "was not performed and the job now waits for you."
        ),
        RunMode.ROUTINE: (
            "A routine cannot ask for approval while it runs; this action was "
            "not performed and the occurrence counts as failed."
        ),
    }.get(mode, "No approval path exists in this run; the action was not performed.")


SUBRUN_APPROVAL_REFUSAL = (
    "A delegated sub-run cannot ask for approval; this action was not "
    "performed. The job's main run can ask for it."
)


def time_warning(seconds_left: float) -> str:
    return (
        "Run status from Daita: most of this run's time is used; about "
        f"{max(0, round(seconds_left))} seconds remain. Save progress and finish."
    )


__all__ = [
    "APPROVAL_UNANSWERED",
    "APPROVAL_UNAVAILABLE",
    "IDLE_TIMEOUT",
    "JOB_RUN_LIMIT",
    "JOB_TOKEN_LIMIT_RUNS",
    "MAX_QUERY_STATEMENT_SECONDS",
    "MODE_POLICIES",
    "ModePolicy",
    "ROUTINE_FAILURE_LIMIT",
    "RunMode",
    "SUBRUN_APPROVAL_REFUSAL",
    "approval_refusal",
    "query_times",
    "time_warning",
]
