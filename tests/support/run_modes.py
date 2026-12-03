"""Run-mode test support."""

from __future__ import annotations

from dataclasses import replace

import pytest

from daita.run_modes import MODE_POLICIES, RunMode


def let_machine_runs_ask(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let routine runs ask a person for approval, as job runs already do.

    Routines refuse effects at once until grants at creation exist (home
    revision 5). The receipt, recovery and no-replay machinery those grants will
    use is unchanged, so its tests run routine effects through an approval.
    """

    routine = MODE_POLICIES[RunMode.ROUTINE]
    monkeypatch.setitem(
        MODE_POLICIES,
        RunMode.ROUTINE,
        replace(routine, approval=replace(routine.approval, asks_person=True)),
    )
