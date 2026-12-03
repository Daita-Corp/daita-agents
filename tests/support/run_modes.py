"""Run-mode test support."""

from __future__ import annotations

from dataclasses import replace

import pytest

from daita.run_modes import MODE_POLICIES, RunMode


def let_machine_runs_ask(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let job and routine runs ask a person for approval.

    They refuse effects at once until grants at creation exist (home revision
    5). The receipt, recovery and no-replay machinery those grants will use is
    unchanged, so its tests run machine effects through an approval instead.
    """

    for mode in (RunMode.JOB, RunMode.ROUTINE):
        monkeypatch.setitem(
            MODE_POLICIES, mode, replace(MODE_POLICIES[mode], asks_person=True)
        )
