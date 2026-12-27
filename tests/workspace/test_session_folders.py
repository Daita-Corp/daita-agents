"""Which folder a run works in, and when a folder's file access closes."""

from __future__ import annotations

from pathlib import Path

import pytest

from daita import LocalWorkspace
from daita.adapters.local_workspace import LocalWorkspaceBackend, LocalWorkspaceError
from daita.adapters.session_folders import SessionFolders

pytestmark = pytest.mark.unit


async def test_a_folder_stays_open_until_its_last_run_ends(tmp_path: Path) -> None:
    home = tmp_path / "state" / "agents" / "a"
    home.mkdir(parents=True)

    async def admit(workspace: LocalWorkspace) -> LocalWorkspaceBackend:
        return await LocalWorkspaceBackend.open(
            workspace, agent_root=home.parent.parent, agent_home=home
        )

    folders = []
    for name in ("first", "second"):
        (tmp_path / name).mkdir()
        folders.append(LocalWorkspace(tmp_path / name))
    first, second = folders
    session = await SessionFolders.open(first, admit)
    held = session.backend

    async with session.hold():
        await session.move(second)
        assert session.backend is held and not held.closed
    assert held.closed
    assert session.current.workspace == second

    # A run may name a folder the agent has left; it closes with that run.
    async with session.hold(first):
        assert session.current.workspace == first
        reopened = session.backend
    assert reopened.closed

    latest = session.backend
    await session.close()
    assert latest.closed
    with pytest.raises(LocalWorkspaceError):
        await session.move(first)
