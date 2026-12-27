"""Hold the folder each run works in, so an open agent can change folders."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Self

from ..workspace import LocalWorkspace
from .local_workspace import LocalWorkspaceBackend, LocalWorkspaceError

_Admit = Callable[[LocalWorkspace], Awaitable[LocalWorkspaceBackend | None]]


@dataclass(slots=True, eq=False)
class SessionFolder:
    """One admitted folder. A hosted agent has no workspace, and an agent opened
    without local file access has no backend."""

    workspace: LocalWorkspace | None
    backend: LocalWorkspaceBackend | None
    # The runs working here, plus one while it is the agent's own folder.
    users: int = 1


class SessionFolders:
    """The agent's folder, and the folders its runs in progress started in.

    A run keeps the folder it started in (invariant 6), whatever folder the
    agent moves to meanwhile. A folder closes when nothing uses it any more.
    """

    def __init__(
        self,
        folder: SessionFolder,
        admit: _Admit | None = None,
    ) -> None:
        self._latest = folder
        self._admit = admit
        self._open = [folder]
        self._lock = asyncio.Lock()
        self._closed = False
        self._held: ContextVar[SessionFolder | None] = ContextVar(
            "daita_session_folder", default=None
        )

    @classmethod
    async def open(
        cls,
        workspace: LocalWorkspace | None,
        admit: _Admit,
    ) -> Self:
        """Start in ``workspace``; None is a hosted agent, which never has one."""

        if workspace is None:
            return cls(SessionFolder(None, None))
        return cls(SessionFolder(workspace, await admit(workspace)), admit)

    @property
    def current(self) -> SessionFolder:
        """The folder of the run executing this code, else the agent's own."""

        return self._held.get() or self._latest

    @property
    def backend(self) -> LocalWorkspaceBackend:
        """The current folder's file access, for code that cannot go without."""

        backend = self.current.backend
        if backend is None:
            raise LocalWorkspaceError(
                "workspace_unavailable", "Local file access is unavailable."
            )
        return backend

    def exact_target_resolver(self) -> LocalWorkspaceBackend | None:
        return self.current.backend

    async def move(self, workspace: LocalWorkspace) -> None:
        """Make ``workspace`` the agent's folder for what starts from now on."""

        folder = await self._acquire(workspace)
        previous, self._latest = self._latest, folder
        await self._release(previous)

    @asynccontextmanager
    async def hold(
        self, workspace: LocalWorkspace | None = None
    ) -> AsyncIterator[None]:
        """Work in ``workspace``, or the agent's folder now, until the block ends."""

        if workspace is None:
            folder = self._latest
            folder.users += 1
        else:
            folder = await self._acquire(workspace)
        token = self._held.set(folder)
        try:
            yield
        finally:
            self._held.reset(token)
            await self._release(folder)

    async def _acquire(self, workspace: LocalWorkspace) -> SessionFolder:
        async with self._lock:
            if self._closed or self._admit is None:
                raise LocalWorkspaceError(
                    "workspace_unavailable", "The local file session is closed."
                )
            for folder in self._open:
                if folder.workspace == workspace:
                    folder.users += 1
                    return folder
            folder = SessionFolder(workspace, await self._admit(workspace))
            self._open.append(folder)
            return folder

    async def _release(self, folder: SessionFolder) -> None:
        folder.users -= 1
        if folder.users == 0 and folder in self._open:
            # No await before this: a folder being closed is never handed out.
            self._open.remove(folder)
            if folder.backend is not None:
                await folder.backend.close()

    async def close(self) -> None:
        async with self._lock:
            self._closed = True
            folders, self._open = self._open, []
            for folder in folders:
                if folder.backend is not None:
                    await folder.backend.close()


__all__ = ["SessionFolder", "SessionFolders"]
