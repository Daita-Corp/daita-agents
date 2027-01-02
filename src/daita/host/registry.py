"""Open the agents the host serves, own their writer locks and their folders."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ..agent import Agent
from ..config import AgentConfig
from ..errors import StateCompatibilityError
from ..hosting.agent_home import WRITER_ROLE, describe_writer_holder
from ..hosting.errors import (
    AgentAlreadyExistsError,
    AgentHomeError,
    AgentModelConfigurationError,
    AgentNotFoundError,
    HostActiveError,
)
from ..jobs.models import LIVE_JOB_STATES
from ..observation import AgentEvent, AgentEventKind
from ..routines import RoutineState
from ..storage.errors import StorageError
from ..workspace import LocalFileAccess, LocalWorkspace, working_directory
from .events import EventBus
from .interactions import InteractionHub, InteractionKind, approval_handler
from .protocol import (
    ERROR_CODES,
    AgentLockedError,
    EventType,
)
from .runs import CURRENT_RUN, RunManager

if TYPE_CHECKING:
    from ..security import KeychainStore

_LOGGER = logging.getLogger("daita.host")
# Attempts to reopen one agent wait this long after the first, then twice as
# long each time up to the cap, so work resumes within the cap of a fault ending.
REOPEN_SECONDS = 30.0
REOPEN_MAX_SECONDS = 15 * 60.0
# Runs and open questions hold a reopen this long: the working time of the
# longest background run (a job's), so one already going can usually finish.
REOPEN_HOLD_SECONDS = 30 * 60.0
# The wait starts over once supervisors ran this long without an error: two of
# their longest idle waits (5 minutes), so each has looked at its work again.
HEALTHY_SECONDS = 10 * 60.0


@dataclass(slots=True)
class _Entry:
    agent: Agent
    workspace: LocalWorkspace
    # Opened without its saved model settings, which this release cannot admit.
    requires_replacement: bool = False
    # A saved model that needs a reopen waits for this agent to be idle.
    changed: bool = False


@dataclass(slots=True)
class _Recovery:
    """One agent whose background work stopped, kept until it stays healthy."""

    workspace: LocalWorkspace
    # Failure code by supervisor, as last seen; empty once the agent reopened.
    failures: dict[str, str | None] = field(default_factory=dict)
    stopped_at: float = 0.0
    attempts: int = 0
    next_at: float = 0.0
    healthy_since: float | None = None
    # Why the last reopen failed; only a new host process helps a failed close.
    reopen_error: str | None = None
    restart_host: bool = False
    # Reopening did not help, and whether the person was told so.
    failing: bool = False
    told: bool = False


class AgentRegistry:
    """One open Agent per name, opened on demand under the host writer role."""

    def __init__(
        self,
        root: Path,
        bus: EventBus,
        hub: InteractionHub,
        runs: RunManager,
        *,
        agent_options: Mapping[str, object] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._root = root
        self._bus = bus
        self._hub = hub
        self._runs = runs
        # Composition the host supplies to every open, such as a model in tests.
        self._options = dict(agent_options or {})
        self._clock = clock
        self._entries: dict[str, _Entry] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        # When each agent was last used by a client, for the idle policy (§10.7).
        self._used: dict[str, float] = {}
        # Outside agents' commands in progress, by agent.
        self._commands: Counter[str] = Counter()
        self._recoveries: dict[str, _Recovery] = {}
        self._reopening: dict[str, asyncio.Task[None]] = {}

    def open_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))

    def requires_replacement(self, name: str) -> bool:
        entry = self._entries.get(name)
        return entry is not None and entry.requires_replacement

    async def get(
        self, name: str, cwd: Path | None = None, *, recover: bool = True
    ) -> Agent:
        """Return the open agent, moved to the client's folder.

        Moving never closes the agent: runs in progress keep their own folder.

        With ``recover``, saved model settings this release cannot admit open the
        agent without them, so a client can replace them.
        """

        self._used[name] = self._clock()
        entry = self._entries.get(name)
        if entry is not None and (cwd is None or entry.workspace == self._for(cwd)):
            return entry.agent
        async with self._lock(name):
            return await self._ensure(name, cwd, recover)

    def opened(self, name: str) -> Agent | None:
        """The open agent, without counting as use by a client."""

        entry = self._entries.get(name)
        return None if entry is None else entry.agent

    @contextlib.contextmanager
    def using(self, name: str) -> Iterator[None]:
        """Keep the agent open for one outside command, which is not a host run."""

        self._commands[name] += 1
        try:
            yield
        finally:
            self._commands[name] -= 1

    async def create(self, name: str, cwd: Path | None) -> Agent:
        self._used[name] = self._clock()
        async with self._lock(name):
            if name in self._entries:
                raise AgentAlreadyExistsError(f"agent already exists: {name}")
            workspace = self._for(cwd)
            agent = await self._compose(Agent.create, name, workspace)
            self._entries[name] = _Entry(agent, workspace)
            self._bus.publish(name, EventType.AGENT_STATE, {"state": "opened"})
            return agent

    async def model_changed(self, name: str) -> None:
        """Tell clients about a new model, and reopen the agent if it needs that.

        An agent opened without a model needs it: while busy it keeps its current
        composition until ``reopen_changed`` finds it idle.
        """

        async with self._lock(name):
            entry = self._entries.get(name)
            if entry is None:
                return
            if not entry.agent.model_reopen_required:
                self._bus.publish(
                    name, EventType.AGENT_STATE, {"state": "model_changed"}
                )
                return
            if self._busy(name):
                entry.changed = True
                return
            await self._replace(name, entry, entry.workspace)

    async def reopen_changed(self) -> None:
        """Reopen agents whose saved model waited for work that has finished."""

        for name, entry in tuple(self._entries.items()):
            # A recovery holds the agent's lock, perhaps for long, and applies them.
            if entry.changed and name not in self._reopening and not self._busy(name):
                await self.model_changed(name)

    async def delete(self, name: str) -> None:
        async with self._lock(name):
            await self._close(name)
            keychain = cast("KeychainStore | None", self._options.get("keychain"))
            await Agent.delete(name, root=self._root, keychain=keychain)

    async def close(self, name: str) -> None:
        async with self._lock(name):
            await self._close(name)

    async def close_all(self) -> None:
        reopening = tuple(self._reopening.values())
        for task in reopening:
            task.cancel()
        await asyncio.gather(*reopening, return_exceptions=True)
        for name in self.open_names():
            await self.close(name)

    async def close_idle(self, seconds: float) -> None:
        """Close agents with no client, no work and no background work (§10.7)."""

        for name in self.open_names():
            agent = self.opened(name)
            # A reopen holds the agent's lock, perhaps for long; never wait on it.
            if (
                agent is None
                or name in self._reopening
                or self._idle_for(name) < seconds
            ):
                continue
            try:
                keep = await _has_background_work(agent)
            except Exception as error:
                _LOGGER.warning(
                    "idle check failed: %s (%s)", name, type(error).__name__
                )
                keep = True
            if keep:
                continue
            async with self._lock(name):
                # A client may have arrived while the check awaited.
                if self._idle_for(name) >= seconds:
                    _LOGGER.info("closing idle agent: %s", name)
                    await self._close(name)

    def recover(self) -> tuple[tuple[str, bool], ...]:
        """Start reopening agents whose supervisors gave up; never wait for one.

        Returns the agents to tell the person about, once per stoppage, each
        with whether only restarting the host can help.
        """

        now = self._clock()
        for name, entry in self._entries.items():
            self._check(name, entry, now)
        for name, recovery in self._recoveries.items():
            healthy = name in self._entries and not recovery.failures
            if (
                healthy
                or name in self._reopening
                or now < recovery.next_at
                or self._held(name, recovery)
            ):
                continue
            self._reopening[name] = asyncio.create_task(self._recover(name, recovery))
        tell = []
        for name, recovery in self._recoveries.items():
            if recovery.failing and not recovery.told:
                recovery.told = True
                tell.append((name, recovery.restart_host))
        return tuple(tell)

    def stopped(self) -> tuple[dict[str, object], ...]:
        """Agents whose background work is stopped, and why, in codes only."""

        found: list[dict[str, object]] = []
        for name in sorted({*self._entries, *self._recoveries}):
            entry, recovery = self._entries.get(name), self._recoveries.get(name)
            failures: Mapping[str, str | None] = {}
            if entry is not None:
                failures = _failures(entry.agent)
            elif recovery is not None:
                failures = recovery.failures
            error = None if recovery is None else recovery.reopen_error
            if failures or error is not None:
                found.append(
                    {
                        "agent": name,
                        "failures": dict(failures),
                        "reopen_error": error,
                        "restart_host": recovery is not None and recovery.restart_host,
                    }
                )
        return tuple(found)

    def skipped(self) -> dict[str, int]:
        """Open agents whose routines recently skipped scheduled times, with how
        many of their routines did."""

        counts = {
            name: sum(i.skipped_routines for i in entry.agent.background_status())
            for name, entry in sorted(self._entries.items())
        }
        return {name: count for name, count in counts.items() if count}

    def _check(self, name: str, entry: _Entry, now: float) -> None:
        recovery = self._recoveries.get(name)
        failures = _failures(entry.agent)
        if not failures:
            if recovery is None:
                return
            if any(item.state != "running" for item in entry.agent.background_status()):
                recovery.healthy_since = None
            elif recovery.healthy_since is None:
                recovery.healthy_since = now
            elif now - recovery.healthy_since >= HEALTHY_SECONDS:
                del self._recoveries[name]
            return
        if recovery is None:
            recovery = self._recoveries[name] = _Recovery(entry.workspace)
        if not recovery.failures:
            recovery.stopped_at = now
            # It was reopened not long ago and that did not last.
            recovery.failing = recovery.failing or recovery.attempts > 0
        for supervisor in failures.keys() - recovery.failures.keys():
            _LOGGER.warning(
                "background work stopped: %s %s (%s)",
                name,
                supervisor,
                failures[supervisor],
            )
        recovery.failures = failures

    def _held(self, name: str, recovery: _Recovery) -> bool:
        """Whether work in progress still holds back reopening an open agent."""

        entry = self._entries.get(name)
        return (
            entry is not None
            and self._clock() - recovery.stopped_at < REOPEN_HOLD_SECONDS
            and self._busy(name)
        )

    async def _recover(self, name: str, recovery: _Recovery) -> None:
        try:
            async with self._lock(name):
                # While this waited for the lock, a person may have closed or
                # deleted the agent, a client opened it, or a run started.
                entry = self._entries.get(name)
                if self._recoveries.get(name) is not recovery or (
                    entry is not None
                    and (not _failures(entry.agent) or self._held(name, recovery))
                ):
                    return
                recovery.attempts += 1
                _LOGGER.info("reopening agent: %s (try %d)", name, recovery.attempts)
                workspace = recovery.workspace if entry is None else entry.workspace
                try:
                    await self._replace(name, entry, workspace)
                except Exception:
                    pass  # _replace logged and recorded it; a later sweep tries again
                recovery.next_at = self._clock() + min(
                    REOPEN_MAX_SECONDS,
                    REOPEN_SECONDS * 2 ** min(recovery.attempts - 1, 16),
                )
        finally:
            del self._reopening[name]

    def _idle_for(self, name: str) -> float:
        now = self._clock()
        if self._bus.attached(name) or self._busy(name):
            self._used[name] = now
        return now - self._used.setdefault(name, now)

    async def open_background_agents(self) -> None:
        """Open every agent with scheduled, unfinished or unread work (§10.3)."""

        for name in await Agent.list(root=self._root):
            try:
                # Unadmittable model settings wait for a person to replace them.
                agent = await self.get(name, recover=False)
                if not await _has_background_work(agent):
                    await self.close(name)
            except (AgentHomeError, StateCompatibilityError, ValueError) as error:
                _LOGGER.warning(
                    "agent skipped at startup: %s (%s)", name, type(error).__name__
                )

    async def _ensure(self, name: str, cwd: Path | None, recover: bool) -> Agent:
        entry = self._entries.get(name)
        if entry is not None and cwd is None:
            return entry.agent
        lost = self._recoveries.get(name)
        # An agent that could not reopen keeps its folder for a client without one.
        workspace = lost.workspace if lost and cwd is None else self._for(cwd)
        if entry is None:
            return await self._admit(name, workspace, "opened", recover)
        if entry.workspace == workspace:
            return entry.agent
        await entry.agent.use_workspace(workspace)
        entry.workspace = workspace
        self._bus.publish(name, EventType.AGENT_STATE, {"state": "moved"})
        return entry.agent

    def _busy(self, name: str) -> bool:
        """Whether closing the agent now would cut off a run or a question.

        Background runs count while they execute; waiting jobs and routines do not.
        """

        entry = self._entries.get(name)
        return bool(
            self._runs.active(name)
            or self._commands[name]
            or self._hub.pending(name)
            or (
                entry is not None
                and any(item.active_runs for item in entry.agent.background_status())
            )
        )

    async def _replace(
        self, name: str, entry: _Entry | None, workspace: LocalWorkspace
    ) -> Agent:
        """Close the agent if open and open it again; recover() retries a failure."""

        if entry is not None:
            # shortcut: a non-run request still in flight on the old instance
            # fails when it closes; track in-flight calls if that shows up.
            del self._entries[name]
            try:
                await entry.agent.close()
            except Exception as error:
                # Go on: most failures still release the writer lock, and while
                # this process holds it the open below is refused.
                _LOGGER.warning(
                    "agent close failed: %s (%s)", name, type(error).__name__
                )
        try:
            return await self._admit(name, workspace, "reopened", recover=True)
        except AgentNotFoundError:
            self._recoveries.pop(name, None)  # deleted outside this host
            raise
        except Exception as error:
            _LOGGER.warning("agent reopen failed: %s (%s)", name, type(error).__name__)
            recovery = self._recoveries.setdefault(name, _Recovery(workspace))
            recovery.reopen_error = _code(error)
            recovery.restart_host = (
                isinstance(error, AgentLockedError)
                and (error.holder or {}).get("pid") == os.getpid()
            )
            recovery.failing = True
            raise

    async def _admit(
        self, name: str, workspace: LocalWorkspace, state: str, recover: bool
    ) -> Agent:
        try:
            agent = await self._compose(Agent.open, name, workspace)
            requires_replacement = False
        except AgentModelConfigurationError:
            if not recover:
                raise
            # Open without the saved model settings so the user can replace them;
            # configure_model then reopens the agent, which reads the new ones.
            agent = await self._compose(
                Agent.open, name, workspace, config=AgentConfig()
            )
            requires_replacement = True
        self._entries[name] = _Entry(agent, workspace, requires_replacement)
        recovery = self._recoveries.get(name)
        if recovery is not None:
            recovery.failures = {}
            recovery.healthy_since = recovery.reopen_error = None
            recovery.restart_host = False
        self._bus.publish(name, EventType.AGENT_STATE, {"state": state})
        return agent

    async def _compose(
        self,
        opener: Callable[..., Awaitable[Agent]],
        name: str,
        workspace: LocalWorkspace,
        **overrides: object,
    ) -> Agent:
        token = WRITER_ROLE.set("host")
        try:
            return await opener(
                name,
                workspace=workspace,
                root=self._root,
                observer=lambda event: self._observe(name, event),
                approval_handler=approval_handler(
                    self._hub,
                    name,
                    InteractionKind.TOOL_APPROVAL,
                    run_ref=CURRENT_RUN.get,
                    waiting=self._runs.waiting,
                ),
                **{**self._options, **overrides},
            )
        except HostActiveError as error:
            if type(error) is not HostActiveError:
                raise
            raise AgentLockedError(
                describe_writer_holder(error.holder or {}), holder=error.holder
            ) from error
        finally:
            WRITER_ROLE.reset(token)

    async def _close(self, name: str) -> None:
        self._recoveries.pop(name, None)  # closed on purpose: never bring it back
        entry = self._entries.pop(name, None)
        if entry is not None:
            await entry.agent.close()
            self._bus.publish(name, EventType.AGENT_STATE, {"state": "closed"})

    def _observe(self, name: str, event: AgentEvent) -> None:
        self._runs.observe(event)
        self._bus.publish(name, EventType.AGENT_EVENT, event)
        if event.kind is AgentEventKind.RUN_COMPLETED and not event.started_by_person:
            self._bus.publish(name, EventType.WORK_CHANGED, {"run_id": event.run_id})

    def _for(self, cwd: Path | None) -> LocalWorkspace:
        if cwd is None:
            # No client folder yet: never silently grant home-directory access.
            return LocalWorkspace(Path.home(), access=LocalFileAccess.NONE)
        return LocalWorkspace(
            working_directory(cwd, self._root), access=LocalFileAccess.COMPUTER
        )

    def _lock(self, name: str) -> asyncio.Lock:
        return self._locks.setdefault(name, asyncio.Lock())


def _code(error: Exception) -> str:
    """A code-owned name for an error; its message may hold private details."""

    if isinstance(error, StorageError):
        return error.code
    return next(
        (ERROR_CODES[kind] for kind in type(error).__mro__ if kind in ERROR_CODES),
        "unexpected_error",
    )


def _failures(agent: Agent) -> dict[str, str | None]:
    """The failure code of each supervisor that gave up, by its name."""

    return {
        item.name: item.failure_code
        for item in agent.background_status()
        if item.state == "failed"
    }


async def _has_background_work(agent: Agent) -> bool:
    return bool(
        await agent.list_routines(states=frozenset({RoutineState.ACTIVE}), limit=1)
        or await agent.list_jobs(states=LIVE_JOB_STATES, limit=1)
        or await agent.list_deliveries(limit=1)
    )


__all__ = ["AgentRegistry"]
