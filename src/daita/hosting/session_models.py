"""Hold the models each run uses, so an open agent can change models."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from ..llm.models import ModelProfile
from ..llm.protocols import ManagedModelProvider
from ..llm.routing import ModelRoute, ModelTask
from ..loop.driver import AgentLoop, ContextBuilder
from ..security import SecretReference

_LOGGER = logging.getLogger("daita.hosting")
_LOGIN_CLEANUP_SECONDS = 1.0


@dataclass(slots=True, eq=False)
class SessionModel:
    """One admitted model and what is built for it. An agent opened without a
    model has no loop."""

    loop: AgentLoop | None = None
    context_builder: ContextBuilder | None = None
    profile: ModelProfile | None = None
    route: ModelRoute | None = None
    route_ids: tuple[str, ...] = ()
    contracts: Mapping[str, str] = field(default_factory=dict)
    # Closed after its last run; None when the caller owns the provider.
    provider: ManagedModelProvider | None = None
    # The runs using it, plus one while the agent gives it to new runs.
    users: int = 1


class SessionModels:
    """The agent's models, and those its runs in progress started with.

    The agent has a main model, and may have another one for each ``ModelTask``.
    A run keeps the model it started with (invariant 6), whatever model the
    agent changes to meanwhile. A model closes when nothing uses it any more,
    and only then is a login it needed deleted.
    """

    def __init__(
        self,
        model: SessionModel,
        *,
        tasks: Mapping[ModelTask, SessionModel] | None = None,
        delete_login: Callable[[SecretReference], Awaitable[None]] | None = None,
        close_seconds: float = 1.0,
    ) -> None:
        self._latest = model
        self._tasks = dict(tasks or {})
        self._open = [model, *self._tasks.values()]
        self._delete_login = delete_login
        self._close_seconds = close_seconds
        self._retired: set[SecretReference] = set()
        # What the current run is, and the model it holds.
        self._held: ContextVar[tuple[ModelTask | None, SessionModel] | None] = (
            ContextVar("daita_session_model", default=None)
        )

    @property
    def latest(self) -> SessionModel:
        """The agent's main model, which the next chat run uses."""

        return self._latest

    @property
    def assigned(self) -> Mapping[ModelTask | None, SessionModel]:
        """The main model under None, and each task's own model."""

        assigned: dict[ModelTask | None, SessionModel] = {None: self._latest}
        for task, model in self._tasks.items():
            assigned[task] = model
        return assigned

    def for_task(self, task: ModelTask | None) -> SessionModel:
        """The model the next run of ``task`` uses."""

        own = None if task is None else self._tasks.get(task)
        if own is not None:
            return own
        return self.current if task is ModelTask.SUBRUN else self._latest

    @property
    def current(self) -> SessionModel:
        """The model of the run executing this code, else the agent's own."""

        held = self._held.get()
        return self._latest if held is None else held[1]

    @property
    def replaced(self) -> bool:
        """Whether a run like the current one would now start on another model."""

        held = self._held.get()
        return held is not None and held[1] is not self.for_task(held[0])

    def switch(
        self, model: SessionModel | None, task: ModelTask | None = None
    ) -> SessionModel | None:
        """Use ``model`` for what starts from now on; release the one returned.

        None takes a task's own model away.
        """

        previous: SessionModel | None
        if task is None:
            assert model is not None
            previous, self._latest = self._latest, model
        else:
            previous = self._tasks.pop(task, None)
            if model is not None:
                self._tasks[task] = model
        if model is not None:
            self._open.append(model)
        return previous

    @asynccontextmanager
    async def hold(self, task: ModelTask | None = None) -> AsyncIterator[None]:
        """Use the model ``task`` has at this moment until the block ends."""

        model = self.for_task(task)
        model.users += 1
        token = self._held.set((task, model))
        try:
            yield
        finally:
            self._held.reset(token)
            await self.release(model)

    async def release(self, model: SessionModel) -> None:
        """Drop one use; a failure to clean up never changes a run's result."""

        model.users -= 1
        if model.users:
            return
        try:
            await self._close_model(
                model, asyncio.get_running_loop().time() + self._close_seconds
            )
        except Exception as error:
            # It stays open, so closing the agent tries again and reports it.
            _LOGGER.warning("model close failed (%s)", type(error).__name__)
        await self.delete_unused()

    def uses(self, reference: SecretReference) -> bool:
        """Whether the agent or a run in progress still needs this login."""

        return any(
            candidate.secret_reference == reference
            for model in self._open
            if model.route is not None
            for candidate in model.route.candidates
        )

    def retire(self, references: Iterable[SecretReference]) -> None:
        """Have ``delete_unused`` delete logins that are no longer saved.

        shortcut: kept in memory, so a crash before then leaves the login in the
        keychain; save the list if that shows up.
        """

        self._retired.update(references)

    async def close(self, *, deadline: float) -> None:
        """Close every model, then delete the logins that waited for a run."""

        first_error: BaseException | None = None
        for model in tuple(self._open):
            try:
                await self._close_model(model, deadline)
            except BaseException as error:
                first_error = first_error or error
        for reference in tuple(self._retired):
            await self._delete(reference)
        if first_error is not None:
            raise first_error

    async def _close_model(self, model: SessionModel, deadline: float) -> None:
        if model.provider is not None:
            await model.provider.close(deadline=deadline)
        if model in self._open:
            self._open.remove(model)

    async def delete_unused(self) -> None:
        """Delete each retired login that no open model needs."""

        for reference in tuple(self._retired):
            if not self.uses(reference):
                await self._delete(reference)

    async def _delete(self, reference: SecretReference) -> None:
        if self._delete_login is None or reference not in self._retired:
            return
        self._retired.discard(reference)  # another run ending now skips it
        try:
            await asyncio.wait_for(
                self._delete_login(reference), timeout=_LOGIN_CLEANUP_SECONDS
            )
        except BaseException as error:
            # The next release, or closing the agent, tries again.
            self._retired.add(reference)
            if not isinstance(error, Exception):
                raise
            _LOGGER.warning("login cleanup failed (%s)", type(error).__name__)


__all__ = ["SessionModel", "SessionModels"]
