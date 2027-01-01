"""Serve an outside agent's commands on their own socket.

An outside agent is any program the person runs that works with data through
``daita tables``, ``daita describe`` and ``daita query``. This socket has those
three commands and nothing else, so a sandbox that allows only this socket gives
a program no way to approve, connect or change anything.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .. import __version__
from .._json import FrozenJsonObject
from ..agent import Agent
from ..hosting.errors import AgentNotFoundError
from .protocol import (
    PROTOCOL_VERSION,
    VERSION_HEADER,
    HostShuttingDownError,
    HostVersionMismatch,
)
from .registry import AgentRegistry
from .routes import fields, guarded, read_body

if TYPE_CHECKING:
    from ..llm.models import ToolResultBlock

_LOGGER = logging.getLogger("daita.host")
# Each command's tool and its own fields, besides the two every command takes.
_COMMANDS: Mapping[str, tuple[str, dict[str, object]]] = {
    "tables": ("catalog_search", {"query": str}),
    "describe": ("catalog_describe", {"source": str, "names": tuple[str, ...]}),
    "query": ("data_query", {"source": str, "sql": str, "csv": bool}),
}


@dataclass(slots=True)
class _Folder:
    """One folder's conversation; its commands run one at a time, in order."""

    conversation_id: str | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class OutsideCommands:
    """Run commands through the agents the host has open."""

    def __init__(
        self, root: Path, registry: AgentRegistry, stopping: Callable[[], bool]
    ) -> None:
        self._root = root
        self._registry = registry
        self._stopping = stopping
        # Kept until the host stops: one small entry per folder that was used.
        self._folders: dict[tuple[str, str], _Folder] = {}

    async def run(self, command: str, body: dict[str, object]) -> dict[str, object]:
        if self._stopping():
            raise HostShuttingDownError("the Daita host is shutting down")
        cwd = cast(str, body.pop("cwd"))
        if not Path(cwd).is_absolute():
            raise ValueError("cwd must be an absolute path")
        name = await self._agent_name(cast("str | None", body.pop("agent")))
        csv = bool(body.pop("csv", False))
        arguments = {**body, "output": "csv"} if csv else body
        folder = self._folders.setdefault((name, cwd), _Folder())
        async with folder.lock:
            agent = await self._registry.get(name)
            with self._registry.using(name):
                known = folder.conversation_id
                if known is not None and not await agent.conversation_exists(known):
                    known = None  # the person cleared it
                folder.conversation_id, blocks = await agent.outside_read(
                    _COMMANDS[command][0],
                    arguments,
                    requester=cwd,
                    conversation_id=known,
                )
                answer: dict[str, object] = {
                    "agent": name,
                    "results": [
                        {
                            "is_error": block.is_error,
                            "output": FrozenJsonObject.from_mapping(
                                block.output
                            ).to_dict(),
                        }
                        for block in blocks
                    ],
                }
                if csv and not blocks[0].is_error:
                    answer["csv"] = await _csv_text(agent, blocks[0])
                return answer

    async def _agent_name(self, requested: str | None) -> str:
        names = await Agent.list(root=self._root)
        if requested is not None:
            if requested not in names:
                raise AgentNotFoundError(f"No agent is named {requested!r}.")
            return requested
        if len(names) == 1:
            return names[0]
        if not names:
            raise AgentNotFoundError(
                "Daita has no agent yet. The user can create one by running daita."
            )
        raise ValueError(
            f"Name one of the agents with --agent: {', '.join(sorted(names))}."
        )


async def _csv_text(agent: Agent, block: ToolResultBlock) -> str:
    artifact = cast(Mapping[str, object], block.output["artifact"])
    payload = await agent.read_artifact(str(artifact["artifact_id"]))
    return payload.content.decode("utf-8")


def create_outside_app(commands: OutsideCommands) -> Starlette:
    return Starlette(
        routes=[
            Route(
                f"/v1/{command}",
                guarded(_endpoint(commands, command, hints)),
                methods=["POST"],
            )
            for command, (_tool, hints) in _COMMANDS.items()
        ]
    )


def _endpoint(
    commands: OutsideCommands, command: str, own: dict[str, object]
) -> Callable[[Request], Awaitable[Response]]:
    hints: dict[str, object] = {"cwd": str, "agent": str | None, **own}
    defaults: dict[str, object] = {"agent": None, "csv": False}

    async def handle(request: Request) -> Response:
        if request.headers.get(VERSION_HEADER) != __version__:
            raise HostVersionMismatch(
                f"the Daita host runs version {__version__}",
                protocol=PROTOCOL_VERSION,
                version=__version__,
            )
        body = fields(await read_body(request), hints, defaults)
        return await _while_connected(request, commands.run(command, body))

    return handle


async def _while_connected(
    request: Request, work: Awaitable[dict[str, object]]
) -> Response:
    """Stop the command when the program that asked for it goes away."""

    async def disconnected() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    answer = asyncio.ensure_future(work)
    gone = asyncio.ensure_future(disconnected())
    try:
        await asyncio.wait({answer, gone}, return_when=asyncio.FIRST_COMPLETED)
        if answer.done():
            # Plain JSON, not the host codec: the client has only a JSON parser.
            return JSONResponse(answer.result())
        _LOGGER.info("outside command stopped: its program went away")
        return Response(status_code=499)
    finally:
        answer.cancel()
        gone.cancel()
        await asyncio.gather(answer, gone, return_exceptions=True)


__all__ = ["OutsideCommands", "create_outside_app"]
