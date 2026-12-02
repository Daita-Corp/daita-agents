"""Start, stop and query the background host from a client process (§10.2)."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

from .. import __version__
from .codec import decode
from .paths import HostPaths
from .protocol import PROTOCOL_HEADER, PROTOCOL_VERSION, VERSION_HEADER

READY_TIMEOUT_SECONDS = 10.0
# What start_host and the login service run: [python -m daita | .../daita]
# [--root ROOT] host serve. The root may contain spaces, so it ends at " host serve".
_SERVE_COMMAND = re.compile(
    r"(?:-m daita|(?:^|/)daita)(?: --root (?P<root>.+?))? host serve(?: |$)"
)
STOP_TIMEOUT_SECONDS = 40.0
_POLL_SECONDS = 0.1


class HostStartError(RuntimeError):
    """The spawned host did not become ready; the message holds the log tail."""


def request(
    paths: HostPaths,
    method: str,
    path: str,
    *,
    body: object = None,
    timeout: float = 5.0,
) -> Any:
    """Send one request over the host socket and return the raw httpx response."""

    import httpx

    transport = httpx.HTTPTransport(uds=os.fspath(paths.socket))
    headers = {PROTOCOL_HEADER: str(PROTOCOL_VERSION), VERSION_HEADER: __version__}
    with httpx.Client(
        transport=transport,
        base_url="http://daita-host",
        headers=headers,
        timeout=timeout,
    ) as client:
        return client.request(method, path, json=body)


def host_status(paths: HostPaths) -> dict[str, object] | None:
    """Return the running host's status, or None when no host answers."""

    import httpx

    if not paths.socket.exists():
        return None
    try:
        response = request(paths, "GET", "/v1/host")
    except (httpx.TransportError, OSError):
        return None
    payload = response.json()
    if response.status_code == 409:
        attributes = payload["error"]["details"]["attributes"]
        return {
            "running": True,
            "version_mismatch": True,
            "version": decode(attributes["version"]),
            "protocol": decode(attributes["protocol"]),
            # The host refuses this client, so the lock file names its pid.
            "pid": _lock_holder_pid(paths),
        }
    status = dict(decode(payload))
    status["running"] = True
    return status


def host_is_newer(version: object) -> bool:
    """Whether a host's version is a later release than this client's.

    Only a client at least as new as the host may replace it, so a window left
    open across an upgrade cannot stop the newer host again and again.
    """

    def release(text: object) -> tuple[int, ...] | None:
        match = re.match(r"\d+(?:\.\d+)*", text) if isinstance(text, str) else None
        return tuple(int(part) for part in match.group().split(".")) if match else None

    host, client = release(version), release(__version__)
    return host is not None and client is not None and host > client


def outdated_message(version: object) -> str:
    return (
        f"Daita was updated to {version}, but this program runs {__version__}. "
        "Quit and reopen daita."
    )


def start_host(
    paths: HostPaths, *, timeout: float = READY_TIMEOUT_SECONDS
) -> dict[str, object]:
    """Spawn ``daita host serve`` in the background unless a host already answers."""

    status = host_status(paths)
    if status is not None:
        return {**status, "started": False}
    command = [
        sys.executable,
        "-m",
        "daita",
        "--root",
        os.fspath(paths.root),
        "host",
        "serve",
        "--auto",
    ]
    os.makedirs(paths.log_dir, mode=0o700, exist_ok=True)
    with open(paths.log, "ab") as log:
        subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
            close_fds=True,
        )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = host_status(paths)
        if status is not None:
            return {**status, "started": True}
        time.sleep(_POLL_SECONDS)
    raise HostStartError(
        "The Daita host did not become ready.\n"
        + "".join(log_tail(paths, 20))
        + "\nRun it by hand to see why:\n  "
        + " ".join(command[:-1])
        + " --foreground"
    )


def ensure_host(paths: HostPaths) -> dict[str, object]:
    """Start the host, first draining one that runs an older version.

    A host newer than this program is left running; the caller must reopen
    with the newer Daita, so this raises HostStartError instead.
    """

    status = host_status(paths)
    replaced: object = None
    if status is not None and status.get("version_mismatch"):
        if host_is_newer(status["version"]):
            raise HostStartError(outdated_message(status["version"]))
        stop_host(paths, reason="upgrade")
        replaced = status["version"]
    return {**start_host(paths), "replaced": replaced}


def running_hosts() -> list[dict[str, object]]:
    """Every ``daita host serve`` process of this user, with its state root.

    Read from the process table, so hosts of any version are found, including
    one whose state root was deleted and that no socket reaches any more.
    """

    result = subprocess.run(
        ["ps", "-ww", "-U", str(os.getuid()), "-o", "pid=,command="],
        capture_output=True,
        text=True,
        check=False,
    )
    hosts: list[dict[str, object]] = []
    for line in result.stdout.splitlines():
        pid_text, _, command = line.strip().partition(" ")
        match = _SERVE_COMMAND.search(command)
        if match is None or not pid_text.isdigit() or int(pid_text) == os.getpid():
            continue
        root = match.group("root")
        hosts.append(
            {
                "pid": int(pid_text),
                "root": Path(root) if root else HostPaths(Path.home() / ".daita").root,
            }
        )
    return hosts


def stop_host(
    paths: HostPaths, *, timeout: float = STOP_TIMEOUT_SECONDS, reason: str = "user"
) -> bool:
    """Ask the host to drain and exit, falling back to SIGTERM; return if one ran."""

    import httpx

    try:
        request(paths, "POST", "/v1/host/shutdown", body={"reason": reason})
    except (httpx.TransportError, OSError):
        pid = _lock_holder_pid(paths)
        if pid is None:
            return False
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return False
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not paths.socket.exists() and _lock_holder_pid(paths) is None:
            return True
        time.sleep(_POLL_SECONDS)
    raise TimeoutError("the Daita host did not stop in time")


def log_tail(paths: HostPaths, lines: int = 200) -> list[str]:
    try:
        with open(paths.log, encoding="utf-8", errors="replace") as file:
            return list(deque(file, maxlen=lines))
    except FileNotFoundError:
        return []


def _lock_holder_pid(paths: HostPaths) -> int | None:
    """Return the pid recorded by a host that still holds the singleton lock."""

    import fcntl

    try:
        descriptor = os.open(paths.lock, os.O_RDONLY | os.O_CLOEXEC)
    except FileNotFoundError:
        return None
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError:
            try:
                pid = json.loads(os.pread(descriptor, 4096, 0)).get("pid")
            except (ValueError, AttributeError):
                return None
            return pid if type(pid) is int else None
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        return None
    finally:
        os.close(descriptor)


__all__ = [
    "HostStartError",
    "ensure_host",
    "host_is_newer",
    "host_status",
    "outdated_message",
    "log_tail",
    "request",
    "running_hosts",
    "start_host",
    "stop_host",
]
