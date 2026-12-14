"""Where a database source's host may lead: the public-network-only policy."""

from __future__ import annotations

import asyncio
import ipaddress
import socket


async def private_destination(host: str, port: int) -> str | None:
    """Why ``host`` fails the public-network-only policy, or None when it passes.

    ``host_resolution_failed`` when it does not resolve; ``network_disallowed``
    when any address it resolves to is not a global unicast one.
    """

    try:
        addresses = await asyncio.to_thread(
            socket.getaddrinfo,
            host,
            port,
            family=socket.AF_UNSPEC,
            type=socket.SOCK_STREAM,
            proto=socket.IPPROTO_TCP,
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        addresses = []
    if not addresses:
        return "host_resolution_failed"
    if any(not is_public_ip(str(item[4][0])) for item in addresses):
        return "network_disallowed"
    return None


def is_public_ip(value: str) -> bool:
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return False
    mapped = getattr(address, "ipv4_mapped", None)
    if mapped is not None:
        address = mapped
    return address.is_global and not address.is_multicast


__all__ = ["is_public_ip", "private_destination"]
