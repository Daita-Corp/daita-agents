"""Bounded delivery retention shared by every delivery producer."""

from __future__ import annotations

from ..distribution.models import MAX_DELIVERIES_PER_AGENT, DeliveryState
from .sql_connection import SQLConnection

# Oldest first. A job's record keeps its result, so its Done delivery can go
# before an unacknowledged routine result.
_RECLAIMABLE_DELIVERIES: tuple[tuple[str, tuple[object, ...]], ...] = (
    ("state = ?", (DeliveryState.ACKNOWLEDGED.value,)),
    ("subject_kind = 'job'", ()),
)


def make_delivery_room(connection: SQLConnection, agent_id: str) -> None:
    """Drop what can go before one more delivery; unread routine results stay."""

    count = connection.execute(
        "SELECT COUNT(*) FROM deliveries WHERE agent_id = ?", (agent_id,)
    ).fetchone()
    assert count is not None
    excess = int(count[0]) - MAX_DELIVERIES_PER_AGENT + 1
    for clause, parameters in _RECLAIMABLE_DELIVERIES:
        if excess <= 0:
            return
        excess -= connection.execute(
            "DELETE FROM deliveries WHERE agent_id = ? AND delivery_id IN ("
            "SELECT delivery_id FROM deliveries WHERE agent_id = ? AND "
            + clause
            + " ORDER BY created_at_us, delivery_id LIMIT ?)",
            (agent_id, agent_id, *parameters, excess),
        ).rowcount
