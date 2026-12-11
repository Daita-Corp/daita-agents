"""What every discovering source type shares: one adapter base and pass helpers.

A type subclasses :class:`DiscoveryAdapter` and implements ``_discover`` (one
pass: inventory then detail), ``health`` and ``_release``. The helpers build the
parts of a pass that do not depend on the source's language: which listed
resources to describe, the detailed catalog entry, and a foreign key as a
``REFERENCES`` relationship.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from ..catalog.models import (
    CatalogEntry,
    CatalogFacet,
    CatalogRelationship,
    CatalogResource,
    CatalogResourceRevision,
    FacetKind,
    RelationshipFieldPair,
    RelationshipKind,
    RelationshipProvenance,
    ResourceBatch,
    ResourceKind,
    Sensitivity,
    TabularFacet,
    catalog_resource_id,
)
from .models import (
    DiscoveryRequest,
    ResourceRef,
    ResourceSnapshot,
    SourceHealth,
    SourceRegistration,
)
from .protocols import (
    ResourceAdapterError,
    ResourceNotFoundError,
    SourceClosedError,
    latest_snapshot,
)


class DiscoveryAdapter:
    """Checks every request, runs one pass at a time, and serves inspects.

    ``_discover`` runs under the adapter's lock after the open check; the detail
    batch it returns is what later inspects read. ``close`` releases the source
    once and marks the adapter closed even if releasing fails.
    """

    def __init__(
        self, *, registration: SourceRegistration, clock: Callable[[], datetime]
    ) -> None:
        self._registration = registration
        self._clock = clock
        self._lock = asyncio.Lock()
        self._closed = False
        self._latest: ResourceBatch | None = None

    @property
    def registration(self) -> SourceRegistration:
        return self._registration

    async def reconcile(
        self, request: DiscoveryRequest
    ) -> AsyncIterator[ResourceBatch]:
        """Yield the inventory, then the detail; all reads finish before the first yield."""

        self._require_request(request)
        async with self._lock:
            self._require_open()
            batches = await self._discover(request)
            self._latest = batches[1]
        for batch in batches:
            yield batch

    async def _discover(
        self, request: DiscoveryRequest
    ) -> tuple[ResourceBatch, ResourceBatch]:
        raise NotImplementedError

    async def inspect(self, resource: ResourceRef) -> ResourceSnapshot:
        if not isinstance(resource, ResourceRef):
            raise TypeError("resource must be a ResourceRef")
        async with self._lock:
            self._require_open()
            if (
                resource.agent_id != self._registration.agent_id
                or resource.source_id != self._registration.id
            ):
                raise ResourceNotFoundError(self._registration.id, resource.resource_id)
            return latest_snapshot(self._latest, resource, self._clock())

    async def health(self) -> SourceHealth:
        raise NotImplementedError

    async def close(self) -> None:
        async with self._lock:
            if self._closed:
                return
            try:
                await self._release()
            finally:
                self._closed = True

    async def _release(self) -> None:
        """Release what the open source holds; called once, under the lock."""

    def _health(self, checked_at: datetime, **fields: object) -> SourceHealth:
        return SourceHealth(
            agent_id=self._registration.agent_id,
            source_id=self._registration.id,
            adapter_id=self._registration.adapter_id,
            checked_at=checked_at,
            **fields,  # type: ignore[arg-type]
        )

    def _require_request(self, request: DiscoveryRequest) -> None:
        if not isinstance(request, DiscoveryRequest):
            raise TypeError("request must be a DiscoveryRequest")
        if (
            request.agent_id != self._registration.agent_id
            or request.source_id != self._registration.id
        ):
            raise ResourceAdapterError(
                self._registration.id,
                "source_scope_mismatch",
                "discovery request does not match this source",
            )

    def _require_open(self) -> None:
        if self._closed:
            raise SourceClosedError(self._registration.id)


@dataclass(frozen=True, slots=True)
class DetailPlan:
    """Which listed resources one pass describes, by position in the listing.

    Each chosen position carries the previous pass's tabular facet when the
    resource keeps it, or None when the pass must read it.
    """

    chosen: tuple[tuple[int, TabularFacet | None], ...]
    truncated: bool


def plan_detail(
    listed: Sequence[tuple[str, str | None]],
    previous: Sequence[CatalogEntry] | None,
    *,
    max_resources: int,
    scopes: Sequence[str] = (),
    fill: bool = False,
) -> DetailPlan:
    """Choose what to describe from ``listed``: (resource id, scope) in order.

    The keywords are the request's own fields. A plain pass describes the first
    ``max_resources``. A pass limited to ``scopes`` keeps the ``previous`` detail
    of resources outside them; a scope of None is always refreshed. A fill keeps
    every previous detail and describes up to ``max_resources`` that lack it.
    """

    limit = max_resources
    kept = (
        {entry.resource.id: entry for entry in previous if entry.detailed}
        if (scopes or fill) and previous is not None
        else {}
    )
    truncated = not fill and len(listed) > limit
    fresh = 0
    chosen: list[tuple[int, TabularFacet | None]] = []
    for position, (resource_id, scope) in enumerate(listed):
        if not fill and position >= limit:
            break
        refreshed = not fill and (scope is None or scope in scopes)
        entry = None if refreshed else kept.get(resource_id)
        facet = next(
            (
                item
                for item in (() if entry is None else entry.facets)
                if item.kind is FacetKind.TABULAR
            ),
            None,
        )
        tabular = None if facet is None else TabularFacet.from_payload(facet.payload)
        if tabular is None:
            if fill and fresh >= limit:
                truncated = True
                continue
            fresh += 1
        chosen.append((position, tabular))
    return DetailPlan(tuple(chosen), truncated)


def linked_revisions(
    relationships: Iterable[CatalogRelationship],
) -> dict[str, tuple[str, ...]]:
    """Each resource's relationship revisions, in relationship order."""

    linked: dict[str, list[str]] = {}
    for relationship in relationships:
        for endpoint in dict.fromkeys(
            (relationship.from_resource_id, relationship.to_resource_id)
        ):
            linked.setdefault(endpoint, []).append(relationship.revision)
    return {resource_id: tuple(items) for resource_id, items in linked.items()}


def detailed_entry(
    request: DiscoveryRequest,
    *,
    kind: ResourceKind,
    native_identity: str,
    name: str,
    external_uri: str,
    facets: Sequence[CatalogFacet],
    relationship_revisions: Iterable[str] = (),
    source_revision: str | None,
    sensitivity: Sensitivity = Sensitivity.INTERNAL,
    source_object_id: str | None = None,
) -> CatalogEntry:
    """One described resource, its revision built from its facets and links."""

    revision = CatalogResourceRevision.build(
        resource_id=catalog_resource_id(request.source_id, kind, native_identity),
        sync_id=request.sync_id,
        observed_at=request.requested_at,
        facet_revisions=tuple(facet.revision for facet in facets),
        relationship_revisions=relationship_revisions,
        source_revision=source_revision,
    )
    return CatalogEntry(
        resource=CatalogResource.build(
            agent_id=request.agent_id,
            source_id=request.source_id,
            native_identity=native_identity,
            external_uri=external_uri,
            kind=kind,
            name=name,
            sensitivity=sensitivity,
            revision=revision,
            first_observed_at=request.requested_at,
            last_observed_at=request.requested_at,
        ),
        revision=revision,
        facets=tuple(facets),
        detailed=True,
        source_object_id=source_object_id,
    )


def references(
    request: DiscoveryRequest,
    *,
    from_resource_id: str,
    to_resource_id: str,
    field_pairs: tuple[RelationshipFieldPair, ...],
    attributes: Mapping[str, str],
) -> CatalogRelationship:
    """A foreign key the source declares, as a ``REFERENCES`` relationship."""

    return CatalogRelationship.build(
        source_id=request.source_id,
        from_resource_id=from_resource_id,
        to_resource_id=to_resource_id,
        kind=RelationshipKind.REFERENCES,
        provenance=RelationshipProvenance.CONNECTOR,
        confidence=1.0,
        sync_id=request.sync_id,
        observed_at=request.requested_at,
        field_pairs=field_pairs,
        attributes=attributes,
    )


__all__ = [
    "DetailPlan",
    "DiscoveryAdapter",
    "detailed_entry",
    "linked_revisions",
    "plan_detail",
    "references",
]
