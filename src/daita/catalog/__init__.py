"""Export canonical catalog records, protocols, and service APIs."""

from typing import TYPE_CHECKING

from .models import (
    CatalogFacet,
    CatalogLink,
    CatalogLinkStaleReason,
    CatalogLinkStatus,
    CatalogPath,
    CatalogPathStep,
    CatalogRelationship,
    CatalogResource,
    CatalogResourceRevision,
    CatalogSchemaRequest,
    CatalogSearchHit,
    CatalogSearchRequest,
    CatalogSearchResult,
    CatalogSummary,
    CatalogSync,
    CatalogSyncStatus,
    CatalogTraversalRequest,
    CatalogTraversalResult,
    CatalogTraversalTruncationReason,
    FacetKind,
    FileFacet,
    RelationshipDirection,
    RelationshipFieldPair,
    RelationshipKind,
    RelationshipProvenance,
    ResourceKind,
    Sensitivity,
    SourceCatalogSnapshot,
    TabularColumn,
    TabularFacet,
    TabularIndex,
    catalog_facet_revision,
    catalog_link_id,
    catalog_relationship_id,
    catalog_resource_id,
    catalog_resource_revision,
)
from .protocols import (
    CatalogResourceNotFoundError,
    CatalogRevisionNotFoundError,
    CatalogStore,
    CatalogStoreError,
    CatalogSyncConflictError,
)
from .service import CatalogService

if TYPE_CHECKING:
    from .capabilities import (
        CATALOG_DESCRIBE_CAPABILITY_ID,
        CATALOG_DESCRIBE_EVIDENCE_KIND,
        CATALOG_SEARCH_CAPABILITY_ID,
        CATALOG_SEARCH_EVIDENCE_KIND,
        CatalogDeclarations,
        CatalogDescribeExecutor,
        CatalogSearchExecutor,
        catalog_declarations,
    )


def __getattr__(name: str) -> object:
    # The tools need daita.capabilities, which itself needs the records above.
    if name in __all__:
        from . import capabilities

        return getattr(capabilities, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CatalogFacet",
    "CatalogLink",
    "CatalogLinkStaleReason",
    "CatalogLinkStatus",
    "CatalogDeclarations",
    "CatalogDescribeExecutor",
    "CatalogPath",
    "CatalogPathStep",
    "CatalogRelationship",
    "CatalogResource",
    "CatalogResourceNotFoundError",
    "CatalogResourceRevision",
    "CatalogRevisionNotFoundError",
    "CatalogSchemaRequest",
    "CatalogSearchHit",
    "CatalogSearchExecutor",
    "CatalogSearchRequest",
    "CatalogSearchResult",
    "CatalogStore",
    "CatalogStoreError",
    "CatalogSync",
    "CatalogSyncConflictError",
    "CatalogSyncStatus",
    "CatalogSummary",
    "CatalogService",
    "CatalogTraversalRequest",
    "CatalogTraversalResult",
    "CatalogTraversalTruncationReason",
    "FacetKind",
    "FileFacet",
    "CATALOG_DESCRIBE_CAPABILITY_ID",
    "CATALOG_DESCRIBE_EVIDENCE_KIND",
    "CATALOG_SEARCH_CAPABILITY_ID",
    "CATALOG_SEARCH_EVIDENCE_KIND",
    "RelationshipDirection",
    "RelationshipFieldPair",
    "RelationshipKind",
    "RelationshipProvenance",
    "ResourceKind",
    "Sensitivity",
    "SourceCatalogSnapshot",
    "TabularColumn",
    "TabularFacet",
    "TabularIndex",
    "catalog_facet_revision",
    "catalog_declarations",
    "catalog_link_id",
    "catalog_relationship_id",
    "catalog_resource_id",
    "catalog_resource_revision",
]
