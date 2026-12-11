"""The HTTP API source type's declaration: responses saved to, and read from, a folder."""

from __future__ import annotations

from collections.abc import Mapping

from ...backends import SourceBackend
from ...dialects import DUCKDB
from ...registry import (
    SourceBackendContext,
    SourceFreshness,
    SourceOperation,
    SourceRequirements,
    SourceType,
)
from ..folder.source_type import FOLDER_ERRORS, folder_read_capacity
from .http import HTTP_CONNECT_FORM, http_owned_folder, http_source_from_registration


def _backends(context: SourceBackendContext) -> Mapping[SourceOperation, SourceBackend]:
    from .http import http_backends

    return http_backends(context)


SOURCE_TYPE = SourceType(
    adapter_id="http",
    label="HTTP API",
    from_registration=http_source_from_registration,
    credential_fields=("credential_ref",),
    read_capacity=folder_read_capacity,
    dialect=DUCKDB,
    operations=frozenset(
        {
            SourceOperation.SQL_READ,
            SourceOperation.PATH_QUERY,
            SourceOperation.FILE_SEARCH,
            SourceOperation.TEXT_READ,
            SourceOperation.LIVE_LOOKUP,
            SourceOperation.CHANGE_PROBE,
            SourceOperation.FETCH,
        }
    ),
    create_backends=_backends,
    freshness=SourceFreshness(5.0, 300.0, 86_400.0),
    owned_folder=http_owned_folder,
    connect=HTTP_CONNECT_FORM,
    errors=FOLDER_ERRORS,
    requires=SourceRequirements(("httpx", "duckdb")),
    local_files=True,
)
