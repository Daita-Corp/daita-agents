"""The folder source type's declaration."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

from ....config import HostCapacityLimits
from ....security import SecretProvider, SecretReference
from ...backends import SourceBackend
from ...dialects import DUCKDB
from ...registry import (
    SourceBackendContext,
    SourceConnectForm,
    SourceErrors,
    SourceFieldKind,
    SourceFormField,
    SourceFreshness,
    SourceOperation,
    SourceRequirements,
    SourceTestResult,
    SourceType,
)
from .folder import FolderSource, folder_source_from_registration

# Reads run in the shared local file-query worker, which loads DuckDB itself.
FOLDER_REQUIREMENTS = SourceRequirements(("duckdb",))
FOLDER_ERRORS = SourceErrors(time_limits=frozenset({"folder_query_timeout"}))


def folder_read_capacity(host_capacity: HostCapacityLimits) -> int:
    # Local file reads are independent descriptor reads; only execution
    # capacity bounds them, as it did before folders were sources.
    return host_capacity.execution_capacity


def _backends(context: SourceBackendContext) -> Mapping[SourceOperation, SourceBackend]:
    from .folder import FolderBackend

    backend = FolderBackend(context)
    return {
        SourceOperation.SQL_READ: backend,
        SourceOperation.PATH_QUERY: backend,
        SourceOperation.FILE_SEARCH: backend,
        SourceOperation.TEXT_READ: backend,
        SourceOperation.LIVE_LOOKUP: backend,
        SourceOperation.CHANGE_PROBE: backend,
    }


def _connect(
    settings: Mapping[str, object],
    name: str | None,
    credential: SecretReference | None,
    secrets: SecretProvider,
) -> FolderSource:
    del credential, secrets
    return FolderSource(
        root=cast(str | Path, settings["root"]),
        subpaths=tuple(cast(list[str], settings.get("subpaths", ()))),
        name=name,
    )


async def _test(
    settings: Mapping[str, object],
    credential: SecretReference | None,
    secrets: SecretProvider,
) -> SourceTestResult:
    """The folder must exist and be one a person may give the agent."""

    _connect(settings, None, credential, secrets).workspace()
    return SourceTestResult()


CONNECT_FORM = SourceConnectForm(
    settings={
        "root": {"type": "string", "minLength": 1, "maxLength": 4_096},
        "subpaths": {"type": "array", "items": {"type": "string", "minLength": 1}},
    },
    required=("root",),
    build=_connect,
    agent=False,
    fields={
        "root": SourceFormField(
            "Folder",
            SourceFieldKind.PATH,
            help="The agent reads files inside it and never outside.",
            placeholder="~/Documents/reports",
        ),
        "subpaths": SourceFormField(
            "Only these subfolders",
            SourceFieldKind.LIST,
            help="Leave empty to read the whole folder.",
            default=[],
        ),
    },
    test=_test,
    from_configuration=lambda configuration: {
        "root": configuration["root"],
        "subpaths": list(cast(list[str], configuration["subpaths"])),
    },
)


SOURCE_TYPE = SourceType(
    adapter_id="folder",
    label="Folder",
    from_registration=folder_source_from_registration,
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
        }
    ),
    create_backends=_backends,
    freshness=SourceFreshness(5.0, 300.0, 86_400.0),
    connect=CONNECT_FORM,
    errors=FOLDER_ERRORS,
    requires=FOLDER_REQUIREMENTS,
    local_files=True,
)
