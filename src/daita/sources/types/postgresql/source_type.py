"""The PostgreSQL source type's declaration."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from ....config import AgentConfig, HostCapacityLimits, PostgreSQLReadLimits
from ...backends import SourceBackend
from ...dialects import POSTGRESQL
from ...registry import (
    SourceBackendContext,
    SourceErrors,
    SourceFreshness,
    SourceOperation,
    SourceRequirements,
    SourceType,
)
from .postgresql import POSTGRESQL_CONNECT_FORM, postgresql_source_from_registration


def _read_limits(config: AgentConfig) -> PostgreSQLReadLimits:
    return config.postgresql_reads


def _read_capacity(host_capacity: HostCapacityLimits) -> int:
    return host_capacity.postgresql_read_capacity


def _backends(context: SourceBackendContext) -> Mapping[SourceOperation, SourceBackend]:
    from .postgresql_query import PostgreSQLQueryBackend
    from .postgresql_write import PostgreSQLWriteBackend

    reads = PostgreSQLQueryBackend(
        context.store,
        context.secret_provider,
        read_limits=cast(PostgreSQLReadLimits | None, context.read_limits),
        source_capacity=_read_capacity(context.host_capacity),
        deadline_reader=context.deadline_reader,
        observer=context.observer,
    )
    writes = PostgreSQLWriteBackend(
        context.store,
        context.secret_provider,
        clock=context.clock,
    )
    return {
        SourceOperation.SQL_READ: reads,
        SourceOperation.TABULAR_EXPORT: reads,
        SourceOperation.LIVE_LOOKUP: reads,
        SourceOperation.CHANGE_PROBE: reads,
        SourceOperation.RELATIONAL_WRITE: writes,
    }


SOURCE_TYPE = SourceType(
    adapter_id="postgresql",
    label="PostgreSQL",
    from_registration=postgresql_source_from_registration,
    credential_fields=("credential_ref",),
    read_capacity=_read_capacity,
    dialect=POSTGRESQL,
    operations=frozenset(
        {
            SourceOperation.SQL_READ,
            SourceOperation.TABULAR_EXPORT,
            SourceOperation.LIVE_LOOKUP,
            SourceOperation.CHANGE_PROBE,
            SourceOperation.RELATIONAL_WRITE,
        }
    ),
    create_backends=_backends,
    freshness=SourceFreshness(20.0, 900.0, 86_400.0),
    connect=POSTGRESQL_CONNECT_FORM,
    limits=_read_limits,
    errors=SourceErrors(
        guidance={
            "postgresql_connect_failed": (
                "Could not connect to PostgreSQL. Check that the database is running and "
                "verify the host, port, database, username, password, and SSL mode."
            ),
            "postgresql_credential_unavailable": (
                "The saved database password could not be read from the OS keychain. "
                "Replace it and retry."
            ),
            "postgresql_credential_invalid": (
                "The saved database password is empty or invalid. Replace it and retry."
            ),
            "postgresql_probe_failed": (
                "Connected to PostgreSQL, but schemas could not be inspected. "
                "Check the reader role's catalog permissions and retry."
            ),
            "postgresql_probe_result_invalid": (
                "PostgreSQL returned an invalid schema listing. Retry or check the "
                "server's catalog compatibility."
            ),
            "postgresql_discovery_failed": (
                "PostgreSQL was reached, but its current catalog could not be "
                "read. Check the saved role's schema and catalog permissions, "
                "then retry."
            ),
            "postgresql_metadata_invalid": (
                "PostgreSQL returned catalog metadata this Daita release cannot "
                "admit. Check server compatibility, then retry."
            ),
        },
        headings={
            "postgresql_connect_failed": "Connection unavailable",
            "postgresql_credential_unavailable": "Credentials unavailable",
            "postgresql_credential_invalid": "Credentials invalid",
        },
        time_limits=frozenset({"postgresql_query_timeout"}),
    ),
    # A core dependency: a missing one means a damaged installation.
    requires=SourceRequirements(("asyncpg",)),
)
