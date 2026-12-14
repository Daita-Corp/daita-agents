"""The MySQL source type's declaration."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from ....config import AgentConfig, MySQLReadLimits
from ...backends import SourceBackend
from ...dialects import MYSQL
from ...registry import (
    SourceBackendContext,
    SourceErrors,
    SourceFreshness,
    SourceOperation,
    SourceRequirements,
    SourceType,
)
from .mysql import MYSQL_CONNECT_FORM, mysql_source_from_registration


def _read_limits(config: AgentConfig) -> MySQLReadLimits:
    return config.mysql_reads


def _backends(context: SourceBackendContext) -> Mapping[SourceOperation, SourceBackend]:
    from ...relational import RelationalReadBackend
    from .mysql_query import MySQLEngine
    from .mysql_write import MySQLWriteBackend

    limits = cast(MySQLReadLimits | None, context.read_limits) or MySQLReadLimits()
    reads = RelationalReadBackend(
        MySQLEngine(),
        context.store,
        context.secret_provider,
        statement_timeout_seconds=limits.statement_timeout_seconds,
        deadline_reader=context.deadline_reader,
    )
    writes = MySQLWriteBackend(
        context.store, context.secret_provider, clock=context.clock
    )
    return {
        SourceOperation.SQL_READ: reads,
        SourceOperation.TABULAR_EXPORT: reads,
        SourceOperation.LIVE_LOOKUP: reads,
        SourceOperation.CHANGE_PROBE: reads,
        SourceOperation.RELATIONAL_WRITE: writes,
    }


SOURCE_TYPE = SourceType(
    adapter_id="mysql",
    label="MySQL",
    from_registration=mysql_source_from_registration,
    credential_fields=("credential_ref",),
    dialect=MYSQL,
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
    connect=MYSQL_CONNECT_FORM,
    limits=_read_limits,
    errors=SourceErrors(
        guidance={
            "mysql_connect_failed": (
                "Could not connect to MySQL. Check that the server is running and "
                "verify the host, port, database, username, password, and SSL mode."
            ),
            "mysql_tls_unavailable": (
                "The MySQL server does not offer TLS, which the SSL mode requires. "
                "Enable TLS on the server, or choose another SSL mode if the network "
                "is trusted."
            ),
            "mysql_credential_unavailable": (
                "The saved database password could not be read from the OS keychain. "
                "Replace it and retry."
            ),
            "mysql_credential_invalid": (
                "The saved database password is empty or invalid. Replace it and retry."
            ),
            "mysql_probe_failed": (
                "Connected to MySQL, but its databases could not be listed. "
                "Check the account's privileges and retry."
            ),
            "mysql_discovery_failed": (
                "MySQL was reached, but its tables could not be read from "
                "information_schema. Check the account's privileges, then retry."
            ),
        },
        headings={
            "mysql_connect_failed": "Connection unavailable",
            "mysql_tls_unavailable": "TLS unavailable",
            "mysql_credential_unavailable": "Credentials unavailable",
            "mysql_credential_invalid": "Credentials invalid",
        },
        time_limits=frozenset({"mysql_query_timeout"}),
    ),
    # aiomysql over PyMySQL: pure Python, MIT, with both default logins and TLS.
    requires=SourceRequirements(("aiomysql", "pymysql"), "daita-agents[mysql]"),
)
