"""The MySQL type without a server: its dialect, form, connection policy and reads."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import pytest

from daita.catalog.models import ResourceKind, catalog_resource_id
from daita.domains.data.sql import CheckedRead, validate_read
from daita.security import EnvironmentSecretProvider, SecretReference
from daita.sources import registry as registry_module
from daita.sources.dialects.mysql import MYSQL, driver_sql
from daita.sources.models import SourceRegistration
from daita.sources.registry import SourceTypeRegistry
from daita.sources.relational import RelationalQueryError, RelationalReadBackend
from daita.sources.types.mysql.mysql import (
    MySQLSource,
    MySQLTLSUnavailable,
    _connection_class,
    health_details,
    mysql_source_from_registration,
    parse_mysql_url,
    table_columns,
    table_indexes,
)
from daita.sources.types.mysql.mysql_query import MySQLEngine
from daita.storage.sqlite_records import SourceReadMode, SourceReadScope

pytest.importorskip("aiomysql")

_SOURCE = "source-mysql"
_SCHEMAS = ("shop", "other")


def _validate(sql: str, parameters: tuple[object, ...] = (), **scope: Any) -> Any:
    return validate_read(
        sql,
        dialect=MYSQL,
        source_id=_SOURCE,
        parameters=parameters,
        schemas=_SCHEMAS,
        **scope,
    )


@pytest.mark.parametrize(
    "sql",
    (
        "SELECT id FROM customers WHERE id = ?",
        "SELECT IFNULL(a, b), DATE_FORMAT(d, '%Y'), GROUP_CONCAT(x) FROM shop.orders",
        "WITH x (a) AS (SELECT 1) SELECT a FROM x",
        "SELECT a, ROW_NUMBER() OVER (ORDER BY a) FROM other.t",
        "SELECT 1 FROM DUAL",
    ),
)
def test_ordinary_reads_pass(sql: str) -> None:
    parameters: tuple[object, ...] = (1,) if "?" in sql else ()
    assert _validate(sql, parameters).valid


@pytest.mark.parametrize(
    "sql",
    (
        "SELECT SLEEP(1)",
        "SELECT BENCHMARK(1000, 1)",
        "SELECT LOAD_FILE('/etc/passwd')",
        "SELECT GET_LOCK('x', 1)",
        "SELECT shop.my_function(1)",
        "SELECT 1--SLEEP(1)",
        "SELECT 1 /*! , SLEEP(1) */",
        "SELECT @@version",
        "SELECT * FROM t FOR UPDATE",
        "SELECT * FROM third.t",
        "EXPLAIN SELECT 1",
        "UPDATE shop.t SET a = 1",
    ),
)
def test_reads_that_could_wait_write_or_leave_scope_are_refused(sql: str) -> None:
    assert not _validate(sql).valid


def test_names_keep_their_case_and_unqualified_names_resolve_to_the_database() -> None:
    result = _validate("SELECT * FROM Orders")
    assert result.valid
    assert [name for _, name in result.resource_names] == ["shop.Orders"]

    allowed = frozenset(
        {catalog_resource_id(_SOURCE, ResourceKind.TABLE, "shop.orders")}
    )
    assert _validate("SELECT * FROM shop.orders", allowed_resource_ids=allowed).valid
    assert not _validate(
        "SELECT * FROM shop.Orders", allowed_resource_ids=allowed
    ).valid


def test_a_driver_receives_its_own_placeholders_and_literal_percents() -> None:
    assert (
        driver_sql("SELECT '?%' FROM t WHERE a LIKE '%x' AND b = ?")
        == "SELECT '?%%' FROM t WHERE a LIKE '%%x' AND b = %s"
    )


def test_a_pasted_url_fills_the_form_and_keeps_the_password_apart() -> None:
    settings, password = parse_mysql_url(
        "mysql://reader:s%40cret@db.example.test:3307/shop?ssl-mode=VERIFY_IDENTITY"
    )
    assert password == "s@cret" and "s@cret" not in repr(settings)
    assert settings == {
        "host": "db.example.test",
        "port": 3307,
        "database": "shop",
        "username": "reader",
        "ssl_mode": "verify-full",
    }
    assert parse_mysql_url("mariadb://r@h/db")[0]["ssl_mode"] == "require"
    for value in (
        "postgres://r@h/db",
        "mysql://h/db",
        "mysql://r@h/",
        "mysql://r@h/db?ssl-mode=SOMETIMES",
        "mysql://r@h/db?charset=latin1",
    ):
        with pytest.raises(ValueError):
            parse_mysql_url(value)


def test_the_agent_is_offered_mysql_with_settings_shared_with_postgresql() -> None:
    registry = SourceTypeRegistry()
    form = registry.require("mysql").connect
    postgresql = registry.require("postgresql").connect
    assert form is not None and postgresql is not None
    assert form.agent and form.hint and form.credential_label == "Password"
    assert "password" not in form.settings
    for name in set(form.settings) & set(postgresql.settings):
        assert form.settings[name] == postgresql.settings[name]


def test_a_stored_source_rebuilds_with_the_database_read_first() -> None:
    source = MySQLSource(
        host="db.example.test",
        database="shop",
        username="reader",
        credential=SecretReference.environment("MYSQL_PASSWORD"),
        schemas=("other", "shop"),
    )
    assert source.schemas == ("shop", "other")
    registration = SourceRegistration.build(
        agent_id="agent",
        adapter_id="mysql",
        native_identity="mysql:test",
        display_name="Shop",
        configuration=source.configuration(),
        attached_at=datetime(2026, 12, 1, tzinfo=UTC),
    )
    rebuilt = mysql_source_from_registration(
        registration, secret_provider=EnvironmentSecretProvider()
    )
    assert rebuilt.configuration() == source.configuration()
    form = SourceTypeRegistry().require("mysql").connect
    assert form is not None and form.from_configuration is not None
    settings = form.from_configuration(registration.configuration)
    assert form.build(settings, "Shop", source.credential, EnvironmentSecretProvider())
    with pytest.raises(ValueError):
        MySQLSource(host="h", database="mysql", username="r")


async def test_a_required_tls_mode_refuses_a_plain_server_before_logging_in() -> None:
    connection = _connection_class()(
        host="127.0.0.1", user="reader", password="secret", tls_required=True
    )
    connection.server_capabilities = 0
    with pytest.raises(MySQLTLSUnavailable):
        await connection._request_authentication()


def test_failures_cross_as_codes_never_driver_text() -> None:
    from pymysql.err import (  # type: ignore[import-untyped]
        OperationalError,
        ProgrammingError,
    )

    engine = MySQLEngine()
    denied = engine.classify(
        OperationalError(1142, "SELECT denied to user 'r'@'10.0.0.9'"), None, 5.0
    )
    assert denied.code == "not_permitted" and "10.0.0.9" not in str(denied)
    assert engine.classify(OperationalError(3024, "x"), None, 5.0).code == (
        "mysql_query_timeout"
    )
    assert engine.classify(OperationalError(1969, "x"), None, 5.0).code == (
        "mysql_query_timeout"
    )
    assert engine.classify(OperationalError(1792, "x"), None, 5.0).code == (
        "read_only_violation"
    )
    missing = engine.classify(ProgrammingError(1146, "no table"), None, 5.0)
    assert missing.code == "query_invalid" and missing.undefined_object
    lost = engine.classify(OperationalError(2013, "lost to 10.0.0.9"), None, 5.0)
    assert lost.code == "mysql_connection_failed" and "10.0.0.9" not in str(lost)


def test_health_names_broad_grants_and_a_reader_is_read_only() -> None:
    assert health_details(("reader@%", "USAGE", 0, 0)) == {
        "role": "reader@%",
        "read_only": True,
        "warnings": (),
    }
    writer = health_details(("writer@%", "USAGE", 0, 2))
    assert writer["read_only"] is False and writer["warnings"]
    assert health_details(("root@%", "SUPER,INSERT", 0, 0))["read_only"] is False


def test_without_its_driver_the_type_is_known_but_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = registry_module.find_spec
    monkeypatch.setattr(
        registry_module,
        "find_spec",
        lambda name, *rest: None if name == "aiomysql" else real(name, *rest),
    )
    registry = SourceTypeRegistry()
    assert registry.get("mysql") is None
    assert "mysql" in registry.unavailable()
    reason = registry.unavailable_reason("mysql")
    assert reason is not None and "daita-agents[mysql]" in reason


# --- The shared read backend, with a fake engine -----------------------------


class _Store:
    def __init__(self, registration: SourceRegistration, scope: SourceReadScope):
        self.registration, self.scope = registration, scope

    async def register_source(self, registration: SourceRegistration) -> Any: ...

    async def load_source(self, agent_id: str, source_id: str) -> Any:
        return self.registration

    async def list_sources(self, agent_id: str) -> Any:
        return (self.registration,)

    async def detach_source(
        self, agent_id: str, source_id: str, detached_at: datetime
    ) -> Any: ...

    async def load_source_read_scope(self, agent_id: str, source_id: str) -> Any:
        return self.scope


class _Engine(MySQLEngine):
    def __init__(self, rows: int, failure: Exception | None = None) -> None:
        self.rows, self.failure, self.opened = rows, failure, 0

    @asynccontextmanager
    async def session(self, *args: Any) -> AsyncIterator[Any]:
        self.opened += 1
        engine = self

        class _Session:
            async def read(self, sql: str, parameters: Any) -> Any:
                if engine.failure is not None:
                    raise engine.failure

                async def rows() -> AsyncIterator[tuple[object, ...]]:
                    for index in range(engine.rows):
                        yield (index, "x" * 10)

                return ("id", "name"), rows()

        yield _Session()


def _backend(engine: _Engine, mode: SourceReadMode = SourceReadMode.ALL) -> Any:
    registration = SourceRegistration.build(
        agent_id="agent",
        adapter_id="mysql",
        native_identity="mysql:test",
        display_name="Shop",
        configuration={"schemas": ("shop",)},
        attached_at=datetime(2026, 12, 1, tzinfo=UTC),
    )
    scope = SourceReadScope("agent", registration.id, mode)
    return registration, RelationalReadBackend(
        engine, _Store(registration, scope), EnvironmentSecretProvider()
    )


def _read(registration: SourceRegistration) -> CheckedRead:
    result = validate_read(
        "SELECT id, name FROM orders",
        dialect=MYSQL,
        source_id=registration.id,
        schemas=("shop",),
    )
    return CheckedRead(
        canonical_sql="SELECT id, name FROM orders",
        sql_fingerprint="sha256:" + "0" * 64,
        resource_ids=result.resource_ids,
        resource_names=result.resource_names,
    )


async def test_a_read_is_cut_at_its_bounds_and_out_of_scope_reads_never_connect() -> (
    None
):
    engine = _Engine(rows=50)
    registration, backend = _backend(engine)
    arguments = {"agent_id": "agent", "source_id": registration.id}
    whole = await backend.execute_read(
        **arguments, read=_read(registration), max_rows=100, max_bytes=65_536
    )
    assert len(whole.projection.rows) == 50 and not whole.projection.truncated
    cut = await backend.execute_read(
        **arguments, read=_read(registration), max_rows=5, max_bytes=65_536
    )
    assert cut.projection.truncated and len(cut.projection.rows) <= 5

    closed_engine = _Engine(rows=1)
    registration, closed = _backend(closed_engine, SourceReadMode.NONE)
    with pytest.raises(RelationalQueryError):
        await closed.execute_read(
            agent_id="agent",
            source_id=registration.id,
            read=_read(registration),
            max_rows=10,
            max_bytes=65_536,
        )
    assert closed_engine.opened == 0


async def test_a_driver_failure_reaches_the_caller_as_its_category() -> None:
    from pymysql.err import OperationalError

    registration, backend = _backend(
        _Engine(rows=0, failure=OperationalError(1142, "denied to 'r'@'10.1.1.1'"))
    )
    with pytest.raises(RelationalQueryError) as raised:
        await backend.execute_read(
            agent_id="agent",
            source_id=registration.id,
            read=_read(registration),
            max_rows=10,
            max_bytes=65_536,
        )
    assert raised.value.code == "not_permitted"
    assert raised.value.__context__ is None


@pytest.mark.parametrize(
    ("addresses", "code"),
    [
        (
            [(2, 1, 6, "", ("93.184.216.34", 3306)), (2, 1, 6, "", ("10.0.0.5", 3306))],
            "mysql_network_disallowed",
        ),
        ([], "mysql_host_resolution_failed"),
        ([(2, 1, 6, "", ("93.184.216.34", 3306))], "mysql_connect_failed"),
    ],
)
async def test_a_public_only_source_connects_only_to_a_public_host(
    monkeypatch: pytest.MonkeyPatch, addresses: list[Any], code: str
) -> None:
    from daita.sources.types.mysql import mysql

    opened: list[str] = []

    class _Connection:
        def __init__(self, **kwargs: Any) -> None:
            self.host = kwargs["host"]

        async def _connect(self) -> None:
            opened.append(self.host)
            raise OSError("refused")

        def close(self) -> None:
            pass

    monkeypatch.setattr(mysql, "_connection_class", lambda: _Connection)
    monkeypatch.setattr(
        "daita.sources.network.socket.getaddrinfo", lambda *_a, **_k: addresses
    )
    source = MySQLSource(
        host="db.example.test",
        database="shop",
        username="reader",
        public_network_only=True,
    )
    registration = SourceRegistration.build(
        agent_id="agent",
        adapter_id="mysql",
        native_identity="mysql:test",
        display_name="Shop",
        configuration=source.configuration(),
        attached_at=datetime(2026, 12, 1, tzinfo=UTC),
    )
    rebuilt = mysql_source_from_registration(
        registration, secret_provider=EnvironmentSecretProvider()
    )
    assert rebuilt.public_network_only
    with pytest.raises(mysql.MySQLSourceError) as raised:
        await mysql.connect(
            rebuilt.configuration(), EnvironmentSecretProvider(), source_id="s"
        )
    assert raised.value.code == code
    # Only a host resolving wholly to public addresses is dialled, by its name.
    assert opened == (["db.example.test"] if code == "mysql_connect_failed" else [])


async def test_a_read_stops_at_the_run_deadline() -> None:
    import asyncio

    class _Hanging(_Engine):
        @asynccontextmanager
        async def session(self, *args: Any) -> AsyncIterator[Any]:
            class _Session:
                async def read(self, sql: str, parameters: Any) -> Any:
                    await asyncio.Event().wait()

            yield _Session()

    registration, backend = _backend(_Hanging(rows=0))
    backend = RelationalReadBackend(
        _Hanging(rows=0),
        backend._sources,
        EnvironmentSecretProvider(),
        statement_timeout_seconds=120.0,
        deadline_reader=lambda: asyncio.get_running_loop().time(),
    )
    # A generous guard: the read's own limit is 120 s, the run's has passed.
    async with asyncio.timeout(60):
        with pytest.raises(RelationalQueryError) as raised:
            await backend.execute_read(
                agent_id="agent",
                source_id=registration.id,
                read=_read(registration),
                max_rows=10,
                max_bytes=65_536,
            )
    assert raised.value.code == "mysql_query_timeout"


async def test_a_read_with_no_time_of_its_own_uses_the_configured_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daita import AgentConfig, HostCapacityLimits, MySQLReadLimits
    from daita.sources.registry import SourceBackendContext, SourceOperation

    used: list[float] = []

    @asynccontextmanager
    async def session(self: Any, registration: Any, secrets: Any, timeout: float):
        used.append(timeout)
        async with _Engine(rows=1).session() as opened:
            yield opened

    monkeypatch.setattr(MySQLEngine, "session", session)
    source_type = SourceTypeRegistry().require("mysql")
    config = AgentConfig(mysql_reads=MySQLReadLimits(statement_timeout_seconds=30))
    assert source_type.limits is not None
    registration, scoped = _backend(_Engine(rows=1))
    reads = source_type.create_backends(
        SourceBackendContext(
            store=scoped._sources,
            catalog=None,  # type: ignore[arg-type]
            secret_provider=EnvironmentSecretProvider(),
            clock=lambda: datetime.now(UTC),
            host_capacity=HostCapacityLimits(),
            read_limits=source_type.limits(config),
            deadline_reader=lambda: None,
            observer=None,
        )
    )[SourceOperation.SQL_READ]
    assert isinstance(reads, RelationalReadBackend)
    await reads.execute_read(
        agent_id="agent",
        source_id=registration.id,
        read=_read(registration),
        max_rows=10,
        max_bytes=65_536,
    )
    assert used == [30.0]
    with pytest.raises(ValueError):
        MySQLReadLimits(statement_timeout_seconds=0)
    with pytest.raises(ValueError):
        MySQLReadLimits(statement_timeout_seconds=61)


async def test_no_tables_need_no_column_or_index_lookup() -> None:
    """A table with no foreign keys asks for no related tables' keys."""

    class _Unused:
        def cursor(self) -> Any:
            raise AssertionError("nothing to look up")

    assert await table_columns(_Unused(), []) == {}
    assert await table_indexes(_Unused(), []) == {}
