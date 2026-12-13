"""Authorized live-model coverage for reaching an API a person names.

"Use this API with my key and total it": the model declares the API with
``source_connect``, the approval card takes the key privately, the request
continues in a follow-up run that fetches and totals the data, and the key never
reaches the model. A keyless API named in plain words is read with ``api_fetch``
in the same run. Declaration checks, secret handling and the hand-off are
deterministic contracts in ``tests/data/test_source_connect.py``.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from daita import Agent, ApprovalDecision, ApprovalRequest, LoopLimits, SecretApproval
from daita.loop.models import LoopExitKind
from tests.support import mysql_live
from tests.support.live_billing import cost_cap, live_provider
from tests.support.mcp import MemoryKeychain
from tests.support.workspace import workspace_for

_AUTHORIZATION = "DAITA_RUN_LIVE_SOURCE_CONNECT"
_MODEL_ID = "DAITA_SOURCE_CONNECT_LIVE_MODEL_ID"
_MODEL_KEY = "DAITA_SOURCE_CONNECT_LIVE_LLM_API_KEY"
_MAX_COST = "DAITA_SOURCE_CONNECT_LIVE_MAX_COST_USD"
_DEFAULT_MODEL_ID = "openai:gpt-6.1-terra"

_KEY = "dummyliveconnectkey22222222222222"
# Page 1: 110 + 120; page 2: 210 + 220.
_TOTAL = "660"

pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.integration,
    pytest.mark.requires_llm,
    pytest.mark.skipif(
        os.environ.get(_AUTHORIZATION) != "1",
        reason=(
            f"set {_AUTHORIZATION}=1 only after explicitly authorizing one live "
            f"Agent.run interaction, capped by {_MAX_COST}"
        ),
    ),
]


@dataclass
class _Api:
    port: int
    keys: list[str | None] = field(default_factory=list)
    open: bool = False

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}/api"


@pytest.fixture
def api() -> Iterator[_Api]:
    holder: dict[str, _Api] = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            del args

        def _send(self, status: int, body: dict[str, object]) -> None:
            encoded = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            parts = urlsplit(self.path)
            holder["api"].keys.append(self.headers.get("X-Api-Key"))
            if not holder["api"].open and self.headers.get("X-Api-Key") != _KEY:
                self._send(401, {"detail": "missing or wrong X-Api-Key"})
                return
            if parts.path.rstrip("/") != "/api/awards":
                self._send(404, {"detail": "not found"})
                return
            page = int(parse_qs(parts.query).get("page", ["1"])[0])
            rows = (
                [
                    {"award_id": f"A{page}{index}", "amount": page * 100 + index * 10}
                    for index in (1, 2)
                ]
                if page in (1, 2)
                else []
            )
            self._send(
                200,
                {
                    "results": rows,
                    "page_metadata": {"page": page, "has_next": page == 1},
                },
            )

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    holder["api"] = _Api(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield holder["api"]
    finally:
        server.shutdown()
        server.server_close()


def _api_key() -> str:
    for name in (_MODEL_KEY, "OPENAI_API_KEY"):
        value = os.environ.get(name)
        if value is not None and value.strip():
            return value
    pytest.fail(f"{_MODEL_KEY} or OPENAI_API_KEY must be set under API billing")


def _cost_limit() -> Decimal:
    raw = os.environ.get(_MAX_COST, "0.15")
    try:
        value = Decimal(raw)
    except InvalidOperation:
        pytest.fail(f"{_MAX_COST} must be a finite positive decimal")
    if not value.is_finite() or value <= 0:
        pytest.fail(f"{_MAX_COST} must be a finite positive decimal")
    return value


async def test_live_model_connects_an_api_from_one_request_and_uses_it(
    tmp_path: Path, api: _Api
) -> None:
    asked: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision | SecretApproval:
        asked.append(request)
        if request.secret_label is None:
            return ApprovalDecision.DENY
        return SecretApproval(_KEY)

    profile, provider = live_provider(
        os.environ.get(_MODEL_ID, _DEFAULT_MODEL_ID),
        api_key=_api_key,
        max_output_tokens=1_536,
    )
    keychain = MemoryKeychain()
    state = tmp_path / "state"
    agent = await Agent.create(
        "live-source-connect",
        root=state,
        workspace=workspace_for(state),
        model=provider,
        model_profile=profile,
        keychain=keychain,
        approval_handler=approve,
        limits=LoopLimits(max_estimated_cost_usd=cost_cap(_cost_limit())),
    )
    try:
        result = await agent.run(
            f"Use the awards API at {api.base} with my API key; it goes in the "
            "X-Api-Key header. Its /awards endpoint returns records under "
            "`results` and is paged with a `page` query value. Fetch every page "
            "and tell me the total `amount`."
        )
        runs = await agent.conversation_runs(result.conversation_id)
        sources = [item for item in await agent.list_sources() if item.active]
    finally:
        try:
            await agent.close()
        finally:
            await provider.close()

    assert result.kind is LoopExitKind.COMPLETED, result.reason
    # One card, for the API, asking for the key; the arguments hold no key.
    connect_cards = [item for item in asked if item.tool_name == "source_connect"]
    assert len(connect_cards) == 1, [item.tool_name for item in asked]
    card: Any = connect_cards[0]
    assert card.secret_label is not None
    assert _KEY not in repr(card)
    assert card.arguments.to_dict()["settings"]["url"].startswith(api.base)
    # The request continued in a follow-up run that could use the new source.
    assert len(runs) >= 2
    (source,) = sources
    assert keychain.values[str(source.configuration["credential_ref"])] == _KEY
    assert api.keys and all(key == _KEY for key in api.keys)
    for run in runs:
        assert _KEY not in repr(run.transcript)
    assert result.final_text is not None
    assert _TOTAL in result.final_text.replace(",", "")


async def test_live_model_reaches_a_keyless_api_from_plain_words(
    tmp_path: Path, api: _Api
) -> None:
    """The wording names no tool or key; the model must still reach the API."""

    api.open = True
    asked: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        return ApprovalDecision.APPROVE

    profile, provider = live_provider(
        os.environ.get(_MODEL_ID, _DEFAULT_MODEL_ID),
        api_key=_api_key,
        max_output_tokens=1_536,
    )
    state = tmp_path / "state"
    agent = await Agent.create(
        "live-source-connect-open",
        root=state,
        workspace=workspace_for(state),
        model=provider,
        model_profile=profile,
        keychain=MemoryKeychain(),
        approval_handler=approve,
        limits=LoopLimits(max_estimated_cost_usd=cost_cap(_cost_limit())),
    )
    try:
        result = await agent.run(
            f"Pull the awards from {api.base}/awards (results are paged with "
            "?page=) and give me the total amount."
        )
        runs = await agent.conversation_runs(result.conversation_id)
        sources = [item for item in await agent.list_sources() if item.active]
    finally:
        try:
            await agent.close()
        finally:
            await provider.close()

    assert result.kind is LoopExitKind.COMPLETED, result.reason
    # Read with api_fetch in this run: one card for the host, however many
    # pages it reads, no key asked for, and no source connected.
    assert [item.tool_name for item in asked] == ["api_fetch"]
    card: Any = asked[0]
    assert card.secret_label is None
    assert card.arguments.to_dict()["host"] == "127.0.0.1"
    assert len(runs) == 1
    assert sources == []
    assert api.keys and all(key is None for key in api.keys)
    assert result.final_text is not None
    assert _TOTAL in result.final_text.replace(",", "")


_MYSQL_PASSWORD = "connect_reader_password_77"
# 125.50 + 74.25 + 300.00: the answer only a read can give.
_MYSQL_TOTAL = "499.75"


@pytest.fixture(params=sorted(mysql_live.SERVERS))
async def mysql_shop(request: pytest.FixtureRequest) -> Any:
    """A small database and a read-only account on one MySQL stand-in."""

    if not mysql_live.enabled():
        pytest.skip("set DAITA_RUN_MYSQL_FIXTURE=1 with the MySQL stand-ins")
    admin = await mysql_live.admin_connection(request.param)
    reset = (
        "DROP DATABASE IF EXISTS daita_connect",
        "DROP USER IF EXISTS 'daita_connect_reader'@'%'",
    )
    try:
        for statement in (
            *reset,
            "CREATE DATABASE daita_connect",
            "CREATE TABLE daita_connect.orders (id INT PRIMARY KEY, "
            "customer VARCHAR(64) NOT NULL, amount DECIMAL(10, 2) NOT NULL)",
            "INSERT INTO daita_connect.orders VALUES (1, 'Ada', 125.50), "
            "(2, 'Grace', 74.25), (3, 'Edsger', 300.00)",
            "CREATE USER 'daita_connect_reader'@'%' IDENTIFIED BY "
            f"'{_MYSQL_PASSWORD}'",
            "GRANT SELECT ON daita_connect.* TO 'daita_connect_reader'@'%'",
        ):
            await admin.execute(statement)
        yield mysql_live.server_port(request.param)
    finally:
        try:
            for statement in reset:
                await admin.execute(statement)
        finally:
            await admin.close()


async def test_live_model_connects_mysql_and_answers_from_a_read(
    tmp_path: Path, mysql_shop: int
) -> None:
    """The password goes on the card, never to the model; the answer is read."""

    asked: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision | SecretApproval:
        asked.append(request)
        if request.secret_label is not None:
            return SecretApproval(_MYSQL_PASSWORD)
        return ApprovalDecision.APPROVE

    profile, provider = live_provider(
        os.environ.get(_MODEL_ID, _DEFAULT_MODEL_ID),
        api_key=_api_key,
        max_output_tokens=1_536,
    )
    keychain = MemoryKeychain()
    state = tmp_path / "state"
    agent = await Agent.create(
        "live-source-connect-mysql",
        root=state,
        workspace=workspace_for(state),
        model=provider,
        model_profile=profile,
        keychain=keychain,
        approval_handler=approve,
        limits=LoopLimits(max_estimated_cost_usd=cost_cap(_cost_limit())),
    )
    try:
        result = await agent.run(
            f"Connect my MySQL database daita_connect on 127.0.0.1 port "
            f"{mysql_shop} as daita_connect_reader, without SSL; I'll give you "
            "the password when asked. What is the total amount of all orders?"
        )
        runs = await agent.conversation_runs(result.conversation_id)
        sources = [item for item in await agent.list_sources() if item.active]
    finally:
        try:
            await agent.close()
        finally:
            await provider.close()

    assert result.kind is LoopExitKind.COMPLETED, result.reason
    connect_cards = [item for item in asked if item.tool_name == "source_connect"]
    assert len(connect_cards) == 1, [item.tool_name for item in asked]
    card: Any = connect_cards[0]
    assert card.secret_label is not None
    assert _MYSQL_PASSWORD not in repr(card)
    assert card.arguments.to_dict()["connect"] == "MySQL"
    (source,) = sources
    assert source.adapter_id == "mysql"
    assert keychain.values[str(source.configuration["credential_ref"])] == (
        _MYSQL_PASSWORD
    )
    for run in runs:
        assert _MYSQL_PASSWORD not in repr(run.transcript)
    assert result.final_text is not None
    assert _MYSQL_TOTAL in result.final_text.replace(",", "")
