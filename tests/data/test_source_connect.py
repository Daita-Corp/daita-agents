"""The agent reaches an API a person names: api_fetch, or source_connect with a key."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

import pytest

from daita import (
    Agent,
    ApprovalDecision,
    ApprovalRequest,
    HttpSource,
    LocalWorkspace,
    SecretApproval,
)
from daita.llm.models import (
    FinishReason,
    MessageRole,
    ModelProfile,
    ModelResponse,
    ToolCall,
    ToolResultBlock,
)
from daita.llm.providers.mock import MockModelProvider
from daita.loop.models import LoopExitKind, RunOrigin
from tests.support.mcp import MemoryKeychain
from tests.support.toolbox_model import ToolboxAwareMockModelProvider

pytestmark = pytest.mark.integration

_KEY = "dummyconnectkey1111111111111111"


@pytest.fixture
def api() -> Iterator[tuple[str, list[str | None]]]:
    seen: list[str | None] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            del args

        def do_GET(self) -> None:
            seen.append(self.headers.get("X-Api-Key"))
            if self.path.endswith("/moved"):
                self.send_response(302)
                self.send_header("Location", "https://elsewhere.example/data")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = json.dumps({"results": [{"amount": 5}, {"amount": 7}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/api", seen
    finally:
        server.shutdown()
        server.server_close()


def _call(call_id: str, name: str, arguments: Mapping[str, object]) -> ModelResponse:
    return ModelResponse(
        finish_reason=FinishReason.TOOL_CALLS,
        tool_calls=(ToolCall(id=call_id, name=name, arguments=dict(arguments)),),
    )


def _stop(text: str) -> ModelResponse:
    return ModelResponse(finish_reason=FinishReason.STOP, text=text)


async def _agent(
    tmp_path: Path,
    provider: ToolboxAwareMockModelProvider | MockModelProvider,
    keychain: MemoryKeychain,
    answer: Any,
) -> Agent:
    # The real layout: the agent home lives under ~/.daita, a restricted name.
    state = tmp_path / ".daita" / "agents" / "connect"
    work = tmp_path / "work"
    work.mkdir()
    return await Agent.create(
        "connect",
        root=state,
        workspace=LocalWorkspace(work),
        keychain=keychain,
        model=provider,
        model_profile=ModelProfile(
            id=provider.provider_id,
            context_window_tokens=128_000,
            max_output_tokens=2_000,
            supports_tools=True,
        ),
        approval_handler=answer,
    )


async def _blocks(agent: Agent, run_id: str) -> dict[str, ToolResultBlock]:
    transcript = await agent.transcript(run_id)
    return {
        block.call_id: block
        for message in transcript.messages
        if message.role is MessageRole.TOOL
        for block in message.content
        if isinstance(block, ToolResultBlock)
    }


_CONNECT: dict[str, Any] = {
    "type": "http",
    "name": "Spend API",
    "settings": {"auth": "header", "auth_name": "X-Api-Key"},
}


async def test_one_request_connects_the_api_and_continues_with_it(
    tmp_path: Path, api: tuple[str, list[str | None]]
) -> None:
    base, seen = api
    asked: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> SecretApproval:
        asked.append(request)
        return SecretApproval(_KEY)

    provider = ToolboxAwareMockModelProvider((), provider_id="mock:connect")
    keychain = MemoryKeychain()
    agent = await _agent(tmp_path, provider, keychain, approve)
    try:
        connect = {**_CONNECT, "settings": {**_CONNECT["settings"], "url": base}}
        provider.replace_script(
            (
                _call("c", "source_connect", connect),
                _stop("Connected the Spend API."),
                _call(
                    "f",
                    "api_fetch",
                    {"source_id": "Spend API", "path": "/awards"},
                ),
                _stop("The awards total 12."),
            )
        )
        request_text = f"Use {base} with my key and total the awards."
        result = await agent.run(request_text)
        assert result.kind is LoopExitKind.COMPLETED, result.reason
        assert result.final_text == "The awards total 12."

        # The card asked for the key by name and showed exactly the declaration.
        (request,) = asked
        assert request.secret_label == "API key for Spend API"
        review: dict[str, Any] = request.arguments.to_dict()
        assert review["connect"] == "HTTP API"
        assert review["settings"]["url"] == base
        assert _KEY not in repr(request)

        # The key went to the keychain, and the API, never to the model.
        (source,) = [item for item in await agent.list_sources() if item.active]
        reference = str(source.configuration["credential_ref"])
        assert keychain.values[reference] == _KEY
        assert seen == [_KEY]
        runs = await agent.conversation_runs(result.conversation_id)
        assert len(runs) == 2
        # The follow-up run carries the person's own words, nothing written for them.
        assert [run.transcript.run.message for run in runs] == [request_text] * 2
        for run in runs:
            assert _KEY not in repr(run.transcript)
        first = await _blocks(agent, runs[0].result.run_id)  # type: ignore[union-attr]
        assert not first["c"].is_error
        follow_up = await _blocks(agent, result.run_id)
        assert not follow_up["f"].is_error

        # Detaching removes the key the card stored.
        await agent.detach(source.id)
        assert reference not in keychain.values
    finally:
        await agent.close()


async def test_approval_without_the_key_connects_nothing(
    tmp_path: Path, api: tuple[str, list[str | None]]
) -> None:
    base, _ = api

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        del request
        return ApprovalDecision.APPROVE

    provider = ToolboxAwareMockModelProvider((), provider_id="mock:connect")
    keychain = MemoryKeychain()
    agent = await _agent(tmp_path, provider, keychain, approve)
    try:
        connect = {**_CONNECT, "settings": {**_CONNECT["settings"], "url": base}}
        provider.replace_script((_call("c", "source_connect", connect), _stop("ok")))
        result = await agent.run("Connect it.")
        block = (await _blocks(agent, result.run_id))["c"]
        assert block.is_error
        assert "approval_secret_missing" in repr(block.output)
        assert not [item for item in await agent.list_sources() if item.active]
        assert not keychain.values
    finally:
        await agent.close()


async def test_a_key_in_the_arguments_is_refused_before_any_card(
    tmp_path: Path, api: tuple[str, list[str | None]]
) -> None:
    base, _ = api
    asked: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        return ApprovalDecision.APPROVE

    provider = ToolboxAwareMockModelProvider((), provider_id="mock:connect")
    agent = await _agent(tmp_path, provider, MemoryKeychain(), approve)
    try:
        leaked = {
            **_CONNECT,
            "settings": {**_CONNECT["settings"], "url": base, "auth_name": _KEY},
        }
        provider.replace_script((_call("c", "source_connect", leaked), _stop("ok")))
        result = await agent.run("Connect it.")
        block = (await _blocks(agent, result.run_id))["c"]
        assert block.is_error and "source_secret_in_settings" in repr(block.output)
        assert not asked
    finally:
        await agent.close()


async def test_environment_variable_key_needs_no_secret_on_the_card(
    tmp_path: Path,
    api: tuple[str, list[str | None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base, seen = api
    monkeypatch.setenv("SPEND_API_KEY", _KEY)
    asked: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        return ApprovalDecision.APPROVE

    provider = ToolboxAwareMockModelProvider((), provider_id="mock:connect")
    keychain = MemoryKeychain()
    agent = await _agent(tmp_path, provider, keychain, approve)
    try:
        connect = {
            **_CONNECT,
            "settings": {**_CONNECT["settings"], "url": base},
            "credential_env": "SPEND_API_KEY",
        }
        provider.replace_script(
            (
                _call("c", "source_connect", connect),
                _stop("Connected."),
                # The name the model sees for the source argument.
                _call("f", "api_fetch", {"source": "Spend API", "path": "/x"}),
                _stop("done"),
            )
        )
        result = await agent.run("Use the key in SPEND_API_KEY.")
        assert result.final_text == "done"
        (request,) = asked
        assert request.secret_label is None
        fetched = (await _blocks(agent, result.run_id))["f"]
        assert not fetched.is_error, fetched.output
        (source,) = [item for item in await agent.list_sources() if item.active]
        assert source.configuration["credential_ref"] == "env:SPEND_API_KEY"
        assert seen == [_KEY]
        assert not keychain.values
    finally:
        await agent.close()


async def test_a_plain_request_reaches_the_tools_without_searching(
    tmp_path: Path, api: tuple[str, list[str | None]]
) -> None:
    # A plain mock loads nothing on its own: this is what a real model is shown.
    provider = MockModelProvider(
        (_stop("one"), _stop("two")), provider_id="mock:connect"
    )
    agent = await _agent(tmp_path, provider, MemoryKeychain(), None)
    try:
        await agent.run("Pull the awards from the spending site and total them.")
        await agent.attach(HttpSource(api[0], name="Spend API"))
        await agent.run("Pull the awards again.")
    finally:
        await agent.close()
    before, after = provider.requests

    def prompt(request: Any) -> str:
        return "\n".join(
            getattr(block, "text", "")
            for message in request.messages
            for block in message.content
        )

    # A keyless URL is one pinned tool away; connecting a keyed API is named.
    assert "api_fetch" in {tool.name for tool in before.tools}
    assert "call api_fetch" in prompt(before)
    assert "toolbox_load source_connect" in prompt(before)
    assert "do not guess paths" in prompt(before)
    assert "source_connect" not in {tool.name for tool in before.tools}
    # Once an API is attached, the same tool also takes its source_id.
    schema = next(tool for tool in after.tools if tool.name == "api_fetch").input_schema
    assert "source" in cast(Mapping[str, object], schema["properties"])


async def test_a_url_path_is_not_mistaken_for_a_key(
    tmp_path: Path, api: tuple[str, list[str | None]]
) -> None:
    asked: list[ApprovalRequest] = []

    async def deny(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        return ApprovalDecision.DENY

    provider = ToolboxAwareMockModelProvider((), provider_id="mock:connect")
    agent = await _agent(tmp_path, provider, MemoryKeychain(), deny)
    try:
        connect = {
            **_CONNECT,
            "settings": {
                **_CONNECT["settings"],
                "url": f"{api[0]}/v2/references/toptier_agencies",
            },
        }
        provider.replace_script((_call("c", "source_connect", connect), _stop("ok")))
        await agent.run("Connect it.")
        assert len(asked) == 1
    finally:
        await agent.close()


async def test_api_fetch_reads_a_keyless_url_in_the_same_run(
    tmp_path: Path, api: tuple[str, list[str | None]]
) -> None:
    base, seen = api
    asked: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        return ApprovalDecision.APPROVE

    provider = MockModelProvider(
        (
            _call("a", "api_fetch", {"url": f"{base}/awards?page=1"}),
            _call("b", "api_fetch", {"url": f"{base}/awards?page=2", "offset": 0}),
            _stop("The awards total 24."),
        ),
        provider_id="mock:connect",
    )
    agent = await _agent(tmp_path, provider, MemoryKeychain(), approve)
    try:
        result = await agent.run(f"Total the awards at {base}/awards.")
        assert result.final_text == "The awards total 24."
        # One card for the host covers the second page.
        (card,) = asked
        assert card.tool_name == "api_fetch"
        assert card.arguments.to_dict()["host"] == "127.0.0.1"
        assert len(seen) == 2
        blocks = await _blocks(agent, result.run_id)
        for call_id in ("a", "b"):
            data = cast(Any, blocks[call_id].output)["data"]
            assert json.loads(data["body"])["results"][1]["amount"] == 7
        # Nothing was attached, and there was no follow-up run.
        sources = await agent.list_sources()
        assert not [item for item in sources if item.adapter_id == "http"]
        assert len(await agent.conversation_runs(result.conversation_id)) == 1
    finally:
        await agent.close()


async def test_keyless_fetch_refuses_keys_and_other_hosts_before_reaching_them(
    tmp_path: Path, api: tuple[str, list[str | None]]
) -> None:
    base, seen = api
    asked: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        return ApprovalDecision.APPROVE

    provider = MockModelProvider(
        (
            _call("k", "api_fetch", {"url": f"{base}/awards?api_key={_KEY}"}),
            _call("r", "api_fetch", {"url": f"{base}/moved"}),
            _stop("ok"),
        ),
        provider_id="mock:connect",
    )
    agent = await _agent(tmp_path, provider, MemoryKeychain(), approve)
    try:
        result = await agent.run("Read it.")
        blocks = await _blocks(agent, result.run_id)
        assert "url_secret_in_query" in repr(blocks["k"].output)
        # The redirect left the approved host, so it was not followed.
        assert "fetch_redirect_not_allowed" in repr(blocks["r"].output)
        assert len(asked) == 1 and len(seen) == 1
    finally:
        await agent.close()


def test_machine_runs_never_see_the_tool() -> None:
    from daita.domains.source_connect import SOURCE_CONNECT_DOMAIN_OWNER_ID
    from daita.hosting.embedded import machine_run_excluded_owners

    for origin in (RunOrigin.SCHEDULED_ROUTINE, RunOrigin.JOB, RunOrigin.JOB_SUBRUN):
        assert SOURCE_CONNECT_DOMAIN_OWNER_ID in machine_run_excluded_owners(origin)


async def test_keyless_fetch_reads_html_as_text_in_pages_of_16_kib() -> None:
    import httpx

    from daita.sources.types.http.http import URL_FETCH_MAX_BYTES, fetch_url_text

    rows = "".join(f"<tr><td>/api/v2/item/{n}/</td></tr>" for n in range(2_000))
    page = (
        "<html><head><title>Docs</title><style>p { color: red }</style>"
        "<script>var hidden = 1;</script></head><body><h1>Endpoints</h1>"
        f"<table>{rows}</table></body></html>"
    )

    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=page, headers={"Content-Type": "text/html"})

    transport = httpx.MockTransport(answer)
    url = "https://docs.example.com/endpoints/"
    first = await fetch_url_text(url, transport=transport)
    body = cast(str, first["body"])
    assert body.startswith("Docs\nEndpoints\n/api/v2/item/0/")
    assert "<" not in body and "hidden" not in body and "color" not in body
    assert len(body.encode()) <= URL_FETCH_MAX_BYTES
    assert first["truncated"] is True
    # The next page starts where the first stopped, until the text runs out.
    seen = body
    result = first
    while result["truncated"]:
        result = await fetch_url_text(
            url, offset=cast(int, result["next_offset"]), transport=transport
        )
        seen += cast(str, result["body"])
    assert result["next_offset"] is None
    assert "/api/v2/item/1999/" in seen
