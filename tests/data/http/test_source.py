"""HTTP API sources fetch declared endpoints into a folder and read them there."""

from __future__ import annotations

import io
import json
import threading
import zipfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

import pytest

from daita import Agent, HttpAuth, HttpSource
from daita._json import FrozenJsonObject, canonical_json, thaw_json
from daita.catalog.models import ResourceKind
from daita.host.codec import decode, encode
from daita.hosting.errors import AgentHomeError
from daita.llm.models import (
    FinishReason,
    MessageRole,
    ModelProfile,
    ModelResponse,
    ModelSensitivity,
    ToolCall,
    ToolResultBlock,
)
from daita.security import EmptySecretProvider, SecretReference
from daita.sources.registry import SourceOperation, SourceTypeRegistry
from daita.sources.types.http.http import (
    FetchRequest,
    HttpFetchBackend,
    HttpFetchError,
    HttpFetchLimits,
    http_source_from_registration,
)
from tests.support.mcp import MemoryKeychain
from tests.support.source_contract import assert_source_type_contract
from tests.support.toolbox_model import ToolboxAwareMockModelProvider
from tests.support.workspace import workspace_for

pytestmark = pytest.mark.integration

_KEY = "s3cret-token-value"


class _Secrets:
    """Resolves the one test credential, as a keychain would."""

    async def resolve(self, reference: SecretReference) -> str:
        assert reference == SecretReference.keychain("spend-api")
        return _KEY


@dataclass
class _Api:
    port: int
    seen: list[dict[str, Any]] = field(default_factory=list)

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}/api"


def _zip_bytes() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("export/awards.csv", "award_id,amount\nA1,100\nA2,250\n")
        archive.writestr("export/readme.txt", "not data")
        archive.writestr("../escape.csv", "x\n1\n")
    return buffer.getvalue()


@pytest.fixture
def api() -> Iterator[_Api]:
    holder: dict[str, _Api] = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            del args

        def _record(self, body: bytes | None) -> None:
            holder["api"].seen.append(
                {
                    "method": self.command,
                    "path": self.path,
                    "key": self.headers.get("X-Api-Key"),
                    "body": None if body is None else json.loads(body),
                }
            )

        def _send(self, status: int, kind: str, body: bytes, **headers: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            self._record(None)
            if self.path.startswith("/api/awards"):
                page = 2 if "page=2" in self.path else 1
                rows = [{"award_id": f"A{page}{i}", "amount": i * 10} for i in (1, 2)]
                body = {"results": rows, "page_metadata": {"page": page}}
                self._send(200, "application/json", json.dumps(body).encode())
            elif self.path == "/api/table.csv":
                self._send(200, "text/plain", b"a,b\n1,2\n")
            elif self.path == "/api/moved":
                port = holder["api"].port
                self._send(
                    302, "text/plain", b"", Location=f"http://localhost:{port}/f.zip"
                )
            elif self.path == "/api/escape":
                self._send(302, "text/plain", b"", Location="https://elsewhere.test/x")
            elif self.path == "/f.zip":
                self._send(200, "application/zip", _zip_bytes())
            elif self.path == "/api/page.html":
                self._send(200, "text/html", b"<html></html>")
            else:
                self._send(404, "text/plain", f"no such thing, key {_KEY}".encode())

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            self._record(self.rfile.read(length))
            body = {"status_url": f"{holder['api'].base}/awards?page=2"}
            self._send(200, "application/json", json.dumps(body).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    holder["api"] = _Api(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield holder["api"]
    finally:
        server.shutdown()
        server.server_close()


def _source(api: _Api, folder: Path | None, **overrides: Any) -> HttpSource:
    settings: dict[str, Any] = {
        "name": "Spend API",
        "credential": SecretReference.keychain("spend-api"),
        "auth": HttpAuth.HEADER,
        "auth_name": "X-Api-Key",
        "post_paths": ("/bulk",),
        "download_hosts": ("localhost",),
        **overrides,
    }
    return HttpSource(api.base, folder, **settings)


async def _agent(
    tmp_path: Path, provider: ToolboxAwareMockModelProvider | None = None
) -> Agent:
    state = tmp_path / "state"
    options: dict[str, Any] = {}
    if provider is not None:
        options = {
            "model": provider,
            "model_profile": ModelProfile(
                id=provider.provider_id,
                context_window_tokens=128_000,
                max_output_tokens=2_000,
                supports_tools=True,
            ),
        }
    return await Agent.create(
        "http-source",
        root=state,
        workspace=workspace_for(state),
        secret_provider=_Secrets(),
        **options,
    )


def _backend(agent: Agent) -> HttpFetchBackend:
    return cast(
        HttpFetchBackend,
        agent._embedded._source_backends[SourceOperation.FETCH]["http"],
    )


def _call(call_id: str, name: str, arguments: Mapping[str, object]) -> ModelResponse:
    return ModelResponse(
        finish_reason=FinishReason.TOOL_CALLS,
        tool_calls=(ToolCall(id=call_id, name=name, arguments=dict(arguments)),),
    )


def _plain(block: ToolResultBlock) -> dict[str, Any]:
    """The tool result as the model saw it, as plain JSON values."""

    return cast(
        dict[str, Any],
        json.loads(
            canonical_json(thaw_json(FrozenJsonObject.from_mapping(block.output)))
        ),
    )


def _data(block: ToolResultBlock) -> dict[str, Any]:
    return cast(dict[str, Any], _plain(block)["data"])


def _thawed(result: Any) -> dict[str, Any]:
    """A backend result's data as plain JSON values."""

    return cast(dict[str, Any], thaw_json(result.data))


async def _results(agent: Agent, run_id: str) -> dict[str, ToolResultBlock]:
    transcript = await agent.transcript(run_id)
    return {
        block.call_id: block
        for message in transcript.messages
        if message.role is MessageRole.TOOL
        for block in message.content
        if isinstance(block, ToolResultBlock)
    }


def test_registration_validates_hosts_auth_and_paths(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="https"):
        HttpSource("http://api.example.com", tmp_path)
    with pytest.raises(ValueError, match="credentials, query or fragment"):
        HttpSource("https://user:pw@api.example.com", tmp_path)
    with pytest.raises(ValueError, match="set together"):
        HttpSource("https://api.example.com", tmp_path, auth=HttpAuth.BEARER)
    with pytest.raises(ValueError, match="auth_name"):
        HttpSource(
            "https://api.example.com",
            tmp_path,
            credential=SecretReference.keychain("k"),
            auth=HttpAuth.HEADER,
        )
    with pytest.raises(ValueError, match="reserved"):
        HttpSource(
            "https://api.example.com",
            tmp_path,
            credential=SecretReference.keychain("k"),
            auth=HttpAuth.HEADER,
            auth_name="Cookie",
        )
    with pytest.raises(ValueError, match="invalid segment"):
        HttpSource("https://api.example.com", tmp_path, post_paths=("/a/../b",))
    for encoded in ("/a/%2e%2e/b", "/a/%2E./b", "/a%2fb"):
        with pytest.raises(ValueError, match="invalid segment"):
            HttpSource("https://api.example.com", tmp_path, post_paths=(encoded,))
    with pytest.raises(ValueError, match="absolute"):
        HttpSource("https://api.example.com", "relative/folder")
    source = HttpSource(
        "https://API.example.com/v2/",
        tmp_path,
        post_paths=("/search/", "/search/"),
        download_hosts=("Files.Example.com", "api.example.com"),
    )
    assert source.base_url == "https://api.example.com/v2"
    assert source.post_paths == ("/search/",)
    assert source.download_hosts == ("files.example.com",)


async def test_http_type_satisfies_the_source_contract(
    tmp_path: Path, api: _Api
) -> None:
    folder = tmp_path / "downloads"
    folder.mkdir()
    (folder / "awards.csv").write_text("award_id,amount\nA1,10\n", encoding="utf-8")
    agent = await _agent(tmp_path)
    try:
        await assert_source_type_contract(
            SourceTypeRegistry().require("http"),
            _source(api, folder),
            secret_provider=EmptySecretProvider(),
            agent_home=agent.home,
        )
    finally:
        await agent.close()


async def test_registration_round_trips_without_the_secret(
    tmp_path: Path, api: _Api
) -> None:
    agent = await _agent(tmp_path)
    try:
        registration = await agent.attach(_source(api, tmp_path / "downloads"))
        assert registration.adapter_id == "http"
        assert registration.configuration["credential_ref"] == "keychain:spend-api"
        assert _KEY not in json.dumps(dict(registration.configuration), default=str)
        rebuilt = http_source_from_registration(registration)
        assert rebuilt == _source(api, tmp_path / "downloads")
        assert (tmp_path / "downloads").is_dir()
    finally:
        await agent.close()
    source = _source(api, tmp_path / "downloads")
    assert decode(encode(source)) == source


async def test_a_model_fetches_pages_and_queries_them_with_folder_tools(
    tmp_path: Path, api: _Api
) -> None:
    provider = ToolboxAwareMockModelProvider((), provider_id="mock:http")
    agent = await _agent(tmp_path, provider)
    try:
        # No folder: the agent keeps the responses in its own source-data folder.
        source = await agent.attach(_source(api, None))
        managed = Path(str(source.configuration["folder"]))
        assert managed.parent == (agent.home / "source-data").resolve()
        assert managed.is_dir()
        provider.replace_script(
            (
                _call(
                    "p1",
                    "api_fetch",
                    {
                        "source_id": source.id,
                        "path": "/awards",
                        "query": {"page": 1},
                        "records_path": "/results",
                    },
                ),
                _call(
                    "job",
                    "api_fetch",
                    {
                        "source_id": source.id,
                        "method": "POST",
                        "path": "/bulk",
                        "body": {"filters": {"agency": "021"}},
                    },
                ),
                _call(
                    "p2",
                    "api_fetch",
                    {
                        "source_id": source.id,
                        "url": f"{api.base}/awards?page=2",
                        "records_path": "/results",
                    },
                ),
                _call(
                    "q",
                    "data_query",
                    {
                        "source_id": source.id,
                        "path_pattern": "awards/*.ndjson",
                        "sql": "SELECT count(*) AS n, sum(amount) AS total FROM data",
                    },
                ),
                ModelResponse(finish_reason=FinishReason.STOP, text="done"),
            )
        )
        result = await agent.run("Pull both pages of awards and total them.")
        blocks = await _results(agent, result.run_id)
        assert not any(block.is_error for block in blocks.values()), {
            key: _plain(block) for key, block in blocks.items() if block.is_error
        }
        first = _data(blocks["p1"])
        assert first["status"] == 200
        assert first["json_shape"]["arrays"] == {"/results": 2}
        files = cast(list[Mapping[str, Any]], first["files"])
        assert files[0]["format"] == "ndjson" and files[0]["records"] == 2
        assert files[1]["format"] == "json"
        assert blocks["p1"].sensitivity is ModelSensitivity.INTERNAL
        assert _data(blocks["q"])["rows"] == [{"n": 4, "total": 60}]
        assert [item["key"] for item in api.seen] == [_KEY] * 3
        assert api.seen[1]["body"] == {"filters": {"agency": "021"}}
        receipt = json.loads((managed / str(first["receipt_path"])).read_text())
        assert receipt["response_sha256"] == first["response_sha256"]
        transcript = json.dumps([_plain(block) for block in blocks.values()])
        assert _KEY not in transcript
        await agent.refresh_source(source.id)
        files_in_catalog = {
            item.native_identity
            for item in await agent.list_catalog_resources(source_id=source.id)
            if item.kind is ResourceKind.FILE
        }
        assert str(files[0]["path"]) in files_in_catalog
        assert not any(path.endswith(".fetch") for path in files_in_catalog)
        await agent.detach(source.id)
        assert not managed.exists()
    finally:
        await agent.close()


async def test_requests_outside_the_declaration_are_refused_before_sending(
    tmp_path: Path, api: _Api
) -> None:
    provider = ToolboxAwareMockModelProvider((), provider_id="mock:http")
    agent = await _agent(tmp_path, provider)
    try:
        source = await agent.attach(_source(api, tmp_path / "downloads"))
        provider.replace_script(
            (
                _call(
                    "post",
                    "api_fetch",
                    {"source_id": source.id, "method": "POST", "path": "/awards"},
                ),
                _call(
                    "host",
                    "api_fetch",
                    {"source_id": source.id, "url": "https://evil.test/steal"},
                ),
                _call(
                    "base",
                    "api_fetch",
                    {
                        "source_id": source.id,
                        "url": f"http://127.0.0.1:{api.port}/f.zip",
                    },
                ),
                _call(
                    "both",
                    "api_fetch",
                    {"source_id": source.id, "path": "/a", "url": api.base},
                ),
                _call(
                    "key",
                    "api_fetch",
                    {"source_id": source.id, "path": "/awards", "query": {"q": 1}},
                ),
                ModelResponse(finish_reason=FinishReason.STOP, text="done"),
            )
        )
        result = await agent.run("try things")
        blocks = await _results(agent, result.run_id)
        refused = {
            "post": "post_not_declared",
            "host": "fetch_url_not_allowed",
            "base": "fetch_url_not_allowed",
            "both": "fetch_target_invalid",
        }
        for call_id, code in refused.items():
            assert blocks[call_id].is_error, call_id
            assert code in json.dumps(_plain(blocks[call_id])), _plain(blocks[call_id])
        assert not blocks["key"].is_error
        assert [item["path"] for item in api.seen] == ["/api/awards?q=1"]
    finally:
        await agent.close()


async def test_outbound_sensitivity_ceiling_blocks_the_request(
    tmp_path: Path, api: _Api
) -> None:
    provider = ToolboxAwareMockModelProvider((), provider_id="mock:http")
    agent = await _agent(tmp_path, provider)
    try:
        source = await agent.attach(
            _source(
                api,
                tmp_path / "downloads",
                sensitivity=ModelSensitivity.CONFIDENTIAL,
                maximum_outbound_sensitivity=ModelSensitivity.PUBLIC,
            )
        )
        provider.replace_script(
            (
                _call("one", "api_fetch", {"source_id": source.id, "path": "/awards"}),
                _call("two", "api_fetch", {"source_id": source.id, "path": "/awards"}),
                ModelResponse(finish_reason=FinishReason.STOP, text="done"),
            )
        )
        result = await agent.run("fetch twice")
        blocks = await _results(agent, result.run_id)
        # Once the conversation holds the confidential response, nothing more
        # may be sent to an API cleared only for public data.
        assert blocks["two"].is_error
        assert "fetch_outbound_sensitivity_exceeded" in json.dumps(
            _plain(blocks["two"])
        )
        assert len(api.seen) <= 1
    finally:
        await agent.close()


async def test_redirects_downloads_zips_and_errors(tmp_path: Path, api: _Api) -> None:
    agent = await _agent(tmp_path)
    try:
        source = await agent.attach(_source(api, tmp_path / "downloads"))
        backend = _backend(agent)

        def request(**values: Any) -> FetchRequest:
            return FetchRequest(
                agent_id=agent.id, run_id="run", source_id=source.id, **values
            )

        moved = _thawed(await backend.fetch(request(path="/moved")))
        paths = {item["path"]: item for item in moved["files"]}
        assert any(path.endswith(".zip") for path in paths)
        extracted = [item for item in paths.values() if item["format"] == "csv"]
        assert len(extracted) == 2
        assert all(not str(item["path"]).startswith("..") for item in extracted)
        assert api.seen[-1]["path"] == "/f.zip"
        # The download host never receives the credential.
        assert api.seen[-1]["key"] is None

        table = _thawed(
            await backend.fetch(request(path="/table.csv", save_as="tables/ab"))
        )
        assert table["files"][0]["path"] == "tables/ab.csv"
        with pytest.raises(HttpFetchError) as exists:
            await backend.fetch(request(path="/table.csv", save_as="tables/ab.csv"))
        assert exists.value.code == "file_exists"

        with pytest.raises(HttpFetchError) as escape:
            await backend.fetch(request(path="/escape"))
        assert escape.value.code == "fetch_url_not_allowed"

        with pytest.raises(HttpFetchError) as missing:
            await backend.fetch(request(path="/missing"))
        assert missing.value.code == "fetch_http_status"
        assert missing.value.details["status"] == 404
        assert _KEY not in str(missing.value.details["body_excerpt"])

        with pytest.raises(HttpFetchError) as html:
            await backend.fetch(request(path="/page.html"))
        assert html.value.code == "fetch_content_unsupported"

        with pytest.raises(HttpFetchError) as pointer:
            await backend.fetch(request(path="/awards", records_path="/nope"))
        assert pointer.value.code == "records_path_not_found"

        for bad in ("../x.csv", "/abs.csv", ".hidden.csv", "a/b/c/d/e.csv"):
            with pytest.raises(HttpFetchError) as invalid:
                await backend.fetch(request(path="/table.csv", save_as=bad))
            assert invalid.value.code == "save_as_invalid"
        leftovers = [
            item.name
            for item in (tmp_path / "downloads").iterdir()
            if item.name.startswith(".daita-fetch-")
        ]
        assert leftovers == []
    finally:
        await agent.close()


async def test_response_limit_stops_the_download(tmp_path: Path, api: _Api) -> None:
    agent = await _agent(tmp_path)
    try:
        source = await agent.attach(_source(api, tmp_path / "downloads"))
        backend = _backend(agent)
        backend._limits = HttpFetchLimits(max_response_bytes=16)
        with pytest.raises(HttpFetchError) as error:
            await backend.fetch(
                FetchRequest(
                    agent_id=agent.id, run_id="run", source_id=source.id, path="/awards"
                )
            )
        assert error.value.code == "fetch_response_too_large"
        assert not any((tmp_path / "downloads").iterdir())
    finally:
        await agent.close()


async def test_stored_api_key_belongs_to_the_source_and_leaves_with_it(
    tmp_path: Path, api: _Api
) -> None:
    keychain = MemoryKeychain()
    state = tmp_path / "state"
    agent = await Agent.create(
        "http-key", root=state, workspace=workspace_for(state), keychain=keychain
    )
    try:
        with pytest.raises(ValueError, match="does not take a stored credential"):
            await agent.store_source_credential("folder", "k")
        reference = await agent.store_source_credential("http", _KEY)
        assert reference.scheme == "keychain"
        assert keychain.values[reference.to_uri()] == _KEY
        with pytest.raises(ValueError, match="does not belong"):
            await agent.delete_source_credential(
                "http", SecretReference.keychain("someone-else")
            )
        source = await agent.attach(
            _source(api, tmp_path / "downloads", credential=reference)
        )
        assert source.configuration["credential_ref"] == reference.to_uri()
        assert _KEY not in repr(source.configuration)
        await agent.detach(source.id)
        assert reference.to_uri() in keychain.deleted
        assert reference.to_uri() not in keychain.values
    finally:
        await agent.close()


async def test_a_failed_folder_delete_still_removes_the_stored_api_key(
    tmp_path: Path, api: _Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    keychain = MemoryKeychain()
    state = tmp_path / "state"
    agent = await Agent.create(
        "http-key", root=state, workspace=workspace_for(state), keychain=keychain
    )
    try:
        reference = await agent.store_source_credential("http", _KEY)
        # No folder given: Daita manages the source's data folder.
        source = await agent.attach(_source(api, None, credential=reference))

        def refuse(*_args: object, **_kwargs: object) -> None:
            raise PermissionError("folder is locked")

        with monkeypatch.context() as patch:
            patch.setattr("daita.hosting.embedded.shutil.rmtree", refuse)
            with pytest.raises(AgentHomeError, match="saved data"):
                await agent.detach(source.id)
        assert reference.to_uri() not in keychain.values
    finally:
        await agent.close()


async def test_an_environment_variable_key_reaches_the_api(
    tmp_path: Path, api: _Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SPEND_API_KEY", _KEY)
    state = tmp_path / "state"
    agent = await Agent.create(
        "http-env",
        root=state,
        workspace=workspace_for(state),
        keychain=MemoryKeychain(),
    )
    try:
        source = await agent.attach(
            _source(api, None, credential=SecretReference.environment("SPEND_API_KEY"))
        )
        result = await _backend(agent).fetch(
            FetchRequest(
                agent_id=agent.id,
                run_id="run-env",
                source_id=source.id,
                path="/awards",
            )
        )
        assert _thawed(result)["status"] == 200
        assert [item["key"] for item in api.seen] == [_KEY]
    finally:
        await agent.close()
