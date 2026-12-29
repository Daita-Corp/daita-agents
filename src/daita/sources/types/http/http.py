"""HTTP API sources: declared endpoints whose responses land in a local folder.

An HTTP source is a person-declared API (one base URL, optional credential,
optional read-style POST paths and download hosts). Its responses go to a
folder Daita manages inside the agent home (``source-data/<id>``), deleted when
the source is detached; a Python caller may name its own folder instead.
``api_fetch`` sends one bounded request and saves the response there as a data
file with a receipt beside it; everything after that is an ordinary folder
read. The folder is cataloged like an attached folder, so each fetched file is
a catalog resource whose revision follows its bytes.

The model never sees the credential or the request headers. Hosts, POST paths
and the credential come only from the stored registration; model arguments
choose a path under the base URL, query values and a JSON body.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import stat
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import Enum
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import (
    parse_qsl,
    unquote,
    urlencode,
    urljoin,
    urlsplit,
    urlunsplit,
)
from uuid import uuid4

from ...._json import FrozenJsonObject, canonical_json, json_child, json_pointer
from ....adapters.local_workspace import SOURCE_DATA_DIRECTORY
from ....errors import DaitaError
from ....llm.models import ModelSensitivity
from ....security import SecretProvider, SecretReference
from ....security.secrets import SecretResolutionError
from ....storage.sqlite_records import SourceReadMode
from ...models import SourceRegistration
from ...registry import (
    SourceConnectForm,
    SourceFieldKind,
    SourceFormField,
    SourceTestResult,
)
from ..folder.folder import FolderBackend, FolderResourceAdapter, FolderSource

if TYPE_CHECKING:
    import httpx

    from ....domains.data.source_files import SourceFileResult
    from ...backends import SourceBackend
    from ...registry import SourceBackendContext, SourceOperation

HTTP_ADAPTER_ID = "http"

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_HOST = re.compile(
    r"(?=.{1,253}\Z)[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*\Z"
)
_HEADER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,63}\Z")
_QUERY_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-\[\]]{0,127}\Z")
_PATH_SEGMENT = re.compile(r"[A-Za-z0-9._~!$&'()*+,;=:@%-]+\Z")
_SAVE_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}\Z")
_RESERVED_HEADERS = frozenset(
    {
        "accept",
        "accept-encoding",
        "connection",
        "content-length",
        "content-type",
        "cookie",
        "host",
        "proxy-authorization",
        "transfer-encoding",
        "user-agent",
    }
)
_REDIRECTS = frozenset({301, 302, 303, 307, 308})
_MAX_REDIRECTS = 5
_FETCH_SUFFIX = ".fetch"
_PARTIAL_PREFIX = ".daita-fetch-"
_DATA_SUFFIXES = {
    "csv": ".csv",
    "tsv": ".tsv",
    "json": ".json",
    "ndjson": ".ndjson",
    "parquet": ".parquet",
    "zip": ".zip",
}
_SUFFIX_FORMATS = {
    ".csv": "csv",
    ".tsv": "tsv",
    ".json": "json",
    ".jsonl": "ndjson",
    ".ndjson": "ndjson",
    ".parquet": "parquet",
    ".zip": "zip",
}
_MEDIA_FORMATS = {
    "application/json": "json",
    "text/json": "json",
    "text/csv": "csv",
    "application/csv": "csv",
    "text/tab-separated-values": "tsv",
    "application/x-ndjson": "ndjson",
    "application/ndjson": "ndjson",
    "application/jsonl": "ndjson",
    "application/x-jsonlines": "ndjson",
    "application/vnd.apache.parquet": "parquet",
    "application/x-parquet": "parquet",
    "application/zip": "zip",
    "application/x-zip-compressed": "zip",
}
_GENERIC_MEDIA = frozenset(
    {"application/octet-stream", "text/plain", "binary/octet-stream"}
)
_EXTRACTED_FORMATS = frozenset({"csv", "tsv", "json", "ndjson", "parquet"})
_ACCEPT = (
    "application/json, text/csv, application/x-ndjson, "
    "application/vnd.apache.parquet, application/zip, */*;q=0.1"
)


class HttpAuth(str, Enum):
    """How the stored credential is sent: never, or to the base host only."""

    NONE = "none"
    BEARER = "bearer"
    HEADER = "header"
    QUERY = "query"


class HttpFetchError(DaitaError):
    """Stable model-visible failure of one API fetch; never carries a secret."""

    def __init__(
        self, code: str, message: str, details: Mapping[str, object] | None = None
    ) -> None:
        self.code = code
        self.message = message
        self.details = dict(details or {})
        super().__init__(message, error_code=code)


@dataclass(frozen=True, slots=True)
class HttpFetchLimits:
    """Code-owned bounds for one fetch."""

    max_response_bytes: int = 256 * 1024 * 1024
    max_extract_bytes: int = 1024 * 1024 * 1024
    max_extract_members: int = 200
    max_records_parse_bytes: int = 64 * 1024 * 1024
    max_body_bytes: int = 64 * 1024
    max_error_excerpt_bytes: int = 2 * 1024
    max_wait_seconds: float = 60.0
    max_fetch_seconds: float = 300.0
    connect_timeout_seconds: float = 15.0
    read_timeout_seconds: float = 120.0


@dataclass(frozen=True, slots=True)
class _BaseUrl:
    scheme: str
    host: str
    port: int | None
    path: str

    @property
    def text(self) -> str:
        return urlunsplit(
            (self.scheme, _netloc(self.host, self.port), self.path, "", "")
        )


def _netloc(host: str, port: int | None) -> str:
    shown = f"[{host}]" if ":" in host else host
    return shown if port is None else f"{shown}:{port}"


def _parse_base_url(value: object) -> _BaseUrl:
    if not isinstance(value, str) or not value.strip() or len(value) > 2_048:
        raise ValueError(
            "HTTP source base_url must be a URL of at most 2048 characters"
        )
    try:
        parts = urlsplit(value.strip())
        port = parts.port
    except ValueError:
        raise ValueError("HTTP source base_url must be a valid URL") from None
    host = (parts.hostname or "").lower()
    if (
        parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
        or not host
    ):
        raise ValueError(
            "HTTP source base_url must have a host and no credentials, query "
            "or fragment"
        )
    if parts.scheme != "https" and not (
        parts.scheme == "http" and host in _LOOPBACK_HOSTS
    ):
        raise ValueError("HTTP source base_url must use https (http only on loopback)")
    if host not in _LOOPBACK_HOSTS and _HOST.fullmatch(host) is None:
        raise ValueError("HTTP source base_url host is invalid")
    path = _normalized_path(parts.path or "/", "base_url path").rstrip("/")
    return _BaseUrl(parts.scheme, host, port, path)


def _normalized_path(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.startswith("/") or len(value) > 2_048:
        raise ValueError(
            f"{field_name} must start with / and be at most 2048 characters"
        )
    segments = [item for item in value.split("/") if item]
    for segment in segments:
        # A server may decode %2e%2e or %2f, so judge the decoded segment too.
        decoded = unquote(segment)
        if (
            _PATH_SEGMENT.fullmatch(segment) is None
            or decoded in {".", ".."}
            or "/" in decoded
            or "\\" in decoded
        ):
            raise ValueError(f"{field_name} has an invalid segment")
    trailing = "/" if value.endswith("/") and segments else ""
    return "/" + "/".join(segments) + trailing


def _download_host(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("HTTP source download host must be text")
    host = value.strip().lower()
    if host not in _LOOPBACK_HOSTS and _HOST.fullmatch(host) is None:
        raise ValueError("HTTP source download host must be a bare host name")
    return host


@dataclass(frozen=True, slots=True)
class HttpSource:
    """A declared HTTP API whose responses are saved in ``folder``.

    Leave ``folder`` out to let the agent keep responses in a folder it manages
    and deletes with the source. ``post_paths`` lists the paths, relative to ``base_url``, that may take a
    POST; declare only endpoints whose POST reads (a search or an export
    request). ``download_hosts`` are other hosts the API hands out file links
    on; they take GET only and never receive the credential.
    """

    base_url: str
    folder: str | Path | None = None
    name: str | None = None
    credential: SecretReference | None = None
    auth: HttpAuth = HttpAuth.NONE
    auth_name: str | None = None
    post_paths: tuple[str, ...] = ()
    download_hosts: tuple[str, ...] = ()
    requests_per_minute: int = 60
    sensitivity: ModelSensitivity = ModelSensitivity.INTERNAL
    maximum_outbound_sensitivity: ModelSensitivity = ModelSensitivity.INTERNAL

    def __post_init__(self) -> None:
        base = _parse_base_url(self.base_url)
        object.__setattr__(self, "base_url", base.text)
        if self.folder is not None:
            if not isinstance(self.folder, (str, Path)) or not str(self.folder).strip():
                raise ValueError("HTTP source folder must be a path or None")
            folder = Path(self.folder).expanduser()
            if not folder.is_absolute():
                raise ValueError("HTTP source folder must be an absolute path")
            object.__setattr__(self, "folder", str(folder))
        if self.name is not None and (
            not isinstance(self.name, str)
            or not self.name.strip()
            or len(self.name) > 128
        ):
            raise ValueError("HTTP source name must be non-empty text or None")
        auth = HttpAuth(self.auth)
        object.__setattr__(self, "auth", auth)
        if self.credential is not None and not isinstance(
            self.credential, SecretReference
        ):
            raise TypeError("HTTP source credential must be a SecretReference")
        if (auth is HttpAuth.NONE) != (self.credential is None):
            raise ValueError("HTTP source auth and credential must be set together")
        if auth in {HttpAuth.HEADER, HttpAuth.QUERY}:
            pattern = _HEADER_NAME if auth is HttpAuth.HEADER else _QUERY_NAME
            if not isinstance(self.auth_name, str) or not pattern.fullmatch(
                self.auth_name
            ):
                raise ValueError(
                    f"HTTP source {auth.value} auth needs a valid auth_name"
                )
            if auth is HttpAuth.HEADER and self.auth_name.lower() in _RESERVED_HEADERS:
                raise ValueError("HTTP source auth_name names a reserved header")
        elif self.auth_name is not None:
            raise ValueError(
                "HTTP source auth_name applies only to header or query auth"
            )
        if not isinstance(self.post_paths, tuple) or len(self.post_paths) > 32:
            raise ValueError(
                "HTTP source post_paths must be a tuple of at most 32 paths"
            )
        object.__setattr__(
            self,
            "post_paths",
            tuple(
                sorted(
                    {_normalized_path(item, "post path") for item in self.post_paths}
                )
            ),
        )
        if not isinstance(self.download_hosts, tuple) or len(self.download_hosts) > 8:
            raise ValueError(
                "HTTP source download_hosts must be a tuple of at most 8 hosts"
            )
        object.__setattr__(
            self,
            "download_hosts",
            tuple(
                sorted(
                    {_download_host(item) for item in self.download_hosts} - {base.host}
                )
            ),
        )
        if (
            not isinstance(self.requests_per_minute, int)
            or isinstance(self.requests_per_minute, bool)
            or not 1 <= self.requests_per_minute <= 600
        ):
            raise ValueError(
                "HTTP source requests_per_minute must be from 1 through 600"
            )
        for value, name in (
            (self.sensitivity, "sensitivity"),
            (self.maximum_outbound_sensitivity, "maximum_outbound_sensitivity"),
        ):
            if not isinstance(value, ModelSensitivity):
                raise TypeError(f"HTTP source {name} must be ModelSensitivity")

    @property
    def base(self) -> _BaseUrl:
        return _parse_base_url(self.base_url)

    def bind_home(self, home: Path) -> HttpSource:
        """Give a source without a folder its own managed folder in ``home``."""

        if self.folder is not None:
            return self
        return replace(
            self, folder=str(home / SOURCE_DATA_DIRECTORY / f"http-{uuid4().hex}")
        )

    def folder_source(self) -> FolderSource:
        if self.folder is None:
            raise ValueError("HTTP source has no folder; attach it to an agent")
        return FolderSource(
            root=self.folder,
            name=self.name or self.base.host,
            sensitivity=self.sensitivity,
        )

    def configuration(self) -> dict[str, object]:
        return {
            "base_url": self.base_url,
            "folder": None if self.folder is None else str(self.folder),
            "auth": self.auth.value,
            "auth_name": self.auth_name,
            "credential_ref": (
                None if self.credential is None else self.credential.to_uri()
            ),
            "post_paths": list(self.post_paths),
            "download_hosts": list(self.download_hosts),
            "requests_per_minute": self.requests_per_minute,
            "maximum_outbound_sensitivity": self.maximum_outbound_sensitivity.value,
        }

    async def open(
        self,
        *,
        agent_id: str,
        attached_at: datetime,
        clock: Callable[[], datetime],
    ) -> FolderResourceAdapter:
        if self.folder is None:
            raise ValueError("HTTP source has no folder; attach it to an agent")
        folder = Path(self.folder)
        await asyncio.to_thread(folder.mkdir, mode=0o700, parents=True, exist_ok=True)
        workspace = self.folder_source().workspace()
        registration = SourceRegistration.build(
            agent_id=agent_id,
            adapter_id=HTTP_ADAPTER_ID,
            native_identity=canonical_json(
                {"base_url": self.base_url, "folder": str(workspace.root)}
            ),
            display_name=self.name or self.base.host,
            configuration={**self.configuration(), "folder": str(workspace.root)},
            attached_at=attached_at,
            presentation_sensitivity=self.sensitivity,
        )
        return FolderResourceAdapter(
            registration=registration,
            workspace=workspace,
            subpaths=(),
            clock=clock,
        )


_CONFIGURATION_FIELDS = frozenset(
    {
        "base_url",
        "folder",
        "auth",
        "auth_name",
        "credential_ref",
        "post_paths",
        "download_hosts",
        "requests_per_minute",
        "maximum_outbound_sensitivity",
    }
)


def http_source_from_registration(
    registration: SourceRegistration,
    *,
    secret_provider: SecretProvider | None = None,
) -> HttpSource:
    """Reconstruct one HTTP source from its exact stored configuration."""

    del secret_provider
    configuration = registration.configuration
    if set(configuration) != _CONFIGURATION_FIELDS:
        raise ValueError("source configuration fields are invalid")
    raw_reference = configuration["credential_ref"]
    if raw_reference is not None and not isinstance(raw_reference, str):
        raise ValueError("source configuration credential is invalid")
    post_paths = configuration["post_paths"]
    download_hosts = configuration["download_hosts"]
    if not isinstance(post_paths, (list, tuple)) or not isinstance(
        download_hosts, (list, tuple)
    ):
        raise ValueError("source configuration lists are invalid")
    return HttpSource(
        base_url=cast(str, configuration["base_url"]),
        folder=cast(str, configuration["folder"]),
        name=registration.display_name,
        credential=(
            None if raw_reference is None else SecretReference.parse(raw_reference)
        ),
        auth=HttpAuth(cast(str, configuration["auth"])),
        auth_name=cast(str | None, configuration["auth_name"]),
        post_paths=tuple(cast(list[str], post_paths)),
        download_hosts=tuple(cast(list[str], download_hosts)),
        requests_per_minute=cast(int, configuration["requests_per_minute"]),
        sensitivity=registration.presentation_sensitivity,
        maximum_outbound_sensitivity=ModelSensitivity(
            cast(str, configuration["maximum_outbound_sensitivity"])
        ),
    )


def _connect_http(
    settings: Mapping[str, object],
    name: str | None,
    credential: SecretReference | None,
    secrets: SecretProvider,
) -> HttpSource:
    del secrets  # fetches resolve the credential through the agent's provider
    return HttpSource(
        cast(str, settings["url"]),
        name=name,
        credential=credential,
        auth=HttpAuth(cast(str, settings.get("auth", HttpAuth.NONE.value))),
        auth_name=cast(str | None, settings.get("auth_name")),
        post_paths=tuple(cast(list[str], settings.get("post_paths", ()))),
        download_hosts=tuple(cast(list[str], settings.get("download_hosts", ()))),
        requests_per_minute=cast(int, settings.get("requests_per_minute", 60)),
    )


async def _test_http(
    settings: Mapping[str, object],
    credential: SecretReference | None,
    secrets: SecretProvider,
) -> SourceTestResult:
    # Nothing is fetched before the person connects it: the first request goes
    # through api_fetch's own checks. The declaration itself must hold.
    _connect_http(settings, None, credential, secrets)
    return SourceTestResult()


def _http_settings(configuration: Mapping[str, object]) -> dict[str, object]:
    settings: dict[str, object] = {
        "url": configuration["base_url"],
        "auth": configuration["auth"],
        "post_paths": list(cast(list[str], configuration["post_paths"])),
        "download_hosts": list(cast(list[str], configuration["download_hosts"])),
        "requests_per_minute": configuration["requests_per_minute"],
    }
    if configuration["auth_name"] is not None:
        settings["auth_name"] = configuration["auth_name"]
    return settings


_KEYED = tuple(item.value for item in HttpAuth if item is not HttpAuth.NONE)
# The source keeps its responses in the folder it was connected with, so an
# edit cannot move it; detach it and connect it again instead.
_EDITABLE = False

_TEXT_LIST: dict[str, object] = {
    "type": "array",
    "items": {"type": "string", "minLength": 1, "maxLength": 2_048},
}

HTTP_CONNECT_FORM = SourceConnectForm(
    settings={
        "url": {
            "type": "string",
            "minLength": 1,
            "maxLength": 2_048,
        },
        "auth": {
            "type": "string",
            "enum": [item.value for item in HttpAuth],
        },
        "auth_name": {
            "type": "string",
            "minLength": 1,
            "maxLength": 128,
        },
        "post_paths": {
            **_TEXT_LIST,
            "maxItems": 32,
        },
        "download_hosts": {
            **_TEXT_LIST,
            "maxItems": 8,
        },
    },
    required=("url",),
    build=_connect_http,
    credential_label="API key",
    hint="a key goes as auth bearer, header or query; header and query need auth_name",
    needs_credential=lambda settings: settings.get("auth", HttpAuth.NONE.value)
    != HttpAuth.NONE.value,
    fields={
        "url": SourceFormField(
            "Base URL",
            placeholder="https://api.example.com/v1",
            editable_after_create=_EDITABLE,
        ),
        "auth": SourceFormField(
            "Key sent as",
            SourceFieldKind.ENUM,
            default=HttpAuth.NONE.value,
            editable_after_create=_EDITABLE,
        ),
        "auth_name": SourceFormField(
            "Header or query name",
            placeholder="X-Api-Key",
            visible_when={"auth": (HttpAuth.HEADER.value, HttpAuth.QUERY.value)},
            editable_after_create=_EDITABLE,
        ),
        "api_key": SourceFormField(
            "API key",
            SourceFieldKind.SECRET,
            help="Kept in the keychain, never in the source's settings.",
            visible_when={"auth": _KEYED},
        ),
        "post_paths": SourceFormField(
            "POST paths",
            SourceFieldKind.LIST,
            help="Paths whose POST only reads, such as a search.",
            default=[],
            editable_after_create=_EDITABLE,
        ),
        "download_hosts": SourceFormField(
            "Download hosts",
            SourceFieldKind.LIST,
            help="Other hosts the API links files on; they never get the key.",
            default=[],
            editable_after_create=_EDITABLE,
        ),
        "requests_per_minute": SourceFormField(
            "Requests per minute",
            SourceFieldKind.NUMBER,
            default=60,
            editable_after_create=_EDITABLE,
        ),
    },
    test=_test_http,
    from_configuration=_http_settings,
)


def http_owned_folder(registration: SourceRegistration) -> Path:
    """The folder whose files belong to this source (deleted with it when managed)."""

    return Path(http_folder_of(registration).root)


def http_folder_of(registration: SourceRegistration) -> FolderSource:
    """The download folder an HTTP source's file reads are contained to."""

    return http_source_from_registration(registration).folder_source()


@dataclass(frozen=True, slots=True)
class FetchRequest:
    """One model-requested fetch, already bound to an HTTP source."""

    agent_id: str
    run_id: str
    source_id: str
    method: str = "GET"
    path: str | None = None
    url: str | None = None
    query: Mapping[str, object] = field(default_factory=dict)
    body: object | None = None
    records_path: str | None = None
    save_as: str | None = None
    wait_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class _Target:
    url: str
    host: str
    base_host: bool


@dataclass(slots=True)
class _Saved:
    path: str
    format: str
    size_bytes: int
    sha256: str
    records: int | None = None


# Partial file, status, media type, final URL, size and digest.
_Response = tuple[str, int, str, str, int, str]
# ``read_json`` answers in a tool result, which has its own fixed bound.
READ_JSON_MAX_BYTES = 200_000


class HttpFetchBackend:
    """Send one bounded request for an HTTP source and save its response."""

    def __init__(
        self,
        context: SourceBackendContext,
        folders: FolderBackend,
        *,
        limits: HttpFetchLimits | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._store = context.store
        self._secrets = context.secret_provider
        self._clock = context.clock
        self._deadline_reader = context.deadline_reader
        self._folders = folders
        self._limits = HttpFetchLimits() if limits is None else limits
        self._transport = transport
        self._pacing: dict[str, float] = {}
        self._pacing_locks: dict[str, asyncio.Lock] = {}

    async def fetch(self, request: FetchRequest) -> SourceFileResult:
        from ....domains.data.source_files import SourceFileResult

        source, root, body, fetched_at, outcome = await self._exchange(
            request, self._limits.max_response_bytes
        )
        method = request.method.upper()
        partial, status, media_type, final_url, size, digest = outcome
        try:
            saved, shape = await asyncio.to_thread(
                self._store_response,
                root,
                partial,
                media_type=media_type,
                url=final_url,
                name_hint=_name_hint(final_url, source),
                request=request,
                fetched_at=fetched_at,
                digest=digest,
            )
        finally:
            await asyncio.to_thread(_unlink_quietly, root, partial)
        shown_url = _display_url(final_url, source)
        receipt = {
            "source_id": request.source_id,
            "method": method,
            "url": shown_url,
            "status": status,
            "content_type": media_type,
            "fetched_at": fetched_at.astimezone(UTC).isoformat(),
            "response_bytes": size,
            "response_sha256": digest,
            "body_sha256": (None if body is None else sha256(body).hexdigest()),
            "records_path": request.records_path,
            "files": [_saved_json(item) for item in saved],
        }
        receipt_path = await asyncio.to_thread(
            _write_receipt, root, saved[0].path, receipt
        )
        data: dict[str, object] = {
            **receipt,
            "receipt_path": receipt_path,
            "trust_classification": "untrusted_external_data",
        }
        if shape is not None:
            data["json_shape"] = shape
        return SourceFileResult(
            data=FrozenJsonObject.from_mapping(data),
            sensitivity=source.sensitivity,
            provenance=FrozenJsonObject.from_mapping(
                {
                    "source_id": request.source_id,
                    "url": shown_url,
                    "response_sha256": digest,
                    "fetched_at": receipt["fetched_at"],
                }
            ),
        )

    async def read_json(
        self,
        *,
        agent_id: str,
        source_id: str,
        path: str,
        query: Mapping[str, object],
    ) -> SourceFileResult:
        """One GET whose JSON comes back as ``body``; nothing is saved."""

        from ....domains.data.source_files import SourceFileResult

        source, root, _, fetched_at, outcome = await self._exchange(
            FetchRequest(agent_id, "", source_id, path=path, query=query),
            READ_JSON_MAX_BYTES,
        )
        partial, _, media_type, final_url, _, digest = outcome
        try:
            if _response_format(media_type, final_url) != "json":
                raise HttpFetchError(
                    "fetch_content_unsupported",
                    "The response is not JSON.",
                    {"content_type": media_type or None},
                )
            body = await asyncio.to_thread(self._parse_json, partial, root)
        finally:
            await asyncio.to_thread(_unlink_quietly, root, partial)
        return SourceFileResult(
            data=FrozenJsonObject.from_mapping({"body": body}),
            sensitivity=source.sensitivity,
            provenance=FrozenJsonObject.from_mapping(
                {
                    "source_id": source_id,
                    "url": _display_url(final_url, source),
                    "response_sha256": digest,
                    "fetched_at": fetched_at.astimezone(UTC).isoformat(),
                }
            ),
        )

    async def _exchange(
        self, request: FetchRequest, max_bytes: int
    ) -> tuple[HttpSource, Path, bytes | None, datetime, _Response]:
        """Admit and send one request; its response waits in a partial file."""

        registration = await self._store.load_source(
            request.agent_id, request.source_id
        )
        if (
            registration is None
            or not registration.active
            or registration.adapter_id != HTTP_ADAPTER_ID
        ):
            raise HttpFetchError("source_unavailable", "The API source is unavailable.")
        scope = await self._store.load_source_read_scope(
            request.agent_id, request.source_id
        )
        if scope is None or scope.mode is not SourceReadMode.ALL:
            raise HttpFetchError(
                "fetch_requires_full_read",
                "Fetching needs permission to read this whole source.",
            )
        source = http_source_from_registration(registration)
        method = request.method.upper()
        target = self._target(source, request, method)
        body = self._body(request.body, method)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._limits.max_fetch_seconds
        host_deadline = self._deadline_reader()
        if host_deadline is not None:
            deadline = min(deadline, host_deadline)
        folder = await self._folders.attached_folder(
            request.agent_id, request.source_id
        )
        root = Path(folder.root)
        try:
            async with asyncio.timeout_at(deadline):
                if request.wait_seconds > 0:
                    await asyncio.sleep(
                        min(request.wait_seconds, self._limits.max_wait_seconds)
                    )
                await self._pace(request.source_id, source.requests_per_minute)
                fetched_at = self._clock()
                outcome = await self._send(
                    source, target, method, body, root, max_bytes
                )
        except TimeoutError:
            raise HttpFetchError(
                "fetch_timeout", "The API did not answer within the fetch time limit."
            ) from None
        return source, root, body, fetched_at, outcome

    def _target(
        self, source: HttpSource, request: FetchRequest, method: str
    ) -> _Target:
        base = source.base
        if method not in {"GET", "POST"}:
            raise HttpFetchError(
                "method_not_allowed", "Only GET and POST are supported."
            )
        if (request.path is None) == (request.url is None):
            raise HttpFetchError(
                "fetch_target_invalid", "Give exactly one of path or url."
            )
        if request.path is not None:
            try:
                path = _normalized_path(request.path, "path")
            except ValueError as error:
                raise HttpFetchError("fetch_path_invalid", str(error)) from None
            if method == "POST" and path not in source.post_paths:
                raise HttpFetchError(
                    "post_not_declared",
                    "POST is allowed only on the paths the person declared for "
                    "this source.",
                    {"post_paths": list(source.post_paths)},
                )
            url = urlunsplit(
                (base.scheme, _netloc(base.host, base.port), base.path + path, "", "")
            )
        else:
            if method != "GET":
                raise HttpFetchError(
                    "post_not_declared", "A POST must name a declared path, not a url."
                )
            url = cast(str, request.url)
        target = self._admit_url(source, url)
        query = _query_pairs(request.query, source)
        if query:
            parts = urlsplit(target.url)
            merged = parse_qsl(parts.query, keep_blank_values=True) + query
            target = _Target(
                urlunsplit(
                    (parts.scheme, parts.netloc, parts.path, urlencode(merged), "")
                ),
                target.host,
                target.base_host,
            )
        return target

    def _admit_url(self, source: HttpSource, url: str) -> _Target:
        base = source.base
        try:
            parts = urlsplit(url)
            port = parts.port
        except ValueError:
            raise HttpFetchError("fetch_url_invalid", "The URL is not valid.") from None
        host = (parts.hostname or "").lower()
        if parts.username is not None or parts.password is not None or parts.fragment:
            raise HttpFetchError(
                "fetch_url_invalid", "The URL must not carry credentials or a fragment."
            )
        if host == base.host and port == base.port and parts.scheme == base.scheme:
            try:
                path = _normalized_path(parts.path or "/", "url path")
            except ValueError as error:
                raise HttpFetchError("fetch_url_invalid", str(error)) from None
            if not (path == base.path or path.startswith(base.path + "/")):
                raise HttpFetchError(
                    "fetch_url_not_allowed",
                    "The URL is outside this source's base URL.",
                )
            base_host = True
        elif host in source.download_hosts and (
            parts.scheme == "https"
            or (parts.scheme == "http" and host in _LOOPBACK_HOSTS)
        ):
            base_host = False
        else:
            raise HttpFetchError(
                "fetch_url_not_allowed",
                "The URL's host is not one this source may reach.",
                {"allowed_hosts": [base.host, *source.download_hosts]},
            )
        if source.auth is HttpAuth.QUERY and any(
            name == source.auth_name
            for name, _ in parse_qsl(parts.query, keep_blank_values=True)
        ):
            raise HttpFetchError(
                "fetch_url_invalid", "The URL must not carry the source's credential."
            )
        return _Target(
            urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, "")),
            host,
            base_host,
        )

    def _body(self, body: object | None, method: str) -> bytes | None:
        if body is None:
            return None
        if method != "POST":
            raise HttpFetchError("fetch_body_invalid", "Only a POST takes a body.")
        encoded = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode()
        if len(encoded) > self._limits.max_body_bytes:
            raise HttpFetchError(
                "fetch_body_too_large", "The request body is too large."
            )
        return encoded

    async def _pace(self, source_id: str, per_minute: int) -> None:
        lock = self._pacing_locks.setdefault(source_id, asyncio.Lock())
        async with lock:
            loop = asyncio.get_running_loop()
            earliest = self._pacing.get(source_id, 0.0) + 60.0 / per_minute
            if (delay := earliest - loop.time()) > 0:
                await asyncio.sleep(delay)
            self._pacing[source_id] = loop.time()

    async def _send(
        self,
        source: HttpSource,
        target: _Target,
        method: str,
        body: bytes | None,
        root: Path,
        max_bytes: int,
    ) -> _Response:
        import httpx

        from ...._version import __version__

        try:
            secret = (
                None
                if source.credential is None
                else await self._secrets.resolve(source.credential)
            )
        except SecretResolutionError:
            raise HttpFetchError(
                "fetch_credential_unavailable",
                "The source's saved credential could not be read on this computer.",
            ) from None
        limits = self._limits
        timeout = httpx.Timeout(
            limits.read_timeout_seconds, connect=limits.connect_timeout_seconds
        )
        try:
            async with httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=False,
                transport=self._transport,
                trust_env=self._transport is None,
            ) as client:
                current = target
                for _ in range(_MAX_REDIRECTS + 1):
                    headers = {
                        "Accept": _ACCEPT,
                        "User-Agent": f"daita-agents/{__version__}",
                    }
                    url = current.url
                    if current.base_host and secret is not None:
                        url = _authorize(source, secret, headers, url)
                    if body is not None:
                        headers["Content-Type"] = "application/json"
                    request = client.build_request(
                        method, url, headers=headers, content=body
                    )
                    response = await client.send(request, stream=True)
                    try:
                        if response.status_code in _REDIRECTS:
                            location = response.headers.get("location")
                            if not location:
                                raise HttpFetchError(
                                    "fetch_redirect_invalid",
                                    "The API redirected without a location.",
                                )
                            if method == "POST" and response.status_code in {307, 308}:
                                raise HttpFetchError(
                                    "fetch_redirect_not_allowed",
                                    "The API redirected a POST; it was not repeated.",
                                )
                            method, body = "GET", None
                            current = self._admit_url(
                                source, urljoin(current.url, location)
                            )
                            continue
                        if response.status_code >= 400:
                            excerpt = await _excerpt(
                                response, limits.max_error_excerpt_bytes
                            )
                            if secret:
                                excerpt = excerpt.replace(secret, "[credential]")
                            raise HttpFetchError(
                                "fetch_http_status",
                                f"The API answered HTTP {response.status_code}.",
                                {
                                    "status": response.status_code,
                                    "body_excerpt": excerpt,
                                },
                            )
                        if response.status_code != 200:
                            raise HttpFetchError(
                                "fetch_http_status",
                                f"The API answered HTTP {response.status_code} "
                                "without a body to save.",
                                {"status": response.status_code},
                            )
                        media_type = (
                            response.headers.get("content-type", "")
                            .split(";", 1)[0]
                            .strip()
                            .lower()
                        )
                        declared = response.headers.get("content-length")
                        if (
                            declared is not None
                            and declared.isdigit()
                            and int(declared) > max_bytes
                        ):
                            raise HttpFetchError(
                                "fetch_response_too_large",
                                "The response is larger than the fetch limit.",
                                {"limit_bytes": max_bytes},
                            )
                        partial, size, digest = await self._stream(
                            response, root, max_bytes
                        )
                        return (
                            partial,
                            response.status_code,
                            media_type,
                            current.url,
                            size,
                            digest,
                        )
                    finally:
                        await response.aclose()
                raise HttpFetchError(
                    "fetch_redirect_invalid", "The API redirected too many times."
                )
        except httpx.TimeoutException:
            raise HttpFetchError(
                "fetch_timeout", "The API did not answer in time."
            ) from None
        except httpx.HTTPError as error:
            raise HttpFetchError(
                "fetch_connection_failed",
                "The API could not be reached.",
                {"reason": type(error).__name__},
            ) from None
        finally:
            secret = None

    async def _stream(
        self, response: httpx.Response, root: Path, max_bytes: int
    ) -> tuple[str, int, str]:
        name = f"{_PARTIAL_PREFIX}{uuid4().hex}"
        descriptor = _open_new_file(root, name)
        digest = sha256()
        size = 0
        try:
            async for chunk in response.aiter_bytes():
                size += len(chunk)
                if size > max_bytes:
                    raise HttpFetchError(
                        "fetch_response_too_large",
                        "The response is larger than the fetch limit.",
                        {"limit_bytes": max_bytes},
                    )
                digest.update(chunk)
                view = memoryview(chunk)
                while view:
                    written = os.write(descriptor, view)
                    view = view[written:]
        except BaseException:
            os.close(descriptor)
            _unlink_quietly(root, name)
            raise
        os.close(descriptor)
        return name, size, digest.hexdigest()

    def _store_response(
        self,
        root: Path,
        partial: str,
        *,
        media_type: str,
        url: str,
        name_hint: str,
        request: FetchRequest,
        fetched_at: datetime,
        digest: str,
    ) -> tuple[list[_Saved], dict[str, object] | None]:
        format_name = _response_format(media_type, url)
        if format_name is None:
            raise HttpFetchError(
                "fetch_content_unsupported",
                "The response is not CSV, TSV, JSON, NDJSON, Parquet or ZIP.",
                {"content_type": media_type or None},
            )
        if request.records_path is not None and format_name != "json":
            raise HttpFetchError(
                "records_path_invalid", "records_path applies only to JSON responses."
            )
        relative = _save_name(
            request.save_as,
            path_hint=name_hint,
            fetched_at=fetched_at,
            digest=digest,
            suffix=_DATA_SUFFIXES[
                "ndjson" if request.records_path is not None else format_name
            ],
        )
        directory = _ensure_parent(root, relative)
        shape: dict[str, object] | None = None
        try:
            if format_name == "json":
                value = self._parse_json(partial, root)
                shape = _json_shape(value)
                if request.records_path is not None:
                    records = _records_at(value, request.records_path)
                    # The exact response stays beside its records, for receipts.
                    raw = os.path.splitext(relative)[0] + ".json"
                    _link_into(root, partial, directory, raw)
                    saved = _write_ndjson(directory, relative, records)
                    return [saved, _describe(directory, raw, "json")], shape
            _link_into(root, partial, directory, relative)
            saved_main = _describe(directory, relative, format_name)
            if format_name != "zip":
                return [saved_main], shape
            extracted = _extract_zip(directory, relative, self._limits)
            return [saved_main, *extracted], shape
        finally:
            os.close(directory)

    def _parse_json(self, partial: str, root: Path) -> object:
        root_fd = _root_fd(root)
        try:
            descriptor = os.open(partial, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=root_fd)
        finally:
            os.close(root_fd)
        try:
            size = os.fstat(descriptor).st_size
            if size > self._limits.max_records_parse_bytes:
                raise HttpFetchError(
                    "fetch_json_too_large",
                    "The JSON response is too large to inspect; save it without "
                    "records_path or ask the API for smaller pages.",
                )
            raw = _read_all(descriptor, size)
        finally:
            os.close(descriptor)
        try:
            return json.loads(raw)
        except ValueError:
            raise HttpFetchError(
                "fetch_json_invalid", "The response is not valid JSON."
            ) from None


# The text a keyless fetch puts in the conversation, like data_query's 16 KiB:
# every byte stays in context for the rest of the request.
URL_FETCH_MAX_BYTES = 16 * 1024
# How far into a response a keyless fetch reads, for offset and for HTML,
# which is cut only once it is plain text.
URL_FETCH_MAX_READ_BYTES = 1024 * 1024
_HTML_MEDIA_TYPES = frozenset({"text/html", "application/xhtml+xml"})
_HTML_SKIPPED = frozenset({"script", "style", "noscript", "template", "svg"})
_HTML_BLOCKS = frozenset(
    "p div br li tr pre section article table ul ol dt dd h1 h2 h3 h4 h5 h6 "
    "header footer nav main aside blockquote hr".split()
)


def _html_text(html: str) -> str:
    """The readable text of an HTML page: no tags, scripts or styles."""

    from html.parser import HTMLParser

    parts: list[str] = []
    skipped = 0

    class _Text(HTMLParser):
        def handle_starttag(self, tag: str, attrs: object) -> None:
            nonlocal skipped
            if tag in _HTML_SKIPPED:
                skipped += 1
            elif tag in _HTML_BLOCKS:
                parts.append("\n")

        def handle_startendtag(self, tag: str, attrs: object) -> None:
            if tag in _HTML_BLOCKS:
                parts.append("\n")

        def handle_endtag(self, tag: str) -> None:
            nonlocal skipped
            if tag in _HTML_SKIPPED:
                skipped = max(0, skipped - 1)
            elif tag in _HTML_BLOCKS:
                parts.append("\n")

        def handle_data(self, data: str) -> None:
            if not skipped:
                parts.append(data)

    parser = _Text(convert_charrefs=True)
    parser.feed(html)
    parser.close()
    lines = (" ".join(line.split()) for line in "".join(parts).splitlines())
    return "\n".join(line for line in lines if line)


def url_fetch_host(url: str) -> str:
    """The host a keyless fetch of ``url`` reaches, or HttpFetchError."""

    try:
        parts = urlsplit(url)
        parts.port  # noqa: B018 - raises on an invalid port
    except ValueError:
        raise HttpFetchError("fetch_url_invalid", "The URL is not valid.") from None
    host = (parts.hostname or "").lower()
    if not host or parts.username is not None or parts.password is not None:
        raise HttpFetchError(
            "fetch_url_invalid", "The URL must name a host and carry no credentials."
        )
    if not (
        parts.scheme == "https" or (parts.scheme == "http" and host in _LOOPBACK_HOSTS)
    ):
        raise HttpFetchError(
            "fetch_url_invalid", "The URL must use https (http only on loopback)."
        )
    return host


async def fetch_url_text(
    url: str,
    *,
    offset: int = 0,
    max_bytes: int = URL_FETCH_MAX_BYTES,
    limits: HttpFetchLimits | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, object]:
    """GET one keyless URL and return ``max_bytes`` of its text from ``offset``.

    An HTML page comes back as its plain text. ``next_offset`` continues a cut
    response. Redirects stay on the URL's host: another host needs its own
    approval.
    """

    import httpx

    from ...._version import __version__

    limits = HttpFetchLimits() if limits is None else limits
    host = url_fetch_host(url)
    current = urlunsplit(urlsplit(url)._replace(fragment=""))
    headers = {"Accept": _ACCEPT, "User-Agent": f"daita-agents/{__version__}"}
    timeout = httpx.Timeout(
        limits.read_timeout_seconds, connect=limits.connect_timeout_seconds
    )
    try:
        async with (
            asyncio.timeout(limits.max_fetch_seconds),
            httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=False,
                transport=transport,
                trust_env=transport is None,
            ) as client,
        ):
            for _ in range(_MAX_REDIRECTS + 1):
                request = client.build_request("GET", current, headers=headers)
                response = await client.send(request, stream=True)
                try:
                    status = response.status_code
                    if status in _REDIRECTS:
                        location = urljoin(
                            current, response.headers.get("location", "")
                        )
                        if url_fetch_host(location) != host:
                            raise HttpFetchError(
                                "fetch_redirect_not_allowed",
                                "The URL redirected to another host; fetch that "
                                "URL to ask the person about it.",
                                {"location": location},
                            )
                        current = location
                        continue
                    if status >= 400:
                        details: dict[str, object] = {
                            "status": status,
                            "body_excerpt": await _excerpt(
                                response, limits.max_error_excerpt_bytes
                            ),
                        }
                        if status in {401, 403}:
                            details["next"] = (
                                "This API needs a key: connect it with "
                                "source_connect so the person enters the key "
                                "on its approval card."
                            )
                        raise HttpFetchError(
                            "fetch_http_status",
                            f"The URL answered HTTP {status}.",
                            details,
                        )
                    media_type = (
                        response.headers.get("content-type", "")
                        .split(";", 1)[0]
                        .strip()
                        .lower()
                    )
                    if not (
                        media_type.startswith("text/")
                        or media_type.endswith(("json", "xml"))
                        or _response_format(media_type, current)
                        in {"json", "csv", "tsv", "ndjson"}
                    ):
                        raise HttpFetchError(
                            "fetch_response_not_text",
                            "The response is not text. Connect the API as a source "
                            "to download files.",
                            {"content_type": media_type},
                        )
                    html = media_type in _HTML_MEDIA_TYPES
                    read_limit = (
                        URL_FETCH_MAX_READ_BYTES
                        if html
                        else min(offset + max_bytes, URL_FETCH_MAX_READ_BYTES)
                    )
                    body = bytearray()
                    async for chunk in response.aiter_bytes():
                        body.extend(chunk)
                        if len(body) > read_limit:
                            break
                    cut = len(body) > read_limit
                    raw = bytes(body[:read_limit])
                    if html:
                        raw = _html_text(raw.decode("utf-8", errors="replace")).encode()
                    page = raw[offset : offset + max_bytes]
                    more = bool(page) and (cut or len(raw) > offset + len(page))
                    return {
                        "url": current,
                        "status": status,
                        "content_type": media_type,
                        # ignore: a cut may split one UTF-8 character.
                        "body": page.decode("utf-8", errors="ignore"),
                        "truncated": more,
                        "next_offset": offset + len(page) if more else None,
                        "trust_classification": "untrusted_external_data",
                    }
                finally:
                    await response.aclose()
            raise HttpFetchError(
                "fetch_redirect_invalid", "The URL redirected too many times."
            )
    except TimeoutError:
        raise HttpFetchError(
            "fetch_timeout", "The URL did not answer within the fetch time limit."
        ) from None
    except httpx.HTTPError as error:
        raise HttpFetchError(
            "fetch_connection_failed",
            "The URL could not be reached.",
            {"reason": type(error).__name__},
        ) from None


def _authorize(
    source: HttpSource, secret: str, headers: dict[str, str], url: str
) -> str:
    if source.auth is HttpAuth.BEARER:
        headers["Authorization"] = f"Bearer {secret}"
    elif source.auth is HttpAuth.HEADER:
        headers[cast(str, source.auth_name)] = secret
    elif source.auth is HttpAuth.QUERY:
        parts = urlsplit(url)
        pairs = parse_qsl(parts.query, keep_blank_values=True)
        pairs.append((cast(str, source.auth_name), secret))
        return urlunsplit(
            (parts.scheme, parts.netloc, parts.path, urlencode(pairs), "")
        )
    return url


def _name_hint(url: str, source: HttpSource) -> str:
    """The URL path a default file name follows, relative to the base URL."""

    parts = urlsplit(url)
    base = source.base
    path = parts.path
    if (parts.hostname or "").lower() == base.host and path.startswith(base.path):
        path = path[len(base.path) :]
    return path


def _display_url(url: str, source: HttpSource) -> str:
    """The URL as recorded: never with the credential's query parameter."""

    if source.auth is not HttpAuth.QUERY:
        return url
    parts = urlsplit(url)
    pairs = [
        (name, value)
        for name, value in parse_qsl(parts.query, keep_blank_values=True)
        if name != source.auth_name
    ]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(pairs), ""))


def _query_pairs(
    query: Mapping[str, object], source: HttpSource
) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    if len(query) > 64:
        raise HttpFetchError("fetch_query_invalid", "At most 64 query parameters.")
    for name, value in query.items():
        if not isinstance(name, str) or _QUERY_NAME.fullmatch(name) is None:
            raise HttpFetchError(
                "fetch_query_invalid", "A query parameter name is invalid."
            )
        if source.auth is HttpAuth.QUERY and name == source.auth_name:
            raise HttpFetchError(
                "fetch_query_invalid", "The credential's parameter is set by Daita."
            )
        values = value if isinstance(value, (list, tuple)) else (value,)
        for item in values:
            if isinstance(item, bool):
                text = "true" if item else "false"
            elif isinstance(item, (int, float, str)):
                text = str(item)
            else:
                raise HttpFetchError(
                    "fetch_query_invalid",
                    "Query values must be text, numbers or booleans.",
                )
            if len(text) > 2_048:
                raise HttpFetchError(
                    "fetch_query_invalid", "A query value is too long."
                )
            pairs.append((name, text))
    return pairs


async def _excerpt(response: httpx.Response, maximum: int) -> str:
    collected = bytearray()
    async for chunk in response.aiter_bytes():
        collected.extend(chunk[: maximum - len(collected)])
        if len(collected) >= maximum:
            break
    return collected.decode("utf-8", errors="replace")


def _response_format(media_type: str, url: str) -> str | None:
    suffix = PurePosixPath(urlsplit(url).path).suffix.lower()
    by_suffix = _SUFFIX_FORMATS.get(suffix)
    if media_type.endswith("+json"):
        return "json"
    by_media = _MEDIA_FORMATS.get(media_type)
    if by_media is not None:
        return by_media
    if not media_type or media_type in _GENERIC_MEDIA:
        return by_suffix
    return None


def _save_name(
    save_as: str | None,
    *,
    path_hint: str,
    fetched_at: datetime,
    digest: str,
    suffix: str,
) -> str:
    if save_as is not None:
        segments = [item for item in save_as.split("/")]
        if (
            not 1 <= len(segments) <= 4
            or any(_SAVE_SEGMENT.fullmatch(item) is None for item in segments)
            or segments[-1].endswith(_FETCH_SUFFIX)
            or any(item.startswith(".") for item in segments)
        ):
            raise HttpFetchError(
                "save_as_invalid",
                "save_as must be a relative path of up to 4 plain names.",
            )
        name = "/".join(segments)
        stem, current = os.path.splitext(name)
        return name if current.lower() == suffix else stem + suffix
    words = [
        re.sub(r"[^A-Za-z0-9._-]+", "-", item).strip("-.") or "x"
        for item in path_hint.split("/")
        if item
    ][-4:]
    directory = "-".join(words)[:80].strip("-.") or "response"
    stamp = fetched_at.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{directory}/{stamp}-{digest[:12]}{suffix}"


def _root_fd(root: Path) -> int:
    """Open the download folder itself, refusing a symlinked root."""

    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        return os.open(root, flags)
    except OSError:
        raise HttpFetchError(
            "fetch_folder_unavailable", "The source's download folder is unavailable."
        ) from None


def _open_new_file(root: Path, name: str) -> int:
    root_fd = _root_fd(root)
    try:
        return os.open(
            name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o600,
            dir_fd=root_fd,
        )
    finally:
        os.close(root_fd)


def _unlink_quietly(root: Path, name: str) -> None:
    try:
        root_fd = _root_fd(root)
    except HttpFetchError:
        return
    try:
        os.unlink(name, dir_fd=root_fd)
    except OSError:
        pass
    finally:
        os.close(root_fd)


def _ensure_parent(root: Path, relative: str) -> int:
    """Open (creating) the directory that holds ``relative``; no symlinks."""

    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    current = _root_fd(root)
    try:
        for segment in relative.split("/")[:-1]:
            try:
                os.mkdir(segment, 0o700, dir_fd=current)
            except FileExistsError:
                pass
            try:
                child = os.open(segment, flags, dir_fd=current)
            except OSError:
                raise HttpFetchError(
                    "save_as_invalid", "The save location is not a plain folder."
                ) from None
            os.close(current)
            current = child
    except BaseException:
        os.close(current)
        raise
    return current


def _leaf(relative: str) -> str:
    return relative.rsplit("/", 1)[-1]


def _link_into(root: Path, partial: str, directory: int, relative: str) -> None:
    root_fd = _root_fd(root)
    try:
        if _exists(directory, _leaf(relative)):
            raise HttpFetchError(
                "file_exists", "A file with that name already exists; choose another."
            )
        os.link(partial, _leaf(relative), src_dir_fd=root_fd, dst_dir_fd=directory)
    except FileExistsError:
        raise HttpFetchError(
            "file_exists", "A file with that name already exists; choose another."
        ) from None
    finally:
        os.close(root_fd)


def _exists(directory: int, name: str) -> bool:
    try:
        os.stat(name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def _describe(directory: int, relative: str, format_name: str) -> _Saved:
    descriptor = os.open(_leaf(relative), os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
    try:
        facts = os.fstat(descriptor)
        if not stat.S_ISREG(facts.st_mode):
            raise HttpFetchError("save_as_invalid", "The saved response is not a file.")
        digest = sha256()
        while chunk := os.read(descriptor, 1024 * 1024):
            digest.update(chunk)
    finally:
        os.close(descriptor)
    return _Saved(relative, format_name, facts.st_size, digest.hexdigest())


def _read_all(descriptor: int, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0 and (chunk := os.read(descriptor, min(remaining, 1024 * 1024))):
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _records_at(value: object, pointer: str) -> list[object]:
    try:
        steps = json_pointer(pointer)
    except ValueError as error:
        raise HttpFetchError(
            "records_path_invalid",
            "records_path must be a JSON pointer such as /results.",
        ) from error
    current = value
    try:
        for step in steps:
            current = json_child(current, step)
    except LookupError as error:
        raise HttpFetchError(
            "records_path_not_found",
            "records_path does not name a value in the response.",
        ) from error
    if not isinstance(current, list):
        raise HttpFetchError(
            "records_path_not_array", "records_path must name an array of records."
        )
    return current


def _write_ndjson(directory: int, relative: str, records: list[object]) -> _Saved:
    leaf = _leaf(relative)
    try:
        descriptor = os.open(
            leaf,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=directory,
        )
    except FileExistsError:
        raise HttpFetchError(
            "file_exists", "A file with that name already exists; choose another."
        ) from None
    digest = sha256()
    size = 0
    try:
        for record in records:
            row = record if isinstance(record, dict) else {"value": record}
            line = (
                json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n"
            ).encode()
            digest.update(line)
            size += len(line)
            view = memoryview(line)
            while view:
                view = view[os.write(descriptor, view) :]
    finally:
        os.close(descriptor)
    return _Saved(relative, "ndjson", size, digest.hexdigest(), records=len(records))


def _json_shape(value: object) -> dict[str, object]:
    """A bounded outline of a JSON response, to choose a records_path."""

    if isinstance(value, list):
        return {"type": "array", "length": len(value)}
    if not isinstance(value, dict):
        return {"type": type(value).__name__}
    keys = list(value)[:32]
    arrays = {
        "/" + key.replace("~", "~0").replace("/", "~1"): len(item)
        for key, item in value.items()
        if isinstance(item, list)
    }
    return {
        "type": "object",
        "keys": keys,
        "keys_truncated": len(value) > 32,
        "arrays": dict(list(arrays.items())[:16]),
    }


def _extract_zip(
    directory: int, relative: str, limits: HttpFetchLimits
) -> list[_Saved]:
    leaf = _leaf(relative)
    stem = os.path.splitext(leaf)[0]
    descriptor = os.open(leaf, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
    saved: list[_Saved] = []
    with os.fdopen(descriptor, "rb") as handle:
        try:
            archive = zipfile.ZipFile(handle)
        except zipfile.BadZipFile:
            raise HttpFetchError(
                "fetch_zip_invalid", "The ZIP response is not valid."
            ) from None
        with archive:
            members = [
                item
                for item in archive.infolist()
                if not item.is_dir()
                and _SUFFIX_FORMATS.get(PurePosixPath(item.filename).suffix.lower())
                in _EXTRACTED_FORMATS
            ]
            if len(members) > limits.max_extract_members:
                raise HttpFetchError(
                    "fetch_zip_too_large", "The ZIP holds too many data files."
                )
            if not members:
                return saved
            try:
                os.mkdir(stem, 0o700, dir_fd=directory)
            except FileExistsError:
                raise HttpFetchError(
                    "file_exists", "A folder for the ZIP's files already exists."
                ) from None
            target = os.open(
                stem,
                os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | os.O_NOFOLLOW,
                dir_fd=directory,
            )
            try:
                total = 0
                used: set[str] = set()
                for member in members:
                    name = _member_name(member.filename, used)
                    format_name = cast(
                        str,
                        _SUFFIX_FORMATS[PurePosixPath(name).suffix.lower()],
                    )
                    out = os.open(
                        name,
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                        0o600,
                        dir_fd=target,
                    )
                    digest = sha256()
                    size = 0
                    try:
                        with archive.open(member) as source:
                            while chunk := source.read(1024 * 1024):
                                size += len(chunk)
                                total += len(chunk)
                                if total > limits.max_extract_bytes:
                                    raise HttpFetchError(
                                        "fetch_zip_too_large",
                                        "The ZIP expands past the extraction limit.",
                                        {"limit_bytes": limits.max_extract_bytes},
                                    )
                                digest.update(chunk)
                                view = memoryview(chunk)
                                while view:
                                    view = view[os.write(out, view) :]
                    finally:
                        os.close(out)
                    parent = relative.rsplit("/", 1)[0] if "/" in relative else ""
                    path = "/".join(item for item in (parent, stem, name) if item)
                    saved.append(_Saved(path, format_name, size, digest.hexdigest()))
            finally:
                os.close(target)
    return saved


def _member_name(filename: str, used: set[str]) -> str:
    path = PurePosixPath(filename.replace("\\", "/"))
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", path.stem).strip("-.")[:90] or "file"
    suffix = path.suffix.lower()
    name = stem + suffix
    counter = 2
    while name in used:
        name = f"{stem}-{counter}{suffix}"
        counter += 1
    used.add(name)
    return name


def _write_receipt(root: Path, first_path: str, receipt: Mapping[str, Any]) -> str:
    relative = first_path + _FETCH_SUFFIX
    directory = _ensure_parent(root, relative)
    try:
        descriptor = os.open(
            _leaf(relative),
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=directory,
        )
        try:
            payload = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
            view = memoryview(payload)
            while view:
                view = view[os.write(descriptor, view) :]
        finally:
            os.close(descriptor)
    except FileExistsError:
        raise HttpFetchError(
            "file_exists", "The fetch receipt already exists."
        ) from None
    finally:
        os.close(directory)
    return relative


def _saved_json(item: _Saved) -> dict[str, object]:
    data: dict[str, object] = {
        "path": item.path,
        "format": item.format,
        "size_bytes": item.size_bytes,
        "sha256": item.sha256,
    }
    if item.records is not None:
        data["records"] = item.records
    return data


def http_backends(
    context: SourceBackendContext,
) -> Mapping[SourceOperation, SourceBackend]:
    from ...registry import SourceOperation

    folders = FolderBackend(
        context, adapter_id=HTTP_ADAPTER_ID, folder_of=http_folder_of
    )
    return {
        SourceOperation.SQL_READ: folders,
        SourceOperation.PATH_QUERY: folders,
        SourceOperation.FILE_SEARCH: folders,
        SourceOperation.TEXT_READ: folders,
        SourceOperation.LIVE_LOOKUP: folders,
        SourceOperation.CHANGE_PROBE: folders,
        SourceOperation.FETCH: HttpFetchBackend(context, folders),
    }


__all__ = [
    "HTTP_ADAPTER_ID",
    "HTTP_CONNECT_FORM",
    "http_backends",
    "FetchRequest",
    "HttpAuth",
    "HttpFetchBackend",
    "HttpFetchError",
    "HttpFetchLimits",
    "HttpSource",
    "URL_FETCH_MAX_BYTES",
    "fetch_url_text",
    "http_folder_of",
    "http_source_from_registration",
    "url_fetch_host",
]
