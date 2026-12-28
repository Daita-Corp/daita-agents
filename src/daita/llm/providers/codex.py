"""Implement Daita-owned ChatGPT subscription transport for Codex models."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from datetime import datetime
from typing import cast
from weakref import WeakValueDictionary

from ..._installation import repair_guidance
from .._lifecycle import (
    AttemptLifecycle,
    await_cleanup,
    closing_stream,
    shutdown_deadline,
    transport_timeout,
)
from ..errors import (
    ModelProviderError,
    ProviderErrorCode,
)
from ..models import ModelRequest, ModelResponse, ModelStreamCompleted
from ..pricing import CostEstimate, bound_request_output
from ..subscription_auth import (
    CodexOAuthCredential,
    refresh_codex_subscription,
)
from .openai.adapter import OpenAIResponsesProvider, _OpenAIClient

_CODEX_BASE_URL = "https://chatgpt.com/backend-api/codex"


class _Login:
    """One ChatGPT login, shared by the providers of every model that uses it.

    Its refresh token works once, so the providers refresh it together.
    """

    __slots__ = ("__weakref__", "credential", "lock")

    def __init__(self, credential: CodexOAuthCredential) -> None:
        self.credential = credential
        self.lock = asyncio.Lock()


# By saved credential, in memory only, while a provider uses the login.
_LOGINS: WeakValueDictionary[CodexOAuthCredential, _Login] = WeakValueDictionary()


class CodexSubscriptionProvider(OpenAIResponsesProvider):
    """Use a Daita-owned ChatGPT OAuth session through Responses.

    The provider performs only model-wire translation and token refresh. Daita's
    normal transcript loop remains the sole owner of tool execution.
    """

    def __init__(
        self,
        model: str,
        *,
        credential: str,
        max_output_tokens: int | None = None,
        reasoning_effort: str | None = None,
        credential_updater: Callable[[str], Awaitable[None]] | None = None,
        client: _OpenAIClient | None = None,
    ) -> None:
        try:
            oauth = CodexOAuthCredential.from_secret(credential)
        except ValueError as error:
            raise ValueError("Codex subscription credential is invalid") from error
        if credential_updater is not None and not callable(credential_updater):
            raise TypeError("credential_updater must be callable")
        super().__init__(
            model,
            api_key=oauth.access_token,
            max_output_tokens=max_output_tokens,
            reasoning_effort=reasoning_effort,
            client=client,
        )
        self._login = _LOGINS.setdefault(oauth, _Login(oauth))
        self._credential_updater = credential_updater

    @property
    def provider_id(self) -> str:
        return f"codex:{self.model}"

    def has_complete_pricing(self, request: ModelRequest) -> bool:
        if not isinstance(request, ModelRequest):
            raise TypeError("request must be a canonical ModelRequest")
        return False

    @property
    def client(self) -> _OpenAIClient:
        if self._close.started:
            raise RuntimeError("Codex subscription provider is closed")
        if self._client is None:
            try:
                from openai import AsyncOpenAI
            except ImportError as error:
                raise ImportError(
                    "Daita's OpenAI runtime dependency is unavailable. "
                    f"{repair_guidance()}"
                ) from error
            self._client = cast(
                _OpenAIClient,
                AsyncOpenAI(
                    api_key=self._login.credential.access_token,
                    base_url=_CODEX_BASE_URL,
                    default_headers={
                        "ChatGPT-Account-ID": self._login.credential.account_id,
                        "OpenAI-Beta": "responses=experimental",
                        "User-Agent": "daita",
                        "originator": "daita",
                    },
                    timeout=transport_timeout(),
                    max_retries=0,
                ),
            )
        return super().client

    async def _generate(
        self, request: ModelRequest, attempt: AttemptLifecycle
    ) -> ModelResponse:
        attempt.observable = True
        completed = None
        async with closing_stream(super()._stream(request, attempt)) as events:
            async for event in events:
                if isinstance(event, ModelStreamCompleted):
                    completed = attempt.response(event.response)
                    break
        if completed is None:
            raise ModelProviderError(
                ProviderErrorCode.MALFORMED_RESPONSE,
                "Codex stream ended without a terminal response",
            )
        attempt.check_execution()
        return completed

    async def _ensure_current_credential(self, attempt: AttemptLifecycle) -> None:
        login = self._login
        if (
            not login.credential.needs_refresh
            and self._api_key == login.credential.access_token
        ):
            return
        try:
            async with asyncio.timeout_at(attempt.request.attempt_deadline):
                await login.lock.acquire()
        except TimeoutError:
            attempt.check_execution()
            raise
        try:
            if login.credential.needs_refresh:
                refreshed = await attempt.run_native(
                    refresh_codex_subscription(login.credential)
                )
                attempt.check_execution()
                updater = self._credential_updater
                if updater is not None:
                    try:
                        # Credential persistence is caller-task work; it never enters
                        # a potentially unresolved native-task owner.
                        async with asyncio.timeout_at(attempt.request.attempt_deadline):
                            await updater(refreshed.to_secret())
                        attempt.check_execution()
                    except asyncio.CancelledError:
                        raise
                    except Exception as error:
                        raise ModelProviderError(
                            ProviderErrorCode.CONFIGURATION_ERROR,
                            "Daita could not persist the refreshed Codex login",
                        ) from error
                login.credential = refreshed
                _LOGINS[refreshed] = login
            # This provider or another model's may have refreshed the login.
            if self._api_key != login.credential.access_token:
                self._api_key = login.credential.access_token
                previous_client = self._client
                if self._owns_client and previous_client is not None:
                    await await_cleanup(
                        asyncio.create_task(previous_client.close()),
                        deadline=min(
                            cast(float, attempt.request.attempt_deadline),
                            shutdown_deadline(
                                seconds=attempt.policy.cleanup_timeout_seconds
                            ),
                        ),
                        owner=self._native_owner,
                    )
                    self._client = None
        finally:
            login.lock.release()

    def _request_arguments(self, request: ModelRequest) -> dict[str, object]:
        arguments = super()._request_arguments(request)
        # The ChatGPT Codex surface streams Responses and does not accept the
        # API-billing controls Daita applies to pay-as-you-go OpenAI requests.
        arguments.pop("service_tier", None)
        arguments.pop("max_output_tokens", None)

        native_input = arguments.get("input")
        if isinstance(native_input, list):
            # The first system message becomes the request instructions. Later
            # system messages, such as a machine run's start instruction, stay
            # in place as developer messages: the surface rejects an empty
            # input, and a machine run has no user message to carry.
            instructions: str | None = None
            retained: list[object] = []
            for item in native_input:
                if (
                    isinstance(item, Mapping)
                    and item.get("role") == "system"
                    and isinstance(item.get("content"), str)
                ):
                    if instructions is None:
                        instructions = cast(str, item["content"])
                    else:
                        retained.append({**item, "role": "developer"})
                else:
                    retained.append(item)
            if instructions is not None:
                arguments["instructions"] = instructions
                arguments["input"] = retained
        if request.tools:
            arguments["tool_choice"] = "auto"
        cache_key = arguments.get("prompt_cache_key")
        if isinstance(cache_key, str):
            # The ChatGPT Codex surface keys its prompt cache on the session
            # header, not prompt_cache_key; without it nothing is cached.
            arguments["extra_headers"] = {"session_id": cache_key}
        return arguments

    async def _admit_request(
        self,
        request: ModelRequest,
        arguments: dict[str, object],
        attempt: AttemptLifecycle,
        *,
        requested_at: datetime,
    ) -> int | None:
        await self._ensure_current_credential(attempt)
        # ChatGPT's subscription endpoint has neither the API token-count
        # resource nor a wire output cap. Retain usage-based loop stopping;
        # never send subscription credentials to the public counting endpoint.
        bound_request_output(
            request,
            input_tokens=None,
            maximum_output_tokens=self._max_output_tokens or 1024,
        )
        return None

    def _decode_response(
        self,
        response: object,
        *,
        requested_at: datetime | None = None,
        canonical_ids_by_index: Mapping[int, str] | None = None,
        canonical_ids_by_provider_call_id: Mapping[str, str] | None = None,
    ) -> ModelResponse:
        decoded = super()._decode_response(
            response,
            requested_at=requested_at,
            canonical_ids_by_index=canonical_ids_by_index,
            canonical_ids_by_provider_call_id=canonical_ids_by_provider_call_id,
        )
        metadata = dict(decoded.provider_metadata)
        metadata.pop("pricing_dimensions", None)
        metadata.update(
            {
                "auth_mode": "subscription",
                "transport": "chatgpt_responses",
            }
        )
        return replace(
            decoded,
            usage=replace(
                decoded.usage,
                cost_estimate=CostEstimate.unavailable("subscription_billing"),
            ),
            provider_metadata=metadata,
        )


__all__ = ["CodexSubscriptionProvider"]
