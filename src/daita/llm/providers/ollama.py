"""Configure the OpenAI-compatible chat adapter for local Ollama and Ollama Cloud."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from typing import cast

from ..discovery import (
    DiscoveredModel,
    admissible_limits,
    admissible_model_id,
    clean_label,
    fetch_bounded,
    prefilled_output_tokens,
    published_limits,
)
from ..models import ModelRequest
from ..provider_definitions import reasoning_efforts, supports_builtin_request_policy
from .openai_compatible.adapter import (
    OpenAICompatibleProvider,
    _OpenAICompatibleClient,
    _validate_base_url,
)

OLLAMA_CLOUD_BASE_URL = "https://ollama.com/v1"
_DETAIL_REQUESTS = 8
_LOAD_SECONDS = 300.0
# What Ollama recommends for agents: https://docs.ollama.com/context-length
_RECOMMENDED_CONTEXT_TOKENS = 64_000


class OllamaProvider(OpenAICompatibleProvider):
    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://127.0.0.1:11434/v1",
        api_key: str = "ollama",
        max_tokens: int = 1_024,
        client: _OpenAICompatibleClient | None = None,
        id_factory: Callable[[str], str] | None = None,
    ) -> None:
        super().__init__(
            model,
            provider="ollama",
            base_url=_validate_base_url(base_url, loopback_only=True),
            api_key=api_key,
            max_tokens=max_tokens,
            client=client,
            id_factory=id_factory,
        )


class OllamaCloudProvider(OpenAICompatibleProvider):
    """Ollama's hosted models, called directly with an Ollama API key."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = OLLAMA_CLOUD_BASE_URL,
        max_tokens: int = 1_024,
        reasoning_effort: str | None = None,
        client: _OpenAICompatibleClient | None = None,
        id_factory: Callable[[str], str] | None = None,
    ) -> None:
        super().__init__(
            model,
            provider="ollama-cloud",
            base_url=base_url,
            api_key=api_key,
            max_tokens=max_tokens,
            client=client,
            id_factory=id_factory,
        )
        if reasoning_effort is not None and reasoning_effort not in reasoning_efforts(
            "ollama-cloud", self.model
        ):
            raise ValueError("unsupported Ollama Cloud reasoning_effort")
        self._reasoning_effort = reasoning_effort

    def supports_request_policy(self, request: ModelRequest) -> bool:
        return supports_builtin_request_policy("ollama-cloud", request)

    def _request_arguments(self, request: ModelRequest) -> dict[str, object]:
        arguments = super()._request_arguments(request)
        if self._reasoning_effort is not None:
            arguments["reasoning_effort"] = self._reasoning_effort
        return arguments


def _native_url(base_url: str) -> str:
    return _validate_base_url(base_url, loopback_only=True).removesuffix("/v1")


async def _models(url: str) -> list[Mapping[str, object]]:
    return [
        item
        for item in json.loads(await fetch_bounded(url))["models"]
        if isinstance(item, Mapping) and admissible_model_id(item.get("name"))
    ]


def _context(model: Mapping[str, object]) -> int | None:
    value = model.get("context_length")
    return value if type(value) is int else None


async def list_models(base_url: str) -> tuple[DiscoveredModel, ...]:
    """List installed models that can call tools.

    Only a loaded model has limits: Ollama publishes the largest window a model
    supports but usually runs a much smaller one, and cuts longer prompts down
    without an error.
    """

    url = _native_url(base_url)
    try:
        installed = await _models(f"{url}/api/tags")
        running = {item["name"]: item for item in await _models(f"{url}/api/ps")}
    except Exception:
        raise ValueError(
            f"Ollama did not answer at {url}. Start Ollama, then retry."
        ) from None
    rows: list[DiscoveredModel] = []
    for item in installed:
        capabilities = item.get("capabilities")
        # Older versions report none; validation still proves tool support.
        if isinstance(capabilities, list) and "tools" not in capabilities:
            continue
        model_id = str(item["name"])
        context = _context(running.get(model_id, {}))
        # Ollama has no output limit of its own: keep most of the window for input.
        output = None if context is None else context // 4
        limits = admissible_limits(context, output)
        details = item.get("details")
        family = details.get("family") if isinstance(details, Mapping) else None
        rows.append(
            DiscoveredModel(
                model_id=model_id,
                name=model_id,
                vendor=clean_label(family, "Local"),
                limits_from=None if limits is None else "Ollama",
                context_window_tokens=None if limits is None else limits[0],
                max_output_tokens=None if limits is None else limits[1],
            )
        )
    if not rows:
        raise ValueError(
            "No installed Ollama model can call tools, which Daita needs. Run "
            "`ollama pull` with one from https://ollama.com/search?c=tools, then retry."
        )
    return tuple(rows)


async def list_cloud_models(base_url: str) -> tuple[DiscoveredModel, ...]:
    """List hosted models that can call tools, by name. Needs no API key."""

    url = _validate_base_url(base_url).removesuffix("/v1")
    slots = asyncio.Semaphore(_DETAIL_REQUESTS)

    async def details(model_id: str) -> Mapping[str, object]:
        async with slots:
            try:
                shown = json.loads(
                    await fetch_bounded(f"{url}/api/show", {"model": model_id})
                )
            except Exception:
                return {}  # The model stays listed; setup asks for its limits.
        return shown if isinstance(shown, Mapping) else {}

    try:
        names = sorted(
            str(item["name"])
            for item in await _models(f"{url}/api/tags")
            if "tools" in cast(list[object], item.get("capabilities") or ())
        )
    except Exception:
        raise ValueError(
            "Ollama Cloud could not list its models. Check the connection, or enter "
            "a model ID instead."
        ) from None
    # Ollama publishes no output limit, so that one number comes from models.dev.
    published, shown = await asyncio.gather(
        published_limits("ollama-cloud"),
        asyncio.gather(*(details(name) for name in names)),
    )
    return tuple(
        _cloud_row(name, item, published.get(name))
        for name, item in zip(names, shown, strict=True)
    )


def _cloud_row(
    name: str, shown: Mapping[str, object], published: tuple[int, int] | None
) -> DiscoveredModel:
    info = shown.get("model_info")
    context = next(
        (
            value
            for key, value in (info.items() if isinstance(info, Mapping) else ())
            if isinstance(key, str) and key.endswith(".context_length")
        ),
        None,
    )
    limits = admissible_limits(context, None if published is None else published[1])
    thinking = shown.get("thinking")
    values = thinking.get("values") if isinstance(thinking, Mapping) else None
    # `false` means thinking can be turned off, which requests spell "none".
    accepted = (
        {"none" if value is False else value for value in values if value is not True}
        if isinstance(values, list)
        else set()
    )
    details = shown.get("details")
    family = details.get("family") if isinstance(details, Mapping) else None
    return DiscoveredModel(
        model_id=name,
        name=name,
        vendor=clean_label(family, "Ollama"),
        limits_from=None if limits is None else "Ollama and models.dev",
        context_window_tokens=None if limits is None else limits[0],
        max_output_tokens=None if limits is None else prefilled_output_tokens(*limits),
        reasoning_efforts=tuple(
            level for level in reasoning_efforts("ollama-cloud") if level in accepted
        ),
    )


def _runs_in_the_cloud(model: str) -> bool:
    """Local Ollama passes models tagged like `gemma4:cloud` on to ollama.com."""

    tag = model.partition(":")[2]
    return tag == "cloud" or tag.endswith("-cloud")


async def context_warning(base_url: str, model: str) -> str | None:
    """Load a model as requests will, and warn when its window is too small.

    Requests cannot ask Ollama for a larger window, and a model another program
    loaded with one is reloaded with the default, so only this load is the truth.
    """

    import httpx

    if _runs_in_the_cloud(model):
        return (
            "This model runs on Ollama's servers, not on this computer: your prompts "
            "and the data Daita reads are sent there. Choose an installed model to "
            "keep them here, or the Ollama Cloud provider to use hosted models."
        )
    url = _native_url(base_url)
    try:
        async with httpx.AsyncClient(timeout=_LOAD_SECONDS) as client:
            response = await client.post(f"{url}/api/generate", json={"model": model})
            response.raise_for_status()
        running = {item["name"]: item for item in await _models(f"{url}/api/ps")}
        installed = {item["name"]: item for item in await _models(f"{url}/api/tags")}
    except Exception:
        return (
            "Ollama could not load this model. It may need more memory than this "
            "computer has free; try a smaller one."
        )
    context = _context(running.get(model, {}))
    if context is None or context >= _RECOMMENDED_CONTEXT_TOKENS:
        return None
    details = installed.get(model, {}).get("details")
    largest = _context(details) if isinstance(details, Mapping) else None
    if largest is not None and context >= largest:
        return (
            f"This model's context window is {context:,} tokens at most. Ollama "
            f"recommends {_RECOMMENDED_CONTEXT_TOKENS:,} for agents; choose a model "
            "with a larger one for longer work."
        )
    return (
        f"Ollama runs this model with only {context:,} tokens of context; agents "
        f"need about {_RECOMMENDED_CONTEXT_TOKENS:,}. Raise the context length in "
        "the Ollama app's settings or with OLLAMA_CONTEXT_LENGTH, restart Ollama, "
        "then choose the model again."
    )


__all__ = [
    "OLLAMA_CLOUD_BASE_URL",
    "OllamaCloudProvider",
    "OllamaProvider",
    "context_warning",
    "list_cloud_models",
    "list_models",
]
