"""A secret given on an approval card reaches the run, never the event stream."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any

import pytest

from daita import AlwaysAllow, ApprovalDecision, ApprovalRequest, SecretApproval
from daita._json import FrozenJsonObject
from daita.host.client import _answer
from daita.host.codec import decode, encode
from daita.host.events import EventBus
from daita.host.interactions import InteractionHub, InteractionKind, approval_handler


def _request(secret_label: str | None) -> ApprovalRequest:
    return ApprovalRequest(
        run_id="run-1",
        call_id="call-1",
        tool_name="source_connect",
        capability_id="source.connect",
        arguments=FrozenJsonObject.from_mapping({"connect": "HTTP API"}),
        reason="Connect this HTTP API?",
        secret_label=secret_label,
    )


class _Bus(EventBus):
    def __init__(self) -> None:
        super().__init__()
        self.published: list[Any] = []

    def publish(self, agent: str, event: Any, data: object) -> None:
        self.published.append(data)
        super().publish(agent, event, data)


async def _ask(
    hub: InteractionHub, request: ApprovalRequest, answer: dict[str, object]
) -> ApprovalDecision | AlwaysAllow | SecretApproval:
    handle = approval_handler(hub, "sales", InteractionKind.TOOL_APPROVAL)
    pending = asyncio.create_task(handle(request))
    await asyncio.sleep(0)
    (interaction,) = hub._open["sales"].values()
    hub.answer("sales", interaction.id, answer)
    return await pending


async def test_the_secret_reaches_the_run_but_not_the_published_record() -> None:
    bus = _Bus()
    hub = InteractionHub(bus)
    decision = await _ask(
        hub, _request("API key"), {"decision": "approve", "secret": "k-123"}
    )
    assert decision == SecretApproval("k-123")
    assert "k-123" not in repr(bus.published)


async def test_a_secret_is_refused_where_the_card_asked_for_none() -> None:
    hub = InteractionHub(_Bus())
    handle = approval_handler(hub, "sales", InteractionKind.TOOL_APPROVAL)
    pending = asyncio.create_task(handle(_request(None)))
    await asyncio.sleep(0)
    (interaction,) = hub._open["sales"].values()
    with pytest.raises(ValueError, match="answer must be"):
        hub.answer("sales", interaction.id, {"decision": "approve", "secret": "k"})
    hub.answer("sales", interaction.id, {"decision": "deny"})
    assert await pending is ApprovalDecision.DENY


async def test_always_allow_is_accepted_only_where_the_card_offers_it() -> None:
    offered = replace(_request(None), always_allow="insert rows in public.daily")
    answer: dict[str, object] = {"decision": "always_allow"}
    assert (
        await _ask(InteractionHub(_Bus()), offered, answer)
        is ApprovalDecision.ALWAYS_ALLOW
    )
    assert decode(encode(offered)) == offered
    with pytest.raises(ValueError, match="answer must be"):
        await _ask(InteractionHub(_Bus()), _request(None), answer)


async def test_an_action_answer_names_only_the_calls_own_arguments() -> None:
    offered = replace(
        _request(None),
        always_allow="call post_message on Slack",
        always_allow_arguments=("channel", "text"),
    )

    async def person(request: ApprovalRequest) -> AlwaysAllow:
        del request
        return AlwaysAllow(("text",))

    sent = await _answer(InteractionKind.TOOL_APPROVAL, person, {"approval": offered})
    assert await _ask(InteractionHub(_Bus()), offered, sent) == AlwaysAllow(("text",))
    assert decode(encode(offered)) == offered
    for names in (["other"], "text", ["text", "text"], [["text"]]):
        with pytest.raises(ValueError):
            await _ask(
                InteractionHub(_Bus()),
                offered,
                {"decision": "always_allow", "may_change": names},
            )


async def test_the_client_sends_the_secret_only_with_an_approval() -> None:
    async def gives_key(request: ApprovalRequest) -> SecretApproval:
        del request
        return SecretApproval("k-123")

    async def denies(request: ApprovalRequest) -> ApprovalDecision:
        del request
        return ApprovalDecision.DENY

    request = {"approval": _request("API key")}
    assert await _answer(InteractionKind.TOOL_APPROVAL, gives_key, request) == {
        "decision": "approve",
        "secret": "k-123",
    }
    assert await _answer(InteractionKind.TOOL_APPROVAL, denies, request) == {
        "decision": "deny"
    }
