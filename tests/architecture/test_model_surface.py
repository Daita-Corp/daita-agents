"""The model-facing surface is snapshotted and gated on a live smoke record.

Scripted models replay old behaviour, so a changed tool description, schema,
guidance text or result shape passes every deterministic test. The snapshot
makes such a change deliberate; the record makes it reach a live smoke run on
the subscription or API billing before merge. See docs/TESTING.md, "Model-surface gate".
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest

from daita import Agent, LocalWorkspace
from daita.capabilities import ApprovalDecision, ApprovalRequest
from daita.llm.models import FinishReason, ModelProfile, ModelResponse, ToolCall
from daita.llm.providers.mock import MockModelProvider
from daita.loop.models import LoopExitKind
from daita.workspace import LocalFileAccess
from scripts import live_smoke
from tests.support.model_surface import (
    DIGEST_PATH,
    SNAPSHOT_PATH,
    UPDATE_COMMAND,
    capture_requests,
    committed_digest,
    compute_surface_text,
    describe_changes,
    digest_text,
    identity_leaks,
    model_visible_text,
)
from tests.support.paths import REPO_ROOT

DIGEST = "sha256:" + "a" * 64
CASES = ("tests/live/a.py::test_a",)


def test_model_surface_snapshot_is_current() -> None:
    current = compute_surface_text()
    committed = SNAPSHOT_PATH.read_text(encoding="utf-8")
    if committed != current:
        changes = "\n".join(
            f"  - {line}" for line in describe_changes(committed, current)
        )
        pytest.fail(
            f"The model-facing surface changed:\n{changes}\n"
            f"Review the diff, then run: {UPDATE_COMMAND}\n"
            "A changed surface also needs a live smoke run before merge.",
            pytrace=False,
        )
    assert committed_digest() == digest_text(
        committed
    ), f"{DIGEST_PATH.name} does not match the snapshot; run {UPDATE_COMMAND}"


def test_model_never_sees_an_id_or_a_handle() -> None:
    """Sources are named by display name, tables and files by native name.

    Every tool definition, instruction paragraph, tool call and rendered tool
    result of the fixture run (including toolbox_inspect contracts and the
    catalog context) is free of IDs and handles; the resolver maps names back.
    """

    requests, definitions = capture_requests()
    assert any(
        "toolbox_inspect" in text
        for request in requests
        for text in model_visible_text(request)
    )
    assert len(requests) >= 4 and identity_leaks(requests, definitions) == []


def test_every_array_bound_is_one_all_models_accept() -> None:
    """A Bedrock model refuses the whole request over one array bound above 10,000."""

    def bounds(value: object) -> Iterator[int]:
        if isinstance(value, Mapping):
            for key, item in value.items():
                if key == "maxItems" and isinstance(item, int):
                    yield item
                yield from bounds(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from bounds(item)

    _, definitions = capture_requests()
    too_large = {
        definition.name
        for definition in definitions
        if any(bound > 10_000 for bound in bounds(definition.input_schema))
    }
    assert any(definition.name == "data_write" for definition in definitions)
    assert not too_large


async def test_later_turns_refusals_and_semantic_context_show_only_names(
    tmp_path: Path,
) -> None:
    """History, the system prompt and argument refusals render names as well."""

    database = tmp_path / "shop.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE customers(id INTEGER PRIMARY KEY)")
        connection.execute(
            "CREATE TABLE orders(id INTEGER, status TEXT, "
            "customer_id INTEGER REFERENCES customers(id))"
        )
    connection.close()

    def calls(name: str, arguments: Mapping[str, object]) -> ModelResponse:
        return ModelResponse(
            finish_reason=FinishReason.TOOL_CALLS,
            tool_calls=(ToolCall(f"call-{name}", name, dict(arguments)),),
        )

    subject = {
        "sources": ["shop"],
        "tables": ["main.orders"],
        "fields": [{"table": "main.orders", "field_name": "status"}],
    }
    provider = MockModelProvider(
        (
            calls("toolbox_load", {"tool_names": ["semantic_save", "semantic_view"]}),
            calls("data_query", {"source": "shop", "sql": "SELECT id FROM orders"}),
            calls(
                "semantic_save",
                {
                    "id": "orders-meaning",
                    "kind": "glossary",
                    "statement": "An order is a sale.",
                    "subject": subject,
                    "evidence": [{"kind": "user_assertion"}],
                },
            ),
            calls("semantic_view", {"id": "orders-meaning"}),
            calls("catalog_describe", {}),
            ModelResponse(
                finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=(
                    ToolCall(
                        "joined",
                        "catalog_describe",
                        {"source": "shop", "name": "main.orders"},
                    ),
                ),
            ),
            ModelResponse(
                finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=(ToolCall("no-source", "data_query", {"sql": "SELECT 1"}),),
            ),
            ModelResponse(finish_reason=FinishReason.STOP, text="Saved."),
            ModelResponse(finish_reason=FinishReason.STOP, text="Noted."),
        ),
        provider_id="mock:names",
    )

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        return ApprovalDecision.APPROVE

    agent = await Agent.create(
        "names",
        root=tmp_path / "homes",
        workspace=LocalWorkspace(tmp_path, access=LocalFileAccess.COMPUTER),
        model=provider,
        model_profile=ModelProfile(
            id=provider.provider_id,
            context_window_tokens=200_000,
            max_output_tokens=8_000,
            supports_tools=True,
            supports_parallel_tools=True,
        ),
        approval_handler=approve,
    )
    try:
        await agent.attach_sqlite(database, name="shop")
        learned = await agent.learn("Orders are sales.")
        assert learned.kind is LoopExitKind.COMPLETED, learned
        follow_up = await agent.run(
            "What do orders mean?", conversation_id=learned.conversation_id
        )
        assert follow_up.kind is LoopExitKind.COMPLETED, follow_up
    finally:
        await agent.close()

    assert identity_leaks(provider.requests) == []
    later = "\n".join(model_visible_text(provider.requests[-1]))
    assert 'resources="main.orders"' in later
    assert '{"source":"shop","sql":"SELECT id FROM orders"}' in later
    assert '"source":"This computer"' in later
    during = "\n".join(model_visible_text(provider.requests[-2]))
    assert "Resources: main.orders" in during
    assert "arguments.source is required" in during
    assert '"from":"main.orders"' in during


def test_live_smoke_record_covers_the_current_surface() -> None:
    digest = committed_digest()
    assert digest is not None, f"missing {DIGEST_PATH.name}; run {UPDATE_COMMAND}"
    record = live_smoke.load_record()
    failure = live_smoke.gate_failure(
        record, surface_digest=digest, expected_cases=live_smoke.node_ids()
    )
    if failure is None:
        return
    stale = record is not None and "surface changed" in failure
    if stale and os.environ.get(live_smoke.REQUIRE_ENV) != "1":
        # Developers may change the surface locally; pull requests may not
        # merge it without a recorded live smoke run.
        pytest.skip(f"{failure}\n(enforced when {live_smoke.REQUIRE_ENV}=1)")
    pytest.fail(failure, pytrace=False)


def _record(**changes: object) -> dict[str, object]:
    record: dict[str, object] = {
        "surface_digest": DIGEST,
        "recorded_on": "2026-10-01",
        "cases": {CASES[0]: live_smoke.CASE_PASSED},
    }
    record.update(changes)
    return record


@pytest.mark.parametrize(
    "record,reason",
    [
        (None, "missing"),
        (_record(surface_digest="sha256:" + "b" * 64), "surface changed"),
        (_record(billing="free"), "malformed"),
        (_record(extra="x"), "malformed"),
        (_record(recorded_on="yesterday"), "malformed"),
        (_record(cases={CASES[0]: "failed"}), "malformed"),
        (_record(cases={"tests/live/other.py::test_b": "passed"}), "malformed"),
    ],
)
def test_gate_blocks_missing_stale_and_malformed_records(
    record: dict[str, object] | None, reason: str
) -> None:
    failure = live_smoke.gate_failure(
        record, surface_digest=DIGEST, expected_cases=CASES
    )
    assert failure is not None and reason in failure


def test_gate_accepts_a_passing_record_including_reruns() -> None:
    for outcome in (live_smoke.CASE_PASSED, live_smoke.CASE_PASSED_ON_RERUN):
        record = _record(cases={CASES[0]: outcome})
        assert (
            live_smoke.gate_failure(record, surface_digest=DIGEST, expected_cases=CASES)
            is None
        )
    for billing in live_smoke.BILLING_MODES:
        record = _record(billing=billing)
        assert (
            live_smoke.gate_failure(record, surface_digest=DIGEST, expected_cases=CASES)
            is None
        )


def test_live_smoke_refuses_without_an_explicit_billing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for value in (None, "free"):
        if value is None:
            monkeypatch.delenv(live_smoke.BILLING_ENV, raising=False)
        else:
            monkeypatch.setenv(live_smoke.BILLING_ENV, value)
        assert live_smoke.main(["run"]) == 2
        assert "never picks a billing" in capsys.readouterr().err
    monkeypatch.setenv(live_smoke.BILLING_ENV, live_smoke.API_BILLING)
    monkeypatch.delenv(live_smoke.API_KEY_ENV, raising=False)
    assert live_smoke.main(["run"]) == 2
    assert "needs OPENAI_API_KEY" in capsys.readouterr().err


def test_case_environment_forces_subscription_and_strips_api_keys(
    tmp_path: Path,
) -> None:
    case = live_smoke.CASES[0]
    environment = live_smoke.case_environment(
        case,
        {"OPENAI_API_KEY": "unused", "DAITA_LIVE_BILLING": "api", "PATH": "/bin"},
        tmp_path,
    )
    assert "OPENAI_API_KEY" not in environment
    assert environment["DAITA_LIVE_BILLING"] == "subscription"
    assert environment["PATH"] == "/bin"
    assert all(environment[key] == value for key, value in case.env.items())
    assert Path(environment["DAITA_DATAOPS_REPORT_DIR"]).is_relative_to(tmp_path)


def test_case_environment_on_api_billing_passes_only_the_openai_key(
    tmp_path: Path,
) -> None:
    case = live_smoke.CASES[0]
    environment = live_smoke.case_environment(
        case,
        {
            "OPENAI_API_KEY": "openai-key",
            "ANTHROPIC_API_KEY": "other-key",
            "DAITA_LIVE_BILLING": "subscription",
        },
        tmp_path,
        live_smoke.API_BILLING,
    )
    assert environment["DAITA_LIVE_BILLING"] == "api"
    assert environment["OPENAI_API_KEY"] == "openai-key"
    assert "ANTHROPIC_API_KEY" not in environment
    assert environment["DAITA_LIVE_JOBS_LLM_API_KEY"] == "openai-key"
    assert environment["DAITA_API_FETCH_LIVE_LLM_API_KEY"] == "openai-key"


@pytest.mark.parametrize(
    "attempts,expected,count",
    [
        (["passed"], live_smoke.CASE_PASSED, 1),
        (["failed", "passed"], live_smoke.CASE_PASSED_ON_RERUN, 2),
        (["timed_out", "passed"], live_smoke.CASE_PASSED_ON_RERUN, 2),
        (["failed", "failed"], "failed", 2),
        (["skipped"], "skipped", 1),
        (["not_collected"], "not_collected", 1),
    ],
)
def test_one_rerun_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    attempts: list[str],
    expected: str,
    count: int,
) -> None:
    calls: list[int] = []

    def attempt(
        case: object, number: int, base: object, evidence: object, billing: str
    ) -> str:
        calls.append(number)
        return attempts[number - 1]

    monkeypatch.setattr(live_smoke, "_attempt", attempt)
    assert live_smoke.run_case(live_smoke.CASES[0], {}, tmp_path) == expected
    assert calls == list(range(1, count + 1))


@pytest.mark.parametrize(
    "body,expected",
    [
        ("/>", "passed"),
        ("><failure/></testcase>", "failed"),
        ("><error/></testcase>", "failed"),
        ("><skipped/></testcase>", "skipped"),
        (None, "not_collected"),
    ],
)
def test_junit_outcome_requires_exactly_the_selected_node(
    tmp_path: Path, body: str | None, expected: str
) -> None:
    case = "" if body is None else f'<testcase name="test_case[param]"{body}'
    path = tmp_path / "result.xml"
    path.write_text(f"<testsuites><testsuite>{case}</testsuite></testsuites>")
    assert live_smoke.junit_outcome(path, "tests/live/x.py::test_case[param]") == (
        expected
    )


def test_smoke_list_has_one_case_per_suite_and_every_node_collects() -> None:
    suites = [case.suite for case in live_smoke.CASES]
    nodes = live_smoke.node_ids()
    assert len(set(suites)) == len(suites) and len(set(nodes)) == len(nodes)
    assert all(node.startswith("tests/live/") for node in nodes)
    assert all(
        any(key.startswith("DAITA_RUN_") for key in case.env)
        for case in live_smoke.CASES
    )
    # Collection resolves the exact parametrized IDs without running a case.
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("DAITA_") and not key.endswith("_API_KEY")
    }
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-o",
            "addopts=--strict-markers",
            "-p",
            "no:cacheprovider",
            *nodes,
        ],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    collected = {
        line.strip()
        for line in completed.stdout.splitlines()
        if line.startswith("tests/live/")
    }
    assert collected == set(nodes), completed.stdout
