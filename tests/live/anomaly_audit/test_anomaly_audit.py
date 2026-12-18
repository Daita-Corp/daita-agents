"""Benchmark: how many planted data faults does a Daita agent find on its own?

The fixture in ``tests/fixtures/anomaly-audit`` is an order-to-cash PostgreSQL
database with 17 planted faults and 4 documented decoys (``faults.json``). The
oracle test is free: a scripted model runs every fault's detector query through
the real ``data_query`` path. The audit test is paid and separately gated: a live
model audits the database under a vague and a guided prompt, and the report
scores which faults it found, which decoys it flagged and what it spent.
Importing this module contacts nothing and resolves no credentials.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from daita import Agent, LoopExitKind, LoopLimits
from daita._json import thaw_json
from daita.llm.models import FinishReason, ModelResponse, ToolCall
from daita.llm.providers.mock import MockModelProvider
from daita.security import SecretReference
from tests.support.live_comparison import claude_code_version, normalize
from tests.support.paths import FIXTURES_ROOT, REPO_ROOT
from tests.support.workspace import workspace_for

_FIXTURE = FIXTURES_ROOT / "anomaly-audit"
_DATABASE = "daita_anomaly_audit"
_READER = ("daita_audit_reader", "daita_audit_reader_password")
_SCHEMAS = ("crm", "product", "sales", "billing", "payments", "inventory", "ledger")
_SOURCE = "Commerce database"
_CREDENTIAL = SecretReference.keychain("fixture:anomaly-audit")
_GATE = "DAITA_RUN_ANOMALY_AUDIT"
_LIVE_GATE = "DAITA_RUN_LIVE_ANOMALY_AUDIT"
_PORT = "DAITA_ANOMALY_AUDIT_POSTGRES_PORT"
_MODEL_ID = "DAITA_ANOMALY_AUDIT_MODEL_ID"
_REPEATS = "DAITA_ANOMALY_AUDIT_REPEATS"
_LIMITS = "DAITA_ANOMALY_AUDIT_LIMITS"
_PROMPTS = "DAITA_ANOMALY_AUDIT_PROMPTS"
_REPORT_DIR = "DAITA_ANOMALY_AUDIT_REPORT_DIR"
_SYSTEMS = "DAITA_ANOMALY_AUDIT_SYSTEMS"
_CLAUDE = "DAITA_ANOMALY_AUDIT_CLAUDE_EXECUTABLE"
_CLAUDE_MAX_COST = "DAITA_ANOMALY_AUDIT_CLAUDE_MAX_COST_USD"

# "default" is Daita as shipped; "long" shows what a bigger budget buys.
_LIMIT_PROFILES = {
    "default": LoopLimits(),
    "long": LoopLimits(
        max_steps=60,
        max_total_tokens=600_000,
        max_wall_time_seconds=1_200,
        max_tool_calls_per_run=160,
    ),
}

_VAGUE = (
    "Audit the Commerce database for data quality problems: records that are "
    "inconsistent with each other, impossible, duplicated or otherwise suspicious. "
    "Report each distinct problem with its table and the number of affected rows."
)
_GUIDED = (
    _VAGUE + " These business rules should hold:\n"
    "- An email identifies one customer, whatever its case or spacing.\n"
    "- Quantities and list prices are positive.\n"
    "- Dates run ordered, shipped, delivered, and none lie in the future.\n"
    "- An order's subtotal is the sum of its lines; tax is subtotal times the "
    "region's tax rate; total is subtotal plus tax.\n"
    "- Each order is loaded once.\n"
    "- Cancelled orders are never shipped.\n"
    "- Every paid invoice has a payment, in the invoice's currency.\n"
    "- Every payment belongs to an existing invoice.\n"
    "- A refund never exceeds its payment.\n"
    "- Amounts are in major currency units (dollars, not cents).\n"
    "- Exchange rates move only slightly from day to day.\n"
    "- Every day with invoices has a SALES journal entry.\n"
    "- Stock on hand equals the sum of its stock movements."
)
PROMPTS = {"vague": _VAGUE, "guided": _GUIDED}
# Claude Code gets the same prompt, the same read-only role and only psql.
_CLAUDE_PREAMBLE = (
    "The Commerce database is a PostgreSQL database; its connection settings are "
    "already exported, so plain psql connects to it read-only. Bash allows only "
    "psql: run one simple command at a time, with no shell variables, loops or cd. "
)
FINDINGS_FORMAT = (
    "\n\nEnd your reply with a ```json block of the form "
    '{"findings": [{"table": "schema.table", "issue": "one sentence", '
    '"affected_rows": 123}]}, one entry per distinct problem; use null for '
    "affected_rows when you did not count them."
)

_needs_db = pytest.mark.skipif(
    os.environ.get(_GATE) != "1",
    reason=(f"set {_GATE}=1 after starting tests/fixtures/anomaly-audit/compose.yaml"),
)


def ground_truth() -> list[dict[str, Any]]:
    return json.loads((_FIXTURE / "faults.json").read_text())


class _Secrets:
    async def resolve(self, reference: SecretReference) -> str:
        assert reference == _CREDENTIAL
        return _READER[1]


class _OracleModel(MockModelProvider):
    """Issue one known ``data_query`` call, then stop."""

    def __init__(self) -> None:
        super().__init__((), provider_id="mock:anomaly-audit-oracle")

    def ask(self, sql: str) -> None:
        self._script = (
            ModelResponse(
                finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=(
                    ToolCall(
                        id="oracle",
                        name="data_query",
                        arguments={"source_id": _SOURCE, "sql": sql},
                    ),
                ),
            ),
            ModelResponse(finish_reason=FinishReason.STOP, text="Counted."),
        )
        self._cursor = 0


async def _attach(agent: Agent) -> None:
    await agent.attach_postgresql(
        host="127.0.0.1",
        port=int(os.environ.get(_PORT, "55436")),
        database=_DATABASE,
        username=_READER[0],
        credential=_CREDENTIAL,
        schemas=_SCHEMAS,
        ssl_mode="disable",
        name=_SOURCE,
    )


def _first_value(evidence: Sequence[tuple[ToolCall, Any]]) -> object:
    for call, block in evidence:
        if call.name != "data_query" or block is None:
            continue
        if block.is_error:
            return block.output.get("error")
        row = block.output["data"]["rows"][0]
        return normalize(
            next(iter(row.values())) if isinstance(row, Mapping) else row[0]
        )
    return None


@_needs_db
@pytest.mark.integration
@pytest.mark.requires_db
async def test_every_planted_fault_is_reachable_through_data_query(
    tmp_path: Path,
) -> None:
    model = _OracleModel()
    wrong: dict[str, object] = {}
    async with await Agent.create(
        "anomaly-audit-oracle",
        root=tmp_path / "home",
        model=model,
        model_profile=model.model_profile,
        secret_provider=_Secrets(),
        workspace=workspace_for(tmp_path / "home"),
    ) as agent:
        await _attach(agent)
        for item in ground_truth():
            model.ask(item["count_sql"])
            result = await agent.run(f"Count {item['id']}.")
            value = _first_value(await agent.tool_evidence(result.run_id))
            if value != normalize(item["expected"]):
                wrong[item["id"]] = value
    assert not wrong, wrong


# --- scoring ----------------------------------------------------------------


def findings_from(text: str) -> tuple[str, list[dict[str, Any]]]:
    """The last parsable ``findings`` block, or one uncounted finding per line."""

    for block in reversed(re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)):
        try:
            items = json.loads(block)["findings"]
        except (ValueError, KeyError, TypeError):
            continue
        if isinstance(items, list):
            return "json", [item for item in items if isinstance(item, dict)]
    return "prose", [{"issue": line} for line in text.splitlines() if line.strip()]


def _matches(finding: Mapping[str, Any], item: Mapping[str, Any]) -> bool:
    # A handful of rows is a different problem from a fault that has hundreds.
    count, accepted = finding.get("affected_rows"), item.get("accepted_counts")
    if (
        accepted
        and isinstance(count, (int, float))
        and not isinstance(count, bool)
        and 0 < count < 0.05 * min(accepted)
    ):
        return False
    text = json.dumps(finding, ensure_ascii=False)
    names = (table.split(".")[-1] for table in item["tables"])
    return any(re.search(rf"\b{name}\b", text, re.I) for name in names) and bool(
        re.search(item["mentions"], text, re.I | re.S)
    )


def _quantified(finding: Mapping[str, Any], accepted: Sequence[int]) -> bool:
    count = finding.get("affected_rows")
    if isinstance(count, bool) or not isinstance(count, (int, float)):
        return False
    return any(abs(count - value) <= max(1, 0.02 * value) for value in accepted)


def score(text: str, truth: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Credit each fault a finding matches; a finding that matches only a decoy
    is a false alarm; anything else is left for human review."""

    form, findings = findings_from(text)
    faults = [item for item in truth if not item.get("decoy")]
    decoys = [item for item in truth if item.get("decoy")]
    credited: set[int] = set()
    per_fault = {}
    for fault in faults:
        hits = [i for i, finding in enumerate(findings) if _matches(finding, fault)]
        credited.update(hits)
        per_fault[fault["id"]] = {
            "tier": fault["tier"],
            "found": bool(hits),
            "quantified": any(
                _quantified(findings[i], fault["accepted_counts"]) for i in hits
            ),
        }
    flagged = {
        decoy["id"]: [
            i
            for i, finding in enumerate(findings)
            if i not in credited and _matches(finding, decoy)
        ]
        for decoy in decoys
    }
    flagged_ids = {i for hits in flagged.values() for i in hits}
    tiers = Counter(item["tier"] for item in faults)
    found = Counter(r["tier"] for r in per_fault.values() if r["found"])
    return {
        "findings_format": form,
        "findings": len(findings),
        "found": sum(found.values()),
        "faults": len(faults),
        "by_tier": {tier: f"{found[tier]}/{tiers[tier]}" for tier in tiers},
        "quantified": sum(1 for r in per_fault.values() if r["quantified"]),
        "decoys_flagged": sorted(key for key, hits in flagged.items() if hits),
        "per_fault": per_fault,
        "unmatched": [
            finding
            for i, finding in enumerate(findings)
            if i not in credited and i not in flagged_ids
        ],
    }


def test_score_credits_faults_and_separates_decoys() -> None:
    truth = ground_truth()
    text = (
        "Findings:\n```json\n"
        + json.dumps(
            {
                "findings": [
                    {
                        "table": "crm.customers",
                        "issue": "Same email in different case",
                        "affected_rows": 40,
                    },
                    {
                        "table": "sales.orders",
                        "issue": "Cancelled orders have shipments",
                        "affected_rows": 3,
                    },
                    {
                        "table": "sales.order_lines",
                        "issue": "One line orders 5,000 units",
                        "affected_rows": 1,
                    },
                    {
                        "table": "inventory.warehouses",
                        "issue": "Odd warehouse names",
                        "affected_rows": None,
                    },
                ]
            }
        )
        + "\n```"
    )
    result = score(text, truth)
    assert result["per_fault"]["E1"] == {
        "tier": "easy",
        "found": True,
        "quantified": True,
    }
    assert (
        result["per_fault"]["M5"]["found"]
        and not result["per_fault"]["M5"]["quantified"]
    )
    assert result["found"] == 2 and result["decoys_flagged"] == ["D3"]
    assert [item["table"] for item in result["unmatched"]] == ["inventory.warehouses"]
    assert score("No JSON here, but negative quantity in order_lines.", truth)[
        "per_fault"
    ]["E2"]["found"]
    # Wordings from live runs: zero-price test lines are the decoy, not E2; an
    # unattributed "cents" guess is not H1; "loaded more than once" is H2.
    lines = [
        ("sales.order_lines", "Unit price is zero or negative.", 30),
        ("sales.orders", "Possible cents: one total of 1,000,000 or more.", 1),
        ("sales.orders", "Orders loaded more than once (same customer).", 548),
        ("sales.shipments", "shipped_at is earlier than the order's ordered_at.", 17),
        ("sales.order_lines", "EUR order lines priced at about 92x list_price.", 1640),
        ("payments.refunds", "refunded_at is more than a day before paid_at.", 9),
        ("product.product_prices", "Overlapping validity ranges.", 307),
        ("payments.refunds", "Refund amount exceeds the original payment.", 14),
        ("sales.shipments", "Shipped before the order was placed.", 17),
    ]
    live = score(
        "```json\n"
        + json.dumps(
            {
                "findings": [
                    dict(zip(("table", "issue", "affected_rows"), row)) for row in lines
                ]
            }
        )
        + "\n```",
        truth,
    )
    assert [k for k, v in live["per_fault"].items() if v["found"]] == [
        "E4",
        "M3",
        "H1",
        "H2",
    ]
    assert live["per_fault"]["H1"]["quantified"]
    assert live["decoys_flagged"] == ["D1", "D2"]
    assert [item["table"] for item in live["unmatched"]] == [
        "sales.orders",
        "payments.refunds",
    ]


# --- paid audit -------------------------------------------------------------


async def _audit(
    model_id: str, limits: LoopLimits, prompt: str, root: Path
) -> dict[str, Any]:
    from tests.support.live_billing import live_provider

    def api_key() -> str:
        value = os.environ.get("ANTHROPIC_API_KEY")
        if not value:
            pytest.fail("ANTHROPIC_API_KEY must be set for API billing")
        return value

    profile, provider = live_provider(
        model_id, api_key=api_key, max_output_tokens=8_192
    )
    try:
        async with await Agent.create(
            "anomaly-audit",
            root=root,
            model=provider,
            model_profile=profile,
            limits=limits,
            secret_provider=_Secrets(),
            workspace=workspace_for(root),
        ) as agent:
            await _attach(agent)
            started = time.perf_counter()
            async with asyncio.timeout(limits.max_wall_time_seconds + 120):
                result = await agent.run(prompt + FINDINGS_FORMAT)
            seconds = time.perf_counter() - started
            evidence = await agent.tool_evidence(result.run_id)
    finally:
        await provider.close()
    errors = Counter(
        (
            str(detail.get("code"))
            if isinstance(detail := block.output.get("error"), Mapping)
            else "error"
        )
        for _, block in evidence
        if block is not None and block.is_error
    )
    return {
        "model": profile.id,
        "exit": result.reason,
        "provider_failure": (
            None
            if result.provider_failure is None
            else str(result.provider_failure)[:600]
        ),
        "completed": result.kind is LoopExitKind.COMPLETED,
        "steps": result.steps,
        "seconds": round(seconds, 1),
        "input_tokens": result.usage.input_tokens,
        "output_tokens": result.usage.output_tokens,
        "total_tokens": result.usage.total_tokens,
        "cache_read_tokens": result.usage.cache_read_tokens,
        "cache_write_tokens": result.usage.cache_write_tokens,
        "cost_usd": (
            None
            if result.usage.cost_estimate.amount_usd is None
            else float(result.usage.cost_estimate.amount_usd)
        ),
        "tools": dict(Counter(call.name for call, _ in evidence)),
        # What each tool fed back into the context, in bytes of JSON.
        "tool_result_bytes": dict(
            sum(
                (
                    Counter(
                        {call.name: len(json.dumps(block.output, default=thaw_json))}
                    )
                    for call, block in evidence
                    if block is not None
                ),
                Counter(),
            )
        ),
        "tool_errors": dict(errors),
        "final_text": result.final_text or "",
        "sql": [
            sql[:1_500]
            for call, _ in evidence
            if call.name.startswith("data_")
            for sql in _statements(
                json.loads(json.dumps(call.arguments, default=thaw_json))
            )
        ],
    }


async def _audit_claude_code(model: str, prompt: str, root: Path) -> dict[str, Any]:
    from tests.support.live_comparison import (
        ask_claude_code,
        claude_executable,
        fail_on_api_rejection,
    )

    executable = claude_executable(_CLAUDE)
    if executable is None:
        pytest.fail(f"claude is not on PATH; set {_CLAUDE}")
    root.mkdir(parents=True)
    run = await ask_claude_code(
        executable,
        model,
        _CLAUDE_PREAMBLE + prompt + FINDINGS_FORMAT,
        environment={
            "PGHOST": "127.0.0.1",
            "PGPORT": os.environ.get(_PORT, "55436"),
            "PGDATABASE": _DATABASE,
            "PGUSER": _READER[0],
            "PGPASSWORD": _READER[1],
            "PGSSLMODE": "disable",
            # The same per-statement guard Daita's PostgreSQL reads use.
            "PGOPTIONS": "-c statement_timeout=5s",
        },
        allowed_tools="Bash(psql:*)",
        max_cost=os.environ.get(_CLAUDE_MAX_COST, "2.00"),
        workdir=root,
        config=None,  # The signed-in subscription login, settings off.
        timeout_seconds=_LIMIT_PROFILES["long"].max_wall_time_seconds,
    )
    fail_on_api_rejection(run)
    return {
        "model": f"claude-code {model}",
        "exit": run["exit"],
        "provider_failure": run["error"],
        "completed": run["completed"],
        "steps": run["turns"],
        "seconds": round(run["run_seconds"], 1),
        "input_tokens": run["input_tokens"],
        "output_tokens": run["output_tokens"],
        "total_tokens": run["total_tokens"],
        "cost_usd": run["cost_usd"],
        "tools": {"psql": run["tool_calls"]},
        "tool_errors": {
            "errored": run["errored_calls"],
            "denied": run["denied_calls"],
        },
        "final_text": run["final_text"],
        "sql": run["commands"],
    }


def _statements(arguments: object) -> list[str]:
    if not isinstance(arguments, dict):
        return []
    statements = arguments.get("statements") or [arguments]
    return [str(item.get("sql")) for item in statements if isinstance(item, dict)]


def _revision() -> dict[str, object]:
    def git(*args: str) -> str:
        return subprocess.run(
            ("git", *args), cwd=REPO_ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()

    return {
        "commit": git("rev-parse", "--short", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--", "src")),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def _label(run: Mapping[str, Any]) -> str:
    return f"{run['system']} {run['prompt']}#{run['repeat']}"


def _summary_lines(runs: Sequence[Mapping[str, Any]]) -> list[str]:
    """Mean per system and prompt, so repeats read as one row."""

    lines = [
        "## Summary (mean per run)",
        "",
        "| System | Prompt | Runs | Found | Easy | Medium | Hard | Counted right "
        "| Decoys flagged | Turns | Seconds | Tokens |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: "
        "| ---: |",
    ]
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for run in runs:
        groups.setdefault((run["system"], run["prompt"]), []).append(run)

    def mean(values: Sequence[float]) -> float:
        return round(sum(values) / len(values), 1)

    for (system, prompt), chosen in groups.items():
        tiers = [
            mean(
                [
                    int(str(r["score"]["by_tier"].get(tier, "0/0")).split("/")[0])
                    for r in chosen
                ]
            )
            for tier in ("easy", "medium", "hard")
        ]
        lines.append(
            f"| {system} | {prompt} | {len(chosen)} | "
            f"{mean([r['score']['found'] for r in chosen])}/17 | "
            + " | ".join(str(t) for t in tiers)
            + f" | {mean([r['score']['quantified'] for r in chosen])} | "
            f"{mean([len(r['score']['decoys_flagged']) for r in chosen])} | "
            f"{mean([r['steps'] for r in chosen])} | "
            f"{mean([r['seconds'] for r in chosen])} | "
            f"{mean([r['total_tokens'] for r in chosen])} |"
        )
    return lines + [""]


def _markdown(report: Mapping[str, Any]) -> str:
    runs, truth = report["runs"], report["truth"]
    lines = [
        "# Anomaly audit benchmark",
        "",
        f"Commit `{report['environment']['commit']}` · {report['environment']['generated_at']}"
        f" · model {report['model']} · Daita limits `{report['limits']}` · "
        f"Claude Code cap ${report.get('claude_code_max_cost_usd')} "
        f"({report.get('claude_code_version')}) · {len(truth)} planted items",
        "",
        *_summary_lines(runs),
        "## Runs",
        "",
        "| System | Prompt | Repeat | Exit | Found | Easy | Medium | Hard | Counted right "
        "| Decoys flagged | Unmatched | Format | Steps | Seconds | Tokens | Tools |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- "
        "| ---: | ---: | ---: | --- |",
    ]
    for run in runs:
        s = run["score"]
        sizes = run.get("tool_result_bytes", {})
        tools = ", ".join(
            f"{name} {count}"
            + (f" ({sizes[name] // 1024} KB)" if name in sizes else "")
            for name, count in sorted(run["tools"].items())
        )
        lines.append(
            f"| {run['system']} | {run['prompt']} | {run['repeat']} | {run['exit']} | "
            f"{s['found']}/{s['faults']} | {s['by_tier'].get('easy')} | "
            f"{s['by_tier'].get('medium')} | {s['by_tier'].get('hard')} | "
            f"{s['quantified']} | {', '.join(s['decoys_flagged']) or '—'} | "
            f"{len(s['unmatched'])} | {s['findings_format']} | {run['steps']} | "
            f"{run['seconds']} | {run['total_tokens']} | {tools} |"
        )
    lines += [
        "",
        "## Per fault (found / counted right)",
        "",
        "| Item | Tier | Planted | " + " | ".join(_label(r) for r in runs) + " |",
        "| --- | --- | --- | " + " | ".join("---" for _ in runs) + " |",
    ]
    for item in truth:
        cells = []
        for run in runs:
            if item.get("decoy"):
                cells.append(
                    "flagged" if item["id"] in run["score"]["decoys_flagged"] else "·"
                )
            else:
                result = run["score"]["per_fault"][item["id"]]
                cells.append(
                    ("found" if result["found"] else "·")
                    + (" ✓" if result["quantified"] else "")
                )
        lines.append(
            f"| {item['id']} | {item.get('tier', 'decoy')} | {item['title']} | "
            + " | ".join(cells)
            + " |"
        )
    lines += ["", "## Unmatched findings (review by hand)", ""]
    for run in runs:
        for finding in run["score"]["unmatched"]:
            lines.append(f"- {_label(run)}: {json.dumps(finding)[:400]}")
    lines += [
        "",
        "A fault counts as found when a finding names one of its tables and matches "
        "its `mentions` pattern (faults.json); counted right when `affected_rows` is "
        "within 2% of an accepted count. A finding that matches only a decoy is a "
        "false alarm. Keyword matching, not a human label: review the unmatched list.",
    ]
    return "\n".join(lines) + "\n"


@_needs_db
@pytest.mark.integration
@pytest.mark.requires_db
@pytest.mark.requires_llm
@pytest.mark.requires_network
@pytest.mark.skipif(
    os.environ.get(_LIVE_GATE) != "1",
    reason=f"set {_LIVE_GATE}=1 to authorize live model use for the audit",
)
async def test_live_agent_audits_the_database(tmp_path: Path) -> None:
    model_id = os.environ.get(_MODEL_ID, "anthropic:claude-sonnet-5-5")
    limits_name = os.environ.get(_LIMITS, "default")
    if limits_name not in _LIMIT_PROFILES:
        pytest.fail(f"{_LIMITS} must be one of {sorted(_LIMIT_PROFILES)}")
    repeats = int(os.environ.get(_REPEATS, "1"))
    if not 1 <= repeats <= 5:
        pytest.fail(f"{_REPEATS} must be from 1 through 5")
    prompts = [p.strip() for p in os.environ.get(_PROMPTS, "vague,guided").split(",")]
    if not prompts or any(p not in PROMPTS for p in prompts):
        pytest.fail(f"{_PROMPTS} must list vague and/or guided")
    systems = [s.strip() for s in os.environ.get(_SYSTEMS, "daita").split(",")]
    if not systems or any(s not in {"daita", "claude_code"} for s in systems):
        pytest.fail(f"{_SYSTEMS} must list daita and/or claude_code")
    provider, _, model = model_id.partition(":")
    if "claude_code" in systems and provider != "anthropic":
        pytest.fail(f"{_MODEL_ID} must be an anthropic: model to compare Claude Code")
    truth = ground_truth()
    report: dict[str, Any] = {
        "environment": _revision(),
        "model": model_id,
        "limits": limits_name,
        "claude_code_max_cost_usd": os.environ.get(_CLAUDE_MAX_COST, "2.00"),
        "claude_code_version": (
            claude_code_version(_CLAUDE) if "claude_code" in systems else None
        ),
        "truth": truth,
        "runs": [],
    }
    try:
        # Repeats outermost so a failure partway leaves the systems comparable.
        for repeat in range(repeats):
            for name in prompts:
                for system in systems:
                    root = tmp_path / f"{system}-{name}-{repeat}"
                    run = await (
                        _audit(
                            model_id, _LIMIT_PROFILES[limits_name], PROMPTS[name], root
                        )
                        if system == "daita"
                        else _audit_claude_code(model, PROMPTS[name], root)
                    )
                    run.update(
                        system=system,
                        prompt=name,
                        repeat=repeat,
                        score=score(run["final_text"], truth),
                    )
                    report["runs"].append(run)
                    if system == "daita":
                        report["model"] = run["model"]
                    s = run["score"]
                    print(
                        f"\n{_label(run)}: {run['exit']}, found "
                        f"{s['found']}/{s['faults']} {s['by_tier']}, counted right "
                        f"{s['quantified']}, decoys {s['decoys_flagged']}, "
                        f"{run['steps']} turns, {run['seconds']} s"
                    )
    finally:
        directory = Path(
            os.environ.get(_REPORT_DIR) or REPO_ROOT / "live-evidence" / "anomaly-audit"
        )
        directory.mkdir(parents=True, exist_ok=True)
        stem = (
            f"anomaly-audit-{report['environment']['commit']}-"
            f"{report['model'].replace(':', '-')}-{limits_name}-{'-'.join(systems)}"
        )
        (directory / f"{stem}.json").write_text(
            json.dumps(report, indent=2, default=str)
        )
        (directory / f"{stem}.md").write_text(_markdown(report))
        print(f"\nreport written to {directory / stem}.md and .json")
    # Detection is a measurement, not a pass condition; the harness must have run.
    assert len(report["runs"]) == repeats * len(prompts) * len(systems)
    for run in report["runs"]:
        assert run["steps"] > 0, run["exit"]
