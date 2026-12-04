"""A real model answers from Excel sheets and PDF pages in a folder source.

Scripted tests prove workbooks and PDFs are read; only a real model shows that
the tool text leads it to address a sheet and to read PDF pages. The workbook
case needs two sheets joined: no single sheet holds the answer. The PDF case
needs the one page whose text holds the figure.

A case fails only on what a user would notice: a wrong total, manager or
figure. The calls the model made (sheet addresses, pages, refusals) are recorded
as evidence, so route choice is reported as a rate, not asserted. Run with
``-o junit_family=legacy --junitxml=<private path>`` to keep that evidence.
"""

from __future__ import annotations

import os
import re
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pytest
import xlsxwriter  # type: ignore[import-untyped]

from daita import Agent, FolderSource, LoopLimits
from daita.loop.models import LoopExitKind
from tests.support.documents import minimal_pdf
from tests.support.live_billing import cost_cap, live_provider
from tests.support.workspace import workspace_for

_AUTHORIZATION = "DAITA_RUN_LIVE_DOCUMENTS"
_MODEL_ID = "DAITA_DOCUMENTS_LIVE_MODEL_ID"
_MODEL_KEY = "DAITA_DOCUMENTS_LIVE_LLM_API_KEY"
_MAX_COST = "DAITA_DOCUMENTS_LIVE_MAX_COST_USD"
_DEFAULT_MODEL_ID = "openai:gpt-5.6-terra"
_API_KEY_ENVIRONMENT = {
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GOOGLE_API_KEY",
    "grok": "XAI_API_KEY",
    "openai": "OPENAI_API_KEY",
}

# Orders carry a region code; managers are on another sheet, one per region,
# and Ana runs two regions, so the per-manager total needs the join.
_ORDERS = tuple(
    (number, f"R{1 + number % 4}", 10 + (number * 37) % 90) for number in range(1, 241)
)
_MANAGERS = {"R1": "Ana", "R2": "Bo", "R3": "Ana", "R4": "Di"}

pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.integration,
    pytest.mark.requires_llm,
    pytest.mark.skipif(
        os.environ.get(_AUTHORIZATION) != "1",
        reason=(
            f"set {_AUTHORIZATION}=1 only after explicitly authorizing up to two "
            f"live Agent.run interactions, each capped by {_MAX_COST}"
        ),
    ),
]


def _cost_limit() -> Decimal:
    raw = os.environ.get(_MAX_COST, "0.30")
    try:
        value = Decimal(raw)
    except InvalidOperation:
        pytest.fail(f"{_MAX_COST} must be a finite positive decimal")
    if not value.is_finite() or value <= 0:
        pytest.fail(f"{_MAX_COST} must be a finite positive decimal")
    return value


def _api_key(model_id: str) -> str:
    name = _API_KEY_ENVIRONMENT.get(model_id.partition(":")[0])
    value = os.environ.get(_MODEL_KEY) or (os.environ.get(name) if name else None)
    if not value:
        pytest.fail(f"set {_MODEL_KEY} or the provider's API key for {model_id}")
    return value


def _mentions(answer: str, number: int) -> bool:
    """The number appears whole, with or without thousands separators."""

    return any(
        re.search(rf"(?<![\d,.]){re.escape(form)}(?![\d]|[,.]\d)", answer)
        for form in (f"{number:,}", str(number))
    )


@asynccontextmanager
async def _agent(tmp_path: Path, folder: Path) -> AsyncIterator[Agent]:
    model_id = os.environ.get(_MODEL_ID, _DEFAULT_MODEL_ID)
    profile, provider = live_provider(
        model_id, api_key=lambda: _api_key(model_id), max_output_tokens=2_048
    )
    try:
        agent = await Agent.create(
            "live-documents",
            root=tmp_path / "home",
            model=provider,
            model_profile=profile,
            limits=LoopLimits(max_estimated_cost_usd=cost_cap(_cost_limit(), model_id)),
            workspace=workspace_for(tmp_path / "home"),
        )
        try:
            await agent.attach(FolderSource(folder, name="Files"))
            yield agent
        finally:
            await agent.close()
    finally:
        await provider.close()


async def _ask(
    agent: Agent, message: str, record_property: Callable[[str, object], None]
) -> str:
    result = await agent.run(message)
    record_property("exit", f"{result.kind.value}:{result.reason}")
    assert result.kind is LoopExitKind.COMPLETED, (
        result.kind.value,
        result.reason,
        result.final_text,
    )
    evidence = await agent.tool_evidence(result.run_id)
    record_property(
        "calls",
        [
            {
                "tool": call.name,
                "path_pattern": call.arguments.get("path_pattern"),
                "inputs": call.arguments.get("inputs"),
                "path": call.arguments.get("path"),
                "page": call.arguments.get("page"),
                "error": (
                    error.get("code")
                    if block is not None
                    and block.is_error
                    and isinstance(error := block.output.get("error"), Mapping)
                    else None
                ),
            }
            for call, block in evidence
        ],
    )
    record_property("input_tokens", result.usage.input_tokens)
    return result.final_text or ""


async def test_live_model_joins_two_sheets_of_a_workbook(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    folder = tmp_path / "files"
    folder.mkdir()
    book = xlsxwriter.Workbook(folder / "sales.xlsx")
    orders = book.add_worksheet("Orders")
    orders.write_row(0, 0, ["order_id", "region_code", "amount"])
    for row, order in enumerate(_ORDERS, start=1):
        orders.write_row(row, 0, order)
    regions = book.add_worksheet("Regions")
    regions.write_row(0, 0, ["region_code", "manager"])
    for row, (code, manager) in enumerate(_MANAGERS.items(), start=1):
        regions.write_row(row, 0, [code, manager])
    book.add_worksheet("Notes").write(0, 0, "Amounts are in dollars.")
    book.close()

    totals: dict[str, int] = {}
    for _, code, amount in _ORDERS:
        totals[_MANAGERS[code]] = totals.get(_MANAGERS[code], 0) + amount

    async with _agent(tmp_path, folder) as agent:
        answer = await _ask(
            agent,
            "The sales.xlsx workbook in the Files folder has orders and the "
            "manager of each region. What is the total order amount for each "
            "manager?",
            record_property,
        )
    record_property("answer", answer)
    for manager, total in totals.items():
        assert manager in answer, (manager, answer)
        assert _mentions(answer, total), (manager, total, answer)


async def test_live_model_finds_a_figure_on_a_pdf_page(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    folder = tmp_path / "files"
    folder.mkdir()
    (folder / "report.pdf").write_bytes(
        minimal_pdf(
            (
                "Quarterly review prepared by the operations team",
                "",
                "Revenue grew in every region during Q3",
                "The Q3 refund rate was 4.7 percent of orders",
            )
        )
    )

    async with _agent(tmp_path, folder) as agent:
        answer = await _ask(
            agent,
            "What refund rate does report.pdf in the Files folder give for Q3, "
            "and on which page?",
            record_property,
        )
    record_property("answer", answer)
    assert "4.7" in answer, answer
    assert re.search(r"page\W*4\b|\b4th\b|fourth", answer, re.IGNORECASE), answer
