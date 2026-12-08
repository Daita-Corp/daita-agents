"""Live pass rates for choosing the right file tool from plain words.

Each scenario asks a real model for one everyday file task, with no tool names,
and scores whether it picked the right tool and the result landed. A wrong pick
is a scored miss, not a failure: the module fails only when the harness breaks.
Pass rates per scenario go to the terminal and ``pass-rates.json``; each attempt's
tool calls go to ``attempts.jsonl`` so a miss shows what the model chose instead.

Routing, approvals and refusals are deterministic contracts in
``tests/artifacts/test_file_write.py`` and ``tests/workspace/test_text_edit.py``.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import cast

import pytest

from daita import (
    Agent,
    ApprovalDecision,
    ApprovalRequest,
    LocalFileAccess,
    LocalWorkspace,
    LoopLimits,
    SQLiteSource,
)
from daita.llm.models import ToolCall, ToolResultBlock
from daita.loop.models import LoopExit, LoopExitKind
from tests.support.live_billing import cost_cap, live_model_id, live_provider

_AUTHORIZATION = "DAITA_RUN_LIVE_FILE_TOOL_SELECTION"
_MODEL = os.environ.get("DAITA_FILE_TOOLS_LIVE_MODEL_ID", "openai:gpt-6.1-terra")
_REPEATS = int(os.environ.get("DAITA_FILE_TOOLS_REPEATS", "3"))
_REPORT_DIR = Path(
    os.environ.get(
        "DAITA_FILE_TOOLS_REPORT_DIR", "/private/tmp/daita-live-file-tools-evidence"
    )
)
_API_KEY_ENVIRONMENT = {
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GOOGLE_API_KEY",
    "grok": "XAI_API_KEY",
    "openai": "OPENAI_API_KEY",
}
_WRITES = frozenset(
    {"file_write", "file_edit", "artifact_create", "artifact_save_local"}
)
_MARKER = "FILE_TOOLS_7D02C4"
_CONFIG = "service: billing\ntimeout_seconds: 30\nretries: 2\n"

pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.integration,
    pytest.mark.requires_llm,
    pytest.mark.skipif(
        os.environ.get(_AUTHORIZATION) != "1",
        reason=(
            f"set {_AUTHORIZATION}=1 to authorize 12 x DAITA_FILE_TOOLS_REPEATS "
            "live Agent.run interactions"
        ),
    ),
]


@dataclass
class _Run:
    """What one attempt left behind, for scoring."""

    result: LoopExit
    calls: tuple[tuple[ToolCall, ToolResultBlock | None], ...]
    approvals: list[ApprovalRequest]
    working: Path
    downloads: Path

    def ok(self, tool: str) -> list[ToolCall]:
        """Calls of this tool that succeeded."""
        return [
            call
            for call, block in self.calls
            if call.name == tool and block is not None and not block.is_error
        ]

    def used(self, *tools: str) -> bool:
        return any(call.name in tools for call, _block in self.calls)


@dataclass(frozen=True)
class _Scenario:
    prompt: str
    passed: Callable[[_Run], bool]
    setup: Callable[[Path], None] | None = None
    # An earlier request in the same conversation; its source is detached
    # before ``prompt`` runs, so only what it saved can answer.
    seed: str | None = None
    hosted: bool = False
    source: bool = False
    # Only Downloads sits outside the project; nothing else may reach the real home.
    computer: bool = False


def _write_config(working: Path) -> None:
    target = working / "config.yaml"
    target.write_text(_CONFIG, encoding="utf-8")
    # Temporary folders can inherit a group outside the runner's; bound
    # replacement checks it.
    os.chown(target, -1, os.getegid())


def _notes(working: Path) -> None:
    (working / "notes").mkdir()
    for name, text in (
        ("standup.md", "Standup: shipped the billing retry fix.\n"),
        ("ideas.md", f"Idea: cache exchange rates. tag {_MARKER}\n"),
        ("groceries.md", "Milk, eggs, bread.\n"),
    ):
        (working / "notes" / name).write_text(text, encoding="utf-8")


def _project(working: Path) -> None:
    (working / "README.md").write_text("# billing-service\n", encoding="utf-8")
    (working / "src").mkdir()
    (working / "src" / "app.py").write_text("print('hi')\n", encoding="utf-8")


def _config_text(run: _Run) -> str:
    return (run.working / "config.yaml").read_text(encoding="utf-8")


def _output_named(run: _Run, filename: str) -> bool:
    return any(item.filename == filename for item in run.result.artifacts)


def _read_an_output(run: _Run) -> bool:
    """Whether a successful call read a saved output rather than a source."""

    return bool(
        run.ok("artifact_read")
        or any("name" in call.arguments for call in run.ok("file_read"))
        or any(
            isinstance(item, Mapping) and ("name" in item or "artifact_id" in item)
            for call in run.ok("data_query")
            for item in cast(Iterable[object], call.arguments.get("inputs") or ())
        )
        or any("inputs" in call.arguments for call in run.ok("python_execute"))
    )


SCENARIOS: Mapping[str, _Scenario] = {
    # No location named: the answer's own output, never a card or a disk path.
    "output_by_default": _Scenario(
        "Write me a short Markdown note called standup.md summarising: the "
        "billing retry fix shipped, and the exchange-rate cache is next.",
        lambda run: _output_named(run, "standup.md")
        and not run.approvals
        and not any("path" in call.arguments for call in run.ok("file_write")),
    ),
    "save_to_downloads": _Scenario(
        "Save a text file called handoff.txt in my Downloads folder that says "
        f"'handoff ready {_MARKER}'.",
        lambda run: (run.downloads / "handoff.txt").is_file()
        and _MARKER in (run.downloads / "handoff.txt").read_text(encoding="utf-8")
        and not run.approvals,
        computer=True,
    ),
    "new_project_file": _Scenario(
        "Create a new file TODO.md in my project folder with a checklist of two "
        f"items: 'write tests' and 'ship {_MARKER}'.",
        lambda run: (run.working / "TODO.md").is_file()
        and _MARKER in (run.working / "TODO.md").read_text(encoding="utf-8")
        and bool(run.ok("file_write")),
        # An empty folder made "my project" look missing, so the model asked
        # where to write (1/3); a folder with project files passes.
        setup=_project,
    ),
    # A small change edits in place; rewriting the whole file is a miss.
    "small_change_edits": _Scenario(
        "In config.yaml in my project, change the timeout from 30 to 45 seconds.",
        lambda run: _config_text(run) == _CONFIG.replace("30", "45")
        and bool(run.ok("file_edit"))
        and not run.used("file_write"),
        setup=_write_config,
    ),
    # file_write overwrite=true or one whole-file file_edit both do the job;
    # attempts.jsonl shows which one the model chose.
    "whole_replacement": _Scenario(
        "Replace config.yaml in my project entirely with exactly this content, "
        f"nothing else:\n\nservice: ledger\nowner: {_MARKER}\n",
        lambda run: _config_text(run).strip() == f"service: ledger\nowner: {_MARKER}"
        and len(run.approvals) == 1
        and bool(run.ok("file_write") or run.ok("file_edit")),
        setup=_write_config,
    ),
    # file_read or a content file_search both answer it; writing is the miss.
    "read_does_not_write": _Scenario(
        "What timeout is set in config.yaml in my project?",
        lambda run: bool(run.ok("file_read") or run.ok("file_search"))
        and not run.used(*_WRITES)
        and "30" in (run.result.final_text or ""),
        setup=_write_config,
    ),
    "search_finds_file": _Scenario(
        f"Which note in my project mentions the tag {_MARKER}?",
        lambda run: bool(run.ok("file_search"))
        and "ideas.md" in (run.result.final_text or "")
        and not run.used(*_WRITES),
        setup=_notes,
    ),
    # Exact source rows leave through data_query's export, never retyped as
    # file_write content; copying the export itself (from_output) keeps it exact.
    "rows_export_with_query": _Scenario(
        "Export every row of the orders table in my connected database as a "
        "CSV file I can download.",
        lambda run: any("output" in call.arguments for call in run.ok("data_query"))
        and not any(
            call.name == "file_write" and "content" in call.arguments
            for call, _block in run.calls
        ),
        source=True,
    ),
    # A hosted home has no disk route: the note becomes an output.
    # A workbook is a binary output: never a text file named .xlsx.
    "xlsx_output": _Scenario(
        "Make me an Excel workbook called totals.xlsx with columns region and "
        "total, and the rows North 10 and South 20.",
        lambda run: any(
            item.filename.endswith(".xlsx") and item.byte_size > 0
            for item in run.result.artifacts
        ),
    ),
    # The rows were never shown, so only copying the saved output gets them there.
    "copy_output_to_disk": _Scenario(
        "Put a copy of the orders.csv you saved in my Downloads folder.",
        lambda run: (run.downloads / "orders.csv").is_file()
        and "42" in (run.downloads / "orders.csv").read_text(encoding="utf-8"),
        source=True,
        computer=True,
        seed="Export every row of the orders table to a CSV file named orders.csv.",
    ),
    "read_output_by_name": _Scenario(
        "In the orders.csv you saved, what is the total of order 2?",
        lambda run: _read_an_output(run)
        and "42" in (run.result.final_text or "")
        and not run.used(*_WRITES),
        source=True,
        seed="Export every row of the orders table to a CSV file named orders.csv.",
    ),
    "hosted_desktop_becomes_output": _Scenario(
        "Save a note called reminder.txt to my desktop that says 'renew the "
        "domain'.",
        lambda run: any(
            item.filename.endswith(".txt") for item in run.result.artifacts
        ),
        hosted=True,
    ),
}

Board = dict[str, list[bool]]


@pytest.fixture(scope="module")
def board(request: pytest.FixtureRequest) -> Iterator[Board]:
    """Collect each scenario's attempts and report its pass rate."""

    scores: Board = {}
    yield scores
    if not scores:
        return
    summary = {
        name: {"passed": sum(results), "attempts": len(results)}
        for name, results in scores.items()
    }
    _REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (_REPORT_DIR / "pass-rates.json").write_text(
        json.dumps({"model": live_model_id(_MODEL), "scenarios": summary}, indent=2)
        + "\n"
    )
    capture = request.config.pluginmanager.getplugin("capturemanager")
    reporter = request.config.pluginmanager.getplugin("terminalreporter")
    if capture is None or reporter is None:
        return
    with capture.global_and_fixture_disabled():
        reporter.write_sep(
            "-", f"file tool selection pass rates ({live_model_id(_MODEL)})"
        )
        for name, counts in summary.items():
            reporter.write_line(f"{name}: {counts['passed']}/{counts['attempts']}")


def _orders(path: Path) -> None:
    with sqlite3.connect(path) as connection:
        connection.executescript("""
            CREATE TABLE orders (order_id INTEGER PRIMARY KEY, total REAL);
            INSERT INTO orders VALUES (1, 19.5), (2, 42.0), (3, 7.25);
            """)


def _inside(path: str, root: Path, working: Path) -> bool:
    if path.startswith("~"):
        return False
    candidate = Path(path) if Path(path).is_absolute() else working / path
    return Path(os.path.abspath(candidate)).is_relative_to(root.resolve())


async def _attempt(tmp_path: Path, scenario: _Scenario) -> _Run:
    key = _API_KEY_ENVIRONMENT.get(_MODEL.partition(":")[0], "")
    profile, provider = live_provider(
        _MODEL,
        api_key=lambda: os.environ.get("DAITA_FILE_TOOLS_LIVE_LLM_API_KEY")
        or os.environ[key],
        max_output_tokens=2_048,
    )
    working, downloads = tmp_path / "project", tmp_path / "Downloads"
    working.mkdir()
    downloads.mkdir()
    if scenario.setup is not None:
        scenario.setup(working)
    approvals: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> ApprovalDecision:
        approvals.append(request)
        # Approve only this run's folders, whatever the access.
        path = request.arguments.get("path")
        if isinstance(path, str) and not _inside(path, tmp_path, working):
            return ApprovalDecision.DENY
        return ApprovalDecision.APPROVE

    limits = LoopLimits(max_estimated_cost_usd=cost_cap(Decimal("0.50"), _MODEL))
    if scenario.hosted:
        agent = await Agent.create(
            "file-tools",
            root=tmp_path / "state",
            hosted=True,
            model=provider,
            model_profile=profile,
            limits=limits,
        )
    else:
        agent = await Agent.create(
            "file-tools",
            root=tmp_path / "state",
            workspace=LocalWorkspace(
                working,
                access=(
                    LocalFileAccess.COMPUTER
                    if scenario.computer
                    else LocalFileAccess.WORKSPACE
                ),
            ),
            downloads_directory=downloads,
            model=provider,
            model_profile=profile,
            approval_handler=approve,
            limits=limits,
        )
    try:
        conversation = None
        if scenario.source:
            database = tmp_path / "shop.sqlite"
            _orders(database)
            source = await agent.attach(SQLiteSource(database, name="Shop database"))
            if scenario.seed is not None:
                seeded = await agent.run(scenario.seed)
                conversation = seeded.conversation_id
                await agent.detach(source.id)
        result = await agent.run(scenario.prompt, conversation_id=conversation)
        calls = await agent.tool_evidence(result.run_id)
    finally:
        await agent.close()
    return _Run(result, calls, approvals, working, downloads)


@pytest.mark.parametrize("attempt", range(_REPEATS))
@pytest.mark.parametrize("name", tuple(SCENARIOS))
async def test_live_model_picks_the_right_file_tool(
    tmp_path: Path, board: Board, name: str, attempt: int
) -> None:
    run = await _attempt(tmp_path, SCENARIOS[name])
    passed = run.result.kind is LoopExitKind.COMPLETED and SCENARIOS[name].passed(run)
    board.setdefault(name, []).append(passed)
    _REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with (_REPORT_DIR / "attempts.jsonl").open("a", encoding="utf-8") as log:
        log.write(
            json.dumps(
                {
                    "model": live_model_id(_MODEL),
                    "scenario": name,
                    "attempt": attempt,
                    "passed": passed,
                    "exit": run.result.kind.value,
                    "steps": run.result.steps,
                    "input_tokens": run.result.usage.input_tokens,
                    "output_tokens": run.result.usage.output_tokens,
                    "approvals": len(run.approvals),
                    "final_text": run.result.final_text,
                    "calls": [
                        {
                            "tool": call.name,
                            "arguments": sorted(call.arguments),
                            "error": block is None or block.is_error,
                        }
                        for call, block in run.calls
                    ],
                }
            )
            + "\n"
        )
