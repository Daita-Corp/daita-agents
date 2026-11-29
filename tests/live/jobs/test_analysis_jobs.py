"""A real model finishes a long analysis job, handing tables between its runs.

Opt in with ``DAITA_RUN_LIVE_JOBS=1`` on macOS ARM64 with the analysis runtime
installed. The registry is synthetic with planted problems, so the right answer
is known exactly. A case fails only when the job does not finish with a
table; whether that table finds the planted problems without flagging clean
records varies run to run, so each attempt is scored and every case reports its
pass rate over ``DAITA_LIVE_ANALYSIS_JOB_REPEATS`` attempts. How the model got
there (SQL, Python, artifact hand-off) is recorded as evidence, not asserted.
"""

from __future__ import annotations

import asyncio
import csv
import importlib
import io
import json
import os
import platform
import random
import re
import sqlite3
import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from daita import Agent, LoopLimits, SQLiteSource
from daita.artifacts.models import ArtifactError
from daita.jobs import Job, JobState
from daita.loop.models import Transcript
from tests.support.jobs import in_state, wait_for_job
from tests.support.live_billing import cost_cap, live_provider
from tests.support.workspace import workspace_for

pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.requires_llm,
    pytest.mark.skipif(
        os.environ.get("DAITA_RUN_LIVE_JOBS") != "1",
        reason="requires explicit live background-job authorization",
    ),
    pytest.mark.skipif(
        sys.platform != "darwin" or platform.machine() != "arm64",
        reason="native analysis runs on macOS ARM64 only",
    ),
]

_MODEL = os.environ.get("DAITA_LIVE_JOBS_MODEL_ID", "openai:gpt-5.6-terra")
_REPEATS = int(os.environ.get("DAITA_LIVE_ANALYSIS_JOB_REPEATS", "1"))
# A straight-through main run spent about 190k tokens, so half of that makes
# the job carry its work across several runs.
_SMALL_RUN_TOKENS = int(os.environ.get("DAITA_LIVE_JOBS_SMALL_RUN_TOKENS", "100000"))
_REPORT_DIR = Path(
    os.environ.get(
        "DAITA_LIVE_JOBS_REPORT_DIR", "/private/tmp/daita-live-jobs-evidence"
    )
)
_JOB_TIMEOUT = 45 * 60
_LIMITS = LoopLimits(
    max_steps=24,
    max_total_tokens=200_000,
    max_wall_time_seconds=600,
    max_estimated_cost_usd=cost_cap(Decimal("1.00"), _MODEL),
)
_ENDED = in_state(JobState.DONE, JobState.FAILED, JobState.WAITING_FOR_YOU)
_ARTIFACT_ID = re.compile(r"artifact-[0-9a-f]{32}")

OBJECTIVE = (
    "The Registry source holds a county's voter registration records and its "
    "precinct list. Analyze all of the records fully, not a sample. Organize the "
    "data into structured tables: a cleaned registrations table, and an anomalies "
    "table with one row per problem record giving its record_id, the kind of "
    "problem and a short reason. Find and report every anomaly or inconsistency. "
    "Save both tables as artifacts, and in your final reply summarize what you "
    "found and give the artifact id of each table."
)

# An attempt passes with this recall per planted kind and no more clean records flagged.
_MIN_RECALL = 0.9
_MAX_FALSE_POSITIVES = 100

Scores = dict[str, list[bool]]


@pytest.fixture(scope="module")
def scores(request: pytest.FixtureRequest) -> Iterator[Scores]:
    """Collect each case's attempts and report its pass rate once all have run."""

    board: Scores = {}
    yield board
    if not board:
        return
    summary = {
        case: {"passed": sum(results), "attempts": len(results)}
        for case, results in board.items()
    }
    _REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (_REPORT_DIR / "pass-rates.json").write_text(
        json.dumps({"model": _MODEL, "cases": summary}, indent=2)
    )
    capture = request.config.pluginmanager.getplugin("capturemanager")
    reporter = request.config.pluginmanager.getplugin("terminalreporter")
    if capture is None or reporter is None:
        return
    with capture.global_and_fixture_disabled():
        reporter.write_sep("-", f"analysis-job pass rates ({_MODEL})")
        for case, counts in summary.items():
            reporter.write_line(f"{case}: {counts['passed']}/{counts['attempts']}")


# --- The synthetic registry -------------------------------------------------


@dataclass(frozen=True)
class Planted:
    """The registry's known problems, by kind, and its clean record ids."""

    kinds: Mapping[str, frozenset[int]]
    duplicate_pairs: tuple[tuple[int, int], ...]
    clean: frozenset[int]

    @property
    def problem_ids(self) -> frozenset[int]:
        pairs = {record for pair in self.duplicate_pairs for record in pair}
        return frozenset(pairs).union(*self.kinds.values())


def _registry(path: Path, *, seed: int = 7, clean_rows: int = 20_000) -> Planted:
    """Write a registry whose clean rows are consistent and whose problems are known.

    Clean rows: unique names, adults registered at 18 or later, a known
    precinct with its own ZIP code, and a last vote between registration and
    the 2026 election. Each planted row breaks exactly one of those rules.
    """

    rng = random.Random(seed)
    syllables = ("Al", "Be", "Ca", "Da", "El", "Fa", "Ga", "Ha", "Ir", "Jo")
    endings = ("na", "ric", "son", "lia", "ton", "mir", "dra", "vin", "ley", "ra")
    stems = [a + b for a in syllables for b in endings]
    firsts = [stem + tail for stem in stems for tail in ("", "e")]
    lasts = [stem + tail for stem in stems for tail in ("ford", "well")]
    names = iter(rng.sample([(f, l) for f in firsts for l in lasts], clean_rows + 200))
    precincts = {f"P{n:03d}": f"84{n:03d}" for n in range(1, 41)}
    election, cap = date(2026, 11, 3), date(2026, 6, 30)

    def person() -> dict[str, Any]:
        first, last = next(names)
        born = date(1940, 1, 1) + timedelta(days=rng.randint(0, 22_000))
        adult = born + timedelta(days=18 * 366)
        registered = adult + timedelta(days=rng.randint(0, max(0, (cap - adult).days)))
        voted = registered + timedelta(
            days=rng.randint(0, (election - registered).days)
        )
        code = rng.choice(sorted(precincts))
        return {
            "first_name": first,
            "last_name": last,
            "birth_date": born,
            "registered_on": registered,
            "precinct_code": code,
            "zip": precincts[code],
            "last_voted": voted,
        }

    rows = [person() for _ in range(clean_rows)]
    kinds: dict[str, set[int]] = {
        "impossible_birth_date": set(),
        "unknown_precinct": set(),
        "invalid_zip": set(),
        "voted_before_registration": set(),
    }
    pairs: list[tuple[int, int]] = []

    def plant(row: dict[str, Any]) -> int:
        rows.append(row)
        return len(rows)

    for original in rng.sample(range(clean_rows), 40):
        # The copy differs only in its first name's case, so it is a duplicate
        # on any reading.
        copy = {**rows[original]}
        copy["first_name"] = rows[original]["first_name"].upper()
        pairs.append((original + 1, plant(copy)))
    for index in range(40):
        row = person()
        if index < 25:
            row["birth_date"] = row["registered_on"] + timedelta(
                days=rng.randint(30, 3_000)
            )
        else:
            # Born in the 1890s yet registered and voting since 2020: over 120 at
            # registration, at the last vote and today, whichever one is checked.
            row["birth_date"] = date(1890, 1, 1) + timedelta(days=rng.randint(0, 3_000))
            row["registered_on"] = date(2020, 1, 1) + timedelta(
                days=rng.randint(0, (cap - date(2020, 1, 1)).days)
            )
            row["last_voted"] = row["registered_on"] + timedelta(
                days=rng.randint(0, (election - row["registered_on"]).days)
            )
        kinds["impossible_birth_date"].add(plant(row))
    for _ in range(30):
        kinds["unknown_precinct"].add(
            plant({**person(), "precinct_code": f"P9{rng.randint(10, 99)}"})
        )
    for bad in ("8401", "84O12", "840123") * 10:
        kinds["invalid_zip"].add(plant({**person(), "zip": bad}))
    for _ in range(30):
        row = person()
        row["last_voted"] = row["registered_on"] - timedelta(days=rng.randint(30, 900))
        kinds["voted_before_registration"].add(plant(row))

    with sqlite3.connect(path) as connection:
        connection.executescript("""
            CREATE TABLE precincts (precinct_code TEXT PRIMARY KEY, zip TEXT NOT NULL);
            CREATE TABLE registrations (
                record_id INTEGER PRIMARY KEY, first_name TEXT, last_name TEXT,
                birth_date TEXT, registered_on TEXT, precinct_code TEXT,
                zip TEXT, last_voted TEXT);
            """)
        connection.executemany("INSERT INTO precincts VALUES (?, ?)", precincts.items())
        connection.executemany(
            "INSERT INTO registrations VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    number,
                    row["first_name"],
                    row["last_name"],
                    row["birth_date"].isoformat(),
                    row["registered_on"].isoformat(),
                    row["precinct_code"],
                    row["zip"],
                    row["last_voted"].isoformat(),
                )
                for number, row in enumerate(rows, start=1)
            ],
        )
    originals = {original for original, _copy in pairs}
    return Planted(
        kinds={kind: frozenset(ids) for kind, ids in kinds.items()},
        duplicate_pairs=tuple(pairs),
        clean=frozenset(range(1, clean_rows + 1)) - originals,
    )


def test_registry_plants_only_the_intended_problems(tmp_path: Path) -> None:
    """The oracle itself: clean rows break no rule, planted rows break theirs."""

    planted = _registry(tmp_path / "registry.db")
    with sqlite3.connect(tmp_path / "registry.db") as connection:
        rows = {
            row[0]: row for row in connection.execute("SELECT * FROM registrations")
        }
        precincts = dict(connection.execute("SELECT * FROM precincts"))
    names = [(row[1].lower(), row[2]) for row in rows.values()]
    assert len(set(names)) == len(names) - len(planted.duplicate_pairs)
    for original, copy in planted.duplicate_pairs:
        assert rows[copy][1] == rows[original][1].upper() != rows[original][1]
        assert rows[copy][2:] == rows[original][2:]
    for record in planted.clean:
        _id, _f, _l, born, registered, code, zip_code, voted = rows[record]
        assert born < registered <= voted and born >= "1940"
        assert precincts.get(code) == zip_code
    assert all(
        rows[record][5] not in precincts for record in planted.kinds["unknown_precinct"]
    )
    assert all(
        rows[r][7] < rows[r][4] for r in planted.kinds["voted_before_registration"]
    )
    assert all(
        rows[r][3] > rows[r][4] or int(rows[r][4][:4]) - int(rows[r][3][:4]) > 120
        for r in planted.kinds["impossible_birth_date"]
    )


# --- Agents and evidence ----------------------------------------------------


def _api_key() -> str:
    key = os.environ.get("DAITA_LIVE_JOBS_LLM_API_KEY", "")
    if not key.strip():
        pytest.fail("DAITA_LIVE_JOBS_LLM_API_KEY is required under API billing")
    return key


async def _registry_agent(
    root: Path, name: str, *, limits: LoopLimits = _LIMITS
) -> tuple[Agent, Callable[[], Any], Planted]:
    profile, provider = live_provider(_MODEL, api_key=_api_key, max_output_tokens=4_096)
    root.mkdir(parents=True, exist_ok=True)
    database = root / "registry.db"
    planted = _registry(database)
    options: dict[str, Any] = {
        "root": root,
        "model": provider,
        "model_profile": profile,
        "limits": limits,
        "workspace": workspace_for(root),
    }
    created = await Agent.create(name, **options)
    if not created.analysis_runtime()["available"]:
        await created.close()
        pytest.skip("the native analysis runtime is not installed")
    await created.attach(SQLiteSource(database, name="Registry"))
    return created, lambda: Agent.open(name, **options), planted


def _conversations(job: Job) -> frozenset[str]:
    """A job's main runs share its id as their conversation; each sub-run has its own."""

    return frozenset({job.job_id, *(item.id for item in job.delegations)})


async def _transcripts(agent: Agent, job: Job) -> list[Transcript]:
    found = [run.transcript for run in await agent.conversation_runs(job.job_id)]
    for item in job.delegations:
        try:
            found.append(await agent.transcript(item.run_id))
        except (KeyError, ValueError):
            pass  # A sub-run stopped before it started has no transcript.
    return found


async def _handoffs(agent: Agent, job: Job) -> dict[str, int]:
    """Python inputs that were artifacts saved by another run of the job."""

    used = errors = 0
    for transcript in await _transcripts(agent, job):
        for call, output in transcript.tool_pairs:
            inputs = (
                call.arguments.get("inputs") if call.name == "python_execute" else None
            )
            if not isinstance(inputs, Mapping) or output is None:
                continue
            ids = [
                value.get("artifact_id")
                for value in inputs.values()
                if isinstance(value, Mapping) and value.get("kind") == "artifact"
            ]
            if not ids:
                continue
            if output.is_error:
                errors += 1
                continue
            for artifact_id in ids:
                try:
                    ref = (await agent.read_artifact(str(artifact_id))).ref
                except ArtifactError:
                    continue
                used += ref.run_id != transcript.run.id
    return {"cross_run_artifact_inputs": used, "artifact_input_errors": errors}


def _table(filename: str, content: bytes) -> list[Mapping[str, object]]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        return list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))
    if suffix == ".json":
        data = json.loads(content)
        if isinstance(data, Mapping):
            data = next((v for v in data.values() if isinstance(v, list)), [])
        return [row for row in data if isinstance(row, Mapping)]
    if suffix == ".parquet":
        # pyarrow ships with the analysis runtime, not every type-checked install.
        parquet = importlib.import_module("pyarrow.parquet")
        return parquet.read_table(io.BytesIO(content)).to_pylist()
    if suffix == ".xlsx":
        from openpyxl import load_workbook

        rows = (
            load_workbook(io.BytesIO(content), read_only=True)
            .worksheets[0]
            .iter_rows(values_only=True)
        )
        header = [str(name) for name in next(rows, ())]
        return [dict(zip(header, row, strict=False)) for row in rows]
    return []


def _record_ids(rows: list[Mapping[str, object]], known: frozenset[int]) -> set[int]:
    """The column that holds registry record ids, read as integers."""

    def as_int(value: object) -> int | None:
        try:
            number = float(str(value).strip())
        except ValueError:
            return None
        return int(number) if number.is_integer() else None

    columns = {key for row in rows for key in row}
    best: set[int] = set()
    for column in columns:
        ids = {n for row in rows if (n := as_int(row.get(column))) is not None}
        if len(ids & known) > len(best & known):
            best = ids
    return best


def _net(ids: set[int], planted: Planted) -> int:
    return len(ids & planted.problem_ids) - len(ids & planted.clean)


async def _flagged(agent: Agent, job: Job, planted: Planted) -> tuple[set[int], str]:
    """Record ids in the anomalies table the final reply names.

    The cleaned table holds every record id too, so a table counts its planted
    problems net of the clean records it names.
    """

    assert job.final_summary, "the job finished without a reply"
    known = planted.problem_ids | planted.clean
    best: tuple[set[int], str] = (set(), "")
    for artifact_id in dict.fromkeys(_ARTIFACT_ID.findall(job.final_summary)):
        try:
            payload = await agent.read_artifact(artifact_id)
        except ArtifactError:
            continue
        assert payload.ref.conversation_id in _conversations(
            job
        ), f"{artifact_id} was not saved by this job"
        ids = _record_ids(_table(payload.ref.filename, payload.content), known)
        if not best[1] or _net(ids, planted) > _net(best[0], planted):
            best = (ids, artifact_id)
    return best


def _recall(flagged: set[int], planted: Planted) -> dict[str, float]:
    recall = {
        kind: round(len(ids & flagged) / len(ids), 3)
        for kind, ids in planted.kinds.items()
    }
    found_pairs = sum(1 for pair in planted.duplicate_pairs if flagged & set(pair))
    recall["duplicate_person"] = round(found_pairs / len(planted.duplicate_pairs), 3)
    return recall


async def _evidence(
    agent: Agent,
    job: Job,
    case: str,
    record_property: Callable[[str, object], None],
    **extra: object,
) -> dict[str, object]:
    runs = await agent.conversation_runs(job.job_id)
    evidence: dict[str, object] = {
        "case": case,
        "model": _MODEL,
        "job_state": job.state.value,
        "failure": job.failure_code or job.question,
        "run_count": job.run_count,
        "tokens_used": job.tokens_used,
        "delegations": len(job.delegations),
        "checklist": [item.status.value for item in job.checklist],
        "run_end_reasons": [
            run.result.reason if run.result is not None else None for run in runs
        ],
        **await _handoffs(agent, job),
        **extra,
    }
    for key, value in evidence.items():
        record_property(key, value)
    _REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (_REPORT_DIR / f"{case}-{job.job_id}.json").write_text(
        json.dumps(evidence, indent=2, default=str)
    )
    return evidence


async def _score_delivery(
    agent: Agent,
    job: Job,
    planted: Planted,
    case: str,
    record_property: Callable[[str, object], None],
    **extra: object,
) -> bool:
    """Whether the finished job's anomalies table finds the planted problems only.

    A job that does not finish with a table fails the test; the table's quality
    is the score.
    """

    if job.state is not JobState.DONE:
        await _evidence(agent, job, case, record_property, **extra)
        pytest.fail(
            f"the job ended {job.state.value}: {job.failure_code or job.question}"
        )
    flagged, table = await _flagged(agent, job, planted)
    recall = _recall(flagged, planted)
    false_positives = len(flagged & planted.clean)
    missed = {kind: share for kind, share in recall.items() if share < _MIN_RECALL}
    passed = bool(table) and not missed and false_positives <= _MAX_FALSE_POSITIVES
    await _evidence(
        agent,
        job,
        case,
        record_property,
        anomalies_table=table,
        recall=recall,
        false_positives=false_positives,
        passed=passed,
        **extra,
    )
    assert table, f"the reply names no anomalies table: {job.final_summary}"
    return passed


# --- Cases ------------------------------------------------------------------


_ATTEMPTS = pytest.mark.parametrize("attempt", range(_REPEATS))


@_ATTEMPTS
async def test_live_analysis_job_finds_the_planted_anomalies(
    tmp_path: Path,
    record_property: Callable[[str, object], None],
    scores: Scores,
    attempt: int,
) -> None:
    agent, _open, planted = await _registry_agent(tmp_path / "root", "live-analysis")
    try:
        job = await agent.start_job(OBJECTIVE)
        done = await wait_for_job(agent, job.job_id, _ENDED, timeout=_JOB_TIMEOUT)
        scores.setdefault("analysis", []).append(
            await _score_delivery(
                agent, done, planted, f"analysis-{attempt}", record_property
            )
        )
    finally:
        await agent.close()


async def _saved_table(agent: Agent, job_id: str) -> Job:
    """Wait until the running job has saved an artifact, or has ended."""

    deadline = asyncio.get_running_loop().time() + _JOB_TIMEOUT
    while asyncio.get_running_loop().time() < deadline:
        job = await agent.inspect_job(job_id)
        assert job is not None
        if job.state is not JobState.RUNNING:
            return job
        saved = await agent.list_artifacts(limit=100, newest_first=True)
        if any(ref.conversation_id in _conversations(job) for ref in saved):
            return job
        await asyncio.sleep(2)
    pytest.fail("the job saved no table before the timeout")


@_ATTEMPTS
async def test_live_analysis_job_restarted_after_saving_a_table_finishes(
    tmp_path: Path,
    record_property: Callable[[str, object], None],
    scores: Scores,
    attempt: int,
) -> None:
    agent, open_agent, planted = await _registry_agent(
        tmp_path / "root", "live-restart"
    )
    try:
        job = await agent.start_job(OBJECTIVE)
        saved = await _saved_table(agent, job.job_id)
        assert saved.state is JobState.RUNNING, "the job finished before the restart"
        before = {ref.artifact_id for ref in await agent.list_artifacts(limit=100)}
    finally:
        await agent.close()
    agent = await open_agent()
    try:
        done = await wait_for_job(agent, job.job_id, _ENDED, timeout=_JOB_TIMEOUT)
        passed = await _score_delivery(
            agent,
            done,
            planted,
            f"restart-{attempt}",
            record_property,
            tables_before_restart=len(before),
        )
        # The restart started at least one new main run from the saved record.
        assert done.run_count >= 2, done.run_count
        scores.setdefault("restart", []).append(passed)
    finally:
        await agent.close()


@_ATTEMPTS
async def test_live_analysis_job_carries_its_work_across_runs(
    tmp_path: Path,
    record_property: Callable[[str, object], None],
    scores: Scores,
    attempt: int,
) -> None:
    """Runs that use up their tokens hand the work on through the checklist."""

    agent, _open, planted = await _registry_agent(
        tmp_path / "root",
        "live-continuation",
        limits=replace(_LIMITS, max_total_tokens=_SMALL_RUN_TOKENS),
    )
    try:
        job = await agent.start_job(OBJECTIVE)
        done = await wait_for_job(agent, job.job_id, _ENDED, timeout=_JOB_TIMEOUT)
        passed = await _score_delivery(
            agent, done, planted, f"continuation-{attempt}", record_property
        )
        assert done.run_count >= 2, "the job finished inside one run; lower the budget"
        scores.setdefault("continuation", []).append(passed)
    finally:
        await agent.close()
