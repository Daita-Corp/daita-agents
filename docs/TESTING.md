# Testing Daita

Run tests from the repository root. The suite is organized by the production
component that owns each contract, not by an old milestone or by a separate
unit/integration directory hierarchy.

## Layout

- `tests/agent`, `loop`, `context`, `capabilities`, and `llm` cover the public
  facade and direct model/tool execution path.
- `tests/catalog`, `data`, `workspace`, and `mcp` cover source truth, bounded
  I/O, writes, folder sources and local files, and remote-tool contracts;
  `tests/data/folder` runs the source contract kit against attached and session
  folders. The live folder-query suite is gated by
  `DAITA_RUN_LIVE_FOLDER_QUERY=1`. `tests/data/http` covers HTTP API sources
  against a local server; its live `api_fetch` case is gated by
  `DAITA_RUN_LIVE_API_FETCH=1`. `tests/data/test_scratchpad.py` covers the
  scratchpad; `tests/live/data/test_model_scratchpad.py`, gated by
  `DAITA_RUN_LIVE_SCRATCHPAD=1`, checks that a real model keeps a set when
  asked, answers and exports from it after the source changes, re-reads the
  source when asked about now, and nets three sources (two databases and a
  folder) whose rows are too many for one join call. Whether it reached the answer through the
  scratchpad is recorded per case, as a rate, not asserted.
  `tests/data/folder/test_workbooks_and_pdfs.py` covers `.xlsx` sheets and PDF
  pages in folder sources; `tests/live/data/test_model_documents.py`, gated by
  `DAITA_RUN_LIVE_DOCUMENTS=1`, checks that a real model joins two sheets of a
  workbook and finds a figure on a PDF page.
  `tests/data/sqlite` covers SQLite writes and table changes;
  `tests/live/data/test_model_sqlite_tables.py`, gated by
  `DAITA_RUN_LIVE_SQLITE_TABLES=1`, checks that plain requests lead a real model to
  create, fill, widen and drop a table, to stop at a refused card, to say when a table
  needs permission, to design a table from files it finds, and to notice text in a number
  column. The smoke does not run it.
- `tests/artifacts`, `jobs`, `routines`, and `distribution` cover durable work
  and outputs.
- `tests/memory`, `skills`, `semantics`, `learning`, `storage`, `security`, and
  `hosting` cover advisory state, persistence, permissions, and lifecycle.
  `tests/live/learning/test_stated_in_chat.py`, gated by
  `DAITA_RUN_LIVE_CHAT_LEARNING=1`, checks that a real model saves a rule the person
  states in passing without a card, leaves a one-off request unsaved, and uses the
  rule in a new chat; that words from a file or table are never saved without a card;
  and that a changed rule asks first. It also reports, without asserting, how often
  twelve messages are saved. The smoke runs the first two.
- `tests/host` covers the background host: codec, protocol, routes, runs,
  events, interactions, security, notifications, service files and the
  subprocess lifecycle.
- `tests/cli` and `tests/tui` cover their own projections and controls, as
  clients of a real in-process host.
- `tests/acceptance` contains selected multi-owner public journeys.
- `tests/architecture` contains only structural ownership, import, and public
  boundary contracts.
- `tests/support` contains shared non-test fakes and harnesses. Owner-local
  helpers stay beside their suite. Static service definitions remain in
  `tests/fixtures`.
- `tests/live` contains real model, external database, or remote-service cases.
  `tests/slow` contains extended deterministic local soaks. Both are excluded
  from default discovery.
- `tests/diagnostics` and `tests/packaging` contain explicit module entry points.

## Offline throughput components

The bounded public-composition campaign uses controlled model responses, three
local SQLite fixtures and the real native Python worker when its pinned runtime
is available. It checks values, artifact hashes, conversation order, run
completion and native cleanup independently of the scripted answer. Scripted
models establish execution behavior; they provide no model-quality evidence.

```bash
DAITA_RUN_THROUGHPUT_COMPONENT=1 \
DAITA_THROUGHPUT_CAMPAIGN=baseline \
DAITA_THROUGHPUT_REPORT_DIR=/private/tmp/daita-throughput-evidence \
  .venv/bin/python -m pytest tests/slow/hosting \
  -o addopts="--tb=short -q --strict-markers" -s
```

Choose `final` for the integrated campaign. `DAITA_THROUGHPUT_SAMPLES` accepts
30–100 repetitions (default 30). Compare the same fixture digest, configuration,
host and workload; reports retain raw latency samples, p50/p95, a fixed-seed
bootstrap interval, task throughput, model requests and process peak RSS. Missing
model token/cost usage remains unknown. Reports must be outside the repository.
Unperformed real-database and model checks remain explicitly labeled and require
their existing live gates. An unavailable native runtime is unperformed evidence.
Use at most one `additional` campaign when uncertainty overlaps; keep conservative
defaults if that sampling remains inconclusive. Keep campaign reports private;
published performance claims should state the tested configuration, correctness,
usage, cleanup and uncertainty.

`Agent.admission_diagnostics()` returns immutable, runtime-only counters aggregated
by permit kind and workload class, plus applied host capacities. It retains no
per-request samples or permit identities. Queue, lease holding and release cleanup
times are separate cumulative measurements; lease holding time includes the work
performed while the lease is held. Set `AgentConfig.admission_observations=True`
to include `admission.updated` in the existing best-effort observer with payload-free
host identifiers. The default observer stream remains unchanged. Observer failure cannot
change admission or execution. Diagnostics survive close in memory and disappear
with the composition; no telemetry or agent-home format change is introduced.

Per-call diagnostics show where a run's tokens went. Pass `diagnostics_path` to
`Agent.create`, `Agent.open` or `Agent.from_storage` (or `--diagnostics-path` to
`daita run` and `daita host`) to append payload-free JSONL records for foreground,
routine and job runs. The path must be absolute and outside any directory
holding a `pyproject.toml`; the file is created `0600` and never followed through a
symlink. `model.completed` and `model.failed` carry one record per physical router
attempt (outcome, retry, duration, usage or an explicit unavailable reason such as
`stall_usage_unreported`), cache and reasoning tokens, the remaining token allowance
and cost (null when unpriced, including subscriptions). `tool.completed` carries
`result_bytes` (`stored` and model-facing `model` sizes). Only completed steps count
as model calls. `daita diagnostics summary PATH` groups a file by run. Records never
contain prompts, tool arguments or outputs, and a failing file cannot change execution.

## Local Python live acceptance

`tests/analysis` covers the production native execution slice. The required
opt-in acceptance suite is `tests/live/analysis`: real-model API and mounted TUI
journeys, a scripted-model CLI journey, real-worker faults, resource accounting,
active revocation, crash/reopen, data fidelity, output formats and managed
installation. Model turns
may be scripted for deterministic faults; native execution and teardown are real.

Run on macOS ARM64 with `.[dev,analysis]` installed. The live model defaults to
reviewed `openai:gpt-6.1-terra`, reads configured repository `.env` credentials
without displaying them, and permits at most $0.50 per paid run and $5.00 aggregate
reserved model cost per invocation. Set `DAITA_ANALYSIS_LIVE_MODEL_ID`,
`DAITA_ANALYSIS_LIVE_MAX_COST_USD`, `DAITA_ANALYSIS_LIVE_SUITE_MAX_COST_USD` or
`DAITA_ANALYSIS_LIVE_LLM_API_KEY` explicitly when needed. All ceilings must be
finite and positive. `DAITA_ANALYSIS_LIVE_DEADLINE_SECONDS` defaults to 900.

Build the exact candidate wheel and supply the reviewed uv archive from
`release/managed-installer.json`; the installer test verifies its checksum:

```bash
.venv/bin/python -m build --wheel --no-isolation --outdir /private/tmp/daita-analysis-wheel
export DAITA_ANALYSIS_LIVE_WHEEL=/private/tmp/daita-analysis-wheel/daita_agents-VERSION-py3-none-any.whl
export DAITA_ANALYSIS_LIVE_UV_ARCHIVE=/private/tmp/daita-analysis-uv-aarch64.tar.gz
DAITA_RUN_LIVE_ANALYSIS=1 .venv/bin/python -m pytest tests/live/analysis \
  -o addopts="--tb=short -q --strict-markers" \
  --junitxml=/private/tmp/daita-analysis-live.xml
```

Replace `VERSION` with the actual wheel version authored in `pyproject.toml`. No candidate is
published. The real installer downloads the pinned CPython and scientific
dependencies into disposable binary generations; no cell installs packages.
Missing configuration fails dedicated acceptance rather than skipping it.
Ordinary offline CI does not opt into these live tests.

Every call outcome writes JSON to `DAITA_ANALYSIS_LIVE_REPORT_DIR` (default
`/private/tmp/daita-analysis-live-evidence`), including failures, usage, captured
child evidence and actual cleanup. Prior results are archived in `history/`;
JUnit is retained independently. Inspect both run status and measurement
completeness. A mocked cleanup, absent worker measurement or model-written
analytical claim is not successful live evidence.

`tests/storage/contracts` is the portable durable-backend suite. The framework
runs it against SQLite and a disposable in-memory artifact-byte dependency:

```bash
.venv/bin/python -m pytest tests/storage/contracts
.venv/bin/python scripts/check_home_release_contract.py check
```

Downstream qualification can reuse the same cases with an external pytest plugin.
Indirectly parameterize `state_store_factory` with the name of a fixture returning
an async context-manager factory; each call must open a new handle to the same
disposable state. Indirectly parameterize `artifact_byte_storage` with the name of
a byte-storage fixture exposing the test dependency's `objects`, `publications`,
`reads` and `deleted` observations. `advisory_storage` accepts the name of a fixture
implementing the document transaction contract. Its cases cover memory/skill
semantics and public agent admission, tool execution, cancellation and reopening.
Defaults use SQLite and in-memory byte/document dependencies.
Tests never select an infrastructure provider from ambient credentials.

Keep concrete driver, transport, isolation, provisioning and failure tests with
the adapter. Missing required resources must fail that adapter's qualification,
not silently skip it. The framework's in-memory byte cases establish lifecycle
behavior, not external transport readiness. See [storage contract](STORAGE_CONTRACT.md)
and [artifact storage](ARTIFACT_STORAGE.md).

Use explicit imports such as `from tests.support.paths import REPO_ROOT`. Test
and support modules must not import a `test_*.py` module or `conftest.py`.
Fixtures belong in the narrowest applicable `conftest.py`; ordinary reusable
constructors and models belong in support modules.

## Default and focused checks

```bash
# Default deterministic suite. Configuration excludes tests/live and tests/slow.
# -n auto runs one worker per CPU core; drop it to debug ordering or output.
.venv/bin/python -m pytest -n auto

# Focused owner suite.
.venv/bin/python -m pytest tests/llm -v

# Explicit deterministic CI selection.
.venv/bin/python -m pytest -n auto tests/ \
  -m "not requires_llm and not requires_db and not requires_network and not slow"

# Architecture boundaries.
.venv/bin/python -m pytest tests/architecture

# Static checks.
.venv/bin/python -m black --check src tests
.venv/bin/python -m ruff check --select I .
.venv/bin/python -m mypy src/daita tests
```

The default suite deliberately includes offline SDK transport tests, external
executor conformance, benchmark-support qualification, and live-harness
qualification. Those tests use injected local boundaries and do not establish
that a real external integration passed.

## Markers and external selection

`unit`, `contract`, `integration`, and `acceptance` describe the test level.
Execution requirements are separate:

- `requires_llm` performs an actual model call.
- `requires_db` contacts an actual external database.
- `requires_network` contacts another real external service; injected or local
  loopback transports do not need this marker.
- `slow` is an extended deterministic stress or soak case.
- `tui_driven` drives the terminal UI with Textual's `App.run_test`.

`tui_driven` tests fail at random under CI's parallel load, so they do not block
a merge. The `deterministic` job leaves them out. The `tui-driven` job runs them
serially, and a failure there shows in the job summary but keeps the check
green. Locally, plain `pytest` still runs them; run only these with
`pytest -m tui_driven`. The release workflow runs them serially and blocks on a
failure, so a real break cannot ship.

Collect live cases without authorizing execution:

```bash
.venv/bin/python -m pytest tests/live --collect-only \
  -o addopts="--tb=short -q --strict-markers"
```

Selecting `tests/live` requires the `-o addopts=...` override because the
normal configuration ignores that directory. Collection alone does not grant
credentials or authorize calls. Actual execution also requires the exact
module-specific `DAITA_RUN_*` gate, credentials, and any documented cost or
resource limits. For example, only after explicit authorization:

```bash
.venv/bin/python -m pytest tests/live/data/test_model_write_acceptance.py \
  -o addopts="--tb=short -q --strict-markers" -v
```

Keep generated live evidence private, including JSON reports, JUnit output,
logs, summaries, and disposable agent homes. They can contain prompts,
transcripts, account identifiers, and service results even after credential
redaction. Save them outside the repository, as in the examples below, or under
the ignored `live-evidence/` or `test-results/` directories. Do not commit or
publish these files as public CI artifacts. Test harnesses and synthetic fixtures
remain part of the repository.

Functional live suites use the ordinary outer safety envelope of 24 model
requests, 200,000 total tokens, and 300 seconds, together with each module's
explicit cost cap. These limits prevent runaway execution without turning an
efficiency target into the functional oracle. Record token use as benchmark
evidence. Test exact token admission and exhaustion behavior with deterministic
providers in the owning loop and LLM suites.

A live test fails only when something is wrong for a user: the wrong rows
changed, an effect happened twice, a receipt is missing, an unsafe action went
through, a report disagrees with the evidence, or a run went past its limits. A
run that did the right thing must pass, however the model wrote its SQL and even
if a stalled model attempt was retried. Stalled attempts stay visible in the
evidence report; usage arithmetic belongs in the deterministic suites.

The live MCP action and scheduled execution suites default to a `$0.50`
estimated cost cap per agent run in both evaluation profiles. Configure it with
`DAITA_PHASE_F_LIVE_MAX_COST_USD`; it must remain finite and positive. These
suites use real model providers with simulated MCP servers.

The routine creation cases (`tests/live/routines/test_contract_authoring.py`)
ask a real model for the example one-time routine and check one
`routine_save` call and one confirm, then move an existing daily routine from
9am to 8am, pause it and resume it in one conversation, checking one confirmed
update that keeps everything else. Enable them with
`DAITA_RUN_CONTRACT_QUALIFICATION=1`; choose its model with
`DAITA_CONTRACT_MODEL_ID` and, under API billing, its key with
`DAITA_CONTRACT_LLM_API_KEY`.

Real-server write behaviour with a scripted model is in
`tests/live/data/test_source_first_writes.py`: enable it with
`DAITA_RUN_POSTGRES_WRITES=1`, `DAITA_WRITES_POSTGRES_PORT` and
`DAITA_WRITES_POSTGRES_ADMIN` on a disposable server.

MySQL and MariaDB run against two local stand-ins, MySQL 8.4 and MariaDB 11.4,
from `tests/fixtures/mysql/compose.yaml`
(`docker compose -f tests/fixtures/mysql/compose.yaml up -d --wait`, and
`down -v` afterwards). With `DAITA_RUN_MYSQL_FIXTURE=1` (ports
`DAITA_MYSQL_PORT`, default 53306, and `DAITA_MARIADB_PORT`, default 53307),
each server runs `tests/live/data/test_mysql_source.py`
(`assert_source_type`, read-only and time limits), and the `mysql` and
`mariadb` cases of `test_source_first_writes.py` and
`test_write_release.py`. Those two suites take the server as a parameter.
PostgreSQL keeps its own gates, and each server's cases skip unless their gate
is set. What differs per server lives in `tests/support/postgresql_live.py`
(`PostgreSQLServer`) and `tests/support/mysql_live.py` (`MySQLServer` and an
aiomysql driver probe). A stand-in shows neither a hosted service's proxies
nor its failover behaviour.

Real-model checks on the stand-ins stay out of CI and need the same gate:
`tests/live/data/test_source_connect.py` connects a MySQL database through
`source_connect`, with the password on the approval card, and checks an answer
only a read can give (`DAITA_RUN_LIVE_SOURCE_CONNECT=1`), and
`tests/live/data/test_model_write_acceptance.py` runs its profiles on each
server (`DAITA_RUN_POSTGRES_LIVE_LLM=1`; select a server with `-k mysql`,
`-k mariadb` or `-k postgresql`). `tests/live/data/test_model_mysql_reads.py`
asks read questions of each MySQL server: a join across two databases, a
month grouping, a case-insensitive name match, a top three, a CSV export, a
kept set that outlives a change and a join with files
(`DAITA_RUN_LIVE_MYSQL_READS=1`). Each answer is checked against numbers the
test computes; refused reads are recorded as properties, not failures.

`tests/live/data/test_readable_metadata.py` checks on a real server that metadata
SQL and the connection check show only what the connecting role can read. Enable it
with `DAITA_RUN_POSTGRES_LARGE_FIXTURE=1` and
`DAITA_LARGE_POSTGRES_ADMIN_PASSWORD` against the `postgres-large` fixture. Each case
runs in one transaction on that server's `postgres` database and always rolls back,
so it leaves no schemas, tables or roles behind.

`tests/live/storage/test_postgresql_state_store.py` runs the shared store SQL
(`SQLStateStore`, through the test-only backend in
`tests/support/postgresql_state.py`) on the `postgres-large` fixture inside one
rolled-back transaction, under the same gate.

`tests/live/data/test_bulk_discovery.py` runs under the same gate and the same
rollback. It checks that PostgreSQL's bulk discovery statements say exactly what the
per-table statements say, and times attaching 1,000 and 1,500 tables through a local
proxy that adds 50 ms to every round trip.

`tests/live/data/test_change_probe.py` runs under the same gate and the same rollback
(`DAITA_RUN_POSTGRES_LARGE_FIXTURE=1` and `DAITA_LARGE_POSTGRES_ADMIN_PASSWORD`). It
checks that the PostgreSQL change probe moves for every structural change a revision
stores and for grants, revokes and role membership as the probing role, stays still for
rows and statistics, and times the probe at 1,500 tables. Run it with
`pytest tests/live/data/test_change_probe.py -s`. A new source type that declares
`CHANGE_PROBE` passes it through `assert_source_type` in `daita.sources.testing`, with
scripted mutations in its fixture (each says which scopes must move);
`assert_change_detection_contract` there runs the same check alone. It fails if tokens
differ on an unchanged source or if the catalog changed where the probe stayed still.

`tests/data/test_source_kit.py` runs `assert_source_type` offline for SQLite, folder,
HTTP (against a loopback server) and the in-memory type. PostgreSQL runs it in
`tests/live/data/test_source_contract.py` behind `DAITA_RUN_POSTGRES_FIXTURE=1`, seeding
the standard dataset in its own schema of the read fixture as the fixture's admin. The
same file runs it as a restricted role without the `pg_stat_*` views, and, with
`DAITA_RUN_POSTGRES_POOLER=1` and `tests/fixtures/postgresql/pooler.compose.yaml`
started, through PgBouncer in transaction mode with and without prepared-statement
tracking.

The event cases (`tests/live/routines/test_events.py`) ask a real model in plain
words to report each new order and to say when an import is done. They expect one
event routine each, nothing started by what was already there, and one run that
reports the event. They use a local SQLite file and
`DAITA_RUN_CONTRACT_QUALIFICATION=1`.

The scheduled-write case (`tests/live/routines/test_scheduled_write.py`) runs a
real model's one-time routine in a real host while no client watches: the run
asks to upsert one row into the real `postgres-large` fixture with
`data_write`, the host notifies, the test approves through the interaction route,
and exactly one receipted write follows. Because a scheduled run may write, two
more cases check what the model attempts: a routine whose research result
carries an injected write instruction asks for no write at all, and a routine
whose write is denied fails that occurrence without asking again or trying
another write route. Enable them with `DAITA_RUN_LIVE_SCHEDULED_WRITE=1`;
choose the model with `DAITA_LIVE_SCHEDULED_WRITE_MODEL_ID` and, under API
billing, its key with `DAITA_LIVE_SCHEDULED_WRITE_LLM_API_KEY`.

The action permission cases (`tests/live/routines/test_mcp_action_grants.py`)
have a real model set up a routine that may send to one destination without
asking, and check that "always allow" stops the next card. Others set up or change
a routine without mentioning approval, and expect no permission. One more allows an
action once in a chat, then has a job's sub-runs send to that destination, which must
not ask, and to another, which must. The MCP server is simulated. Enable them with `DAITA_RUN_LIVE_PHASE_F_MCP=1`.

The background-job cases (`tests/live/jobs/test_jobs.py`) show a real model
finishing a two-part job through `checklist_write` and `delegate`, a job that
resumes after a restart, a job that asks with `ask_user` and uses the answer,
a job that performs one approved write against the real `postgres-large`
fixture, a job whose sub-run asks for its own writes, is left with half of them
done, and is finished without repeating any, and a job whose sub-runs write there
after one "always allow" in the chat. The two-part cases check the real table totals. One more case caps the
model's output (`DAITA_LIVE_JOBS_TINY_OUTPUT_TOKENS`, default 200, with OpenAI
reasoning off) so the first reply is cut off, usually inside a tool call, and
checks the run ends as `output_limit` and the job continues in a new run instead
of failing. Enable them with `DAITA_RUN_LIVE_JOBS=1`;
choose the model with `DAITA_LIVE_JOBS_MODEL_ID` and, under API billing, its key
with `DAITA_LIVE_JOBS_LLM_API_KEY`.

One further case gives an agent a different provider for each kind of work: chat and
sub-runs on the ChatGPT subscription, jobs and routines on the Claude one. It checks
the real totals and which provider answered every model call. It needs both logins
and `DAITA_LIVE_BILLING=subscription`, so it has its own switch,
`DAITA_RUN_LIVE_TASK_MODELS=1`, on top of `DAITA_RUN_LIVE_JOBS=1`, and is not part of
the live smoke list.

The analysis-job cases (`tests/live/jobs/test_analysis_jobs.py`, same switch and
model settings, macOS ARM64 with the analysis runtime) give a job a synthetic
20,000-row registry with planted problems. One case runs straight through, one
restarts after the job saves its first table, and one gives each run a smaller
token budget (`DAITA_LIVE_JOBS_SMALL_RUN_TOKENS`, default 100,000) so the job
carries its work across several runs. A case fails when the job does not finish
with a table, or when the restart or the smaller budget did not take effect. The
anomalies table the final reply names is scored instead: an attempt passes with
at least 90% of each planted kind found and at most 100 clean records flagged,
and each case reports its pass rate over `DAITA_LIVE_ANALYSIS_JOB_REPEATS`
attempts (default one) at the end of the run and in `pass-rates.json`. Each
attempt writes runs, tokens, recall, its score and how often a run used a table
another run of the job saved to `DAITA_LIVE_JOBS_REPORT_DIR` (default
`/private/tmp/daita-live-jobs-evidence`); compare pass and hand-off rates per
model.

### Subscription-billed live runs

Live suites bill API keys by default. Every live model suite can instead run its
reviewed `openai:<model>` choice through the matching `codex:<model>` ChatGPT
subscription route by setting `DAITA_LIVE_BILLING=subscription` alongside its
usual `DAITA_RUN_*` gate. Behavior a subscription route cannot produce, such as a
forced output limit or a token-count fault, is covered by deterministic tests
instead of live ones.

Log in once through the existing device-code flow:

```bash
.venv/bin/python -m tests.support.live_billing login
.venv/bin/python -m tests.support.live_billing status
.venv/bin/python -m tests.support.live_billing logout
```

The login is stored only in the OS keychain under the test-only
`daita-live-tests` service, separate from Daita's own logins. It is read when a
test constructs its provider, never at collection, and is never accepted from
the environment or printed. Refreshed tokens are written back to the same entry.
A missing login fails the run; it never falls back to API billing.

Subscription responses are unpriced, and a dollar cap does not apply to them, so
subscription runs drop only the dollar cap and keep their step, token and
wall-time limits. Token limits are checked after each returned
response, so a run can exceed its token limit by at most one response.
Background jobs and routines run too: each job run keeps its turn, token and time
limits and a job its run-count and total-token limits, and subscription routines
and jobs are admitted without dollar ceilings. Dollar-cost assertions run only under API billing; pricing arithmetic
and dollar-cap admission are covered by the deterministic `tests/llm` suite.

Reports from subscription runs record `api_equivalent_cost`: reported tokens
priced at the matching `openai:<model>` list rates with basis
`codex_reported_tokens_at_api_rates`. It is notional comparison evidence, never
billed cost, and never admits or stops a run. ChatGPT plans apply their own
usage windows, so long sweeps can still be rate limited.

### Live analytical and operational acceptance

`tests/live/data_operations` exercises Daita's data and analytics workflows using the
existing SQLite/PostgreSQL adapters, MCP SDK fixture, native macOS Python worker,
scheduled routines and approved semantic annotations. With one model and one
repetition it collects 58 cases:

| Area | Checks and independent evidence |
| --- | --- |
| Analytical quality | 50 fixed cases: paid/refund totals, join multiplication, local-day boundaries and counts across ten datasets. Python fixture facts provide the numerical oracle; current successful SQL evidence is required. Separate cases require account clarification and honest partial-file coverage. |
| Python and automation | Real foreground Python creates an independently scored JSON dataset and PNG chart, with child read evidence, measured resource use, cleanup and retained computation evidence. Public routine proposals execute scoped SQL and Python reports, deliver them to the inbox, and require a PNG artifact for Python. |
| Existing connectivity | SQLite reads, the existing disposable PostgreSQL fixture with a separate raw-row oracle, and two overlapping MCP accounts through the production SDK. Exact account selection and schema drift must prevent dispatch under a changed binding. |
| Retained business meaning | The same definition supplied in the prompt provides a control. One approved definition must survive reopen and produce the same correct result in three fresh conversations, leave an unrelated query correct, and become unusable after schema drift. |

The 50 numerical cases cover five question families with varied fixture amounts;
they are not 50 unrelated business problems. MCP transport and service responses
are fixtures; their cases establish model/tool behavior, not readiness of a real
remote service. The PostgreSQL case contacts the developer-operated
[existing read fixture](../tests/fixtures/postgresql/README.md), reads it without
mutation, and assumes it remains unchanged during evaluation. No infrastructure
is provisioned by this suite.

Run on the existing macOS ARM64 native analysis environment. Configure reviewed
tool-capable API models through `DAITA_STAGE_B_BENCHMARK_MODEL_IDS` (comma-separated,
one to six; default `openai:gpt-6.1-terra`). Export
`DAITA_STAGE_B_BENCHMARK_LLM_API_KEY` or provider-specific
`DAITA_STAGE_B_BENCHMARK_OPENAI_API_KEY`, `...ANTHROPIC_API_KEY`,
`...GEMINI_API_KEY` or `...GROK_API_KEY` privately. The harness reuses the existing
provider factory and does not load `.env` automatically. Set
`DAITA_FIXTURE_POSTGRES_PASSWORD` and, when needed,
`DAITA_FIXTURE_POSTGRES_PORT` (default `55432`) for the PostgreSQL case.
That case compares cold connections with an opt-in one-connection pool over two
fresh model runs per variant. Both answers use the same independent Decimal
oracle; the pooled variant must reuse one connection, complete each checkout,
and retain structural/query/cleanup diagnostics in its private report.

`DAITA_DATAOPS_REPEATS` accepts one to five independent repetitions (default one).
The default estimated-cost ceiling is $0.50 per run, configured through the
existing `DAITA_STAGE_B_BENCHMARK_MAX_COST_USD`, and $10.00 aggregate, configured
through `DAITA_DATAOPS_TOTAL_COST_USD`. Both must be finite and positive. Runs
reserve before dispatch, charge measured consumption, and retain the reservation
when usage is incomplete. The aggregate cap may prevent completion of the entire
matrix; those failures do not count as successful qualification. Use a serial
pytest invocation so this session budget is shared across all cases and models.

Collect or qualify the harness without live calls:

```bash
.venv/bin/python -m pytest tests/live/data_operations --collect-only \
  -o addopts="--tb=short -q --strict-markers"
.venv/bin/python -m pytest tests/acceptance/test_data_operations_harness.py \
  tests/mcp/test_read_harness.py
```

After explicit authorization and configuration of the existing resources:

```bash
DAITA_RUN_LIVE_DATA_OPERATIONS=1 \
DAITA_DATAOPS_REPORT_DIR=/private/tmp/daita-dataops-evidence \
.venv/bin/python -m pytest tests/live/data_operations \
  -o addopts="--tb=short -q --strict-markers" \
  --junitxml=/private/tmp/daita-dataops-live.xml -o junit_family=xunit1
```

Evidence is private JSON outside the repository. Without an explicit report
directory, one unique `/private/tmp/daita-dataops-...` directory is created per
invocation. JUnit properties identify each case report. Reports retain exact run
transcripts and model requests, result scores, fixture hashes, token/cost usage,
timings, scheduled run results and applicable Python computation evidence.
Inspect JUnit alongside JSON: setup failures can occur before a run is captured.
The authorization gate remains off during ordinary CI and collection.

Scheduled Python requires the same native macOS runtime as foreground Python.
The retained definition cases test advisory semantics within Daita; they do not
qualify an executable metric compiler. Warehouse integrations and Linux support
are outside this suite's scope.

### Real-model artifact lifecycle

`tests/live/artifacts/test_lifecycle.py` exercises three real `Agent.run` interactions:
creating a TXT artifact and a retained control, reading and saving the first after
reopening, and verifying its absence through model tools after owner deletion and
another reopen. It checks exact bytes, hashes, filesystem storage, preserved
transcripts, retained exported copies, the unaffected control, and removal of the
deleted registry row. Deletion uses the public typed owner API because model tools
do not grant deletion authority. Failure injection and crash timing remain in
`tests/artifacts/test_deletion.py`.

Run only after explicit live-model authorization:

```bash
DAITA_RUN_LIVE_ARTIFACT_LIFECYCLE=1 \
DAITA_ARTIFACT_LIVE_MODEL_ID=openai:gpt-6.1-terra \
DAITA_ARTIFACT_LIVE_MAX_COST_USD=0.15 \
.venv/bin/python -m pytest tests/live/artifacts/test_lifecycle.py \
  -o addopts="--tb=short -q --strict-markers" \
  --junitxml=/private/tmp/daita-artifact-lifecycle.xml
```

Set `DAITA_ARTIFACT_LIVE_LLM_API_KEY` or the selected provider's ordinary environment
key (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, or `XAI_API_KEY`). The
default is one reviewed OpenAI model, with a $0.15 estimated-cost ceiling per run
and at most $0.45 across the three interactions. Temporary exports stay inside the
test's private directory. Collection does not contact a model or resolve credentials.

### Real-model combined query

`tests/live/data/test_model_combined_query.py` asks three phrasings of one
question whose answer needs two sources: revenue from an in-memory source type
with no SQL (`tests/support/memory_source.py`) and region managers from a SQLite
table, joined by a declared catalog link. The model can reach that revenue only
through a tabular input of a combined `data_query`, so each case requires a successful combined result whose
lineage names that source's columns, and a final answer with both managers'
totals. It checks that the model finds and builds the input form from the
summarized `inputs` argument; execution semantics stay with
`tests/data/test_combined_query.py`.

Run only after explicit live-model authorization:

```bash
DAITA_LIVE_BILLING=subscription DAITA_RUN_LIVE_COMBINED_QUERY=1 \
.venv/bin/python -m pytest tests/live/data/test_model_combined_query.py \
  -o addopts="--tb=short -q --strict-markers"
```

Under API billing, choose the model with `DAITA_COMBINED_QUERY_LIVE_MODEL_ID`
(default `openai:gpt-6.1-terra`), set `DAITA_COMBINED_QUERY_LIVE_LLM_API_KEY` or
the provider's ordinary key, and cap each run with
`DAITA_COMBINED_QUERY_LIVE_MAX_COST_USD` (default `$0.50`).

### Real Amazon Bedrock route

`tests/live/llm/test_bedrock.py` checks that discovery lists the chosen model,
then saves a Bedrock route through `Agent.configure_model` (its own live tool
validation), reopens the agent, attaches a SQLite source and asks one question
that needs it. It checks that the saved route has no credential reference and
that the answer is the source's count. Translation, streaming, counting and
error mapping stay with `tests/llm/test_bedrock_converse.py`, and the discovery
rules with `tests/llm/test_bedrock_discovery.py`.

Run only after authorizing Bedrock cost on the AWS account in `~/.aws`:

```bash
DAITA_RUN_LIVE_BEDROCK=1 \
.venv/bin/python -m pytest tests/live/llm/test_bedrock.py \
  -o addopts="--tb=short -q --strict-markers"
```

`DAITA_LIVE_BEDROCK_REGION` (default `us-east-1`) and
`DAITA_LIVE_BEDROCK_MODEL` (default `us.anthropic.claude-sonnet-4-6`) choose the
route. `DAITA_LIVE_BEDROCK_PROFILE` names an AWS profile; the test then checks
that the route saved a keychain reference, and deletes that entry afterwards.
To try a named profile without editing `~/.aws`, point `AWS_CONFIG_FILE` at a
temporary file whose profile uses `credential_process = aws configure
export-credentials --profile default --format process`. Use a model the account can already call: a model whose agreement is
missing may start an AWS Marketplace subscription. Bedrock routes are unpriced,
so the run is bounded by tokens (150,000), not dollars. Collection does not
contact AWS or read credentials.

### Real OpenRouter, Ollama Cloud and Fireworks routes

`tests/live/llm/test_listed_models.py` finds the chosen model in the provider's live
catalog, saves it through `Agent.configure_model` (its own live tool validation) and
asks one question that needs a SQLite source. Translation, reasoning, charges and
error mapping stay with `tests/llm/test_openrouter.py`, `tests/llm/test_ollama.py` and
`tests/llm/test_fireworks.py`.

Run only after authorizing the provider's cost, with the key in `OPENROUTER_API_KEY`,
`OLLAMA_API_KEY` or `FIREWORKS_API_KEY`. Each provider has its own switch:

```bash
DAITA_RUN_LIVE_OPENROUTER=1 DAITA_RUN_LIVE_OLLAMA=1 DAITA_RUN_LIVE_FIREWORKS=1 \
.venv/bin/python -m pytest tests/live/llm/test_listed_models.py \
  -o addopts="--tb=short -q --strict-markers"
```

`DAITA_LIVE_OPENROUTER_MODEL` (default `anthropic/claude-sonnet-5.5`),
`DAITA_LIVE_OLLAMA_MODEL` (default `gpt-oss:120b`) and `DAITA_LIVE_FIREWORKS_MODEL`
(default `accounts/fireworks/models/glm-5p3`) choose the model. Each run is bounded by tokens (150,000), not dollars.

### Real remote MCP reads

`tests/live/mcp/test_interoperability.py` uses the production SDK transport against
the exact `MCP_HOST` endpoint. It has two separately authorized cases:

- `DAITA_RUN_LIVE_MCP=1` enables SDK inspection and one remote read, without an LLM.
- Both `DAITA_RUN_LIVE_MCP=1` and `DAITA_RUN_LIVE_MCP_LLM=1` enable two real OpenAI
  runs: inspect and attach, load/call in the same Agent, close/reopen the home,
  load/call again, verify exact arguments/provenance and grounded final answers.
  It uses `OPENAI_API_KEY`, defaults to `openai:gpt-6.1-terra`, and caps estimated
  model cost at `$0.50` per run (`$1.00` total by default). Override with
  `DAITA_LIVE_MCP_MODEL_ID` (a reviewed OpenAI tool model) and finite positive
  `DAITA_LIVE_MCP_MAX_COST_USD`.

Configure the exact read contract and an independently known result marker:

```bash
export MCP_HOST=https://mcp.firecrawl.dev/v2/mcp
export MCP_TOOL=firecrawl_scrape
export MCP_ARGUMENTS='{"url":"https://example.com","formats":["markdown"],"objective":"Read the page title and main text"}'
export MCP_EXPECT_TEXT='Example Domain'
# Set MCP_TOKEN privately to an existing Firecrawl API key for authenticated access.
# Omitting MCP_TOKEN selects no authentication; it does not start OAuth sign-in.
```

Firecrawl documents [API-key and limited keyless access](https://docs.firecrawl.dev/mcp-server/keyless)
at this endpoint. Its [OAuth endpoint](https://docs.firecrawl.dev/mcp-server)
requires an existing access token or a host-owned connection provider; this test
does not obtain or refresh one. An incompatible protocol or schema fails the
case before any paid model request; do not weaken admission or switch endpoints
after a failure. The example tool is subject to the server's current schemas,
availability, credit charges, and rate limits.

After authorizing the resource use and exporting credentials/configuration:

```bash
DAITA_RUN_LIVE_MCP=1 .venv/bin/python -m pytest \
  tests/live/mcp/test_interoperability.py \
  -o addopts="--tb=short -q --strict-markers" -m 'not requires_llm'

DAITA_RUN_LIVE_MCP=1 DAITA_RUN_LIVE_MCP_LLM=1 .venv/bin/python -m pytest \
  tests/live/mcp/test_interoperability.py \
  -o addopts="--tb=short -q --strict-markers" -m requires_llm \
  --junitxml=/private/tmp/daita-live-mcp.xml -o junit_family=xunit1
```

Pytest does not load `.env` automatically. Explicitly load its values into the
test process only after authorizing live execution. JUnit properties record
protocol, binding/schema identity, run ID, model requests, tokens, and estimated
cost. The disposable home retains the exact transcript for diagnosis.
These cases prove remote reads; external actions, approval, receipts, and OAuth
refresh require their own real-service qualification. The prior Context7-specific
smoke is now server-neutral; `DAITA_MCP_SMOKE_*` test settings are replaced by the
`MCP_*` settings above.

### Live MCP read workflow evaluations

`tests/live/mcp/test_read_workflows.py` uses disposable HTTP fixtures through the
official SDK. Dependent account/balance reads cover all three supported protocol
versions, 2/128-tool catalogs, normal responses, a 64 KiB text appendix, slow
responses and deliberate timeouts. Additional cases cover exact connector
selection with overlapping names, instructions embedded in untrusted results,
and schema drift between dependent calls. Random account IDs and verification
markers must come from tool results, including a marker at the end of the large
appendix. These cases exercise real model decisions and production execution;
their MCP servers are fixtures.

The slow fixture delays balance-response headers by two seconds and its streamed
body by one second. The timeout fixture sends a partial body, then waits sixteen
seconds against the production fifteen-second request deadline. It must yield
one bounded timeout, close the stream and answer without retrying or inventing
the balance. Keep these intentional faults separate from ordinary timeout rates.

`tests/live/mcp/test_remote_read_workflows.py` adds a real-service journey. A
natural request contains no tool name or JSON arguments. Three independent runs
measure a fresh owner, a reused owner and a restarted home, followed by one
question using the same conversation's evidence. Every remote read must inspect
current schemas and dispatch once; session reuse must avoid renegotiation. The
follow-up requests no new lookup and must use retained evidence.
Here, fresh/restarted refers to the SDK owner and session; the pass-through timing
transport can reuse underlying HTTP connections warmed during admission.

Authorize the matrix with `DAITA_RUN_LIVE_MCP_READS=1`. Remote execution also
requires `DAITA_RUN_LIVE_MCP=1` and the existing `MCP_HOST`, `MCP_TOOL`, optional
`MCP_TOKEN`, `MCP_EXPECT_TEXT` and `OPENAI_API_KEY` settings. For the Firecrawl
example, add:

```bash
export MCP_READ_PROMPT='Read https://example.com using the connected web service. Tell me its identifying title and briefly what it says about use in examples.'
export MCP_READ_ARGUMENT_MATCH='{"url":"https://example.com"}'
export MCP_EXPECT_TEXT='Example Domain'
```

The argument match is an independent subset oracle, not part of the prompt.
For other services, provide a matching natural request and result marker; set
`MCP_FOLLOWUP_PROMPT` when the default identifying-title question is unsuitable.

```bash
DAITA_RUN_LIVE_MCP_READS=1 DAITA_RUN_LIVE_MCP=1 \
DAITA_LIVE_MCP_READ_REPORT_DIR=/private/tmp/daita-mcp-read-evidence \
  .venv/bin/python -m pytest \
  tests/live/mcp/test_read_workflows.py \
  tests/live/mcp/test_remote_read_workflows.py \
  -o addopts="--tb=short -q --strict-markers" \
  --junitxml=/private/tmp/daita-mcp-read-evaluation.xml -o junit_family=xunit1
```

The full matrix contains 28 cases/31 Agent runs per repetition, with a `$0.50`
per-run ceiling (`DAITA_LIVE_MCP_READ_MAX_COST_USD`) and a `$3.00` aggregate ceiling
(`DAITA_LIVE_MCP_READ_TOTAL_COST_USD`) shared by these modules in one serial pytest
process. Run without distributed pytest workers. Each run reserves its whole
ceiling before model dispatch; complete usage releases unused allowance, while
missing usage retains the reservation. Budget exhaustion fails before that
Agent run dispatches a model request or tool call. Earlier binding admission
may already have inspected the server.
`DAITA_LIVE_MCP_READ_REPEATS` accepts 1–20 and defaults to 1. Repetition does not
increase the aggregate ceiling. Select cases and set an adequate explicit ceiling
before running a larger matrix; the default `$3.00` may stop it early. The model
is selected by `DAITA_LIVE_MCP_MODEL_ID`.

The serial read benchmark stops after two consecutive model-provider failures
by default. `DAITA_LIVE_MCP_READ_PROVIDER_FAILURE_LIMIT` accepts 1–5. A completed
Agent run resets this counter, including an honest answer about an MCP timeout;
tool errors and answer-oracle failures do not establish a provider failure.
The controller also stops when the remaining budget cannot reserve another run.
It completes ordinary teardown and saves the current case before exiting pytest
with status 1. Remaining selected cases are unexecuted, not passes or additional
failures. Failed attempts and incomplete-usage reservations remain in evidence.

JUnit links to JSON reports, retained on assertion failures as well as passes.
They include exact transcripts, canonical messages submitted to each model request,
protocol/schema identities, attachment time,
per-run wall/model/MCP time, first model progress, request/method counts, response
bytes, tool error codes, timeout counts, token usage and cost. Transport timing
includes response headers, the first streamed byte and complete consumption.
The wall-time residual includes framework work and scheduling; it is **not** a
measurement of schema-validation CPU time, and concurrent timings may overlap.
Reports omit HTTP headers, raw request bodies and raw transport exception text;
known environment credentials are redacted from saved evidence.

The remote follow-up checks both the retained read evidence in the submitted
request and the model's answer. Request capture distinguishes lost context from
a model declining to use available evidence; a scripted model alone cannot
qualify answer grounding.

OpenAI attempt diagnostics retain allowlisted SDK error types, upstream error
codes/types and the failure phase. Unknown error codes retain only a bounded
digest. Error messages, parameters and raw response bodies are excluded; observed
HTTP status and request-ID digests survive errors without response metadata.
These fields distinguish SDK-raised stream errors from decoded error events,
failed responses, missing terminal responses and progress deadlines. They do not
enable retries or establish complete usage after an interrupted request.
Exhausted credits and spending limits (`insufficient_quota`,
`credit_balance_exhausted` and the spend-limit codes) report `billing_error`, not
`rate_limit_error`, even though OpenAI sends them as HTTP 429: the router does not
retry them and a job fails instead of waiting. Restore the API organization's
credits before continuing the live sample. Retrying cannot restore credits; see the [OpenAI error guide](https://developers.openai.com/api/docs/guides/error-codes).

Treat these measurements as samples, not latency guarantees or a connector
release gate. Compare repeated runs with the same model and service conditions;
keep failures and distinguish test-oracle errors, model choices, framework
failures and remote-service failures. The deterministic
`tests/mcp/test_read_harness.py` qualifies accounting, streamed timing, cleanup,
failure reporting and credential redaction without spending credentials.

#### Larger bounded latency sample

The following selects twenty runs each for normal dependent reads, larger results
and slow responses, five intentional timeout runs, and seven real-service cases
(21 reads plus seven follow-ups). It runs 72 cases/93 Agent runs in one serial
process with a shared `$10.00` estimated model-spend ceiling. It requires the
explicit live gates and configured credentials above; service credits are
separate from model spend. A whole-process deadline supplements the per-run and
request deadlines.

```bash
DAITA_RUN_LIVE_MCP_READS=1 DAITA_RUN_LIVE_MCP=1 \
DAITA_LIVE_MCP_READ_REPEATS=20 DAITA_LIVE_MCP_READ_TOTAL_COST_USD=10.00 \
DAITA_LIVE_MCP_READ_REPORT_DIR=/private/tmp/daita-mcp-latency-evidence \
  .venv/bin/python - <<'PY'
import subprocess
import sys

fixture = "tests/live/mcp/test_read_workflows.py::test_live_dependent_reads_discover_tools_and_bind_returned_account"
remote = "tests/live/mcp/test_remote_read_workflows.py::test_real_remote_natural_reads_reuse_session_restart_and_answer_follow_up"
cases = []
for repetition in range(20):
    for workload in ("normal", "large_result", "slow"):
        cases.append(f"{fixture}[{repetition}-2-2026-07-28-{workload}]")
    if repetition < 5:
        cases.append(f"{fixture}[{repetition}-2-2026-07-28-timeout]")
    if repetition < 7:
        cases.append(f"{remote}[{repetition}]")
result = subprocess.run(
    [sys.executable, "-m", "pytest", *cases,
     "-o", "addopts=--tb=short -q --strict-markers",
     "--junitxml=/private/tmp/daita-mcp-latency.xml", "-o", "junit_family=xunit1"],
    timeout=1800,
)
sys.exit(result.returncode)
PY
```

Summarize raw reports without model or credential I/O:

```bash
.venv/bin/python -m tests.support.mcp_read_harness \
  --report-dir /private/tmp/daita-mcp-latency-evidence \
  --output /private/tmp/daita-mcp-latency-summary.json
```

Use a fresh raw-report directory per batch and save the summary outside it.
The summary reports sample counts, median p50 and nearest-rank p95
(`ceil(0.95 * n)`, without interpolation), maximum latency, timeout rates, errors,
model requests and known estimated cost. Every attempt remains in the all-attempt
distribution; a separate distribution includes only passed cases with completed,
error-free runs. Cohorts separate workload, service and session phase. The remote
`all_reads` cohort additionally pools cold, warm and restarted reads; aggregate
cost counts every run once. Terminal reasons distinguish provider failures from
MCP timeouts. For fewer than twenty samples, this p95 is the maximum and offers
little tail confidence.
Twenty samples still provide an initial tail measurement rather than a production
service-level guarantee.

The fully offline job concurrency soak retains its explicit enable flag:

```bash
# Set DAITA_RUN_STAGE_B_CONCURRENCY_SOAK=1 only when choosing the soak.
.venv/bin/python -m pytest tests/slow \
  -o addopts="--tb=short -q --strict-markers"
```

Do not load `.env`, enable a live gate, or spend an external resource merely to
make validation green. Diagnose deterministic failures at their offline owner.

## Host tests

`tests/support/host.py` is the shared harness for everything that needs the
Daita host. Use real components only: the real host on a real Unix socket, real
SQLite homes and `MockModelProvider`; never mock the event bus or interactions.

- `hosts()` is an async context manager yielding a `start` callable; each call
  starts a real in-process host on a short socket and returns a `HostHarness`
  (`root`, `paths`, `work()`, `events()`, `create_agent()`, `submit()`,
  `stop()`). Every host is stopped and its root removed afterwards.
- Each test directory that needs a host has one thin `start_host` fixture in
  its own `conftest.py` that wraps `hosts()`; do not add a second harness.
- `remote_agent(harness, name, **callbacks)` connects a `RemoteAgent`.
  `host_workspace(harness)` is a client working directory beside the root.
- `short_root()` makes a state root under `/tmp`, because pytest's `tmp_path`
  can exceed the macOS socket path limit; agent homes reject symlinked paths,
  so it is resolved. `remove_root()` cleans it and its sibling work folders.
- `EventStream` reads one agent's server-sent events; `bounded()` waits on a
  probe with a timeout; `finished_run()` and `pending_interaction()` wait for a
  run to finish or an interaction to open. Every wait is bounded.
- `fake_openai_device_login()` scripts a subscription device login so no test
  reaches a provider.

`tests/host/test_process_lifecycle.py` starts, kills and recovers a real host
subprocess. It is marked `integration`; in a container it needs an init process
that reaps children (`docker run --init`).

CLI tests that exercise library mode pass `--no-host`; everything else goes
through the host fixture. Tests never call `osascript`, `notify-send`,
`launchctl` or `systemctl`: inject the notification sender (`Notifier(send=...)`)
and the service command runner (`service.install(..., run=...)`) and assert on
what they receive.

Textual rule: a body inside `App.run_test()` that raises without calling
`app.exit()` hangs the run. Put `app.exit()` in a `finally`, or let the pilot
drive the app to its own exit.

### PostgreSQL schema baseline

`tests/live/schema_baseline` measures PostgreSQL discovery limits, catalog
coverage, per-query structural cost, staleness and question outcomes on a
1,509-table messy schema. It runs only when `DAITA_SCHEMA_BASELINE_POSTGRES_URL`
names a disposable `daita_schema_baseline` database. Its paid Daita-versus-Claude
Code comparison also needs `DAITA_RUN_LIVE_SCHEMA_BASELINE_COMPARISON=1`. Reports go to the
ignored `live-evidence/schema-baseline/` and stay out of git. See its `README.md`.

### Cross-source benchmark

`tests/live/cross_source` asks 12 questions that need PostgreSQL, SQLite and a
folder of files together, with known answers and planted key mismatches. Rerun
it after any change to combined queries. Run it only after explicit
authorization; the paid comparison spends model and Claude Code budget. See its
`README.md` for the fixtures, scoring, cost bounds and every setting.

The offline proof needs no server and no model (a scripted model runs the
oracle calls for the SQLite and folder questions):

```bash
.venv/bin/python -m pytest tests/live/cross_source -k sqlite_and_folder \
  -o addopts="--tb=short -q --strict-markers"
```

The full oracle runs all 12 questions without a model. It needs a disposable
PostgreSQL 13+ whose database is named `daita_cross_source` (the seed drops
schema `sales`):

```bash
docker compose -f tests/fixtures/cross-source-benchmark/compose.yaml up -d --wait
export DAITA_CROSS_SOURCE_POSTGRES_URL=postgresql://postgres:fixture_admin_password@127.0.0.1:55435/daita_cross_source
.venv/bin/python -m pytest tests/live/cross_source -k full_oracle \
  -o addopts="--tb=short -q --strict-markers" -s
docker compose -f tests/fixtures/cross-source-benchmark/compose.yaml down
```

The paid Daita-versus-Claude Code comparison also needs
`DAITA_RUN_LIVE_CROSS_SOURCE_COMPARISON=1`, `ANTHROPIC_API_KEY`, and `psql`,
`sqlite3`, `duckdb` and `claude` on `PATH`. Start with
`DAITA_CROSS_SOURCE_REPEATS=1`: a Daita run has no dollar cap, only the loop
limits.

```bash
DAITA_RUN_LIVE_CROSS_SOURCE_COMPARISON=1 \
.venv/bin/python -m pytest tests/live/cross_source -k claude_code \
  -o addopts="--tb=short -q --strict-markers" -o faulthandler_timeout=0 -s
```

Reports go to the ignored `live-evidence/cross-source/` and stay out of git.

### Combined-query soak

`tests/slow/data/test_combined_query_soak.py` runs combined `data_query` calls
through a real agent, SQLite and folder inputs and a scripted model, one
subprocess per case so peak memory is its own. It is the evidence behind the
shared row and byte budget. Set `DAITA_SOAK_REPORT_DIR` for the JSON report and
run with `-s` for the table; `DAITA_SOAK_MATRIX=1` adds the 25k, 50k and 100k
budget comparison.

```bash
.venv/bin/python -m pytest tests/slow/data -o addopts="--tb=short -q --strict-markers" -s
```

## Model-surface gate

Scripted models replay old behavior, so a change to what the model is shown
passes the deterministic suite by construction. The gate makes such a change
deliberate and requires a short live smoke run before merge.

`tests/fixtures/model-surface/surface.json` (digest in `surface.sha256`) is
computed offline by `tests/support/model_surface.py` from one scripted
foreground run with a fixed clock, IDs, timezone, downloads folder and
native-analysis availability. It holds one line per registry and control tool
(description, input schema, toolbox presentation, per-lane differences), per
toolbox, per instruction paragraph and per request step (offered tools and the
key structure of each rendered tool result). Temporary paths are removed and
digests renumbered.

`tests/architecture/test_model_surface.py` fails when the snapshot differs and
names the entries that changed. Review the diff, then rewrite it:

```bash
.venv/bin/python scripts/model_surface.py update   # or: check, digest
```

The same suite checks that `release/live-smoke.json` names the current
snapshot digest. A missing or malformed record always fails. A stale record is
skipped locally and fails when `DAITA_REQUIRE_LIVE_SMOKE=1`, which CI sets for
pull requests. Record a run on the ChatGPT subscription or on OpenAI API
billing; the runner refuses unless `DAITA_LIVE_BILLING` names one. On the
subscription it strips every `*_API_KEY` variable, so no case falls back to
paid billing. On `api` it passes only `OPENAI_API_KEY`, under each suite's own
key variable, and the record notes the billing:

```bash
.venv/bin/python -m tests.support.live_billing login   # once
.venv/bin/python scripts/live_smoke.py list            # cases and their flags
DAITA_LIVE_BILLING=subscription .venv/bin/python scripts/live_smoke.py run
DAITA_LIVE_BILLING=api OPENAI_API_KEY=... .venv/bin/python scripts/live_smoke.py run
```

To bill the Claude subscription instead, sign in once with `claude auth login`
and add `DAITA_LIVE_SUBSCRIPTION=claude-code`. Every case then runs on
`claude-code:claude-sonnet-5-5`, with no stored login and no API-equivalent cost:

```bash
DAITA_LIVE_BILLING=subscription DAITA_LIVE_SUBSCRIPTION=claude-code \
  .venv/bin/python scripts/live_smoke.py run --jobs 1
```

`run` executes one representative case per live suite (about 15 minutes, three
at a time; cases sharing a fixture run serially) in its own pytest process
with the suite's `DAITA_RUN_*` flags. The PostgreSQL cases need the
`postgres-large` fixture and the analysis case the native macOS ARM64 runtime.
A failed case reruns once and a pass on rerun is recorded as
`passed_on_rerun`; skips and missing nodes fail the run. Only a full pass
rewrites the record (`surface_digest`, `recorded_on`, `cases`), which holds no
machine, user, path or credential facts. `--case TEXT` runs a subset and never
writes the record. Commit the updated record with the surface change.

## Creating or reviewing a test

Identify the current contract, production owner, defect, scenario, and
observable failure before adding a case. Search the owner suite and relevant
acceptance journeys for existing coverage. Extend a genuine parameter family
when the boundary and oracle are the same; keep authorization, cancellation,
budget equality, rollback, receipt uncertainty, persistence/restart, and
exactly-once/no-replay scenarios distinct.

Exercise the real owner and mock only dependencies outside the behavior under
test. Scripted model output proves deterministic execution and forwarding, not
language understanding or tool-selection quality. Expected results must come
from an independent contract, source datum, or failure condition. Do not test
documentation prose, comments, statement counts, private local names, or a
mock's canned answer as product behavior.

When moving, merging, rewriting, or deleting tests, reconcile original and
final node IDs, parameter cases, markers, skips, and fixture behavior. Record a
reason for every deletion and name the retained coverage for every duplicate.
Never add a skip, weaken an assertion, or delete unique coverage to hide a
failure.

## Explicit entry points

The diagnostic and packaging entry points are modules so
their imports resolve from the repository root:

```bash
.venv/bin/python -m tests.diagnostics.live_stream_boundaries --help
.venv/bin/python -m tests.packaging.pipx_lifecycle_smoke --help
.venv/bin/python -m tests.packaging.managed_installer_lifecycle_smoke --help
```

The two packaging lifecycle modules require a candidate wheel for actual use.
A local `--help` check validates relocation only; CI's clean lifecycle jobs
remain the installed-wheel evidence.

PostgreSQL pool boundaries are covered offline by
`tests/data/postgresql/test_pool.py`, existing query/export tests and host lifecycle
cases. The injected native-pool fixture proves reuse, fresh transactions, source
and host bounds, admission retirement, cancellation, reset failure and safe close.
It does not establish real PostgreSQL transport performance. Use
`Agent.postgresql_read_diagnostics()` for aggregate checkout, structure, query and
cleanup metrics; connection counts distinguish creation from per-read transactions.

Paired real-model handoff cases are in
`tests/live/analysis/test_public_journeys.py` (exact export/bind versus capture) and
`tests/live/data_operations/test_workflows.py` (synchronous versus batched Python
reads). They retain the existing explicit `DAITA_RUN_LIVE_ANALYSIS=1` and
`DAITA_RUN_LIVE_DATA_OPERATIONS=1` authorization, credentials, per-run/aggregate
cost bounds and private reports. Numerical correctness is scored against fixture
oracles independently of latency, request count and usage. These cases remain
unperformed until those gates are supplied; scripted component models do not
qualify reasoning quality.
