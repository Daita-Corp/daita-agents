# Durable state contract

`daita.storage.protocols.StateStore` composes the existing domain-owned protocols.
It is the embedded composition boundary, not the interface every consumer should
accept. Job and routine supervisors use `GraphSupervisorStore` and
`RoutineSupervisorStore`; transcript writers, catalog owners, artifact storage,
and other domains retain their smaller contracts. Canonical declarations stay
with their domain. Mypy checks implementation and consumer conformance; the
architecture check verifies composition and dependency boundaries rather than
requiring every public SQLite helper to become a backend operation.

SQLite is the default durable backend. `SQLStateStore` implements the shared
state operations and strict record codecs over an injected `SQLDatabase`.
Applications can supply a database adapter without copying those operations.
`SQLStateStore` is optional: a non-SQL backend can implement the existing
domain-owned protocols composed by `StateStore` and run the same contract suite.

`Agent.create`, `Agent.open`, deletion and home upgrades select local storage.
`Agent.from_storage` composes the same runtime over caller-admitted storage.

## Opening supplied storage

```python
from daita import Agent

# The application has acquired exclusive ownership, fenced prior writers,
# validated/upgraded all storage and initialized the expected agent identity.
agent = await Agent.from_storage(
    agent_id=expected_agent_id,
    state=state_store,
    advisory_storage=documents,
    artifact_storage=artifact_bytes,
    config=agent_config,
    secret_provider=secrets,
    keychain=credentials,
)
try:
    result = await agent.run("Summarize the current catalog.")
finally:
    await agent.close()
# Only after successful close: close supplied resources and release ownership.
```

This entry point verifies the stored identity before recovery, recovers abandoned
effects and unfinished transcripts, opens the existing artifact lifecycle, and
starts the existing supervisors. It borrows all three supplied storage resources;
closing the agent drains its runtime without closing their clients or state
handle. Admission cancellation settles started work and closes a composed runtime
before returning cancellation. Keep resources and ownership alive throughout that
await. Failure to drain must not be followed by releasing ownership beneath work.

No local home or workspace is created. `agent.home`, local-file delivery and
persisted model-configuration controls are unavailable. Supply `AgentConfig` or
an injected provider each time; the application owns configuration persistence.
Creation, deletion, schema validation/upgrades, credentials, ownership renewal
and fencing belong to the application. This API does not implement them.

## Memory and skill documents

`daita.storage.advisory.AdvisoryStorage` supplies synchronous transactions beneath
the existing `MemoryStore` and `SkillStore`. It does not replace their semantics.
The three collections contain canonical bytes:

| Collection | Key | Content |
| --- | --- | --- |
| `memory` | `MEMORY.md` or `USER.md` | Existing UTF-8 document and sensitivity label |
| `skills` | Valid skill name | Existing complete `SKILL.md` bytes |
| `retained-skills` | SHA-256 hex digest, without prefix | Immutable rendered skill bytes |

`get` reads one bounded document; `scan` returns the complete bounded collection
or rejects overflow; `usage` returns count and total bytes without loading content.
`put` and `delete` run only in write transactions. Reads see a consistent snapshot;
writes serialize all affected reads, quota checks and mutations within the agent.
Every changed/recreated document has a fresh opaque revision (1–256 characters),
including restoration of earlier bytes. Preflight uses that revision to reject
changes made while approval was pending. A document's revision is transport
metadata, not a new home-format revision.

The stores retain encoding, sensitivity, bounds, index validation, approval
preflight and retained-skill digest checks. The caller owns physical schema and
transport lifetime. Normalize transport failures to `StorageError`; an unknown
commit or lost ownership propagates to the execution owner and stops the run,
without becoming a model-visible retry opportunity. No adapter may blindly replay
a write. Transactions and transport waits must have finite bounds.

## SQL adapter extension

Supported imports are `SQLStateStore` and `run_sql_transaction` from
`daita.storage.sql`, and `SQLDatabase`, `SQLConnection`, `SQLCursor` and
`StateIntegrityError` from `daita.storage.sql_connection`. A custom adapter may
instantiate `SQLStateStore(database)` or subclass it to own admission and cleanup.
Do not override domain operations to change storage behavior.

The synchronous connection contract runs in worker threads. It uses qmark
parameters, tuple rows, consistent read snapshots and serialized short writes
within a logical home. Trusted dialect expressions cover insertion ordering,
null-safe comparison, conflict columns and caller extraction. Adapters own
parameter translation, physical isolation, bounded waits and driver-error
normalization. An unknown commit must stop further writes; never replay it.
`run_sql_transaction` supplies the existing cancellation owner for adapter writes.

The shared SQL uses no SQLite-only construct outside these hooks:

- `insertion_order` must order rows by when they were inserted, unchanged by
  later updates. Only `effect_receipts` is read this way (a job's receipts, in
  reservation order), so an adapter must supply it for that table. No stored
  column records that order. SQLite uses `rowid`.
- `conflict(columns)` receives every upsert's canonical conflict columns and
  returns the adapter's physical conflict target.
- `distinct_operator` is the null-safe inequality operator.
- `caller_expression(column)` extracts the caller principal from a stored run
  input.

The supplied database is borrowed: `SQLStateStore.close()` clears its own caches,
not the database's pools or credentials. The composing caller must drain active
operations, close the state handle, then release its owned resources. Opening a
connection must not recover effects or acquire execution authority implicitly.

The canonical `CURRENT_DATABASE_SQL`/`CURRENT_SCHEMA` in
`daita.storage.sqlite_schema`, schema inspection in `daita.storage.schema_contract`,
and the registry in `daita.storage.home_migrations` are the shared format sources.
Schema projection must reject unsupported semantics rather than silently discard
them. Released migration definitions remain immutable. Migrations run on local
files, so an adapter upgrades its store through a SQLite round trip (below)
rather than re-expressing them.

Keep concrete drivers, tenant/security policy, object layout, provisioning,
lease services and deployment checks in the consuming application. The framework
owns reusable semantics and local defaults, with no infrastructure-specific
release fingerprint or second feature-migration sequence.

## Upgrading an adapter's store

When a release advances the home revision (see
[agent-home upgrades](LOCAL_STATE_UPGRADES.md)), upgrade the adapter's store
before using it with that release. The framework's migrations run unchanged on
a SQLite copy:

```python
import sqlite3
from pathlib import Path

from daita.hosting.home_upgrade import upgrade_state_directory
from daita.storage.home_migrations import (
    HOME_MIGRATIONS,
    insert_migration_row,
    revision_database,
)

def upgrade_store(directory: Path, stored_revision: int) -> None:
    # 1. Export: an empty database at the store's revision, then its rows.
    sql, schema = revision_database(stored_revision)
    with sqlite3.connect(directory / "state.db") as connection:
        connection.executescript(sql)
        for migration in HOME_MIGRATIONS[:stored_revision]:
            insert_migration_row(connection, migration)
        export_rows(connection)  # adapter-owned: every row, in `schema`'s shape
    write_saved_model_configuration(directory)  # adapter-owned; config.json, if any
    # 2. Upgrade with the registered migrations.
    upgrade_state_directory(directory)
    # 3. Load: replace the store's rows with the upgraded database's.
    load_rows(directory / "state.db")  # adapter-owned
```

`revision_database(revision)` returns the SQL that creates an empty database at
any revision from 1 to the current one, and the `SQLiteSchema` that revision's
migration checks. `upgrade_state_directory(directory)` takes an absolute
directory holding `state.db` and, if the agent has a saved model configuration,
`config.json`. It runs the registered migrations with the same staging, upgrade
journal, crash recovery, ledger history and schema checks as a local home, then
validates every current record and the model configuration. A directory without
`config.json` upgrades as a local home without one does. A migration that would
change any other home file (`agent.toml`, memory, skills, artifacts) is refused
with `StateCompatibilityError` before anything is staged. Revision 3 also reads
artifact manifests under `artifacts/`; supply them there when a delivery refers
to an artifact. On success the previous files stay under `.home-rollbacks/`;
after an interruption, calling it again finishes or discards the unfinished
upgrade.

The adapter still owns exporting and loading rows, its physical schema and
indexes, mapping its keys to the canonical ones, credentials and tenant
security, taking the store out of service and holding the directory exclusively
for the whole round trip, and keeping its own backup until the load commits.

`tests/fixtures/state-upgrades/revision-3-to-4/` and `revision-4-to-5/` publish
each change as data: `before/state.sql` and `before/config.json` are a small home at
the older revision, and `after/` holds the records and configuration the upgrade
must produce. An adapter's test loads `before` into its store, runs its round trip and
compares the store's rows with `after/state.sql` loaded into SQLite;
`tests/storage/test_state_directory_upgrade.py` does the same for the framework.

## Ownership and lifecycle

Connection setup and recovery are separate operations. `SQLiteStateStore.open`
initializes or validates a database and opens a handle; it does not change live
receipts into uncertain outcomes. `recover_started_effect_receipts` is explicit,
agent-scoped, atomic, and idempotent. Opening extra reader/test handles cannot
perform recovery.

The lifecycle owner must follow this order:

1. Acquire exclusive ownership of the agent before any recovery or execution.
2. Connect and validate identity, schema and configuration.
3. Recover abandoned effects, then unfinished transcripts, then start supervisors.
4. Drain executions and storage operations, close resources, then release ownership.

Local composition retains `run/host.lock` through this sequence. Direct store
callers are responsible for ownership before invoking recovery. `Agent.from_storage`
requires that ownership already be held; it does not acquire or renew it.

A remote backend must bind each execution handle immutably to one agent and one
writer epoch. Every mutation must validate current ownership in the same short
transaction as its state change. A stale owner must fail even after a process
pause, lease expiration, connection replacement, or network partition. Reads by
run/artifact ID must also remain confined to the admitted agent. Application
filters, job revision checks, and a connection-pool session lock do not provide
these guarantees. Recover only after a successful ownership takeover; connecting
another worker is not evidence that its predecessor stopped.

External I/O must stay outside database transactions. A database fence cannot
undo an external effect that was already dispatched. Persist the effect receipt
before dispatch, retain uncertain outcomes, and reconcile them without replay.

`effect_receipts.target` (nullable text) holds what a receipt's effect acts on.
`unsettled_effect_receipts(agent_id, target=..., run_id=...)` returns the unresolved
receipts with that target or none, leaving out another run's effect still under
way. `start_effect_receipt(..., target=..., settles=...)` resolves the receipts
named in `settles` and reserves the new one in one transaction, and raises
`EffectUnresolvedError` when an unresolved receipt for the target is not among them.

## Transactions, retry and failure outcomes

Implementations preserve validation, domain exceptions, bounds, ordering,
timestamps and atomic boundaries. A successful await means durable commit.
Cancellation before a mutation starts leaves no changes; cancellation after it
starts must settle or expose an unknown outcome before releasing its resources.

`storage/errors.py` owns the backend failure categories:

| Error | Required meaning | Caller behavior |
| --- | --- | --- |
| `StorageUnavailableError` | Transient read failure or mutation known not to have committed; rollback settled | Bounded backoff is safe |
| `StorageCommitUnknownError` | A mutation may have committed; its acknowledgement is missing | Inspect durable state; never blindly resubmit |
| `StorageOwnershipLostError` | The execution handle no longer owns the agent | Stop work; require a fresh ownership acquisition |
| Domain conflict/validation error | A logical precondition failed | Follow that operation's domain contract |

Backends must not translate every transport exception into a retryable error.
SQLite maps busy/locked failures only after a failed read or a completed rollback.

Supervisors retry known non-commits with capped backoff. They also retry an
unexpected error (one that is not a typed storage error, such as a driver error
the adapter did not map) up to five consecutive times; a successful pass resets
the count. Unreconciled unknown commits, lost ownership and
the fifth consecutive unexpected error stop their driver and cancel remaining
workers. Retries re-run only the supervisor's own reads and claims; uncertain
effects are never replayed, and storage errors must not become ordinary executor
failures eligible for automatic replay.

`Agent.background_status()` returns one payload-free `SupervisorStatus` each for
`jobs` and `routines`, with `state`, `consecutive_failures`, a code-owned
`failure_code`, `active_runs` (the runs in progress) and `skipped_routines` (the
routines that recorded a missed or overlapped slot in the last 7 days). Logs and status never include driver error messages or
connection details.

| State | Meaning for a host |
| --- | --- |
| `running` | Healthy. |
| `retrying` | A pass failed and will be retried; `failure_code` says why. No action needed. |
| `failed` | The supervisor gave up and will not run again in this open agent. Background jobs or routines of that kind do not progress. `failure_code` is the typed storage code, or `supervisor_failed` for an unexpected error. |
| `stopped` | Not running: not started, closed, or stopped because host admission closed. Not a failure. |

A `failed` supervisor is restarted only by closing the agent and opening it again
with normal ownership admission; `wake()` cannot bypass it. Daita's own host
does this: every 15 seconds it checks each open agent and reopens one whose
supervisor is `failed`. It waits for runs and open questions first, for at most
30 minutes, because closing an agent cuts off its runs. It tries at once, then
after 30 seconds, doubling up to 15 minutes, until the supervisors have run
without an error for 10 minutes. A failed reopen is retried the same way; an
agent a person closed or deleted is not, and one another process owns is never
taken over. The person gets one notification when a reopen fails or does not
last, and `daita host status` names the agent and the code meanwhile.

A program that embeds Daita does this itself: poll `background_status()`, and
close and reopen the agent when any status is `failed`, preferably once
`active_runs` is 0.

| Operation family | Atomic boundary and replay rules |
| --- | --- |
| Job update | Compare-and-set on the job's revision; a conflicting writer re-reads and retries |
| Job finish | Terminal state and the Done delivery commit together |
| Routine claim/finalization | Occurrence, routine revision, reservation/settlement and delivery stay consistent; stale claim tokens fail |
| Transcript start | Explicit `predecessor=None` asserts an empty conversation; a supplied predecessor is checked atomically; omission preserves legacy unchecked continuation |
| Transcript append/completion | Exact ordered positions; final assistant text and terminal result commit together; completion is not an idempotent replay API |
| Source/permission edits | Registration, current snapshot and permission changes retain their composite transaction |
| Effects | Receipt reservation precedes dispatch; terminal observation is immutable; recovery records uncertainty without executing effects |
| Artifacts | Registry lifecycle transitions use current state; immutable bytes are published before a ready reference; byte I/O occurs outside the transaction |

Job models, codecs and the existing domain owners remain the semantic
authorities. A second backend should reuse these decisions and extract
remaining pure decisions from transaction code as needed. It must
not copy the SQLite scheduler or introduce a second execution engine. Keep
cross-domain atomic operations intact when narrowing consumer interfaces.

## Bounded access

- Job and routine supervisors poll once a second only while a job is running
  or a routine claim was transiently refused. Otherwise they wait for a wake
  (starting, answering, a finished run, resolving an effect), the next routine
  due time, the end of a quota hold or of a stale routine claim's lease, with a
  300 second backstop, so an idle agent makes no store calls. Error backoff is
  separate and capped at five seconds.
- The catalog keeper reads the source list and unreadable-catalog marks only
  when woken (attach, refresh, detach, a source use or lookup miss, a person's
  source action). It reads a source's state only when that source's probe or
  full check is due, and otherwise waits for the next due time with the same
  300 second backstop, so an agent with no sources, or no source due, makes no
  store calls.
- `conversation_run_page` returns 1–100 ascending turns after an exclusive
  `after_turn_index` cursor. Continue after the final returned index; an empty
  page ends traversal. Each page uses one read snapshot and batches its messages.
- `conversation_access` checks existence and caller access across all turns
  without materializing transcripts. Restricting the check to a page is unsafe.
- Artifact lists accept an exclusive `(created_at, artifact_id)` cursor with an
  explicit 1–1000 limit. Cursor traversal does not depend on the cursor row still
  existing. Cursor and offset cannot be combined.

Full-history `conversation_runs` and unbounded artifact inventory reads retain
compatibility for callers explicitly requesting complete materialization. They
are not suitable for interactive remote pagination. Full conversation reads now
also batch messages, eliminating the per-turn query. Existing offset-based
artifact consumers remain supported; new large-list consumers should use cursors.

Connection pools and storage concurrency limits must be chosen for the backend
and measured across all active agents. SQLite's pressure permits are local
execution policy, not a PostgreSQL connection budget. Keep deadlines, connection
acquisition and transaction duration bounded; do not hold a database connection
while waiting for a model, source, or artifact operation.

## Conformance and release gates

Maintain the home contract and transformation sequence once. Backend physical
execution remains adapter-owned. Qualify any custom implementation against the
same logical cases, then add its own real transport and failure checks.

```bash
.venv/bin/python -m pytest tests/storage/contracts
.venv/bin/python -m pytest tests/hosting/test_storage_resilience.py tests/storage/test_remote_readiness.py
```

The portable factory opens independent handles to disposable state. The default
is SQLite. Downstream pytest plugins can indirectly parameterize
`state_store_factory` with their own fixture name without editing the shared
cases; see [testing](TESTING.md). The cases use logical operations rather than
concrete store internals. Missing adapter prerequisites must fail qualification.

Coverage includes job records, identity and
transcript recovery, passive connection setup, scoped effect recovery, job
receipt order, analysis-evidence upserts, transcript pages/access, artifact
lifecycle/cursors, and routine authority/claims/budgets/recovery/delivery,
catalog/permission detach, semantic digest CAS, learning review stamps and
connector revisions. SQLite-specific cases additionally exercise real
process contention, transaction rollback, read snapshots and query-count budgets.
Supervisor integration cases exercise transient and terminal storage failures,
health reporting, idle polling and prompt wakeup without model calls.

Before integrating a remote agent home, extend qualification to the complete
composition and deployment. Mandatory remaining acceptance areas include:

- Competing processes and connections claiming the same work.
- Ownership takeover while the previous process is paused; rejection of every
  stale mutation family, including transcripts, receipts, configuration and deletion.
- Crash/cancellation before commit and lost acknowledgement after commit;
  readback proves the outcome without duplicate budgets, deliveries or effects.
- Cross-agent reads/writes using reused object IDs and actual database credentials.
- Cold open, configuration and immutable-byte recovery, schema mismatch, and
  a consistent backup/restore across records and referenced bytes.
- Representative latency, query counts, connection peaks, retention growth and
  total database work across many active and idle agents.

The backend contracts do not prove complete remote agent execution, distributed
ownership, transaction-pooler compatibility or production capacity. Remote
configuration, artifact/skill bytes and whole-home conversion remain separate
implementation and qualification work.

## Test reconciliation

The graph transaction cases left with graph jobs; checklist jobs are covered by
the job-record cases in the portable suite. SQLite read-snapshot fault injection
stays in its original suite. Three identity/transcript cases were added in the
initial slice.

Nine existing routine test functions moved into `contracts/test_routines.py`,
retaining their assertions and all changed-authority parameter values. Their
storage setup now uses the backend fixture. Shared record constructors live in
`tests/routines/_storage_support.py`; SQL fault injection and codec tests remain
with routines. Effect restart tests now invoke explicit recovery after opening.
No original behavior case was removed or weakened.
