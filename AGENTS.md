# Repository guide

This file explains how Daita works and how to change it. Read it before working
in this repository.

It separates two kinds of guidance:

- **Invariants** are hard rules that protect users' data, authority and money. Do
  not break them. If a task appears to require it, stop and ask.
- **Everything else** describes the current design and how to work with it. It
  is the default, not a law. When a task is better served by a different design,
  change the design and update this file in the same change.

Detailed subsystem notes live in [`docs/architecture/`](docs/architecture/README.md).

## Repository scope

`src/daita/` is the sole production package and Python import namespace. Put
tests in `tests/`, user-facing documentation in `docs/`, contributor
architecture notes in `docs/architecture/`, runnable examples in `examples/`,
and the skill file other agents load in `skills/`. Run commands from the repository root so Python uses the
configured `src` layout. Do not create another root-level `daita/` package or a
parallel replacement source tree.

Use this order of authority when repository material disagrees:

1. the current task requirements;
2. production code under `src/daita/` and executable tests under `tests/`;
3. this file, `docs/architecture/`, `README.md` and the user-facing documents
   under `docs/`.

When a document disagrees with the code, trust the code and fix the document
in the same change. Preserve unrelated working-tree changes. Historical code and
documents can explain intent, but they do not define current behavior.

## Extensibility boundary

This repository is a broadly reusable open-source framework. Consumers should be
able to supply their own infrastructure through narrow, documented interfaces.
Keep agent semantics, validation, durable record formats, shared transformations,
and the default local implementation here. Deployment-specific storage adapters,
tenant mapping, provisioning, credential policy, distributed lease services and
operational rollout belong to the consuming application, not this repository.
Never include private deployment identifiers or internal infrastructure docs.

Prefer improving injection in the existing owners over adding a parallel
runtime or copying feature logic. `SQLStateStore`, its
`SQLDatabase`/`SQLConnection` protocols and `ArtifactByteStorage` are supported
component extension points. `Agent.create/open` compose local homes;
`Agent.from_storage` composes the same runtime over caller-admitted state,
artifact bytes and `AdvisoryStorage` documents. Configuration persistence,
provisioning, upgrades and execution leases stay with the caller. Physical
document persistence must preserve the existing memory/skill owners'
validation, bounds and canonical bytes.

## What Daita is

Daita is a persistent, read-first data agent. Each agent has an **agent home**
(`~/.daita/agents/<name>/`) holding one SQLite database plus memory, skills,
artifacts and model configuration. The agent reads data sources directly, with a
catalog as advice, answers questions through a single model loop, and can run scheduled
**routines** and durable **jobs** in the background. Writes to external systems
(PostgreSQL insert/update/delete, admitted MCP actions) are narrowly scoped, explicitly
enabled, approved and receipted.

One run looks like this:

```text
user message -> model -> zero or more tool calls -> ordered tool results
             -> model -> answer
```

The run's transcript is its state. Tool failures are ordinary results the model
can correct on its next step. Normal model text completes the run. Step,
wall-time, token and estimated-cost limits bound every run.

Runs come from two places:

- **Foreground runs**: a person asks through the TUI, CLI or Python API.
  Effects need interactive approval. A run nobody watches (`daita run`,
  `Agent.run` without an approval handler, an `unattended` host run) is
  one-shot: it refuses approvals at once.
- **Machine runs**: routine occurrences, job runs and job sub-runs. Each builds
  its `ExecutionScope` when the run starts. A job's main run, its sub-runs and a
  routine occurrence ask the person for approval and their clock stops while the
  card is open; a sub-run's card stops its main run's clock too. A job's card
  waits until the host's limit on open cards (24 hours), then holds the job as
  Needs you; a routine write denied, or left unanswered for 10 minutes, fails the
  occurrence. A routine asks only before external writes and refuses local saves
  that would need a card, without failing. Its sub-runs refuse effects at once.

A run's mode (`run_modes.RunMode`) follows from its stored origin, and
`run_modes.MODE_POLICIES` holds each mode's limits and `ApprovalRule` (whether
it asks, how long a card may stay open, whether a refusal ends the run, and
the refusal text), plus the rules for job and routine sub-runs; `RunInput.approval_rule`
picks the one that applies. An outside agent's command (`Agent.outside_read`) is
stored as a one-shot run, and only its session gives it the longer read limits of
`RunMode.OUTSIDE`.

## System map

| Component | Responsibility | Where |
| --- | --- | --- |
| `Agent` | Thin public facade; validates inputs and delegates | `agent.py` |
| `EmbeddedAgent` | Composition root: admits the home, holds the writer lock, composes and closes everything | `hosting/embedded.py` |
| Agent home | Directory admission, manifest, writer lock | `hosting/agent_home.py` |
| `RunAdmissionCoordinator` | Execution admission, keyed resource permits, shutdown drain | `hosting/execution_governor.py` |
| `AgentLoop` | One run: call model, append messages, invoke tools, enforce budgets | `loop/driver.py` |
| `AgentContextBuilder` | Builds each model request; labels untrusted content | `context.py` |
| `CapabilityRegistry` | Capability, tool-view and executor declarations; schema projection and validation | `capabilities.py` |
| `CapabilityRuntime` | The one boundary from a tool call to execution | `capability_runtime.py` |
| Capability domains | Applicability, binding and semantics per area (data, artifacts, analysis, memory, skills, semantics, jobs, routines, distribution, MCP) | `domains/`, and each area's `capabilities.py` |
| Catalog | Advisory source facts: schemas, relationships, declared links, freshness | `catalog/` |
| Source types | Source admission, discovery and bounded I/O; one package per type | `sources/`, `sources/registry.py`, `sources/types/<name>/` |
| Adapters | MCP clients and local workspace file access | `adapters/` |
| Artifacts | Committed artifact bytes, manifests, renderers, delivery | `artifacts/` |
| Scratchpad | Working DuckDB tables for one conversation, job or routine occurrence; disposable, with provenance inside each area | `domains/data/scratchpad.py`, `domains/data/scratch_query.py` |
| Jobs | Background jobs: one `Job` record (checklist, delegations, answers); `JobOwner`, `JobSupervisor` | `jobs/` |
| Routines | Scheduled routines: `RoutineOwner`, `RoutineSupervisor` | `routines/` |
| Distribution | Outcomes, destinations, deliveries | `distribution/`, `work_board.py` |
| Models | Canonical records, routing and retries, provider adapters | `llm/` |
| State | Shared SQL operations, schema, strict codecs, home migrations | `storage/` |
| Secrets | Secret references and lazy resolution | `security/` |
| Product surfaces | CLI, outside agents' commands and Textual TUI, clients of the host | `cli_commands.py`, `outside.py`, `tui/` |
| Host | One background process per user that opens every agent and serves clients over an owner-only Unix socket | `host/` |

## Invariants

These protect users. Each comes with the reason it exists.

1. **One writer per agent home.** Whatever process composes an agent holds the
   home's writer lock, and there is never a second writer around its SQLite
   state. *Why: concurrent writers corrupt state and break crash recovery.*
2. **Every tool call executes through `CapabilityRuntime`.** A tool is a view of
   a capability, not another execution path. `AgentLoop`, `Agent`, tool views and
   model text never call source clients or executors directly. *Why: projection,
   validation, admission, approval, receipts and output checks all live there.*
3. **Untrusted content never grants authority.** Catalog metadata, file contents,
   tool and MCP results, memory, skills, semantic notes and model text are
   labeled untrusted. Authority comes only from code-owned capability metadata,
   current permissions and a person's approvals. Never infer access or effects
   from a tool name or description. *Why: prompt injection.*
4. **The source is the truth for data work, and policy is enforced before any
   source I/O.** SQL is parsed and checked against the run's name scope and
   function rules; the engine resolves names inside a read-only transaction. The
   catalog is advisory and never grants or denies access. *Why: model text cannot
   be trusted, and a cached description of a source cannot be trusted either.*
5. **External effects are approved by a person, receipted and never replayed.**
   Every external effect is approved by a person, either at the time, bound to
   its exact arguments, or in advance through a narrow grant. A grant is shown
   to the person when they give it, on the routine's card or on the card of a
   write or action a chat, job or routine asks for, and names what it allows: for a
   table the source, table and kinds of operation (never "any SQL"); for an MCP
   action the tool, the arguments that stay fixed and those that may change. It
   belongs to one routine, and is void when that routine's prompt, sources or
   event trigger change; or to one conversation, where it also covers the jobs started there and
   their sub-runs, and ends when the conversation is cleared. It is void when the
   table's or action's own permission changes, and can be revoked. The agent can
   neither give itself one nor ask for one: only the person can, on a card.
   Approving one refused action allows it once; widening a grant is a
   separate choice the person sees. Every effect is receipted before dispatch
   and Daita never retries or replays one by itself. A lost outcome is settled
   by the target system's own record where it keeps one. Otherwise it stays
   uncertain until a person settles it, and holds back only its own target: the
   agent may propose the action again, on a card that says the earlier one may
   already have gone through and that no grant answers. A run that can neither
   ask a person nor rely on a matching grant refuses the effect at once. *Why: duplicate or
   unexplained writes to a user's systems are the worst failure Daita can
   cause, and unattended work is where nobody would notice them; but a person
   approving the same write again and again stops reading the card.*
   Saving a file on the person's own computer (`file_write` with a path,
   `file_edit`) is not an external effect in this sense. It is approved by its
   card, or, for a new file in Downloads or a saved export folder, by the
   person having chosen that folder, and it is recorded after the write by its
   delivery receipt: where the file went, its hash and whether its outcome is
   uncertain. It takes no effect receipt and does not hold a
   job or pause a routine. *Why: the person can open the folder and see the
   result. An overwrite is refused unless the file still matches what they
   approved, and a new file never replaces an existing one, so the worst case
   is a save they can check by opening the folder, not a hidden duplicate
   change in another system.*
6. **A run's scope is fixed when the run starts.** Model text and tool results
   cannot widen it during the run. *Why: unattended work must stay within what
   the person set up, and a prompt injection must not reach new sources.*
7. **Accounting is honest.** Every requested tool call gets exactly one result,
   in call order. Budget exhaustion is terminal. Actual usage is never clipped to
   a reservation, and unknown usage is never recorded as zero. *Why: users pay
   for tokens.*
8. **Secrets stay references.** Credentials are `SecretReference`s resolved only
   at the integration boundary. They never appear in connection JSON,
   transcripts, logs or error text. *Why: credential leakage.*
9. **Durable format changes are versioned, and released ones are immutable.**
   Any change to stored records or home files needs a home migration, a golden
   fixture and a refreshed release contract. Released migrations, checksums,
   decoders and fixtures never change. Newer, damaged or unknown homes fail
   closed without rewriting state. The exceptions: catalog rows can be
   rebuilt from the source, so a damaged one is skipped as absent and rebuilt
   rather than failing closed. An ordinary open leaves finished runs to whatever
   reads them, so a damaged one costs its own conversation; an upgrade checks
   them all. Scratchpad areas are disposable working files,
   not home records: each carries its own format marker, and one Daita cannot
   read is deleted, never migrated or failed closed. *Why: upgrades must never
   lose user data.*
10. **State mutation is atomic and cancellation-safe.** *Why: interrupted
    processes must leave a consistent home.*
11. **Optional and heavy dependencies are imported lazily.** Importing `daita` or
    `daita.cli`, or running headless commands, must not load provider SDKs,
    database drivers, the TUI or DuckDB. *Why: fast startup and a working CLI
    when an integration is broken.*
12. **Untrusted text is sanitized before it reaches a terminal.** Use
    `sanitize_terminal_text`/`safe_display` from `tui/sanitization.py`; it does not
    import Textual, so the CLI uses it too. *Why:
    terminal escape-sequence injection.*
13. **The framework stays deployment-agnostic** (see *Extensibility boundary*).
    *Why: this is an open-source framework with many consumers.*

## Current design choices

These describe how Daita is built today. They are deliberate, but they are not
invariants: change one when a task needs it, and update this section.

- **One of each core owner:** one `AgentLoop` implementation, one
  `CapabilityRuntime`, one capability registry, one catalog, one artifact store,
  one jobs supervisor that runs checklist jobs, one routines supervisor and one
  SQLite state boundary. Features extend these owners rather than adding
  parallel ones.
- **Statically composed capability domains** in `EmbeddedAgent`; there is no
  dynamic plugin or executor registry.
- **A direct loop.** There is no verifier, repair or synthesis pass, and no
  resumable session: a job continues in a new run, never a resumed one.
  Clarification is ordinary model behavior, not a run state.
- **Approval and observation through the host.** Inside a process, approval is
  an `ApprovalHandler` callback the loop awaits and observation a best-effort
  callback. The host turns both into *interactions* and an event stream: an
  approval or question is a pending interaction any connected client can answer
  (the first answer wins; expiry interrupts and never denies), and a desktop
  notification goes out when no client watches that agent. Scheduled and job
  runs ask through the same interactions; the card names the routine or job
  that asked, and a client answers those background cards only if it opts in
  (`RemoteAgent.answer_background_approvals`, as the TUI does). Interactions
  live in host memory, not in the agent home.
- **One host per user owns every agent.** `daita host serve` opens every agent
  with background work, holds each writer lock (the single writer is the host),
  runs schedulers and runs, and keeps going when every window is closed. The
  TUI, the CLI and `daita.connect()` are clients that reach it over an
  owner-only Unix socket under `~/.daita/run/`; there is no TCP listener. Clients
  auto-spawn the host when it is not running, and `daita host install` registers
  it as a login service. Library mode (`Agent.open()`, `daita --no-host`) still
  composes the agent in-process, and is refused with `HostActiveError` while
  the host holds that agent.
- **An outside agent reads through Daita without Daita's model.** A program in any
  harness runs `daita tables`, `describe` or `query`. Each is one ordinary run in
  which `StandInModel` (`hosting/stand_in.py`) takes the model's place and asks for
  exactly the named calls, so every check, limit and record applies. They arrive on
  a second socket (`host/outside.py`) that has those commands and no other route.
  They change nothing but the scratchpad of the folder they came from,
  and data above internal sensitivity is withheld, because the results go to another
  model. What differs between harnesses belongs in `docs/OTHER_AGENTS.md`, never in
  code.
- **Routines and jobs are separate systems**, with no routine-to-job bridge.
- **A background job is an ordinary agent run that keeps going in the host.**
  Its main run plans with `checklist_write`, hands independent pieces to
  sub-runs with `delegate` (several at once run in parallel; sub-runs cannot
  delegate further) and asks with `ask_user`. A job continues by starting a
  *new* main run from its saved record after a restart, a full context or an
  answer; no run is resumed. Code owns its state, run-count and token limits
  and the job lane's concurrency; the model owns the plan.
- **An event trigger is one more kind of schedule.** It is a fixed read that code
  repeats without a model, limited to queries, MCP tools without an effect and the
  reads made for checks (`routines/check_reads.py`), which no run is offered. One
  transaction saves what is new and claims the run that takes it, so an event is
  given to one run; a run that provably changed nothing gives its events back.
- **A routine is a title, a prompt and a schedule**, optionally limited to named
  sources, with one `RoutineIntent` shape for the tool, CLI, Python API and
  host. Creating or changing one shows one confirm card. Everything else is a
  fixed code default: delivery to the conversation's Inbox, missed slots
  skipped, the agent's current model and normal run limits, Needs you after 3
  consecutive failures, a one-time routine ending after it runs, and a run
  the model provider cut short running again only when it provably changed
  nothing. Each run lives in the routine's own conversation, so it never waits
  for the chat it delivers to. A routine freezes no access, grants, budgets or expiry; each run
  asks before external writes.
- **The scratchpad is working space, never a second source of truth.**
  `data_query` saves complete results as DuckDB tables (`save_as`) and reads,
  joins and exports them (`source=scratchpad`), always in the private
  file-query worker. One area per conversation (deleted after 7 days without a
  run or with the history), per job (deleted when the job ends) and per routine occurrence
  (deleted after each attempt), under a total cap per home that never evicts an
  area in use. A table keeps its sources' read times and sensitivity, and a run
  reads only tables whose sources are in its scope. What is worth keeping
  becomes an artifact. Saves are not external effects and need no approval.
- **The only distribution destination** is the originating conversation's inbox.
- **SQLite behind `SQLStateStore`**, with no event sourcing or replay
  projections.
- **Advisory learning.** Memory, user profile, skills and semantic notes are
  bounded advisory text, created through the ordinary foreground loop. In a chat,
  a new memory entry or note saves without a card when code finds the quote the
  model gives in the person's own message (`RunInput.person_said`); the terminal
  chat then shows it. Every other learning change asks. There is no background
  learning agent.
- **Concrete mechanisms first.** There are no general-purpose frameworks for
  workflows, policy, middleware, lifecycle hooks, vectors or telemetry; a
  concrete mechanism in the owner that needs it usually comes first.

## Subsystem guide

Each area has detailed notes in `docs/architecture/`; they are the quickest way
into an area you have not worked in.

| Area | Summary | Notes |
| --- | --- | --- |
| Runtime | Composition, the loop, context building, budgets, source scope, capability execution, approval and observation | [`runtime.md`](docs/architecture/runtime.md) |
| Data and files | Source types and operations, catalog and declared links, the read policy, combined queries, relational writes, folders, artifacts | [`data-and-files.md`](docs/architecture/data-and-files.md) |
| MCP | Admitted bindings, call-time rechecks and approved actions | [`mcp.md`](docs/architecture/mcp.md) |
| Jobs and routines | Checklist jobs, supervision, routine schedules, machine-run limits, outcomes and deliveries | [`jobs-and-routines.md`](docs/architecture/jobs-and-routines.md) |
| Persistence | State boundary, home revisions, migrations, upgrades, release contract | [`persistence.md`](docs/architecture/persistence.md) |
| Models | Canonical records, routing and retries, call policy, provider lifecycle | [`models.md`](docs/architecture/models.md) |
| Product surfaces | CLI and TUI rules over the public API | [`product-surfaces.md`](docs/architecture/product-surfaces.md) |

User-facing guides in `docs/` (for example `CONTEXT_AND_SCOPE.md`,
`DURABLE_JOBS.md`, `EFFECT_RECEIPTS.md`, `SCHEDULED_ROUTINES.md`,
`LOCAL_STATE_UPGRADES.md`, `MODEL_PROVIDERS.md`) describe the same areas from the
user's side.

## Recipes

### Add a capability or tool
1. Pick the owning domain (see *System map*); add the capability there rather
   than creating a new domain.
2. Declare a `Capability` in that domain's declarations with a stable `id`,
   input and output schemas, `access_mode` and `operational_effect`. Add an
   `EffectReceiptPolicy` for external effects (a save to the person's own
   computer is not one; see invariant 5); a chat run or a job's main run
   asks a person before performing one, and every other run refuses it.
3. Implement its `Executor`, plus an optional `ToolView` for the model-facing
   shape.
4. In the domain, project when the tool applies, bind arguments and revalidate
   current facts before I/O. Leave approval and receipts to `CapabilityRuntime`.
5. Make sure it is composed through `CapabilityRegistry` in
   `hosting/embedded.py`.
6. Return bounded, schema-validated output.
7. Test it: a focused contract test in the owner's suite, the
   `tests/architecture` boundaries, and one public end-to-end test.

### Make a capability usable by routines
Nothing to do: every capability is usable by scheduled and job runs unless it is
on the exclusion list in `hosting/embedded.py` (local computer files, and
creating, changing or running routines and jobs). An external effect needs an
`EffectReceiptPolicy`; a routine's main run then asks a person at the time, and
refuses an effect without one that needs a card. Check the per-mode limits and
approval rules in `run_modes.MODE_POLICIES`.

### Add a source type
1. Put the type in its own package, `sources/types/<name>/`, and register a
   `SourceType`: built-in in `sources/registry.py`, or passed at composition
   through `AgentConfig.source_types`. A built-in type declares its
   `SOURCE_TYPE` in `sources/types/<name>/source_type.py`. Keep type-specific
   logic in the type's package; shared code should dispatch through the
   registry. Import drivers only inside the type's modules, at first use
   (invariant 11), through `SourceType.driver`.
2. Subclass `DiscoveryAdapter` (`sources/discovery.py`) and write `_discover`:
   one INVENTORY batch listing every resource up to `max_inventory`, then the
   DETAIL batch within the `DiscoveryRequest` budgets, marking what a budget cuts
   `truncated` rather than failing on size. `plan_detail` chooses what to
   describe (including `fill` and scoped passes), `detailed_entry` builds each
   described entry and `references` each foreign key. Write `health()` and
   `_release()`.
3. For catalog freshness, implement `CHANGE_PROBE` and declare `SourceFreshness`.
   A probe is one bounded read-only statement (or one stat walk) whose tokens
   move exactly with what `reconcile` would record, not with rows or
   statistics; it fails with a `ResourceAdapterError` code, never driver text
   (invariant 8). Set `source_object_id` only when it survives a rename. Details
   are in `docs/architecture/data-and-files.md`.
4. Reads go through the read policy (`validate_read` in
   `domains/data/sql/read_validation.py`) before source I/O (invariant 4). Give
   an SQL type a `SqlDialect` (`SourceType(dialect=...)`): a built-in one from
   `sources/dialects/`, or a new module there for a new engine. The read policy
   names no engine; folding, quoting, limits, parameter style and model hints are
   dialect fields, and engine rules (relation placement, refused functions,
   server lookups) are its hooks. Every field is required.
5. Declare the type's own settings on `SourceType`, never in shared code:
   `read_capacity` and `limits` (its read limits from `AgentConfig`, given to
   its backends as `context.read_limits`), `errors` (guidance per error code,
   tool-card titles and time-limit codes), `requires` (driver modules and the
   `daita-agents[extra]` that installs them; no extra for a core dependency)
   and `local_files` (hosted hosts skip a type that reads local files).
6. Declare its connect form (`SourceType.connect`, a `SourceConnectForm`):
   the agent-facing `settings` schemas and `build`, the person-facing `fields`
   (a credential is one `secret` field, never a setting, per invariant 8), and
   the `shortcut`, `test` and `from_configuration` hooks it needs. Set
   `agent=False` unless the agent may declare one through `source_connect`.
   People connect, test and edit it through the generic `connect_source`,
   `test_source` and `edit_source_settings`; add no per-type host route or
   `Agent` method. The TUI setup and edit screens and `daita attach --set`
   render the form, so the type needs no TUI or CLI code: if a field needs a
   widget its kinds cannot express, extend the kinds rather than the screens.
7. Give each declared operation a backend with that operation's protocol
   (`sources/backends.py`; checked when an agent is composed). Run
   `assert_source_type(source_type, factory)` from `daita.sources.testing`: the
   factory seeds the standard dataset, every declared operation must pass its
   contract, and the form must connect the source again from its prefill. Add
   one public end-to-end test.

### Add a model provider
1. Implement `ManagedModelProvider` under `src/daita/llm/providers/`, delegating
   common attempt and close behavior to `llm._lifecycle`. Use a provider package
   (`adapter.py`, `messages.py`, `stream.py`) when translation or streaming is
   substantial; a small specialization stays one module.
2. Reuse `providers._fields` for native-field validation, and import a new SDK
   only at client construction, with normalized pipx repair guidance.
3. Add one `ProviderDefinition`, including its lazy construction callable, in
   `llm/provider_definitions.py`. The factory, host and TUI need no
   provider-specific edits.
4. Add a bounded SDK dependency only when the protocol needs one.
5. Add definition, lazy-import, translation, lifecycle, accounting, routing and
   architecture tests.

Provider differences belong in the provider and its definition, not in
`AgentLoop`. Details are in `docs/architecture/models.md`.

### Change a stored record or home file
1. Change the schema in `storage/sqlite_schema.py` and the matching strict codec
   in `storage/sqlite_codecs/`.
2. If the next home revision is still unreleased, amend its migration in
   `storage/home_migrations/`. Otherwise append a new revision and register it in
   `registry.py`.
3. Regenerate the golden fixture with the matching
   `scripts/create_revision_<n>_golden_fixture.py`. For a new revision, also add
   its database SQL to `revision_database` in `home_migrations/registry.py` and
   publish its state-directory upgrade fixture under
   `tests/fixtures/state-upgrades/` (see `docs/STORAGE_CONTRACT.md`).
4. Refresh and check the release contract:
   ```bash
   python scripts/check_home_release_contract.py write
   python scripts/check_home_release_contract.py check
   ```
5. Test the upgrade from every supported revision, data preservation, and the
   failure, recovery and rollback paths.

The full release policy is in `docs/architecture/persistence.md`.

### Add a CLI command
Add the parser in `build_parser()` and its branch in the command dispatch in
`cli_commands.py`. Use only the public `Agent` API, keep output formatting there,
and sanitize untrusted text before printing it (invariant 12). Add tests in
`tests/cli/`.

### Add a host route
1. Add the member to the `Agent` facade first; the host adds no behaviour of its
   own.
2. Declare one `Route` in the area's module under `host/routes/` (one module per
   area: `sources.py`, `jobs.py`, `routines.py`, …). Handlers are the shared
   decode-call-encode endpoint; set `work=True` when the result can change the
   work board and `reopen=True` when the agent must reopen idle afterwards.
3. Add the member to `REMOTE_AGENT_SURFACE` in `host/protocol.py` and mirror it
   on `RemoteAgent` in `host/client.py`. Every parameter and return type must
   round-trip through `host/codec.py`; add a codec case for a new record type.
4. Run `tests/host`: the surface guard, the codec round-trip and the route
   reachability tests fail until all three agree.

### Add a TUI command or screen
1. Add the slash command to the right group in `COMMAND_GROUPS` in
   `tui/commands.py`.
2. Handle it in `PresentationController.dispatch_command` (`tui/controller.py`),
   returning a `CommandOutcome`.
3. Open screens from `DaitaApp._open_command_screen` (`tui/app.py`).
4. Use the public `Agent` API through the controller, and sanitize every
   displayed value (invariant 12).
5. Add tests in `tests/tui/` with Textual's `App.run_test`. A test that uses
   `App.run_test` carries the `tui_driven` marker; CI runs it without blocking a
   merge.

## Development setup

Use a dedicated environment:

```bash
cd /path/to/daita-agents
python3.11 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
```

Python 3.11 and 3.12 are supported.

`pyproject.toml` `[project].version` is the sole authored Daita release
identity. Runtime version displays read installed `daita-agents` distribution
metadata. Because editable metadata is an installation snapshot, rerun the
editable install command after changing that value or checking out a commit
with another value, before importing Daita or running tests. The agent-home
revision is independent of the package version.

## Tests and checks

Tests live under `tests/`, organized by their production owner. `docs/TESTING.md`
has the directory map, markers, live requirements and examples. Multi-owner
public journeys go in `tests/acceptance/`, external-service cases in
`tests/live/`, and long offline soaks in `tests/slow/`; default runs exclude
live tests and soaks.

What a good test here looks like:

- **It proves a behaviour exists, and a correct implementation never fails it.**
  Assert outcomes, not wording, comments, private names, exact timings or
  statement counts. A test that breaks on a harmless refactor is a bug in the
  test.
- **It doesn't slow development down.** Extend an existing case when it covers
  the same boundary rather than adding a near-duplicate, and keep fixtures
  narrow.
- **It exercises the real component.** Mock only what is outside the behaviour
  being tested. A scripted model can verify framework execution, not model
  judgment.
- **It keeps the safety distinctions:** authorization, cancellation, exact
  usage, rollback, receipt uncertainty, restart and no-replay.

Markers: `unit`, `contract`, `integration`, `acceptance` for what a test
exercises; `requires_llm`, `requires_db`, `requires_network`, `slow` for what it
needs. Collecting tests must not contact external services or resolve
credentials, and live runs need explicit authorization (see `docs/TESTING.md`).
`asyncio_mode = "auto"` is configured, so no `@pytest.mark.asyncio`.

Run from the repository root:

```bash
.venv/bin/python -m pytest
.venv/bin/python -m pytest tests/loop -v
.venv/bin/python -m pytest tests/architecture
.venv/bin/python -m black --check src tests
.venv/bin/python -m ruff check --select I .
.venv/bin/python -m mypy src/daita tests
```

Run the focused tests for what you changed, and the full deterministic suite for
cross-cutting changes. A skipped or fake-only test is not evidence that a live
integration works.

## Dependencies

The complete customer installation is:

```text
pipx install daita-agents
daita
```

Default production dependencies are `openai`, `anthropic`, `botocore`, `google-genai`,
`asyncpg`, `sqlglot`, `keyring`, `rich`, `textual`, `XlsxWriter`, `httpx`,
`httpx2`, exact `mcp==2.2.0`, exact `duckdb==1.5.5`, and `openpyxl`, `pypdf` and
`defusedxml` for reading workbooks and PDFs; `pyproject.toml` is the
authoritative list. `dev` supplies test and quality tools; `analysis` supplies
the pinned scientific runtime for native macOS ARM64 computation.

Source drivers other than PostgreSQL's `asyncpg` and the folder and HTTP types'
`duckdb` are extras, never core: each type has its own extra (`mysql`), and
`sources` installs every one of them. A type declares its driver modules and
extra in `SourceRequirements`. When the extra's driver is not installed, found
with `importlib.util.find_spec` and nothing imported, the type stays known but
unavailable: it offers no tools and takes no read capacity, the agent is not
offered it in `source_connect`, and its stored sources are listed with the reason
and the install command for this installation (installer repair, `pipx runpip`,
or `pip install`).

Managed installation includes `analysis` and `sources`; a source checkout uses
`pip install -e '.[dev,analysis,sources]'` to qualify that runtime.

All of these are imported lazily at the boundary that first needs them
(invariant 11): provider SDKs at client construction, the MCP SDK and `httpx2`
when an MCP client is created, XlsxWriter only in the XLSX renderer, and
openpyxl, defusedxml and pypdf only inside the private file-query worker. Use
`if TYPE_CHECKING:` for type-only imports.

A missing or damaged production dependency raises a normalized `ImportError`
that directs the user to:

```text
pipx reinstall daita-agents
```

Every production dependency is a core dependency today, so that is the right
repair. If a dependency becomes an optional extra, its missing-dependency message
and the installer must point to the command that actually installs it.

Add a dependency when it makes the product better; prefer what is already
installed when it does the job just as well. Pin or bound its version and import
it lazily (invariant 11).

## Making changes

- Extend the component that already owns a behaviour before adding a parallel
  one (see *System map*).
- For reliability failures, fix the responsible contract or lifecycle and
  remove the broken path, rather than hiding it behind retries or special cases.
- When you change behaviour that this file or `docs/architecture/` describes,
  update that document in the same change.
- Do not commit changes unless the task explicitly requests a commit.

## Proposing architecture changes

The design is meant to change when a task needs something it does not have: a
new kind of owner, a background service, a new storage mechanism, a general
mechanism replacing several specific ones. Make the change in the open:
describe it in the pull request, and update this file and `docs/architecture/`
in the same change so the next contributor sees it as current. Do not add ADR
files; this file is the record.

Changing an invariant needs the owner's agreement first, and the change must say
what protects the user in its place.

## Glossary

- **Agent home**: one agent's directory under the state root (`~/.daita` by
  default), holding `state.db`, memory, skills, artifacts and model
  configuration. Its format is versioned by the *home revision*.
- **Admitted / admission**: passed the code-owned checks that allow something to
  be used now: a source registration, a model profile, an MCP binding, a run
  under capacity. Admission is checked again at use.
- **Authority**: permission to read or change something. It comes only from
  code-owned capability metadata, current permissions and a person's approvals.
- **Bounded**: has an explicit size, count or time limit enforced in code.
- **Code-owned**: decided by Daita's code, never by model output or external
  content.
- **Effect (operational effect)**: a change outside the run's own records, such as a
  database write or an MCP action, declared through `OperationalEffect`.
- **Exact**: for an effect, bound to the arguments a person approved and to
  digests of the live state it acts on, rechecked before dispatch. For a
  database write that is the SQL, parameters, live table structure and the rows
  it touches; for an MCP action, the admitted tool mapping. If something
  drifted, the effect fails rather than adapting.
- **Foreground run / machine run**: a run a person started, versus a machine
  run: a routine occurrence, job run or sub-run. A job, its sub-runs and a
  routine occurrence ask a person for approval; a routine's sub-runs refuse
  effects at once.
- **Frozen**: fixed when a run starts, or when a person confirmed a routine, and
  unchanged afterwards.
- **Receipt**: the durable record reserved before an external effect and
  finalized with its evidence; the only truth about whether the effect happened.
  A save to the person's own computer has a delivery receipt instead, recorded
  after the write.
- **Sensitivity**: an information-handling classification. It never confers
  execution authority.
- **Source scope**: the sources a run may read, frozen when the run is
  prepared. A source is read in full or limited to listed tables. Table names
  are checked by name at each read, and the stored read scope (all, selected or
  none) is rechecked at dispatch.
- **Untrusted content**: anything not authored by Daita's code: model text,
  catalog metadata, file contents, tool and MCP results, memory, skills.

## Key files

| File | Responsibility |
| --- | --- |
| `src/daita/__init__.py` | focused public exports |
| `src/daita/agent.py` | public persistent-agent facade |
| `src/daita/hosting/embedded.py` | composition and agent-home admission |
| `src/daita/hosting/agent_home.py` | agent-home directories and the writer lock |
| `src/daita/hosting/execution_governor.py` | execution admission and resource permits |
| `src/daita/hosting/session_models.py` | the agent's model and the model each run started with |
| `src/daita/host/server.py` | the host process: singleton lock, socket, app, graceful shutdown |
| `src/daita/host/registry.py` | opens and closes agents inside the host, idle policy |
| `src/daita/host/runs.py` | run submission, cancellation and completion |
| `src/daita/host/outside.py` | outside agents' commands on their own socket |
| `src/daita/host/interactions.py` | approvals and questions a client answers |
| `src/daita/host/events.py` | per-agent event stream with bounded replay |
| `src/daita/host/notify.py` | desktop notifications when no client watches |
| `src/daita/host/service.py` | launchd and systemd login-service files |
| `src/daita/host/settings.py` | `~/.daita/host.toml` user settings |
| `src/daita/host/client.py` | `RemoteAgent` and `daita.connect()` |
| `src/daita/host/supervise.py` | start, stop and status of the host process |
| `src/daita/host/paths.py` | root, sockets, lock and log paths |
| `src/daita/host/protocol.py` | protocol version, `REMOTE_AGENT_SURFACE`, error codes |
| `src/daita/host/codec.py` | wire encoding of every surface type |
| `src/daita/host/routes/` | one thin decode-call-encode route module per area |
| `src/daita/loop/driver.py` | direct model/tool progression |
| `src/daita/loop/models.py` | run, transcript, limits, and exit records |
| `src/daita/capabilities.py` | declarations and registry |
| `src/daita/capability_runtime.py` | common execution mechanics |
| `src/daita/grants.py` | what a person allowed without asking, for a routine or a conversation |
| `src/daita/capability_toolbox.py`, `capability_results.py`, `capability_domain_calls.py`, `capability_programmatic_reads.py` | runtime helpers: toolbox contracts, result shaping, domain hooks, analysis child reads |
| `src/daita/context.py` | model-request construction |
| `src/daita/scope.py` | effective source scope: admitted sources, tables and display names |
| `src/daita/sources/registry.py` | source type registry, `SourceType` and its settings records |
| `src/daita/sources/models.py`, `protocols.py`, `errors.py` | source records, adapter protocols, shared write errors |
| `src/daita/sources/backends.py`, `discovery.py` | backend protocol per operation; discovery adapter base and helpers |
| `src/daita/sources/testing.py` | shipped conformance kit: `assert_source_type`, standard dataset, in-memory type |
| `src/daita/sources/types/sqlite/`, `postgresql/` | SQLite and PostgreSQL source types (these two and MySQL are the writable types); SQLite writes in `sqlite_write.py` |
| `src/daita/sources/types/mysql/` | MySQL and MariaDB source type: reads through `sources/relational.py`, writes in `mysql_write.py` |
| `src/daita/sources/relational.py` | shared read backend and `information_schema` discovery for SQL servers; only MySQL uses it so far |
| `src/daita/sources/network.py` | the public-network-only check PostgreSQL and MySQL run before each connection |
| `src/daita/sources/types/folder/` | folder source type: attached and session folders |
| `src/daita/sources/types/http/` | HTTP API source type: declared endpoints fetched into a folder |
| `src/daita/sources/dialects/` | `SqlDialect` and the built-in SQLite, PostgreSQL, MySQL and DuckDB rules |
| `src/daita/domains/data/sql/` | the read policy (`read_validation.py`) and SQL analysis; it reads every engine rule from the dialect |
| `src/daita/domains/analysis/` | local Python analysis |
| `src/daita/domains/mcp.py` | MCP projection and call-time rechecks |
| `src/daita/jobs/` | checklist job records (`models.py`), owner, supervisor and the job tools |
| `src/daita/routines/` | routine records, supervision and event checks (`checks.py`) |
| `src/daita/distribution/` | outcomes, destinations, and deliveries |
| `src/daita/work_board.py` | work board projection over jobs, routines and deliveries |
| `src/daita/artifacts/store.py` | committed artifact storage boundary |
| `src/daita/semantics.py` | semantic annotations |
| `src/daita/memory/`, `src/daita/skills/` | advisory memory, user profile and retained skills |
| `src/daita/config.py` | immutable runtime and model configuration (`AgentConfig`) |
| `src/daita/workspace.py` | local file access intent (`LocalWorkspace`) |
| `src/daita/adapters/session_folders.py` | the agent's folder and the folder each run started in |
| `src/daita/security/` | secret references and lazy resolution |
| `src/daita/observation.py` | observation events and observer protocol |
| `src/daita/storage/sql.py` | shared state operations and their transactions |
| `src/daita/storage/sql_*.py` | per-record-family SQL run inside those transactions |
| `src/daita/storage/sqlite.py` | default local database admission |
| `src/daita/storage/sqlite_schema.py` | current physical schema |
| `src/daita/storage/sqlite_codecs/` | strict current-record serializers |
| `src/daita/storage/home_migrations/` | whole-home revision registry and immutable transitions |
| `src/daita/hosting/home_upgrade.py` | staged upgrade, validation, rollback, and crash recovery |
| `src/daita/llm/routing.py` | normalized provider routing |
| `src/daita/llm/provider_definitions.py` | built-in provider definitions |
| `src/daita/cli.py` | entry point; keeps its name because the installer checks it |
| `src/daita/cli_commands.py` | CLI parser, dispatch and output |
| `src/daita/outside.py` | `daita tables`, `describe` and `query`; standard library only, so they start fast |
| `src/daita/_exports.py` | the public names `daita/__init__.py` loads on first use |
| `skills/daita/SKILL.md` | the skill other agents load, the same for every harness |
| `src/daita/tui/` | Textual TUI: app, controller, commands, screens, widgets |
| `tests/architecture/test_boundaries.py` | architecture and public-surface boundaries |
