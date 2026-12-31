# Runtime: composition, loop, context and capabilities

> Contributor architecture notes, moved out of `AGENTS.md`. They describe the
> current design in detail. Code and tests win when they disagree; fix the note.
> The invariants in `AGENTS.md` are the hard rules. Everything else here can
> change through *Proposing architecture changes* in `AGENTS.md`.

How one agent is composed and how a run moves from a message to an answer.

## Run model

Daita is a persistent, read-first data agent with a narrowly scoped,
explicitly enabled native relational write capability, backed by PostgreSQL and MySQL,
and locally admitted MCP external actions. It uses one direct loop:

```text
user message -> model -> zero or more tool calls -> ordered tool results
             -> model -> answer
```

The exact current-run transcript is the loop state. Tool failures are ordinary
model-visible results, so the model can correct a call on the next step. Normal
model text completes the run. There is no verifier, repair, synthesis, or
resumable-session pass.

Persisted tool calls keep the names the model sent; runs stored before names
were used keep its run-local handles. Code that reads call arguments uses the executed record (`CapabilityRegistry.executed_tool_pairs`,
public `Agent.tool_evidence`), never per-reader re-resolution;
`tests/architecture` enforces this.

Outer step, wall-time, token, and estimated-cost limits bound the loop. A route
that cannot price a call in advance gets no dollar limit on its requests; the
loop counts the cost after each call when the provider reports one and stops at
the limit, and otherwise the token limit bounds the run (`UNPRICED_COST_CODES`).
A run's
mode (`run_modes.RunMode`, from its stored origin) sets its time:
chat and one-shot runs use the configured wall time; job and routine runs have
a fixed total, end as `idle_timeout` when one model call or tool batch makes no
progress for the idle limit, and tell the model the time left at 80%. Every
requested tool call receives exactly one result in call order, including when
independent reads execute concurrently or another call fails.

Budget exhaustion is terminal failure, with exact usage and partial evidence
retained. There is no post-limit model request or separate final-context path.
Returned usage is checked before tool dispatch and before accepting completion.
Canonical requests carry the remaining allowance; adapters own provider-native
input counting, reviewed price admission, and supported wire output controls.
Actual consumption is never clipped to an authorization or reservation ceiling.
Unknown machine-run usage consumes at least its reservation; it is never recorded
as measured zero. Exhausted cumulative budgets prevent subsequent reservation.

Daita supports SQLite, PostgreSQL and folder reads straight from the source,
foreground local computer file access through the live session folder source with
a bounded-workspace option for typed callers, and explicitly admitted
server-neutral remote MCP reads and external actions. SQL goes through one read
policy before source I/O, which needs no catalog lookup. Local file reads are
descriptor-contained, and a read cursor stays bound to the bytes it started on. MCP calls
revalidate the exact binding revision, remote identity, and schemas.

Agent identity, source registrations, catalog entries, declared
catalog links, exact run transcripts, terminal results, jobs, routines,
deliveries, permissions, and receipts are stored in one SQLite database inside
the agent home.

## Composition and public API

`daita.agent.Agent` is a thin public facade. It validates caller inputs and
delegates to `EmbeddedAgent`; it does not implement model progression, the
catalog, capability execution, or persistence.

`daita.hosting.embedded.EmbeddedAgent` is the composition root. It admits the
agent home, holds the process-level writer lock, composes the
`RunAdmissionCoordinator` with immutable `AgentConfig.host_capacity` and retains
the broad mutation lock, constructs the
catalog, registry, domains, context builder, runtime, loop, artifact store, and
supervisors, and closes them in drain-safe order. Composition belongs here rather
than in the loop or a dependency-injection framework. The default
PostgreSQL read backend owns optional lazy bounded native pools and closes them
after drain, before credentials and state. Every read/export retains a fresh
read-only transaction with its own pinned `search_path`; reuse grants no authority.
Pool configuration and resolved credentials are runtime-only; retired or uncertain
connections are never reused or replayed.

One open agent home has one writer (invariant 1 in `AGENTS.md`). Normally the
Daita host composes the agent and holds that lock; the TUI, the CLI and
`daita.connect()` are its clients. A script's `Agent.open()` or a
`daita --no-host` command composes the agent in-process instead, and is refused
with `HostActiveError` while the host holds it.

## Model loop and context

`daita.loop.driver.AgentLoop` is responsible only for:

- starting and completing one run transcript;
- calling the model;
- appending normalized assistant and tool messages;
- invoking the injected `ToolRuntime`;
- enforcing outer budgets; and
- returning one terminal `LoopExit`.

Each host-owned loop invocation consumes one immutable, single-use `RunSession`.
The session owns its cancellation/deadline state, immutable run options and exactly
one `RunSessionWriter`; the writer alone starts, appends to and terminates that run's
transcript with exact ordering and conversation-predecessor binding. The coordinator
owns bounded execution admission, keyed conversation ordering, provider admission
and shutdown drain. Defaults are eight executions, three provider
requests, strict foreground reserves of one, two job sub-runs per agent, two
PostgreSQL reads per source and four SQLite-pressure permits. Job main runs take
a `WorkloadClass.JOB` lease; their sub-runs run inside it. Host capacity is runtime configuration,
not execution authority. SQLite sources and MCP bindings remain capacity one;
analysis retains one computation lane and an independent parser lane. A
combined `data_query` holds each distinct input source's permit once, acquired
in sorted source-ID order, so inputs sharing a capacity-one source cannot
deadlock. Under that permit the executor reads one input at a time within a
source and different sources at the same time. Keyed permits do not replace the mutation lock.

The loop depends on the small `ModelProvider`, `ContextBuilder`, `ToolRuntime`, and
transcript-store protocols through those session boundaries. Provider payloads,
catalog operations, SQL validation, source I/O, policy, and feature lifecycle state
stay outside the loop.

`daita.context.AgentContextBuilder` creates each model request from
the current transcript, a short directory of the run's sources, projected tool
definitions, and model profile. The directory lists each source by display name
with its type, dialect, schemas and approximate object count, and marks a source
whose catalog holds only part of it (`catalog_partial`). It keeps complete tool exchanges together and labels catalog, tool,
file, memory, skill, and data content as untrusted. Untrusted content cannot
become an instruction or grant authority.

Preparation freezes core instructions, admitted metadata, prior continuity, and
safe artifact destinations. Each step shows code-owned procedure guidance for its
authenticated callable tool projection (Python guidance shows whenever
`python_execute` is callable) and reports the remaining run allowance.
The request prefix (tools, then system text, then messages) is byte-identical across
the steps of a run and across runs of one agent, except the current run's first user
turn. The system text depends only on the callable tool set, so it changes only when
`toolbox_load` changes the tools, and that request already rewrites the provider
cache. The run-start time, the unresolved-effect notice and question-specific
procedures are computed once at preparation (`RunContextSnapshot.start_context`)
and render as a text block after the question on the current run's start message, in the request
only. The transcript and stored start message are unchanged, and earlier runs'
history renders without the block. The directory's approximate object count is
rounded to two significant figures, and is `null` (unknown) until the source has been catalogued or when the catalog cannot be read. A full sliding window drops its oldest turn,
which shifts the cached history; memory, user profile, skill index and directory
changes also change the system text when they happen.
Optional discovery and prior continuity are fitted against the configured input
window, with a separate conservative footprint allowance derived from the effective
cumulative run limit. Fixed instructions, current input, and pinned schemas form
the mandatory baseline; they do not consume the optional-addition allowance. This
presentation target cannot truncate the exact current
transcript, lower sensitivity, grant authority, or replace provider token admission.
Run status is append-only. The driver writes a note only when it matters (budget
pressure from an advisory two-request forecast, the last step, a new progress
warning), stores it on the batch's last tool-result message as `run_note`, and every
adapter renders it after that result, unchanged on later requests, so no per-step text
edits provider history. Forecasts cannot reserve credit, alter hard admission, or
guarantee completion with unknown future results. Prior turns drop their notes.
`_estimate_input_tokens` prices only what a provider receives: provenance stays local
and tool results are priced as rendered.

Foreground `RunInput.source_scope_ids=()` admits all currently readable sources
as candidates at preparation; a nonempty tuple narrows them to exact caller IDs.
One explicit effective scope freezes source and resource candidates for that run.
Revocation narrows it; later attachment or permission expansion cannot widen it.
An empty machine ceiling or resolved scope means no sources. Files-only scopes the
run to exactly the session folder source, which excludes catalog and MCP tools. There is no active source, conversation source, or
implicit source argument injection.

Clarification is ordinary foreground model behavior within the direct loop, not a
run state, admission layer, persisted selection, or special terminal result. Current
catalog outcomes, the connector directory, toolbox metadata, and ordinary tool
results provide domain-owned evidence. When a request depends on one materially
ambiguous resource, connector or account, recipient, or destination, the model asks
one concise question unless the user selected a choice or requested the set or a
comparison. Multiple search results alone are not ambiguity. Exact scope, argument,
permission, approval, and receipt validation remain with the existing runtime and
domains; approval never resolves ambiguity. Machine runs instead carry exact frozen
bindings and fail normally when those bindings cannot be revalidated.

Completed-run sensitivity is a conservative floor retained with conversation
continuity, including compressed assistant answers after source detach. Requests
also include the classifications of rendered connector metadata, memory, skills,
semantics, and current results. Model-written advisory content inherits the full
request classification. Local advisory imports default to restricted; explicit
local classification uses typed owner APIs or the owned Markdown sensitivity
label. These labels affect information handling, never execution authority.
Scheduled reasoning starts from its approved self-contained instruction and the
current skills, without unrelated conversation history or mutable memory.

The source is authoritative for what it holds. The catalog is a stored snapshot
that advises discovery and never grants or denies access. A current validated
tool result is authoritative only for the values it returned. Model text, prior
assistant claims, preferences, and procedures cannot establish structural or
source facts.

Machine-originated runs carry one `ExecutionScope` in their `RunStartEnvelope`,
built when the run starts and fixed for that run (invariant 6). The composition
root's `machine_run_scope` builds it: the routine's or job's named sources, or
every current source when none are named, never the live session folder; every
readable resource of those sources; every registered capability except the
machine-run exclusions in `hosting/embedded.py` (creating, changing or running
routines and jobs, and the job-run tools outside a job's main run); every
admitted MCP binding; and all access modes and effects. The agent's current
model routes and normal run limits bound it. A job sub-run's scope is its main
run's, narrowed to the sources it names and without the job-run tools.
Scheduled instructions are foreground-authorized content; job instructions are
code-owned. Untrusted
payloads and model text cannot enlarge the scope. `contract_bindings` retains
the exact capability, MCP-origin and model-configuration digests read at start, so
a change during the run fails the call rather than widening it; a catalog refresh
is not such a change. New scopes state `SCHEDULED_ROUTINE` or `JOB`; `JOB_EVENT` and
`GRAPH_TASK` (with its task binding) are decoded from stored runs only, and
only the revision-1 migration decoder may infer an omitted legacy kind. Job
runs and sub-runs are held to the job lane's per-call target ceiling (the
policy's `graph_*` fields). Local hints and refresh timestamps are presentation/freshness facts, not
execution authority.

## Capabilities and execution

`daita.capabilities.CapabilityRegistry` holds immutable capability, tool-view,
executor, and domain identities. It projects tool schemas and validates model
arguments and executor output. A tool is a model-facing view of a capability,
not another execution path.

`toolbox_search` accepts a natural-language `query`, optional bounded
`limit`, and an opaque continuation `cursor` over the run's applicable catalog.
Toolbox search ranks lexical matches first and includes labeled unmatched
fallbacks; bounded pages retain access to every scoped candidate.
`catalog_search` asks the source and the catalog together and lists the source's
hits first, in the source's order, then hits only the catalog has, in catalog order
without unmatched fallbacks, cut to `limit`.
The framework context includes an ephemeral bounded connector directory built
from the source directory, MCP binding, and skill metadata, alongside one compact toolbox
manifest. The manifest derives prepared-candidate access modes and operational effects
from immutable capability metadata; compact group summaries do not imply missing
connector permissions. Local discovery
hints are untrusted presentation and never change execution authority.
Toolbox grouping, access modes, and
operational effects are metadata, not model-selected search filters. Improve
discovery vocabulary in existing `ToolPresentation` records without changing
capability execution contracts. `toolbox_load` accepts exact on-demand names
directly; search is unnecessary when those names are known. `toolbox_inspect`
reads an exact prepared contract without changing the callable set or executing
a capability. These controls grant no authority and bypass no admission checks.
Load receipts and exact inspection share one registered contract projection,
with exact revision digests. Load retains compact incomplete references;
explicit inspection supplies input/output schemas. Inspected contracts
remain in the ordinary transcript after callable-set replacement. Actions
use ordinary approval at invocation.
Byte pressure removes search candidates from the end of a bounded page, and
load receipts keep exact inspection references when byte/depth bounds require
it. `toolbox_inspect` retrieves a complete
contract or explicitly partial path/page/string fragments bound to its digest.
Inspection intersects frozen candidates with current local domain applicability;
it never refreshes remote state or replaces execution-time validation. The default
50-tool surface reserves 32 pinned, 15 on-demand and three control slots.

`daita.capability_runtime.CapabilityRuntime` is the sole production boundary
between model tool calls and execution. For each call it:

1. asks every statically composed domain to project applicable tools;
2. rejects a call that was not projected;
3. resolves the exact tool view, capability, domain, and executor identities;
4. validates arguments against the declared schema;
5. asks the domain to bind arguments and revalidate current admission;
6. performs the fixed operational-effect preflight, approval, recheck, and
   mutation-lock path when required;
7. executes exactly once;
8. asks the domain to finalize capability-specific semantics;
9. commits any artifact through the artifact-store boundary;
10. validates output, sensitivity, provenance, and bounds; and
11. normalizes one structured result in original call order.

`EmbeddedAgent` statically composes these domains: `DataCapabilityDomain`,
`ArtifactCapabilityDomain`, `AnalysisCapabilityDomain`, `MemoryCapabilityDomain`,
`SkillCapabilityDomain`, `SemanticCapabilityDomain`, `JobCapabilityDomain`,
`JobRunCapabilityDomain`, `RoutineCapabilityDomain`,
`DistributionCapabilityDomain`, and the admitted `MCPCapabilityDomain`. The
composition in `hosting/embedded.py` is the authoritative list. Applicability and current-state checks remain in the concrete
domain.

External native data effects and admitted external actions declare an
`EffectReceiptPolicy`. Effect-free and local management capabilities cannot use
it. Every effect asks a person at the time through the agent's
`ApprovalHandler`, as the run's `ApprovalRule` in `run_modes.MODE_POLICIES`
says (`RunInput.approval_rule`; job and routine sub-runs have their own).
Chat, job, job sub-run and routine runs ask, and the run's clock stops while a card
is open (`ApprovalPauses`, shared with the admission lease). A job sub-run also
enters its main run's pauses, so both clocks stop while other sub-runs keep theirs.
The routine rule bounds an open card to 10 minutes from when it opens; other cards
wait until the host closes them (`DEFAULT_EXPIRY`, 24 hours). A job or routine run
whose card closes unanswered, or whose sub-run's card does, ends as
`approval_unanswered`, holding the job as Needs you or failing the occurrence. A routine's rule also ends the run when
the person denies the card (`approval_denied`), so the occurrence fails; other
runs continue with the denial. One-shot runs, routine sub-runs, and any run with no
handler refuse the effect at once with `approval_unavailable` and the rule's
refusal text, and open no card; where the rule says a refusal ends the run (job
main runs and routines), the job waits as Needs you and the occurrence fails.
Invariant 5 allows narrow grants. A domain describes what a grant must cover in
`SideEffectPlan.grant_facts`, or leaves it unset so the effect always asks;
`data_write` and MCP actions set it. A routine's main run uses that routine's grants,
and a chat run, job or job sub-run those of its conversation (see
[Jobs and routines](jobs-and-routines.md)). When a person always allows one card, the
runtime also approves the conversation's other open cards the new grant covers; each
still repeats its checks, and reserving its receipt checks the grant again. A capability declares no unattended eligibility, and scheduled and job runs may use every capability
except the exclusion list in `hosting/embedded.py` (routine and job management;
local computer files are outside their scope). Older run scopes and receipts may
still record a grant from an earlier release; they are decoded as history and
never honoured.

The runtime reserves a unique operation and call identity in SQLite before
external dispatch, validates the resulting observation and ordinary output, and
persists terminal evidence before returning an authenticated receipt reference.
Reservations are never automatically refunded or replayed. Native commit evidence
is adapter-verified; server invocation evidence is server-reported. Unusable
server output, missing evidence, and ambiguous failures become uncertain. Startup
recovers leftover started receipts before effects are admitted. A started receipt
whose run is still open is work under way and concerns only that run; other runs
queue for the effect lane and repeat the check inside it.

A receipt keeps its target in the `target` column, a digest of
`SideEffectPlan.effect_target`: the source and table, or the MCP binding and tool.
An unresolved receipt concerns new effects on that target only, or on any when it
has none (an older row). Such an effect ignores grants and asks on a card that says
so; approving it resolves the earlier receipt (`settles`) in the transaction that
reserves the new one. `Agent.inspect_effect`, bounded `Agent.list_effects`, and the human-only
`Agent.resolve_effect` expose evidence and exact foreground-approved recovery.
One immutable resolution is retained separately from the original observation;
resolution performs no retry and grants no connector permission.
Foreground context reads the unresolved receipts at preparation and
retains bounded receipt IDs/counts as internal operational metadata, without
receipt payloads. Current row values do not resolve prior operation uncertainty.
The frozen context informs reporting; execution still rechecks the store.

Do not call source clients or executors directly from `AgentLoop`, `Agent`, a
tool view, or model-authored text. Do not infer access or effects from a tool
name when capability metadata defines them.

## Memory, skills, semantics, approval and observation

Conversation continuity is a bounded projection of completed runs, not a
session runtime or resumable loop.

`MEMORY.md`, `USER.md`, and retained `SKILL.md` content are bounded advisory
text. They are not source facts, evidence, policy, authorization, executors,
or plugins. Semantic annotations are also advisory and must remain grounded in
current table names and evidence. Learning uses the ordinary foreground
loop and explicit capabilities; there is no background learning agent.

A learning change asks for approval unless it only adds what the person just
said. The model passes their exact words (`quote` on `memory_set`, `note` on the
user evidence of `semantic_save`), and `RunInput.person_said` looks for them in
the message of this chat run. Replacing, deleting, skills, tool-result evidence
and a second definition of one kind for the same subject always ask, as does the
text Daita writes for a bare `/learn`. The check proves the person wrote the
quote, not that the saved text is a fair summary of it, so the chat shows every
saved entry in full.

Operational effects use the fixed governance branch immediately before the
effect in `CapabilityRuntime`. Approval is once-only and bound to exact frozen
arguments; that binding is the invariant. Inside a process the runtime awaits
an `ApprovalHandler`. In the host that handler opens an interaction
(`host/interactions.py`) any connected client can answer, and a desktop
notification goes out when nobody watches. Scheduled and job runs ask the same
way; the `ApprovalRequest.requester` names the routine or job so the card can
say what asked, while the notification text never carries titles or data. In the
TUI a card with a requester never takes focus while the person may be typing: it
takes the keyboard only once the message box is empty and has not changed for
`KEYS_AFTER_SECONDS`, `F2` or a click answers it sooner, `Esc` puts it aside
without answering or dismissing it, and the chat's own card goes first. A
denial is an ordinary tool result the model continues from. An interaction
that expires (24 hours) or is dismissed interrupts the run: a routine
occurrence then finishes as failed, and a job waits; both show as *Needs you*
on the work board. There is no pending-approval record or resume API.

Observation is one best-effort callback. It cannot direct execution. Today it is
not persisted and is not a telemetry, tracing or replay source; durable truth
stays in transcripts, receipts and the other stores.
