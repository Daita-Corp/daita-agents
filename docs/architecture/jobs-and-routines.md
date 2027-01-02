# Durable jobs, scheduled routines and deliveries

> Contributor architecture notes, moved out of `AGENTS.md`. They describe the
> current design in detail. Code and tests win when they disagree; fix the note.
> The invariants in `AGENTS.md` are the hard rules. Everything else here can
> change through *Proposing architecture changes* in `AGENTS.md`.

Machine-originated work: background jobs, time-triggered routines, outcomes and
deliveries.

## Checklist jobs

A background job is an ordinary agent run that keeps going in the host. It
plans with a checklist, hands independent pieces to sub-runs and asks a person
when it needs one. These boundaries hold; changing one is an architecture
change:

- one durable `Job` record per job, in the `jobs` table (strict codec, one
  row): objective, optional `source_ids`, state (`running`, `waiting_for_you`,
  `done`, `failed`, `cancelled`), the model's checklist (at most 64 items with
  `pending`/`in_progress`/`done`/`cancelled` status and optional `after` ids),
  delegations (sub-runs and their bounded summaries), the open question and the
  person's answers, run and token counts and limits, and the final summary;
- `JobOwner` is the one writer of job records in a process. It serializes
  changes and compare-and-sets the record's revision, so a receipt that holds a
  job for a person is never overwritten. `JobSupervisor` runs one main run at a
  time per job and the sub-runs it delegates;
- every run is an ordinary `AgentLoop` run through the one `CapabilityRuntime`.
  A job continues by starting a **new** main run from its saved record; no run
  is ever resumed;
- model-written text (checklist titles and notes, goals, summaries, questions)
  is stored sanitized and bounded, is labeled untrusted when shown to a model,
  and grants nothing. The record carries a sensitivity floor: the highest
  sensitivity any of its runs or sub-runs saw, applied to later runs and to
  tool outputs that repeat its text.

### Tools

Foreground runs get `job_start(objective, sources?, context?)` (pinned, so chat
reaches it without a toolbox search; the registry allows a pinned effect only
for `CHANGE_INFRASTRUCTURE` and `START_JOB`; its description tells the model to
start one whenever the person asks for sub-agents, parallel work or a job, and
costs nothing in runs that cannot start jobs; no confirm card: the job shows on the Work board at once and can be cancelled;
`sources` resolve within the asking run's scope, and a run narrower than every
current source passes that scope on when it names none; `context` is appended
to the stored objective within its bound, so no stored field is added; the
result names the objective, sources, run/token/time limits and how to cancel), `job_list`, `job_inspect` (checklist, delegations, question and final result)
and `job_cancel` (on demand). A job's main run, and only it, gets:

- `checklist_write(items, merge?)`: replace the checklist or merge by id;
  returns the full list. Starting or finishing an item before every item it
  comes `after` is `done` is refused, naming them; unknown `after` ids and
  cycles are refused; a cancelled item does not satisfy its dependants;
- `delegate(goal, context, item?, sources?, read_only?, background?)`: start a
  sub-run with only that goal and context, wait for it and return its bounded
  summary. Several calls in one step run in parallel. With `item`, code marks
  the item `in_progress`, then `done`, or `pending` again if the sub-run fails.
  `sources` narrow the main run's fixed scope and can never widen it;
  `read_only` also drops every capability whose operational effect is not
  `NONE`. A new delegation is refused (`job_token_limit_reached`) once the job's
  tokens are spent. With `background` the call returns the delegation id at
  once (see *Background sub-runs*);
- `ask_user(question)`: must be the only call in its step; the run ends with a
  machine directive, the job waits as **Needs you**, and the answer starts a new
  run that sees it.

Runs hand data to each other through artifacts: a job's main runs and sub-runs
can use any artifact saved by a run of the same job (its producing run's scope
carries the job id) as a `python_execute` input, and the model passes artifact
ids in delegation context and summaries. Other retained artifacts stay refused.

Sub-runs (`JOB_SUBRUN`) are flat: they have none of the job tools. Routine runs
have the foreground job tools excluded and, of the job-run tools, only
`delegate` (no `item`, since a routine has no checklist); the one exclusion list
is in `hosting/embedded.py`. Code opens a sub-run's summary with what it knows
for certain, so no length limit cuts it: what a job's sub-run wrote, totalled from
its receipts in `JobOwner.end_delegation` whether it finished, failed, was
stopped or was interrupted, with writes of unknown outcome on their own line;
then the names of tools it was refused for want of approval
(`approval_unavailable`: a routine's sub-run, or a job with no handler).

### Background sub-runs

`delegate(background=true)` starts the sub-run as a task of the run that called
it and returns its delegation id. Children never outlive that run: they share
its deadline (the admission deadline is inherited) and the `job_parallelism`
slots, and the executor stops any still running when the run ends; a stopped
child is ended as failed with what it spent charged. Finished children's results
(`delegation_id`, `goal`, `state`, `summary`) are delivered as a run note on the
next tool result, wrapped as untrusted data. A model reply that would finish the
run while children are outstanding waits for them, bounded by the run's
remaining wall time: the waited-for results are written onto the last tool
result's note (`amend_note_at`, the only field that may change, on the run's
last message) and the loop continues. If the deadline passes first, the run ends
as `wall_time_exhausted` and the children are stopped. Nothing about a
background child is stored beyond its delegation record, so a restart starts the
main run over with the interrupted delegation in its payload.

### Runs and resuming

A main run (`RunOrigin.JOB`) is a machine run: its scope is fixed at start from
the job's sources (or every current source) and every capability except the
exclusions, it has the agent's step, token and cost limits and the `JOB` time
limits in `run_modes.MODE_POLICIES`, and it asks a person for approval (see
*Limits, writes and cancellation*). Its start is a code-owned instruction plus an untrusted
payload: the objective, checklist, delegation summaries, answers, totals of the
writes already committed (from every receipt of the job, by source, table and
operation or by MCP tool; the 50 latest, then one entry counting the rest) and
the previous run's last assistant message, shrunk oldest-first to fit its bound. Main runs live in a conversation
named after the job; each sub-run has its own. Neither imports conversation
history.

A job continues in a new run when the host restarts while it is running, when a
main run's last request passed 60% of the model's input window (the run ends
after that step as `context_threshold_reached`), when the person answers its
question, after a run stopped at one of its own step, time (total or
`idle_timeout`), token or tool-call limits, after a provider stall (`timeout`), and after a reply the
output cap cut off (`output_limit`, including a cut-off tool call). Sub-runs that were
running at a restart are marked failed with "Interrupted by restart." and charged
what their run recorded (the per-run token cap when that is unknown), across
every live job, not one page; the model sees that and can delegate again. A run that ends with final text while
no checklist item is `pending` or `in_progress` finishes the job: that text is
its result, delivered to the originating conversation's Inbox as a Done card.
The TUI also shows a finished or failed job in that conversation's transcript,
placed by when it finished (the newest 50 finished jobs are read). The next
person-started run in the conversation gets, in its start context, the result of
each job of that conversation that finished after the previous turn began (at
most 3, 8,000 characters each, marked as data); later turns read it with
`job_inspect`. Nothing is stored for this.
The card's `artifact_references` are the newest artifact of each filename in the
job's conversation and its delegations' conversations, so from any main run or
sub-run, at most
`MAX_OUTCOME_ARTIFACT_REFERENCES` within the delivery byte bounds; they are read
from the artifact records when the run ends, so a restart loses none.
Final text while items are open ends only that run; the next run sees it as the
previous run's last message. Each run's payload also lists, as
`saved_artifacts`, the newest 20 artifacts the job's main runs and sub-runs
saved, so a run can load a table instead of rebuilding it. A provider rate limit
holds the job for five minutes without using one of its runs, charging only
measured tokens; twelve holds in a row (an hour) fail the job as
`job_run_rate_limit_error`. Exhausted credits or spending limits report
`billing_error` and fail the job at once, since waiting cannot restore them. A
refused or unanswered approval holds the job as **Needs you** with a
code-written question; any other run failure fails the job.

### Limits, writes and cancellation

A job stops as `failed` after 20 runs or ten times its per-run token limit in
total (sub-runs count), whichever comes first. The per-run limit is the agent's,
capped at `JOB_RUN_TOKEN_LIMIT`: a run cut off by a crash is charged its whole
limit, so a larger one could spend the job's total in one restart; answering a job stopped at a
limit raises both by the same amount and continues it. Main runs take a
`WorkloadClass.JOB` execution lease from `RunAdmissionCoordinator`. A run counts
against the job only once it holds the lease, and its time limit starts then; a
wait that times out leaves the job running to try again. Sub-runs run
inside their main run's lease and deadline, at most `HostCapacityLimits.
job_parallelism` (default 2) per agent at once.

A job's main run and its sub-runs ask a person for each effect; the card names the
job and the sub-run's goal. While a sub-run's card is open its own clock and its main
run's stop (step, total and lease deadline) and other sub-runs keep working. A card
that closes unanswered, normally after the host's 24 hours, ends the main run as
`approval_unanswered` once its current step ends, and holds the job as **Needs you**.
A receipt is reserved only after approval, and a job receipt requires its job
to be running. An uncertain receipt does not hold the job: its next run gets it
under `uncertain_writes`, with the instruction to read the target before making
that write again. A job an earlier version held as **Needs you** for one is
released when its last uncertain receipt is resolved.

`job_cancel` stops the main run and its sub-runs at once; a cancelled job never
restarts. Agent identity is the job authorization boundary; the originating
conversation is provenance, not an access gate.

Revision 4 converted the task graph: finished graph jobs became `done`,
`failed` or `cancelled` jobs keeping their accepted result, unfinished ones
became `failed` with "Created by an older version of Daita; start it again.",
result deliveries and receipts kept their job id, graph attention notices were
dropped, and the graph tables went. The revision-2 conversion still imports the
frozen graph records (`jobs/graph/models.py`, `validation.py`), their codec and
`storage/sqlite_graph.py`; nothing at runtime uses them.

## Scheduled routines and deliveries

A routine is a title, a prompt and a schedule, optionally limited to named
sources. `RoutineIntent` is its one shape for the `routine_save` tool, the CLI,
`Agent.create_routine`/`update_routine` and the host routes, and
`RoutineIntent.from_mapping` is the one parser. A save shows one confirm card
(title, schedule in local time, prompt, sources); it is the commitment to
future runs and model spend. An update keeps omitted fields, and its expected
revision defaults to the current one.

`ScheduledRoutine` and `RoutineOccurrence` are the only scheduled-work records.
A routine keeps its identity, conversation, title, prompt
(`authorized_instruction`), schedule, optional `source_ids`, state, revision,
counters and timestamps; it freezes no access, grants, routes, sensitivity,
budgets, expiry or outcome. `RoutineOwner` validates saves (resolving source
names to ids and relative timing to instants) and owns list, inspect, update,
pause, resume, run-now and disable. `RoutineSupervisor` computes due slots,
conditionally claims occurrences, fences stale work, fixes each run's scope at
start, invokes `AgentLoop`, and atomically finalizes the occurrence and its
delivery. Each run lives in the routine's own conversation, named by its
routine id, and imports no history; the routine's `conversation_id` is only its
Inbox destination, where the TUI shows each result in the chat. The supervisor
runs one occurrence per routine at a time and up to six routines of an agent
side by side, within the host's background execution slots. A run waiting on a
card counts as one of the six; it never holds up its chat, and holds up other
routines only when six wait at once. Mutation tools return
a compact identity, revision, state and schedule receipt; inspection shows the
full record.

Routines support exact one-time, anchored interval, and IANA-timezone calendar
schedules with explicit daylight-saving gap/overlap behavior; relative timing
(`after_seconds`, `anchor_after_seconds`, the next named local weekday) is
resolved when the routine is saved. Raw prompt text never determines whether a
time slot is due. Fixed code defaults, with no options:

- delivery to the routine's conversation Inbox (a routine created outside a
  conversation delivers to its own conversation, the one its runs live in);
- after downtime the latest missed slot runs once and older ones are skipped;
  there is no backlog;
- a slot that falls due while the previous run is still going is skipped;
- skipped slots are stored on the routine's own row: `missed_slots` and
  `overlapped_slots` count every one, `recent_skips` keeps the latest 20. The
  claim writes missed slots and finalization writes overlapped ones, each in the
  update that moves the routine past them, so a crash neither loses nor repeats a
  count. `routine_projection`, the Work board and `background_status` read them;
- each run has the agent's current model, its step, token and cost limits and
  the `ROUTINE` time limits in `run_modes.MODE_POLICIES`; the execution lease
  wait does not count against its time. A routine has no sensitivity ceiling of
  its own; its prompt counts as internal;
- a recurring routine runs until paused or disabled, and pauses as Needs you
  after `ROUTINE_FAILURE_LIMIT` (3) consecutive failures, denied, unanswered
  and refused approvals included; resuming clears the count;
- a one-time routine ends after it runs;
- a run that failed on `provider_unavailable` or `timeout` and provably changed
  nothing runs again, up to `MAX_ROUTINE_ATTEMPTS` (3) attempts, if the retry
  can start before the next slot.

An event routine's schedule is an `EventSchedule`: a fixed read, a rule and an
interval. `next_due_at` is then its next check. The supervisor makes due checks in
tasks of their own, up to 4 at once, so a slow server delays no other routine.
`RoutineChecker` (`routines/checks.py`) runs the read through `CapabilityRuntime`, not
the loop and without a model, in a scope that holds only the query capabilities, the
MCP tools without an effect and the check-only reads (`reads_for_check` in
`hosting/embedded.py`), and turns the result into item identities.
`RoutineOwner.prepare` makes the same check before a save, which is also its baseline.
That one runs before the card, so it carries the author's request sensitivity and each
tool's own outbound limit applies. `sql_routines.record_check` saves new
events, moves the routine on and claims the run that takes up to 100 of them in one
transaction; `sql_events.py` owns the `events` table. When no run can start, the
events wait and the routine stays due. A finished run that provably changed nothing
gives its events back. Event content reaches a run only inside its untrusted payload,
and its sensitivity counts as read by the run.

The check-only reads (`routines/check_reads.py`) are a capability domain of their own,
offered to no model run. `source_changes` has the catalog keeper look now, then lists the
catalog's change log; there is no second watcher. It marks a file whose newest change is
seconds old as settling, which `sql_events.save_found` leaves for a later check, and one
whose content is an artifact of the routine as its own, which is saved as already seen.
`api_read` is `HttpFetchBackend.read_json`, the same request as `api_fetch` without the
saved file. `finished_work` lists the agent's deliveries.

Scheduled runs build their scope when they start: the named sources (or every
current source, never the session folder), their readable resources, and every
capability except the machine-run exclusions in `hosting/embedded.py` (local
computer files, and creating, changing or running routines and jobs). Reads
just run; a write with an effect receipt (a relational write, an admitted MCP
action) asks a person at the time, as a job's main run does: the card names
the routine, any client answering background cards (the TUI) shows it, a
desktop notification goes out when no client watches, and the run's clock
stops while it is open. Denied, or unanswered within 10 minutes, nothing is
written and the run ends (`approval_denied`, `approval_unanswered`), failing
the occurrence; after a denial no other action in that step runs. A local save
that would need a card (`ApprovalRule.local_refusal`) is refused and the run
goes on (invariant 5). With no approval handler (library mode without one) the
write is refused at once (`approval_unavailable`) and the occurrence fails.
The claim token, not the claim lease, fences the bind: recovery renews an
expired claim with a new token, and skips routines whose run is going in this
host, so a run that waited long for a slot still binds and nothing runs twice.
Once a run is bound, recovery never rebinds it, and a run with no recorded
result is never given another; the routine stays active, so its next slot skips
rather than overlapping. An uncertain receipt fails its occurrence, unless a
repeat approved in the same run settled it, and leaves the routine active.

A routine's grants (invariant 5) live on its record. A `TableWriteGrant`
names a source, a table, its operations and the fingerprint of the table's
write permission when it was given, so changing that permission ends the grant. An
`ActionGrant` names an MCP action, its fixed arguments and those that may change;
its fingerprint (`mcp_action_fingerprint`) covers the address, sign-in, input
schema and access of the action but no revision or label, so re-inspecting the
server keeps it. A run is told its allowed actions in its payload, which grants
nothing by itself.
`RoutineOwner.prepare` drops them when an edit changes the prompt, sources or event trigger
without listing `allow_writes` or `allow_actions` again. At the approval step the runtime compares
the plan's `grant_facts` with the grants the routine holds; the transaction that
reserves the receipt checks the digest against the routine again, so revoking,
editing or pausing the routine stops an effect not yet reserved. Only the main run
matches, and it needs no approval handler to.

A conversation's grants are the same two records, in `conversation_permissions`;
`grants.py` holds the matching, merging and card text both share. A chat run uses its
own conversation's, and a job's runs and sub-runs those of `job.conversation_id`,
never their own run's conversation (`sql_conversations.run_permissions`). That is
derived from the stored run and job again inside the transaction that reserves the
receipt. The row also keeps the highest sensitivity of the calls its MCP values came
from, since runs are told those values. Clearing conversations deletes it.

`ApprovalDecision.ALWAYS_ALLOW` approves the open card and adds the grant its
`always_allow` text describes. It is valid only for a request that carries that
text. When the request also lists `always_allow_arguments`, the answer may be
`AlwaysAllow(may_change)` (`{"decision": "always_allow", "may_change": [...]}`
through the host); every argument it does not name stays fixed. The save keeps the routine's revision, because the revision fences the run
that is still waiting to write; if the routine changed while the card was open,
nothing is saved and the write is refused. `always_allow_scope` says whether the
grant is for the routine or the conversation.

The retry is decided in the transaction that settles the finished run
(`sql_routines.finalize_occurrence`), so the normal path and restart recovery
agree. It requires, for the run and every sub-run, a recorded result, no effect
receipt, no artifact or file delivery, and an answer to every tool call from a
capability that declares no operational effect and still has the contract the
run was scoped with. Anything missing or unknown means no retry. The
composition root names the repeatable capabilities; `data.fetch_url` is its one
exception, since it declares an effect only so that a new host is asked about.
The occurrence then waits as `RETRYABLE` with `retry_at`, its usage so far, and
the failed run, which history clearing keeps. Claiming it takes a new claim
token and a clean scratchpad area. A person's pause, edit or disable, or the
next slot coming first, settles that failed run as final instead. A write's
operation key names the occurrence, not the run, so even a wrong retry could
not send an identical write twice.

A scheduled run may `delegate`. Its sub-runs are `SCHEDULED_ROUTINE` runs with a
code-owned sub-run instruction, inside the occurrence's deadline and scratchpad
area, refusing approvals at once (the routine's sub-run
rule in `run_modes.MODE_POLICIES`); the main run can ask instead. Their delegation lives only in the
supervisor's memory; each sub-run's conversation id is
`routine_subrun_conversation(occurrence_id, delegation_id)`, and settlement
charges the occurrence every run in that conversation prefix (measured usage,
or the per-run cap when unknown) on top of the main run's, in the existing
`charged_tokens` and `charged_cost`. No stored field is added.

Routine occurrences validate committed artifacts against one fixed code
outcome (any artifacts within the shared delivery bounds, all from the
occurrence's run); a job's Done card is not held to that contract, since its
files may come from any of the job's main runs. `DistributionPlan` freezes ordered target bindings. `Delivery` is the sole
durable representation of a logical delivery; the Inbox is a bounded product
view over deliveries. The only distribution destination is the originating
conversation inbox. Producer finalization validates committed artifacts and
the current destination, constructs immutable references, and commits the
producer outcome and unique deliveries atomically before any UI wake.

The Daita host (`daita host serve`, `src/daita/host/`) opens every agent that
has background work (an active or due routine, an unfinished job, an
unacknowledged delivery; the catalog keeper's upkeep is neither) as an ordinary `EmbeddedAgent`, so routines and jobs
progress while the host runs, whether or not a TUI is open. It reuses the
existing runtime and state store and is each home's only writer while it holds
the agent. Clients start it on demand; `daita host install` registers it as a
login service (launchd or systemd) so it restarts after a crash and at login.
