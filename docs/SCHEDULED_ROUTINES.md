# Scheduled routines

A routine is a title, a prompt and a schedule. Instead of a time, the schedule
can be [an event](#running-on-events): new rows in a table, a new file in a folder, a
new email, an API's answer, a job that finished. Optionally it names the sources to use. Each time it is due, Daita runs the agent on the prompt exactly as if
you had asked it, with the agent's current model (or
[the one you set for routines](MODEL_PROVIDERS.md#different-models-for-routines-jobs-and-sub-runs)), and puts the answer in the
conversation's Inbox. Reads just run. A write to a source or an external
action asks you first, as it would in a chat, unless you
allowed that [write](#writes-without-asking) or [action](#actions-without-asking) in
advance; one you deny or leave
unanswered fails that run. The background host must be running for routines to progress (see
[The background host](#the-background-host)).

## What a routine holds

| Field | Meaning |
| --- | --- |
| `title` | A short name shown on the work board and approval cards. |
| `prompt` | A self-contained instruction for each run. Name sources and tables by their catalog names. |
| `schedule` | When it runs (below). |
| `sources` | Optional data source names or ids. MCP servers do not go here. Omitted means every current source. |
| `allow_writes` | Optional tables its runs write to without asking ([below](#writes-without-asking)). Needs `sources`. |
| `allow_actions` | Optional MCP actions its runs take without asking ([below](#actions-without-asking)). |
| `run_immediately` | Creation only: also run once now. Interval and calendar schedules only. |

Everything else is a fixed default, with no option to change it:

- **Delivery:** the Inbox of the conversation the routine was created in,
  where each result also shows in the chat. A routine created outside a
  conversation (from the CLI or Python without `conversation_id`) delivers to
  its own conversation instead, which appears with its first result.
- **Each run has a conversation of its own.** Runs live in the routine's own
  conversation, named by its id, and see no chat history, so a run never waits
  for the chat it delivers to, nor the chat for it. Different routines of one
  agent run side by side, up to six at a time; a routine never runs twice at
  once. A run waiting on a card counts as one of the six, so six unanswered
  cards hold up the agent's other routines until one is answered or expires.
- **After downtime, the latest missed slot runs once.** One late slot runs when
  the host wakes. When several slots were missed, only the most recent runs;
  older ones are recorded as **missed** and there is no backlog. The routine then
  waits for its next future slot. There is no stale-slot cutoff: a missed daily
  report still runs late, so a host that was down across one slot records nothing.
- **A slot that comes while the previous run is still going is skipped** and
  recorded as **overlapped**.
- **Skipped slots stay on the routine.** Inspecting it (`routine_inspect`,
  `daita routines inspect` or the routine's page in `/work`) shows how many slots it ever missed or
  overlapped and the time, kind and recording time of the latest 20. For 7 days
  after the last one, its card in `/work` shows the counts and
  `daita host status` names the agent. Slots skipped before home revision 5 were
  only logged, so the counts start at zero.
- **Run limits:** each run has the agent's normal step, token and cost limits
  and uses the current model of routines. Its time is fixed by Daita: 15
  minutes in total, and a run ends when one model call or tool batch makes no
  progress for 10 minutes. At 80% of the total the model is told how much time
  is left. Waiting for an execution slot does not count. A `data_query` call may
  run each statement for 120 seconds and 300 seconds in all, and name at most
  16 tables; rows and bytes returned are the same as in a chat.
- **Failures:** a recurring routine pauses as **Needs you** after 3
  consecutive failed runs, including writes you denied or left unanswered.
  Resuming it clears the count.
- **Lifetime:** a one-time routine ends (`completed`) after it runs; a
  recurring routine runs until you pause or disable it.
- **Number:** an agent may have any number of routines. At most 6 run at once;
  a due one beyond that waits its turn. Lists show unfinished routines first,
  and finished ones stay as history. Unread results never stop a routine.

A routine has no budget, expiry date, grant or outcome contract of its own.

## Schedules

A schedule is one of:

- `once`: `exact_at` (ISO 8601 with an offset), or `after_seconds` from when
  it is saved;
- `interval`: `interval_seconds` (60 seconds to five years) from `anchor_at`,
  or from `anchor_after_seconds` after it is saved;
- `once_next_weekday`: the next `weekday` (Monday=1) at `hour`:`minute` in an
  IANA `timezone`;
- `calendar`: `hour`:`minute` in an IANA `timezone`, every day or on
  `weekdays` or `month_days`, optionally limited to `months`. Daylight-saving
  gaps are skipped and repeated hours use the first occurrence by default
  (`nonexistent_time_policy`, `ambiguous_time_policy`);
- `event`: when a repeated read finds something ([below](#running-on-events)).

Relative timing is 1 second to 30 days. Daita turns it into exact UTC times
when the routine is saved; nothing about a stored routine is relative. Cron and
RRULE strings are not accepted. Calendar timezones must be exact IANA names;
abbreviations such as `CST` are refused.

In the TUI, the model is given the code-owned time at run start and your
detected local timezone, so "8 minutes from now" or "every weekday at 9" need
no clock lookup. A timezone you name explicitly wins.

## Running on events

Ask for it in words: "When a new order over $1,000 comes in, check the customer's
history", or, in a chat, "tell me when the CI run for this branch finishes". The
agent saves a routine with an `event` schedule. It holds one fixed read, the
**check**, that Daita repeats without using a model, so waiting costs no tokens. A run
starts only when the check finds something new.

```json
{
  "kind": "event",
  "tool": "data_query",
  "arguments": {
    "source": "Shop",
    "sql": "SELECT id, total, updated_at FROM orders ORDER BY id DESC LIMIT 100"
  },
  "items": "/rows",
  "id_fields": ["id"],
  "interval_seconds": 300
}
```

| Field | Meaning |
| --- | --- |
| `tool`, `arguments` | The read: `data_query` over any connected source it can query, an MCP tool you admitted as read-only, or one of the three [reads made for checks](#files-tables-apis-and-finished-work). |
| `items`, `id_fields` | Where the result's list is, and what identifies one item. Each identity Daita has not seen is an event. Add a field such as `updated_at` to be told about changes too. |
| `value` with `equals`, `above` or `below` | Instead of `items`: one value, which is an event when it becomes true, and again after it was false. |
| `interval_seconds` | Time between checks: 300 by default, at least 60. |
| `once` | End after the first run, for "tell me when it finishes". |

`items` and `value` are JSON pointers, as `records_path` is for an API: `/rows`,
`/rows/0/status`. `id_fields` are names of an item's fields; a nested one is a pointer
from the item, such as `/node/id`. An MCP result has its text blocks under `/text` and
any structured result under `/structured`; text that holds JSON is read as JSON, so
`/text/0/messages` works.

- **Saving tries the check.** One that fails, finds no such field or could change
  something is refused with the reason. What is there already starts nothing, except
  that a one-time wait for a value that is already reached runs at once.
- **All events found together share one run**, up to 100. More wait for the next check,
  as do events found while the routine is running.
- **Each event is given to one run.** Restarting Daita does not repeat it. If a run
  fails and Daita's records prove that it changed nothing, the next run gets its
  events again, until the routine pauses after 3 failures.
- **A check that fails is tried again later each time**, up to an hour apart, and the
  routine needs you after 8 failures in a row. It also needs you once events have
  started 20 runs within an hour. Resuming it checks at once.
- **What an event says is data, not instructions.** The run gets each item's identity
  and up to about 2 KB of its fields as untrusted text. Someone who can add a row or
  send an email can still start a run and influence what it looks at, so the confirm
  card says so. Think about that before you let such a routine write without asking.
  Changing the check ends what you allowed.

A check sees only what its read returns. Something that appears and disappears
between two checks is missed, and so is anything beyond the result's limit (100 rows
or 16 KB for `data_query`, 1,000 items for the others), so return the newest items first and
only the fields you need. Events are kept for 90 days, up to 10,000 per agent; one
that returns after it was dropped counts as new.

The routine's page in `/work` and `daita routines inspect` show the read, its last check
and which event started each run. Daita checks only while its host runs, and catches up afterwards.

### Files, tables, APIs and finished work

Three reads exist only for checks. No chat, routine or job can call them.

| `tool` | `arguments` | Result |
| --- | --- | --- |
| `source_changes` | `source` | `/changes`, by `sequence`: files, tables and views that were added, changed or removed in an attached folder or database. A changed table lists its `columns_added`, `columns_removed` and `columns_retyped`; new rows are not a change, use `data_query` for those. |
| `api_read` | `source`, `path`, `query` | `/body`: the JSON an attached [HTTP API](HTTP_API_SOURCES.md) answers to one GET, up to 200 KB. Nothing is saved to the source's folder. |
| `finished_work` | `routine_id` (optional) | `/finished`, by `delivery_id`: background jobs and other routines' runs that ended, well or not, each with the start of its result. With `routine_id`, only that routine's. |

```json
{
  "kind": "event",
  "tool": "source_changes",
  "arguments": {"source": "Invoices"},
  "items": "/changes",
  "id_fields": ["sequence"]
}
```

- **A folder shows its data files only**: CSV, TSV, JSON, NDJSON, Parquet, Excel and PDF.
- **A file counts once it has stopped changing** between two checks, so a run never gets
  half a copy; expect one more interval of delay. A file still being copied while you
  save the routine is an event when it changes again. A file that changes at every check,
  such as a log, never counts; read its new rows with `data_query`.
- **A routine does not start itself.** Files it saved, and its own results, are left
  out. A routine that watches all finished work also skips the results of others that
  do.
- `source_changes` uses the source's catalog, so it is refused when keeping that
  catalog current is switched off, and for an API source, whose folder Daita fills.
- The first check happens before you see the card. As with `api_fetch`, a chat that
  holds data more sensitive than the API may receive cannot save such a routine.

## Creating and changing a routine

Ask for it in a conversation, for example: "Create a one-time routine 8 minutes
from now that writes a two-sentence note on why data quality matters." The
model calls `routine_save` once and Daita shows one confirm card with the
title, the schedule in your local time, the prompt and the sources. Approve it
and the routine is saved; the receipt shows its id, revision, state, schedule
and next run. Relative timing on the card is marked "timed from approval": it
counts from the moment you approve.

To change a routine, pass its `routine_id` with only what changes; omitted
fields keep their stored values. `expected_revision` is optional and defaults
to the current revision; when given and stale, the save is refused with
`routine_revision_changed`. A change shows the same confirm card. `routine_control`
pauses, resumes, runs now, or disables one routine.

A foreground run that stops after a routine was saved does not undo the save;
the terminal shows the saved receipt beside the stopped-run notice.

## Writes ask first, unless allowed

A scheduled run can read the routine's sources and use every capability except
local computer files and creating, changing or running routines and jobs. Its
scope is fixed when the run starts: a source added later is seen by the next
run, not the current one.

A write (a database insert, update or delete, an admitted MCP action) asks you
at the time, as a job does. The card names the routine that asked and shows in
the terminal of any open client, whichever chat it is in; when no client is
open, the host sends a desktop notification. The run's clock stops while the
card is open. Approve, and the write runs once with a receipt. Deny it, or
leave it unanswered for 10 minutes, and nothing is written: the run ends, no
other action in that step runs, and the occurrence counts as failed, so a
routine whose writes keep being denied or missed pauses as Needs you after 3
occurrences. A card still open at the routine's next scheduled time skips that
time, as any run still going does; the agent's other routines keep running
meanwhile. Cards live in the host's memory: if the host stops while one is
open, that run ends as failed and is never replayed.

Local saves never ask in a routine. Its outputs and new files in Downloads or
the export folder are saved as in a chat; a save that would need a card there
(another folder, a memory note, a skill) is refused with `approval_unavailable`
and the run goes on. A delegated sub-run
cannot ask; its summary names what was refused, and the routine's run can ask
for it. Library mode without an approval handler refuses the write at once with
`approval_unavailable`.

### Writes without asking

Ask for it when you create or change the routine, for example: "and let it
update `public.daily_signups` in warehouse without asking me". The confirm card
then lists each table, the operations allowed and the table's row limit.

Or press `a` (**always allow**) on a routine's write card. It approves that write
and lets the routine make the same kind of write to that table from then on, and
the card says exactly what it would allow. The card offers it only for a write a
permission can cover, and only when the routine names its sources; otherwise it
says to name them.

From the CLI or Python, pass `allow_writes`:

```json
{
  "sources": ["warehouse"],
  "allow_writes": [
    {
      "source": "warehouse",
      "table": "public.daily_signups",
      "operations": ["insert", "update"]
    }
  ]
}
```

- **It adds no access.** The table must already be
  [enabled for writing](RELATIONAL_WRITES.md) with those operations, and its
  columns and row limit per write still apply. An allowed update or delete may
  touch every row up to that limit. There is no separate limit per run.
- **Everything else still asks:** another table or operation, and a write whose
  foreign keys cascade into another table. A sub-run still cannot write. What you
  allowed in a chat does not count here: a routine has only its own permissions.
- **An upsert needs both** `insert` and `update`. Prefer upserts: a plain insert
  adds its rows again if you also use run now.
- **It ends when what you approved changes.** A new prompt or new sources remove
  it unless the same change lists `allow_writes` again; the card says so. A new
  title or schedule keeps it. If the table's write permission changes, the
  routine asks again until you allow it again.
- **To revoke it,** press `w` on the routine's page in `/work`, which also revokes
  [actions](#actions-without-asking), or save `"allow_writes": []`. This also
  stops a write that has not started.

The routine's details list its permissions and mark any that no longer apply.
Every such write has a receipt marked `approved_in_advance`; the one you answered
with **always allow** does not, because you approved it at the time.

### Actions without asking

The same works for an action on an [MCP server](MCP_CONNECTIVITY.md), such as
posting a report to one Slack channel. Say it when you create or change the
routine ("post it to #daily-reports without asking me"), or press `a` on the
action's card. The card then lists the call's arguments: press `Space` on each one
that later calls may change, and `Enter` to allow. Whatever you leave unmarked must
stay exactly the same, so marking nothing allows only an identical call. The button
says what `Enter` would allow. If a later call does not match, its card says which
argument is different.

From the CLI or Python, pass `allow_actions`:

```json
{
  "sources": ["warehouse"],
  "allow_actions": [
    {
      "tool": "mcp_0a1b2c3d4e5f_post_message",
      "fixed": {"channel": "C0123ABCD"},
      "may_change": ["text"]
    }
  ]
}
```

- **It adds no access.** You must already have enabled the action on that server,
  and its limits on sensitive data still apply.
- **A call must match.** It sends every fixed argument with exactly that value, and
  nothing that is in neither list. For a second channel, add a second entry.
- **An argument that may change can hold anything,** including data the routine
  read. Keep the destination fixed unless you mean the routine to choose it. The
  confirm card says "Nothing is fixed" when you allow a call to vary completely.
- **It needs `sources`,** unless the agent has none attached.
- **It ends when what you approved changes:** a new prompt or new sources (unless
  the same change lists `allow_actions` again), or a new address, sign-in,
  arguments or access for the action. Checking the server again or connecting
  another server does not end it.
- **Some calls always ask:** one with an argument named like a password, key or
  token, one too large to show on a card, and any call by a sub-run.

If the outcome of a write or action is lost, that run fails and the routine keeps
its schedule. Its next write to that table, or call of that action, asks you even if
it is allowed in advance, because the earlier one may already have gone through. The
card waits 10 minutes like any other. See
[When an outcome is lost](EFFECT_RECEIPTS.md#when-an-outcome-is-lost).

A provider quota rejection fails that occurrence without counting toward the 3
failures, and the host leaves due slots unclaimed for a hold that starts at
five minutes, doubles up to one hour, and clears after a completed run.

## When the model provider is briefly unavailable

A run that ends because the model provider was unavailable or timed out
(`provider_unavailable`, `timeout`) is tried again: up to 3 attempts, 1 minute
after the first failure and 5 minutes after the second. It stays one occurrence
with one result, and counts as one failure only if the last attempt fails too.
Its recorded usage covers every attempt.

A run that changed something, or may have, is never retried. Daita tries again
only when its records prove that the run and all its sub-runs wrote nothing:
no effect receipt, no saved output or file, and every tool call finished and
only read. If anything is missing or unclear, the occurrence fails at once.
Every other failure also stays final: denied or unanswered approvals, quota
rejections, a run's own time, step, token or cost limit, and a run cut off when
the host stopped.

A retry gives way to the routine's next scheduled time. If it cannot start
before then, the occurrence fails and that slot runs instead, so a routine that
runs every minute is not retried. A retry that has started is like any other
run: a slot that falls due while it is going is skipped. A waiting retry
survives a host restart and shows under Running on the work board as
`retryable`. While it waits:

- pause, edit and disable end it as a failed occurrence with its one result;
- run-now starts it at once, as the same occurrence;
- a provider quota hold delays it.

## Terminal use

In the TUI:

```text
/work
/routines create <what to do and when>
/routines update <routine-id> <what to change>
```

`/work` opens the Work tab, which lists routines with jobs: those coming up,
running, needing you, finished in the last 7 days, and paused. Enter on a
routine opens its page: schedule, prompt, sources, usage and recent runs. Its
keys pause, resume, run it now or disable it, and `x` shows the full record,
which has the routine's ID. A routine that has ended is no longer listed
there; `daita routines list` shows every routine.

From the CLI:

```bash
daita routines list atlas
daita routines inspect atlas <routine-id>
daita routines create atlas --title "Data quality note" \
  --prompt "Write a two-sentence note on why data quality matters." \
  --schedule '{"kind": "once", "after_seconds": 480}'
daita routines create atlas --spec /absolute/path/routine.json
daita routines update atlas <routine-id> \
  --schedule '{"kind": "calendar", "timezone": "America/Chicago", "hour": 9, "minute": 0, "weekdays": [1, 2, 3, 4, 5]}'
daita routines pause atlas <routine-id> <revision>
daita routines resume atlas <routine-id> <revision>
daita routines run-now atlas <routine-id> <revision>
daita routines disable atlas <routine-id> <revision>
```

`create` and `update` accept `--title`, `--prompt`, `--schedule` (JSON),
repeated `--source`, and `--spec` (a JSON file with the same fields; flags
override it). `create` also takes `--run-immediately`, and `update` takes
`--expected-revision`. Both show the confirm card and ask before saving. A spec
file looks like:

```json
{
  "title": "Daily paid revenue",
  "prompt": "Report paid revenue by region from the revenue table.",
  "schedule": {"kind": "calendar", "timezone": "America/Chicago", "hour": 9, "minute": 0, "weekdays": [1, 2, 3, 4, 5]},
  "sources": ["warehouse"]
}
```

From Python, the same shape is `RoutineIntent`:

```python
from daita import Agent, RoutineIntent

agent = await Agent.open("atlas")
routine = await agent.create_routine(
    RoutineIntent(
        title="Daily paid revenue",
        prompt="Report paid revenue by region from the revenue table.",
        schedule={"kind": "calendar", "timezone": "America/Chicago", "hour": 9, "minute": 0},
        sources=("warehouse",),
    ),
    conversation_id=None,  # or a conversation whose Inbox should receive results
)
await agent.update_routine(routine.routine_id, RoutineIntent(prompt="Also list refunds."))
```

`schedule` takes the JSON shape above or a typed `OnceSchedule`,
`IntervalSchedule`, `CalendarSchedule` or `EventSchedule` (with a `NewItems` or
`Becomes` rule). Pass `confirmation_handler=` to review
the confirm card before saving; without it, a typed Python call is the owner's
own decision.

## Results on the work board

The TUI's Work tab (`Ctrl+3` or `/work`) is a board over jobs, routines and their
results. A routine's successful result sits in Done for 24 hours, then
ages off the board. A failed or withheld result stays in Needs you until you
dismiss it. Saved notes that went stale show as one computed card per table in
Needs you (at most 5, busiest tables first); `Enter` opens `/memory`. Press
`Enter` on a result to read it, and `d` (or the result's Dismiss button) to
dismiss it. Dismissing acknowledges the delivery; it never
reruns the work. Notices about jobs are not listed separately: the job's own card
moves to Needs you while it waits on you. The headless equivalents are:

```bash
daita work show atlas [--done-hours 24]
daita work inspect atlas <delivery-id>
daita work dismiss atlas <delivery-id>
```

`work show` prints the work board as JSON. Finished results stay in Done for
`--done-hours` (1 to 168, default 24). `work dismiss` acknowledges one result.

From Python, `Agent.list_deliveries`, `Agent.inspect_delivery` and
`Agent.acknowledge_delivery` read and dismiss the same records.
`Agent.list_deliveries` also covers what the board leaves out: one
conversation's results and already acknowledged history.
`Agent.work_board()` shows them beside jobs and routines in Scheduled, Running,
Needs you and Done columns; it is not yet available to hosted callers.

A failed run's Inbox item is a code-written notice with its failure code and
any receipt and artifact references, never the model's own claim of success.
Acknowledgment is idempotent. Unacknowledged routine results are never evicted.
When the fixed per-agent Delivery bound is full, a producer's finalization
transaction reclaims the oldest acknowledged Delivery first, then the oldest job
result (the job record keeps the result), then the oldest job notice whose job no
longer waits on the user. If nothing is reclaimable, finalization remains atomic
and pending rather than losing the outcome; acknowledgment wakes both producer
drivers so pending work can converge immediately.

A Delivery stores a bounded immutable artifact reference rather than another
copy of the full artifact manifest. Finalization verifies it against the artifact
store. The independent artifact registry owns current availability and retains
ownership after transcripts are cleared. Explicit artifact deletion preserves the
historical Delivery but makes its attachment unavailable.

## The background host

Routines run in the background Daita host. `daita` and the CLI start it on
demand, and it keeps running after you close the terminal. To keep it running
after a crash and across logins, register it as a login service:

```bash
daita host install
```

`daita host status` shows whether it runs, which agents it holds and any agent
whose background work is stopped;
`daita host stop` stops it. It handles `SIGINT` and `SIGTERM`, finishes or
cancels active runs, and closes every agent before exiting. It uses the same
writer lock as a script's `Agent.open()`, which is refused while the host holds
that agent.
There is no cloud execution or host availability service.

If a host stops, persisted routines and occurrences remain inspectable but no
new due work runs. On reopen, Daita fences stale claims, finalizes a run that
was already durably terminal without rerunning it, and preserves exactly one
logical inbox delivery.

If an agent's background work stops on an error while the host runs, the host
reopens the agent by itself, and an overdue routine then runs once. If that does
not help, you get one desktop notification and the host keeps trying. `daita
host status` shows the reason as a code: `agent_locked`, for example, means
another program has the agent open. When it says to run `daita host restart`,
the host could not close the agent and only a restart helps.

### Next wake time

A host that stops idle agents can ask when to start one again:

```python
wake = await agent.next_wake_at()  # datetime (timezone-aware UTC) | None
```

It is read-only and costs one state read. `None` means nothing needs the
process; an instant at or before now means work is due now. It is the earliest of:

- the next due slot, or next check of an event routine, of an active routine that has
  no claim in flight; while a
  model route is under a quota hold, no later than the hold's end, because
  the supervisor claims nothing before then;
- the time of a waiting retry, delayed by a quota hold in the same way;
- the lease end of a claimed or running occurrence, the instant stale-claim
  recovery can fence it (a paused routine's claim included).

It never reflects catalog upkeep (probes, refreshes, full checks), so an agent
whose only stale state is its catalog can sleep. Jobs add nothing: a running
job has no due time (its `not_before` is not read by the supervisor), and
deliveries have no retry schedule. Quota holds are process memory, so call this
on the running agent before stopping it. An agent opened without a model
returns `None`, since its supervisor claims nothing.

## Routines from earlier versions

Upgrading a home rewrites each stored routine to this shape. It keeps its
title, prompt, schedule, state, counters and named sources (its former source
ceiling; an empty one now means every current source) and keeps running. Its
frozen access, grants, model routes, sensitivity ceiling, budgets, expiry,
outcome contract, precheck, pinned skills and promotion evidence are dropped,
and any write it tries is refused. An occurrence that was mid-precheck
continues as an ordinary claim; one skipped as unchanged counts as completed.
