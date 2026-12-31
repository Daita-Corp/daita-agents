# Background jobs

A background job is work that keeps going after your turn ends. Ask Daita for
something long or multi-part ("compare last quarter's sales by region and
write up what changed"), or to fan work out ("fan out subagents to analyze
orders, refunds and customers"), and it can start a job with `job_start`; the
job hands the pieces to sub-runs. The job shows
on the Work board straight away; there is no confirm card, and you can cancel
it at any time. When it starts from a chat, `job_start` carries a short
`context` of what was discussed into the job, and Daita's reply names the job's
objective, sources and limits and how to cancel it. The answer ends there: Daita is
told not to wait for the job, and you can go on chatting.

A job is an ordinary agent run that keeps going in the Daita host. It:

- keeps its own **checklist** of the work and marks items in progress and done;
- hands independent pieces to **sub-runs**, several at once, and gets back a
  short summary from each. With `background` the job keeps working while they
  run and their results arrive in the same run; a run that would finish first
  waits for them. Sub-runs use the job's deadline and scratchpad, and its model unless
  [sub-runs have their own](MODEL_PROVIDERS.md#different-models-for-routines-jobs-and-sub-runs);
  `read_only` ones get no tool that writes or acts;
- **asks you** when it needs you: the job waits as *Needs you* with its
  question, and your answer lets it carry on;
- finishes by writing its result, which arrives in the conversation's Inbox as
  a Done card, with a notification when no window is watching. The card lists
  the outputs the job and its sub-runs saved (`file_write(name=…)`), the
  newest of each name from any of its runs, up to 8. The result also shows in
  the chat that started the job, where it finished, and the chat's next turn is
  given it, so you can ask about it without opening the Inbox. A job that
  stops shows a notice there instead.

Reads just run, using the job's named sources or, without any, all of the
agent's sources. A job the agent starts from a run limited to some sources stays
inside them. A write or external action asks you for approval, as in a chat,
and the job's clock stops while the card is open. Its sub-runs ask too: their card
names the job and the sub-run's goal, and other sub-runs keep working meanwhile. A
card waits for up to a day; then nothing is written and the job waits as *Needs
you*. Answer to let it continue, and it asks again if it still needs that step. The
day is the host's limit: with `Agent.open` your own approval handler decides how long
to wait. A restart closes open cards, and the job asks again. A job with no approval
handler (`Agent.start_job` on an agent opened without one) refuses the action
with `approval_unavailable` and waits the same way.

Press `a` (**always allow**) on a card, in the chat that started the job or on the
job's own card, and the job and its sub-runs make that kind of write without asking
again (see [Writes without asking](RELATIONAL_WRITES.md#writes-without-asking)). The
job also reports the values you kept fixed for an MCP action it has taken. Other
cards already waiting in that conversation go through too if it covers them. Sub-runs
cannot start further sub-runs, ask you questions or start jobs.

A scheduled routine's run can hand pieces to sub-runs too. They run inside the
occurrence's deadline and scratchpad, and what they spend is charged to the
occurrence. They cannot ask for approval: such an action is refused, their summary
names it, and the routine's run can ask instead.

## Surviving restarts

A job continues by starting a new run from what it saved: its objective,
checklist, sub-run summaries, your answers, what it has already written (rows
and writes for each table, calls for each MCP action) and the
last message of its previous run. That happens when the host restarts, when a
run's context fills up or its time runs out, and when you answer a question. Sub-runs that were
running at a restart are reported to the job as interrupted, with what they had
spent charged to it, and it can start them again. Sub-runs never outlive the
run that started them: any still running when it ends are stopped and
reported. If a sub-run wrote anything, its summary opens with what it wrote,
taken from the [receipts](EFFECT_RECEIPTS.md) and not from the model, however it
ended, so the job can leave those rows out when it tries again. Daita tells the
model this but does not block a repeat; an upsert is safer to run twice than a
plain insert. If the outcome of a write is lost, the job goes on: it is told to read
the table before it writes there again, and that write asks you first, even under
"always allow". See
[When an outcome is lost](EFFECT_RECEIPTS.md#when-an-outcome-is-lost).

## Limits

Each run has the agent's normal step, token and cost limits. Its time is fixed
by Daita: 30 minutes in total per run, and a run ends when one model call or
tool batch makes no progress for 10 minutes; either way the job continues in a
new run. At 80% of the total the model is told how much time is left. Waiting
for an execution slot does not count. A `data_query` call may run each
statement for 120 seconds and 300 seconds in all, and name at most 16 tables;
rows and bytes returned are the same as in a chat. The job's runs and
sub-runs share one scratchpad: a table one saves with `save_as` the others
read with `source="scratchpad"`. A save holds up to 100,000 rows or 64 MiB,
the scratchpad 1 GiB, and it is deleted when the job ends. A job stops as failed after 20
runs or ten times the per-run token limit in total, whichever comes first;
once its tokens are spent, a new sub-run is refused.
Answer it to raise both limits by the same amount and let it continue. At most
two sub-runs per agent run at once
(`AgentConfig(host_capacity=HostCapacityLimits(job_parallelism=...))`, up to
four); the host's provider capacity still applies (three model calls at once by
default, one kept for you). A model call's own time limit starts once it holds
a provider slot, so a sub-run waiting behind another is not timed out for it.

## Following and answering jobs

The terminal chat shows one line for each unfinished job it started, such as "Load
regional files · 1 of 3 done", and says when the job needs you. The line goes away
when the job's result appears in the chat.

The Work tab of the terminal app (`/work`) shows running jobs with their
progress ("3 of 7 done") and whether one needs your approval, waiting and
failed jobs under *Needs you*, and jobs finished in the last 7 days under
*Done*. Enter on a job opens it: its result, checklist, sub-runs and question.
There, Enter answers the question and `c` cancels the job. From the shell,
which also lists older jobs:

```bash
daita jobs list atlas
daita jobs inspect atlas <job-id>
daita jobs answer atlas <job-id> "Use September."
daita jobs cancel atlas <job-id>
```

The Python API offers `Agent.start_job(objective, sources=None)`, `list_jobs`,
`inspect_job`, `answer_job(job_id, text)` and `cancel_job`. A job belongs to
the agent: any conversation can see it, and the one it started from receives
its result.

Jobs created by an older version of Daita were upgraded: finished ones keep
their result; unfinished ones show as failed with "Created by an older version
of Daita; start it again."
