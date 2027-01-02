# Changelog

## Unreleased

**Home revision 5.** Opening an agent upgrades its home from any earlier revision
and keeps the previous files under `.home-rollbacks/`. Daita 1.3.x cannot open an
upgraded home; it says the home is newer and leaves it unchanged.

- **Daita remembers what you tell it, without a card.** State a preference,
  definition or correction in chat and it saves at once; the chat then shows the exact
  text and the command that removes it. What a table or column means can now be saved
  from any chat message, not only with `/learn`. A card still asks before Daita replaces
  or deletes something, saves a skill, saves what it worked out from data, files or its
  own answer, or gives a table a second definition of the same kind. `daita run`, jobs
  and routines save nothing this way. In Python, an approval handler is no longer called
  for these saves; `Agent.tool_evidence` shows them.
- **A routine can run when something happens, not only at a time.** Ask for "when a new
  order comes in" or "tell me when the CI run finishes". Daita repeats one fixed read,
  a database query or a read-only MCP tool, every 5 minutes or as often as each minute,
  and starts a run only for what is new; waiting uses no model. Events found together
  share a run, each is given to one run across restarts, and a one-time trigger ends
  after its run. The confirm card shows the exact read and says that whoever can change
  what it reads can start a run. A check that keeps failing, or events that start more
  than 20 runs in an hour, stop the routine for you to look at. The routine's page shows
  which event started each run. In Python the schedule is an `EventSchedule`.
- **Files, tables, APIs and finished work can start a routine too.** Ask for "when a new
  invoice lands in this folder", "when a column is dropped", "when the build API says it
  failed" or "when that job finishes". A file counts once it has stopped changing, an API
  check saves no file, and a routine is not started by its own files or results. The first
  check of a new trigger sends an API or MCP server nothing more sensitive than the chat
  itself may.
- **Connect a model provider once, then switch in one step.** `/model` opens on the
  models you have used, with the one in use marked: press Enter to switch, `d` to
  disconnect. Each entry keeps its model, limits, reasoning level and login, so going
  back needs no key; before, switching provider deleted the previous key. Every switch
  is still checked first, and a rejected key asks for a new one while the current model
  stays. The list and the status line show the reasoning level, and `r` in the list
  changes it. There is one login per provider, and a new key replaces the old one. A
  saved key goes only to the address it was entered for. In Python,
  `Agent.configure_model` without a key uses the saved login and without a model
  returns to the last one used, at another reasoning level if you give one;
  `Agent.list_model_connections` and `Agent.disconnect_model` are new. Deleting an
  agent deletes all its saved keys. After the upgrade your current model is the first
  entry; enter each other provider's key once more.
- **Changing the model no longer blocks the chat while a job or routine runs.** The
  next message uses the new model at once, and what is running finishes on the model it
  started with. Before, every message was refused with "close and reopen required" until
  the work ended, which could take a day if a job waited for an approval. A job waiting
  for the old provider's rate limit goes on with the new model. A key you replace or
  disconnect while a run uses it is deleted when that run ends. An agent opened with its
  own configuration still has to be reopened; `Agent.model_reopen_required` says so.
- **A routine can write to tables you name without asking each time.** Say so when
  you create or change it, or pass `allow_writes`; the confirm card lists each
  table, operation and row limit. Or press `a`, **always allow**, on the routine's
  next write card. The table must already be enabled for writing.
  Any other write still asks, as does one whose foreign keys cascade into another
  table. A new prompt, new sources or a change to the table's write permission
  ends it, and `w` on the routine's page revokes it. Each such write has a receipt marked
  `approved_in_advance`. Routines saved before the upgrade keep asking.
- **"Always allow" on a chat's or job's card.** Press `a` and this conversation,
  the jobs it starts and their sub-runs make the same kind of write to that table
  without asking again. For an MCP action you mark which arguments later calls may
  change, as on a routine's card. Another table, operation or conversation still
  asks, as does a cascading write, a call with a secret-named argument or one too
  large to show, and nothing you allow adds access. It ends when the table's or
  action's own permission changes, and when you clear conversations. `/permissions`
  lists what the conversation may do and revokes it; so do `daita conversations
  permissions` and `daita conversations revoke`, and
  `Agent.conversation_permissions` and `Agent.revoke_conversation_permission`.
  The agent cannot give itself a permission. Routines still use only their own.
- **A write whose outcome is lost no longer stops the agent's other writes.** When the
  connection drops during a PostgreSQL commit, Daita now reconnects and asks the server:
  a committed write is recorded as done, and one that was rolled back can be made again.
  Where nothing can be asked (MySQL, MCP actions, a crash, a server out of reach) only
  that table or action is affected. Its next write asks you, even under "always allow",
  on a card that says the earlier one may already have gone through, and approving it
  settles the earlier one. Before, every write in the agent was refused until you ran
  `daita effects resolve`. The job was held and the routine paused; now the job goes on,
  told to check the table first, and only that run of the routine fails.
- **A job's sub-runs can ask for approval.** Their card names the job and the
  sub-run's goal. While it is open, the time limits of the sub-run and the job stop
  and the job's other sub-runs keep working. Before, such a write was refused and the
  job had to do it itself. "Always allow" also lets through the other cards waiting in
  that conversation that it covers. A routine's sub-runs still cannot ask.
- **A job's approval card waits up to a day** instead of 10 minutes; then the job goes
  to *Needs you*. A routine's card still waits 10 minutes.
- **The terminal chat shows its jobs' progress.** Each unfinished job the conversation
  started has one line, such as "Load regional files · 1 of 3 done", which says when the
  job needs you. The result takes its place. The work board also says when a running job
  waits for your approval, and its cards name the conversation (`WorkCard.conversation_id`,
  also in `daita work show`). A job that failed now shows its notice in the chat at once;
  before, it appeared only after your next message.
- **The terminal chat is quieter and shows more of the answer.** The steps the agent
  takes between two pieces of text are one line, such as
  `✓ 10 steps · Search catalog ×2 · Describe catalog ×5 · Query sales ×3`; a single step
  shows what came back and how long it took. Ctrl+O opens each step with its query and
  rows. Tables
  in an answer are as wide as their content, with numbers right-aligned and gains and
  losses in green and red, and an answer is formatted while it is still being written.
  Under the answer one line offers `/save`, `/schedule` and `/learn` beside the time and
  tokens used. The header shows how full the context is as a percentage.
- **You can type while the agent works.** A message sent during a run waits and is sent
  when the run ends; Esc stops the run and puts what you had lined up back in the box,
  so nothing is sent unasked. An approval card that appears while you type waits until
  you pause, so a `y` meant for your message cannot approve a write.
- **The command menu opens above the message box and finds commands by any word.**
  `/chedul` finds `/schedule`, and a word from a description finds its command. Enter
  runs the chosen command, Tab only completes it.
- **A card for a table write leads with the change.** Its title says what happens, such
  as "Change 37 rows in invoices · Books", and sampled rows read as before and after:
  `id=1042   status: open → overdue`. The exact arguments are still below.
- **Every approval card says what is asked in its title**, such as "Save routine",
  where it said "Approval needed" above the tool's internal name. What a thing is
  called comes first and long text such as a routine's prompt comes last, in a column
  no wider than 100 characters that stays inside its field when it wraps. Long text
  shows its first four lines; `e` shows the rest.
- **An empty chat shows where the agent stands**: what needs you, what is running, what
  finished and what runs next.
- **The Work tab is one list grouped by state**, with what needs you first and the
  selected item's details beside it in a wide window. Before, four narrow columns cut
  titles short.
- **The Sources, Work and Artifacts tabs are the only pages.** `/sources`, `/work` and
  `/artifacts` open their tab, and `/jobs` and `/routines` open Work. Enter on a row
  opens that one source, routine, job, result or file, which fills the window, and Esc
  returns to the tab. Before, each tab led to a second screen that listed everything
  again, and an opened file got about eight lines. The Work tab now also lists paused
  routines, and `a` on the Sources tab adds a source. Jobs that finished more than 7
  days ago and routines that have ended are no longer listed in the terminal app;
  `daita jobs list` and `daita routines list` show them.
- **A routine, a job and a result each have one row of keys** where they had a row of
  buttons as well, and it shows only the keys that apply: a paused routine offers
  Resume, not Pause. A routine opens on its schedule, instruction and recent runs,
  with its next run in your time zone; `x` shows the full record.
- **Search stored files by name.** Press `/` on the Artifacts tab. It looks through
  every stored file, not only the 100 newest the tab lists, and a file matches when
  its name has every word you type. Enter opens the first match and Esc clears the
  search. In Python, `Agent.list_artifacts(search="revenue 2025")` does the same.
- **Colour means one thing each.** One accent, cyan from your terminal's own palette,
  marks what is yours, selected or active; green and red mark outcomes; yellow is kept
  for what needs you. Notices are no longer yellow.
- **Lists you choose one item from work from the keyboard.** The first entry starts
  highlighted, the arrow keys move from the filter box, and Enter chooses. Before,
  Enter did nothing until you moved into the list and highlighted an entry.
- **A routine can take MCP actions you name without asking each time**, such as
  posting its report to one Slack channel. Say so when you create or change it,
  or pass `allow_actions`: each entry names the action, the arguments that stay
  exactly the same and those that may change. Or press `a` on the action's card
  and mark what later calls may change. A call that differs in anything else
  still asks. A new prompt, new sources, or a change to the server's address,
  sign-in or the action itself ends it; checking the server again or connecting
  another one does not. `w` on the routine's page now revokes writes and actions.
- **A continuing job is told what it has already written.** It was given only a
  receipt id and a time for each write, and only the first 256. Now it gets rows
  and writes for each table, and calls for each MCP action, counting every write.
  A job with more than 256 writes also no longer misses one whose outcome is
  unknown. If a sub-run wrote anything, its
  summary opens with what it wrote, even when it failed or was cut off.
- **The PostgreSQL approval card warns of a cascade only when the write can cause
  one.** An update to an ordinary column of a table others reference with
  `ON DELETE CASCADE` showed the warning. An upsert that changes a referenced key
  now shows it, and did not before.
- **Opening an agent no longer slows down as its history grows.** Every open read and
  checked every run and message ever stored, which took over a minute at 20,000 runs. A
  finished run is now checked when something reads it, and that open takes about half a
  second. One damaged old message also no longer stops the agent from opening: only its
  own conversation cannot be read, and Daita says so. An upgrade still checks everything.
- **An agent can have any number of routines.** Creating one was refused once 128
  were stored, counting finished ones, which cannot be deleted, or once 32 were active.
  At most 6 still run at once. Three faults went with the limits: with more than 50
  routines stored, those changed longest ago could stop running without a word; pausing
  a routine, creating another and resuming the first could pass 32, and the agent then
  would not open again; and 256 unread results stopped every routine from finishing.
  Unread results are now kept and never stop one. `daita routines list` and `/routines`
  show every routine, unfinished ones first, as does `Agent.list_routines(limit=None)`.
- **A routine now records the scheduled times it skipped.** Times missed while the
  host was down, and times that came while the previous run was still going, were
  only logged. `routine_inspect`, `daita routines inspect` and the routine's page
  now show how many there were and the latest 20 with their times. For 7 days
  after the last one, the routine's card in `/work` and `daita host status` say so
  too. The records start empty: times skipped before the upgrade are not in them.
  After downtime the latest missed time still runs late, as before, and only the
  older ones count as skipped.
- **A model that thinks quietly is no longer cut off after 30 seconds.** A call may
  now go 180 seconds without output (was 30, or 60 before the first output), one
  attempt may take 15 minutes (was 2) and a call with its retries 20 minutes (was
  3). The upgrade moves an agent's saved limits only where they still equal the old
  defaults; limits you changed are kept, and hold the raised ones down where they
  must not exceed them. A call that stays silent past the window still ends and is
  retried, so a dead connection now takes up to 3 minutes to notice. The limit on
  the whole run still applies, and is 15 minutes in chat by default, so a chat ends
  there even while a model call has time left.
- **A chat can work through a longer analysis before it stops.** By default a run may
  now use 1,000,000 tokens (was 200,000), 50 steps (was 24) and, in a chat or
  `daita run`, 15 minutes (was 5). The token limit adds up every request of the run,
  and each one sends the conversation again, so large data work reached it with the
  model's context window nearly empty. The upgrade moves an agent's saved limits only
  where they still equal the old defaults; limits you changed are kept. A routine's
  runs follow the token and step limits too, so one that goes wrong can use up to five
  times as many tokens before it stops. Jobs keep their token limits: a job's run stops
  at 200,000, or at the agent's limit if that is lower, and the job at ten times that.
  An agent you gave a higher limit no longer passes it on to its jobs. To keep the old
  limits in Python, pass
  `limits={"max_total_tokens": 200_000, "max_steps": 24, "max_wall_time_seconds": 300}`
  when you open the agent.
- **Python callers that shorten a model call must set the quiet windows too.**
  `ModelCallPolicy(max_attempt_seconds=90)` now raises `ValueError`, because the
  default `first_progress_timeout_seconds` and `progress_idle_timeout_seconds` are
  180 and may not exceed the attempt. Set both to 90 or less.
- **`daita demo`, `create`, `run` and other one-shot commands work from your home
  folder.** They stopped with "the user home directory cannot be a workspace"; the
  terminal chat was not affected.
- **The terminal chat no longer closes as an answer finishes or when you stop one.**
  The last of the answer's text could reach the window just after the run ended and
  close it with a `DuplicateIds` error. The answer was saved; reopening showed it.
- **CLI commands no longer print a stray `InvalidStateError` traceback.**
  `daita routines create`, `pause` and `resume` worked, but could print one as they
  finished. Any client that closed just as the host sent it an event could too.
- **The approval card for a database update says which rows will change.** It showed
  only the changed columns, so approving `UPDATE companies SET status = $1 WHERE id = $2`
  did not tell you which company it was. Each sampled row that an update or upsert
  changes now shows its primary key or another unique key, in PostgreSQL and MySQL, and
  `mode=preview` shows the agent the same. If the table has no such key, or its key
  column is named like a credential, the card says it cannot identify the rows.
- **Writing to a database no longer fails on models that limit array sizes.** On
  Bedrock's `us.amazon.ergo-1.0` every run that loaded `data_write` failed with
  `invalid_request` before the approval card, because the tool declared a maximum of
  32,767 bound values and the model accepts no maximum above 10,000. The tool no
  longer declares one. A write's SQL and values must still fit in 64 KiB together,
  which was always the lower limit.
- **A tool definition Bedrock refuses is named as the cause.** The run said only
  `invalid_request`. It now says the provider refused one of the tools it was
  offered. AWS's own text is still never shown or stored.
- **Opening an agent from another folder no longer cuts off its background work.**
  Any command from a different folder, even `daita jobs list`, closed and reopened
  the agent there, which stopped a running job, its sub-runs or a routine midway.
  Saving a new model did the same. The agent now changes folders without closing,
  and work in progress finishes in the folder it started in. A new model saved
  meanwhile applies within seconds of the agent becoming idle.
- **You can ask from any folder while the agent is busy.** A question from another
  folder was refused with "Daita is busy in …" while a chat was running. It now
  runs at once in its own folder, also beside a job or routine, so opening the app
  in a project right after the host restarts works while background work runs.
  In Python, `Agent.use_workspace()` moves an open agent, and `workspace=` on
  `run()` or `learn()` sets one run's folder. `WorkspaceBusyError` can no longer
  happen and is removed from `daita.host.protocol`.
- **A chat ends its answer once it has started a job.** It could keep checking on the
  job until its step limit, which kept the chat busy and gave you the result twice.
  The agent is now told to leave the job running; the result arrives by itself.
- **Codex, Claude Code and Grok Build subscriptions take a reasoning level.** `/model`
  now asks for one after the model, as it does with an API key, and
  `Agent.configure_model(..., reasoning_effort="high")` accepts it. Saved models keep
  the provider's default until you choose a level.
- **The agent knows how you approved a write or action.** Its result now says whether
  you approved it at the time or in advance. Before, a job could report that it was
  unable to confirm your approval of something you had just approved on a card.
- **Grok Build 1.0.5 is no longer refused as incompatible.** Its help stopped listing
  two options it still accepts, and Daita read that as missing. Daita now asks the
  client itself, and still sends nothing if an option it needs is gone.
- **Your own Grok settings no longer stop the Grok Build subscription.** Any setting in
  `~/.grok/config.toml` was refused, even those Grok writes itself. Daita now takes only
  your login from that folder and gives each request an empty settings folder, deleted
  afterwards.
- **A file in an agent's own folder can no longer be connected as a SQLite source.**
  That folder holds Daita's own state, such as `state.db`. Connecting one is now
  refused, as a folder source already was. A source connected this way before stays
  listed, and its next refresh fails with the same reason; detach it.
- **The agent can write to SQLite tables you allow.** It inserts, updates, upserts and
  deletes rows through the same approval card, "always allow", routine permission and
  receipt as PostgreSQL and MySQL. Enable each table in `/source permissions`; nothing
  is writable until you do. Before showing the card Daita runs the statement and rolls
  it back, so the card shows the exact rows. See
  [Relational writes](docs/RELATIONAL_WRITES.md#sqlite).
- **The agent can create tables in a SQLite file.** Ask for "a table to track the papers
  I read". One card shows the `CREATE TABLE`, and approving it also lets the agent write
  that table's rows, so there is no trip to `/source permissions`. It can also add a
  column, create an index and drop a table you allow it to write; a drop's card says how
  many rows are lost, and dropping a table ends every permission to write it. These four
  always ask, even where you pressed "always allow". Renames, views and triggers are
  still refused. See
  [Create and change tables](docs/RELATIONAL_WRITES.md#create-and-change-tables).
- **The agent works out totals with a tool, not in its head.** Totals, averages,
  percentages and differences now come from SQL or Python, even for a few numbers.
  A model could read the right figures from an API and still add them up wrong.
- **The agent notices messy values before it adds them up.** SQLite lets text such as
  `1,250` sit in a number column, and a total counts it as 1 without an error. The agent
  is now told which number columns hold text, and is asked to look at values it has not
  seen before it totals, filters, joins or copies them. It looks for text in number
  columns, one category spelled several ways and missing values, and says what it did.
- **File search understands `*.{csv,json}`.** It took the braces literally and answered
  that no files matched, so the agent could say a folder held no data files when it did.
  This works for folders and for saved outputs.
- **The agent designs a new table from the data you already have.** Ask for "a schema to
  track my lab experiments" and it first searches your sources and the working folder,
  uses the fields it finds and says where they came from, or that it found none. Before,
  it made a general schema and did not look unless told to.
- **Python can compute on a page `api_fetch` read without a source.** The tool told the
  model to pass the page to `python_execute`, but that always failed and closed the
  Python session. Code in a cell still cannot fetch a URL itself, so every new host
  keeps its approval card.
- **Python can use a query result from your working tables.** Passing one to
  `python_execute` as an input closed the Python session and lost everything loaded in
  it. Access to the source tables behind it is still checked.
- **Two info commands in a row no longer close the terminal chat.** `/memory` followed
  by `/status` could end the app with a duplicate ID error.
- **The approval card keeps its answer keys on screen.** In a short window the details
  pushed "approve" and "deny" out of view. The details now use the rows the window has
  instead of 11, and Page Up and Page Down scroll them. A card from a routine or job
  still shows at most 11 rows, so it does not cover the chat.
- **A source's page fits an 80 × 24 window.** The table tree and the source's actions
  were out of view. In a window under 30 rows its buttons take one row, and the
  Resources and Tree graph buttons are left out; `r` and `g` still switch.
- **A query over files or saved tables that runs out of memory says so.** The model was
  told only that the query failed or could not be saved, so it could not tell a query
  that was too big from a wrong one.
- **One garbled reply no longer ends a run on a Claude or Grok subscription.** Daita asks
  the model again once. Before, a missing quote in a tool request failed the whole run or
  job. Nothing in the garbled reply runs, and its tokens count toward the limit. Claude
  now also writes tool arguments as plain JSON, which avoids that mistake.
- **Queries over files and saved tables take the everyday functions.** Date parts such
  as `month` and `year`, `median`, `quantile_cont`, `stddev`, `variance` and
  `regexp_matches` were refused. A refused function is now named.
- **Large folder saves and joins with saved tables are described correctly.** The model
  was told a save stops at 50,000 rows, which is not so for folder files, and naming the
  scratchpad as a join input looked like missing access to a source.

## 1.3.11 (2026-12-21)

Home revision unchanged (4). No home is migrated, and stored records keep
their format.

- **Typing no longer answers a routine's or job's approval card.** The card took
  the keyboard as it opened, so the next `y` or `n` in a message you were writing
  approved or denied the write. Now it takes the keyboard only once your message
  box is empty and you have stopped typing for half a second; until then your
  keys stay in your message, and `F2` or a click answers it sooner. A card from
  your own chat is shown first.
- **`Esc` no longer ends a routine's or job's request.** Pressing it, or having a
  window under 15 rows, dismissed the request in every window and interrupted the
  run. `Esc` now puts the card aside: you are back in your message, the request
  stays open until it is answered or its 10 minutes run out, and `F2` returns to
  it. A short window hides the card until it is taller.
- **Approval cards are smaller.** A card is as tall as what it shows, with one
  line of keys, `y approve once  n deny`, instead of boxed buttons.
- **The `/` and `@` menu is lighter.** It opens under the message box as a plain
  list of five rows, with an arrow on the selected one and a counter for the rest.
  The border, key hints and group labels are gone; Help still groups the commands.
- **A dollar limit no longer refuses models Daita has no prices for.** A run or
  routine with a dollar limit failed with `cost_limit_unpriced_route` on Bedrock,
  Claude Code, Codex, Grok Build, Fireworks, Ollama, OpenRouter and custom
  endpoints without prices, and on Anthropic, which is priced only after each reply. Now such a
  run goes ahead. Where the provider reports a cost after each reply (Anthropic,
  OpenRouter), the run stops once it reaches the limit, so the last reply can take
  it past. Otherwise the dollar limit does not apply and the run's token limit
  bounds it; `daita run --max-cost-usd` says so in its `notice`, and a routine run
  is charged its tokens and no dollars. The unused
  `daita.llm.autonomous_request_is_admissible` is removed.

## 1.3.10 (2026-12-21)

Home revision unchanged (4). No home is migrated, and stored records keep
their format.

- **Fireworks is a built-in provider.** Choose Fireworks in model setup and pick
  from the models that can call tools, with limits and reasoning levels filled in,
  then paste a Fireworks API key. A model already saved as a custom provider named
  `fireworks` keeps working. See [Fireworks](docs/FIREWORKS.md).
- **Describing a MySQL table with no foreign keys works live again.** It failed
  with a SQL error, and `catalog_describe` fell back to the catalog's last
  description, which can be out of date.
- **`catalog_search` can list everything.** The query `*` lists every table, view
  and file the run can read, up to 200. Searching by words shows only what matches,
  and a search cut at its limit now says so; it could report the list as whole.
- **One failed statement no longer loses a `data_query` batch.** A statement that
  fails, runs out of time or does not parse reports its own error, and the others
  keep their results. A statement policy refuses, such as a write, still refuses
  the whole call.
- **A run that reaches a limit still answers.** At its token, cost, step or
  tool-call limit a run now gets one more reply, without tools, and gives what it
  found and what it did not get to check. Before, it stopped with no answer and
  the work was lost. The run still ends as failed with the same reason. That
  reply is the one request a run may take beyond its limit.
- **Token and cost limits admit a request by what it will cost.** Input the
  provider is expected to read from its cache is counted at a tenth toward token
  limits and at the cache rate toward cost limits, where it used to count in
  full. A run is refused a request only when that request would really overrun
  what is left. If the cache misses, the run can end over its limit by the
  difference.
- **A model call that stalls partway through its reply is retried.** Daita only
  retried a stalled call when nothing had been streamed yet, so one stall after a
  few words or part of a tool call failed the whole run. It now retries those
  too, within the same retry limit, and the terminal app replaces the partial
  text. Runs with a dollar cap still do not retry, because a stalled call does
  not report its cost. Observers get a new `model.text_discarded` event: drop the
  text streamed so far for that model call.
- **Claude calls no longer stop mid-tool-call as stalled.** Anthropic held back
  each tool argument until it was complete and sent thinking without text, so a
  large batch of queries or a long think could leave the stream silent for 30
  seconds or more, and Daita ended the call. Tool arguments and thinking
  summaries now stream as the model writes them.
- **Cached input counts at a tenth toward token limits.** A run rereads its
  cached instructions and conversation on every turn, and that reread costs about
  a tenth of fresh input. Run, routine and job token limits used to charge it in
  full, so a run stopped after about six turns of investigation under the default
  200,000. They now charge cache reads at a tenth, so the same limit allows
  several times more turns on providers that cache.
  Routes that report no cache reads are charged as before.

## 1.3.9 (2026-12-16)

Home revision unchanged (4). No home is migrated, and stored records keep
their format.

- **OpenRouter is a built-in provider.** Choose OpenRouter in model setup and pick
  from its live list of models that can call tools, with limits and reasoning
  levels filled in, then paste an OpenRouter API key. Replies report what they
  cost. A model already saved as a custom provider named `openrouter` keeps
  working. See [OpenRouter](docs/OPENROUTER.md).
- **Ollama setup lists the models you have installed.** Choose Ollama in model
  setup and pick from the installed models that can call tools, instead of typing
  a name from a fixed list. Daita loads the one you pick and fills in the
  context window Ollama really runs it with. See [Ollama](docs/OLLAMA.md).
- **Ollama Cloud is a built-in provider.** Choose Ollama Cloud in model setup and
  pick from its live list of hosted models that can call tools, with limits and
  thinking levels filled in, then paste an Ollama API key. Ollama does not need to
  be installed. A model already saved as a custom provider named `ollama-cloud`
  keeps working. See [Ollama](docs/OLLAMA.md).
- **Local Ollama models are checked before saving.** Setup warns once when a model
  chosen or typed under Ollama local runs with a small context window, or really
  runs on Ollama's servers, such as `gemma4:cloud`.
- **Local thinking models pass setup.** Saving a model such as Qwen 3 from Ollama
  no longer fails with "malformed response" when it calls a tool.
- **Model setup says why a provider refused.** A wrong API key, and any other error
  from a model provider during setup, showed only "internal host error" in the
  terminal. The provider's error is now shown.
- **Custom endpoints report mid-reply errors correctly.** An error sent after a
  reply has started, such as a rate limit or an empty balance, is now named as
  such instead of as an unavailable provider.
- **Routine runs ask before writes.** A routine's write to a source or MCP
  action now asks a person at the time, as a job's main run does, instead of
  being refused at once. The card names the routine and shows in the terminal
  of any open client, whichever chat it is in, or a desktop notification goes
  out when no client is open, and the run's clock stops while it is open.
  Approve, and the write runs once with a receipt. Deny it, or leave it
  unanswered for 10 minutes, and nothing is written: the run ends, no other
  action in that step runs, and the occurrence fails, counting toward the 3
  failures that pause a routine. A local save that would need a card (another
  folder, a memory note, a skill) is refused and the run goes on. A routine's
  sub-runs still refuse at once and name what they were refused, as a job's
  do, and library mode without an approval handler still refuses at once. The
  routine confirm card, tool description, CLI help and README already said
  each run asks before writes; that is now true (#212).
- **Routines ride out short provider outages.** A routine run that ends because
  the model provider was unavailable or timed out is tried again, up to 3
  attempts, 1 and then 5 minutes apart, instead of failing and losing the slot.
  It stays one occurrence with one result, and counts as a failure only if the
  last attempt fails. A run that wrote or saved anything, or may have, is never
  retried, and a retry gives way to the routine's next scheduled time. Pause,
  edit and disable end a waiting retry; run-now starts it at once. Don't go
  back to an earlier version while a retry is waiting: versions before 1.3.9
  leave that routine stuck until the home is opened with 1.3.9 again (#213).
- **Background approval cards reach the terminal.** The terminal now shows and
  answers the approval cards of routine and job runs, not only of runs it
  started. A script using `connect()` answers them only after calling
  `RemoteAgent.answer_background_approvals()`.
- **Routines run in a conversation of their own.** Each run lives in the
  routine's own conversation, so it never waits for the chat it delivers to,
  and that chat no longer waits for it; its result shows in the chat as a
  routine result. Up to six routines of an agent run side by side, a routine
  never runs twice at once, and a run that waits for an execution slot keeps
  its claim. Routine runs no longer push the chat's own turns out of the
  model's history. A routine created outside a conversation delivers to the
  conversation its runs live in. Earlier routine runs stay where they are.
- **More runs can wait at once.** `HostCapacityLimits.execution_capacity` now
  defaults to 8 (was 5), so seven background runs can go beside the slot kept
  for the person. A routine or job run waiting on a card holds a slot without
  calling the model; model calls stay at 3, and source reads and store writes
  keep their own limits.
- **Writes no longer refuse each other.** While one run's write was being
  committed, another chat's or job's write in the same agent was refused with
  `effect_unresolved`, as if the first had gone wrong. It now asks for approval
  and waits its turn. A write whose outcome is really unknown still blocks
  until a person resolves it.
- **Stopped background work restarts by itself.** When an agent's job or
  routine supervisor gave up after repeated or serious storage errors, its
  scheduled work stayed stopped, silently, until something reopened the agent.
  The host now reopens it, once its runs and open questions have finished or 30
  minutes have passed, and an overdue routine then runs once. It keeps trying,
  less and less often, up to every 15 minutes. If a reopen fails or does not
  last, you get one notification, and `daita host status` names the agent and
  the reason while it lasts. Programs that embed Daita still do this
  themselves; `SupervisorStatus.active_runs` now tells them whether a run is in
  progress (#215).
- **Fewer routine failures under load.** Routines that fail together on a
  provider quota no longer stretch the hold to an hour, and a closing host
  claims no more routines.

## 1.3.8 (2026-12-14)

Home revision unchanged (4). No home is migrated, and stored records keep
their format. A home with a MySQL source still opens in 1.3.7: it runs
normally, but its agent doesn't see the MySQL source until the home is opened
with 1.3.8 again.

- **MySQL and MariaDB sources.** A new `mysql` source type reads MySQL 8 and
  MariaDB databases, including other databases on the same server listed
  under `schemas`, and hosted MySQL services use it too. With permissions you
  grant it writes through `data_write`, with the same preview, approval,
  locked apply and verified counts as PostgreSQL. Attach it from
  `/source add`, `daita attach … mysql`, `Agent.attach(MySQLSource(…))`, or
  by asking the agent: `source_connect` now offers MySQL. `data_write` and
  its preview no longer name an engine. `ssl_mode` defaults to `require`, and a
  server that offers no TLS is refused before the password is sent. The
  person-only setting
  `public_network_only` refuses a host that resolves to a private address,
  as it does for PostgreSQL. Agent reads use the run mode's time limit and
  stop at the run's deadline; `AgentConfig.mysql_reads`
  (`MySQLReadLimits`) sets the default for other reads. The driver
  (aiomysql and PyMySQL) is the optional `daita-agents[mysql]` extra, and
  `daita-agents[sources]` installs every source driver. The managed
  installer installs them all; with pip or pipx, a MySQL source without the
  driver says so and gives the install command. See
  [MySQL sources](docs/MYSQL_SOURCES.md).
- **Hosted PostgreSQL behind transaction poolers.** PostgreSQL sources now
  work through transaction poolers that don't track prepared statements
  (Supabase's shared pooler, PgBouncer with `max_prepared_statements = 0`).
  Before, discovery could fail with `prepared statement "__asyncpg_stmt_N__"
  already exists`, and concurrent clients could bind each other's
  statements. Discovery also works for roles whose service revoked the
  `pg_stat_*` views. The schema picker skips a schema whose name Daita
  can't attach instead of failing. Neon connection strings ending in
  `&channel_binding=require` now paste as they are; the driver can't do
  channel binding, so the connection uses the URL's SSL mode and the notice
  after attaching says so. [PostgreSQL sources](docs/POSTGRESQL_SOURCES.md)
  now covers Supabase, Neon, RDS/Aurora, Cloud SQL, AlloyDB and Timescale,
  which have not been tested live.
- **One connect form per source type.** The terminal app's add and edit
  screens and `daita attach` are now built from each type's connect form,
  so every type gets the same fields, checks and paste-a-connection-string
  box where it has one. `daita attach --help` lists every setting, given as
  `--set KEY=VALUE`; the existing flags still work. `Agent` and the host
  client gain one generic API: `connect_source`, `test_source`,
  `edit_source_settings` and `replace_source_credential`.
- **`env:` credential references work for sources.** A source attached with
  `--password-env`, `--credential-env` or an `env:` reference failed with
  "credential resolution failed", with or without the host. The variable is
  now read each time the source connects.
- **Fixes.**
  - Editing a folder or HTTP source in the terminal app closed the app; it
    now explains that the source can't be edited there.
  - `daita attach <agent> sqlite <path> --source-name X` ignored the name.
  - Detaching an HTTP source could leave its API key in the keychain when
    deleting its folder failed.
  - Failed tool cards in the terminal app showed only "Tool execution
    failed" instead of the error and its message, and table previews showed
    no rows.
  - An ended job's or routine occurrence's scratchpad could be left behind
    when the agent closed during its removal.
- **For library users.** Source types move to `daita.sources`
  (`daita.sources.types.<name>`); every `daita.*` export and the names
  `daita.adapters` exported still import. `SourceOperation.PROFILE`, which
  nothing used, is removed. `daita.sources.testing` ships a conformance kit,
  `assert_source_type`, for checking a source type against the contract of
  every operation it declares.

## 1.3.7 (2026-12-08)

Home revision unchanged (4). No home is migrated by this release. A home where
an unattended run has run (`daita run`, `Agent.run` without an approval
handler) stores the new `one_shot` run origin, which 1.3.6 and earlier refuse
to open: upgrade again rather than downgrading. The same holds for a home
where `file_write` wrote one output name twice: 1.3.6 and earlier reject the
second version's link to the first.

- **Model catalog refresh (reviewed 2026-12-08).** New reviewed models with
  limits and list prices: Claude Fable 5.2, Sonnet 5.5 and Haiku 5.5 (Haiku 5.5
  is priced higher above 100,000 prompt tokens); GPT-6.2 Astra, GPT-6.2 Sol,
  GPT-6.1 Sol and GPT-6.1 Terra, over the API and the ChatGPT connection; and
  Gemini 4 Carbon. GPT-5.6 Terra and Luna now cost $2/$12 and $0.20/$1.20 per
  million input/output tokens, so cost estimates and dollar limits from
  2026-12-08 use the lower prices. The model picker moves to the current models:
  GPT-6.2 Astra is the recommended OpenAI model, GPT-6.1 Sol the recommended
  ChatGPT-connection model (OpenAI removed GPT-5.6 Sol and Terra from Codex on
  2026-12-02), Sonnet 5.5 and Haiku 5.5 replace Sonnet 5 and Haiku 4.5 for the
  Anthropic API, and Grok 4.6 and Qwen 4 are added. Gemini 3.7 Flash and 3.5
  Flash, which Google now routes to 3.8 Flash and 3.6 Flash, and Qwen 3 leave
  the picker. Models that leave the picker keep their reviewed limits and
  prices, so agents already set up with them keep working.
- **Jobs deliver their outputs.** A job's Done card in the Inbox now lists the
  outputs the job saved, as a routine's does, so `file_write(name="report.md")`
  in a job reaches the person. It lists the newest output of each name from any
  of the job's main runs and sub-runs, not only the last, so a file written
  before a restart, a full context or an answer still arrives. A card carries at most 8 files within the usual delivery size
  bounds; the rest stay in `/artifacts`. A job that saved no file delivers as
  before.
- **Specialist sub-runs.** `delegate` gains `background`: the call returns
  the sub-run's id at once, the job keeps working, and finished results arrive
  in the same run; a run that would finish first waits for its sub-runs within
  its deadline, and any still running when it ends are stopped and reported.
  `read_only` gives a sub-run no tool that writes or acts. Scheduled routine
  runs can now delegate too, inside the occurrence's deadline and scratchpad,
  with the sub-runs' spend charged to the occurrence. A sub-run's summary names
  the actions it was refused for want of approval.
- **Job results come back to the chat.** A job started from a chat shows its
  result in that chat where it finished, as well as on its Done card, and a
  job that stops shows a notice there. The chat's next turn is given the
  result, so a follow-up question about it needs no search.
  On the Jobs screen (and from a job's card on the Work board) a finished
  job's result comes first, rendered as Markdown, with the objective as a
  one-line title; the answer box, Cancel and help lines show only when they
  apply.
- **Job hand-off from chat.** `job_start` takes a bounded `context` of what was
  discussed, and its reply names the job's objective, sources, limits and how
  to cancel it. It is now always offered in chat rather than found by search,
  so a request like "fan out subagents to analyze x, y and z" starts a job that
  splits the work across sub-runs.
- **Parallel sub-runs really run in parallel.** The default
  `HostCapacityLimits.provider_capacity` is now 3 (was 2), so with one slot kept
  for the person two sub-runs can call the model at once. A model call's
  120-second attempt limit now starts when it holds a provider slot, not before
  it waits for one; a sub-run queued behind another's long call no longer fails
  with a timeout before it starts. Waiting still counts against the request's
  overall limit.
- **Job accounting fixes.** A sub-run cut off by a restart is charged what it
  spent rather than nothing, every live job is reached at restart rather than
  the first page, and a job whose tokens are spent refuses a new sub-run
  (`job_token_limit_reached`).
- **Artifact tools folded into the file tools.** The model loses
  `artifact_create`, `artifact_list`, `artifact_read`, `artifact_save_local`
  and `artifact_set_export_location`; their jobs move to tools it already has.
  Artifacts themselves are unchanged: the same store, history, `/artifacts`
  screen, `daita artifacts` and `daita export-location`, host routes and
  `Agent` artifact methods.
  - Text, Markdown, CSV and HTML outputs: `file_write(name=…)`. An exact JSON
    copy of one tool result: `file_write(from_result=r3, name?)`, with the
    same result binding as before.
  - XLSX outputs: `file_write(name="totals.xlsx", content=<CSV>)` makes a
    model-authored workbook (Data and Provenance sheets) in every home, hosted
    included, as `artifact_create` did; plain numbers become numbers and no
    cell is a formula. A text write to an `.xlsx` path is refused: write the
    output, then copy it with `from_output`. `python_execute` also saves
    `.xlsx` files, validated read-only through defusedxml with bounded size,
    rows and columns.
  - `data_query` mentions `output=csv|xlsx|arrow` only in runs that admit
    exports; a run with no exportable source no longer reads it and then
    meets a refusal.
  - Finding and reading outputs: `file_search(name="*.csv", query?)` and
    `file_read(name=…)` cover the conversation's outputs (a routine
    occurrence's, in a routine). A name means the newest output with that
    filename. Hosted homes keep these two tools for their outputs only.
  - Outputs as inputs: `data_query` inputs and `python_execute` inputs take
    `{name}` as well as an artifact ID. A `data_query` input may now be an
    XLSX output (`book.xlsx#Sheet`), so a workbook becomes a CSV with
    `save_as` and a scratchpad export, without rerunning its source.
  - Exact CSV from a workbook export: `file_write(name="x.csv",
    from_output="x.xlsx")` converts a Daita workbook export to an exact CSV
    output, as `artifact_convert` did. It works in every home, hosted
    included, which has no scratchpad.
  - Saving a copy: `file_write(path=…, from_output=<name>)` copies an output,
    of any type, to a new file on the computer under `file_write`'s approval
    rules. Only a text output may replace an existing file. A new file
    directly in Downloads or a saved export folder is reachable by absolute
    path in every access mode, workspace-only (the SDK default) included, and
    the model is told those folders' paths each run.
  - The export folder is set only by people, through the CLI and the TUI.
  - Edit artifacts made by the retired `artifact_edit_text` can no longer
    replace their file; they save as new files.
  - A routine or job scope saved with a retired tool fails its run with a clear
    `CapabilityInputError` instead of running with fewer tools.
- **`file_write`.** One pinned tool writes a UTF-8 text file of any extension.
  `file_write(name=…)` writes to the agent's outputs: no approval, in every
  run and hosted homes, delivered like any artifact; writing a name again makes
  a new version. `file_write(path=…, overwrite?)` writes the file on the
  computer after an approval card that shows the content, its size, hash and
  sensitivity; a new file in Downloads or a saved export folder needs no card,
  so routines can write there. The folder must exist; an existing file needs
  `overwrite=true` and keeps its mode; new files get the usual permissions.
  Secret-like names and private Daita state are refused, as for reads. A
  host's `downloads_directory` is now the Downloads folder the model is shown.
  The unused one-time export destinations are removed.
- **Unknown object counts.** A source that has not been catalogued yet, such as
  the session folder or a database whose first catalog sync is still running, is
  listed in the prompt's source directory with an unknown object count instead of
  0, which read as empty.
- **One-call file edits.** `file_edit` replaces `artifact_edit_text` and the
  `artifact_save_local` step: one call changes a local text file by exact
  replacements, after one approval whose card shows the old and new text. It
  is always offered with a session folder, with no `toolbox_load`, and accepts
  a path without an earlier `file_read`.
- **Scratchpad.** `data_query` can keep a complete result as a working DuckDB
  table with `save_as=<name>`: from one source's SQL, folder files
  (`path_pattern`), a join of several inputs, or other scratch tables.
  `source=scratchpad` queries, joins and exports those tables, and lists them
  with their sources and read times through `scratch_tables`. A join input can
  now also be a CSV, Parquet or XLSX output (`{alias, name}` or
  `{alias, artifact_id}`), and one input
  is enough when the join reads scratch tables. Every result shows when each
  table's data was read. A conversation's tables last 7 days after its last
  run; a job's runs and sub-runs share one set, removed when the job ends; a
  routine occurrence's go when it finishes; at most 2 GiB per agent home.
  Limits per save are 50,000 rows or 32 MiB in chat and one-shot runs and
  100,000 rows or 64 MiB in jobs and routines, with 256 MiB or 1 GiB per
  scratchpad. A run only sees tables made from sources in its scope, and saves
  need no approval. Keep anything that matters as an artifact. A new source
  can no longer be named `scratchpad`. No home migration: scratchpad files are
  disposable and an unreadable one is deleted.
- **Excel workbooks and PDFs in folder sources.** `data_query` reads an
  `.xlsx` sheet as a table: `path_pattern` `book.xlsx#Sheet`, or
  `*.xlsx#Sheet` for that sheet across workbooks, in a query, a join input or
  a `save_as`. `catalog_describe` on a workbook lists its sheets and columns.
  Formulas give their stored results and are never evaluated; the first
  non-blank row is the header. `file_read` reads a PDF's text page by page,
  each page marked with its number, `page=N` to start at a page; there is no
  OCR, and a scanned page says it has no text layer. Workbooks and PDFs are
  parsed only inside the private file-query worker, with workbook XML through
  defusedxml. Limits: 64 MiB a file; 512 columns a sheet and 2,000,000 cells a
  call; 20 pages and 40,000 characters a PDF read. `.xls` workbooks are not
  supported. openpyxl, pypdf and defusedxml are new default dependencies.
  Attached folders now catalog `.xlsx` and `.pdf` files; no home migration.
- **Python artifacts name their sources.** An artifact saved by
  `python_execute` now records the source tables behind the reads, results and
  artifacts its run used, scratch tables included, so it keeps its scope when
  it comes back in as a scratchpad input.
- **Join friction.** A folder join input's `sql` now defaults to
  `SELECT * FROM data`. When one input is too large to join, the error now
  suggests saving each input with `save_as` and joining the saved tables.
- **File-query time.** A folder, join or scratchpad query's time limit now
  starts when its DuckDB worker is ready, so a busy machine's slow worker
  start no longer times out a quick query. Starting the worker and binding its
  inputs have their own 30 s bound.
- **Run modes.** Every run is a chat, one-shot, job or routine run, worked out
  from how it started; the model never chooses. One table in
  `daita.run_modes` holds each mode's approval rule and limits, replacing
  constants spread across the runtime.
- **Approvals by run mode.** A chat run and a job's main run ask a person. A
  job's clock stops while its card is open, and a card nobody answers within
  10 minutes holds the job as *Needs you* instead of waiting until the card
  expires. A one-shot run and a job sub-run refuse a write or external action
  at once with `approval_unavailable` and tell the model why. A routine
  occurrence fails, and a routine that keeps trying to write pauses as *Needs
  you* after 3 occurrences. **Routines therefore cannot write or run MCP
  actions until permissions granted at creation arrive with home revision 5;**
  do those steps in a chat or a job. `daita run` through the host no longer answers
  other runs' approval cards with a denial, and no client answers a card for a
  run it did not start.
- **Time limits for background work.** A job run has 30 minutes and a routine
  occurrence 15; either ends as `idle_timeout` when one model call or tool
  batch makes no progress for 10 minutes, and the model is told the time left
  at 80%. A job continues in a new run. A routine's wait for an execution slot
  no longer counts against its time, as it already did not for jobs. Chat and
  one-shot runs keep the agent's configured limit.
- **Longer queries in jobs and routines.** `data_query` may run each statement
  for 120 seconds and a call for 300 seconds in a job or routine (5 and 15 in a
  chat); rows and bytes returned are unchanged. Routines now have the job
  ceiling of 16 tables per call. A chat query that hits its time limit suggests
  continuing as a background job.
- **Routine overlap.** A slot that falls due while the previous run is still
  going is skipped and logged.
- **Overrides change only what they name.** `daita run --no-host
  --max-cost-usd` and `Agent.open(limits={...})` with a mapping keep the saved
  step, token and time limits.
- Removed: the unenforced wall-time and result-size ceilings on
  `ExecutionAdmissionPolicy`.

## 1.3.6 (2026-12-02)

Home revision unchanged (4). No home is migrated by this release.

- **Host management.** `daita host restart` restarts the background host and
  `daita host list` lists every Daita host you run, including ones from other
  versions or deleted state roots. An older `daita` no longer stops a newer
  host: it reports that Daita was updated and should be reopened. A host whose
  state root is deleted exits by itself, and the login service for one state
  root no longer keeps auto-started hosts of other roots running. `daita host
  status` shows the host pid on a version mismatch and which root the login
  service serves, and the login service of a managed installation runs the
  `daita` launcher so it follows upgrades (#172).

## 1.3.5 (2026-12-02)

Home revision unchanged (4). No home is migrated by this release.

- **HTTP API sources.** Attach an HTTP API as a source (**Attach a source →
  HTTP API** in the terminal app, `daita attach <agent> http --url ...`, or
  `daita.HttpSource`) and the agent reads it with one new tool, `api_fetch`.
  Each response is saved, with a `.fetch` receipt beside it, in a folder the
  agent manages for that source (`<agent home>/source-data/<id>`, deleted on
  detach), so `data_query`, `file_read`, `file_search` and the catalog treat it
  like any attached folder. Requests stay on the base URL's path or declared
  download hosts; POST is allowed only on declared paths; the key is kept in
  the OS keychain and sent only to the base host. See
  [HTTP API sources](docs/HTTP_API_SOURCES.md) (#169).
- **The agent can reach an API you name.** In a run you start, a plain request
  such as "Using the USAspending API at ..., list ..." now works without
  attaching anything first. A public URL or keyless API is read with
  `api_fetch` in the same run: you approve one card per host, the response
  comes back as text 16 KiB at a time (HTML reduced to plain text), and the
  agent reads on with `offset`. An API that needs a key, or a database, is
  connected with the new `source_connect` tool: its approval card shows what
  will be reached and takes the key in a private field the model never sees,
  then the agent answers your request again with the new source. Scheduled
  routines and jobs get neither route (#170).
- **Approval cards can ask for one secret.** `ApprovalRequest.secret_label`
  names it, and a handler answers with `SecretApproval(secret)`. The terminal
  app shows a password field, the CLI prompts without echo, and the host keeps
  the secret out of the published interaction record (#170).
- **When a step fails, the agent tries another way.** A general rule now tells
  the agent to find out why a step failed and try another way with its tools,
  asking you only for what it still needs, instead of ending on a plan it did
  not carry out (#170).

## 1.3.4 (2026-11-29)

Home revision unchanged (4). No home is migrated by this release.

- **Amazon Bedrock as a model source.** Choose **Amazon Bedrock** in model
  setup, type a region (and optionally an AWS profile), and pick from the
  models your AWS account can use in it: the list comes live from the account, not from Daita, so new Bedrock
  models appear without a Daita release. Calls go through Bedrock Converse
  using the AWS credentials on the computer (default profile, SSO login,
  `credential_process` or an instance role); Daita saves no AWS key. Model
  limits are filled in from Daita's reviewed models or, for other models, from
  models.dev during setup; reviewed Claude models also get reasoning levels. Bedrock costs
  are not priced, so dollar-limited runs and routines are refused on Bedrock.
  `botocore` is now a default dependency, loaded only when a Bedrock route is
  used. A route can name an AWS profile, such as an SSO profile; the name is
  saved in the OS keychain like an API key, so the home format is unchanged.
  See [Amazon Bedrock](docs/AMAZON_BEDROCK.md) (#167).
- **Model thinking is kept out of answers.** Amazon Nova v1 models write
  their reasoning as `<thinking>` text whenever tools are available. Bedrock
  answers now leave it out, while streaming and in the saved conversation, and
  keep it beside the answer. The **Model thinking** switch in Bedrock model
  setup shows it above each answer; it is hidden by default (#167).
- **Model validation leaves room for a short preamble.** Setup's validation
  call now allows 256 output tokens instead of 16 for models without
  reasoning, so a model that writes a sentence before calling the validation
  tool is no longer rejected as out of budget (#167).
- **Scheduled routines can use skills again.** Since 1.3.0 a routine run saw
  no skills and failed any `skill_view` call, because the check for pinned
  skill versions outlived the pinned skills themselves. A routine run now
  lists and loads the current skills, as a chat run does. Listing a skill
  counts toward the run's sensitivity, so a routine can now be classified
  higher than before; skills saved without a label are restricted (#162).
- **Far fewer store reads before a run's first model call.** Preparing a run
  read the source list and each source's read scope again and again, each on
  its own connection, and read each source's catalog extent separately. A
  local user run opened 57 state-database connections with one source and 133
  with five; it now opens 17 with either, and a routine run 30 instead of 63.
  The reads come from one snapshot taken while the run is prepared; tool calls
  still check permissions live. `AgentLoop` takes an optional
  `preparation_scope` for this, and `SQLStateStore.source_snapshot` provides
  it. Whether native analysis is available is now checked once per process
  instead of hashing the Python executable on every run (#163).
- **Removed the unused pinned-skill API.** `RunSessionOptions` no longer has
  `retained_skill_bindings`, `SkillStore` no longer has
  `retain_current_skill` or `read_retained_skill`, and `skill_view` no longer
  takes `content_digest`. Nothing has set or read pinned skills since 1.3.0.
  Retained skills already in a home are still validated with the rest of the
  home; the home format is unchanged (#164).
- **A job's runs can hand tables to each other.** A job run may use an
  artifact saved by any run of the same job as a `python_execute` input;
  other retained artifacts are still refused. Each main run's payload lists
  `saved_artifacts`, the newest 20 across the job's runs. A reply while
  checklist items are open ends only that run, and the job continues (#166).
- **Jobs stop waiting on errors that won't clear.** An exhausted credit
  balance or spend limit, which OpenAI sends as HTTP 429, is now a
  `billing_error`: it is not retried and the job fails at once instead of
  being held forever. Twelve rate-limit holds in a row (about an hour) fail
  the job as `job_run_rate_limit_error`, and a hold no longer uses up one of
  the job's runs. A tool call cut off at the output cap, a provider timeout
  and `token_budget_insufficient` now continue the job in a new run instead
  of failing it (#166).

## 1.3.3 (2026-11-21)

Home revision unchanged (4). No home is migrated by this release.

- **An idle agent makes no catalog store calls.** The catalog keeper used to
  read the source list and every source's state every 30 seconds. It now
  waits for a wake (attach, refresh, detach, a source being used, or a
  person's source action) with a 300 second backstop, and reads a source's
  state only when that source's probe, check or fill is due. Together with
  1.3.2, an idle agent makes no store calls, so a pooling SQL adapter can
  release its connections (#158).
- **`Agent.next_wake_at()`.** Returns when the agent next needs a running
  process: the next due routine slot, pushed back past a quota hold, or the
  end of a claimed occurrence's lease. It returns `None` when nothing is
  scheduled. Jobs, deliveries and catalog upkeep are not included. Hosts that
  stop idle processes can use it to schedule the next start. The method only
  reads (#155).
- **Supervisors retry unexpected errors.** An exception that is not a
  storage error no longer stops the job or routine supervisor for the rest
  of the process. It is retried with backoff up to 5 consecutive times, and
  `background_status()` reports `retrying` meanwhile. After the fifth
  failure it reports `failed` with `failure_code="supervisor_failed"`. Typed
  storage errors and unresolved effects still stop it at once. The host
  contract is in [the storage contract](docs/STORAGE_CONTRACT.md) (#156).
- **A routine runs its latest missed slot after downtime.** When two or more
  slots were missed, the routine now runs the most recent one once instead of
  none. Older slots are skipped, and a warning logs how many. Each slot still
  runs at most once (#157).

## 1.3.2 (2026-11-20)

Home revision unchanged (4). No home is migrated by this release.

- **Idle agents stop polling their state store.** The job and routine
  supervisors used to read the store once a second even with nothing to do.
  They now poll once a second only while a job is running or a routine claim
  was briefly refused. Otherwise they wait for a wake, the next routine due
  time, the end of a quota hold or of a stale claim's lease, with a 300 second
  backstop. An idle agent makes no store calls, so a custom SQL adapter that
  pools connections can release them. Routines still run on time (#146).
- **Resolving an uncertain write resumes its job at once.** `resolve_effect`
  now wakes the job and routine supervisors, so a job waiting on that write
  continues immediately instead of on the next poll (#146).
- **`storage/sql.py` is split into per-area modules.** `SQLStateStore` keeps
  every public method, and the supported imports in
  [the storage contract](docs/STORAGE_CONTRACT.md) are unchanged. Custom
  storage adapters need no change (#148).

## 1.3.1 (2026-11-16)

Home revision unchanged (4). No home is migrated by this release.

- **`daita demo`.** Builds a small fictional business database and a separate
  `demo` agent with that database attached read-only, so a fresh install can ask
  a first question without connecting any data. `daita demo --reset` rebuilds
  it. An unrelated agent that happens to be named `demo` is never reused or
  deleted.
- **Custom SQL adapters: two statements now use the dialect hooks.** Reading a
  job's effect receipts ordered by SQLite's `rowid`, and the analysis-evidence
  upsert named its conflict columns directly. Both now go through
  `insertion_order` and `conflict()`. An adapter must supply `insertion_order`
  for `effect_receipts`; see
  [SQL adapter extension](docs/STORAGE_CONTRACT.md#sql-adapter-extension). The
  contract suite covers both, and a test fails if the shared SQL gains a
  SQLite-only construct. SQLite behaviour is unchanged.
- **Custom SQL adapters: a supported upgrade path.** `revision_database(revision)`
  in `daita.storage.home_migrations` returns the SQL and schema of any home
  revision. `upgrade_state_directory(directory)` in `daita.hosting.home_upgrade`
  runs the registered migrations on a directory that holds only `state.db` and,
  if present, `config.json`. `tests/fixtures/state-upgrades/revision-3-to-4/`
  holds a revision 3 store and the expected revision 4 records.
  [Upgrading an adapter's store](docs/STORAGE_CONTRACT.md#upgrading-an-adapters-store)
  describes the round trip. `upgrade_agent_home` is unchanged.
- **Upgrade guide.** [Agent-home upgrades](docs/LOCAL_STATE_UPGRADES.md) now
  lists every home revision, the release that introduced it and what it drops or
  resets.

## 1.3.0 (2026-11-12)

Daita's agent now works with your data where it lives. The model names sources and
tables, never IDs. Reads go straight to the source, and the catalog only advises.
One tool, `data_write`, makes every PostgreSQL write. Large sources attach instead of
failing, and a combined query can join up to 16 sources. Routines and background jobs
are simpler: a routine is a title, a prompt and a schedule, and a job is an agent run
with a checklist. Every effect is approved by a person at the time, so standing grants
are gone.

### Upgrading from 1.2

An existing home migrates automatically to home revision 4 the first time it opens.

- **Home revision 3 to 4.** The upgrade rewrites `state.db` and `config.json`,
  and keeps a rollback copy of the previous files under `.home-rollbacks/`. It
  drops or resets:
  - unfinished background jobs, which fail with "Created by an older version of
    Daita; start it again."; finished jobs keep their result;
  - the task-graph tables, including task attempts, checkpoints, comments and
    budget ledgers, and graph attention notices;
  - learning candidates and their review stamps; approved knowledge is kept;
  - catalog change history, which starts empty; each source's catalog snapshot
    becomes per-table rows with unchanged IDs and revisions;
  - routines' frozen access, grants, routes, budgets, expiry and prechecks, and
    occurrences' reservations and prechecks;
  - MCP tools' unattended eligibility;
  - write scopes whose table left the catalog or changed since they were granted.

  [Agent-home upgrades](docs/LOCAL_STATE_UPGRADES.md) lists every revision's
  effects. A custom storage adapter must upgrade its own store to revision 4
  before using it with 1.3.0.

- **Write scopes.** Stored scopes convert on upgrade: `update` stays `update`, `upsert`
  becomes `insert` and `update`, and delete is never granted. A scope whose table is
  gone from the catalog or changed since it was granted was already refused as stale,
  and it is dropped rather than revived. `Agent.preview_source_permissions(
  relational_write_scopes=...)` is now keyed by full table name, and a scope no longer
  has `key_columns` or `generated_identity_columns`.
- **Custom and Grok endpoints no longer see `OPENAI_*` variables.** A route with no key
  used to send `OPENAI_API_KEY` to that endpoint, and the organization and project
  variables went with every request. A keyless route now sends a placeholder. Pass the
  endpoint's own key on the route if it needs one.
- **Renamed or removed tools and APIs.** Update any caller, stored routine or prompt
  that names one:
  - `data_update_rows` and `data_upsert_rows` are replaced by `data_write`.
  - `data_query` takes `source`, the source's display name, instead of `source_id`,
    and no longer takes `resource_ids`. `catalog_search` and `catalog_describe` take
    `source` the same way.
  - `Agent.relational_update_readiness` and `Agent.relational_upsert_readiness` are
    replaced by `Agent.relational_write_readiness(source_id, table)`,
    `RelationalUpdateReadiness` by `RelationalWriteReadiness`, and
    `daita relational-update-readiness` by `daita relational-write-readiness`.
  - Jobs and routines: see the lists of removed tools, methods and commands in
    "Routines are a title, a prompt and a schedule" and "Background jobs are checklist
    runs" below.
  - Old transcripts that hold results of the removed write tools still replay, and
    their receipts (`data.update_rows`, `data.upsert_rows`) still decode, list and
    resolve.
- **Source type and catalog APIs.** For integrators:
  - `ResourceAdapter.reconcile(request)` replaces `discover`. It yields one INVENTORY
    `ResourceBatch` of every resource, then DETAIL batches, and `DiscoveryResult` is
    removed.
  - `DiscoveryRequest.scopes` replaces `refresh_schemas`, `previous` is the source's
    stored `CatalogEntry` tuple, and `max_inventory` is new; `max_resources` counts
    detailed resources and may be up to 100,000.
  - `CatalogStore` drops `commit_snapshot`, `list_current_snapshot_refs`,
    `load_current_snapshot` and `list_unreadable_snapshot_source_ids`. It gains
    `commit_catalog`, `current_syncs`, `load_source_state`, `list_catalog_changes`,
    `take_unreadable_catalog_sources`, `load_entry`, `load_entries`, `list_entries`
    and `search_catalog`.
- **Large sources attach truncated.** Attaching a source over the discovery limits no
  longer raises `DiscoveryLimitError`, which is removed. The source attaches with a
  truncated catalog. The model's source directory says the catalog holds only part of
  the source (`catalog_partial`), and tables outside it stay readable and describable
  live. The TUI permission pickers still list only cataloged tables, so a table past
  the limits cannot be granted there, and a granted table that falls past them can be
  dropped when someone re-picks the list.
- **Limits.**
  - *Discovery:* every table listed (up to 1,000,000); 1,000 described, with 512
    columns and 256 indexes per table, and 2,000 relationships. PostgreSQL stops reading table structure after 60 seconds.
  - *`data_query`:* up to 8 statements per call; 64 tables per call (16 in a job run);
    5 seconds per statement and 15 seconds in total; 100 rows and 16 KB shared by all
    statements; SQL up to 65,536 characters; up to 128 parameters. `output=csv`,
    `xlsx` or `arrow` exports one statement in full, up to 100,000 rows and 60 seconds.
  - *Combined queries:* 2 to 16 inputs; the inputs share 50,000 rows and 32 MiB within
    the 15-second deadline; the joining SQL is one DuckDB statement of at most 8 KiB.
  - *`data_write`:* one statement of at most 64 KiB on one table; an `INSERT ...
    VALUES` inserts at most 1,000 rows; the approval card shows up to 5 sample rows.
  - *`catalog_search`:* up to 50 hits (default 12) for a query of up to 1,024
    characters. *`catalog_describe`:* up to 256 columns, and a schema or folder lists
    at most 100 tables.
  - *Link checks:* each check reads at most 50,000 keys and 16 MiB, with 10 seconds
    per read.
- **Stored shapes.** Home revision 4 also changes what a user may notice:
  - SQLite table names with uppercase letters now have one identity per name, as
    SQLite itself does, so their resource IDs change. The migration rewrites every
    stored reference that must keep matching.
  - A stored routine, job or MCP tool is converted as described in its section below.
  - Old records keep decoding; a record that no longer needs a catalog revision simply
    stops requiring it.
  - Each saved model route candidate in `config.json` gains `reasoning_effort: null`,
    which keeps the provider's default.

### The model works with names, not IDs

The model refers to a source by its display name and to a table by its name. It never
sees or copies a source ID, resource ID or handle.

- **Tool arguments.** `data_query`, `data_write`, `catalog_search` and
  `catalog_describe` take `source`, the display name shown in the source directory.
  `data_query` has no `source_id` or `resource_ids`.
- **Duplicate names.** Two sources in one run with the same display name refuse the
  call with `source_ambiguous`, listing the candidates by display name and adapter. A
  name that matches none refuses with `source_unknown` and lists the run's source
  names.
- **Results.** A result shows names where it once showed IDs: a field `x_source_id`
  becomes `x_source` and `x_resource_ids` becomes `x_tables`. An ID outside the run's
  scope shows as null, or as "a table outside this run" inside text.

### Reads go to the source

The source answers and the catalog advises. A stale, empty or damaged catalog can no
longer fail a read.

- **One read policy, before any source I/O.** A read is exactly one `SELECT`, set
  operation (`UNION`, `INTERSECT`, `EXCEPT`) or `WITH` statement, including `WITH
  RECURSIVE`, on PostgreSQL and SQLite. A read the policy refuses returns
  `sql_validation_failed`, whose `details.issues` lists every problem by code:
  `multiple_statements`, `mutation_not_allowed`, `read_statement_required`,
  `explain_not_allowed`, `sql_too_large`, `function_not_allowed`,
  `operator_not_allowed` and the parameter checks. SQL that fails to parse is
  refused with the issue `sql_parse_error` and never runs.
- **PostgreSQL functions.** Two checks apply. Before the read, a function that
  cannot be resolved, `*_to_xml`, `cursor_to_*`, `ts_stat` and `ts_rewrite` are
  issues `function_not_allowed`, and an explicit operator outside `pg_catalog` is
  `operator_not_allowed`. Then the server says what each called name resolves to
  on the pinned search path (`pg_proc`), and a refusal there is the error
  `function_not_allowed`. A `pg_catalog` function is allowed only when no overload
  of its name is volatile; `random`, `clock_timestamp`, `timeofday`,
  `gen_random_uuid` and `timezone` are the exceptions and are allowed. A function
  shadowed by another schema is refused. On SQLite, table-valued functions such as
  `pragma_table_info` are issues `function_not_allowed`.
- **Name scope without the catalog.** Daita folds each table name and hashes it to the
  ID the stored permission lists, so a table the catalog has never seen is readable if
  it is granted. A read refused only for scope (issues `resource_out_of_scope` for a
  table outside the run, `schema_not_configured` for a schema not attached to the
  source) returns `resource_read_not_allowed`, naming the tables and close readable
  names.
- **Several schemas.** When a PostgreSQL source has several configured schemas, an
  unqualified table name is refused at execution with the error `unqualified_relation`,
  which lists the readable schema-qualified candidates. With one schema, unqualified
  names resolve in it.
- **Introspection SQL only for a full read scope.** Reading `pg_catalog`,
  `information_schema` or `sqlite_master` needs a run that may read the whole source;
  otherwise it is a scope refusal (`resource_read_not_allowed`) that points to
  `catalog_search` and `catalog_describe`.
- **Errors by SQLSTATE category.** Timeout (57014) is `postgresql_query_timeout`;
  insufficient privilege (42501) is `not_permitted`; other class 42 errors are
  `query_invalid`, with the server's hint and position; a read-only violation (25006)
  is `read_only_violation`; class 22 is `query_data_error`; class 08 is
  `postgresql_connection_failed`; the rest are `postgresql_query_failed` with the
  SQLSTATE. Only safe text crosses to the model.
- **`catalog_search` and `catalog_describe` ask the live source.** Every search checks
  the live source as well as the catalog and says whether each hit was seen live.
  `catalog_describe` reports `answered_from` (live or cache).
- **SQLite resource IDs fold case.** `Orders` and `orders` are one table, as SQLite
  treats them.
- **Look-alike tables get an advisory label.** When `catalog_search` or
  `catalog_describe` shows tables in one source with similar names and overlapping
  columns, each carries a `status` (`canonical`, `likely_stale`, `deprecated` or
  `unknown`), short `evidence` (row estimates, inbound foreign keys, a comment or
  current note that says deprecated; the last analyze is shown but never decisive) and
  its `look_alikes`. Nothing is hidden or reordered, and labels appear only in tool
  results, never in the prompt. PostgreSQL facts are read live, so tables past a
  truncated catalog get them too. `catalog_describe` makes one extra name search for
  this; if it fails the answer is unchanged.
- **Relationships carry `cardinality`.** For live PostgreSQL foreign keys,
  `catalog_describe` marks each `one_to_one` or `many_to_one` from the unique indexes.
- **`data_query` warns about wrong-looking results.** A single-statement read may return
  advisory `warnings`: a fan-out (`SUM`, `AVG` or `COUNT(col)` over a one-to-many join,
  at most 4), duplicate primary-key values in a joined, non-aggregated result, and, for
  an empty result, what the filtered column actually holds (min and max of a range
  filter, or up to 10 distinct values of an equality filter) from one bounded probe
  through the normal read policy. Checks run only when triggered, share 1 second within
  the read's deadline, and a failed check is dropped; a result is never changed or
  blocked. Multi-statement, combined and folder reads are unchanged.
- **Benchmarks.** The live schema baseline has a hard tier with planted traps
  (`DAITA_SCHEMA_BASELINE_TIER`), and a labelled corpus measures fan-out detection
  (37 of 40 caught, 0 of 44 false alarms).

### One write tool: `data_write`

The model writes to PostgreSQL with one SQL statement (`INSERT`, `UPDATE` or `DELETE`)
through `data_write`, previewed and approved as before. Daita builds the preview,
shows it on the approval card, re-checks it for drift after approval and writes once
with a receipt, in foreground, routine, job and sub-runs alike. `mode=preview` only
shows the preview.

- **Write scopes** name a table, `insert`, `update` and `delete` operations, columns and
  a row limit.
- **Verified writes.** PostgreSQL receives each read and write exactly as written, so
  `E'\\d+'` now works. Before a write, PostgreSQL reports what the statement targets;
  before commit, Daita compares the rows it touched with the rows on the card and rolls
  back if they differ. The card says whether it checks `rows` or only the `count`.
  Refusals are a fixed list of six. `UPDATE` and `DELETE` without `WHERE` are a card
  warning, as are time, randomness and a row matched twice. A statement that cannot be
  previewed fails with `write_preview_failed` and PostgreSQL's own message. A preview
  takes a brief table lock, so it can time out behind a schema change.
- **The catalog no longer gates writes.** A table with no catalog entry can be enabled
  and written, and unrelated DDL no longer fails a write.
- **Triggers and cascading foreign keys** do not refuse a table; the approval card
  names them and says their effects are not previewed.
- Generated identities are not returned, since a statement cannot have its own
  `RETURNING`.

### Attach never fails on size, and the catalog keeps up

A large source now attaches and lists every table (up to 1,000,000), then describes
up to 1,000 of them with 512 columns and 256 indexes per table and 2,000
relationships; on PostgreSQL it stops reading table structure after 60 seconds. A table
without a description is still found by name and stays reachable through
`catalog_search`, `catalog_describe` and queries, and the source is marked truncated;
the model is told the catalog lists every object but describes only some.
`DiscoveryLimitError` is gone.

- **The catalog refreshes without rewriting unchanged tables.** It stores one row per
  table, so a refresh writes only what changed, readers see the whole old catalog or
  the whole new one, and a failed refresh changes nothing. It keeps the last 20
  syncs and 90 days of changes per source.
- **Folder source edits work.** Editing an attached folder source no longer fails for
  want of its agent paths.

- **PostgreSQL discovery no longer slows with table count.** It takes five statements
  however many tables there are, instead of two per table, so a source over a slow
  network keeps all its tables rather than running out of time. Catalog contents and
  every limit are unchanged. Attaching 869 tables at 50 ms latency went from about 61 s,
  truncated at 540 tables, to about 2 s with all of them.
- **The catalog keeps itself current.** After attach, a keeper (one task per open agent)
  probes each source and re-reads only what changed; see "The catalog stays current
  without being asked" below. The five-minute limit on automatic refreshes is gone.
- **Revoking a source no longer waits for a refresh.**
- **No re-preview after a sync.** A catalog sync between previewing and applying source
  permissions no longer forces a new preview.
- **Connection check.** `Agent.check_source(source_id)` asks the live source whether it
  is reachable, which role Daita connects as, whether that role can only read, and
  warns about broad grants such as a superuser role. `/sources` shows it for the
  selected source, attaching a source shows it, and `daita attach` prints it as
  `connection`. The host serves it at `POST /sources/{source_id}/check`.
- **PostgreSQL shows only what the role can read.** A composite primary key appears only
  if the role can read every column of it. A partition is listed on its own unless a
  readable parent in the configured schemas holds it, so a role granted only a child
  partition can find it.
- **A damaged catalog entry no longer stops anything.** Reads and approved writes
  continue, the home still opens, and the keeper rebuilds the entry from the source.
- **`semantic_save` on a table with no catalog entry, or only a name,** is refused with
  `semantic_unknown_resource` and says reads are unaffected, instead of
  `resource_read_not_allowed`.

### The catalog stays current without being asked

A keeper, one task per open agent, checks each source cheaply and reads again only
what changed, so a new table or column shows up without a refresh. It never delays a
run, read or revoke, takes no execution lease, does not count as background work for
the host's idle policy, and sets no wake time.

- **A probe per source type.** It is one bounded read-only statement (or one stat
  walk) that reports names and hashes only and ignores the read scope. PostgreSQL gives
  one token per configured schema the role can use; it moves with tables, columns
  (including column comments), indexes, keys, and grants, roles or memberships that
  change what the role can read, and not with rows, statistics, table comments or enum
  labels. SQLite gives one token from
  `PRAGMA schema_version` and the file's identity, so data writes do not move it.
  A folder gives one token from a stat walk over the files that discovery would catalog.
- **Adaptive intervals.** A probe starts at the type's minimum (PostgreSQL 20 s,
  SQLite and folders 5 s), doubles after each unchanged probe up to its maximum
  (PostgreSQL 15 minutes, SQLite and folders 5 minutes), and starts over after a change
  or when the source is used. A type with no probe is only fully rechecked on its
  schedule. Two failed probes in a row mark the source unreachable; the next success
  recovers it. A probe times out after 5 seconds. Due times are wall-clock times, so
  sleep and restart catch up.
- **What starts a probe.** A run start (foreground, routine or job) if the last probe
  is older than 30 seconds, `Agent.catalog_status(check=True)`, a lookup miss or a
  missing-table or column error if the last probe is older than 5 seconds, and the
  permissions screen, which waits at most 2 seconds. The 300-second limit on automatic
  refreshes is removed.
- **Scoped reads.** A change in some PostgreSQL schemas re-reads only those schemas.
  A changed folder describes only its changed files. A pass still lists everything, so
  removals stay correct.
- **Resumable.** The new tokens are committed in the same transaction as the read that
  matched them, so an interrupted pass is read again on the next probe.
- **Background fill.** A catalog with tables that have only a name gets them described
  in passes of 1,000 until none remain. Progress is the stored detail, so closing and
  reopening resumes it.
- **Daily full check.** Once a day a full read records `missed`, the changes no probe
  flagged, and logs a warning naming only the source type and kinds of change.
- **People come first.** A person's attach, edit, detach, refresh or permission change
  cancels a keeper read in flight and runs first. Close stays prompt.
- **An unchanged probe writes the source's state row at most every 10 minutes.**
- **Keep current.** `Agent.set_keep_current(source_id, False)` stops all probes, fills
  and checks for a source. An explicit `Agent.refresh_source` still works.
- **Status.** New `Agent.catalog_status(source_id, check=False)` returns a
  `CatalogStatus` (`current`, `updating`, `unreachable`, `paused` or `not_checked`, the
  last check, change and full check times, resources, described, whether the inventory
  is truncated, and a stable error code). `Agent.catalog_changes(source_id, limit=50)`
  lists recent changes. `Agent.set_keep_current` returns the status. The host serves
  them at `GET /sources/{source_id}/catalog/status`,
  `GET /sources/{source_id}/catalog/changes` and
  `POST /sources/{source_id}/catalog/keep-current`.
- **`daita sources`** adds `status`, `checked_at`, `described` and `total` for each
  active source.
- **`/sources` in the TUI** shows a status line under each connection block (for example
  "Up to date · checked 2 min ago · 1,500 tables"), a "Today:" line of recent changes,
  a Keep current switch and Check now.
- **Stored sync `truncated`** now means the source's catalog lacks some detail: the
  pass was cut short, or any table still has only a name after the commit.
- **No stored shape changes.** The keeper uses the existing source state row.
- **A saved note goes stale only when what it names changes.** A note that names fields
  stays current until one of them is dropped or retyped (`field_type_changed`); a note
  that names no field stays current while its table exists. A new column or a new
  catalog revision no longer discards it. Notes saved before this keep the old revision
  check.
- **Notes follow a proven rename.** When PostgreSQL shows the same table object under a
  new name, or the same column number under a new name, the note's table and field
  references move with it in the catalog commit, and the change log records one change
  with the old and new names. The note's text never changes, and neither do read or
  write scopes. Without proof (other source types, or a dump and restore) the note goes
  stale instead.
- **`catalog_describe` says when a note may be out of date.** A note that names no field
  stays current, and the result gains a `changed` sentence when the table's keys or
  column types changed after the note was written. Added columns don't trigger it.
- **Stale notes get a card.** The work board's Needs you column shows one computed card
  per table, such as `3 notes need review after changes to sales.orders`, at most 5 per
  agent, busiest tables first. Enter opens `/memory`, and `/sources` shows the count.
  A desktop notification goes out only if the table was read in the last 7 days. Read
  counts come from saved runs, scanned at most hourly and only while stale notes exist.
- **For integrators.** `WorkKind.CATALOG_REVIEW`, `WorkCard.reads_30d` and `reads_7d`.
  `project_work_board` takes `catalog_reviews`. `CatalogStore` gains
  `catalog_structure_changed` and `newest_catalog_changes`; `StateStore` gains
  `tool_sql_reads`. A source type sets `source_object_id` only when that identifier
  survives a rename and its column ordinals keep their identity while it holds.
- **For integrators.** `SourceOperation.CHANGE_PROBE` and `ChangeProbeBackend` (one
  `probe(agent_id, source_id, cursor)` returning a `SourceProbe` of tokens per scope);
  `SourceType.freshness` is a `SourceFreshness` (minimum and maximum probe interval, and
  the full-check period); `DiscoveryRequest.fill` keeps every described `previous`
  entry that is still listed and describes up to `max_resources` that lack detail.
  `CatalogStore` gains `save_source_state`, `catalog_detail_counts`, and
  `commit_catalog(probe_tokens=, probed_at=)`.
- **Measured.** A probe at 1,500 tables takes about 150 ms on PostgreSQL (one statement,
  best case on a quiet laptop; the 100 ms target was not met), about 1 ms on SQLite and
  about 133 ms on a folder (median). A change reached the catalog in a median of 16 s
  on PostgreSQL, 4 s on SQLite and 5 s on a folder. Over 108, 112 and 110 scripted
  changes the probes missed none. Over a simulated 50 ms round trip the probe
  statement costs one round trip, but with the default `pool_enabled=False` each
  probe opens its own connection, so a probe of 36 tables took about 350 ms; with
  `PostgreSQLReadLimits(pool_enabled=True)` probes reuse a pooled connection.

### Cross-source joins

A combined `data_query` now joins 2 to 16 sources, up from 4, and tells the model how
well the join matched.

- **Limits.** All inputs share 50,000 rows and 32 MiB, enforced while they read, within
  one 15-second deadline. Sources read at the same time and the inputs of one source one
  at a time. An input that overflows its share is read again alone with what is left;
  one that still does not fit refuses the call with `combined_input_truncated`. A failing
  input cancels the others and returns its own error code, with the alias in its details
  as `input_alias`.
- **Join checks.** Each result reports `rows`, `read_at` and `read_ms` per input,
  `read_consistency` (inputs are read separately, not as one snapshot), `join_checks`
  (key types, row counts, rows with no match, and how many of those would match
  ignoring case and surrounding spaces, for each equality in the join) and
  `warnings`. The checks run after the result is safe, never block it, and report
  `partial` if they cannot finish.
- **The catalog no longer gates tabular inputs.** An unlisted table or column is the
  source's to serve or refuse.
- **Smaller reads.** SQLite stops fetching at its byte share, and PostgreSQL prefetches
  at most 256 rows.
- **Link hints.** `catalog_describe` relationships carry `from_row_estimate` and
  `to_row_estimate`, and it lists `link_candidates`, unconfirmed joins to other sources.
  A candidate grants no read access and is never declared.
- **Link check.** `Agent.check_link(...)` and `Agent.check_catalog_link(link_id)` read
  the key columns of both sides once, within bounds, and return a `LinkCheck` with the
  match rate. A read that hits its bound makes the result `partial`. The host serves
  both. They are not model tools.
- **Removed:** the tabular-input error codes `sql_resource_source_mismatch`,
  `catalog_provenance_missing` and `tabular_column_unknown`, which no longer occur.
  `daita.domains.data.COMBINED_QUERY_INPUT_MAX_ROWS` and `_BYTES` are replaced by
  `COMBINED_QUERY_TOTAL_MAX_ROWS` and `_BYTES`, now totals for the whole call.

### Routines are a title, a prompt and a schedule

A routine now holds what a person asked for: a title, a prompt, a schedule
(once, interval or calendar, including relative timing) and, optionally, the
sources to use. Each run uses the agent's current model and normal run limits,
delivers to the conversation's Inbox, and asks a person before any write.
Missed slots are skipped, a one-time routine ends after it runs, and a
recurring routine pauses as Needs you after 3 consecutive failures.

- **Python API.** `Agent.create_routine(intent, *, conversation_id=None,
  confirmation_handler=None)` and `Agent.update_routine(routine_id, intent, *,
  expected_revision=None, confirmation_handler=None)` take a `RoutineIntent`
  (`title`, `prompt`, `schedule`, `sources`, `run_immediately`). On update,
  omitted fields keep their values and the revision defaults to the current one.
  Without a conversation, a routine delivers to a new conversation of its own.
- **Removed from the public API:** `ScheduledRoutineDraft`,
  `Agent.propose_routine`, `Agent.promote_routine`,
  `Agent.distribution_destinations`, `DistributionDestination`,
  `MisfirePolicy`, `ReportingMode`, `RequestedCapabilityGrant` and
  `ResourceRevisionPrecheck`. `ScheduledRoutine` no longer carries access
  ceilings, grants, model routes, a sensitivity ceiling, budgets, expiry, an
  outcome contract, prechecks, skills or promotion evidence; its source list
  is `source_ids`.
- **CLI.** `daita routines create <agent> --title … --schedule … --prompt …`
  (or `--spec file.json`), with optional `--source` and `--run-immediately`;
  `daita routines update <agent> <routine_id>` takes the same flags.
  `daita routines promote` and `daita routines destinations` are removed.
- **Model tools.** `routine_save` takes `title`, `prompt`, `schedule`,
  `sources` and `run_immediately` (plus `routine_id` to update). The
  `distribution_destination_list` tool is removed.
- **Host.** The routine routes and `RemoteAgent` follow the Python API; the
  proposal, promotion and destination routes are removed.
- **Existing homes.** Upgrading rewrites stored routines to the new shape; they
  keep their schedule, prompt, named sources and state, keep running, and their
  writes now ask.

### Background jobs are checklist runs

A background job is now an ordinary agent run that keeps going in the host. It
plans with a checklist, hands independent pieces to sub-runs (several at once),
asks you when it needs you, and delivers its final answer to the
conversation's Inbox. Writes ask a person at the time. A job survives restarts
by starting a new run from its saved checklist, and also continues in a new
run when its context fills up or you answer its question. It stops as failed
after 20 runs or ten times the per-run token limit in total; answering raises
the limits and continues it. This replaces the task-graph job system.

- **Python API.** `Agent.start_job(objective, sources=None, *,
  conversation_id=None)`, `list_jobs`, `inspect_job` (now a `Job`),
  `answer_job(job_id, text)` and `cancel_job`. `Job`, `JobState`,
  `ChecklistItem`, `ChecklistStatus`, `Delegation` and `DelegationState` are
  exported. `HostCapacityLimits.graph_parallelism` is now `job_parallelism`
  (sub-runs at once per agent, default 2).
- **Removed from the public API:** `GraphJob`, `GraphState`,
  `GraphInspection`, `TaskResult` and the graph job methods
  (`list_job_tasks`, `inspect_job_task`, `list_job_dependencies`,
  `list_task_attempts`, `read_task_result`, `list_task_checkpoints`,
  `list_task_artifacts`, `list_task_controls`, `job_timeline`, `job_board`,
  `read_job_result`, `graph_blockers`, `answer_task_input`,
  `accept_task_review`, `request_task_review_changes`, `retry_task_control`,
  `reject_task_control`, `cancel_graph_job`, `replace_graph_task_by_policy`,
  `start_authorized_replacement_job`).
- **CLI.** `daita jobs list | inspect | answer | cancel`. The graph and review
  job commands (`tasks`, `dependencies`, `attempts`, `result`, `checkpoints`,
  `artifacts`, `timeline`, `board`, `blockers`, `accept-review`,
  `request-changes`, `retry-control`, `reject`, `cancel-graph`,
  `replace-task`) are removed.
- **Model tools.** `job_start`, `job_list`, `job_inspect` and `job_cancel` in
  conversations; `checklist_write`, `delegate` and `ask_user` in a job's own
  run. `start_graph_job`, `job_read_results` (folded into `job_inspect`) and the
  graph task tools are removed, and so is the internal data-profile job.
- **Host.** The job routes and `RemoteAgent` follow the Python API; the graph
  task and control routes are removed.
- **Existing homes.** Upgrading converts graph jobs: finished ones keep their
  accepted result, unfinished ones (including profile jobs) fail with "Created
  by an older version of Daita; start it again.", result deliveries and
  receipts keep their job, graph attention notices are dropped, and the graph
  tables are removed.

### Anthropic prompt caching

Repeated steps and repeated questions on Anthropic models now reuse the provider's
prompt cache, which lowers cost and latency. Each request's prefix (tools, system
text, then messages) is identical across the steps of a run and across runs of one
agent, except the current run's first user turn.

- **Start context moves to the question.** The run-start time, the unresolved-effect
  notice and question-specific procedures (SQL dates, Python requested reads, export
  requests) are computed once per run and shown as a block after the question on the start
  message, in the request only. The transcript and stored message are unchanged.
- **Python guidance is steady.** It shows whenever `python_execute` is callable, not
  chosen from the question's words or earlier results.
- **Rounded object count.** The source directory's approximate object count is
  rounded to two significant figures.
- **Provider cache.** The Anthropic adapter marks the system block and the
  conversation tail for caching, whatever the model profile's
  `supports_prompt_caching` says. OpenAI and Gemini are unchanged.
- **A tool load no longer fails the run.** On the preserved-thinking Claude models
  (claude-fable-5-1, claude-mythos-5-1, claude-opus-5-5, claude-sonnet-5-5,
  claude-haiku-5-5) the adapter asks the provider to drop a thinking block that no longer
  matches the longer tool list, so every account loses one step's reasoning instead of
  newer accounts failing the run with a 400.
- **Limits.** `toolbox_load` changes the system text and rewrites the cache. Once
  history is full, the sliding window drops the oldest turn and shifts the cached
  history. Changes to memory, the user profile, the skill index or the directory also
  change the system text.

### Choose a model's reasoning level

Each agent can pin how hard its model thinks. Until now every run used the provider's
default: `medium` on Claude Opus 5.5 and `high` on Claude Fable 5.1, Sonnet 5 and
Opus 4.8.

- **Where.** `/model` in the TUI asks for a level after the model, with "Provider
  default" first. `Agent.configure_model(..., reasoning_effort="high")` does the same
  from Python, and `daita run --no-host --model ... --reasoning-effort high` sets it
  for one run.
- **Levels** are the provider's own: Anthropic `low`, `medium`, `high`, `xhigh`,
  `max` (`output_config.effort`), none on Claude Haiku 4.5; OpenAI `none`, `low`,
  `medium`, `high`, `xhigh`, `max` (`reasoning.effort`), without `none` on GPT-6
  Astra; Gemini `minimal`, `low`, `medium`, `high` (`thinking_config.thinking_level`).
  Subscription and custom providers don't accept one. Saving checks the level with
  the model, so a level the model rejects is refused before it is saved.
- **Fixed for a run.** The level is set when the provider is built, so every request
  in a run uses it and Anthropic's cached messages stay valid. A change applies when
  the agent next reopens. It is part of the route's machine-run binding; routes with
  no level keep the binding they had.

### Smoother interactive tools

Tools no longer make the model copy back values Daita already holds, and a call
with several argument mistakes gets all of them back at once.

- **Argument errors.** Every structural problem in a call's arguments comes
  back in one `invalid_arguments` error whose `details.issues` lists up to 32
  problems (`code`, `path`, `name`, `problem`), with `issue_count` for the
  total. For a `oneOf`, the issues are those of the closest shape. The
  per-problem codes (`missing_arguments`, `unexpected_arguments`,
  `invalid_argument_type`, `invalid_argument_value`) now appear inside
  `issues` instead of as the error code.
- **No copied values.** `python_execute` drops `expected_state`; a result says
  `state_reset: true` when the interpreter was replaced. `semantic_save` drops
  `catalog_revisions` and `expected_sha256`, and `semantic_save` with
  `action=delete` drops `expected_sha256`: Daita binds the current catalog
  revisions, and a replacement, supersession or deletion needs an earlier
  `semantic_view` in the run, whose version Daita binds. `skill_save` drops
  `expected_sha256`; replacing needs an earlier `skill_view` in the run.
  `artifact_edit_text` names the earlier `file_read` by `result_ref` or `path`
  instead of copying its `binding`, and `expected_occurrences` defaults to 1.
  `routine_control` makes `expected_revision` optional (default: the current
  revision).
- **Defaults are visible.** A tool that routes by a selector argument (`mode`,
  `action`, `output`) now states the selector's default in its schema.
- **Approval cards** show every value the action will use, including bound
  and defaulted ones (for example a new annotation's id and the routine
  revision being controlled).
- **Python API.** Custom executors receive the preflight a person approved as
  `ToolExecution.approved_preflight`.

### Removed: standing grants and the resident host

Every effect is now approved by a person at the time, so the pre-authorization
machinery is gone.

- **Removed grant API.** `AutomationEligibility`, `AutomationGrantPolicy`,
  `AutomationScopeProposal`, `Capability.automation_eligibility`,
  `Capability.automation_grant_policy`, `CapabilityRuntime.prepare_automation_grant`
  and every domain's `prepare_automation_grant`, and
  `SideEffectPlan.capability_grant_digest`. Scheduled and job runs may use
  every capability except routine and job management.
- **MCP.** `MCPToolSelection` and `MCPToolBinding` drop
  `automation_eligibility`, and the TUI's MCP screen drops its eligibility
  choice. Every MCP action asks at the time, in any run.
- **Toolbox.** `toolbox_search` results drop `automation_eligibility`,
  `requires_automation_grant`, `automation_contract` and
  `automation_contract_omitted`; contracts drop `grant_policy`.
- **Removed resident host.** `daita host --agent`, `daita.ResidentReady` and
  `daita.run_resident_host` are removed; use `daita host serve` or
  `daita.connect()`. The ignored `daita chat --model` flag is removed.
- **Existing homes.** Upgrading drops each stored MCP tool's eligibility and
  each routine occurrence's copy of its run's scope. Grants recorded by older
  runs stay readable as history and are never honoured.
