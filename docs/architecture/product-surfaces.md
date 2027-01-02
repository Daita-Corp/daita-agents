# CLI and TUI control surfaces

> Contributor architecture notes, moved out of `AGENTS.md`. They describe the
> current design in detail. Code and tests win when they disagree; fix the note.
> The invariants in `AGENTS.md` are the hard rules. Everything else here can
> change through *Proposing architecture changes* in `AGENTS.md`.

Rules for the human-facing controls built on the public `Agent` API.

## Product control surfaces

CLI and TUI routine inspection reuse the routine domain's current projections.
Approval summaries derive only from the exact validated request and retain its
complete bounded details. Creating or updating a routine shows one confirm card,
from the model tool, the CLI or the Python API alike: title, schedule in the
person's local time, prompt and sources (or all current sources). Relative timing
on the card is marked as counting from approval, and the save after approval
resolves it then. An explicit `confirmation_handler` shows that card for direct
`Agent.create_routine`/`update_routine` calls; typed Python callers without that
callback remain the authorizing owner. CLI create/update supplies this callback.
Approval cannot grant missing connector permission.

Native approval documents contain the exact execution `arguments`, catalog-backed
`target`, and bounded `preview` review facts. The data domain reuses its existing
preflight preview; rendering performs no I/O. Execution arguments and intent digests
remain separate from review labels and samples. The runtime still approves and
rechecks one exact plan before reserving an effect. A positive count alone does not
prove the selected business entity; there is no second target authorization record.

`run_immediately` is optional and false by default; it adds one occurrence at
creation for an interval or calendar schedule. An update rejects it; run-now
covers an existing routine. Both use the existing owner and supervisor.

The source permission editor authors one exact table scope through existing
preview/apply APIs. Catalog-backed column/key choices are presentation, not a
second validator or proof of live database readiness. Apply confirms the complete
before/after state, including required read additions; it performs no source write.

Receipt list, inspect and human recovery controls call the existing Agent APIs.
Recovery never calls the model or an external executor. The original observation
and separate immutable resolution stay owned by SQLite.

## Demo agent

`daita demo` is an ordinary client of the public API: it lists, creates, opens,
attaches and deletes through the host (or in-process with `--no-host`) like
`create`, `attach` and `delete`. `sample_data.py` builds the sample SQLite
database from a fixed seed and calendar with the standard library only, into
`<state root>/demo/` with an atomic replace. The demo agent's id is recorded
beside it in `agent.json`; an agent named `demo` whose id does not match is
never reused, reset or deleted. `--reset` deletes the recorded agent and the
data, then builds both again.

## Outside agents' commands

`daita tables`, `describe` and `query` are for programs in other harnesses, which run
them many times, so a command must add little to the query's own time. `cli.py` hands
them to `outside.py` before the rest of the package loads; `outside.py` uses the
standard library until it has to start the host. The package root loads its public
names on first use for the same reason.

The host serves them on `run/tool.sock` (`host/outside.py`). One server listens on both
sockets, and a connection gets the full API only when it arrived on `host.sock`. Commands
from one folder run in order, others at once. A program that goes away cancels its command, and an
agent with a command in progress is not closed or reopened.

A folder has one conversation, whose ID is made from the folder's path
(`outside_conversation`), so nothing has to remember it and the folder finds its
scratchpad again after a restart. `data_query` keeps its `save_as` and
`source=scratchpad` here: a saved table is working data, so no source changes, and one
folder cannot read another's or a chat's tables. A save and a scratchpad query run with
every source the command may see in scope, a plain query with its own only.

`EmbeddedAgent.outside_read` starts one unattended run with `StandInModel`. It gathers
no context, memory or history, so none of that can hold a command back; the request
carries the source's classification and the results', and the stand-in refuses to go on
above internal sensitivity. Several statements or tables become several calls in one
step, each with its own result. Names replace source and table IDs as they do for a
model. A description also carries the current semantic annotations on that table
(`with_meanings`), which Daita's own model gets from its context; those above internal
sensitivity, out of date or in conflict are only counted.

## Host status

The TUI and the CLI are clients of the Daita host. The TUI status bar shows the
real host state (`● host`, `◌ reconnecting`, `○ host stopped`) from the host
status route and `agent_state` events, never a static indicator; `/status`
prints the connection as a `Host` line with the same guidance. `daita host
status` reports whether the host runs, its pid, version, socket and log path,
the agents it holds and how many clients watch them, each agent whose
background work is stopped with its failure codes, and whether the login
service serves this state root or another one. `daita host restart` drains and
restarts the host; `daita host list` lists every `daita host serve` process of
the user from the process table, including hosts of other versions and hosts
whose state root was deleted.

Every 15 seconds the host's sweep reopens agents whose job or routine supervisor
gave up (`AgentRegistry.recover`; the rules are in
[`STORAGE_CONTRACT.md`](../STORAGE_CONTRACT.md)), closes idle agents, and
notifies about new work. Each reopen is its own task, so a slow one delays no
other agent. An agent that could not reopen stays in the sweep and in
`daita host status`, and keeps an auto-started host from exiting as idle.

A client that opens an agent, or asks it something, from another folder moves it
there without closing it (`Agent.use_workspace`), so nothing in progress is cut
off. Every run keeps the folder it started in: a chat run the folder it was asked
from, a job or routine run the agent's folder at that moment. Chats from two
folders can therefore run at once, each in its own. `SessionFolders`
(`adapters/session_folders.py`) holds the open folders and closes one when its
last run ends. An agent the host opened by itself has no folder until a client
brings one, and the runs that started before then cannot write to a path.

Changing the model does not close the agent either. Every run, with its sub-runs,
keeps the model it started with, and the next run uses the new one. `SessionModels`
(`hosting/session_models.py`) holds the open models. When a model's last run ends it
closes that model and deletes a login that was replaced or disconnected meanwhile.

An agent opened without a working model, or with its own configuration, does close
and reopen to use a newly saved model, which cuts off its runs. So the host does it
only while the agent is idle: no chat run, open question, job run or routine run in
progress. Jobs and routines that only wait do not count. A model saved meanwhile
applies at the first sweep that finds the agent idle
(`AgentRegistry.reopen_changed`).

A client replaces a host only when the host is the same or an older version.
A client older than the host leaves it running and reports that Daita was
updated (`○ Daita updated: reopen` in the TUI), so a window left open across
an upgrade cannot stop the newer host. A host exits on its own when its socket
is removed or replaced (its state root was deleted or another host took over),
and an auto-started host's idle exit is held only by a login service for its
own state root. The login service runs the managed `daita` launcher when the
managed installation installed it, so it follows upgrades. Agent commands go
through the host; `daita --no-host <command>` opens the agent in-process for
one command and fails with `HostActiveError` when the host holds it. `daita`
and `daita chat` always use the host.
