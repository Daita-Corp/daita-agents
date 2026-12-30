# External-effect evidence and recovery

An external action can succeed even if its response never reaches Daita. Daita
records a durable receipt before dispatching a native PostgreSQL change or an
admitted MCP action so an uncertain result can be investigated without
silently repeating it. The receipt binds the exact capability, run, call, and
normalized operation. A repeated operation in the same run or occurrence is
not dispatched again, unless the earlier one is known not to have been applied or
a person approved repeating it.

Saving a file to your own computer (`file_write` with a path, `file_edit`) is
not one of these effects. It asks with a card, except a new file in Downloads or
a saved export folder, and is recorded after the write by a delivery receipt:
where the file went, its hash, and whether its outcome is uncertain. An
uncertain save is reported to the run and holds back nothing; open the folder to
see what happened.

A write or MCP action that matches a permission of its routine, or of the
conversation it works for, runs without a card; its receipt names that permission (`capability_grant_digest`, and
`approved_in_advance` in `daita effects`). A person approves every other effect
at the time, in a chat, a job, one of its sub-runs or a routine's run. The result the
agent sees says which (`approved_by_person`). Approve, and the receipt is reserved and the action
dispatched once; deny, and nothing is written: a chat or job run continues with
the refusal, and a routine run ends and its occurrence fails. A card nobody
answers ends the run: after a day the job shows as *Needs you*, and after 10
minutes the routine occurrence fails. A run nobody can answer for refuses the effect at once
with `approval_unavailable` and opens no card: a one-shot run (`daita run`, or
`Agent.run` without an approval handler) or a routine's sub-run continues with the
refusal; a job run with no approval handler ends and the job shows as *Needs
you*; a routine run with no approval handler ends as failed. After a routine
run's denial no other action in that step runs. Repeated failed
occurrences pause the routine.

`SUCCEEDED / ADAPTER_VERIFIED` records native transaction evidence.
`SUCCEEDED / SERVER_REPORTED` means the remote tool invocation returned normally;
it does not independently verify downstream business completion. `NOT_APPLIED`
requires positive evidence of rollback or local non-dispatch. `UNCERTAIN` means
an effect may have happened. A lost response is never proof of failure.

## When an outcome is lost

**PostgreSQL is asked first.** If the connection drops during a commit, Daita
reconnects and asks the server what became of that transaction, for up to 10
seconds. Committed is recorded as `SUCCEEDED`, and rolled back as `NOT_APPLIED`:
the agent is told that nothing changed and it may make the write again under the
ordinary rules. The answer is used only from the same running server, so a restart
or a failover leaves the outcome uncertain.

**Everything else stays uncertain:** MySQL and MariaDB, MCP actions, a SQLite commit
that fails and cannot be rolled back, a PostgreSQL server that cannot be reached, and
a write cut off by a crash. A started receipt left by interruption is recovered as
uncertain when the agent reopens, and this evidence survives conversation clearing.

**It holds back only its own target,** the same table or the same MCP action. Other
work goes on: jobs are not held and routines are not paused, though the routine
occurrence that lost the outcome fails, since Daita cannot say its work was done.
The agent is told which outcomes are unknown and to find out by reading the target
before it makes the write again.

**The next effect on that target asks a person,** even under "always allow". The
card says that an earlier one may already have gone through. Approving it settles
the earlier receipt and dispatches the new action once; denying it leaves both as
they were. Where nobody can answer, the effect is refused at once with
`effect_unresolved`. A receipt from an earlier version, which does not record its
target, asks once for the next effect on any target.

If the outcome cannot be saved (a full disk, for example), the open agent refuses all
further effects; reopen it to recover the reserved receipt.

An agent's effects are dispatched one at a time. Another run's effect can be
approved while one is under way; it then waits its turn and checks again before it
is dispatched, so it is refused if the one before it lost its outcome on the same
target.

You can also settle a receipt yourself, without making another write. The Python
control plane provides bounded inspection and explicit recovery:

```python
from daita import EffectResolutionDecision

pending = await agent.list_effects(unresolved_only=True, limit=20, offset=0)
receipt = await agent.inspect_effect(pending[0].receipt_id)
assert receipt is not None

resolved = await agent.resolve_effect(
    receipt.receipt_id,
    expected_digest=receipt.receipt_digest,
    decision=EffectResolutionDecision.ALLOW_FUTURE_WORK,
    note="I investigated the remote system and accept possible duplication in future authorized work.",
)
```

Recovery requires the agent's foreground approval handler. The review document
shows the original receipt, exact decision, note, evidence references and affected
routine. Denial or a changed digest leaves the receipt untouched. Optional evidence
references must identify exact agent-owned terminal receipts or committed
artifacts; references and the original observation do not become new authority.

`CLOSE_WITHOUT_RETRY` disables a producing routine. `ALLOW_FUTURE_WORK` leaves it
as it is. After either, the next effect on that target follows the ordinary rules.
Both decisions preserve the original uncertain observation. Neither retries the
operation, changes its evidence basis, grants connector access, or proves that the
original action failed or succeeded. Resolution is a human control, unavailable to
model tools and scheduled instructions.

## Operator inspection and recovery

Receipt inspection and recovery use the Python API or headless CLI, not the
interactive TUI.
An operator can use the headless controls to review the original observation,
evidence basis, normalized payload, run/occurrence IDs, digest and any separate
human resolution. No model is called. Denial, cancellation, a stale digest or
unavailable evidence leaves the observation unresolved.

The headless controls use the same Agent APIs:

```bash
daita effects list atlas --unresolved --limit 20 --offset 0
daita effects inspect atlas <receipt-id>
daita effects resolve atlas <receipt-id> \
  --expected-digest <receipt-digest> \
  --decision close_without_retry \
  --note 'Investigated the remote system; close without repeating the operation.'
```

Use `--decision allow_future_work` for the other decision. Optional repeatable
`--evidence <id>` accepts exact agent-owned terminal receipt or artifact references.
There is no `--yes` shortcut: resolution presents the exact document for approval.
These commands go through the background Daita host, so scheduled work keeps
running while you use them.

Uncertainty stays in the original receipt even after recovery. Future authorized
work may still duplicate an action whose original result was lost. Native and MCP
implementation acceptance does not constitute production release approval.
