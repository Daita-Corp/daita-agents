# Relational writes

Daita starts with read access. You can separately allow it to insert, update or
delete rows in named PostgreSQL, MySQL or SQLite tables. The agent writes one SQL
statement with `data_write`; Daita previews it, a person approves it, and Daita
applies it once with a receipt. In a SQLite file it can also
[create and change tables](#create-and-change-tables). PostgreSQL, MySQL (including MariaDB) and SQLite are
the source types that can be written: files and folders cannot. Most of this page
describes PostgreSQL; [MySQL and MariaDB](#mysql-and-mariadb) and [SQLite](#sqlite)
list how they differ.

For release evaluation with real model generation and a disposable PostgreSQL
database, see the [live model acceptance suite](../tests/live/data/test_model_write_acceptance.py).
Real-server behaviour with a scripted model is in
[the source-first write suite](../tests/live/data/test_source_first_writes.py).

## What a write can be

One statement on one target table:

- `INSERT` with a column list, from `VALUES` or a `SELECT`, including
  `ON CONFLICT (columns) DO UPDATE` and `DO NOTHING`;
- `UPDATE`, including `UPDATE ... FROM`;
- `DELETE`, including `DELETE ... USING`.

A batch upsert is `INSERT ... VALUES ... ON CONFLICT` with bound parameters, at
most 1,000 rows and 64 KiB of SQL and parameters. Parameters are `$1, $2, ...`.

The server receives the statement exactly as written, apart from a trailing `;` and
the `RETURNING` Daita adds to see what it touched. Because Daita adds its own, a
statement cannot have a `RETURNING`; read a generated value with `data_query` after
the write.

## How a write is judged

Four rules decide everything, and they replace lists of risky statement shapes:

1. **Run what was checked.** Daita never rewrites the statement.
2. **Ask the source, don't guess.** Before anything runs, PostgreSQL reports what the
   exact text targets (`EXPLAIN`). The parser only gives early, friendly errors and
   builds the preview.
3. **Verify the effect.** The preview is a claim. Before committing, Daita compares the
   rows the statement touched with the rows on the card, and rolls back if they differ.
4. **Refuse by principle, not by shape.** There are only six refusals:

| Refusal | Examples |
| --- | --- |
| It doesn't parse | SQL that fails to parse never runs |
| Not exactly one write on one table with permission for that operation and those columns | DDL, `TRUNCATE`, `COPY`, `MERGE`, two statements, a data-modifying CTE, `SELECT INTO`, a locking clause, `INSERT` with no column list, a table with no write scope, a view, a table that fails the [eligibility checks](#table-eligibility) |
| A read outside the run's scope, or a function the [function rule](architecture/data-and-files.md) refuses | A table outside the run, `pg_read_file` |
| Too large | Over 64 KiB, 1,000 `VALUES` rows or the scope's `max_rows` |
| The source can't preview it | One error, `write_preview_failed`, carrying PostgreSQL's own message: `LIMIT` on a `DELETE`, `DEFAULT` in `VALUES`, a misspelled column, a `RETURNING` |
| The rows touched don't match the card | `write_state_changed` before the statement runs, `write_affected_rows_mismatch` after it |

Anything else that looks risky is a warning on the card: no `WHERE` or `WHERE true`,
time or randomness, a row that matches twice with different new values, triggers and
cascading foreign keys. A statement that changes no rows has nothing to approve.

## Safety model

All of these must permit a write:

1. **PostgreSQL privileges:** the attached role must hold the native privileges.
2. **Daita write scope:** a person enabled that table, operation and those columns.
   Delete is enabled per table and never implied.
3. **Live checks:** the table and role pass Daita's non-mutating checks.
4. **Approval:** a person approves every write, one call at a time, except those they
   allowed a conversation or a routine to make (see
   [Writes without asking](#writes-without-asking)). Daita builds the preview itself.

The model cannot enable permissions, grant privileges or approve its own write.
The catalog is not involved: a table with no catalog entry can be enabled and
written, and a stale or failing catalog never blocks a write.

## Before enabling writes

### Verify recovery first

For any non-disposable database, verify backups and point-in-time recovery first.
Daita receipts are execution evidence. They are not a backup, a write-ahead log, a
replay system or a substitute for a tested restore.

### Use a dedicated least-privileged role

Create and manage the role outside Daita. Do not attach an administrator, owner,
superuser, `BYPASSRLS`, role-creation, database-creation or replication credential.

```sql
CREATE ROLE daita_writer LOGIN
    NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS;

GRANT CONNECT ON DATABASE application_db TO daita_writer;
GRANT USAGE ON SCHEMA support TO daita_writer;
GRANT SELECT ON TABLE support.tickets TO daita_writer;
GRANT UPDATE (priority) ON TABLE support.tickets TO daita_writer;
```

The role needs `SELECT` because Daita previews and rechecks the rows. PostgreSQL
privileges stay effective if Daita permissions are removed, so manage both.

Never place a password or password-bearing URL in a prompt, source name, shell
history, log or test output.

### Table eligibility

Daita refuses views, partitioned and inherited tables, tables with row-level
security or custom rewrite rules, and powerful roles or roles missing the needed
privileges. Triggers and cascading foreign keys are allowed: the card names them
and says their effects are not previewed. A table with a primary key or a unique
not-null key is checked more closely than one without.

## Enable writes

Attaching a PostgreSQL source grants no write permission. Open `/source permissions`,
choose the source and the maximum rows per call, select **Edit table write access**
and a table, then the operations and columns. Selecting no operation removes that
table's access. The picker lists cataloged tables; the Python API takes any table by
name and reads it live:

```python
preview = await agent.preview_source_permissions(
    source_id=source_id,
    read_mode="all",
    read_resource_ids=(),
    relational_write_scopes={"public.companies": {
        "allowed_operations": ("insert", "update"),
        "allowed_insert_columns": ("domain", "name", "evidence_url"),
        "allowed_update_columns": ("name", "evidence_url"),
        "max_rows": 100,
    }},
)
# Inspect the before/after state and confirmation before applying it.
await agent.apply_source_permissions(
    source_id=source_id,
    confirmation_fingerprint=preview.confirmation_fingerprint,
)
readiness = await agent.relational_write_readiness(source_id, "public.companies")
```

Review the **before/after** document, then **Apply**. Apply executes no write. Enabling
writes can add the read access preview needs. Editing one table keeps the others; a
replacement source connection clears write scopes.

Readiness can be checked without changing anything:

```bash
daita relational-write-readiness AGENT SOURCE_ID public.companies
```

## Preview and approval

`mode=apply` is the default: Daita builds the preview, shows it on the approval card
and writes once. `mode=preview` shows the same facts and changes nothing.

Preview first asks PostgreSQL what the statement targets. Planning a write takes a brief
`ROW EXCLUSIVE` table lock, even in a read-only transaction, so Daita releases it at
once. Behind a schema change or `LOCK TABLE`, preview can hit its lock timeout and
refuse with `write_lock_timeout`; nothing has changed.

It then derives a `SELECT` from the statement and runs it in a read-only transaction,
so no trigger fires and no row lock is taken:

- `UPDATE` and `DELETE`: the target rows, counted once each, with new values for
  `UPDATE`;
- `INSERT`: the incoming rows;
- `ON CONFLICT`: rows that would insert, update or do nothing, by the conflict columns.

Above the scope's `max_rows`, preview refuses. A statement that changes nothing cannot
be applied.

The card shows the exact SQL, the counts, up to five sample rows, the columns changed,
its warnings and how far Daita can verify. Each updated row in the sample, including
one an upsert updates, is named by its `key`: a primary key or unique not-null key, with
its values before the write. A key with a column named like a credential (`token`,
`secret`) is not shown. When a table has no key Daita can show, the card says it cannot
tell you which rows are updated; the write can still be approved.

| Verification | Meaning | When |
| --- | --- | --- |
| `rows` | The touched rows are compared before commit | A `DELETE`; or a table with a primary key or unique not-null key the statement does not assign and, for an `INSERT`, lists |
| `count` | Only the number of rows, and how many were inserted or updated, is compared | Everything else: a table with no such key, an update of every key, a generated key |

Verify the source, table and SQL before **Approve once**. Denying performs no write.
The card can also offer **always allow** (see
[Writes without asking](#writes-without-asking)).
Approval is bound to that SQL, parameters, table structure, row identity and count, and
cannot be reused. New row values join that binding only when the statement is free of
time, randomness and functions whose result can change. Otherwise the sample shows new
values as `(computed when written)`, and the card says so.

## What happens after approval

Daita opens one write transaction with a lock timeout, re-reads the table's structure,
asks PostgreSQL again what the statement targets, locks existing target rows with
`FOR UPDATE`, and re-runs the derived `SELECT`. Any change refuses with
`write_state_changed`, including a concurrent change that keeps the same number of rows.

Otherwise it runs the statement once and compares what PostgreSQL returned with the
locked rows; a difference rolls back with `write_affected_rows_mismatch`. So a wrong
preview fails safe, and a table can refuse some writes: a trigger that skips a row or
changes its key fails verification, though one that only stamps another column does not.
A statement that picks rows at random can pass approval and then fail here; that is safe,
and the card warns first.

An immutable local receipt is reserved before dispatch and records the run and call
identity, fingerprints, expected count, outcome and affected count when known. A write
is never retried or replayed. Receipts from before `data_write`, kinds `data.update_rows`
and `data.upsert_rows`, still decode, list and resolve.

## Outcomes and failures

- **`committed`**: PostgreSQL acknowledged the commit and the touched rows matched as
  far as the card said they would be checked.
- **Refused before commit**: drift, constraint violations, permission changes or
  timeouts. Nothing was applied. Correct the issue and ask again; a new call shows a new
  preview.
- **`write_not_committed`**: the write did not happen. After a connection lost during a
  commit, Daita asks PostgreSQL what became of it, so this can be an answer rather than
  a guess. The same write may be made again.
- **`write_outcome_unknown`**: a commit was attempted and its result is unknown. This
  does not mean zero rows changed.

When an outcome is unknown, only that table is affected. The agent reads the rows and
compares them with the intended result. If the write is missing it may propose it again,
on a card that says the earlier one may already have gone through, even under "always
allow". Approving it settles the earlier receipt. You can also settle it yourself with
the [recovery controls](EFFECT_RECEIPTS.md), which perform no action.

## MySQL and MariaDB

The same rules, approval and receipts apply. MySQL has no `RETURNING` and no
row versions to compare, so Daita works from what MySQL does report:

| Difference | How Daita handles it |
| --- | --- |
| No `RETURNING` | The locked read before the statement predicts the count, and `ROW_COUNT()` must equal it. Verification is always `count` |
| `ON DUPLICATE KEY UPDATE` counts 1 per insert, 2 per changed row, and 0 (or 1 with `FOUND_ROWS`) per unchanged row | Daita connects with `FOUND_ROWS` and predicts each row's share from the locked read. Rows that change nothing count as skipped |
| `ON DUPLICATE KEY UPDATE` matches any unique key, not the columns you name | Every unique key must be listed in full, or never collide (`AUTO_INCREMENT`, or nullable with a `NULL` default). An incoming row matching two different rows is refused at preview. After the statement, the rows are read again: each incoming row must land on exactly one row |
| `autocommit` | Off for writes: one explicit `START TRANSACTION READ WRITE`, one statement, then `COMMIT` or rollback |
| Gap and next-key locks under REPEATABLE READ | Apply locks the target rows with `FOR UPDATE` and every other row it reads with `LOCK IN SHARE MODE`, so nothing it read can change before commit. The wait is bounded by `innodb_lock_wait_timeout`; a timeout refuses with `write_lock_timeout` |
| An implicit commit (DDL, `LOCK TABLES` and others) | Refused: only `INSERT`, `UPDATE` and `DELETE` are writes |
| Preview without locks or triggers | The derived `SELECT` runs in a read-only consistent snapshot |
| Triggers and foreign keys the account cannot see | The card warns that unseen triggers may fire and unseen cascades may follow |

These forms are refused because the preview could not be exact: `REPLACE`,
`INSERT IGNORE`, `RETURNING` (MariaDB has it), multi-table `UPDATE` and
`DELETE`, `ORDER BY` or `LIMIT` on a write, `WITH` before an `UPDATE` or
`DELETE`, assigning a column twice or reading a column assigned earlier in the
same `SET` (MySQL assigns left to right), an upsert from a `SELECT`, and tables
that are not InnoDB (`write_relation_not_transactional`). Parameters are `?`,
bound in the order they appear. A server that rejects the commit means nothing
was applied; a connection lost during commit leaves the outcome unknown.

Count verification cannot see a trigger that moves a row to a different key
while keeping the count, which PostgreSQL's row comparison catches.

## SQLite

The same rules, approval and receipts apply to a SQLite file you attach. Its tables are
named `main.<table>`, and parameters are `?`. Attaching a file still grants no write to
its tables: enable each one in `/source permissions`. A table the agent creates with your
approval needs no separate step.

| Difference | How Daita handles it |
| --- | --- |
| No server and no login | The file's own permissions are the limit. The table's write permission is what a person controls |
| Preview | Daita runs the exact statement in a transaction and rolls it back, so the card shows what SQLite did. This takes the file's write lock for a moment |
| Verification | Always `rows`: apply runs the statement again and commits only if it touched the same rows with the same values. Values that use the time or randomness are shown as computed when written, and only the rows are compared |
| Triggers and cascades | They run in the preview too. The card names each trigger and the table it writes, and each table a foreign key cascades into, but not how many of their rows change |
| Foreign keys | Enforced during a write, even if other programs using the file leave them off |
| Another program using the file | Daita waits up to 5 seconds, then refuses with `write_lock_timeout` and writes nothing |
| A commit SQLite refuses | Rolled back and reported as not applied. If the rollback fails too, the outcome is unknown |

`WITH`, `UNION`, `UPDATE ... FROM` and an upsert from a `SELECT` all work. Refused:
other schema changes than the four below, `REPLACE` and `INSERT OR ...` (use `ON CONFLICT`), a table declared
`ON CONFLICT REPLACE`, views, virtual tables, a file in WAL mode
(`source_wal_not_supported`), a file inside an agent's own folder, and a write that
touches the same row twice.

### Create and change tables

Four schema statements work on a SQLite source, one per call. Each always asks: "always
allow" and a routine's permissions never cover them.

| Statement | Needs | After you approve |
| --- | --- | --- |
| `CREATE TABLE` | Permission to read the whole source | The agent may insert, update and delete rows in the new table, up to 1,000 per write. Each write asks as usual |
| `ALTER TABLE ... ADD COLUMN` | Write permission on the table | The new column joins the inserts and updates the table already allows. An earlier "always allow" for the table ends |
| `CREATE INDEX` | Write permission on the table | Permission stays as it was |
| `DROP TABLE` | Write permission that includes delete | The table's permission is removed, with every "always allow" for it in chats and routines |

The card shows the statement and the resulting columns. For a drop it shows how many
rows are lost, which the table's row limit does not cap, and the tables a foreign key
cascades into. Daita runs the statement in a transaction for the card and rolls it back,
then runs it again after approval, only if the table is still as shown. For a drop that
includes the number of rows, not their values.

- `CREATE TABLE` on a name that exists is refused, with or without `IF NOT EXISTS`, so
  approving it can never open a table that was already in the file.
- A table created again under an old name starts fresh: earlier permission and "always
  allow" for that name end first.
- A drop ends the table's permission just before it commits, so an interruption can't
  leave permission behind for a later table of that name. If the drop then fails, the
  table is still there and you set its permission again in `/source permissions`.
- If a table is created or changed but its permission could not be saved, the result says
  so. Set it in `/source permissions`.
- A statement has 5 seconds. An index on a table with millions of rows can need longer;
  it is refused and nothing changes.

Refused: renames, `DROP COLUMN`, `DROP INDEX`, views, triggers, virtual and temporary
tables, `CREATE TABLE ... AS SELECT` (create the table, then `INSERT ... SELECT`), and
more than one change in a statement. `WITHOUT ROWID`, `VIRTUAL` generated columns and
`ON CONFLICT` clauses in a `CREATE TABLE` do not parse yet, so they are refused too.

## Disable write access

Use `/source permissions`, **Edit table write access**, choose the table and select no
operation, then review and apply. This does not revoke PostgreSQL grants. For an
incident, remove the Daita scope first, then revoke or rotate the credential externally.
Detaching the source removes its scopes and credential, not database grants.

## Routines and jobs

A job, its sub-runs and a routine's run ask for approval as a chat does, and their
clock stops while the card is open. A job card nobody answers for a day holds the job as
Needs you; a routine write that is denied or unanswered within 10 minutes writes
nothing and fails the occurrence. A routine's sub-run cannot ask: a write that needs a
card is refused at once with `approval_unavailable`, and the routine's run can ask for
it.

## Writes without asking

Press `a` (**always allow**) on a write's card in a chat or a job. It approves that
write, and from then on the conversation, the jobs it starts and their sub-runs make
the same kind of write to that table without a card. Cards already waiting in that
conversation go through too if it covers them. The card says exactly what it
would allow. An upsert needs both insert and update. Prefer upserts: if a job repeats
a plain insert, the rows are added twice and no card stops it.

- **Everything else still asks:** another table or operation, and another conversation.
- **It ends** when you revoke it, when the table's write permission changes, and when
  you clear conversations; a job still running then asks again.
- **To see or revoke them,** use `/permissions` in the chat,
  `daita conversations permissions <agent> <conversation-id>` and
  `daita conversations revoke <agent> <conversation-id> <permission-id>`, or
  `Agent.conversation_permissions` and `Agent.revoke_conversation_permission` in
  Python. Revoking also stops a write that has not started.
- **Only you can give one.** The agent cannot, whatever it is told in the chat.

A routine uses only [its own permissions](SCHEDULED_ROUTINES.md#writes-without-asking),
never a conversation's.

A write allowed either way skips
only the card: the checks above, the preview, the row limit, the comparison before
commit and the receipt all still apply. A write whose foreign keys cascade into another
table always asks. In PostgreSQL that means a delete with `ON DELETE CASCADE`,
`SET NULL` or `SET DEFAULT`, or an update or upsert that changes a referenced key
column with the same rule for `ON UPDATE`. Triggers do not make it ask, nor do
cascades the MySQL account cannot see; the preview names what it can.

The full request's classification must fit the source's: higher-classified context
cannot be stored in a lower-classified source merely because columns are writable.
