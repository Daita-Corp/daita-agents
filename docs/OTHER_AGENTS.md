# Use Daita from another agent

Any coding agent that can run shell commands can read your data through Daita:
Claude Code, Codex, OpenCode, Gemini CLI and others. The agent does the thinking
with its own model. Daita finds the tables, checks and runs each read, and keeps
the database passwords. Daita needs no model of its own for this.

```bash
daita tables invoice email          # find tables by name or column
daita describe Shop orders          # columns, keys, links and look-alikes
daita query Shop < report.sql       # read-only SQL from standard input
```

These commands never change your data. To do that, use Daita itself.

## Set it up

1. Create a Daita agent and attach a source. Run `daita` and follow the setup, or:

   ```bash
   daita create shop
   daita attach shop sqlite ./shop.db --source-name Shop
   ```

2. Copy [`skills/daita/SKILL.md`](../skills/daita/SKILL.md) into a skills folder your
   agent reads. The file is the same for every agent:

   | Agent | Folder for one project | Folder for all projects |
   | --- | --- | --- |
   | Codex, OpenCode, Gemini CLI | `.agents/skills/daita/` | `~/.agents/skills/daita/` |
   | Claude Code | `.claude/skills/daita/` | `~/.claude/skills/daita/` |

   An agent without skills can use the same text in its instructions file, such as
   `AGENTS.md`.

3. If your agent runs commands in a sandbox, allow it to use this one Unix socket:
   `~/.daita/run/tool.sock`. Start Daita once outside the sandbox (`daita host start`),
   because a sandboxed agent may not be able to start it.

Then ask your agent a question about your data.

## The commands

| Command | What it does |
| --- | --- |
| `daita tables [WORD ...]` | Finds tables; without words, lists them all |
| `daita describe SOURCE TABLE ...` | Shows columns, keys, links (also to your other databases), look-alikes, and what you told Daita the table and its columns mean |
| `daita query SOURCE` | Runs read-only SQL from standard input. Statements separated by semicolons each get their own result |

- A result shows at most 100 rows and says when there are more. `daita query SOURCE --csv
  FILE` writes every row of one statement to a file, within Daita's export limits.
- `daita query SOURCE --save TABLE` keeps every row of one statement as a working table;
  see [Join databases](#join-databases).
- One command takes at most 16 statements or tables. A statement may run for 60 seconds.
- `--json` prints the full result for a script. With several Daita agents, add
  `--agent NAME`.
- The exit code is 0 when everything worked, 1 when something was refused or failed, and 2
  for a wrong command line.

### Join databases

One query reads one source. To join several, your agent saves a result from each and
queries them together as `scratchpad`, in DuckDB SQL:

```bash
daita query Shop --save orders < orders.sql
daita query Warehouse --save shipments < shipments.sql
daita query scratchpad < join.sql
```

`SELECT * FROM scratch_tables` lists the saved tables and when their data was read. Each
save and each scratchpad query takes a second or two.

- Each folder has its own scratchpad, kept by the folder's path. A moved or renamed folder
  starts an empty one.
- One saved table holds at most 50,000 rows or 32 MiB, and one scratchpad 256 MiB.
- Saved tables are copies for working with, not for keeping. Daita deletes a scratchpad
  after 7 days without a command from its folder, or when you clear the conversation
  history. Use `--csv` for anything to keep.

Each folder has one conversation in Daita, so its commands run in order. Commands from
different folders run at the same time. The conversations appear in Daita's history, with
every query that ran.

The agent gets the tables, the catalog's facts about them and your notes on them. It does
not get Daita's general memory, skills, chats or jobs, the tables saved in them, or
Daita's Python. It can use its own tools on a file written with `--csv`.

## What leaves your computer

Results and your notes on tables go to your agent, and so to **its** model provider, not
to the one you chose in Daita. Every database, folder and API you attach counts as internal, which may be sent.
Daita withholds data from a custom source type that marks its data confidential or
restricted, and any note marked that way; `daita describe` then says how many notes it left
out.

Keep database passwords in Daita only. With a password in `.env`, an agent can go around
every check above.

The commands use their own socket, which has no way to approve anything, connect a source
or change your data. Daita's other commands use a different socket that any program running as you
can reach, so only your agent's sandbox keeps it away from those.
