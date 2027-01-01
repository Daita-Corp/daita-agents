![Daita data operations agent](assets/banner.png)

# Daita

**An autonomous data operations agent that learns your data systems.**

Data systems are more than tables. Daita maps their structure, learns the
business meaning you give it, and turns individual investigations into durable
jobs and recurring checks. It answers from current evidence and carries out
admitted actions. The goal is fully autonomous data operations within the
access, budgets, and actions you authorize.

## What Daita can do

- **Connect your data.** Attach PostgreSQL, MySQL, MariaDB and SQLite databases,
  folders of CSV, TSV, JSON, NDJSON and Parquet files, web APIs, and remote MCP
  tools. You can also ask Daita to connect a database or API, and approve it.
- **Understand it.** Search tables, files and columns, follow relationships, and
  spot look-alike or outdated tables. Daita watches for schema changes and keeps
  its catalog current.
- **Answer across systems.** Query live sources and join databases, files and
  API data in one answer. Read a public web page or API you name.
- **Analyze and chart.** Run Python with pandas, SciPy, DuckDB and Matplotlib in
  an isolated workspace (macOS on Apple silicon).
- **Work in the background.** Hand long work to jobs that plan, split it across
  sub-runs and ask when they need you, or schedule routines in plain words. The
  Daita host runs them while your terminal is closed.
- **Produce files.** Create reports, charts, and CSV or XLSX exports with a record
  of where the data came from. Search and read local files, and edit them with
  your approval.
- **Learn your business.** Daita remembers the definitions, preferences and
  corrections you state in chat and shows you each one. Teach procedures with
  `/learn`; anything you did not say yourself waits for your approval.
- **Take controlled action.** Insert, update and delete rows in PostgreSQL,
  MySQL and SQLite tables you allow, create tables in a SQLite file, and call the
  MCP actions you admit. You approve each one, and a receipt records what
  happened.

Daita works with OpenAI, Anthropic, Gemini, Grok,
[Ollama](docs/OLLAMA.md) on your own computer or in its cloud,
[Amazon Bedrock](docs/AMAZON_BEDROCK.md) through your own AWS account,
[OpenRouter](docs/OPENROUTER.md), [Fireworks](docs/FIREWORKS.md), endpoints
compatible with OpenAI's API, and
[supported model subscriptions](docs/SUBSCRIPTION_MODEL_SOURCES.md).

## Quick start

On supported macOS and Linux systems, install Daita with:

```bash
curl -fsSL https://daita-tech.io/install.sh | bash
```

The installer supplies its own Python runtime and starts onboarding when run
in a terminal. Run `daita` in a new terminal to return later.

With pipx instead:

```bash
pipx install daita-agents
daita
daita host install
```

`daita` starts the background Daita host on demand. `daita host install` keeps
it running after you close the terminal and after login, so scheduled work and
approvals continue; `daita host status` shows it, `daita host restart` restarts
it after an upgrade, and `daita host list` shows every Daita host you run.

No database handy? `daita demo` builds a small fictional business database on
your machine (customers, accounts, orders, invoices, payments and support
tickets, a few years of history) and sets up a separate `demo` agent that reads
it. It changes none of your agents or sources, prints questions to try, and
`daita demo --reset` starts it over. You still choose a model the first time
you open it.

The first launch guides you through creating an agent, configuring a model, and
optionally attaching a data source for reading. The launch directory becomes
the default local working directory of the session folder source, which also
accepts explicit local paths. You can attach other folders as sources.

Try asking:

```text
How do our customers, orders, and payments tables relate?
Profile the orders and payments tables without changing them.
Compare paid revenue by region across our admitted sources.
Every Monday, summarize last week's revenue and send me the result.
```

Tell Daita a definition or preference and it remembers it, or use
`/learn <material>` to teach it on purpose. `/work` lists routines and jobs,
`/artifacts` the files Daita created and `/sources` your connected data;
`@` narrows a question to one source. Type `/help` for the full command list.

The terminal app has four tabs: Chat, Sources, Work, and Artifacts. Click one or
press `Ctrl+1` through `Ctrl+4`; each of those commands opens its tab. Work lists
everything long-running: what needs you, what is running, what comes up, what
finished and what is paused. Enter on a row opens that one source, routine, job
or file, and `Esc` returns to the tab. `F1` shows all the controls.

When a routine or job needs your approval, its card waits until you stop typing
and your message box is empty; `F2` answers it sooner.

## Authority stays explicit

Database connections start with read access only. Daita sends reads straight
to the source after one read policy checks the SQL and the tables it names
against current scope and permissions. The catalog advises and never grants or
denies a read. Source content, remote output, memory, and skills are untrusted
input. Saved knowledge helps interpret data; it cannot grant access or override
what the source reports.

External effects require exact permissions and a person's approval at the time,
in scheduled and background runs too. Native writes use a preview from the current run and transactional
checks. Daita records effect receipts and never silently repeats an action that may
already have gone through.

See [relational writes](docs/RELATIONAL_WRITES.md),
[remote MCP connectivity](docs/MCP_CONNECTIVITY.md), and
[action receipts and recovery](docs/EFFECT_RECEIPTS.md) for the exact limits.

## Guides

| Topic                                      | Guide                                                           |
| ------------------------------------------ | --------------------------------------------------------------- |
| Local file access and edits                | [Local computer files](docs/LOCAL_WORKSPACES.md)                |
| Pulling data from web APIs                 | [HTTP API sources](docs/HTTP_API_SOURCES.md)                    |
| Supabase, Neon and other hosted PostgreSQL | [PostgreSQL sources](docs/POSTGRESQL_SOURCES.md)                |
| MySQL, MariaDB, Aurora MySQL, PlanetScale  | [MySQL sources](docs/MYSQL_SOURCES.md)                          |
| Python, DuckDB and charts                  | [Local Python analysis](docs/LOCAL_PYTHON_EXECUTION.md)         |
| Reports, exports, and provenance           | [Artifacts](docs/ARTIFACTS.md)                                  |
| Source scope and retained context          | [Context and scope](docs/CONTEXT_AND_SCOPE.md)                  |
| Scheduled work, outcomes, and hosting      | [Scheduled routines](docs/SCHEDULED_ROUTINES.md)                |
| Background jobs that plan and delegate     | [Background jobs](docs/DURABLE_JOBS.md)                         |
| Learning, business meaning, and procedures | [Learning and semantics](docs/LEARNING_AND_SEMANTICS.md)        |
| Model setup and subscriptions              | [Model sources](docs/SUBSCRIPTION_MODEL_SOURCES.md)             |
| Claude Code, Codex and other agents        | [Use Daita from another agent](docs/OTHER_AGENTS.md)            |
| Python API walkthroughs                    | [Offline examples](examples/README.md)                          |
| Architecture and development               | [Repository guide](AGENTS.md) · [Contributing](CONTRIBUTING.md) |
| Private vulnerability reporting            | [Security policy](SECURITY.md)                                  |

## Upgrade or uninstall

Run the Quick start command again to upgrade a managed installation. To remove
it, run `daita host stop` first, then:

```bash
curl -fsSL https://daita-tech.io/install.sh | bash -s -- --uninstall
```

Agent state under `~/.daita` is separate from the installation. Existing pipx
installations still use pipx for upgrades and removal. Daita 0.19.0 and earlier
belong to a different framework family and cannot be migrated into 1.x; preserve
that state before upgrading. See [local state compatibility](docs/LOCAL_STATE_UPGRADES.md).

## License

[MIT](LICENSE)
