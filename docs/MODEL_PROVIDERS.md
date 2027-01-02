# Model provider implementation guide

Daita keeps provider discovery declarative while retaining explicit native
protocol adapters. Built-in provider identity, display name, authentication
mode, endpoint behavior, construction binding, request-policy support,
accepted reasoning levels, and unreviewed-profile defaults have one owner:
`src/daita/llm/provider_definitions.py`.

The consumers are deliberately separate:

- `llm/factory.py` resolves configured credentials and builds routes;
- `hosting/configuration.py` admits and persists model selections;
- `tui/` derives provider choices and authentication prompts; and
- `llm/providers/` owns native requests, responses, streaming grammar, and SDK
  or official-client shutdown.

Adding a built-in provider should require one `ProviderDefinition`, its explicit
lazy construction callable, the protocol implementation, and focused tests. Do
not add provider lists or vendor branches to the factory, embedded host, TUI, or
model loop. Unknown provider names already use the custom OpenAI-compatible path
and must supply an HTTP(S) base URL; that path does not confer built-in identity
or privileges.

## Saved connections

An agent keeps one connection per provider: the last model used with it, its
limits, address, reasoning level and login. `/model` lists them, marks the one in
use and switches with one key press; `r` sets a connection's reasoning level. A connection stays until you disconnect it.

```python
await agent.configure_model(provider="anthropic", model="claude-sonnet-5-5", api_key=key)
await agent.configure_model(provider="openai", model="gpt-6.1-terra", api_key=other)

await agent.configure_model(provider="anthropic")  # back again, without a key
await agent.configure_model(provider="openai", model="gpt-6-luna")  # its saved key
await agent.configure_model(provider="openai", api_key=new)  # replace the key
await agent.configure_model(provider="openai", reasoning_effort="high")  # same model

await agent.list_model_connections()  # latest used first
await agent.disconnect_model(provider="openai")  # deletes its key
```

- Without a model, `configure_model` switches to the connection as saved, at another
  reasoning level if you give one. `"default"` leaves the level to the provider.
  Other settings, such as a base URL, need a model.
- Without a key, it uses the saved one, only at the address it was saved for. For
  another address it asks for the key again.
- Every switch makes the usual small check first. If it fails, the current model,
  the connections and their keys stay as they were.
- A switch applies to the next message, even while a job or routine runs. Each run
  finishes on the model it started with, and so do its sub-runs. A job that goes on
  in a new run uses the new model, and one waiting for the old provider's rate limit
  goes on at once.
- A new key replaces the old one, which is deleted after the new one is checked
  and saved. A key that a run in progress still uses, replaced or disconnected, is
  deleted when that run ends or the agent closes. If Daita is killed before then, the
  old key stays in the OS keychain, though the agent no longer uses it.
- An agent opened without a working model, or with its own `config`, `model` or
  other loop settings, uses a newly saved model after it is reopened
  (`Agent.model_reopen_required`). The host does that once the agent is idle.
- For Amazon Bedrock, a call that names a model but no `profile` uses the default
  credential chain and forgets a saved profile.
- The model in use can't be disconnected; switch first.
- `config.json` holds the list in `connections`, in the same form as a route
  candidate. It holds references only: keys stay in the OS keychain, belong to one
  agent, and are all deleted with it. A connection this release can't use, such as
  one to a retired model, isn't listed but is kept with its key.

The host routes are `GET /model/connections` and
`DELETE /model/connections/{provider}`.

## Different models for routines, jobs and sub-runs

One main model does everything until you choose otherwise. Below your connections,
`/model` lists **Routines**, **Jobs** and **Sub-runs**. Open one, choose a connected
provider or connect another, then choose a model. Each can use a different provider, and
all of them can work at once. `/settings` lists the ones you set.

```python
from daita import ModelTask

await agent.configure_model(
    provider="anthropic", model="claude-haiku-5-5", task=ModelTask.SUBRUN
)
agent.task_routes  # the tasks that have their own model
await agent.clear_task_model(task=ModelTask.SUBRUN)
```

- Routines and jobs without their own model use the main one. Sub-runs use the model of
  the job or routine that started them. Changing the main model changes only what has
  no model of its own.
- A task's model is checked before it is saved, and applies to runs that start
  afterwards. A job that goes on in a new run uses the model jobs have then.
- If a task's model fails, its run retries or fails as usual. It never moves to the
  main model, which could change what you pay and which company sees your data.
- Sub-runs on another provider send it the goal, the context and what they read.
- There is one login per provider and address. A new key, entered for any task or the
  main model, replaces it everywhere it is used.
- A provider that a task uses can't be disconnected; choose another model for that task
  first.
- An MCP tool must fit every model in use, so attaching one, or choosing a model, is
  refused when they don't fit.
- If this release can no longer use a saved task model, the agent asks you to replace its
  model settings, as it does for the main model. That task then uses the main model.
- Library users pass `AgentConfig(model_route=..., task_routes={ModelTask.JOB: route})`.

The choices are saved in `config.json` under `task_routes`, each in the same form as
`model_route`. The host routes are `POST /model` with `task` and `POST /model/clear-task`.

## Platform identity

User setup is in [Amazon Bedrock](AMAZON_BEDROCK.md).

`AuthenticationMode.PLATFORM_IDENTITY` routes save no credential: the platform's
own credential chain resolves identity when the client is built, and setup rejects
any key. Amazon Bedrock is the first such route. It needs an endpoint
(`EndpointMode.REQUIRED`) that names its region, for example
`https://bedrock-runtime.us-east-1.amazonaws.com`, and reads AWS credentials from
`~/.aws` (default profile, SSO cache or `credential_process`) or an instance or
container role. The background host receives only `PATH`, so environment
variables such as `AWS_PROFILE` do not reach it.

A platform identity route may still save a credential when its definition sets
`profile_credential`. That hook turns a profile name from setup into a small
versioned document (Bedrock: `{"v": 1, "kind": "aws_profile", "profile": …}`),
saved through the route's ordinary `secret_reference` in an agent-owned keychain
entry, exactly like an API key. The factory resolves it and passes it to the
constructor, which decodes it strictly and fails closed on an unknown version
or kind. The profile reaches botocore as `Session(profile=…)`, never through the
process environment, so agents in one host don't affect each other. The saved
format is unchanged: identity routes simply admit an owned keychain reference
instead of requiring none. A platform that serves other
vendors' models sets `ProviderDefinition.reviewed_model` to map a native model ID
to the reviewed `vendor:model` it runs; that mapping supplies reasoning levels
without a per-platform model list.

## Model discovery

A provider that can list its own models sets
`ProviderDefinition.model_discovery`. `Agent.discover_models(provider=,
base_url=)` (without a base URL, the provider's default endpoint; host route `GET /model/discovery`) returns `DiscoveredModel` rows
for setup only: it never runs during a run, nothing is cached on disk, and rows
are untrusted display data that never grant a profile. Limits are prefilled
from a reviewed model the row maps to, otherwise from models.dev
(`published_limits`, fetched during setup only: 10-second timeout, no
redirects, a 32 MB bound, range-checked values, and any failure returns
nothing). They are shown before saving and saved as ordinary
`profile_limits`; a model neither source knows asks for limits. `Agent.model_access_warning`
(`GET /model/access`) warns before validation when the platform reports no
access agreement. The setup screen offers "Choose from available models" and turns a
typed region into the endpoint through `ProviderDefinition.endpoint_template`.

Bedrock discovery reads `ListFoundationModels` and `ListInferenceProfiles` in
the endpoint's region. It keeps active and legacy streaming models with text in
and text out, drops models that output speech, prefers inference profiles over
bare IDs and keeps a bare ID only when it supports on-demand calls. The
calling identity needs `bedrock:ListFoundationModels` and
`bedrock:ListInferenceProfiles`; `bedrock:GetFoundationModelAvailability` is
optional. AWS reports `AVAILABLE` for some models an account still cannot call,
so the access check only ever warns.

OpenRouter discovery reads the public catalog at `<base URL>/models`, which
needs no key, so setup lists models before asking for one. It keeps entries that
serve chat completions and support tools, which drops batch-only variants, and
lists models with an announced retirement date last. Limits come from the
catalog. Its output limit is often close to the whole context window, and Daita
reserves the output limit out of the input space, so the prefilled value is at
most a third of the window and 128,000 tokens. A row's `reasoning_efforts` holds
the levels the catalog reports for that model, and the picker offers only those.
User setup is in [OpenRouter](OPENROUTER.md).

Fireworks discovery reads the `fireworks-ai` entry of models.dev, because Fireworks'
own list needs an API key and setup lists models before asking for one. It keeps
models that call tools and lists plain models before routers. A `toggle` reasoning
option means thinking can be turned off, which requests spell `none`. A custom base
URL does not change the list. User setup is in [Fireworks](FIREWORKS.md).

Ollama discovery reads the installed models from `/api/tags` and keeps those that
report the `tools` capability. Ollama publishes the largest context window a model
supports but may run a far smaller one, and shortens longer prompts without an
error, so a row has limits only while `/api/ps` reports the model as loaded. Its
OpenAI-compatible endpoint ignores a requested window. `Agent.model_access_warning`
therefore loads the model with no options, as a run would, and warns when the window
is under the 64,000 tokens Ollama recommends for agents; setup then lists again to
prefill the limits, with a quarter of the window for output. A model typed by hand
gets the same check when it is saved. A tag of `cloud` or ending in `-cloud` means
local Ollama forwards the request to its servers, so the check warns about that
without loading anything.

Ollama Cloud (`ollama-cloud`) is a separate provider with an API key, so that a route
under `ollama` means local processing unless the person accepted that warning. Its
discovery needs no key: `/api/tags` names the hosted models and `/api/show` gives each
one's context window and thinking levels, where `false` means thinking can be turned
off and is sent as `reasoning_effort: "none"`. Ollama publishes no output limit, so it
comes from models.dev, and a model missing there asks for its limits. User setup for
both is in [Ollama](OLLAMA.md).

## Reasoning effort

A provider that accepts a reasoning level lists its native values in
`ProviderDefinition.reasoning_efforts`. A reviewed model that accepts fewer gets
its own list in `model_reasoning_efforts`; check each against the live API before
listing it. Claude Code ignores a level its model cannot take, so for that client use
its documentation: a successful call proves nothing. The provider's constructor takes
`reasoning_effort: str | None`. The adapter keeps that value for its lifetime and
adds it to every generation and input-count request; with `None` it sends nothing.
Do not read the level from `ModelRequest`, which would let it change in the
middle of a run.

## Host request capacity

`AgentConfig.host_capacity` is an immutable `HostCapacityLimits` for one open
composition. Defaults are eight executions, three simultaneous provider requests (so two job
sub-runs can call the model at once), one strictly reserved foreground slot in each, two job sub-runs, two PostgreSQL
reads per source and four SQLite state-pressure permits. SQLite source reads and
MCP binding calls remain capacity one. Capacity never grants a capability or
widens a frozen execution scope.

```python
from daita import AgentConfig, HostCapacityLimits

config = AgentConfig(
    host_capacity=HostCapacityLimits(
        execution_capacity=8,
        foreground_execution_reserve=1,
        provider_capacity=4,
        foreground_provider_reserve=1,
        job_parallelism=4,
        postgresql_read_capacity=4,
    ),
)
```

Supply the configuration with the existing model route or injected provider to
`Agent.create`, `Agent.open` or `Agent.from_storage`. These capacity settings are
runtime-only and must be supplied on each open. Drain and reopen to change them.
The initial opt-in ceilings are 16 executions, eight provider requests, four job
sub-runs at once and eight PostgreSQL reads per source. They are qualification bounds, not
published safe operating levels. Reserves must be integers below capacity; zero
explicitly permits full background utilization. Reserved slots are never borrowed.
Independent conversations can overlap; turns within a conversation remain FIFO.
Weighted background admission and the effect lane retain their existing owners.
Provider quotas shared across agent homes remain with the consuming application.
Use `Agent.admission_diagnostics()` to inspect applied capacities and bounded
queue, execution and cleanup counters. Execution capacity defaults to eight
because a run waiting on an approval card holds a slot without calling the
model, reading a source or writing state; the other defaults remain the
rollback configuration until combined offline and live qualification supports
a change.

## Adapter boundaries

Use `llm._lifecycle` for the common canonical attempt boundary and once-only
close coordination. Keep SDK/process shutdown with the adapter that owns the
native resource. `providers._fields` owns identical native field extraction and
validation; protocol-specific error codes, headers, billing dimensions, message
formats, and continuation rules remain local.

For a substantial native protocol, separate these responsibilities:

- `<provider>/adapter.py`: client ownership, request admission, native calls,
  and release;
- `<provider>/messages.py`: canonical-to-native serialization and continuation
  replay; and
- `<provider>/stream.py`: native event grammar, incremental state, and terminal
  decoding.

The provider package `__init__.py` exports its supported provider classes and
preserves imports such as `daita.llm.providers.openai.OpenAIProvider`. Keep a
small specialization such as Codex, Grok, or Ollama as one module when it reuses
an existing protocol adapter and has no independent translation grammar.

Official-client subscriptions share bounded process execution in
`providers.subscription_cli.process` and their canonical request/response
envelope in `providers.subscription_cli.envelope`. Claude Code and Grok Build
retain their own flags, environment restrictions, inspection, and output
decoding. They do not create another model/tool loop. Claude Code writes each
call's `arguments` as a JSON object; Grok Build writes `arguments_json`, the same
object as JSON text, because an open object in its schema is untested there.

## Qualification

Test definition uniqueness, derived TUI choices, lazy SDK imports, endpoint and
authentication rules, and an unknown compatible provider without dispatching to
its synthetic endpoint. Then exercise success, malformed output, timeout,
cancellation, early stream exit, cleanup failure, borrowed clients, usage/cost
accounting, routing, native continuation, and architecture isolation for every
affected protocol. Live or paid integrations are opt-in and are not part of the
deterministic provider qualification suite.

PostgreSQL source reads can opt into bounded connection reuse for one open home:

```python
from daita import AgentConfig, PostgreSQLReadLimits

config = AgentConfig(postgresql_reads=PostgreSQLReadLimits(
    pool_enabled=True,
    pool_size_per_source=2,
    max_connections=8,
    max_cached_sources=8,
    acquire_timeout_seconds=5,
    idle_timeout_seconds=60,
    statement_timeout_seconds=5,
    cleanup_timeout_seconds=1,
))
```

Pooling is disabled by default. Pool size is clamped to the source permit and total
connection ceilings. Reserved slots, including idle pools and pools being retired,
never exceed `max_connections`; idle pools are retired when a new source needs
capacity. Integer ceilings are eight; timeout bounds are finite and positive
(acquire/statement at most 60 seconds, idle 3600, cleanup 10).
`statement_timeout_seconds` is the default for reads that set no time of their
own; `data_query` sets its run mode's statement time (5 seconds in a chat, 120
in a job or routine, from `run_modes.MODE_POLICIES`). These settings are
runtime-only and apply through create, open and from-storage. Drain and reopen to
change them. They grant no source, resource, effect or scheduled authority.

MySQL and MariaDB reads take the same default from
`AgentConfig(mysql_reads=MySQLReadLimits(statement_timeout_seconds=5))`, at most
60 seconds and runtime-only like PostgreSQL's; they have no pool.

The default backend owns lazy asyncpg pools and closes them after host work drains,
before credentials and state close. Every operation has a fresh read-only
repeatable-read transaction, transaction-local search path/timeout and full live
structural comparison. Checkout and initialization fit the read deadline. Failed
or cancelled operations discard their connection; successful operations reset it
before return. A reset failure discards the connection without replaying the read.

Pools bind exact source registration, readable scope and resolved credential
admission. Credentials are resolved again at checkout and after waiting, comparing
only private in-memory values. Configuration changes, detach, permission changes,
rotation or idle expiry retire old pools; secret values/fingerprints are never
persisted or reported. Stale idle connections may be replaced before dispatch;
a dispatched user query is never automatically retried. Native effects retain
their separate connection and receipt owner.

`Agent.postgresql_read_diagnostics()` reports bounded aggregate counts, applied
limits, checkout wait, successful structural/query durations, cleanup time and pool reservations,
including after close. Pool counters are zero with reuse disabled; cold-connection
benchmarks measure transport creation separately. Opt-in admission observations use the existing observer;
failed callbacks cannot fail reads. These source-local limits cannot enforce
shared database quotas across homes or consuming applications.
