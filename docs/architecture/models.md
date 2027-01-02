# Models and providers

> Contributor architecture notes, moved out of `AGENTS.md`. They describe the
> current design in detail. Code and tests win when they disagree; fix the note.
> The invariants in `AGENTS.md` are the hard rules. Everything else here can
> change through *Proposing architecture changes* in `AGENTS.md`.

Canonical model records, routing, retries, call policy and provider lifecycle. See also `docs/MODEL_PROVIDERS.md`.

## Models and providers

Canonical messages, tool calls and results, usage, requests, responses, and
errors live in `daita.llm.models` and `daita.llm.errors`. Provider-native
payloads end inside provider adapters. `daita.llm.routing` handles retry and
fallback decisions from normalized failures; `AgentLoop` does not retry a
whole run or inspect provider-specific failures.

`daita.llm.provider_definitions` is the sole static source for built-in provider
identity, display metadata, authentication and endpoint modes, lazy construction,
request-policy facts, and unreviewed-profile capability defaults. The factory,
embedded host, and TUI derive their views from those definitions; do not add a
parallel provider list or vendor dispatch branch. Reviewed model limits and
prices remain in `profiles.py` and `pricing.py`.

One immutable `ModelCallPolicy` in `AgentConfig` and `ModelRequest` governs
configured and conforming injected providers, both delivery modes, foreground,
routines, job runs and validation. Defaults are 1,200 seconds
per logical request, 900 per attempt, 180 to first substantive progress, 180 idle,
15 counting, 5 connect, 180 read, 30 write, 5 pool and 5 cleanup. Reasoning models
can work for minutes without streaming output, so the quiet windows are long; the
read timeout must be at least the idle window, or the transport ends the call
first. A policy that lowers the attempt below 180 seconds must also lower both
quiet windows. Every logical
request intersects its caller/run deadline before setup; retries retain that
logical deadline and receive a fresh, narrower attempt deadline. Counting has
its own phase cap (`call_policy.input_count_timeout_seconds`, at most 60).
Monotonic deadlines are runtime-only; policy durations and both retry ceilings
are serialized and included in the machine model-contract digests that a run's
scope fixes when it starts. Routines no longer freeze routes: each occurrence
uses the current routes of its `ModelTask` and normal run limits, bound when that
run starts, and so does each job run and sub-run.
Counting transport failures retain their canonical cause and proven zero generation
usage; invalid count data and unsupported counting remain permanent admission
failures. External cancellation remains cancellation.

Bounded OpenAI, Anthropic, and Gemini API requests use provider-owned input
counting over the prepared generation input, including tools and retained
provider content. Count and generation calls share the run deadline and SDK
ownership. Token counts are admission estimates; returned usage is incurred
consumption. Byte bounds must not substitute for billed-token counts. Routes
without complete counting retain usage-based progression and supported output
caps, and cannot admit estimated-cost ceilings. A failed count never submits
generation. Preserve known zero usage when counting is cancelled while retaining
normal cancellation/deadline behavior; dispatched generation can remain unmeasured.

The Anthropic adapter marks the system block with an ephemeral cache breakpoint and
turns on top-level automatic caching for the conversation tail. The count call sends
the same arguments, so counting shares the markers. They are sent regardless of the
model profile's `supports_prompt_caching` flag. On the preserved-thinking models
(claude-fable-5-2, claude-fable-5-1, claude-mythos-5-1, claude-opus-5-5, claude-sonnet-5-5, claude-haiku-5-5)
it also sends adaptive `thinking` with `block_binding.prefix_mismatch_behavior` set to
`drop_block` and the `thinking-binding-controls-2026-08-01` beta header, because a
`toolbox_load` mid-run changes the tool list and the signed thinking blocks would otherwise
fail the request on newer accounts; one step's reasoning is dropped instead. Cache read and write tokens are
accounted and priced, and count in full toward input tokens. OpenAI and Gemini are
unchanged and render the start message's trailing context block joined by a newline.

The Amazon Bedrock adapter (`providers/bedrock/`) calls Converse and ConverseStream
through `botocore`, whose blocking calls run in worker threads; a streamed reader
stops when the native scope closes the event stream. Identity is the AWS credential
chain (`AuthenticationMode.PLATFORM_IDENTITY`): no secret is saved, and the required
endpoint names the region, so a request never moves regions. Model facts are
derived by rule in `identity.py`, never from a Bedrock model table: a Bedrock ID
maps to a reviewed Anthropic model for its reasoning levels, Claude counts input
with `CountTokens` on the foundation ID, and a model that refuses counting continues
with usage-based progress (`AttemptLifecycle.count_unavailable`). Claude caches the
system prompt, tools and conversation tail; Nova caches only the system prompt,
because it rejects a cache point after a tool result. Reasoning uses adaptive
thinking with `output_config.effort` in `additionalModelRequestFields`. Bedrock
usage is unpriced, so a dollar limit does not apply and the token limit bounds the run. AWS error text never
leaves the adapter: failures become fixed messages, which keeps account IDs and ARNs
out of transcripts. A refusal that names a tool gets the diagnostic code
`tool_definition_rejected`, without the tool or the reason, and the failure notice says so. Text a model writes inside `<thinking>…</thinking>` (Nova v1 does
so whenever tools are offered) is split from the answer, including mid-stream through
`ThinkingFilter`, and kept with Bedrock reasoning text under the assistant message's
`provider_metadata["thinking"]`. The TUI shows it only when the host setting
`show_model_thinking` is on (the **Model thinking** switch in model setup, shown for
definitions with `separates_thinking`).

OpenRouter (`providers/openrouter.py`) specializes the compatible chat adapter. It
keeps a reply's `reasoning_details` in the message's continuation metadata and sends
them back unchanged to the same model, joining only streamed fragments of one block,
because reasoning models need them across tool calls. It asks for prompt caching only
for Claude, sends a pinned level as `reasoning.effort`, and records the charge each
reply reports, except on a bring-your-own-key request, whose vendor charge is not
included and so stays unknown. It supplies no advance prices, so cost-limited
requests are refused. Its endpoint is an optional override rather than fixed, so a
route saved earlier as a custom provider named `openrouter` keeps loading.

Fireworks (`providers/fireworks.py`) specializes the same adapter. It keeps a reply's
`reasoning_content` text in the continuation metadata and sends it back to the same
model, which Fireworks requires for thinking between tool calls, and sends a pinned
level as `reasoning_effort`. It supplies no prices, so cost-limited requests are
refused. Its endpoint is an optional override for the same reason as OpenRouter's.

The router owns model retries. API SDK retries are disabled on owned clients and
on borrowed-client request views without changing or closing the caller's client.
Every retried attempt receives the remaining logical-request allowance. Unknown
failed-attempt consumption stops budgeted routing; it cannot fund a retry or
fallback. The one exception is a transient failure before any output (a rate
limit, an unavailable provider or dropped connection, a silent stall or an
unsent transport timeout): without a dollar cap it may replay, so a token limit
can be exceeded by at most one unmeasured attempt per replay. An HTTP rejection
or unsent request before any native event proves zero usage, so dollar-capped
routes replay it too; unknown usage under a dollar cap still fails closed.
A subscription client's complete reply that Daita cannot read is asked for again the
same way (diagnostic `unreadable_reply`). It is rejected whole, so none of its tool
calls runs, and the tokens it used count toward the token limit.
A provider-reported charge alone does not establish advance price coverage.
Subscription output bounds remain advisory where the external surface does not
support a wire limit; returned usage still controls loop progression.

Retry accounting covers active attempts, backoff, cancellation, and stream cleanup.
Visible stream progress, including terminal completion, closes retry/fallback
eligibility. Completed usage remains authoritative during shutdown. Valid HTTP
retry delays are honored without shortening; waits exceeding 60 seconds or the
remaining deadline stop recovery. Local exponential backoff uses bounded jitter.
`RetryPolicy` defaults to `max_attempts_per_candidate=2` and
`max_total_attempts=3`. Both limits are one for one-shot validation.
Every host route uses `ModelRouter`, including a one-candidate route. The host
places an injected non-router provider in a one-candidate router with the
default `RetryPolicy` (one attempt for validation) under its
`injected:` provider permit key, so every route shares retry, admission and
attempt diagnostics. Injected providers retain caller ownership, must honor the
canonical policy and are never closed by that router; their frozen model
contracts still describe the declared provider and profile.

Provider lifecycle follows explicit ownership. Providers constructed from an
agent's persisted model route are closed by `EmbeddedAgent` after runs and
supervisors drain. Providers injected by a caller remain caller-owned and may
be reused across agent instances. Each provider closes only SDK clients it
created; injected SDK clients remain borrowed. Temporary validation providers
are closed by the component that creates them.

Owners stop new work and drain active calls before closing a provider. Close
callers share one absolute cleanup deadline and a retained once-only outcome;
repeated calls cannot retry native cleanup or renew grace. Native SDK scopes
enter, iterate and exit in one owned task. A bounded supervisor retains native
work that fails to retire, poisons its owner, discards late output and rejects
replacement work. Only native I/O, never tools or persistence, can remain there.
Transport bytes, decoded activity, substantive progress, canonical emission and
terminal completion are separate facts. Empty introductions, snapshots without
growth and keepalives do not reset progress. Opaque nonstreaming/CLI calls report
progress as unobservable and obey fixed deadlines. Terminal usage survives
cleanup failure; successful completion is published only after native release. Adapters scope
request-stream cleanup to completion, failure, cancellation, or early exit.
Canonical stream wrappers finalize in the iteration context and propagate
closure to their delegate; releasing a request stream never closes a borrowed
provider or SDK client. Verify underlying transport release with actual-SDK
tests rather than assuming that closing a public SDK generator releases it.

To add a provider:

1. implement `ManagedModelProvider` under `src/daita/llm/providers/`, delegating
   common attempt and once-only close behavior to `llm._lifecycle`; use a
   provider-named package with `adapter.py`, `messages.py`, and `stream.py` when
   the protocol has substantial translation or stream grammar, while a small
   specialization of an existing adapter remains one module;
2. keep client ownership and native calls in the package's orchestration
   adapter, message translation in its message module, and substantial stream
   grammar in its decoder; the package `__init__.py` exports only the supported
   provider classes so the public provider import stays stable;
3. reuse `providers._fields` for identical native-field validation and import a
   new SDK only at client construction, with normalized pipx repair guidance;
4. add one immutable `ProviderDefinition`, including its explicit lazy
   construction callable, in `llm/provider_definitions.py`; factory, host, and
   TUI provider choices require no provider-specific edit;
5. add a bounded SDK dependency only when the protocol needs one; and
6. add focused definition, lazy-import, translation, lifecycle, accounting,
   routing, and architecture tests.

Unknown configured names continue through the explicit OpenAI-compatible path
and require a base URL; they never inherit built-in authentication, endpoint, or
profile privileges. Subscription subprocess mechanics live in
`providers.subscription_cli.process`, the canonical envelope in
`providers.subscription_cli.envelope`, and vendor flags, inspection, and
decoding in the package's Claude or Grok adapters. Preserve dispatch-time
revalidation even when it uses the same definition fact as lazy route preflight:
those checks protect different boundaries.

A route candidate may pin a provider-native `reasoning_effort`. The levels a
provider accepts are a `ProviderDefinition` fact (`reasoning_efforts`, with
`model_reasoning_efforts` for reviewed models that accept fewer); an empty list
means none, and unknown providers accept none. `None` sends nothing and keeps
the provider's default. The factory passes the level to the adapter's
constructor, so it is fixed for the provider's lifetime and every request of a
run uses it: changing it between requests would invalidate Anthropic's cached
messages. Adapters add it to both generation and input counting (Anthropic
`output_config.effort`, OpenAI `reasoning.effort`, Gemini
`thinking_config.thinking_level`). It is persisted per candidate in
`config.json` and enters the route's contract digest only when set, so routes
without one keep their digests. It is not a `ModelProfile` field and never
reaches `ModelRequest`.

`config.json` keeps `connections` beside the route: one route candidate per
provider, latest used first, with the current route's first candidate among them.
`EmbeddedAgent.configure_model` is the only writer besides `disconnect_model`. It
works on the raw entries, so one this release can't admit survives with its key,
and it deletes a keychain entry only when nothing in the saved document refers to
it any more. A connection never affects a run; only the route does.

`task_routes`, in `AgentConfig` and `config.json`, gives a `ModelTask` (routines, jobs,
sub-runs) its own route. `SessionModels.for_task` chooses: the task's route, else for
sub-runs the model of the run that started them, else `model_route`. Each route has its
own router, loop, context builder and contract digests, so a run's context limit and
frozen scope match the model it uses, and a failure never crosses from one route to
another. `configure_model(task=...)` writes one with the same checks as the main route; a
new key is copied to every saved route with the same provider and address.

Do not add provider branches to `AgentLoop`.
