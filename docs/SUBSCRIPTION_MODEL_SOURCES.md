# Subscription model sources

Daita can use an existing ChatGPT, Claude Code, or Grok Build subscription
instead of a separately billed model API key. Subscription calls consume the
allowance of the connected account, and the models available to that account
still depend on the provider and plan.

Subscription routes are distinct from API-key routes:

| Daita option | Uses | Sign-in |
| --- | --- | --- |
| **Codex subscription** | A ChatGPT account with access to the selected Codex model | Completed inside Daita |
| **Claude Code subscription** | The installed Claude Code client and its saved login | Run `claude auth login` first |
| **Grok Build subscription** | The installed Grok Build client and its saved login | Run `grok login` first |

Daita never silently replaces one of these routes with an API key, custom
endpoint, or different provider. Select an API-backed provider during model
setup when pay-as-you-go API billing is preferred.

## Configure Codex through ChatGPT

The Codex CLI is not required.

1. Run `daita` and create or open an agent.
2. During model setup, choose **Codex subscription**.
3. Choose one of the models offered by Daita.
4. Open the verification URL shown by Daita and enter the one-time code.
5. Return to Daita and wait for model validation to complete.

Daita stores the resulting OAuth credential in the operating-system keychain.
The agent configuration stores only a reference to that keychain entry. Daita
does not read or modify `~/.codex`, and it refreshes its own saved connection
when necessary.

The login stays saved when you switch to another provider. To come back, open
`/model` and choose it from the list. To use another model on the same
subscription, press Enter on it while it is in use, or choose **Connect another
provider** and then **Codex subscription**; pick the model and select **Validate and
save**. Daita reuses the saved login and refreshes its token if needed; you do not
need another browser sign-in. Press `d` in `/model` to disconnect it, which deletes
the login from your keychain.
Use **Reconnect / change account** to sign in again explicitly. The replacement
is saved only after validation succeeds. A failed model change keeps the previous
configuration and saved login; a token refreshed during validation remains saved.
Model changes also check the schemas of attached MCP tools before saving. If the
selected provider cannot represent those tools, choose a compatible model or
review their access in `/mcp`. An incompatible saved route opens model setup for
recovery without discarding the agent's data, saved logins or MCP bindings.

Typed callers can likewise omit `subscription_credential` from
`Agent.configure_model` whenever the agent has a saved login for that subscription,
and omit `model` too to return to the model last used with it. A new credential
replaces the saved one. Logins are never shared across providers or agents.

## Configure Claude Code

Install Claude Code using the
[official setup instructions](https://code.claude.com/docs/en/getting-started),
then sign in before starting Daita:

```bash
claude auth login
daita
```

Choose **Claude Code subscription** during model setup, then choose one of the
models offered by Daita. The Claude Code executable must remain installed and
its login must remain valid.

Daita invokes the signed-in client in a temporary directory with its native
tools, browser integration, MCP servers, slash commands, and session persistence
disabled. Daita does not copy Claude Code's saved credential into the agent
home or keychain.

## Configure Grok Build

Install Grok Build using the
[official Grok Build instructions](https://docs.x.ai/build/overview), then sign
in and confirm that the client runs:

```bash
grok login
grok version
daita
```

Choose **Grok Build subscription** during model setup. Daita accepts only the
built-in Grok models it has explicitly reviewed, which may differ from the
provider's newest model. Choose from the models Daita displays instead of
entering a custom provider or model.

Daita uses only the login from your Grok folder (`~/.grok`, or `GROK_HOME`). Each
request gets its own empty settings folder, so your Grok settings neither affect
Daita nor get changed by it.

Before sending a prompt, Daita checks that the installed client has every headless
control it relies on, including those `grok --help` no longer lists, and reads the
configuration reported by `grok inspect`. A missing control stops the run. Active
custom providers, API-key authentication, instructions, permissions, hooks,
plugins, marketplaces, MCP servers, or other extensions, such as those set for the
whole computer, cause validation to fail because Daita cannot guarantee its
model-only boundary in their presence.

Daita does not copy Grok's saved credential. The Grok client continues to own
its login and normal credential refresh. The client may write the bounded request
and response to its own session or log files. Those are in the request's own
folder, which Daita deletes when the request ends.

## Reasoning level

After you choose a model, `/model` offers the levels it accepts. **Provider default**
sends none, so the service or client decides.

| Subscription | Levels |
| --- | --- |
| Codex | `low`, `medium`, `high`, `xhigh`, `max` |
| Claude Code | `low`, `medium`, `high`, `xhigh`, `max`; none on Claude Haiku 4.5 |
| Grok Build | `low`, `medium`, `high`, and `xhigh` on Grok 4.7 |

Your plan or organization can cap the level. Claude Code then runs at the highest
level allowed without telling Daita. A higher level uses more of your allowance.

## What the model receives

Subscription models receive the same Daita model request as API-backed models.
This can include the current conversation, bounded catalog descriptions, and
data returned by Daita tools when needed to answer the question. Do not treat a
subscription route as local-only processing.

The provider client does not receive a database password, source client, or
direct connection to an attached data source. It can propose Daita tool calls,
but Daita validates and executes those calls through its normal catalog and
permission boundaries. Native client tools are not an alternate path to the
filesystem, shell, browser, or database.

## Credentials, allowance, and cost limits

- **Codex subscription:** Daita owns a ChatGPT OAuth credential in the OS
  keychain and stores only its reference in agent configuration. Runs on two Codex
  models of one agent share the login and refresh it once.
- **Claude Code and Grok Build:** the official client owns its saved login;
  Daita invokes that client without copying the credential.
- **Allowance:** setup validation and normal requests consume a small amount of
  the connected subscription allowance.
- **Token limits:** these subscription interfaces do not expose complete request
  token counting. Daita stops progression using reported usage after each response,
  before executing tools or accepting completion. CLI output limits are advisory;
  the Codex subscription endpoint does not support the API output-token cap.
  One in-flight request can therefore exceed the remaining token allowance.
  Daita does not estimate billed tokens from serialized request bytes or use an
  API credential as a fallback counter.
- **Dollar estimates:** subscription usage is not treated as zero-cost API
  usage. Daita records token usage when the provider reports it, but marks the
  dollar estimate unavailable. A dollar limit does not apply to a subscription
  run; its token limit bounds it.

## Troubleshooting

### The client is missing or incompatible

Update or reinstall the official client, sign in again, and retry model setup:

```bash
claude auth login
# or
grok login
```

For Grok Build, `grok version` must also succeed. Daita fails closed when the
installed client does not expose the headless controls it requires.

### Authentication failed

- For Codex, open model setup and select **Reconnect / change account** to repeat
  the device-code sign-in. First-time setup starts sign-in when you validate.
- For Claude Code, run `claude auth login` outside Daita.
- For Grok Build, run `grok login` outside Daita.

If an official client works in a normal terminal but not in Daita, launch Daita
from that same terminal so the client can access its saved login state.

### The selected model is unavailable

The connected plan may not include the model, or the provider may have changed
its availability. Reopen model setup and choose another model offered by Daita.
Do not substitute a custom provider identity under a subscription route.

### Subscription allowance is exhausted

Wait for the provider's allowance to reset or explicitly configure a different
subscription or API-backed provider.

### Grok configuration could not be isolated

Your own `~/.grok/config.toml` is not the cause; Daita does not use it. Look for
settings that apply to the whole computer, such as `/etc/grok` or settings your
organization manages; `grok inspect` lists what Grok discovers. Daita rejects these
layers instead of attempting to reinterpret their precedence.

## Request lifetime

All model routes use `AgentConfig.model_call_policy` (`daita.llm.ModelCallPolicy`).
The defaults allow 1,200 seconds per logical model call, 900 per attempt, and
5 seconds for once-only cleanup. These ceilings also intersect the remaining
run wall time. Codex counts recognized text, argument and reasoning deltas as
progress, with 180 seconds to first progress and 180 seconds between progress.
The CLI subscriptions expose opaque output: Daita reports progress as
unobservable and uses the fixed attempt deadline, not console activity.

Command startup, protocol checks and inference consume the same attempt.
Cancellation terminates the process group and bounds reaping by the shared
cleanup deadline. If native work remains unresolved, its provider is unavailable
for replacement calls; late output is discarded. Known terminal usage is retained
when cleanup fails, and no successful completion or automatic replay follows an
uncertain shutdown. Caller-injected SDK clients remain caller-owned.

The serialized policy replaces provider-specific constructor timeout settings.
Changing it changes the model execution contract, so previously authorized
routine and job runs must pass exact contract revalidation. See the
[testing guide](TESTING.md) for selection and qualification requirements.
