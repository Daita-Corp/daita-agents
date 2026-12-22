# OpenRouter

[OpenRouter](https://openrouter.ai) serves models from many vendors behind one API
key and one balance.

## Set up

1. Create an API key at <https://openrouter.ai/keys>. It starts with `sk-or-`.
2. In Daita's model setup, choose **OpenRouter**. Daita lists the models OpenRouter
   offers; type in the filter to narrow the list by name, vendor or ID.
3. Pick a model and, if it has them, a reasoning level. Daita fills in the context
   window and output limit from OpenRouter's catalog. Check them before saving.
4. Paste the API key and select **Validate and save**. Daita makes one small paid
   request to check the key and the model's tool support.

The key is saved in your operating system's keychain. Leave **Base URL** empty
unless OpenRouter gave you another endpoint.

The list holds every model that supports tools, because Daita needs them. It also
includes OpenRouter's own routers (`openrouter/auto`) and `~…-latest` aliases, whose
underlying model can change. You can type any other model ID instead.

From Python:

```python
from daita import Agent

agent = await Agent.create("analyst")
for model in await agent.discover_models(provider="openrouter"):
    print(model.model_id, model.context_window_tokens)

await agent.configure_model(
    provider="openrouter",
    model="anthropic/claude-sonnet-5.5",
    api_key="sk-or-...",
    context_window_tokens=1_000_000,
    max_output_tokens=128_000,
)
```

## Good to know

- **Your data passes through OpenRouter** and whichever host it picks for the model.
  Some hosts, often those of free models, may keep or train on prompts. Choose which
  hosts are allowed in OpenRouter's privacy settings.
- **"No credits" with a balance left:** OpenRouter checks your balance against the
  full output limit of each request. Lower **Max output tokens**, or add credits.
- **Limits can differ by host.** The same model may have a smaller context window on
  some hosts. Lower **Context window tokens** if long conversations are refused.
- **Costs:** Daita records the charge OpenRouter reports for each reply. If you use
  your own vendor key through OpenRouter, the vendor's charge is not included, so the
  cost shows as unknown. A dollar limit counts the reported charge after each reply
  and stops the run once it is reached, so the last reply can take the run past it.
  When the cost is unknown, the run's token limit bounds it instead.
