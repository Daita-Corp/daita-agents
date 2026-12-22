# Fireworks

[Fireworks](https://fireworks.ai) hosts open models, such as GLM, Kimi, DeepSeek and
Qwen, behind one API key.

## Set up

1. Create an API key at <https://app.fireworks.ai/settings/users/api-keys>.
2. In Daita's model setup, choose **Fireworks**. Daita lists the models that can call
   tools; type in the filter to narrow the list by name, vendor or ID.
3. Pick a model and, if it has them, a reasoning level. Daita fills in the context
   window and output limit. Check them before saving.
4. Paste the API key and select **Validate and save**. Daita makes one small paid
   request to check the key and the model's tool support.

The key is saved in your operating system's keychain. Leave **Base URL** empty
unless Fireworks gave you another endpoint.

Fireworks' own model list needs an API key, so Daita reads the list from
[models.dev](https://models.dev), a public catalog. It can lag behind Fireworks, and
it does not include your own deployments or fine-tuned models. Type the model ID for
those, for example `accounts/<your account>/models/<model>`.

From Python:

```python
from daita import Agent

agent = await Agent.create("analyst")
for model in await agent.discover_models(provider="fireworks"):
    print(model.model_id, model.context_window_tokens)

await agent.configure_model(
    provider="fireworks",
    model="accounts/fireworks/models/glm-5p3",
    api_key="fw_...",
    context_window_tokens=1_048_573,
    max_output_tokens=128_000,
)
```

## Good to know

- **IDs with `/routers/` are variants of a model.** Names ending in "Latest" can
  change the model they point to. "Spot" variants cost less but have no availability
  guarantee and need a higher account tier, so avoid them for routines.
- **Costs:** Daita has no prices for Fireworks, so the cost of a run shows as unknown.
  A dollar limit does not apply to a Fireworks run; its token limit bounds it.
