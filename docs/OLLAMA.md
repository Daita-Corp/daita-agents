# Ollama

[Ollama](https://ollama.com) offers two providers in Daita's model setup:

- **Ollama local** runs models on your own computer, with no API key and no charge
  per request.
- **Ollama Cloud** runs larger models on Ollama's servers, with an Ollama account and
  API key. You do not need Ollama installed.

## Set up Ollama Cloud

1. Create an API key at <https://ollama.com/settings/keys>.
2. In Daita's model setup, choose **Ollama Cloud**. Daita lists the hosted models that
   can call tools.
3. Pick a model and, if it has them, a thinking level. `none` turns thinking off. Daita
   fills in the context window from Ollama and the output limit from
   [models.dev](https://models.dev). Check them before saving.
4. Paste the API key and select **Validate and save**. Daita makes one small request,
   which counts toward your Ollama usage, to check the key and the model.

The key is saved in your operating system's keychain. Leave **Base URL** empty. Your
prompts and the data Daita reads are sent to Ollama's servers; see its
[privacy policy](https://ollama.com/privacy). Daita does not know what Ollama charges,
so the cost of a run shows as unknown. A dollar limit does not apply to an Ollama run;
its token limit bounds it.

## Set up Ollama local

1. Install and start Ollama, then download a model that can call tools with
   `ollama pull <model>`. They are listed at <https://ollama.com/search?c=tools>;
   prefer one with a context window of 64K or more.
2. Give it a large enough context window (see below).
3. In Daita's model setup, choose **Ollama local**, then **Choose from available
   models**. Daita lists the installed models that can call tools.
4. Pick one. Daita loads it, which can take a minute for a large model, and fills in
   the context window Ollama runs it with. Check the limits, then select **Validate
   and save**.

Leave **Base URL** empty unless Ollama listens on another port. Daita only connects
to Ollama on the same computer.

## Context window of local models

Ollama often runs a model with a much smaller context window than the model
supports, as little as 4,096 tokens. Daita's own instructions and tools do not fit
in that, and Ollama cuts longer prompts down without reporting an error. Ollama
recommends at least 64,000 tokens for agents. A larger window needs more memory.

Daita cannot ask for a larger window, so set it in Ollama, in one of these ways:

- In the Ollama app, raise the context length in its settings.
- If you start the server yourself, run `OLLAMA_CONTEXT_LENGTH=64000 ollama serve`.
- For one model, whichever way Ollama is started, save a copy with its own window:

  ```bash
  printf 'FROM <model>\nPARAMETER num_ctx 64000\n' > Modelfile
  ollama create my-agent-model -f Modelfile
  ```

Then choose the model again in Daita's model setup, so that its saved limits match.
Do the same if you lower the window later: Daita does not check it again by itself.

## Good to know

- **Small models often fail at agent work.** One of a few hundred million parameters
  may not call tools reliably, and then setup can refuse it or answers can be wrong.
- **Cloud models through local Ollama:** once signed in, Ollama also accepts names such
  as `gemma4:cloud` and passes the request on to its servers. Daita warns before saving
  one under Ollama local, because your data leaves the computer.
- **"Ollama did not answer":** start the Ollama app or run `ollama serve`.
- **"Ollama could not load this model":** the model probably needs more free memory.
