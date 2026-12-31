# Learning your data systems

Daita can retain what it learns about a business and its data systems, so
later investigations start with better context. Its catalog supplies current
structure; saved knowledge adds definitions, preferences, and procedures.
The catalog and current tool results remain the source of truth for live data.

| Saved knowledge | Use it for |
| --- | --- |
| Agent memory | Business definitions that apply across sources. |
| User profile | Stable preferences about how to work and report. |
| Semantic annotations | Meanings tied to exact current sources, resources, fields, and evidence. |
| Markdown skills | Reusable procedures that Daita can read when relevant. |

State a definition, preference or correction in the terminal chat and Daita can
remember it without being asked. It saves at once, and after the answer the chat
shows the exact text and the command that removes it.

Use `/learn <material>` to teach something on purpose, or `/learn` alone right
after an answer to keep what worked. Daita chooses the fitting form and checks
current context when needed. A card asks for your approval when the change
replaces or deletes something, is a skill, comes from data, files or Daita's own
answer rather than your words, or gives a table a second definition of the same
kind.

Use `/memory` to inspect saved knowledge and semantic annotations, `/user` for
your profile, and `/skills` to manage procedures. A skill can guide work but
cannot connect to a source or grant an action.

The model reaches this knowledge through a few tools. `memory_set` adds,
replaces or removes one entry of agent memory or the user profile; replace and
remove name the exact current text they change, so the approval card shows only
that edit. An add takes your exact words as `quote`; code looks for them in your
current message and asks when they are not there. `semantic_save` takes them as
the `note` of its user evidence. `skill_view` reads one skill, and
`skill_save` creates or replaces
one; with `action: "delete"` it removes one named skill instead. `semantic_view` lists annotations when no `id`
is given (filtered by source, resource, kind and limit) and loads one
annotation with its `current_sha256` when an `id` is given. `semantic_save`
creates, replaces or supersedes an annotation; with `action: "delete"` it
deletes one. Each change that needs approval has its own exact card.
Replacing a skill, and replacing, superseding or deleting an annotation, needs
an earlier view of it in the same run: Daita checks the change against the
version that view showed and refuses it if the stored version changed since.
The model never copies a digest or catalog revision; Daita binds the current
catalog revisions itself, and the approval card shows every bound value.

Daita does not silently promote a model's inference into durable knowledge.
The quote check proves that you wrote those words, not that the saved sentence
sums them up well, so read the "Remembered" line. Only the chat saves this way:
`daita run`, jobs and routines do not, and neither does an agent opened in Python
without an approval handler.

Semantic annotations remain tied to current catalog identities and evidence.
Metrics referencing a database table or column belong in semantic annotations,
even when requested as “memory.” Daita inspects current catalog structure and
saves the complete definition with exact resource, field, revision and evidence
bindings. The memory tool rejects qualified or backticked references and exact
underscore identifiers matching currently admitted catalog fields; this narrow
structural check does not classify all free-form prose.
If source structure changes, Daita must recheck that grounding before using
the annotation. A similar or renamed column does not prove the approved metric
still applies; confirm the mapping before calculating or replacing its binding.
Saved text is classified for information handling and treated
as untrusted advice. It cannot override current schema, access permissions,
model limits, or approval.

Scheduled routines retain their own approved prompt. Each run reads current
skills and semantic notes like any other run; a routine pins no skill versions. See [context and source scope](CONTEXT_AND_SCOPE.md)
for the detailed retention and sensitivity rules.
