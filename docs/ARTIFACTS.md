# Artifacts

Daita keeps generated reports and exports as artifacts in the agent home. You
can inspect or reuse them later. The payload and manifest live under
`<state-root>/agents/<agent-name>/artifacts/<run-id>/<artifact-id>/`; the default
state root is `~/.daita`. Saving an additional copy to a user-selected directory
requires explicit approval. Opening the home recovers interrupted artifact
creation and deletion.

## Creating artifacts

Choose a tabular tool by the kind of evidence you need:

- `data_query` with `output="csv"` or `output="xlsx"` runs one validated
  relational `sql` statement directly against exact current catalog resources
  and creates a complete CSV or XLSX artifact within fixed source-export bounds
  (100,000 rows, 60 seconds). It returns the artifact reference, never rows,
  and does not accept `statements`. Its provenance is exact source data. The
  default `output="rows"` keeps the bounded preview behavior. With
  `source="scratchpad"` the same outputs export working tables the run saved
  with `save_as`; the artifact names the scratch tables and the source tables
  they came from. A CSV or Parquet artifact can come back into a join as an
  input `{alias, artifact_id}`.
- `artifact_create` with `from="table"` packages bounded model-authored findings as CSV,
  XLSX, or HTML. It requires one or more `evidence_refs`: the visible
  `result_ref` values (`r1`, `r2`, ...) of earlier successful results in the
  current run. Those results may come from catalog-backed data,
  local files, or admitted MCP tools.

A `from="table"` artifact does not claim that its rows are a complete or exact
copy of a source. Daita authenticates the referenced results against the
current run transcript and immutable capability registry, inherits their
highest sensitivity, and records their call IDs. Relational evidence also
retains exact current catalog resource revisions.

Use `artifact_create` with `from="document"` for bounded Markdown or plain-text narrative.
It takes no evidence argument: the runtime records the preceding successful
reads of the run as its evidence, with the same authentication, sensitivity,
and provenance treatment. Use `from="tool_result"` with one `result_ref`
when the requirement is an exact canonical JSON copy of one validated
structured tool result rather than model-authored analysis.

## Formats and safety

Formats are arguments to stable semantic tools rather than separate tools.
CSV values receive spreadsheet-formula protection, XLSX workbooks are
literal-only fixed packages without formulas or external relationships, and
HTML tables escape all model-authored values and prohibit external content.
Rows, columns, cell text, input bytes, output bytes, execution time, and
per-run artifact totals remain bounded.

## Reading and saving artifacts

In the TUI, `/artifacts` opens all stored artifacts for the current agent,
across conversations. The list shows short display names, format, size, and
local creation time; full filenames and technical metadata are under **Details**.
Use **↑/↓** to select and **Enter** to preview formatted JSON, Markdown, text,
or CSV/XLSX tables. **Save copy** uses the configured export folder;
**Delete** permanently removes the stored artifact after confirmation.
Use **Previous** and **Next** to browse pages and **Refresh** to reload the
inventory. Saved copies and conversation history remain after deletion.
**PgUp/PgDn** scroll the preview;
**i** toggles Details and **Esc** closes the screen.

The owner API provides the same paged inventory:

```python
artifacts = await agent.list_artifacts(limit=50, offset=0)
recent = await agent.list_artifacts(limit=20, newest_first=True)
```

Hosted listings filter by authenticated `caller_principal_id`. Only ready
artifacts appear; clearing conversation history does not remove them.

`artifact_list` lists metadata for the current conversation. `artifact_read`
previews an exact artifact ID. `artifact_create` with `from="artifact"` converts a verified exact
Daita XLSX snapshot to CSV without rerunning its source. `artifact_save_local`
saves a copy to an approved local destination.

An edit artifact retains the exact physical anchor, anchor-relative path,
revision, and original content hash authenticated by a session folder
`file_read`. This applies
equally to the working directory and an external local location. Replacement
approval displays the qualified target, then the delivery path reopens and
revalidates that same anchor and file; it never rebases a failed external edit
onto the working directory or Downloads.

## Deleting an artifact

Remove one committed artifact through the owner API:

```python
newly_deleted = await agent.delete_artifact(artifact_id)
```

In a hosted application, pass the authenticated `caller_principal_id` used for
the producing run; the default is the agent owner. Model tools do not expose
deletion.

Deletion immediately blocks reads and saves, then removes the payload, manifest,
and registry entry. It returns `True` for a new deletion and `False` if the ID is
absent or cleanup was already pending. Errors use `ArtifactError`:

- `artifact_missing`: a read or save targets an unavailable artifact.
- `artifact_busy`: an active job still owns the artifact reservation; wait for
  the attempt to finish before deleting it.
- `artifact_storage_failed` with stage `delete_cleanup`: file cleanup is
  incomplete. Retry deletion or reopen the home to resume cleanup.

Clearing conversation history preserves stored artifacts. Deleting an artifact
preserves historical transcripts, job results, and delivery outcomes, including
embedded text previews. Exported files, application delivery copies, and backups
also remain. Application hosts must delete their own copies and coordinate
deletion with any publication of previously fetched bytes.

Exact Arrow IPC exports are available as `data_query(output="arrow")`
when the supported local scientific runtime is admitted. CSV/XLSX installations
retain their existing declarations. Arrow reports projected column names and
scalar types, row count, byte size, query/parameter digests, current resource
revisions and `coverage="complete_query_result"`. Completeness applies to the
selected SQL result, including its predicates and explicit limits.

The uncompressed scalar encoding preserves ordered duplicates, nulls, signed
64-bit integers, finite floats, UTF-8 text, binary bytes, dates, naive times and
microsecond timestamps with one consistent timezone per column. Decimals retain
one exact scale per column, up to 76 digits. PostgreSQL projected result types
provide the schema; an empty/all-null numeric column without scale metadata,
mixed SQLite scalar types, mixed decimal scales/timezones and unsupported types
fail explicitly. No conversion to float or text supplies missing type information.
Bounds intersect export/artifact limits with admitted Python file, input, row and
column limits. Exhaustion publishes no partial exact dataset.

Arrow uses the ordinary artifact lifecycle and exact-source provenance. These
runtime-only renderer facts and generic result/evidence metadata need no home
migration. Enabling Arrow changes the export contract digest: frozen machine
contracts must explicitly authorize the current contract through normal admission.
