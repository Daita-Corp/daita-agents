# Artifacts

Daita keeps generated reports and exports as artifacts in the agent home. You
can inspect or reuse them later. The payload and manifest live under
`<state-root>/agents/<agent-name>/artifacts/<run-id>/<artifact-id>/`; the default
state root is `~/.daita`. Saving an additional copy to a user-selected directory
requires explicit approval. Opening the home recovers interrupted artifact
creation and deletion.

## Creating artifacts

The model makes artifacts (its outputs) with ordinary tools:

- `data_query` with `output="csv"` or `output="xlsx"` runs one validated
  relational `sql` statement directly against exact current catalog resources
  and creates a complete CSV or XLSX artifact within fixed source-export bounds
  (100,000 rows, 60 seconds). It returns the artifact reference, never rows,
  and does not accept `statements`. Its provenance is exact source data. The
  default `output="rows"` keeps the bounded preview behavior. With
  `source="scratchpad"` the same outputs export working tables the run saved
  with `save_as`; the artifact names the scratch tables and the source tables
  they came from. A CSV, Parquet or XLSX output can come back into a join as an
  input `{alias, name}` (`book.xlsx#Sheet` picks a sheet), so a workbook
  becomes a CSV with `save_as` and an export, without rerunning its source.
- `file_write(name="x.csv", from_output="x.xlsx")` converts a workbook
  exported by `data_query` to an exact CSV output, in every home, hosted
  included. Its provenance is the workbook's exact source data; any other
  output is refused.
- `file_write(name=…, content=…)` writes model-authored text of any text
  extension (Markdown, CSV, HTML, …) as an output. The runtime records the
  preceding successful reads of the run as its evidence, inherits their
  highest sensitivity, and keeps exact relational resource bindings. Writing
  the same name again makes a new version. A `.xlsx` name takes CSV content,
  header row first, and makes a model-authored workbook with Data and
  Provenance sheets: plain integers and decimals become numbers, empty cells
  blanks, everything else literal text, never a formula. This works in every
  home, hosted included.
- `file_write(from_result=r3, name?)` saves an exact canonical JSON copy of
  one validated structured tool result rather than model-authored analysis.
- `python_execute` saves files it makes (charts, CSV, Parquet, XLSX
  workbooks, …) with `save_output`; each format is validated before commit.

A run saves at most 8 files and 128 MiB. A table that Python captures for itself
counts toward the bytes but not toward the 8 files.

A model-authored output does not claim that its rows are a complete or exact
copy of a source; only `data_query` exports carry exact-source provenance.

## Formats and safety

Formats are arguments to stable semantic tools rather than separate tools.
Exact CSV exports receive spreadsheet-formula protection and exact XLSX
workbooks are literal-only fixed packages without formulas or external
relationships. Rows, columns, input bytes, output bytes, execution time, and
per-run artifact totals remain bounded.

## Reading and saving artifacts

In the TUI, the Artifacts tab (`/artifacts`) lists the current agent's 100
newest stored artifacts, across conversations, with each one's format, size and
local creation time beside it. Use **↑/↓** to select and **Enter** to open one:
it fills the window with formatted JSON, Markdown, text, or a CSV/XLSX table.
There, **s** saves a copy to the configured export folder, **d** permanently
removes the stored artifact after confirmation, **i** shows the full filename
and technical metadata, and **Esc** returns to the tab.
On the tab, **/** searches every stored file by name, also those past the
newest 100: a file matches when its name has every word you type, in any case.
Enter opens the first match and **Esc** clears the search.
**←** and **→** browse pages and **r** reloads the
inventory. Saved copies and conversation history remain after deletion.
**PgUp/PgDn** scroll the preview;
**i** toggles Details and **Esc** closes the screen. The keys are listed in
one row at the bottom and can be clicked.

The Artifacts tab lists the 20 newest files. Its search box, reached with
**/** or a click, keeps the newest files whose name has every word typed,
looking through every stored file; **Enter** opens the first match and
**Esc** clears the search. Opening a file from the tab shows that file alone,
filling the window; **Esc** returns to the tab.

The owner API provides the same paged inventory:

```python
artifacts = await agent.list_artifacts(limit=50, offset=0)
recent = await agent.list_artifacts(limit=20, newest_first=True)
revenue = await agent.list_artifacts(search="revenue 2025")
```

`search` keeps the files whose name has every word, in any case, and pages
the matches.

Hosted listings filter by authenticated `caller_principal_id`. Only ready
artifacts appear; clearing conversation history does not remove them.

The model finds its outputs by name. `file_search(name="*.csv")` lists the
current conversation's outputs (a routine occurrence's, in a routine), newest
first, and `query` keeps those whose text contains it. `file_read(name=…)`
previews one: text up to 16 KB, or the Data sheet of a Daita workbook. A name
always means the newest output with that filename. `data_query` and
`python_execute` take outputs as inputs by name too.
`file_write(path=…, from_output=…)` copies an output, of any type, to a new
file on the computer, under the same approval rules as any `file_write` to
disk. A new file directly in Downloads or the saved export folder is reachable
by absolute path even with workspace-only access, and the model is shown both
paths. The export folder is set from the CLI (`daita export-location`) or the
TUI; the model cannot change it.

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
