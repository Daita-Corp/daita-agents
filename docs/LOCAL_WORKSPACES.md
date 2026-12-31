# Local computer files

A local Daita session can read ordinary files allowed by the host OS. The
launch directory sets the default for relative paths, but you can also give an
absolute or `~/` path. These files reach the agent through the **session folder
source**: a live folder source built for each session from the working
directory and never stored in the agent home. You can also attach a folder as a
durable source (see [Attached folders](#attached-folders)).
To change an existing text file, Daita first creates an edit artifact and then
asks for approval before saving to that exact file.

## Launching Daita

Run `daita` from a project or from your home directory. Relative paths start at
that frozen working directory. Absolute paths and `~/` paths can address other
ordinary local locations in the same foreground session, including Downloads,
Documents, Desktop, project folders, and mounted volumes. No upload, folder
registration, workspace switch, or restart is required.

Pass an explicit directory to choose a different default working directory:

```bash
daita --workspace /absolute/path/project
daita --workspace /absolute/path/project --workspace-sensitivity confidential
```

Without `--workspace`, the CLI uses the current directory. The user's home is a
valid working directory. If the launch directory is inside private Daita state,
the CLI uses home instead. Daita does not create or select a `~/Daita Workspace`
fallback. The allowed sensitivity labels are `internal`, `confidential`, and
`restricted`; `internal` is the default. Local-file sensitivity applies before
the first model request, including turns that do not ultimately read a file.

The terminal status and `/workspace` command show computer access and the
working directory. Use
`/files <question>` for a turn scoped to the session folder source only, which
omits attached source, MCP, and source-job tools. Ordinary user turns may use
both the session folder source and the attached data sources.

An agent in the Daita host moves to the folder you open it from. Each question
works in the folder you asked it from, even while the agent is busy with a job, a
routine or a question from another folder. Work in progress finishes in the folder
it started in.

For headless use:

```bash
daita --root /private/tmp/daita \
  --workspace /absolute/path/project \
  run atlas "Summarize the release notes" --files-only
```

## Python API

Typed local callers construct `LocalWorkspace` explicitly. Its default remains
the contained, bounded-workspace contract:

```python
from pathlib import Path

from daita import Agent, LocalFileAccess, LocalWorkspace

workspace = LocalWorkspace(Path("/absolute/path/project"))
agent = await Agent.open("atlas", workspace=workspace)

# Opt in to the same computer-access behavior used by the local CLI.
computer = LocalWorkspace(
    Path("/absolute/path/project"),
    access=LocalFileAccess.COMPUTER,
)
```

An open agent can change folders without closing. `use_workspace` moves it for
everything that starts afterwards, and `workspace=` on `run` or `learn` sets the
folder of that run alone. Runs in progress keep the folder they started in:

```python
await agent.use_workspace(LocalWorkspace(Path("/absolute/path/other")))
await agent.run("Summarize the notes", workspace=workspace)
```

For bounded mode, the workspace and agent-state roots must not overlap in either
direction, and filesystem root/home cannot be the workspace. Computer mode can
use home or a directory that contains private state, but direct state access is
rejected and broad searches prune state subtrees. Hosted compositions have no
session folder source and no folder source type, and scheduled routines, job
runs, and other machine-originated runs never receive the session folder
source. A job or routine can still write a file with `file_write` and a `path`; a
relative one starts at the folder the agent worked in when that run started.

`Agent.session_source_id` is the session folder source's stable ID. It is never
listed by `Agent.list_sources()`. Explicit `source_scope_ids` narrow catalog
sources and keep local files; `files_only=True` scopes the run to exactly this
source.

## Read boundary

`file_search`, `file_read`, and `data_query` with `path_pattern` name the
session folder source by its display name and accept working-relative, absolute, and
`~/` paths in computer mode. `file_search` accepts either one `path` or a
`paths` list of one to eight roots. A paths-mode filename search may omit
`query` when it supplies a filename-only glob such as `*.csv` or `*.{csv,json}`; traversal is
already recursive, so `**/*.csv` is not a valid filename glob. Multi-root
searches share one time, entry, content-byte, depth, and result budget. Results
include qualified locators plus per-root coverage so a missing or inaccessible
root is distinguishable from an empty directory.

Daita rejects or skips:

- `..` traversal, URLs, other-user `~name` forms, control characters, and symlinks;
- sockets, devices, FIFOs, and other special files;
- Daita private state and secret-like paths such as `.env`, `.ssh`, private
  keys, credential stores, and VCS-internal material;
- binary content for text reads and content search; and
- files that change while an authenticated cursor or binding is in use.

OS permissions remain authoritative; Daita does not elevate privileges or
change privacy settings. Search and read results, including path labels and
excerpts, are untrusted data.
They cannot authorize tool loading, source access, writes, memory changes, or
skill changes. Computer-mode context includes only the frozen working directory,
home, and host-resolved Downloads, Documents, and Desktop locators. A resolved
known-folder path is not a claim that the directory exists or was readable.
Bounded-workspace mode continues to expose only relative paths.

## Structured file queries

`data_query` with `source`, `path_pattern`, and `sql` analyzes one
homogeneous CSV, TSV, JSON-records/NDJSON, or Parquet dataset in the session
folder source. Its `path_pattern` follows
the same path rules and is expanded by Daita without a shell. Daita opens and
revision-binds every exact regular file before execution, rejects mixed formats
or incompatible schemas, and records every input path and physical revision
without persisting a workspace inventory.

The SQL contract is one canonical read-only `SELECT` over exactly one relation
named `data`. It cannot introduce another table, raw path, table/filesystem
function, URL, setting, secret, extension operation, DDL, or DML. A query that
calls a function outside the allow-list is refused by that function's name. DuckDB 1.5.5
runs only in a fresh private one-call worker with extension installation and
autoload, community extensions, persistent secrets, external access, and
network filesystems disabled before configuration is locked. Local file
queries need no S3 configuration.

One call admits at most 1,000 files and 256 MiB of physical input, with a
complete encoded manifest capped at 256 KiB. Results expose at most 100 rows
within a bounded JSON projection; query time is 30 seconds and private spill is
monitored at 2 GiB. The selected 256 MiB DuckDB `memory_limit` is a
buffer-manager target, not a hard process-memory ceiling. A query that needs more
fails with `folder_query_out_of_memory`. Parent-side RSS,
spill, timeout, and cancellation monitoring terminates and reaps the isolated
worker and removes its private scratch state.

## Targeted text edits

`file_edit` changes one bounded UTF-8 text file in a single call. It names the
file by path, or by the `result_ref` of a session-folder `file_read` in the same
run to edit exactly the version that read returned; a path with no earlier read
is read when the call is prepared. The edit does not accept a binding, revision,
or file bytes. Attached folders are read-only sources, so their files cannot be
edited. It applies ordered exact replacements, including exact-anchor insertion
and deletion (each replacement expects one occurrence unless
`expected_occurrences` says otherwise).

The approval card shows the qualified target, a bounded change summary and the
replacements themselves (up to 64 KiB). Only after approval does Daita commit the
complete result as an internal artifact and replace the file. Declining changes
nothing and commits nothing. `file_edit` is offered only in user-started runs with
a session folder; it is absent from hosted homes.

The replacement's only target is the file the call named. Daita verifies
the exact file identity, revision, content hash, ownership, links, metadata,
and parent-directory safety again after approval. It writes and verifies the
complete output beside the target, preserves safe mode and ownership, fsyncs,
atomically replaces, and records a succeeded, failed, or uncertain receipt.
If the source changes at any point, Daita requires a fresh read and edit; it
does not merge, rebase, redirect, or retry the mutation.

## Writing files

`file_write` writes one UTF-8 text file of any extension. Which argument the call
names decides where it lands:

- `file_write(name, content)` writes to the agent's outputs. The file is an
  ordinary artifact, delivered with the answer, a routine's Inbox result and
  the work board; it never needs approval and works in every run, hosted homes
  included. The name is a flat filename (no `/`). Writing a name again in the
  same conversation (a job's or routine occurrence's own) makes a new version
  that records the one it replaces.
- `file_write(path, content, overwrite?)` writes that file on the computer. The
  path gets the same checks as a read: private Daita state, `.env`, `*.pem`,
  `id_rsa` and other secret-like names are refused. The folder must exist
  (`parent_missing` otherwise). An existing file is refused with `file_exists`
  unless `overwrite=true`.

A disk write asks for approval. The card shows the target, whether it is new or
an overwrite, the size, the sha-256, the sensitivity and the content (head and
tail when it is over 64 KiB). The one exception is a new file in Downloads or in
a folder saved with `daita export-location`: it is written without a card, so a
routine can drop a file there (by absolute path, in every access mode; the
model is shown both folders), unless the content is restricted, which is
refused. An overwrite always asks, rechecks the file after approval, and keeps
its mode; a new file gets the usual permissions (the umask). A routine's run
asks for any other write as a chat does; runs that cannot ask a person
(a routine's sub-runs, one-shot runs) refuse any write that needs a card. Hosted homes have no disk route.

There is no raw byte mutation, terminal execution, binary or rich document
editor, or generic filesystem API. Hosted runs receive no local file authority.

## Attached folders

Attach a folder to make its data files a durable source:

```python
from daita import FolderSource

source = await agent.attach(FolderSource(Path("/data/sales"), name="Sales files"))
```

```bash
daita attach atlas folder /data/sales --source-name "Sales files"
```

Discovery catalogs the data files under the root (or under the optional
`subpaths`): csv, tsv, json-records, ndjson, and parquet files, and the folders
that hold them. The same containment rules as the session folder apply:
symlinks, special files, secret-like paths, and private Daita state are never
cataloged, and a root that contains private Daita state cannot be attached.
Each data file gets format, media type, size, a stat-based physical revision,
and its column schema. Other files are not cataloged; reach them through the
session folder. Discovery is bounded; a folder with more data files than the
limit, or too slow to finish within the discovery budget, is cataloged up to it
and its catalog sync is marked truncated. `catalog_search` finds files by name
or column, and declared catalog links can join a file to a database table.
Scheduled routines and background jobs can read an attached folder in their scope.

An attached folder answers from its files as they are now; the catalog does not
decide what can be read. Under full read access a run reads every data file
within the folder's `subpaths`, decided live from the file's format and path,
including files added since the last refresh. Under selected read access it reads
only the selected files. Other files are not readable through an attached
folder. `file_search` and `file_read` reach readable files by root-relative path;
`data_query` with `path_pattern` matches the folder's current files and reads
them as one relation named `data`; a combined `data_query` input takes the same
`path_pattern`. Every match must be readable in the run, or the whole read is
refused naming the file.
Attached folders are always contained to their root and are unavailable in
hosted compositions.
