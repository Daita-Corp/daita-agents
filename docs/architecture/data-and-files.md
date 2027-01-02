# Data, catalog, sources, local files and artifacts

> Contributor architecture notes, moved out of `AGENTS.md`. They describe the
> current design in detail. Code and tests win when they disagree; fix the note.
> The invariants in `AGENTS.md` are the hard rules. Everything else here can
> change through *Proposing architecture changes* in `AGENTS.md`.

Source types, the catalog, data queries and writes, folders and artifacts.

## Data, catalog and adapters

The source answers; the catalog advises. `daita.catalog` stores a normalized
entry for each resource of each source and implements catalog search and
inspection. Data code reads the source directly. No read, export or scope check
waits on a catalog entry or revision, and a missing, stale or unreadable catalog
never grants or denies access. The model sees source display names and table
names, never source, resource or relationship IDs: `CapabilityRegistry.resolve_call`
turns names into IDs where a call enters the runtime, and `model_tool_result`
renames the IDs in a result or drops those the run's scope does not name.

A `CatalogRelationship` belongs to one source. A `CatalogLink` is an
agent-owned declared reference between fields of two resources, possibly in
different sources, managed only through `Agent.declare_catalog_link`,
`remove_catalog_link` and `list_catalog_links`; no model tool declares links.
Declaration requires both resources and every paired field in the current
catalog. Links survive detach and reattach because source and resource IDs are
stable. Currency is computed, never stored: a link is current while both
sources are active and every paired field exists in a current tabular facet;
otherwise it is stale as `source_inactive`, `resource_missing` or
`field_missing`. Unrelated column changes keep a link current. The catalog
service merges current links with source relationships in one edge set, labelled
`provenance: "declared"` with `cross_source`, for search neighbours, schema
slices and traversal; sources joined by current links form one join group, so
`cross_source_unsupported` remains only for seeds with no linking group. Links
are read fresh for each projection, outside the per-source index cache. Readable
and run-scope filters apply to both link endpoints, so a projection never
crosses a resource outside scope. No model tool traverses the catalog.
`catalog_describe` lists each current link leaving the
table it describes, by name, when the run may read the far endpoint. Each
relationship carries `from_row_estimate` and `to_row_estimate` when the catalog
has them. For a table with key-like columns (a name ending in `_id`, `_key`, `_code` or
`_uuid`, or a unique key other than `id`), `catalog_describe` also lists up to
eight `link_candidates`: columns of readable tables in other sources with the
same name or a matching `<name>_id` to `id` pairing and a compatible type, not
already linked, with `status: "unconfirmed"` and the far table's
`to_row_estimate`. A candidate is a hint. It grants no read authority and is
never declared or stored.

`catalog_search` always asks both the catalog and the live source, through
one bounded lookup of table and column names (`pg_class` and `pg_attribute` in the
configured schemas, `sqlite_schema`, a file listing), and merges compact hits marked
`seen_live`. `catalog_describe` takes one name and reads the live source: native
column types, enum values, keys, comments, a partitioned table as one table with a
child count, and row estimates. A schema or folder name lists what it holds, capped
at 100. A cached description answers only when the source cannot be reached, and says
so; a table the live source no longer has is unknown even if the catalog remembers
it. SQLite lets text sit in a number column, so a live SQLite description adds a `note`
to each such column, and a search hit to its table, with the count and one value. Each
lookup checks the first 100,000 rows per table for at most half a second in all; a view,
or a check that fails or runs out of time, gets no note. The query `*` lists every name in scope, up to 200, without columns: backends take
`search_names` with no words as "all of them". A search asks the source for one hit more
than its limit, so `truncated` is true whenever something was left out. A failing catalog leaves both tools answering from the source.

Both tools label look-alike tables (`catalog/labels.py`): within one source, tables whose
core name tokens are similar and whose columns overlap get an advisory `status`
(`canonical`, `likely_stale`, `deprecated` or `unknown`), short `evidence` and
`look_alikes`. Evidence is row estimates, inbound foreign keys, and a table comment or a
current single-table note that matches a deprecation phrase, which marks the table
`deprecated`; the last analyze is shown but never decisive. Facts come live from
`sources/types/postgresql/postgresql_query.py`, so tables past a truncated catalog are labelled too.
`catalog_describe` runs one extra live name search to find look-alikes and answers
unchanged if it fails. Nothing is hidden or reordered, no record shape stores a label,
query history is not used, and labels appear only in tool results, never in the prompt.
For live PostgreSQL foreign keys, `catalog_describe` relationships also carry
`cardinality` (`one_to_one` or `many_to_one`) from the unique indexes.

PostgreSQL discovery lists every relation kind from `pg_class`: tables, partitioned
tables and foreign tables as `TABLE`, views and materialized views as `VIEW`. A
partition folds under its parent when the role can read an ancestor in the source's
configured schemas; otherwise it is listed as its own table, so a role granted only a
child partition can still find it. It keeps every column whatever its type, with its
`format_type` and comment. A composite primary key shows only when the role can read
every column of it; a readable unique key still appears.

Attach never fails on size. `ResourceAdapter.reconcile` is names first: it yields
one INVENTORY batch listing every object, up to `DiscoveryRequest.max_inventory`
(1,000,000), then DETAIL batches that describe at most `max_resources` (1,000)
tables, 512 columns and 256 indexes per table, and 2,000 relationships; PostgreSQL
stops reading table detail after 60 seconds. A listed table without detail is
cataloged by name only, still readable and describable through the live tools, and
`CatalogSync.truncated` means the source's catalog lacks some detail (or the
inventory hit its cap): after a commit it is also true while any row of the source
still has only a name, so a fill pass that has not finished leaves it set.
A primary key shows whole or not at all, and an index or foreign key that names a
cut column is dropped. `source_directory` adds `catalog_partial` for a truncated
source: the catalog lists every object but describes only some, so the model reads
the rest live. A table with only a name cannot take a note.

The catalog stores one row per resource (`catalog_resources`, with `detail` marking
inventory or complete), one per relationship, a `catalog_search` row per table
(its normalized words in one column matched by `LIKE`; ranking stays in Python, so
SQLite and PostgreSQL rank alike), a change log, and one state row per source. A
pass commits in one transaction, so a reader sees the whole old catalog or the
whole new one. An unchanged table is never rewritten: a re-read writes only its sync
and state rows. A table missing from a complete inventory is removed; a truncated
inventory removes nothing, and a failed pass commits nothing. Syncs are pruned to
the newest 20 per source, the change log to 90 days or 10,000 rows per source.

PostgreSQL discovery sends five tagged statements however many tables there are:
resources, bulk columns, bulk indexes, relationships and estimates. The two bulk
statements read through a server-side cursor in batches of `_BULK_FETCH_ROWS`, and
rows are grouped by table in Python so only one table's raw rows are held. Each
batch is a round trip, so the batch size sets how latency scales with catalog size.
They share their SQL fragments with the single-table `COLUMNS_SQL` and `INDEXES_SQL`
that live describe uses, so the two cannot drift. Each bulk read runs in a savepoint
with the time left in the discovery budget as its timeout, rather than the 8-second
command timeout, because one statement now reads what a thousand did. The column read
stops with a quarter of the budget left, so the tables whose columns arrived can still
get their indexes. When the budget ends a read, the table in progress is dropped and
the tables before it are kept with both their columns and indexes, so a kept table
never shows a falsely empty index list.

The catalog is kept current by the keeper (`hosting/keeper.py`), one task per open
agent. The catalog is read on attach and on an explicit `Agent.refresh_source`; after
that the keeper probes each source cheaply (`SourceOperation.CHANGE_PROBE`: a token per
scope) and reads only the scopes whose token moved, committing the new tokens in the
same transaction as the read, so an interrupted read is simply read again. The probe
interval starts at the type's `min_probe_seconds`, doubles after each unchanged probe
up to `max_probe_seconds` and resets on a change or a use; two failed probes mark the
source unreachable and one success recovers it. Due times are wall-clock times, so
sleep and restart catch up. A run start (every origin), `Agent.catalog_status(check=True)`,
a lookup miss or a missing-object error, damaged catalog rows and the permissions
screen (which waits at most 2 s) are triggers; a type with no probe is only fully
rechecked on its `full_check_seconds`. While a source has resources without detail the
keeper describes more of them in passes of 1,000, and the daily full check records
`missed`, the changes no probe flagged. `Agent.set_keep_current(source_id, False)`
stops all of it for a source; an explicit `Agent.refresh_source` still works.

Keeper reads take no execution lease and run under the source management lock, with
`_source_commit_lock` for the commit only. A person's attach, edit, detach, refresh
or permission change first cancels a keeper read in flight. Upkeep is never background
work for the host's idle policy and never sets a wake time. An unchanged probe
rewrites the stored source state at most every 10 minutes. The probe is one bounded
read-only statement or stat walk that reports names and hashes only, ignores the read
scope and fails with a stable error code. PostgreSQL has one token per configured
schema the role can use, covering what a revision stores and what the role may read,
so a grant or revoke moves it but row counts and statistics do not. SQLite has one
token from `PRAGMA schema_version` and the file's identity. A folder has one token from
a stat walk over the files discovery would catalog. `Agent.catalog_status` reports
`current`, `updating`, `unreachable`, `paused` or `not_checked`, with the described and
total counts; `Agent.catalog_changes` lists recent changes; `daita sources` and the
TUI sources screen show them, with a Keep current switch and Check now.

A refresh runs under the source management lock. `_source_commit_lock` covers
only the commit, so a revoke does not wait for discovery. Permission apply
revalidates current facts rather than a catalog generation, so a sync between
preview and apply does not force a new preview.

`Agent.check_source(source_id)` asks the live source and returns a `SourceHealth`:
whether it is reachable, the role Daita connects as, `read_only`, and a warning
for each broad grant (superuser, row-level-security bypass, role or database
creation, membership in broad built-in roles, tables the role can change, create
rights in a configured schema). SQLite and folder sources report only
`read_only`. It
takes no lock and no lease, and an unreachable source is an unhealthy result with
an error code, not a raise. The result is not model-visible and not stored.
`/sources` shows it for the selected source, attach shows it, and the host
serves it at `POST /sources/{source_id}/check`.

`Agent.check_link(from_source_id, from_table, from_columns, to_source_id,
to_table, to_columns)` and `Agent.check_catalog_link(link_id)` return a
`LinkCheck`: how well two key columns join, from a bounded read of each side's
distinct keys (`domains/data/key_read.py`). Each side goes through the normal
read path, with the same scope and read policy as `data_query`, and takes the
source's admission permit; no catalog entry is needed. `match_rate` is the share
of distinct non-null `from` keys found on the `to` side, with both key counts,
the matched counts and the key types read (so `"1"` against `1` shows). A side
that hits its bound (50,000 keys, 16 MiB, 10 seconds) sets `from_truncated` or
`to_truncated` and makes the result `partial`. An unreachable source, an
unknown table or a refused read is a result with an `error_code`; only an
unknown or detached source, or an unknown link id, raises `ValueError`. It is
on demand, not a model tool, and the host serves it at `POST /links/check` and
`POST /links/{link_id}/check`.

Opening a home decodes no catalog rows. A read skips a catalog row that cannot be
decoded as if it were absent, so reads and approved writes continue; when a
the keeper reads each source whose row was skipped in full on its next pass, and
that read rewrites the row. A lookup that finds the catalog unreadable asks the keeper
the same way. A `semantic_save` on a table with no catalog
entry, or with only a name, is refused with `semantic_unknown_resource`, which says
reads are unaffected.

A note's currency is computed at read time from what it names, so nothing renews it.
A catalog commit carries notes across a proven rename in its own transaction: the same
non-null `source_object_id` under a new name on a complete listing, or, while that
object ID holds, the same column ordinal under a new name. It rewrites only the note's
subject and bindings, keeps stored field types (so a rename plus a retype still reads
as stale), leaves an older binding's revision alone, skips a note it can't decode or
rewrite, and never touches read or write scopes. The change log gets one `changed` row
with both names. A current note naming no field adds a `changed` sentence to
`catalog_describe` when the change log can't show that only columns were added since
the note's revision; key history isn't stored, so any other structural change counts.

`project_work_board` computes one Needs you card per table with stale notes, at most 5
per agent, ranked by reads in the last 30 days; the rest count as truncated. Those
counts come from a read-only scan of saved `data_query` calls, matched by table name in
the SQL text, done at most hourly per open agent and only while stale notes exist. The
host notifies only for a table read in the last 7 days. The card writes nothing and sets
no wake time.

`daita.sources` implements source admission, containment, discovery,
freshness checks, and I/O. It holds the shared records (`models.py`), protocols (`protocols.py`), the
type registry (`registry.py`), shared write errors (`errors.py`), the backend
protocol each operation takes (`backends.py`), the discovery base and helpers
(`discovery.py`) and the conformance kit (`testing.py`); each built-in
type is one package under `sources/types/` (`sqlite`, `postgresql`, `folder`,
`http`), declared once in its `source_type.py` as `SOURCE_TYPE`. Importing `daita.sources` loads no type package, so no driver; the
request and result types the protocols name stay in the data domain and are
reachable from `daita.sources` by name.

`SourceType.backends` builds one backend per declared operation and checks that
each has its protocol's methods (`OPERATION_BACKENDS`), so a backend of the wrong
shape fails when the agent is composed. `DiscoveryAdapter` gives a discovering
type the request checks, one pass at a time under a lock, the closed state and
inspects served from the latest detail; a type writes `_discover`, `health` and
`_release`. `plan_detail` chooses what a pass describes (a prefix of the listing,
previous detail kept outside the refreshed scopes, or a fill), `detailed_entry`
builds a described entry and its revision, and `references` turns a foreign key
into a `REFERENCES` relationship. SQLite and PostgreSQL use all of them; folder
uses the base and `detailed_entry` but plans its own detail, because it also
budgets parent folders and keeps a file's schema by its physical revision.

`daita.sources.testing` ships with the wheel and needs no test framework.
`assert_source_type(source_type, factory)` attaches a source seeded with the
standard dataset (`customers`, `orders`, one foreign key, one view; `seed_sqlite`,
`seed_folder`, `standard_sql`) to a throwaway agent and runs the contract of each
declared operation; an operation without a contract fails. It first checks the
type's settings: every declared driver imports, read capacity is positive, its
limits resolve from a default `AgentConfig`, and a host without local files omits
it exactly when it reads local files. The factory returns a
`SourceFixture`: the source, the catalog names of the two tables, and, for
`CHANGE_PROBE`, scripted mutations. `memory_source_type` is an in-memory type with
tabular reads only, for tests of types that have no SQL. When a type declares a
connect form, the kit also connects the attached source again from the form's
prefill and runs the form's test.
`daita.adapters` keeps MCP and local workspace code, plus aliases for the
source names it used to export. One composed `SourceTypeRegistry` per agent maps each
`adapter_id` to its factory, credential fields, read capacity, `SqlDialect` and
operation backends, and its `SourceFreshness` (probe interval bounds and the full-check period). `SourceOperation` names those backends: `SQL_READ`,
`TABULAR_READ`, `TABULAR_EXPORT`, `RELATIONAL_WRITE`, `FILE_SEARCH`, `TEXT_READ`, `PATH_QUERY`, `LIVE_LOOKUP`, `CHANGE_PROBE` and `FETCH`;
every operation except `TABULAR_READ`, `FILE_SEARCH`, `TEXT_READ`, `LIVE_LOOKUP`,
`CHANGE_PROBE` and `FETCH`
requires a `SqlDialect`, checked at registration. `SourceType(sql_dialect="sqlite")`
still works: a built-in dialect's name resolves to its object, and an unknown name
is refused at registration.

Each type owns its settings, and shared code reads them without naming a type:

- `read_capacity(HostCapacityLimits)`: reads one source may run at once, an
  admission capacity (PostgreSQL's comes from `postgresql_read_capacity`).
- `limits(AgentConfig)`: the type's read limits; the composition hands the result
  to that type's backends as `SourceBackendContext.read_limits` (PostgreSQL's are
  `AgentConfig.postgresql_reads`, MySQL's `AgentConfig.mysql_reads`). Without a config the backends get `None` and
  use their defaults.
- `errors` (`SourceErrors`): person-facing guidance per error code (the TUI's
  refresh and check messages, `SOURCE_REFRESH_ERRORS`), short titles for failed
  tool cards, and the codes meaning a read ran out of time, after which a chat's
  `data_query` offers a background job. `SourceTypeRegistry.errors()` merges them;
  the data domain adds its own deadline and the local file-query worker's.
- `requires` (`SourceRequirements`): driver modules and the extra that installs
  them. `SourceType.driver(module)` imports a declared one; a missing one raises
  `ImportError` naming `pip install '<extra>'`, or the repair command when the
  driver ships with Daita (`asyncpg`, `duckdb` and `httpx` do).
- `local_files`: the type reads the computer's files. A registry built with
  `local_files=False` (hosted compositions) skips such types, built-in or passed
  in `AgentConfig.source_types`, so their stored sources stay unavailable.
- `creates_tables`: the write backend also takes schema statements, so `data_write` is
  offered on a fully readable source before any table has a write scope.

A stored source whose type is not registered stays listed
but unavailable: it gets no tools or source capacity, and refresh or edit fails.
Pass the composing `AgentConfig` to `Agent.delete` so credentials of its source
types are removed too. PostgreSQL read diagnostics (found through the type's `read_diagnostics`) and update
readiness remain PostgreSQL-only public conveniences. SQLite paths must be absolute and bounded, and a file
inside the folder of agent homes is refused at discovery with
`sqlite_path_private_state`, since that is Daita's own state (the rest of the state
root is allowed: `daita demo` keeps its sample database there). Local
workspace access uses only admitted relative logical paths and rejects
symlink, traversal, secret-file, and special-file access. PostgreSQL and MCP
credentials remain secret references and are resolved only at the integration
boundary.

The read policy belongs in `daita.domains.data.sql`; connector guardrails still
apply during execution. The data domain calls `validate_read`
(`sql/read_validation.py`, parsing in `sql/analysis.py`) once per statement, before
any source I/O, with the source type's `SqlDialect` (`sources/dialects/`). The
policy names no engine. Each dialect is a frozen record whose every field is
required: the name the model sees, display name, sqlglot dialect, SQL size limit,
quote character, `fold` (the catalog spelling scope checks hash) and
`reference_key` (the key that dedupes references and matches CTE names), the fixed
relations a read names instead of catalog tables, whether `EXPLAIN` may run, a
`ParameterStyle` (`QMARK`, `DOLLAR_NUMERIC` or `NO_PARAMETERS`: placeholder count,
checks and the model-facing hint in the `parameters` schema text), and hooks for
what differs by engine: `analyze`, `prepare_parse`, `unresolved_function`,
`server_resolved` (operators, `x.name` reads and written calls the live server
resolves), `check_relation`, `function_issues` and `function_lookups`. DuckDB's
`analyze` is the folder and combined-read contract below (fixed relations, an
allow-list of functions, no external literals, canonical SQL that is what runs);
`validate_duckdb_read` applies the same rules to a combined read's aliases and
scratch tables. Model-facing `dialect` values stay the dialect names
(`sqlite`, `postgresql`, `duckdb`), and `SQL_READ_DIALECTS` is those names.
The backend receives the result as a `CheckedRead`, runs its
canonical SQL and never validates again. It does recheck the source's stored read
scope at dispatch, because the runtime prepares a read before it takes the source
permit, so revoked permission still stops a queued read. SQL that cannot be parsed is refused with
its position and never run. Policy allows one `SELECT` or `WITH` statement, with
no data-modifying CTE, `SELECT INTO` or locking clause. A source read in full
(`unrestricted_source_ids`) admits any relation the engine resolves in its
configured schemas, and system catalogs. A SELECTED or narrowed scope folds each
name, hashes it forward with `catalog_resource_id` and tests the listed IDs, with
no catalog lookup, and refuses system catalogs. A relation in another schema is
refused naming the schema. A refused name returns `resource_read_not_allowed`, with
close names from the catalog when it has them. A result's classification comes from its source's
registration, never from catalog resources. The source reports everything else:
a missing table or column comes back as `query_invalid` with the server's message,
hint and position. Other failures cross by SQLSTATE category only, because their
text can echo a value (`postgresql_query.py`, `sqlite_query.py`).

PostgreSQL connections work through transaction poolers (PgBouncer, Supavisor),
where consecutive transactions can reach different server sessions. Every setting
is transaction-local (`set_config(..., true)`), and connections use unnamed
statements (`statement_cache_size=0`), because a named one would collide with, or
run, another client's statement of the same name on a shared session. asyncpg's
own type lookup replaces the unnamed statement and a cursor binds without
parsing again, so every cursor's statement is prepared after its types are known:
reads by their shape statement, discovery and writes through `prepare_for_cursor`.
Discovery and live lookup read statistics times through the `pg_stat_get_*`
functions, which managed roles keep when the `pg_stat_*` views are revoked.
`docs/POSTGRESQL_SOURCES.md` is the user contract for hosted services.

MySQL and MariaDB share the `mysql` type (`sources/types/mysql/`), driven by
aiomysql over PyMySQL from the `mysql` extra. Its reads go through the shared
`RelationalReadBackend` and its discovery through `InformationSchemaReconciler`
(`sources/relational.py`); the engine supplies sessions and error classes. Every
connection sets `sql_mode` and `utf8mb4` itself, drops the multi-statement
flag, and refuses before authenticating when TLS is required and the server
offers none. A read is `START TRANSACTION READ ONLY` with
`max_execution_time` (MySQL) or `max_statement_time` (MariaDB, errno 1193 on
the first) and a client deadline. Names are not folded: the configured
database comes first in `schemas`, and an unqualified name means it. The
dialect binds `?` in order and turns it into the driver's `%s`, only when
there are values. `docs/MYSQL_SOURCES.md` is the user contract.

PostgreSQL reads run in a read-only transaction with `search_path` pinned to the
source's configured schemas; `pg_catalog` stays implicitly first. With one schema
an unqualified name means that schema, and with several it is refused with
`unqualified_relation`, listing candidates in the run's scope from a live lookup.
SQLite tables have one identity per name: `native_identity` is the folded
`main.<name>`, and `name` keeps the declared case. Functions in `*_to_xml*`,
`cursor_to_*`, `ts_stat` and `ts_rewrite` are refused in every scope, because they
run SQL the parser cannot see. For the rest, one tagged `pg_proc` lookup in the
read transaction allows a called name only when it is in `pg_catalog`, no overload
of it is volatile (except `random`, `clock_timestamp`, `timeofday`,
`gen_random_uuid` and `timezone`) and, for an unqualified call, no schema on the
path has a namesake. The same lookup covers `x.name` and `(x).name`, which
PostgreSQL resolves to `name(x)` when `x` has no such column: such a read is refused
if `name` takes a row and is outside `pg_catalog` or volatile, even when a real
column has that name. SQLite keeps its `mode=ro` connection and authorizer, which
also refuses `load_extension`. Do not duplicate any of this in a generic policy
layer.

A single-statement `data_query` read may return advisory `warnings`
(`sql/query_checks.py`): a fan-out (`SUM`, `AVG` or `COUNT(col)` over a one-to-many
join, with keys from a live describe of the joined tables, at most 4), duplicate
primary-key values in a joined, non-aggregated result, and an explanation of an empty
result from one bounded probe (min and max of a range-filtered column, or up to 10
distinct values of an equality-filtered column) that runs through the normal read
policy. Checks run only when triggered, share a 1-second budget inside the read's
deadline, and any failure is dropped; they never change or block a result.
Multi-statement, combined and folder reads are unchanged. The fan-out check shares
`select_equalities` in `sql/duckdb_read.py` with the combined-query join checks below.

A multi-statement `data_query` returns one entry per statement. A statement the
source fails, that the call's deadline leaves no time for, or that does not parse gets a
`failed` or `not_run` entry with its error, and the call is marked truncated; the others
keep their results. The call fails as a whole when no statement succeeded, or when the
read policy or the run's scope refuses any statement that parses.

`data_query` with `inputs` routes to `data.query_combined`, a foreground-only
read that joins one to sixteen inputs (two to sixteen without a scratchpad). The model names each source by display
name; the runtime resolves it before the data domain sees the call. Each SQL input
`{alias, source, sql}` takes the single-source path unchanged: run scope, the read
policy for the source type's dialect and that type's registry backend. A
folder input, which must be an attached folder, adds `path_pattern` and takes the
folder route below. A tabular input `{alias, source, table, columns, filters}`
names one table of a type that declares `TABULAR_READ`; it takes the same
run-scope and stored-permission checks; the catalog only advises, so an unlisted
table or column is the source's to serve or refuse (`tabular_columns_unavailable` when it returns other columns), and
filters are only AND-combined `eq`, `in`, `lt`,
`lte`, `gt` and `gte` on scalar values. Its backend receives one
`ReadTabularRequest` and returns a `BoundedResultProjection`.
It serves types without SQL; the built-in types read through SQL inputs instead,
which can aggregate before the join. A type with `TABULAR_READ` but no `SQL_READ` is usable
only as a combined-query input; single-source `data_query` is refused for it,
and `data_query` is offered only while a source with `SQL_READ` is in scope.
A run withholds the `data_query` routes no in-scope source can serve: export
needs a `TABULAR_EXPORT` source and `path_pattern` needs a folder source.
A tool definition describes only the routes its run admits.
Inputs share one budget (`COMBINED_QUERY_TOTAL_MAX_ROWS`/`_BYTES`) enforced
while they read: sources read concurrently, one input at a time within a source
(the call already holds one admission permit per source), each read granted an
equal share of what is left. An input that overflows its share is read again
alone with what the finished reads left; one that still does not fit refuses the
whole call with `combined_input_truncated`, so no join ever sees incomplete
input; an input with no rows still joins and aggregates. The first failing input
cancels the rest and its own error is returned, with the alias in its details
as `input_alias`. The budget is 50,000 rows and 32 MiB for all inputs together;
SQLite stops fetching at its byte share and PostgreSQL prefetches at most 256
rows, so a read does not hold much past its share. Inputs are read separately
(`rows`, `read_at` and `read_ms` per input, `read_consistency` in the result),
not as one snapshot. The result also carries the worker's `join_checks` and
advisory `warnings` (unmatched keys, key types of different families, an
unfinished check). After the result is safe, the worker measures each
`a.x = b.y` equality in the combining query: both key types, both row counts and
the rows with no match on the other side and how many of those would match
ignoring case and surrounding spaces, within one five-second budget
(`equality_joins` in `sql/duckdb_read.py`, `_send_join_checks` in
`adapters/local_file_query.py`). A check that fails or runs out of time leaves a
gap and the status `partial`; it never changes or blocks the result. The
combining `sql` is one DuckDB SELECT or UNION validated before execution to
read every alias and nothing else: no table functions, file, HTTP or extension
access. It runs in the same private DuckDB worker as folder-source SQL, one
query at a time; a concurrent call waits for the worker. The result carries the union of input tables, the highest input
sensitivity and per-input lineage (`source`, `read_at`, and `canonical_sql`/`sql_fingerprint` for SQL inputs or
`columns`/`filters` for tabular inputs). Declared catalog links
inform discovery and join paths only; they grant no read authority.

The scratchpad (`domains/data/scratchpad.py`, `domains/data/scratch_query.py`)
is working space for one piece of work: one area per conversation (chat and
one-shot runs), per job (its main runs and sub-runs share it) and per routine
occurrence, each one DuckDB file under `<home>/scratchpad/<area>/`, created on
first use. `data_query` reaches it three ways, all through `CapabilityRuntime`
and the private file-query worker with its locked security profile (no
extensions, no outside files):

- `save_as=<name>` on any `data_query` read (single-source SQL, `path_pattern`,
  combined `inputs`, or scratchpad SQL) keeps the complete result as a table
  and returns a preview. A source result is read whole within the mode's save
  budget (`ModePolicy.scratch_save_rows`/`_bytes`: 50,000 rows or 32 MiB in
  chat and one-shot, 100,000 or 64 MiB in jobs and routines) and refused with
  `scratch_save_too_large` past it; folder files go straight from the files
  into the area's database. The area itself is bounded by
  `ModePolicy.scratch_area_bytes` (256 MiB, or 1 GiB in jobs and routines):
  a save that would pass it is refused with `scratchpad_full` and keeps the
  table it would have replaced.
- `source=scratchpad` runs one DuckDB SELECT over the area's tables and the
  `scratch_tables` relation (name, row count, columns, read time, sources),
  with `output=csv|xlsx|arrow` exporting the result as an exact artifact.
  `scratchpad` is a reserved source name. Exports are withheld while no
  attached source supports them, and the sentence describing `output` is a
  note on the export route, so such a run is never told about them.
  Scratchpad SQL cannot introduce values, so an export is never a table the
  model typed; `file_write` with a `.xlsx` name makes that workbook instead.
- A combined input `{alias, artifact_id}` reads a CSV or Parquet artifact, and
  the combining SQL may also read scratch tables, so one input is enough. An
  input that names the scratchpad itself is refused with that rule. A
  folder input's `sql` defaults to `SELECT * FROM data`. An input too large
  for the join's shared budget is refused with `combined_input_truncated`,
  whose recovery suggests saving each input with `save_as` first: each save
  has its own allowance.

Each table's record lives inside the area's own file: which run and call made
it, its SQL, its sources, its sensitivity and its lineage (the source tables or
files read and when). Results name every scratch table read with its
`read_at`, the oldest read of its inputs, so the model sees how old the copy is.
A run sees, reads and replaces only tables whose every source is in its scope
(invariant 6); other tables are not in its SQL at all. A result is classified
by the higher of the tables' stored labels and their sources' current ones.
Saves are working data inside Daita, not external effects, so they need no
approval.

Retention runs on the agent clock: a conversation's area is deleted after 7
days without a run in it (`SCRATCH_IDLE_SECONDS`) or when the person clears the
conversation history, a job's area when the job
ends for good (not when a limit stops it, since an answer can resume it) and an
occurrence's when it is final. Past `SCRATCH_TOTAL_BYTES` (2 GiB per home), the
least recently used areas go first, never one in use by a running run, a live
job or an open occurrence. One asyncio lock per area makes a job's runs and
sub-runs take turns in their shared area; the single writer owns every lock.
Removal renames an area to a tombstone first, so an interrupted removal is
finished by the next sweep. Areas are disposable: an area with another format
marker, or one DuckDB cannot open, is deleted and recreated, never migrated,
and nothing about the scratchpad is in the home release contract. What is worth
keeping becomes an artifact; the scratchpad is never a second source of truth.
Python reads scratch tables through `tools.call`/`tools.capture` of
`data_query` with `source=scratchpad`; there is no DuckDB file in the sandbox.

An artifact keeps its sources in `resource_bindings`, and an artifact input is
refused when a binding is outside the run's scope (`resource_read_not_allowed`).
For that to hold through Python, the data controller records every read's
source tables in the result's `sensitivity_provenance` as `lineage`: a source
read's own tables, each combined input's, and those behind any scratch table or
artifact input it read. The model sees source names, not these IDs. The
analysis domain gathers `lineage` from each child read and tool-result input,
and the bindings of each artifact input, for the whole Python run, and every
artifact the run saves carries them (at most 64, the same bound as a scratch
table's lineage). An artifact with no bindings is read like any file.
`file_read(name=…)` previews the agent's own outputs without this check.

PostgreSQL metadata shows only what the source's role can read. `pg_class` and
`pg_attribute` list everything, so discovery, the schema probe and live lookups all build on
the shared `READABLE_*` SQL in `sources/types/postgresql/postgresql.py`. A name the role cannot use only
misleads the model; the role remains the boundary either way.

Data capabilities are reads except for `data_write`, backed by PostgreSQL, MySQL and
SQLite: one `INSERT`, `UPDATE` or `DELETE` on one table with a write scope. Four rules hold for every
source type: run what was checked, ask the source, verify the effect, and refuse by
principle. The refusals are the fixed list in `docs/RELATIONAL_WRITES.md`; when a
statement misbehaves, ask which rule failed instead of adding a refusal.

The flow and the seam are shared, and a source's language stays in its adapter.
`domains/data` owns approval, receipts, scopes and comparing evidence, and never reads
SQL. A source implements `RelationalWriteBackend`:

| Method | Returns |
| --- | --- |
| `describe` | `WriteFacts`: target, operation, columns, read names, and an opaque `statement` only that adapter reads. Parses for early errors, before any I/O |
| `preview` | `WritePreview`: count, identity digest, sample, warnings and `verification` |
| `apply` | `VerifiedEffect`: what happened, with commit certainty |

PostgreSQL and MySQL implement it, and the flow names no engine.
`sources/types/postgresql/postgresql_write_sql.py` owns PostgreSQL's
language: early refusals, the `RETURNING` Daita adds, and the `SELECT` derived from the
statement. A write is one call: `mode` defaults to `apply`, whose side-effect preflight
previews and builds what the approval card shows. After approval the runtime runs the
preflight again and refuses a drifted preview, then hands the approved preflight to the
executor (`ToolExecution.approved_preflight`). `mode=preview` routes to the read-only
`data.preview_write`.

Both preview and apply first run `EXPLAIN (FORMAT JSON, VERBOSE)` on the exact text plus
`RETURNING`, and refuse unless every `ModifyTable` names the one approved operation and
table. That takes `ROW EXCLUSIVE` on the table even when read-only, so it runs in a
savepoint that releases the lock before the derived `SELECT`.

In the write transaction the backend (`sources/types/postgresql/postgresql_write.py`) re-reads the one
target table, locks existing target rows, reruns the derived `SELECT` and compares the
row digest (`ctid`, `xmin` and, when nothing varies, new values), structure digest and
count with the approved fingerprint. It then runs the statement and compares what
`RETURNING` reports with the locked read, using an order-independent digest, and rolls
back on any difference. A row's identity is `ctid` for a `DELETE`, or the first unique
not-null key the statement does not assign and, for an `INSERT`, lists; without one the
level is `count`. `xmax = 0` tells inserts from updates, and only on an `INSERT`: on a
plain `UPDATE` it means nothing. A statement varies when the function lookup finds a
non-immutable function or the parser finds a SQL time keyword; its sample then shows new
values as computed, since the runtime rechecks the whole preflight after approval. An
updated row's sample carries `key`, the old values of the key `shown_row_key` picks for
both sources; with none it can show, the preview warns `updated_rows_not_identified`.
Receipt reservation and
finalization stay in `CapabilityRuntime`, and nothing is retried or replayed. Just
before the statement, apply notes the transaction's id and the server's start time.
When the commit's answer is lost it reconnects and reads `txid_status`: committed is
a success, aborted is `write_not_committed` (`not_applied`), and an unreachable or
restarted server leaves it uncertain.

The derived `SELECT` is rendered from a parse tree, so it is a claim, and a wrong one
fails preview or fails verification. sqlglot cannot render `E'...'` faithfully, so those
literals are kept out of the tree. Every other statement Daita sends is the model's exact
text. The function rule also checks each name written before `(`, because the tree renames
some calls, hides others and drops the case of a quoted one; reads keep their name checks from the parser, since `EXPLAIN`
expands views to their base tables.

`RelationalWriteScope` binds a table name, explicit `insert`, `update` and `delete`
operations, insert and update columns and a row limit, and reads no catalog.
Receipts from the removed tools (`data.update_rows`, `data.upsert_rows`) still decode, list
and resolve.

MySQL's backend (`sources/types/mysql/mysql_write.py`, language in
`mysql_write_sql.py`) keeps the same four rules without `RETURNING`, `ctid` or
`EXPLAIN` of a write. Preview runs the derived `SELECT` in
`START TRANSACTION READ ONLY, WITH CONSISTENT SNAPSHOT` (REPEATABLE READ), so
nothing locks or fires; whole rows are the identity. Apply connects with the
`FOUND_ROWS` flag, sets `innodb_lock_wait_timeout` and `lock_wait_timeout`,
reruns the derived `SELECT` with `FOR UPDATE` on the target and
`LOCK IN SHARE MODE` on every other query block, compares the fingerprint and
runs the statement once. `ROW_COUNT()` must equal the count the locked rows
predict (`server_affected_rows`: 1 per insert, 2 per changed upsert row, 1 or
0 per unchanged one). An upsert is also reread under share locks: each
incoming row must find exactly one row and no row two incoming rows.
Verification is always `count`. `REPLACE`, `IGNORE`, `RETURNING`, multi-table
writes, `ORDER BY`/`LIMIT` writes, an assignment reading a column assigned
before it, and an upsert with no fully listed unique key are refused, since
the preview could not be exact. When the account cannot see triggers or every
foreign key, the card warns without names (`triggers_not_previewed`,
`cascades_not_previewed`). A server-rejected commit (errno below 2000) is
`not_applied`; a lost connection during commit is uncertain, as the server keeps no
record to ask. Persisted names
stay as they are: the admission shape `preview_bound_postgresql_write` and the
remediation `attach_active_postgresql_source` are stored values, not engine
claims.

SQLite's backend (`sources/types/sqlite/sqlite_write.py`, language in
`sqlite_write_sql.py`) keeps the four rules without a derived `SELECT`. Preview runs the
exact statement under `BEGIN IMMEDIATE` and rolls back; apply runs it again, compares
the fingerprint and commits. Temporary triggers log each target row before and after,
and the `RETURNING` Daita adds says which of them the statement touched itself. An
authorizer that denies by default admits the described operation, table and `SET`
columns, records triggers and cascades, and refuses the rest. Verification is always
`rows`. A refused `COMMIT` that then rolls back is `not_applied`; otherwise it is
uncertain. POSIX drops all of a process's locks on a file when any descriptor to it
closes, so a write holds `SOURCE_FILE_LOCKS` for its transaction and a read takes it to
close its own descriptor (`close_source_descriptor`): never `os.close` a source file
directly.

It also takes the `SCHEMA_OPERATIONS` (`domains/data/sql/contracts.py`): `create_table`,
`add_column`, `create_index` and `drop_table`. They run and are fingerprinted the same
way without the row log, as the original text because the parser respells types, under an
authorizer that admits that change to that table plus SQLite's own `sqlite_*` steps.
`grant_facts` is always `None` for them, so no grant skips the card. `create_table` has
no scope to check: the card is the permission, so a name already in the file is refused
inside the transaction. Creating or dropping a table first ends the name's write scope
and its `TableWriteGrant`s in conversations and routines, in one state transaction
(`end_table_writes`) between the statement and its `COMMIT`: an interruption loses a
permission rather than leaving one behind. That transaction is `BEGIN EXCLUSIVE`, so no
reader can hold up the `COMMIT`. After the commit, `DataCapabilityDomain` calls the
host's `schema_changed`, which fits the table's stored scope to the change
(`_keep_permission_with_schema` in `hosting/sources.py`) and refreshes the catalog. A
failure there is reported in the output's `note`, never as a failed write.

The permission recheck before every write is shared (`sources/write_permission.py`).
So are the preview fingerprint an approval is bound to and the outcome a receipt
keeps (`sources/write_evidence.py`); an adapter only decides what a statement touched
and whether it committed.
A native write in a routine's sub-run is refused at once (`approval_unavailable`).
A job, its sub-runs and a routine's run ask, as a chat does. Full request
sensitivity must fit the source's classification. Other DDL, `TRUNCATE`, `COPY`, `MERGE`,
a statement's own `RETURNING`, chunking, automatic retry and replay are not supported.

## HTTP API sources

The `http` source type (`sources/types/http/http.py`) is a person-declared API plus a
download folder. Without an explicit folder, `EmbeddedAgent.attach` binds the
source (a `HomeBoundSource`) to a managed folder `<agent home>/source-data/<id>`;
`LocalWorkspaceBackend.open(source_data=True)` admits exactly such a folder,
whose ancestors are private state a contained root never reaches, and detach
deletes it through the type's `owned_folder`. Its registration stores the base URL, the folder, the auth
mode and the credential as a `SecretReference` URI (`credential_ref`, a declared
credential field), the read-style POST paths, the GET-only download hosts, a
per-source request pace and `maximum_outbound_sensitivity`. It adds no stored
record shape: an HTTP source is an ordinary `SourceRegistration`, and its
catalog rows are the folder's FOLDER and FILE resources.

Every operation except `FETCH` is the folder backend over the download folder:
`FolderBackend` takes an `adapter_id` and a `folder_of` mapping, and only the
built-in folder type serves the session folder. Discovery, probes, path
admission and private-state refusal are therefore exactly the attached-folder
rules. The type is registered only with local file authority, like folders.

`FETCH` backs `api_fetch` (`data.fetch`, `domains/data/fetch.py`), a READ
capability. The data domain binds it before any I/O: the source must declare
`FETCH`, the call names exactly one of `path` or `url`, a POST names a path and
a body needs a POST, the run must read the whole source (a fetch adds files),
and the run's request sensitivity must not exceed the source's
`maximum_outbound_sensitivity`, the same rule as an MCP binding's outbound
ceiling. The backend then rechecks the stored read scope and admits the target
from the stored registration only: the base host under its path, or a
download host over https; a POST only on a declared path. Redirects are
followed by hand, at most five, each target admitted again; a redirected POST
is never resent. The credential is resolved at the backend, sent only to the
base host, and scrubbed from error excerpts; results and receipts carry the URL
without it.

The response streams to a private partial file in the folder (descriptor
relative, `O_NOFOLLOW`, `O_EXCL`) under the response limit, then is linked to
its final name, which never overwrites. `records_path` keeps the exact JSON
beside an NDJSON file of its records; a ZIP keeps the archive and extracts its
data members under the extraction limits. A `.fetch` receipt beside the first
file records the URL, method, body hash, status, content type, time and each
file's hash. The result is self-classified with the source's sensitivity and
labeled `untrusted_external_data`. After a fetch the executor asks the keeper to
read the folder again. See `docs/HTTP_API_SOURCES.md` for the user contract.

## Reaching an API from a request

`api_fetch` routes by whether the call names a source (`mode_by_presence` on
`source_id`, which the model sends as `source`; presence routing accepts either
name). With a source it is `data.fetch`, above. Without one it is
`data.fetch_url` (`domains/data/fetch.py`), which reads one keyless URL in the
current run and returns 16 KiB of its text from `offset`, with `next_offset`
when there is more (`fetch_url_text` in `sources/types/http/http.py`). Everything it
returns stays in the conversation, so the page matches `data_query`'s 16 KiB;
HTML is read up to 1 MiB and reduced to plain text before it is cut. It allows
https only (http on loopback) and no credentials in the URL, refuses a query
value that looks like a key before any card
(`security.looks_like_secret`), and follows redirects only within the URL's host. That
route is a `CHANGE_INFRASTRUCTURE` capability with no receipt: allowing a new
host widens what the agent can reach, so the first call to each host in a run
shows an approval card, and the data domain's `ApprovedHosts` (in memory, per
run) lets later calls to that host, such as further pages, through without one.
`api_fetch` stays pinned with this route; the registry allows a pinned effect
only for `CHANGE_INFRASTRUCTURE` and `START_JOB` (`job_start`), and every other
effect stays on demand. The
data domain admits the route only in runs a person started, wherever the HTTP
source type is registered. Nothing is attached or saved. A response can be
computed on with `python_execute`, which takes the call's `result_ref` as an input
(`analysis_input_capability_ids`). Code in a cell cannot call this route, so a new
host is never reached without its card. An HTTP 401 or 403 points the model at
`source_connect`.

Every type declares one `SourceConnectForm` on its `SourceType.connect`
(`sources/registry.py`), and every surface connects, tests and edits through
it:

- `settings`: the settings an agent may fill, each a JSON schema, and
  `required`. `build` turns settings, a display name and a credential reference
  into the type's source; `credential_label` names its one secret and
  `needs_credential` says when the settings need it.
- `agent`: whether `source_connect` offers the type. HTTP, PostgreSQL and MySQL do;
  folders and SQLite do not, because a person picks local paths.
- `fields`: what a person sees for every setting (`SourceFormField`: title,
  help, placeholder, default, kind, `visible_when`, `editable_after_create`).
  The kinds are `text`, `path`, `secret`, `enum`, `list`, `number` and
  `boolean`. A field may be person-only: HTTP's `requests_per_minute` and
  `public_network_only` (PostgreSQL and MySQL) are not in `settings`, so the model never
  sees them. One `secret` field describes the credential; it is never a
  setting, and settings that name it are refused (invariant 8). An `enum`
  field takes its options from its JSON schema.
- `shortcut`: a pasted connection URL to settings plus the secret it carried
  (PostgreSQL's `postgres://` parser lives here, not in the TUI).
- `test(settings, credential, secrets)`: checks the source is reachable and may
  return choices for one setting (`SourceTestResult`, `SourceChoice`).
  PostgreSQL lists the schemas a person can read, SQLite opens the file
  read-only, a folder must be one a person may give, and HTTP only validates:
  nothing is fetched before the person connects it.
- `from_configuration`: a stored configuration back to the settings that
  connected it, to prefill an edit. The credential is not one of them; an edit
  without a new credential keeps the current one.

`SourceConnectForm.source(settings, name, credential, secrets)` checks settings a
person gave against the fields (unknown or missing settings, each value's kind,
and that a `path` is absolute, since a host serves clients in other folders),
then builds the source. The generic API on `Agent`, `EmbeddedAgent` and
`RemoteAgent` goes through it, keyed by adapter id:
`connect_source(adapter_id, settings, *, credential, name)`,
`test_source(adapter_id, settings, *, credential)`,
`edit_source_settings(source_id, adapter_id, settings, *, confirmation_handler,
credential, name)` and `replace_source_credential(source_id, credential, *,
confirmation_handler)`; secrets are stored first with `store_source_credential`.
An edit refuses a changed field its form marks not editable after create, and a
type whose sources keep their own data folder (HTTP) cannot be edited. The host
serves them at `POST /sources/connect`, `POST /sources/test`,
`POST /sources/{source_id}/settings` and `POST /sources/{source_id}/credential`;
there are no per-type source routes. `Agent.attach_sqlite`,
`attach_postgresql`, `probe_postgresql`, `edit_sqlite_source`,
`edit_postgresql_source`, `store_postgresql_password` and
`delete_postgresql_password` remain as thin wrappers over the generic members,
on `RemoteAgent` too (`CLIENT_WRAPPER_MEMBERS`). The conformance kit connects a
stored source again from its form's prefill and runs its test.

The TUI and the CLI render the form, so a new type needs no surface code. They
reach it only through the public `SourceType.connect`, and the form holds the
rules both share: `parse_text` reads typed text by kind (a `path` is expanded
and made absolute, a `number` must parse, a `list` takes comma-separated text or
repeated values, a `boolean` takes true/false, an `enum` one of its options),
`settings_from` lays entered values over a pasted URL's settings over each
field's default and drops hidden fields and the secret, `missing` names unset
required settings, and `preselected` decides which of a test's choices start
ticked: the `suggested` ones while the entry still equals the field's default;
otherwise the entered values the test offers, then the suggested ones, then
everything offered.

- **TUI** (`tui/screens/source_form.py`): one widget per kind in form order,
  with ids from the setting name (`#field-host`). `text`, `path`, `number` and
  `list` are inputs, `secret` a password input, `enum` a select, `boolean` a
  checkbox; `visible_when` hides fields live. A form with a `shortcut` opens on
  a paste box (`#form-shortcut`) beside its optional fields, with a button
  (`#form-enter-fields`) to enter every field instead. The setup screen and the
  edit screen call the controller's generic `connect` and `edit`: a secret is
  stored only after the settings build, the form's `test` runs, its choices
  open in the picker for the setting it names, and the stored secret is deleted
  again unless the source connects. The edit screen prefills from
  `from_configuration`, keeps the saved credential when the secret is left
  blank, and disables fields that are not editable after create. It is offered
  for a type whose form has `from_configuration` and some setting editable
  after create; HTTP marks every setting fixed, so it is not.
- **CLI** (`daita attach <agent> <kind> [path]`): `--set KEY=VALUE` gives a
  setting (repeat a list setting's key for each item), `--credential-env NAME`
  or `--credential-ref env:NAME|keychain:ACCOUNT` the credential, and the
  positional path fills the form's one `path` field. `--help` lists each type's
  settings from its form. The older flags (`--host`, `--port`, `--database`,
  `--username`, `--schema`, `--ssl-mode`, `--url`, `--auth`, `--auth-name`,
  `--post-path`, `--download-host`, `--requests-per-minute`, `--password-env`,
  `--secret-ref`) remain aliases; one whose setting the chosen type lacks is
  ignored, as before.

`source_connect` (`source.connect`, `domains/source_connect.py`) is one
`CHANGE_INFRASTRUCTURE` capability over every form the agent may use, offered only to runs a
person started (`RunOrigin.USER`; its owner is also in
`MACHINE_RUN_EXCLUDED_OWNERS`). Preflight validates the declaration by building
the source with a placeholder credential, and refuses a setting that looks like
a key, so a secret never becomes an argument. The domain's `SideEffectPlan`
carries `secret_label` when the type needs a credential and the model named no
environment variable. The runtime puts it on the `ApprovalRequest`; a handler
answers with `SecretApproval(secret)` instead of `APPROVE`, and the runtime hands
the value to the executor alone as `ToolExecution.approval_secret` (excluded
from repr and equality). The executor stores it with `store_source_credential`,
attaches the source, and deletes the stored secret if attaching fails. Through
the host, the secret rides the interaction answer and is dropped from the
published interaction record.

A run's scope is fixed when it starts (invariant 6), so the connected source is
not usable in the run that connected it. `EmbeddedAgent.run` instead runs the
person's own message again in a follow-up run in the same conversation, at most
twice per request; that run resolves its scope afresh and includes the source.
Keyless APIs need none of this: `api_fetch` without a source reads them in the
run itself.

## Local computer files and artifacts

Local files reach the agent only through the `folder` source type
(`sources/types/folder/folder.py`), which wraps the descriptor-contained
`LocalWorkspaceBackend` and its private DuckDB worker. A query's time limit
starts when the worker is ready, so starting the worker and binding its inputs
(bounded separately, 30 s) never use up a short statement time. There are two
kinds of folder source:

- An **attached folder** (`Agent.attach(FolderSource(root, subpaths=...))`) is a
  durable, cataloged source like any other. `reconcile` catalogs only its data
  files (csv, tsv, json-records, ndjson, parquet, xlsx and pdf) as FILE
  resources, the FOLDER resources that hold them with `CONTAINS` edges, a
  `FileFacet` (format, media type, size, stat-based physical revision) and,
  for the tabular formats but xlsx, a `TabularFacet` read through the worker.
  A workbook's sheets are described live by `catalog_describe`; a PDF has no
  columns. Other files stay reachable only live, through the session
  folder. It lists every data file up to the inventory limit and describes up to
  1,000 within a fixed walk and schema budget; a pass that reaches either commits
  with `CatalogSync.truncated`. Attached folders are always contained to their root;
  hosted compositions do not register the folder type (`local_files`). Like any source, they
  are in scope for scheduled and job runs; the session folder never is.
- The **session folder source** is built by the composition root from the
  session's `LocalWorkspace`. Its `source:workspace:sha256:` ID is stable for the agent
  and workspace, sorts after every stored source, and is never written to the
  agent home: it is not a registration and is never listed. It is not cataloged;
  its operations run live. Plain local CLI/TUI composition uses computer access:
  its frozen working directory is the default, while absolute and `~/` paths can
  address other OS-permitted locations. Typed `LocalWorkspace` callers remain
  contained by default unless they explicitly select computer access. Only a
  foreground user run receives it: hosted compositions have none, and scope
  resolution drops it for machine-originated runs even when a frozen scope names
  it. Explicit `source_scope_ids` narrow catalog sources and never drop it.
  An open agent can move to another folder. `SessionFolders` pins each run,
  machine runs included, to the folder it started in, and the catalog, folder
  backend, context builder, artifact domain and delivery all read the folder from
  it. Machine runs need the pin too: `file_write` with a `path` resolves through
  the folder's backend.

Private Daita state is rejected when targeted, pruned from broader searches and
refused as an attached root. `file_search` and `file_read` take a folder source's
display name as `source`; `file_search` supports one root or a bounded multi-root set with one
shared budget, qualified matches, and per-root coverage, and `file_read` returns
bounded chunks, `position=end` tail windows and opaque cursors. `data_query` with
`source`, `path_pattern` and `sql` queries one homogeneous dataset matched
against a folder's current files and exposes only the relation `data`; live and
attached folders share this one route. An attached folder answers only for data files within its `subpaths` that the run may
read, decided from each file itself: search skips any other file, read refuses it
before any file content is read, and a `path_pattern` that matches one is refused
whole, naming it. A changed file is
read as it is now; only a read cursor stays bound to the bytes it started on and
fails with `file_changed`. Every result carries the
source's sensitivity and its binding provenance. A combined `data_query` uses
the same worker and validator, binding typed copies of its complete inputs in
private scratch and exposing only their aliases; homes without local scratch
(`Agent.from_storage`) do not offer it.

**Workbooks and PDFs** (`adapters/local_documents.py`) are untrusted input,
parsed only inside the private file-query worker, so its wall-time, CPU, RSS
and spill bounds hold for them too; the readers bound their own work again.
DuckDB's Excel extension is not used: it is not in the `duckdb` wheel, would
be fetched outside PyPI, and the worker loads no extensions.

- An `.xlsx` sheet is a table. `path_pattern` addresses it as
  `book.xlsx#Sheet`, and `*.xlsx#Sheet` reads that sheet of every matched
  workbook as one `data`; a workbook with one sheet needs no `#Sheet`, and one
  with several refuses with `sheet_required`, listing them. The suffix is part
  of the manifest's pattern, so the worker reads the sheet named in the bound
  request. `catalog_describe` on a workbook lists its sheets, each with its
  `path_pattern`, data row count and typed columns. openpyxl reads in
  read-only mode with `data_only`, so a formula gives the result stored in the
  file and is never evaluated, and every XML part goes through defusedxml
  (`workbook_unsafe` when it declares entities). A sheet's first non-blank row
  is its header; a header cell inside a merged range takes the range's label
  (`amount`, `amount_2`); a blank header is `column_<letter>`; blank rows are
  skipped. A column of one kind gets its type (BIGINT, DOUBLE, BOOLEAN, DATE,
  TIMESTAMP, TIME); a mixed column is text. Rows go into DuckDB as typed NDJSON
  in private scratch, like in-memory relations. Matched workbooks must give
  their sheets the same columns (`sheet_columns_differ`); an empty sheet adds
  no rows, and a read where every sheet is empty is `sheet_empty`. `.xls` is
  refused (`format_unsupported`). Limits: 64 MiB a workbook, 512 MiB unpacked
  and 10,000 parts, 256 sheets, 1,048,576 rows and 512 columns a sheet,
  2,000,000 cells a call, 20 s of parsing. Folder saves load straight into the
  scratchpad, so the mode's area size applies rather than its save rows.
- A PDF is read with `file_read`, never queried (`format_unsupported` with a
  `next` naming `file_read`). pypdf extracts the text of whole pages; the
  content marks each page with its number, a page without a text layer says so
  (no OCR), and `pages` gives each page's number, characters, text layer and
  whether it was cut. `page=N` starts at a page, `position=end` reads the last
  pages, a cursor continues; `start_offset`/`end_offset` then count pages.
  Limits: 64 MiB a file, 20 pages, 40,000 characters a call and 10,000 a page,
  20 s of parsing. An encrypted PDF opens only without a password.

`file_edit` names its file by path or by the `result_ref` of an earlier
session-folder `file_read` of this run; the artifact domain takes that read's
authenticated binding from the transcript, or reads the path when nothing was
read, so the model never copies a binding. Its preflight computes the edit and
checks the target; the approval card shows the replacements. After approval its
executor commits the result as an artifact and calls the bound replacement in
`LocalArtifactDelivery`, which revalidates the unchanged file and atomically
publishes it. That executor is the one artifact commit caller besides the
runtime: an effect cannot return an artifact draft. Drift requires a fresh read
and edit. Attached folders are read-only sources: their reads carry no edit
binding. Artifacts committed by the retired `artifact_edit_text`
(`artifact.edit_text`) can no longer replace their file: the model tool that
did so is gone, and the owner API saves them as new files.

`file_write` is one pinned view in the artifact domain with routes chosen by
argument presence (`presence_modes`, default `outputs`). `from_result` routes
to `artifact.snapshot_result`, which commits an exact canonical JSON copy of
one validated structured result with its full result binding. Otherwise,
without `path`,
`artifact.file_write` returns an ordinary model-authored draft that the runtime
commits, so it reaches `LoopExit.artifacts`, routine outcomes and the Inbox like
any artifact; evidence and the request set its sensitivity, and the domain sets
`derived_from_artifact_id` to the newest ready artifact with the same filename
in the run's conversation (a routine occurrence: its own run), so a name
written again is a new version. Model-authored artifacts may carry that link;
they still cannot claim exact-export facts, except one case: with
`from_output` and a `.csv` name, `artifact.file_write` converts a Daita
workbook export (`data_query` XLSX, exact source data) to an exact CSV whose
provenance the domain checks against that workbook before commit. It needs no
scratchpad, so hosted homes keep the conversion. Any extension is admitted
(`ANY_EXTENSION` in the policy); the domain checks the media type is the one
`file_write_media_type` gives the name, except a `.xlsx` name, whose CSV
content `render_model_workbook` renders as a model-authored workbook through
the same literal-only writer as exact exports. The disk route refuses text
content for an `.xlsx` path. With `path`,
`artifact.file_write_disk` (`CHANGE_INFRASTRUCTURE`, declared only with a
workspace, so never hosted) takes `content` or `from_output`, the name of an
output to copy byte for byte with its own sensitivity and provenance (only a
text output may replace an existing file), and resolves the target through
`LocalWorkspaceBackend.resolve_save_folder_target` when the path names a file
directly in one of `LocalArtifactDelivery.save_folders()` (Downloads and saved
export folders, in every access mode; restricted names and private Daita state
still refused), else through `resolve_write_target`, which applies the read
checks again after the folder's links resolve. The context builder reads
`save_folders()` each run and shows them to the model as `save_folders`. Like `file_edit`, its executor commits
its own artifact after approval: a new file goes through
`LocalArtifactDelivery.save_new_file` (exact name, no ` (1)` suffix, umask
mode, the reviewed folder identity), an overwrite through the bound
replacement with the content hash seen at preflight. A new file in Downloads or
a saved export folder needs no card; everything else asks, so runs that cannot
ask refuse it. The receipt is an `ArtifactDeliveryReceipt` in
`artifact_deliveries`, with no effect receipt (invariant 5 says why). There are no one-time
destinations: the disk route admits its folder directly.

The artifact store is the sole storage boundary for committed artifact bytes
and manifests. `ArtifactByteStorage` supplies only exclusive publication,
bounded reads and idempotent deletion; the existing registry and lifecycle owner
retain identity, quotas, validation and recovery. Consumers own concrete clients,
credentials, storage layout and resource lifetime. See `docs/ARTIFACT_STORAGE.md`.
The shared `artifacts` table owns current identity, caller ownership,
and `creating`/`ready`/`deleting` lifecycle state. Reads and listings query ready rows;
transcripts, accepted job results and deliveries are historical evidence, not a
live inventory. Creation reserves a row before filesystem publication. Deletion
removes bytes before removing its pending row. Startup reconciles interrupted
creation and deletion; there is no separate cleanup queue or permanent tombstone.
Clearing transcripts preserves registered artifacts and their ownership.
Active job artifact reservations block deletion until their attempt finishes.
Job recovery can publish only under a currently active reservation.
The model reaches outputs by name, never by ID. The data domain owns the
`name` routes of `file_search` and `file_read` (`data.search_outputs`,
`data.read_output`, in `domains/data/outputs.py`), since one tool's routes
share one domain; the host builds their executors so the folder read path
never imports the artifact store. `AgentHomeArtifactStore.find_output` resolves
a name to the newest ready artifact with that filename in the run's
conversation (a routine occurrence: its own run) before dispatch, and
`data_query` and `python_execute` inputs resolve `{name}` the same way. A
`data_query` input may be a CSV, Parquet or XLSX output; a workbook sheet is
read through the same defused loader as folder workbooks. The typed owner API
`Agent.list_artifacts` supplies bounded pages across conversations for human
management in the TUI's `/artifacts` screen; hosted listings retain caller
isolation. Model inventory remains conversation-scoped. There is no hidden
current-file pointer, raw byte interface, or alternate artifact execution path;
the only model path to disk is `file_write` and `file_edit`, through delivery.

Model-authored outputs come from `file_write(name=…)`; the runtime records the
run's preceding successful reads as evidence, inherits the highest result
sensitivity, and records the relational tables each read. They remain derived
analysis rather than exact or complete source data. Exact complete relational
export remains the separate `data.export_tabular` capability, reached through
`data_query` with `output="csv"`, `"xlsx"` or `"arrow"`.
