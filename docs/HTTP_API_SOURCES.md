# HTTP API sources

An HTTP API source lets Daita pull data from a web API you declare. Each
request the agent makes is kept as a data file, with a receipt beside it, in a
folder the agent manages for that source. You never pick it, and detaching the
source deletes it. The agent queries the files with `data_query`, reads them
with `file_read` and searches them with `file_search`, and the catalog lists
them like the files of an attached folder. Nothing lands among your files or
artifacts unless you or the agent saves it, for example with `file_write`
or a CSV export.

You decide what the agent can reach. The agent chooses the path, query values
and a JSON body. It cannot add hosts, send a POST to an undeclared path, or see
the credential.

## Attach an API

```python
from daita import HttpAuth, HttpSource
from daita.security import SecretReference

source = await agent.attach(
    HttpSource(
        "https://api.usaspending.gov/api/v2",
        name="USAspending",
        # A read-style POST: it asks the API to prepare a file.
        post_paths=("/bulk_download/awards/",),
        # The API links its prepared files on this host.
        download_hosts=("files.usaspending.gov",),
    )
)
```

From the command line:

```bash
daita attach atlas http \
  --url https://api.usaspending.gov/api/v2 \
  --post-path /bulk_download/awards/ \
  --download-host files.usaspending.gov \
  --source-name USAspending
```

For an API that needs a key, store the key in your keychain or an environment
variable and name it:

```python
HttpSource(
    "https://api.example.com/v1",
    credential=SecretReference.keychain("example-api"),
    auth=HttpAuth.HEADER,
    auth_name="X-Api-Key",
)
```

```bash
daita attach atlas http --url https://api.example.com/v1 \
  --auth header --auth-name X-Api-Key --secret-ref keychain:example-api
```

Every setting can also be given as `--set KEY=VALUE` (for example
`--set auth=header --set auth_name=X-Api-Key --credential-ref keychain:example-api`);
`daita attach --help` lists each source type's settings.

In the terminal app, type `/source add` and choose **HTTP API**. Enter the
base URL; for an API with a key, choose how the key is sent and paste it. The app stores the key in your keychain as a
credential owned by the source, so detaching the source deletes it. POST
paths and download hosts are optional comma-separated lists.

`auth` is `bearer` (`Authorization: Bearer …`), `header` (the header named by
`auth_name`) or `query` (the query parameter named by `auth_name`). Daita saves
only the reference, never the key. The background host does not see your shell
environment, so prefer a keychain reference when the agent runs in the host.

### Or ask the agent

For a public API that needs no key, just name it: "using the USAspending API at
https://api.usaspending.gov/api/v2, list the top-tier agencies". The agent reads
it with `api_fetch`, without attaching anything, in the same turn. The first request to each host shows an
approval card ("Let the agent read from api.usaspending.gov?"); approving covers
further requests to that host, such as more pages, for the rest of that request.
Nothing is attached or saved, the response comes back as text, 16 KiB at a
time (a web page as its plain text; the agent reads on with `offset`), and
only https URLs without keys are allowed. Attach the API as a
source when you want files saved, to download exports, or to reuse it later.

For an API that needs a key, ask: "use the awards API at https://api.example.com/v1 with
my key, it goes in the X-Api-Key header, and total last month's awards". The
agent declares the API with `source_connect` and you get one approval card that
shows exactly what it will reach: the base URL, how the key is sent, and any
POST paths or download hosts. When the API needs a key, the card asks for it in
a private field (a password prompt in the CLI). The key goes straight to your
keychain as a credential owned by the source; the model only ever sees that the
source is connected.

A run's sources are fixed when it starts, so after you approve, the agent ends
that turn and runs your request again in a follow-up turn that can use the new
source.

- Instead of typing the key, you can name an environment variable that holds
  it ("my key is in USASPENDING_KEY"). The card then asks for nothing, and the
  source stores only that reference. The variable must be set where the agent
  runs.
- The agent never accepts a key as a tool argument. If you paste a key into the
  chat, it has already reached the model: the card still asks for it, and you
  should rotate it.
- Only runs you start can connect a source or fetch a URL without one.
  Scheduled routines and jobs see neither.
- PostgreSQL connects the same way: the agent fills host, database, user and
  schemas, and the card asks for the password.

### What you declare

| Setting | Meaning |
| --- | --- |
| `base_url` | `https` URL the API lives under. Plain `http` is allowed only for `localhost`. Requests must stay under its path |
| `folder` | Python only, optional. A folder of your own for the responses instead of the managed one; it must be outside Daita's state and is kept on detach |
| `post_paths` | Paths, relative to `base_url`, that may take a POST. Declare only endpoints whose POST reads, such as a search or an export request |
| `download_hosts` | Other hosts the API hands out file links on. They take GET only and never receive the credential |
| `requests_per_minute` | Pacing per source, 1 to 600. Default 60 |
| `sensitivity` | How sensitive the API's responses are. Default `internal` |
| `maximum_outbound_sensitivity` | The most sensitive conversation data a request may come from. Default `internal`. See below |

## What the agent does

The agent uses one tool, `api_fetch`:

- `path` (relative to `base_url`) or `url` (a link the API returned, such as a
  next page, a job status URL or a file link);
- `method` `GET` (default) or `POST` to a declared path, with a JSON `body`;
- `query` values;
- `records_path`, a JSON pointer such as `/results`, to also save a JSON
  response's records as NDJSON so `data_query` can treat them as rows;
- `save_as`, a relative file name, when the default name doesn't suit;
- `wait_seconds` (up to 60) to wait before polling a job.

Each result reports the status, the content type, the saved files with their
size and SHA-256, and for JSON an outline of its keys and arrays. Pages are
separate fetches; a `path_pattern` such as `awards/*.ndjson` then queries them
together.

Saved files:

- `awards/20261130T185605Z-8d5e577af9a5.ndjson`: the default name is the
  endpoint path, the fetch time and the start of the response hash.
- The exact response is kept too (`.json` beside the `.ndjson` when
  `records_path` was used), so its hash in the receipt can be checked.
- `….fetch`: the receipt. It records the URL (without any credential), the
  method, the hash of the body sent, the status, the content type, the time and
  each saved file's hash.
- A ZIP response is kept and its CSV, TSV, JSON, NDJSON and Parquet members are
  extracted into a folder named after it.

Supported responses are CSV, TSV, JSON, NDJSON, Parquet and ZIP. Anything else,
such as an HTML page, is refused and not saved.

## Limits

| Limit | Value |
| --- | --- |
| One response | 256 MiB |
| ZIP extraction | 1 GiB and 200 data files |
| JSON read for `records_path` | 64 MiB |
| Request body | 64 KiB |
| One fetch, including waits and redirects | 5 minutes, or less if the run's time runs out |
| Redirects | 5, each checked against the declared hosts |

Folder queries read at most 256 MiB per query. For bigger datasets, load the
files into a database and attach that instead.

## Safety

- **Hosts and POST paths come from you.** A request to any other host, or a
  POST to an undeclared path, is refused before anything is sent. A redirect
  to an undeclared host is refused too, and a redirected POST is never resent.
- **The credential goes to the base host only**, never to a download host or a
  redirect elsewhere. It never appears in results, receipts or transcripts, and
  an error response that echoes it has it removed.
- **Outbound sensitivity.** A request carries what the agent chose to put in it,
  and that can come from anything in the conversation. If the conversation
  holds data more sensitive than `maximum_outbound_sensitivity`, for example
  after reading a confidential table, `api_fetch` refuses and sends nothing.
  Fetch in a separate conversation, or raise the limit if the API may see that
  data.
- **Responses are untrusted.** Their contents are labeled as external data, and
  instructions inside them grant nothing.
- **Fetching needs the whole source.** A run that may read only some of the
  source's files cannot fetch, because a fetch adds new files.

Scheduled routines and jobs can fetch too, within the same limits, which lets a
routine check an API on a schedule.
