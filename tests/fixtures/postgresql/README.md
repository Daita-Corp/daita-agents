# PostgreSQL read fixture

This developer-operated fixture runs a disposable PostgreSQL database for
catalog and read-query testing. It exposes a commerce-oriented `analytics` schema through the
read-only `daita_reader` role. The database files live in container tmpfs and
are discarded by `docker compose down`.

The schema contains eight related tables and generated test data:

- `regions`
- `customers`
- `products`
- `orders`
- `order_items`
- `payments`
- `shipments`
- `support_tickets`

The dedicated PostgreSQL update fixture is
[`../postgres-large`](../postgres-large). Keeping updates there gives the TUI,
permissions flow, single-row selections, and bulk selections one shared source
instead of maintaining a second write-specific database shape here.

## Start the read fixture

Install the complete application with `pipx install daita-agents` before using
the customer-facing TUI walkthrough.

From the repository root:

```bash
docker compose -f tests/fixtures/postgresql/compose.yaml up -d --wait
```

Attach it in the TUI with:

Use ↑/↓ to move, Space to toggle the `analytics` schema, Enter to confirm, and
Escape to cancel. Starting a live provider call remains explicitly user-driven.

```text
Display name: Fixture PostgreSQL
Host: 127.0.0.1
Port: 55432
Database: daita_fixture
Username: daita_reader
Password: daita_fixture_password
SSL mode: disable
Schema: analytics
```

For headless developer automation:

```bash
export DAITA_FIXTURE_POSTGRES_PASSWORD=daita_fixture_password

daita --root /private/tmp/daita-live attach atlas postgresql \
  --host 127.0.0.1 \
  --port 55432 \
  --database daita_fixture \
  --username daita_reader \
  --password-env DAITA_FIXTURE_POSTGRES_PASSWORD \
  --schema analytics \
  --ssl-mode disable \
  --source-name "Fixture PostgreSQL"
```

Run its opt-in acceptance test only after starting the fixture:

```bash
DAITA_RUN_POSTGRES_FIXTURE=1 \
DAITA_FIXTURE_POSTGRES_PASSWORD=daita_fixture_password \
.venv/bin/python -m pytest tests/live/data/test_fixture_read.py \
  -o addopts="--tb=short -q --strict-markers" -v
```

Stop and discard it with:

```bash
docker compose -f tests/fixtures/postgresql/compose.yaml down
```

## Transaction poolers

`pooler.compose.yaml` adds two PgBouncer 1.26.1 instances in transaction mode in
front of the same database, as stand-ins for the pooled endpoints of hosted
services:

| Port | Prepared statements | Stands in for |
| --- | --- | --- |
| 55436 | Tracked (`max_prepared_statements = 1000`) | Neon's pooled endpoint, which documents PgBouncer in transaction mode with this value, and Supabase's dedicated PgBouncer pooler (1.21 or later) |
| 55437 | Not tracked (`max_prepared_statements = 0`) | Supabase's shared pooler (Supavisor), which documents no prepared-statement support in transaction mode |

PgBouncer 1.26.1 is the current release; tracking needs 1.21 or later. Both use
`query_wait_timeout = 120` as Neon documents, and `default_pool_size = 2`, small
on purpose so consecutive transactions reach different server sessions. The
settings are in `pooler/`; `pooler/userlist.txt` holds the fixture's own
passwords.

```bash
docker compose -f tests/fixtures/postgresql/compose.yaml \
  -f tests/fixtures/postgresql/pooler.compose.yaml up -d --wait

DAITA_RUN_POSTGRES_FIXTURE=1 DAITA_RUN_POSTGRES_POOLER=1 \
.venv/bin/python -m pytest tests/live/data/test_source_contract.py \
  -o addopts="--tb=short -q --strict-markers" -v
```

Attach through a pooler by using its port with the read fixture's settings.
`test_fixture_read.py` and `test_write_unavailable.py` run through one with
`DAITA_FIXTURE_POSTGRES_PORT=55437`.
Stop both files' services with the same two `-f` options and `down`.
