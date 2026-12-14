# PostgreSQL sources

A PostgreSQL source lets Daita read tables in a PostgreSQL database you
attach, and, with permissions you grant, write to them (see
[relational writes](RELATIONAL_WRITES.md)). Hosted PostgreSQL services use the
same `postgresql` source type: there is nothing extra to install and no
per-service setting. You need a host, port, database, user, password and the
schemas the agent may read.

## Hosted services

These services speak the PostgreSQL protocol and catalog, so the
PostgreSQL type is expected to work with them. None has been tested live: the
checks so far run against local stand-ins (PostgreSQL 16, PgBouncer in
transaction mode, TLS with a private CA, and a restricted role).

| Service | Status | Notes |
| --- | --- | --- |
| Supabase | Expected to work, not tested live | Direct and pooled endpoints, see below |
| Neon | Expected to work, not tested live | Direct and pooled endpoints, see below |
| Amazon RDS and Aurora PostgreSQL | Expected to work, not tested live | Connect to the instance or cluster endpoint. RDS Proxy is not checked |
| Google Cloud SQL for PostgreSQL | Expected to work, not tested live | A public IP with an authorized network, or the Cloud SQL Auth Proxy on `127.0.0.1` |
| AlloyDB | Expected to work, not tested live | A public IP, or the AlloyDB Auth Proxy on `127.0.0.1` |
| Timescale | Expected to work, not tested live | Its internal schemas appear in the schema picker; pick your own schemas |
| Amazon Redshift | Not supported | See [Amazon Redshift](#amazon-redshift) |

When you connect through an auth proxy on your own computer, the proxy
encrypts the link to the service, so `ssl_mode=disable` to `127.0.0.1` is
normal there.

### Supabase

| Endpoint | Host and port | User |
| --- | --- | --- |
| Direct | `db.<project-ref>.supabase.co:5432` | `postgres` or your own role |
| Shared pooler, session mode | `aws-0-<region>.pooler.supabase.com:5432` | `<role>.<project-ref>` |
| Shared pooler, transaction mode | `aws-0-<region>.pooler.supabase.com:6543` | `<role>.<project-ref>` |
| Dedicated pooler (PgBouncer) | as shown in the dashboard, port `6543` | as shown in the dashboard |

The dashboard's **Connect** dialog shows the exact hosts. The direct host is
IPv6-only unless the project has the IPv4 add-on; if your network has no IPv6,
use a pooler.

All of these work, including transaction mode. Supabase documents that its
shared pooler does not support prepared statements in transaction mode.
Daita's connections use unnamed statements and keep every setting inside one
transaction, so they need no prepared-statement support from the pooler. Copy
the connection string from the dashboard's **Connect** dialog and paste it
into the connect form, or give the settings one by one.

Supabase projects have service schemas (`auth`, `storage`, `realtime`,
`vault` and others). The schema picker lists them, and suggests only schemas
with tables your role can read. Pick only the schemas you want the agent to
read, usually `public`.

### Neon

| Endpoint | Host |
| --- | --- |
| Direct | `ep-<name>-<id>.<region>.aws.neon.tech` |
| Pooled (PgBouncer, transaction mode) | `ep-<name>-<id>-pooler.<region>.aws.neon.tech` |

Both work. The pooled endpoint is PgBouncer in transaction mode with
prepared-statement tracking; Daita does not rely on that tracking either way.

Neon's connection strings often end in `&channel_binding=require`, and they
paste as they are. Daita's PostgreSQL driver does not support channel binding,
so the connection uses the URL's SSL mode without it, and the notice after
attaching says so. For protection against an impostor server, use
`verify-full` with a CA file holding the CA that signs Neon's certificates (see [SSL modes](#ssl-modes)).

## Attach a database

From the command line, with the password in your keychain:

```bash
daita attach atlas postgresql \
  --set host=ep-example-123456-pooler.us-east-2.aws.neon.tech \
  --set database=neondb \
  --set username=daita_reader \
  --set schemas=public \
  --set schemas=sales \
  --set ssl_mode=require \
  --credential-ref keychain:neon-daita-reader \
  --source-name "Neon (pooled)"
```

`--credential-env NAME` names an environment variable instead; the background
host does not see your shell environment, so prefer a keychain reference when
the agent runs in the host. `daita attach --help` lists every setting.

In Python:

```python
from daita import PostgreSQLSource
from daita.security import SecretReference

source = await agent.attach(
    PostgreSQLSource(
        host="aws-0-us-east-1.pooler.supabase.com",
        port=6543,
        database="postgres",
        username="daita_reader.abcdefghijklmnop",
        credential=SecretReference.keychain("supabase-daita-reader"),
        schemas=("public",),
        ssl_mode="require",
        name="Supabase",
    )
)
```

In the terminal app, type `/source add` and choose **PostgreSQL**, then paste
a `postgresql://` connection string or ask for the separate fields.

A read-only role is best. Daita reads inside read-only transactions whatever
the role can do, and writes only with permissions you grant.

## SSL modes

`ssl_mode` takes the libpq names. The default is `require`.

| Mode | Encrypted | Server certificate checked |
| --- | --- | --- |
| `disable` | No | No |
| `allow`, `prefer` | If the server offers it | No |
| `require` | Yes | No, unless a CA file is present (see below) |
| `verify-ca` | Yes | Signed by a CA you trust |
| `verify-full` | Yes | Signed by a CA you trust, and issued for the host you connect to |

`require` suits every hosted service above. `verify-ca` and `verify-full`
need the server's CA certificate in a file, and Daita has no setting for it
yet. It reads, as libpq does:

- the file named by the `PGSSLROOTCERT` environment variable of the process
  that connects (for the background host, its own environment, not your shell's), or
- `~/.postgresql/root.crt`.

Without one of these, `verify-ca` and `verify-full` fail to connect. The
system's trusted certificates are not used, so this holds even for services
whose certificates come from a public CA. The file can hold several CA
certificates, one after another, and applies to every PostgreSQL source.
Once `~/.postgresql/root.crt` exists, `require` checks the certificate against
it too, as libpq does, so a source whose CA is not in that file stops
connecting until you add it.

## Restricted roles

Managed services give you a role without superuser, and some hide catalog
views. Discovery and the schema picker work with such a role:

- Only the tables and columns the role can read are listed, and the picker
  suggests only schemas with tables the role can read.
- Row-count estimates and statistics times come from functions every role may
  call, not from the `pg_stat_*` views, so revoking those views does not stop
  discovery.
- Schemas whose names Daita cannot attach (for example one with a hyphen) are
  left out of the picker.

## Amazon Redshift

Redshift accepts PostgreSQL connections, but it is not supported through the
PostgreSQL type, and nothing stops you attaching it: expect it to fail. Its
SQL and catalog differ from PostgreSQL in ways Daita's reads and discovery
depend on. Redshift documents only SNAPSHOT and SERIALIZABLE isolation, while
Daita reads inside `REPEATABLE READ` read-only transactions. It lists the
system catalog information functions among unsupported PostgreSQL functions,
and its catalog tables do not take part in snapshot isolation. Its primary
and foreign keys are informational only. Redshift needs its own source type.
