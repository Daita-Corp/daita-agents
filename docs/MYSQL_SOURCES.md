# MySQL sources

A MySQL source lets Daita read tables in a MySQL or MariaDB database you
attach, and, with permissions you grant, write to them (see
[relational writes](RELATIONAL_WRITES.md)). MariaDB and hosted MySQL services
use the same `mysql` source type. You need a host, port, database, user and
password. The database you name is where unqualified table names resolve; list
other databases on the same server under `schemas` to read them too.

## Install the driver

The MySQL driver (aiomysql and PyMySQL) is an optional extra. Until it is
installed, MySQL is left out of `/source add` and of what the agent can
connect. `daita attach ... mysql` and any MySQL source already attached say
the driver is missing, with the command for your installation:

| Installed with | Add the driver |
| --- | --- |
| The installer (`install.sh`) | Nothing to do: it installs every source driver. If it is missing, repair with `curl -fsSL --proto '=https' --tlsv1.2 https://daita-tech.io/install.sh \| bash -s -- --repair --no-onboard` |
| pipx | `pipx runpip daita-agents install 'daita-agents[mysql]'` |
| pip | `pip install 'daita-agents[mysql]'` |

`daita-agents[sources]` installs every source driver. Restart the terminal
app or the background host after adding the driver.

## Hosted services

None of these has been tested live. The checks so far run against local
stand-ins: MySQL 8.4 and MariaDB 11.4, with TLS and column-scoped accounts.

| Service | Status | Notes |
| --- | --- | --- |
| Amazon Aurora MySQL and RDS for MySQL or MariaDB | Expected to work, not tested live | Connect to the cluster or instance endpoint. RDS Proxy is not checked |
| PlanetScale | Expected to work, not tested live | Paste the connection string from **Connect**; use `ssl_mode=verify-full` |

What a stand-in cannot show about a hosted service: its proxies and connection
limits, failover in the middle of a write, how it reports a lost commit, and
grants the service manages for you, such as PlanetScale's roles or the RDS
master user.

## Connect by asking the agent

Ask in chat, for example "connect my MySQL database at db.example.com". The
agent proposes the settings with `source_connect`. You see them, and type the
password, on the approval card. The password goes to your keychain and is
never shown to the model. A `mysql://` or `mariadb://` connection string works
too, in `/source add`: keep a password in it out of the chat.

## Attach a database

From the command line, with the password in your keychain:

```bash
daita attach shop mysql \
  --set host=db.example.com \
  --set database=shop \
  --set username=daita_reader \
  --set schemas=shop \
  --set schemas=reporting \
  --set ssl_mode=verify-full \
  --credential-ref keychain:mysql-daita-reader \
  --source-name "Shop MySQL"
```

`daita attach --help` lists every setting. In Python:

```python
from daita.sources.types.mysql.mysql import MySQLSource
from daita.security import SecretReference

source = await agent.attach(
    MySQLSource(
        host="db.example.com",
        database="shop",
        username="daita_reader",
        credential=SecretReference.keychain("mysql-daita-reader"),
        schemas=("shop", "reporting"),
        ssl_mode="verify-full",
        name="Shop MySQL",
    )
)
```

In the terminal app, type `/source add` and choose **MySQL**, then paste a
`mysql://` connection string or ask for the separate fields.

## Read access

A read-only account is best:

```sql
CREATE USER 'daita_reader'@'%' IDENTIFIED BY '...';
GRANT SELECT ON shop.* TO 'daita_reader'@'%';
GRANT SELECT ON reporting.* TO 'daita_reader'@'%';
```

Discovery sees only what the account can read: `information_schema` lists
tables and columns the account holds any privilege on. MariaDB hides foreign
key rules from accounts without broad privileges, so Daita reads key columns
there and leaves the `ON DELETE` rule unknown.

Every read runs on its own connection inside `START TRANSACTION READ ONLY`,
with the session's `sql_mode` set explicitly, so quoting and backslashes never
depend on the server's defaults. Its time limit is `max_execution_time` on
MySQL and `max_statement_time` on MariaDB, plus a client deadline, and no
read outlasts its run. `data_query` sets the time from its run mode (5 seconds
in a chat, 120 in a job or routine). A read that sets no time of its own, such
as one from Python, uses `AgentConfig(mysql_reads=MySQLReadLimits(
statement_timeout_seconds=...))`, 5 seconds by default and at most 60. One
statement runs per call, and the driver refuses to send a second.

## Write access

Writes need the column-scoped privileges of what you enable in Daita, plus
`SELECT`, since Daita previews and rechecks the rows:

```sql
GRANT SELECT, UPDATE (name, notes) ON shop.companies TO 'daita_writer'@'%';
GRANT INSERT (domain, name, notes) ON shop.companies TO 'daita_writer'@'%';
-- DELETE is per table and never implied.
GRANT DELETE ON shop.drafts TO 'daita_writer'@'%';
```

Grant these to the account directly. Daita reads privileges from
`information_schema`, which lists direct grants but not grants through roles
(`CREATE ROLE` on MySQL 8 or MariaDB). A role-only grant leaves the table
looking unwritable, and the write refuses before anything runs.

MySQL 8 shows a table's triggers only to an account with the `TRIGGER`
privilege. Without it, the card warns that triggers this account can't see may
fire. Granting `TRIGGER` lets the card name them, but it also lets the account
create and drop triggers. MariaDB shows triggers to an account that can write
the table. Foreign keys in tables the account can't read are hidden on both
servers, so a `DELETE` or a change to an indexed column always warns that
unseen cascades may follow.

Only InnoDB tables can be written; others refuse with
`write_relation_not_transactional`. How MySQL writes differ from PostgreSQL's
is in [relational writes](RELATIONAL_WRITES.md#mysql-and-mariadb).

## SSL modes

`ssl_mode` takes the same names as PostgreSQL's. The default is `require`.
Connection strings may use MySQL's own names (`ssl-mode=VERIFY_IDENTITY`) or
`sslaccept=strict`.

| Mode | Encrypted | Server certificate checked |
| --- | --- | --- |
| `disable` | No | No |
| `allow`, `prefer` | If the server offers it | No |
| `require` | Yes | No |
| `verify-ca` | Yes | Signed by a CA this computer trusts |
| `verify-full` | Yes | Signed by a CA this computer trusts, and issued for the host |

`verify-ca` and `verify-full` use the system's trusted certificates through
Python's default TLS context, so a service with a public CA, like
PlanetScale, works as is. For a private CA, set `SSL_CERT_FILE` for the
process that connects (for the background host, its own environment). With
`require` or a verify mode, a server that offers no TLS is refused before
any password or key is exchanged.

## Public network only

`public_network_only`, off by default, refuses a host that resolves to any
private, loopback, link-local or other non-public address, as PostgreSQL's
setting of the same name does. The host is resolved again before every
connection, so a name that later points inside the network is refused then.
Only a person sets it, in the form or with `daita attach … --set
public_network_only=true`; the agent never sees it.
