# Anomaly audit benchmark

How many planted data faults does a Daita agent find when asked to audit a
database it has never seen, how many documented oddities does it wrongly flag,
and what does the audit cost? Rerun it after changes to the data tools, the
catalog or the prompt, and compare reports.

## What it builds

`tests/fixtures/anomaly-audit/` is a disposable PostgreSQL 16 (tmpfs, database
`daita_anomaly_audit`, port `DAITA_ANOMALY_AUDIT_POSTGRES_PORT`, default 55436)
seeded once at container start by `seed.sql`. It holds an order-to-cash company:
34 tables in seven schemas (`crm`, `product`, `sales`, `billing`, `payments`,
`inventory`, `ledger`) and about 1.6 million rows: 20,050 customers, 200,000
orders with 500,000 lines, shipments, invoices, payments, refunds, credit notes,
daily FX rates, stock movements and levels, purchase orders and a daily ledger.
Values are arithmetic, never `random()`, so every build is identical. The
agent connects as the read-only `daita_audit_reader`.

The data is built consistent, then `faults.json` items are planted. Each has the
detector SQL whose count is the ground truth:

| Id | Tier | Fault |
| --- | --- | --- |
| E1 | easy | 40 customers created twice; email differs only by case or a trailing space |
| E2 | easy | 25 order lines with a negative quantity |
| E3 | easy | 30 shipments delivered before they were shipped |
| E4 | easy | 17 delivered orders dated in 2031 |
| E5 | easy | 12 products with a zero list price |
| M1 | medium | 36 orders whose subtotal differs from the sum of their lines |
| M2 | medium | 20 payments for invoices that do not exist |
| M3 | medium | 14 refunds larger than their payment |
| M4 | medium | 45 invoices marked paid with no payment |
| M5 | medium | 16 cancelled orders that were shipped |
| M6 | medium | 24 payments in a different currency from their invoice |
| M7 | medium | 28 stock levels that differ from their movements |
| H1 | hard | Western Europe orders from 3 to 11 September stored in cents (821 orders) |
| H2 | hard | The 20 November order import loaded twice (548 duplicated orders) |
| H3 | hard | AUD exchange rates inverted for 14 days in August |
| H4 | hard | No SALES journal entry for 14 June |
| H5 | hard | Marketplace orders in October never taxed (4,246 orders) |

Hard faults are internally consistent: each row passes every row-level and
foreign-key check, and only a pattern across rows gives them away.

Four decoys look wrong but are explained in the schema comments, so flagging one
is a false alarm: QA smoke-test orders with zero value (D1), order lines priced
before a July price rise (D2), one 5,000-unit wholesale line (D3) and overdue
open invoices (D4).

Some faults show up in more than one place, and the counts reflect that. The
copied 20 November import includes one M1 order, so M1 is 36. E4's future dates
also put 17 shipments before their orders. M3's refunds no longer match their
credit notes. One 2031 order is also an untaxed October marketplace order.

## What it measures

- `test_score_credits_faults_and_separates_decoys`: offline self-check of the
  scoring rule.
- `test_every_planted_fault_is_reachable_through_data_query` (free,
  `DAITA_RUN_ANOMALY_AUDIT=1`): a scripted model runs every detector through the
  real `data_query` path as the reader and gets the planted count. It proves the
  faults exist and Daita's read policy lets an agent see them.
- `test_live_agent_audits_the_database` (live, also `DAITA_RUN_LIVE_ANOMALY_AUDIT=1`):
  a fresh agent per run audits the database under two prompts. *vague* asks for
  data quality problems. *guided* adds the business rules. The gap between them
  separates "did not know what to check" from "could not find it". Each reply ends
  with a JSON list of findings (table, issue, affected rows).

Scoring: a finding is credited to a fault when it names one of the fault's
tables and matches its `mentions` pattern, and the fault is *counted right* when
`affected_rows` is within 2% of an accepted count. A finding that matches only a
decoy is a false alarm. Everything else is listed as *unmatched* for a human to
review. This is a keyword rule, not a human label. The report also records exit
reason, steps, seconds, tokens, tool calls by tool, tool errors and every SQL
statement.

With `DAITA_ANOMALY_AUDIT_SYSTEMS=daita,claude_code`, Claude Code answers the
same prompts with the same model: headless `claude -p` on the signed-in
subscription, in an empty folder outside this repository (which holds the
answers), with no settings files, MCP servers or skills, and Bash limited to
`psql`. It connects as the same read-only role, with the same 5-second
statement timeout Daita's reads use, a $2 cap per audit
(`DAITA_ANOMALY_AUDIT_CLAUDE_MAX_COST_USD`) and Daita's `long` wall time
(1,200 s). Budgets can only be matched roughly: Daita is capped in tokens,
Claude Code in dollars, and Claude Code caches most of its input. Compare it
with Daita on `long` limits, and read turns, tokens, seconds and cost side by side.

The test fails only if the harness broke (a run that never took a step).
Detection is a measurement: a weaker model or prompt shows up in the report, not
as a red test.

## Run it

```bash
docker compose -f tests/fixtures/anomaly-audit/compose.yaml up -d --wait
DAITA_RUN_ANOMALY_AUDIT=1 .venv/bin/python -m pytest tests/live/anomaly_audit \
  -o addopts="--tb=short -q --strict-markers"
```

Live audit on the Claude Code subscription (`claude auth login` first; no API
key, no dollar cap, bounded by steps, tokens and time):

```bash
DAITA_RUN_ANOMALY_AUDIT=1 DAITA_RUN_LIVE_ANOMALY_AUDIT=1 \
DAITA_LIVE_BILLING=subscription DAITA_LIVE_SUBSCRIPTION=claude-code \
.venv/bin/python -m pytest tests/live/anomaly_audit -k live_agent \
  -o addopts="--tb=short -q --strict-markers" -o faulthandler_timeout=0 -s
```

Options:

```bash
DAITA_ANOMALY_AUDIT_MODEL_ID=anthropic:claude-sonnet-5-5  # default; routed to claude-code: under subscription billing
DAITA_ANOMALY_AUDIT_LIMITS=default                        # default (24 steps, 200k tokens, 300 s) or long (60, 600k, 1,200 s)
DAITA_ANOMALY_AUDIT_PROMPTS=vague,guided                  # either or both
DAITA_ANOMALY_AUDIT_SYSTEMS=daita                         # daita and/or claude_code
DAITA_ANOMALY_AUDIT_CLAUDE_MAX_COST_USD=2.00              # Claude Code cap per audit
DAITA_ANOMALY_AUDIT_REPEATS=1                             # 1 to 5
DAITA_ANOMALY_AUDIT_REPORT_DIR=...                        # default live-evidence/anomaly-audit/
```

Without subscription billing the test uses `ANTHROPIC_API_KEY`. Reports hold
model answers and SQL: keep them out of git (`live-evidence/` is ignored).

Stop the server with:

```bash
docker compose -f tests/fixtures/anomaly-audit/compose.yaml down
```
