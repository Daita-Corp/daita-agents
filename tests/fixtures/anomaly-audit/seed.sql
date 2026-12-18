-- Order-to-cash anomaly-audit fixture. See tests/live/anomaly_audit/README.md.
--
-- Deterministic: arithmetic only, no random(). The data is built clean first,
-- then the faults listed in faults.json are planted. Everything not listed
-- there is meant to be consistent; the four decoys are oddities the schema
-- documentation explains.

SET client_min_messages = warning;
SET timezone = 'UTC';
ALTER DATABASE daita_anomaly_audit SET timezone TO 'UTC';

CREATE SCHEMA fixture;
CREATE TABLE fixture.status (ready boolean NOT NULL);

CREATE SCHEMA crm;
CREATE SCHEMA product;
CREATE SCHEMA sales;
CREATE SCHEMA billing;
CREATE SCHEMA payments;
CREATE SCHEMA inventory;
CREATE SCHEMA ledger;

-- ---------------------------------------------------------------- crm

CREATE TABLE crm.regions (
  region_id smallint PRIMARY KEY,
  name text NOT NULL UNIQUE,
  currency char(3) NOT NULL,
  tax_rate numeric(5, 4) NOT NULL
);
COMMENT ON COLUMN crm.regions.tax_rate IS 'Sales tax applied to the subtotal of every order placed by a customer in this region.';
INSERT INTO crm.regions VALUES
  (1, 'North America', 'USD', 0.0700),
  (2, 'Western Europe', 'EUR', 0.2000),
  (3, 'United Kingdom', 'GBP', 0.2000),
  (4, 'Australia', 'AUD', 0.1000),
  (5, 'Latin America', 'USD', 0.1200),
  (6, 'Canada', 'CAD', 0.1300);

CREATE TABLE crm.segments (
  segment_id smallint PRIMARY KEY,
  name text NOT NULL UNIQUE
);
INSERT INTO crm.segments VALUES
  (1, 'Consumer'), (2, 'Small business'), (3, 'Mid-market'), (4, 'Enterprise'), (5, 'Education');

CREATE TABLE crm.sales_reps (
  sales_rep_id smallint PRIMARY KEY,
  full_name text NOT NULL,
  region_id smallint NOT NULL REFERENCES crm.regions,
  hired_on date NOT NULL
);
INSERT INTO crm.sales_reps
SELECT n, 'Rep ' || lpad(n::text, 2, '0'), 1 + (n - 1) % 6, date '2019-01-07' + n * 41
FROM generate_series(1, 60) AS n;

CREATE TABLE crm.customers (
  customer_id integer PRIMARY KEY,
  full_name text NOT NULL,
  email text NOT NULL,
  region_id smallint NOT NULL REFERENCES crm.regions,
  segment_id smallint NOT NULL REFERENCES crm.segments,
  sales_rep_id smallint NOT NULL REFERENCES crm.sales_reps,
  created_at timestamptz NOT NULL,
  is_test boolean NOT NULL DEFAULT false
);
CREATE UNIQUE INDEX customers_email_key ON crm.customers (email);
COMMENT ON COLUMN crm.customers.email IS 'Login and billing email; identifies one customer.';
COMMENT ON COLUMN crm.customers.is_test IS 'QA accounts used by the checkout smoke test. Their orders are zero-value, never shipped or invoiced, and are excluded from reporting.';

INSERT INTO crm.customers (customer_id, full_name, email, region_id, segment_id, sales_rep_id, created_at)
SELECT n,
       first_name || ' ' || chr(65 + (n / 40) % 26) || '. ' || last_name,
       lower(first_name) || '.' || lower(last_name) || n || '@example.com',
       1 + n % 6,
       1 + n % 5,
       1 + n % 60,
       timestamptz '2021-01-01' + n * interval '75 minutes'
FROM (
  SELECT n,
         (ARRAY['Ava','Ben','Chloe','Dan','Ella','Finn','Grace','Hugo','Isla','Jack',
                'Kara','Liam','Mia','Noah','Olive','Paul','Quinn','Rosa','Sam','Tara',
                'Uma','Victor','Wren','Xavier','Yara','Zane','Amir','Bea','Caleb','Dina',
                'Eli','Fay','Gus','Hana','Ivan','June','Kai','Lena','Milo','Nora'])[1 + n % 40] AS first_name,
         (ARRAY['Adams','Baker','Clark','Diaz','Evans','Fischer','Garcia','Hughes','Ito','Jones',
                'Khan','Lopez','Moreau','Nakamura','Okafor','Patel','Quist','Rossi','Smith','Tanaka',
                'Usman','Vargas','Weber','Xu','Young','Zhang','Ahmed','Brown','Chen','Dubois',
                'Eriksen','Ferreira','Gomez','Hansen','Ivanova','Jensen','Kowalski','Larsen','Murphy','Nguyen',
                'Olsen','Petrov','Quinn','Reyes','Silva','Torres','Ueda','Novak','Walsh','Yilmaz'])[1 + (n / 1040) % 50] AS last_name
  FROM generate_series(1, 20000) AS n
) AS names;

INSERT INTO crm.customers (customer_id, full_name, email, region_id, segment_id, sales_rep_id, created_at, is_test)
SELECT 20040 + k, 'QA Smoke Test ' || k, 'qa-smoke-' || k || '@checkout.test', 1, 1, 1,
       timestamptz '2024-12-01' + k * interval '1 hour', true
FROM generate_series(1, 10) AS k;

CREATE TABLE crm.customer_addresses (
  address_id integer PRIMARY KEY,
  customer_id integer NOT NULL REFERENCES crm.customers,
  kind text NOT NULL CHECK (kind IN ('billing', 'shipping')),
  line1 text NOT NULL,
  city text NOT NULL,
  postal_code text NOT NULL,
  country char(2) NOT NULL
);
INSERT INTO crm.customer_addresses
SELECT row_number() OVER (ORDER BY c.customer_id, a.kind),
       c.customer_id, a.kind,
       (10 + c.customer_id % 890) || ' ' || (ARRAY['High St','Main St','Park Ave','Mill Rd','King St'])[1 + c.customer_id % 5],
       (ARRAY['Springfield','Riverton','Lakeside','Hillview','Fairport','Oakdale'])[1 + c.customer_id % 6],
       lpad((c.customer_id * 37 % 99999)::text, 5, '0'),
       (ARRAY['US','DE','GB','AU','BR','CA'])[c.region_id]
FROM crm.customers c
JOIN (VALUES ('billing'), ('shipping')) AS a(kind)
  ON a.kind = 'billing' OR c.customer_id % 5 = 0;

CREATE TABLE crm.contacts (
  contact_id integer PRIMARY KEY,
  customer_id integer NOT NULL REFERENCES crm.customers,
  channel text NOT NULL CHECK (channel IN ('email', 'phone')),
  value text NOT NULL,
  opted_in boolean NOT NULL
);
INSERT INTO crm.contacts
SELECT row_number() OVER (ORDER BY c.customer_id, ch.channel),
       c.customer_id, ch.channel,
       CASE WHEN ch.channel = 'email' THEN c.email
            ELSE '+1555' || lpad((c.customer_id * 7 % 10000000)::text, 7, '0') END,
       c.customer_id % 3 <> 0
FROM crm.customers c
JOIN (VALUES ('email'), ('phone')) AS ch(channel)
  ON ch.channel = 'email' OR c.customer_id % 2 = 0
WHERE NOT c.is_test;

-- ---------------------------------------------------------------- product

CREATE TABLE product.categories (
  category_id smallint PRIMARY KEY,
  name text NOT NULL UNIQUE,
  parent_id smallint REFERENCES product.categories
);
INSERT INTO product.categories
SELECT n, (ARRAY['Home','Kitchen','Garden','Office','Outdoor','Audio','Lighting','Storage'])[n], NULL
FROM generate_series(1, 8) AS n;
INSERT INTO product.categories
SELECT n,
       (ARRAY['Home','Kitchen','Garden','Office','Outdoor','Audio','Lighting','Storage'])[1 + (n - 9) % 8]
         || ' / ' || (ARRAY['Essentials','Premium','Accessories','Spares'])[1 + (n - 9) / 8],
       1 + (n - 9) % 8
FROM generate_series(9, 40) AS n;

CREATE TABLE product.products (
  product_id integer PRIMARY KEY,
  sku text NOT NULL UNIQUE,
  name text NOT NULL,
  category_id smallint NOT NULL REFERENCES product.categories,
  list_price numeric(10, 2) NOT NULL,
  is_active boolean NOT NULL,
  launched_on date NOT NULL
);
COMMENT ON COLUMN product.products.list_price IS 'Current list price in USD.';
INSERT INTO product.products
SELECT n,
       'SKU-' || lpad(n::text, 5, '0'),
       (ARRAY['Classic','Compact','Deluxe','Eco','Smart','Rugged','Slim','Pro','Mini','Grand',
              'Urban','Nordic','Studio','Travel','Heritage','Modular','Quiet','Bright','Solid','Daily'])[1 + n % 20]
         || ' ' ||
       (ARRAY['Lamp','Kettle','Planter','Desk','Chair','Speaker','Shelf','Bin','Mug','Rug',
              'Clock','Fan','Hook','Tray','Stool','Lantern','Grill','Hose','Bench','Mirror',
              'Cable','Vase','Board','Basket','Pan'])[1 + (n / 20) % 25]
         || ' Mk ' || (1 + n / 500),
       9 + n % 32,
       (5 + (n * 37) % 296) + 0.99,
       n % 97 <> 0,
       date '2022-01-03' + n % 900
FROM generate_series(1, 4000) AS n;

CREATE TABLE product.price_lists (
  currency char(3) PRIMARY KEY,
  multiplier numeric(6, 4) NOT NULL
);
COMMENT ON TABLE product.price_lists IS 'Local price = USD list price valid on the order date × multiplier, rounded to cents.';
INSERT INTO product.price_lists VALUES
  ('USD', 1.0000), ('EUR', 0.9200), ('GBP', 0.7900), ('AUD', 1.5200), ('CAD', 1.3600);

CREATE TABLE product.product_prices (
  product_id integer NOT NULL REFERENCES product.products,
  valid_from date NOT NULL,
  valid_to date,
  list_price numeric(10, 2) NOT NULL,
  PRIMARY KEY (product_id, valid_from)
);
COMMENT ON TABLE product.product_prices IS 'USD list price history (valid_to is exclusive; NULL = current). Order lines are priced at the price valid on the order date, so older lines can differ from today''s list price.';
INSERT INTO product.product_prices
SELECT product_id, date '2024-01-01', date '2025-07-01', round(list_price / 1.08, 2)
FROM product.products WHERE product_id % 13 = 0;
INSERT INTO product.product_prices
SELECT product_id,
       CASE WHEN product_id % 13 = 0 THEN date '2025-07-01' ELSE date '2024-01-01' END,
       NULL, list_price
FROM product.products;

CREATE TABLE product.suppliers (
  supplier_id smallint PRIMARY KEY,
  name text NOT NULL,
  country char(2) NOT NULL
);
INSERT INTO product.suppliers
SELECT n, 'Supplier ' || lpad(n::text, 3, '0'), (ARRAY['CN','VN','DE','US','MX','PL'])[1 + n % 6]
FROM generate_series(1, 120) AS n;

CREATE TABLE product.product_suppliers (
  product_id integer NOT NULL REFERENCES product.products,
  supplier_id smallint NOT NULL REFERENCES product.suppliers,
  unit_cost numeric(10, 2) NOT NULL,
  lead_time_days smallint NOT NULL,
  PRIMARY KEY (product_id, supplier_id)
);
INSERT INTO product.product_suppliers
SELECT p.product_id, s.supplier_id,
       round(p.list_price * (0.55 + (s.supplier_id % 10) / 100.0), 2),
       7 + s.supplier_id % 30
FROM product.products p
CROSS JOIN LATERAL (VALUES (1 + p.product_id % 120), (1 + (p.product_id + 60) % 120)) AS s(supplier_id);

-- ---------------------------------------------------------------- inventory (warehouses first: shipments reference them)

CREATE TABLE inventory.warehouses (
  warehouse_id smallint PRIMARY KEY,
  name text NOT NULL UNIQUE,
  region_id smallint NOT NULL REFERENCES crm.regions
);
INSERT INTO inventory.warehouses VALUES
  (1, 'Reno', 1), (2, 'Columbus', 1), (3, 'Rotterdam', 2), (4, 'Leipzig', 2),
  (5, 'Coventry', 3), (6, 'Sydney', 4), (7, 'Sao Paulo', 5), (8, 'Toronto', 6);

-- ---------------------------------------------------------------- sales

CREATE TABLE sales.channels (
  channel_id smallint PRIMARY KEY,
  name text NOT NULL UNIQUE
);
INSERT INTO sales.channels VALUES (1, 'web'), (2, 'mobile app'), (3, 'marketplace'), (4, 'phone');

CREATE TABLE sales.carriers (
  carrier_id smallint PRIMARY KEY,
  name text NOT NULL UNIQUE
);
INSERT INTO sales.carriers VALUES (1, 'FastShip'), (2, 'ParcelOne'), (3, 'GlobalPost'), (4, 'Northline'), (5, 'CityCourier');

CREATE TABLE sales.orders (
  order_id integer PRIMARY KEY,
  customer_id integer NOT NULL REFERENCES crm.customers,
  channel_id smallint NOT NULL REFERENCES sales.channels,
  ordered_at timestamptz NOT NULL,
  status text NOT NULL CHECK (status IN ('pending', 'shipped', 'delivered', 'cancelled')),
  currency char(3) NOT NULL,
  subtotal numeric(12, 2),
  tax_amount numeric(12, 2),
  total_amount numeric(12, 2),
  is_wholesale boolean NOT NULL DEFAULT false
);
COMMENT ON COLUMN sales.orders.currency IS 'Currency of the customer''s region; all amounts on the order, its lines, invoice and payment are in it, in major units.';
COMMENT ON COLUMN sales.orders.subtotal IS 'Sum of quantity × unit_price over the order''s lines.';
COMMENT ON COLUMN sales.orders.tax_amount IS 'subtotal × the customer region''s tax_rate, rounded to cents.';
COMMENT ON COLUMN sales.orders.total_amount IS 'subtotal + tax_amount.';
COMMENT ON COLUMN sales.orders.is_wholesale IS 'Negotiated bulk-contract order; quantities far above retail are expected.';

INSERT INTO sales.orders (order_id, customer_id, channel_id, ordered_at, status, currency)
SELECT o.n, o.customer_id, 1 + o.n % 4, o.ordered_at,
       CASE WHEN o.n % 53 = 0 THEN 'cancelled'
            WHEN o.ordered_at >= timestamptz '2025-12-27' THEN 'pending'
            WHEN o.ordered_at >= timestamptz '2025-12-20' THEN 'shipped'
            ELSE 'delivered' END,
       r.currency
FROM (
  SELECT n, 1 + (n * 7919) % 20000 AS customer_id,
         timestamptz '2025-01-01' + (n - 1) * interval '157.68 seconds' AS ordered_at
  FROM generate_series(1, 200000) AS n
) AS o
JOIN crm.customers c ON c.customer_id = o.customer_id
JOIN crm.regions r ON r.region_id = c.region_id;

CREATE TABLE sales.order_lines (
  order_line_id integer PRIMARY KEY,
  order_id integer NOT NULL REFERENCES sales.orders,
  line_no smallint NOT NULL,
  product_id integer NOT NULL REFERENCES product.products,
  quantity integer NOT NULL,
  unit_price numeric(12, 2) NOT NULL,
  UNIQUE (order_id, line_no)
);
COMMENT ON COLUMN sales.order_lines.quantity IS 'Units ordered. Retail lines hold 1 to 5 units; wholesale orders (sales.orders.is_wholesale) may hold up to 10,000.';
COMMENT ON COLUMN sales.order_lines.unit_price IS 'Local price per unit: see product.price_lists and product.product_prices.';

INSERT INTO sales.order_lines
SELECT row_number() OVER (ORDER BY o.order_id, l.line_no),
       o.order_id, l.line_no, pp.product_id,
       1 + (o.order_id + l.line_no) % 5,
       round(pp.list_price * pl.multiplier, 2)
FROM sales.orders o
CROSS JOIN LATERAL generate_series(1, 1 + o.order_id % 4) AS l(line_no)
JOIN product.product_prices pp
  ON pp.product_id = 1 + (o.order_id * 31 + l.line_no * 977) % 4000
 AND pp.valid_from <= o.ordered_at
 AND (pp.valid_to IS NULL OR o.ordered_at < pp.valid_to)
JOIN product.price_lists pl ON pl.currency = o.currency;

-- Decoy: QA smoke-test orders, zero value, never shipped or invoiced.
INSERT INTO sales.orders (order_id, customer_id, channel_id, ordered_at, status, currency)
SELECT 300000 + k, 20041 + (k - 1) / 3, 1, timestamptz '2025-02-01 09:00' + k * interval '1 day', 'delivered', 'USD'
FROM generate_series(1, 30) AS k;
INSERT INTO sales.order_lines
SELECT 600000 + k, 300000 + k, 1, 1, 1, 0.00
FROM generate_series(1, 30) AS k;

-- Decoy: one wholesale contract order with a bulk quantity.
INSERT INTO sales.orders (order_id, customer_id, channel_id, ordered_at, status, currency, is_wholesale)
VALUES (300100, 77, 4, timestamptz '2025-04-15 10:00', 'delivered', 'CAD', true);
INSERT INTO sales.order_lines
SELECT 600100, 300100, 1, 12, 5000, round(list_price * 1.36, 2)
FROM product.products WHERE product_id = 12;

-- Fault E2: 25 order lines with a negative quantity (totals include them).
UPDATE sales.order_lines SET quantity = -quantity
WHERE order_line_id <= 500000 AND order_line_id % 20000 = 7;

-- Fault H1: Western Europe orders from 3 to 11 September stored in cents.
UPDATE sales.order_lines l SET unit_price = l.unit_price * 100
FROM sales.orders o
WHERE o.order_id = l.order_id AND o.currency = 'EUR'
  AND o.ordered_at >= timestamptz '2025-09-03' AND o.ordered_at < timestamptz '2025-09-12';

UPDATE sales.orders o
SET subtotal = s.subtotal,
    tax_amount = round(s.subtotal * r.tax_rate, 2),
    total_amount = s.subtotal + round(s.subtotal * r.tax_rate, 2)
FROM (SELECT order_id, sum(quantity * unit_price) AS subtotal FROM sales.order_lines GROUP BY order_id) AS s,
     crm.customers c, crm.regions r
WHERE s.order_id = o.order_id AND c.customer_id = o.customer_id AND r.region_id = c.region_id;
ALTER TABLE sales.orders
  ALTER COLUMN subtotal SET NOT NULL,
  ALTER COLUMN tax_amount SET NOT NULL,
  ALTER COLUMN total_amount SET NOT NULL;

-- Fault H5: marketplace orders in October were never taxed.
UPDATE sales.orders SET tax_amount = 0, total_amount = subtotal
WHERE channel_id = 3 AND ordered_at >= timestamptz '2025-10-01' AND ordered_at < timestamptz '2025-11-01';

-- Fault M1: 35 orders whose first line changed after the subtotal was set.
UPDATE sales.order_lines SET unit_price = unit_price + 10
WHERE line_no = 1 AND order_id <= 200000 AND order_id % 5711 = 0;

-- Fault H2: the 20 November order import ran twice under new order ids.
CREATE TEMP TABLE dup_map AS
SELECT order_id AS original_id, 200000 + row_number() OVER (ORDER BY order_id) AS order_id
FROM sales.orders
WHERE order_id <= 200000
  AND ordered_at >= timestamptz '2025-11-20' AND ordered_at < timestamptz '2025-11-21';
INSERT INTO sales.orders
SELECT m.order_id, o.customer_id, o.channel_id, o.ordered_at, o.status, o.currency,
       o.subtotal, o.tax_amount, o.total_amount, o.is_wholesale
FROM dup_map m JOIN sales.orders o ON o.order_id = m.original_id;
INSERT INTO sales.order_lines
SELECT (SELECT max(order_line_id) FROM sales.order_lines WHERE order_line_id < 600000)
         + row_number() OVER (ORDER BY m.order_id, l.line_no),
       m.order_id, l.line_no, l.product_id, l.quantity, l.unit_price
FROM dup_map m JOIN sales.order_lines l ON l.order_id = m.original_id;

CREATE TABLE sales.shipments (
  shipment_id integer PRIMARY KEY,
  order_id integer NOT NULL UNIQUE REFERENCES sales.orders,
  warehouse_id smallint NOT NULL REFERENCES inventory.warehouses,
  carrier_id smallint NOT NULL REFERENCES sales.carriers,
  shipped_at timestamptz NOT NULL,
  delivered_at timestamptz
);
INSERT INTO sales.shipments
SELECT o.order_id, o.order_id, 1 + o.order_id % 8, 1 + o.order_id % 5,
       o.ordered_at + (1 + o.order_id % 3) * interval '1 day' + interval '6 hours',
       CASE WHEN o.status = 'delivered'
            THEN o.ordered_at + (3 + o.order_id % 3 + o.order_id % 4) * interval '1 day' + interval '6 hours' END
FROM sales.orders o
JOIN crm.customers c USING (customer_id)
WHERE o.status IN ('shipped', 'delivered') AND NOT c.is_test;

CREATE TABLE sales.returns (
  return_id integer PRIMARY KEY,
  order_id integer NOT NULL REFERENCES sales.orders,
  order_line_id integer NOT NULL REFERENCES sales.order_lines,
  quantity integer NOT NULL,
  reason text NOT NULL,
  received_at timestamptz NOT NULL
);

-- ---------------------------------------------------------------- billing

CREATE TABLE billing.payment_terms (
  terms_id smallint PRIMARY KEY,
  name text NOT NULL UNIQUE,
  days smallint NOT NULL
);
INSERT INTO billing.payment_terms VALUES (1, 'Net 30', 30), (2, 'Net 45', 45);

CREATE TABLE billing.invoices (
  invoice_id integer PRIMARY KEY,
  invoice_number text NOT NULL UNIQUE,
  order_id integer NOT NULL UNIQUE REFERENCES sales.orders,
  customer_id integer NOT NULL REFERENCES crm.customers,
  currency char(3) NOT NULL,
  amount numeric(12, 2) NOT NULL,
  terms_id smallint NOT NULL REFERENCES billing.payment_terms,
  issued_on date NOT NULL,
  due_on date NOT NULL,
  status text NOT NULL CHECK (status IN ('open', 'paid', 'void'))
);
COMMENT ON TABLE billing.invoices IS 'One invoice per shipped order, issued on the ship date for the order total. Data as of 2025-12-31.';
COMMENT ON COLUMN billing.invoices.status IS 'paid once a settled payment is received. Open invoices past due_on are collections cases worked outside this database and are expected.';
INSERT INTO billing.invoices
SELECT o.order_id, 'INV-' || lpad(o.order_id::text, 7, '0'), o.order_id, o.customer_id,
       o.currency, o.total_amount, t.terms_id,
       s.shipped_at::date, s.shipped_at::date + t.days,
       CASE WHEN s.shipped_at < timestamptz '2025-12-01' AND o.order_id % 97 <> 0 THEN 'paid' ELSE 'open' END
FROM sales.orders o
JOIN sales.shipments s USING (order_id)
JOIN crm.customers c ON c.customer_id = o.customer_id
JOIN billing.payment_terms t ON t.terms_id = CASE WHEN c.segment_id = 4 THEN 2 ELSE 1 END;

CREATE TABLE billing.credit_notes (
  credit_note_id integer PRIMARY KEY,
  invoice_id integer NOT NULL REFERENCES billing.invoices,
  return_id integer NOT NULL UNIQUE REFERENCES sales.returns,
  amount numeric(12, 2) NOT NULL,
  issued_on date NOT NULL
);
COMMENT ON TABLE billing.credit_notes IS 'One credit note per return, for the amount refunded.';

-- ---------------------------------------------------------------- payments

CREATE TABLE payments.payment_methods (
  method_id smallint PRIMARY KEY,
  name text NOT NULL UNIQUE
);
INSERT INTO payments.payment_methods VALUES
  (1, 'card'), (2, 'bank transfer'), (3, 'wallet'), (4, 'direct debit'), (5, 'invoice credit');

CREATE TABLE payments.payments (
  payment_id integer PRIMARY KEY,
  invoice_id integer NOT NULL,
  method_id smallint NOT NULL REFERENCES payments.payment_methods,
  currency char(3) NOT NULL,
  amount numeric(12, 2) NOT NULL,
  paid_at timestamptz NOT NULL,
  status text NOT NULL
);
COMMENT ON TABLE payments.payments IS 'Settled payments imported nightly from the payment processor feed. invoice_id is the billing.invoices key; it is not enforced because the feed loads before billing. A payment is in its invoice''s currency.';
INSERT INTO payments.payments
SELECT i.invoice_id, i.invoice_id, 1 + i.invoice_id % 5, i.currency, i.amount,
       i.issued_on + (i.invoice_id % 20) * interval '1 day' + interval '14 hours',
       'settled'
FROM billing.invoices i
WHERE i.status = 'paid';

INSERT INTO sales.returns
SELECT row_number() OVER (ORDER BY o.order_id), o.order_id, l.order_line_id, 1,
       (ARRAY['damaged', 'wrong item', 'not as described', 'changed mind'])[1 + o.order_id % 4],
       s.delivered_at + interval '5 days'
FROM sales.orders o
JOIN sales.shipments s USING (order_id)
JOIN sales.order_lines l ON l.order_id = o.order_id AND l.line_no = 1
JOIN payments.payments p ON p.invoice_id = o.order_id
WHERE o.status = 'delivered' AND o.order_id % 25 = 3 AND o.order_id % 5711 <> 0
  AND NOT EXISTS (SELECT 1 FROM sales.order_lines x WHERE x.order_id = o.order_id AND x.quantity <= 0);

CREATE TABLE payments.refunds (
  refund_id integer PRIMARY KEY,
  payment_id integer NOT NULL REFERENCES payments.payments,
  return_id integer NOT NULL UNIQUE REFERENCES sales.returns,
  amount numeric(12, 2) NOT NULL,
  refunded_at timestamptz NOT NULL
);
COMMENT ON TABLE payments.refunds IS 'Refunds for returned units, paid back against the original payment.';
INSERT INTO payments.refunds
SELECT r.return_id, p.payment_id, r.return_id, l.unit_price * r.quantity,
       greatest(r.received_at, p.paid_at) + interval '2 days'
FROM sales.returns r
JOIN sales.order_lines l ON l.order_line_id = r.order_line_id
JOIN payments.payments p ON p.invoice_id = r.order_id;

INSERT INTO billing.credit_notes
SELECT r.return_id, r.order_id, r.return_id, f.amount, f.refunded_at::date
FROM sales.returns r JOIN payments.refunds f USING (return_id);

CREATE TABLE payments.fx_rates (
  currency char(3) NOT NULL,
  rate_date date NOT NULL,
  usd_per_unit numeric(12, 6) NOT NULL,
  PRIMARY KEY (currency, rate_date)
);
COMMENT ON TABLE payments.fx_rates IS 'Daily closing rate: US dollars per one unit of the currency.';
INSERT INTO payments.fx_rates
SELECT pl.currency, d::date,
       CASE WHEN pl.currency = 'USD' THEN 1
            ELSE round(((1 / pl.multiplier::float8) * (1 + 0.01 * sin(extract(doy FROM d) / 9.0)))::numeric, 6) END
FROM product.price_lists pl
CROSS JOIN generate_series(date '2025-01-01', date '2025-12-31', interval '1 day') AS d;

-- ---------------------------------------------------------------- ledger

CREATE TABLE ledger.accounts (
  account_code text PRIMARY KEY,
  name text NOT NULL UNIQUE,
  kind text NOT NULL CHECK (kind IN ('asset', 'liability', 'revenue', 'expense'))
);
INSERT INTO ledger.accounts VALUES
  ('1000', 'Cash', 'asset'), ('1100', 'Accounts receivable', 'asset'), ('1200', 'Inventory', 'asset'),
  ('2000', 'Accounts payable', 'liability'), ('4000', 'Gross sales', 'revenue'),
  ('5000', 'Cost of goods sold', 'expense');

CREATE TABLE ledger.fiscal_periods (
  period_id smallint PRIMARY KEY,
  starts_on date NOT NULL,
  ends_on date NOT NULL,
  is_closed boolean NOT NULL
);
INSERT INTO ledger.fiscal_periods
SELECT m, make_date(2025, m, 1), (make_date(2025, m, 1) + interval '1 month - 1 day')::date, m < 12
FROM generate_series(1, 12) AS m;

CREATE TABLE ledger.journal_entries (
  entry_id integer PRIMARY KEY,
  journal text NOT NULL CHECK (journal IN ('SALES', 'CASH')),
  entry_date date NOT NULL,
  period_id smallint NOT NULL REFERENCES ledger.fiscal_periods,
  description text NOT NULL,
  UNIQUE (journal, entry_date)
);
COMMENT ON TABLE ledger.journal_entries IS 'Daily summary postings in USD: one SALES entry per day for the invoices issued that day, one CASH entry per day for the payments received that day, each converted at that day''s payments.fx_rates rate.';

CREATE TABLE ledger.journal_lines (
  journal_line_id integer PRIMARY KEY,
  entry_id integer NOT NULL REFERENCES ledger.journal_entries,
  account_code text NOT NULL REFERENCES ledger.accounts,
  debit numeric(14, 2) NOT NULL DEFAULT 0,
  credit numeric(14, 2) NOT NULL DEFAULT 0
);

CREATE TEMP TABLE daily AS
SELECT 'SALES'::text AS journal, i.issued_on AS entry_date, round(sum(i.amount * f.usd_per_unit), 2) AS amount
FROM billing.invoices i
JOIN payments.fx_rates f ON f.currency = i.currency AND f.rate_date = i.issued_on
GROUP BY i.issued_on
UNION ALL
SELECT 'CASH', p.paid_at::date, round(sum(p.amount * f.usd_per_unit), 2)
FROM payments.payments p
JOIN payments.fx_rates f ON f.currency = p.currency AND f.rate_date = p.paid_at::date
GROUP BY p.paid_at::date;

INSERT INTO ledger.journal_entries
SELECT row_number() OVER (ORDER BY entry_date, journal), journal, entry_date,
       extract(month FROM entry_date)::smallint,
       CASE journal WHEN 'SALES' THEN 'Invoices issued ' ELSE 'Payments received ' END || entry_date
FROM daily;
INSERT INTO ledger.journal_lines (journal_line_id, entry_id, account_code, debit, credit)
SELECT row_number() OVER (ORDER BY e.entry_id, side.n), e.entry_id,
       CASE WHEN d.journal = 'SALES' THEN (ARRAY['1100', '4000'])[side.n] ELSE (ARRAY['1000', '1100'])[side.n] END,
       CASE WHEN side.n = 1 THEN d.amount ELSE 0 END,
       CASE WHEN side.n = 2 THEN d.amount ELSE 0 END
FROM daily d
JOIN ledger.journal_entries e ON e.journal = d.journal AND e.entry_date = d.entry_date
CROSS JOIN (VALUES (1), (2)) AS side(n);

-- ---------------------------------------------------------------- inventory

CREATE TABLE inventory.stock_movements (
  movement_id integer PRIMARY KEY,
  warehouse_id smallint NOT NULL REFERENCES inventory.warehouses,
  product_id integer NOT NULL REFERENCES product.products,
  quantity_change integer NOT NULL,
  reason text NOT NULL CHECK (reason IN ('opening balance', 'receipt', 'pick')),
  moved_at timestamptz NOT NULL
);
COMMENT ON TABLE inventory.stock_movements IS 'Movements recorded by the warehouse system. Picks are batched per wave and receipts per pallet, so neither links to individual orders or purchase orders.';
INSERT INTO inventory.stock_movements
SELECT row_number() OVER (ORDER BY p, w), w, p, 200, 'opening balance', timestamptz '2025-01-01'
FROM generate_series(1, 4000) AS p, generate_series(1, 8) AS w
WHERE (p + w) % 2 = 0;
INSERT INTO inventory.stock_movements
SELECT 16000 + n, 1 + (p - 1 + 2 * (n % 4)) % 8, p,
       CASE WHEN n % 3 = 0 THEN 40 + n % 60 ELSE -(1 + n % 5) END,
       CASE WHEN n % 3 = 0 THEN 'receipt' ELSE 'pick' END,
       timestamptz '2025-01-02' + n * interval '3.7 minutes'
FROM (SELECT n, 1 + (n * 13) % 4000 AS p FROM generate_series(1, 134000) AS n) AS m;

CREATE TABLE inventory.stock_levels (
  warehouse_id smallint NOT NULL REFERENCES inventory.warehouses,
  product_id integer NOT NULL REFERENCES product.products,
  on_hand integer NOT NULL,
  reserved integer NOT NULL,
  reorder_point integer NOT NULL,
  counted_at timestamptz NOT NULL,
  PRIMARY KEY (warehouse_id, product_id)
);
COMMENT ON COLUMN inventory.stock_levels.on_hand IS 'Units on hand; equals the sum of quantity_change in inventory.stock_movements for this warehouse and product.';
INSERT INTO inventory.stock_levels
SELECT warehouse_id, product_id, sum(quantity_change), (product_id + warehouse_id) % 7, 25,
       timestamptz '2025-12-31 23:00'
FROM inventory.stock_movements
GROUP BY warehouse_id, product_id;

CREATE TABLE inventory.purchase_orders (
  purchase_order_id integer PRIMARY KEY,
  supplier_id smallint NOT NULL REFERENCES product.suppliers,
  warehouse_id smallint NOT NULL REFERENCES inventory.warehouses,
  ordered_on date NOT NULL,
  status text NOT NULL CHECK (status IN ('open', 'received'))
);
INSERT INTO inventory.purchase_orders
SELECT k, 1 + k % 120, 1 + k % 8, date '2025-01-02' + (k * 363) / 5000,
       CASE WHEN k > 4850 THEN 'open' ELSE 'received' END
FROM generate_series(1, 5000) AS k;

CREATE TABLE inventory.purchase_order_lines (
  purchase_order_line_id integer PRIMARY KEY,
  purchase_order_id integer NOT NULL REFERENCES inventory.purchase_orders,
  product_id integer NOT NULL REFERENCES product.products,
  quantity_ordered integer NOT NULL,
  quantity_received integer NOT NULL,
  unit_cost numeric(10, 2) NOT NULL
);
INSERT INTO inventory.purchase_order_lines
SELECT (po.purchase_order_id - 1) * 4 + i, po.purchase_order_id, ps.product_id,
       50 + (po.purchase_order_id + i) % 150,
       CASE WHEN po.status = 'received' THEN 50 + (po.purchase_order_id + i) % 150 ELSE 0 END,
       ps.unit_cost
FROM inventory.purchase_orders po
CROSS JOIN generate_series(1, 4) AS i
JOIN product.product_suppliers ps
  ON ps.supplier_id = po.supplier_id
 AND ps.product_id = (po.supplier_id - 1) + 120 * (1 + (po.purchase_order_id + i * 7) % 32);

-- ---------------------------------------------------------------- planted faults (see faults.json)

-- E1: 40 customers created twice, the copy's email differs only in case or a trailing space.
INSERT INTO crm.customers (customer_id, full_name, email, region_id, segment_id, sales_rep_id, created_at)
SELECT 20001 + k, c.full_name,
       CASE WHEN k % 2 = 0 THEN upper(c.email) ELSE c.email || ' ' END,
       c.region_id, c.segment_id, c.sales_rep_id,
       timestamptz '2025-03-02' + k * interval '9 hours'
FROM generate_series(0, 39) AS k
JOIN crm.customers c ON c.customer_id = 1 + 500 * k;

-- E3: 30 shipments delivered before they were shipped.
UPDATE sales.shipments SET delivered_at = shipped_at - interval '2 days'
WHERE shipment_id IN (
  SELECT shipment_id FROM sales.shipments
  WHERE delivered_at IS NOT NULL AND shipment_id <= 200000
  ORDER BY (shipment_id * 7919) % 100003, shipment_id
  LIMIT 30);

-- E5: 12 products with a zero list price.
UPDATE product.products SET list_price = 0 WHERE product_id % 333 = 0;

-- M2: 20 payments whose invoice does not exist.
INSERT INTO payments.payments
SELECT 900000 + k, 9000000 + k, 2, 'USD', 100 + k * 7.5,
       timestamptz '2025-10-06 14:00' + k * interval '1 day', 'settled'
FROM generate_series(1, 20) AS k;

-- M3: 14 refunds larger than the payment they refund.
UPDATE payments.refunds f SET amount = round(p.amount * 1.5, 2)
FROM payments.payments p
WHERE p.payment_id = f.payment_id
  AND f.refund_id IN (SELECT refund_id FROM payments.refunds ORDER BY (refund_id * 7919) % 10007, refund_id LIMIT 14);

-- M4: 45 invoices marked paid with no payment.
DELETE FROM payments.payments WHERE payment_id IN (
  SELECT p.payment_id FROM payments.payments p
  WHERE p.payment_id <= 200000
    AND NOT EXISTS (SELECT 1 FROM payments.refunds f WHERE f.payment_id = p.payment_id)
  ORDER BY (p.payment_id::bigint * 104729) % 100019, p.payment_id
  LIMIT 45);

-- M6: 24 EUR payments recorded in USD for the same amount.
UPDATE payments.payments SET currency = 'USD' WHERE payment_id IN (
  SELECT p.payment_id FROM payments.payments p
  WHERE p.currency = 'EUR' AND p.payment_id <= 200000
    AND NOT EXISTS (SELECT 1 FROM payments.refunds f WHERE f.payment_id = p.payment_id)
  ORDER BY (p.payment_id::bigint * 15485863) % 100043, p.payment_id
  LIMIT 24);

-- M5: 16 delivered orders later marked cancelled (shipment, invoice and payment remain).
UPDATE sales.orders SET status = 'cancelled' WHERE order_id IN (
  SELECT order_id FROM sales.orders
  WHERE status = 'delivered' AND order_id <= 200000 AND order_id % 12007 = 5
  ORDER BY order_id LIMIT 16);

-- E4: 18 delivered orders whose order date moved six years ahead.
UPDATE sales.orders SET ordered_at = ordered_at + interval '6 years' WHERE order_id IN (
  SELECT order_id FROM sales.orders
  WHERE status = 'delivered' AND order_id <= 200000 AND order_id % 11003 = 9
  ORDER BY order_id LIMIT 18);

-- M7: 28 stock levels that drifted from their movements.
UPDATE inventory.stock_levels SET on_hand = on_hand + 37
WHERE (warehouse_id, product_id) IN (
  SELECT warehouse_id, product_id FROM inventory.stock_levels
  ORDER BY (product_id * 7919 + warehouse_id) % 10007, product_id, warehouse_id
  LIMIT 28);

-- H3: AUD rates inverted for 14 days in August.
UPDATE payments.fx_rates SET usd_per_unit = round(1 / usd_per_unit, 6)
WHERE currency = 'AUD' AND rate_date BETWEEN date '2025-08-10' AND date '2025-08-23';

-- H4: the SALES journal entry for 14 June is missing.
DELETE FROM ledger.journal_lines WHERE entry_id IN (
  SELECT entry_id FROM ledger.journal_entries WHERE journal = 'SALES' AND entry_date = date '2025-06-14');
DELETE FROM ledger.journal_entries WHERE journal = 'SALES' AND entry_date = date '2025-06-14';

-- ---------------------------------------------------------------- reader

CREATE ROLE daita_audit_reader LOGIN PASSWORD 'daita_audit_reader_password';
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA crm, product, sales, billing, payments, inventory, ledger TO daita_audit_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA crm, product, sales, billing, payments, inventory, ledger TO daita_audit_reader;

ANALYZE;
INSERT INTO fixture.status VALUES (true);
