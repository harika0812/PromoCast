# PostgreSQL schema migration plan

## Status and scope

The approved schema was validated on a disposable clone on 2026-12-28. The
live database was inspected read-only; no DDL, CSV import, or cutover was
performed against it.

The proposed DDL creates a new `promocast_v2` schema alongside the existing
objects. It does not alter or drop the existing seven-table schema. The live
catalog contains the existing seven PromoCast tables in `public`, all empty,
plus a `setup_test` table with one row. `promocast_v2` was absent from the live
database at inspection time. The existing public sales table uses
`(date, store_nbr, family)` as its primary key and has no source ID; the
existing holiday table has no source-file identity columns and defaults
`transferred` to false. These are reasons to retain the proposed schema
side-by-side rather than alter the old tables in place.

The clone `promocast_schema_validation_20261228` was created from `promocast`.
The checked-in DDL successfully created all seven `promocast_v2` tables,
their keys, constraints, and indexes. The six CSVs were then imported to the
clone in a single transaction and reconciled exactly against their source
snapshot. The clone contains 54 stores, 33 product families, 3,029,400 sales
(3,000,888 train and 28,512 test), 1,218 oil rows, 350 holiday events, 9,950
store-event mappings, and 83,488 transaction rows. All 43 missing oil prices
remain NULL; all 12 transferred-event values are preserved. No absent
transaction rows were synthesized.

The integration test also forced a PostgreSQL error during fact loading and
verified that all table counts remained unchanged after rollback. An identical
rerun inserted zero rows. The final unit and PostgreSQL integration test run
passed all 16 tests. The clone's legacy `public` table counts still match the
source database. The clone is retained for review.

The connection used the `postgres` role, which has database-creation and
superuser privileges. Use a dedicated least-privilege role for the deployed
application. The live `promocast` database remains unchanged: it has no
`promocast_v2` schema and no imported source rows. Live migration/import and
cutover remain pending separate approval.

## Pre-migration checks

1. The target database, effective role, schemas, tables, exact row counts,
   constraints, indexes, and active connections were inspected read-only.
   Repeat this inventory immediately before any live migration.
2. `promocast_v2` was absent in the live catalog at inspection time. Recheck
   before applying; the schema script is intentionally fail-fast and does not
   hide a partial or conflicting prior run.
3. Take a verified backup and record its location and restore procedure before
   any live DDL or import.
4. Compare the then-current live database with checked-in
   [`../sql/schema.sql`](../sql/schema.sql). Resolve discrepancies before
   applying anything.

## Non-destructive rollout

1. The checked-in `schema.sql` has been applied successfully to the disposable
   clone named above. It wraps schema creation and table DDL in a transaction.
   For any later clone refresh or separately approved live application, use
   fail-fast mode, for example:

   ```powershell
   psql "$env:PROMOCAST_DATABASE_URL" -v ON_ERROR_STOP=1 -f sql/schema.sql
   ```

   Do not put the connection string value in this document, shell history, or
   source control.
2. Review generated columns, keys, foreign keys, and checks using the
   read-only queries in [`../sql/schema_validation.sql`](../sql/schema_validation.sql).
3. For the live database, create the side-by-side `promocast_v2` schema only
   after a separate execution approval. Do not rename, drop, truncate, or
   rewrite current tables as part of this phase.
4. The CSV-to-PostgreSQL pipeline has been implemented and tested on the
   disposable clone. Before any live import, recheck source-file fingerprints,
   idempotency, row reconciliation, least-privilege access, and explicit
   handling for any rejected row.
5. Keep existing tables untouched through subsequent load and application
   verification. Cutover and rollback steps require their own approval; rollback
   should switch the application back to the old schema rather than delete
   data.

## Import invariants for the later loading phase

- Preserve every train/test Kaggle `id` as `fact_sales.source_id`; use it to
  align predictions with test rows instead of relying on row order.
- Keep `dataset_split` limited to the original `train` and `test` sources.
  Validation data is a chronological subset of train, not a third source
  split.
- Inspect sales before enforcing the non-negative constraint. For the current
  CSV snapshot, train sales were observed to contain 3,000,888 values, with
  zero nulls, zero negatives, minimum 0, and maximum 124,717.
- Identify each holiday source row by its source file SHA-256 and one-based
  data-row number excluding the header. Use the resulting internal
  `event_id` in `store_holiday_mapping`.
- Preserve `transferred` exactly as supplied. Do not coerce it to false or
  conflate transferred events with ordinary event flags.
- Do not create transaction rows for absent date/store pairs or convert those
  gaps to zero.

## Review queries

The read-only schema and post-import invariant queries are maintained in
[`../sql/schema_validation.sql`](../sql/schema_validation.sql). Review them
before execution. In particular, expected source row counts and imported
counts must be compared explicitly; foreign-key checks alone do not prove
completeness.
