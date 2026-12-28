-- All statements are read-only.
-- Pre-migration inventory queries can run with read-only database access.
-- promocast_v2 queries require schema creation and/or import to be approved.

-- Pre-migration: inventory non-system base tables in the connected database.
SELECT table_schema, table_name
FROM information_schema.tables
WHERE table_type = 'BASE TABLE'
  AND table_schema NOT IN ('pg_catalog', 'information_schema')
ORDER BY table_schema, table_name;

-- Pre-migration: inspect constraints before planning a migration.
SELECT constraint_schema, table_name, constraint_name, constraint_type
FROM information_schema.table_constraints
WHERE constraint_schema NOT IN ('pg_catalog', 'information_schema')
ORDER BY constraint_schema, table_name, constraint_type, constraint_name;

-- Post-DDL: confirm the expected seven base tables exist in the new schema.
SELECT table_name
FROM information_schema.tables
WHERE table_schema = 'promocast_v2'
  AND table_type = 'BASE TABLE'
ORDER BY table_name;

-- 2. Inspect column types and nullability.
SELECT table_name, ordinal_position, column_name, data_type, is_nullable
FROM information_schema.columns
WHERE table_schema = 'promocast_v2'
ORDER BY table_name, ordinal_position;

-- Post-DDL: inspect keys, foreign keys, unique constraints, and checks.
SELECT table_name, constraint_name, constraint_type
FROM information_schema.table_constraints
WHERE table_schema = 'promocast_v2'
ORDER BY table_name, constraint_type, constraint_name;

-- After import: source row counts must match the six-file snapshot used here.
-- Update expected counts only when the source files are intentionally refreshed.
WITH expected(dataset_split, expected_rows) AS (
    VALUES ('train'::TEXT, 3000888::BIGINT), ('test'::TEXT, 28512::BIGINT)
),
actual AS (
    SELECT dataset_split, COUNT(*) AS actual_rows
    FROM promocast_v2.fact_sales
    GROUP BY dataset_split
)
SELECT expected.dataset_split, expected.expected_rows,
       COALESCE(actual.actual_rows, 0) AS actual_rows
FROM expected
LEFT JOIN actual USING (dataset_split)
WHERE expected.expected_rows <> COALESCE(actual.actual_rows, 0);

-- After import: row totals and target/source-ID bounds by original split.
SELECT
    dataset_split,
    COUNT(*) AS row_count,
    COUNT(sales) AS rows_with_sales,
    COUNT(*) FILTER (WHERE sales IS NULL) AS null_sales_rows,
    COUNT(*) FILTER (WHERE sales < 0) AS negative_sales_rows,
    COUNT(*) FILTER (WHERE source_id < 0) AS negative_source_id_rows,
    MIN(source_id) AS min_source_id,
    MAX(source_id) AS max_source_id,
    MIN(date) AS min_date,
    MAX(date) AS max_date
FROM promocast_v2.fact_sales
GROUP BY dataset_split
ORDER BY dataset_split;

-- After import: dimension/fact row counts must match the inspected CSV snapshot.
WITH expected(table_name, expected_rows) AS (
    VALUES
        ('dim_stores'::TEXT, 54::BIGINT),
        ('dim_product_family', 33::BIGINT),
        ('fact_oil_prices', 1218::BIGINT),
        ('holiday_events', 350::BIGINT),
        ('fact_transactions', 83488::BIGINT)
),
actual(table_name, actual_rows) AS (
    SELECT 'dim_stores', COUNT(*) FROM promocast_v2.dim_stores
    UNION ALL
    SELECT 'dim_product_family', COUNT(*) FROM promocast_v2.dim_product_family
    UNION ALL
    SELECT 'fact_oil_prices', COUNT(*) FROM promocast_v2.fact_oil_prices
    UNION ALL
    SELECT 'holiday_events', COUNT(*) FROM promocast_v2.holiday_events
    UNION ALL
    SELECT 'fact_transactions', COUNT(*) FROM promocast_v2.fact_transactions
)
SELECT expected.table_name, expected.expected_rows, actual.actual_rows
FROM expected
JOIN actual USING (table_name)
WHERE expected.expected_rows <> actual.actual_rows;

-- 5. After import: this query must return no rows.
SELECT dataset_split, date, store_nbr, family, COUNT(*) AS duplicate_count
FROM promocast_v2.fact_sales
GROUP BY dataset_split, date, store_nbr, family
HAVING COUNT(*) > 1;

-- 6. After import: source-row identities must not be duplicated.
SELECT source_file_sha256, source_row_number, COUNT(*) AS duplicate_count
FROM promocast_v2.holiday_events
GROUP BY source_file_sha256, source_row_number
HAVING COUNT(*) > 1;

-- After import: every source holiday row should have at least one scoped store
-- association. Investigate returned rows instead of silently omitting events.
SELECT events.source_file_sha256, events.source_row_number,
       events.date, events.locale, events.locale_name
FROM promocast_v2.holiday_events AS events
WHERE NOT EXISTS (
    SELECT 1
    FROM promocast_v2.store_holiday_mapping AS mapping
    WHERE mapping.event_id = events.event_id
);

-- 7. After import: foreign-key orphans must not exist.
SELECT 'sales_store' AS relationship, COUNT(*) AS orphan_rows
FROM promocast_v2.fact_sales AS sales
LEFT JOIN promocast_v2.dim_stores AS stores
    ON stores.store_nbr = sales.store_nbr
WHERE stores.store_nbr IS NULL
UNION ALL
SELECT 'sales_family', COUNT(*)
FROM promocast_v2.fact_sales AS sales
LEFT JOIN promocast_v2.dim_product_family AS families
    ON families.family = sales.family
WHERE families.family IS NULL
UNION ALL
SELECT 'transactions_store', COUNT(*)
FROM promocast_v2.fact_transactions AS transactions
LEFT JOIN promocast_v2.dim_stores AS stores
    ON stores.store_nbr = transactions.store_nbr
WHERE stores.store_nbr IS NULL
UNION ALL
SELECT 'holiday_store', COUNT(*)
FROM promocast_v2.store_holiday_mapping AS mapping
LEFT JOIN promocast_v2.dim_stores AS stores
    ON stores.store_nbr = mapping.store_nbr
WHERE stores.store_nbr IS NULL
UNION ALL
SELECT 'holiday_event', COUNT(*)
FROM promocast_v2.store_holiday_mapping AS mapping
LEFT JOIN promocast_v2.holiday_events AS events
    ON events.event_id = mapping.event_id
WHERE events.event_id IS NULL;

-- 8. After import: transferred remains an independent source attribute.
SELECT transferred, COUNT(*) AS event_rows
FROM promocast_v2.holiday_events
GROUP BY transferred
ORDER BY transferred;

-- Validation observations are chronological subsets of train data and are not
-- persisted as a third dataset_split value. Define cutoffs in the modeling
-- workflow and verify that each validation date is later than its fit window.
