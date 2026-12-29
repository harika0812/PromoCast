-- Reusable, train-only business analytics for SQL and reporting consumers.
-- All views preserve their documented grain and are descriptive, not causal.
BEGIN;

CREATE SCHEMA IF NOT EXISTS promocast_analytics;

-- Grain: one row per store.
CREATE OR REPLACE VIEW promocast_analytics.v_sales_by_store AS
WITH store_totals AS (
    SELECT
        sales.store_nbr,
        stores.city,
        stores.state,
        stores.type AS store_type,
        stores.cluster,
        COUNT(*) AS sales_observations,
        COUNT(DISTINCT sales.date) AS observed_days,
        SUM(sales.sales) AS total_sales,
        AVG(sales.sales) AS avg_sales_per_product_family_day,
        SUM(sales.sales) / NULLIF(COUNT(DISTINCT sales.date), 0)
            AS avg_daily_store_sales
    FROM promocast_v2.fact_sales AS sales
    JOIN promocast_v2.dim_stores AS stores
      ON stores.store_nbr = sales.store_nbr
    WHERE sales.dataset_split = 'train'
    GROUP BY
        sales.store_nbr,
        stores.city,
        stores.state,
        stores.type,
        stores.cluster
)
SELECT
    store_totals.*,
    RANK() OVER (ORDER BY total_sales DESC) AS sales_rank
FROM store_totals;

-- Grain: one row per product family.
CREATE OR REPLACE VIEW promocast_analytics.v_sales_by_product_family AS
WITH family_totals AS (
    SELECT
        sales.family,
        COUNT(*) AS sales_observations,
        COUNT(DISTINCT sales.store_nbr) AS observed_stores,
        COUNT(DISTINCT sales.date) AS observed_days,
        SUM(sales.sales) AS total_sales,
        AVG(sales.sales) AS avg_sales_per_store_family_day
    FROM promocast_v2.fact_sales AS sales
    WHERE sales.dataset_split = 'train'
    GROUP BY sales.family
)
SELECT
    family_totals.*,
    RANK() OVER (ORDER BY total_sales DESC) AS sales_rank
FROM family_totals;

-- Grain: one row per date; totals include all stores and product families.
CREATE OR REPLACE VIEW promocast_analytics.v_sales_daily AS
SELECT
    sales.date,
    COUNT(*) AS sales_observations,
    COUNT(DISTINCT sales.store_nbr) AS observed_stores,
    COUNT(DISTINCT sales.family) AS observed_product_families,
    SUM(sales.sales) AS total_sales,
    AVG(sales.sales) AS avg_sales_per_store_family
FROM promocast_v2.fact_sales AS sales
WHERE sales.dataset_split = 'train'
GROUP BY sales.date;

-- Grain: one row per calendar month.
CREATE OR REPLACE VIEW promocast_analytics.v_sales_monthly AS
SELECT
    DATE_TRUNC('month', daily.date)::date AS month_start,
    COUNT(*) AS observed_days,
    SUM(daily.total_sales) AS total_sales,
    AVG(daily.total_sales) AS avg_daily_sales,
    MIN(daily.total_sales) AS min_daily_sales,
    MAX(daily.total_sales) AS max_daily_sales
FROM promocast_analytics.v_sales_daily AS daily
GROUP BY DATE_TRUNC('month', daily.date)::date;

-- Grain: one row per family and promoted/not-promoted/unknown status.
-- These are associations in observational data, not a causal promotion effect.
CREATE OR REPLACE VIEW promocast_analytics.v_promotion_performance AS
SELECT
    sales.family,
    CASE
        WHEN sales.onpromotion IS NULL THEN 'unknown'
        WHEN sales.onpromotion > 0 THEN 'promoted'
        ELSE 'not_promoted'
    END AS promotion_status,
    COUNT(*) AS sales_observations,
    COUNT(DISTINCT sales.store_nbr) AS observed_stores,
    COUNT(DISTINCT sales.date) AS observed_days,
    SUM(sales.sales) AS total_sales,
    AVG(sales.sales) AS avg_sales_per_store_family_day,
    AVG(sales.onpromotion) AS avg_promotion_count
FROM promocast_v2.fact_sales AS sales
WHERE sales.dataset_split = 'train'
GROUP BY
    sales.family,
    CASE
        WHEN sales.onpromotion IS NULL THEN 'unknown'
        WHEN sales.onpromotion > 0 THEN 'promoted'
        ELSE 'not_promoted'
    END;

-- Grain: one row per training store/date. Event details are aggregated before
-- the join so multiple same-date events cannot multiply sales observations.
CREATE OR REPLACE VIEW promocast_analytics.v_store_date_holiday_demand AS
WITH daily_sales AS (
    SELECT
        sales.date,
        sales.store_nbr,
        COUNT(*) AS product_family_rows,
        SUM(sales.sales) AS daily_sales
    FROM promocast_v2.fact_sales AS sales
    WHERE sales.dataset_split = 'train'
    GROUP BY sales.date, sales.store_nbr
),
events_by_store_date AS (
    SELECT
        event.date,
        mapping.store_nbr,
        COUNT(*) AS mapped_event_count,
        COUNT(*) FILTER (WHERE NOT event.transferred)
            AS non_transferred_event_count,
        COUNT(*) FILTER (WHERE event.transferred)
            AS transferred_event_count
    FROM promocast_v2.store_holiday_mapping AS mapping
    JOIN promocast_v2.holiday_events AS event
      ON event.event_id = mapping.event_id
    GROUP BY event.date, mapping.store_nbr
)
SELECT
    daily.date,
    daily.store_nbr,
    daily.product_family_rows,
    daily.daily_sales,
    COALESCE(events.mapped_event_count, 0) AS mapped_event_count,
    COALESCE(events.non_transferred_event_count, 0)
        AS non_transferred_event_count,
    COALESCE(events.transferred_event_count, 0)
        AS transferred_event_count,
    COALESCE(events.non_transferred_event_count, 0) > 0
        AS has_non_transferred_event,
    COALESCE(events.transferred_event_count, 0) > 0
        AS has_transferred_event
FROM daily_sales AS daily
LEFT JOIN events_by_store_date AS events
  ON events.date = daily.date
 AND events.store_nbr = daily.store_nbr;

-- Grain: one row per combination of mapped transferred-status flags.
-- A non-transferred source event is not asserted to be an active holiday.
CREATE OR REPLACE VIEW promocast_analytics.v_holiday_demand_comparison AS
SELECT
    demand.has_non_transferred_event,
    demand.has_transferred_event,
    CASE
        WHEN demand.has_non_transferred_event AND demand.has_transferred_event
            THEN 'both_statuses'
        WHEN demand.has_non_transferred_event THEN 'non_transferred_only'
        WHEN demand.has_transferred_event THEN 'transferred_only'
        ELSE 'no_mapped_event'
    END AS mapped_event_status,
    COUNT(*) AS store_date_observations,
    AVG(demand.daily_sales) AS avg_daily_store_sales,
    SUM(demand.daily_sales) AS total_store_date_sales,
    AVG(demand.mapped_event_count) AS avg_mapped_events
FROM promocast_analytics.v_store_date_holiday_demand AS demand
GROUP BY demand.has_non_transferred_event, demand.has_transferred_event;

-- Grain: one row per store, with descriptive variability measures only.
-- No arbitrary threshold labels stores as erroneous or anomalous.
CREATE OR REPLACE VIEW promocast_analytics.v_store_sales_patterns AS
WITH daily_sales AS (
    SELECT
        sales.store_nbr,
        sales.date,
        SUM(sales.sales) AS daily_sales
    FROM promocast_v2.fact_sales AS sales
    WHERE sales.dataset_split = 'train'
    GROUP BY sales.store_nbr, sales.date
),
store_statistics AS (
    SELECT
        store_daily.store_nbr,
        COUNT(*) AS observed_days,
        AVG(store_daily.daily_sales) AS avg_daily_sales,
        STDDEV_POP(store_daily.daily_sales) AS stddev_daily_sales,
        PERCENTILE_CONT(0.50) WITHIN GROUP (
            ORDER BY store_daily.daily_sales::double precision
        ) AS median_daily_sales,
        PERCENTILE_CONT(0.95) WITHIN GROUP (
            ORDER BY store_daily.daily_sales::double precision
        ) AS p95_daily_sales,
        MAX(store_daily.daily_sales) AS max_daily_sales,
        COUNT(*) FILTER (WHERE store_daily.daily_sales = 0)
            AS zero_sales_days,
        COUNT(*) FILTER (WHERE store_daily.daily_sales = 0)::numeric
            / NULLIF(COUNT(*), 0) AS zero_sales_day_rate,
        STDDEV_POP(store_daily.daily_sales)
            / NULLIF(AVG(store_daily.daily_sales), 0) AS sales_coefficient_of_variation
    FROM daily_sales AS store_daily
    GROUP BY store_daily.store_nbr
)
SELECT
    statistics.*,
    stores.city,
    stores.state,
    stores.type AS store_type,
    stores.cluster,
    RANK() OVER (
        ORDER BY statistics.sales_coefficient_of_variation DESC NULLS LAST
    ) AS variability_rank,
    PERCENT_RANK() OVER (
        ORDER BY statistics.sales_coefficient_of_variation
    ) AS variability_percentile
FROM store_statistics AS statistics
JOIN promocast_v2.dim_stores AS stores
  ON stores.store_nbr = statistics.store_nbr;

-- Grain: one row per training store/date. Missing transaction rows remain
-- NULL and are flagged separately from present rows whose count is NULL.
CREATE OR REPLACE VIEW promocast_analytics.v_store_date_sales_transactions AS
WITH daily_sales AS (
    SELECT
        sales.date,
        sales.store_nbr,
        SUM(sales.sales) AS daily_sales
    FROM promocast_v2.fact_sales AS sales
    WHERE sales.dataset_split = 'train'
    GROUP BY sales.date, sales.store_nbr
)
SELECT
    daily.date,
    daily.store_nbr,
    daily.daily_sales,
    transactions.transactions,
    transactions.date IS NOT NULL AS transaction_row_available,
    transactions.transactions IS NOT NULL AS transaction_count_available
FROM daily_sales AS daily
LEFT JOIN promocast_v2.fact_transactions AS transactions
  ON transactions.date = daily.date
 AND transactions.store_nbr = daily.store_nbr;

-- Grain: one row per store; correlation is computed only on observed counts.
CREATE OR REPLACE VIEW promocast_analytics.v_transaction_sales_relationship AS
SELECT
    paired.store_nbr,
    COUNT(*) AS store_date_observations,
    COUNT(*) FILTER (WHERE paired.transaction_row_available)
        AS transaction_rows_available,
    COUNT(*) FILTER (WHERE paired.transaction_count_available)
        AS transaction_counts_available,
    COUNT(*) FILTER (WHERE NOT paired.transaction_row_available)
        AS missing_transaction_rows,
    COUNT(*) FILTER (
        WHERE paired.transaction_row_available
          AND NOT paired.transaction_count_available
    ) AS transaction_rows_with_null_count,
    CORR(
        paired.transactions::double precision,
        paired.daily_sales::double precision
    ) FILTER (WHERE paired.transaction_count_available)
        AS transaction_sales_correlation,
    AVG(paired.daily_sales) FILTER (WHERE paired.transaction_count_available)
        AS avg_sales_when_transaction_count_known,
    AVG(paired.daily_sales) FILTER (WHERE NOT paired.transaction_row_available)
        AS avg_sales_when_transaction_row_missing
FROM promocast_analytics.v_store_date_sales_transactions AS paired
GROUP BY paired.store_nbr;

COMMIT;
