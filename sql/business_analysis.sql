-- Read-only examples using the reusable promocast_analytics views.
-- All sales outcomes come from the original training split.

-- 1. Stores ranked by observed training sales.
SELECT
    store_nbr,
    city,
    state,
    store_type,
    total_sales,
    avg_daily_store_sales,
    sales_rank
FROM promocast_analytics.v_sales_by_store
ORDER BY sales_rank, store_nbr
LIMIT 10;

-- 2. Product families ranked by observed training sales.
SELECT
    family,
    total_sales,
    avg_sales_per_store_family_day,
    observed_stores,
    observed_days,
    sales_rank
FROM promocast_analytics.v_sales_by_product_family
ORDER BY sales_rank, family;

-- 3. Daily and monthly sales trends.
SELECT date, total_sales, observed_stores
FROM promocast_analytics.v_sales_daily
ORDER BY date;

SELECT month_start, total_sales, avg_daily_sales, observed_days
FROM promocast_analytics.v_sales_monthly
ORDER BY month_start;

-- 4. Promotion association by family. These descriptive comparisons do not
-- establish that promotions caused the observed sales difference.
SELECT
    family,
    promotion_status,
    sales_observations,
    total_sales,
    avg_sales_per_store_family_day,
    avg_promotion_count
FROM promocast_analytics.v_promotion_performance
ORDER BY family, promotion_status;

-- 5. Compare mapped event-status groups at store/date grain. Transferred
-- status is retained; non-transferred is not labeled as an active holiday.
SELECT
    mapped_event_status,
    store_date_observations,
    avg_daily_store_sales,
    total_store_date_sales,
    avg_mapped_events
FROM promocast_analytics.v_holiday_demand_comparison
ORDER BY mapped_event_status;

-- 6. Review stores with relatively high within-store day-to-day variability.
-- The ranking is a screening aid, not an automatic outlier decision.
SELECT
    store_nbr,
    city,
    state,
    observed_days,
    avg_daily_sales,
    stddev_daily_sales,
    sales_coefficient_of_variation,
    p95_daily_sales,
    max_daily_sales,
    zero_sales_day_rate,
    variability_rank,
    variability_percentile
FROM promocast_analytics.v_store_sales_patterns
ORDER BY variability_rank, store_nbr
LIMIT 10;

-- 7. Relationship between recorded transactions and store/date sales.
-- Missing transaction rows remain unknown and are not treated as zero.
SELECT
    store_nbr,
    store_date_observations,
    transaction_rows_available,
    transaction_counts_available,
    missing_transaction_rows,
    transaction_rows_with_null_count,
    transaction_sales_correlation,
    avg_sales_when_transaction_count_known,
    avg_sales_when_transaction_row_missing
FROM promocast_analytics.v_transaction_sales_relationship
ORDER BY store_nbr;

-- Overall correlation over only store/dates with an observed transaction
-- count. Correlation is descriptive and is not a causal estimate.
SELECT
    COUNT(*) AS paired_store_dates,
    CORR(
        transactions::double precision,
        daily_sales::double precision
    ) AS transaction_sales_correlation
FROM promocast_analytics.v_store_date_sales_transactions
WHERE transaction_count_available;