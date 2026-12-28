# PromoCast data dictionary

This dictionary describes the proposed `promocast_v2` PostgreSQL schema in
[`../sql/schema.sql`](../sql/schema.sql). It preserves source records and does
not define an imputation policy. The CSVs remain the immutable source inputs.

## Tables

| Table | Grain | Purpose |
|---|---|---|
| `dim_stores` | One row per `store_nbr` | Store attributes used for analysis and scoped holiday mapping. |
| `dim_product_family` | One row per `family` | Product-family lookup for sales records. |
| `fact_sales` | One row per original train/test sales row | Stores source IDs, split, target, promotion count, date, store, and family. |
| `fact_oil_prices` | One row per oil observation date | Preserves observed oil prices; a present date may have a null price. |
| `holiday_events` | One row per source holiday CSV row | Preserves event detail and row-level provenance, including transferred status. |
| `store_holiday_mapping` | One row per store/event association | Represents National, Regional, and Local event applicability without a date-only join. |
| `fact_transactions` | One row per recorded date/store transaction row | Stores only transaction rows present in the source; absent pairs are not zero-filled. |

## Columns and semantics

### `dim_stores`

| Column | Type | Meaning |
|---|---|---|
| `store_nbr` | `INTEGER` | Source store identifier; primary key. |
| `city` | `TEXT` | Source city label. |
| `state` | `TEXT` | Source state/region label. |
| `type` | `TEXT` | Source store type. |
| `cluster` | `INTEGER` | Source store cluster. |

### `dim_product_family`

| Column | Type | Meaning |
|---|---|---|
| `family` | `TEXT` | Source product-family label; primary key. |

### `fact_sales`

| Column | Type | Meaning |
|---|---|---|
| `source_id` | `BIGINT` | Kaggle row ID. Primary key; retained for exact prediction/submission alignment. |
| `dataset_split` | `TEXT` | Original source membership: `train` or `test`. A validation fold is not a third source split. |
| `date` | `DATE` | Sales observation/prediction date. |
| `store_nbr` | `INTEGER` | Store foreign key. |
| `family` | `TEXT` | Product-family foreign key. |
| `sales` | `NUMERIC` | Target for train rows; must be null for test rows. A non-negative check is supported by the inspected source snapshot. |
| `onpromotion` | `INTEGER` | Source promotion count. Null remains null; non-negative when present. |

Constraints require unique `(dataset_split, date, store_nbr, family)` and source IDs greater than or equal to zero. The actual train and test files were checked: 3,000,888 train rows have no null or negative sales; the observed range is 0 through 124,717. Train IDs range from 0 to 3,000,887; test IDs range from 3,000,888 to 3,029,399, with no nulls, duplicates, or overlap.

### `fact_oil_prices`

| Column | Type | Meaning |
|---|---|---|
| `date` | `DATE` | Oil observation date; primary key. |
| `dcoilwtico` | `NUMERIC` | Source oil price; null values are preserved. No interpolation or filling is implied. |

### `holiday_events`

| Column | Type | Meaning |
|---|---|---|
| `event_id` | `BIGINT` identity | Internal relational key; primary key. |
| `source_file_sha256` | `CHAR(64)` | Lowercase SHA-256 hex digest of the exact source file version. |
| `source_row_number` | `BIGINT` | **One-based CSV data row number, excluding the header.** Together with the file hash, uniquely identifies the original event row, including duplicate-looking rows. |
| `date` | `DATE` | Source event date. |
| `type` | `TEXT` | Source event type. |
| `locale` | `TEXT` | Source scope: `National`, `Regional`, or `Local`. |
| `locale_name` | `TEXT` | Source geographic label for the event scope. |
| `description` | `TEXT` | Source description. |
| `transferred` | `BOOLEAN` | Source transferred status. Preserve it as a distinct attribute; do not default nulls to false or interpret it as an ordinary active-holiday flag. |

The inspected source has 350 rows, no missing event dates or transferred
values, and 12 rows marked `transferred = true`. These are source observations,
not a rule for how a future model must interpret transferred events.

### `store_holiday_mapping`

| Column | Type | Meaning |
|---|---|---|
| `store_nbr` | `INTEGER` | Store foreign key. |
| `event_id` | `BIGINT` | Holiday-event foreign key. |

The composite primary key `(store_nbr, event_id)` prevents duplicate
associations. The proposed mapping is National-to-all-stores,
Regional-to-matching-state, and Local-to-matching-city. Event-level rows and
transferred status remain in `holiday_events`.

### `fact_transactions`

| Column | Type | Meaning |
|---|---|---|
| `date` | `DATE` | Recorded transaction date. |
| `store_nbr` | `INTEGER` | Store foreign key. |
| `transactions` | `INTEGER` | Source count when a row exists; nullable and non-negative when present. |

The primary key is `(date, store_nbr)`. Missing store/date rows are not
materialized and must not be interpreted as zero without separate evidence.

## Forecast validation and leakage

The database split values describe only original Kaggle files. Model validation
must be a chronological subset of training data, created by a cutoff in the
modeling workflow rather than persisted as a third `dataset_split`. Feature
construction and preprocessing must be fit using only each fold's training
period. Join and constraint verification queries are in
[`../sql/schema_validation.sql`](../sql/schema_validation.sql).
