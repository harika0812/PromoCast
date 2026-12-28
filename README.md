# PromoCast

## Store Sales dataset

This project uses the [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) Kaggle competition dataset.

To download from the Kaggle website, sign in, open the competition's **Data** page, and select **Download All**. Extract the archive and place the six CSV files in `data\raw\`.

Alternatively, with the Kaggle CLI installed and configured for your account, run:

```powershell
kaggle competitions download -c store-sales-time-series-forecasting -p data
Expand-Archive -Path data\store-sales-time-series-forecasting.zip -DestinationPath data\raw
```

Keep the six CSV files (`train.csv`, `test.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`, and `transactions.csv`) in `data\raw\`. The entire local `data/` directory is ignored by Git so the downloaded archive and raw data are not committed or uploaded.

Open and run `notebooks/01_dataset_overview.ipynb` for the initial overview, `notebooks/02_data_quality_assessment.ipynb` for read-only quality checks, and `notebooks/03_join_validation_and_preprocessing.ipynb` for join validation and preprocessing design. The decisions are documented in `docs/03_preprocessing_decisions.md`. These notebooks read the original CSVs without changing them.

## Reusable data pipeline

The pipeline in `src/data/` reads and validates all six CSVs, maps holidays to
stores by locale, preserves sales row counts, and keeps transactions separate.
Oil prices are not imputed: select the documented `keep_missing_with_flag`
strategy explicitly. Missing oil values remain missing, with availability
indicators added to the prepared train/test frames. Only the prior calendar
day's oil observation, dated no later than the final training date, is joined.
This avoids same-day values and oil observations that would be future data at
the competition forecast origin. Source CSVs are never rewritten.

From the project root:

```python
from pathlib import Path

from src.data import OilMissingStrategy, load_and_prepare

prepared = load_and_prepare(
    Path("data") / "raw",
    oil_strategy=OilMissingStrategy.KEEP_MISSING_WITH_FLAG,
)

prepared.quality_summary
prepared.join_audit
```

Install the test dependency with `python -m pip install -r requirements-dev.txt`,
then run the focused pipeline tests with `pytest tests`.

## Leakage-safe feature engineering

`src/data/feature_engineering.py` builds date, prior-sales, promotion, holiday,
store, and product-family features from the existing prepared training table.
The input must have parsed dates and at most one row per date/store/family.
Lag features cover exact dates 1, 7, 14, and 30 days earlier. Trailing means
cover the prior 7, 14, and 30 calendar days and exclude the target date. Missing
calendar dates are not filled; a lag is missing if its exact source date is
absent, and a rolling mean is missing unless every day in its window has an
observed sales value. The current target is retained for supervised learning
but must not be included among model predictors.

Example:

```python
from pathlib import Path

from src.data import (
    OilMissingStrategy,
    build_sales_features,
    chronological_train_validation_split,
    load_and_prepare,
)

prepared = load_and_prepare(
    Path("data") / "raw",
    oil_strategy=OilMissingStrategy.KEEP_MISSING_WITH_FLAG,
)
features = build_sales_features(prepared.train)
split = chronological_train_validation_split(features, validation_days=90)
```

The split reserves the final unique dates and is intended for rolling-origin,
one-day-ahead evaluation: validation features use only preceding observed
sales, including earlier validation dates once they have passed. It is not a
fixed-origin multi-day simulation. For the competition's multi-day test
horizon, future target lags must be populated recursively from model
predictions; actual future sales must never be supplied. Promotion counts,
mapped holiday indicators/counts, and known store attributes are retained as
features; event metadata does not establish whether an event was actively
observed. Categorical store and family columns are preserved without
full-dataset encoding; fit any encoder using training data only.

## CSV-to-PostgreSQL ingestion

The loader in `src/data/postgres_ingestion.py` imports the six original CSVs
into an already-created `promocast_v2` schema. It does not apply schema DDL or
write to `data/raw/`. Sales source IDs and train/test splits are preserved;
holiday events retain the source file SHA-256 and one-based CSV data row
number, and their store associations follow the validated National/Regional/
Local mapping. Missing oil prices stay NULL, and absent transaction rows are
not synthesized.

All tables are staged and loaded in one transaction. The loader uses
`ON CONFLICT DO NOTHING` followed by exact row-count and value reconciliation:
identical reruns add no duplicates, while partial or changed snapshots fail
and roll back rather than silently updating or deleting rows. The target v2
schema must already exist.

To run an approved import, point `PROMOCAST_DATABASE_URL` at the intended
database and call:

```python
from pathlib import Path

from src.data import import_csvs_from_environment

report = import_csvs_from_environment(Path("data") / "raw")
report.target_row_counts
```

The loader refuses to import into the live database named `promocast` unless
`PROMOCAST_ALLOW_LIVE_IMPORT=1` is explicitly set. Do not set that override
without separate live-import approval. PostgreSQL integration tests use the
separate `PROMOCAST_TEST_DATABASE_URL`, are restricted to a database named
`promocast_schema_validation_*`, and are skipped when that variable is unset:

```powershell
python -m pytest -q tests
```

The EDA notebook uses this separate test URL through
`open_validation_readonly_connection`; it never falls back to
`PROMOCAST_DATABASE_URL`.

## SQL analytics and Power BI

`sql/analytics_views.sql` defines ten reusable, train-only views in the
`promocast_analytics` schema. Their grains are documented in the SQL comments:
store, family, date, month, family/promotion status, store/date event status,
or store/date transaction relationship. In particular, holiday associations are
aggregated to store/date before joining sales, and missing transaction rows
remain distinguishable from observed zero counts.

Use `sql/business_analysis.sql` for read-only example queries covering store
and family rankings, trends, promotions, holiday/event comparisons, store
variability, and transaction-sales relationships. Promotion and event
comparisons are descriptive, not causal; unusual-store ranks are review aids,
not automatic outlier labels. The views were validated against the disposable
database, not installed on the live database. For Power BI, connect to the
approved PostgreSQL instance and select the `promocast_analytics` views using
a dedicated read-only reporting role.

## Exploratory data analysis and business insights

Run `notebooks/04_eda_business_insights.ipynb` from the project root after
installing `requirements.txt` and configuring `PROMOCAST_TEST_DATABASE_URL` to
the disposable `promocast_schema_validation_*` database. If `.env` already
contains the live `PROMOCAST_DATABASE_URL`, keep it unchanged and add the test
URL as a separate variable. The notebook uses the guarded
`open_validation_readonly_connection` helper, loads the six source CSVs through
the existing pipeline, checks their row counts against the validation clone,
and then queries the existing analytics views. It refuses to continue when
source and database counts differ. The raw files are only read; no rows are
deleted, deduplicated, or imputed.

The notebook was executed against `promocast_schema_validation_20261228`.
Verified findings from that run:

- All six source row counts matched the clone: 3,000,888 training sales,
  28,512 test sales, 54 stores, 1,218 oil observations, 350 holiday events,
  and 83,488 transaction rows. The training period covers 2013-01-01 through
  2017-08-15 and the test period covers 2017-08-16 through 2017-08-31.
- No exact full-row duplicates were found in any of the six CSVs. The only
  missing source values were 43 `oil.dcoilwtico` entries (3.53% of that
  column); these remain missing. Training sales contain 939,130 zero-sales
  rows.
- Store 44 in Quito had the highest total sales (62,087,553.25), and
  GROCERY I ranked first by product-family total (343,462,734.886).
- Mean daily sales were highest on Sunday (825,218.12) and lowest on Thursday
  (505,269.20). December's average daily sales across observed December dates
  was 808,565.34.
- Mean sales per source row were 1,137.69 for promoted observations
  (611,329 rows) and 158.25 for non-promoted observations (2,389,559 rows).
  This is an observational comparison, not a causal promotion-lift estimate.
- Mapped store-date averages were 13,836.36 for non-transferred-only events
  (7,720 observations), 11,628.96 with no mapped event (82,827), and 9,347.15
  for transferred-only events (389). Event labels do not establish whether an
  event was actively observed.
- Store 52 in Manta had the highest daily-sales coefficient of variation
  (3.737); 200,274 rows met the existing within-family high-sales IQR review
  rule. Both are review signals, not evidence that the data is erroneous.
- The observed-pair transaction/sales correlation was 0.8374 across 83,488
  pairs. Another 7,448 training store-date pairs had no transaction row; they
  remain unknown rather than being treated as zero.

The notebook includes Plotly charts for the distribution, store/family
rankings, daily and seasonal patterns, promotion and event comparisons,
within-family sales review flags, and a deterministic sample of observed
transaction pairs. All findings are descriptive and limited to the available
training snapshot.

## PostgreSQL connectivity

The read-only connection helper in `src/database/connection.py` reads
`PROMOCAST_DATABASE_URL` from the process environment. For the local database,
the URL format is:

```text
postgresql://<database_user>:<password>@127.0.0.1:5433/promocast
```

Set the value in your Windows user environment or approved secret manager;
URL-encode reserved characters in the username or password.
Alternatively, copy `.env.example` to `.env` in the project root and replace
the placeholder with your local connection URL. `.env` is ignored by Git;
only the placeholder `.env.example` is tracked. Do not put credentials in
Python files, notebooks, Git, or chat. Restart VS Code after changing user
environment variables so its Python extension sees the new value. The helper
opens a read-only transaction and closes it without committing. It does not
import data or apply schema changes.

After configuration, verify the connection from the project root:

```python
from src.database import verify_database_connection

database_info = verify_database_connection()
print(database_info)
```

The result contains database, user, schema, and server-version metadata only;
connection credentials are never included. Install runtime dependencies with
`python -m pip install -r requirements.txt`.