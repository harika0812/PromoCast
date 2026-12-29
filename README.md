# PromoCast

**Live demo:** https://promocast-z2eme7gh2naa8w25cuzzzj.streamlit.app/

Retail sales forecasting and analytics for the Kaggle [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) data (an Ecuadorian store chain: 54 stores, 33 product families, about 3 million daily sales rows). It covers the whole workflow: a validated data pipeline, leakage-safe features, forecasting models with backtests, a PostgreSQL and SQL analytics layer, and a Streamlit dashboard.

## Highlights

- **Validated data pipeline:** reads six CSVs, checks every join, keeps all sales rows and never rewrites the source files.
- **No data leakage:** lag and rolling features use only past sales, and oil prices use only the previous day's value.
- **Three models compared** on a 16-day holdout. LightGBM scored best (RMSLE 0.467), ahead of Holt-Winters (0.524) and seasonal naive (0.617).
- **Robustness checks:** multi-origin backtests across seasons, historical forecast replay, and a bias analysis of the LightGBM forecasts.
- **PostgreSQL and SQL analytics:** a guarded CSV-to-PostgreSQL loader with row-count reconciliation, plus ten reusable analytics views.
- **Streamlit retail intelligence app:** business overview, sales and product analysis, store performance, promotion and holiday insights, 16-day demand planning, forecast replay and model reliability.
- **Tested:** a pytest suite covers the pipeline, features, forecasting, evaluation and database code.

**Tech:** Python, pandas, LightGBM, Plotly, Streamlit, PostgreSQL, SQL, pytest, Jupyter.

## Quick start

```powershell
python -m pip install -r requirements.txt
# put the six Kaggle CSVs in data\raw\ (see below), then:
python scripts\run_forecast_backtest.py
python scripts\run_saved_model_forecast.py
python -m streamlit run streamlit_app.py
```

The sections below explain each part in detail.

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

## Demand forecasting and validation

The reproducible model comparison is in `src/forecasting/models.py`. Run it
from the project root after installing `requirements.txt`:

```powershell
python scripts\run_forecast_backtest.py
```

The script inspects the actual CSV date ranges, checks that the test dates are
continuous and start immediately after training, and uses that test horizon
for a fixed-origin chronological holdout at the end of training. It verifies
that every validation date includes the full store/family grid. The three
comparisons are:

- **Seasonal naive:** reuse each series' most recent observed sales for the
  corresponding weekday.
- **Holt-Winters:** per-series additive weekly seasonality and damped additive
  trend, updated on `log1p(sales)` with fixed documented smoothing values.
  Calendar gaps remain missing observations; they are not replaced with zeros.
- **LightGBM:** one global regressor across store/family rows, trained on
  `log1p(sales)` and the existing calendar, promotion, holiday, store/family,
  lag, and rolling features. It forecasts recursively: each validation day's
  lag features use earlier predictions, never actual validation sales.

All models are evaluated on the same holdout using MAE, RMSE, and RMSLE.
`group_metrics.csv` reports store- and family-level scores. Results and
artifacts are written under the Git-ignored `artifacts\forecasting\` directory:
validation predictions, aggregate and group metrics, run metadata, the
LightGBM model and its feature/category metadata, per-series Holt-Winters
states, and seasonal-naive weekday state. Group metrics include store, family,
and store/family. The metadata names the lowest-RMSLE validation model.

Verified run on the downloaded CSVs (100 LightGBM boosting rounds; fixed
Holt-Winters smoothing values above):

| Model | MAE | RMSE | RMSLE |
| --- | ---: | ---: | ---: |
| LightGBM | 78.455462 | 274.332425 | 0.466996 |
| Holt-Winters | 89.442682 | 326.718769 | 0.523569 |
| Seasonal naive | 96.535391 | 348.381746 | 0.617040 |

This fixed-origin validation used 2017-07-31 through 2017-08-15 (16 days),
with 28,512 observations per model. LightGBM had the lowest overall RMSLE on
this holdout; this is validation evidence, not a claim about unseen test
labels or future periods. The saved group results cover all 54 stores, 33
families, and 1,782 store/family combinations for each model. By group, the
median RMSLE and number of groups with the lowest RMSLE were:

| Grouping | LightGBM median / wins | Holt-Winters median / wins | Seasonal naive median / wins |
| --- | ---: | ---: | ---: |
| Store (54) | 0.442617 / 50 | 0.481153 / 4 | 0.572633 / 0 |
| Family (33) | 0.365156 / 25 | 0.458077 / 8 | 0.514079 / 0 |
| Store/family (1,782) | 0.327774 / 964 | 0.326105 / 654 | 0.386632 / 164 |

For group-by-group actual-versus-predicted analysis and business interpretation,
run the saved-result evaluation script:

```powershell
python scripts\evaluate_forecasts.py
```

It writes interactive Plotly comparisons and group win/improvement tables
under `artifacts\forecasting\evaluation\`. The forecast-origin audit, baseline
win counts, aggregate bias, family examples, business implications, and
availability assumptions are documented in
[docs/forecast_evaluation.md](./docs/forecast_evaluation.md).

The holdout is one fixed origin and one horizon, so its score is not a
confidence interval and does not establish performance across every season.
The evaluation uses only source-known promotion, mapped-event, and store
attributes; transaction and future oil values are excluded. Holidays are
assumed available as published in the supplied event file. LightGBM uses a
small fixed configuration rather than an expensive grid search. Model results
are specific to this one holdout and these configured smoothing/model
parameters. Group-level winners vary, as shown above; the full metrics are
available in `artifacts\forecasting\backtest\group_metrics.csv`. The supplied
competition test labels are unavailable, so no test-set accuracy is reported.

For a seasonal robustness check across several fixed origins, run:

```powershell
python scripts\run_multi_origin_backtest.py
```

By default this compares eight 16-day windows spanning the four seasonal
positions in both 2015 and 2016, using the same model settings. Results include
per-origin metrics, average/median scores, wins against seasonal naive,
portfolio-volume bias, all predictions, and the 25 largest absolute errors
for each model and origin with promotion/holiday context. Outputs are saved
under the ignored `artifacts\forecasting\multi_origin\` directory. These remain
historical simulations, with supplied future promotions and mapped events
assumed known.
The app's **Model Reliability** page visualizes the latest saved run's
per-origin RMSLE, portfolio-volume bias, and largest-error review rows.

To break down LightGBM's bias by store, product family, weekday, promotion,
holiday, sales level, and forecast lead—and test historical corrections without
using an evaluation window's actuals to adjust that same window—run:

```powershell
python scripts\evaluate_lightgbm_bias.py
```

It estimates fixed corrections from four earlier 2014 calibration windows and
also evaluates sequential offsets based only on previously completed windows.
The output is saved under `artifacts\forecasting\bias_analysis\`; no correction
is automatically applied to the dashboard forecast.

## Streamlit retail intelligence app

The local app in `streamlit_app.py` includes retail analysis pages for Business
Overview, Sales & Product Analysis, Store Performance, Promotion & Holiday
Insights, 16-Day Demand Planning, and Sales Highlights, plus Historical
Forecast Replay and Model Reliability. Sales pages share a date-range filter
and provide relevant store, city, format, or product-family filters. Overview
and analysis figures are calculated from the selected CSV or PostgreSQL
snapshot. The demand-planning page separates recorded sales from a sales
estimate; the estimate is not an observed result, and its displayed dates are
historical because the test file has no sales values.
The demand-planning page also summarizes the selected model's saved
multi-period historical results. These portfolio-level backtests provide
context about past error, not a confidence interval or a guarantee for a
specific store or product family; daily estimates remain point forecasts.

By default, the app reads and validates the six local CSVs, then aggregates
them in memory. It can optionally read dashboard sales data from a selected
PostgreSQL dataset version; the forecast still comes from local saved artifacts.
The app does not modify the original source files. Promotion and holiday
comparisons show sales alongside source-file records; they do not establish
that a promotion or holiday caused a sales change.

For a hosted app, use a managed PostgreSQL service rather than a database
running on your computer. Configure `PROMOCAST_DATABASE_URL` in the hosting
provider's secret settings; Streamlit Cloud deployments read it from Streamlit
secrets. If the deployed app has no complete local CSV bundle and the URL is
configured, PostgreSQL is selected by default. Keep the connection string and
local `.streamlit\secrets.toml` out of source control. The hosting environment
must also receive the required forecast files under `artifacts\forecasting\`;
that directory is ignored by Git and is not included automatically.

From the project root, install the runtime dependencies and create or refresh
the forecast CSV:

```powershell
python -m pip install -r requirements.txt
python scripts\run_saved_model_forecast.py
python -m streamlit run streamlit_app.py
```

If the saved estimate is missing or needs updating, first run
`python scripts\run_forecast_backtest.py`, then
`python scripts\run_saved_model_forecast.py`. The app and estimate generator use
the ignored `artifacts\forecasting\` files. The estimate shown is the historical
Kaggle period, 2017-08-16 through 2017-08-31, not a live forecast; the test file
does not contain sales values for those dates. Use **Reload sales data** after
replacing local CSVs, or **Refresh sales estimate** to recreate the estimate.
Neither action rewrites the original CSV files.

### Historical forecast replay

To demonstrate repeated forecasting with the available historical snapshot,
run a replay from a chosen training-data date:

```powershell
python scripts\run_historical_replay.py --origin-date 2017-06-30 --horizon-days 16
```

The replay uses sales through the origin date, forecasts the following days
recursively, and scores predictions against sales observed later in the
historical file. It writes predictions, aggregate/group metrics, and metadata
to a uniquely named folder under
`artifacts\forecasting\historical_replay\`. The **Historical Forecast Replay**
dashboard page displays the latest saved run. This is a historical simulation,
not live data; future promotions and mapped holiday records in the source are
assumed known at the simulated origin. The default origin is 2017-07-15 with a
16-day horizon.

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

The Streamlit app also supports user-provided snapshots. In PostgreSQL mode,
open **Upload a new dataset version** and select exactly `train.csv`, `test.csv`,
`stores.csv`, `oil.csv`, `holidays_events.csv`, and `transactions.csv`. The app
validates the whole set before writing, stages the uploaded files temporarily,
and saves valid data in a newly generated PostgreSQL schema. The original
`promocast_v2` data and every previously saved version remain unchanged. After
saving, choose a version from **Saved sales data version** to use it in the
dashboard. Versions are retained; each full upload uses additional database
storage and versions are not deleted automatically.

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
without separate live-import approval. The Streamlit versioned-upload action is
a separate explicit user action and does not use this override or replace the
original v2 snapshot. PostgreSQL integration tests use the
separate `PROMOCAST_TEST_DATABASE_URL`, are restricted to a database named
`promocast_schema_validation_*`, and are skipped when that variable is unset:

```powershell
python -m pytest -q tests
```

The EDA notebook uses this separate test URL through
`open_validation_readonly_connection`; it never falls back to
`PROMOCAST_DATABASE_URL`.

## SQL analytics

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
database, not installed on the live database. Reporting tools should select
the `promocast_analytics` views through an approved PostgreSQL instance and a
dedicated read-only reporting role.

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
connection credentials are never included. In the Streamlit app, select
**PostgreSQL** in the sidebar and click **Test PostgreSQL connection** to
confirm connectivity. This checks the connection only; loading the selected
saved dataset version confirms that its tables are readable. Install runtime dependencies with
`python -m pip install -r requirements.txt`.

The Streamlit dashboard defaults to reading the CSV files. Choose
**PostgreSQL** under **Sales data source** in the sidebar to select and read a
saved version through a read-only connection. This selection affects dashboard
analytics only; the displayed forecast still comes from the local saved
forecast artifact. No schema creation or CSV import happens when the app starts;
versioned schemas are created only after the user submits a valid upload.