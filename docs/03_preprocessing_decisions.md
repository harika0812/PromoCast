# PromoCast: Preprocessing Decisions

This document records proposed, reversible preprocessing decisions based on the actual CSVs in `data/raw/`. The supporting analysis is in [03_join_validation_and_preprocessing.ipynb](../notebooks/03_join_validation_and_preprocessing.ipynb). The source data is not modified. Any cause not established by the files is explicitly left unknown.

## 1. Missing transaction records

- **Identified problem:** Some train `date, store_nbr` pairs have no row in `transactions.csv`.
- **Evidence:** Transactions span 2013-01-01 to 2017-08-15 (1,682 observed dates); train spans the same endpoints over 1,684 dates. Of 90,936 distinct train store-date pairs, 7,448 have no transaction row. All 54 stores have no transaction row on 2016-01-01 and 2016-01-03. Store 52 has 1,566 missing pairs out of 1,684. There are no transaction keys outside the train grid. For 118 of the 7,448 missing pairs, aggregated training sales are positive; for the remaining 7,330, aggregate sales are zero.
- **Proposed treatment:** Preserve absent transaction rows as missing/unknown. Do not fill them with zero. If transactions are later used as a feature, create an explicit availability indicator and define a policy only after the source owner confirms the meaning.
- **Reasoning:** The files show where records are absent, but do not distinguish store closure, no transactions, reporting gaps, or another cause. Positive sales on some missing pairs directly show that absence cannot uniformly mean zero activity.
- **Potential risks:** Treating missing as zero can create false labels/features; dropping affected pairs can bias store/date coverage; a missingness flag may encode data collection patterns rather than demand.
- **Validation method:** Confirm against source-system documentation or authoritative transaction logs. Before any feature join, report expected, matched, and missing store-date pairs by date and store; rerun the comparison after each source refresh.

## 2. Transactions unavailable in the test horizon

- **Identified problem:** The transaction file has no records for the forecast dates.
- **Evidence:** `test.csv` covers 2017-08-16 through 2017-08-31 (16 dates). All 864 distinct test store-date pairs lack a transaction row; transactions end on 2017-08-15.
- **Proposed treatment:** Exclude contemporaneous transactions from test-time features unless transactions can themselves be forecast or are supplied by a source available at prediction time. Do not represent the absent rows as zero.
- **Reasoning:** A feature unavailable at the forecast origin cannot be used as if observed. The files provide no future transaction values.
- **Potential risks:** Using actual same-date transactions in training but unavailable values in test causes train/test feature mismatch and may leak contemporaneous demand.
- **Validation method:** Enforce a forecast-origin availability check for every feature; compare feature null/availability rates in train and test before modeling.

## 3. Holiday/event mapping and safe join grain

- **Identified problem:** `holidays_events.csv` is one-to-many by date and has geographic scope. A date-only join can attach irrelevant events and multiply sales rows.
- **Evidence:** The file contains 350 event rows across 312 dates; 31 dates have multiple rows. Locale counts are 174 National, 24 Regional, and 152 Local; 12 rows have `transferred=True`. A date-only join on 2014-06-25 expands 1,782 train rows to 7,128 because four event rows share that date. Across train, a date-only left join is estimated at 3,054,348 rows versus 3,000,888 before the join (+53,460).
- **Proposed treatment:** Candidate scope mapping: National events to all stores; Regional events where `locale_name == stores.state`; Local events where `locale_name == stores.city`. Preserve `transferred` as a separate status. Aggregate matched events to one row per `date, store_nbr` (counts/types/status indicators) before joining that feature table to train or test.
- **Reasoning:** Store geography is present in `stores.csv`, and these exact name matches produced 9,601 unique store-date feature rows with no unmatched Regional or Local event rows in the current files. Aggregation establishes a many-to-one join key without discarding event detail from the source.
- **Potential risks:** The proposed mappings need semantic confirmation; labels can change or require normalization. A transferred event may not have the same meaning as an active holiday. Even valid multiple events can be obscured by overly broad aggregation.
- **Validation method:** Review locale definitions and transferred-event semantics with competition documentation/domain owners. Keep event-level detail, report unmatched locale names, assert uniqueness of the aggregated `date, store_nbr` keys, use `validate="many_to_one"`, and compare row counts before/after joining.

## 4. Join cardinality controls

- **Identified problem:** Dimension or feature joins can silently multiply or lose sales records.
- **Evidence:** Validated key-projection joins passed `many_to_one` for stores (`store_nbr`), oil (`date`), and aggregated holiday features (`date, store_nbr`). Row counts were unchanged: train 3,000,888 before/after each join and test 28,512 before/after each join. Store matches were complete. Oil date matches covered 2,143,746 train rows and 21,384 test rows; the remaining rows had no corresponding oil date row. Holiday-feature matches covered 267,597 train rows and 66 test rows.
- **Proposed treatment:** Require unique right-side keys, merge with explicit `validate="many_to_one"` and left-join semantics where every sales row must be retained, and capture match indicators. Do not rely only on a successful merge call.
- **Reasoning:** Key validation catches duplicate dimensions before they expand the sales table; row-count and match-rate checks distinguish cardinality safety from coverage.
- **Potential risks:** An unchanged row count does not guarantee a semantically correct join. An inner join can silently remove unmatched sales rows; a left join can retain rows but leave features missing.
- **Validation method:** For each join, record input/output rows, row delta, matched/unmatched left rows, duplicate right keys, and validation mode. Investigate any nonzero delta or unexpected unmatched count.

## 5. Oil-price gaps and date coverage

- **Identified problem:** Oil prices are missing on some existing dates, and some sales dates have no corresponding oil date row.
- **Evidence:** `oil.csv` has 43 missing `dcoilwtico` values; the missing dates are concentrated on Mondays (23 of 43). The prior date-coverage check found 481 train dates and 4 test dates with no row in `oil.csv`. A join indicator reports 857,142 train sales rows and 7,128 test rows without an oil date match; a date match does not guarantee that its price is non-null.
- **Proposed treatment:** Keep the original value missing and add an availability/missingness feature if needed. Evaluate forward-fill only as a past-only candidate with a documented staleness rule. Treat time interpolation and backward-fill as retrospective comparisons, not forecast-safe defaults.
- **Reasoning:** Forward-fill filled 42 of the 43 missing price rows; time interpolation also filled 42; backward-fill filled all 43. These methods produce different hypothetical values and the missing prices have no observed ground truth, so the file alone cannot rank them.
- **Potential risks:** Forward-fill can carry stale prices; interpolation and backward-fill use future observations; filling omitted calendar dates can conflate non-trading days with absent data.
- **Validation method:** Confirm when each oil observation would be available operationally. Compare methods with rolling-origin holdouts on observed prices, keeping the forecast cutoff respected. Report missing-date rows separately from present-date/null-price rows and preserve a no-fill baseline.

## 6. Unusual sales observations

- **Identified problem:** Sales include a long upper tail and many zero observations; statistical fences flag potential extremes.
- **Evidence:** Train has 3,000,888 rows, 939,130 zero-sales rows, a minimum of 0, and a maximum of 124,717. A within-family 1.5×IQR screen flags 200,274 high candidates (about 6.67%); it flags no low candidates. The largest observations include Grocery I and Meats rows, but the values alone do not establish error.
- **Proposed treatment:** Retain all sales values. Keep a separate, training-window-derived review flag if useful; investigate flagged rows with date, store, promotion, and event context. Do not trim or winsorize automatically.
- **Reasoning:** Product families have different scales, and legitimate promotions/holidays can create demand spikes. An IQR fence is a screening rule, not a validity rule.
- **Potential risks:** Removing real peaks damages demand estimates; global thresholds can overflag high-volume categories; a threshold fit over future dates can leak distribution information.
- **Validation method:** Review flagged records against source/business context; calculate any thresholds inside each training fold only; compare forecast performance with and without a documented treatment while retaining an untouched baseline.

## 7. Forecast-time information and leakage

- **Identified problem:** Several plausible features or transformations can use information unavailable at the forecast origin.
- **Evidence:** Test dates follow the training horizon, transactions end at the last train date, and same-date/future oil values or sales are not necessarily known when a real forecast is made. Rolling features can also include the target date if not shifted.
- **Proposed treatment:** Derive calendar features from known prediction dates; use store attributes only if known at prediction time; map holidays by scope and availability; use only available/lagged oil; build sales lags per store/family with `shift(1)` before rolling; fit imputers, scalers, encoders, and outlier thresholds inside each chronological training split. Keep `id` for output alignment, not as a demand predictor.
- **Reasoning:** Forecast features must be constructible at the forecast origin. A time split mirrors deployment better than random validation.
- **Potential risks:** Future event announcements, same-date transactions, actual future oil prices, unshifted rolling means, or preprocessing fit on all dates can produce optimistic validation scores.
- **Validation method:** Define a forecast cutoff and horizon before feature creation. Use rolling-origin validation, audit feature timestamps against the cutoff, and compare the test feature-availability profile with training.

## Decision status

These are design recommendations, not executed cleaning. No raw CSV was modified, no transaction gap was assigned zero, no oil price was imputed, and no sales observation was removed. Source-owner confirmation is still required for transaction gaps, holiday semantics, and operational feature availability.

## Implemented pipeline policy

The reusable functions in `src/data/` implement the conservative policies above:

- Ingestion requires all six CSVs, validates their required columns, and parses
  ISO date strings in memory. It does not write to source files.
- Validation checks expected date/numeric/text/boolean types, non-null unique
  train/test/transaction/store/oil keys, store references, and a
  `many_to_one` left-join contract. Holiday dates are intentionally not
  required to be unique.
- Holiday records are associated using National-to-all-stores,
  Regional-to-state, and Local-to-city scope. The resulting features are
  aggregated to unique `date, store_nbr` keys before either sales table is
  joined. Transferred status remains separately observable.
- Oil handling requires an explicit `OilMissingStrategy`. The available
  `KEEP_MISSING_WITH_FLAG` policy retains null prices and distinguishes a
  missing oil date from a date with a missing price; it does not fill either.
  The feature join uses only the prior calendar day's oil observation, and
  excludes observations dated after the final training date. It does not use
  same-day or test-horizon oil values that would be future information at the
  competition forecast origin.
- Transactions remain a separate table. Their missing store-date records are
  not converted to zero and are not joined to train/test by the pipeline.
- Sales values and rows are retained. The separate `sales_review_flags`
  series marks high within-family 1.5×IQR candidates for diagnosis; it is not
  included as a model feature.
- `build_sales_features` in `src/data/feature_engineering.py` creates
  calendar, store/family, promotion, mapped-event, lag, and rolling-mean
  features. Sales lags are exact calendar offsets per store/family and rolling
  means cover prior calendar days. Missing dates are not filled; lags are null
  when the exact source date is absent and rolling means require a complete
  window of observed sales.
  `chronological_train_validation_split` holds out the final dates for
  walk-forward one-day-ahead evaluation. For a fixed-origin multi-day forecast,
  later target lags must use recursive predictions rather than actual future
  targets.
- Every store, holiday, and oil left join records before/after row counts,
  row delta, and match counts. Prepared train/test row counts must equal their
  source counts.

Example:

```python
from pathlib import Path

from src.data import OilMissingStrategy, load_and_prepare

prepared = load_and_prepare(
    Path("data") / "raw",
    oil_strategy=OilMissingStrategy.KEEP_MISSING_WITH_FLAG,
)
```

These are reversible in-memory preparations, not edits to the raw dataset.
Forecast-time availability still needs to be considered by each modeling
workflow; in particular, contemporaneous transaction values are not provided
for the test horizon, and future oil values must not be used unless they are
known at the forecast origin.
