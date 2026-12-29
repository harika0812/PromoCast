# Forecast evaluation and business interpretation

## Forecast-origin and leakage review

The saved comparison is a fixed-origin 16-day simulation, not a sequence of
one-day-ahead predictions updated with observed holdout sales. The actual
competition test range is 2017-08-16 through 2017-08-31. The validation window
is 2017-07-31 through 2017-08-15; the models' sales history ends on
2017-07-30.

The implementation in `src/forecasting/models.py` enforces this information
boundary:

- `_validation_window` removes the final 16 dates before model fitting and
  validates a continuous date range and full store/family coverage.
- `known_future` is built from covariates, not validation sales. Actuals are
  joined to the forecast rows only after all three model predictions exist.
- Holt-Winters fits its per-series state on pre-validation sales and then
  advances its state using its own forecast path.
- Seasonal naive uses the last pre-validation observation for each weekday.
- LightGBM fits on pre-validation rows. Its recursive loop forecasts one date
  at a time and appends predictions—not actual sales—to the history used for
  later lags and rolling means.
- `test_validation_actuals_do_not_change_fixed_origin_predictions` changes
  every held-out sales value and verifies predictions from all three models
  stay unchanged.

The backtest therefore prevents **future sales-target leakage**. It uses
promotion counts, supplied holiday/event mappings, calendar dates, and store
attributes for the forecast dates. The competition's test file supplies
promotion counts, and the holiday file supplies its event schedule; this
evaluation assumes those covariates are available at the forecast origin.
The downloaded files do not contain historical publication timestamps or
origin-specific snapshots, so they cannot independently prove when each
historical promotion or holiday record became known. Production backtests
should preserve dated covariate snapshots and reconstruct only what was known
at each origin. Transactions and oil-price features are not used.

## Holdout results

All three models forecast the same 28,512 store/family/date rows. Overall
scores were:

| Model | MAE | RMSE | RMSLE |
| --- | ---: | ---: | ---: |
| LightGBM | 78.455462 | 274.332425 | 0.466996 |
| Holt-Winters | 89.442682 | 326.718769 | 0.523569 |
| Seasonal naive | 96.535391 | 348.381746 | 0.617040 |

Across the full 16-day portfolio, actual sales summed to 13,319,179.782. The
LightGBM forecast summed to 12,824,945.622 (3.71% below actual), Holt-Winters
to 13,584,344.859 (1.99% above), and seasonal naive to 13,373,769.673 (0.41%
above). The aggregate bias differs from the ranking by RMSLE; monitor both
relative accuracy and total-volume bias for planning.

## Where simpler models did better

“Lower RMSLE than LightGBM” compares each baseline independently with
LightGBM, so those counts can overlap. “Best of three” assigns each group to
its lowest-RMSLE model.

| Grouping | Groups | Holt-Winters lower than LightGBM | Seasonal naive lower than LightGBM | Best: LightGBM / Holt-Winters / seasonal naive |
| --- | ---: | ---: | ---: | ---: |
| Store | 54 | 4 | 0 | 50 / 4 / 0 |
| Product family | 33 | 8 | 2 | 25 / 8 / 0 |
| Store/family | 1,782 | 768 | 343 | 964 / 654 / 164 |

LightGBM leads overall, but store/family results are heterogeneous: Holt-
Winters is best in 654 pairs and seasonal naive in 164. This supports retaining
the simpler models as segment-level benchmarks and checking local errors
before operational use; it does not establish a stable per-segment winner from
one holdout.

Two illustrative family results:

- **Books:** RMSLE was 0.2831 for LightGBM, 0.0864 for Holt-Winters, and
  0.1042 for seasonal naive. Actual sales totaled only 9 over the 16-day
  window, so this sparse example should not be treated as evidence of a
  durable business effect.
- **Produce:** RMSLE was 0.1889 for LightGBM, 0.1548 for Holt-Winters, and
  0.1805 for seasonal naive; actual sales totaled 1,977,480.376 over the
  window. This high-volume group is a useful candidate for additional
  validation, not an automatic reason to replace the overall model.

These are predictive comparisons, not causal findings about promotions,
holidays, or store operations.

## July 1–16 replay: large-error investigation

The separate replay with an origin of 2017-06-30 was reviewed at the
store/family/date level. The 99th-percentile absolute-error thresholds were
1,406.09 for LightGBM, 1,434.24 for Holt-Winters, and 1,276.89 for seasonal
naive. Rows at or above those thresholds contributed 35.4%, 30.3%, and 30.1%
of each model's total absolute error, respectively. More than 85% of those
tail rows were underforecasts for all three models.

Several errors reveal different failure patterns:

- On 2017-07-02, Grocery I actual sales at stores 44–48 ranged from 19,043 to
  21,180. LightGBM predicted about 10,038–10,115, Holt-Winters about
  11,373–13,674, and seasonal naive about 13,762–16,015. These five stores
  shared the same-date underforecast. Promotion counts were 77–89 and no
  mapped holiday event was present. The same weekday had already shown high
  sales in recent history, so this looks like a missed broad Sunday/Grocery
  level rather than an isolated store issue; the available data does not prove
  the cause.
- At store 38 for Beverages on 2017-07-15, actual sales were 12,734 while
  forecasts ranged from about 2,567 to 3,183. The recent four Saturdays had
  sales of 3,351, 3,183, 4,409, and 3,122. The record had 46 promoted items
  and no mapped event, but there is no evidence here that promotion caused the
  increase.
- At store 30 for Cleaning on 2017-07-10, actual sales were 10,392 compared
  with forecasts of roughly 1,534–2,425. Recent Mondays were much lower and
  the source row has no mapped event. This is an isolated spike to investigate
  against business/source records, not automatically label as bad data.

These examples show both common date/family underprediction and individual
spikes. They are diagnostic leads, not explanations. Do not calibrate or
change the model based on this single window; compare the same failure modes
across the multi-origin runs first.

## Multi-season replay results

The multi-origin run evaluated four 16-day forecast windows in each of 2015
and 2016, with origins on February 15, May 15, August 15, and November 15.
Each origin had 28,512 store/family/date observations, and each model used the
same configuration across all eight origins (including 100 LightGBM boosting
rounds). This covers seasonal variation over two years, but is still a small
sample and not a production reliability guarantee.

Mean scores below are the arithmetic mean of the eight per-origin scores;
they are not one pooled forecast score:

| Model | Mean MAE | Mean RMSE | Mean RMSLE | Best RMSLE origins | Origins better than seasonal naive by RMSLE |
| --- | ---: | ---: | ---: | ---: | ---: |
| LightGBM | 72.3233 | 313.3343 | 0.5206 | 7/8 | 8/8 |
| Holt-Winters | 77.2011 | 319.6782 | 0.5855 | 1/8 | 8/8 |
| Seasonal naive | 71.6275 | 313.6111 | 0.6522 | 0/8 | 0/8 |

LightGBM had the lowest RMSLE in seven windows and beat seasonal naive by
RMSLE in all eight. Its mean RMSLE was about 20% lower than the baseline's.
However, seasonal naive had a slightly better mean MAE (71.63 vs 72.32), and
mean RMSE was nearly tied (313.61 vs 313.33). The metric determines the
ranking, so this is not a universal win.

Portfolio totals reveal a separate operational risk: LightGBM underforecast
total sales in all eight windows, by about 5.3% to 20.2%. In the August 2016
window, all three models had notably higher RMSLE than in the other windows
(0.746 for LightGBM, 0.715 for Holt-Winters, and 0.856 for seasonal naive).
Performance and total-volume bias should therefore both be monitored.

The largest-error rows show repeatable failure modes worth investigating:

- On 2015-11-11, Store 2 / Grocery I recorded 33,274 sales without a mapped
  event. Seasonal naive then repeated that value for the same weekday in the
  next two forecast weeks, when actuals were 3,610 and 3,557. This is a
  strong candidate for source/business review and demonstrates how a
  last-same-weekday baseline can propagate a one-off spike.
- For Store 20 / Grocery I, seasonal naive forecast 24,264.85 for May 19 and
  May 26, 2016, after using the 24,264.85 observed on May 12. The May 12 row
  was mapped to an event; the subsequent actuals were about 3,593 and 3,111.
  The baseline does not distinguish an event-associated observation from an
  ordinary weekday.
- On 2016-08-22 through 2016-08-27, Store 25 / Beverages had zero sales and
  zero promotions after several weeks with positive sales. Forecasts made
  from the August 15 origin expected thousands of sales on some of those
  dates. The source alone cannot distinguish a real assortment/store change
  from a data issue.
- On 2016-11-18, Store 24 / Grocery I sales rose to 21,462 from recent Friday
  values around 3,500–4,400. All three models substantially underforecast;
  the row had 86 promoted items but no mapped event. That association does not
  establish the cause of the spike.

These are investigation candidates, not proof of data errors or causal
effects. The multi-origin runner saves the per-origin metrics, baseline
comparisons, portfolio totals, all predictions, and the 25 largest absolute
errors per model/origin (including promotion and holiday context) under
`artifacts\forecasting\multi_origin\`.

## LightGBM underforecast investigation

The eight saved LightGBM windows contain 228,096 store/family forecasts. For
these diagnostics, `underforecast_amount` means actual sales minus predicted
sales; a positive value indicates an underforecast. These comparisons use
held-out actuals to describe errors, not to adjust that same window's
predictions.

The largest net store contributions were Store 44 ($914,823; 17.9% of its
actual sales), Store 45 ($679,660; 15.2%), Store 47 ($622,502; 14.9%), Store 3
($526,831; 12.4%), and Store 49 ($474,998; 12.2%). The largest family
contributions were GROCERY I ($2.98M; 10.9%), BEVERAGES ($2.34M; 12.3%),
PRODUCE ($1.63M; 14.2%), CLEANING ($681K; 9.0%), and DAIRY ($534K; 9.7%).
These totals are contributions across the selected windows, not proof that
those stores or categories have an intrinsic demand problem.

Underforecasting varied with observed conditions:

- Sunday sales were underforecast by 20.7% in aggregate, and Saturday by
  14.6%; Thursday was only 2.6%. The highest actual-sales decile was
  underforecast by 13.1%, while the lowest-sales rows were overforecast
  overall, including positive predictions on some zero-sales observations.
- Rows with more than 50 promoted items were underforecast by 15.1%, versus
  7.8%–11.9% in the other promotion-count bands. This is an association, not
  evidence that promotions caused the error.
- Mapped-event rows were underforecast by 9.7%, compared with 11.1% when no
  event was mapped. Holiday rows therefore do not explain the overall bias.
- By forecast lead, portfolio underforecast was 7.8% on day 1 and 26.0% on
  day 16. The increase is not perfectly monotonic, but the worsening late in
  the horizon is consistent with recursive forecast errors accumulating.

### Likely sources of bias

The pipeline trains LightGBM on `log1p(sales)` and predicts a full horizon
recursively. Training lag/rolling features come from observed historical
sales; after the first forecast day, inference feeds earlier predictions back
as later lag inputs. That train/inference difference is a plausible contributor
to the late-horizon pattern. The log-scale objective and inverse `expm1`
transformation also compress high-demand rows: the highest actual-sales
decile is underforecast while low and zero-sales rows can be overforecast.
Promotion-count interaction and shared weekend-demand patterns are additional
feature/model candidates. The diagnostics do not prove any single cause.

### Corrections tested without outer-period leakage

Three fixed corrections were estimated from four earlier 2014 out-of-time
16-day windows, before the eight 2015–2016 evaluation periods:

1. A global log residual offset, the mean of
   `log1p(actual) - log1p(prediction)`.
2. Separate log residual offsets by forecast lead day.
3. Duan smearing, the mean exponential log residual, to test a
   residual-derived back-transformation correction.

A fourth, sequential test refit global/lead offsets before each evaluation
origin using only the 2014 calibration windows and completed earlier
evaluation windows. Actuals from the current origin are added to calibration
history only after that origin's adjusted predictions have been generated.
The evaluation code checks that calibration dates precede each origin.

| Variant | Mean RMSLE | Mean MAE | Mean signed portfolio bias | Origins with lower RMSLE than original |
| --- | ---: | ---: | ---: | ---: |
| Original LightGBM | 0.520623 | 72.32 | -11.49% | — |
| Fixed global log offset | 0.520929 | 80.06 | -16.03% | 4/8 |
| Fixed lead-day log offsets | 0.524121 | 81.42 | -15.50% | 2/8 |
| Sequential global log offset | 0.520661 | 78.87 | -15.38% | 5/8 |
| Sequential lead-day log offsets | 0.521044 | 78.29 | -15.01% | 3/8 |
| Duan smearing | 0.986415 | 400.96 | +99.53% | 0/8 |

Negative portfolio bias means underforecast. All corrections except Duan
smearing still beat seasonal naive on mean RMSLE, but original LightGBM already
did so. None reduced mean RMSLE versus original; all worsened mean MAE and
increased the mean absolute portfolio bias from the original 11.49%. The Duan
factor was 2.25, estimated from calibration residuals, and grossly
overcorrected. Therefore **no correction is adopted**. In particular, the
results reject a constant percentage uplift as a safe fix.

The saved analysis contains store/family, weekday, promotion, holiday, sales
decile, and forecast-lead diagnostics, calibration offsets, and per-origin
comparisons under `artifacts\forecasting\bias_analysis\`. Reproduce it with:

```powershell
python scripts\evaluate_lightgbm_bias.py
```

By default, the script reads the latest multi-origin evaluation and fits
calibration windows ending in 2014. It does not use a forecast window's actual
sales to adjust predictions for that same window. A saved calibration run can
be reused with `--calibration-run-dir` when repeating the analysis.

### Additional raw-sales objective trial

To test whether training directly on sales totals could address the portfolio
underforecast, a LightGBM Poisson model was compared with the original model on
four additional 16-day origins in 2017. The existing 2015–2016 evaluation
windows were not reused. Each forecast used only sales available through its
origin; future sales were used only for scoring.

| Model | Mean RMSLE | Mean MAE | Mean portfolio bias | Origins with lower RMSLE than original |
| --- | ---: | ---: | ---: | ---: |
| Original LightGBM | 0.459945 | 82.14 | -8.94% | — |
| LightGBM Poisson on raw sales | 2.055360 | 111.12 | -2.25% | 0/4 |
| Seasonal naive | 0.568071 | 83.46 | -2.54% | — |

The Poisson model brought the total forecast closer to the total actual sales,
but its store/product forecasts were substantially less accurate. It is not
adopted. The predictions and scores are preserved under
`artifacts\forecasting\reliability_trials\run_20261229T055111Z\`.

## Visuals and reproducibility

Run the evaluation against the saved backtest without retraining:

```powershell
python scripts\evaluate_forecasts.py
```

The Git-ignored `artifacts\forecasting\evaluation\` directory receives:

- `actual_vs_predicted_daily.html`: daily portfolio totals for actual sales
  and all three forecasts.
- `family_rmsle_by_model.html`: RMSLE by product family and model.
- `family_actual_vs_predicted_examples.html`: daily family totals for
  families where a baseline beats LightGBM on family-level RMSLE.
- `group_model_comparison.csv`, `baseline_better_groups.csv`, and
  `group_wins_summary.csv`: per-group scores, baseline improvements, and
  winning-model counts.

## Limitations

- The eight origins cover four seasonal positions in two years, but do not
  represent every rolling origin, all years, or the unlabeled competition
  test set.
- The model parameters are fixed modest configurations, not the result of a
  broad tuning or model-selection study.
- Historic promotion and holiday availability is assumed from supplied
  future covariates, as noted above; no as-of snapshots are present.
- Aggregate metrics can conceal weak store/family segments. Sparse series
  also make percentage/log-scale metrics volatile.
- LightGBM's aggregate underforecast remains unresolved. Test changes to
  recursive training, high-sales/weekend/promotion features, and target
  transformation on further untouched origins before deployment. The additional
  2017 objective trial did not produce a suitable replacement.
