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