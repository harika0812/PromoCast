"""Read-only ingestion for the six Store Sales competition CSV files."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pandas as pd


class DataValidationError(ValueError):
    """Raised when source data violates the pipeline's input contract."""


DATASET_FILES: Final[dict[str, str]] = {
    "train": "train.csv",
    "test": "test.csv",
    "stores": "stores.csv",
    "oil": "oil.csv",
    "holidays_events": "holidays_events.csv",
    "transactions": "transactions.csv",
}

REQUIRED_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    "train": ("id", "date", "store_nbr", "family", "sales", "onpromotion"),
    "test": ("id", "date", "store_nbr", "family", "onpromotion"),
    "stores": ("store_nbr", "city", "state", "type", "cluster"),
    "oil": ("date", "dcoilwtico"),
    "holidays_events": (
        "date",
        "type",
        "locale",
        "locale_name",
        "description",
        "transferred",
    ),
    "transactions": ("date", "store_nbr", "transactions"),
}

DATE_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    "train": ("date",),
    "test": ("date",),
    "oil": ("date",),
    "holidays_events": ("date",),
    "transactions": ("date",),
}

DATE_FORMAT: Final[str] = "%Y-%m-%d"


def load_raw_datasets(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load all six CSVs and parse date columns in memory without writing to disk.

    Args:
        data_dir: Directory containing the original competition CSV files.

    Returns:
        A dictionary keyed by dataset name. Date columns are parsed to pandas
        datetime values; source files are never modified.

    Raises:
        FileNotFoundError: If the directory or any required CSV is missing.
        DataValidationError: If a non-null date value is not in ISO date format.
    """
    source_dir = Path(data_dir)
    missing_paths = [
        source_dir / filename
        for filename in DATASET_FILES.values()
        if not (source_dir / filename).is_file()
    ]
    if missing_paths:
        missing_list = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(f"Required dataset files were not found: {missing_list}")

    datasets: dict[str, pd.DataFrame] = {}
    for dataset_name, filename in DATASET_FILES.items():
        frame = pd.read_csv(source_dir / filename)
        missing_columns = sorted(set(REQUIRED_COLUMNS[dataset_name]) - set(frame.columns))
        if missing_columns:
            raise DataValidationError(
                f"{dataset_name} is missing required columns: {missing_columns}"
            )
        for column in DATE_COLUMNS.get(dataset_name, ()):
            raw_dates = frame[column]
            parsed_dates = pd.to_datetime(
                raw_dates,
                format=DATE_FORMAT,
                errors="coerce",
            )
            invalid_mask = raw_dates.notna() & parsed_dates.isna()
            if invalid_mask.any():
                examples = raw_dates.loc[invalid_mask].astype(str).head(5).tolist()
                raise DataValidationError(
                    f"{dataset_name}.{column} contains "
                    f"{int(invalid_mask.sum())} non-ISO date values; "
                    f"examples: {examples}"
                )
            frame[column] = parsed_dates
        datasets[dataset_name] = frame

    return datasets