"""Schema, key, reference, and join validation for PromoCast source data."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
    is_string_dtype,
)

from .ingestion import (
    DATASET_FILES,
    DATE_COLUMNS,
    REQUIRED_COLUMNS,
    DataValidationError,
)


NUMERIC_COLUMNS: dict[str, tuple[str, ...]] = {
    "train": ("id", "store_nbr", "sales", "onpromotion"),
    "test": ("id", "store_nbr", "onpromotion"),
    "stores": ("store_nbr", "cluster"),
    "oil": ("dcoilwtico",),
    "transactions": ("store_nbr", "transactions"),
}

STRING_COLUMNS: dict[str, tuple[str, ...]] = {
    "train": ("family",),
    "test": ("family",),
    "stores": ("city", "state", "type"),
    "holidays_events": ("type", "locale", "locale_name", "description"),
}

UNIQUE_KEYS: dict[str, tuple[tuple[str, ...], ...]] = {
    "train": (("date", "store_nbr", "family"), ("id",)),
    "test": (("date", "store_nbr", "family"), ("id",)),
    "transactions": (("date", "store_nbr"),),
    "stores": (("store_nbr",),),
    "oil": (("date",),),
}

STORE_REFERENCE_DATASETS: tuple[str, ...] = ("train", "test", "transactions")
JOIN_STATUS_COLUMN = "_pipeline_merge_status"


@dataclass(frozen=True)
class JoinAudit:
    """Row-count and match statistics from a validated left many-to-one join."""

    join_name: str
    keys: tuple[str, ...]
    left_rows_before: int
    right_rows: int
    left_rows_after: int
    row_delta: int
    matched_left_rows: int
    unmatched_left_rows: int

    def as_record(self) -> dict[str, object]:
        """Return the audit in a dataframe-friendly form."""
        return asdict(self)


def validate_required_columns(datasets: Mapping[str, pd.DataFrame]) -> None:
    """Require the six dataset tables and their documented columns."""
    missing_datasets = sorted(set(DATASET_FILES) - set(datasets))
    if missing_datasets:
        raise DataValidationError(
            f"Missing required datasets: {', '.join(missing_datasets)}"
        )

    errors: list[str] = []
    for dataset_name, required in REQUIRED_COLUMNS.items():
        missing_columns = sorted(set(required) - set(datasets[dataset_name].columns))
        if missing_columns:
            errors.append(f"{dataset_name}: missing columns {missing_columns}")
    if errors:
        raise DataValidationError("Required-column validation failed: " + "; ".join(errors))


def validate_expected_dtypes(datasets: Mapping[str, pd.DataFrame]) -> None:
    """Check parsed dates, numeric measures, boolean status, and text categories."""
    errors: list[str] = []

    for dataset_name, columns in DATE_COLUMNS.items():
        for column in columns:
            if not is_datetime64_any_dtype(datasets[dataset_name][column].dtype):
                errors.append(f"{dataset_name}.{column} must be a parsed datetime column")

    for dataset_name, columns in NUMERIC_COLUMNS.items():
        for column in columns:
            if not is_numeric_dtype(datasets[dataset_name][column].dtype):
                errors.append(f"{dataset_name}.{column} must be numeric")

    for dataset_name, columns in STRING_COLUMNS.items():
        for column in columns:
            if not is_string_dtype(datasets[dataset_name][column].dtype):
                errors.append(f"{dataset_name}.{column} must contain text values")

    transferred_dtype = datasets["holidays_events"]["transferred"].dtype
    if not is_bool_dtype(transferred_dtype):
        errors.append("holidays_events.transferred must be boolean")

    if errors:
        raise DataValidationError("Data-type validation failed: " + "; ".join(errors))


def duplicate_key_counts(
    datasets: Mapping[str, pd.DataFrame],
) -> list[dict[str, object]]:
    """Return duplicate and null-key counts without changing input frames."""
    counts: list[dict[str, object]] = []
    for dataset_name, key_sets in UNIQUE_KEYS.items():
        frame = datasets[dataset_name]
        for keys in key_sets:
            null_rows = int(frame[list(keys)].isna().any(axis=1).sum())
            duplicate_rows = int(frame.duplicated(subset=list(keys), keep=False).sum())
            counts.append(
                {
                    "dataset": dataset_name,
                    "keys": keys,
                    "null_key_rows": null_rows,
                    "duplicate_key_rows": duplicate_rows,
                    "duplicate_groups": int(
                        frame.loc[
                            frame.duplicated(subset=list(keys), keep=False), list(keys)
                        ].drop_duplicates().shape[0]
                    ),
                }
            )
    return counts


def validate_composite_key_uniqueness(
    datasets: Mapping[str, pd.DataFrame],
) -> None:
    """Require non-null unique business/surrogate keys; holiday dates are not keys."""
    failures = [
        row
        for row in duplicate_key_counts(datasets)
        if row["null_key_rows"] or row["duplicate_key_rows"]
    ]
    if failures:
        descriptions = [
            (
                f"{row['dataset']} key {row['keys']}: "
                f"{row['null_key_rows']} null-key rows, "
                f"{row['duplicate_key_rows']} duplicate-key rows"
            )
            for row in failures
        ]
        raise DataValidationError(
            "Key uniqueness validation failed: " + "; ".join(descriptions)
        )


def unmatched_store_references(
    datasets: Mapping[str, pd.DataFrame],
) -> dict[str, tuple[object, ...]]:
    """Find store identifiers in sales/transactions absent from stores.csv."""
    known_stores = set(datasets["stores"]["store_nbr"].dropna())
    unmatched: dict[str, tuple[object, ...]] = {}
    for dataset_name in STORE_REFERENCE_DATASETS:
        values = datasets[dataset_name]["store_nbr"]
        missing = values.loc[values.notna() & ~values.isin(known_stores)]
        unmatched[dataset_name] = tuple(pd.unique(missing))
    return unmatched


def validate_store_references(datasets: Mapping[str, pd.DataFrame]) -> None:
    """Require train, test, and transaction stores to exist in stores.csv."""
    unmatched = {
        dataset_name: store_ids
        for dataset_name, store_ids in unmatched_store_references(datasets).items()
        if store_ids
    }
    if unmatched:
        details = "; ".join(
            f"{dataset_name}: {list(store_ids)}"
            for dataset_name, store_ids in unmatched.items()
        )
        raise DataValidationError(f"Unknown store_nbr references: {details}")


def left_join_many_to_one(
    left: pd.DataFrame,
    right: pd.DataFrame,
    keys: Sequence[str],
    *,
    join_name: str,
) -> tuple[pd.DataFrame, JoinAudit]:
    """Perform a left join that rejects duplicate right keys and audits row counts.

    The returned dataframe includes a temporary categorical status column named
    ``_pipeline_merge_status``. Callers may use it to create availability flags
    and then remove it from the prepared output.
    """
    join_keys = tuple(keys)
    if not join_keys:
        raise ValueError("At least one join key is required")
    for side_name, frame in (("left", left), ("right", right)):
        missing = sorted(set(join_keys) - set(frame.columns))
        if missing:
            raise DataValidationError(
                f"{join_name}: {side_name} table is missing join keys {missing}"
            )
    if JOIN_STATUS_COLUMN in left.columns or JOIN_STATUS_COLUMN in right.columns:
        raise DataValidationError(
            f"{join_name}: reserved column {JOIN_STATUS_COLUMN!r} already exists"
        )
    overlapping = (set(left.columns) & set(right.columns)) - set(join_keys)
    if overlapping:
        raise DataValidationError(
            f"{join_name}: overlapping non-key columns {sorted(overlapping)}"
        )
    if right[list(join_keys)].isna().any(axis=None):
        raise DataValidationError(f"{join_name}: right-side join keys cannot be null")
    duplicate_right_rows = int(
        right.duplicated(subset=list(join_keys), keep=False).sum()
    )
    if duplicate_right_rows:
        raise DataValidationError(
            f"{join_name}: right side has {duplicate_right_rows} duplicate key rows "
            f"for {join_keys}"
        )

    rows_before = len(left)
    try:
        joined = left.merge(
            right,
            on=list(join_keys),
            how="left",
            validate="many_to_one",
            indicator=JOIN_STATUS_COLUMN,
            sort=False,
        )
    except pd.errors.MergeError as error:
        raise DataValidationError(f"{join_name}: many-to-one validation failed") from error

    rows_after = len(joined)
    if rows_after != rows_before:
        raise DataValidationError(
            f"{join_name}: left join changed row count from "
            f"{rows_before} to {rows_after}"
        )

    status = joined[JOIN_STATUS_COLUMN]
    audit = JoinAudit(
        join_name=join_name,
        keys=join_keys,
        left_rows_before=rows_before,
        right_rows=len(right),
        left_rows_after=rows_after,
        row_delta=rows_after - rows_before,
        matched_left_rows=int(status.eq("both").sum()),
        unmatched_left_rows=int(status.eq("left_only").sum()),
    )
    return joined, audit


def _transaction_pair_gaps(
    sales: pd.DataFrame,
    transactions: pd.DataFrame,
) -> int:
    """Count distinct sales date/store pairs with no transaction row."""
    sales_pairs = set(
        sales[["date", "store_nbr"]].drop_duplicates().itertuples(index=False, name=None)
    )
    transaction_pairs = set(
        transactions[["date", "store_nbr"]].itertuples(index=False, name=None)
    )
    return len(sales_pairs - transaction_pairs)


def build_data_quality_summary(
    datasets: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Build a non-mutating summary of missingness, keys, references, and known risks."""
    rows: list[dict[str, object]] = []

    def add(
        dataset: str,
        check: str,
        affected_records: int,
        *,
        percentage: float | None = None,
        severity: str = "info",
        details: str = "",
    ) -> None:
        rows.append(
            {
                "dataset": dataset,
                "check": check,
                "affected_records": int(affected_records),
                "percentage": percentage,
                "severity": severity,
                "details": details,
            }
        )

    for dataset_name, frame in datasets.items():
        missing_cells = int(frame.isna().sum().sum())
        affected_rows = int(frame.isna().any(axis=1).sum())
        missing_percent = 100 * missing_cells / frame.size if frame.size else 0.0
        add(
            dataset_name,
            "missing_values",
            affected_rows,
            percentage=missing_percent,
            severity="review" if missing_cells else "info",
            details=f"{missing_cells} missing cells; {missing_percent:.4f}% of all cells.",
        )

    for result in duplicate_key_counts(datasets):
        key_text = ", ".join(result["keys"])
        count = int(result["duplicate_key_rows"])
        add(
            str(result["dataset"]),
            f"duplicate_key[{key_text}]",
            count,
            severity="high" if count else "info",
            details=(
                f"{result['duplicate_groups']} duplicate key groups; "
                f"{result['null_key_rows']} rows have null key values."
            ),
        )

    for dataset_name, store_ids in unmatched_store_references(datasets).items():
        add(
            dataset_name,
            "unmatched_store_references",
            len(store_ids),
            severity="high" if store_ids else "info",
            details=f"Unmatched store_nbr values: {list(store_ids)}.",
        )

    train_gap_count = _transaction_pair_gaps(
        datasets["train"], datasets["transactions"]
    )
    test_gap_count = _transaction_pair_gaps(
        datasets["test"], datasets["transactions"]
    )
    add(
        "train",
        "store_date_pairs_without_transactions",
        train_gap_count,
        severity="review" if train_gap_count else "info",
        details="Absent transaction rows remain unknown; they are not converted to zero.",
    )
    add(
        "test",
        "store_date_pairs_without_transactions",
        test_gap_count,
        severity="review" if test_gap_count else "info",
        details="Transaction counts are not joined into forecast rows by this pipeline.",
    )

    missing_oil_prices = int(datasets["oil"]["dcoilwtico"].isna().sum())
    add(
        "oil",
        "missing_dcoilwtico",
        missing_oil_prices,
        severity="review" if missing_oil_prices else "info",
        details="The selected policy preserves NaN and adds an availability indicator.",
    )

    high_sales_candidates = int(sales_outlier_review_flags(datasets["train"]).sum())
    add(
        "train",
        "within_family_high_sales_iqr_candidates",
        high_sales_candidates,
        severity="review" if high_sales_candidates else "info",
        details="Diagnostic flags only; sales rows and target values are retained.",
    )

    return pd.DataFrame(
        rows,
        columns=[
            "dataset",
            "check",
            "affected_records",
            "percentage",
            "severity",
            "details",
        ],
    )


def sales_outlier_review_flags(train: pd.DataFrame) -> pd.Series:
    """Flag high within-family IQR candidates without removing or changing sales."""
    quartiles = train.groupby("family")["sales"].quantile([0.25, 0.75]).unstack()
    if quartiles.empty:
        return pd.Series(False, index=train.index, dtype=bool, name="sales_iqr_review")
    upper_fences = quartiles[0.75] + 1.5 * (quartiles[0.75] - quartiles[0.25])
    return train["sales"].gt(train["family"].map(upper_fences)).rename(
        "sales_iqr_review"
    )


def validate_datasets(datasets: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Validate the source contract and return its data-quality summary."""
    validate_required_columns(datasets)
    validate_expected_dtypes(datasets)
    validate_composite_key_uniqueness(datasets)
    validate_store_references(datasets)
    return build_data_quality_summary(datasets)