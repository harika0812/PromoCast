"""Read the imported Store Sales snapshot from the v2 PostgreSQL schema."""

from __future__ import annotations

import pandas as pd

from ..database import open_readonly_connection
from .ingestion import DATE_COLUMNS


_DATASET_QUERIES: dict[str, str] = {
    "train": """
        SELECT source_id AS id, date, store_nbr, family, sales, onpromotion
        FROM promocast_v2.fact_sales
        WHERE dataset_split = 'train'
    """,
    "test": """
        SELECT source_id AS id, date, store_nbr, family, onpromotion
        FROM promocast_v2.fact_sales
        WHERE dataset_split = 'test'
    """,
    "stores": """
        SELECT store_nbr, city, state, type, cluster
        FROM promocast_v2.dim_stores
    """,
    "oil": """
        SELECT date, dcoilwtico
        FROM promocast_v2.fact_oil_prices
    """,
    "holidays_events": """
        SELECT date, type, locale, locale_name, description, transferred
        FROM promocast_v2.holiday_events
    """,
    "transactions": """
        SELECT date, store_nbr, transactions
        FROM promocast_v2.fact_transactions
    """,
}

_NUMERIC_COLUMNS: dict[str, tuple[str, ...]] = {
    "train": ("sales", "onpromotion"),
    "test": ("onpromotion",),
    "oil": ("dcoilwtico",),
    "transactions": ("transactions",),
}


def load_postgres_datasets() -> dict[str, pd.DataFrame]:
    """Load the six source tables from PostgreSQL using a read-only connection.

    The returned frames follow the same input contract as ``load_raw_datasets``
    so the existing validation and preprocessing pipeline can be reused.
    """
    with open_readonly_connection() as connection:
        datasets = {
            dataset_name: pd.read_sql_query(query, connection)
            for dataset_name, query in _DATASET_QUERIES.items()
        }

    for dataset_name, columns in DATE_COLUMNS.items():
        frame = datasets[dataset_name]
        for column in columns:
            frame[column] = pd.to_datetime(frame[column], errors="raise")

    for dataset_name, columns in _NUMERIC_COLUMNS.items():
        frame = datasets[dataset_name]
        for column in columns:
            frame[column] = pd.to_numeric(frame[column], errors="raise")

    return datasets
