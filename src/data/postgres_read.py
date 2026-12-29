"""Read the imported Store Sales snapshot from the v2 PostgreSQL schema."""

from __future__ import annotations

import pandas as pd

from ..database import open_readonly_connection
from .ingestion import DATE_COLUMNS
from .postgres_ingestion import SCHEMA
from .postgres_versions import (
    UPLOAD_SCHEMA_PATTERN,
    DatasetVersionError,
    resolve_dataset_schema,
)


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


def _queries_for_schema(schema_name: str) -> dict[str, str]:
    if schema_name == SCHEMA:
        return _DATASET_QUERIES
    if UPLOAD_SCHEMA_PATTERN.fullmatch(schema_name) is None:
        raise DatasetVersionError("The saved dataset points to an invalid schema.")
    quoted_schema = f'"{schema_name}"'
    return {
        name: query.replace(f"{SCHEMA}.", f"{quoted_schema}.")
        for name, query in _DATASET_QUERIES.items()
    }


def load_postgres_datasets(
    version_id: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Load the six source tables from PostgreSQL using a read-only connection.

    The returned frames follow the same input contract as ``load_raw_datasets``
    so the existing validation and preprocessing pipeline can be reused.
    ``version_id`` selects an immutable saved snapshot; omitted versions use
    the original project snapshot for backward compatibility.
    """
    with open_readonly_connection() as connection:
        schema_name = resolve_dataset_schema(connection, version_id)
        queries = _queries_for_schema(schema_name)
        datasets = {
            dataset_name: pd.read_sql_query(query, connection)
            for dataset_name, query in queries.items()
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
