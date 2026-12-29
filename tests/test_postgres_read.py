"""Tests for reading source-shaped datasets from PostgreSQL."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Generator

import pandas as pd
import pytest

from src.data import postgres_read


def test_load_postgres_datasets_reuses_source_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = {
        "train": pd.DataFrame(
            {
                "id": [1],
                "date": ["2017-08-15"],
                "store_nbr": [1],
                "family": ["GROCERY I"],
                "sales": ["12.5"],
                "onpromotion": ["2"],
            }
        ),
        "test": pd.DataFrame(
            {
                "id": [2],
                "date": ["2017-08-16"],
                "store_nbr": [1],
                "family": ["GROCERY I"],
                "onpromotion": ["1"],
            }
        ),
        "stores": pd.DataFrame(
            {
                "store_nbr": [1],
                "city": ["Quito"],
                "state": ["Pichincha"],
                "type": ["A"],
                "cluster": [1],
            }
        ),
        "oil": pd.DataFrame(
            {"date": ["2017-08-15"], "dcoilwtico": ["47.2"]}
        ),
        "holidays_events": pd.DataFrame(
            {
                "date": ["2017-08-15"],
                "type": ["Holiday"],
                "locale": ["National"],
                "locale_name": ["Ecuador"],
                "description": ["Example"],
                "transferred": [False],
            }
        ),
        "transactions": pd.DataFrame(
            {
                "date": ["2017-08-15"],
                "store_nbr": [1],
                "transactions": [100],
            }
        ),
    }
    requested_queries: list[str] = []

    @contextmanager
    def fake_connection() -> Generator[object, None, None]:
        yield object()

    def fake_read_sql_query(query: str, connection: object) -> pd.DataFrame:
        del connection
        requested_queries.append(query)
        dataset_name = next(
            name for name, dataset_query in postgres_read._DATASET_QUERIES.items()
            if dataset_query == query
        )
        return frames[dataset_name].copy()

    def fake_resolve_schema(connection: object, version_id: str | None) -> str:
        del connection, version_id
        return "promocast_v2"

    monkeypatch.setattr(postgres_read, "open_readonly_connection", fake_connection)
    monkeypatch.setattr(pd, "read_sql_query", fake_read_sql_query)
    monkeypatch.setattr(
        postgres_read,
        "resolve_dataset_schema",
        fake_resolve_schema,
    )

    datasets = postgres_read.load_postgres_datasets()

    assert set(datasets) == set(frames)
    assert len(requested_queries) == len(frames)
    assert pd.api.types.is_datetime64_any_dtype(datasets["train"]["date"])
    assert pd.api.types.is_numeric_dtype(datasets["train"]["sales"])
    assert datasets["train"].loc[0, "sales"] == 12.5
    assert "sales" not in datasets["test"].columns
    assert datasets["test"].loc[0, "date"] == pd.Timestamp("2017-08-16")


def test_versioned_reader_queries_use_only_generated_schema_names() -> None:
    schema_name = "promocast_upload_" + "b" * 32

    queries = postgres_read._queries_for_schema(schema_name)

    assert all(f'"{schema_name}".' in query for query in queries.values())
    with pytest.raises(postgres_read.DatasetVersionError, match="invalid schema"):
        postgres_read._queries_for_schema('promocast_upload_bad"; DROP SCHEMA public;--')
