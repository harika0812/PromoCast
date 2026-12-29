"""Tests for safe, immutable PostgreSQL dataset versions."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Generator

import pytest
from psycopg2.extensions import TRANSACTION_STATUS_IDLE

from src.data import DatasetVersionError, save_uploaded_dataset_version
from src.data.postgres_ingestion import (
    ImportReport,
    PostgresIngestionError,
    import_csv_datasets,
)
from src.data import postgres_versions


class _FakeCursor:
    def __init__(self, row: tuple[str, str] | None = None) -> None:
        self.row = row
        self.last_query: object | None = None
        self.last_parameters: object | None = None

    def execute(self, query: object, parameters: object | None = None) -> None:
        self.last_query = query
        self.last_parameters = parameters
        return None

    def fetchone(self) -> tuple[str, str] | None:
        return self.row


class _FakeConnection:
    def __init__(self, row: tuple[str, str] | None) -> None:
        self.row = row

    @contextmanager
    def cursor(self) -> Generator[_FakeCursor, None, None]:
        yield _FakeCursor(self.row)


def test_original_version_resolves_before_registry_is_created(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        postgres_versions,
        "_registry_exists",
        lambda connection: connection.row is not None,
    )

    schema_name = postgres_versions.resolve_dataset_schema(_FakeConnection(None), None)

    assert schema_name == "promocast_v2"


def test_saved_version_schema_is_validated_before_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(postgres_versions, "_registry_exists", lambda connection: bool(connection))
    connection = _FakeConnection(("promocast_upload_" + "a" * 32, "ready"))

    schema_name = postgres_versions.resolve_dataset_schema(connection, "version-id")

    assert schema_name == "promocast_upload_" + "a" * 32

    connection.row = ("unsafe; DROP SCHEMA public", "ready")
    with pytest.raises(DatasetVersionError, match="invalid schema"):
        postgres_versions.resolve_dataset_schema(connection, "version-id")


def test_upload_requires_exact_dataset_file_set_before_connecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_connected():
        raise AssertionError("Invalid file sets must fail before database access.")

    monkeypatch.setattr(postgres_versions, "open_write_connection", fail_if_connected)

    with pytest.raises(DatasetVersionError, match="Upload all six"):
        save_uploaded_dataset_version([("train.csv", b"")])


def test_invalid_uploaded_csv_is_rejected_before_database_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_connected():
        raise AssertionError("Invalid CSV contents must fail before database access.")

    monkeypatch.setattr(postgres_versions, "open_write_connection", fail_if_connected)
    files = [
        ("train.csv", b"id,date,store_nbr,family,onpromotion\n"),
        ("test.csv", b"unused\n"),
        ("stores.csv", b"unused\n"),
        ("oil.csv", b"unused\n"),
        ("holidays_events.csv", b"unused\n"),
        ("transactions.csv", b"unused\n"),
    ]

    with pytest.raises(ValueError, match="train is missing required columns"):
        save_uploaded_dataset_version(files)


def test_valid_upload_is_saved_under_a_generated_version_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class WriteCursor:
        def __init__(self) -> None:
            self.row: tuple[str] | None = None
            self.parameters: object | None = None

        def execute(self, query: object, parameters: object | None = None) -> None:
            self.parameters = parameters
            if "current_database" in str(query):
                self.row = ("promocast",)

        def fetchone(self) -> tuple[str] | None:
            return self.row

    class WriteConnection:
        def __init__(self) -> None:
            self.commits = 0

        @contextmanager
        def cursor(self) -> Generator[WriteCursor, None, None]:
            yield WriteCursor()

        def commit(self) -> None:
            self.commits += 1

        def rollback(self) -> None:
            return None

    files = [
        (
            "train.csv",
            b"id,date,store_nbr,family,sales,onpromotion\n"
            b"1,2017-01-01,1,GROCERY I,12,0\n",
        ),
        (
            "test.csv",
            b"id,date,store_nbr,family,onpromotion\n"
            b"2,2017-01-02,1,GROCERY I,1\n",
        ),
        (
            "stores.csv",
            b"store_nbr,city,state,type,cluster\n1,Quito,Pichincha,A,1\n",
        ),
        ("oil.csv", b"date,dcoilwtico\n2017-01-01,47.2\n"),
        (
            "holidays_events.csv",
            b"date,type,locale,locale_name,description,transferred\n"
            b"2017-01-01,Holiday,National,Ecuador,New Year,False\n",
        ),
        ("transactions.csv", b"date,store_nbr,transactions\n2017-01-01,1,100\n"),
    ]
    connection = WriteConnection()
    schema_names: list[str] = []
    import_calls: list[dict[str, object]] = []

    @contextmanager
    def fake_write_connection() -> Generator[WriteConnection, None, None]:
        yield connection

    def fake_ensure_registry(connection: WriteConnection) -> None:
        del connection

    def fake_create_version_schema(
        connection: WriteConnection,
        schema_name: str,
    ) -> None:
        del connection
        schema_names.append(schema_name)

    def fake_import(
        data_dir,
        connection,
        *,
        schema_name: str,
        allow_live_version_import: bool,
    ) -> ImportReport:
        del data_dir, connection
        import_calls.append(
            {
                "schema_name": schema_name,
                "allow_live_version_import": allow_live_version_import,
            }
        )
        return ImportReport(
            source_row_counts={
                "train": 1,
                "test": 1,
                "stores": 1,
                "oil": 1,
                "holidays_events": 1,
                "transactions": 1,
            },
            target_row_counts={
                "dim_stores": 1,
                "dim_product_family": 1,
                "fact_sales": 2,
                "fact_oil_prices": 1,
                "holiday_events": 1,
                "store_holiday_mapping": 1,
                "fact_transactions": 1,
            },
            inserted_row_counts={},
            source_sha256={},
            holiday_store_mapping_rows=1,
        )

    monkeypatch.setattr(postgres_versions, "open_write_connection", fake_write_connection)
    monkeypatch.setattr(postgres_versions, "_ensure_version_registry", fake_ensure_registry)
    monkeypatch.setattr(postgres_versions, "_create_version_schema", fake_create_version_schema)
    monkeypatch.setattr(postgres_versions, "import_csv_datasets", fake_import)

    result = save_uploaded_dataset_version(files)

    assert result.version.schema_name.startswith("promocast_upload_")
    assert schema_names == [result.version.schema_name]
    assert import_calls == [
        {
            "schema_name": result.version.schema_name,
            "allow_live_version_import": True,
        }
    ]
    assert result.version.train_rows == 1
    assert result.version.test_rows == 1


def test_import_rejects_unapproved_schema_name_before_reading_csvs(
    tmp_path,
) -> None:
    class IdleConnection:
        closed = False

        @staticmethod
        def get_transaction_status() -> int:
            return TRANSACTION_STATUS_IDLE

    with pytest.raises(PostgresIngestionError, match="schema name is not allowed"):
        import_csv_datasets(
            tmp_path,
            IdleConnection(),
            schema_name="promocast_upload_bad",
        )
