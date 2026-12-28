"""Database integration tests for the disposable PromoCast validation database."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterator

import psycopg2
import pytest
from psycopg2.extensions import parse_dsn

from src.data import import_csv_datasets
from src.data.ingestion import DATASET_FILES


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_SOURCE_ROWS = {
    "train": 3_000_888,
    "test": 28_512,
    "stores": 54,
    "oil": 1_218,
    "holidays_events": 350,
    "transactions": 83_488,
}
TABLES = (
    "dim_stores",
    "dim_product_family",
    "fact_sales",
    "fact_oil_prices",
    "holiday_events",
    "store_holiday_mapping",
    "fact_transactions",
)


@pytest.fixture(scope="module")
def disposable_connection() -> Iterator[psycopg2.extensions.connection]:
    """Require an explicitly named validation database; never use project .env."""
    database_url = os.environ.get("PROMOCAST_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("Set PROMOCAST_TEST_DATABASE_URL to run PostgreSQL integration tests")

    database_name = parse_dsn(database_url).get("dbname", "")
    if (
        database_name == "promocast"
        or not database_name.startswith("promocast_schema_validation_")
    ):
        pytest.fail(
            "Integration tests are restricted to a disposable "
            "promocast_schema_validation_* database"
        )

    data_dir = PROJECT_ROOT / "data" / "raw"
    missing_files = [
        filename
        for filename in DATASET_FILES.values()
        if not (data_dir / filename).is_file()
    ]
    if missing_files:
        pytest.skip(f"Raw Kaggle CSV files are missing: {missing_files}")

    connection = psycopg2.connect(database_url, connect_timeout=5)
    connection.set_session(readonly=False, autocommit=False)
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT current_database()")
            if cursor.fetchone()[0] != database_name:
                pytest.fail("Connected database does not match the test URL")
            cursor.execute(
                """
                SELECT COUNT(*)
                FROM information_schema.tables
                WHERE table_schema = 'promocast_v2'
                  AND table_type = 'BASE TABLE'
                """
            )
            if cursor.fetchone()[0] != len(TABLES):
                pytest.fail("The disposable database does not have the validated v2 schema")
        connection.rollback()
        yield connection
    finally:
        connection.rollback()
        connection.close()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _database_row_counts(
    connection: psycopg2.extensions.connection,
) -> dict[str, int]:
    counts: dict[str, int] = {}
    with connection.cursor() as cursor:
        for table_name in TABLES:
            cursor.execute(f"SELECT COUNT(*) FROM promocast_v2.{table_name}")
            counts[table_name] = cursor.fetchone()[0]
    return counts


def test_csv_import_is_atomic_complete_and_idempotent(
    disposable_connection: psycopg2.extensions.connection,
) -> None:
    connection = disposable_connection
    data_dir = PROJECT_ROOT / "data" / "raw"
    initial_source_hashes = {
        name: _file_sha256(data_dir / filename)
        for name, filename in DATASET_FILES.items()
    }

    before_failed_import = _database_row_counts(connection)
    trigger_name = "test_reject_csv_ingestion"
    function_name = "promocast_v2.test_reject_csv_ingestion"
    with connection.cursor() as cursor:
        cursor.execute(
            f"DROP TRIGGER IF EXISTS {trigger_name} "
            "ON promocast_v2.fact_sales"
        )
        cursor.execute(f"DROP FUNCTION IF EXISTS {function_name}()")
        cursor.execute(
            f"""
            CREATE FUNCTION {function_name}() RETURNS trigger
            LANGUAGE plpgsql
            AS $body$
            BEGIN
                RAISE EXCEPTION 'intentional integration test failure';
            END;
            $body$
            """
        )
        cursor.execute(
            f"""
            CREATE TRIGGER {trigger_name}
            BEFORE INSERT ON promocast_v2.fact_sales
            FOR EACH ROW EXECUTE FUNCTION {function_name}()
            """
        )
    connection.commit()

    try:
        with pytest.raises(psycopg2.Error, match="intentional integration test failure"):
            import_csv_datasets(data_dir, connection)
        assert _database_row_counts(connection) == before_failed_import
    finally:
        with connection.cursor() as cursor:
            cursor.execute(
                f"DROP TRIGGER IF EXISTS {trigger_name} "
                "ON promocast_v2.fact_sales"
            )
            cursor.execute(f"DROP FUNCTION IF EXISTS {function_name}()")
        connection.commit()

    report = import_csv_datasets(data_dir, connection)
    assert report.source_row_counts == EXPECTED_SOURCE_ROWS
    assert report.source_sha256 == initial_source_hashes
    assert report.target_row_counts["dim_stores"] == EXPECTED_SOURCE_ROWS["stores"]
    assert report.target_row_counts["fact_sales"] == (
        EXPECTED_SOURCE_ROWS["train"] + EXPECTED_SOURCE_ROWS["test"]
    )
    assert report.target_row_counts["fact_oil_prices"] == EXPECTED_SOURCE_ROWS["oil"]
    assert report.target_row_counts["holiday_events"] == EXPECTED_SOURCE_ROWS["holidays_events"]
    assert report.target_row_counts["fact_transactions"] == EXPECTED_SOURCE_ROWS["transactions"]
    assert report.target_row_counts["store_holiday_mapping"] == (
        report.holiday_store_mapping_rows
    )

    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT dataset_split, COUNT(*)
            FROM promocast_v2.fact_sales
            GROUP BY dataset_split
            """
        )
        assert dict(cursor.fetchall()) == {
            "train": EXPECTED_SOURCE_ROWS["train"],
            "test": EXPECTED_SOURCE_ROWS["test"],
        }
        cursor.execute(
            """
            SELECT COUNT(*) FROM promocast_v2.fact_oil_prices
            WHERE dcoilwtico IS NULL
            """
        )
        assert cursor.fetchone()[0] == 43
        cursor.execute(
            """
            SELECT transferred, COUNT(*)
            FROM promocast_v2.holiday_events
            GROUP BY transferred
            """
        )
        assert dict(cursor.fetchall()) == {False: 338, True: 12}

    connection.rollback()
    rerun_report = import_csv_datasets(data_dir, connection)
    assert rerun_report.target_row_counts == report.target_row_counts
    assert all(count == 0 for count in rerun_report.inserted_row_counts.values())
    assert {
        name: _file_sha256(data_dir / filename)
        for name, filename in DATASET_FILES.items()
    } == initial_source_hashes

    views_sql = (PROJECT_ROOT / "sql" / "analytics_views.sql").read_text(
        encoding="utf-8"
    )
    with connection.cursor() as cursor:
        cursor.execute(
            "DROP VIEW IF EXISTS "
            "promocast_analytics.v_sales_by_product_family"
        )
        cursor.execute(views_sql)
        cursor.execute(
            """
            SELECT COUNT(*) FROM information_schema.views
            WHERE table_schema = 'promocast_analytics'
            """
        )
        assert cursor.fetchone()[0] == 10

        cursor.execute(
            """
            SELECT COUNT(*), SUM(total_sales)
            FROM promocast_analytics.v_sales_by_store
            """
        )
        store_count, store_total = cursor.fetchone()
        assert store_count == EXPECTED_SOURCE_ROWS["stores"]

        cursor.execute(
            """
            SELECT COUNT(*), SUM(total_sales)
            FROM promocast_analytics.v_sales_by_product_family
            """
        )
        family_count, family_total = cursor.fetchone()
        assert family_count == 33

        cursor.execute(
            """
            SELECT SUM(sales)
            FROM promocast_v2.fact_sales
            WHERE dataset_split = 'train'
            """
        )
        train_total = cursor.fetchone()[0]
        assert store_total == family_total == train_total

        cursor.execute(
            """
            SELECT SUM(total_sales) FROM promocast_analytics.v_sales_daily
            """
        )
        assert cursor.fetchone()[0] == train_total
        cursor.execute(
            """
            SELECT SUM(total_sales) FROM promocast_analytics.v_sales_monthly
            """
        )
        assert cursor.fetchone()[0] == train_total
        cursor.execute(
            """
            SELECT SUM(total_sales)
            FROM promocast_analytics.v_promotion_performance
            """
        )
        assert cursor.fetchone()[0] == train_total

        cursor.execute(
            """
            SELECT COUNT(*) FROM promocast_analytics.v_store_date_holiday_demand
            """
        )
        store_date_count = cursor.fetchone()[0]
        cursor.execute(
            """
            SELECT COUNT(DISTINCT (date, store_nbr))
            FROM promocast_v2.fact_sales
            WHERE dataset_split = 'train'
            """
        )
        assert store_date_count == cursor.fetchone()[0]
        cursor.execute(
            """
            SELECT SUM(store_date_observations), SUM(total_store_date_sales)
            FROM promocast_analytics.v_holiday_demand_comparison
            """
        )
        assert cursor.fetchone() == (store_date_count, train_total)

        cursor.execute(
            """
            SELECT SUM(missing_transaction_rows)
            FROM promocast_analytics.v_transaction_sales_relationship
            """
        )
        assert cursor.fetchone()[0] == 7_448
        cursor.execute(
            """
            SELECT store_nbr
            FROM promocast_analytics.v_store_sales_patterns
            ORDER BY variability_rank
            LIMIT 1
            """
        )
        assert cursor.fetchone()[0] == 52
        cursor.execute(
            (PROJECT_ROOT / "sql" / "business_analysis.sql").read_text(
                encoding="utf-8"
            )
        )
    connection.commit()
