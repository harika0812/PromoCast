"""Transactional loading of the six source CSVs into the v2 PostgreSQL schema."""

from __future__ import annotations

import hashlib
import logging
import os
import re
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Final

import pandas as pd
import psycopg2
from psycopg2 import sql
from psycopg2.extensions import (
    TRANSACTION_STATUS_IDLE,
    connection as PsycopgConnection,
)

from ..database import open_write_connection
from .ingestion import DATASET_FILES, DataValidationError, load_raw_datasets
from .preprocessing import build_holiday_store_mapping
from .validation import validate_datasets


LOGGER = logging.getLogger(__name__)
SCHEMA: Final[str] = "promocast_v2"
LIVE_DATABASE_NAME: Final[str] = "promocast"
ALLOW_LIVE_IMPORT_ENV: Final[str] = "PROMOCAST_ALLOW_LIVE_IMPORT"
COPY_CHUNK_ROWS: Final[int] = 100_000

TABLE_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    "dim_stores": ("store_nbr", "city", "state", "type", "cluster"),
    "dim_product_family": ("family",),
    "fact_sales": (
        "source_id",
        "dataset_split",
        "date",
        "store_nbr",
        "family",
        "sales",
        "onpromotion",
    ),
    "fact_oil_prices": ("date", "dcoilwtico"),
    "holiday_events": (
        "source_file_sha256",
        "source_row_number",
        "date",
        "type",
        "locale",
        "locale_name",
        "description",
        "transferred",
    ),
    "store_holiday_mapping": ("source_file_sha256", "source_row_number", "store_nbr"),
    "fact_transactions": ("date", "store_nbr", "transactions"),
}

TABLE_KEYS: Final[dict[str, tuple[str, ...]]] = {
    "dim_stores": ("store_nbr",),
    "dim_product_family": ("family",),
    "fact_sales": ("source_id",),
    "fact_oil_prices": ("date",),
    "holiday_events": ("source_file_sha256", "source_row_number"),
    "fact_transactions": ("date", "store_nbr"),
}


class PostgresIngestionError(RuntimeError):
    """Raised when source data cannot be reconciled with the v2 database."""


@dataclass(frozen=True)
class ImportReport:
    """Row counts, inserted rows, and hashes from a committed CSV import."""

    source_row_counts: dict[str, int]
    target_row_counts: dict[str, int]
    inserted_row_counts: dict[str, int]
    source_sha256: dict[str, str]
    holiday_store_mapping_rows: int


def _sha256_file(path: Path) -> str:
    """Hash a source file in bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_database_constraints(
    datasets: dict[str, pd.DataFrame],
) -> None:
    """Check source values against non-null, range, and cross-split DB rules."""
    validate_datasets(datasets)

    source_ids = pd.concat(
        [datasets["train"]["id"], datasets["test"]["id"]],
        ignore_index=True,
    )
    if source_ids.lt(0).any():
        raise DataValidationError("Sales source IDs must be nonnegative")
    if source_ids.duplicated().any():
        raise DataValidationError("Sales source IDs must be unique across train and test")

    for dataset_name, column in (
        ("stores", "store_nbr"),
        ("train", "store_nbr"),
        ("test", "store_nbr"),
        ("transactions", "store_nbr"),
    ):
        if datasets[dataset_name][column].le(0).any():
            raise DataValidationError(
                f"{dataset_name}.{column} must contain positive store numbers"
            )

    if datasets["train"]["sales"].isna().any():
        raise DataValidationError("Training sales targets cannot be null")
    if datasets["train"]["sales"].lt(0).any():
        raise DataValidationError("Training sales targets must be nonnegative")

    for dataset_name, column in (
        ("train", "onpromotion"),
        ("test", "onpromotion"),
        ("transactions", "transactions"),
    ):
        if datasets[dataset_name][column].lt(0).any():
            raise DataValidationError(
                f"{dataset_name}.{column} must contain nonnegative values"
            )

    integer_columns = {
        "train": ("id", "store_nbr", "onpromotion"),
        "test": ("id", "store_nbr", "onpromotion"),
        "stores": ("store_nbr", "cluster"),
        "transactions": ("store_nbr", "transactions"),
    }
    for dataset_name, columns in integer_columns.items():
        for column in columns:
            values = datasets[dataset_name][column].dropna()
            if not pd.api.types.is_numeric_dtype(values.dtype) or (
                values.mod(1).ne(0).any()
            ):
                raise DataValidationError(
                    f"{dataset_name}.{column} must contain whole-number values"
                )


def _sales_stage(frame: pd.DataFrame, split: str) -> pd.DataFrame:
    """Project a train or test source frame into the fact_sales contract."""
    columns = ["id", "date", "store_nbr", "family"]
    if split == "train":
        columns.append("sales")
    columns.append("onpromotion")
    result = frame.loc[:, columns].rename(columns={"id": "source_id"}).copy()
    result["dataset_split"] = split
    if split == "test":
        result["sales"] = None
    for column in ("source_id", "store_nbr", "onpromotion"):
        result[column] = pd.array(result[column], dtype="Int64")
    return result.loc[:, TABLE_COLUMNS["fact_sales"]]


def _integer_storage_frame(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
) -> pd.DataFrame:
    """Serialize nullable SQL integer fields as integers rather than floats."""
    result = frame.copy()
    for column in columns:
        result[column] = pd.array(result[column], dtype="Int64")
    return result


def _source_frames(
    datasets: dict[str, pd.DataFrame],
    source_hashes: dict[str, str],
) -> dict[str, pd.DataFrame]:
    """Prepare table-shaped frames without mutating loaded source datasets."""
    families = pd.concat(
        [datasets["train"]["family"], datasets["test"]["family"]],
        ignore_index=True,
    ).drop_duplicates()
    stores = _integer_storage_frame(
        datasets["stores"].loc[:, TABLE_COLUMNS["dim_stores"]],
        ("store_nbr", "cluster"),
    )
    family_frame = pd.DataFrame({"family": families.to_list()})

    holiday_hash = source_hashes["holidays_events"]
    holiday_events = datasets["holidays_events"].copy()
    holiday_events.insert(0, "source_file_sha256", holiday_hash)
    holiday_events.insert(1, "source_row_number", range(1, len(holiday_events) + 1))
    holiday_events = holiday_events.loc[:, TABLE_COLUMNS["holiday_events"]]

    holiday_mapping = build_holiday_store_mapping(
        datasets["holidays_events"], datasets["stores"]
    )
    holiday_mapping.insert(0, "source_file_sha256", holiday_hash)

    return {
        "dim_stores": stores,
        "dim_product_family": family_frame,
        "train_sales": _sales_stage(datasets["train"], "train"),
        "test_sales": _sales_stage(datasets["test"], "test"),
        "fact_oil_prices": datasets["oil"].loc[
            :, TABLE_COLUMNS["fact_oil_prices"]
        ].copy(),
        "holiday_events": holiday_events,
        "store_holiday_mapping": holiday_mapping.loc[
            :, TABLE_COLUMNS["store_holiday_mapping"]
        ],
        "fact_transactions": _integer_storage_frame(
            datasets["transactions"].loc[:, TABLE_COLUMNS["fact_transactions"]],
            ("store_nbr", "transactions"),
        ),
    }


def _create_stage_table(
    cursor: psycopg2.extensions.cursor,
    stage_name: str,
    target_table: str,
    columns: tuple[str, ...],
    schema_name: str,
) -> None:
    """Create a transaction-scoped staging table with target column types."""
    cursor.execute(
        sql.SQL(
            "CREATE TEMPORARY TABLE {} ON COMMIT DROP AS "
            "SELECT {} FROM {}.{} WITH NO DATA"
        ).format(
            sql.Identifier(stage_name),
            sql.SQL(", ").join(map(sql.Identifier, columns)),
            sql.Identifier(schema_name),
            sql.Identifier(target_table),
        )
    )


def _copy_frame(
    cursor: psycopg2.extensions.cursor,
    stage_name: str,
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    null_marker: str,
) -> None:
    """Stream a dataframe to PostgreSQL COPY in bounded-memory chunks."""
    if frame.empty:
        return
    statement = sql.SQL(
        "COPY {} ({}) FROM STDIN WITH (FORMAT CSV, NULL {})"
    ).format(
        sql.Identifier(stage_name),
        sql.SQL(", ").join(map(sql.Identifier, columns)),
        sql.Literal(null_marker),
    ).as_string(cursor)
    for start in range(0, len(frame), COPY_CHUNK_ROWS):
        buffer = StringIO()
        frame.iloc[start : start + COPY_CHUNK_ROWS].to_csv(
            buffer,
            index=False,
            header=False,
            na_rep=null_marker,
            date_format="%Y-%m-%d",
            lineterminator="\n",
        )
        buffer.seek(0)
        cursor.copy_expert(statement, buffer)


def _insert_stage(
    cursor: psycopg2.extensions.cursor,
    stage_name: str,
    target_table: str,
    columns: tuple[str, ...],
    schema_name: str,
) -> int:
    """Insert stage rows once; conflicts are reconciled before commit."""
    identifiers = sql.SQL(", ").join(map(sql.Identifier, columns))
    cursor.execute(
        sql.SQL(
            "INSERT INTO {}.{} ({}) SELECT {} FROM {} "
            "ON CONFLICT DO NOTHING"
        ).format(
            sql.Identifier(schema_name),
            sql.Identifier(target_table),
            identifiers,
            identifiers,
            sql.Identifier(stage_name),
        )
    )
    return cursor.rowcount


def _assert_stage_matches_target(
    cursor: psycopg2.extensions.cursor,
    stage_name: str,
    target_table: str,
    columns: tuple[str, ...],
    key_columns: tuple[str, ...],
    schema_name: str,
) -> int:
    """Require exact row-count and value equality for a staged source table."""
    cursor.execute(
        sql.SQL("SELECT COUNT(*) FROM {}").format(sql.Identifier(stage_name))
    )
    expected_count = cursor.fetchone()[0]
    cursor.execute(
        sql.SQL("SELECT COUNT(*) FROM {}.{}").format(
            sql.Identifier(schema_name), sql.Identifier(target_table)
        )
    )
    actual_count = cursor.fetchone()[0]
    if actual_count != expected_count:
        raise PostgresIngestionError(
            f"{schema_name}.{target_table} has {actual_count} rows; "
            f"the current source snapshot has {expected_count}"
        )

    join_condition = sql.SQL(" AND ").join(
        sql.SQL("stage.{} = target.{}").format(
            sql.Identifier(column), sql.Identifier(column)
        )
        for column in key_columns
    )
    changed_value = sql.SQL(" OR ").join(
        sql.SQL("stage.{} IS DISTINCT FROM target.{}").format(
            sql.Identifier(column), sql.Identifier(column)
        )
        for column in columns
    )
    cursor.execute(
        sql.SQL(
            "SELECT COUNT(*) FROM {} AS stage "
            "LEFT JOIN {}.{} AS target ON {} "
            "WHERE target.{} IS NULL OR ({})"
        ).format(
            sql.Identifier(stage_name),
            sql.Identifier(schema_name),
            sql.Identifier(target_table),
            join_condition,
            sql.Identifier(key_columns[0]),
            changed_value,
        )
    )
    mismatched_rows = cursor.fetchone()[0]
    if mismatched_rows:
        raise PostgresIngestionError(
            f"{schema_name}.{target_table} differs from the current source snapshot "
            f"for {mismatched_rows} rows"
        )
    return actual_count


def _insert_holiday_mappings(
    cursor: psycopg2.extensions.cursor,
    schema_name: str,
) -> int:
    """Resolve source row identities to generated event IDs and insert mappings."""
    cursor.execute(
        sql.SQL("""
        INSERT INTO {}.store_holiday_mapping (store_nbr, event_id)
        SELECT mapping.store_nbr, event.event_id
        FROM stage_store_holiday_mapping AS mapping
        JOIN {}.holiday_events AS event
          ON event.source_file_sha256 = mapping.source_file_sha256
         AND event.source_row_number = mapping.source_row_number
        ON CONFLICT DO NOTHING
        """).format(sql.Identifier(schema_name), sql.Identifier(schema_name))
    )
    return cursor.rowcount


def _assert_holiday_mappings_match(
    cursor: psycopg2.extensions.cursor,
    schema_name: str,
) -> int:
    """Reconcile mapping row counts and source-event/store associations."""
    cursor.execute("SELECT COUNT(*) FROM stage_store_holiday_mapping")
    expected_count = cursor.fetchone()[0]
    cursor.execute(
        sql.SQL("SELECT COUNT(*) FROM {}.store_holiday_mapping").format(
            sql.Identifier(schema_name)
        )
    )
    actual_count = cursor.fetchone()[0]
    if actual_count != expected_count:
        raise PostgresIngestionError(
            f"{schema_name}.store_holiday_mapping has "
            f"{actual_count} rows; expected {expected_count} for this source snapshot"
        )
    cursor.execute(
        sql.SQL("""
        SELECT COUNT(*)
        FROM stage_store_holiday_mapping AS expected
        LEFT JOIN {}.holiday_events AS event
          ON event.source_file_sha256 = expected.source_file_sha256
         AND event.source_row_number = expected.source_row_number
        LEFT JOIN {}.store_holiday_mapping AS actual
          ON actual.store_nbr = expected.store_nbr
         AND actual.event_id = event.event_id
        WHERE event.event_id IS NULL OR actual.event_id IS NULL
        """).format(sql.Identifier(schema_name), sql.Identifier(schema_name))
    )
    mismatched_rows = cursor.fetchone()[0]
    if mismatched_rows:
        raise PostgresIngestionError(
            "Holiday source-row to store mappings differ from the current "
            f"source snapshot for {mismatched_rows} rows"
        )
    return actual_count


def _assert_split_counts(
    cursor: psycopg2.extensions.cursor,
    train_count: int,
    test_count: int,
    schema_name: str,
) -> None:
    """Reconcile database sales counts with the original Kaggle splits."""
    cursor.execute(
        sql.SQL("""
        SELECT dataset_split, COUNT(*)
        FROM {}.fact_sales
        GROUP BY dataset_split
        """).format(sql.Identifier(schema_name))
    )
    actual_counts = dict(cursor.fetchall())
    expected_counts = {"train": train_count, "test": test_count}
    if actual_counts != expected_counts:
        raise PostgresIngestionError(
            f"fact_sales split counts differ: got {actual_counts}, "
            f"expected {expected_counts}"
        )


def _persist_frames(
    frames: dict[str, pd.DataFrame],
    datasets: dict[str, pd.DataFrame],
    data_dir: Path,
    source_hashes: dict[str, str],
    connection: PsycopgConnection,
    schema_name: str,
    allow_live_version_import: bool,
) -> ImportReport:
    """Write all staged tables atomically, reconcile them, and commit once."""
    if connection.closed:
        raise PostgresIngestionError("The supplied PostgreSQL connection is closed")
    if connection.get_transaction_status() != TRANSACTION_STATUS_IDLE:
        raise PostgresIngestionError(
            "CSV import requires an idle connection so it can own its transaction"
        )

    database_name: str | None = None
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT current_database()")
            database_name = cursor.fetchone()[0]
            if (
                database_name == LIVE_DATABASE_NAME
                and os.environ.get(ALLOW_LIVE_IMPORT_ENV) != "1"
                and not allow_live_version_import
            ):
                raise PostgresIngestionError(
                    f"Refusing to import into protected database {LIVE_DATABASE_NAME!r}. "
                    f"Use a disposable database; {ALLOW_LIVE_IMPORT_ENV}=1 is "
                    "required for any separately approved live import."
                )

            expected_tables = set(TABLE_COLUMNS)
            cursor.execute(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = %s AND table_type = 'BASE TABLE'
                """,
                (schema_name,),
            )
            existing_tables = {row[0] for row in cursor.fetchall()}
            if existing_tables != expected_tables:
                raise PostgresIngestionError(
                    f"Expected exactly the project tables {sorted(expected_tables)}; "
                    f"found {sorted(existing_tables)}"
                )

            lock_tables = sql.SQL(", ").join(
                sql.Identifier(schema_name, table_name)
                for table_name in sorted(expected_tables)
            )
            cursor.execute(
                sql.SQL(
                    "LOCK TABLE {} IN SHARE ROW EXCLUSIVE MODE NOWAIT"
                ).format(lock_tables)
            )

            for target_table, columns in TABLE_COLUMNS.items():
                if target_table == "store_holiday_mapping":
                    cursor.execute(
                        """
                        CREATE TEMPORARY TABLE stage_store_holiday_mapping (
                            source_file_sha256 CHAR(64) NOT NULL,
                            source_row_number BIGINT NOT NULL,
                            store_nbr INTEGER NOT NULL
                        ) ON COMMIT DROP
                        """
                    )
                else:
                    stage_name = f"stage_{target_table}"
                    _create_stage_table(
                        cursor, stage_name, target_table, columns, schema_name
                    )

            null_marker = ""
            for frame_name, frame in frames.items():
                text_columns = frame.select_dtypes(include=["object", "string"])
                if any(
                    (frame[column].notna() & frame[column].eq("")).any()
                    for column in text_columns
                ):
                    raise DataValidationError(
                        "Empty text values cannot be distinguished from SQL NULL "
                        "by the CSV COPY format"
                    )
                if frame_name in {"train_sales", "test_sales"}:
                    stage_name = "stage_fact_sales"
                elif frame_name == "store_holiday_mapping":
                    stage_name = "stage_store_holiday_mapping"
                else:
                    stage_name = f"stage_{frame_name}"
                _copy_frame(
                    cursor,
                    stage_name,
                    frame,
                    tuple(frame.columns),
                    null_marker,
                )

            inserted_rows: dict[str, int] = {}
            target_counts: dict[str, int] = {}
            for table_name in (
                "dim_stores",
                "dim_product_family",
                "fact_oil_prices",
                "holiday_events",
                "fact_sales",
                "fact_transactions",
            ):
                stage_name = f"stage_{table_name}"
                columns = TABLE_COLUMNS[table_name]
                inserted_rows[table_name] = _insert_stage(
                    cursor, stage_name, table_name, columns, schema_name
                )

            inserted_rows["store_holiday_mapping"] = _insert_holiday_mappings(
                cursor, schema_name
            )

            for table_name in (
                "dim_stores",
                "dim_product_family",
                "fact_oil_prices",
                "holiday_events",
                "fact_sales",
                "fact_transactions",
            ):
                target_counts[table_name] = _assert_stage_matches_target(
                    cursor,
                    f"stage_{table_name}",
                    table_name,
                    TABLE_COLUMNS[table_name],
                    TABLE_KEYS[table_name],
                    schema_name,
                )
            _assert_split_counts(
                cursor,
                len(datasets["train"]),
                len(datasets["test"]),
                schema_name,
            )
            mapping_count = _assert_holiday_mappings_match(cursor, schema_name)

            current_hashes = {
                name: _sha256_file(data_dir / filename)
                for name, filename in DATASET_FILES.items()
            }
            if current_hashes != source_hashes:
                raise DataValidationError(
                    "A raw CSV changed during import; the database transaction "
                    "will be rolled back"
                )

            target_counts["store_holiday_mapping"] = mapping_count
            cursor.execute("SELECT COUNT(*) FROM stage_fact_sales WHERE dataset_split = 'train'")
            staged_train_count = cursor.fetchone()[0]
            cursor.execute("SELECT COUNT(*) FROM stage_fact_sales WHERE dataset_split = 'test'")
            staged_test_count = cursor.fetchone()[0]
            if (
                staged_train_count != len(datasets["train"])
                or staged_test_count != len(datasets["test"])
            ):
                raise PostgresIngestionError(
                    "Staged train/test row counts do not match their source CSVs"
                )

        connection.commit()
    except Exception:
        connection.rollback()
        LOGGER.exception(
            "CSV import failed for database %s; the transaction was rolled back",
            database_name or "<unresolved>",
        )
        raise

    source_row_counts = {
        name: len(frame) for name, frame in datasets.items()
    }
    report = ImportReport(
        source_row_counts=source_row_counts,
        target_row_counts=target_counts,
        inserted_row_counts=inserted_rows,
        source_sha256=source_hashes,
        holiday_store_mapping_rows=mapping_count,
    )
    LOGGER.info(
        "Committed CSV import to %s; target row counts: %s",
        database_name,
        report.target_row_counts,
    )
    return report


def import_csv_datasets(
    data_dir: str | Path,
    connection: PsycopgConnection,
    *,
    schema_name: str = SCHEMA,
    allow_live_version_import: bool = False,
) -> ImportReport:
    """Load and validate all six CSVs, then atomically import them into a project schema.

    Existing rows are never overwritten or deleted. ``schema_name`` may be the
    original v2 schema or a generated upload-version schema. Live imports into
    generated version schemas require explicit caller authorization.

    The caller owns the connection. It must be idle; this function commits on
    success and rolls back on any error.
    """
    if connection.closed:
        raise PostgresIngestionError("The supplied PostgreSQL connection is closed")
    if connection.get_transaction_status() != TRANSACTION_STATUS_IDLE:
        raise PostgresIngestionError(
            "CSV import requires an idle connection so it can own its transaction"
        )
    if schema_name != SCHEMA and re.fullmatch(
        r"promocast_upload_[0-9a-f]{32}", schema_name
    ) is None:
        raise PostgresIngestionError("The target PostgreSQL schema name is not allowed.")
    if allow_live_version_import and schema_name == SCHEMA:
        raise PostgresIngestionError(
            "Live version-import authorization is only valid for a generated upload schema."
        )
    source_dir = Path(data_dir)
    source_hashes = {
        name: _sha256_file(source_dir / filename)
        for name, filename in DATASET_FILES.items()
    }
    datasets = load_raw_datasets(source_dir)
    _validate_database_constraints(datasets)
    if {
        name: _sha256_file(source_dir / filename)
        for name, filename in DATASET_FILES.items()
    } != source_hashes:
        raise DataValidationError(
            "A raw CSV changed while the source files were being loaded"
        )
    frames = _source_frames(datasets, source_hashes)
    return _persist_frames(
        frames,
        datasets,
        source_dir,
        source_hashes,
        connection,
        schema_name,
        allow_live_version_import,
    )


def import_csvs_from_environment(
    data_dir: str | Path,
    *,
    schema_name: str = SCHEMA,
    allow_live_version_import: bool = False,
) -> ImportReport:
    """Connect using PROMOCAST_DATABASE_URL and import all six source CSVs."""
    with open_write_connection() as connection:
        return import_csv_datasets(
            data_dir,
            connection,
            schema_name=schema_name,
            allow_live_version_import=allow_live_version_import,
        )
