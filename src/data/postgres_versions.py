"""Validated, immutable PostgreSQL snapshots for uploaded retail datasets."""

from __future__ import annotations

import logging
import re
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import psycopg2
from psycopg2 import sql
from psycopg2.extras import Json
from psycopg2.extensions import connection as PsycopgConnection

from src.data.ingestion import DATASET_FILES, load_raw_datasets
from src.data.postgres_ingestion import (
    LIVE_DATABASE_NAME,
    SCHEMA,
    TABLE_COLUMNS,
    ImportReport,
    _validate_database_constraints,
    import_csv_datasets,
)
from src.database.connection import open_readonly_connection, open_write_connection


LOGGER = logging.getLogger(__name__)
REGISTRY_SCHEMA = "promocast_registry"
REGISTRY_TABLE = "dataset_versions"
BASELINE_VERSION_ID = "initial"
BASELINE_LABEL = "Initial project dataset"
UPLOAD_SCHEMA_PATTERN = re.compile(r"promocast_upload_[0-9a-f]{32}\Z")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DatasetVersionError(ValueError):
    """Raised when an uploaded snapshot or saved version is invalid."""


@dataclass(frozen=True)
class DatasetVersion:
    """A selectable, immutable dataset snapshot."""

    version_id: str
    schema_name: str
    display_name: str
    created_at: datetime | None
    train_rows: int | None = None
    test_rows: int | None = None

    @property
    def display_label(self) -> str:
        if self.train_rows is None or self.test_rows is None:
            return self.display_name
        total_rows = self.train_rows + self.test_rows
        return (
            f"{self.display_name} [{self.version_id[:8]}] "
            f"({total_rows:,} sales rows)"
        )


@dataclass(frozen=True)
class VersionedImportReport:
    """The saved version identity and the validated CSV import report."""

    version: DatasetVersion
    import_report: ImportReport


def _registry_exists(connection: PsycopgConnection) -> bool:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT 1
            FROM information_schema.tables
            WHERE table_schema = %s AND table_name = %s
            """,
            (REGISTRY_SCHEMA, REGISTRY_TABLE),
        )
        return cursor.fetchone() is not None


def _validate_schema_name(schema_name: str) -> None:
    if schema_name != SCHEMA and UPLOAD_SCHEMA_PATTERN.fullmatch(schema_name) is None:
        raise DatasetVersionError("The saved dataset points to an invalid schema.")


def resolve_dataset_schema(
    connection: PsycopgConnection,
    version_id: str | None,
) -> str:
    """Resolve a saved version ID to an allow-listed schema name."""
    selected_version = (
        BASELINE_VERSION_ID if version_id is None else version_id
    )
    if not _registry_exists(connection):
        if selected_version == BASELINE_VERSION_ID:
            return SCHEMA
        raise DatasetVersionError("The requested saved dataset version was not found.")

    with connection.cursor() as cursor:
        cursor.execute(
            sql.SQL(
                "SELECT schema_name, status FROM {}.{} WHERE version_id = %s"
            ).format(
                sql.Identifier(REGISTRY_SCHEMA),
                sql.Identifier(REGISTRY_TABLE),
            ),
            (selected_version,),
        )
        row = cursor.fetchone()
    if row is None or row[1] != "ready":
        raise DatasetVersionError("The requested saved dataset version is unavailable.")
    schema_name = str(row[0])
    _validate_schema_name(schema_name)
    return schema_name


def list_postgres_dataset_versions() -> list[DatasetVersion]:
    """List ready snapshots; expose the original schema before first upload."""
    with open_readonly_connection() as connection:
        if not _registry_exists(connection):
            return [
                DatasetVersion(
                    version_id=BASELINE_VERSION_ID,
                    schema_name=SCHEMA,
                    display_name=BASELINE_LABEL,
                    created_at=None,
                )
            ]
        with connection.cursor() as cursor:
            cursor.execute(
                sql.SQL(
                    """
                    SELECT version_id, schema_name, display_name, created_at,
                           train_rows, test_rows
                    FROM {}.{}
                    WHERE status = 'ready'
                    ORDER BY (version_id = %s) ASC, created_at DESC
                    """
                ).format(
                    sql.Identifier(REGISTRY_SCHEMA),
                    sql.Identifier(REGISTRY_TABLE),
                ),
                (BASELINE_VERSION_ID,),
            )
            rows = cursor.fetchall()

    versions = [
        DatasetVersion(
            version_id=row[0],
            schema_name=row[1],
            display_name=row[2],
            created_at=row[3],
            train_rows=row[4],
            test_rows=row[5],
        )
        for row in rows
    ]
    if not any(version.version_id == BASELINE_VERSION_ID for version in versions):
        versions.append(
            DatasetVersion(
                version_id=BASELINE_VERSION_ID,
                schema_name=SCHEMA,
                display_name=BASELINE_LABEL,
                created_at=None,
            )
        )
    for version in versions:
        _validate_schema_name(version.schema_name)
    return versions


def _ensure_version_registry(connection: PsycopgConnection) -> None:
    """Create the registry and register the already-imported v2 snapshot."""
    expected_tables = set(TABLE_COLUMNS)
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = %s AND table_type = 'BASE TABLE'
            """,
            (SCHEMA,),
        )
        if {row[0] for row in cursor.fetchall()} != expected_tables:
            raise DatasetVersionError(
                "The initial project dataset is incomplete; no version was saved."
            )

        cursor.execute(
            sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(
                sql.Identifier(REGISTRY_SCHEMA)
            )
        )
        cursor.execute(
            sql.SQL(
                """
                CREATE TABLE IF NOT EXISTS {}.{} (
                    version_id TEXT PRIMARY KEY,
                    schema_name TEXT NOT NULL UNIQUE,
                    display_name TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
                    status TEXT NOT NULL CHECK (status IN ('ready')),
                    train_rows BIGINT,
                    test_rows BIGINT,
                    table_rows JSONB NOT NULL,
                    source_hashes JSONB NOT NULL
                )
                """
            ).format(
                sql.Identifier(REGISTRY_SCHEMA),
                sql.Identifier(REGISTRY_TABLE),
            )
        )
        cursor.execute(
            sql.SQL(
                """
                INSERT INTO {}.{} (
                    version_id, schema_name, display_name, created_at, status,
                    train_rows, test_rows, table_rows, source_hashes
                )
                SELECT %s, %s, %s, 'epoch'::timestamptz, 'ready',
                       split_counts.train_rows, split_counts.test_rows,
                       %s::jsonb, '{}'::jsonb
                FROM (
                    SELECT
                        COUNT(*) FILTER (WHERE dataset_split = 'train') AS train_rows,
                        COUNT(*) FILTER (WHERE dataset_split = 'test') AS test_rows
                    FROM {}.fact_sales
                ) AS split_counts
                ON CONFLICT (version_id) DO NOTHING
                """
            ).format(
                sql.Identifier(REGISTRY_SCHEMA),
                sql.Identifier(REGISTRY_TABLE),
                sql.Identifier(SCHEMA),
            ),
            (
                BASELINE_VERSION_ID,
                SCHEMA,
                BASELINE_LABEL,
                Json({}),
            ),
        )
        cursor.execute(
            sql.SQL("SELECT schema_name FROM {}.{} WHERE version_id = %s").format(
                sql.Identifier(REGISTRY_SCHEMA),
                sql.Identifier(REGISTRY_TABLE),
            ),
            (BASELINE_VERSION_ID,),
        )
        row = cursor.fetchone()
        if row is None or row[0] != SCHEMA:
            raise DatasetVersionError(
                "The initial dataset version is already registered incorrectly."
            )
    connection.commit()


def _create_version_schema(
    connection: PsycopgConnection,
    schema_name: str,
) -> None:
    _validate_schema_name(schema_name)
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT 1 FROM information_schema.schemata WHERE schema_name = %s",
            (schema_name,),
        )
        if cursor.fetchone() is not None:
            raise DatasetVersionError("The generated dataset version already exists.")
        schema_sql = (PROJECT_ROOT / "sql" / "schema.sql").read_text(
            encoding="utf-8"
        )
        quoted_schema = sql.Identifier(schema_name).as_string(connection)
        cursor.execute(schema_sql.replace(SCHEMA, quoted_schema))
    connection.commit()


def _drop_generated_schema(
    connection: PsycopgConnection,
    schema_name: str,
) -> None:
    if UPLOAD_SCHEMA_PATTERN.fullmatch(schema_name) is None:
        raise DatasetVersionError("Refusing to remove a non-upload schema.")
    connection.rollback()
    with connection.cursor() as cursor:
        cursor.execute(
            sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                sql.Identifier(schema_name)
            )
        )
    connection.commit()


def save_uploaded_dataset_version(
    uploaded_files: Sequence[tuple[str, bytes]],
) -> VersionedImportReport:
    """Validate six uploaded CSVs and persist them as a new immutable version."""
    expected_names = set(DATASET_FILES.values())
    names = [name for name, _ in uploaded_files]
    if any(Path(name).name != name for name in names):
        raise DatasetVersionError("Uploaded filenames must not contain folder paths.")
    if len(names) != len(set(names)):
        raise DatasetVersionError("Each required CSV may be uploaded only once.")
    unexpected_names = sorted(set(names) - expected_names)
    missing_names = sorted(expected_names - set(names))
    if unexpected_names or missing_names:
        details = []
        if missing_names:
            details.append(f"missing: {', '.join(missing_names)}")
        if unexpected_names:
            details.append(f"unexpected: {', '.join(unexpected_names)}")
        raise DatasetVersionError("Upload all six expected CSV files (" + "; ".join(details) + ").")

    version_id = str(uuid.uuid4())
    schema_name = f"promocast_upload_{version_id.replace('-', '')}"
    _validate_schema_name(schema_name)
    display_name = (
        "Upload " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    )

    with tempfile.TemporaryDirectory(prefix="promocast-upload-") as temp_dir:
        data_dir = Path(temp_dir)
        for filename, contents in uploaded_files:
            with (data_dir / filename).open("wb") as target:
                target.write(contents)

        datasets = load_raw_datasets(data_dir)
        _validate_database_constraints(datasets)

        with open_write_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT current_database()")
                if cursor.fetchone()[0] != LIVE_DATABASE_NAME:
                    raise DatasetVersionError(
                        f"Uploaded versions can only be saved to "
                        f"{LIVE_DATABASE_NAME!r}."
                    )
            _ensure_version_registry(connection)
            _create_version_schema(connection, schema_name)
            try:
                report = import_csv_datasets(
                    data_dir,
                    connection,
                    schema_name=schema_name,
                    allow_live_version_import=True,
                )
                with connection.cursor() as cursor:
                    cursor.execute(
                        sql.SQL(
                            """
                            INSERT INTO {}.{} (
                                version_id, schema_name, display_name, status,
                                train_rows, test_rows, table_rows, source_hashes
                            )
                            VALUES (%s, %s, %s, 'ready', %s, %s, %s, %s)
                            """
                        ).format(
                            sql.Identifier(REGISTRY_SCHEMA),
                            sql.Identifier(REGISTRY_TABLE),
                        ),
                        (
                            version_id,
                            schema_name,
                            display_name,
                            report.source_row_counts["train"],
                            report.source_row_counts["test"],
                            Json(report.target_row_counts),
                            Json(report.source_sha256),
                        ),
                    )
                connection.commit()
            except Exception:
                try:
                    _drop_generated_schema(connection, schema_name)
                except psycopg2.Error:
                    LOGGER.exception(
                        "Could not remove failed uploaded dataset schema %s",
                        schema_name,
                    )
                raise

    version = DatasetVersion(
        version_id=version_id,
        schema_name=schema_name,
        display_name=display_name,
        created_at=datetime.now(timezone.utc),
        train_rows=report.source_row_counts["train"],
        test_rows=report.source_row_counts["test"],
    )
    return VersionedImportReport(version=version, import_report=report)
