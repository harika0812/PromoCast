"""PostgreSQL connection helpers for PromoCast."""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Generator

import psycopg2
from dotenv import load_dotenv
from psycopg2.extensions import connection as PsycopgConnection


DATABASE_URL_ENV = "PROMOCAST_DATABASE_URL"
TEST_DATABASE_URL_ENV = "PROMOCAST_TEST_DATABASE_URL"
VALIDATION_DATABASE_PREFIX = "promocast_schema_validation_"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DatabaseConfigurationError(RuntimeError):
    """Raised when the database connection is not configured."""


@dataclass(frozen=True)
class DatabaseInfo:
    """Non-secret details returned by the PostgreSQL connectivity check."""

    database: str
    user: str
    schema: str | None
    server_version: str


def _database_url() -> str:
    """Read the URL from the process environment, Streamlit secrets, or .env."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    database_url = os.environ.get(DATABASE_URL_ENV)
    if not database_url:
        database_url = _streamlit_database_url()
    if not database_url:
        raise DatabaseConfigurationError(
            f"{DATABASE_URL_ENV} is not set. Configure it in the environment "
            "or project-root .env file, or add it to Streamlit secrets."
        )
    return database_url


def _streamlit_database_url() -> str | None:
    """Read the PostgreSQL URL from Streamlit-hosted secrets when available."""
    import streamlit as st
    from streamlit.errors import StreamlitSecretNotFoundError

    try:
        database_url = st.secrets.get(DATABASE_URL_ENV)
    except StreamlitSecretNotFoundError:
        return None
    return str(database_url) if database_url else None


def database_url_configured() -> bool:
    """Return whether a PostgreSQL URL is available without exposing its value."""
    try:
        _database_url()
    except DatabaseConfigurationError:
        return False
    return True


def _validation_database_url() -> tuple[str, str]:
    """Read a test URL and require its database name to use the disposable prefix."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    database_url = os.environ.get(TEST_DATABASE_URL_ENV)
    if not database_url:
        raise DatabaseConfigurationError(
            f"{TEST_DATABASE_URL_ENV} is not set. Configure it in the environment "
            "or project-root .env file."
        )
    try:
        database_name = psycopg2.extensions.parse_dsn(database_url).get("dbname", "")
    except psycopg2.ProgrammingError as error:
        raise DatabaseConfigurationError(
            f"{TEST_DATABASE_URL_ENV} is not a valid PostgreSQL connection URL."
        ) from error
    if not database_name.startswith(VALIDATION_DATABASE_PREFIX):
        raise DatabaseConfigurationError(
            f"{TEST_DATABASE_URL_ENV} must target a database named "
            f"{VALIDATION_DATABASE_PREFIX}*."
        )
    return database_url, database_name


@contextmanager
def open_readonly_connection() -> Generator[PsycopgConnection, None, None]:
    """Open a read-only PostgreSQL connection and always roll back/close it."""
    connection = psycopg2.connect(_database_url(), connect_timeout=5)
    try:
        connection.set_session(readonly=True, autocommit=False)
        yield connection
    finally:
        try:
            connection.rollback()
        finally:
            connection.close()


@contextmanager
def open_validation_readonly_connection() -> Generator[PsycopgConnection, None, None]:
    """Open a read-only connection only to a named disposable validation database."""
    database_url, expected_database = _validation_database_url()
    connection = psycopg2.connect(database_url, connect_timeout=5)
    try:
        connection.set_session(readonly=True, autocommit=False)
        with connection.cursor() as cursor:
            cursor.execute("SELECT current_database()")
            row = cursor.fetchone()
        if row is None or row[0] != expected_database:
            raise DatabaseConfigurationError(
                "Connected database does not match the validation database URL."
            )
        yield connection
    finally:
        try:
            connection.rollback()
        finally:
            connection.close()


@contextmanager
def open_write_connection() -> Generator[PsycopgConnection, None, None]:
    """Open a write-capable connection; callers must commit their transaction."""
    connection = psycopg2.connect(_database_url(), connect_timeout=5)
    try:
        connection.set_session(readonly=False, autocommit=False)
        yield connection
    finally:
        try:
            connection.rollback()
        finally:
            connection.close()


def verify_database_connection() -> DatabaseInfo:
    """Verify connectivity and return database metadata without exposing secrets."""
    with open_readonly_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT current_database(),
                       current_user,
                       current_schema(),
                       current_setting('server_version')
                """
            )
            row = cursor.fetchone()
    if row is None:
        raise RuntimeError("PostgreSQL returned no connection metadata.")
    return DatabaseInfo(
        database=row[0],
        user=row[1],
        schema=row[2],
        server_version=row[3],
    )
