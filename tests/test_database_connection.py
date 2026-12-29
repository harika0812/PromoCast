"""Tests for safe PostgreSQL connection configuration and cleanup."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.database import (
    DatabaseConfigurationError,
    open_readonly_connection,
    open_validation_readonly_connection,
    verify_database_connection,
)
from src.database import connection as database_connection


class _FakeCursor:
    def __init__(self, database: str = "promocast") -> None:
        self.executed_query: str | None = None
        self.database = database

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def execute(self, query: str) -> None:
        self.executed_query = query

    def fetchone(self) -> tuple[str, ...]:
        if self.executed_query == "SELECT current_database()":
            return (self.database,)
        return ("promocast", "analyst", "promocast_v2", "19.0")


class _FakeConnection:
    def __init__(self, database: str = "promocast") -> None:
        self.readonly: bool | None = None
        self.autocommit: bool | None = None
        self.rolled_back = False
        self.closed = False
        self.fake_cursor = _FakeCursor(database)

    def set_session(self, *, readonly: bool, autocommit: bool) -> None:
        self.readonly = readonly
        self.autocommit = autocommit

    def cursor(self) -> _FakeCursor:
        return self.fake_cursor

    def rollback(self) -> None:
        self.rolled_back = True

    def close(self) -> None:
        self.closed = True


def test_open_readonly_connection_requires_environment_url(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("PROMOCAST_DATABASE_URL", raising=False)
    monkeypatch.setattr(database_connection, "PROJECT_ROOT", tmp_path)

    with pytest.raises(DatabaseConfigurationError, match="PROMOCAST_DATABASE_URL"):
        with open_readonly_connection():
            pytest.fail("A connection must not be opened without configuration.")


def test_database_url_loads_project_root_env_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("PROMOCAST_DATABASE_URL", raising=False)
    monkeypatch.setattr(database_connection, "PROJECT_ROOT", tmp_path)
    (tmp_path / ".env").write_text(
        "PROMOCAST_DATABASE_URL=postgresql://local-user:local-pass@localhost/promocast\n",
        encoding="utf-8",
    )

    assert database_connection._database_url() == (
        "postgresql://local-user:local-pass@localhost/promocast"
    )


def test_process_environment_takes_precedence_over_env_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(database_connection, "PROJECT_ROOT", tmp_path)
    (tmp_path / ".env").write_text(
        "PROMOCAST_DATABASE_URL=postgresql://file-value\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PROMOCAST_DATABASE_URL", "postgresql://process-value")

    assert database_connection._database_url() == "postgresql://process-value"


def test_streamlit_secret_is_used_when_no_environment_or_env_file_url_exists(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("PROMOCAST_DATABASE_URL", raising=False)
    monkeypatch.delenv("PROMOCAST_DATABASE_POOL_URL", raising=False)
    monkeypatch.setattr(database_connection, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        database_connection,
        "_streamlit_secret",
        lambda name: "postgresql://streamlit-value",
    )

    assert database_connection._database_url() == "postgresql://streamlit-value"


def test_database_url_configured_does_not_expose_or_require_connection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("PROMOCAST_DATABASE_URL", raising=False)
    monkeypatch.delenv("PROMOCAST_DATABASE_POOL_URL", raising=False)
    monkeypatch.setattr(database_connection, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(database_connection, "_streamlit_secret", lambda name: None)

    assert not database_connection.database_url_configured()


def test_database_url_prefers_pooled_url_and_write_url_uses_direct(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(database_connection, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv(
        "PROMOCAST_DATABASE_POOL_URL",
        "postgresql://pooler.example/promocast",
    )
    monkeypatch.setenv(
        "PROMOCAST_DATABASE_DIRECT_URL",
        "postgresql://direct.example/promocast",
    )

    assert database_connection._database_url().startswith("postgresql://pooler")
    assert database_connection._write_database_url().startswith(
        "postgresql://direct"
    )


def test_dataset_uploads_are_disabled_unless_explicitly_enabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(database_connection, "PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("PROMOCAST_ENABLE_UPLOADS", raising=False)
    monkeypatch.setattr(database_connection, "_streamlit_secret", lambda name: None)

    assert not database_connection.dataset_uploads_enabled()

    monkeypatch.setenv("PROMOCAST_ENABLE_UPLOADS", "true")
    assert database_connection.dataset_uploads_enabled()


def test_open_readonly_connection_uses_readonly_session_and_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_connection = _FakeConnection()
    connect_args: dict[str, Any] = {}

    def fake_connect(database_url: str, *, connect_timeout: int) -> _FakeConnection:
        connect_args["database_url"] = database_url
        connect_args["connect_timeout"] = connect_timeout
        return fake_connection

    monkeypatch.setenv(
        "PROMOCAST_DATABASE_URL",
        "postgresql://test-user:test-password@127.0.0.1:5433/promocast",
    )
    monkeypatch.setattr(database_connection.psycopg2, "connect", fake_connect)

    with open_readonly_connection() as connection:
        assert connection is fake_connection
        assert fake_connection.readonly is True
        assert fake_connection.autocommit is False

    assert connect_args["database_url"].startswith("postgresql://")
    assert connect_args["connect_timeout"] == 5
    assert fake_connection.rolled_back
    assert fake_connection.closed


def test_validation_connection_rejects_non_validation_database_before_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "PROMOCAST_TEST_DATABASE_URL",
        "postgresql://test-user:test-password@127.0.0.1:5433/promocast",
    )
    monkeypatch.setattr(
        database_connection.psycopg2,
        "connect",
        lambda *_args, **_kwargs: pytest.fail("Unsafe URL must not connect."),
    )

    with pytest.raises(DatabaseConfigurationError, match="promocast_schema_validation_"):
        with open_validation_readonly_connection():
            pytest.fail("A connection must not be opened to a non-validation database.")


def test_validation_connection_is_readonly_and_checks_actual_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_name = "promocast_schema_validation_test"
    fake_connection = _FakeConnection(database_name)
    connect_args: dict[str, Any] = {}

    def fake_connect(database_url: str, *, connect_timeout: int) -> _FakeConnection:
        connect_args["database_url"] = database_url
        connect_args["connect_timeout"] = connect_timeout
        return fake_connection

    monkeypatch.setenv(
        "PROMOCAST_TEST_DATABASE_URL",
        f"postgresql://test-user:test-password@127.0.0.1:5433/{database_name}",
    )
    monkeypatch.setattr(database_connection.psycopg2, "connect", fake_connect)

    with open_validation_readonly_connection() as connection:
        assert connection is fake_connection
        assert fake_connection.readonly is True
        assert fake_connection.autocommit is False

    assert connect_args["connect_timeout"] == 5
    assert fake_connection.rolled_back
    assert fake_connection.closed


def test_validation_connection_rejects_database_name_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_connection = _FakeConnection("promocast_schema_validation_other")
    monkeypatch.setenv(
        "PROMOCAST_TEST_DATABASE_URL",
        "postgresql://test-user:test-password@127.0.0.1:5433/"
        "promocast_schema_validation_expected",
    )
    monkeypatch.setattr(
        database_connection.psycopg2,
        "connect",
        lambda *_args, **_kwargs: fake_connection,
    )

    with pytest.raises(DatabaseConfigurationError, match="does not match"):
        with open_validation_readonly_connection():
            pytest.fail("A mismatched database must not be yielded.")

    assert fake_connection.rolled_back
    assert fake_connection.closed


def test_open_write_connection_is_write_capable_and_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_connection = _FakeConnection()
    connect_args: dict[str, Any] = {}

    def fake_connect(database_url: str, *, connect_timeout: int) -> _FakeConnection:
        connect_args["database_url"] = database_url
        connect_args["connect_timeout"] = connect_timeout
        return fake_connection

    monkeypatch.setenv("PROMOCAST_DATABASE_URL", "postgresql://test-database")
    monkeypatch.setattr(database_connection.psycopg2, "connect", fake_connect)

    with database_connection.open_write_connection() as connection:
        assert connection is fake_connection
        assert fake_connection.readonly is False
        assert fake_connection.autocommit is False

    assert connect_args["database_url"] == "postgresql://test-database"
    assert connect_args["connect_timeout"] == 5
    assert fake_connection.rolled_back
    assert fake_connection.closed


def test_verify_database_connection_returns_nonsecret_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_connection = _FakeConnection()
    connect_args: dict[str, Any] = {}

    def fake_connect(database_url: str, *, connect_timeout: int) -> _FakeConnection:
        connect_args["database_url"] = database_url
        connect_args["connect_timeout"] = connect_timeout
        return fake_connection

    monkeypatch.setenv("PROMOCAST_DATABASE_URL", "postgresql://example")
    monkeypatch.setattr(
        database_connection.psycopg2,
        "connect",
        fake_connect,
    )

    info = verify_database_connection()

    assert connect_args["database_url"] == "postgresql://example"
    assert connect_args["connect_timeout"] == 5
    assert info.database == "promocast"
    assert info.user == "analyst"
    assert info.schema == "promocast_v2"
    assert info.server_version == "19.0"
    assert "password" not in repr(info).lower()
