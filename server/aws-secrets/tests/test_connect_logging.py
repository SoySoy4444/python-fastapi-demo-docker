"""Regression tests for the clear-text logging fix in ``connect.py``.

These tests pin down the behaviour introduced by the following commits:

* ``caf5348`` - "Fix CodeQL alerts: remove clear-text credential logging,
  sanitize redirect URL" which removed ``print("Database URL:", DATABASE_URL)``
  and dropped the username from the ``wait_for_db`` connection log line.
* ``3d10205`` - "Potential fix for pull request finding 'CodeQL / Clear-text
  logging of sensitive information'" which further removed the host/port from
  the same log line.
* ``03d146e`` - "Fix remaining CodeQL alert: remove secret name from error log
  in aws-secrets connect.py" which stopped echoing the Secrets Manager secret
  name and the raw ``ClientError`` instance into stdout.

The tests exercise ``connect.py`` with heavily mocked dependencies and assert
that **none** of the sensitive values (database URL, username, password,
hostname, port, database name or Secrets Manager secret name) leak into any of
the places the application writes to: stdout, stderr, or the logging
framework.  If the fix ever regresses the assertions will fail loudly.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import sys
from typing import Iterable
from unittest import mock

import pytest
from botocore.exceptions import ClientError


CONNECT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "app",
    "connect.py",
)

# Deliberately distinctive, non-realistic values so that any accidental leak is
# easy to spot in captured output and cannot collide with incidental tokens
# (e.g. the word "postgres") that the library code legitimately emits.
FAKE_USER = "fakeuser_supersecret"
FAKE_PASSWORD = "s3cr3t_p4ssw0rd_value"
FAKE_HOST = "fake-cluster.example.internal"
FAKE_PORT = 54321
FAKE_DB = "fake_bookstore_db"
FAKE_DB_URL = (
    f"postgresql://{FAKE_USER}:{FAKE_PASSWORD}@{FAKE_HOST}:{FAKE_PORT}/{FAKE_DB}"
)
FAKE_SECRET_NAME = "unittest-fake-secret-name"

SENSITIVE_VALUES = (
    FAKE_DB_URL,
    FAKE_USER,
    FAKE_PASSWORD,
    FAKE_HOST,
    str(FAKE_PORT),
    FAKE_DB,
)


def _load_connect_module():
    """Import ``connect.py`` with its import-time side effects stubbed out.

    ``connect.py`` unconditionally talks to AWS Secrets Manager, opens a
    PostgreSQL connection and builds a SQLAlchemy engine at module load time.
    For the test we need to be able to import it in a hermetic environment, so
    every external dependency is mocked before executing the module body.
    """

    secret_value = json.dumps({"connectionstring": FAKE_DB_URL})

    mock_boto_client = mock.MagicMock()
    mock_boto_client.get_secret_value.return_value = {"SecretString": secret_value}
    mock_session_obj = mock.MagicMock()
    mock_session_obj.client.return_value = mock_boto_client

    # Drop any cached import so we get a fresh module body each time.
    sys.modules.pop("connect_under_test", None)

    spec = importlib.util.spec_from_file_location(
        "connect_under_test", CONNECT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)

    with mock.patch("boto3.session.Session", return_value=mock_session_obj), \
            mock.patch("psycopg2.connect") as mock_connect, \
            mock.patch("sqlalchemy.create_engine") as mock_create_engine:
        mock_connect.return_value = mock.MagicMock()
        mock_create_engine.return_value = mock.MagicMock()
        spec.loader.exec_module(module)

    return module


def _assert_no_sensitive_values(text: str, extras: Iterable[str] = ()) -> None:
    """Assert that ``text`` contains none of the credential-like values."""

    for value in tuple(SENSITIVE_VALUES) + tuple(extras):
        assert value not in text, (
            f"Sensitive value {value!r} leaked into output:\n---\n{text}\n---"
        )


@pytest.fixture
def connect_module():
    """Provide a freshly-loaded ``connect`` module with mocked side effects."""

    return _load_connect_module()


def test_module_import_does_not_print_database_url(capsys):
    """Importing the module must not echo the DATABASE_URL to stdout/stderr.

    Regression guard for the removed ``print("Database URL:", DATABASE_URL)``
    statement in ``connect.py``.
    """

    _load_connect_module()

    captured = capsys.readouterr()
    _assert_no_sensitive_values(captured.out)
    _assert_no_sensitive_values(captured.err)


def test_wait_for_db_success_does_not_log_secrets(
    connect_module, caplog, capsys
):
    """A successful connection attempt must not log credentials or URL parts."""

    caplog.set_level(logging.DEBUG)

    with mock.patch.object(connect_module.psycopg2, "connect") as mock_connect:
        mock_connect.return_value = mock.MagicMock()
        connect_module.wait_for_db(FAKE_DB_URL, max_retries=1, wait_time=0)

    # psycopg2 should still have been called with the real credentials - those
    # live only in memory and must never be logged.
    mock_connect.assert_called_once_with(
        dbname=FAKE_DB, user=FAKE_USER, password=FAKE_PASSWORD,
        host=FAKE_HOST, port=FAKE_PORT,
    )

    log_text = "\n".join(record.getMessage() for record in caplog.records)
    captured = capsys.readouterr()
    combined = "\n".join([log_text, captured.out, captured.err])

    _assert_no_sensitive_values(combined)


def test_wait_for_db_failure_does_not_log_secrets(
    connect_module, caplog, capsys
):
    """Retry/error paths must not log credentials or URL components either."""

    caplog.set_level(logging.DEBUG)

    # Use an exception whose message is deliberately free of sensitive values
    # so the assertion isolates code paths introduced by ``connect.py`` itself.
    failure = Exception("connection refused by peer")

    with mock.patch.object(
        connect_module.psycopg2, "connect", side_effect=failure
    ):
        connect_module.wait_for_db(FAKE_DB_URL, max_retries=2, wait_time=0)

    log_text = "\n".join(record.getMessage() for record in caplog.records)
    captured = capsys.readouterr()
    combined = "\n".join([log_text, captured.out, captured.err])

    _assert_no_sensitive_values(combined)
    # Sanity check: at least one retry warning and the final error were emitted,
    # otherwise the "no sensitive values" assertion would be trivially true.
    assert any(
        "not ready" in record.getMessage().lower()
        for record in caplog.records
    ), "expected at least one retry warning to be emitted"
    assert any(
        record.levelno >= logging.ERROR for record in caplog.records
    ), "expected a final error log when max retries is exceeded"


@pytest.mark.parametrize(
    "error_code",
    [
        "ResourceNotFoundException",
        "InvalidRequestException",
        "InvalidParameterException",
        "DecryptionFailure",
        "InternalServiceError",
    ],
)
def test_get_secret_error_paths_do_not_leak_secret_name_or_exception(
    error_code, connect_module, capsys
):
    """``get_secret`` must not echo the secret name or the raw ``ClientError``.

    Regression guard for the fix in commit ``03d146e``.
    """

    boto_detail = "internal boto error detail that must never be printed"
    error = ClientError(
        error_response={"Error": {"Code": error_code, "Message": boto_detail}},
        operation_name="GetSecretValue",
    )

    fake_client = mock.MagicMock()
    fake_client.get_secret_value.side_effect = error
    fake_session = mock.MagicMock()
    fake_session.client.return_value = fake_client

    with mock.patch.object(
        connect_module.boto3.session, "Session", return_value=fake_session
    ):
        result = connect_module.get_secret(FAKE_SECRET_NAME)

    # When an error is hit the function falls through without returning a value.
    assert result is None

    captured = capsys.readouterr()
    combined = captured.out + "\n" + captured.err

    _assert_no_sensitive_values(combined, extras=(FAKE_SECRET_NAME, boto_detail))
