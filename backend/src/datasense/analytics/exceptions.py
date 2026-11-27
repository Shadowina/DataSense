"""Explicit exception hierarchy for the deterministic analytical execution engine."""

from __future__ import annotations

from typing import Any


class AnalyticsError(Exception):
    """Base error for analytical dataset registration, session control, and query execution."""

    code: str = "ANALYTICS_ERROR"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details or {}


class DatasetRegistrationError(AnalyticsError):
    """Raised when a validated dataset cannot be safely registered or verified in DuckDB."""

    code = "DATASET_REGISTRATION_ERROR"


class SessionClosedError(AnalyticsError):
    """Raised when an operation is attempted on a closed AnalyticalSession."""

    code = "SESSION_CLOSED"


class QueryExecutionError(AnalyticsError):
    """Raised when DuckDB query execution fails."""

    code = "QUERY_EXECUTION_ERROR"


class QueryTimeoutError(AnalyticsError):
    """Raised when a query is interrupted after exceeding the configured timeout."""

    code = "QUERY_TIMEOUT"


class ResultLimitExceededError(AnalyticsError):
    """Raised when query output exceeds configured column count or serialized byte limits."""

    code = "RESULT_LIMIT_EXCEEDED"


class UnsupportedOperationError(AnalyticsError):
    """Raised when an analytical operation, filter, or column type is not supported."""

    code = "UNSUPPORTED_OPERATION"
