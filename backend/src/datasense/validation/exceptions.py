"""Structured validation exceptions and stable error codes for SQL safety (Phase 2.2)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from datasense.analytics.exceptions import AnalyticsError


class SQLValidationErrorCode(StrEnum):
    """Stable machine-readable error codes for SQL validation failures."""

    EMPTY_SQL = "EMPTY_SQL"
    SQL_TOO_LONG = "SQL_TOO_LONG"
    SQL_PARSE_ERROR = "SQL_PARSE_ERROR"
    MULTIPLE_STATEMENTS = "MULTIPLE_STATEMENTS"
    UNSUPPORTED_STATEMENT = "UNSUPPORTED_STATEMENT"
    UNSUPPORTED_SQL_CONSTRUCT = "UNSUPPORTED_SQL_CONSTRUCT"
    UNAUTHORIZED_TABLE = "UNAUTHORIZED_TABLE"
    UNAUTHORIZED_COLUMN = "UNAUTHORIZED_COLUMN"
    UNSUPPORTED_FUNCTION = "UNSUPPORTED_FUNCTION"
    COMPLEXITY_LIMIT_EXCEEDED = "COMPLEXITY_LIMIT_EXCEEDED"
    SQL_LIMIT_EXCEEDED = "SQL_LIMIT_EXCEEDED"
    TYPE_MISMATCH = "TYPE_MISMATCH"
    PRECISION_POLICY_VIOLATION = "PRECISION_POLICY_VIOLATION"
    ALIAS_COLLISION = "ALIAS_COLLISION"
    INVALID_ALIAS = "INVALID_ALIAS"


class SQLValidationError(AnalyticsError):
    """Raised when candidate SQL violates syntax, schema, type, precision, or complexity policy."""

    def __init__(
        self,
        code: SQLValidationErrorCode,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.error_code = code
        self.code = code.value
        super().__init__(message, details=details)
