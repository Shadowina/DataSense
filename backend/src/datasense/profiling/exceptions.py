"""Explicit, stable exception hierarchy for CSV validation and profiling."""

from __future__ import annotations

from typing import Any


class ProfilingError(Exception):
    """Base error raised for deterministic CSV validation and profiling failures."""

    code: str = "PROFILING_ERROR"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details or {}


class InvalidCSVError(ProfilingError):
    """Raised when the provided CSV source is invalid, unreadable, or not a CSV file."""

    code = "INVALID_CSV"


class EmptyDatasetError(ProfilingError):
    """Raised when a CSV input has no content, no header, or disallowed empty records."""

    code = "EMPTY_DATASET"


class FileSizeLimitExceededError(ProfilingError):
    """Raised when a CSV input exceeds the configured maximum byte size."""

    code = "FILE_TOO_LARGE"


class RowLimitExceededError(ProfilingError):
    """Raised when a CSV dataset exceeds the configured maximum row count."""

    code = "ROW_LIMIT_EXCEEDED"


class ColumnLimitExceededError(ProfilingError):
    """Raised when a CSV dataset exceeds the configured maximum column count."""

    code = "COLUMN_LIMIT_EXCEEDED"


class UnsupportedEncodingError(ProfilingError):
    """Raised when a CSV input cannot be decoded using any allowed text encoding."""

    code = "UNSUPPORTED_ENCODING"


class MalformedCSVError(ProfilingError):
    """Raised when CSV syntax, quoting, headers, or row structure is malformed."""

    code = "MALFORMED_CSV"
