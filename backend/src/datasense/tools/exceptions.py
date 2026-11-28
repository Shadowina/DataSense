"""Controlled, sanitized exception hierarchy and error mapping for datasense.tools (Phase 2.4.2).

Design guarantees:
- Zero CrewAI imports. Translation from `ToolErrorCode` / `ToolErrorResult` to CrewAI
  `ToolFailure` belongs strictly to later adapter milestones (Phases 2.4.3–2.4.4).
- Public error messages are fixed canonical strings keyed by allowlisted `ToolErrorCode`.
  Arbitrary exception messages, paths, SQL literals, dataset values, credentials, and
  unexpected exception details are NEVER copied into public errors.
- Process-control exceptions (`KeyboardInterrupt`, `SystemExit`) are never caught or
  converted into tool errors.
- DataSense does not claim control over arbitrary third-party internal logging, traceback
  locals, or malicious in-process inspection.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from datasense.analytics.exceptions import (
    AnalyticsError,
    DatasetRegistrationError,
    QueryExecutionError,
    QueryTimeoutError,
    ResultLimitExceededError,
    SessionClosedError,
    UnsupportedOperationError,
)
from datasense.validation.exceptions import SQLValidationError, SQLValidationErrorCode


class ToolErrorCode(StrEnum):
    """Allowlisted, framework-neutral error codes for deterministic tool execution."""

    INVALID_TOOL_INPUT = "INVALID_TOOL_INPUT"
    UNKNOWN_TOOL = "UNKNOWN_TOOL"
    CONTEXT_RELEASED = "CONTEXT_RELEASED"
    SESSION_CLOSED = "SESSION_CLOSED"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    PER_TOOL_BUDGET_EXCEEDED = "PER_TOOL_BUDGET_EXCEEDED"
    DUPLICATE_CALL_LIMIT = "DUPLICATE_CALL_LIMIT"
    TIME_BUDGET_EXCEEDED = "TIME_BUDGET_EXCEEDED"
    EVIDENCE_STORE_LIMIT_EXCEEDED = "EVIDENCE_STORE_LIMIT_EXCEEDED"
    EVIDENCE_INTEGRITY_ERROR = "EVIDENCE_INTEGRITY_ERROR"
    PAYLOAD_BUDGET_EXCEEDED = "PAYLOAD_BUDGET_EXCEEDED"
    UNSUPPORTED_OPERATION = "UNSUPPORTED_OPERATION"
    QUERY_TIMEOUT = "QUERY_TIMEOUT"
    RESULT_LIMIT_EXCEEDED = "RESULT_LIMIT_EXCEEDED"
    QUERY_EXECUTION_ERROR = "QUERY_EXECUTION_ERROR"
    DATASET_REGISTRATION_ERROR = "DATASET_REGISTRATION_ERROR"
    SQL_VALIDATION_ERROR = "SQL_VALIDATION_ERROR"
    INTERNAL_TOOL_ERROR = "INTERNAL_TOOL_ERROR"


# Fixed canonical public messages and retryability policy keyed strictly by ToolErrorCode.
_CANONICAL_ERROR_POLICY: dict[ToolErrorCode, tuple[str, bool]] = {
    ToolErrorCode.INVALID_TOOL_INPUT: (
        "Tool arguments failed strict validation.",
        True,
    ),
    ToolErrorCode.UNKNOWN_TOOL: (
        "Requested analytical tool is not enabled or does not exist.",
        False,
    ),
    ToolErrorCode.CONTEXT_RELEASED: (
        "Analytical tool context has been released and cannot execute operations.",
        False,
    ),
    ToolErrorCode.SESSION_CLOSED: (
        "Analytical session is closed and cannot execute operations.",
        False,
    ),
    ToolErrorCode.BUDGET_EXCEEDED: (
        "Shared analytical tool execution budget has been exhausted.",
        False,
    ),
    ToolErrorCode.PER_TOOL_BUDGET_EXCEEDED: (
        "Per-tool execution limit has been reached for this run.",
        False,
    ),
    ToolErrorCode.DUPLICATE_CALL_LIMIT: (
        "Duplicate identical analytical tool request limit has been reached.",
        False,
    ),
    ToolErrorCode.TIME_BUDGET_EXCEEDED: (
        "Cooperative analytical tool wall-clock time budget has been exceeded.",
        False,
    ),
    ToolErrorCode.EVIDENCE_STORE_LIMIT_EXCEEDED: (
        "Authoritative evidence store capacity limit has been reached.",
        False,
    ),
    ToolErrorCode.EVIDENCE_INTEGRITY_ERROR: (
        "Analytical evidence failed dataset identity or integrity verification.",
        False,
    ),
    ToolErrorCode.PAYLOAD_BUDGET_EXCEEDED: (
        "Mandatory tool result metadata exceeded the configured payload byte budget.",
        False,
    ),
    ToolErrorCode.UNSUPPORTED_OPERATION: (
        "Requested analytical operation, column, filter, or precision policy is not supported.",
        True,
    ),
    ToolErrorCode.QUERY_TIMEOUT: (
        "Analytical query exceeded the configured execution timeout.",
        True,
    ),
    ToolErrorCode.RESULT_LIMIT_EXCEEDED: (
        "Analytical query result exceeded configured column or serialized byte limits.",
        True,
    ),
    ToolErrorCode.QUERY_EXECUTION_ERROR: (
        "Analytical query execution failed safely.",
        False,
    ),
    ToolErrorCode.DATASET_REGISTRATION_ERROR: (
        "Analytical dataset registration state is invalid.",
        False,
    ),
    ToolErrorCode.SQL_VALIDATION_ERROR: (
        "Candidate SQL failed read-only safety or schema validation.",
        True,
    ),
    ToolErrorCode.INTERNAL_TOOL_ERROR: (
        "Analytical tool execution failed safely due to an unexpected internal error.",
        False,
    ),
}


class ToolCoreError(Exception):
    """Base controlled exception for caller/setup errors in datasense.tools."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "TOOL_CORE_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        self.code = code
        self.message = message
        self.details: dict[str, Any] = dict(details) if details is not None else {}
        super().__init__(message)


class ToolConfigurationError(ToolCoreError):
    """Raised when ToolExecutionConfig or context binding configuration is invalid."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="TOOL_CONFIGURATION_ERROR", details=details)


class ToolSessionError(ToolCoreError):
    """Raised when an AnalyticalToolContext is given an invalid or closed session."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="TOOL_SESSION_ERROR", details=details)


class ToolBudgetExceededError(ToolCoreError):
    """Internal controlled signal for budget or duplicate admission rejection."""

    def __init__(self, error_code: ToolErrorCode) -> None:
        message, _ = get_canonical_error_policy(error_code)
        self.error_code = error_code
        super().__init__(message, code=error_code.value)


class ToolEvidenceStoreLimitError(ToolCoreError):
    """Internal controlled signal when authoritative evidence cannot be retained."""

    def __init__(
        self,
        error_code: ToolErrorCode = ToolErrorCode.EVIDENCE_STORE_LIMIT_EXCEEDED,
    ) -> None:
        message, _ = get_canonical_error_policy(error_code)
        self.error_code = error_code
        super().__init__(message, code=error_code.value)


class ToolPayloadLimitError(ToolCoreError):
    """Internal controlled signal when mandatory envelope metadata exceeds byte budget."""

    def __init__(self) -> None:
        message, _ = get_canonical_error_policy(ToolErrorCode.PAYLOAD_BUDGET_EXCEEDED)
        self.error_code = ToolErrorCode.PAYLOAD_BUDGET_EXCEEDED
        super().__init__(message, code=ToolErrorCode.PAYLOAD_BUDGET_EXCEEDED.value)


def get_canonical_error_policy(error_code: ToolErrorCode) -> tuple[str, bool]:
    """Return the fixed (message, retryable) pair for an allowlisted ToolErrorCode."""
    return _CANONICAL_ERROR_POLICY[error_code]


def classify_analytical_exception(exc: Exception) -> ToolErrorCode:
    """Map an analytical or tool exception strictly by type to an allowlisted ToolErrorCode.

    Never reads or propagates arbitrary exception text, details, or chained causes.
    """
    if isinstance(exc, ToolBudgetExceededError):
        return exc.error_code
    if isinstance(exc, ToolEvidenceStoreLimitError):
        return exc.error_code
    if isinstance(exc, ToolPayloadLimitError):
        return exc.error_code
    if isinstance(exc, SessionClosedError):
        return ToolErrorCode.SESSION_CLOSED
    if isinstance(exc, SQLValidationError):
        if isinstance(exc.error_code, SQLValidationErrorCode):
            return ToolErrorCode.SQL_VALIDATION_ERROR
        return ToolErrorCode.SQL_VALIDATION_ERROR
    if isinstance(exc, UnsupportedOperationError):
        return ToolErrorCode.UNSUPPORTED_OPERATION
    if isinstance(exc, QueryTimeoutError):
        return ToolErrorCode.QUERY_TIMEOUT
    if isinstance(exc, ResultLimitExceededError):
        return ToolErrorCode.RESULT_LIMIT_EXCEEDED
    if isinstance(exc, QueryExecutionError):
        return ToolErrorCode.QUERY_EXECUTION_ERROR
    if isinstance(exc, DatasetRegistrationError):
        return ToolErrorCode.DATASET_REGISTRATION_ERROR
    if isinstance(exc, AnalyticsError):
        return ToolErrorCode.QUERY_EXECUTION_ERROR
    return ToolErrorCode.INTERNAL_TOOL_ERROR
