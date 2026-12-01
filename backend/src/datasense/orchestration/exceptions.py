"""Controlled, sanitized exception hierarchy for DataSense orchestration (Phase 2.3.3).

All orchestration exceptions follow Phase 2.3.2 sanitization guarantees:
- Public messages and `details` must NEVER contain API keys, raw provider exceptions,
  raw prompts, raw model responses, or sensitive input values.
- Call sites capture only sanitized diagnostic metadata inside `except` blocks and raise
  orchestration exceptions outside those blocks so `__cause__` and `__context__` stay `None`.
"""

from __future__ import annotations

from typing import Any

from datasense.llm.exceptions import LLMProviderError, LLMTimeoutError


class OrchestrationError(Exception):
    """Base exception for DataSense orchestration failures."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "ORCHESTRATION_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        self.code = code
        self.message = message
        self.details: dict[str, Any] = dict(details) if details is not None else {}
        super().__init__(message)


class OrchestrationInputError(OrchestrationError):
    """Raised when orchestration input metadata or caller arguments are invalid."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="ORCHESTRATION_INPUT_ERROR", details=details)


class OrchestrationOutputError(OrchestrationError):
    """Raised when structured model output is missing, malformed, or fails validation."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "ORCHESTRATION_OUTPUT_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class OrchestrationVerificationError(OrchestrationOutputError):
    """Raised when candidate findings fail deterministic verification against evidence."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            code="ORCHESTRATION_VERIFICATION_ERROR",
            details=details,
        )


class OrchestrationPlanningError(OrchestrationOutputError):
    """Raised when a candidate investigation plan fails deterministic plan validation."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            code="ORCHESTRATION_PLANNING_ERROR",
            details=details,
        )


class OrchestrationExecutionError(OrchestrationError):
    """Raised when crew or provider execution fails with a generic/obscured error."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "ORCHESTRATION_EXECUTION_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class OrchestrationIntegrityError(OrchestrationExecutionError):
    """Raised when native tool-calling or execution-path integrity invariants are violated."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            code="ORCHESTRATION_INTEGRITY_ERROR",
            details=details,
        )


class OrchestrationStateError(OrchestrationExecutionError):
    """Raised when workflow state initialization, transition, or terminal invariants fail."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="ORCHESTRATION_STATE_ERROR", details=details)


class OrchestrationProviderError(OrchestrationExecutionError, LLMProviderError):
    """Raised when the underlying LLM provider returns an execution error."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "ORCHESTRATION_PROVIDER_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        self.code = code
        self.message = message
        self.details = dict(details) if details is not None else {}
        Exception.__init__(self, message)


class OrchestrationBudgetExceededError(OrchestrationProviderError):
    """Raised when an investigation exhausts its provider SDK request budget."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            code="ORCHESTRATION_BUDGET_EXCEEDED_ERROR",
            details=details,
        )


class OrchestrationContextOverflowError(OrchestrationProviderError):
    """Raised fail-fast when provider prompt size exceeds model context window capacity."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            code="ORCHESTRATION_CONTEXT_OVERFLOW_ERROR",
            details=details,
        )


class OrchestrationTimeoutError(OrchestrationExecutionError, LLMTimeoutError):
    """Raised when an LLM provider request times out during orchestration."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        self.code = "ORCHESTRATION_TIMEOUT_ERROR"
        self.message = message
        self.details = dict(details) if details is not None else {}
        Exception.__init__(self, message)


class OrchestrationAuthenticationError(OrchestrationProviderError):
    """Raised when the LLM provider rejects authentication credentials."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            code="ORCHESTRATION_AUTHENTICATION_ERROR",
            details=details,
        )


class OrchestrationRateLimitError(OrchestrationProviderError):
    """Raised when the LLM provider enforces rate limiting (HTTP 429 / RESOURCE_EXHAUSTED)."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            code="ORCHESTRATION_RATE_LIMIT_ERROR",
            details=details,
        )
