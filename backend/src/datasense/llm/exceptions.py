"""Controlled, sanitized exception hierarchy for DataSense LLM integration (Phase 2.3.2)."""

from __future__ import annotations

from typing import Any


class LLMError(Exception):
    """Base exception for DataSense LLM configuration, initialization, and provider failures.

    Error messages and structured details must never contain API keys, raw sensitive
    environment values, or private dataset rows.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str = "LLM_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        self.code = code
        self.message = message
        self.details: dict[str, Any] = dict(details) if details is not None else {}
        super().__init__(message)


class LLMConfigurationError(LLMError):
    """Raised when LLM configuration or required credentials are missing or invalid."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="LLM_CONFIGURATION_ERROR", details=details)


class LLMInitializationError(LLMError):
    """Raised when CrewAI runtime privacy initialization or native LLM construction fails."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="LLM_INITIALIZATION_ERROR", details=details)


class LLMProviderError(LLMError):
    """Reserved for controlled provider execution failures at the orchestration boundary."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "LLM_PROVIDER_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class LLMProviderBudgetExceededError(LLMProviderError):
    """Raised when an investigation exhausts its application-owned provider request budget."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="LLM_PROVIDER_BUDGET_EXCEEDED", details=details)


class LLMContextOverflowError(LLMProviderError):
    """Raised fail-fast when provider prompt size exceeds model context window capacity."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="LLM_CONTEXT_OVERFLOW", details=details)


class LLMTimeoutError(LLMError):
    """Reserved for controlled provider request timeouts at the orchestration boundary."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="LLM_TIMEOUT_ERROR", details=details)
