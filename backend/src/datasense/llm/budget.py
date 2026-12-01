"""Application-owned provider-request budget and budgeted Gemini SDK proxy (Phase 2.4.5).

Design & Compatibility Guarantees (`crewai==1.15.45` + `google-genai==1.65.0`):
- **Zero eager CrewAI or google-genai imports**: Importing this module does NOT import
  `crewai`, `google.genai`, read credentials, touch the filesystem, or initiate network
  requests.
- **Complete SDK request-surface accounting**: In CrewAI `1.15.45`, every provider request
  made by `GeminiCompletion` (ordinary `call()`, native function-calling loops, structured
  final answer & `Converter.to_pydantic()`, rate-limit retries in `run_with_rate_limit_retry`
  / `arun_with_rate_limit_retry`, async `acall()`, async context summarization, streaming,
  and token counting) dispatches through `self._get_sync_client()` / `self._get_async_client()`,
  both of which return `self._client`.
- **No monkeypatching**: Rather than patching CrewAI or `google-genai` classes/modules,
  `attach_provider_request_budget()` wraps the single private instance attribute
  `GeminiCompletion._client` (tracked in `TD-010`) with `_BudgetedGenAIClient`, preserving
  exact `isinstance(llm, GeminiCompletion)` and `validate_native_gemini_llm(llm)` identity
  while enforcing an atomic, thread-safe per-investigation cap across all sync/async/streaming
  and token-counting SDK calls.
- **No silent budget reset**: Attempting to attach a second budget wrapper to an already
  budgeted client fails closed with `LLMInitializationError`.
- **Fail-fast context-overflow handling**: When `fail_fast_on_context_overflow=True` (default),
  provider context-window overflow errors (excluding HTTP 429 rate-limit throttling) are
  translated immediately at the SDK wrapper boundary into a sanitized `LLMContextOverflowError`
  whose message does not match CrewAI's `CONTEXT_LIMIT_ERRORS` or rate-limit retry markers.
  This prevents CrewAI's `AgentExecutor` from triggering lossy async summarization or raising
  `SystemExit` while leaving genuine `KeyboardInterrupt` and `SystemExit` untouched.
- **Process-control safety**: `KeyboardInterrupt` and `SystemExit` are never caught or
  converted; interrupted SDK invocations release locks cleanly and increment
  `interrupted_requests` so `succeeded + failed + interrupted == attempted` always holds.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterator, Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from datasense.llm.config import LLMConfig
from datasense.llm.exceptions import (
    LLMConfigurationError,
    LLMContextOverflowError,
    LLMInitializationError,
    LLMProviderBudgetExceededError,
)
from datasense.llm.factory import build_crewai_llm, validate_native_gemini_llm

DEFAULT_MAX_PROVIDER_REQUESTS = 10
MIN_ALLOWED_PROVIDER_REQUESTS = 1
MAX_ALLOWED_PROVIDER_REQUESTS = 30

_STAGE_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,47}$")

# Canonical sanitized messages carefully chosen NOT to match CrewAI's CONTEXT_LIMIT_ERRORS
# or _RETRYABLE_MESSAGE_MARKERS so rate-limit retry loops and SystemExit/summarization
# triggers never intercept controlled DataSense budget or context-overflow errors.
_BUDGET_EXCEEDED_MESSAGE = "Provider request budget exhausted for this investigation."
_STAGE_BUDGET_EXCEEDED_MESSAGE = (
    "Stage provider request allowance exhausted for this investigation."
)
_DOWNSTREAM_RESERVE_BLOCKED_MESSAGE = (
    "Provider request blocked to preserve mandatory downstream stage capacity."
)
_STAGE_RELEASED_MESSAGE = "Stage provider request allowance has already been released."
_CONTEXT_OVERFLOW_MESSAGE = "Investigation prompt size exceeded model context capacity."

# Lowercase substrings matching CrewAI's CONTEXT_LIMIT_ERRORS plus Gemini prompt-size errors.
_CONTEXT_OVERFLOW_MARKERS: tuple[str, ...] = (
    "maximum context length",
    "context length exceeded",
    "context_length_exceeded",
    "context window full",
    "context window",
    "too many tokens",
    "input is too long",
    "exceeds token limit",
    "expected a string with maximum length",
    "input token count",
    "exceeds the maximum number of tokens",
    "token count exceeds",
    "request payload size exceeds",
)


class ProviderRequestKind(StrEnum):
    """SDK invocation surfaces covered by the application-owned provider request budget."""

    SYNC_GENERATE_CONTENT = "sync_generate_content"
    SYNC_GENERATE_CONTENT_STREAM = "sync_generate_content_stream"
    ASYNC_GENERATE_CONTENT = "async_generate_content"
    ASYNC_GENERATE_CONTENT_STREAM = "async_generate_content_stream"
    SYNC_COUNT_TOKENS = "sync_count_tokens"
    ASYNC_COUNT_TOKENS = "async_count_tokens"


class ProviderRequestBudgetConfig(BaseModel):
    """Frozen, validated per-investigation provider SDK request budget configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    max_provider_requests: int = DEFAULT_MAX_PROVIDER_REQUESTS

    @field_validator("max_provider_requests", mode="before")
    @classmethod
    def _validate_max_provider_requests(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                f"max_provider_requests must be an integer between "
                f"{MIN_ALLOWED_PROVIDER_REQUESTS} and {MAX_ALLOWED_PROVIDER_REQUESTS}."
            )
        if not (MIN_ALLOWED_PROVIDER_REQUESTS <= value <= MAX_ALLOWED_PROVIDER_REQUESTS):
            raise ValueError(
                f"max_provider_requests must be between "
                f"{MIN_ALLOWED_PROVIDER_REQUESTS} and {MAX_ALLOWED_PROVIDER_REQUESTS}."
            )
        return value

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> ProviderRequestBudgetConfig:
        """Sanitized programmatic constructor rejecting raw ValidationError leakage."""
        if not isinstance(mapping, Mapping):
            raise LLMConfigurationError(
                "Provider request budget configuration must be a mapping.",
                details={"reason": "invalid_budget_config_mapping"},
            )
        failed = False
        try:
            validated = cls.model_validate(dict(mapping))
        except (ValidationError, ValueError, TypeError):
            failed = True
        if failed:
            raise LLMConfigurationError(
                "Invalid ProviderRequestBudgetConfig: check field names, types, and bounds.",
                details={"reason": "invalid_provider_budget_config"},
            )
        return validated


def revalidate_provider_request_budget_config(
    config: Any,
) -> ProviderRequestBudgetConfig:
    """Independently revalidate a `ProviderRequestBudgetConfig` against bypass construction."""
    if type(config) is not ProviderRequestBudgetConfig:
        raise LLMConfigurationError(
            "provider_budget must be a validated ProviderRequestBudgetConfig instance.",
            details={"reason": "invalid_provider_budget_config"},
        )
    if config.model_extra:
        raise LLMConfigurationError(
            "ProviderRequestBudgetConfig contained unexpected extra fields.",
            details={"reason": "invalid_provider_budget_config"},
        )
    expected_fields = set(ProviderRequestBudgetConfig.model_fields.keys())
    if set(
        config.__dict__.keys()
    ) != expected_fields or not config.__pydantic_fields_set__.issubset(expected_fields):
        raise LLMConfigurationError(
            "ProviderRequestBudgetConfig failed strict integrity validation.",
            details={"reason": "invalid_provider_budget_config"},
        )
    raw = {field: config.__dict__[field] for field in expected_fields}
    failed = False
    try:
        revalidated = ProviderRequestBudgetConfig.model_validate(raw)
    except (ValidationError, ValueError, TypeError):
        failed = True
    if failed:
        raise LLMConfigurationError(
            "ProviderRequestBudgetConfig failed independent schema revalidation.",
            details={"reason": "invalid_provider_budget_config"},
        )
    return revalidated


class ProviderRequestCounters(BaseModel):
    """Immutable, sanitized provider SDK request accounting snapshot for one investigation.

    Never stores credentials, prompts, responses, or raw provider messages.
    At every lifecycle point (including while streams or calls are in flight):
    `succeeded_requests + failed_requests + interrupted_requests + in_flight_requests
    == attempted_requests` and `attempted_requests <= max_provider_requests`.
    Once all SDK calls settle (`in_flight_requests == 0`),
    `succeeded_requests + failed_requests + interrupted_requests == attempted_requests`.
    An abandoned, unclosed stream retains its reservation in `in_flight_requests` until closed.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    max_provider_requests: int = Field(ge=1)
    attempted_requests: int = Field(ge=0)
    succeeded_requests: int = Field(ge=0)
    failed_requests: int = Field(ge=0)
    interrupted_requests: int = Field(ge=0)
    in_flight_requests: int = Field(default=0, ge=0)
    blocked_requests: int = Field(ge=0)
    context_overflow_failures: int = Field(ge=0)
    sync_generate_content_attempts: int = Field(ge=0)
    sync_generate_content_stream_attempts: int = Field(ge=0)
    async_generate_content_attempts: int = Field(ge=0)
    async_generate_content_stream_attempts: int = Field(ge=0)
    sync_count_tokens_attempts: int = Field(ge=0)
    async_count_tokens_attempts: int = Field(ge=0)


class ProviderRequestBudget:
    """Thread-safe, application-owned per-investigation provider SDK request budget."""

    def __init__(self, config: ProviderRequestBudgetConfig | None = None) -> None:
        self._config = (
            ProviderRequestBudgetConfig()
            if config is None
            else revalidate_provider_request_budget_config(config)
        )
        self._lock = threading.Lock()
        self._attempted_requests = 0
        self._succeeded_requests = 0
        self._failed_requests = 0
        self._interrupted_requests = 0
        self._blocked_requests = 0
        self._context_overflow_failures = 0
        self._by_kind: dict[ProviderRequestKind, int] = {kind: 0 for kind in ProviderRequestKind}

    @property
    def config(self) -> ProviderRequestBudgetConfig:
        """Return the validated budget configuration."""
        return self._config

    @property
    def max_provider_requests(self) -> int:
        """Return the configured maximum provider SDK invocations for this investigation."""
        return self._config.max_provider_requests

    @property
    def remaining_requests(self) -> int:
        """Return remaining unattempted SDK invocations in this budget."""
        with self._lock:
            return max(0, self._config.max_provider_requests - self._attempted_requests)

    @property
    def global_remaining_requests(self) -> int:
        """Return remaining unattempted SDK invocations in the authoritative global budget."""
        return self.remaining_requests

    @property
    def global_in_flight_requests(self) -> int:
        """Return unsettled in-flight invocations in the authoritative global budget."""
        return self.get_counters().in_flight_requests

    @property
    def last_block_reason(self) -> str | None:
        """Return the most recent sanitized block reason, or None if no attempt was blocked."""
        with self._lock:
            return "provider_request_budget_exceeded" if self._blocked_requests > 0 else None

    def denial_reason_if_exhausted(self) -> str:
        """Return the sanitized reason explaining why no further request can be admitted."""
        return "provider_request_budget_exceeded"

    def get_global_counters(self) -> ProviderRequestCounters:
        """Return an immutable snapshot of the authoritative global provider SDK counters."""
        return self.get_counters()

    def reserve(self, kind: ProviderRequestKind) -> None:
        """Atomically check and reserve one provider SDK invocation before calling the SDK.

        Raises `LLMProviderBudgetExceededError` without invoking the provider if the budget
        is already exhausted.
        """
        if not isinstance(kind, ProviderRequestKind):
            raise LLMConfigurationError(
                "Provider request kind must be a valid ProviderRequestKind.",
                details={"reason": "invalid_provider_request_kind"},
            )
        exhausted = False
        with self._lock:
            if self._attempted_requests >= self._config.max_provider_requests:
                self._blocked_requests += 1
                exhausted = True
            else:
                self._attempted_requests += 1
                self._by_kind[kind] += 1

        if exhausted:
            raise LLMProviderBudgetExceededError(
                _BUDGET_EXCEEDED_MESSAGE,
                details={
                    "reason": "provider_request_budget_exceeded",
                    "max_provider_requests": self._config.max_provider_requests,
                },
            )

    def record_success(self) -> None:
        """Record successful completion of a previously reserved SDK invocation.

        Note: Enforces aggregate counter conservation (`settled < attempted`) so total
        settlements can never exceed total reservations; per-request once-only settlement
        is enforced by the SDK proxy wrappers (`_BudgetedModels`, `_BudgetedAsyncModels`,
        `_BudgetedSyncStream`, `_BudgetedAsyncStream`).
        """
        double_settled = False
        with self._lock:
            settled = self._succeeded_requests + self._failed_requests + self._interrupted_requests
            if settled >= self._attempted_requests:
                double_settled = True
            else:
                self._succeeded_requests += 1
        if double_settled:
            raise LLMConfigurationError(
                "Cannot settle provider request without an active in-flight reservation.",
                details={"reason": "provider_request_double_settlement"},
            )

    def record_failure(self, *, is_context_overflow: bool = False) -> None:
        """Record an ordinary failed SDK invocation (budget remains consumed)."""
        double_settled = False
        with self._lock:
            settled = self._succeeded_requests + self._failed_requests + self._interrupted_requests
            if settled >= self._attempted_requests:
                double_settled = True
            else:
                self._failed_requests += 1
                if is_context_overflow:
                    self._context_overflow_failures += 1
        if double_settled:
            raise LLMConfigurationError(
                "Cannot settle provider request without an active in-flight reservation.",
                details={"reason": "provider_request_double_settlement"},
            )

    def record_interrupted(self) -> None:
        """Record an interrupted SDK invocation (e.g., KeyboardInterrupt / SystemExit)."""
        double_settled = False
        with self._lock:
            settled = self._succeeded_requests + self._failed_requests + self._interrupted_requests
            if settled >= self._attempted_requests:
                double_settled = True
            else:
                self._interrupted_requests += 1
        if double_settled:
            raise LLMConfigurationError(
                "Cannot settle provider request without an active in-flight reservation.",
                details={"reason": "provider_request_double_settlement"},
            )

    def get_counters(self) -> ProviderRequestCounters:
        """Return an immutable snapshot of all provider SDK request counters."""
        with self._lock:
            settled = self._succeeded_requests + self._failed_requests + self._interrupted_requests
            in_flight = max(0, self._attempted_requests - settled)
            return ProviderRequestCounters(
                max_provider_requests=self._config.max_provider_requests,
                attempted_requests=self._attempted_requests,
                succeeded_requests=self._succeeded_requests,
                failed_requests=self._failed_requests,
                interrupted_requests=self._interrupted_requests,
                in_flight_requests=in_flight,
                blocked_requests=self._blocked_requests,
                context_overflow_failures=self._context_overflow_failures,
                sync_generate_content_attempts=self._by_kind[
                    ProviderRequestKind.SYNC_GENERATE_CONTENT
                ],
                sync_generate_content_stream_attempts=self._by_kind[
                    ProviderRequestKind.SYNC_GENERATE_CONTENT_STREAM
                ],
                async_generate_content_attempts=self._by_kind[
                    ProviderRequestKind.ASYNC_GENERATE_CONTENT
                ],
                async_generate_content_stream_attempts=self._by_kind[
                    ProviderRequestKind.ASYNC_GENERATE_CONTENT_STREAM
                ],
                sync_count_tokens_attempts=self._by_kind[ProviderRequestKind.SYNC_COUNT_TOKENS],
                async_count_tokens_attempts=self._by_kind[ProviderRequestKind.ASYNC_COUNT_TOKENS],
            )


class StageProviderBudgetCounters(BaseModel):
    """Immutable, sanitized per-stage provider SDK accounting snapshot (Phase 3.6).

    Tracks only attempts made through a single `StageScopedProviderBudget` bound to the
    authoritative global `ProviderRequestBudget`. Unused stage allowance and downstream
    reservations are never counted as actual SDK attempts.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    stage_name: str = Field(min_length=1, max_length=48)
    stage_max_requests: int = Field(ge=0)
    downstream_reserved_requests: int = Field(ge=0)
    effective_allowance: int = Field(ge=0)
    attempted_requests: int = Field(ge=0)
    succeeded_requests: int = Field(ge=0)
    failed_requests: int = Field(ge=0)
    interrupted_requests: int = Field(ge=0)
    in_flight_requests: int = Field(ge=0)
    blocked_requests: int = Field(ge=0)
    context_overflow_failures: int = Field(ge=0)
    released: bool
    last_block_reason: str | None = None


class StageScopedProviderBudget(ProviderRequestBudget):
    """Stage-scoped provider reservation view delegating atomically to one global budget.

    Design & Conservation Guarantees (Phase 3.6):
    - Delegates ALL checks, reservations, and settlements atomically under the single
      authoritative parent `ProviderRequestBudget._lock` — never creating a second global
      counter or a check-then-act race.
    - Rejects nested `StageScopedProviderBudget` wrapping (`type(global_budget) is
      ProviderRequestBudget` required).
    - Enforces three simultaneous admission conditions inside one lock acquisition:
      1. Stage allowance has not been released (`not self._released`),
      2. Authoritative global remaining capacity exceeds `downstream_reserved_requests`
         (so mandatory downstream stages remain protected without creating phantom attempts),
      3. Stage-specific ceiling `self._attempted_requests < self._stage_max_requests`.
    - `release()` (or exiting the context manager) prevents any further reservations on this
      stage without consuming unused allowance.
    - `get_counters()` returns the authoritative global `ProviderRequestCounters` so existing
      stage post-kickoff delta & settlement checks remain 100% compatible; `get_stage_counters()`
      returns stage-local accounting; `global_remaining_requests` exposes true global capacity
      for deterministic downstream admission checks (e.g., Phase 3.4 re-analysis admission).
    """

    def __init__(
        self,
        global_budget: ProviderRequestBudget,
        *,
        stage_name: str,
        stage_max_requests: int,
        downstream_reserved_requests: int = 0,
    ) -> None:
        if type(global_budget) is not ProviderRequestBudget:
            raise LLMConfigurationError(
                "global_budget must be a root ProviderRequestBudget instance.",
                details={"reason": "invalid_global_provider_budget"},
            )
        if not isinstance(stage_name, str) or not _STAGE_NAME_RE.match(stage_name):
            raise LLMConfigurationError(
                "stage_name must be a valid snake_case identifier (1..48 chars).",
                details={"reason": "invalid_stage_budget_name"},
            )
        if (
            isinstance(stage_max_requests, bool)
            or not isinstance(stage_max_requests, int)
            or not (0 <= stage_max_requests <= MAX_ALLOWED_PROVIDER_REQUESTS)
        ):
            raise LLMConfigurationError(
                "stage_max_requests must be an integer between 0 and "
                f"{MAX_ALLOWED_PROVIDER_REQUESTS}.",
                details={"reason": "invalid_stage_max_requests"},
            )
        if (
            isinstance(downstream_reserved_requests, bool)
            or not isinstance(downstream_reserved_requests, int)
            or not (0 <= downstream_reserved_requests <= MAX_ALLOWED_PROVIDER_REQUESTS)
        ):
            raise LLMConfigurationError(
                "downstream_reserved_requests must be an integer between 0 and "
                f"{MAX_ALLOWED_PROVIDER_REQUESTS}.",
                details={"reason": "invalid_downstream_reserved_requests"},
            )

        self._global_budget = global_budget
        self._config = global_budget._config
        # Share the single parent mutex so stage + global + downstream checks are 100% atomic.
        self._lock = global_budget._lock
        self._stage_name = stage_name
        self._stage_max_requests = stage_max_requests
        self._downstream_reserved_requests = downstream_reserved_requests
        self._released = False
        self._last_block_reason: str | None = None
        self._attempted_requests = 0
        self._succeeded_requests = 0
        self._failed_requests = 0
        self._interrupted_requests = 0
        self._blocked_requests = 0
        self._context_overflow_failures = 0
        self._by_kind: dict[ProviderRequestKind, int] = {kind: 0 for kind in ProviderRequestKind}
        with self._lock:
            global_rem = max(
                0,
                self._global_budget._config.max_provider_requests
                - self._global_budget._attempted_requests,
            )
            usable = max(0, global_rem - self._downstream_reserved_requests)
            self._effective_allowance_at_open = min(self._stage_max_requests, usable)

    @property
    def global_budget(self) -> ProviderRequestBudget:
        """Return the single authoritative global `ProviderRequestBudget`."""
        return self._global_budget

    @property
    def stage_name(self) -> str:
        """Return the stage identifier bound to this scoped allowance."""
        return self._stage_name

    @property
    def stage_max_requests(self) -> int:
        """Return the configured advisory ceiling for this stage."""
        return self._stage_max_requests

    @property
    def downstream_reserved_requests(self) -> int:
        """Return the mandatory downstream request reserve protected while this stage runs."""
        return self._downstream_reserved_requests

    @property
    def effective_allowance(self) -> int:
        """Return the effective allowance available to this stage when opened."""
        return self._effective_allowance_at_open

    @property
    def released(self) -> bool:
        """Return whether this stage allowance has been released."""
        with self._lock:
            return self._released

    @property
    def last_block_reason(self) -> str | None:
        """Return the most recent sanitized denial reason recorded by this stage scope."""
        with self._lock:
            return self._last_block_reason

    @property
    def max_provider_requests(self) -> int:
        """Return the authoritative global investigation provider request limit."""
        return self._global_budget.max_provider_requests

    @property
    def remaining_requests(self) -> int:
        """Return remaining SDK invocations currently usable by this stage."""
        with self._lock:
            if self._released:
                return 0
            global_rem = max(
                0,
                self._global_budget._config.max_provider_requests
                - self._global_budget._attempted_requests,
            )
            usable_global = max(0, global_rem - self._downstream_reserved_requests)
            stage_rem = max(0, self._stage_max_requests - self._attempted_requests)
            return min(stage_rem, usable_global)

    @property
    def global_remaining_requests(self) -> int:
        """Return remaining unattempted requests in the authoritative global budget."""
        return self._global_budget.remaining_requests

    @property
    def global_in_flight_requests(self) -> int:
        """Return unsettled in-flight invocations in the authoritative global budget."""
        return self._global_budget.get_counters().in_flight_requests

    def denial_reason_if_exhausted(self) -> str:
        """Return the sanitized reason explaining why this stage currently has zero allowance."""
        with self._lock:
            if self._released:
                return "stage_budget_released"
            global_rem = max(
                0,
                self._global_budget._config.max_provider_requests
                - self._global_budget._attempted_requests,
            )
            if global_rem <= 0:
                return "provider_request_budget_exceeded"
            if global_rem <= self._downstream_reserved_requests:
                return "downstream_reservation_protected"
            if self._attempted_requests >= self._stage_max_requests:
                return "stage_provider_budget_exceeded"
            return "provider_request_budget_exceeded"

    def release(self) -> None:
        """Release unused stage allowance so no further calls may reserve through this scope.

        Idempotent. Does NOT modify actual attempted request counts and does NOT erase
        unsettled in-flight accounting if an invocation was abandoned.
        """
        with self._lock:
            self._released = True

    def __enter__(self) -> StageScopedProviderBudget:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()

    def reserve(self, kind: ProviderRequestKind) -> None:
        """Atomically enforce stage ceiling, downstream reserve, and global cap before SDK call."""
        if not isinstance(kind, ProviderRequestKind):
            raise LLMConfigurationError(
                "Provider request kind must be a valid ProviderRequestKind.",
                details={"reason": "invalid_provider_request_kind"},
            )
        block_reason: str | None = None
        with self._lock:
            global_rem = max(
                0,
                self._global_budget._config.max_provider_requests
                - self._global_budget._attempted_requests,
            )
            if self._released:
                block_reason = "stage_budget_released"
            elif global_rem <= 0:
                block_reason = "provider_request_budget_exceeded"
            elif global_rem <= self._downstream_reserved_requests:
                block_reason = "downstream_reservation_protected"
            elif self._attempted_requests >= self._stage_max_requests:
                block_reason = "stage_provider_budget_exceeded"
            else:
                self._global_budget._attempted_requests += 1
                self._global_budget._by_kind[kind] += 1
                self._attempted_requests += 1
                self._by_kind[kind] += 1

            if block_reason is not None:
                self._blocked_requests += 1
                self._global_budget._blocked_requests += 1
                self._last_block_reason = block_reason

        if block_reason is not None:
            message_by_reason = {
                "stage_budget_released": _STAGE_RELEASED_MESSAGE,
                "provider_request_budget_exceeded": _BUDGET_EXCEEDED_MESSAGE,
                "downstream_reservation_protected": _DOWNSTREAM_RESERVE_BLOCKED_MESSAGE,
                "stage_provider_budget_exceeded": _STAGE_BUDGET_EXCEEDED_MESSAGE,
            }
            raise LLMProviderBudgetExceededError(
                message_by_reason[block_reason],
                details={
                    "reason": block_reason,
                    "stage": self._stage_name,
                    "stage_max_requests": self._stage_max_requests,
                    "downstream_reserved_requests": self._downstream_reserved_requests,
                    "max_provider_requests": self._global_budget._config.max_provider_requests,
                },
            )

    def record_success(self) -> None:
        """Atomically settle one in-flight invocation as succeeded in both stage & global scope."""
        double_settled = False
        with self._lock:
            stage_settled = (
                self._succeeded_requests + self._failed_requests + self._interrupted_requests
            )
            global_settled = (
                self._global_budget._succeeded_requests
                + self._global_budget._failed_requests
                + self._global_budget._interrupted_requests
            )
            if (
                stage_settled >= self._attempted_requests
                or global_settled >= self._global_budget._attempted_requests
            ):
                double_settled = True
            else:
                self._succeeded_requests += 1
                self._global_budget._succeeded_requests += 1
        if double_settled:
            raise LLMConfigurationError(
                "Cannot settle provider request without an active in-flight reservation.",
                details={"reason": "provider_request_double_settlement"},
            )

    def record_failure(self, *, is_context_overflow: bool = False) -> None:
        """Atomically settle one in-flight invocation as failed in both stage & global scope."""
        double_settled = False
        with self._lock:
            stage_settled = (
                self._succeeded_requests + self._failed_requests + self._interrupted_requests
            )
            global_settled = (
                self._global_budget._succeeded_requests
                + self._global_budget._failed_requests
                + self._global_budget._interrupted_requests
            )
            if (
                stage_settled >= self._attempted_requests
                or global_settled >= self._global_budget._attempted_requests
            ):
                double_settled = True
            else:
                self._failed_requests += 1
                self._global_budget._failed_requests += 1
                if is_context_overflow:
                    self._context_overflow_failures += 1
                    self._global_budget._context_overflow_failures += 1
        if double_settled:
            raise LLMConfigurationError(
                "Cannot settle provider request without an active in-flight reservation.",
                details={"reason": "provider_request_double_settlement"},
            )

    def record_interrupted(self) -> None:
        """Atomically settle one in-flight invocation as interrupted in both stage & global."""
        double_settled = False
        with self._lock:
            stage_settled = (
                self._succeeded_requests + self._failed_requests + self._interrupted_requests
            )
            global_settled = (
                self._global_budget._succeeded_requests
                + self._global_budget._failed_requests
                + self._global_budget._interrupted_requests
            )
            if (
                stage_settled >= self._attempted_requests
                or global_settled >= self._global_budget._attempted_requests
            ):
                double_settled = True
            else:
                self._interrupted_requests += 1
                self._global_budget._interrupted_requests += 1
        if double_settled:
            raise LLMConfigurationError(
                "Cannot settle provider request without an active in-flight reservation.",
                details={"reason": "provider_request_double_settlement"},
            )

    def get_counters(self) -> ProviderRequestCounters:
        """Return authoritative global counters for seamless stage-delta compatibility."""
        return self._global_budget.get_counters()

    def get_global_counters(self) -> ProviderRequestCounters:
        """Return authoritative global counters."""
        return self._global_budget.get_counters()

    def get_stage_counters(self) -> StageProviderBudgetCounters:
        """Return immutable stage-local provider accounting snapshot."""
        with self._lock:
            settled = self._succeeded_requests + self._failed_requests + self._interrupted_requests
            in_flight = max(0, self._attempted_requests - settled)
            return StageProviderBudgetCounters(
                stage_name=self._stage_name,
                stage_max_requests=self._stage_max_requests,
                downstream_reserved_requests=self._downstream_reserved_requests,
                effective_allowance=self._effective_allowance_at_open,
                attempted_requests=self._attempted_requests,
                succeeded_requests=self._succeeded_requests,
                failed_requests=self._failed_requests,
                interrupted_requests=self._interrupted_requests,
                in_flight_requests=in_flight,
                blocked_requests=self._blocked_requests,
                context_overflow_failures=self._context_overflow_failures,
                released=self._released,
                last_block_reason=self._last_block_reason,
            )


def _iter_exception_chain(error: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _is_provider_context_overflow_error(exc: BaseException) -> bool:
    """Detect provider context-window / prompt-too-long errors while excluding 429 throttling."""
    if isinstance(exc, LLMContextOverflowError):
        return True
    if isinstance(exc, LLMProviderBudgetExceededError):
        return False

    for item in _iter_exception_chain(exc):
        if isinstance(item, LLMContextOverflowError):
            return True
        code = getattr(item, "code", None)
        status = str(getattr(item, "status", "") or "").upper()
        if code == 429 or status == "RESOURCE_EXHAUSTED":
            return False

    for item in _iter_exception_chain(exc):
        parts: list[str] = []
        raw_message = getattr(item, "message", None)
        if isinstance(raw_message, str):
            parts.append(raw_message.lower())
        parts.append(str(item).lower())
        combined = " ".join(parts)
        if any(marker in combined for marker in _CONTEXT_OVERFLOW_MARKERS):
            return True
    return False


def _extract_http_status_from_error(exc: BaseException) -> int | None:
    for item in _iter_exception_chain(exc):
        code = getattr(item, "code", None)
        if isinstance(code, int) and not isinstance(code, bool) and 100 <= code <= 599:
            return code
    return None


def _build_context_overflow_error(exc: BaseException) -> LLMContextOverflowError:
    details: dict[str, Any] = {"reason": "provider_context_overflow"}
    http_status = _extract_http_status_from_error(exc)
    if http_status is not None:
        details["http_status"] = http_status
    err = LLMContextOverflowError(_CONTEXT_OVERFLOW_MESSAGE, details=details)
    err.__cause__ = None
    err.__context__ = None
    return err


class _BudgetedSyncStream:
    """Sync stream wrapper ensuring exact once-only budget settlement across stream lifecycle."""

    def __init__(
        self,
        raw_stream: Any,
        budget: ProviderRequestBudget,
        *,
        fail_fast_on_context_overflow: bool,
    ) -> None:
        self._raw_stream = raw_stream
        self._iterator = iter(raw_stream)
        self._budget = budget
        self._fail_fast = fail_fast_on_context_overflow
        self._settled = False

    def _settle_success(self) -> None:
        if not self._settled:
            self._settled = True
            self._budget.record_success()

    def _settle_failure(self, *, is_context_overflow: bool) -> None:
        if not self._settled:
            self._settled = True
            self._budget.record_failure(is_context_overflow=is_context_overflow)

    def _settle_interrupted(self) -> None:
        if not self._settled:
            self._settled = True
            self._budget.record_interrupted()

    def __iter__(self) -> _BudgetedSyncStream:
        return self

    def __next__(self) -> Any:
        overflow_exc: LLMContextOverflowError | None = None
        try:
            return next(self._iterator)
        except StopIteration:
            self._settle_success()
            raise
        except Exception as exc:
            is_overflow = _is_provider_context_overflow_error(exc)
            self._settle_failure(is_context_overflow=is_overflow)
            if is_overflow and self._fail_fast:
                overflow_exc = _build_context_overflow_error(exc)
            else:
                raise
        except BaseException:
            self._settle_interrupted()
            raise

        raise overflow_exc

    def close(self) -> None:
        close_fn = getattr(self._raw_stream, "close", None)
        overflow_exc: LLMContextOverflowError | None = None
        try:
            if callable(close_fn):
                close_fn()
        except Exception as exc:
            is_overflow = _is_provider_context_overflow_error(exc)
            self._settle_failure(is_context_overflow=is_overflow)
            if is_overflow and self._fail_fast:
                overflow_exc = _build_context_overflow_error(exc)
            else:
                raise
        except BaseException:
            self._settle_interrupted()
            raise
        else:
            self._settle_success()
            return

        raise overflow_exc

    def __enter__(self) -> _BudgetedSyncStream:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, _exc_tb: Any) -> None:
        if exc_type is None:
            self.close()
            return
        close_fn = getattr(self._raw_stream, "close", None)
        try:
            if callable(close_fn):
                close_fn()
        except BaseException:
            pass
        if isinstance(exc_type, type) and issubclass(exc_type, Exception):
            is_overflow = (
                _is_provider_context_overflow_error(exc_val)
                if isinstance(exc_val, BaseException)
                else False
            )
            self._settle_failure(is_context_overflow=is_overflow)
        else:
            self._settle_interrupted()


class _BudgetedAsyncStream:
    """Async stream wrapper ensuring exact once-only budget settlement across stream lifecycle."""

    def __init__(
        self,
        raw_stream: Any,
        budget: ProviderRequestBudget,
        *,
        fail_fast_on_context_overflow: bool,
    ) -> None:
        self._raw_stream = raw_stream
        self._iterator = raw_stream.__aiter__()
        self._budget = budget
        self._fail_fast = fail_fast_on_context_overflow
        self._settled = False

    def _settle_success(self) -> None:
        if not self._settled:
            self._settled = True
            self._budget.record_success()

    def _settle_failure(self, *, is_context_overflow: bool) -> None:
        if not self._settled:
            self._settled = True
            self._budget.record_failure(is_context_overflow=is_context_overflow)

    def _settle_interrupted(self) -> None:
        if not self._settled:
            self._settled = True
            self._budget.record_interrupted()

    def __aiter__(self) -> _BudgetedAsyncStream:
        return self

    async def __anext__(self) -> Any:
        overflow_exc: LLMContextOverflowError | None = None
        try:
            return await self._iterator.__anext__()
        except StopAsyncIteration:
            self._settle_success()
            raise
        except Exception as exc:
            is_overflow = _is_provider_context_overflow_error(exc)
            self._settle_failure(is_context_overflow=is_overflow)
            if is_overflow and self._fail_fast:
                overflow_exc = _build_context_overflow_error(exc)
            else:
                raise
        except BaseException:
            self._settle_interrupted()
            raise

        raise overflow_exc

    async def aclose(self) -> None:
        aclose_fn = getattr(self._raw_stream, "aclose", None)
        overflow_exc: LLMContextOverflowError | None = None
        try:
            if callable(aclose_fn):
                await aclose_fn()
        except Exception as exc:
            is_overflow = _is_provider_context_overflow_error(exc)
            self._settle_failure(is_context_overflow=is_overflow)
            if is_overflow and self._fail_fast:
                overflow_exc = _build_context_overflow_error(exc)
            else:
                raise
        except BaseException:
            self._settle_interrupted()
            raise
        else:
            self._settle_success()
            return

        raise overflow_exc

    async def __aenter__(self) -> _BudgetedAsyncStream:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, _exc_tb: Any) -> None:
        if exc_type is None:
            await self.aclose()
            return
        aclose_fn = getattr(self._raw_stream, "aclose", None)
        try:
            if callable(aclose_fn):
                await aclose_fn()
        except BaseException:
            pass
        if isinstance(exc_type, type) and issubclass(exc_type, Exception):
            is_overflow = (
                _is_provider_context_overflow_error(exc_val)
                if isinstance(exc_val, BaseException)
                else False
            )
            self._settle_failure(is_context_overflow=is_overflow)
        else:
            self._settle_interrupted()


class _BudgetedModels:
    """Sync `client.models` proxy accounting every generate/stream/count_tokens call."""

    def __init__(
        self,
        raw_models: Any,
        budget: ProviderRequestBudget,
        *,
        fail_fast_on_context_overflow: bool,
    ) -> None:
        self._raw_models = raw_models
        self._budget = budget
        self._fail_fast = fail_fast_on_context_overflow

    def _invoke_unary(
        self,
        kind: ProviderRequestKind,
        method_name: str,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        self._budget.reserve(kind)
        overflow_exc: LLMContextOverflowError | None = None
        try:
            result = getattr(self._raw_models, method_name)(*args, **kwargs)
        except Exception as exc:
            is_overflow = _is_provider_context_overflow_error(exc)
            self._budget.record_failure(is_context_overflow=is_overflow)
            if is_overflow and self._fail_fast:
                overflow_exc = _build_context_overflow_error(exc)
            else:
                raise
        except BaseException:
            self._budget.record_interrupted()
            raise
        else:
            self._budget.record_success()
            return result

        raise overflow_exc

    def generate_content(self, *args: Any, **kwargs: Any) -> Any:
        return self._invoke_unary(
            ProviderRequestKind.SYNC_GENERATE_CONTENT,
            "generate_content",
            *args,
            **kwargs,
        )

    def generate_content_stream(self, *args: Any, **kwargs: Any) -> Any:
        self._budget.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT_STREAM)
        overflow_exc: LLMContextOverflowError | None = None
        try:
            raw_stream = self._raw_models.generate_content_stream(*args, **kwargs)
            return _BudgetedSyncStream(
                raw_stream,
                self._budget,
                fail_fast_on_context_overflow=self._fail_fast,
            )
        except Exception as exc:
            is_overflow = _is_provider_context_overflow_error(exc)
            self._budget.record_failure(is_context_overflow=is_overflow)
            if is_overflow and self._fail_fast:
                overflow_exc = _build_context_overflow_error(exc)
            else:
                raise
        except BaseException:
            self._budget.record_interrupted()
            raise

        raise overflow_exc

    def count_tokens(self, *args: Any, **kwargs: Any) -> Any:
        return self._invoke_unary(
            ProviderRequestKind.SYNC_COUNT_TOKENS,
            "count_tokens",
            *args,
            **kwargs,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw_models, name)

    def __repr__(self) -> str:
        return "<_BudgetedModels>"


class _BudgetedAsyncModels:
    """Async `client.aio.models` proxy accounting every async generate/stream/count_tokens call."""

    def __init__(
        self,
        raw_async_models: Any,
        budget: ProviderRequestBudget,
        *,
        fail_fast_on_context_overflow: bool,
    ) -> None:
        self._raw_async_models = raw_async_models
        self._budget = budget
        self._fail_fast = fail_fast_on_context_overflow

    async def _ainvoke_unary(
        self,
        kind: ProviderRequestKind,
        method_name: str,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        self._budget.reserve(kind)
        overflow_exc: LLMContextOverflowError | None = None
        try:
            result = await getattr(self._raw_async_models, method_name)(*args, **kwargs)
        except Exception as exc:
            is_overflow = _is_provider_context_overflow_error(exc)
            self._budget.record_failure(is_context_overflow=is_overflow)
            if is_overflow and self._fail_fast:
                overflow_exc = _build_context_overflow_error(exc)
            else:
                raise
        except BaseException:
            self._budget.record_interrupted()
            raise
        else:
            self._budget.record_success()
            return result

        raise overflow_exc

    async def generate_content(self, *args: Any, **kwargs: Any) -> Any:
        return await self._ainvoke_unary(
            ProviderRequestKind.ASYNC_GENERATE_CONTENT,
            "generate_content",
            *args,
            **kwargs,
        )

    async def generate_content_stream(self, *args: Any, **kwargs: Any) -> Any:
        self._budget.reserve(ProviderRequestKind.ASYNC_GENERATE_CONTENT_STREAM)
        overflow_exc: LLMContextOverflowError | None = None
        try:
            raw_stream = await self._raw_async_models.generate_content_stream(*args, **kwargs)
            return _BudgetedAsyncStream(
                raw_stream,
                self._budget,
                fail_fast_on_context_overflow=self._fail_fast,
            )
        except Exception as exc:
            is_overflow = _is_provider_context_overflow_error(exc)
            self._budget.record_failure(is_context_overflow=is_overflow)
            if is_overflow and self._fail_fast:
                overflow_exc = _build_context_overflow_error(exc)
            else:
                raise
        except BaseException:
            self._budget.record_interrupted()
            raise

        raise overflow_exc

    async def count_tokens(self, *args: Any, **kwargs: Any) -> Any:
        return await self._ainvoke_unary(
            ProviderRequestKind.ASYNC_COUNT_TOKENS,
            "count_tokens",
            *args,
            **kwargs,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw_async_models, name)

    def __repr__(self) -> str:
        return "<_BudgetedAsyncModels>"


class _BudgetedAio:
    """Async `client.aio` proxy exposing budgeted `aio.models`."""

    def __init__(
        self,
        raw_aio: Any,
        budget: ProviderRequestBudget,
        *,
        fail_fast_on_context_overflow: bool,
    ) -> None:
        self._raw_aio = raw_aio
        self.models = _BudgetedAsyncModels(
            raw_aio.models,
            budget,
            fail_fast_on_context_overflow=fail_fast_on_context_overflow,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw_aio, name)

    def __repr__(self) -> str:
        return "<_BudgetedAio>"


class _BudgetedGenAIClient:
    """Thin proxy around `google.genai.Client` enforcing one investigation's SDK request cap."""

    def __init__(
        self,
        raw_client: Any,
        budget: ProviderRequestBudget,
        *,
        fail_fast_on_context_overflow: bool,
    ) -> None:
        if isinstance(raw_client, _BudgetedGenAIClient):
            raise LLMInitializationError(
                "Cannot replace or double-wrap an already budgeted Gemini client.",
                details={"reason": "double_budget_wrapper_rejected"},
            )
        raw_models = getattr(raw_client, "models", None)
        raw_aio = getattr(raw_client, "aio", None)
        raw_aio_models = getattr(raw_aio, "models", None) if raw_aio is not None else None
        if raw_models is None or raw_aio is None or raw_aio_models is None:
            raise LLMInitializationError(
                "Underlying Gemini client is missing required models/aio.models interfaces.",
                details={"reason": "invalid_gemini_client_interface"},
            )
        self._raw_client = raw_client
        self._budget = budget
        self._fail_fast = fail_fast_on_context_overflow
        self.models = _BudgetedModels(
            raw_models,
            budget,
            fail_fast_on_context_overflow=fail_fast_on_context_overflow,
        )
        self.aio = _BudgetedAio(
            raw_aio,
            budget,
            fail_fast_on_context_overflow=fail_fast_on_context_overflow,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw_client, name)

    def __repr__(self) -> str:
        return "<_BudgetedGenAIClient>"


def _validate_strict_native_function_calling(llm: Any) -> None:
    supports_fn = getattr(llm, "supports_function_calling", None)
    if not callable(supports_fn):
        raise LLMInitializationError(
            "Native Gemini LLM must declare supports_function_calling().",
            details={"reason": "native_function_calling_required"},
        )
    try:
        supported = supports_fn()
    except Exception:
        supported = False
    if supported is not True:
        raise LLMInitializationError(
            "Native Gemini LLM must return strict boolean True from supports_function_calling().",
            details={"reason": "native_function_calling_required"},
        )


def attach_provider_request_budget(
    llm: Any,
    budget: ProviderRequestBudget,
    *,
    fail_fast_on_context_overflow: bool = True,
) -> Any:
    """Attach a per-investigation `ProviderRequestBudget` to a validated native `GeminiCompletion`.

    - Enforces native `GeminiCompletion` identity (no LiteLLM, no Vertex AI) via
      `validate_native_gemini_llm(llm)`.
    - Enforces strict boolean `supports_function_calling() is True`.
    - Wraps the single private CrewAI instance attribute `GeminiCompletion._client` (tracked in
      `TD-010`) without monkeypatching CrewAI or `google-genai` classes.
    - Rejects double-wrapping or replacing an already attached budget wrapper.
    """
    if not isinstance(budget, ProviderRequestBudget):
        raise LLMConfigurationError(
            "budget must be a ProviderRequestBudget instance.",
            details={"reason": "invalid_provider_budget_type"},
        )
    if not isinstance(fail_fast_on_context_overflow, bool):
        raise LLMConfigurationError(
            "fail_fast_on_context_overflow must be a boolean.",
            details={"reason": "invalid_context_overflow_policy"},
        )

    validate_native_gemini_llm(llm)
    _validate_strict_native_function_calling(llm)

    raw_client = getattr(llm, "_client", None)
    if raw_client is None:
        raise LLMInitializationError(
            "Native GeminiCompletion instance is missing its underlying _client attribute.",
            details={"reason": "missing_gemini_client"},
        )
    if isinstance(raw_client, _BudgetedGenAIClient):
        raise LLMInitializationError(
            "Cannot attach a second provider request budget to an already budgeted Gemini LLM.",
            details={"reason": "double_budget_wrapper_rejected"},
        )

    wrapped_client = _BudgetedGenAIClient(
        raw_client,
        budget,
        fail_fast_on_context_overflow=fail_fast_on_context_overflow,
    )
    llm._client = wrapped_client
    return llm


def build_budgeted_crewai_llm(
    config: LLMConfig,
    *,
    budget: ProviderRequestBudget,
    storage_dir: str | Path | None = None,
    fail_fast_on_context_overflow: bool = True,
) -> Any:
    """Build a fresh native CrewAI `GeminiCompletion` wrapped with a `ProviderRequestBudget`."""
    if not isinstance(budget, ProviderRequestBudget):
        raise LLMConfigurationError(
            "budget must be a ProviderRequestBudget instance.",
            details={"reason": "invalid_provider_budget_type"},
        )
    if not isinstance(fail_fast_on_context_overflow, bool):
        raise LLMConfigurationError(
            "fail_fast_on_context_overflow must be a boolean.",
            details={"reason": "invalid_context_overflow_policy"},
        )
    llm = build_crewai_llm(config, storage_dir=storage_dir)
    return attach_provider_request_budget(
        llm,
        budget,
        fail_fast_on_context_overflow=fail_fast_on_context_overflow,
    )
