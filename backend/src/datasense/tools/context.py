"""Application-owned AnalyticalToolContext: session binding, budgets, locking, and evidence store.

Lifecycle & Concurrency Guarantees (Phase 2.4.2):
- Zero CrewAI imports.
- **Session ownership**: The application owns `AnalyticalSession` and its lifecycle. This context
  and downstream tools NEVER create, replace, or close the bound session, nor expose its internal
  DuckDB connection or `_execute_trusted_sql`.
- **One-context-per-investigation lifecycle**: At most one active `AnalyticalToolContext` may be
  bound to a given `AnalyticalSession` at a time so execution budgets cannot be silently split.
  Call `context.release()` (which detaches registration without closing the session) or allow
  the context to go out of scope before starting a new investigation on the same session.
- **Single non-reentrant lock**: `self._lock = threading.Lock()` is acquired strictly at top-level
  context methods and never acquired recursively (`_*_locked` helpers require the caller to hold
  the lock). Locking serializes Python access to budgets, evidence, and session calls, but does
  NOT by itself establish DuckDB cross-thread safety under CrewAI worker threads (Phase 2.4.3 gate).
- **Atomic budgets & monotonic clock**: Admission checks (`session.is_closed`, `time.monotonic()`
  elapsed time, shared total admitted attempts, per-tool admitted attempts, canonical duplicate
  cap) and reservation increments occur atomically inside a single lock acquisition. Failed
  admitted attempts retain their consumed execution budget.
- **Cooperative time budget**: `max_tool_wall_clock_seconds` (default 60s, measured from context
  creation including idle/wait time) is a cooperative admission policy, not hard OS cancellation.
  `TD-008` process-level isolation remains mandatory in Phase 4.
- **Defensive-snapshot evidence store**: Retains and returns `model_copy(deep=True)` snapshots of
  `EvidenceRecord` (does not claim deep immutability of arbitrary nested Python objects). Byte
  accounting tracks deterministic UTF-8 JSON serialized length (`model_dump_json()`), which is not
  an exact bound on Python heap memory. Already-referenced evidence is never silently evicted.
"""

from __future__ import annotations

import math
import threading
import time
import weakref
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from datasense.analytics.models import (
    DatasetSchema,
    EvidenceRecord,
    ExecutionPolicyMetadata,
    QueryResult,
    ResultColumn,
    TypedParameter,
    ValidationMetadata,
)
from datasense.analytics.session import AnalyticalSession
from datasense.profiling.models import DatasetProfile
from datasense.tools.config import (
    AnalyticalToolName,
    ToolExecutionConfig,
    revalidate_tool_execution_config,
)
from datasense.tools.exceptions import (
    ToolBudgetExceededError,
    ToolConfigurationError,
    ToolErrorCode,
    ToolEvidenceStoreLimitError,
    ToolSessionError,
)
from datasense.tools.serializer import utf8_byte_length

_ACTIVE_SESSION_CONTEXTS_LOCK = threading.Lock()
_ACTIVE_SESSION_CONTEXTS: weakref.WeakKeyDictionary[
    AnalyticalSession, weakref.ref[AnalyticalToolContext]
] = weakref.WeakKeyDictionary()


class ToolAuditRecord(BaseModel):
    """Sanitized, bounded audit entry for a tool request reaching the deterministic core."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    sequence: int = Field(ge=1)
    tool: str
    outcome: Literal[
        "success",
        "rejected_validation",
        "rejected_unknown_tool",
        "rejected_released_context",
        "rejected_closed_session",
        "rejected_total_budget",
        "rejected_per_tool_budget",
        "rejected_duplicate",
        "rejected_time_budget",
        "failed_execution",
        "failed_evidence_store",
        "failed_serialization",
        "interrupted_execution",
    ]
    error_code: ToolErrorCode | None = None
    evidence_id: str | None = None
    canonical_key_hash: str | None = None
    elapsed_seconds: float = Field(ge=0.0)


class ToolBudgetCounters(BaseModel):
    """Read-only snapshot of deterministic core execution counters and capacity usage.

    Note: Model-requested tool calls rejected before reaching the deterministic core (e.g., by
    CrewAI or the provider) and provider SDK request counts are NOT tracked here; those belong
    to orchestration-level observability in Phases 2.4.3–2.4.5.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    validated_requests_received: int = Field(ge=0)
    validation_failures: int = Field(ge=0)
    unknown_tool_requests: int = Field(ge=0)
    admitted_attempts: int = Field(ge=0)
    admitted_attempts_by_tool: dict[str, int]
    successful_computations: int = Field(ge=0)
    successful_responses: int = Field(ge=0)
    failed_admitted_attempts: int = Field(ge=0)
    interrupted_admitted_attempts: int = Field(ge=0)
    duplicate_rejections: int = Field(ge=0)
    total_budget_rejections: int = Field(ge=0)
    per_tool_budget_rejections: int = Field(ge=0)
    time_budget_rejections: int = Field(ge=0)
    released_context_rejections: int = Field(ge=0)
    closed_session_rejections: int = Field(ge=0)
    evidence_store_failures: int = Field(ge=0)
    serialization_failures: int = Field(ge=0)
    evidence_record_count: int = Field(ge=0)
    evidence_total_bytes: int = Field(ge=0)
    audit_record_count: int = Field(ge=0)
    audit_records_dropped: int = Field(ge=0)
    elapsed_seconds: float = Field(ge=0.0)


class AnalyticalToolContext:
    """Application-owned deterministic execution context bound to one AnalyticalSession."""

    def __init__(
        self,
        session: AnalyticalSession,
        config: ToolExecutionConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(session, AnalyticalSession):
            raise ToolSessionError("AnalyticalToolContext requires a valid AnalyticalSession.")
        if session.is_closed:
            raise ToolSessionError(
                "Cannot bind AnalyticalToolContext to a closed AnalyticalSession."
            )
        if not callable(clock):
            raise ToolConfigurationError("clock must be a callable returning monotonic seconds.")

        validated_config = (
            ToolExecutionConfig() if config is None else revalidate_tool_execution_config(config)
        )

        # Read dataset identity defensively while session is open.
        schema_snapshot = session.schema
        dataset_fingerprint = session.dataset_fingerprint
        dataset_profile_id = schema_snapshot.dataset_profile_id
        table_name = schema_snapshot.table_name

        # Enforce one active context per session to prevent accidental budget splitting.
        with _ACTIVE_SESSION_CONTEXTS_LOCK:
            existing_ref = _ACTIVE_SESSION_CONTEXTS.get(session)
            if existing_ref is not None and existing_ref() is not None:
                raise ToolConfigurationError(
                    "An active AnalyticalToolContext is already bound to this AnalyticalSession. "
                    "Release the previous context before creating a new one."
                )
            _ACTIVE_SESSION_CONTEXTS[session] = weakref.ref(self)

        self._session = session
        self._config = validated_config
        self._clock = clock
        start_reading = float(self._clock())
        if not math.isfinite(start_reading):
            raise ToolConfigurationError("clock must return a finite monotonic float.")
        self._started_at: float = start_reading
        self._dataset_fingerprint = dataset_fingerprint
        self._dataset_profile_id = dataset_profile_id
        self._table_name = table_name
        self._released = False

        # Single non-reentrant lock: acquired ONLY by top-level methods, never nested.
        self._lock = threading.Lock()

        # Execution counters.
        self._validated_requests_received = 0
        self._validation_failures = 0
        self._unknown_tool_requests = 0
        self._admitted_attempts = 0
        self._admitted_by_tool: dict[str, int] = {name.value: 0 for name in AnalyticalToolName}
        self._successful_computations = 0
        self._successful_responses = 0
        self._failed_admitted_attempts = 0
        self._interrupted_admitted_attempts = 0
        self._duplicate_rejections = 0
        self._total_budget_rejections = 0
        self._per_tool_budget_rejections = 0
        self._time_budget_rejections = 0
        self._released_context_rejections = 0
        self._closed_session_rejections = 0
        self._evidence_store_failures = 0
        self._serialization_failures = 0

        # Canonical duplicate tracking keyed by SHA-256 digest of validated canonical args.
        self._canonical_call_counts: dict[str, int] = {}

        # Authoritative bounded evidence store (insertion-ordered defensive snapshots).
        self._evidence_by_id: dict[str, EvidenceRecord] = {}
        self._evidence_total_bytes = 0

        # Bounded sanitized audit log.
        self._audit_sequence = 0
        self._audit_records: list[ToolAuditRecord] = []
        self._audit_records_dropped = 0

    @property
    def config(self) -> ToolExecutionConfig:
        """Return the validated ToolExecutionConfig for this investigation."""
        return self._config

    @property
    def dataset_fingerprint(self) -> str:
        """Return the immutable dataset fingerprint captured at context binding time."""
        return self._dataset_fingerprint

    @property
    def dataset_profile_id(self) -> str:
        """Return the dataset profile ID captured at context binding time."""
        return self._dataset_profile_id

    @property
    def table_name(self) -> str:
        """Return the registered DuckDB table name captured at context binding time."""
        return self._table_name

    @property
    def is_session_closed(self) -> bool:
        """Return True if the application-owned session has been closed."""
        return self._session.is_closed

    @property
    def is_released(self) -> bool:
        """Return True once this context has been released from active session execution."""
        with self._lock:
            return self._released

    def release(self) -> None:
        """Mark this context released and detach session registration without closing session.

        Acquires `self._lock` before `_ACTIVE_SESSION_CONTEXTS_LOCK` so release cannot overlap
        with an in-flight serialized execution, cannot close the application-owned session, is
        idempotent on repeated calls, and cannot unregister a newer active context for the session.
        Previously retained evidence remains readable through defensive-copy retrieval APIs.
        """
        with self._lock:
            self._released = True
            with _ACTIVE_SESSION_CONTEXTS_LOCK:
                existing_ref = _ACTIVE_SESSION_CONTEXTS.get(self._session)
                if existing_ref is not None and existing_ref() is self:
                    del _ACTIVE_SESSION_CONTEXTS[self._session]

    def _elapsed_seconds_locked(self) -> float:
        return max(0.0, float(self._clock()) - self._started_at)

    def _append_audit_locked(
        self,
        *,
        tool: str,
        outcome: Literal[
            "success",
            "rejected_validation",
            "rejected_unknown_tool",
            "rejected_released_context",
            "rejected_closed_session",
            "rejected_total_budget",
            "rejected_per_tool_budget",
            "rejected_duplicate",
            "rejected_time_budget",
            "failed_execution",
            "failed_evidence_store",
            "failed_serialization",
            "interrupted_execution",
        ],
        error_code: ToolErrorCode | None = None,
        evidence_id: str | None = None,
        canonical_key_hash: str | None = None,
    ) -> None:
        self._audit_sequence += 1
        if len(self._audit_records) >= self._config.max_audit_records:
            self._audit_records_dropped += 1
            return
        self._audit_records.append(
            ToolAuditRecord(
                sequence=self._audit_sequence,
                tool=tool,
                outcome=outcome,
                error_code=error_code,
                evidence_id=evidence_id,
                canonical_key_hash=canonical_key_hash,
                elapsed_seconds=self._elapsed_seconds_locked(),
            )
        )

    def _record_pre_admission_rejection(
        self,
        *,
        tool: str,
        is_unknown_tool: bool,
        error_code: ToolErrorCode,
    ) -> None:
        with self._lock:
            if is_unknown_tool:
                self._unknown_tool_requests += 1
                self._append_audit_locked(
                    tool=tool,
                    outcome="rejected_unknown_tool",
                    error_code=error_code,
                )
            else:
                self._validation_failures += 1
                self._append_audit_locked(
                    tool=tool,
                    outcome="rejected_validation",
                    error_code=error_code,
                )

    def _admit_and_reserve_locked(
        self,
        *,
        tool_name: AnalyticalToolName,
        canonical_key: str,
        canonical_key_fn: Callable[[AnalyticalSession], str] | None = None,
    ) -> str:
        """Atomically check release, session, time, budgets, and duplicates, then reserve."""
        self._validated_requests_received += 1

        if self._released:
            self._released_context_rejections += 1
            self._append_audit_locked(
                tool=tool_name.value,
                outcome="rejected_released_context",
                error_code=ToolErrorCode.CONTEXT_RELEASED,
                canonical_key_hash=canonical_key,
            )
            raise ToolBudgetExceededError(ToolErrorCode.CONTEXT_RELEASED)

        if self._session.is_closed:
            self._closed_session_rejections += 1
            self._append_audit_locked(
                tool=tool_name.value,
                outcome="rejected_closed_session",
                error_code=ToolErrorCode.SESSION_CLOSED,
                canonical_key_hash=canonical_key,
            )
            raise ToolBudgetExceededError(ToolErrorCode.SESSION_CLOSED)

        elapsed = self._elapsed_seconds_locked()
        if elapsed >= self._config.max_tool_wall_clock_seconds:
            self._time_budget_rejections += 1
            self._append_audit_locked(
                tool=tool_name.value,
                outcome="rejected_time_budget",
                error_code=ToolErrorCode.TIME_BUDGET_EXCEEDED,
                canonical_key_hash=canonical_key,
            )
            raise ToolBudgetExceededError(ToolErrorCode.TIME_BUDGET_EXCEEDED)

        if self._admitted_attempts >= self._config.max_total_tool_calls:
            self._total_budget_rejections += 1
            self._append_audit_locked(
                tool=tool_name.value,
                outcome="rejected_total_budget",
                error_code=ToolErrorCode.BUDGET_EXCEEDED,
                canonical_key_hash=canonical_key,
            )
            raise ToolBudgetExceededError(ToolErrorCode.BUDGET_EXCEEDED)

        tool_limit = self._config.per_tool_limits.limit_for(tool_name)
        if self._admitted_by_tool[tool_name.value] >= tool_limit:
            self._per_tool_budget_rejections += 1
            self._append_audit_locked(
                tool=tool_name.value,
                outcome="rejected_per_tool_budget",
                error_code=ToolErrorCode.PER_TOOL_BUDGET_EXCEEDED,
                canonical_key_hash=canonical_key,
            )
            raise ToolBudgetExceededError(ToolErrorCode.PER_TOOL_BUDGET_EXCEEDED)

        if canonical_key_fn is not None:
            effective_key = canonical_key_fn(self._session)
            if self._elapsed_seconds_locked() >= self._config.max_tool_wall_clock_seconds:
                self._time_budget_rejections += 1
                self._append_audit_locked(
                    tool=tool_name.value,
                    outcome="rejected_time_budget",
                    error_code=ToolErrorCode.TIME_BUDGET_EXCEEDED,
                    canonical_key_hash=effective_key,
                )
                raise ToolBudgetExceededError(ToolErrorCode.TIME_BUDGET_EXCEEDED)
        else:
            effective_key = canonical_key

        seen_count = self._canonical_call_counts.get(effective_key, 0)
        if seen_count >= self._config.max_identical_calls:
            self._duplicate_rejections += 1
            self._append_audit_locked(
                tool=tool_name.value,
                outcome="rejected_duplicate",
                error_code=ToolErrorCode.DUPLICATE_CALL_LIMIT,
                canonical_key_hash=effective_key,
            )
            raise ToolBudgetExceededError(ToolErrorCode.DUPLICATE_CALL_LIMIT)

        # Atomic reservation: failed admitted attempts keep their reserved budget consumed.
        self._admitted_attempts += 1
        self._admitted_by_tool[tool_name.value] += 1
        self._canonical_call_counts[effective_key] = seen_count + 1
        return effective_key

    @staticmethod
    def _verify_exact_model_node(obj: Any, expected_cls: type[BaseModel]) -> dict[str, Any]:
        """Verify an exact Pydantic model node has no bypass fields or injected attributes."""
        if type(obj) is not expected_cls:
            raise ToolEvidenceStoreLimitError(ToolErrorCode.EVIDENCE_INTEGRITY_ERROR)
        if obj.model_extra:
            raise ToolEvidenceStoreLimitError(ToolErrorCode.EVIDENCE_INTEGRITY_ERROR)
        expected_fields = set(expected_cls.model_fields.keys())
        if set(obj.__dict__.keys()) != expected_fields:
            raise ToolEvidenceStoreLimitError(ToolErrorCode.EVIDENCE_INTEGRITY_ERROR)
        if not obj.__pydantic_fields_set__.issubset(expected_fields):
            raise ToolEvidenceStoreLimitError(ToolErrorCode.EVIDENCE_INTEGRITY_ERROR)
        return {field: obj.__dict__[field] for field in expected_cls.model_fields}

    @classmethod
    def _extract_verified_evidence_payload(cls, evidence: Any) -> dict[str, Any]:
        """Recursively verify EvidenceRecord and nested models without silently dropping extras."""
        ev_dict = cls._verify_exact_model_node(evidence, EvidenceRecord)

        # Nested parameters
        raw_params = ev_dict["parameters"]
        if not isinstance(raw_params, list):
            raise ToolEvidenceStoreLimitError(ToolErrorCode.EVIDENCE_INTEGRITY_ERROR)
        ev_dict["parameters"] = [
            cls._verify_exact_model_node(param, TypedParameter) for param in raw_params
        ]

        # Nested QueryResult + ResultColumns + rows
        res_dict = cls._verify_exact_model_node(ev_dict["result"], QueryResult)
        raw_cols = res_dict["columns"]
        if not isinstance(raw_cols, list):
            raise ToolEvidenceStoreLimitError(ToolErrorCode.EVIDENCE_INTEGRITY_ERROR)
        res_dict["columns"] = [cls._verify_exact_model_node(col, ResultColumn) for col in raw_cols]
        raw_rows = res_dict["rows"]
        if not isinstance(raw_rows, list):
            raise ToolEvidenceStoreLimitError(ToolErrorCode.EVIDENCE_INTEGRITY_ERROR)
        verified_rows: list[dict[str, Any]] = []
        for row in raw_rows:
            if type(row) is not dict:
                raise ToolEvidenceStoreLimitError(ToolErrorCode.EVIDENCE_INTEGRITY_ERROR)
            clean_row: dict[str, Any] = {}
            for k, v in row.items():
                if not isinstance(k, str):
                    raise ToolEvidenceStoreLimitError(ToolErrorCode.EVIDENCE_INTEGRITY_ERROR)
                if isinstance(v, float) and not math.isfinite(v):
                    raise ToolEvidenceStoreLimitError(ToolErrorCode.EVIDENCE_INTEGRITY_ERROR)
                clean_row[k] = v
            verified_rows.append(clean_row)
        res_dict["rows"] = verified_rows
        ev_dict["result"] = res_dict

        # Nested ExecutionPolicyMetadata & optional ValidationMetadata
        ev_dict["policy"] = cls._verify_exact_model_node(ev_dict["policy"], ExecutionPolicyMetadata)
        if ev_dict["validation"] is not None:
            ev_dict["validation"] = cls._verify_exact_model_node(
                ev_dict["validation"], ValidationMetadata
            )

        # Warnings and precision_limitations must be strict lists of strings.
        for list_field in ("warnings", "precision_limitations"):
            items = ev_dict[list_field]
            if not isinstance(items, list) or any(not isinstance(s, str) for s in items):
                raise ToolEvidenceStoreLimitError(ToolErrorCode.EVIDENCE_INTEGRITY_ERROR)
            ev_dict[list_field] = list(items)

        return ev_dict

    def _validate_evidence_integrity_locked(
        self, evidence: EvidenceRecord
    ) -> tuple[EvidenceRecord, int]:
        verified_payload = self._extract_verified_evidence_payload(evidence)
        try:
            snapshot = EvidenceRecord.model_validate(verified_payload)
        except (ValidationError, ValueError, TypeError) as exc:
            raise ToolEvidenceStoreLimitError(ToolErrorCode.EVIDENCE_INTEGRITY_ERROR) from exc

        if not snapshot.evidence_id or not snapshot.evidence_id.strip():
            raise ToolEvidenceStoreLimitError(ToolErrorCode.EVIDENCE_INTEGRITY_ERROR)
        if (
            snapshot.dataset_fingerprint != self._dataset_fingerprint
            or snapshot.dataset_profile_id != self._dataset_profile_id
        ):
            raise ToolEvidenceStoreLimitError(ToolErrorCode.EVIDENCE_INTEGRITY_ERROR)
        if snapshot.evidence_id in self._evidence_by_id:
            raise ToolEvidenceStoreLimitError(ToolErrorCode.EVIDENCE_INTEGRITY_ERROR)

        # Deterministic JSON serialized-byte accounting (not exact Python heap memory).
        serialized_bytes = utf8_byte_length(snapshot.model_dump_json())
        return snapshot, serialized_bytes

    def _check_evidence_capacity_locked(self, serialized_bytes: int) -> None:
        if len(self._evidence_by_id) + 1 > self._config.max_evidence_records:
            raise ToolEvidenceStoreLimitError(ToolErrorCode.EVIDENCE_STORE_LIMIT_EXCEEDED)
        if self._evidence_total_bytes + serialized_bytes > self._config.max_total_evidence_bytes:
            raise ToolEvidenceStoreLimitError(ToolErrorCode.EVIDENCE_STORE_LIMIT_EXCEEDED)

    def _commit_evidence_locked(
        self, snapshot: EvidenceRecord, serialized_bytes: int
    ) -> EvidenceRecord:
        """Retain a validated defensive snapshot in the authoritative store without eviction."""
        if snapshot.evidence_id in self._evidence_by_id:
            raise ToolEvidenceStoreLimitError(ToolErrorCode.EVIDENCE_INTEGRITY_ERROR)
        self._check_evidence_capacity_locked(serialized_bytes)

        self._evidence_by_id[snapshot.evidence_id] = snapshot.model_copy(deep=True)
        self._evidence_total_bytes += serialized_bytes
        return snapshot

    def _run_serialized_operation(
        self,
        *,
        tool_name: AnalyticalToolName,
        canonical_key: str,
        operation_fn: Callable[[AnalyticalSession], tuple[EvidenceRecord, Any]],
        serialize_fn: Callable[
            [EvidenceRecord, Any, ToolExecutionConfig], tuple[dict[str, Any], str, int]
        ],
        canonical_key_fn: Callable[[AnalyticalSession], str] | None = None,
    ) -> tuple[EvidenceRecord, dict[str, Any], str, int]:
        """Internal top-level locked execution sequence used by datasense.tools.executors.

        Acquires `self._lock` exactly once across admission, analytical execution, integrity
        verification, bounded serialization, and authoritative evidence retention. Process-control
        exceptions (`KeyboardInterrupt`, `SystemExit`) are never caught or converted; they still
        release `self._lock`, keep admitted budget consumed, and increment
        `interrupted_admitted_attempts` so counter conservation holds across all exit paths.
        """
        with self._lock:
            effective_key = self._admit_and_reserve_locked(
                tool_name=tool_name,
                canonical_key=canonical_key,
                canonical_key_fn=canonical_key_fn,
            )

            accounted = False
            try:
                try:
                    evidence, aux_result = operation_fn(self._session)
                except Exception as exc:
                    self._failed_admitted_attempts += 1
                    accounted = True
                    from datasense.tools.exceptions import classify_analytical_exception

                    code = classify_analytical_exception(exc)
                    self._append_audit_locked(
                        tool=tool_name.value,
                        outcome="failed_execution",
                        error_code=code,
                        canonical_key_hash=effective_key,
                    )
                    raise

                # Verify evidence integrity & dataset identity first.
                try:
                    snapshot, evidence_bytes = self._validate_evidence_integrity_locked(evidence)
                except ToolEvidenceStoreLimitError as exc:
                    self._failed_admitted_attempts += 1
                    self._evidence_store_failures += 1
                    accounted = True
                    self._append_audit_locked(
                        tool=tool_name.value,
                        outcome="failed_evidence_store",
                        error_code=exc.error_code,
                        canonical_key_hash=effective_key,
                    )
                    raise

                self._successful_computations += 1

                # Construct bounded LLM-facing envelope BEFORE committing to store so a payload
                # overflow leaves the authoritative store clean and never creates dangling IDs.
                try:
                    payload, serialized_json, serialized_bytes = serialize_fn(
                        snapshot, aux_result, self._config
                    )
                except Exception as exc:
                    self._failed_admitted_attempts += 1
                    self._serialization_failures += 1
                    accounted = True
                    from datasense.tools.exceptions import classify_analytical_exception

                    code = classify_analytical_exception(exc)
                    self._append_audit_locked(
                        tool=tool_name.value,
                        outcome="failed_serialization",
                        error_code=code,
                        canonical_key_hash=effective_key,
                    )
                    raise

                # Check capacity and retain defensive snapshot authoritatively BEFORE returning ok.
                try:
                    stored = self._commit_evidence_locked(snapshot, evidence_bytes)
                except ToolEvidenceStoreLimitError as exc:
                    self._failed_admitted_attempts += 1
                    self._evidence_store_failures += 1
                    accounted = True
                    self._append_audit_locked(
                        tool=tool_name.value,
                        outcome="failed_evidence_store",
                        error_code=exc.error_code,
                        canonical_key_hash=effective_key,
                    )
                    raise

                self._successful_responses += 1
                accounted = True
                self._append_audit_locked(
                    tool=tool_name.value,
                    outcome="success",
                    evidence_id=stored.evidence_id,
                    canonical_key_hash=effective_key,
                )
                return stored.model_copy(deep=True), payload, serialized_json, serialized_bytes
            finally:
                if not accounted:
                    self._interrupted_admitted_attempts += 1
                    self._append_audit_locked(
                        tool=tool_name.value,
                        outcome="interrupted_execution",
                        error_code=None,
                        canonical_key_hash=effective_key,
                    )

    def has_evidence(self, evidence_id: str) -> bool:
        """Return True when evidence_id is retained in the authoritative store."""
        if not isinstance(evidence_id, str) or not evidence_id:
            return False
        with self._lock:
            return evidence_id in self._evidence_by_id

    def get_evidence(self, evidence_id: str) -> EvidenceRecord | None:
        """Return a defensive deep-copy snapshot of retained EvidenceRecord, or None."""
        if not isinstance(evidence_id, str) or not evidence_id:
            return None
        with self._lock:
            record = self._evidence_by_id.get(evidence_id)
            return record.model_copy(deep=True) if record is not None else None

    def list_evidence(self) -> list[EvidenceRecord]:
        """Return defensive deep-copy snapshots of all retained EvidenceRecords in order."""
        with self._lock:
            return [record.model_copy(deep=True) for record in self._evidence_by_id.values()]

    def list_evidence_ids(self) -> tuple[str, ...]:
        """Return an immutable insertion-ordered tuple of retained evidence IDs."""
        with self._lock:
            return tuple(self._evidence_by_id.keys())

    def get_dataset_profile(self) -> DatasetProfile:
        """Return a defensive copy of the bound session's DatasetProfile while active & open."""
        with self._lock:
            if self._released:
                raise ToolBudgetExceededError(ToolErrorCode.CONTEXT_RELEASED)
            if self._session.is_closed:
                raise ToolSessionError("Bound AnalyticalSession is closed.")
            return self._session.profile

    def get_dataset_schema(self) -> DatasetSchema:
        """Return a defensive deep copy of the bound session's DatasetSchema while active & open."""
        with self._lock:
            if self._released:
                raise ToolBudgetExceededError(ToolErrorCode.CONTEXT_RELEASED)
            if self._session.is_closed:
                raise ToolSessionError("Bound AnalyticalSession is closed.")
            return self._session.schema

    def get_canonical_call_count(self, canonical_key: str) -> int:
        """Return the admitted call count for a canonical request key (read-only)."""
        if not isinstance(canonical_key, str) or not canonical_key:
            return 0
        with self._lock:
            return self._canonical_call_counts.get(canonical_key, 0)

    def get_counters(self) -> ToolBudgetCounters:
        """Return an immutable snapshot of deterministic execution counters."""
        with self._lock:
            return ToolBudgetCounters(
                validated_requests_received=self._validated_requests_received,
                validation_failures=self._validation_failures,
                unknown_tool_requests=self._unknown_tool_requests,
                admitted_attempts=self._admitted_attempts,
                admitted_attempts_by_tool=dict(self._admitted_by_tool),
                successful_computations=self._successful_computations,
                successful_responses=self._successful_responses,
                failed_admitted_attempts=self._failed_admitted_attempts,
                interrupted_admitted_attempts=self._interrupted_admitted_attempts,
                duplicate_rejections=self._duplicate_rejections,
                total_budget_rejections=self._total_budget_rejections,
                per_tool_budget_rejections=self._per_tool_budget_rejections,
                time_budget_rejections=self._time_budget_rejections,
                released_context_rejections=self._released_context_rejections,
                closed_session_rejections=self._closed_session_rejections,
                evidence_store_failures=self._evidence_store_failures,
                serialization_failures=self._serialization_failures,
                evidence_record_count=len(self._evidence_by_id),
                evidence_total_bytes=self._evidence_total_bytes,
                audit_record_count=len(self._audit_records),
                audit_records_dropped=self._audit_records_dropped,
                elapsed_seconds=self._elapsed_seconds_locked(),
            )

    def get_audit_log(self) -> list[ToolAuditRecord]:
        """Return a shallow copy of frozen sanitized ToolAuditRecord entries."""
        with self._lock:
            return list(self._audit_records)
