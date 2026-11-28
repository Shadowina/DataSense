"""Strict Pydantic input, output, and Flow state models for Phase 2.3.3 / 2.3.4.

Explicit validation limits (documented constants):
- `DatasetDescription`:
  - `dataset_name`: nonblank string, 1..128 chars, no control characters.
  - `row_count`: strict non-negative integer, 0..10_000_000_000 (rejects bool/float/str).
  - `columns`: 1..100 nonblank strings, each 1..128 chars, no control characters,
    no duplicate column names (exact or case-insensitive).
- `DatasetAssessment`:
  - `dataset_type`: nonblank string, 1..100 chars, no control characters.
  - `summary`: nonblank string, 1..1000 chars, no NUL/disallowed control characters.
  - `suggested_analyses`: 1..10 nonblank strings, each 1..300 chars, unique (case-insensitive).
  - `limitations`: 1..10 nonblank strings, each 1..300 chars, unique (case-insensitive).
- `DatasetAssessmentFlowState` (Phase 2.3.4):
  - `id`: nonblank workflow identifier string, 1..128 chars (defaults to UUID4; satisfies
    CrewAI `1.15.45` `Flow` structured-state `id` requirement without importing CrewAI).
  - `dataset_description`: validated, defensively copied `DatasetDescription`.
  - `status`: `FlowExecutionStatus` (`PENDING`, `RUNNING`, `COMPLETED`, `FAILED`).
  - `assessment`: optional validated, defensively copied `DatasetAssessment`.
  - `failure`: optional sanitized `FlowFailureInfo` (never stores credentials, prompts,
    raw provider messages, raw model outputs, raw exceptions, or tracebacks).
  - State transition strategy: `DatasetAssessmentFlowState` is frozen (`extra="forbid"`).
    Atomic multi-field transitions (`PENDING -> RUNNING`, `RUNNING -> COMPLETED`,
    `PENDING | RUNNING -> FAILED`) are performed by constructing a brand-new, fully
    validated state instance via `transition_to_running()`, `transition_to_completed()`,
    and `transition_to_failed()`, then replacing `Flow._state` atomically.

Schema validity vs. semantic correctness:
- Passing `DatasetAssessment` validation guarantees only structural, type, length, and
  cardinality compliance. It does NOT guarantee semantic accuracy, analytical soundness,
  or that an LLM refrained from hallucinating beyond the supplied metadata; downstream
  verification and deterministic analytical tools remain required in production workflows.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from datasense.orchestration.exceptions import (
    OrchestrationInputError,
    OrchestrationOutputError,
    OrchestrationStateError,
)

MAX_DATASET_NAME_LENGTH = 128
MAX_ROW_COUNT = 10_000_000_000
MIN_COLUMNS = 1
MAX_COLUMNS = 100
MAX_COLUMN_NAME_LENGTH = 128

MAX_DATASET_TYPE_LENGTH = 100
MAX_SUMMARY_LENGTH = 1000
MIN_SUGGESTED_ANALYSES = 1
MAX_SUGGESTED_ANALYSES = 10
MAX_SUGGESTED_ANALYSIS_LENGTH = 300
MIN_LIMITATIONS = 1
MAX_LIMITATIONS = 10
MAX_LIMITATION_LENGTH = 300

MAX_FLOW_ID_LENGTH = 128
MAX_FAILURE_CODE_LENGTH = 100
MAX_FAILURE_TYPE_LENGTH = 100
MAX_FAILURE_REASON_LENGTH = 100
MAX_FAILURE_MESSAGE_LENGTH = 500


def _has_control_chars(value: str, *, allow_newlines: bool = False) -> bool:
    for ch in value:
        code = ord(ch)
        if allow_newlines and ch in ("\n", "\r", "\t"):
            continue
        if code < 32 or code == 127:
            return True
    return False


def _validate_bounded_text(
    value: Any,
    *,
    field_name: str,
    max_length: int,
    allow_newlines: bool = False,
) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    if _has_control_chars(value, allow_newlines=allow_newlines):
        raise ValueError(f"{field_name} must not contain control characters.")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be blank.")
    if len(stripped) > max_length:
        raise ValueError(f"{field_name} must be at most {max_length} characters.")
    return stripped


def _validate_bounded_unique_str_list(
    value: Any,
    *,
    field_name: str,
    min_items: int,
    max_items: int,
    max_item_length: int,
) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list of strings.")
    if not (min_items <= len(value) <= max_items):
        raise ValueError(f"{field_name} must contain between {min_items} and {max_items} items.")

    normalized: list[str] = []
    seen_casefold: set[str] = set()
    for item in value:
        clean = _validate_bounded_text(
            item,
            field_name=f"{field_name} item",
            max_length=max_item_length,
            allow_newlines=False,
        )
        folded = clean.casefold()
        if folded in seen_casefold:
            raise ValueError(f"{field_name} must not contain duplicate entries.")
        seen_casefold.add(folded)
        normalized.append(clean)
    return normalized


class DatasetDescription(BaseModel):
    """Frozen, strictly validated synthetic dataset metadata input."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    dataset_name: str
    row_count: int
    columns: list[str]

    @field_validator("dataset_name", mode="before")
    @classmethod
    def _validate_dataset_name(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="dataset_name",
            max_length=MAX_DATASET_NAME_LENGTH,
        )

    @field_validator("row_count", mode="before")
    @classmethod
    def _validate_row_count(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("row_count must be a non-negative integer.")
        if not (0 <= value <= MAX_ROW_COUNT):
            raise ValueError(f"row_count must be between 0 and {MAX_ROW_COUNT}.")
        return value

    @field_validator("columns", mode="before")
    @classmethod
    def _validate_columns(cls, value: Any) -> list[str]:
        return _validate_bounded_unique_str_list(
            value,
            field_name="columns",
            min_items=MIN_COLUMNS,
            max_items=MAX_COLUMNS,
            max_item_length=MAX_COLUMN_NAME_LENGTH,
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> DatasetDescription:
        """Sanitized public boundary for programmatic `DatasetDescription` construction.

        Never propagates raw Pydantic `ValidationError`, raw input values, arbitrary
        extra-field keys, or sensitive `__cause__`/`__context__` chains.
        """
        if not isinstance(data, Mapping):
            raise OrchestrationInputError(
                "Dataset description input must be a mapping.",
                details={"reason": "invalid_input_mapping"},
            )

        invalid_known: set[str] = set()
        has_unexpected = False
        try:
            return cls(**data)
        except ValidationError as exc:
            for err in exc.errors(include_input=False):
                loc = err.get("loc")
                if loc:
                    field_name = str(loc[0])
                    if field_name in cls.model_fields:
                        invalid_known.add(field_name)
                    else:
                        has_unexpected = True
                else:
                    has_unexpected = True

        details: dict[str, Any] = {}
        if invalid_known:
            details["invalid_fields"] = sorted(invalid_known)
        if has_unexpected:
            details["has_unexpected_fields"] = True
        raise OrchestrationInputError("Invalid dataset description input.", details=details)


class DatasetAssessment(BaseModel):
    """Frozen, strictly validated metadata-only assessment returned by the smoke crew.

    Represents a metadata-only assessment and must not claim that actual dataset rows
    were inspected or contain fabricated numerical findings or confidence scores.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    dataset_type: str
    summary: str
    suggested_analyses: list[str]
    limitations: list[str]

    @field_validator("dataset_type", mode="before")
    @classmethod
    def _validate_dataset_type(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="dataset_type",
            max_length=MAX_DATASET_TYPE_LENGTH,
        )

    @field_validator("summary", mode="before")
    @classmethod
    def _validate_summary(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="summary",
            max_length=MAX_SUMMARY_LENGTH,
            allow_newlines=True,
        )

    @field_validator("suggested_analyses", mode="before")
    @classmethod
    def _validate_suggested_analyses(cls, value: Any) -> list[str]:
        return _validate_bounded_unique_str_list(
            value,
            field_name="suggested_analyses",
            min_items=MIN_SUGGESTED_ANALYSES,
            max_items=MAX_SUGGESTED_ANALYSES,
            max_item_length=MAX_SUGGESTED_ANALYSIS_LENGTH,
        )

    @field_validator("limitations", mode="before")
    @classmethod
    def _validate_limitations(cls, value: Any) -> list[str]:
        return _validate_bounded_unique_str_list(
            value,
            field_name="limitations",
            min_items=MIN_LIMITATIONS,
            max_items=MAX_LIMITATIONS,
            max_item_length=MAX_LIMITATION_LENGTH,
        )


def _extract_strict_model_payload(
    instance: BaseModel,
    model_cls: type[BaseModel],
    *,
    list_fields: frozenset[str] = frozenset(),
) -> tuple[dict[str, Any] | None, str | None]:
    """Inspect a Pydantic model instance for bypass-constructed extra/missing attributes.

    Returns `(payload, None)` when all expected fields are present with no extra fields or
    attributes, cloning any listed mutable list fields. Returns `(None, reason)` otherwise.
    """
    if getattr(instance, "model_extra", None):
        return None, "unexpected_fields"

    expected_keys = set(model_cls.model_fields.keys())
    raw_dict = getattr(instance, "__dict__", {})
    if set(raw_dict.keys()) - expected_keys:
        return None, "unexpected_fields"
    if not expected_keys.issubset(raw_dict.keys()):
        return None, "incomplete_fields"

    payload: dict[str, Any] = {}
    for field_name in expected_keys:
        val = raw_dict[field_name]
        if field_name in list_fields and isinstance(val, list):
            payload[field_name] = list(val)
        else:
            payload[field_name] = val
    return payload, None


def _collect_sanitized_validation_details(
    exc: ValidationError,
    model_cls: type[BaseModel],
    *,
    reason: str,
) -> dict[str, Any]:
    invalid_known: set[str] = set()
    has_unexpected = False
    for err in exc.errors(include_input=False):
        loc = err.get("loc")
        if loc:
            field_name = str(loc[0])
            if field_name in model_cls.model_fields:
                invalid_known.add(field_name)
            else:
                has_unexpected = True
        else:
            has_unexpected = True
    details: dict[str, Any] = {"reason": reason}
    if invalid_known:
        details["invalid_fields"] = sorted(invalid_known)
    if has_unexpected:
        details["has_unexpected_fields"] = True
    return details


def revalidate_dataset_description(value: Any) -> DatasetDescription:
    """Independently revalidate and defensively copy a `DatasetDescription` instance.

    Rejects wrong types, unexpected extra fields/attributes, missing fields, and
    bypass-constructed (`model_construct`) or post-construction-mutated invalid lists.
    Always returns a fresh `DatasetDescription` with a newly copied `columns` list.
    """
    if not isinstance(value, DatasetDescription):
        raise OrchestrationInputError(
            "description must be a validated DatasetDescription instance.",
            details={"reason": "invalid_description_type"},
        )

    payload, err_kind = _extract_strict_model_payload(
        value, DatasetDescription, list_fields=frozenset({"columns"})
    )
    if err_kind == "unexpected_fields":
        raise OrchestrationInputError(
            "DatasetDescription input contained unexpected extra fields.",
            details={"reason": "unexpected_input_fields"},
        )
    if err_kind == "incomplete_fields" or payload is None:
        raise OrchestrationInputError(
            "DatasetDescription input is missing required fields.",
            details={"reason": "incomplete_description"},
        )

    failure_details: dict[str, Any] | None = None
    try:
        return DatasetDescription.model_validate(payload)
    except ValidationError as exc:
        failure_details = _collect_sanitized_validation_details(
            exc, DatasetDescription, reason="invalid_description"
        )

    raise OrchestrationInputError(
        "DatasetDescription input failed independent schema revalidation.",
        details=failure_details,
    )


def revalidate_dataset_assessment(value: Any) -> DatasetAssessment:
    """Independently revalidate and defensively copy a `DatasetAssessment` instance.

    Rejects wrong types, unexpected extra fields/attributes, missing fields, and
    bypass-constructed (`model_construct`) or post-construction-mutated invalid lists.
    Always returns a fresh `DatasetAssessment` with newly copied list fields.
    """
    if not isinstance(value, DatasetAssessment):
        raise OrchestrationOutputError(
            "Workflow assessment must be a validated DatasetAssessment instance.",
            details={
                "reason": "unexpected_output_type",
                "actual_type": type(value).__name__,
            },
        )

    payload, err_kind = _extract_strict_model_payload(
        value,
        DatasetAssessment,
        list_fields=frozenset({"suggested_analyses", "limitations"}),
    )
    if err_kind == "unexpected_fields":
        raise OrchestrationOutputError(
            "Structured DatasetAssessment output contained unexpected extra fields.",
            details={"reason": "unexpected_output_fields"},
        )
    if err_kind == "incomplete_fields" or payload is None:
        raise OrchestrationOutputError(
            "Structured DatasetAssessment output is missing required fields.",
            details={"reason": "incomplete_structured_output"},
        )

    failure_details: dict[str, Any] | None = None
    try:
        return DatasetAssessment.model_validate(payload)
    except ValidationError as exc:
        failure_details = _collect_sanitized_validation_details(
            exc, DatasetAssessment, reason="invalid_structured_output"
        )

    raise OrchestrationOutputError(
        "Structured DatasetAssessment output failed independent schema revalidation.",
        details=failure_details,
    )


class FlowExecutionStatus(StrEnum):
    """Explicit lifecycle statuses for the Phase 2.3.4 dataset assessment smoke Flow."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


_VALID_FLOW_STATUS_STRINGS = frozenset(member.value for member in FlowExecutionStatus)
_TERMINAL_FLOW_STATUSES = frozenset({FlowExecutionStatus.COMPLETED, FlowExecutionStatus.FAILED})


class FlowFailureInfo(BaseModel):
    """Sanitized, scalar-only failure metadata recorded in terminal `FAILED` Flow state.

    Never stores raw provider exceptions, tracebacks, API keys, raw prompts, raw model
    responses, or dataset rows.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    error_code: str
    error_type: str
    message: str
    reason: str | None = None
    http_status: int | None = None

    @field_validator("error_code", mode="before")
    @classmethod
    def _validate_error_code(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="error_code",
            max_length=MAX_FAILURE_CODE_LENGTH,
        )

    @field_validator("error_type", mode="before")
    @classmethod
    def _validate_error_type(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="error_type",
            max_length=MAX_FAILURE_TYPE_LENGTH,
        )

    @field_validator("message", mode="before")
    @classmethod
    def _validate_message(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="message",
            max_length=MAX_FAILURE_MESSAGE_LENGTH,
        )

    @field_validator("reason", mode="before")
    @classmethod
    def _validate_reason(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_bounded_text(
            value,
            field_name="reason",
            max_length=MAX_FAILURE_REASON_LENGTH,
        )

    @field_validator("http_status", mode="before")
    @classmethod
    def _validate_http_status(cls, value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("http_status must be an integer between 100 and 599.")
        if not (100 <= value <= 599):
            raise ValueError("http_status must be between 100 and 599.")
        return value


def revalidate_flow_failure(value: Any) -> FlowFailureInfo:
    """Independently revalidate a `FlowFailureInfo` instance."""
    if not isinstance(value, FlowFailureInfo):
        raise OrchestrationStateError(
            "Workflow failure metadata must be a validated FlowFailureInfo instance.",
            details={"reason": "invalid_failure_info_type"},
        )

    payload, err_kind = _extract_strict_model_payload(value, FlowFailureInfo)
    if err_kind == "unexpected_fields":
        raise OrchestrationStateError(
            "Workflow failure metadata contained unexpected extra fields.",
            details={"reason": "unexpected_failure_fields"},
        )
    if err_kind == "incomplete_fields" or payload is None:
        raise OrchestrationStateError(
            "Workflow failure metadata is missing required fields.",
            details={"reason": "incomplete_failure_info"},
        )

    failure_details: dict[str, Any] | None = None
    try:
        return FlowFailureInfo.model_validate(payload)
    except ValidationError as exc:
        failure_details = _collect_sanitized_validation_details(
            exc, FlowFailureInfo, reason="invalid_failure_info"
        )

    raise OrchestrationStateError(
        "Workflow failure metadata failed independent schema revalidation.",
        details=failure_details,
    )


class DatasetAssessmentFlowState(BaseModel):
    """Frozen, strictly validated structured state for the dataset assessment smoke Flow.

    State transition strategy:
    - Individual attribute mutation is disabled (`frozen=True`, `extra="forbid"`).
    - Because multi-field invariants couple `status` with `assessment` and `failure`,
      mutating fields one attribute at a time (even with `validate_assignment=True`)
      cannot perform atomic transitions.
    - All lifecycle transitions (`transition_to_running`, `transition_to_completed`,
      `transition_to_failed`) validate the current state, enforce the allowed transition
      graph, defensively copy/revalidate nested models, and construct a brand-new
      validated `DatasetAssessmentFlowState` atomically.
    - The `id` field satisfies CrewAI `1.15.45`'s structured Flow state requirement
      directly while keeping this module free of CrewAI imports.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    id: str = Field(default_factory=lambda: str(uuid4()))
    dataset_description: DatasetDescription
    status: FlowExecutionStatus = FlowExecutionStatus.PENDING
    assessment: DatasetAssessment | None = None
    failure: FlowFailureInfo | None = None

    @field_validator("id", mode="before")
    @classmethod
    def _validate_id(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="id",
            max_length=MAX_FLOW_ID_LENGTH,
        )

    @field_validator("status", mode="before")
    @classmethod
    def _validate_status(cls, value: Any) -> FlowExecutionStatus:
        if isinstance(value, FlowExecutionStatus):
            return value
        if isinstance(value, str) and value in _VALID_FLOW_STATUS_STRINGS:
            return FlowExecutionStatus(value)
        raise ValueError("status must be one of: PENDING, RUNNING, COMPLETED, FAILED.")

    @field_validator("dataset_description", mode="before")
    @classmethod
    def _validate_dataset_description(cls, value: Any) -> DatasetDescription:
        if isinstance(value, DatasetDescription):
            payload, err_kind = _extract_strict_model_payload(
                value, DatasetDescription, list_fields=frozenset({"columns"})
            )
            if err_kind is not None or payload is None:
                raise ValueError("dataset_description has unexpected or missing fields.")
            return DatasetDescription.model_validate(payload)
        if isinstance(value, Mapping):
            copied = dict(value)
            if isinstance(copied.get("columns"), list):
                copied["columns"] = list(copied["columns"])
            return DatasetDescription.model_validate(copied)
        raise ValueError("dataset_description must be a DatasetDescription instance.")

    @field_validator("assessment", mode="before")
    @classmethod
    def _validate_assessment(cls, value: Any) -> DatasetAssessment | None:
        if value is None:
            return None
        if isinstance(value, DatasetAssessment):
            payload, err_kind = _extract_strict_model_payload(
                value,
                DatasetAssessment,
                list_fields=frozenset({"suggested_analyses", "limitations"}),
            )
            if err_kind is not None or payload is None:
                raise ValueError("assessment has unexpected or missing fields.")
            return DatasetAssessment.model_validate(payload)
        if isinstance(value, Mapping):
            copied = dict(value)
            for list_key in ("suggested_analyses", "limitations"):
                if isinstance(copied.get(list_key), list):
                    copied[list_key] = list(copied[list_key])
            return DatasetAssessment.model_validate(copied)
        raise ValueError("assessment must be a DatasetAssessment instance or None.")

    @field_validator("failure", mode="before")
    @classmethod
    def _validate_failure(cls, value: Any) -> FlowFailureInfo | None:
        if value is None:
            return None
        if isinstance(value, FlowFailureInfo):
            payload, err_kind = _extract_strict_model_payload(value, FlowFailureInfo)
            if err_kind is not None or payload is None:
                raise ValueError("failure has unexpected or missing fields.")
            return FlowFailureInfo.model_validate(payload)
        if isinstance(value, Mapping):
            return FlowFailureInfo.model_validate(dict(value))
        raise ValueError("failure must be a FlowFailureInfo instance or None.")

    @model_validator(mode="after")
    def _validate_lifecycle_invariants(self) -> DatasetAssessmentFlowState:
        if self.status in (FlowExecutionStatus.PENDING, FlowExecutionStatus.RUNNING):
            if self.assessment is not None:
                raise ValueError(
                    f"State with status {self.status.value} must not contain an assessment."
                )
            if self.failure is not None:
                raise ValueError(
                    f"State with status {self.status.value} must not contain failure information."
                )
        elif self.status is FlowExecutionStatus.COMPLETED:
            if self.assessment is None:
                raise ValueError("COMPLETED state requires a validated assessment.")
            if self.failure is not None:
                raise ValueError("COMPLETED state must not contain failure information.")
        elif self.status is FlowExecutionStatus.FAILED:
            if self.failure is None:
                raise ValueError("FAILED state requires sanitized failure information.")
            if self.assessment is not None:
                raise ValueError("FAILED state must not contain an assessment.")
        return self

    @property
    def is_terminal(self) -> bool:
        return self.status in _TERMINAL_FLOW_STATUSES

    def to_snapshot(self) -> DatasetAssessmentFlowState:
        """Return a freshly validated, defensively copied snapshot with no shared mutable lists."""
        return revalidate_flow_state(self)

    def transition_to_running(self) -> DatasetAssessmentFlowState:
        """Atomically transition `PENDING -> RUNNING`."""
        current = revalidate_flow_state(self)
        if current.status is not FlowExecutionStatus.PENDING:
            raise OrchestrationStateError(
                f"Cannot transition workflow state from {current.status.value} to RUNNING.",
                details={
                    "reason": "invalid_state_transition",
                    "from_status": current.status.value,
                    "to_status": FlowExecutionStatus.RUNNING.value,
                },
            )
        return DatasetAssessmentFlowState(
            id=current.id,
            dataset_description=revalidate_dataset_description(current.dataset_description),
            status=FlowExecutionStatus.RUNNING,
            assessment=None,
            failure=None,
        )

    def transition_to_completed(
        self,
        assessment: DatasetAssessment,
    ) -> DatasetAssessmentFlowState:
        """Atomically transition `RUNNING -> COMPLETED` with a validated assessment."""
        current = revalidate_flow_state(self)
        if current.status is not FlowExecutionStatus.RUNNING:
            raise OrchestrationStateError(
                f"Cannot transition workflow state from {current.status.value} to COMPLETED.",
                details={
                    "reason": "invalid_state_transition",
                    "from_status": current.status.value,
                    "to_status": FlowExecutionStatus.COMPLETED.value,
                },
            )
        validated_assessment = revalidate_dataset_assessment(assessment)
        return DatasetAssessmentFlowState(
            id=current.id,
            dataset_description=revalidate_dataset_description(current.dataset_description),
            status=FlowExecutionStatus.COMPLETED,
            assessment=validated_assessment,
            failure=None,
        )

    def transition_to_failed(
        self,
        failure: FlowFailureInfo,
    ) -> DatasetAssessmentFlowState:
        """Atomically transition `PENDING | RUNNING -> FAILED` with sanitized failure metadata."""
        current = revalidate_flow_state(self)
        if current.status not in (FlowExecutionStatus.PENDING, FlowExecutionStatus.RUNNING):
            raise OrchestrationStateError(
                f"Cannot transition workflow state from {current.status.value} to FAILED.",
                details={
                    "reason": "invalid_state_transition",
                    "from_status": current.status.value,
                    "to_status": FlowExecutionStatus.FAILED.value,
                },
            )
        validated_failure = revalidate_flow_failure(failure)
        return DatasetAssessmentFlowState(
            id=current.id,
            dataset_description=revalidate_dataset_description(current.dataset_description),
            status=FlowExecutionStatus.FAILED,
            assessment=None,
            failure=validated_failure,
        )


def revalidate_flow_state(value: Any) -> DatasetAssessmentFlowState:
    """Independently revalidate and defensively copy a `DatasetAssessmentFlowState` instance."""
    if not isinstance(value, DatasetAssessmentFlowState):
        raise OrchestrationStateError(
            "Workflow state must be a validated DatasetAssessmentFlowState instance.",
            details={
                "reason": "invalid_state_type",
                "actual_type": type(value).__name__,
            },
        )

    payload, err_kind = _extract_strict_model_payload(value, DatasetAssessmentFlowState)
    if err_kind == "unexpected_fields":
        raise OrchestrationStateError(
            "Workflow state contained unexpected extra fields.",
            details={"reason": "unexpected_state_fields"},
        )
    if err_kind == "incomplete_fields" or payload is None:
        raise OrchestrationStateError(
            "Workflow state is missing required fields.",
            details={"reason": "incomplete_state"},
        )

    # Independently revalidate nested models to preserve specific error classification
    # and ensure fresh copies of all nested lists.
    validated_description = revalidate_dataset_description(payload["dataset_description"])
    validated_assessment = (
        revalidate_dataset_assessment(payload["assessment"])
        if payload["assessment"] is not None
        else None
    )
    validated_failure = (
        revalidate_flow_failure(payload["failure"]) if payload["failure"] is not None else None
    )

    rebuilt_payload = {
        "id": payload["id"],
        "dataset_description": validated_description,
        "status": payload["status"],
        "assessment": validated_assessment,
        "failure": validated_failure,
    }
    failure_details: dict[str, Any] | None = None
    try:
        return DatasetAssessmentFlowState.model_validate(rebuilt_payload)
    except ValidationError as exc:
        failure_details = _collect_sanitized_validation_details(
            exc, DatasetAssessmentFlowState, reason="invalid_flow_state"
        )

    raise OrchestrationStateError(
        "Workflow state failed independent schema revalidation.",
        details=failure_details,
    )
