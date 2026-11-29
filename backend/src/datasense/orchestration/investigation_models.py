"""Strict Pydantic models for the Phase 2.4.5 bounded analytical investigation harness.

Zero CrewAI imports:
- Importing this module does NOT import `crewai`, read credentials, touch the filesystem,
  or perform network requests.
- Separates untrusted model-produced `CandidateInvestigationOutput` from deterministically
  verified `VerifiedInvestigationOutcome` and structurally segregates `unverified_model_narrative`.
- Enforces strict frozen models (`extra="forbid"`, `hide_input_in_errors=True`), independent
  bypass-construction revalidation, and atomic guarded lifecycle transitions:
  `PENDING -> RUNNING -> VERIFYING -> COMPLETED` and `PENDING | RUNNING | VERIFYING -> FAILED`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    Strict,
    ValidationError,
    field_validator,
    model_validator,
)

from datasense.analytics.models import EvidenceRecord
from datasense.llm.budget import (
    ProviderRequestBudgetConfig,
    ProviderRequestCounters,
    revalidate_provider_request_budget_config,
)
from datasense.orchestration.exceptions import (
    OrchestrationInputError,
    OrchestrationOutputError,
    OrchestrationStateError,
)
from datasense.orchestration.models import (
    MAX_FAILURE_CODE_LENGTH,
    MAX_FAILURE_MESSAGE_LENGTH,
    MAX_FAILURE_REASON_LENGTH,
    MAX_FLOW_ID_LENGTH,
    FlowFailureInfo,
    _collect_sanitized_validation_details,
    _extract_strict_model_payload,
    _validate_bounded_text,
    _validate_bounded_unique_str_list,
    revalidate_flow_failure,
)
from datasense.tools.config import (
    APPROVED_ANALYTICAL_TOOLS,
    AnalyticalToolName,
    ToolExecutionConfig,
    revalidate_tool_execution_config,
)
from datasense.tools.exceptions import ToolConfigurationError

MAX_QUESTION_LENGTH = 1000
MAX_CLAIM_LABEL_LENGTH = 200
MAX_EVIDENCE_ID_LENGTH = 128
MAX_COLUMN_IDENTIFIER_LENGTH = 128
MAX_CLAIM_STRING_VALUE_LENGTH = 2048
MAX_CANDIDATE_CLAIMS = 25
MAX_NARRATIVE_LENGTH = 2000
MAX_INVESTIGATION_LIMITATIONS = 20
MAX_INVESTIGATION_LIMITATION_LENGTH = 400
MAX_RENDERED_STATEMENT_LENGTH = 600
MAX_TOOL_FAILURES_RETAINED = 64

DEFAULT_INVESTIGATION_MAX_ITER = 10
MIN_INVESTIGATION_MAX_ITER = 1
MAX_INVESTIGATION_MAX_ITER = 30

DEFAULT_FLOAT_ABS_TOLERANCE = 1e-9
DEFAULT_FLOAT_REL_TOLERANCE = 1e-6
MAX_FLOAT_ABS_TOLERANCE = 1e-3
MAX_FLOAT_REL_TOLERANCE = 1e-2

VERIFICATION_SCOPE_NOTICE = (
    "Deterministic verification checks factual alignment of supported claim types "
    "(scalar_value: scalar result of the cited query, not automatically a dataset-wide "
    "aggregate; tabular_cell: exact cell of the cited query result; top_ranked_cell: "
    "unique non-null rank-1 value within the cited query's non-truncated ordered eligible "
    "result, never automatically dataset-wide) against authoritative DuckDB EvidenceRecords "
    "retained during this investigation. Float comparison tolerances (default 1e-9 abs / "
    "1e-6 rel) are a provisional numerical comparison policy for finite floats only (exact "
    "integers, exact_int_string, and decimal_string require exact matching). Verification "
    "does NOT certify statistical methodology, causal inference, or unverified_model_narrative."
)

_EXACT_INT_STR_RE = re.compile(r"^-?[0-9]+$")
_ISO_DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")

StrictClaimScalarValue = (
    Annotated[bool, Strict()]
    | Annotated[int, Strict()]
    | Annotated[float, Strict()]
    | Annotated[str, Strict()]
    | None
)


class InvestigationStatus(StrEnum):
    """Explicit lifecycle statuses for the Phase 2.4.5 analytical investigation Flow."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    VERIFYING = "VERIFYING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


_VALID_INVESTIGATION_STATUS_STRINGS = frozenset(member.value for member in InvestigationStatus)
_TERMINAL_INVESTIGATION_STATUSES = frozenset(
    {InvestigationStatus.COMPLETED, InvestigationStatus.FAILED}
)


class ClaimType(StrEnum):
    """Supported deterministic verification claim categories (Phase 2.4.5)."""

    SCALAR_VALUE = "scalar_value"
    TABULAR_CELL = "tabular_cell"
    TOP_RANKED_CELL = "top_ranked_cell"


class RankingScope(StrEnum):
    """Explicitly verified ranking scope for a `top_ranked_cell` finding."""

    CITED_QUERY_RESULT = "cited_query_result"
    FILTERED_QUERY_RESULT = "filtered_query_result"
    SINGLE_ROW_CITED_QUERY_RESULT = "single_row_cited_query_result"
    FILTERED_SINGLE_ROW_QUERY_RESULT = "filtered_single_row_query_result"


class ClaimValueType(StrEnum):
    """Explicit value representation tags aligned with authoritative QueryResult columns."""

    INT = "int"
    EXACT_INT_STRING = "exact_int_string"
    DECIMAL_STRING = "decimal_string"
    FLOAT = "float"
    BOOL = "bool"
    STR = "str"
    ISO_DATE = "iso_date"
    ISO_DATETIME = "iso_datetime"
    NULL = "null"


def _validate_strict_finite_float_bounds(
    value: Any,
    *,
    field_name: str,
    min_inclusive: float,
    max_inclusive: float,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{field_name} must be a finite number between {min_inclusive} and {max_inclusive}."
        )
    fval = float(value)
    if not math.isfinite(fval) or not (min_inclusive <= fval <= max_inclusive):
        raise ValueError(
            f"{field_name} must be a finite number between {min_inclusive} and {max_inclusive}."
        )
    return fval


def _validate_scalar_claim_value(value: Any, *, field_name: str) -> bool | int | float | str | None:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field_name} must be a finite float.")
        return value
    if isinstance(value, str):
        if "\x00" in value:
            raise ValueError(f"{field_name} must not contain NUL bytes.")
        if len(value) > MAX_CLAIM_STRING_VALUE_LENGTH:
            raise ValueError(
                f"{field_name} must be at most {MAX_CLAIM_STRING_VALUE_LENGTH} characters."
            )
        return value
    raise ValueError(f"{field_name} must be a bool, int, finite float, string, or null.")


def _validate_exact_decimal_string(raw: str) -> str:
    if not raw or raw != raw.strip():
        raise ValueError("decimal_string value must not be blank or padded with whitespace.")
    try:
        parsed = Decimal(raw)
    except InvalidOperation as exc:
        raise ValueError("decimal_string value must be a valid finite decimal string.") from exc
    if not parsed.is_finite():
        raise ValueError("decimal_string value must be finite.")
    return raw


def _validate_iso_date_string(raw: str) -> str:
    if not _ISO_DATE_RE.match(raw):
        raise ValueError("iso_date value must be formatted as YYYY-MM-DD.")
    try:
        date.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError("iso_date value must be a valid calendar date.") from exc
    return raw


def _validate_iso_datetime_string(raw: str) -> str:
    if "T" not in raw and " " not in raw:
        raise ValueError("iso_datetime value must include date and time components.")
    try:
        datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError("iso_datetime value must be a valid ISO-8601 datetime.") from exc
    return raw


class InvestigationQuestionInput(BaseModel):
    """Frozen, strictly validated analytical question input for one investigation."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    question: str

    @field_validator("question", mode="before")
    @classmethod
    def _validate_question(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="question",
            max_length=MAX_QUESTION_LENGTH,
            allow_newlines=True,
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> InvestigationQuestionInput:
        if not isinstance(data, Mapping):
            raise OrchestrationInputError(
                "Investigation input must be a mapping.",
                details={"reason": "invalid_input_mapping"},
            )
        failure_details: dict[str, Any] | None = None
        try:
            return cls(**data)
        except ValidationError as exc:
            failure_details = _collect_sanitized_validation_details(
                exc, cls, reason="invalid_investigation_input"
            )
        raise OrchestrationInputError(
            "Invalid investigation question input.", details=failure_details
        )


def revalidate_investigation_input(value: Any) -> InvestigationQuestionInput:
    """Independently revalidate an `InvestigationQuestionInput` or question string."""
    if isinstance(value, str):
        failure_details: dict[str, Any] | None = None
        try:
            return InvestigationQuestionInput(question=value)
        except ValidationError as exc:
            failure_details = _collect_sanitized_validation_details(
                exc, InvestigationQuestionInput, reason="invalid_investigation_input"
            )
        raise OrchestrationInputError(
            "Investigation question failed validation.",
            details=failure_details,
        )

    if type(value) is not InvestigationQuestionInput:
        raise OrchestrationInputError(
            "question must be a nonblank string or validated InvestigationQuestionInput.",
            details={"reason": "invalid_investigation_input_type"},
        )

    payload, err_kind = _extract_strict_model_payload(value, InvestigationQuestionInput)
    if err_kind == "unexpected_fields":
        raise OrchestrationInputError(
            "InvestigationQuestionInput contained unexpected extra fields.",
            details={"reason": "unexpected_input_fields"},
        )
    if err_kind == "incomplete_fields" or payload is None:
        raise OrchestrationInputError(
            "InvestigationQuestionInput is missing required fields.",
            details={"reason": "incomplete_investigation_input"},
        )

    failure_details = None
    try:
        return InvestigationQuestionInput.model_validate(payload)
    except ValidationError as exc:
        failure_details = _collect_sanitized_validation_details(
            exc, InvestigationQuestionInput, reason="invalid_investigation_input"
        )
    raise OrchestrationInputError(
        "InvestigationQuestionInput failed independent schema revalidation.",
        details=failure_details,
    )


class InvestigationConfig(BaseModel):
    """Frozen, application-owned configuration for the bounded analytical harness."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    provider_budget: ProviderRequestBudgetConfig = Field(
        default_factory=ProviderRequestBudgetConfig
    )
    tool_config: ToolExecutionConfig = Field(default_factory=ToolExecutionConfig)
    enabled_tools: tuple[AnalyticalToolName, ...] | None = None
    max_iter: int = DEFAULT_INVESTIGATION_MAX_ITER
    fail_fast_on_context_overflow: bool = True
    float_abs_tolerance: float = DEFAULT_FLOAT_ABS_TOLERANCE
    float_rel_tolerance: float = DEFAULT_FLOAT_REL_TOLERANCE

    @field_validator("provider_budget", mode="before")
    @classmethod
    def _validate_provider_budget(cls, value: Any) -> ProviderRequestBudgetConfig:
        if isinstance(value, ProviderRequestBudgetConfig):
            return revalidate_provider_request_budget_config(value)
        if isinstance(value, Mapping):
            return ProviderRequestBudgetConfig.model_validate(dict(value))
        raise ValueError("provider_budget must be a ProviderRequestBudgetConfig or mapping.")

    @field_validator("tool_config", mode="before")
    @classmethod
    def _validate_tool_config(cls, value: Any) -> ToolExecutionConfig:
        if isinstance(value, ToolExecutionConfig):
            return revalidate_tool_execution_config(value)
        if isinstance(value, Mapping):
            return ToolExecutionConfig.model_validate(dict(value))
        raise ValueError("tool_config must be a ToolExecutionConfig or mapping.")

    @field_validator("enabled_tools", mode="before")
    @classmethod
    def _validate_enabled_tools(cls, value: Any) -> tuple[AnalyticalToolName, ...] | None:
        if value is None:
            return None
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise ValueError("enabled_tools must be None or a non-empty sequence of tool names.")
        if len(value) == 0:
            raise ValueError("enabled_tools must include at least one approved tool.")
        resolved: list[AnalyticalToolName] = []
        seen: set[AnalyticalToolName] = set()
        for item in value:
            if isinstance(item, AnalyticalToolName):
                tool_name = item
            elif isinstance(item, str):
                tool_name = AnalyticalToolName(item)
            else:
                raise ValueError("enabled_tools entries must be AnalyticalToolName values.")
            if tool_name not in APPROVED_ANALYTICAL_TOOLS:
                raise ValueError("enabled_tools contains an unapproved tool.")
            if tool_name in seen:
                raise ValueError("enabled_tools must not contain duplicate tool names.")
            seen.add(tool_name)
            resolved.append(tool_name)
        return tuple(resolved)

    @field_validator("max_iter", mode="before")
    @classmethod
    def _validate_max_iter(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                f"max_iter must be an integer between {MIN_INVESTIGATION_MAX_ITER} "
                f"and {MAX_INVESTIGATION_MAX_ITER}."
            )
        if not (MIN_INVESTIGATION_MAX_ITER <= value <= MAX_INVESTIGATION_MAX_ITER):
            raise ValueError(
                f"max_iter must be between {MIN_INVESTIGATION_MAX_ITER} "
                f"and {MAX_INVESTIGATION_MAX_ITER}."
            )
        return value

    @field_validator("fail_fast_on_context_overflow", mode="before")
    @classmethod
    def _validate_fail_fast(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError("fail_fast_on_context_overflow must be a boolean.")
        return value

    @field_validator("float_abs_tolerance", mode="before")
    @classmethod
    def _validate_float_abs_tolerance(cls, value: Any) -> float:
        return _validate_strict_finite_float_bounds(
            value,
            field_name="float_abs_tolerance",
            min_inclusive=0.0,
            max_inclusive=MAX_FLOAT_ABS_TOLERANCE,
        )

    @field_validator("float_rel_tolerance", mode="before")
    @classmethod
    def _validate_float_rel_tolerance(cls, value: Any) -> float:
        return _validate_strict_finite_float_bounds(
            value,
            field_name="float_rel_tolerance",
            min_inclusive=0.0,
            max_inclusive=MAX_FLOAT_REL_TOLERANCE,
        )

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> InvestigationConfig:
        if not isinstance(mapping, Mapping):
            raise OrchestrationInputError(
                "Investigation configuration must be a mapping.",
                details={"reason": "invalid_investigation_config"},
            )
        failed = False
        try:
            return cls.model_validate(dict(mapping))
        except (ValidationError, ValueError, TypeError, ToolConfigurationError):
            failed = True
        if failed:
            raise OrchestrationInputError(
                "Invalid InvestigationConfig: check field names, types, and bounds.",
                details={"reason": "invalid_investigation_config"},
            )
        raise OrchestrationInputError(
            "Invalid InvestigationConfig.",
            details={"reason": "invalid_investigation_config"},
        )


def revalidate_investigation_config(config: Any) -> InvestigationConfig:
    """Independently revalidate an `InvestigationConfig` against bypass construction."""
    if type(config) is not InvestigationConfig:
        raise OrchestrationInputError(
            "config must be a validated InvestigationConfig instance.",
            details={"reason": "invalid_investigation_config_type"},
        )
    payload, err_kind = _extract_strict_model_payload(config, InvestigationConfig)
    if err_kind is not None or payload is None:
        raise OrchestrationInputError(
            "InvestigationConfig failed strict structural integrity validation.",
            details={"reason": "invalid_investigation_config"},
        )
    failed = False
    try:
        rebuilt = {
            "provider_budget": revalidate_provider_request_budget_config(
                payload["provider_budget"]
            ),
            "tool_config": revalidate_tool_execution_config(payload["tool_config"]),
            "enabled_tools": (
                tuple(payload["enabled_tools"])
                if isinstance(payload["enabled_tools"], (list, tuple))
                else payload["enabled_tools"]
            ),
            "max_iter": payload["max_iter"],
            "fail_fast_on_context_overflow": payload["fail_fast_on_context_overflow"],
            "float_abs_tolerance": payload["float_abs_tolerance"],
            "float_rel_tolerance": payload["float_rel_tolerance"],
        }
        return InvestigationConfig.model_validate(rebuilt)
    except Exception:
        failed = True
    if failed:
        raise OrchestrationInputError(
            "InvestigationConfig failed independent schema revalidation.",
            details={"reason": "invalid_investigation_config"},
        )
    raise OrchestrationInputError(
        "InvestigationConfig failed validation.",
        details={"reason": "invalid_investigation_config"},
    )


class CandidateEvidenceClaim(BaseModel):
    """Single structured model-proposed claim referencing an authoritative EvidenceRecord."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    claim_type: ClaimType
    label: str
    evidence_id: str
    column: str
    row_index: int = 0
    row_key_column: str | None = None
    row_key_value: StrictClaimScalarValue = None
    rank_direction: Literal["asc", "desc"] | None = None
    value_type: ClaimValueType
    claimed_value: StrictClaimScalarValue = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_float_int_input(cls, data: Any) -> Any:
        # Allow JSON integer literal (e.g. 0 or 1) when value_type explicitly declares float,
        # without ever permitting bool or string coercion.
        if isinstance(data, Mapping):
            raw_vtype = data.get("value_type")
            raw_val = data.get("claimed_value")
            if (
                raw_vtype in (ClaimValueType.FLOAT, ClaimValueType.FLOAT.value)
                and type(raw_val) is int
            ):
                copied = dict(data)
                copied["claimed_value"] = float(raw_val)
                return copied
        return data

    @field_validator("claim_type", mode="before")
    @classmethod
    def _validate_claim_type(cls, value: Any) -> ClaimType:
        if isinstance(value, ClaimType):
            return value
        if isinstance(value, str):
            try:
                return ClaimType(value)
            except ValueError as exc:
                raise ValueError("Unsupported claim_type.") from exc
        raise ValueError("claim_type must be a supported ClaimType.")

    @field_validator("value_type", mode="before")
    @classmethod
    def _validate_value_type(cls, value: Any) -> ClaimValueType:
        if isinstance(value, ClaimValueType):
            return value
        if isinstance(value, str):
            try:
                return ClaimValueType(value)
            except ValueError as exc:
                raise ValueError("Unsupported value_type.") from exc
        raise ValueError("value_type must be a supported ClaimValueType.")

    @field_validator("label", mode="before")
    @classmethod
    def _validate_label(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="label",
            max_length=MAX_CLAIM_LABEL_LENGTH,
        )

    @field_validator("evidence_id", mode="before")
    @classmethod
    def _validate_evidence_id(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="evidence_id",
            max_length=MAX_EVIDENCE_ID_LENGTH,
        )

    @field_validator("column", mode="before")
    @classmethod
    def _validate_column(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="column",
            max_length=MAX_COLUMN_IDENTIFIER_LENGTH,
        )

    @field_validator("row_index", mode="before")
    @classmethod
    def _validate_row_index(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("row_index must be a non-negative integer.")
        return value

    @field_validator("row_key_column", mode="before")
    @classmethod
    def _validate_row_key_column(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_bounded_text(
            value,
            field_name="row_key_column",
            max_length=MAX_COLUMN_IDENTIFIER_LENGTH,
        )

    @field_validator("row_key_value", mode="before")
    @classmethod
    def _validate_row_key_value(cls, value: Any) -> bool | int | float | str | None:
        return _validate_scalar_claim_value(value, field_name="row_key_value")

    @field_validator("claimed_value", mode="before")
    @classmethod
    def _validate_claimed_value(cls, value: Any) -> bool | int | float | str | None:
        return _validate_scalar_claim_value(value, field_name="claimed_value")

    @model_validator(mode="after")
    def _validate_claim_consistency(self) -> CandidateEvidenceClaim:
        if self.row_key_column is None and self.row_key_value is not None:
            raise ValueError("row_key_value cannot be supplied without row_key_column.")

        if self.claim_type is ClaimType.SCALAR_VALUE:
            if self.row_index != 0:
                raise ValueError("scalar_value claims must use row_index=0.")
            if self.rank_direction is not None:
                raise ValueError("scalar_value claims must not set rank_direction.")
            if self.row_key_column is not None or self.row_key_value is not None:
                raise ValueError("scalar_value claims must not set row_key_column/row_key_value.")
        elif self.claim_type is ClaimType.TABULAR_CELL:
            if self.rank_direction is not None:
                raise ValueError("tabular_cell claims must not set rank_direction.")
        elif self.claim_type is ClaimType.TOP_RANKED_CELL:
            if self.rank_direction not in ("asc", "desc"):
                raise ValueError("top_ranked_cell claims require rank_direction ('asc' or 'desc').")
            if self.row_index != 0:
                raise ValueError("top_ranked_cell claims must reference top-ranked row_index=0.")

        val = self.claimed_value
        vtype = self.value_type
        if vtype is ClaimValueType.NULL:
            if val is not None:
                raise ValueError("claimed_value must be null when value_type is 'null'.")
        elif vtype is ClaimValueType.BOOL:
            if not isinstance(val, bool):
                raise ValueError("claimed_value must be a boolean when value_type is 'bool'.")
        elif vtype is ClaimValueType.INT:
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError("claimed_value must be an integer when value_type is 'int'.")
        elif vtype is ClaimValueType.FLOAT:
            if isinstance(val, bool) or not isinstance(val, float) or not math.isfinite(val):
                raise ValueError("claimed_value must be a finite float when value_type is 'float'.")
        elif vtype is ClaimValueType.EXACT_INT_STRING:
            if not isinstance(val, str) or not _EXACT_INT_STR_RE.match(val):
                raise ValueError(
                    "claimed_value must be a base-10 integer string for 'exact_int_string'."
                )
        elif vtype is ClaimValueType.DECIMAL_STRING:
            if not isinstance(val, str):
                raise ValueError("claimed_value must be a string for 'decimal_string'.")
            _validate_exact_decimal_string(val)
        elif vtype is ClaimValueType.STR:
            if not isinstance(val, str):
                raise ValueError("claimed_value must be a string when value_type is 'str'.")
        elif vtype is ClaimValueType.ISO_DATE:
            if not isinstance(val, str):
                raise ValueError("claimed_value must be a YYYY-MM-DD string for 'iso_date'.")
            _validate_iso_date_string(val)
        elif vtype is ClaimValueType.ISO_DATETIME:
            if not isinstance(val, str):
                raise ValueError("claimed_value must be an ISO-8601 string for 'iso_datetime'.")
            _validate_iso_datetime_string(val)
        return self


class CandidateInvestigationOutput(BaseModel):
    """Untrusted structured output produced by the analytical agent before verification."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    answer_status: Literal["answered", "insufficient_evidence", "unsupported"]
    candidate_claims: list[CandidateEvidenceClaim] = Field(default_factory=list)
    unverified_narrative: str
    limitations: list[str] = Field(default_factory=list)

    @field_validator("candidate_claims", mode="before")
    @classmethod
    def _validate_candidate_claims(cls, value: Any) -> list[Any]:
        if not isinstance(value, list):
            raise ValueError("candidate_claims must be a list.")
        if len(value) > MAX_CANDIDATE_CLAIMS:
            raise ValueError(f"candidate_claims must contain at most {MAX_CANDIDATE_CLAIMS} items.")
        return list(value)

    @field_validator("unverified_narrative", mode="before")
    @classmethod
    def _validate_narrative(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="unverified_narrative",
            max_length=MAX_NARRATIVE_LENGTH,
            allow_newlines=True,
        )

    @field_validator("limitations", mode="before")
    @classmethod
    def _validate_limitations(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("limitations must be a list of strings.")
        if len(value) == 0:
            return []
        return _validate_bounded_unique_str_list(
            value,
            field_name="limitations",
            min_items=1,
            max_items=MAX_INVESTIGATION_LIMITATIONS,
            max_item_length=MAX_INVESTIGATION_LIMITATION_LENGTH,
        )

    @model_validator(mode="after")
    def _validate_status_claims(self) -> CandidateInvestigationOutput:
        if self.answer_status == "answered" and len(self.candidate_claims) == 0:
            raise ValueError("answer_status='answered' requires at least one candidate claim.")
        return self


def revalidate_candidate_output(value: Any) -> CandidateInvestigationOutput:
    """Independently revalidate a `CandidateInvestigationOutput` against bypass construction."""
    if type(value) is not CandidateInvestigationOutput:
        raise OrchestrationOutputError(
            "Candidate investigation output must be a validated CandidateInvestigationOutput.",
            details={
                "reason": "unexpected_output_type",
                "actual_type": type(value).__name__,
            },
        )
    payload, err_kind = _extract_strict_model_payload(
        value,
        CandidateInvestigationOutput,
        list_fields=frozenset({"candidate_claims", "limitations"}),
    )
    if err_kind == "unexpected_fields":
        raise OrchestrationOutputError(
            "Candidate investigation output contained unexpected extra fields.",
            details={"reason": "unexpected_output_fields"},
        )
    if err_kind == "incomplete_fields" or payload is None:
        raise OrchestrationOutputError(
            "Candidate investigation output is missing required fields.",
            details={"reason": "incomplete_structured_output"},
        )

    raw_claims = payload["candidate_claims"]
    if not isinstance(raw_claims, list):
        raise OrchestrationOutputError(
            "Candidate investigation output has invalid candidate_claims.",
            details={"reason": "invalid_structured_output"},
        )
    rebuilt_claims: list[dict[str, Any]] = []
    for item in raw_claims:
        if type(item) is not CandidateEvidenceClaim:
            raise OrchestrationOutputError(
                "Candidate claim has unexpected type.",
                details={"reason": "invalid_structured_output"},
            )
        claim_payload, claim_err = _extract_strict_model_payload(item, CandidateEvidenceClaim)
        if claim_err is not None or claim_payload is None:
            raise OrchestrationOutputError(
                "Candidate claim contained unexpected or missing fields.",
                details={"reason": "unexpected_output_fields"},
            )
        rebuilt_claims.append(claim_payload)

    rebuilt = dict(payload)
    rebuilt["candidate_claims"] = rebuilt_claims
    failure_details: dict[str, Any] | None = None
    try:
        return CandidateInvestigationOutput.model_validate(rebuilt)
    except ValidationError as exc:
        failure_details = _collect_sanitized_validation_details(
            exc, CandidateInvestigationOutput, reason="invalid_structured_output"
        )
    raise OrchestrationOutputError(
        "Candidate investigation output failed independent schema revalidation.",
        details=failure_details,
    )


class EvidenceReferenceSummary(BaseModel):
    """Sanitized authoritative evidence metadata cited by verified findings."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    evidence_id: str
    operation_type: str
    dataset_fingerprint: str
    dataset_profile_id: str
    query_fingerprint: str
    returned_row_count: int = Field(ge=0)
    truncated: bool
    warnings: list[str] = Field(default_factory=list)
    precision_limitations: list[str] = Field(default_factory=list)


class VerifiedAnalyticalFinding(BaseModel):
    """Deterministically verified analytical finding backed by an authoritative EvidenceRecord.

    `verified_value` and `row_key_value` always reflect authoritative `EvidenceRecord` values
    rather than slightly approximate model-supplied values.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    claim_type: ClaimType
    label: str
    evidence_id: str
    operation_type: str
    column: str
    row_index: int = Field(ge=0)
    row_key_column: str | None = None
    row_key_value: StrictClaimScalarValue = None
    rank_direction: Literal["asc", "desc"] | None = None
    ranking_scope: RankingScope | None = None
    value_type: ClaimValueType
    verified_value: StrictClaimScalarValue = None
    rendered_statement: str
    evidence_truncated: bool
    evidence_warnings: list[str] = Field(default_factory=list)
    precision_limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_ranking_scope_alignment(self) -> VerifiedAnalyticalFinding:
        if self.claim_type is ClaimType.TOP_RANKED_CELL:
            if self.ranking_scope is None or self.rank_direction not in ("asc", "desc"):
                raise ValueError(
                    "top_ranked_cell findings require both rank_direction and ranking_scope."
                )
        elif self.ranking_scope is not None:
            raise ValueError("ranking_scope is only permitted on top_ranked_cell findings.")
        return self


class SanitizedToolFailureSummary(BaseModel):
    """Allowlisted, sanitized summary of one CrewAI tool failure (never contains tool_args)."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    tool_name: str
    code: str
    reason: str
    message: str
    retryable: bool

    @field_validator("tool_name", mode="before")
    @classmethod
    def _validate_tool_name(cls, value: Any) -> str:
        return _validate_bounded_text(value, field_name="tool_name", max_length=64)

    @field_validator("code", mode="before")
    @classmethod
    def _validate_code(cls, value: Any) -> str:
        return _validate_bounded_text(value, field_name="code", max_length=MAX_FAILURE_CODE_LENGTH)

    @field_validator("reason", mode="before")
    @classmethod
    def _validate_reason(cls, value: Any) -> str:
        return _validate_bounded_text(
            value, field_name="reason", max_length=MAX_FAILURE_REASON_LENGTH
        )

    @field_validator("message", mode="before")
    @classmethod
    def _validate_message(cls, value: Any) -> str:
        return _validate_bounded_text(
            value, field_name="message", max_length=MAX_FAILURE_MESSAGE_LENGTH
        )

    @field_validator("retryable", mode="before")
    @classmethod
    def _validate_retryable(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError("retryable must be a boolean.")
        return value


class InvestigationExecutionMetrics(BaseModel):
    """Sanitized provider-request and tool-execution accounting for one investigation."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    provider: ProviderRequestCounters
    tool_calls_requested_by_model: int = Field(ge=0)
    tool_calls_rejected_pre_admission: int = Field(ge=0)
    tool_calls_admitted: int = Field(ge=0)
    tool_calls_succeeded: int = Field(ge=0)
    tool_calls_failed_admitted: int = Field(ge=0)
    tool_calls_interrupted: int = Field(ge=0)
    tool_calls_by_tool: dict[str, int]
    evidence_records_retained: int = Field(ge=0)
    evidence_total_bytes: int = Field(ge=0)
    recoverable_tool_failures: int = Field(ge=0)
    native_tool_calling_verified: bool


class VerifiedInvestigationOutcome(BaseModel):
    """Deterministically verified analytical investigation result with bounded evidence snapshots.

    Retains defensive deep-copy snapshots of the exact authoritative `EvidenceRecord`s cited by
    `verified_findings` (bounded by `ToolExecutionConfig` evidence store limits) so callers can
    inspect full reproducible evidence after `run_analytical_investigation()` releases its owned
    `AnalyticalToolContext`. Never exposes raw context, session, SDK client, or CrewAI objects.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    answer_status: Literal["answered", "insufficient_evidence", "unsupported"]
    dataset_fingerprint: str
    dataset_profile_id: str
    verified_findings: list[VerifiedAnalyticalFinding] = Field(default_factory=list)
    evidence_references: list[EvidenceReferenceSummary] = Field(default_factory=list)
    evidence_records: list[EvidenceRecord] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    verification_scope_notice: str = VERIFICATION_SCOPE_NOTICE
    unverified_model_narrative: str

    @model_validator(mode="after")
    def _validate_verified_invariants(self) -> VerifiedInvestigationOutcome:
        if self.answer_status == "answered" and len(self.verified_findings) == 0:
            raise ValueError("Verified 'answered' outcome requires at least one verified finding.")

        ref_ids = [ref.evidence_id for ref in self.evidence_references]
        if len(ref_ids) != len(set(ref_ids)):
            raise ValueError("evidence_references must not contain duplicate evidence_id values.")

        rec_ids = [rec.evidence_id for rec in self.evidence_records]
        if len(rec_ids) != len(set(rec_ids)):
            raise ValueError("evidence_records must not contain duplicate evidence_id values.")

        if set(ref_ids) != set(rec_ids):
            raise ValueError(
                "evidence_records must match evidence_references 1-to-1 by evidence_id."
            )

        for rec in self.evidence_records:
            if (
                rec.dataset_fingerprint != self.dataset_fingerprint
                or rec.dataset_profile_id != self.dataset_profile_id
            ):
                raise ValueError(
                    "Retained EvidenceRecord dataset identity does not match outcome identity."
                )

        referenced_ids = set(ref_ids)
        for finding in self.verified_findings:
            if finding.evidence_id not in referenced_ids:
                raise ValueError(
                    "Every verified finding must reference an entry in evidence_references and "
                    "evidence_records."
                )
        return self

    def get_evidence(self, evidence_id: str) -> EvidenceRecord | None:
        """Return a defensive deep-copy snapshot of a cited authoritative EvidenceRecord."""
        if not isinstance(evidence_id, str) or not evidence_id:
            return None
        for rec in self.evidence_records:
            if rec.evidence_id == evidence_id:
                return rec.model_copy(deep=True)
        return None


class AnalyticalInvestigationFlowState(BaseModel):
    """Frozen, strictly validated structured Flow state for bounded analytical investigations.

    Lifecycle transition graph:
    - `PENDING -> RUNNING` (`transition_to_running`)
    - `RUNNING -> VERIFYING` (`transition_to_verifying`)
    - `VERIFYING -> COMPLETED` (`transition_to_completed`)
    - `PENDING | RUNNING | VERIFYING -> FAILED` (`transition_to_failed`)

    Raw `CrewOutput`, raw `TaskOutput.tool_failures`, `tool_args`, API keys, prompts, and
    unverified dataset dumps NEVER enter this state.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    id: str = Field(default_factory=lambda: str(uuid4()))
    question: str
    dataset_fingerprint: str
    dataset_profile_id: str
    status: InvestigationStatus = InvestigationStatus.PENDING
    outcome: VerifiedInvestigationOutcome | None = None
    failure: FlowFailureInfo | None = None
    tool_failures: list[SanitizedToolFailureSummary] = Field(default_factory=list)
    metrics: InvestigationExecutionMetrics | None = None

    @field_validator("id", mode="before")
    @classmethod
    def _validate_id(cls, value: Any) -> str:
        return _validate_bounded_text(value, field_name="id", max_length=MAX_FLOW_ID_LENGTH)

    @field_validator("question", mode="before")
    @classmethod
    def _validate_question(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="question",
            max_length=MAX_QUESTION_LENGTH,
            allow_newlines=True,
        )

    @field_validator("dataset_fingerprint", "dataset_profile_id", mode="before")
    @classmethod
    def _validate_identity(cls, value: Any) -> str:
        return _validate_bounded_text(
            value, field_name="dataset_identity", max_length=MAX_EVIDENCE_ID_LENGTH
        )

    @field_validator("status", mode="before")
    @classmethod
    def _validate_status(cls, value: Any) -> InvestigationStatus:
        if isinstance(value, InvestigationStatus):
            return value
        if isinstance(value, str) and value in _VALID_INVESTIGATION_STATUS_STRINGS:
            return InvestigationStatus(value)
        raise ValueError("status must be one of: PENDING, RUNNING, VERIFYING, COMPLETED, FAILED.")

    @field_validator("tool_failures", mode="before")
    @classmethod
    def _validate_tool_failures(cls, value: Any) -> list[Any]:
        if not isinstance(value, list):
            raise ValueError("tool_failures must be a list.")
        if len(value) > MAX_TOOL_FAILURES_RETAINED:
            raise ValueError(
                f"tool_failures must contain at most {MAX_TOOL_FAILURES_RETAINED} items."
            )
        return list(value)

    @model_validator(mode="after")
    def _validate_lifecycle_invariants(self) -> AnalyticalInvestigationFlowState:
        if self.status in (
            InvestigationStatus.PENDING,
            InvestigationStatus.RUNNING,
            InvestigationStatus.VERIFYING,
        ):
            if self.outcome is not None:
                raise ValueError(
                    f"State with status {self.status.value} must not contain a verified outcome."
                )
            if self.failure is not None:
                raise ValueError(
                    f"State with status {self.status.value} must not contain failure metadata."
                )
        elif self.status is InvestigationStatus.COMPLETED:
            if self.outcome is None:
                raise ValueError("COMPLETED state requires a VerifiedInvestigationOutcome.")
            if self.failure is not None:
                raise ValueError("COMPLETED state must not contain failure metadata.")
            if self.metrics is None:
                raise ValueError("COMPLETED state requires InvestigationExecutionMetrics.")
            if not self.metrics.native_tool_calling_verified:
                raise ValueError("COMPLETED state requires verified native tool calling integrity.")
            if (
                self.outcome.dataset_fingerprint != self.dataset_fingerprint
                or self.outcome.dataset_profile_id != self.dataset_profile_id
            ):
                raise ValueError("Outcome dataset identity does not match Flow state identity.")
        elif self.status is InvestigationStatus.FAILED:
            if self.failure is None:
                raise ValueError("FAILED state requires sanitized FlowFailureInfo.")
            if self.outcome is not None:
                raise ValueError("FAILED state must not contain a verified outcome.")
        return self

    @property
    def is_terminal(self) -> bool:
        return self.status in _TERMINAL_INVESTIGATION_STATUSES

    def get_evidence(self, evidence_id: str) -> EvidenceRecord | None:
        """Return a defensive copy of a cited EvidenceRecord on COMPLETED states, else None.

        Failed or non-terminal investigations do not retain authoritative EvidenceRecords in
        public state; their internal AnalyticalToolContext is released and discarded on cleanup.
        """
        if self.outcome is None:
            return None
        return self.outcome.get_evidence(evidence_id)

    def to_snapshot(self) -> AnalyticalInvestigationFlowState:
        """Return a freshly validated, defensively deep-copied state snapshot."""
        return revalidate_investigation_flow_state(self)

    def transition_to_running(self) -> AnalyticalInvestigationFlowState:
        """Atomically transition `PENDING -> RUNNING`."""
        current = revalidate_investigation_flow_state(self)
        if current.status is not InvestigationStatus.PENDING:
            raise OrchestrationStateError(
                f"Cannot transition investigation state from {current.status.value} to RUNNING.",
                details={
                    "reason": "invalid_state_transition",
                    "from_status": current.status.value,
                    "to_status": InvestigationStatus.RUNNING.value,
                },
            )
        return AnalyticalInvestigationFlowState(
            id=current.id,
            question=current.question,
            dataset_fingerprint=current.dataset_fingerprint,
            dataset_profile_id=current.dataset_profile_id,
            status=InvestigationStatus.RUNNING,
            outcome=None,
            failure=None,
            tool_failures=[],
            metrics=None,
        )

    def transition_to_verifying(
        self,
        *,
        tool_failures: Sequence[SanitizedToolFailureSummary] = (),
        metrics: InvestigationExecutionMetrics,
    ) -> AnalyticalInvestigationFlowState:
        """Atomically transition `RUNNING -> VERIFYING` with sanitized metrics/failures."""
        current = revalidate_investigation_flow_state(self)
        if current.status is not InvestigationStatus.RUNNING:
            raise OrchestrationStateError(
                f"Cannot transition investigation state from {current.status.value} to VERIFYING.",
                details={
                    "reason": "invalid_state_transition",
                    "from_status": current.status.value,
                    "to_status": InvestigationStatus.VERIFYING.value,
                },
            )
        copied_failures = [item.model_copy(deep=True) for item in tool_failures]
        copied_metrics = metrics.model_copy(deep=True)
        return AnalyticalInvestigationFlowState(
            id=current.id,
            question=current.question,
            dataset_fingerprint=current.dataset_fingerprint,
            dataset_profile_id=current.dataset_profile_id,
            status=InvestigationStatus.VERIFYING,
            outcome=None,
            failure=None,
            tool_failures=copied_failures,
            metrics=copied_metrics,
        )

    def transition_to_completed(
        self,
        *,
        outcome: VerifiedInvestigationOutcome,
        tool_failures: Sequence[SanitizedToolFailureSummary] = (),
        metrics: InvestigationExecutionMetrics,
    ) -> AnalyticalInvestigationFlowState:
        """Atomically transition `VERIFYING -> COMPLETED` with verified outcome."""
        current = revalidate_investigation_flow_state(self)
        if current.status is not InvestigationStatus.VERIFYING:
            raise OrchestrationStateError(
                f"Cannot transition investigation state from {current.status.value} to COMPLETED.",
                details={
                    "reason": "invalid_state_transition",
                    "from_status": current.status.value,
                    "to_status": InvestigationStatus.COMPLETED.value,
                },
            )
        return AnalyticalInvestigationFlowState(
            id=current.id,
            question=current.question,
            dataset_fingerprint=current.dataset_fingerprint,
            dataset_profile_id=current.dataset_profile_id,
            status=InvestigationStatus.COMPLETED,
            outcome=outcome.model_copy(deep=True),
            failure=None,
            tool_failures=[item.model_copy(deep=True) for item in tool_failures],
            metrics=metrics.model_copy(deep=True),
        )

    def transition_to_failed(
        self,
        failure: FlowFailureInfo,
        *,
        tool_failures: Sequence[SanitizedToolFailureSummary] | None = None,
        metrics: InvestigationExecutionMetrics | None = None,
    ) -> AnalyticalInvestigationFlowState:
        """Atomically transition `PENDING | RUNNING | VERIFYING -> FAILED`."""
        current = revalidate_investigation_flow_state(self)
        if current.status in _TERMINAL_INVESTIGATION_STATUSES:
            raise OrchestrationStateError(
                f"Cannot transition investigation state from {current.status.value} to FAILED.",
                details={
                    "reason": "invalid_state_transition",
                    "from_status": current.status.value,
                    "to_status": InvestigationStatus.FAILED.value,
                },
            )
        validated_failure = revalidate_flow_failure(failure)
        next_failures = (
            [item.model_copy(deep=True) for item in tool_failures]
            if tool_failures is not None
            else [item.model_copy(deep=True) for item in current.tool_failures]
        )
        next_metrics = (
            metrics.model_copy(deep=True)
            if metrics is not None
            else (current.metrics.model_copy(deep=True) if current.metrics is not None else None)
        )
        return AnalyticalInvestigationFlowState(
            id=current.id,
            question=current.question,
            dataset_fingerprint=current.dataset_fingerprint,
            dataset_profile_id=current.dataset_profile_id,
            status=InvestigationStatus.FAILED,
            outcome=None,
            failure=validated_failure,
            tool_failures=next_failures,
            metrics=next_metrics,
        )


def revalidate_investigation_flow_state(value: Any) -> AnalyticalInvestigationFlowState:
    """Independently revalidate and defensively deep-copy `AnalyticalInvestigationFlowState`."""
    if type(value) is not AnalyticalInvestigationFlowState:
        raise OrchestrationStateError(
            "Investigation state must be a validated AnalyticalInvestigationFlowState instance.",
            details={
                "reason": "invalid_state_type",
                "actual_type": type(value).__name__,
            },
        )
    payload, err_kind = _extract_strict_model_payload(
        value,
        AnalyticalInvestigationFlowState,
        list_fields=frozenset({"tool_failures"}),
    )
    if err_kind == "unexpected_fields":
        raise OrchestrationStateError(
            "Investigation state contained unexpected extra fields.",
            details={"reason": "unexpected_state_fields"},
        )
    if err_kind == "incomplete_fields" or payload is None:
        raise OrchestrationStateError(
            "Investigation state is missing required fields.",
            details={"reason": "incomplete_state"},
        )

    validated_failure = (
        revalidate_flow_failure(payload["failure"]) if payload["failure"] is not None else None
    )

    rebuilt_payload: dict[str, Any] = {
        "id": payload["id"],
        "question": payload["question"],
        "dataset_fingerprint": payload["dataset_fingerprint"],
        "dataset_profile_id": payload["dataset_profile_id"],
        "status": payload["status"],
        "outcome": (
            payload["outcome"].model_copy(deep=True).model_dump(mode="python")
            if isinstance(payload["outcome"], VerifiedInvestigationOutcome)
            else payload["outcome"]
        ),
        "failure": validated_failure,
        "tool_failures": [
            item.model_dump(mode="python")
            if isinstance(item, SanitizedToolFailureSummary)
            else item
            for item in payload["tool_failures"]
        ],
        "metrics": (
            payload["metrics"].model_dump(mode="python")
            if isinstance(payload["metrics"], InvestigationExecutionMetrics)
            else payload["metrics"]
        ),
    }

    failure_details: dict[str, Any] | None = None
    try:
        return AnalyticalInvestigationFlowState.model_validate(rebuilt_payload)
    except ValidationError as exc:
        failure_details = _collect_sanitized_validation_details(
            exc, AnalyticalInvestigationFlowState, reason="invalid_flow_state"
        )
    raise OrchestrationStateError(
        "Investigation state failed independent schema revalidation.",
        details=failure_details,
    )
