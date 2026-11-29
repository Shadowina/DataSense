"""Validated, application-owned execution configuration for datasense.tools (Phase 2.4.2).

Design notes:
- Zero CrewAI imports.
- Configuration models use `frozen=True` and `extra="forbid"`, which prevents attribute
  reassignment on the model instances. As with other DataSense Pydantic models, `frozen=True`
  is not claimed to provide deep runtime immutability for arbitrary nested Python containers;
  nested limits are therefore represented as a frozen `PerToolLimits` model rather than a
  mutable `dict`.
- All numeric fields reject booleans masquerading as integers/floats, strings, and non-finite
  floats (`NaN`, `Infinity`, `-Infinity`).
- Provisional defaults follow `docs/ANALYTICAL_TOOL_DESIGN.md` and will be calibrated during
  Phase 5 evaluation:
  - `max_total_tool_calls = 12`
  - `max_identical_calls = 2`
  - `max_tool_wall_clock_seconds = 60.0` (cooperative admission policy, not hard cancellation)
  - `max_llm_rows = 50`, `max_llm_cell_chars = 256`, `max_llm_payload_bytes = 16_384`
  - `max_evidence_records = 12`, `max_total_evidence_bytes = 8 * 1024 * 1024` (8 MiB,
    conservatively sized at 4x the engine's 2 MiB single-query row-payload cap while bounding
    cumulative serialized evidence across a run).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from datasense.tools.exceptions import ToolConfigurationError


class AnalyticalToolName(StrEnum):
    """Approved analytical tool identifiers matching Gemini function-name constraints."""

    INSPECT_SCHEMA = "inspect_schema"
    COUNT_ROWS = "count_rows"
    GROUPED_AGGREGATION = "grouped_aggregation"
    FILTERED_DESCRIPTIVE_STATS = "filtered_descriptive_stats"
    PEARSON_CORRELATION = "pearson_correlation"
    EXECUTE_VALIDATED_SQL = "execute_validated_sql"


PREDEFINED_ANALYTICAL_TOOLS: frozenset[AnalyticalToolName] = frozenset(
    {
        AnalyticalToolName.INSPECT_SCHEMA,
        AnalyticalToolName.COUNT_ROWS,
        AnalyticalToolName.GROUPED_AGGREGATION,
        AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS,
        AnalyticalToolName.PEARSON_CORRELATION,
    }
)

APPROVED_ANALYTICAL_TOOLS: frozenset[AnalyticalToolName] = frozenset(
    {
        *PREDEFINED_ANALYTICAL_TOOLS,
        AnalyticalToolName.EXECUTE_VALIDATED_SQL,
    }
)

DEFAULT_MAX_TOTAL_TOOL_CALLS = 12
DEFAULT_MAX_IDENTICAL_CALLS = 2
DEFAULT_MAX_TOOL_WALL_CLOCK_SECONDS = 60.0
DEFAULT_MAX_LLM_ROWS = 50
DEFAULT_MAX_LLM_CELL_CHARS = 256
DEFAULT_MAX_LLM_PAYLOAD_BYTES = 16_384
DEFAULT_MAX_EVIDENCE_RECORDS = 12
DEFAULT_MAX_TOTAL_EVIDENCE_BYTES = 8 * 1024 * 1024  # 8 MiB serialized JSON cap
DEFAULT_MAX_AUDIT_RECORDS = 64

MIN_LLM_PAYLOAD_BYTES = 512
MAX_LLM_PAYLOAD_BYTES = 65_536
MIN_TOTAL_EVIDENCE_BYTES = 1024
MAX_TOTAL_EVIDENCE_BYTES = 64 * 1024 * 1024


def _validate_strict_int_range(value: Any, *, name: str, min_value: int, max_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer between {min_value} and {max_value}.")
    if not (min_value <= value <= max_value):
        raise ValueError(f"{name} must be an integer between {min_value} and {max_value}.")
    return value


def _validate_strict_finite_float_range(
    value: Any, *, name: str, min_exclusive: float, max_inclusive: float
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{name} must be a finite number > {min_exclusive} and <= {max_inclusive}."
        )
    fval = float(value)
    if not math.isfinite(fval) or not (min_exclusive < fval <= max_inclusive):
        raise ValueError(
            f"{name} must be a finite number > {min_exclusive} and <= {max_inclusive}."
        )
    return fval


class PerToolLimits(BaseModel):
    """Per-tool admitted execution attempt caps for one analytical investigation run."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    inspect_schema: int = 2
    count_rows: int = 4
    grouped_aggregation: int = 6
    filtered_descriptive_stats: int = 6
    pearson_correlation: int = 4
    execute_validated_sql: int = 4

    @field_validator(
        "inspect_schema",
        "count_rows",
        "grouped_aggregation",
        "filtered_descriptive_stats",
        "pearson_correlation",
        "execute_validated_sql",
        mode="before",
    )
    @classmethod
    def _validate_limit(cls, value: Any) -> int:
        return _validate_strict_int_range(value, name="per_tool_limit", min_value=1, max_value=30)

    def limit_for(self, tool_name: AnalyticalToolName) -> int:
        """Return the configured per-tool limit for an approved AnalyticalToolName."""
        return int(getattr(self, tool_name.value))


class ToolExecutionConfig(BaseModel):
    """Frozen, validated, application-owned configuration for deterministic tool execution."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    max_total_tool_calls: int = DEFAULT_MAX_TOTAL_TOOL_CALLS
    per_tool_limits: PerToolLimits = Field(default_factory=PerToolLimits)
    max_identical_calls: int = DEFAULT_MAX_IDENTICAL_CALLS
    max_tool_wall_clock_seconds: float = DEFAULT_MAX_TOOL_WALL_CLOCK_SECONDS
    max_llm_rows: int = DEFAULT_MAX_LLM_ROWS
    max_llm_cell_chars: int = DEFAULT_MAX_LLM_CELL_CHARS
    max_llm_payload_bytes: int = DEFAULT_MAX_LLM_PAYLOAD_BYTES
    max_evidence_records: int = DEFAULT_MAX_EVIDENCE_RECORDS
    max_total_evidence_bytes: int = DEFAULT_MAX_TOTAL_EVIDENCE_BYTES
    max_audit_records: int = DEFAULT_MAX_AUDIT_RECORDS

    @field_validator("max_total_tool_calls", mode="before")
    @classmethod
    def _validate_max_total_tool_calls(cls, value: Any) -> int:
        return _validate_strict_int_range(
            value, name="max_total_tool_calls", min_value=1, max_value=30
        )

    @field_validator("max_identical_calls", mode="before")
    @classmethod
    def _validate_max_identical_calls(cls, value: Any) -> int:
        return _validate_strict_int_range(
            value, name="max_identical_calls", min_value=1, max_value=10
        )

    @field_validator("max_tool_wall_clock_seconds", mode="before")
    @classmethod
    def _validate_wall_clock(cls, value: Any) -> float:
        return _validate_strict_finite_float_range(
            value,
            name="max_tool_wall_clock_seconds",
            min_exclusive=0.0,
            max_inclusive=600.0,
        )

    @field_validator("max_llm_rows", mode="before")
    @classmethod
    def _validate_max_llm_rows(cls, value: Any) -> int:
        return _validate_strict_int_range(value, name="max_llm_rows", min_value=1, max_value=200)

    @field_validator("max_llm_cell_chars", mode="before")
    @classmethod
    def _validate_max_llm_cell_chars(cls, value: Any) -> int:
        return _validate_strict_int_range(
            value, name="max_llm_cell_chars", min_value=16, max_value=4096
        )

    @field_validator("max_llm_payload_bytes", mode="before")
    @classmethod
    def _validate_max_llm_payload_bytes(cls, value: Any) -> int:
        return _validate_strict_int_range(
            value,
            name="max_llm_payload_bytes",
            min_value=MIN_LLM_PAYLOAD_BYTES,
            max_value=MAX_LLM_PAYLOAD_BYTES,
        )

    @field_validator("max_evidence_records", mode="before")
    @classmethod
    def _validate_max_evidence_records(cls, value: Any) -> int:
        return _validate_strict_int_range(
            value, name="max_evidence_records", min_value=1, max_value=60
        )

    @field_validator("max_total_evidence_bytes", mode="before")
    @classmethod
    def _validate_max_total_evidence_bytes(cls, value: Any) -> int:
        return _validate_strict_int_range(
            value,
            name="max_total_evidence_bytes",
            min_value=MIN_TOTAL_EVIDENCE_BYTES,
            max_value=MAX_TOTAL_EVIDENCE_BYTES,
        )

    @field_validator("max_audit_records", mode="before")
    @classmethod
    def _validate_max_audit_records(cls, value: Any) -> int:
        return _validate_strict_int_range(
            value, name="max_audit_records", min_value=1, max_value=500
        )

    @field_validator("per_tool_limits", mode="before")
    @classmethod
    def _validate_per_tool_limits(cls, value: Any) -> PerToolLimits:
        if isinstance(value, PerToolLimits):
            return revalidate_per_tool_limits(value)
        if isinstance(value, Mapping):
            return PerToolLimits.model_validate(dict(value))
        raise ValueError("per_tool_limits must be a PerToolLimits instance or mapping.")

    @model_validator(mode="after")
    def _validate_cross_field_invariants(self) -> ToolExecutionConfig:
        if self.max_llm_cell_chars > self.max_llm_payload_bytes:
            raise ValueError("max_llm_cell_chars cannot exceed max_llm_payload_bytes.")
        if self.max_audit_records < self.max_total_tool_calls:
            raise ValueError("max_audit_records must be >= max_total_tool_calls.")
        return self

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> ToolExecutionConfig:
        """Construct a ToolExecutionConfig from a mapping without leaking raw Pydantic errors."""
        if not isinstance(mapping, Mapping):
            raise ToolConfigurationError("Tool execution configuration must be a mapping.")
        validation_failed = False
        try:
            validated = cls.model_validate(dict(mapping))
        except (ValidationError, ValueError, TypeError):
            validation_failed = True
        if validation_failed:
            raise ToolConfigurationError(
                "Invalid ToolExecutionConfig: check field names, types, bounds, and invariants."
            )
        return validated


def _check_no_bypass_model(obj: BaseModel, expected_cls: type[BaseModel]) -> None:
    if type(obj) is not expected_cls:
        raise ToolConfigurationError(f"Expected exact {expected_cls.__name__} instance.")
    if obj.model_extra:
        raise ToolConfigurationError(f"Unexpected extra attributes on {expected_cls.__name__}.")
    expected_fields = set(expected_cls.model_fields.keys())
    if set(obj.__dict__.keys()) != expected_fields:
        raise ToolConfigurationError(f"Corrupt or bypass-constructed {expected_cls.__name__}.")
    if not obj.__pydantic_fields_set__.issubset(expected_fields):
        raise ToolConfigurationError(f"Invalid field state on {expected_cls.__name__}.")


def revalidate_per_tool_limits(limits: PerToolLimits) -> PerToolLimits:
    """Independently revalidate a PerToolLimits instance against bypass construction."""
    _check_no_bypass_model(limits, PerToolLimits)
    raw = {field: getattr(limits, field) for field in PerToolLimits.model_fields}
    validation_failed = False
    try:
        revalidated = PerToolLimits.model_validate(raw)
    except (ValidationError, ValueError, TypeError):
        validation_failed = True
    if validation_failed:
        raise ToolConfigurationError("PerToolLimits failed strict revalidation.")
    return revalidated


def revalidate_tool_execution_config(config: ToolExecutionConfig) -> ToolExecutionConfig:
    """Independently revalidate a ToolExecutionConfig against bypass construction."""
    if not isinstance(config, ToolExecutionConfig):
        raise ToolConfigurationError("config must be a ToolExecutionConfig instance.")
    _check_no_bypass_model(config, ToolExecutionConfig)
    raw: dict[str, Any] = {}
    for field in ToolExecutionConfig.model_fields:
        val = getattr(config, field)
        if field == "per_tool_limits":
            if not isinstance(val, PerToolLimits):
                raise ToolConfigurationError("per_tool_limits must be a PerToolLimits instance.")
            val = revalidate_per_tool_limits(val)
        raw[field] = val
    validation_failed = False
    try:
        revalidated = ToolExecutionConfig.model_validate(raw)
    except (ValidationError, ValueError, TypeError):
        validation_failed = True
    if validation_failed:
        raise ToolConfigurationError("ToolExecutionConfig failed strict revalidation.")
    return revalidated
