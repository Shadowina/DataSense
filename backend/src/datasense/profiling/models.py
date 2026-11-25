"""Pydantic v2 data models for deterministic CSV profiling outputs."""

from __future__ import annotations

import math
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _ensure_finite(value: float, field_name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite number.")
    return value


class InferredType(StrEnum):
    """Conservative, deterministic column types inferred during profiling."""

    EMPTY = "empty"
    BOOLEAN = "boolean"
    INTEGER = "integer"
    FLOAT = "float"
    DATE = "date"
    DATETIME = "datetime"
    IDENTIFIER = "identifier"
    CATEGORICAL = "categorical"


class WarningSeverity(StrEnum):
    """Severity level for data quality observations."""

    INFO = "info"
    WARNING = "warning"
    HIGH = "high"


class WarningCode(StrEnum):
    """Stable machine-readable codes for deterministic data quality observations."""

    NO_DATA_ROWS = "NO_DATA_ROWS"
    DUPLICATE_ROWS = "DUPLICATE_ROWS"
    EMPTY_COLUMN = "EMPTY_COLUMN"
    CONSTANT_COLUMN = "CONSTANT_COLUMN"
    HIGH_MISSING_VALUES = "HIGH_MISSING_VALUES"
    HIGH_CARDINALITY = "HIGH_CARDINALITY"
    AMBIGUOUS_TYPE = "AMBIGUOUS_TYPE"
    AMBIGUOUS_DATE_FORMAT = "AMBIGUOUS_DATE_FORMAT"
    MIXED_TIMEZONES = "MIXED_TIMEZONES"
    INCONSISTENT_VALUES = "INCONSISTENT_VALUES"
    INCONSISTENT_FORMATTING = "INCONSISTENT_FORMATTING"
    IDENTIFIER_LIKE_COLUMN = "IDENTIFIER_LIKE_COLUMN"
    FORMULA_LIKE_CONTENT = "FORMULA_LIKE_CONTENT"
    NUMERICAL_PRECISION_EXCEEDED = "NUMERICAL_PRECISION_EXCEEDED"
    NUMERICAL_OVERFLOW = "NUMERICAL_OVERFLOW"


class MissingValuePolicy(BaseModel):
    """Effective missing-value normalization policy applied during profiling."""

    model_config = ConfigDict(extra="forbid")

    tokens: list[str] = Field(
        description="Sorted normalized tokens treated as missing values ('' matches empty/blank)."
    )
    strip_whitespace: bool = True
    case_insensitive: bool = True


class NumericStatistics(BaseModel):
    """Descriptive statistics for a numeric column.

    Individual aggregates (mean, median, std, q25, q75, or entries in quantiles) are
    explicitly omitted (None / absent) when they cannot be represented safely as finite
    IEEE-754 floats (for example, std on a single value or extreme overflow).
    """

    model_config = ConfigDict(extra="forbid")

    min: float
    max: float
    mean: float | None = None
    median: float | None = None
    std: float | None = None
    q25: float | None = None
    q75: float | None = None
    quantiles: dict[str, float] = Field(default_factory=dict)

    @field_validator("min", "max")
    @classmethod
    def _check_finite_required(cls, value: float, info: object) -> float:
        field_name = getattr(info, "field_name", "value")
        return _ensure_finite(value, str(field_name))

    @field_validator("mean", "median", "std", "q25", "q75")
    @classmethod
    def _check_finite_optional(cls, value: float | None, info: object) -> float | None:
        if value is not None:
            field_name = getattr(info, "field_name", "value")
            return _ensure_finite(value, str(field_name))
        return None

    @field_validator("quantiles")
    @classmethod
    def _check_finite_quantiles(cls, value: dict[str, float]) -> dict[str, float]:
        for key, qval in value.items():
            _ensure_finite(qval, f"quantiles[{key}]")
        return value

    @model_validator(mode="after")
    def _check_bounds(self) -> NumericStatistics:
        if self.min > self.max:
            raise ValueError("min cannot exceed max.")
        if self.std is not None and self.std < 0:
            raise ValueError("std cannot be negative.")
        if self.q25 is not None and self.q75 is not None and self.q25 > self.q75:
            raise ValueError("q25 cannot exceed q75.")
        if self.median is not None and not (self.min <= self.median <= self.max):
            raise ValueError("median must lie within [min, max].")
        return self


class CategoryCount(BaseModel):
    """Frequency entry for a single categorical value."""

    model_config = ConfigDict(extra="forbid")

    value: str
    count: int = Field(ge=1)
    percentage: float = Field(ge=0.0, le=100.0)


class CategoricalStatistics(BaseModel):
    """Frequency summary for a categorical, boolean, or identifier column."""

    model_config = ConfigDict(extra="forbid")

    unique_count: int = Field(ge=0)
    top_values: list[CategoryCount] = Field(default_factory=list)
    truncated: bool = False

    @model_validator(mode="after")
    def _check_consistency(self) -> CategoricalStatistics:
        if len(self.top_values) > self.unique_count:
            raise ValueError("top_values cannot contain more entries than unique_count.")
        expected_truncated = self.unique_count > len(self.top_values)
        if self.truncated != expected_truncated:
            raise ValueError(
                f"truncated must be {expected_truncated} when unique_count={self.unique_count} "
                f"and len(top_values)={len(self.top_values)}."
            )
        return self


class DateStatistics(BaseModel):
    """Range and parse-reliability metrics for a date-like column."""

    model_config = ConfigDict(extra="forbid")

    min_date: str
    max_date: str
    parsed_count: int = Field(ge=1)
    unparsed_count: int = Field(ge=0)
    parse_success_rate: float = Field(ge=0.0, le=1.0)
    inferred_format: str | None = None

    @model_validator(mode="after")
    def _check_parse_rate(self) -> DateStatistics:
        total = self.parsed_count + self.unparsed_count
        expected_rate = self.parsed_count / total
        if abs(self.parse_success_rate - expected_rate) > 1e-3:
            raise ValueError(
                "parse_success_rate does not agree with parsed_count / "
                "(parsed_count + unparsed_count)."
            )
        return self


class DataQualityWarning(BaseModel):
    """Structured data quality concern distinguished from raw factual metrics."""

    model_config = ConfigDict(extra="forbid")

    code: WarningCode
    severity: WarningSeverity
    scope: Literal["dataset", "column"]
    column_name: str | None = None
    message: str
    metric_value: float | int | None = None

    @model_validator(mode="after")
    def _check_scope_column(self) -> DataQualityWarning:
        if self.scope == "column" and not self.column_name:
            raise ValueError("column-scoped warnings must specify column_name.")
        if self.scope == "dataset" and self.column_name is not None:
            raise ValueError("dataset-scoped warnings must not specify column_name.")
        return self


class ColumnProfile(BaseModel):
    """Deterministic profile for a single dataset column.

    `distinct_count` reflects semantic distinctness consistent with `inferred_type`
    (for example, '10' and ' 10 ' count as 1 distinct integer; 'true' and 'True' count
    as 1 distinct boolean). `raw_distinct_count` preserves the count of distinct raw
    non-null string representations loaded from CSV.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    inferred_type: InferredType
    inference_reason: str | None = None
    non_null_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    missing_percentage: float = Field(ge=0.0, le=100.0)
    distinct_count: int = Field(
        ge=0,
        description="Semantic distinct non-null value count consistent with inferred_type.",
    )
    raw_distinct_count: int = Field(
        ge=0,
        description="Raw distinct non-null string representation count as loaded from CSV.",
    )
    numeric_stats: NumericStatistics | None = None
    categorical_stats: CategoricalStatistics | None = None
    date_stats: DateStatistics | None = None

    @model_validator(mode="after")
    def _check_column_invariants(self) -> ColumnProfile:
        if self.distinct_count > self.raw_distinct_count:
            raise ValueError("distinct_count cannot exceed raw_distinct_count.")
        if self.raw_distinct_count > self.non_null_count:
            raise ValueError("raw_distinct_count cannot exceed non_null_count.")

        total = self.non_null_count + self.missing_count
        if total == 0:
            if self.missing_percentage != 0.0:
                raise ValueError("missing_percentage must be 0.0 when row_count is 0.")
        else:
            expected_pct = (self.missing_count / total) * 100.0
            if abs(self.missing_percentage - expected_pct) > 1e-2:
                raise ValueError("missing_percentage does not agree with missing_count.")

        if self.non_null_count == 0:
            if self.inferred_type != InferredType.EMPTY:
                raise ValueError("Columns with zero non-null values must have inferred_type EMPTY.")
            if self.numeric_stats or self.categorical_stats or self.date_stats:
                raise ValueError("EMPTY columns must not populate type-specific statistics.")
            return self

        if self.inferred_type == InferredType.EMPTY:
            raise ValueError("Non-empty columns cannot have inferred_type EMPTY.")

        if self.inferred_type in (InferredType.INTEGER, InferredType.FLOAT):
            if self.categorical_stats is not None or self.date_stats is not None:
                raise ValueError(
                    "Numeric columns must not populate categorical_stats or date_stats."
                )
        elif self.inferred_type in (InferredType.DATE, InferredType.DATETIME):
            if self.date_stats is None:
                raise ValueError("DATE/DATETIME columns must populate date_stats.")
            if self.numeric_stats is not None or self.categorical_stats is not None:
                raise ValueError(
                    "DATE/DATETIME columns must not populate numeric_stats or categorical_stats."
                )
        elif self.inferred_type in (
            InferredType.BOOLEAN,
            InferredType.IDENTIFIER,
            InferredType.CATEGORICAL,
        ):
            if self.categorical_stats is None:
                raise ValueError(
                    "BOOLEAN/IDENTIFIER/CATEGORICAL columns must populate categorical_stats."
                )
            if self.numeric_stats is not None or self.date_stats is not None:
                raise ValueError(
                    "BOOLEAN/IDENTIFIER/CATEGORICAL columns must not populate numeric_stats "
                    "or date_stats."
                )

        return self


class DatasetProfile(BaseModel):
    """Complete deterministic profile for an uploaded or local CSV dataset."""

    model_config = ConfigDict(extra="forbid")

    profile_id: str
    profiled_at: datetime
    source_name: str | None = None
    encoding: str
    missing_value_policy: MissingValuePolicy
    row_count: int = Field(ge=0)
    column_count: int = Field(ge=1)
    duplicate_row_count: int = Field(ge=0)
    empty_column_count: int = Field(ge=0)
    total_cell_count: int = Field(ge=0)
    total_missing_count: int = Field(ge=0)
    total_missing_percentage: float = Field(ge=0.0, le=100.0)
    columns: list[ColumnProfile]
    warnings: list[DataQualityWarning] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_dataset_invariants(self) -> DatasetProfile:
        if len(self.columns) != self.column_count:
            raise ValueError(
                f"len(columns) ({len(self.columns)}) must match column_count ({self.column_count})."
            )

        expected_cells = self.row_count * self.column_count
        if self.total_cell_count != expected_cells:
            raise ValueError(
                f"total_cell_count ({self.total_cell_count}) must equal "
                f"row_count * column_count ({expected_cells})."
            )

        for col in self.columns:
            if col.non_null_count + col.missing_count != self.row_count:
                raise ValueError(
                    f"Column '{col.name}' counts ({col.non_null_count} + {col.missing_count}) "
                    f"must equal row_count ({self.row_count})."
                )

        expected_missing = sum(col.missing_count for col in self.columns)
        if self.total_missing_count != expected_missing:
            raise ValueError(
                f"total_missing_count ({self.total_missing_count}) must equal sum of "
                f"column missing counts ({expected_missing})."
            )

        expected_empty_cols = sum(
            1 for col in self.columns if col.inferred_type == InferredType.EMPTY
        )
        if self.empty_column_count != expected_empty_cols:
            raise ValueError(
                f"empty_column_count ({self.empty_column_count}) must match count of EMPTY "
                f"columns ({expected_empty_cols})."
            )

        max_duplicates = max(0, self.row_count - 1)
        if self.duplicate_row_count > max_duplicates:
            raise ValueError(
                f"duplicate_row_count ({self.duplicate_row_count}) cannot exceed "
                f"{max_duplicates} for row_count={self.row_count}."
            )

        if self.total_cell_count == 0:
            if self.total_missing_percentage != 0.0:
                raise ValueError("total_missing_percentage must be 0.0 when total_cell_count is 0.")
        else:
            expected_pct = (self.total_missing_count / self.total_cell_count) * 100.0
            if abs(self.total_missing_percentage - expected_pct) > 1e-2:
                raise ValueError(
                    "total_missing_percentage does not agree with total_missing_count."
                )

        return self
