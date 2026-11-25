"""Configuration for the deterministic CSV profiling engine."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Conservative default: only empty cells (and whitespace-only cells, which strip to "")
# are treated as missing. Legitimate non-empty values such as "NA", "None", "NULL", and
# "NaN" are preserved unless explicitly added via ProfilerConfig.missing_value_tokens.
DEFAULT_MISSING_VALUE_TOKENS: frozenset[str] = frozenset({""})


class ProfilerConfig(BaseModel):
    """Configurable limits and thresholds for CSV validation and profiling.

    Missing-value token matching strips surrounding whitespace and compares
    case-insensitively (`cell.strip().lower() in missing_value_tokens`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_file_size_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    max_rows: int = Field(default=100_000, gt=0)
    max_columns: int = Field(default=100, gt=0)
    allowed_encodings: tuple[str, ...] = Field(default=("utf-8-sig",), min_length=1)
    require_csv_extension: bool = True
    allow_header_only: bool = True

    top_categories_limit: int = Field(default=10, gt=0, le=100)
    date_parse_threshold: float = Field(default=0.90, gt=0.0, le=1.0)
    high_missing_threshold_pct: float = Field(default=20.0, ge=0.0, le=100.0)
    critical_missing_threshold_pct: float = Field(default=50.0, ge=0.0, le=100.0)
    high_cardinality_min_distinct: int = Field(default=50, gt=0)
    high_cardinality_ratio: float = Field(default=0.80, gt=0.0, le=1.0)
    mixed_type_warning_threshold: float = Field(default=0.50, gt=0.0, le=1.0)
    missing_value_tokens: frozenset[str] = Field(
        default=DEFAULT_MISSING_VALUE_TOKENS,
        description=(
            "Normalized tokens treated as missing values after stripping whitespace and "
            "lowercasing. Defaults to empty/whitespace-only cells ('')."
        ),
    )

    @field_validator("allowed_encodings")
    @classmethod
    def _validate_encodings(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(enc.strip() for enc in value if enc.strip())
        if not cleaned:
            raise ValueError("allowed_encodings must contain at least one non-empty encoding name.")
        return cleaned

    @field_validator("missing_value_tokens")
    @classmethod
    def _normalize_missing_tokens(cls, value: frozenset[str]) -> frozenset[str]:
        return frozenset(token.strip().lower() for token in value)

    @model_validator(mode="after")
    def _validate_thresholds(self) -> ProfilerConfig:
        if self.critical_missing_threshold_pct < self.high_missing_threshold_pct:
            raise ValueError(
                "critical_missing_threshold_pct must be greater than or equal to "
                "high_missing_threshold_pct."
            )
        return self
