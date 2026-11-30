"""Strict, framework-independent planning models & bounded dataset context (Phase 3.2).

Zero CrewAI or google-genai imports:
- Importing this module does NOT import `crewai`, `google.genai`, read credentials, touch
  the filesystem, or initiate provider requests.
- Separates untrusted model-generated `CandidateInvestigationPlan` / `PlanStep` from
  application-owned `BoundedDatasetContext`, `ValidatedPlanStep`,
  `ValidatedInvestigationPlan`, `PlannerConfig`, and `PlannerStageResult`.
- Enforces frozen, strict (`extra="forbid"`, `hide_input_in_errors=True`) models with:
  - Deeply immutable `tuple[...]` containers on all application-owned models.
  - Standard `list[...]` fields on `CandidateInvestigationPlan` / `PlanStep` for maximum
    Gemini `response_json_schema` compatibility, paired with strict independent anti-bypass
    revalidation and defensive cloning at every trust boundary.
- Metadata privacy & data minimization policy (Phase 3.2 MVP):
  - Excludes ALL raw dataset rows, sample records, and categorical/boolean/identifier cell
    value previews from `BoundedDatasetContext` (`category_values_omitted=True` always),
    preventing indirect leakage of PII or sensitive text from low- or high-cardinality columns.
  - Replaces source-derived free-text warning messages and precision notes with static,
    application-owned canonical summaries keyed strictly by `WarningCode` and structured
    schema/precision flags.
  - Preserves exact verbatim registered column identifiers (still treated as potentially
    sensitive and untrusted inside `<UNTRUSTED_DATASET_CONTEXT_JSON>`).
- Fail-fast context-overflow policy:
  - `PlannerConfig.fail_fast_on_context_overflow` is locked strictly to `True` (`Literal[True]`)
    because the approved Planner architecture prohibits automatic context summarization and
    compaction.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from datasense.analytics.models import (
    DatasetSchema,
    DuckDBType,
    RegisteredColumn,
)
from datasense.llm.budget import ProviderRequestCounters
from datasense.orchestration.exceptions import (
    OrchestrationInputError,
    OrchestrationOutputError,
)
from datasense.orchestration.models import (
    _collect_sanitized_validation_details,
    _extract_strict_model_payload,
    _has_control_chars,
    _validate_bounded_text,
    _validate_bounded_unique_str_list,
)
from datasense.profiling.models import (
    CategoricalStatistics,
    CategoryCount,
    ColumnProfile,
    DataQualityWarning,
    DatasetProfile,
    DateStatistics,
    InferredType,
    MissingValuePolicy,
    NumericStatistics,
    WarningCode,
    WarningSeverity,
)
from datasense.tools.config import (
    APPROVED_ANALYTICAL_TOOLS,
    AnalyticalToolName,
)

# ---------------------------------------------------------------------------
# Documented bounds & defaults (Phase 3.2)
# ---------------------------------------------------------------------------

APPROVED_PLANNING_TOOL_ORDER: tuple[AnalyticalToolName, ...] = (
    AnalyticalToolName.INSPECT_SCHEMA,
    AnalyticalToolName.COUNT_ROWS,
    AnalyticalToolName.GROUPED_AGGREGATION,
    AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS,
    AnalyticalToolName.PEARSON_CORRELATION,
    AnalyticalToolName.EXECUTE_VALIDATED_SQL,
)

MAX_BOUNDED_CONTEXT_COLUMNS = 200
MAX_BOUNDED_COLUMN_NAME_LENGTH = 256
MAX_BOUNDED_IDENTIFIER_LENGTH = 128
MAX_BOUNDED_PRECISION_NOTE_LENGTH = 256
MAX_BOUNDED_WARNINGS = 25
MAX_BOUNDED_WARNING_SUMMARY_LENGTH = 200

DEFAULT_MAX_DATASET_CONTEXT_BYTES = 24_576
MIN_DATASET_CONTEXT_BYTES = 1_024
MAX_DATASET_CONTEXT_BYTES = 65_536

DEFAULT_MAX_PLAN_STEPS = 6
MIN_PLAN_STEPS = 1
MAX_PLAN_STEPS = 8

DEFAULT_PLANNER_MAX_ITER = 3
MIN_PLANNER_MAX_ITER = 1
MAX_PLANNER_MAX_ITER = 10

MAX_STEP_ID_LENGTH = 32
MAX_STEP_PURPOSE_LENGTH = 300
MAX_STEP_REQUIRED_COLUMNS = 15
MAX_STEP_FILTER_COLUMNS = 10
MAX_STEP_DEPENDS_ON = 5
MAX_STEP_NOTES_LENGTH = 300

MAX_PLAN_OBJECTIVE_LENGTH = 400
MAX_PLAN_LIMITATIONS = 15
MAX_PLAN_LIMITATION_LENGTH = 400
MAX_CLARIFICATION_REQUEST_LENGTH = 400
MAX_UNSUPPORTED_REASON_LENGTH = 400
MAX_VALIDATION_NOTES = 25
MAX_VALIDATION_NOTE_LENGTH = 400

_STEP_ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")

# Application-owned canonical warning summaries keyed strictly by WarningCode.
# Never copies unrestricted source-derived warning text into LLM planning metadata.
_CANONICAL_WARNING_SUMMARIES: dict[WarningCode, str] = {
    WarningCode.NO_DATA_ROWS: "Dataset contains headers only and zero data rows.",
    WarningCode.DUPLICATE_ROWS: "Dataset contains duplicate rows.",
    WarningCode.EMPTY_COLUMN: "Column contains no non-null values.",
    WarningCode.CONSTANT_COLUMN: "Column contains only one distinct semantic value.",
    WarningCode.HIGH_MISSING_VALUES: "Column has an elevated or critical missing-value rate.",
    WarningCode.HIGH_CARDINALITY: "Categorical column has high distinct-value cardinality.",
    WarningCode.AMBIGUOUS_TYPE: "Column contains mixed data types across non-null values.",
    WarningCode.AMBIGUOUS_DATE_FORMAT: (
        "Column contains ambiguous slash-separated dates; kept as text."
    ),
    WarningCode.MIXED_TIMEZONES: (
        "Column contains mixed timezone-aware and timezone-naive timestamps; kept as text."
    ),
    WarningCode.INCONSISTENT_VALUES: "Some non-null values did not parse cleanly as expected type.",
    WarningCode.INCONSISTENT_FORMATTING: (
        "Column contains formatting variants representing equivalent semantic values."
    ),
    WarningCode.IDENTIFIER_LIKE_COLUMN: (
        "Column exhibits identifier-like characteristics rather than a measurement."
    ),
    WarningCode.FORMULA_LIKE_CONTENT: (
        "Column contains cells with spreadsheet formula-like prefixes treated strictly as text."
    ),
    WarningCode.NUMERICAL_PRECISION_EXCEEDED: (
        "Integer values exceed IEEE-754 float64 exact integer precision (+/-2^53)."
    ),
    WarningCode.NUMERICAL_OVERFLOW: (
        "Floating-point overflow occurred while computing one or more summary statistics."
    ),
}


class PlannedOperationCategory(StrEnum):
    """Approved analytical operation categories selectable by the Investigation Planner.

    Planning describes analytical intent only; it is NOT authorization to execute raw SQL,
    arbitrary Python, or external commands. Actual SQL construction and SQLGlot validation
    remain responsibilities of the downstream Data Analyst stage.
    """

    INSPECT_SCHEMA = "inspect_schema"
    COUNT_ROWS = "count_rows"
    GROUPED_AGGREGATION = "grouped_aggregation"
    FILTERED_DESCRIPTIVE_STATS = "filtered_descriptive_stats"
    PEARSON_CORRELATION = "pearson_correlation"
    VALIDATED_SQL_QUERY = "validated_sql_query"


OPERATION_TO_ANALYTICAL_TOOL: dict[PlannedOperationCategory, AnalyticalToolName] = {
    PlannedOperationCategory.INSPECT_SCHEMA: AnalyticalToolName.INSPECT_SCHEMA,
    PlannedOperationCategory.COUNT_ROWS: AnalyticalToolName.COUNT_ROWS,
    PlannedOperationCategory.GROUPED_AGGREGATION: AnalyticalToolName.GROUPED_AGGREGATION,
    PlannedOperationCategory.FILTERED_DESCRIPTIVE_STATS: (
        AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS
    ),
    PlannedOperationCategory.PEARSON_CORRELATION: AnalyticalToolName.PEARSON_CORRELATION,
    PlannedOperationCategory.VALIDATED_SQL_QUERY: AnalyticalToolName.EXECUTE_VALIDATED_SQL,
}


class PlanDecision(StrEnum):
    """Candidate and validated planning outcomes."""

    EXECUTABLE = "executable"
    NEEDS_CLARIFICATION = "needs_clarification"
    UNSUPPORTED = "unsupported"


class ExpectedStepOutputType(StrEnum):
    """Approved expected output shapes for a planned analytical step."""

    SCHEMA = "schema"
    SCALAR_VALUE = "scalar_value"
    TABULAR_CELL = "tabular_cell"
    TOP_RANKED_CELL = "top_ranked_cell"
    DISTRIBUTION = "distribution"
    CORRELATION = "correlation"


# ---------------------------------------------------------------------------
# Internal validation helpers
# ---------------------------------------------------------------------------


def _validate_strict_non_negative_int(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer.")
    return value


def _validate_strict_int_bounds(
    value: Any, *, field_name: str, min_value: int, max_value: int
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer between {min_value} and {max_value}.")
    if not (min_value <= value <= max_value):
        raise ValueError(f"{field_name} must be between {min_value} and {max_value}.")
    return value


def _validate_strict_percentage(value: Any, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number between 0.0 and 100.0.")
    fval = float(value)
    if not math.isfinite(fval) or not (0.0 <= fval <= 100.0):
        raise ValueError(f"{field_name} must be between 0.0 and 100.0.")
    return fval


def _validate_column_identifier(value: Any, *, field_name: str) -> str:
    """Validate a registered column name without mutating its exact text.

    Preserves case sensitivity, Unicode characters, spaces, and punctuation consistent with
    `DatasetSchema.get_column()` and DuckDB identifier quoting. Never silently truncates.
    """
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    if "\x00" in value:
        raise ValueError(f"{field_name} must not contain NUL bytes.")
    if value.strip() == "":
        raise ValueError(f"{field_name} must not be blank.")
    if len(value) > MAX_BOUNDED_COLUMN_NAME_LENGTH:
        raise ValueError(
            f"{field_name} must be at most {MAX_BOUNDED_COLUMN_NAME_LENGTH} characters."
        )
    return value


def _validate_unique_column_list(value: Any, *, field_name: str, max_items: int) -> list[str]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field_name} must be a list of column names.")
    if len(value) > max_items:
        raise ValueError(f"{field_name} must contain at most {max_items} columns.")
    seen: set[str] = set()
    normalized: list[str] = []
    for item in value:
        col = _validate_column_identifier(item, field_name=f"{field_name} item")
        if col in seen:
            raise ValueError(f"{field_name} must not contain duplicate column names.")
        seen.add(col)
        normalized.append(col)
    return normalized


def _validate_step_id(value: Any, *, field_name: str = "step_id") -> str:
    if not isinstance(value, str) or not _STEP_ID_RE.match(value):
        raise ValueError(f"{field_name} must match ^[a-z][a-z0-9_]{{0,{MAX_STEP_ID_LENGTH - 1}}}$.")
    return value


def _canonical_precision_note(reg_col: RegisteredColumn) -> str | None:
    """Derive a static application-owned precision note strictly from structured column flags.

    Never copies arbitrary free-text `reg_col.precision_note` or `fallback_reason` strings so
    upstream notes cannot indirectly leak raw dataset values into LLM planning prompts.
    """
    if reg_col.exceeds_float64_exact_int and reg_col.fallback_applied:
        return (
            "Registered as VARCHAR because integer values exceed 128-bit integer bounds; "
            "numeric analytical operations are unavailable."
        )
    if reg_col.exceeds_float64_exact_int:
        return (
            "Integer values exceed IEEE-754 float64 exact precision (+/-2^53); exact "
            "count/min/max/sum remain available while float-cast statistics are restricted."
        )
    if reg_col.fallback_applied:
        return (
            "Materialized as VARCHAR fallback to preserve source values without introducing "
            "NULLs or precision loss."
        )
    if reg_col.duckdb_type == DuckDBType.TIMESTAMPTZ:
        return "Microsecond precision TIMESTAMPTZ (UTC-normalized)."
    if reg_col.duckdb_type == DuckDBType.TIMESTAMP:
        return "Microsecond precision timezone-naive TIMESTAMP."
    return None


def _validate_enabled_tools_input(value: Any) -> tuple[AnalyticalToolName, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError("enabled_tools must be a non-empty sequence of AnalyticalToolName values.")
    if len(value) == 0:
        raise ValueError("enabled_tools must contain at least one approved tool.")
    resolved: list[AnalyticalToolName] = []
    seen: set[AnalyticalToolName] = set()
    for item in value:
        if isinstance(item, AnalyticalToolName):
            tool = item
        elif isinstance(item, str):
            try:
                tool = AnalyticalToolName(item)
            except ValueError as exc:
                raise ValueError("enabled_tools contains an unrecognized tool name.") from exc
        else:
            raise ValueError("enabled_tools entries must be AnalyticalToolName values.")
        if tool not in APPROVED_ANALYTICAL_TOOLS:
            raise ValueError("enabled_tools contains an unapproved tool.")
        if tool in seen:
            raise ValueError("enabled_tools must not contain duplicate tool names.")
        seen.add(tool)
        resolved.append(tool)
    return tuple(resolved)


# ---------------------------------------------------------------------------
# Bounded dataset context models (Application-Owned)
# ---------------------------------------------------------------------------


class BoundedQualityWarningSummary(BaseModel):
    """Application-owned canonical summary of a deterministic `DataQualityWarning`.

    Uses strictly application-owned canonical summary text keyed by `WarningCode` rather than
    copying unrestricted source-derived warning messages.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    code: WarningCode
    severity: WarningSeverity
    scope: Literal["dataset", "column"]
    column_name: str | None = None
    summary: str

    @field_validator("column_name", mode="before")
    @classmethod
    def _validate_column_name(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_column_identifier(value, field_name="column_name")

    @field_validator("summary", mode="before")
    @classmethod
    def _validate_summary(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="summary",
            max_length=MAX_BOUNDED_WARNING_SUMMARY_LENGTH,
            allow_newlines=False,
        )

    @model_validator(mode="after")
    def _check_scope_column(self) -> BoundedQualityWarningSummary:
        if self.scope == "column" and self.column_name is None:
            raise ValueError("column-scoped warnings must specify column_name.")
        if self.scope == "dataset" and self.column_name is not None:
            raise ValueError("dataset-scoped warnings must not specify column_name.")
        return self


class BoundedColumnSummary(BaseModel):
    """Bounded, value-minimized planning metadata for one registered dataset column.

    Preserves exact verbatim column names (never silently truncated), registered analytical
    types, missingness counts, semantic cardinality (`distinct_count`), and canonical
    precision caveats. Excludes all raw cell values and category-value previews by design.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    name: str
    inferred_type: InferredType
    duckdb_type: DuckDBType
    nullable: bool
    non_null_count: int
    null_count: int
    missing_percentage: float
    distinct_count: int
    exceeds_float64_exact_int: bool = False
    fallback_applied: bool = False
    precision_note: str | None = None

    @field_validator("name", mode="before")
    @classmethod
    def _validate_name(cls, value: Any) -> str:
        return _validate_column_identifier(value, field_name="name")

    @field_validator("nullable", "exceeds_float64_exact_int", "fallback_applied", mode="before")
    @classmethod
    def _validate_bools(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError("Boolean metadata flags must be strict booleans.")
        return value

    @field_validator("non_null_count", "null_count", "distinct_count", mode="before")
    @classmethod
    def _validate_counts(cls, value: Any) -> int:
        return _validate_strict_non_negative_int(value, field_name="column count")

    @field_validator("missing_percentage", mode="before")
    @classmethod
    def _validate_missing_pct(cls, value: Any) -> float:
        return _validate_strict_percentage(value, field_name="missing_percentage")

    @field_validator("precision_note", mode="before")
    @classmethod
    def _validate_precision_note(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_bounded_text(
            value,
            field_name="precision_note",
            max_length=MAX_BOUNDED_PRECISION_NOTE_LENGTH,
            allow_newlines=False,
        )

    @model_validator(mode="after")
    def _check_column_invariants(self) -> BoundedColumnSummary:
        if self.distinct_count > self.non_null_count:
            raise ValueError("distinct_count cannot exceed non_null_count.")
        if self.null_count > 0 and not self.nullable:
            raise ValueError("Column with null_count > 0 must be nullable.")
        return self


class BoundedDatasetContext(BaseModel):
    """Application-owned, privacy-minimized dataset metadata for the Investigation Planner.

    Privacy & omission guarantees:
    - Never includes raw CSV rows, sample records, category-value previews
      (`category_values_omitted=True` always), filesystem paths (`source_name`), credentials,
      or `AnalyticalSession` objects.
    - All registered column names are preserved verbatim (never truncated into different
      identifiers) and treated as potentially sensitive untrusted data.
    - Any omitted optional warnings or precision notes are explicitly marked via
      `omitted_warnings_count`, `precision_notes_omitted`, and `metadata_truncated`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    dataset_fingerprint: str
    dataset_profile_id: str
    table_name: str
    row_count: int
    column_count: int
    duplicate_row_count: int
    total_missing_percentage: float
    columns: tuple[BoundedColumnSummary, ...]
    quality_warnings: tuple[BoundedQualityWarningSummary, ...] = ()
    category_values_omitted: Literal[True] = True
    omitted_warnings_count: int = 0
    precision_notes_omitted: bool = False
    metadata_truncated: bool = False

    @field_validator("dataset_fingerprint", "dataset_profile_id", "table_name", mode="before")
    @classmethod
    def _validate_ids(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="dataset identifier",
            max_length=MAX_BOUNDED_IDENTIFIER_LENGTH,
            allow_newlines=False,
        )

    @field_validator("row_count", "duplicate_row_count", "omitted_warnings_count", mode="before")
    @classmethod
    def _validate_non_neg_ints(cls, value: Any) -> int:
        return _validate_strict_non_negative_int(value, field_name="dataset count")

    @field_validator("column_count", mode="before")
    @classmethod
    def _validate_column_count(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="column_count",
            min_value=1,
            max_value=MAX_BOUNDED_CONTEXT_COLUMNS,
        )

    @field_validator("total_missing_percentage", mode="before")
    @classmethod
    def _validate_total_missing_pct(cls, value: Any) -> float:
        return _validate_strict_percentage(value, field_name="total_missing_percentage")

    @field_validator("category_values_omitted", mode="before")
    @classmethod
    def _validate_category_values_omitted(cls, value: Any) -> Literal[True]:
        if value is not True:
            raise ValueError(
                "category_values_omitted must be True; category values are excluded from Planner "
                "metadata."
            )
        return True

    @field_validator("precision_notes_omitted", "metadata_truncated", mode="before")
    @classmethod
    def _validate_flags(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError("Boolean flags must be strict booleans.")
        return value

    @field_validator("columns", mode="before")
    @classmethod
    def _validate_columns(cls, value: Any) -> tuple[Any, ...]:
        if not isinstance(value, (list, tuple)):
            raise ValueError("columns must be a sequence.")
        if not (1 <= len(value) <= MAX_BOUNDED_CONTEXT_COLUMNS):
            raise ValueError(
                f"columns must contain between 1 and {MAX_BOUNDED_CONTEXT_COLUMNS} items."
            )
        return tuple(value)

    @field_validator("quality_warnings", mode="before")
    @classmethod
    def _validate_warnings(cls, value: Any) -> tuple[Any, ...]:
        if not isinstance(value, (list, tuple)):
            raise ValueError("quality_warnings must be a sequence.")
        if len(value) > MAX_BOUNDED_WARNINGS:
            raise ValueError(f"quality_warnings must contain at most {MAX_BOUNDED_WARNINGS} items.")
        return tuple(value)

    @model_validator(mode="after")
    def _check_dataset_context_invariants(self) -> BoundedDatasetContext:
        if len(self.columns) != self.column_count:
            raise ValueError("len(columns) must equal column_count.")

        seen_casefold: set[str] = set()
        exact_names: set[str] = set()
        for col in self.columns:
            if col.non_null_count + col.null_count != self.row_count:
                raise ValueError("Column counts must sum to row_count.")
            folded = col.name.casefold()
            if folded in seen_casefold:
                raise ValueError("columns must not contain case-insensitive duplicate names.")
            seen_casefold.add(folded)
            exact_names.add(col.name)

        max_dups = max(0, self.row_count - 1)
        if self.duplicate_row_count > max_dups:
            raise ValueError("duplicate_row_count cannot exceed max(0, row_count - 1).")

        for warn in self.quality_warnings:
            if warn.scope == "column" and warn.column_name not in exact_names:
                raise ValueError("Column-scoped warning must reference a registered column.")

        if (
            self.omitted_warnings_count > 0 or self.precision_notes_omitted
        ) and not self.metadata_truncated:
            raise ValueError(
                "metadata_truncated must be True when warnings or precision notes are omitted."
            )
        return self

    def get_column(self, name: str) -> BoundedColumnSummary | None:
        """Look up a registered column summary by exact case-sensitive name."""
        for col in self.columns:
            if col.name == name:
                return col
        return None

    def serialized_json_bytes(self) -> int:
        """Return exact UTF-8 byte length of compact ASCII JSON serialization."""
        payload = json.dumps(
            self.model_dump(mode="json"),
            ensure_ascii=True,
            separators=(",", ":"),
        )
        return len(payload.encode("utf-8"))


def _strict_payload_or_raise(
    obj: Any, expected_cls: type[BaseModel], *, reason: str
) -> dict[str, Any]:
    if type(obj) is not expected_cls:
        raise OrchestrationInputError(
            f"Expected a validated {expected_cls.__name__} instance.",
            details={"reason": reason},
        )
    payload, err_kind = _extract_strict_model_payload(obj, expected_cls)
    if err_kind is not None or payload is None:
        raise OrchestrationInputError(
            f"{expected_cls.__name__} failed strict integrity inspection.",
            details={"reason": reason},
        )
    return payload


def _revalidate_source_profile(profile: Any) -> DatasetProfile:
    if type(profile) is not DatasetProfile:
        raise OrchestrationInputError(
            "profile must be a validated DatasetProfile instance.",
            details={"reason": "invalid_dataset_profile_type"},
        )
    payload = _strict_payload_or_raise(profile, DatasetProfile, reason="invalid_dataset_profile")
    policy_payload = _strict_payload_or_raise(
        payload.get("missing_value_policy"),
        MissingValuePolicy,
        reason="invalid_dataset_profile",
    )
    raw_tokens = policy_payload.get("tokens")
    if not isinstance(raw_tokens, list):
        raise OrchestrationInputError(
            "DatasetProfile missing_value_policy tokens must be a list.",
            details={"reason": "invalid_dataset_profile"},
        )
    policy_payload["tokens"] = list(raw_tokens)
    payload["missing_value_policy"] = policy_payload

    raw_columns = payload.get("columns")
    if not isinstance(raw_columns, list):
        raise OrchestrationInputError(
            "DatasetProfile columns must be a list.",
            details={"reason": "invalid_dataset_profile"},
        )
    cloned_cols: list[dict[str, Any]] = []
    for col in raw_columns:
        col_payload = _strict_payload_or_raise(col, ColumnProfile, reason="invalid_dataset_profile")
        if col_payload.get("numeric_stats") is not None:
            num_payload = _strict_payload_or_raise(
                col_payload["numeric_stats"],
                NumericStatistics,
                reason="invalid_dataset_profile",
            )
            raw_quantiles = num_payload.get("quantiles")
            if not isinstance(raw_quantiles, dict):
                raise OrchestrationInputError(
                    "NumericStatistics quantiles must be a dict.",
                    details={"reason": "invalid_dataset_profile"},
                )
            num_payload["quantiles"] = dict(raw_quantiles)
            col_payload["numeric_stats"] = num_payload
        if col_payload.get("categorical_stats") is not None:
            cat_payload = _strict_payload_or_raise(
                col_payload["categorical_stats"],
                CategoricalStatistics,
                reason="invalid_dataset_profile",
            )
            raw_top = cat_payload.get("top_values")
            if not isinstance(raw_top, list):
                raise OrchestrationInputError(
                    "CategoricalStatistics top_values must be a list.",
                    details={"reason": "invalid_dataset_profile"},
                )
            cat_payload["top_values"] = [
                _strict_payload_or_raise(item, CategoryCount, reason="invalid_dataset_profile")
                for item in raw_top
            ]
            col_payload["categorical_stats"] = cat_payload
        if col_payload.get("date_stats") is not None:
            col_payload["date_stats"] = _strict_payload_or_raise(
                col_payload["date_stats"],
                DateStatistics,
                reason="invalid_dataset_profile",
            )
        cloned_cols.append(col_payload)
    payload["columns"] = cloned_cols

    raw_warnings = payload.get("warnings")
    if not isinstance(raw_warnings, list):
        raise OrchestrationInputError(
            "DatasetProfile warnings must be a list.",
            details={"reason": "invalid_dataset_profile"},
        )
    payload["warnings"] = [
        _strict_payload_or_raise(warn, DataQualityWarning, reason="invalid_dataset_profile")
        for warn in raw_warnings
    ]

    revalidation_failed = False
    try:
        return DatasetProfile.model_validate(payload)
    except (ValidationError, ValueError, TypeError):
        revalidation_failed = True
    if revalidation_failed:
        raise OrchestrationInputError(
            "DatasetProfile failed independent schema revalidation.",
            details={"reason": "invalid_dataset_profile"},
        )
    raise AssertionError("unreachable")  # pragma: no cover


def _revalidate_source_schema(schema: Any) -> DatasetSchema:
    if type(schema) is not DatasetSchema:
        raise OrchestrationInputError(
            "schema must be a validated DatasetSchema instance.",
            details={"reason": "invalid_dataset_schema_type"},
        )
    payload = _strict_payload_or_raise(schema, DatasetSchema, reason="invalid_dataset_schema")
    policy_payload = _strict_payload_or_raise(
        payload.get("missing_value_policy"),
        MissingValuePolicy,
        reason="invalid_dataset_schema",
    )
    raw_tokens = policy_payload.get("tokens")
    if not isinstance(raw_tokens, list):
        raise OrchestrationInputError(
            "DatasetSchema missing_value_policy tokens must be a list.",
            details={"reason": "invalid_dataset_schema"},
        )
    policy_payload["tokens"] = list(raw_tokens)
    payload["missing_value_policy"] = policy_payload

    raw_columns = payload.get("columns")
    if not isinstance(raw_columns, list):
        raise OrchestrationInputError(
            "DatasetSchema columns must be a list.",
            details={"reason": "invalid_dataset_schema"},
        )
    payload["columns"] = [
        _strict_payload_or_raise(col, RegisteredColumn, reason="invalid_dataset_schema")
        for col in raw_columns
    ]

    revalidation_failed = False
    try:
        return DatasetSchema.model_validate(payload)
    except (ValidationError, ValueError, TypeError):
        revalidation_failed = True
    if revalidation_failed:
        raise OrchestrationInputError(
            "DatasetSchema failed independent schema revalidation.",
            details={"reason": "invalid_dataset_schema"},
        )
    raise AssertionError("unreachable")  # pragma: no cover


def build_bounded_dataset_context(
    profile: DatasetProfile,
    schema: DatasetSchema,
    *,
    max_payload_bytes: int = DEFAULT_MAX_DATASET_CONTEXT_BYTES,
) -> BoundedDatasetContext:
    """Deterministically build a privacy-minimized `BoundedDatasetContext` from profile & schema.

    Guarantees:
    - Revalidates both `DatasetProfile` and `DatasetSchema` against bypass construction and
      verifies strict profile/schema consistency (`profile_id`, `row_count`, `column_count`,
      `missing_value_policy`, exact column order/names/types/counts).
    - Excludes ALL raw CSV rows, sample records, category-value previews
      (`category_values_omitted=True`), `source_name` (paths), credentials, and
      `AnalyticalSession` references.
    - Maps quality warnings and precision notes strictly to application-owned canonical
      summaries (zero unrestricted source-derived free-text copying).
    - Preserves every registered column name verbatim (never truncates a column name into a
      different identifier).
    - Enforces `max_payload_bytes` via progressive shedding of optional secondary metadata
      (lowest-severity trailing warnings -> optional canonical precision notes), recording
      explicit omission/truncation flags so omitted metadata is never misrepresented as
      complete. Fails closed with `OrchestrationInputError` if mandatory column metadata
      cannot fit.
    """
    if (
        isinstance(max_payload_bytes, bool)
        or not isinstance(max_payload_bytes, int)
        or not (MIN_DATASET_CONTEXT_BYTES <= max_payload_bytes <= MAX_DATASET_CONTEXT_BYTES)
    ):
        raise OrchestrationInputError(
            "max_payload_bytes must be an integer within approved context payload bounds.",
            details={"reason": "invalid_context_payload_limit"},
        )

    clean_profile = _revalidate_source_profile(profile)
    clean_schema = _revalidate_source_schema(schema)

    if clean_profile.profile_id != clean_schema.dataset_profile_id:
        raise OrchestrationInputError(
            "DatasetProfile and DatasetSchema do not share the same dataset_profile_id.",
            details={"reason": "profile_schema_mismatch"},
        )
    if (
        clean_profile.row_count != clean_schema.row_count
        or clean_profile.column_count != clean_schema.column_count
        or clean_profile.missing_value_policy != clean_schema.missing_value_policy
    ):
        raise OrchestrationInputError(
            "DatasetProfile and DatasetSchema counts or missing-value policies do not match.",
            details={"reason": "profile_schema_mismatch"},
        )
    if clean_schema.column_count > MAX_BOUNDED_CONTEXT_COLUMNS:
        raise OrchestrationInputError(
            "Dataset column count exceeds maximum supported planning context columns.",
            details={"reason": "dataset_column_limit_exceeded"},
        )

    prof_names = [c.name for c in clean_profile.columns]
    schema_names = [c.name for c in clean_schema.columns]
    if prof_names != schema_names:
        raise OrchestrationInputError(
            "DatasetProfile and DatasetSchema column names or order do not match.",
            details={"reason": "profile_schema_mismatch"},
        )

    for prof_col, reg_col in zip(clean_profile.columns, clean_schema.columns, strict=True):
        if (
            prof_col.inferred_type != reg_col.inferred_type
            or prof_col.non_null_count != reg_col.non_null_count
            or prof_col.missing_count != reg_col.null_count
        ):
            raise OrchestrationInputError(
                "DatasetProfile and DatasetSchema column metadata are inconsistent.",
                details={"reason": "profile_schema_mismatch"},
            )
        if len(reg_col.name) > MAX_BOUNDED_COLUMN_NAME_LENGTH or "\x00" in reg_col.name:
            raise OrchestrationInputError(
                "Dataset contains a column name that exceeds bounded planning identifier limits.",
                details={"reason": "column_name_limit_exceeded"},
            )

    base_columns: list[BoundedColumnSummary] = []
    for prof_col, reg_col in zip(clean_profile.columns, clean_schema.columns, strict=True):
        base_columns.append(
            BoundedColumnSummary(
                name=reg_col.name,
                inferred_type=reg_col.inferred_type,
                duckdb_type=reg_col.duckdb_type,
                nullable=reg_col.nullable,
                non_null_count=reg_col.non_null_count,
                null_count=reg_col.null_count,
                missing_percentage=round(float(prof_col.missing_percentage), 2),
                distinct_count=prof_col.distinct_count,
                exceeds_float64_exact_int=reg_col.exceeds_float64_exact_int,
                fallback_applied=reg_col.fallback_applied,
                precision_note=_canonical_precision_note(reg_col),
            )
        )

    # Order warnings deterministically by severity (HIGH -> WARNING -> INFO) preserving relative
    # order within each severity so higher-priority warnings survive shedding first.
    severity_rank = {
        WarningSeverity.HIGH: 0,
        WarningSeverity.WARNING: 1,
        WarningSeverity.INFO: 2,
    }
    ordered_raw_warnings = sorted(
        clean_profile.warnings,
        key=lambda w: severity_rank.get(w.severity, 3),
    )

    bounded_warnings: list[BoundedQualityWarningSummary] = [
        BoundedQualityWarningSummary(
            code=warn.code,
            severity=warn.severity,
            scope=warn.scope,
            column_name=warn.column_name,
            summary=_CANONICAL_WARNING_SUMMARIES[warn.code],
        )
        for warn in ordered_raw_warnings[:MAX_BOUNDED_WARNINGS]
    ]
    omitted_warnings = max(0, len(ordered_raw_warnings) - len(bounded_warnings))

    def _assemble(
        cols: Sequence[BoundedColumnSummary],
        warns: Sequence[BoundedQualityWarningSummary],
        *,
        omitted_warn_count: int,
        notes_omitted: bool,
    ) -> BoundedDatasetContext:
        build_failed = False
        try:
            return BoundedDatasetContext(
                dataset_fingerprint=clean_schema.dataset_fingerprint,
                dataset_profile_id=clean_schema.dataset_profile_id,
                table_name=clean_schema.table_name,
                row_count=clean_schema.row_count,
                column_count=clean_schema.column_count,
                duplicate_row_count=clean_profile.duplicate_row_count,
                total_missing_percentage=round(float(clean_profile.total_missing_percentage), 2),
                columns=tuple(cols),
                quality_warnings=tuple(warns),
                category_values_omitted=True,
                omitted_warnings_count=omitted_warn_count,
                precision_notes_omitted=notes_omitted,
                metadata_truncated=omitted_warn_count > 0 or notes_omitted,
            )
        except (ValidationError, ValueError, TypeError):
            build_failed = True
        if build_failed:
            raise OrchestrationInputError(
                "Unable to build valid BoundedDatasetContext from supplied profile and schema.",
                details={"reason": "invalid_dataset_context"},
            )
        raise AssertionError("unreachable")  # pragma: no cover

    # Pass 1: full value-minimized context (canonical warnings + canonical precision notes).
    ctx = _assemble(
        base_columns,
        bounded_warnings,
        omitted_warn_count=omitted_warnings,
        notes_omitted=False,
    )
    if ctx.serialized_json_bytes() <= max_payload_bytes:
        return ctx

    # Pass 2: progressively shed lowest-priority trailing warnings.
    current_warnings = list(bounded_warnings)
    current_omitted = omitted_warnings
    while current_warnings and ctx.serialized_json_bytes() > max_payload_bytes:
        current_warnings.pop()
        current_omitted += 1
        ctx = _assemble(
            base_columns,
            current_warnings,
            omitted_warn_count=current_omitted,
            notes_omitted=False,
        )
    if ctx.serialized_json_bytes() <= max_payload_bytes:
        return ctx

    # Pass 3: omit optional canonical precision notes while preserving boolean precision flags.
    had_notes = any(col.precision_note is not None for col in base_columns)
    minimal_cols = [
        col.model_copy(update={"precision_note": None}) if col.precision_note is not None else col
        for col in base_columns
    ]
    ctx = _assemble(
        minimal_cols,
        current_warnings,
        omitted_warn_count=current_omitted,
        notes_omitted=had_notes,
    )
    if ctx.serialized_json_bytes() <= max_payload_bytes:
        return ctx

    # Mandatory structural metadata (exact verbatim column names & types) still exceeds cap.
    raise OrchestrationInputError(
        "Bounded dataset context exceeds maximum UTF-8 serialized payload limit without "
        "truncating mandatory column identifiers.",
        details={"reason": "dataset_context_payload_exceeded"},
    )


def revalidate_bounded_dataset_context(value: Any) -> BoundedDatasetContext:
    """Independently revalidate a `BoundedDatasetContext` against bypass or forged inputs."""
    if type(value) is not BoundedDatasetContext:
        raise OrchestrationInputError(
            "dataset_context must be a validated BoundedDatasetContext instance.",
            details={"reason": "invalid_dataset_context_type"},
        )
    payload, err_kind = _extract_strict_model_payload(value, BoundedDatasetContext)
    if err_kind == "unexpected_fields":
        raise OrchestrationInputError(
            "BoundedDatasetContext contained unexpected extra fields.",
            details={"reason": "unexpected_context_fields"},
        )
    if err_kind == "incomplete_fields" or payload is None:
        raise OrchestrationInputError(
            "BoundedDatasetContext is missing required fields.",
            details={"reason": "incomplete_dataset_context"},
        )

    raw_cols = payload.get("columns")
    if not isinstance(raw_cols, (list, tuple)):
        raise OrchestrationInputError(
            "BoundedDatasetContext columns must be a sequence.",
            details={"reason": "invalid_dataset_context"},
        )
    rebuilt_cols: list[dict[str, Any]] = []
    for col in raw_cols:
        if type(col) is not BoundedColumnSummary:
            raise OrchestrationInputError(
                "BoundedDatasetContext contained an invalid column entry.",
                details={"reason": "invalid_dataset_context"},
            )
        col_payload, col_err = _extract_strict_model_payload(col, BoundedColumnSummary)
        if col_err is not None or col_payload is None:
            raise OrchestrationInputError(
                "BoundedColumnSummary failed strict integrity validation.",
                details={"reason": "invalid_dataset_context"},
            )
        rebuilt_cols.append(col_payload)
    payload["columns"] = tuple(rebuilt_cols)

    raw_warns = payload.get("quality_warnings")
    if not isinstance(raw_warns, (list, tuple)):
        raise OrchestrationInputError(
            "BoundedDatasetContext quality_warnings must be a sequence.",
            details={"reason": "invalid_dataset_context"},
        )
    rebuilt_warns: list[dict[str, Any]] = []
    for warn in raw_warns:
        if type(warn) is not BoundedQualityWarningSummary:
            raise OrchestrationInputError(
                "BoundedDatasetContext contained an invalid quality warning.",
                details={"reason": "invalid_dataset_context"},
            )
        warn_payload, warn_err = _extract_strict_model_payload(warn, BoundedQualityWarningSummary)
        if warn_err is not None or warn_payload is None:
            raise OrchestrationInputError(
                "BoundedQualityWarningSummary failed strict integrity validation.",
                details={"reason": "invalid_dataset_context"},
            )
        rebuilt_warns.append(warn_payload)
    payload["quality_warnings"] = tuple(rebuilt_warns)

    failure_details: dict[str, Any] | None = None
    try:
        return BoundedDatasetContext.model_validate(payload)
    except ValidationError as exc:
        failure_details = _collect_sanitized_validation_details(
            exc, BoundedDatasetContext, reason="invalid_dataset_context"
        )
    raise OrchestrationInputError(
        "BoundedDatasetContext failed independent schema revalidation.",
        details=failure_details,
    )


# ---------------------------------------------------------------------------
# Candidate planning models (Untrusted Model Output Contract)
# ---------------------------------------------------------------------------


class PlanStep(BaseModel):
    """Single candidate analytical step produced by the Investigation Planner."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    step_id: str
    purpose: str
    operation: PlannedOperationCategory
    required_columns: list[str] = Field(default_factory=list)
    expected_output_type: ExpectedStepOutputType
    depends_on: list[str] = Field(default_factory=list)
    filter_columns: list[str] = Field(default_factory=list)
    notes: str | None = None

    @field_validator("step_id", mode="before")
    @classmethod
    def _validate_step_id_field(cls, value: Any) -> str:
        return _validate_step_id(value, field_name="step_id")

    @field_validator("purpose", mode="before")
    @classmethod
    def _validate_purpose(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="purpose",
            max_length=MAX_STEP_PURPOSE_LENGTH,
            allow_newlines=False,
        )

    @field_validator("required_columns", mode="before")
    @classmethod
    def _validate_required_columns(cls, value: Any) -> list[str]:
        return _validate_unique_column_list(
            value,
            field_name="required_columns",
            max_items=MAX_STEP_REQUIRED_COLUMNS,
        )

    @field_validator("filter_columns", mode="before")
    @classmethod
    def _validate_filter_columns(cls, value: Any) -> list[str]:
        return _validate_unique_column_list(
            value,
            field_name="filter_columns",
            max_items=MAX_STEP_FILTER_COLUMNS,
        )

    @field_validator("depends_on", mode="before")
    @classmethod
    def _validate_depends_on(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("depends_on must be a list of step IDs.")
        if len(value) > MAX_STEP_DEPENDS_ON:
            raise ValueError(f"depends_on must contain at most {MAX_STEP_DEPENDS_ON} entries.")
        seen: set[str] = set()
        normalized: list[str] = []
        for item in value:
            dep = _validate_step_id(item, field_name="depends_on item")
            if dep in seen:
                raise ValueError("depends_on must not contain duplicate step IDs.")
            seen.add(dep)
            normalized.append(dep)
        return normalized

    @field_validator("notes", mode="before")
    @classmethod
    def _validate_notes(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_bounded_text(
            value,
            field_name="notes",
            max_length=MAX_STEP_NOTES_LENGTH,
            allow_newlines=False,
        )

    @model_validator(mode="after")
    def _check_no_self_dependency(self) -> PlanStep:
        if self.step_id in self.depends_on:
            raise ValueError("A plan step cannot depend on itself.")
        return self


class CandidateInvestigationPlan(BaseModel):
    """Structured untrusted candidate plan emitted by the Investigation Planner Crew.

    Decision-specific invariants:
    - `executable`: requires `1..8` steps; `clarification_request` and `unsupported_reason`
      must both be `None`.
    - `needs_clarification`: requires `0` steps, nonblank `clarification_request`, and
      `unsupported_reason=None`.
    - `unsupported`: requires `0` steps, nonblank `unsupported_reason`, and
      `clarification_request=None`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    plan_status: PlanDecision
    objective: str
    steps: list[PlanStep] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    clarification_request: str | None = None
    unsupported_reason: str | None = None

    @field_validator("objective", mode="before")
    @classmethod
    def _validate_objective(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="objective",
            max_length=MAX_PLAN_OBJECTIVE_LENGTH,
            allow_newlines=False,
        )

    @field_validator("steps", mode="before")
    @classmethod
    def _validate_steps_container(cls, value: Any) -> list[Any]:
        if not isinstance(value, list):
            raise ValueError("steps must be a list of PlanStep objects.")
        if len(value) > MAX_PLAN_STEPS:
            raise ValueError(f"steps must contain at most {MAX_PLAN_STEPS} items.")
        return list(value)

    @field_validator("limitations", mode="before")
    @classmethod
    def _validate_limitations(cls, value: Any) -> list[str]:
        return _validate_bounded_unique_str_list(
            value,
            field_name="limitations",
            min_items=0,
            max_items=MAX_PLAN_LIMITATIONS,
            max_item_length=MAX_PLAN_LIMITATION_LENGTH,
        )

    @field_validator("clarification_request", mode="before")
    @classmethod
    def _validate_clarification_request(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_bounded_text(
            value,
            field_name="clarification_request",
            max_length=MAX_CLARIFICATION_REQUEST_LENGTH,
            allow_newlines=False,
        )

    @field_validator("unsupported_reason", mode="before")
    @classmethod
    def _validate_unsupported_reason(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_bounded_text(
            value,
            field_name="unsupported_reason",
            max_length=MAX_UNSUPPORTED_REASON_LENGTH,
            allow_newlines=False,
        )

    @model_validator(mode="after")
    def _check_decision_invariants(self) -> CandidateInvestigationPlan:
        if self.plan_status == PlanDecision.EXECUTABLE:
            if not (MIN_PLAN_STEPS <= len(self.steps) <= MAX_PLAN_STEPS):
                raise ValueError(
                    f"executable plans must contain between {MIN_PLAN_STEPS} and "
                    f"{MAX_PLAN_STEPS} steps."
                )
            if self.clarification_request is not None:
                raise ValueError("executable plans must not include clarification_request.")
            if self.unsupported_reason is not None:
                raise ValueError("executable plans must not include unsupported_reason.")
        elif self.plan_status == PlanDecision.NEEDS_CLARIFICATION:
            if len(self.steps) != 0:
                raise ValueError("needs_clarification plans must not contain steps.")
            if self.clarification_request is None:
                raise ValueError("needs_clarification plans require clarification_request.")
            if self.unsupported_reason is not None:
                raise ValueError("needs_clarification plans must not include unsupported_reason.")
        elif self.plan_status == PlanDecision.UNSUPPORTED:
            if len(self.steps) != 0:
                raise ValueError("unsupported plans must not contain steps.")
            if self.unsupported_reason is None:
                raise ValueError("unsupported plans require unsupported_reason.")
            if self.clarification_request is not None:
                raise ValueError("unsupported plans must not include clarification_request.")
        return self


def revalidate_candidate_plan(value: Any) -> CandidateInvestigationPlan:
    """Independently revalidate a `CandidateInvestigationPlan` with defensive cloning.

    Rejects wrong types, `model_construct` bypasses, extra fields/attributes, and mutated
    nested collections without leaking raw untrusted field values.
    """
    if type(value) is not CandidateInvestigationPlan:
        raise OrchestrationOutputError(
            "Candidate plan must be a CandidateInvestigationPlan instance.",
            details={"reason": "unexpected_plan_type"},
        )
    payload, err_kind = _extract_strict_model_payload(value, CandidateInvestigationPlan)
    if err_kind == "unexpected_fields":
        raise OrchestrationOutputError(
            "CandidateInvestigationPlan contained unexpected extra fields.",
            details={"reason": "unexpected_output_fields"},
        )
    if err_kind == "incomplete_fields" or payload is None:
        raise OrchestrationOutputError(
            "CandidateInvestigationPlan is missing required fields.",
            details={"reason": "incomplete_structured_output"},
        )

    raw_steps = payload.get("steps")
    if not isinstance(raw_steps, list):
        raise OrchestrationOutputError(
            "CandidateInvestigationPlan steps must be a list.",
            details={"reason": "invalid_structured_output"},
        )
    rebuilt_steps: list[dict[str, Any]] = []
    for step in raw_steps:
        if type(step) is not PlanStep:
            raise OrchestrationOutputError(
                "CandidateInvestigationPlan contained an invalid PlanStep entry.",
                details={"reason": "invalid_structured_output"},
            )
        step_payload, step_err = _extract_strict_model_payload(step, PlanStep)
        if step_err == "unexpected_fields":
            raise OrchestrationOutputError(
                "PlanStep contained unexpected extra fields.",
                details={"reason": "unexpected_output_fields"},
            )
        if step_err == "incomplete_fields" or step_payload is None:
            raise OrchestrationOutputError(
                "PlanStep is missing required fields.",
                details={"reason": "incomplete_structured_output"},
            )
        for list_field in ("required_columns", "depends_on", "filter_columns"):
            raw_list = step_payload.get(list_field)
            if not isinstance(raw_list, list):
                raise OrchestrationOutputError(
                    "PlanStep list field failed type integrity validation.",
                    details={"reason": "invalid_structured_output"},
                )
            step_payload[list_field] = list(raw_list)
        rebuilt_steps.append(step_payload)
    payload["steps"] = rebuilt_steps

    raw_limitations = payload.get("limitations")
    if not isinstance(raw_limitations, list):
        raise OrchestrationOutputError(
            "CandidateInvestigationPlan limitations must be a list.",
            details={"reason": "invalid_structured_output"},
        )
    payload["limitations"] = list(raw_limitations)

    failure_details: dict[str, Any] | None = None
    try:
        return CandidateInvestigationPlan.model_validate(payload)
    except ValidationError as exc:
        failure_details = _collect_sanitized_validation_details(
            exc, CandidateInvestigationPlan, reason="invalid_structured_output"
        )
    raise OrchestrationOutputError(
        "CandidateInvestigationPlan failed independent schema revalidation.",
        details=failure_details,
    )


# ---------------------------------------------------------------------------
# Application-owned validated plan, config, & stage result models
# ---------------------------------------------------------------------------


class ValidatedPlanStep(BaseModel):
    """Deeply immutable, application-validated analytical plan step."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    step_id: str
    purpose: str
    operation: PlannedOperationCategory
    tool_name: AnalyticalToolName
    required_columns: tuple[str, ...]
    expected_output_type: ExpectedStepOutputType
    depends_on: tuple[str, ...]
    filter_columns: tuple[str, ...]
    notes: str | None = None

    @field_validator("step_id", mode="before")
    @classmethod
    def _validate_step_id_field(cls, value: Any) -> str:
        return _validate_step_id(value, field_name="step_id")

    @field_validator("purpose", mode="before")
    @classmethod
    def _validate_purpose(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="purpose",
            max_length=MAX_STEP_PURPOSE_LENGTH,
            allow_newlines=False,
        )

    @field_validator("required_columns", mode="before")
    @classmethod
    def _validate_required_columns(cls, value: Any) -> tuple[str, ...]:
        return tuple(
            _validate_unique_column_list(
                value,
                field_name="required_columns",
                max_items=MAX_STEP_REQUIRED_COLUMNS,
            )
        )

    @field_validator("filter_columns", mode="before")
    @classmethod
    def _validate_filter_columns(cls, value: Any) -> tuple[str, ...]:
        return tuple(
            _validate_unique_column_list(
                value,
                field_name="filter_columns",
                max_items=MAX_STEP_FILTER_COLUMNS,
            )
        )

    @field_validator("depends_on", mode="before")
    @classmethod
    def _validate_depends_on(cls, value: Any) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)):
            raise ValueError("depends_on must be a sequence of step IDs.")
        if len(value) > MAX_STEP_DEPENDS_ON:
            raise ValueError(f"depends_on must contain at most {MAX_STEP_DEPENDS_ON} entries.")
        seen: set[str] = set()
        normalized: list[str] = []
        for item in value:
            dep = _validate_step_id(item, field_name="depends_on item")
            if dep in seen:
                raise ValueError("depends_on must not contain duplicate step IDs.")
            seen.add(dep)
            normalized.append(dep)
        return tuple(normalized)

    @field_validator("notes", mode="before")
    @classmethod
    def _validate_notes(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_bounded_text(
            value,
            field_name="notes",
            max_length=MAX_STEP_NOTES_LENGTH,
            allow_newlines=False,
        )

    @model_validator(mode="after")
    def _check_tool_mapping_and_self_dep(self) -> ValidatedPlanStep:
        if self.step_id in self.depends_on:
            raise ValueError("ValidatedPlanStep cannot depend on itself.")
        expected_tool = OPERATION_TO_ANALYTICAL_TOOL[self.operation]
        if self.tool_name != expected_tool:
            raise ValueError("tool_name must match operation mapping.")
        return self


class ValidatedInvestigationPlan(BaseModel):
    """Application-owned, deterministically validated investigation plan.

    Separates validated planner decisions from application-stamped metadata
    (`dataset_fingerprint`, `dataset_profile_id`, `enabled_tools`, `execution_order`,
    `validation_notes`). Structural validity guarantees schema, column, operation, tool,
    and DAG compatibility only—it does NOT prove that executing the plan will answer the
    user's question semantically.

    Downstream Phase 3.3 trust-boundary note: frozen models and immutable tuples alone do NOT
    protect against Pydantic `model_construct()` or `model_copy(update=...)` bypasses; the
    Data Analyst stage MUST independently revalidate `ValidatedInvestigationPlan` before use.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    plan_status: PlanDecision
    objective: str
    steps: tuple[ValidatedPlanStep, ...] = ()
    execution_order: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    clarification_request: str | None = None
    unsupported_reason: str | None = None
    dataset_fingerprint: str
    dataset_profile_id: str
    enabled_tools: tuple[AnalyticalToolName, ...]
    validation_notes: tuple[str, ...] = ()

    @field_validator("objective", mode="before")
    @classmethod
    def _validate_objective(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="objective",
            max_length=MAX_PLAN_OBJECTIVE_LENGTH,
            allow_newlines=False,
        )

    @field_validator("dataset_fingerprint", "dataset_profile_id", mode="before")
    @classmethod
    def _validate_ids(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="dataset identifier",
            max_length=MAX_BOUNDED_IDENTIFIER_LENGTH,
            allow_newlines=False,
        )

    @field_validator("enabled_tools", mode="before")
    @classmethod
    def _validate_enabled_tools(cls, value: Any) -> tuple[AnalyticalToolName, ...]:
        return _validate_enabled_tools_input(value)

    @field_validator("limitations", mode="before")
    @classmethod
    def _validate_limitations(cls, value: Any) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)):
            raise ValueError("limitations must be a sequence of strings.")
        return tuple(
            _validate_bounded_unique_str_list(
                list(value),
                field_name="limitations",
                min_items=0,
                max_items=MAX_PLAN_LIMITATIONS,
                max_item_length=MAX_PLAN_LIMITATION_LENGTH,
            )
        )

    @field_validator("validation_notes", mode="before")
    @classmethod
    def _validate_validation_notes(cls, value: Any) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)):
            raise ValueError("validation_notes must be a sequence of strings.")
        return tuple(
            _validate_bounded_unique_str_list(
                list(value),
                field_name="validation_notes",
                min_items=0,
                max_items=MAX_VALIDATION_NOTES,
                max_item_length=MAX_VALIDATION_NOTE_LENGTH,
            )
        )

    @field_validator("clarification_request", mode="before")
    @classmethod
    def _validate_clarification_request(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_bounded_text(
            value,
            field_name="clarification_request",
            max_length=MAX_CLARIFICATION_REQUEST_LENGTH,
            allow_newlines=False,
        )

    @field_validator("unsupported_reason", mode="before")
    @classmethod
    def _validate_unsupported_reason(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_bounded_text(
            value,
            field_name="unsupported_reason",
            max_length=MAX_UNSUPPORTED_REASON_LENGTH,
            allow_newlines=False,
        )

    @model_validator(mode="after")
    def _check_validated_plan_invariants(self) -> ValidatedInvestigationPlan:
        if self.plan_status == PlanDecision.EXECUTABLE:
            if not (MIN_PLAN_STEPS <= len(self.steps) <= MAX_PLAN_STEPS):
                raise ValueError("Executable ValidatedInvestigationPlan requires 1..8 steps.")
            if self.clarification_request is not None or self.unsupported_reason is not None:
                raise ValueError(
                    "Executable ValidatedInvestigationPlan must not carry non-executable reasons."
                )
            step_ids = [s.step_id for s in self.steps]
            if len(set(step_ids)) != len(step_ids):
                raise ValueError("ValidatedInvestigationPlan step_ids must be unique.")
            if len(self.execution_order) != len(step_ids) or set(self.execution_order) != set(
                step_ids
            ):
                raise ValueError(
                    "execution_order must be an exact permutation of validated step_ids."
                )
            position = {sid: idx for idx, sid in enumerate(self.execution_order)}
            for step in self.steps:
                for dep in step.depends_on:
                    if dep not in position or position[dep] >= position[step.step_id]:
                        raise ValueError("execution_order violates step dependency ordering.")
        elif self.plan_status == PlanDecision.NEEDS_CLARIFICATION:
            if self.steps or self.execution_order:
                raise ValueError("needs_clarification plan must have no steps or execution_order.")
            if self.clarification_request is None or self.unsupported_reason is not None:
                raise ValueError("needs_clarification plan requires clarification_request only.")
        elif self.plan_status == PlanDecision.UNSUPPORTED:
            if self.steps or self.execution_order:
                raise ValueError("unsupported plan must have no steps or execution_order.")
            if self.unsupported_reason is None or self.clarification_request is not None:
                raise ValueError("unsupported plan requires unsupported_reason only.")
        return self

    def get_ordered_steps(self) -> tuple[ValidatedPlanStep, ...]:
        """Return validated plan steps ordered by deterministic topological `execution_order`."""
        by_id = {step.step_id: step for step in self.steps}
        return tuple(by_id[step_id] for step_id in self.execution_order)


class PlannerConfig(BaseModel):
    """Frozen, validated application-owned configuration for the Investigation Planner stage.

    Context-overflow policy: `fail_fast_on_context_overflow` is restricted strictly to `True`
    because automatic CrewAI context summarization (`respect_context_window=True`) and
    compaction (`use_better_compaction=True`) are prohibited in the Investigation Planner.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    max_plan_steps: int = DEFAULT_MAX_PLAN_STEPS
    enabled_tools: tuple[AnalyticalToolName, ...] = APPROVED_PLANNING_TOOL_ORDER
    max_iter: int = DEFAULT_PLANNER_MAX_ITER
    fail_fast_on_context_overflow: Literal[True] = True
    max_context_payload_bytes: int = DEFAULT_MAX_DATASET_CONTEXT_BYTES

    @field_validator("max_plan_steps", mode="before")
    @classmethod
    def _validate_max_plan_steps(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_plan_steps",
            min_value=MIN_PLAN_STEPS,
            max_value=MAX_PLAN_STEPS,
        )

    @field_validator("enabled_tools", mode="before")
    @classmethod
    def _validate_enabled_tools_field(cls, value: Any) -> tuple[AnalyticalToolName, ...]:
        return _validate_enabled_tools_input(value)

    @field_validator("max_iter", mode="before")
    @classmethod
    def _validate_max_iter(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_iter",
            min_value=MIN_PLANNER_MAX_ITER,
            max_value=MAX_PLANNER_MAX_ITER,
        )

    @field_validator("fail_fast_on_context_overflow", mode="before")
    @classmethod
    def _validate_fail_fast(cls, value: Any) -> Literal[True]:
        if value is not True:
            raise ValueError(
                "fail_fast_on_context_overflow must be True for Investigation Planner; "
                "automatic context summarization and compaction are prohibited."
            )
        return True

    @field_validator("max_context_payload_bytes", mode="before")
    @classmethod
    def _validate_max_context_bytes(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_context_payload_bytes",
            min_value=MIN_DATASET_CONTEXT_BYTES,
            max_value=MAX_DATASET_CONTEXT_BYTES,
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> PlannerConfig:
        """Sanitized constructor for programmatic `PlannerConfig` creation."""
        if not isinstance(data, Mapping):
            raise OrchestrationInputError(
                "Planner configuration must be a mapping.",
                details={"reason": "invalid_planner_config"},
            )
        failure_details: dict[str, Any] | None = None
        try:
            return cls(**data)
        except ValidationError as exc:
            failure_details = _collect_sanitized_validation_details(
                exc, cls, reason="invalid_planner_config"
            )
        raise OrchestrationInputError("Invalid PlannerConfig.", details=failure_details)


def revalidate_planner_config(value: Any) -> PlannerConfig:
    """Independently revalidate a `PlannerConfig` against bypass construction."""
    if value is None:
        return PlannerConfig()
    if type(value) is not PlannerConfig:
        raise OrchestrationInputError(
            "config must be None or a validated PlannerConfig instance.",
            details={"reason": "invalid_planner_config_type"},
        )
    payload, err_kind = _extract_strict_model_payload(value, PlannerConfig)
    if err_kind is not None or payload is None:
        raise OrchestrationInputError(
            "PlannerConfig failed strict integrity validation.",
            details={"reason": "invalid_planner_config"},
        )
    if payload.get("fail_fast_on_context_overflow") is not True:
        raise OrchestrationInputError(
            "PlannerConfig requires fail_fast_on_context_overflow=True.",
            details={"reason": "invalid_planner_config"},
        )
    failure_details: dict[str, Any] | None = None
    try:
        return PlannerConfig.model_validate(payload)
    except ValidationError as exc:
        failure_details = _collect_sanitized_validation_details(
            exc, PlannerConfig, reason="invalid_planner_config"
        )
    raise OrchestrationInputError(
        "PlannerConfig failed independent schema revalidation.",
        details=failure_details,
    )


class PlannerStageResult(BaseModel):
    """Application-owned terminal result returned by `run_investigation_planner()`."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    question: str
    plan: ValidatedInvestigationPlan
    provider_counters: ProviderRequestCounters
    provider_requests_used: int
    dataset_context_bytes: int
    dataset_context_truncated: bool
    elapsed_ms: float

    @field_validator("question", mode="before")
    @classmethod
    def _validate_question(cls, value: Any) -> str:
        if (
            not isinstance(value, str)
            or not value.strip()
            or _has_control_chars(value, allow_newlines=True)
        ):
            raise ValueError("question must be a valid nonblank string.")
        return value.strip()

    @field_validator("provider_requests_used", mode="before")
    @classmethod
    def _validate_requests_used(cls, value: Any) -> int:
        return _validate_strict_non_negative_int(value, field_name="provider_requests_used")

    @field_validator("dataset_context_bytes", mode="before")
    @classmethod
    def _validate_context_bytes(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("dataset_context_bytes must be a positive integer.")
        return value

    @field_validator("dataset_context_truncated", mode="before")
    @classmethod
    def _validate_truncated(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError("dataset_context_truncated must be a boolean.")
        return value

    @field_validator("elapsed_ms", mode="before")
    @classmethod
    def _validate_elapsed_ms(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("elapsed_ms must be a finite non-negative number.")
        fval = float(value)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError("elapsed_ms must be a finite non-negative number.")
        return fval
