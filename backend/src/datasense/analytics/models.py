"""Strict JSON-serializable Pydantic models for Phase 2.1 analytical execution and evidence."""

from __future__ import annotations

import math
from datetime import date, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, Strict, field_validator, model_validator

from datasense.profiling.models import InferredType, MissingValuePolicy

StrictFilterValue = (
    Annotated[bool, Strict()]
    | Annotated[int, Strict()]
    | Annotated[float, Strict()]
    | Annotated[str, Strict()]
    | Annotated[datetime, Strict()]
    | Annotated[date, Strict()]
    | None
)


class DuckDBType(StrEnum):
    """Explicit DuckDB column SQL types supported during controlled dataset registration."""

    BIGINT = "BIGINT"
    HUGEINT = "HUGEINT"
    DOUBLE = "DOUBLE"
    BOOLEAN = "BOOLEAN"
    DATE = "DATE"
    TIMESTAMP = "TIMESTAMP"
    TIMESTAMPTZ = "TIMESTAMPTZ"
    VARCHAR = "VARCHAR"


NUMERIC_DUCKDB_TYPES: frozenset[DuckDBType] = frozenset(
    {DuckDBType.BIGINT, DuckDBType.HUGEINT, DuckDBType.DOUBLE}
)


class AggregationOp(StrEnum):
    """Allowlisted deterministic aggregation operations."""

    COUNT = "count"
    COUNT_DISTINCT = "count_distinct"
    SUM = "sum"
    AVG = "avg"
    MIN = "min"
    MAX = "max"
    MEDIAN = "median"
    STDDEV = "stddev"


class FilterOp(StrEnum):
    """Allowlisted deterministic filter operators."""

    EQ = "eq"
    NEQ = "neq"
    GT = "gt"
    GTE = "gte"
    LT = "lt"
    LTE = "lte"
    IS_NULL = "is_null"
    IS_NOT_NULL = "is_not_null"


class FilterSpec(BaseModel):
    """Parameterized WHERE predicate specification with strict (non-coercing) value typing.

    Pydantic strict typing preserves exact Python types (`bool`, `int`, `float`, `str`,
    `date`, `datetime`, `None`) so downstream column-type compatibility checks never see
    silently coerced values.
    """

    model_config = ConfigDict(extra="forbid")

    column: str
    op: FilterOp
    value: StrictFilterValue = None

    @model_validator(mode="after")
    def _validate_value_for_op(self) -> FilterSpec:
        if self.op in (FilterOp.IS_NULL, FilterOp.IS_NOT_NULL):
            if self.value is not None:
                raise ValueError(f"{self.op.value} filter must not provide a comparison value.")
        elif self.value is None:
            raise ValueError(
                f"{self.op.value} filter requires a non-null comparison value; "
                "use IS_NULL or IS_NOT_NULL for NULL comparisons."
            )
        elif isinstance(self.value, float) and not math.isfinite(self.value):
            raise ValueError("Filter value must be a finite number.")
        return self


class AggregationSpec(BaseModel):
    """Allowlisted aggregation clause for grouped analytical queries."""

    model_config = ConfigDict(extra="forbid")

    op: AggregationOp
    column: str | None = None
    alias: str | None = None

    @model_validator(mode="after")
    def _validate_column_presence(self) -> AggregationSpec:
        if self.op != AggregationOp.COUNT and not self.column:
            raise ValueError(f"Aggregation '{self.op.value}' requires a target column.")
        if self.alias is not None and self.alias.strip() == "":
            raise ValueError("Aggregation alias cannot be blank.")
        return self


class OrderSpec(BaseModel):
    """Deterministic ordering clause for analytical queries."""

    model_config = ConfigDict(extra="forbid")

    column: str
    direction: Literal["asc", "desc"] = "asc"


class TypedParameter(BaseModel):
    """Explicitly type-tagged bound SQL parameter for lossless evidence & fingerprinting."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal[
        "null",
        "bool",
        "int",
        "float",
        "decimal",
        "str",
        "date",
        "timestamp",
        "timestamptz",
    ]
    value: (
        Annotated[bool, Strict()]
        | Annotated[int, Strict()]
        | Annotated[float, Strict()]
        | Annotated[str, Strict()]
        | None
    )


class RegisteredColumn(BaseModel):
    """Schema metadata for a single column registered in DuckDB."""

    model_config = ConfigDict(extra="forbid")

    name: str
    inferred_type: InferredType
    duckdb_type: DuckDBType
    nullable: bool
    non_null_count: int = Field(ge=0)
    null_count: int = Field(ge=0)
    exceeds_float64_exact_int: bool = Field(
        default=False,
        description=(
            "True when an integer column contains at least one registered value outside "
            "IEEE-754 float64 exact integer precision (±2^53). Used conservatively at "
            "column level to block unreliable float-cast statistics."
        ),
    )
    fallback_applied: bool = False
    fallback_reason: str | None = None
    precision_note: str | None = None

    @model_validator(mode="after")
    def _validate_fallback(self) -> RegisteredColumn:
        if self.fallback_applied and not self.fallback_reason:
            raise ValueError("fallback_reason must be provided when fallback_applied is True.")
        if not self.fallback_applied and self.fallback_reason is not None:
            raise ValueError("fallback_reason must be None when fallback_applied is False.")
        return self


class DatasetSchema(BaseModel):
    """Complete registered DuckDB table schema aligned with the dataset profile."""

    model_config = ConfigDict(extra="forbid")

    table_name: str
    dataset_profile_id: str
    dataset_fingerprint: str
    row_count: int = Field(ge=0)
    column_count: int = Field(ge=1)
    columns: list[RegisteredColumn]
    missing_value_policy: MissingValuePolicy

    @model_validator(mode="after")
    def _validate_schema_invariants(self) -> DatasetSchema:
        if len(self.columns) != self.column_count:
            raise ValueError(
                f"len(columns) ({len(self.columns)}) must equal column_count ({self.column_count})."
            )
        for col in self.columns:
            if col.non_null_count + col.null_count != self.row_count:
                raise ValueError(
                    f"Column '{col.name}' counts ({col.non_null_count} + {col.null_count}) "
                    f"must equal row_count ({self.row_count})."
                )
        return self

    def get_column(self, name: str) -> RegisteredColumn | None:
        """Look up a registered column by exact name."""
        for col in self.columns:
            if col.name == name:
                return col
        return None


class ResultColumn(BaseModel):
    """Metadata describing a column returned by a DuckDB analytical query.

    Note: `json_representation` describes the uniform JSON encoding used for all non-null
    values in this specific query result. For integer columns, representation may vary
    between separate query results depending on whether any returned value falls outside
    JavaScript's safe integer range [-(2^53 - 1), 2^53 - 1] (`'int'` vs `'exact_int_string'`).
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    duckdb_type: str
    json_representation: str = Field(
        description=(
            "Uniform JSON value encoding used for this result column: 'int', 'exact_int_string', "
            "'float', 'decimal_string', 'bool', 'iso_date', 'iso_datetime', 'str', 'null', "
            "or 'mixed'."
        )
    )


class QueryResult(BaseModel):
    """Bounded, JSON-safe result set returned from an analytical query.

    `returned_row_count` is always the exact number of rows in `rows`.
    `total_matching_row_count` refers to the executed query's complete result set when it
    fits within the effective row cap (`truncated=False`) — not necessarily the number of
    rows matching `WHERE` prior to an explicit SQL `LIMIT` clause. When `truncated=True`,
    it is explicitly `None` because execution stops fetching after `effective_max_rows + 1`.
    `serialized_bytes` measures the UTF-8 byte length of the serialized `rows` JSON
    payload (after final column-level normalization), not the outer `EvidenceRecord`.
    """

    model_config = ConfigDict(extra="forbid")

    columns: list[ResultColumn]
    rows: list[dict[str, Any]]
    returned_row_count: int = Field(ge=0)
    truncated: bool
    total_matching_row_count: int | None = Field(default=None, ge=0)
    serialized_bytes: int = Field(
        ge=0,
        description="UTF-8 byte length of the serialized `rows` JSON payload only.",
    )

    @model_validator(mode="after")
    def _validate_result_invariants(self) -> QueryResult:
        if len(self.rows) != self.returned_row_count:
            raise ValueError("len(rows) must equal returned_row_count.")
        if self.truncated and self.total_matching_row_count is not None:
            raise ValueError("total_matching_row_count must be None when truncated is True.")
        if not self.truncated and self.total_matching_row_count != self.returned_row_count:
            raise ValueError(
                "total_matching_row_count must equal returned_row_count when truncated is False."
            )

        seen_lower: set[str] = set()
        expected_keys: set[str] = set()
        for col in self.columns:
            lowered = col.name.lower()
            if lowered in seen_lower:
                raise ValueError(
                    f"QueryResult contains duplicate or case-insensitively colliding column "
                    f"name '{col.name}'."
                )
            seen_lower.add(lowered)
            expected_keys.add(col.name)

        for idx, row in enumerate(self.rows):
            row_keys = set(row.keys())
            if row_keys != expected_keys:
                raise ValueError(f"Row {idx} keys do not match declared QueryResult columns.")

        return self


class ExecutionPolicyMetadata(BaseModel):
    """Snapshot of the active DuckDB security and resource controls."""

    model_config = ConfigDict(extra="forbid")

    duckdb_version: str
    timezone: str = "UTC"
    memory_limit: str
    threads: int
    max_temp_directory_size: str
    query_timeout_seconds: float
    max_result_rows: int
    max_result_columns: int
    max_serialized_result_bytes: int
    external_access_disabled: bool
    python_replacements_disabled: bool
    extensions_disabled: bool
    configuration_locked: bool


class ValidationMetadata(BaseModel):
    """SQL validation policy and scope metadata attached to validated-SQL evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    policy_version: str
    dialect: str
    max_sql_length: int = Field(ge=1)
    max_ast_nodes: int = Field(ge=1)
    max_ast_depth: int = Field(ge=1)
    max_selected_expressions: int = Field(ge=1)
    max_query_limit: int = Field(ge=1)
    explicit_limit: int | None = Field(default=None, ge=1)
    effective_max_rows: int = Field(ge=1)
    referenced_tables: list[str]
    referenced_columns: list[str]


class EvidenceRecord(BaseModel):
    """Reproducible analytical evidence produced by a deterministic DuckDB operation."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    created_at: datetime
    dataset_profile_id: str
    dataset_fingerprint: str
    operation_type: str
    executed_query: str
    parameters: list[TypedParameter] = Field(default_factory=list)
    query_fingerprint: str
    result: QueryResult
    execution_ms: float = Field(ge=0.0)
    policy: ExecutionPolicyMetadata
    validation: ValidationMetadata | None = None
    warnings: list[str] = Field(default_factory=list)
    precision_limitations: list[str] = Field(default_factory=list)


class DescriptiveStatsSummary(BaseModel):
    """Structured descriptive statistics over a filtered numeric column."""

    model_config = ConfigDict(extra="forbid")

    column: str
    filtered_row_count: int = Field(ge=0)
    non_null_count: int = Field(ge=0)
    null_count: int = Field(ge=0)
    min: int | float | str | None = None
    max: int | float | str | None = None
    mean: float | None = None
    median: float | None = None
    std: float | None = None
    q25: float | None = None
    q75: float | None = None
    evidence: EvidenceRecord

    @field_validator("mean", "median", "std", "q25", "q75")
    @classmethod
    def _validate_finite(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("Statistical metric must be finite or None.")
        return value

    @model_validator(mode="after")
    def _validate_counts(self) -> DescriptiveStatsSummary:
        if self.non_null_count + self.null_count != self.filtered_row_count:
            raise ValueError("non_null_count + null_count must equal filtered_row_count.")
        return self


class CorrelationSummary(BaseModel):
    """Structured pairwise Pearson correlation result backed by EvidenceRecord."""

    model_config = ConfigDict(extra="forbid")

    column_x: str
    column_y: str
    total_row_count: int = Field(ge=0)
    valid_pair_count: int = Field(ge=0)
    pearson_r: float | None = Field(default=None, ge=-1.0, le=1.0)
    available: bool
    unavailable_reason: str | None = None
    evidence: EvidenceRecord

    @field_validator("pearson_r")
    @classmethod
    def _validate_finite_r(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("pearson_r must be finite or None.")
        return value

    @model_validator(mode="after")
    def _validate_availability(self) -> CorrelationSummary:
        if self.available and self.pearson_r is None:
            raise ValueError("pearson_r must be populated when available is True.")
        if not self.available and self.pearson_r is not None:
            raise ValueError("pearson_r must be None when available is False.")
        if not self.available and not self.unavailable_reason:
            raise ValueError("unavailable_reason must be provided when available is False.")
        if self.valid_pair_count > self.total_row_count:
            raise ValueError("valid_pair_count cannot exceed total_row_count.")
        return self
