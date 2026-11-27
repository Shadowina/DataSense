"""Trusted, deterministic analytical operations over an AnalyticalSession.

NULL handling, filter compatibility & statistical precision semantics:
- `count_rows` counts all rows matching optional `WHERE` filters (including rows with NULLs).
- `grouped_aggregation` uses standard SQL NULL semantics: aggregate functions (`SUM`, `AVG`,
  `MIN`, `MAX`, `MEDIAN`, `STDDEV_SAMP`, `COUNT(col)`) ignore NULL values in the target
  column, while `COUNT(*)` counts all rows per group and NULL group keys form their own
  group ordered `NULLS LAST`.
- **Large-integer statistical policy (column-level)**: When an integer column has
  `exceeds_float64_exact_int=True` (contains at least one registered value outside `±2^53`),
  exact integer operations (`COUNT`, `COUNT_DISTINCT`, `MIN`, `MAX`, and exact `SUM`) remain
  supported, whereas DuckDB float-cast operations (`AVG`, `MEDIAN`, `STDDEV`, `QUANTILE_CONT`,
  `CORR`) are not executed because implicit `DOUBLE` conversion can silently corrupt results
  or collapse distinct values to zero variance. This conservative column-level policy may
  restrict float statistics even on a filtered subset whose values fall within `±2^53`.
- **Filter parameter compatibility matrix** (`IS_NULL` / `IS_NOT_NULL` allowed on all types):
  - `BIGINT`: Python `int` only (rejects `bool`), within `[-2^63, 2^63 - 1]`.
  - `HUGEINT`: Python `int` only (rejects `bool`), within `[-2^127, 2^127 - 1]`.
  - `DOUBLE`: Finite Python `float` or `int` (rejects `bool`).
  - `BOOLEAN`: Python `bool` only, with `EQ` / `NEQ` operators only.
  - `VARCHAR`: Python `str` only.
  - `DATE`: Python `date` (not `datetime`) or strict ISO `YYYY-MM-DD` string.
  - `TIMESTAMP`: Timezone-naive Python `datetime` or naive ISO datetime string.
  - `TIMESTAMPTZ`: Timezone-aware Python `datetime` or timezone-aware ISO datetime string.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from datetime import UTC, date, datetime
from typing import Any

from datasense.analytics.exceptions import UnsupportedOperationError
from datasense.analytics.materializer import HUGEINT_MAX, HUGEINT_MIN, quote_identifier
from datasense.analytics.models import (
    NUMERIC_DUCKDB_TYPES,
    AggregationOp,
    AggregationSpec,
    CorrelationSummary,
    DatasetSchema,
    DescriptiveStatsSummary,
    DuckDBType,
    EvidenceRecord,
    FilterOp,
    FilterSpec,
    OrderSpec,
    RegisteredColumn,
)
from datasense.analytics.session import AnalyticalSession
from datasense.profiling.profiler import INT64_MAX, INT64_MIN

_NUMERIC_ONLY_AGGREGATIONS: frozenset[AggregationOp] = frozenset(
    {AggregationOp.SUM, AggregationOp.AVG, AggregationOp.MEDIAN, AggregationOp.STDDEV}
)
_FLOAT_CAST_AGGREGATIONS: frozenset[AggregationOp] = frozenset(
    {AggregationOp.AVG, AggregationOp.MEDIAN, AggregationOp.STDDEV}
)

_FILTER_SQL_OPS: dict[FilterOp, str] = {
    FilterOp.EQ: "=",
    FilterOp.NEQ: "!=",
    FilterOp.GT: ">",
    FilterOp.GTE: ">=",
    FilterOp.LT: "<",
    FilterOp.LTE: "<=",
}

_STRICT_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_TZ_SUFFIX_RE = re.compile(r"(?:Z|[+-]\d{2}:?\d{2})$", re.IGNORECASE)


def _require_column(schema: DatasetSchema, name: str) -> RegisteredColumn:
    col = schema.get_column(name)
    if col is None:
        raise UnsupportedOperationError(
            f"Column '{name}' does not exist in registered dataset '{schema.table_name}'.",
            details={"column": name},
        )
    return col


def _require_numeric_column(schema: DatasetSchema, name: str) -> RegisteredColumn:
    col = _require_column(schema, name)
    if col.duckdb_type not in NUMERIC_DUCKDB_TYPES:
        raise UnsupportedOperationError(
            f"Column '{name}' has DuckDB type '{col.duckdb_type.value}' (inferred as "
            f"'{col.inferred_type.value}') and does not support numeric operations.",
            details={
                "column": name,
                "duckdb_type": col.duckdb_type.value,
                "inferred_type": col.inferred_type.value,
            },
        )
    return col


def _validate_and_bind_filter_value(col: RegisteredColumn, spec: FilterSpec) -> Any:
    """Validate FilterSpec value against the column's DuckDBType without silent coercion."""
    val = spec.value
    dtype = col.duckdb_type

    if dtype == DuckDBType.BIGINT:
        if isinstance(val, bool) or not isinstance(val, int):
            raise UnsupportedOperationError(
                f"Filter on BIGINT column '{col.name}' requires an integer value.",
                details={"column": col.name, "duckdb_type": dtype.value},
            )
        if not (INT64_MIN <= val <= INT64_MAX):
            raise UnsupportedOperationError(
                f"Filter integer value for BIGINT column '{col.name}' is outside signed "
                "64-bit integer range [-2^63, 2^63 - 1].",
                details={"column": col.name, "duckdb_type": dtype.value},
            )
        return val

    if dtype == DuckDBType.HUGEINT:
        if isinstance(val, bool) or not isinstance(val, int):
            raise UnsupportedOperationError(
                f"Filter on HUGEINT column '{col.name}' requires an integer value.",
                details={"column": col.name, "duckdb_type": dtype.value},
            )
        if not (HUGEINT_MIN <= val <= HUGEINT_MAX):
            raise UnsupportedOperationError(
                f"Filter integer value for HUGEINT column '{col.name}' is outside signed "
                "128-bit integer range [-2^127, 2^127 - 1].",
                details={"column": col.name, "duckdb_type": dtype.value},
            )
        return val

    if dtype == DuckDBType.DOUBLE:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise UnsupportedOperationError(
                f"Filter on DOUBLE column '{col.name}' requires a finite numeric value.",
                details={"column": col.name, "duckdb_type": dtype.value},
            )
        try:
            as_float = float(val)
        except OverflowError as exc:
            raise UnsupportedOperationError(
                f"Filter value for DOUBLE column '{col.name}' overflows float64.",
                details={"column": col.name, "duckdb_type": dtype.value},
            ) from exc
        if not math.isfinite(as_float):
            raise UnsupportedOperationError(
                f"Filter value for DOUBLE column '{col.name}' must be finite.",
                details={"column": col.name, "duckdb_type": dtype.value},
            )
        return val

    if dtype == DuckDBType.BOOLEAN:
        if not isinstance(val, bool):
            raise UnsupportedOperationError(
                f"Filter on BOOLEAN column '{col.name}' requires a boolean value.",
                details={"column": col.name, "duckdb_type": dtype.value},
            )
        if spec.op not in (FilterOp.EQ, FilterOp.NEQ):
            raise UnsupportedOperationError(
                f"BOOLEAN column '{col.name}' only supports equality/inequality or NULL filters.",
                details={"column": col.name, "op": spec.op.value},
            )
        return val

    if dtype == DuckDBType.VARCHAR:
        if not isinstance(val, str):
            raise UnsupportedOperationError(
                f"Filter on VARCHAR column '{col.name}' requires a string value.",
                details={"column": col.name, "duckdb_type": dtype.value},
            )
        return val

    if dtype == DuckDBType.DATE:
        if isinstance(val, date) and not isinstance(val, datetime):
            return val
        if isinstance(val, str) and _STRICT_ISO_DATE_RE.match(val.strip()):
            try:
                return date.fromisoformat(val.strip())
            except ValueError as exc:
                raise UnsupportedOperationError(
                    f"Filter value for DATE column '{col.name}' is not a valid calendar date.",
                    details={"column": col.name, "duckdb_type": dtype.value},
                ) from exc
        raise UnsupportedOperationError(
            f"Filter on DATE column '{col.name}' requires a Python date or 'YYYY-MM-DD' string.",
            details={"column": col.name, "duckdb_type": dtype.value},
        )

    if dtype == DuckDBType.TIMESTAMP:
        if isinstance(val, datetime):
            if val.tzinfo is not None:
                raise UnsupportedOperationError(
                    f"Filter on timezone-naive TIMESTAMP column '{col.name}' requires a "
                    "timezone-naive datetime.",
                    details={"column": col.name, "duckdb_type": dtype.value},
                )
            return val
        if isinstance(val, str):
            cleaned = val.strip()
            if _ISO_TZ_SUFFIX_RE.search(cleaned):
                raise UnsupportedOperationError(
                    f"Filter on timezone-naive TIMESTAMP column '{col.name}' cannot accept a "
                    "timezone-aware timestamp string.",
                    details={"column": col.name, "duckdb_type": dtype.value},
                )
            try:
                parsed_naive = datetime.fromisoformat(cleaned)
            except ValueError as exc:
                raise UnsupportedOperationError(
                    f"Filter value for TIMESTAMP column '{col.name}' is not a valid ISO datetime.",
                    details={"column": col.name, "duckdb_type": dtype.value},
                ) from exc
            if parsed_naive.tzinfo is not None:
                raise UnsupportedOperationError(
                    f"Filter on timezone-naive TIMESTAMP column '{col.name}' requires a "
                    "timezone-naive datetime.",
                    details={"column": col.name, "duckdb_type": dtype.value},
                )
            return parsed_naive
        raise UnsupportedOperationError(
            f"Filter on TIMESTAMP column '{col.name}' requires a timezone-naive datetime or "
            "ISO datetime string.",
            details={"column": col.name, "duckdb_type": dtype.value},
        )

    if dtype == DuckDBType.TIMESTAMPTZ:
        if isinstance(val, datetime):
            if val.tzinfo is None:
                raise UnsupportedOperationError(
                    f"Filter on timezone-aware TIMESTAMPTZ column '{col.name}' requires a "
                    "timezone-aware datetime.",
                    details={"column": col.name, "duckdb_type": dtype.value},
                )
            return val.astimezone(UTC)
        if isinstance(val, str):
            cleaned = val.strip()
            if not _ISO_TZ_SUFFIX_RE.search(cleaned):
                raise UnsupportedOperationError(
                    f"Filter on timezone-aware TIMESTAMPTZ column '{col.name}' requires an "
                    "explicit timezone offset (e.g., 'Z' or '+00:00').",
                    details={"column": col.name, "duckdb_type": dtype.value},
                )
            try:
                parsed_aware = datetime.fromisoformat(cleaned)
            except ValueError as exc:
                raise UnsupportedOperationError(
                    f"Filter value for TIMESTAMPTZ column '{col.name}' is not a valid ISO "
                    "timestamp.",
                    details={"column": col.name, "duckdb_type": dtype.value},
                ) from exc
            if parsed_aware.tzinfo is None:
                raise UnsupportedOperationError(
                    f"Filter on TIMESTAMPTZ column '{col.name}' requires a timezone-aware value.",
                    details={"column": col.name, "duckdb_type": dtype.value},
                )
            return parsed_aware.astimezone(UTC)
        raise UnsupportedOperationError(
            f"Filter on TIMESTAMPTZ column '{col.name}' requires a timezone-aware datetime or "
            "ISO timestamp string.",
            details={"column": col.name, "duckdb_type": dtype.value},
        )

    raise UnsupportedOperationError(
        f"Filtering is not supported for column '{col.name}' of type '{dtype.value}'."
    )


def _build_where_clause(
    schema: DatasetSchema,
    filters: Sequence[FilterSpec] | None,
) -> tuple[str, list[Any]]:
    if not filters:
        return "", []

    clauses: list[str] = []
    params: list[Any] = []
    for spec in filters:
        col = _require_column(schema, spec.column)
        quoted_col = quote_identifier(spec.column)
        if spec.op == FilterOp.IS_NULL:
            clauses.append(f"{quoted_col} IS NULL")
        elif spec.op == FilterOp.IS_NOT_NULL:
            clauses.append(f"{quoted_col} IS NOT NULL")
        else:
            bound_val = _validate_and_bind_filter_value(col, spec)
            sql_op = _FILTER_SQL_OPS[spec.op]
            clauses.append(f"{quoted_col} {sql_op} ?")
            params.append(bound_val)

    return " WHERE " + " AND ".join(clauses), params


def _build_aggregation_expr(
    schema: DatasetSchema,
    spec: AggregationSpec,
) -> tuple[str, str]:
    if spec.op == AggregationOp.COUNT:
        if spec.column is None:
            alias = spec.alias or "count_all"
            return f"COUNT(*) AS {quote_identifier(alias)}", alias
        _require_column(schema, spec.column)
        alias = spec.alias or f"count_{spec.column}"
        return f"COUNT({quote_identifier(spec.column)}) AS {quote_identifier(alias)}", alias

    assert spec.column is not None
    if spec.op in _NUMERIC_ONLY_AGGREGATIONS:
        col_meta = _require_numeric_column(schema, spec.column)
        if spec.op in _FLOAT_CAST_AGGREGATIONS and col_meta.exceeds_float64_exact_int:
            raise UnsupportedOperationError(
                f"Aggregation '{spec.op.value}' is not supported on integer column "
                f"'{spec.column}' because its values exceed IEEE-754 float64 exact integer "
                "precision (±2^53) and would suffer silent floating-point rounding.",
                details={"column": spec.column, "op": spec.op.value},
            )
    else:
        _require_column(schema, spec.column)

    quoted_col = quote_identifier(spec.column)
    alias = spec.alias or f"{spec.op.value}_{spec.column}"
    quoted_alias = quote_identifier(alias)

    if spec.op == AggregationOp.COUNT_DISTINCT:
        return f"COUNT(DISTINCT {quoted_col}) AS {quoted_alias}", alias
    if spec.op == AggregationOp.SUM:
        return f"SUM({quoted_col}) AS {quoted_alias}", alias
    if spec.op == AggregationOp.AVG:
        return f"AVG({quoted_col}) AS {quoted_alias}", alias
    if spec.op == AggregationOp.MIN:
        return f"MIN({quoted_col}) AS {quoted_alias}", alias
    if spec.op == AggregationOp.MAX:
        return f"MAX({quoted_col}) AS {quoted_alias}", alias
    if spec.op == AggregationOp.MEDIAN:
        return f"MEDIAN({quoted_col}) AS {quoted_alias}", alias
    if spec.op == AggregationOp.STDDEV:
        return f"STDDEV_SAMP({quoted_col}) AS {quoted_alias}", alias

    raise UnsupportedOperationError(f"Unsupported aggregation operation: {spec.op}.")


def inspect_schema(session: AnalyticalSession) -> tuple[DatasetSchema, EvidenceRecord]:
    """Return the registered DatasetSchema and an EvidenceRecord of DuckDB table metadata."""
    schema = session.schema
    sql = (
        "SELECT column_name, data_type, is_nullable "
        "FROM information_schema.columns "
        "WHERE table_name = ? "
        "ORDER BY ordinal_position ASC"
    )
    evidence = session._execute_trusted_sql(
        sql,
        [schema.table_name],
        operation_type="schema_inspection",
    )
    return schema, evidence


def count_rows(
    session: AnalyticalSession,
    *,
    filters: Sequence[FilterSpec] | None = None,
) -> tuple[int, EvidenceRecord]:
    """Count rows matching optional parameterized filters and return EvidenceRecord."""
    schema = session.schema
    where_sql, params = _build_where_clause(schema, filters)
    sql = f"SELECT COUNT(*) AS row_count FROM {quote_identifier(schema.table_name)}{where_sql}"
    evidence = session._execute_trusted_sql(sql, params, operation_type="row_count")
    row_count = int(evidence.result.rows[0]["row_count"])
    return row_count, evidence


def grouped_aggregation(
    session: AnalyticalSession,
    *,
    group_by: Sequence[str],
    aggregations: Sequence[AggregationSpec],
    filters: Sequence[FilterSpec] | None = None,
    order_by: Sequence[OrderSpec] | None = None,
    limit: int | None = None,
) -> EvidenceRecord:
    """Execute a deterministic grouped aggregation with allowlisted operations and ordering."""
    schema = session.schema
    if not aggregations:
        raise UnsupportedOperationError("grouped_aggregation requires at least one aggregation.")

    if limit is not None and limit < 1:
        raise UnsupportedOperationError("limit must be a positive integer.")

    seen_output_names: set[str] = set()
    seen_output_lower: set[str] = set()
    select_parts: list[str] = []
    group_cols: list[str] = []

    for col_name in group_by:
        _require_column(schema, col_name)
        lowered = col_name.lower()
        if lowered in seen_output_lower:
            raise UnsupportedOperationError(
                f"Duplicate or case-insensitively colliding group_by column '{col_name}'.",
                details={"column": col_name},
            )
        seen_output_names.add(col_name)
        seen_output_lower.add(lowered)
        group_cols.append(col_name)
        select_parts.append(quote_identifier(col_name))

    for agg in aggregations:
        expr, alias = _build_aggregation_expr(schema, agg)
        lowered_alias = alias.lower()
        if lowered_alias in seen_output_lower:
            raise UnsupportedOperationError(
                f"Duplicate or case-insensitively colliding output column alias '{alias}' "
                "in grouped_aggregation.",
                details={"alias": alias},
            )
        seen_output_names.add(alias)
        seen_output_lower.add(lowered_alias)
        select_parts.append(expr)

    where_sql, params = _build_where_clause(schema, filters)
    table_sql = quote_identifier(schema.table_name)
    sql = f"SELECT {', '.join(select_parts)} FROM {table_sql}{where_sql}"

    if group_cols:
        group_clause = ", ".join(quote_identifier(c) for c in group_cols)
        sql += f" GROUP BY {group_clause}"

    # Deterministic ordering: honor explicit order_by, then append remaining group_by tie-breakers.
    order_clauses: list[str] = []
    ordered_cols: set[str] = set()
    if order_by:
        for spec in order_by:
            if spec.column not in seen_output_names:
                raise UnsupportedOperationError(
                    f"order_by column '{spec.column}' is not in the query output columns.",
                    details={"column": spec.column},
                )
            direction_sql = "DESC" if spec.direction == "desc" else "ASC"
            order_clauses.append(f"{quote_identifier(spec.column)} {direction_sql} NULLS LAST")
            ordered_cols.add(spec.column)

    for col_name in group_cols:
        if col_name not in ordered_cols:
            order_clauses.append(f"{quote_identifier(col_name)} ASC NULLS LAST")

    if order_clauses:
        sql += " ORDER BY " + ", ".join(order_clauses)

    return session._execute_trusted_sql(
        sql,
        params,
        operation_type="grouped_aggregation",
        max_rows_override=limit,
    )


def filtered_descriptive_stats(
    session: AnalyticalSession,
    *,
    column: str,
    filters: Sequence[FilterSpec] | None = None,
) -> DescriptiveStatsSummary:
    """Compute filtered descriptive statistics for a validated numeric column.

    For integer columns with `exceeds_float64_exact_int=True`, executes only exact
    `COUNT`, `MIN`, and `MAX` queries and omits float-cast statistics (`mean`, `median`,
    `std`, `q25`, `q75`) with explicit precision limitations.
    """
    schema = session.schema
    col_meta = _require_numeric_column(schema, column)
    where_sql, params = _build_where_clause(schema, filters)
    quoted_col = quote_identifier(column)
    quoted_table = quote_identifier(schema.table_name)

    precision_notes = [col_meta.precision_note] if col_meta.precision_note else []

    if col_meta.exceeds_float64_exact_int:
        exact_sql = (
            f"SELECT "
            f"COUNT(*) AS filtered_row_count, "
            f"COUNT({quoted_col}) AS non_null_count, "
            f"MIN({quoted_col}) AS min_val, "
            f"MAX({quoted_col}) AS max_val "
            f"FROM {quoted_table}{where_sql}"
        )
        policy_note = (
            f"Column '{column}' contains integer values exceeding IEEE-754 float64 exact "
            "integer precision (±2^53); floating-point descriptive statistics (mean, median, "
            "std, q25, q75) were not executed to prevent silent rounding (conservative "
            "column-level policy)."
        )
        if policy_note not in precision_notes:
            precision_notes.append(policy_note)

        evidence = session._execute_trusted_sql(
            exact_sql,
            params,
            operation_type="filtered_descriptive_stats",
            extra_warnings=[policy_note],
            extra_precision_notes=precision_notes,
        )
        row = evidence.result.rows[0]
        filtered_count = int(row["filtered_row_count"])
        non_null_count = int(row["non_null_count"])
        null_count = filtered_count - non_null_count

        if non_null_count == 0:
            evidence = evidence.model_copy(
                update={
                    "warnings": [
                        *evidence.warnings,
                        f"No non-null values in column '{column}' matched the filter criteria; "
                        "descriptive statistics are unavailable.",
                    ]
                }
            )

        return DescriptiveStatsSummary(
            column=column,
            filtered_row_count=filtered_count,
            non_null_count=non_null_count,
            null_count=null_count,
            min=row["min_val"],
            max=row["max_val"],
            mean=None,
            median=None,
            std=None,
            q25=None,
            q75=None,
            evidence=evidence,
        )

    sql = (
        f"SELECT "
        f"COUNT(*) AS filtered_row_count, "
        f"COUNT({quoted_col}) AS non_null_count, "
        f"MIN({quoted_col}) AS min_val, "
        f"MAX({quoted_col}) AS max_val, "
        f"AVG({quoted_col}) AS mean_val, "
        f"MEDIAN({quoted_col}) AS median_val, "
        f"STDDEV_SAMP({quoted_col}) AS std_val, "
        f"QUANTILE_CONT({quoted_col}, 0.25) AS q25_val, "
        f"QUANTILE_CONT({quoted_col}, 0.75) AS q75_val "
        f"FROM {quoted_table}{where_sql}"
    )

    evidence = session._execute_trusted_sql(
        sql,
        params,
        operation_type="filtered_descriptive_stats",
        extra_precision_notes=precision_notes,
    )
    row = evidence.result.rows[0]
    filtered_count = int(row["filtered_row_count"])
    non_null_count = int(row["non_null_count"])
    null_count = filtered_count - non_null_count

    extra_warnings: list[str] = []
    if non_null_count == 0:
        extra_warnings.append(
            f"No non-null values in column '{column}' matched the filter criteria; "
            "descriptive statistics are unavailable."
        )
    elif non_null_count == 1:
        extra_warnings.append(
            f"Only 1 non-null value in column '{column}' matched the filter criteria; "
            "sample standard deviation is undefined and omitted."
        )

    if extra_warnings:
        evidence = evidence.model_copy(update={"warnings": [*evidence.warnings, *extra_warnings]})

    def _to_optional_float(val: Any) -> float | None:
        if val is None:
            return None
        parsed = float(val)
        return parsed if math.isfinite(parsed) else None

    return DescriptiveStatsSummary(
        column=column,
        filtered_row_count=filtered_count,
        non_null_count=non_null_count,
        null_count=null_count,
        min=row["min_val"],
        max=row["max_val"],
        mean=_to_optional_float(row["mean_val"]),
        median=_to_optional_float(row["median_val"]),
        std=_to_optional_float(row["std_val"]),
        q25=_to_optional_float(row["q25_val"]),
        q75=_to_optional_float(row["q75_val"]),
        evidence=evidence,
    )


def pearson_correlation(
    session: AnalyticalSession,
    *,
    column_x: str,
    column_y: str,
    filters: Sequence[FilterSpec] | None = None,
) -> CorrelationSummary:
    """Compute pairwise Pearson correlation over complete non-null numeric pairs.

    If either column is an integer column exceeding IEEE-754 float64 exact integer
    precision (±2^53), DuckDB's float-cast `CORR` is not executed; instead, an exact
    pair count is returned with `available=False` and an explicit precision reason.
    """
    schema = session.schema
    col_x_meta = _require_numeric_column(schema, column_x)
    col_y_meta = _require_numeric_column(schema, column_y)
    where_sql, params = _build_where_clause(schema, filters)

    qx = quote_identifier(column_x)
    qy = quote_identifier(column_y)
    qt = quote_identifier(schema.table_name)
    pair_cond = f"{qx} IS NOT NULL AND {qy} IS NOT NULL"

    precision_notes = [
        note for note in (col_x_meta.precision_note, col_y_meta.precision_note) if note
    ]

    if col_x_meta.exceeds_float64_exact_int or col_y_meta.exceeds_float64_exact_int:
        affected = [c.name for c in (col_x_meta, col_y_meta) if c.exceeds_float64_exact_int]
        reason = (
            "Pearson correlation is unavailable because integer column(s) "
            f"{', '.join(repr(n) for n in affected)} exceed IEEE-754 float64 exact integer "
            "precision (±2^53); DuckDB CORR casts integers to DOUBLE, which can cause silent "
            "precision loss or false zero variance (conservative column-level policy)."
        )
        if reason not in precision_notes:
            precision_notes.append(reason)

        count_sql = (
            f"SELECT "
            f"COUNT(*) AS total_row_count, "
            f"COUNT(CASE WHEN {pair_cond} THEN 1 END) AS valid_pair_count "
            f"FROM {qt}{where_sql}"
        )
        evidence = session._execute_trusted_sql(
            count_sql,
            params,
            operation_type="pearson_correlation",
            extra_warnings=[reason],
            extra_precision_notes=precision_notes,
        )
        row = evidence.result.rows[0]
        return CorrelationSummary(
            column_x=column_x,
            column_y=column_y,
            total_row_count=int(row["total_row_count"]),
            valid_pair_count=int(row["valid_pair_count"]),
            pearson_r=None,
            available=False,
            unavailable_reason=reason,
            evidence=evidence,
        )

    precision_notes = [
        note for note in (col_x_meta.precision_note, col_y_meta.precision_note) if note
    ]

    if col_x_meta.exceeds_float64_exact_int or col_y_meta.exceeds_float64_exact_int:
        affected = [c.name for c in (col_x_meta, col_y_meta) if c.exceeds_float64_exact_int]
        reason = (
            "Pearson correlation is unavailable because integer column(s) "
            f"{', '.join(repr(n) for n in affected)} exceed IEEE-754 float64 exact integer "
            "precision (±2^53); DuckDB CORR casts integers to DOUBLE, which can cause silent "
            "precision loss or false zero variance (conservative column-level policy)."
        )
        if reason not in precision_notes:
            precision_notes.append(reason)

        count_sql = (
            f"SELECT "
            f"COUNT(*) AS total_row_count, "
            f"COUNT(CASE WHEN {pair_cond} THEN 1 END) AS valid_pair_count "
            f"FROM {qt}{where_sql}"
        )
        evidence = session._execute_trusted_sql(
            count_sql,
            params,
            operation_type="pearson_correlation",
            extra_warnings=[reason],
            extra_precision_notes=precision_notes,
        )
        row = evidence.result.rows[0]
        return CorrelationSummary(
            column_x=column_x,
            column_y=column_y,
            total_row_count=int(row["total_row_count"]),
            valid_pair_count=int(row["valid_pair_count"]),
            pearson_r=None,
            available=False,
            unavailable_reason=reason,
            evidence=evidence,
        )

    sql = (
        f"SELECT "
        f"COUNT(*) AS total_row_count, "
        f"COUNT(CASE WHEN {pair_cond} THEN 1 END) AS valid_pair_count, "
        f"STDDEV_SAMP(CASE WHEN {pair_cond} THEN {qx} END) AS std_x, "
        f"STDDEV_SAMP(CASE WHEN {pair_cond} THEN {qy} END) AS std_y, "
        f"CORR({qx}, {qy}) AS pearson_r "
        f"FROM {qt}{where_sql}"
    )

    evidence = session._execute_trusted_sql(
        sql,
        params,
        operation_type="pearson_correlation",
        extra_precision_notes=precision_notes,
    )
    row = evidence.result.rows[0]
    total_rows = int(row["total_row_count"])
    valid_pairs = int(row["valid_pair_count"])
    std_x = row["std_x"]
    std_y = row["std_y"]
    raw_r = row["pearson_r"]

    unavailable_reason: str | None = None
    pearson_r: float | None = None

    if valid_pairs < 2:
        unavailable_reason = (
            f"Insufficient complete non-null pairs ({valid_pairs} found; at least 2 required)."
        )
    elif std_x is None or std_y is None or float(std_x) == 0.0 or float(std_y) == 0.0:
        unavailable_reason = (
            "Pearson correlation is undefined because at least one column is constant "
            "(zero variance) across complete non-null pairs."
        )
    elif raw_r is None:
        unavailable_reason = "Pearson correlation could not be represented as a finite number."
    else:
        val_r = float(raw_r)
        if not math.isfinite(val_r):
            unavailable_reason = "Pearson correlation produced a non-finite value."
        else:
            # Clamp tiny IEEE-754 rounding overshoot beyond [-1.0, 1.0].
            if 1.0 < val_r <= 1.0 + 1e-12:
                val_r = 1.0
            elif -1.0 - 1e-12 <= val_r < -1.0:
                val_r = -1.0
            pearson_r = val_r

    available = pearson_r is not None
    if not available and unavailable_reason is not None:
        evidence = evidence.model_copy(
            update={"warnings": [*evidence.warnings, unavailable_reason]}
        )

    return CorrelationSummary(
        column_x=column_x,
        column_y=column_y,
        total_row_count=total_rows,
        valid_pair_count=valid_pairs,
        pearson_r=pearson_r,
        available=available,
        unavailable_reason=unavailable_reason,
        evidence=evidence,
    )
