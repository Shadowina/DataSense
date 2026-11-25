"""Typed column materialization from a validated ProfiledDataset into DuckDB.

Guarantees:
- Never invokes DuckDB `read_csv`; consumes only an integrity-verified `ProfiledDataset`
  produced by `load_and_profile_csv`.
- Validates prepared column ordering, profile column ordering, mapping keys, row/NULL counts,
  effective config, dataset fingerprint, and profile integrity hash before registration.
- Reuses canonical boolean and integer precision boundaries from `datasense.profiling`.
- Records `exceeds_float64_exact_int` from actual registered integer values (independent of
  BIGINT vs HUGEINT) so downstream operations block unreliable float-cast statistics.
- Never silently introduces new NULL values: partial date columns (`unparsed_count > 0`),
  sub-microsecond timestamps, and >128-bit integers fall back explicitly to `VARCHAR`
  with `fallback_applied=True` and a documented `fallback_reason`.
- Detects case-insensitive column-name collisions and incompatible names before table
  creation rather than silently renaming columns.
- Verifies post-insert DuckDB row count and per-column NULL counts against `DatasetProfile`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import duckdb
import pandas as pd
from pydantic import ValidationError

from datasense.analytics.exceptions import DatasetRegistrationError
from datasense.analytics.models import DatasetSchema, DuckDBType, RegisteredColumn
from datasense.profiling.models import ColumnProfile, DatasetProfile, InferredType
from datasense.profiling.profiler import (
    _BOOLEAN_FALSE_TOKENS,
    _BOOLEAN_TRUE_TOKENS,
    FLOAT64_EXACT_INT_MAX,
    INT64_MAX,
    INT64_MIN,
    ProfiledDataset,
    compute_dataset_fingerprint,
    compute_profile_integrity_hash,
)

HUGEINT_MIN = -(2**127)
HUGEINT_MAX = 2**127 - 1
_INSERT_BATCH_SIZE = 5_000
_FRACTIONAL_SECONDS_RE = re.compile(r"\.(\d+)")


@dataclass(slots=True)
class _MaterializedColumn:
    meta: RegisteredColumn
    values: list[Any]


def quote_identifier(identifier: str) -> str:
    """Safely double-quote a SQL identifier, escaping internal double quotes."""
    if not identifier or "\x00" in identifier:
        raise DatasetRegistrationError("SQL identifier cannot be empty or contain null characters.")
    return '"' + identifier.replace('"', '""') + '"'


def validate_column_names(names: Sequence[str]) -> None:
    """Reject empty, null-bearing, or case-insensitively colliding column names.

    DuckDB treats unquoted and quoted column lookups case-insensitively within a table
    schema (`CREATE TABLE t ("A" INT, "a" INT)` fails with a duplicate column error).
    Detecting collisions upfront yields a clear, deterministic DatasetRegistrationError.
    """
    if not names:
        raise DatasetRegistrationError("Cannot register a dataset with zero columns.")

    seen_lower: dict[str, str] = {}
    collisions: list[tuple[str, str]] = []

    for name in names:
        if not name or name.strip() == "":
            raise DatasetRegistrationError("Dataset contains an empty or whitespace column name.")
        if "\x00" in name:
            raise DatasetRegistrationError("Dataset column name contains a null character.")

        lowered = name.lower()
        if lowered in seen_lower:
            collisions.append((seen_lower[lowered], name))
        else:
            seen_lower[lowered] = name

    if collisions:
        raise DatasetRegistrationError(
            "Dataset contains case-insensitive column-name collisions that are incompatible "
            "with DuckDB table schemas.",
            details={"colliding_column_count": len(collisions)},
        )


def validate_prepared_dataset(prepared: ProfiledDataset) -> DatasetProfile:
    """Validate internal consistency of a ProfiledDataset prior to DuckDB registration.

    Checks column names and ordering, value-mapping keys, row and NULL counts, effective
    missing-value config, dataset fingerprint, and profile integrity hash.
    """
    try:
        profile = prepared.profile
    except (ValidationError, ValueError) as exc:
        raise DatasetRegistrationError(
            "Prepared dataset contains an invalid DatasetProfile snapshot."
        ) from exc

    profile_col_names = tuple(col.name for col in profile.columns)
    if prepared.columns != profile_col_names:
        raise DatasetRegistrationError(
            "Prepared dataset column names or ordering do not match DatasetProfile."
        )

    mapping_keys = set(prepared.column_values.keys())
    expected_keys = set(prepared.columns)
    if mapping_keys != expected_keys or len(prepared.column_values) != len(prepared.columns):
        raise DatasetRegistrationError(
            "Prepared dataset column_values keys do not match declared columns."
        )

    expected_tokens = sorted(prepared.config.missing_value_tokens)
    if profile.missing_value_policy.tokens != expected_tokens:
        raise DatasetRegistrationError(
            "Prepared dataset profiling configuration does not match "
            "DatasetProfile.missing_value_policy."
        )

    for col_profile in profile.columns:
        raw_vals = prepared.column_values[col_profile.name]
        if len(raw_vals) != profile.row_count:
            raise DatasetRegistrationError(
                f"Column '{col_profile.name}' length does not match profile row_count."
            )
        missing_count = sum(1 for v in raw_vals if v is None)
        if missing_count != col_profile.missing_count:
            raise DatasetRegistrationError(
                f"Column '{col_profile.name}' missing count does not match DatasetProfile."
            )

    expected_fingerprint = compute_dataset_fingerprint(
        columns=prepared.columns,
        column_values=prepared.column_values,
        row_count=profile.row_count,
        config=prepared.config,
    )
    if expected_fingerprint != prepared.dataset_fingerprint:
        raise DatasetRegistrationError(
            "Prepared dataset_fingerprint does not match normalized dataset values and config."
        )

    expected_integrity = compute_profile_integrity_hash(
        prepared.dataset_fingerprint,
        profile,
        prepared.config,
    )
    if expected_integrity != prepared.profile_integrity_hash:
        raise DatasetRegistrationError(
            "Prepared profile_integrity_hash does not match DatasetProfile metadata and config."
        )

    return profile


def _has_sub_microsecond_precision(raw_values: Sequence[str | None]) -> bool:
    """Return True if any timestamp contains non-zero sub-microsecond (nanosecond) digits."""
    for value in raw_values:
        if value is None:
            continue
        match = _FRACTIONAL_SECONDS_RE.search(value)
        if match:
            frac = match.group(1)
            if len(frac) > 6 and int(frac[6:]) != 0:
                return True
    return False


def _materialize_integer_column(
    col_profile: ColumnProfile,
    raw_values: Sequence[str | None],
) -> _MaterializedColumn:
    exact_values: list[int | None] = []
    min_int: int | None = None
    max_int: int | None = None

    for val in raw_values:
        if val is None:
            exact_values.append(None)
        else:
            try:
                parsed = int(val.strip())
            except ValueError as exc:
                raise DatasetRegistrationError(
                    f"Column '{col_profile.name}' contains a non-integer value inconsistent "
                    "with its profiled INTEGER type."
                ) from exc
            exact_values.append(parsed)
            if min_int is None or parsed < min_int:
                min_int = parsed
            if max_int is None or parsed > max_int:
                max_int = parsed

    if min_int is None or max_int is None:
        raise DatasetRegistrationError(
            f"Column '{col_profile.name}' is typed as INTEGER but has no non-null values."
        )

    exceeds_f64_exact = abs(min_int) > FLOAT64_EXACT_INT_MAX or abs(max_int) > FLOAT64_EXACT_INT_MAX

    if min_int >= INT64_MIN and max_int <= INT64_MAX:
        precision_note: str | None = None
        if exceeds_f64_exact:
            precision_note = (
                "Stored as exact 64-bit BIGINT in DuckDB; values exceed IEEE-754 float64 exact "
                "integer precision (±2^53), so float-cast statistics are restricted."
            )
        return _MaterializedColumn(
            meta=RegisteredColumn(
                name=col_profile.name,
                inferred_type=col_profile.inferred_type,
                duckdb_type=DuckDBType.BIGINT,
                nullable=col_profile.missing_count > 0,
                non_null_count=col_profile.non_null_count,
                null_count=col_profile.missing_count,
                exceeds_float64_exact_int=exceeds_f64_exact,
                precision_note=precision_note,
            ),
            values=exact_values,
        )

    if min_int >= HUGEINT_MIN and max_int <= HUGEINT_MAX:
        return _MaterializedColumn(
            meta=RegisteredColumn(
                name=col_profile.name,
                inferred_type=col_profile.inferred_type,
                duckdb_type=DuckDBType.HUGEINT,
                nullable=col_profile.missing_count > 0,
                non_null_count=col_profile.non_null_count,
                null_count=col_profile.missing_count,
                exceeds_float64_exact_int=True,
                precision_note=(
                    "Stored as exact 128-bit HUGEINT in DuckDB; values exceed IEEE-754 float64 "
                    "exact integer precision (±2^53), so float-cast statistics are restricted."
                ),
            ),
            values=exact_values,
        )

    # Exceeds DuckDB 128-bit HUGEINT range -> preserve verbatim as VARCHAR.
    return _MaterializedColumn(
        meta=RegisteredColumn(
            name=col_profile.name,
            inferred_type=col_profile.inferred_type,
            duckdb_type=DuckDBType.VARCHAR,
            nullable=col_profile.missing_count > 0,
            non_null_count=col_profile.non_null_count,
            null_count=col_profile.missing_count,
            exceeds_float64_exact_int=True,
            fallback_applied=True,
            fallback_reason=(
                "Integer values exceed DuckDB 128-bit HUGEINT range [-2^127, 2^127 - 1]; "
                "registered as VARCHAR to preserve exact digits without overflow."
            ),
            precision_note="Registered as VARCHAR because values exceed 128-bit integer bounds.",
        ),
        values=list(raw_values),
    )


def _materialize_float_column(
    col_profile: ColumnProfile,
    raw_values: Sequence[str | None],
) -> _MaterializedColumn:
    converted: list[float | None] = []
    for val in raw_values:
        if val is None:
            converted.append(None)
        else:
            try:
                parsed = float(val.strip())
            except ValueError as exc:
                raise DatasetRegistrationError(
                    f"Column '{col_profile.name}' contains a non-float value inconsistent "
                    "with its profiled FLOAT type."
                ) from exc
            if not math.isfinite(parsed):
                raise DatasetRegistrationError(
                    f"Column '{col_profile.name}' contains a non-finite float value."
                )
            converted.append(parsed)

    return _MaterializedColumn(
        meta=RegisteredColumn(
            name=col_profile.name,
            inferred_type=col_profile.inferred_type,
            duckdb_type=DuckDBType.DOUBLE,
            nullable=col_profile.missing_count > 0,
            non_null_count=col_profile.non_null_count,
            null_count=col_profile.missing_count,
        ),
        values=converted,
    )


def _materialize_boolean_column(
    col_profile: ColumnProfile,
    raw_values: Sequence[str | None],
) -> _MaterializedColumn:
    converted: list[bool | None] = []
    for val in raw_values:
        if val is None:
            converted.append(None)
            continue
        token = val.strip().lower()
        if token in _BOOLEAN_TRUE_TOKENS:
            converted.append(True)
        elif token in _BOOLEAN_FALSE_TOKENS:
            converted.append(False)
        else:
            raise DatasetRegistrationError(
                f"Column '{col_profile.name}' contains an unrecognized boolean token."
            )

    return _MaterializedColumn(
        meta=RegisteredColumn(
            name=col_profile.name,
            inferred_type=col_profile.inferred_type,
            duckdb_type=DuckDBType.BOOLEAN,
            nullable=col_profile.missing_count > 0,
            non_null_count=col_profile.non_null_count,
            null_count=col_profile.missing_count,
        ),
        values=converted,
    )


def _materialize_temporal_column(
    col_profile: ColumnProfile,
    raw_values: Sequence[str | None],
) -> _MaterializedColumn:
    date_stats = col_profile.date_stats
    if date_stats is None or date_stats.unparsed_count > 0:
        return _MaterializedColumn(
            meta=RegisteredColumn(
                name=col_profile.name,
                inferred_type=col_profile.inferred_type,
                duckdb_type=DuckDBType.VARCHAR,
                nullable=col_profile.missing_count > 0,
                non_null_count=col_profile.non_null_count,
                null_count=col_profile.missing_count,
                fallback_applied=True,
                fallback_reason=(
                    "Partially parsed temporal column contains unparsed non-missing values; "
                    "registered as VARCHAR to avoid silently introducing NULLs."
                ),
            ),
            values=list(raw_values),
        )

    is_datetime = col_profile.inferred_type == InferredType.DATETIME
    if is_datetime and _has_sub_microsecond_precision(raw_values):
        return _MaterializedColumn(
            meta=RegisteredColumn(
                name=col_profile.name,
                inferred_type=col_profile.inferred_type,
                duckdb_type=DuckDBType.VARCHAR,
                nullable=col_profile.missing_count > 0,
                non_null_count=col_profile.non_null_count,
                null_count=col_profile.missing_count,
                fallback_applied=True,
                fallback_reason=(
                    "Timestamp values include non-zero sub-microsecond (nanosecond) precision "
                    "not preserved by microsecond TIMESTAMP; registered as VARCHAR to avoid "
                    "silent precision truncation."
                ),
                precision_note="Sub-microsecond precision preserved as VARCHAR.",
            ),
            values=list(raw_values),
        )

    inferred_fmt = date_stats.inferred_format or "ISO8601"
    is_utc_aware = inferred_fmt == "ISO8601 (UTC-normalized)"
    stripped_series = pd.Series(
        [None if v is None else v.strip() for v in raw_values], dtype="string"
    )

    try:
        if is_utc_aware:
            parsed = pd.to_datetime(stripped_series, format="ISO8601", errors="raise", utc=True)
        elif inferred_fmt == "ISO8601":
            parsed = pd.to_datetime(stripped_series, format="ISO8601", errors="raise")
        else:
            parsed = pd.to_datetime(stripped_series, format=inferred_fmt, errors="raise")
    except (ValueError, TypeError, pd.errors.OutOfBoundsDatetime):
        return _MaterializedColumn(
            meta=RegisteredColumn(
                name=col_profile.name,
                inferred_type=col_profile.inferred_type,
                duckdb_type=DuckDBType.VARCHAR,
                nullable=col_profile.missing_count > 0,
                non_null_count=col_profile.non_null_count,
                null_count=col_profile.missing_count,
                fallback_applied=True,
                fallback_reason=(
                    "Temporal values could not be converted without loss (for example, "
                    "out-of-range calendar dates); registered as VARCHAR."
                ),
            ),
            values=list(raw_values),
        )

    # Confirm zero unexpected NULLs were introduced during parsing.
    converted: list[Any] = []
    for raw_v, ts in zip(raw_values, parsed.tolist(), strict=True):
        if raw_v is None:
            converted.append(None)
        elif pd.isna(ts):
            raise DatasetRegistrationError(
                f"Unexpected NULL introduced while converting temporal column '{col_profile.name}'."
            )
        elif is_datetime:
            converted.append(ts.to_pydatetime())
        else:
            converted.append(ts.date())

    if is_datetime:
        duckdb_type = DuckDBType.TIMESTAMPTZ if is_utc_aware else DuckDBType.TIMESTAMP
        precision_note = (
            "Microsecond precision TIMESTAMPTZ (UTC-normalized)."
            if is_utc_aware
            else "Microsecond precision timezone-naive TIMESTAMP."
        )
    else:
        duckdb_type = DuckDBType.DATE
        precision_note = None

    return _MaterializedColumn(
        meta=RegisteredColumn(
            name=col_profile.name,
            inferred_type=col_profile.inferred_type,
            duckdb_type=duckdb_type,
            nullable=col_profile.missing_count > 0,
            non_null_count=col_profile.non_null_count,
            null_count=col_profile.missing_count,
            precision_note=precision_note,
        ),
        values=converted,
    )


def _materialize_column(
    col_profile: ColumnProfile,
    raw_values: Sequence[str | None],
) -> _MaterializedColumn:
    inferred = col_profile.inferred_type

    if inferred == InferredType.EMPTY:
        if any(v is not None for v in raw_values):
            raise DatasetRegistrationError(
                f"Column '{col_profile.name}' is typed as EMPTY but contains non-null values."
            )
        return _MaterializedColumn(
            meta=RegisteredColumn(
                name=col_profile.name,
                inferred_type=inferred,
                duckdb_type=DuckDBType.VARCHAR,
                nullable=True,
                non_null_count=0,
                null_count=col_profile.missing_count,
            ),
            values=[None] * len(raw_values),
        )

    if inferred == InferredType.INTEGER:
        return _materialize_integer_column(col_profile, raw_values)

    if inferred == InferredType.FLOAT:
        return _materialize_float_column(col_profile, raw_values)

    if inferred == InferredType.BOOLEAN:
        return _materialize_boolean_column(col_profile, raw_values)

    if inferred in (InferredType.DATE, InferredType.DATETIME):
        return _materialize_temporal_column(col_profile, raw_values)

    # IDENTIFIER and CATEGORICAL remain verbatim VARCHAR (preserving leading zeros & raw text).
    return _MaterializedColumn(
        meta=RegisteredColumn(
            name=col_profile.name,
            inferred_type=inferred,
            duckdb_type=DuckDBType.VARCHAR,
            nullable=col_profile.missing_count > 0,
            non_null_count=col_profile.non_null_count,
            null_count=col_profile.missing_count,
        ),
        values=list(raw_values),
    )


def materialize_dataset_into_duckdb(
    conn: duckdb.DuckDBPyConnection,
    prepared: ProfiledDataset,
    *,
    table_name: str,
) -> DatasetSchema:
    """Validate a ProfiledDataset, materialize it into DuckDB, and verify row/NULL parity."""
    profile = validate_prepared_dataset(prepared)
    validate_column_names(prepared.columns)

    materialized: list[_MaterializedColumn] = []
    for col_profile in profile.columns:
        raw_vals = prepared.column_values[col_profile.name]
        mat_col = _materialize_column(col_profile, raw_vals)

        # Pre-insert parity check: never introduce new NULLs.
        actual_non_null = sum(1 for v in mat_col.values if v is not None)
        actual_null = len(mat_col.values) - actual_non_null
        if (
            actual_non_null != col_profile.non_null_count
            or actual_null != col_profile.missing_count
        ):
            raise DatasetRegistrationError(
                f"Converted NULL parity mismatch for column '{col_profile.name}'."
            )
        materialized.append(mat_col)

    quoted_table = quote_identifier(table_name)
    column_defs = ", ".join(
        f"{quote_identifier(col.meta.name)} {col.meta.duckdb_type.value}" for col in materialized
    )

    try:
        conn.execute(f"CREATE TABLE {quoted_table} ({column_defs})")
    except duckdb.Error as exc:
        raise DatasetRegistrationError("Failed to create typed DuckDB table for dataset.") from exc

    if profile.row_count > 0:
        placeholders = ", ".join("?" for _ in materialized)
        insert_sql = f"INSERT INTO {quoted_table} VALUES ({placeholders})"
        col_lists = [col.values for col in materialized]

        try:
            for start in range(0, profile.row_count, _INSERT_BATCH_SIZE):
                end = min(start + _INSERT_BATCH_SIZE, profile.row_count)
                batch = [tuple(col_vals[i] for col_vals in col_lists) for i in range(start, end)]
                conn.executemany(insert_sql, batch)
        except duckdb.Error as exc:
            raise DatasetRegistrationError(
                "Failed to insert validated rows into DuckDB table."
            ) from exc

    # Post-insert verification directly from DuckDB.
    count_exprs = ["COUNT(*)"] + [
        f"COUNT({quote_identifier(col.meta.name)})" for col in materialized
    ]
    verify_sql = f"SELECT {', '.join(count_exprs)} FROM {quoted_table}"
    try:
        verify_row = conn.execute(verify_sql).fetchone()
    except duckdb.Error as exc:
        raise DatasetRegistrationError("Failed to verify registered DuckDB table counts.") from exc

    if verify_row is None or int(verify_row[0]) != profile.row_count:
        raise DatasetRegistrationError(
            "Post-registration row count in DuckDB does not match DatasetProfile."
        )

    for idx, col in enumerate(materialized, start=1):
        db_non_null = int(verify_row[idx])
        db_null = profile.row_count - db_non_null
        if db_non_null != col.meta.non_null_count or db_null != col.meta.null_count:
            raise DatasetRegistrationError(
                f"Post-registration NULL count mismatch in DuckDB for column '{col.meta.name}'."
            )

    return DatasetSchema(
        table_name=table_name,
        dataset_profile_id=profile.profile_id,
        dataset_fingerprint=prepared.dataset_fingerprint,
        row_count=profile.row_count,
        column_count=profile.column_count,
        columns=[col.meta for col in materialized],
        missing_value_policy=profile.missing_value_policy,
    )
