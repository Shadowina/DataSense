"""Deterministic dataset and column profiling built on Pandas 3.x and Pydantic.

Numerical precision policy:
- Integer columns are parsed with arbitrary-precision Python `int` rather than coercing
  through signed int64 or float64, preventing uint64 wrap-around and accidental precision
  loss when large integers are mixed with negative integers.
- Identifier inference and numerical precision limits are strictly separated: large
  integers without identifier signals remain `InferredType.INTEGER`.
- When all integer values lie within exact IEEE-754 float64 integer precision
  (|v| <= 2^53 = 9,007,199,254,740,992), full float64 descriptive statistics are computed.
- When any integer exceeds ±2^53 (including values outside signed int64 [-2^63, 2^63 - 1]),
  exact integer `distinct_count` and sequential checks are still computed, while
  floating-point `numeric_stats` are omitted (`None`) and `NUMERICAL_PRECISION_EXCEEDED`
  is emitted so silently rounded or corrupted statistics are never returned.
- Float aggregates (mean, median, std, quartiles, quantiles) use max-magnitude scaling to
  avoid intermediate sum/difference overflow on extreme finite inputs (e.g. 1e308). Any
  aggregate that still cannot be represented as a finite float64 is omitted (`None` /
  excluded from `quantiles`) alongside a `NUMERICAL_OVERFLOW` warning.

Duplicate-row & missing-value semantics:
- Duplicate rows are counted after missing-value normalization (two rows with `pd.NA` in
  the same columns match as duplicates), while preserving raw formatting of non-missing
  text values (for example, 'North' and 'north' remain distinct).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from types import MappingProxyType

import pandas as pd

from datasense.profiling.config import ProfilerConfig
from datasense.profiling.loader import CSVSource, load_csv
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

INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1
FLOAT64_EXACT_INT_MAX = 2**53

_INTEGER_RE = re.compile(r"^[+-]?(?:0|[1-9]\d*)$")
_LEADING_ZERO_CODE_RE = re.compile(r"^[+-]?0\d+$")
_PURE_NUMERIC_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_ISO_DATE_LIKE_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$"
)
_ISO_TZ_SUFFIX_RE = re.compile(r"(?:Z|[+-]\d{2}:?\d{2})$", re.IGNORECASE)
_DATE_HINT_RE = re.compile(r"[-/.]|[A-Za-z]{3}")

# Full-word boolean vocabularies are unambiguous even when only one value appears;
# abbreviated single-letter pairs require both values to avoid misclassifying categorical
# codes such as direction ('N') or grade ('F').
_FULL_BOOLEAN_VOCABULARIES: tuple[frozenset[str], ...] = (
    frozenset({"true", "false"}),
    frozenset({"yes", "no"}),
)
_ABBREVIATED_BOOLEAN_VOCABULARIES: tuple[frozenset[str], ...] = (
    frozenset({"t", "f"}),
    frozenset({"y", "n"}),
)
_BOOLEAN_TRUE_TOKENS: frozenset[str] = frozenset({"true", "yes", "t", "y"})
_BOOLEAN_FALSE_TOKENS: frozenset[str] = frozenset({"false", "no", "f", "n"})

_STRONG_IDENTIFIER_EXACT_NAMES: frozenset[str] = frozenset(
    {
        "id",
        "uuid",
        "guid",
        "sku",
        "ssn",
        "zip",
        "zipcode",
        "zip_code",
        "postal_code",
        "phone",
        "phone_number",
        "account_no",
        "account_number",
        "invoice_no",
        "invoice_number",
        "order_no",
        "order_number",
    }
)
_STRONG_IDENTIFIER_SUFFIXES: tuple[str, ...] = (
    "_id",
    "_uuid",
    "_guid",
    "_sku",
    "_zip",
    "_zipcode",
    "_postal_code",
    "_account_no",
    "_account_number",
    "_order_no",
    "_order_number",
)
_STRONG_IDENTIFIER_PREFIXES: tuple[str, ...] = ("id_", "uuid_", "guid_")

_UNAMBIGUOUS_DATE_FORMATS: tuple[tuple[str, bool], ...] = (
    ("%Y-%m-%d", False),
    ("%Y/%m/%d", False),
    ("%Y-%m-%d %H:%M:%S", True),
    ("%Y-%m-%dT%H:%M:%S", True),
    ("%Y-%m-%d %H:%M", True),
    ("%d-%b-%Y", False),
    ("%b %d, %Y", False),
    ("%d %b %Y", False),
)

_FORMULA_PREFIXES: tuple[str, ...] = ("=", "@", "\t", "\r")


@dataclass(slots=True)
class _DateMatchResult:
    parsed: pd.Series
    parsed_count: int
    total_count: int
    parse_success_rate: float
    inferred_format: str
    has_time: bool
    ambiguous_slash_format: bool = False
    mixed_timezones: bool = False


def _normalize_column_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def _is_strong_identifier_name(name: str) -> bool:
    norm = _normalize_column_name(name)
    return (
        norm in _STRONG_IDENTIFIER_EXACT_NAMES
        or norm.endswith(_STRONG_IDENTIFIER_SUFFIXES)
        or norm.startswith(_STRONG_IDENTIFIER_PREFIXES)
    )


def _is_boolean_series(stripped_lower: pd.Series) -> bool:
    """Conservatively detect boolean columns.

    Full-word vocabularies (`true`/`false`, `yes`/`no`) match any non-empty subset.
    Single-letter abbreviations (`t`/`f`, `y`/`n`) require both values to be present
    so single-value categorical codes (e.g. 'N' for North or 'F' for Fail) are not
    misclassified as booleans.
    """
    unique_vals = frozenset(stripped_lower.unique().tolist())
    if not unique_vals:
        return False
    if any(unique_vals.issubset(vocab) for vocab in _FULL_BOOLEAN_VOCABULARIES):
        return True
    return any(unique_vals == vocab for vocab in _ABBREVIATED_BOOLEAN_VOCABULARIES)


def _is_strictly_sequential_exact_ints(values: list[int]) -> bool:
    """Return True if an exact integer sequence is a unique unit-step monotonic sequence."""
    if len(values) < 20 or len(set(values)) != len(values):
        return False
    first_step = values[1] - values[0]
    if first_step not in (1, -1):
        return False
    return all(values[i] - values[i - 1] == first_step for i in range(2, len(values)))


def _detect_date_series(stripped: pd.Series) -> _DateMatchResult | None:
    """Conservatively evaluate whether a non-null string series is date-like."""
    total = len(stripped)
    if total == 0:
        return None

    # Reject series composed of pure numeric strings or values without date hints.
    if bool(stripped.str.match(_PURE_NUMERIC_RE).all()):
        return None
    if not bool(stripped.str.contains(_DATE_HINT_RE).any()):
        return None

    best_parsed: pd.Series | None = None
    best_count = 0
    best_format = ""
    best_has_time = False

    # 1. Explicit unambiguous formats (all timezone-naive).
    for fmt, has_time in _UNAMBIGUOUS_DATE_FORMATS:
        parsed = pd.to_datetime(stripped, format=fmt, errors="coerce")
        count = int(parsed.notna().sum())
        if count > best_count:
            best_parsed = parsed
            best_count = count
            best_format = fmt
            best_has_time = has_time
            if count == total:
                break

    # 2. General ISO-8601 fallback (respecting timezone-naive vs timezone-aware).
    iso_mask = stripped.str.match(_ISO_DATE_LIKE_RE)
    if best_count < total and bool(iso_mask.any()):
        iso_values = stripped[iso_mask]
        tz_aware_mask = iso_values.str.contains(_ISO_TZ_SUFFIX_RE)
        tz_aware_count = int(tz_aware_mask.sum())
        tz_naive_count = len(iso_values) - tz_aware_count

        if tz_aware_count > 0 and tz_naive_count > 0:
            # Conservative policy: refuse to guess a timezone for mixed naive/aware timestamps.
            if len(iso_values) > best_count:
                return _DateMatchResult(
                    parsed=pd.Series(dtype="datetime64[ns]"),
                    parsed_count=len(iso_values),
                    total_count=total,
                    parse_success_rate=round(len(iso_values) / total, 4),
                    inferred_format="ISO8601 (mixed timezones)",
                    has_time=True,
                    mixed_timezones=True,
                )
        else:
            iso_candidates = stripped.where(iso_mask, pd.NA)
            if tz_aware_count > 0:
                parsed_iso = pd.to_datetime(
                    iso_candidates, format="ISO8601", errors="coerce", utc=True
                )
                iso_fmt = "ISO8601 (UTC-normalized)"
            else:
                parsed_iso = pd.to_datetime(iso_candidates, format="ISO8601", errors="coerce")
                iso_fmt = "ISO8601"
            iso_count = int(parsed_iso.notna().sum())
            if iso_count > best_count:
                best_parsed = parsed_iso
                best_count = iso_count
                best_format = iso_fmt
                best_has_time = True

    # 3. Check slash-separated numeric dates (%m/%d/%Y vs %d/%m/%Y) for ambiguity.
    if best_count < total and bool(stripped.str.contains("/", regex=False).any()):
        mdy = pd.to_datetime(stripped, format="%m/%d/%Y", errors="coerce")
        dmy = pd.to_datetime(stripped, format="%d/%m/%Y", errors="coerce")
        mdy_count = int(mdy.notna().sum())
        dmy_count = int(dmy.notna().sum())

        if mdy_count > best_count or dmy_count > best_count:
            if mdy_count == dmy_count and mdy_count > 0:
                return _DateMatchResult(
                    parsed=mdy,
                    parsed_count=mdy_count,
                    total_count=total,
                    parse_success_rate=round(mdy_count / total, 4),
                    inferred_format="%m/%d/%Y or %d/%m/%Y",
                    has_time=False,
                    ambiguous_slash_format=True,
                )
            if mdy_count > dmy_count:
                best_parsed = mdy
                best_count = mdy_count
                best_format = "%m/%d/%Y"
                best_has_time = False
            else:
                best_parsed = dmy
                best_count = dmy_count
                best_format = "%d/%m/%Y"
                best_has_time = False

    if best_parsed is None or best_count == 0:
        return None

    return _DateMatchResult(
        parsed=best_parsed,
        parsed_count=best_count,
        total_count=total,
        parse_success_rate=round(best_count / total, 4),
        inferred_format=best_format,
        has_time=best_has_time,
    )


def _safe_scaled_float(value: float, scale: float) -> float | None:
    """Rescale a float statistic back by `scale`, returning None on overflow."""
    rescaled = value * scale
    return rescaled if math.isfinite(rescaled) else None


def _compute_numeric_stats(
    numeric_series: pd.Series,
) -> tuple[NumericStatistics, list[str]]:
    """Compute descriptive statistics using max-magnitude scaling to avoid overflow.

    Returns `(NumericStatistics, overflowed_stat_names)`. Any aggregate that still
    cannot be represented as a finite float64 is omitted (`None` / excluded from
    `quantiles`) and recorded in `overflowed_stat_names`.
    """
    count = len(numeric_series)
    min_val = float(numeric_series.min())
    max_val = float(numeric_series.max())
    max_abs = max(abs(min_val), abs(max_val))

    overflowed: list[str] = []

    if max_abs == 0.0:
        std_val: float | None = 0.0 if count >= 2 else None
        return (
            NumericStatistics(
                min=0.0,
                max=0.0,
                mean=0.0,
                median=0.0,
                std=std_val,
                q25=0.0,
                q75=0.0,
                quantiles={"p05": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p95": 0.0},
            ),
            overflowed,
        )

    # Scale into [-1.0, 1.0] before summing/squaring/interpolating to avoid intermediate overflow.
    scaled = numeric_series / max_abs

    mean_val = _safe_scaled_float(float(scaled.mean()), max_abs)
    if mean_val is None:
        overflowed.append("mean")

    std_val = None
    if count >= 2:
        raw_scaled_std = float(scaled.std(ddof=1))
        if math.isfinite(raw_scaled_std):
            std_val = _safe_scaled_float(raw_scaled_std, max_abs)
        if std_val is None:
            overflowed.append("std")

    quantile_specs = (("p05", 0.05), ("p25", 0.25), ("p50", 0.50), ("p75", 0.75), ("p95", 0.95))
    quantiles: dict[str, float] = {}
    for label, prob in quantile_specs:
        q_scaled = float(scaled.quantile(prob))
        q_val = _safe_scaled_float(q_scaled, max_abs)
        if q_val is not None:
            # Clamp tiny scaling rounding drift back within [min_val, max_val].
            q_val = max(min_val, min(max_val, q_val))
            quantiles[label] = q_val
        else:
            overflowed.append(label)

    median_val = quantiles.get("p50")
    q25_val = quantiles.get("p25")
    q75_val = quantiles.get("p75")

    stats = NumericStatistics(
        min=min_val,
        max=max_val,
        mean=mean_val,
        median=median_val,
        std=std_val,
        q25=q25_val,
        q75=q75_val,
        quantiles=quantiles,
    )
    return stats, overflowed


def _compute_categorical_stats(
    values: pd.Series,
    top_limit: int,
) -> CategoricalStatistics:
    """Compute deterministic frequency statistics capped at top_limit values."""
    total = len(values)
    counts = values.value_counts(dropna=True)
    # Sort deterministically by descending frequency, then ascending string value.
    items = sorted(
        ((str(val), int(cnt)) for val, cnt in counts.items()),
        key=lambda item: (-item[1], item[0]),
    )
    unique_count = len(items)
    top_items = items[:top_limit]

    top_values = [
        CategoryCount(
            value=val,
            count=cnt,
            percentage=round((cnt / total) * 100.0, 4),
        )
        for val, cnt in top_items
    ]

    return CategoricalStatistics(
        unique_count=unique_count,
        top_values=top_values,
        truncated=unique_count > len(top_values),
    )


def _compute_date_stats(match: _DateMatchResult) -> tuple[InferredType, DateStatistics]:
    """Compute date/datetime type and ISO-8601 range statistics."""
    valid = match.parsed.dropna()
    min_ts = valid.min()
    max_ts = valid.max()

    has_nonzero_time = bool(
        (valid.dt.hour != 0).any()
        or (valid.dt.minute != 0).any()
        or (valid.dt.second != 0).any()
        or (valid.dt.microsecond != 0).any()
    )
    is_datetime = match.has_time or has_nonzero_time

    if is_datetime:
        inferred_type = InferredType.DATETIME
        min_str = min_ts.isoformat()
        max_str = max_ts.isoformat()
    else:
        inferred_type = InferredType.DATE
        min_str = min_ts.date().isoformat()
        max_str = max_ts.date().isoformat()

    stats = DateStatistics(
        min_date=min_str,
        max_date=max_str,
        parsed_count=match.parsed_count,
        unparsed_count=match.total_count - match.parsed_count,
        parse_success_rate=match.parse_success_rate,
        inferred_format=match.inferred_format,
    )
    return inferred_type, stats


def _has_formula_like_cells(non_null: pd.Series) -> int:
    """Count non-numeric cells starting with spreadsheet formula trigger characters."""
    count = 0
    for val in non_null.tolist():
        text = str(val)
        if not text:
            continue
        if text.startswith(_FORMULA_PREFIXES) or (
            text[0] in ("+", "-") and not _PURE_NUMERIC_RE.match(text.strip())
        ):
            count += 1
    return count


def _profile_column(
    name: str,
    series: pd.Series,
    row_count: int,
    config: ProfilerConfig,
) -> tuple[ColumnProfile, list[DataQualityWarning]]:
    """Profile a single normalized string column and collect deterministic warnings."""
    warnings: list[DataQualityWarning] = []
    missing_count = int(series.isna().sum())
    non_null_count = row_count - missing_count
    missing_pct = round((missing_count / row_count) * 100.0, 4) if row_count > 0 else 0.0

    if non_null_count == 0:
        warnings.append(
            DataQualityWarning(
                code=WarningCode.EMPTY_COLUMN,
                severity=WarningSeverity.WARNING,
                scope="column",
                column_name=name,
                message=f"Column '{name}' contains no non-null values.",
                metric_value=0,
            )
        )
        return (
            ColumnProfile(
                name=name,
                inferred_type=InferredType.EMPTY,
                inference_reason="Column contains zero non-null values.",
                non_null_count=0,
                missing_count=missing_count,
                missing_percentage=missing_pct,
                distinct_count=0,
                raw_distinct_count=0,
            ),
            warnings,
        )

    non_null = series.dropna()
    stripped = non_null.str.strip()
    stripped_lower = stripped.str.lower()
    raw_distinct_count = int(non_null.nunique())

    # Missing-value quality warnings
    if missing_pct >= config.critical_missing_threshold_pct:
        warnings.append(
            DataQualityWarning(
                code=WarningCode.HIGH_MISSING_VALUES,
                severity=WarningSeverity.HIGH,
                scope="column",
                column_name=name,
                message=(
                    f"Column '{name}' has a very high missing-value rate ({missing_pct:.2f}%)."
                ),
                metric_value=missing_pct,
            )
        )
    elif missing_pct >= config.high_missing_threshold_pct:
        warnings.append(
            DataQualityWarning(
                code=WarningCode.HIGH_MISSING_VALUES,
                severity=WarningSeverity.WARNING,
                scope="column",
                column_name=name,
                message=f"Column '{name}' has an elevated missing-value rate ({missing_pct:.2f}%).",
                metric_value=missing_pct,
            )
        )

    is_id_named = _is_strong_identifier_name(name)
    leading_zero_mask = stripped.str.match(_LEADING_ZERO_CODE_RE)
    integer_mask = stripped.str.match(_INTEGER_RE)
    has_leading_zero_codes = bool(leading_zero_mask.any())
    all_strict_integers = bool(integer_mask.all())

    inferred_type: InferredType
    inference_reason: str | None = None
    semantic_distinct_count: int = raw_distinct_count
    numeric_stats: NumericStatistics | None = None
    categorical_stats: CategoricalStatistics | None = None
    date_stats: DateStatistics | None = None

    # 1. Leading-zero digit codes (e.g. ZIP codes, padded IDs) -> identifier, never numeric
    if has_leading_zero_codes and bool((integer_mask | leading_zero_mask).all()):
        inferred_type = InferredType.IDENTIFIER
        inference_reason = (
            "Contains leading-zero numeric codes; treated as identifier rather than "
            "a numerical measurement."
        )
        categorical_stats = _compute_categorical_stats(non_null, config.top_categories_limit)
        warnings.append(
            DataQualityWarning(
                code=WarningCode.IDENTIFIER_LIKE_COLUMN,
                severity=WarningSeverity.INFO,
                scope="column",
                column_name=name,
                message=(
                    f"Column '{name}' contains leading-zero numeric codes and is classified as "
                    "an identifier rather than a numeric measurement."
                ),
                metric_value=raw_distinct_count,
            )
        )

    # 2. Strict integers (parsed with exact Python int to avoid int64/uint64/float64 corruption)
    elif all_strict_integers:
        if is_id_named:
            inferred_type = InferredType.IDENTIFIER
            inference_reason = (
                "Column name indicates an identifier; preserved as identifier rather than "
                "a numerical measurement."
            )
            categorical_stats = _compute_categorical_stats(non_null, config.top_categories_limit)
            warnings.append(
                DataQualityWarning(
                    code=WarningCode.IDENTIFIER_LIKE_COLUMN,
                    severity=WarningSeverity.INFO,
                    scope="column",
                    column_name=name,
                    message=(
                        f"Column '{name}' has integer values with an identifier-like name and "
                        "is classified as an identifier rather than a numerical measurement."
                    ),
                    metric_value=raw_distinct_count,
                )
            )
        else:
            inferred_type = InferredType.INTEGER
            exact_ints = [int(v) for v in stripped.tolist()]
            semantic_distinct_count = len(set(exact_ints))

            exceeds_int64 = any(v < INT64_MIN or v > INT64_MAX for v in exact_ints)
            exceeds_float64_exact = any(abs(v) > FLOAT64_EXACT_INT_MAX for v in exact_ints)

            if exceeds_float64_exact:
                if exceeds_int64:
                    inference_reason = (
                        "Integer values exceed signed 64-bit integer range and IEEE-754 float64 "
                        "exact integer precision (±2^53); floating-point summary statistics "
                        "omitted to prevent overflow or precision loss."
                    )
                    precision_msg = (
                        f"Column '{name}' contains integers outside signed 64-bit range "
                        "[-2^63, 2^63 - 1]; floating-point summary statistics were omitted "
                        "to prevent overflow and precision loss."
                    )
                else:
                    inference_reason = (
                        "Integer values exceed IEEE-754 float64 exact integer precision (±2^53); "
                        "floating-point summary statistics omitted to prevent silent rounding."
                    )
                    precision_msg = (
                        f"Column '{name}' contains integers exceeding exact float64 integer "
                        "precision (±2^53); floating-point summary statistics were omitted "
                        "to prevent silent precision loss."
                    )
                warnings.append(
                    DataQualityWarning(
                        code=WarningCode.NUMERICAL_PRECISION_EXCEEDED,
                        severity=WarningSeverity.WARNING,
                        scope="column",
                        column_name=name,
                        message=precision_msg,
                        metric_value=semantic_distinct_count,
                    )
                )
            else:
                float_series = pd.Series(exact_ints, dtype="float64")
                numeric_stats, overflowed = _compute_numeric_stats(float_series)
                if overflowed:
                    warnings.append(
                        DataQualityWarning(
                            code=WarningCode.NUMERICAL_OVERFLOW,
                            severity=WarningSeverity.WARNING,
                            scope="column",
                            column_name=name,
                            message=(
                                f"Column '{name}' encountered floating-point overflow while "
                                f"computing {', '.join(overflowed)}; omitted affected statistic(s)."
                            ),
                            metric_value=len(overflowed),
                        )
                    )

            if _is_strictly_sequential_exact_ints(exact_ints):
                seq_note = (
                    "All non-null values are strictly sequential unique integers; may represent "
                    "a synthetic row identifier rather than a measurement."
                )
                inference_reason = (
                    f"{inference_reason} {seq_note}" if inference_reason else seq_note
                )
                warnings.append(
                    DataQualityWarning(
                        code=WarningCode.IDENTIFIER_LIKE_COLUMN,
                        severity=WarningSeverity.INFO,
                        scope="column",
                        column_name=name,
                        message=(
                            f"Column '{name}' contains strictly sequential unique integers and "
                            "may represent an identifier."
                        ),
                        metric_value=semantic_distinct_count,
                    )
                )

    else:
        # Evaluate float parseability for non-integer columns.
        numeric_coerced = pd.to_numeric(stripped, errors="coerce")
        valid_numeric_mask = (
            numeric_coerced.notna()
            & numeric_coerced.map(lambda x: math.isfinite(float(x)) if pd.notna(x) else False)
            & ~leading_zero_mask
        )
        numeric_valid_count = int(valid_numeric_mask.sum())
        numeric_ratio = numeric_valid_count / non_null_count

        # 3. Clean finite floats
        if numeric_valid_count == non_null_count:
            inferred_type = InferredType.FLOAT
            float_series = numeric_coerced.astype("float64")
            semantic_distinct_count = int(float_series.nunique())
            numeric_stats, overflowed = _compute_numeric_stats(float_series)
            if overflowed:
                warnings.append(
                    DataQualityWarning(
                        code=WarningCode.NUMERICAL_OVERFLOW,
                        severity=WarningSeverity.WARNING,
                        scope="column",
                        column_name=name,
                        message=(
                            f"Column '{name}' encountered floating-point overflow while computing "
                            f"{', '.join(overflowed)}; omitted affected statistic(s)."
                        ),
                        metric_value=len(overflowed),
                    )
                )

        # 4. Unambiguous booleans
        elif _is_boolean_series(stripped_lower):
            inferred_type = InferredType.BOOLEAN
            semantic_distinct_count = int(stripped_lower.nunique())
            categorical_stats = _compute_categorical_stats(
                stripped_lower, config.top_categories_limit
            )

        # 5. Conservative date / datetime detection
        else:
            date_match = _detect_date_series(stripped)
            if (
                date_match is not None
                and not date_match.ambiguous_slash_format
                and not date_match.mixed_timezones
                and date_match.parse_success_rate >= config.date_parse_threshold
            ):
                inferred_type, date_stats = _compute_date_stats(date_match)
                parsed_distinct = int(date_match.parsed.dropna().nunique())
                unparsed_distinct = int(stripped[date_match.parsed.isna()].nunique())
                semantic_distinct_count = min(
                    raw_distinct_count, parsed_distinct + unparsed_distinct
                )
                if date_stats.unparsed_count > 0:
                    warnings.append(
                        DataQualityWarning(
                            code=WarningCode.INCONSISTENT_VALUES,
                            severity=WarningSeverity.WARNING,
                            scope="column",
                            column_name=name,
                            message=(
                                f"Column '{name}' parsed as {inferred_type.value} for "
                                f"{date_stats.parse_success_rate * 100:.2f}% of non-null values, "
                                f"but {date_stats.unparsed_count} value(s) could not be parsed."
                            ),
                            metric_value=date_stats.unparsed_count,
                        )
                    )
            else:
                # 6. Identifier (non-numeric) vs Categorical
                distinct_ratio = raw_distinct_count / non_null_count
                if is_id_named and raw_distinct_count >= 2:
                    inferred_type = InferredType.IDENTIFIER
                    inference_reason = (
                        "Column name indicates a string identifier rather than a categorical label."
                    )
                else:
                    inferred_type = InferredType.CATEGORICAL
                categorical_stats = _compute_categorical_stats(
                    non_null, config.top_categories_limit
                )

                if date_match is not None and date_match.mixed_timezones:
                    inference_reason = (
                        "Contains mixed timezone-aware and timezone-naive timestamps; kept as "
                        "categorical to avoid unsupported timezone assumptions."
                    )
                    warnings.append(
                        DataQualityWarning(
                            code=WarningCode.MIXED_TIMEZONES,
                            severity=WarningSeverity.WARNING,
                            scope="column",
                            column_name=name,
                            message=(
                                f"Column '{name}' contains mixed timezone-aware and "
                                "timezone-naive timestamps; kept as categorical."
                            ),
                            metric_value=date_match.parse_success_rate,
                        )
                    )
                elif date_match is not None and date_match.ambiguous_slash_format:
                    inference_reason = (
                        "Values match both MM/DD/YYYY and DD/MM/YYYY equally; kept as categorical "
                        "to avoid guessing date ordering."
                    )
                    warnings.append(
                        DataQualityWarning(
                            code=WarningCode.AMBIGUOUS_DATE_FORMAT,
                            severity=WarningSeverity.WARNING,
                            scope="column",
                            column_name=name,
                            message=(
                                f"Column '{name}' contains slash-separated dates that match both "
                                "MM/DD/YYYY and DD/MM/YYYY equally; kept as categorical."
                            ),
                            metric_value=date_match.parse_success_rate,
                        )
                    )
                elif (
                    date_match is not None
                    and date_match.parse_success_rate >= config.mixed_type_warning_threshold
                ):
                    warnings.append(
                        DataQualityWarning(
                            code=WarningCode.AMBIGUOUS_TYPE,
                            severity=WarningSeverity.WARNING,
                            scope="column",
                            column_name=name,
                            message=(
                                f"Column '{name}' contains mixed values: "
                                f"{date_match.parse_success_rate * 100:.2f}% parsed as dates, "
                                f"below the {config.date_parse_threshold * 100:.0f}% threshold."
                            ),
                            metric_value=date_match.parse_success_rate,
                        )
                    )

                # Mixed numeric / non-numeric values
                if config.mixed_type_warning_threshold <= numeric_ratio < 1.0:
                    non_numeric_count = non_null_count - numeric_valid_count
                    warnings.append(
                        DataQualityWarning(
                            code=WarningCode.AMBIGUOUS_TYPE,
                            severity=WarningSeverity.WARNING,
                            scope="column",
                            column_name=name,
                            message=(
                                f"Column '{name}' contains mixed values: "
                                f"{numeric_ratio * 100:.2f}% are numeric while "
                                f"{non_numeric_count} value(s) are non-numeric."
                            ),
                            metric_value=non_numeric_count,
                        )
                    )

                # High cardinality warning for categorical columns
                if (
                    inferred_type == InferredType.CATEGORICAL
                    and raw_distinct_count >= config.high_cardinality_min_distinct
                    and distinct_ratio >= config.high_cardinality_ratio
                ):
                    warnings.append(
                        DataQualityWarning(
                            code=WarningCode.HIGH_CARDINALITY,
                            severity=WarningSeverity.INFO,
                            scope="column",
                            column_name=name,
                            message=(
                                f"Column '{name}' has high cardinality ({raw_distinct_count} "
                                f"distinct values across {non_null_count} non-null records)."
                            ),
                            metric_value=raw_distinct_count,
                        )
                    )

                # Formula-like prefix detection (never executes content)
                formula_count = _has_formula_like_cells(non_null)
                if formula_count > 0:
                    warnings.append(
                        DataQualityWarning(
                            code=WarningCode.FORMULA_LIKE_CONTENT,
                            severity=WarningSeverity.WARNING,
                            scope="column",
                            column_name=name,
                            message=(
                                f"Column '{name}' contains {formula_count} cell(s) starting with "
                                "spreadsheet formula-like prefix characters; treated strictly as "
                                "text."
                            ),
                            metric_value=formula_count,
                        )
                    )

    # Constant-column observation uses semantic distinctness consistent with inferred_type.
    if semantic_distinct_count == 1 and non_null_count >= 2:
        warnings.append(
            DataQualityWarning(
                code=WarningCode.CONSTANT_COLUMN,
                severity=WarningSeverity.INFO,
                scope="column",
                column_name=name,
                message=(
                    f"Column '{name}' has only one distinct semantic value across "
                    f"{non_null_count} records."
                ),
                metric_value=1,
            )
        )

    # Formatting inconsistency warning across both text and parsed semantic types.
    if inferred_type in (InferredType.CATEGORICAL, InferredType.IDENTIFIER):
        normalized_distinct = int(stripped_lower.nunique())
        if normalized_distinct < raw_distinct_count:
            collapsed = raw_distinct_count - normalized_distinct
            warnings.append(
                DataQualityWarning(
                    code=WarningCode.INCONSISTENT_FORMATTING,
                    severity=WarningSeverity.INFO,
                    scope="column",
                    column_name=name,
                    message=(
                        f"Column '{name}' has {collapsed} value variant(s) differing "
                        "only by case or surrounding whitespace."
                    ),
                    metric_value=collapsed,
                )
            )
    elif semantic_distinct_count < raw_distinct_count:
        collapsed = raw_distinct_count - semantic_distinct_count
        warnings.append(
            DataQualityWarning(
                code=WarningCode.INCONSISTENT_FORMATTING,
                severity=WarningSeverity.INFO,
                scope="column",
                column_name=name,
                message=(
                    f"Column '{name}' has {collapsed} raw formatting variant(s) that represent "
                    f"the same semantic {inferred_type.value} value."
                ),
                metric_value=collapsed,
            )
        )

    profile = ColumnProfile(
        name=name,
        inferred_type=inferred_type,
        inference_reason=inference_reason,
        non_null_count=non_null_count,
        missing_count=missing_count,
        missing_percentage=missing_pct,
        distinct_count=semantic_distinct_count,
        raw_distinct_count=raw_distinct_count,
        numeric_stats=numeric_stats,
        categorical_stats=categorical_stats,
        date_stats=date_stats,
    )
    return profile, warnings


def _profile_dataframe(
    df: pd.DataFrame,
    *,
    config: ProfilerConfig,
    encoding: str,
    source_name: str | None,
) -> DatasetProfile:
    """Profile a pre-validated, string-typed, missing-normalized DataFrame.

    Internal implementation function called by `profile_csv`. Assumes `df` was produced
    by `load_csv`: at least one column, every column uses Pandas `StringDtype`, and
    configured missing-value tokens have already been normalized to `pd.NA`.
    """
    row_count = int(len(df))
    column_count = int(len(df.columns))
    duplicate_row_count = int(df.duplicated(keep="first").sum()) if row_count > 0 else 0

    warnings: list[DataQualityWarning] = []
    if row_count == 0:
        warnings.append(
            DataQualityWarning(
                code=WarningCode.NO_DATA_ROWS,
                severity=WarningSeverity.INFO,
                scope="dataset",
                message="Dataset contains a valid header row but zero data records.",
                metric_value=0,
            )
        )

    if duplicate_row_count > 0:
        warnings.append(
            DataQualityWarning(
                code=WarningCode.DUPLICATE_ROWS,
                severity=WarningSeverity.WARNING,
                scope="dataset",
                message=f"Dataset contains {duplicate_row_count} duplicate row(s).",
                metric_value=duplicate_row_count,
            )
        )

    columns: list[ColumnProfile] = []
    empty_column_count = 0
    total_missing_count = 0

    for col_name in df.columns:
        col_profile, col_warnings = _profile_column(
            name=str(col_name),
            series=df[col_name],
            row_count=row_count,
            config=config,
        )
        columns.append(col_profile)
        warnings.extend(col_warnings)
        if col_profile.inferred_type == InferredType.EMPTY:
            empty_column_count += 1
        total_missing_count += col_profile.missing_count

    total_cell_count = row_count * column_count
    total_missing_pct = (
        round((total_missing_count / total_cell_count) * 100.0, 4) if total_cell_count > 0 else 0.0
    )

    missing_policy = MissingValuePolicy(
        tokens=sorted(config.missing_value_tokens),
        strip_whitespace=True,
        case_insensitive=True,
    )

    return DatasetProfile(
        profile_id=str(uuid.uuid4()),
        profiled_at=datetime.now(UTC),
        source_name=source_name,
        encoding=encoding,
        missing_value_policy=missing_policy,
        row_count=row_count,
        column_count=column_count,
        duplicate_row_count=duplicate_row_count,
        empty_column_count=empty_column_count,
        total_cell_count=total_cell_count,
        total_missing_count=total_missing_count,
        total_missing_percentage=total_missing_pct,
        columns=columns,
        warnings=warnings,
    )


def _profile_integrity_payload(
    dataset_fingerprint: str,
    profile: DatasetProfile,
    config: ProfilerConfig,
) -> bytes:
    """Build a canonical byte payload binding dataset data, profile schema, and config."""
    payload = {
        "schema_version": "datasense.profile_integrity.v1",
        "dataset_fingerprint": dataset_fingerprint,
        "row_count": profile.row_count,
        "column_count": profile.column_count,
        "missing_value_policy": profile.missing_value_policy.model_dump(mode="json"),
        "config": {
            "missing_value_tokens": sorted(config.missing_value_tokens),
            "date_parse_threshold": config.date_parse_threshold,
            "allow_header_only": config.allow_header_only,
        },
        "columns": [
            {
                "name": col.name,
                "inferred_type": col.inferred_type.value,
                "non_null_count": col.non_null_count,
                "missing_count": col.missing_count,
                "date_format": col.date_stats.inferred_format if col.date_stats else None,
                "date_unparsed": col.date_stats.unparsed_count if col.date_stats else None,
            }
            for col in profile.columns
        ],
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )


def compute_profile_integrity_hash(
    dataset_fingerprint: str,
    profile: DatasetProfile,
    config: ProfilerConfig,
) -> str:
    """Compute a SHA-256 digest binding a DatasetProfile's schema metadata to dataset data.

    Integrity note: This is an application-level consistency check that detects accidental
    drift or mismatches between profile metadata, configuration, and normalized values
    without re-parsing the CSV. It is not a cryptographic defense against malicious code
    executing inside the same Python process.
    """
    return hashlib.sha256(
        _profile_integrity_payload(dataset_fingerprint, profile, config)
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class ProfiledDataset:
    """Deeply immutable validated dataset snapshot paired with its DatasetProfile.

    Stores normalized cell values as immutable tuples inside a MappingProxyType and stores
    the DatasetProfile as an immutable JSON snapshot so mutating a returned `profile`
    object (including nested models, lists, or dicts) cannot alter the analytical snapshot.
    """

    _profile_json: str
    config: ProfilerConfig
    encoding: str
    source_name: str | None
    dataset_fingerprint: str
    profile_integrity_hash: str
    columns: tuple[str, ...]
    column_values: MappingProxyType[str, tuple[str | None, ...]]

    def __post_init__(self) -> None:
        if not isinstance(self.column_values, MappingProxyType):
            raise TypeError("ProfiledDataset.column_values must be a MappingProxyType.")
        for col_vals in self.column_values.values():
            if not isinstance(col_vals, tuple):
                raise TypeError("ProfiledDataset column values must be immutable tuples.")

    @property
    def profile(self) -> DatasetProfile:
        """Return a fresh DatasetProfile deserialized from the immutable snapshot."""
        return DatasetProfile.model_validate_json(self._profile_json)


def _update_hash_bytes(hasher: hashlib._Hash, payload: bytes) -> None:
    hasher.update(len(payload).to_bytes(8, "big"))
    hasher.update(payload)


def compute_dataset_fingerprint(
    columns: tuple[str, ...],
    column_values: MappingProxyType[str, tuple[str | None, ...]],
    row_count: int,
    config: ProfilerConfig,
) -> str:
    """Compute a deterministic SHA-256 fingerprint over normalized dataset contents.

    Fingerprint semantics:
    - Uses length-prefixed framing to prevent delimiter/boundary collisions.
    - Incorporates exact column names, row count, effective missing-value tokens,
      date_parse_threshold, and every normalized cell (`None` vs UTF-8 string bytes).
    - Independent of filesystem path, filename, line endings, UTF-8 BOM, generated
      `profile_id`, and `profiled_at` timestamp.
    """
    hasher = hashlib.sha256()
    _update_hash_bytes(hasher, b"datasense.dataset.v1")
    _update_hash_bytes(hasher, str(row_count).encode("ascii"))
    _update_hash_bytes(hasher, str(len(columns)).encode("ascii"))

    # Effective profiling parameters that influence normalized values and schema inference.
    sorted_tokens = sorted(config.missing_value_tokens)
    _update_hash_bytes(hasher, str(len(sorted_tokens)).encode("ascii"))
    for token in sorted_tokens:
        _update_hash_bytes(hasher, token.encode("utf-8"))
    _update_hash_bytes(hasher, f"{config.date_parse_threshold:.6f}".encode("ascii"))

    for col_name in columns:
        _update_hash_bytes(hasher, col_name.encode("utf-8"))
        values = column_values[col_name]
        for cell in values:
            if cell is None:
                hasher.update(b"\x00")
            else:
                hasher.update(b"\x01")
                _update_hash_bytes(hasher, cell.encode("utf-8"))

    return hasher.hexdigest()


def load_and_profile_csv(
    source: CSVSource,
    config: ProfilerConfig | None = None,
    *,
    source_name: str | None = None,
) -> ProfiledDataset:
    """Internal single-pass helper returning an immutable dataset snapshot and its profile.

    Parses the CSV once through `load_csv`, computes `DatasetProfile` via
    `_profile_dataframe`, freezes all column values and profile metadata into an immutable
    snapshot, and computes both `dataset_fingerprint` and `profile_integrity_hash`.
    """
    cfg = config or ProfilerConfig()
    loaded = load_csv(source, config=cfg, source_name=source_name)
    profile = _profile_dataframe(
        loaded.dataframe,
        config=cfg,
        encoding=loaded.encoding,
        source_name=loaded.source_name,
    )

    columns = tuple(str(col) for col in loaded.dataframe.columns)
    frozen_columns: dict[str, tuple[str | None, ...]] = {}
    for col in columns:
        raw_vals = loaded.dataframe[col].tolist()
        frozen_columns[col] = tuple(None if pd.isna(v) else str(v) for v in raw_vals)

    column_proxy = MappingProxyType(frozen_columns)
    fingerprint = compute_dataset_fingerprint(
        columns=columns,
        column_values=column_proxy,
        row_count=profile.row_count,
        config=cfg,
    )
    integrity_hash = compute_profile_integrity_hash(fingerprint, profile, cfg)

    return ProfiledDataset(
        _profile_json=profile.model_dump_json(),
        config=cfg,
        encoding=loaded.encoding,
        source_name=loaded.source_name,
        dataset_fingerprint=fingerprint,
        profile_integrity_hash=integrity_hash,
        columns=columns,
        column_values=column_proxy,
    )


def profile_csv(
    source: CSVSource,
    config: ProfilerConfig | None = None,
    *,
    source_name: str | None = None,
) -> DatasetProfile:
    """Validate, load, and deterministically profile a CSV path or file-like object."""
    cfg = config or ProfilerConfig()
    loaded = load_csv(source, config=cfg, source_name=source_name)
    return _profile_dataframe(
        loaded.dataframe,
        config=cfg,
        encoding=loaded.encoding,
        source_name=loaded.source_name,
    )
