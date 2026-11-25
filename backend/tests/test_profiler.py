"""Tests for deterministic CSV profiling, numerical accuracy, warnings, and model invariants."""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

import datasense.profiling as profiling_pkg
from datasense.profiling import (
    CategoricalStatistics,
    CategoryCount,
    ColumnProfile,
    DataQualityWarning,
    DatasetProfile,
    DateStatistics,
    InferredType,
    MissingValuePolicy,
    NumericStatistics,
    ProfilerConfig,
    WarningCode,
    WarningSeverity,
    profile_csv,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _col(profile: DatasetProfile, name: str) -> ColumnProfile:
    for column in profile.columns:
        if column.name == name:
            return column
    raise AssertionError(f"Column {name!r} not found in profile.")


def test_public_package_exports_do_not_expose_profile_dataframe() -> None:
    assert hasattr(profiling_pkg, "profile_csv")
    assert not hasattr(profiling_pkg, "profile_dataframe")
    assert "profile_dataframe" not in profiling_pkg.__all__


def test_profile_normal_sales_dataset() -> None:
    profile = profile_csv(FIXTURES_DIR / "sales_sample.csv")

    assert profile.source_name == "sales_sample.csv"
    assert profile.encoding == "utf-8"
    assert profile.missing_value_policy == MissingValuePolicy(
        tokens=[""], strip_whitespace=True, case_insensitive=True
    )
    assert profile.row_count == 6
    assert profile.column_count == 7
    assert profile.duplicate_row_count == 0
    assert profile.empty_column_count == 0
    assert profile.total_cell_count == 42
    assert profile.total_missing_count == 0
    assert profile.total_missing_percentage == 0.0

    # Integer-looking identifier should NOT be misclassified as a numeric measurement.
    order_id = _col(profile, "order_id")
    assert order_id.inferred_type == InferredType.IDENTIFIER
    assert order_id.numeric_stats is None
    assert order_id.categorical_stats is not None
    assert order_id.inference_reason is not None

    # Leading-zero postal codes should be preserved as identifiers, not integers.
    postal = _col(profile, "postal_code")
    assert postal.inferred_type == InferredType.IDENTIFIER
    assert postal.numeric_stats is None
    assert postal.distinct_count == 6
    assert postal.raw_distinct_count == 6

    # ISO date column.
    tx_date = _col(profile, "transaction_date")
    assert tx_date.inferred_type == InferredType.DATE
    assert tx_date.date_stats is not None
    assert tx_date.date_stats.min_date == "2025-01-05"
    assert tx_date.date_stats.max_date == "2025-03-01"
    assert tx_date.date_stats.parse_success_rate == 1.0
    assert tx_date.date_stats.parsed_count == 6
    assert tx_date.date_stats.unparsed_count == 0

    # Categorical column with deterministic frequencies.
    region = _col(profile, "region")
    assert region.inferred_type == InferredType.CATEGORICAL
    assert region.categorical_stats is not None
    assert region.categorical_stats.unique_count == 4
    assert region.categorical_stats.top_values[0].value == "North"
    assert region.categorical_stats.top_values[0].count == 3
    assert region.categorical_stats.top_values[0].percentage == 50.0
    assert region.categorical_stats.truncated is False

    # Integer numeric column: [2, 5, 1, 4, 3, 5] -> sum=20, mean=3.3333..., median=3.5
    quantity = _col(profile, "quantity")
    assert quantity.inferred_type == InferredType.INTEGER
    assert quantity.numeric_stats is not None
    assert quantity.numeric_stats.min == 1.0
    assert quantity.numeric_stats.max == 5.0
    assert quantity.numeric_stats.mean == pytest.approx(20 / 6)
    assert quantity.numeric_stats.median == pytest.approx(3.5)
    assert quantity.numeric_stats.std is not None
    assert quantity.numeric_stats.q25 == pytest.approx(2.25)
    assert quantity.numeric_stats.q75 == pytest.approx(4.75)
    assert set(quantity.numeric_stats.quantiles) == {"p05", "p25", "p50", "p75", "p95"}

    # Float numeric column.
    price = _col(profile, "unit_price")
    assert price.inferred_type == InferredType.FLOAT
    assert price.numeric_stats is not None
    assert price.numeric_stats.min == pytest.approx(10.0)
    assert price.numeric_stats.max == pytest.approx(45.25)

    # Boolean column.
    returned = _col(profile, "is_returned")
    assert returned.inferred_type == InferredType.BOOLEAN
    assert returned.categorical_stats is not None
    assert returned.categorical_stats.unique_count == 2


def test_quality_issues_missing_duplicates_constant_empty_and_inconsistent() -> None:
    profile = profile_csv(FIXTURES_DIR / "quality_issues.csv")

    assert profile.row_count == 6
    assert profile.column_count == 6
    assert profile.duplicate_row_count == 1
    assert profile.empty_column_count == 1

    # Total missing: empty_notes (6) + sparse_metric (4 empty/blank) + comment (1 empty) = 11
    assert profile.total_missing_count == 11
    assert profile.total_missing_percentage == pytest.approx(round((11 / 36) * 100, 4))

    # Empty column check.
    empty_notes = _col(profile, "empty_notes")
    assert empty_notes.inferred_type == InferredType.EMPTY
    assert empty_notes.non_null_count == 0
    assert empty_notes.missing_count == 6
    assert empty_notes.missing_percentage == 100.0

    # Constant column check.
    constant_flag = _col(profile, "constant_flag")
    assert constant_flag.distinct_count == 1

    # Mixed numeric / non-numeric column stays conservatively categorical with warning.
    mixed_score = _col(profile, "mixed_score")
    assert mixed_score.inferred_type == InferredType.CATEGORICAL
    assert mixed_score.numeric_stats is None

    # Sparse numeric column: 2 valid values (100, 100), 4 empty/whitespace missing (66.67%).
    sparse_metric = _col(profile, "sparse_metric")
    assert sparse_metric.inferred_type == InferredType.INTEGER
    assert sparse_metric.missing_count == 4
    assert sparse_metric.missing_percentage == pytest.approx(66.6667)

    warnings_by_code = {(w.code, w.column_name): w for w in profile.warnings}
    assert (WarningCode.DUPLICATE_ROWS, None) in warnings_by_code
    assert (WarningCode.EMPTY_COLUMN, "empty_notes") in warnings_by_code
    assert (WarningCode.CONSTANT_COLUMN, "constant_flag") in warnings_by_code
    assert (WarningCode.HIGH_MISSING_VALUES, "sparse_metric") in warnings_by_code
    assert (
        warnings_by_code[(WarningCode.HIGH_MISSING_VALUES, "sparse_metric")].severity
        == WarningSeverity.HIGH
    )
    assert (WarningCode.AMBIGUOUS_TYPE, "mixed_score") in warnings_by_code
    assert (WarningCode.INCONSISTENT_FORMATTING, "region") in warnings_by_code
    assert (WarningCode.FORMULA_LIKE_CONTENT, "comment") in warnings_by_code


def test_default_missing_policy_preserves_legitimate_tokens_and_supports_custom_config() -> None:
    csv_data = "region,tier,status,code\nNA,None,NULL,NaN\nEU,Gold,Active,OK\nAPAC,None,NULL,OK\n"

    # Default policy preserves NA, None, NULL, NaN as legitimate values.
    default_profile = profile_csv(io.StringIO(csv_data))
    assert default_profile.total_missing_count == 0
    assert default_profile.missing_value_policy.tokens == [""]
    assert _col(default_profile, "region").missing_count == 0
    assert _col(default_profile, "tier").missing_count == 0
    assert _col(default_profile, "status").missing_count == 0
    assert _col(default_profile, "code").missing_count == 0

    # Custom policy explicitly opts into treating those tokens as missing.
    custom_cfg = ProfilerConfig(missing_value_tokens=frozenset({"", "NA", "None", "NULL", "NaN"}))
    custom_profile = profile_csv(io.StringIO(csv_data), config=custom_cfg)
    assert custom_profile.missing_value_policy.tokens == ["", "na", "nan", "none", "null"]
    assert _col(custom_profile, "region").missing_count == 1
    assert _col(custom_profile, "tier").missing_count == 2
    assert _col(custom_profile, "status").missing_count == 2
    assert _col(custom_profile, "code").missing_count == 1


def test_duplicate_rows_containing_missing_values() -> None:
    csv_data = "region,score\nNorth,\nNorth,   \nSouth,10\nSouth,10\n"
    profile = profile_csv(io.StringIO(csv_data))
    # Row 2 matches Row 1 after whitespace->NA normalization; Row 4 matches Row 3.
    assert profile.duplicate_row_count == 2
    assert any(w.code == WarningCode.DUPLICATE_ROWS for w in profile.warnings)


def test_integer_overflow_and_precision_limits_regression() -> None:
    csv_data = (
        "uint64_vals,below_int64_min,above_float64_exact,large_mixed_negative\n"
        "9223372036854775808,-9223372036854775809,9007199254740992,18446744073709551615\n"
        "18446744073709551615,-9223372036854775810,9007199254740993,-5\n"
    )
    profile = profile_csv(io.StringIO(csv_data))

    for col_name in (
        "uint64_vals",
        "below_int64_min",
        "above_float64_exact",
        "large_mixed_negative",
    ):
        col = _col(profile, col_name)
        # Must remain INTEGER (never misclassified as IDENTIFIER or imprecise FLOAT).
        assert col.inferred_type == InferredType.INTEGER
        # Float summary stats omitted rather than silently corrupted/wrapped.
        assert col.numeric_stats is None
        # Exact Python int distinct count must distinguish adjacent values > 2^53.
        assert col.distinct_count == 2
        assert any(
            w.code == WarningCode.NUMERICAL_PRECISION_EXCEEDED and w.column_name == col_name
            for w in profile.warnings
        )


def test_extreme_finite_floats_avoid_unhandled_validation_error() -> None:
    # Same-sign 1e308 values: scaled mean/median/std/quantiles remain exact and finite.
    profile_same = profile_csv(io.StringIO("x\n1e308\n1e308\n"))
    x_same = _col(profile_same, "x")
    assert x_same.inferred_type == InferredType.FLOAT
    assert x_same.numeric_stats is not None
    assert x_same.numeric_stats.min == pytest.approx(1e308)
    assert x_same.numeric_stats.max == pytest.approx(1e308)
    assert x_same.numeric_stats.mean == pytest.approx(1e308)
    assert x_same.numeric_stats.median == pytest.approx(1e308)
    assert x_same.numeric_stats.std == 0.0

    # Opposite-sign ±1.5e308: sample std (~2.12e308) exceeds float64 max and is omitted safely.
    profile_wide = profile_csv(io.StringIO("x\n-1.5e308\n1.5e308\n"))
    x_wide = _col(profile_wide, "x")
    assert x_wide.inferred_type == InferredType.FLOAT
    assert x_wide.numeric_stats is not None
    assert x_wide.numeric_stats.min == pytest.approx(-1.5e308)
    assert x_wide.numeric_stats.max == pytest.approx(1.5e308)
    assert x_wide.numeric_stats.mean == pytest.approx(0.0)
    assert x_wide.numeric_stats.median == pytest.approx(0.0)
    assert x_wide.numeric_stats.std is None
    assert any(
        w.code == WarningCode.NUMERICAL_OVERFLOW and w.column_name == "x"
        for w in profile_wide.warnings
    )


def test_negative_numbers_and_signed_scientific_notation() -> None:
    csv_data = (
        "neg_int,neg_float,mixed_sci,real_formula\n"
        "-42,-3.5,-1.5e3,=SUM(A1:A2)\n"
        "-10,0.0,+2e2,+cmd\n"
        "5,2.5,not_num,ok\n"
    )
    profile = profile_csv(io.StringIO(csv_data))

    neg_int = _col(profile, "neg_int")
    assert neg_int.inferred_type == InferredType.INTEGER
    assert neg_int.numeric_stats is not None
    assert neg_int.numeric_stats.min == -42.0
    assert neg_int.numeric_stats.max == 5.0

    neg_float = _col(profile, "neg_float")
    assert neg_float.inferred_type == InferredType.FLOAT
    assert neg_float.numeric_stats is not None
    assert neg_float.numeric_stats.min == -3.5
    assert neg_float.numeric_stats.max == 2.5

    # Signed scientific notation in a mixed column must NOT trigger false formula warnings.
    mixed_sci = _col(profile, "mixed_sci")
    assert mixed_sci.inferred_type == InferredType.CATEGORICAL
    assert any(
        w.code == WarningCode.AMBIGUOUS_TYPE and w.column_name == "mixed_sci"
        for w in profile.warnings
    )
    assert not any(
        w.code == WarningCode.FORMULA_LIKE_CONTENT and w.column_name == "mixed_sci"
        for w in profile.warnings
    )

    # Real spreadsheet formula prefixes still trigger FORMULA_LIKE_CONTENT.
    assert any(
        w.code == WarningCode.FORMULA_LIKE_CONTENT
        and w.column_name == "real_formula"
        and w.metric_value == 2
        for w in profile.warnings
    )


def test_single_letter_categorical_values_not_misclassified_as_boolean() -> None:
    csv_data = "direction,grade,shirt_size,yn_flag\nN,F,T,Y\nN,F,T,N\n"
    profile = profile_csv(io.StringIO(csv_data))

    assert _col(profile, "direction").inferred_type == InferredType.CATEGORICAL
    assert _col(profile, "grade").inferred_type == InferredType.CATEGORICAL
    assert _col(profile, "shirt_size").inferred_type == InferredType.CATEGORICAL
    # When both values of an abbreviated boolean pair appear, BOOLEAN is inferred.
    assert _col(profile, "yn_flag").inferred_type == InferredType.BOOLEAN


def test_whitespace_padded_numbers_and_mixed_case_booleans_distinct_counts() -> None:
    csv_data = "val,flag\n10,true\n 10 ,True\n10, TRUE \n"
    profile = profile_csv(io.StringIO(csv_data))

    val = _col(profile, "val")
    assert val.inferred_type == InferredType.INTEGER
    assert val.distinct_count == 1
    assert val.raw_distinct_count == 2
    assert val.numeric_stats is not None
    assert val.numeric_stats.min == 10.0
    assert val.numeric_stats.max == 10.0
    assert val.numeric_stats.std == 0.0
    assert any(
        w.code == WarningCode.CONSTANT_COLUMN and w.column_name == "val" for w in profile.warnings
    )
    assert any(
        w.code == WarningCode.INCONSISTENT_FORMATTING and w.column_name == "val"
        for w in profile.warnings
    )

    flag = _col(profile, "flag")
    assert flag.inferred_type == InferredType.BOOLEAN
    assert flag.distinct_count == 1
    assert flag.raw_distinct_count == 3
    assert flag.categorical_stats is not None
    assert flag.categorical_stats.unique_count == 1
    assert flag.categorical_stats.top_values[0].value == "true"
    assert flag.categorical_stats.top_values[0].count == 3
    assert any(
        w.code == WarningCode.CONSTANT_COLUMN and w.column_name == "flag" for w in profile.warnings
    )
    assert any(
        w.code == WarningCode.INCONSISTENT_FORMATTING and w.column_name == "flag"
        for w in profile.warnings
    )


def test_single_row_numeric_std_is_none_and_not_constant_warning() -> None:
    csv_data = "metric,label\n42.5,only_one\n"
    profile = profile_csv(io.StringIO(csv_data))

    metric = _col(profile, "metric")
    assert metric.inferred_type == InferredType.FLOAT
    assert metric.numeric_stats is not None
    assert metric.numeric_stats.std is None
    assert metric.numeric_stats.mean == 42.5

    # A 1-row dataset should not raise spurious constant-column warnings.
    assert not any(w.code == WarningCode.CONSTANT_COLUMN for w in profile.warnings)


def test_date_detection_and_timezone_policies() -> None:
    rows = [
        [
            "naive_mixed_iso",
            "aware_iso",
            "mixed_tz",
            "eu_date",
            "ambiguous_slash",
            "partial_good",
            "partial_bad",
            "year_only",
        ],
        [
            "2025-01-01",
            "2025-01-01T08:00:00Z",
            "2025-01-01T08:00:00Z",
            "25/01/2025",
            "01/02/2025",
            "2025-01-01",
            "2025-01-01",
            "2021",
        ],
        [
            "2025-01-02 09:45:00",
            "2025-01-02T12:00:00+02:00",
            "2025-01-02 09:45:00",
            "26/01/2025",
            "03/04/2025",
            "2025-01-02",
            "2025-01-02",
            "2022",
        ],
        [
            "2025-01-03 10:15:00",
            "2025-01-03T10:15:00Z",
            "2025-01-03T10:15:00Z",
            "27/01/2025",
            "05/06/2025",
            "2025-01-03",
            "not_a_date",
            "2023",
        ],
        [
            "2025-01-04 11:00:00",
            "2025-01-04T11:00:00Z",
            "2025-01-04 11:00:00",
            "28/01/2025",
            "07/08/2025",
            "2025-01-04",
            "also_bad",
            "2024",
        ],
        [
            "2025-01-05 12:00:00",
            "2025-01-05T12:00:00Z",
            "2025-01-05T12:00:00Z",
            "29/01/2025",
            "09/10/2025",
            "2025-01-05",
            "2025-01-05",
            "2025",
        ],
        [
            "2025-01-06 13:00:00",
            "2025-01-06T13:00:00Z",
            "2025-01-06 13:00:00",
            "30/01/2025",
            "11/12/2025",
            "2025-01-06",
            "2025-01-06",
            "2026",
        ],
        [
            "2025-01-07 14:00:00",
            "2025-01-07T14:00:00Z",
            "2025-01-07T14:00:00Z",
            "31/01/2025",
            "02/03/2025",
            "2025-01-07",
            "bad3",
            "2027",
        ],
        [
            "2025-01-08 15:00:00",
            "2025-01-08T15:00:00Z",
            "2025-01-08 15:00:00",
            "15/02/2025",
            "04/05/2025",
            "2025-01-08",
            "2025-01-08",
            "2028",
        ],
        [
            "2025-01-09 16:00:00",
            "2025-01-09T16:00:00Z",
            "2025-01-09T16:00:00Z",
            "16/02/2025",
            "06/07/2025",
            "2025-01-09",
            "2025-01-09",
            "2029",
        ],
        [
            "2025-01-10 17:00:00",
            "2025-01-10T17:00:00Z",
            "2025-01-10 17:00:00",
            "17/02/2025",
            "08/09/2025",
            "bad_date",
            "2025-01-10",
            "2030",
        ],
    ]
    csv_data = "\n".join(",".join(row) for row in rows) + "\n"
    profile = profile_csv(io.StringIO(csv_data))

    # Timezone-naive ISO timestamps must NOT get a synthetic +00:00 UTC offset.
    naive_dt = _col(profile, "naive_mixed_iso")
    assert naive_dt.inferred_type == InferredType.DATETIME
    assert naive_dt.date_stats is not None
    assert naive_dt.date_stats.min_date == "2025-01-01T00:00:00"
    assert naive_dt.date_stats.max_date == "2025-01-10T17:00:00"
    assert "+00:00" not in naive_dt.date_stats.min_date

    # All timezone-aware timestamps normalize cleanly to UTC.
    aware_dt = _col(profile, "aware_iso")
    assert aware_dt.inferred_type == InferredType.DATETIME
    assert aware_dt.date_stats is not None
    assert aware_dt.date_stats.min_date == "2025-01-01T08:00:00+00:00"
    assert aware_dt.date_stats.max_date == "2025-01-10T17:00:00+00:00"

    # Mixed timezone-aware & naive timestamps stay conservatively CATEGORICAL with MIXED_TIMEZONES.
    mixed_tz = _col(profile, "mixed_tz")
    assert mixed_tz.inferred_type == InferredType.CATEGORICAL
    assert mixed_tz.date_stats is None
    assert any(
        w.code == WarningCode.MIXED_TIMEZONES and w.column_name == "mixed_tz"
        for w in profile.warnings
    )

    eu_date = _col(profile, "eu_date")
    assert eu_date.inferred_type == InferredType.DATE
    assert eu_date.date_stats is not None
    assert eu_date.date_stats.inferred_format == "%d/%m/%Y"
    assert eu_date.date_stats.min_date == "2025-01-25"
    assert eu_date.date_stats.max_date == "2025-02-17"

    # Ambiguous MM/DD/YYYY vs DD/MM/YYYY must NOT guess.
    ambiguous = _col(profile, "ambiguous_slash")
    assert ambiguous.inferred_type == InferredType.CATEGORICAL
    assert ambiguous.date_stats is None
    assert any(
        w.code == WarningCode.AMBIGUOUS_DATE_FORMAT and w.column_name == "ambiguous_slash"
        for w in profile.warnings
    )

    # 9/10 valid (0.90 >= default 0.90) -> DATE with INCONSISTENT_VALUES warning.
    partial_good = _col(profile, "partial_good")
    assert partial_good.inferred_type == InferredType.DATE
    assert partial_good.date_stats is not None
    assert partial_good.date_stats.parse_success_rate == 0.9
    assert partial_good.date_stats.unparsed_count == 1
    assert any(
        w.code == WarningCode.INCONSISTENT_VALUES and w.column_name == "partial_good"
        for w in profile.warnings
    )

    # 7/10 valid (0.70 < 0.90) -> stays CATEGORICAL with AMBIGUOUS_TYPE warning.
    partial_bad = _col(profile, "partial_bad")
    assert partial_bad.inferred_type == InferredType.CATEGORICAL
    assert partial_bad.date_stats is None
    assert any(
        w.code == WarningCode.AMBIGUOUS_TYPE and w.column_name == "partial_bad"
        for w in profile.warnings
    )

    # Pure integer years must stay INTEGER, not DATE.
    year_only = _col(profile, "year_only")
    assert year_only.inferred_type == InferredType.INTEGER


def test_categorical_top_values_cap_high_cardinality_and_tie_breaking() -> None:
    rows = ["tag"] + [f"val_{i:03d}" for i in range(60)]
    config = ProfilerConfig(top_categories_limit=5, high_cardinality_min_distinct=50)
    profile = profile_csv(io.StringIO("\n".join(rows) + "\n"), config=config)

    tag = _col(profile, "tag")
    assert tag.inferred_type == InferredType.CATEGORICAL
    assert tag.categorical_stats is not None
    assert tag.categorical_stats.unique_count == 60
    assert len(tag.categorical_stats.top_values) == 5
    assert tag.categorical_stats.truncated is True
    assert any(
        w.code == WarningCode.HIGH_CARDINALITY and w.column_name == "tag" for w in profile.warnings
    )

    # Tie-breaking must be deterministic regardless of input row order.
    p1 = profile_csv(io.StringIO("k\nc\na\nb\n"))
    p2 = profile_csv(io.StringIO("k\nb\nc\na\n"))
    vals1 = [v.value for v in _col(p1, "k").categorical_stats.top_values]  # type: ignore[union-attr]
    vals2 = [v.value for v in _col(p2, "k").categorical_stats.top_values]  # type: ignore[union-attr]
    assert vals1 == vals2 == ["a", "b", "c"]


def test_sequential_unnamed_integer_emits_identifier_warning() -> None:
    rows = ["seq_num"] + [str(i) for i in range(1, 26)]
    profile = profile_csv(io.StringIO("\n".join(rows) + "\n"))

    seq = _col(profile, "seq_num")
    assert seq.inferred_type == InferredType.INTEGER
    assert seq.numeric_stats is not None
    assert seq.inference_reason is not None
    assert any(
        w.code == WarningCode.IDENTIFIER_LIKE_COLUMN and w.column_name == "seq_num"
        for w in profile.warnings
    )


def test_pydantic_model_cross_field_invariants_reject_invalid_combinations() -> None:
    # NumericStatistics: min > max and q25 > q75 rejected
    with pytest.raises(ValidationError):
        NumericStatistics(min=10.0, max=5.0)
    with pytest.raises(ValidationError):
        NumericStatistics(min=0.0, max=10.0, q25=8.0, q75=2.0)

    # CategoricalStatistics: truncated flag mismatch rejected
    with pytest.raises(ValidationError):
        CategoricalStatistics(
            unique_count=2,
            top_values=[CategoryCount(value="a", count=1, percentage=50.0)],
            truncated=False,
        )

    # DateStatistics: mismatched parse_success_rate rejected
    with pytest.raises(ValidationError):
        DateStatistics(
            min_date="2025-01-01",
            max_date="2025-01-02",
            parsed_count=1,
            unparsed_count=1,
            parse_success_rate=0.9,
        )

    # DataQualityWarning: scope/column_name mismatch rejected
    with pytest.raises(ValidationError):
        DataQualityWarning(
            code=WarningCode.EMPTY_COLUMN,
            severity=WarningSeverity.WARNING,
            scope="column",
            column_name=None,
            message="missing column name",
        )

    # ColumnProfile: distinct_count > raw_distinct_count and type/stats mismatch rejected
    with pytest.raises(ValidationError):
        ColumnProfile(
            name="x",
            inferred_type=InferredType.INTEGER,
            non_null_count=2,
            missing_count=0,
            missing_percentage=0.0,
            distinct_count=2,
            raw_distinct_count=1,
        )
    with pytest.raises(ValidationError):
        ColumnProfile(
            name="x",
            inferred_type=InferredType.INTEGER,
            non_null_count=2,
            missing_count=0,
            missing_percentage=0.0,
            distinct_count=2,
            raw_distinct_count=2,
            categorical_stats=CategoricalStatistics(
                unique_count=1,
                top_values=[CategoryCount(value="1", count=2, percentage=100.0)],
                truncated=False,
            ),
        )

    # DatasetProfile: column count, cell count, and row count mismatches rejected
    valid_col = ColumnProfile(
        name="a",
        inferred_type=InferredType.INTEGER,
        non_null_count=2,
        missing_count=0,
        missing_percentage=0.0,
        distinct_count=2,
        raw_distinct_count=2,
        numeric_stats=NumericStatistics(min=1.0, max=2.0, mean=1.5, median=1.5),
    )
    base_kwargs = {
        "profile_id": "test-id",
        "profiled_at": datetime.now(UTC),
        "encoding": "utf-8",
        "missing_value_policy": MissingValuePolicy(tokens=[""]),
        "row_count": 2,
        "column_count": 1,
        "duplicate_row_count": 0,
        "empty_column_count": 0,
        "total_cell_count": 2,
        "total_missing_count": 0,
        "total_missing_percentage": 0.0,
        "columns": [valid_col],
    }
    assert DatasetProfile(**base_kwargs).row_count == 2

    with pytest.raises(ValidationError):
        DatasetProfile(**{**base_kwargs, "column_count": 2})
    with pytest.raises(ValidationError):
        DatasetProfile(**{**base_kwargs, "total_cell_count": 99})
    with pytest.raises(ValidationError):
        DatasetProfile(**{**base_kwargs, "row_count": 5, "total_cell_count": 5})
    with pytest.raises(ValidationError):
        DatasetProfile(**{**base_kwargs, "total_missing_count": 1})


def test_json_serialization_round_trip_and_determinism() -> None:
    profile_a = profile_csv(FIXTURES_DIR / "sales_sample.csv")
    profile_b = profile_csv(FIXTURES_DIR / "sales_sample.csv")

    raw_json = profile_a.model_dump_json()
    # Strict JSON check: reject NaN / Infinity.
    parsed = json.loads(raw_json, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    assert parsed["row_count"] == 6
    assert parsed["column_count"] == 7

    restored = DatasetProfile.model_validate_json(raw_json)
    assert restored == profile_a

    # Deterministic across repeated runs (ignoring generated ID and timestamp).
    dump_a = profile_a.model_dump(mode="json", exclude={"profile_id", "profiled_at"})
    dump_b = profile_b.model_dump(mode="json", exclude={"profile_id", "profiled_at"})
    assert dump_a == dump_b
