"""Tests for trusted deterministic analytical operations and EvidenceRecord contracts."""

from __future__ import annotations

import io
import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

import datasense.analytics as analytics_pkg
from datasense.analytics import (
    AggregationOp,
    AggregationSpec,
    AnalyticalSession,
    EvidenceRecord,
    FilterOp,
    FilterSpec,
    OrderSpec,
    QueryExecutionError,
    QueryResult,
    ResultColumn,
    TypedParameter,
    UnsupportedOperationError,
    count_rows,
    filtered_descriptive_stats,
    grouped_aggregation,
    inspect_schema,
    pearson_correlation,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_no_public_unrestricted_sql_function_exposed() -> None:
    assert not hasattr(analytics_pkg, "execute_sql")
    assert not hasattr(analytics_pkg, "execute_query")
    assert not hasattr(AnalyticalSession, "execute_sql")
    assert not hasattr(AnalyticalSession, "execute_query")


def test_inspect_schema_and_count_rows() -> None:
    with AnalyticalSession.from_csv(FIXTURES_DIR / "sales_sample.csv") as session:
        schema, schema_ev = inspect_schema(session)
        assert schema.table_name == "dataset"
        assert schema_ev.operation_type == "schema_inspection"
        assert schema_ev.result.returned_row_count == 7
        assert schema_ev.result.rows[0]["column_name"] == "order_id"
        assert schema_ev.result.rows[0]["data_type"] == "VARCHAR"

        total, count_ev = count_rows(session)
        assert total == 6
        assert count_ev.operation_type == "row_count"

        north_count, filtered_ev = count_rows(
            session,
            filters=[FilterSpec(column="region", op=FilterOp.EQ, value="North")],
        )
        assert north_count == 3
        assert filtered_ev.parameters == [TypedParameter(type="str", value="North")]


def test_grouped_aggregation_known_ground_truth_and_deterministic_ordering() -> None:
    with AnalyticalSession.from_csv(FIXTURES_DIR / "sales_sample.csv") as session:
        ev1 = grouped_aggregation(
            session,
            group_by=["region"],
            aggregations=[
                AggregationSpec(op=AggregationOp.COUNT, alias="orders"),
                AggregationSpec(op=AggregationOp.SUM, column="quantity", alias="total_qty"),
                AggregationSpec(op=AggregationOp.AVG, column="unit_price", alias="avg_price"),
            ],
        )
        ev2 = grouped_aggregation(
            session,
            group_by=["region"],
            aggregations=[
                AggregationSpec(op=AggregationOp.COUNT, alias="orders"),
                AggregationSpec(op=AggregationOp.SUM, column="quantity", alias="total_qty"),
                AggregationSpec(op=AggregationOp.AVG, column="unit_price", alias="avg_price"),
            ],
        )

        # Deterministic alphabetical group ordering: East, North, South, West.
        assert [r["region"] for r in ev1.result.rows] == ["East", "North", "South", "West"]
        by_region = {r["region"]: r for r in ev1.result.rows}
        assert by_region["North"]["orders"] == 3
        assert by_region["North"]["total_qty"] == 8
        assert by_region["North"]["avg_price"] == pytest.approx((19.50 + 45.25 + 15.50) / 3)
        assert by_region["East"]["total_qty"] == 4
        assert by_region["South"]["total_qty"] == 5
        assert by_region["West"]["total_qty"] == 3

        # Reproducible query fingerprint and result payload across runs.
        assert ev1.query_fingerprint == ev2.query_fingerprint
        assert ev1.result == ev2.result
        assert ev1.evidence_id != ev2.evidence_id

        # Explicit descending ordering with deterministic tie-breaker on region ASC.
        ev_desc = grouped_aggregation(
            session,
            group_by=["region"],
            aggregations=[AggregationSpec(op=AggregationOp.COUNT, alias="orders")],
            order_by=[OrderSpec(column="orders", direction="desc")],
        )
        assert [r["region"] for r in ev_desc.result.rows] == ["North", "East", "South", "West"]

        # Strict JSON round-trip check.
        raw_json = ev1.model_dump_json()
        json.loads(raw_json, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        assert EvidenceRecord.model_validate_json(raw_json) == ev1


def test_grouped_aggregation_null_groups_ordered_nulls_last() -> None:
    csv_text = "grp,val\n,10\nB,20\nA,30\n,5\n"
    with AnalyticalSession.from_csv(io.StringIO(csv_text)) as session:
        ev = grouped_aggregation(
            session,
            group_by=["grp"],
            aggregations=[AggregationSpec(op=AggregationOp.SUM, column="val", alias="sum_val")],
        )
        assert ev.result.rows == [
            {"grp": "A", "sum_val": 30},
            {"grp": "B", "sum_val": 20},
            {"grp": None, "sum_val": 15},
        ]


def test_filtered_descriptive_stats_ground_truth_and_unavailable_cases() -> None:
    csv_text = "grp,score\nA,10.0\nA,20.0\nA,30.0\nA,\nB,50.0\nC,\n"
    with AnalyticalSession.from_csv(io.StringIO(csv_text)) as session:
        stats_a = filtered_descriptive_stats(
            session,
            column="score",
            filters=[FilterSpec(column="grp", op=FilterOp.EQ, value="A")],
        )
        assert stats_a.filtered_row_count == 4
        assert stats_a.non_null_count == 3
        assert stats_a.null_count == 1
        assert stats_a.min == 10.0
        assert stats_a.max == 30.0
        assert stats_a.mean == pytest.approx(20.0)
        assert stats_a.median == pytest.approx(20.0)
        assert stats_a.std == pytest.approx(10.0)
        assert stats_a.q25 == pytest.approx(15.0)
        assert stats_a.q75 == pytest.approx(25.0)

        # Single non-null value -> std is None (not 0.0) with warning.
        stats_b = filtered_descriptive_stats(
            session,
            column="score",
            filters=[FilterSpec(column="grp", op=FilterOp.EQ, value="B")],
        )
        assert stats_b.non_null_count == 1
        assert stats_b.std is None
        assert stats_b.mean == 50.0
        assert stats_b.evidence.warnings

        # Zero non-null values -> all stats None with explicit warning.
        stats_c = filtered_descriptive_stats(
            session,
            column="score",
            filters=[FilterSpec(column="grp", op=FilterOp.EQ, value="C")],
        )
        assert stats_c.non_null_count == 0
        assert stats_c.null_count == 1
        assert stats_c.min is None
        assert stats_c.mean is None
        assert stats_c.evidence.warnings


def test_filtered_descriptive_stats_extreme_float_overflow_handled_safely() -> None:
    # Extreme finite floats whose variance/std overflows IEEE-754 float64.
    csv_text = "x\n-1.5e308\n1.5e308\n"
    with AnalyticalSession.from_csv(io.StringIO(csv_text)) as session:
        stats = filtered_descriptive_stats(session, column="x")
        assert stats.min == pytest.approx(-1.5e308)
        assert stats.max == pytest.approx(1.5e308)
        assert stats.mean == pytest.approx(0.0)
        # Overflowed std must be omitted (None) with explicit warning, never inf/NaN/0.
        assert stats.std is None
        assert any("Non-finite" in w for w in stats.evidence.warnings)
        # Still strictly JSON-serializable.
        json.loads(
            stats.model_dump_json(),
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)),
        )


def test_pearson_correlation_known_ground_truth_and_unavailable_cases() -> None:
    csv_text = (
        "x,y_pos,y_neg,const_col,sparse_y\n"
        "1,2,10,5,100\n"
        "2,4,8,5,\n"
        "3,6,6,5,\n"
        "4,8,4,5,\n"
        ",10,2,5,200\n"
    )
    with AnalyticalSession.from_csv(io.StringIO(csv_text)) as session:
        pos = pearson_correlation(session, column_x="x", column_y="y_pos")
        assert pos.available is True
        assert pos.total_row_count == 5
        assert pos.valid_pair_count == 4
        assert pos.pearson_r == pytest.approx(1.0)

        neg = pearson_correlation(session, column_x="x", column_y="y_neg")
        assert neg.available is True
        assert neg.valid_pair_count == 4
        assert neg.pearson_r == pytest.approx(-1.0)

        # Constant column -> undefined correlation; must be unavailable (None, not 0.0).
        const_corr = pearson_correlation(session, column_x="x", column_y="const_col")
        assert const_corr.available is False
        assert const_corr.pearson_r is None
        assert const_corr.unavailable_reason is not None
        assert const_corr.evidence.warnings

        # Only 1 complete non-null pair -> insufficient samples, MUST be available=False.
        sparse_corr = pearson_correlation(session, column_x="x", column_y="sparse_y")
        assert sparse_corr.available is False
        assert sparse_corr.valid_pair_count == 1
        assert sparse_corr.pearson_r is None
        assert sparse_corr.unavailable_reason is not None


def test_unsupported_operations_rejected() -> None:
    with AnalyticalSession.from_csv(FIXTURES_DIR / "sales_sample.csv") as session:
        # Unknown column
        with pytest.raises(UnsupportedOperationError):
            count_rows(session, filters=[FilterSpec(column="nonexistent", op=FilterOp.IS_NULL)])

        # Numeric aggregation on IDENTIFIER (VARCHAR) column
        with pytest.raises(UnsupportedOperationError):
            grouped_aggregation(
                session,
                group_by=["region"],
                aggregations=[AggregationSpec(op=AggregationOp.AVG, column="order_id")],
            )

        # Descriptive stats on categorical column
        with pytest.raises(UnsupportedOperationError):
            filtered_descriptive_stats(session, column="region")

        # Correlation on date column
        with pytest.raises(UnsupportedOperationError):
            pearson_correlation(session, column_x="quantity", column_y="transaction_date")

        # Empty aggregations
        with pytest.raises(UnsupportedOperationError):
            grouped_aggregation(session, group_by=["region"], aggregations=[])

        # Invalid order_by target
        with pytest.raises(UnsupportedOperationError):
            grouped_aggregation(
                session,
                group_by=["region"],
                aggregations=[AggregationSpec(op=AggregationOp.COUNT, alias="cnt")],
                order_by=[OrderSpec(column="unknown_alias", direction="desc")],
            )


def test_large_integer_precision_safeguards_stats_correlation_and_aggregations() -> None:
    # Regression for Finding 1: integers above 2^53 must NOT run float-cast statistics.
    csv_above = f"x,y\n{2**53 + 1},{2**53 + 1}\n{2**53 + 2},{2**53 + 2}\n{2**53 + 3},{2**53 + 3}\n"
    with AnalyticalSession.from_csv(io.StringIO(csv_above)) as session:
        x_col = session.schema.get_column("x")
        assert x_col is not None and x_col.exceeds_float64_exact_int is True

        # Descriptive stats preserve exact COUNT/MIN/MAX and omit float-cast aggregates without
        # executing AVG/STDDEV_SAMP/QUANTILE_CONT.
        stats = filtered_descriptive_stats(session, column="x")
        assert stats.min == str(2**53 + 1)
        assert stats.max == str(2**53 + 3)
        assert stats.mean is None
        assert stats.median is None
        assert stats.std is None
        assert stats.q25 is None
        assert stats.q75 is None
        assert "STDDEV_SAMP" not in stats.evidence.executed_query
        assert "AVG(" not in stats.evidence.executed_query
        assert stats.evidence.precision_limitations

        # Exact integer aggregations remain supported.
        ev_exact = grouped_aggregation(
            session,
            group_by=[],
            aggregations=[
                AggregationSpec(op=AggregationOp.COUNT, alias="cnt_all"),
                AggregationSpec(op=AggregationOp.COUNT_DISTINCT, column="x", alias="cnt_dist"),
                AggregationSpec(op=AggregationOp.MIN, column="x", alias="min_x"),
                AggregationSpec(op=AggregationOp.MAX, column="x", alias="max_x"),
                AggregationSpec(op=AggregationOp.SUM, column="x", alias="sum_x"),
            ],
        )
        row = ev_exact.result.rows[0]
        assert row["cnt_all"] == 3
        assert row["cnt_dist"] == 3
        assert row["min_x"] == str(2**53 + 1)
        assert row["max_x"] == str(2**53 + 3)
        assert row["sum_x"] == str(3 * (2**53 + 2))

        # Float-cast grouped aggregations are rejected with UnsupportedOperationError.
        for float_op in (AggregationOp.AVG, AggregationOp.MEDIAN, AggregationOp.STDDEV):
            with pytest.raises(UnsupportedOperationError):
                grouped_aggregation(
                    session,
                    group_by=[],
                    aggregations=[AggregationSpec(op=float_op, column="x")],
                )

    # Regression for false zero-variance correlation on [2^53, 2^53 + 1].
    csv_pair = f"x,y\n{2**53},{2**53}\n{2**53 + 1},{2**53 + 1}\n"
    with AnalyticalSession.from_csv(io.StringIO(csv_pair)) as session:
        corr = pearson_correlation(session, column_x="x", column_y="y")
        assert corr.available is False
        assert corr.pearson_r is None
        assert corr.valid_pair_count == 2
        assert corr.unavailable_reason is not None
        assert "2^53" in corr.unavailable_reason
        assert "constant" not in corr.unavailable_reason.lower()
        assert "CORR(" not in corr.evidence.executed_query


def test_hugeint_sum_overflow_raises_controlled_overflow_error() -> None:
    csv_ovf = f"h\n{2**127 - 1}\n{2**127 - 1}\n"
    with AnalyticalSession.from_csv(io.StringIO(csv_ovf)) as session:
        with pytest.raises(QueryExecutionError) as exc_info:
            grouped_aggregation(
                session,
                group_by=[],
                aggregations=[AggregationSpec(op=AggregationOp.SUM, column="h")],
            )
        assert "overflow" in exc_info.value.message.lower()
        assert exc_info.value.details.get("overflow") is True


def test_count_star_vs_count_column_with_nulls() -> None:
    csv_text = "grp,val\nA,10\nA,\nA,20\nB,\n"
    with AnalyticalSession.from_csv(io.StringIO(csv_text)) as session:
        ev = grouped_aggregation(
            session,
            group_by=["grp"],
            aggregations=[
                AggregationSpec(op=AggregationOp.COUNT, alias="total_rows"),
                AggregationSpec(op=AggregationOp.COUNT, column="val", alias="non_null_vals"),
            ],
        )
        assert ev.result.rows == [
            {"grp": "A", "total_rows": 3, "non_null_vals": 2},
            {"grp": "B", "total_rows": 1, "non_null_vals": 0},
        ]


def test_duplicate_and_case_insensitive_output_alias_collisions_rejected() -> None:
    with AnalyticalSession.from_csv(io.StringIO("region,val\nNorth,10\nSouth,20\n")) as session:
        # Duplicate grouping columns
        with pytest.raises(UnsupportedOperationError):
            grouped_aggregation(
                session,
                group_by=["region", "region"],
                aggregations=[AggregationSpec(op=AggregationOp.COUNT)],
            )

        # Case-insensitive collision between alias and group_by column
        with pytest.raises(UnsupportedOperationError):
            grouped_aggregation(
                session,
                group_by=["region"],
                aggregations=[AggregationSpec(op=AggregationOp.COUNT, alias="Region")],
            )

        # Case-insensitive collision between two aggregation aliases
        with pytest.raises(UnsupportedOperationError):
            grouped_aggregation(
                session,
                group_by=["region"],
                aggregations=[
                    AggregationSpec(op=AggregationOp.COUNT, alias="Total"),
                    AggregationSpec(op=AggregationOp.SUM, column="val", alias="total"),
                ],
            )


def test_strict_filter_compatibility_matrix_and_null_semantics() -> None:
    csv_text = (
        "big_i,huge_i,dbl,flag,txt,dt,ts_naive,ts_utc\n"
        f"10,{2**63},1.5,true,alpha,2025-01-05,2025-01-05 10:00:00,2025-01-05T10:00:00Z\n"
        f"20,{2**63 + 1},2.5,false,beta,2025-01-06,2025-01-06 11:00:00,2025-01-06T11:00:00Z\n"
        ",,,,,,,\n"
    )
    with AnalyticalSession.from_csv(io.StringIO(csv_text)) as session:
        # Valid strict filters across all DuckDB types.
        assert (
            count_rows(session, filters=[FilterSpec(column="big_i", op=FilterOp.EQ, value=10)])[0]
            == 1
        )
        assert (
            count_rows(session, filters=[FilterSpec(column="huge_i", op=FilterOp.EQ, value=2**63)])[
                0
            ]
            == 1
        )
        assert (
            count_rows(session, filters=[FilterSpec(column="dbl", op=FilterOp.GT, value=2)])[0] == 1
        )
        assert (
            count_rows(session, filters=[FilterSpec(column="dbl", op=FilterOp.EQ, value=1.5)])[0]
            == 1
        )
        assert (
            count_rows(session, filters=[FilterSpec(column="flag", op=FilterOp.EQ, value=True)])[0]
            == 1
        )
        assert (
            count_rows(session, filters=[FilterSpec(column="txt", op=FilterOp.EQ, value="alpha")])[
                0
            ]
            == 1
        )
        assert (
            count_rows(
                session, filters=[FilterSpec(column="dt", op=FilterOp.EQ, value=date(2025, 1, 5))]
            )[0]
            == 1
        )
        assert (
            count_rows(
                session, filters=[FilterSpec(column="dt", op=FilterOp.EQ, value="2025-01-05")]
            )[0]
            == 1
        )
        assert (
            count_rows(
                session,
                filters=[
                    FilterSpec(column="ts_naive", op=FilterOp.EQ, value=datetime(2025, 1, 5, 10, 0))
                ],
            )[0]
            == 1
        )
        assert (
            count_rows(
                session,
                filters=[
                    FilterSpec(
                        column="ts_utc",
                        op=FilterOp.EQ,
                        value=datetime(2025, 1, 5, 10, 0, tzinfo=UTC),
                    )
                ],
            )[0]
            == 1
        )
        assert (
            count_rows(session, filters=[FilterSpec(column="big_i", op=FilterOp.IS_NULL)])[0] == 1
        )
        assert (
            count_rows(session, filters=[FilterSpec(column="big_i", op=FilterOp.IS_NOT_NULL)])[0]
            == 2
        )

        # Explicit NULL comparisons via EQ must be rejected at FilterSpec validation.
        with pytest.raises(ValidationError):
            FilterSpec(column="big_i", op=FilterOp.EQ, value=None)

        # Strict type mismatches rejected with UnsupportedOperationError (no silent coercion!).
        invalid_filters = [
            FilterSpec(column="big_i", op=FilterOp.EQ, value=True),  # bool on BIGINT
            FilterSpec(column="big_i", op=FilterOp.EQ, value=10.0),  # float on BIGINT
            FilterSpec(column="big_i", op=FilterOp.EQ, value="10"),  # str on BIGINT
            FilterSpec(column="big_i", op=FilterOp.EQ, value=2**63),  # out of int64 range
            FilterSpec(column="huge_i", op=FilterOp.EQ, value=True),  # bool on HUGEINT
            FilterSpec(column="huge_i", op=FilterOp.EQ, value=2**127),  # out of HUGEINT range
            FilterSpec(column="dbl", op=FilterOp.EQ, value=True),  # bool on DOUBLE
            FilterSpec(column="dbl", op=FilterOp.EQ, value="1.5"),  # str on DOUBLE
            FilterSpec(column="flag", op=FilterOp.EQ, value=1),  # int on BOOLEAN
            FilterSpec(column="flag", op=FilterOp.EQ, value="true"),  # str on BOOLEAN
            FilterSpec(column="flag", op=FilterOp.GT, value=False),  # ordering on BOOLEAN
            FilterSpec(column="txt", op=FilterOp.EQ, value=1),  # int on VARCHAR
            FilterSpec(column="txt", op=FilterOp.EQ, value=True),  # bool on VARCHAR
            FilterSpec(column="dt", op=FilterOp.EQ, value=datetime(2025, 1, 5, 0, 0)),  # dt on DATE
            FilterSpec(
                column="ts_naive",
                op=FilterOp.EQ,
                value=datetime(2025, 1, 5, 10, 0, tzinfo=UTC),
            ),  # aware on naive TIMESTAMP
            FilterSpec(column="ts_naive", op=FilterOp.EQ, value="2025-01-05T10:00:00Z"),
            FilterSpec(
                column="ts_utc",
                op=FilterOp.EQ,
                value=datetime(2025, 1, 5, 10, 0),
            ),  # naive on TIMESTAMPTZ
            FilterSpec(column="ts_utc", op=FilterOp.EQ, value="2025-01-05 10:00:00"),
        ]
        for bad_filter in invalid_filters:
            with pytest.raises(UnsupportedOperationError):
                count_rows(session, filters=[bad_filter])


def test_type_tagged_query_fingerprints_separate_distinct_parameter_types() -> None:
    with AnalyticalSession.from_csv(io.StringIO("a\n1\n")) as session:
        samples = [
            2**53 + 1,
            str(2**53 + 1),
            True,
            1,
            1.0,
            None,
            date(2025, 1, 5),
            datetime(2025, 1, 5, 10, 0, 0),
            datetime(2025, 1, 5, 10, 0, 0, tzinfo=UTC),
        ]
        fingerprints: list[str] = []
        for param in samples:
            ev = session._execute_trusted_sql(
                "SELECT ? IS NULL AS is_n",
                [param],
                operation_type="fingerprint_probe",
            )
            fingerprints.append(ev.query_fingerprint)

        assert len(set(fingerprints)) == len(samples)


def test_query_result_model_invariants_reject_row_key_and_duplicate_column_errors() -> None:
    # Duplicate / case-colliding columns rejected.
    with pytest.raises(ValidationError):
        QueryResult(
            columns=[
                ResultColumn(name="col", duckdb_type="BIGINT", json_representation="int"),
                ResultColumn(name="Col", duckdb_type="BIGINT", json_representation="int"),
            ],
            rows=[],
            returned_row_count=0,
            truncated=False,
            total_matching_row_count=0,
            serialized_bytes=2,
        )

    # Row keys not matching declared columns rejected.
    with pytest.raises(ValidationError):
        QueryResult(
            columns=[ResultColumn(name="a", duckdb_type="BIGINT", json_representation="int")],
            rows=[{"wrong_key": 1}],
            returned_row_count=1,
            truncated=False,
            total_matching_row_count=1,
            serialized_bytes=15,
        )
