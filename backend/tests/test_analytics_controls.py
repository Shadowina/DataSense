"""Tests for AnalyticalSession resource limits, timeouts, cleanup, and DuckDB hardening."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import pytest

from datasense.analytics import (
    AggregationOp,
    AggregationSpec,
    AnalyticalSession,
    AnalyticsConfig,
    QueryExecutionError,
    QueryTimeoutError,
    ResultLimitExceededError,
    SessionClosedError,
    count_rows,
    filtered_descriptive_stats,
    grouped_aggregation,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_result_truncation_distinguishes_returned_from_unknown_total() -> None:
    rows = ["grp,val"] + [f"g{i:02d},{i}" for i in range(10)]
    csv_text = "\n".join(rows) + "\n"

    cfg = AnalyticsConfig(max_result_rows=3)
    with AnalyticalSession.from_csv(io.StringIO(csv_text), analytics_config=cfg) as session:
        ev = grouped_aggregation(
            session,
            group_by=["grp"],
            aggregations=[AggregationSpec(op=AggregationOp.SUM, column="val", alias="sum_val")],
        )
        assert ev.result.returned_row_count == 3
        assert ev.result.truncated is True
        assert ev.result.total_matching_row_count is None
        assert [r["grp"] for r in ev.result.rows] == ["g00", "g01", "g02"]
        assert any("truncated" in w.lower() for w in ev.warnings)


def test_result_column_and_serialized_byte_limits() -> None:
    csv_text = "a,b,c\nhello_world_1,hello_world_2,hello_world_3\n"

    col_cfg = AnalyticsConfig(max_result_columns=2)
    with AnalyticalSession.from_csv(io.StringIO(csv_text), analytics_config=col_cfg) as session:
        with pytest.raises(ResultLimitExceededError) as exc_info:
            grouped_aggregation(
                session,
                group_by=["a", "b"],
                aggregations=[AggregationSpec(op=AggregationOp.COUNT, alias="cnt")],
            )
        assert exc_info.value.code == "RESULT_LIMIT_EXCEEDED"

    rows = ["k,payload"] + [f"k{i}," + ("x" * 100) for i in range(10)]
    byte_cfg = AnalyticsConfig(max_serialized_result_bytes=300)
    with AnalyticalSession.from_csv(
        io.StringIO("\n".join(rows) + "\n"), analytics_config=byte_cfg
    ) as session:
        with pytest.raises(ResultLimitExceededError) as byte_exc:
            grouped_aggregation(
                session,
                group_by=["k", "payload"],
                aggregations=[AggregationSpec(op=AggregationOp.COUNT)],
            )
        assert byte_exc.value.code == "RESULT_LIMIT_EXCEEDED"


def test_query_timeout_interrupts_runaway_query_without_affecting_next_query() -> None:
    cfg = AnalyticsConfig(query_timeout_seconds=0.15)
    with AnalyticalSession.from_csv(
        FIXTURES_DIR / "sales_sample.csv", analytics_config=cfg
    ) as session:
        with pytest.raises(QueryTimeoutError) as exc_info:
            session._execute_trusted_sql(
                "SELECT COUNT(*) AS cnt FROM range(100000000) a, range(100) b",
                operation_type="timeout_probe",
            )
        assert exc_info.value.code == "QUERY_TIMEOUT"

        # Immediately running a subsequent query must succeed cleanly (no stale interrupt!).
        total, ev = count_rows(session)
        assert total == 6
        assert ev.result.returned_row_count == 1


def test_closed_session_raises_explicit_error_and_close_is_idempotent() -> None:
    session = AnalyticalSession.from_csv(FIXTURES_DIR / "sales_sample.csv")
    with session:
        assert session.is_closed is False
        total, _ = count_rows(session)
        assert total == 6

    assert session.is_closed is True
    # Calling close() again is a safe no-op.
    session.close()

    with pytest.raises(SessionClosedError) as exc_info:
        count_rows(session)
    assert exc_info.value.code == "SESSION_CLOSED"


def test_engine_level_external_access_replacements_and_lock_controls(tmp_path: Path) -> None:
    # Controlled synthetic fixture only (never real private files).
    synthetic_file = tmp_path / "synthetic_probe.csv"
    synthetic_file.write_text("x\n1\n2\n", encoding="utf-8")
    out_file = tmp_path / "should_not_exist.csv"
    local_df = pd.DataFrame({"secret": [1, 2, 3]})
    assert len(local_df) == 3

    with AnalyticalSession.from_csv(FIXTURES_DIR / "sales_sample.csv") as session:
        policy = session.policy
        assert policy.external_access_disabled is True
        assert policy.python_replacements_disabled is True
        assert policy.extensions_disabled is True
        assert policy.configuration_locked is True

        # External file read blocked.
        with pytest.raises(QueryExecutionError):
            session._execute_trusted_sql(
                f"SELECT * FROM read_csv('{synthetic_file.as_posix()}')",
                operation_type="security_probe",
            )

        # External COPY write blocked.
        with pytest.raises(QueryExecutionError):
            session._execute_trusted_sql(
                f"COPY \"dataset\" TO '{out_file.as_posix()}'",
                operation_type="security_probe",
            )
        assert not out_file.exists()

        # ATTACH external database blocked.
        with pytest.raises(QueryExecutionError):
            session._execute_trusted_sql(
                f"ATTACH '{(tmp_path / 'probe.duckdb').as_posix()}' AS ext_db",
                operation_type="security_probe",
            )

        # Python replacement scan of local DataFrame blocked.
        with pytest.raises(QueryExecutionError):
            session._execute_trusted_sql(
                "SELECT * FROM local_df",
                operation_type="security_probe",
            )

        # Configuration lock blocks unlocking external access or raising memory limit.
        with pytest.raises(QueryExecutionError):
            session._execute_trusted_sql(
                "SET enable_external_access = true",
                operation_type="security_probe",
            )
        with pytest.raises(QueryExecutionError):
            session._execute_trusted_sql(
                "SET memory_limit = '10GB'",
                operation_type="security_probe",
            )


def test_duplicate_and_case_conflicting_sql_result_columns_rejected() -> None:
    with AnalyticalSession.from_csv(io.StringIO("a\n10\n")) as session:
        with pytest.raises(QueryExecutionError):
            session._execute_trusted_sql(
                'SELECT "a", "a" + 1 AS "a" FROM "dataset"',
                operation_type="dup_col_probe",
            )
        with pytest.raises(QueryExecutionError):
            session._execute_trusted_sql(
                'SELECT "a", "a" + 1 AS "A" FROM "dataset"',
                operation_type="case_dup_col_probe",
            )


def test_uniform_large_integer_serialization_js_safe_boundaries_decimal_and_byte_accounting() -> (
    None
):
    js_max = (2**53) - 1  # 9007199254740991: safe in JS JSON
    js_min = -(2**53 - 1)  # -9007199254740991: safe in JS JSON
    f64_boundary = 2**53  # 9007199254740992: exact in float64 stats, unsafe in JS JSON!

    # 1. Values within JS safe range serialize uniformly as JSON int.
    csv_safe = f"n\n{js_min}\n0\n{js_max}\n"
    with AnalyticalSession.from_csv(io.StringIO(csv_safe)) as session:
        ev_safe = grouped_aggregation(
            session,
            group_by=["n"],
            aggregations=[AggregationSpec(op=AggregationOp.COUNT)],
        )
        assert ev_safe.result.columns[0].json_representation == "int"
        assert [r["n"] for r in ev_safe.result.rows] == [js_min, 0, js_max]
        assert all(type(r["n"]) is int for r in ev_safe.result.rows)

    # 2. Mixed small int + 2^53 (outside JS safe range, inside float64 exact int range):
    #    - ENTIRE column serializes uniformly as exact_int_string (NEVER mixed!).
    #    - Statistical precision policy (2^53 <= FLOAT64_EXACT_INT_MAX) still allows stats!
    csv_mixed = f"n\n5\n{f64_boundary}\n"
    with AnalyticalSession.from_csv(io.StringIO(csv_mixed)) as session:
        col_meta = session.schema.get_column("n")
        assert col_meta is not None and col_meta.exceeds_float64_exact_int is False

        ev_mixed = grouped_aggregation(
            session,
            group_by=["n"],
            aggregations=[AggregationSpec(op=AggregationOp.COUNT)],
        )
        assert ev_mixed.result.columns[0].json_representation == "exact_int_string"
        assert [r["n"] for r in ev_mixed.result.rows] == ["5", str(f64_boundary)]
        assert all(type(r["n"]) is str for r in ev_mixed.result.rows)

        # Byte count matches exact post-normalization serialized rows payload.
        expected_bytes = len(
            json.dumps(ev_mixed.result.rows, separators=(",", ":"), allow_nan=False).encode("utf-8")
        )
        assert ev_mixed.result.serialized_bytes == expected_bytes

        # 2^53 is still within float64 exact integer precision for stats.
        stats = filtered_descriptive_stats(session, column="n")
        assert stats.min == 5
        assert stats.max == str(f64_boundary)
        assert stats.mean is not None

        # 3. Exact Decimal serialization.
        ev_dec = session._execute_trusted_sql(
            "SELECT CAST('12345678901234567890.12345' AS DECIMAL(25,5)) AS dec_val",
            operation_type="decimal_probe",
        )
        assert ev_dec.result.columns[0].json_representation == "decimal_string"
        assert ev_dec.result.rows[0]["dec_val"] == "12345678901234567890.12345"
        assert ev_dec.precision_limitations
