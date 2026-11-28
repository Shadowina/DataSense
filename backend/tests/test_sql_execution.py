"""End-to-end tests for validated SQL execution, evidence binding, and security (Phase 2.2)."""

from __future__ import annotations

import inspect
import io
import json
import threading
from pathlib import Path

import pandas as pd
import pytest

from datasense.analytics import (
    AnalyticalSession,
    AnalyticsConfig,
    QueryExecutionError,
    QueryTimeoutError,
    SessionClosedError,
)
from datasense.validation import (
    SQL_DIALECT,
    SQL_POLICY_VERSION,
    SQLValidationError,
    SQLValidationErrorCode,
    execute_validated_sql,
    validate_sql,
)


def _sales_csv() -> str:
    return (
        "order_id,region,amount,quantity,order_date,is_active\n"
        "ORD-1,North,100.0,2,2024-01-10,true\n"
        "ORD-2,North,200.0,3,2024-01-20,true\n"
        "ORD-3,South,50.0,1,2024-02-05,false\n"
        "ORD-4,South,,4,2024-02-15,true\n"
        "ORD-5,East,150.0,5,2024-03-01,true\n"
    )


def test_execute_validated_sql_ground_truth_and_evidence_contract() -> None:
    sql = """
    SELECT
        region,
        COUNT(*) AS row_count,
        COUNT(amount) AS non_null_amounts,
        SUM(amount) AS total_amount,
        AVG(amount) AS avg_amount,
        MIN(quantity) AS min_qty,
        MAX(quantity) AS max_qty
    FROM dataset
    WHERE is_active = TRUE
    GROUP BY region
    HAVING COUNT(*) >= 1
    ORDER BY region ASC
    """
    with AnalyticalSession.from_csv(io.StringIO(_sales_csv())) as session:
        ev = execute_validated_sql(session, sql)

        assert ev.operation_type == "validated_sql"
        assert ev.dataset_fingerprint == session.dataset_fingerprint
        assert ev.validation is not None
        assert ev.validation.policy_version == SQL_POLICY_VERSION
        assert ev.validation.dialect == SQL_DIALECT
        assert ev.validation.referenced_tables == ["dataset"]
        assert set(ev.validation.referenced_columns) == {
            "region",
            "amount",
            "quantity",
            "is_active",
        }
        assert ev.result.truncated is False
        assert ev.result.returned_row_count == 3
        assert ev.result.total_matching_row_count == 3

        by_region = {row["region"]: row for row in ev.result.rows}
        assert by_region["East"] == {
            "region": "East",
            "row_count": 1,
            "non_null_amounts": 1,
            "total_amount": 150.0,
            "avg_amount": 150.0,
            "min_qty": 5,
            "max_qty": 5,
        }
        assert by_region["North"] == {
            "region": "North",
            "row_count": 2,
            "non_null_amounts": 2,
            "total_amount": 300.0,
            "avg_amount": 150.0,
            "min_qty": 2,
            "max_qty": 3,
        }
        assert by_region["South"] == {
            "region": "South",
            "row_count": 1,
            "non_null_amounts": 0,
            "total_amount": None,
            "avg_amount": None,
            "min_qty": 4,
            "max_qty": 4,
        }

        # Strict JSON serialization round-trip (allow_nan=False).
        raw_json = json.dumps(ev.model_dump(mode="json"), allow_nan=False)
        parsed = json.loads(raw_json)
        assert parsed["validation"]["policy_version"] == SQL_POLICY_VERSION

        # Deterministic query fingerprint for identical SQL on identical session.
        ev2 = execute_validated_sql(session, sql)
        assert ev.query_fingerprint == ev2.query_fingerprint


def test_execute_validated_sql_uses_canonical_approved_sql_only() -> None:
    with AnalyticalSession.from_csv(io.StringIO(_sales_csv())) as session:
        raw_sql = "FROM dataset SELECT * ORDER BY order_id LIMIT 2"
        validated = validate_sql(
            raw_sql,
            session.schema,
            max_result_rows=session.config.max_result_rows,
            max_result_columns=session.config.max_result_columns,
        )
        ev = execute_validated_sql(session, raw_sql)
        assert ev.executed_query == validated.approved_sql
        assert ev.executed_query != raw_sql
        assert "*" not in ev.executed_query
        assert ev.result.returned_row_count == 2
        assert [r["order_id"] for r in ev.result.rows] == ["ORD-1", "ORD-2"]


def test_rejected_queries_never_reach_duckdb_executor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    synthetic_file = tmp_path / "probe.csv"
    synthetic_file.write_text("x\n1\n", encoding="utf-8")
    local_df = pd.DataFrame({"x": [1, 2]})
    assert len(local_df) == 2

    with AnalyticalSession.from_csv(io.StringIO(_sales_csv())) as session:
        call_count = 0
        original_exec = session._execute_trusted_sql

        def _spy(*args: object, **kwargs: object) -> object:
            nonlocal call_count
            call_count += 1
            return original_exec(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(session, "_execute_trusted_sql", _spy)

        adversarial_queries = [
            "",
            "DROP TABLE dataset",
            "SELECT * FROM dataset; DROP TABLE dataset",
            f"SELECT * FROM read_csv('{synthetic_file.as_posix()}')",
            f"SELECT * FROM '{synthetic_file.as_posix()}'",
            "SELECT * FROM local_df",
            "SELECT * FROM information_schema.tables",
            "SELECT * FROM duckdb_tables()",
            "PRAGMA database_list",
            "SET enable_external_access = true",
            f"COPY dataset TO '{(tmp_path / 'out.csv').as_posix()}'",
            "SELECT RANDOM() FROM dataset",
            "SELECT SUM(order_id) FROM dataset",
            "SELECT amount + region FROM dataset",
            "SELECT LENGTH(region, 1) FROM dataset",
            "SELECT FLOOR(amount, 1) FROM dataset",
            "SELECT CEIL(amount, 1) FROM dataset",
            "SELECT MIN(amount, 2) FROM dataset",
            "SELECT MAX(amount, 2) FROM dataset",
            "SELECT ROUND(amount, 2, 1) FROM dataset",
            "SELECT (amount), amount FROM dataset",
        ]
        for bad_sql in adversarial_queries:
            with pytest.raises(SQLValidationError):
                execute_validated_sql(session, bad_sql)

        assert call_count == 0
        assert not (tmp_path / "out.csv").exists()


def test_interface_exposes_no_bypass_flag_or_forged_validated_query() -> None:
    sig = inspect.signature(execute_validated_sql)
    param_names = set(sig.parameters.keys())
    assert param_names == {"session", "sql", "validation_config"}
    assert not any("skip" in name or "bypass" in name or name == "validate" for name in param_names)

    with AnalyticalSession.from_csv(io.StringIO(_sales_csv())) as session:
        validated = validate_sql("SELECT region FROM dataset", session.schema)
        with pytest.raises(SQLValidationError) as exc_info:
            execute_validated_sql(session, validated)  # type: ignore[arg-type]
        assert exc_info.value.error_code == SQLValidationErrorCode.SQL_PARSE_ERROR


def test_temporal_and_conditional_sql_executes_accurately() -> None:
    sql = """
    SELECT
        EXTRACT(MONTH FROM order_date) AS ord_month,
        DATE_TRUNC('month', order_date) AS month_start,
        SUM(COALESCE(amount, 0.0)) AS filled_sum,
        SUM(CASE WHEN amount IS NULL THEN 1 ELSE 0 END) AS null_cnt
    FROM dataset
    GROUP BY EXTRACT(MONTH FROM order_date), DATE_TRUNC('month', order_date)
    ORDER BY ord_month ASC
    """
    with AnalyticalSession.from_csv(io.StringIO(_sales_csv())) as session:
        ev = execute_validated_sql(session, sql)
        assert ev.result.returned_row_count == 3
        assert ev.result.rows == [
            {
                "ord_month": 1,
                "month_start": "2024-01-01T00:00:00",
                "filled_sum": 300.0,
                "null_cnt": 0,
            },
            {
                "ord_month": 2,
                "month_start": "2024-02-01T00:00:00",
                "filled_sum": 50.0,
                "null_cnt": 1,
            },
            {
                "ord_month": 3,
                "month_start": "2024-03-01T00:00:00",
                "filled_sum": 150.0,
                "null_cnt": 0,
            },
        ]


def test_large_integer_exact_operations_and_overflow_handling() -> None:
    big1 = 9_007_199_254_740_993
    big2 = 9_007_199_254_740_995
    csv_text = f"grp,big_val\nA,{big1}\nA,{big2}\nB,10\n"
    with AnalyticalSession.from_csv(io.StringIO(csv_text)) as session:
        # AVG blocked at validation layer.
        with pytest.raises(SQLValidationError) as exc_info:
            execute_validated_sql(session, "SELECT AVG(big_val) FROM dataset")
        assert exc_info.value.error_code == SQLValidationErrorCode.PRECISION_POLICY_VIOLATION

        # Exact SUM, MIN, MAX, COUNT succeed and serialize uniformly as exact_int_string.
        ev = execute_validated_sql(
            session,
            """
            SELECT
                grp,
                COUNT(big_val) AS cnt,
                MIN(big_val) AS min_v,
                MAX(big_val) AS max_v,
                SUM(big_val) AS sum_v
            FROM dataset
            GROUP BY grp
            ORDER BY grp ASC
            """,
        )
        assert ev.result.rows == [
            {
                "grp": "A",
                "cnt": 2,
                "min_v": str(big1),
                "max_v": str(big2),
                "sum_v": str(big1 + big2),
            },
            {
                "grp": "B",
                "cnt": 1,
                "min_v": "10",
                "max_v": "10",
                "sum_v": "10",
            },
        ]
        col_reprs = {c.name: c.json_representation for c in ev.result.columns}
        assert col_reprs["min_v"] == "exact_int_string"
        assert col_reprs["max_v"] == "exact_int_string"
        assert col_reprs["sum_v"] == "exact_int_string"

    # HUGEINT overflow during SUM is caught as a controlled QueryExecutionError(overflow=True).
    huge_near_max = (2**127) - 10
    overflow_csv = f"big_val\n{huge_near_max}\n{huge_near_max}\n"
    with AnalyticalSession.from_csv(io.StringIO(overflow_csv)) as session:
        with pytest.raises(QueryExecutionError) as ov_exc:
            execute_validated_sql(session, "SELECT SUM(big_val) AS s FROM dataset")
        assert ov_exc.value.details.get("overflow") is True


def test_aggregation_without_limit_is_not_input_truncated_and_preserves_truncation_flag() -> None:
    rows = ["grp,val"] + [f"g{i:02d},{i}" for i in range(10)]
    csv_text = "\n".join(rows) + "\n"
    cfg = AnalyticsConfig(max_result_rows=3)
    with AnalyticalSession.from_csv(io.StringIO(csv_text), analytics_config=cfg) as session:
        # Scalar aggregation over all 10 rows MUST NOT truncate input before aggregation!
        ev_sum = execute_validated_sql(
            session,
            "SELECT COUNT(*) AS n, SUM(val) AS s FROM dataset",
        )
        assert ev_sum.result.truncated is False
        assert ev_sum.result.total_matching_row_count == 1
        assert ev_sum.result.rows == [{"n": 10, "s": 45}]

        # Grouped query returning 10 groups with session max_result_rows=3 sets truncated=True.
        ev_grp = execute_validated_sql(
            session,
            "SELECT grp, SUM(val) AS s FROM dataset GROUP BY grp ORDER BY grp ASC",
        )
        assert ev_grp.result.truncated is True
        assert ev_grp.result.returned_row_count == 3
        assert ev_grp.result.total_matching_row_count is None
        assert [r["grp"] for r in ev_grp.result.rows] == ["g00", "g01", "g02"]


def test_closed_session_rejected_before_execution() -> None:
    session = AnalyticalSession.from_csv(io.StringIO(_sales_csv()))
    session.close()
    with pytest.raises(SessionClosedError):
        execute_validated_sql(session, "SELECT region FROM dataset")


def test_schema_mutation_cannot_weaken_session_validation() -> None:
    big_val = 9_007_199_254_740_993
    csv_text = f"region,big_col\nNorth,{big_val}\nSouth,{big_val + 2}\n"
    with AnalyticalSession.from_csv(io.StringIO(csv_text)) as session:
        leaked = session.schema
        leaked.table_name = "tampered_table"
        for col in leaked.columns:
            col.exceeds_float64_exact_int = False
        leaked.columns.pop()

        # Internal session schema must remain completely intact.
        fresh = session.schema
        assert fresh.table_name == "dataset"
        assert len(fresh.columns) == 2
        big_meta = fresh.get_column("big_col")
        assert big_meta is not None and big_meta.exceeds_float64_exact_int is True

        # Precision policy & table authorization still enforce original schema.
        with pytest.raises(SQLValidationError) as prec_exc:
            execute_validated_sql(session, "SELECT AVG(big_col) FROM dataset")
        assert prec_exc.value.error_code == SQLValidationErrorCode.PRECISION_POLICY_VIOLATION

        with pytest.raises(SQLValidationError) as tbl_exc:
            execute_validated_sql(session, "SELECT region FROM tampered_table")
        assert tbl_exc.value.error_code == SQLValidationErrorCode.UNAUTHORIZED_TABLE


def test_utc_timezone_determinism_around_midnight_and_dst_and_lock_enforcement() -> None:
    # Timestamps spanning UTC midnight and European/US DST transitions.
    csv_text = (
        "ts_utc,ts_naive\n"
        "2024-01-15T23:30:00Z,2024-01-15T23:30:00\n"
        "2024-03-31T00:30:00Z,2024-03-31T00:30:00\n"
        "2024-06-15T00:30:00Z,2024-06-15T00:30:00\n"
        "2024-10-27T01:30:00Z,2024-10-27T01:30:00\n"
    )
    with AnalyticalSession.from_csv(io.StringIO(csv_text)) as session:
        assert session.policy.timezone == "UTC"

        # Timezone cannot be altered after configuration locking.
        with pytest.raises(QueryExecutionError):
            session._execute_trusted_sql(
                "SET TimeZone = 'America/New_York'",
                operation_type="tz_lock_probe",
            )

        ev = execute_validated_sql(
            session,
            """
            SELECT
                EXTRACT(DAY FROM ts_utc) AS utc_day,
                EXTRACT(HOUR FROM ts_utc) AS utc_hour,
                DATE_TRUNC('day', ts_utc) AS utc_trunc,
                EXTRACT(DAY FROM ts_naive) AS naive_day,
                EXTRACT(HOUR FROM ts_naive) AS naive_hour,
                DATE_TRUNC('day', ts_naive) AS naive_trunc
            FROM dataset
            ORDER BY ts_utc ASC
            """,
        )
        assert ev.policy.timezone == "UTC"
        assert ev.result.rows == [
            {
                "utc_day": 15,
                "utc_hour": 23,
                "utc_trunc": "2024-01-15T00:00:00+00:00",
                "naive_day": 15,
                "naive_hour": 23,
                "naive_trunc": "2024-01-15T00:00:00",
            },
            {
                "utc_day": 31,
                "utc_hour": 0,
                "utc_trunc": "2024-03-31T00:00:00+00:00",
                "naive_day": 31,
                "naive_hour": 0,
                "naive_trunc": "2024-03-31T00:00:00",
            },
            {
                "utc_day": 15,
                "utc_hour": 0,
                "utc_trunc": "2024-06-15T00:00:00+00:00",
                "naive_day": 15,
                "naive_hour": 0,
                "naive_trunc": "2024-06-15T00:00:00",
            },
            {
                "utc_day": 27,
                "utc_hour": 1,
                "utc_trunc": "2024-10-27T00:00:00+00:00",
                "naive_day": 27,
                "naive_hour": 1,
                "naive_trunc": "2024-10-27T00:00:00",
            },
        ]


def test_derived_integer_ground_truth_and_precision_bypass_blocking() -> None:
    q_vals = [100_000_001, 100_000_001, 100_000_003]
    large_safe = 4_503_599_627_370_497  # 2^52 + 1 (within ±2^53)
    csv_text = "q,large_safe\n" + "\n".join(f"{q},{large_safe}" for q in q_vals) + "\n"

    with AnalyticalSession.from_csv(io.StringIO(csv_text)) as session:
        # Exact integer arithmetic and exact aggregates match exact Python integer ground truth.
        ev_exact = execute_validated_sql(
            session,
            """
            SELECT
                MIN(q * q) AS min_sq,
                MAX(q * q) AS max_sq,
                SUM(large_safe) AS sum_ls
            FROM dataset
            """,
        )
        assert ev_exact.result.rows == [
            {
                "min_sq": str(min(q * q for q in q_vals)),
                "max_sq": str(max(q * q for q in q_vals)),
                "sum_ls": str(large_safe * len(q_vals)),
            }
        ]

        # All confirmed audit derived-range bypasses must fail validation before DuckDB.
        for bypass_sql in (
            "SELECT AVG(q * q) FROM dataset",
            "SELECT MEDIAN(q * q) FROM dataset",
            "SELECT STDDEV_SAMP(q * q) FROM dataset",
            "SELECT AVG(large_safe + large_safe) FROM dataset",
            "SELECT AVG(9007199254740992 + 1) FROM dataset",
            "SELECT SUM(large_safe) / COUNT(*) FROM dataset",
            "SELECT FLOOR(q * q) FROM dataset",
            "SELECT CEIL(q * q) FROM dataset",
            "SELECT ROUND(q * q, 0) FROM dataset",
        ):
            with pytest.raises(SQLValidationError) as exc_info:
                execute_validated_sql(session, bypass_sql)
            assert exc_info.value.error_code == SQLValidationErrorCode.PRECISION_POLICY_VIOLATION


def test_limit_zero_exact_cap_and_v3_fingerprint_semantics() -> None:
    # 1. Zero-row dataset.
    with AnalyticalSession.from_csv(
        io.StringIO("a,b\n"), analytics_config=AnalyticsConfig(max_result_rows=3)
    ) as s0:
        ev0 = execute_validated_sql(s0, "SELECT a, b FROM dataset")
        assert ev0.result.returned_row_count == 0
        assert ev0.result.truncated is False
        assert ev0.result.total_matching_row_count == 0
        assert ev0.validation is not None
        assert ev0.validation.explicit_limit is None
        assert ev0.validation.effective_max_rows == 3

    # 2. Exact cap (3 rows, cap 3) vs one beyond cap (4 rows, cap 3) vs explicit LIMIT.
    with AnalyticalSession.from_csv(
        io.StringIO("a\n1\n2\n3\n"), analytics_config=AnalyticsConfig(max_result_rows=3)
    ) as s3:
        ev_eq = execute_validated_sql(s3, "SELECT a FROM dataset ORDER BY a")
        assert ev_eq.result.returned_row_count == 3
        assert ev_eq.result.truncated is False
        assert ev_eq.result.total_matching_row_count == 3

    csv4 = "a\n1\n2\n3\n4\n"
    with (
        AnalyticalSession.from_csv(
            io.StringIO(csv4), analytics_config=AnalyticsConfig(max_result_rows=2)
        ) as s_cap2,
        AnalyticalSession.from_csv(
            io.StringIO(csv4), analytics_config=AnalyticsConfig(max_result_rows=10)
        ) as s_cap10,
    ):
        ev_c2 = execute_validated_sql(s_cap2, "SELECT a FROM dataset ORDER BY a")
        ev_c10 = execute_validated_sql(s_cap10, "SELECT a FROM dataset ORDER BY a")
        assert ev_c2.result.truncated is True
        assert ev_c2.result.total_matching_row_count is None
        assert ev_c10.result.truncated is False
        assert ev_c10.result.total_matching_row_count == 4
        # Different effective_max_rows must produce distinct v3 query fingerprints.
        assert ev_c2.query_fingerprint != ev_c10.query_fingerprint

        # Explicit LIMIT metadata distinguishes user LIMIT from engine cap.
        ev_lim = execute_validated_sql(s_cap10, "SELECT a FROM dataset ORDER BY a LIMIT 2")
        assert ev_lim.validation is not None
        assert ev_lim.validation.explicit_limit == 2
        assert ev_lim.validation.effective_max_rows == 2
        assert ev_lim.result.truncated is False
        assert ev_lim.result.returned_row_count == 2
        assert ev_lim.result.total_matching_row_count == 2
        assert ev_lim.query_fingerprint != ev_c10.query_fingerprint

        # Comments must NOT affect canonical SQL or query fingerprints.
        ev_comment = execute_validated_sql(
            s_cap10,
            "/* lead comment */ SELECT a -- inline\n FROM dataset ORDER BY a LIMIT 2",
        )
        assert ev_comment.executed_query == ev_lim.executed_query
        assert ev_comment.query_fingerprint == ev_lim.query_fingerprint


def test_validated_sql_timeout_timer_cleanup_and_recovery() -> None:
    cfg = AnalyticsConfig(query_timeout_seconds=0.15)
    with AnalyticalSession.from_csv(io.StringIO(_sales_csv()), analytics_config=cfg) as session:
        threads_before = threading.active_count()
        with pytest.raises(QueryTimeoutError):
            session._execute_trusted_sql(
                "SELECT COUNT(*) AS cnt FROM range(100000000) a, range(100) b",
                operation_type="timeout_probe",
            )
        assert threading.active_count() <= threads_before

        # Validated SQL must execute cleanly immediately after a timeout.
        ev = execute_validated_sql(session, "SELECT COUNT(*) AS cnt FROM dataset")
        assert ev.result.rows == [{"cnt": 5}]
        assert threading.active_count() <= threads_before
