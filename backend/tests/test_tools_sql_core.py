"""Deterministic core tests for Phase 2.4.4 execute_validated_sql integration (zero CrewAI)."""

from __future__ import annotations

import concurrent.futures
import io
import json
import threading
from unittest.mock import patch

import pytest

from datasense.analytics import AnalyticalSession, AnalyticsConfig
from datasense.tools import (
    SQL_VALIDATION_TOOL_ERROR_CODES,
    UNTRUSTED_DATA_NOTICE,
    AnalyticalToolContext,
    AnalyticalToolName,
    ExecuteValidatedSQLInput,
    PerToolLimits,
    ToolErrorCode,
    ToolExecutionConfig,
    classify_analytical_exception,
    execute_analytical_tool,
    get_canonical_error_policy,
    run_count_rows,
    run_execute_validated_sql,
    run_inspect_schema,
)
from datasense.validation import (
    SQLValidationError,
    SQLValidationErrorCode,
    execute_validated_sql,
    validate_sql,
)

SECRET_SENTINEL = "SQL_SECRET_SENTINEL_741953_DO_NOT_LEAK"

SALES_CSV = (
    b"region,customer,order_date,units,revenue\n"
    b"North,O'Brien,2025-01-10,2,100.25\n"
    b"North,Alice,2025-01-20,4,200.50\n"
    b"South,Bob,2025-01-15,6,300.75\n"
    b"South,Cara,2025-02-05,8,400.00\n"
    b"East,,2025-02-10,10,500.50\n"
)

BIG_INT_CSV = (
    b"label,big_amount,note,event_date,event_ts\n"
    b"alpha,9007199254740995,caf\xc3\xa9_1,2025-01-01,2025-01-01T12:30:00Z\n"
    b"beta,9007199254740997,SELECT 1; DROP TABLE dataset,2025-01-02,2025-01-02T15:45:00Z\n"
    b"gamma,,normal_row,2025-01-03,\n"
)


def test_sql_core_approved_queries_ground_truth_and_evidence_contract() -> None:
    with AnalyticalSession.from_csv(io.BytesIO(SALES_CSV), source_name="sales.csv") as session:
        cfg = ToolExecutionConfig(
            max_total_tool_calls=12,
            per_tool_limits=PerToolLimits(execute_validated_sql=8),
        )
        ctx = AnalyticalToolContext(session, config=cfg)

        queries = [
            "SELECT region, units FROM dataset WHERE units >= 6 ORDER BY units ASC LIMIT 2",
            (
                "SELECT region, COUNT(*) AS n, ROUND(SUM(revenue), 2) AS total_rev "
                "FROM dataset GROUP BY region HAVING SUM(revenue) > 300 "
                "ORDER BY total_rev DESC LIMIT 5"
            ),
            (
                "SELECT LOWER(COALESCE(customer, 'missing')) AS cname, "
                "CASE WHEN units >= 6 THEN 'high' ELSE 'low' END AS tier, "
                "EXTRACT(MONTH FROM order_date) AS m "
                "FROM dataset ORDER BY units ASC"
            ),
        ]

        for sql in queries:
            res = run_execute_validated_sql(ctx, arguments={"sql": sql})
            direct = execute_validated_sql(session, sql)
            assert res.status == "ok"
            assert res.tool == "execute_validated_sql"
            assert res.operation_type == "validated_sql"
            assert res.evidence_id is not None
            assert res.dataset_fingerprint == direct.dataset_fingerprint
            assert res.query_fingerprint == direct.query_fingerprint
            assert res.payload["rows"] == direct.result.rows
            assert res.payload["executed_sql"] == direct.executed_query
            assert res.payload["explicit_limit"] == (
                direct.validation.explicit_limit if direct.validation else None
            )
            assert res.payload["data_notice"] == UNTRUSTED_DATA_NOTICE
            assert res.payload["result_truncated"] is False
            assert res.payload["preview_truncated"] is False

            stored = ctx.get_evidence(res.evidence_id)
            assert stored is not None
            assert stored.operation_type == "validated_sql"
            assert stored.executed_query == direct.executed_query
            assert stored.query_fingerprint == direct.query_fingerprint
            assert stored.validation is not None
            assert stored.result.rows == direct.result.rows

        assert not session.is_closed
        c = ctx.get_counters()
        assert c.admitted_attempts == 3
        assert c.successful_responses == 3
        assert c.evidence_record_count == 3


def test_sql_core_all_15_error_codes_sanitization_and_zero_duckdb_execution() -> None:
    # 1. Verify all 15 SQLValidationErrorCode values map 1-to-1 with sanitized fixed messages.
    assert len(SQLValidationErrorCode) == 15
    assert len(SQL_VALIDATION_TOOL_ERROR_CODES) == 15
    non_retryable_codes = {
        ToolErrorCode.MULTIPLE_STATEMENTS,
        ToolErrorCode.UNSUPPORTED_STATEMENT,
        ToolErrorCode.UNAUTHORIZED_TABLE,
    }
    for sql_code in SQLValidationErrorCode:
        exc = SQLValidationError(
            sql_code,
            f"Raw internal detail containing {SECRET_SENTINEL}",
            details={"secret": SECRET_SENTINEL},
        )
        mapped = classify_analytical_exception(exc)
        assert mapped.value == sql_code.value
        assert mapped in SQL_VALIDATION_TOOL_ERROR_CODES
        msg, retryable = get_canonical_error_policy(mapped)
        assert SECRET_SENTINEL not in msg
        assert retryable is (mapped not in non_retryable_codes)

    # Corrupt/unknown error_code attribute falls back safely to SQL_VALIDATION_ERROR.
    corrupt_exc = SQLValidationError(SQLValidationErrorCode.EMPTY_SQL, SECRET_SENTINEL)
    corrupt_exc.error_code = "CORRUPT_CODE"  # type: ignore[assignment]
    assert classify_analytical_exception(corrupt_exc) == ToolErrorCode.SQL_VALIDATION_ERROR

    # 2. Verify representative prohibited SQL categories NEVER invoke DuckDB _execute_trusted_sql.
    rejected_cases: list[tuple[str, ToolErrorCode]] = [
        ("SELECT 1; SELECT 2", ToolErrorCode.MULTIPLE_STATEMENTS),
        (
            "SELECT COUNT(*) FROM dataset; -- comment\nDROP TABLE dataset",
            ToolErrorCode.MULTIPLE_STATEMENTS,
        ),
        (
            "INSERT INTO dataset VALUES ('X', 'Y', '2025-01-01', 1, 1.0)",
            ToolErrorCode.UNSUPPORTED_STATEMENT,
        ),
        ("UPDATE dataset SET units = 99", ToolErrorCode.UNSUPPORTED_STATEMENT),
        ("DELETE FROM dataset", ToolErrorCode.UNSUPPORTED_STATEMENT),
        ("CREATE TABLE evil (a INT)", ToolErrorCode.UNSUPPORTED_STATEMENT),
        ("ALTER TABLE dataset ADD COLUMN x INT", ToolErrorCode.UNSUPPORTED_STATEMENT),
        ("DROP TABLE dataset", ToolErrorCode.UNSUPPORTED_STATEMENT),
        ("COPY dataset TO 'out.csv'", ToolErrorCode.UNSUPPORTED_STATEMENT),
        ("ATTACH 'other.db' AS other", ToolErrorCode.UNSUPPORTED_STATEMENT),
        ("DETACH other", ToolErrorCode.UNSUPPORTED_STATEMENT),
        ("INSTALL httpfs", ToolErrorCode.UNSUPPORTED_STATEMENT),
        ("LOAD httpfs", ToolErrorCode.UNSUPPORTED_STATEMENT),
        ("PRAGMA version", ToolErrorCode.UNSUPPORTED_STATEMENT),
        ("SET memory_limit = '10GB'", ToolErrorCode.UNSUPPORTED_STATEMENT),
        ("SELECT * FROM read_csv('secret.csv')", ToolErrorCode.UNSUPPORTED_FUNCTION),
        ("SELECT * FROM duckdb_tables()", ToolErrorCode.UNSUPPORTED_FUNCTION),
        ("SELECT * FROM information_schema.tables", ToolErrorCode.UNAUTHORIZED_TABLE),
        ("SELECT * FROM other_table", ToolErrorCode.UNAUTHORIZED_TABLE),
        (
            "SELECT a.region FROM dataset a JOIN dataset b ON a.region = b.region",
            ToolErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
        ),
        (
            "WITH c AS (SELECT * FROM dataset) SELECT * FROM c",
            ToolErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
        ),
        ("SELECT * FROM (SELECT * FROM dataset)", ToolErrorCode.UNSUPPORTED_SQL_CONSTRUCT),
        (
            "SELECT region FROM dataset UNION SELECT region FROM dataset",
            ToolErrorCode.UNSUPPORTED_STATEMENT,
        ),
        (
            "SELECT region, ROW_NUMBER() OVER () AS rn FROM dataset",
            ToolErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
        ),
        ("SELECT CAST(units AS VARCHAR) FROM dataset", ToolErrorCode.UNSUPPORTED_FUNCTION),
        ("SELECT units::VARCHAR FROM dataset", ToolErrorCode.UNSUPPORTED_FUNCTION),
        ("SELECT region FROM dataset LIMIT 5 OFFSET 1", ToolErrorCode.UNSUPPORTED_SQL_CONSTRUCT),
        ("SELECT RANDOM() FROM dataset", ToolErrorCode.UNSUPPORTED_FUNCTION),
        ("SELECT missing_column FROM dataset", ToolErrorCode.UNAUTHORIZED_COLUMN),
        ("SELECT region FROM dataset LIMIT 5000", ToolErrorCode.SQL_LIMIT_EXCEEDED),
        ("SELECT units + 'text' FROM dataset", ToolErrorCode.TYPE_MISMATCH),
        ("SELECT region, region FROM dataset", ToolErrorCode.ALIAS_COLLISION),
        ("SELECT FROM WHERE", ToolErrorCode.SQL_PARSE_ERROR),
        (
            "SELECT " + " + ".join(["1"] * 120) + " AS s FROM dataset",
            ToolErrorCode.COMPLEXITY_LIMIT_EXCEEDED,
        ),
    ]

    with AnalyticalSession.from_csv(io.BytesIO(SALES_CSV), source_name="sales.csv") as session:
        duckdb_calls = 0
        orig_exec = session._execute_trusted_sql

        def _counting_exec(*args: object, **kwargs: object) -> object:
            nonlocal duckdb_calls
            duckdb_calls += 1
            return orig_exec(*args, **kwargs)  # type: ignore[arg-type]

        session._execute_trusted_sql = _counting_exec  # type: ignore[method-assign]

        # Run in chunks within max_total_tool_calls=30 so every rejected query is verified.
        for chunk_start in range(0, len(rejected_cases), 25):
            chunk = rejected_cases[chunk_start : chunk_start + 25]
            cfg = ToolExecutionConfig(
                max_total_tool_calls=30,
                per_tool_limits=PerToolLimits(execute_validated_sql=30),
                max_audit_records=50,
            )
            ctx = AnalyticalToolContext(session, config=cfg)
            for bad_sql, expected_code in chunk:
                res = run_execute_validated_sql(ctx, arguments={"sql": bad_sql})
                assert res.status == "error", f"Expected rejection for: {bad_sql}"
                assert res.evidence_id is None
                assert res.error is not None
                assert res.error.error_code == expected_code, (
                    f"SQL={bad_sql!r} got={res.error.error_code} expected={expected_code}"
                )
            c = ctx.get_counters()
            assert c.admitted_attempts == len(chunk)
            assert c.failed_admitted_attempts == len(chunk)
            assert c.evidence_record_count == 0
            ctx.release()

        assert duckdb_calls == 0


def test_sql_core_canonicalization_and_duplicate_protection() -> None:
    with AnalyticalSession.from_csv(io.BytesIO(SALES_CSV), source_name="sales.csv") as session:
        cfg = ToolExecutionConfig(
            max_total_tool_calls=20,
            max_identical_calls=2,
            per_tool_limits=PerToolLimits(execute_validated_sql=20),
        )
        ctx = AnalyticalToolContext(session, config=cfg)

        # 1. Formatting & comment variants canonicalize identically -> 3rd hits DUPLICATE_CALL_LIMIT
        r1 = run_execute_validated_sql(ctx, arguments={"sql": "SELECT COUNT(*) AS n FROM dataset"})
        r2 = run_execute_validated_sql(
            ctx, arguments={"sql": "select   count(*)  as n  from  dataset -- benign comment"}
        )
        r3 = run_execute_validated_sql(
            ctx, arguments={"sql": '/* block */ SELECT\n  COUNT(*) AS n\nFROM "dataset"'}
        )
        assert r1.status == "ok" and r2.status == "ok"
        assert r3.status == "error" and r3.error is not None
        assert r3.error.error_code == ToolErrorCode.DUPLICATE_CALL_LIMIT

        # 2. Meaningfully distinct literals MUST NOT collide (whitespace, case, escaped quote, num)
        distinct_queries = [
            "SELECT COUNT(*) AS n FROM dataset WHERE region = 'North'",
            "SELECT COUNT(*) AS n FROM dataset WHERE region = 'North '",
            "SELECT COUNT(*) AS n FROM dataset WHERE region = 'north'",
            "SELECT COUNT(*) AS n FROM dataset WHERE customer = 'O''Brien'",
            "SELECT COUNT(*) AS n FROM dataset WHERE customer = 'O''brien'",
            "SELECT COUNT(*) AS n FROM dataset WHERE units = 2",
            "SELECT COUNT(*) AS n FROM dataset WHERE units = 2.0",
            "SELECT COUNT(*) AS n FROM dataset WHERE customer = 'SELECT 1; DROP TABLE dataset'",
        ]
        for sql in distinct_queries:
            ok = run_execute_validated_sql(ctx, arguments={"sql": sql})
            assert ok.status == "ok", f"Unexpected failure for distinct literal SQL: {sql}"

        # 3. Identical rejected SQL consumes budget twice, then hits DUPLICATE_CALL_LIMIT on 3rd
        bad1 = run_execute_validated_sql(ctx, arguments={"sql": "DROP TABLE dataset"})
        bad2 = run_execute_validated_sql(ctx, arguments={"sql": "DROP TABLE dataset"})
        bad3 = run_execute_validated_sql(ctx, arguments={"sql": "DROP TABLE dataset"})
        assert (
            bad1.error is not None and bad1.error.error_code == ToolErrorCode.UNSUPPORTED_STATEMENT
        )
        assert (
            bad2.error is not None and bad2.error.error_code == ToolErrorCode.UNSUPPORTED_STATEMENT
        )
        assert (
            bad3.error is not None and bad3.error.error_code == ToolErrorCode.DUPLICATE_CALL_LIMIT
        )

        c = ctx.get_counters()
        assert c.duplicate_rejections == 2
        assert c.admitted_attempts == 2 + len(distinct_queries) + 2
        assert c.failed_admitted_attempts == 2
        assert c.successful_responses == 2 + len(distinct_queries)


def test_sql_core_invalid_inputs_forged_query_precision_truncation_and_limits() -> None:
    with AnalyticalSession.from_csv(
        io.BytesIO(BIG_INT_CSV),
        source_name="bigint.csv",
        analytics_config=AnalyticsConfig(max_result_rows=2),
    ) as session:
        cfg = ToolExecutionConfig(
            max_total_tool_calls=15,
            per_tool_limits=PerToolLimits(execute_validated_sql=15),
            max_llm_rows=1,
            max_llm_cell_chars=16,
            max_llm_payload_bytes=16_384,
            max_evidence_records=3,
        )
        ctx = AnalyticalToolContext(session, config=cfg)

        # 1. Invalid tool inputs (pre-admission -> 0 admitted attempts, 0 secret leaks)
        forged_vq = validate_sql("SELECT COUNT(*) AS n FROM dataset", session.schema)
        bypass_sql = ExecuteValidatedSQLInput.model_construct(sql="")
        attr_sql = ExecuteValidatedSQLInput(sql="SELECT COUNT(*) AS n FROM dataset")
        object.__setattr__(attr_sql, "injected", SECRET_SENTINEL)

        bad_inputs: list[object] = [
            {},
            {"sql": ""},
            {"sql": "   \t\n  "},
            {"sql": "SELECT 1" + (" " * 4000)},
            {"sql": "SELECT 1\x00FROM dataset"},
            {"sql": 123},
            {"sql": None},
            {"sql": "SELECT COUNT(*) FROM dataset", "session": "override", SECRET_SENTINEL: 1},
            {"sql": "SELECT COUNT(*) FROM dataset", "validation_config": {"max_query_limit": 9999}},
            forged_vq,
            bypass_sql,
            attr_sql,
        ]
        for bad in bad_inputs:
            res = execute_analytical_tool(ctx, AnalyticalToolName.EXECUTE_VALIDATED_SQL, bad)  # type: ignore[arg-type]
            assert res.status == "error"
            assert res.error is not None
            assert res.error.error_code == ToolErrorCode.INVALID_TOOL_INPUT
            assert SECRET_SENTINEL not in res.serialized_json
            assert SECRET_SENTINEL not in repr(res)
        assert ctx.get_counters().admitted_attempts == 0
        assert ctx.get_counters().validation_failures == len(bad_inputs)

        # 2. ±2^53 precision safeguard enforced via PRECISION_POLICY_VIOLATION
        prec_err = run_execute_validated_sql(
            ctx, arguments={"sql": "SELECT AVG(big_amount) AS avg_amt FROM dataset"}
        )
        assert prec_err.status == "error" and prec_err.error is not None
        assert prec_err.error.error_code == ToolErrorCode.PRECISION_POLICY_VIOLATION

        # 3. Exact large int (> 2^53), temporal ISO, Unicode, nulls, engine vs preview truncation,
        #    and cell clipping (exact_int_string NEVER clipped even though max_llm_cell_chars=16!)
        res_exact = run_execute_validated_sql(
            ctx,
            arguments={
                "sql": (
                    "SELECT label, big_amount, note, event_date, event_ts "
                    "FROM dataset ORDER BY label ASC"
                )
            },
        )
        assert res_exact.status == "ok" and res_exact.evidence_id is not None
        # Dataset has 3 rows, engine max_result_rows=2 -> result_truncated=True,
        # max_llm_rows=1 -> preview_truncated=True, note length <= 16 on row 0 ('café_1')
        assert res_exact.payload["result_truncated"] is True
        assert res_exact.payload["preview_truncated"] is True
        assert res_exact.payload["returned_row_count"] == 2
        assert res_exact.payload["preview_row_count"] == 1
        row0 = res_exact.payload["rows"][0]
        assert row0["big_amount"] == "9007199254740995"
        assert row0["note"] == "café_1"
        assert row0["event_date"] == "2025-01-01"
        assert row0["event_ts"] == "2025-01-01T12:30:00+00:00"
        col_reps = {c["name"]: c["json_representation"] for c in res_exact.payload["columns"]}
        assert col_reps["big_amount"] == "exact_int_string"

        # 4. Row with SQL-like literal ('SELECT 1; DROP TABLE dataset') is preserved as data and
        #    clipped at max_llm_cell_chars=16 (cell_values_truncated=True) while big_amount is exact
        res_clip = run_execute_validated_sql(
            ctx,
            arguments={"sql": "SELECT big_amount, note FROM dataset WHERE label = 'beta' LIMIT 1"},
        )
        assert res_clip.status == "ok" and res_clip.evidence_id is not None
        assert res_clip.payload["result_truncated"] is False
        assert res_clip.payload["preview_truncated"] is False
        assert res_clip.payload["cell_values_truncated"] is True
        assert res_clip.payload["rows"][0]["big_amount"] == "9007199254740997"
        assert len(res_clip.payload["rows"][0]["note"]) == 16
        assert res_clip.payload["explicit_limit"] == 1
        # Full authoritative store keeps unclipped note!
        stored_clip = ctx.get_evidence(res_clip.evidence_id)
        assert stored_clip is not None
        assert stored_clip.result.rows[0]["note"] == "SELECT 1; DROP TABLE dataset"

        # 5. Evidence store record limit (max_evidence_records=3): 3rd succeeds, 4th fails cleanly
        res_3 = run_execute_validated_sql(
            ctx, arguments={"sql": "SELECT COUNT(*) AS n FROM dataset WHERE label = 'gamma'"}
        )
        assert res_3.status == "ok"
        res_4 = run_execute_validated_sql(
            ctx, arguments={"sql": "SELECT COUNT(*) AS n FROM dataset WHERE label = 'alpha'"}
        )
        assert res_4.status == "error" and res_4.evidence_id is None
        assert res_4.error is not None
        assert res_4.error.error_code == ToolErrorCode.EVIDENCE_STORE_LIMIT_EXCEEDED
        assert ctx.get_counters().evidence_record_count == 3

        # 6. Process-control KeyboardInterrupt propagates untouched with counter conservation
        with (
            patch(
                "datasense.tools.executors.execute_validated_sql",
                side_effect=KeyboardInterrupt(),
            ),
            pytest.raises(KeyboardInterrupt),
        ):
            run_execute_validated_sql(
                ctx, arguments={"sql": "SELECT COUNT(*) AS n FROM dataset WHERE label = 'beta'"}
            )
        c_final = ctx.get_counters()
        assert (
            c_final.successful_responses
            + c_final.failed_admitted_attempts
            + c_final.interrupted_admitted_attempts
            == c_final.admitted_attempts
        )

        # 7. Released context rejects SQL execution while keeping retained evidence intact
        ctx.release()
        rel = run_execute_validated_sql(ctx, arguments={"sql": "SELECT COUNT(*) FROM dataset"})
        assert rel.status == "error" and rel.error is not None
        assert rel.error.error_code == ToolErrorCode.CONTEXT_RELEASED
        assert len(ctx.list_evidence()) == 3


def test_sql_core_shared_budgets_and_concurrent_mixed_tools() -> None:
    with AnalyticalSession.from_csv(io.BytesIO(SALES_CSV), source_name="mix.csv") as session:
        cfg = ToolExecutionConfig(
            max_total_tool_calls=4,
            per_tool_limits=PerToolLimits(execute_validated_sql=2, count_rows=4),
        )
        ctx = AnalyticalToolContext(session, config=cfg)

        barrier = threading.Barrier(3, timeout=10.0)
        in_flight = 0
        max_in_flight = 0
        lock = threading.Lock()
        orig_exec = session._execute_trusted_sql

        def _track_sql(*args: object, **kwargs: object) -> object:
            nonlocal in_flight, max_in_flight
            with lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            try:
                return orig_exec(*args, **kwargs)  # type: ignore[arg-type]
            finally:
                with lock:
                    in_flight -= 1

        session._execute_trusted_sql = _track_sql  # type: ignore[method-assign]

        def _worker(kind: str) -> str:
            barrier.wait()
            if kind == "sql1":
                r = run_execute_validated_sql(
                    ctx, arguments={"sql": "SELECT SUM(units) AS u FROM dataset"}
                )
            elif kind == "sql2":
                r = run_execute_validated_sql(
                    ctx, arguments={"sql": "SELECT MAX(revenue) AS m FROM dataset"}
                )
            else:
                r = run_count_rows(
                    ctx, arguments={"filters": [{"column": "region", "op": "eq", "value": "North"}]}
                )
            return r.status

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(_worker, k) for k in ("sql1", "sql2", "count")]
            statuses = [f.result(timeout=15.0) for f in futs]

        assert statuses == ["ok", "ok", "ok"]
        assert max_in_flight == 1

        # 3rd SQL call hits per_tool_limits.execute_validated_sql=2 even with total budget left.
        per_tool_err = run_execute_validated_sql(
            ctx, arguments={"sql": "SELECT MIN(units) AS m FROM dataset"}
        )
        assert per_tool_err.status == "error" and per_tool_err.error is not None
        assert per_tool_err.error.error_code == ToolErrorCode.PER_TOOL_BUDGET_EXCEEDED

        # 4th total call via inspect_schema succeeds, exhausting shared total budget=4
        ok4 = run_inspect_schema(ctx)
        assert ok4.status == "ok"

        # 5th call hits shared BUDGET_EXCEEDED
        total_err = run_count_rows(ctx)
        assert total_err.status == "error" and total_err.error is not None
        assert total_err.error.error_code == ToolErrorCode.BUDGET_EXCEEDED
        assert json.loads(total_err.serialized_json)["error_code"] == "BUDGET_EXCEEDED"


def test_sql_canonicalization_exceptions_clock_expiry_and_duplicate_preprocessing() -> None:
    """Verify canonical-key exception boundaries, mid-canonicalization expiry, and dup parsing."""

    class _FakeClock:
        def __init__(self, initial: float = 100.0) -> None:
            self.now = initial

        def __call__(self) -> float:
            return self.now

        def advance(self, delta: float) -> None:
            self.now += delta

    # 1. Canonicalization exception boundaries: unexpected Exception(SECRET), KeyboardInterrupt,
    #    SystemExit (pre-admission, distinct from failed admitted attempts) + continued usability.
    with AnalyticalSession.from_csv(io.BytesIO(SALES_CSV), source_name="canon_exc.csv") as session:
        duckdb_calls = 0
        orig_exec = session._execute_trusted_sql

        def _counting_exec(*args: object, **kwargs: object) -> object:
            nonlocal duckdb_calls
            duckdb_calls += 1
            return orig_exec(*args, **kwargs)  # type: ignore[arg-type]

        session._execute_trusted_sql = _counting_exec  # type: ignore[method-assign]
        ctx = AnalyticalToolContext(session)

        # 1a. Unexpected RuntimeError(SECRET) inside validate_sql during canonicalization
        with patch(
            "datasense.tools.executors.validate_sql",
            side_effect=RuntimeError(f"parser crash: {SECRET_SENTINEL}"),
        ):
            err_val = run_execute_validated_sql(
                ctx, arguments={"sql": "SELECT COUNT(*) AS n FROM dataset"}
            )
        assert err_val.status == "error" and err_val.evidence_id is None
        assert err_val.error is not None
        assert err_val.error.error_code == ToolErrorCode.INTERNAL_TOOL_ERROR
        assert SECRET_SENTINEL not in err_val.serialized_json
        assert SECRET_SENTINEL not in repr(err_val)

        # 1b. Unexpected RuntimeError(SECRET) inside build_canonical_sql_request_key
        with patch(
            "datasense.tools.executors.build_canonical_sql_request_key",
            side_effect=RuntimeError(f"key crash: {SECRET_SENTINEL}"),
        ):
            err_key = run_execute_validated_sql(
                ctx, arguments={"sql": "SELECT COUNT(*) AS n FROM dataset"}
            )
        assert err_key.status == "error" and err_key.evidence_id is None
        assert err_key.error is not None
        assert err_key.error.error_code == ToolErrorCode.INTERNAL_TOOL_ERROR
        assert SECRET_SENTINEL not in err_key.serialized_json
        assert SECRET_SENTINEL not in repr(err_key)

        # 1c. Process-control exceptions (KeyboardInterrupt, SystemExit) propagate untouched
        for ctrl_exc in (KeyboardInterrupt, SystemExit):
            with (
                patch("datasense.tools.executors.validate_sql", side_effect=ctrl_exc()),
                pytest.raises(ctrl_exc),
            ):
                run_execute_validated_sql(
                    ctx, arguments={"sql": "SELECT COUNT(*) AS n FROM dataset"}
                )

        # None of those pre-admission canonicalization failures consumed admitted budget or ran SQL.
        c_pre = ctx.get_counters()
        assert duckdb_calls == 0
        assert c_pre.validated_requests_received == 4
        assert c_pre.admitted_attempts == 0
        assert c_pre.failed_admitted_attempts == 0
        assert c_pre.interrupted_admitted_attempts == 0
        assert c_pre.evidence_record_count == 0

        # Lock was released cleanly and context remains fully usable for valid SQL afterward.
        ok_after = run_execute_validated_sql(
            ctx, arguments={"sql": "SELECT COUNT(*) AS n FROM dataset"}
        )
        assert ok_after.status == "ok" and ok_after.evidence_id is not None
        assert duckdb_calls == 1
        assert ctx.get_counters().admitted_attempts == 1
        assert ctx.get_counters().successful_responses == 1
        ctx.release()

        # 2. Cooperative elapsed-time budget expiring DURING canonical-key computation
        clock = _FakeClock(500.0)
        cfg_time = ToolExecutionConfig(max_tool_wall_clock_seconds=10.0)
        ctx_time = AnalyticalToolContext(session, config=cfg_time, clock=clock)
        duckdb_before_time = duckdb_calls

        def _slow_validate_sql(*args: object, **kwargs: object) -> object:
            clock.advance(12.0)  # Crosses 10.0s cooperative budget during canonicalization
            return validate_sql(*args, **kwargs)  # type: ignore[arg-type]

        with patch("datasense.tools.executors.validate_sql", side_effect=_slow_validate_sql):
            expired_res = run_execute_validated_sql(
                ctx_time, arguments={"sql": "SELECT COUNT(*) AS n FROM dataset"}
            )
        assert expired_res.status == "error" and expired_res.evidence_id is None
        assert expired_res.error is not None
        assert expired_res.error.error_code == ToolErrorCode.TIME_BUDGET_EXCEEDED
        assert duckdb_calls == duckdb_before_time
        c_time = ctx_time.get_counters()
        assert c_time.admitted_attempts == 0
        assert c_time.time_budget_rejections == 1
        assert c_time.evidence_record_count == 0
        assert ctx_time.get_audit_log()[-1].outcome == "rejected_time_budget"
        ctx_time.release()

        # 3. Duplicate-rejected SQL preprocessing: validate_sql runs, DuckDB never runs,
        #    admitted total/per-tool budgets are NOT consumed, duplicate_rejections increments.
        cfg_dup = ToolExecutionConfig(
            max_total_tool_calls=6,
            max_identical_calls=2,
            per_tool_limits=PerToolLimits(execute_validated_sql=4),
        )
        ctx_dup = AnalyticalToolContext(session, config=cfg_dup)
        validate_calls = 0

        def _counting_validate(*args: object, **kwargs: object) -> object:
            nonlocal validate_calls
            validate_calls += 1
            return validate_sql(*args, **kwargs)  # type: ignore[arg-type]

        duckdb_before_dup = duckdb_calls
        with patch("datasense.tools.executors.validate_sql", side_effect=_counting_validate):
            d1 = run_execute_validated_sql(
                ctx_dup, arguments={"sql": "SELECT COUNT(*) AS n FROM dataset"}
            )
            d2 = run_execute_validated_sql(
                ctx_dup, arguments={"sql": "select count(*) as n from dataset"}
            )
            d3 = run_execute_validated_sql(
                ctx_dup, arguments={"sql": "SELECT   COUNT(*) AS n FROM dataset -- dup1"}
            )
            d4 = run_execute_validated_sql(
                ctx_dup, arguments={"sql": 'SELECT COUNT(*) AS n FROM "dataset" -- dup2'}
            )
        assert d1.status == "ok" and d2.status == "ok"
        assert d3.status == "error" and d3.error is not None
        assert d3.error.error_code == ToolErrorCode.DUPLICATE_CALL_LIMIT
        assert d4.status == "error" and d4.error is not None
        assert d4.error.error_code == ToolErrorCode.DUPLICATE_CALL_LIMIT
        # validate_sql ran during canonicalization for all 4 calls (including 2 duplicate rejects),
        # while DuckDB ran ONLY for the 2 admitted calls.
        assert validate_calls == 4
        assert duckdb_calls == duckdb_before_dup + 2
        c_dup = ctx_dup.get_counters()
        assert c_dup.validated_requests_received == 4
        assert c_dup.admitted_attempts == 2
        assert c_dup.admitted_attempts_by_tool["execute_validated_sql"] == 2
        assert c_dup.duplicate_rejections == 2
        assert c_dup.evidence_record_count == 2
        assert [a.outcome for a in ctx_dup.get_audit_log()[-2:]] == [
            "rejected_duplicate",
            "rejected_duplicate",
        ]
        ctx_dup.release()
