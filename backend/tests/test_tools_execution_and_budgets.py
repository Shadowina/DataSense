"""Tests for Phase 2.4.2 execution boundary, session ownership, budgets, and concurrency."""

from __future__ import annotations

import io
import threading
import time

import pytest

from datasense.analytics import (
    AggregationOp,
    AggregationSpec,
    AnalyticalSession,
    FilterOp,
    FilterSpec,
    OrderSpec,
    count_rows,
    filtered_descriptive_stats,
    grouped_aggregation,
    inspect_schema,
    pearson_correlation,
)
from datasense.tools import (
    AnalyticalToolContext,
    AnalyticalToolName,
    PerToolLimits,
    ToolConfigurationError,
    ToolErrorCode,
    ToolExecutionConfig,
    ToolSessionError,
    execute_analytical_tool,
    run_count_rows,
    run_filtered_descriptive_stats,
    run_grouped_aggregation,
    run_inspect_schema,
    run_pearson_correlation,
)

SAMPLE_CSV = (
    b"region,order_date,units,revenue,is_vip\n"
    b"North,2025-01-10,2,100.0,true\n"
    b"North,2025-01-20,4,200.0,false\n"
    b"South,2025-01-15,6,300.0,true\n"
    b"South,2025-01-25,8,400.0,false\n"
    b"East,2025-01-30,10,500.0,true\n"
)


class FakeClock:
    """Deterministic monotonic clock double for cooperative time-budget tests."""

    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> None:
        self.now += delta


def test_all_five_predefined_operations_match_ground_truth_and_preserve_session() -> None:
    with AnalyticalSession.from_csv(io.BytesIO(SAMPLE_CSV), source_name="sales.csv") as session:
        ctx = AnalyticalToolContext(session)

        # 1. inspect_schema
        res_schema = run_inspect_schema(ctx)
        direct_schema, _ = inspect_schema(session)
        assert res_schema.status == "ok"
        assert res_schema.evidence_id is not None
        assert ctx.has_evidence(res_schema.evidence_id)
        assert res_schema.payload["row_count"] == direct_schema.row_count == 5
        assert res_schema.payload["column_count"] == direct_schema.column_count == 5
        assert [c["name"] for c in res_schema.payload["columns"]] == [
            c.name for c in direct_schema.columns
        ]

        # 2. count_rows (with ISO date and bool filter)
        res_count = run_count_rows(
            ctx,
            arguments={
                "filters": [
                    {"column": "order_date", "op": "gte", "value": "2025-01-15"},
                    {"column": "is_vip", "op": "eq", "value": True},
                ]
            },
        )
        direct_count, _ = count_rows(
            session,
            filters=[
                FilterSpec(column="order_date", op=FilterOp.GTE, value="2025-01-15"),
                FilterSpec(column="is_vip", op=FilterOp.EQ, value=True),
            ],
        )
        assert res_count.status == "ok"
        assert res_count.payload["row_count"] == direct_count == 2

        # 3. grouped_aggregation
        res_group = run_grouped_aggregation(
            ctx,
            arguments={
                "group_by": ["region"],
                "aggregations": [
                    {"op": "sum", "column": "revenue", "alias": "total_revenue"},
                    {"op": "count", "alias": "n_orders"},
                ],
                "order_by": [{"column": "total_revenue", "direction": "desc"}],
                "limit": 10,
            },
        )
        direct_group = grouped_aggregation(
            session,
            group_by=["region"],
            aggregations=[
                AggregationSpec(op=AggregationOp.SUM, column="revenue", alias="total_revenue"),
                AggregationSpec(op=AggregationOp.COUNT, alias="n_orders"),
            ],
            order_by=[OrderSpec(column="total_revenue", direction="desc")],
            limit=10,
        )
        assert res_group.status == "ok"
        assert res_group.payload["rows"] == direct_group.result.rows
        assert res_group.payload["rows"][0] == {
            "region": "South",
            "total_revenue": 700.0,
            "n_orders": 2,
        }

        # 4. filtered_descriptive_stats
        res_stats = run_filtered_descriptive_stats(
            ctx,
            arguments={
                "column": "revenue",
                "filters": [{"column": "region", "op": "neq", "value": "East"}],
            },
        )
        direct_stats = filtered_descriptive_stats(
            session,
            column="revenue",
            filters=[FilterSpec(column="region", op=FilterOp.NEQ, value="East")],
        )
        assert res_stats.status == "ok"
        assert res_stats.operation_type == "filtered_descriptive_stats"
        assert res_stats.payload["filtered_row_count"] == direct_stats.filtered_row_count == 4
        assert res_stats.payload["mean"] == pytest.approx(direct_stats.mean)
        assert res_stats.payload["std"] == pytest.approx(direct_stats.std)
        assert res_stats.payload["min"] == direct_stats.min == 100.0
        assert res_stats.payload["max"] == direct_stats.max == 400.0

        # 5. pearson_correlation
        res_corr = run_pearson_correlation(
            ctx,
            arguments={"column_x": "units", "column_y": "revenue"},
        )
        direct_corr = pearson_correlation(session, column_x="units", column_y="revenue")
        assert res_corr.status == "ok"
        assert res_corr.payload["available"] is True
        assert res_corr.payload["valid_pair_count"] == direct_corr.valid_pair_count == 5
        assert res_corr.payload["pearson_r"] == pytest.approx(1.0)

        # Session remains application-owned and open; 5 evidence records retained.
        assert not session.is_closed
        counters = ctx.get_counters()
        assert counters.admitted_attempts == 5
        assert counters.successful_computations == 5
        assert counters.successful_responses == 5
        assert counters.evidence_record_count == 5
        assert not hasattr(ctx, "close")
        assert not hasattr(ctx, "execute_sql")
        assert not hasattr(ctx, "conn")


def test_session_ownership_closed_session_and_single_context_per_session() -> None:
    with AnalyticalSession.from_csv(io.BytesIO(SAMPLE_CSV), source_name="sales.csv") as session:
        # 1. Create context A and retain one authoritative evidence record.
        ctx_a = AnalyticalToolContext(session)
        assert not ctx_a.is_released
        res_a = run_inspect_schema(ctx_a)
        assert res_a.status == "ok" and res_a.evidence_id is not None

        # Accidental second live context on same session is rejected.
        with pytest.raises(ToolConfigurationError):
            AnalyticalToolContext(session)

        # 2. Release context A (must not close session; retained evidence remains readable).
        ctx_a.release()
        assert ctx_a.is_released
        assert not session.is_closed
        assert ctx_a.has_evidence(res_a.evidence_id)
        assert ctx_a.get_evidence(res_a.evidence_id) is not None

        # 3. Create context B using the same session.
        ctx_b = AnalyticalToolContext(session)
        assert not ctx_b.is_released

        # 4. Attempt execution through released context A -> rejected without executing.
        after_release = run_count_rows(ctx_a)
        assert after_release.status == "error"
        assert after_release.evidence_id is None
        assert after_release.error is not None
        assert after_release.error.error_code == ToolErrorCode.CONTEXT_RELEASED
        assert ctx_a.get_counters().released_context_rejections == 1
        assert ctx_a.get_counters().admitted_attempts == 1

        # 5. Release context A again (idempotent; must NOT unregister context B).
        ctx_a.release()
        assert ctx_a.is_released

        # 6. Confirm context B remains registered (creating context C fails) and usable.
        with pytest.raises(ToolConfigurationError):
            AnalyticalToolContext(session)
        res_b = run_inspect_schema(ctx_b)
        assert res_b.status == "ok" and res_b.evidence_id is not None

        # 7. Confirm session remains open.
        assert not session.is_closed

    # Closed session rejects new context binding and rejects calls on existing context.
    with pytest.raises(ToolSessionError):
        AnalyticalToolContext(session)

    closed_res = run_inspect_schema(ctx_b)
    assert closed_res.status == "error"
    assert closed_res.error is not None
    assert closed_res.error.error_code == ToolErrorCode.SESSION_CLOSED
    assert ctx_b.get_counters().closed_session_rejections == 1


def test_concurrent_release_waits_for_inflight_execution_and_blocks_overlap() -> None:
    """Concurrent release() cannot unregister a context while an operation holds its lock."""
    with AnalyticalSession.from_csv(io.BytesIO(SAMPLE_CSV), source_name="sales.csv") as session:
        ctx_a = AnalyticalToolContext(session)
        _, base_ev = count_rows(session)
        entered = threading.Event()
        allow_finish = threading.Event()
        release_done = threading.Event()
        op_finished = threading.Event()

        def _slow_op(_sess: AnalyticalSession) -> tuple[object, object]:
            entered.set()
            assert allow_finish.wait(timeout=5.0)
            return base_ev.model_copy(update={"evidence_id": "inflight-ev-1"}), (5, 0)

        def _ser(ev, aux, cfg):  # type: ignore[no-untyped-def]
            from datasense.tools.serializer import serialize_count_rows_result

            return serialize_count_rows_result(aux[0], filter_count=aux[1], evidence=ev, config=cfg)

        def _exec_worker() -> None:
            ctx_a._run_serialized_operation(
                tool_name=AnalyticalToolName.COUNT_ROWS,
                canonical_key="inflight-key",
                operation_fn=_slow_op,  # type: ignore[arg-type]
                serialize_fn=_ser,
            )
            op_finished.set()

        def _release_worker() -> None:
            assert entered.wait(timeout=5.0)
            ctx_a.release()
            release_done.set()

        t_exec = threading.Thread(target=_exec_worker)
        t_rel = threading.Thread(target=_release_worker)
        t_exec.start()
        t_rel.start()

        assert entered.wait(timeout=5.0)
        # While _slow_op holds ctx_a._lock, release() MUST wait (no overlapping ctx_b possible).
        assert not release_done.wait(timeout=0.05)
        with pytest.raises(ToolConfigurationError):
            AnalyticalToolContext(session)

        allow_finish.set()
        t_exec.join(timeout=5.0)
        t_rel.join(timeout=5.0)
        assert op_finished.is_set()
        assert release_done.is_set()
        assert ctx_a.is_released
        assert ctx_a.has_evidence("inflight-ev-1")

        # Now ctx_b can bind cleanly while ctx_a rejects new execution.
        ctx_b = AnalyticalToolContext(session)
        assert run_count_rows(ctx_a).error is not None
        assert run_count_rows(ctx_a).error.error_code == ToolErrorCode.CONTEXT_RELEASED  # type: ignore[union-attr]
        assert run_count_rows(ctx_b).status == "ok"


def test_unknown_tool_rejected_and_validated_sql_dispatched() -> None:
    with AnalyticalSession.from_csv(io.BytesIO(SAMPLE_CSV), source_name="sales.csv") as session:
        ctx = AnalyticalToolContext(session)

        r1 = execute_analytical_tool(ctx, "drop_database", {})
        assert r1.status == "error"
        assert r1.error is not None and r1.error.error_code == ToolErrorCode.UNKNOWN_TOOL

        r_unknown = execute_analytical_tool(ctx, "run_python", {"code": "1+1"})
        assert r_unknown.status == "error"
        assert (
            r_unknown.error is not None and r_unknown.error.error_code == ToolErrorCode.UNKNOWN_TOOL
        )

        # execute_validated_sql is dispatched through the deterministic core (Phase 2.4.4).
        r2 = execute_analytical_tool(
            ctx,
            AnalyticalToolName.EXECUTE_VALIDATED_SQL,
            {"sql": "SELECT COUNT(*) AS n FROM dataset"},
        )
        assert r2.status == "ok"
        assert r2.evidence_id is not None
        assert r2.payload["rows"] == [{"n": 5}]

        counters = ctx.get_counters()
        assert counters.unknown_tool_requests == 2
        assert counters.admitted_attempts == 1
        assert counters.admitted_attempts_by_tool["execute_validated_sql"] == 1


def test_budgets_duplicates_failed_attempts_time_limit_and_bounded_audit_log() -> None:
    clock = FakeClock(500.0)
    cfg = ToolExecutionConfig(
        max_total_tool_calls=5,
        per_tool_limits=PerToolLimits(
            inspect_schema=2,
            count_rows=3,
            grouped_aggregation=3,
            filtered_descriptive_stats=3,
            pearson_correlation=3,
            execute_validated_sql=3,
        ),
        max_identical_calls=2,
        max_tool_wall_clock_seconds=60.0,
        max_audit_records=5,
    )
    with AnalyticalSession.from_csv(io.BytesIO(SAMPLE_CSV), source_name="sales.csv") as session:
        ctx = AnalyticalToolContext(session, config=cfg, clock=clock)

        # Invalid arguments do NOT consume admitted budget.
        bad_arg = run_count_rows(ctx, arguments={"unexpected": 1})
        assert bad_arg.status == "error"
        assert bad_arg.error is not None
        assert bad_arg.error.error_code == ToolErrorCode.INVALID_TOOL_INPUT
        assert ctx.get_counters().admitted_attempts == 0
        assert ctx.get_counters().validation_failures == 1

        # 2 equivalent empty-filter calls succeed; 3rd hits duplicate limit.
        assert run_count_rows(ctx, arguments=None).status == "ok"
        assert run_count_rows(ctx, arguments={"filters": []}).status == "ok"
        dup = run_count_rows(ctx, arguments={"filters": None})
        assert dup.status == "error"
        assert dup.error is not None
        assert dup.error.error_code == ToolErrorCode.DUPLICATE_CALL_LIMIT
        assert ctx.get_counters().duplicate_rejections == 1
        assert ctx.get_counters().admitted_attempts == 2

        # Failed admitted analytical attempt (nonexistent column) DOES consume execution budget!
        failed_op = run_count_rows(
            ctx, arguments={"filters": [{"column": "nonexistent", "op": "eq", "value": "x"}]}
        )
        assert failed_op.status == "error"
        assert failed_op.error is not None
        assert failed_op.error.error_code == ToolErrorCode.UNSUPPORTED_OPERATION
        assert ctx.get_counters().admitted_attempts == 3
        assert ctx.get_counters().failed_admitted_attempts == 1
        assert ctx.get_counters().admitted_attempts_by_tool["count_rows"] == 3

        # 4th count_rows hits per-tool budget (limit=3) even though total budget is 5.
        per_tool = run_count_rows(
            ctx, arguments={"filters": [{"column": "region", "op": "eq", "value": "North"}]}
        )
        assert per_tool.status == "error"
        assert per_tool.error is not None
        assert per_tool.error.error_code == ToolErrorCode.PER_TOOL_BUDGET_EXCEEDED
        assert ctx.get_counters().per_tool_budget_rejections == 1

        # Advance clock to exactly 60.0s -> cooperative time budget rejects new admission.
        clock.advance(60.0)
        timed_out = run_inspect_schema(ctx)
        assert timed_out.status == "error"
        assert timed_out.error is not None
        assert timed_out.error.error_code == ToolErrorCode.TIME_BUDGET_EXCEEDED
        assert ctx.get_counters().time_budget_rejections == 1

        # Audit log remained strictly bounded to max_audit_records=5 and tracked drops.
        counters = ctx.get_counters()
        assert counters.audit_record_count == 5
        assert counters.audit_records_dropped >= 2
        assert len(ctx.get_audit_log()) == 5

    # Separate context verifying total budget exhaustion.
    with AnalyticalSession.from_csv(io.BytesIO(SAMPLE_CSV), source_name="sales.csv") as session2:
        ctx_total = AnalyticalToolContext(
            session2,
            config=ToolExecutionConfig(max_total_tool_calls=2, max_identical_calls=2),
        )
        assert run_inspect_schema(ctx_total).status == "ok"
        assert run_count_rows(ctx_total).status == "ok"
        over = run_pearson_correlation(
            ctx_total, arguments={"column_x": "units", "column_y": "revenue"}
        )
        assert over.status == "error"
        assert over.error is not None
        assert over.error.error_code == ToolErrorCode.BUDGET_EXCEEDED
        assert ctx_total.get_counters().total_budget_rejections == 1


def test_concurrent_budget_reservation_is_atomic_and_never_exceeds_limit() -> None:
    """Core synchronization test (distinct from Phase 2.4.3 real CrewAI worker-thread gate).

    Uses a mock operation behind the context's serialized execution lock to verify atomic
    budget/duplicate reservation across concurrent threads with deterministic barrier sync.
    """
    with AnalyticalSession.from_csv(io.BytesIO(SAMPLE_CSV), source_name="sales.csv") as session:
        cfg = ToolExecutionConfig(
            max_total_tool_calls=3,
            max_identical_calls=3,
            per_tool_limits=PerToolLimits(count_rows=3),
        )
        ctx = AnalyticalToolContext(session, config=cfg)
        n_threads = 8
        barrier = threading.Barrier(n_threads, timeout=5.0)
        in_flight = 0
        max_concurrent = 0
        probe_lock = threading.Lock()
        outcomes: list[str] = []

        # Obtain a valid EvidenceRecord from the session once to test pure lock/budget atomicity
        # without asserting cross-thread DuckDB driver safety (Phase 2.4.3 gate).
        _, base_evidence = count_rows(session)

        def _worker(idx: int) -> None:
            nonlocal in_flight, max_concurrent
            barrier.wait()

            def _op(_sess: AnalyticalSession) -> tuple[object, object]:
                nonlocal in_flight, max_concurrent
                with probe_lock:
                    in_flight += 1
                    max_concurrent = max(max_concurrent, in_flight)
                # Brief yield to expose any lock-free overlap.
                time.sleep(0.01)
                with probe_lock:
                    in_flight -= 1
                ev = base_evidence.model_copy(update={"evidence_id": f"ev-{idx}"})
                return ev, (5, 0)

            def _ser(ev, aux, c):  # type: ignore[no-untyped-def]
                from datasense.tools.serializer import serialize_count_rows_result

                return serialize_count_rows_result(
                    aux[0], filter_count=aux[1], evidence=ev, config=c
                )

            try:
                ctx._run_serialized_operation(
                    tool_name=AnalyticalToolName.COUNT_ROWS,
                    canonical_key=f"key-{idx}",
                    operation_fn=_op,  # type: ignore[arg-type]
                    serialize_fn=_ser,
                )
                with probe_lock:
                    outcomes.append("ok")
            except Exception as exc:
                with probe_lock:
                    outcomes.append(getattr(exc, "code", type(exc).__name__))

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive(), "Thread deadlocked during serialized execution."

        assert max_concurrent == 1
        assert outcomes.count("ok") == 3
        assert outcomes.count(ToolErrorCode.BUDGET_EXCEEDED.value) == n_threads - 3
        counters = ctx.get_counters()
        assert counters.admitted_attempts == 3
        assert counters.successful_responses == 3
        assert counters.total_budget_rejections == n_threads - 3
        assert counters.evidence_record_count == 3
