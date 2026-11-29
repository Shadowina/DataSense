"""Tests for Phase 2.4.2 evidence store and bounded precision-preserving serializer."""

from __future__ import annotations

import io
import json
from unittest.mock import patch

import pytest

from datasense.analytics import AnalyticalSession, EvidenceRecord, QueryResult, count_rows
from datasense.tools import (
    AnalyticalToolContext,
    AnalyticalToolName,
    ToolErrorCode,
    ToolErrorResult,
    ToolExecutionConfig,
    ToolPayloadLimitError,
    run_count_rows,
    run_filtered_descriptive_stats,
    run_grouped_aggregation,
    run_inspect_schema,
    serialize_error_envelope,
    serialize_tabular_evidence_result,
    utf8_byte_length,
)

LARGE_INT_CSV = (
    b"grp,event_date,big_amount,note\n"
    b"A,2025-01-10,9007199254740993,short\n"
    b"B,2025-01-20,9007199254740999," + ("x" * 400).encode("utf-8") + b"\n"
    b'C,,-9007199254740995,\xc3\xa9\xf0\x9f\x9a\x80"quotes\\slash\n'
)


def test_evidence_defensive_snapshots_identity_duplicate_and_no_eviction() -> None:
    csv_a = b"region,rev\nNorth,10.0\nSouth,20.0\n"
    csv_b = b"region,rev\nNorth,99.0\nSouth,20.0\n"

    with (
        AnalyticalSession.from_csv(io.BytesIO(csv_a), source_name="a.csv") as sess_a,
        AnalyticalSession.from_csv(io.BytesIO(csv_b), source_name="b.csv") as sess_b,
    ):
        ctx = AnalyticalToolContext(sess_a)
        res = run_count_rows(ctx)
        assert res.status == "ok" and res.evidence_id is not None

        # Defensive snapshot isolation: mutating returned EvidenceRecord must not alter store.
        snap1 = ctx.get_evidence(res.evidence_id)
        assert snap1 is not None
        snap1.warnings.append("MUTATED_BY_CALLER")
        snap1.result.rows[0]["row_count"] = -999
        snap2 = ctx.get_evidence(res.evidence_id)
        assert snap2 is not None
        assert "MUTATED_BY_CALLER" not in snap2.warnings
        assert snap2.result.rows[0]["row_count"] == 2

        # list_evidence also returns defensive snapshots.
        listed = ctx.list_evidence()
        assert len(listed) == 1
        listed[0].warnings.append("MUTATED_LIST")
        assert "MUTATED_LIST" not in ctx.list_evidence()[0].warnings

        # Public retain_evidence() is intentionally absent; retention is internal-only.
        assert not hasattr(ctx, "retain_evidence")

        # Cross-dataset evidence from another session is rejected via execution boundary.
        _, foreign_ev = count_rows(sess_b)
        with patch("datasense.tools.executors.count_rows", return_value=(2, foreign_ev)):
            res_foreign = run_count_rows(
                ctx, arguments={"filters": [{"column": "region", "op": "eq", "value": "North"}]}
            )
        assert res_foreign.status == "error"
        assert res_foreign.evidence_id is None
        assert res_foreign.error is not None
        assert res_foreign.error.error_code == ToolErrorCode.EVIDENCE_INTEGRITY_ERROR

        # Duplicate evidence_id is rejected without overwriting or evicting existing evidence.
        with patch("datasense.tools.executors.count_rows", return_value=(2, snap2)):
            res_dup = run_count_rows(
                ctx, arguments={"filters": [{"column": "region", "op": "eq", "value": "South"}]}
            )
        assert res_dup.status == "error"
        assert res_dup.evidence_id is None
        assert res_dup.error is not None
        assert res_dup.error.error_code == ToolErrorCode.EVIDENCE_INTEGRITY_ERROR

        # Top-level extra attribute injected on EvidenceRecord is NOT silently discarded.
        extra_ev = snap2.model_copy(update={"evidence_id": "ev-extra-top"})
        object.__setattr__(extra_ev, "rogue_attr", "injected")
        with patch("datasense.tools.executors.count_rows", return_value=(2, extra_ev)):
            res_extra = run_count_rows(
                ctx, arguments={"filters": [{"column": "rev", "op": "gt", "value": 0.0}]}
            )
        assert res_extra.status == "error"
        assert res_extra.error is not None
        assert res_extra.error.error_code == ToolErrorCode.EVIDENCE_INTEGRITY_ERROR

        # Nested extra attribute on QueryResult and bypass-constructed EvidenceRecord are rejected.
        bad_result = snap2.result.model_copy(deep=True)
        object.__setattr__(bad_result, "rogue_nested", 123)
        nested_extra_ev = EvidenceRecord.model_construct(
            evidence_id="ev-nested-extra",
            created_at=snap2.created_at,
            dataset_profile_id=snap2.dataset_profile_id,
            dataset_fingerprint=snap2.dataset_fingerprint,
            operation_type=snap2.operation_type,
            executed_query=snap2.executed_query,
            parameters=list(snap2.parameters),
            query_fingerprint=snap2.query_fingerprint,
            result=bad_result,
            execution_ms=snap2.execution_ms,
            policy=snap2.policy,
            validation=snap2.validation,
            warnings=[],
            precision_limitations=[],
        )
        ctx_b = (
            AnalyticalToolContext(
                sess_a,
                config=ToolExecutionConfig(max_total_tool_calls=6, max_identical_calls=2),
            )
            if ctx.release() is None
            else ctx
        )  # release ctx cleanly to verify bypass on fresh budget
        with patch("datasense.tools.executors.count_rows", return_value=(2, nested_extra_ev)):
            res_nested = run_count_rows(ctx_b)
        assert res_nested.status == "error"
        assert res_nested.error is not None
        assert res_nested.error.error_code == ToolErrorCode.EVIDENCE_INTEGRITY_ERROR

        # Bypass-constructed nested QueryResult with non-finite float row value is rejected.
        nan_result = QueryResult.model_construct(
            columns=list(snap2.result.columns),
            rows=[{"row_count": float("nan")}],
            returned_row_count=1,
            truncated=False,
            total_matching_row_count=1,
            serialized_bytes=16,
        )
        nan_ev = snap2.model_copy(update={"evidence_id": "ev-nan-row", "result": nan_result})
        with patch("datasense.tools.executors.count_rows", return_value=(2, nan_ev)):
            res_nan = run_count_rows(
                ctx_b, arguments={"filters": [{"column": "rev", "op": "gt", "value": 1.0}]}
            )
        assert res_nan.status == "error"
        assert res_nan.error is not None
        assert res_nan.error.error_code == ToolErrorCode.EVIDENCE_INTEGRITY_ERROR

        # Existing retained evidence & storage accounting remained completely intact.
        assert ctx.get_counters().evidence_record_count == 1
        assert ctx.has_evidence(res.evidence_id)
        assert ctx_b.get_counters().evidence_record_count == 0
        assert ctx_b.get_counters().evidence_total_bytes == 0


def test_evidence_store_record_and_byte_limits_prevent_dangling_references() -> None:
    csv_bytes = b"region,rev\nNorth,10.0\nSouth,20.0\nEast,30.0\n"
    with AnalyticalSession.from_csv(io.BytesIO(csv_bytes), source_name="s.csv") as session:
        # Record count cap = 1
        ctx_rec = AnalyticalToolContext(
            session,
            config=ToolExecutionConfig(max_evidence_records=1, max_total_tool_calls=5),
        )
        r1 = run_inspect_schema(ctx_rec)
        assert r1.status == "ok" and r1.evidence_id is not None
        assert ctx_rec.has_evidence(r1.evidence_id)

        r2 = run_count_rows(ctx_rec)
        assert r2.status == "error"
        assert r2.evidence_id is None
        assert r2.error is not None
        assert r2.error.error_code == ToolErrorCode.EVIDENCE_STORE_LIMIT_EXCEEDED
        # First referenced evidence was NOT evicted; failed attempt consumed budget.
        assert ctx_rec.has_evidence(r1.evidence_id)
        counters = ctx_rec.get_counters()
        assert counters.evidence_record_count == 1
        assert counters.evidence_store_failures == 1
        assert counters.successful_computations == 2
        assert counters.successful_responses == 1
        assert counters.failed_admitted_attempts == 1
        ctx_rec.release()

        # Cumulative byte cap = 1024 (too small for full EvidenceRecord JSON)
        ctx_bytes = AnalyticalToolContext(
            session,
            config=ToolExecutionConfig(max_total_evidence_bytes=1024),
        )
        r_over = run_count_rows(ctx_bytes)
        assert r_over.status == "error"
        assert r_over.evidence_id is None
        assert r_over.error is not None
        assert r_over.error.error_code == ToolErrorCode.EVIDENCE_STORE_LIMIT_EXCEEDED
        assert ctx_bytes.get_counters().evidence_record_count == 0


def test_serializer_preserves_exact_int_strings_clips_ordinary_str_and_respects_utf8_bytes() -> (
    None
):
    with AnalyticalSession.from_csv(io.BytesIO(LARGE_INT_CSV), source_name="big.csv") as session:
        cfg = ToolExecutionConfig(max_llm_cell_chars=40, max_llm_rows=10)
        ctx = AnalyticalToolContext(session, config=cfg)

        # Grouped aggregation returning large integers (> 2^53 - 1), dates, nulls, and long strings.
        res = run_grouped_aggregation(
            ctx,
            arguments={
                "group_by": ["grp", "event_date", "note"],
                "aggregations": [{"op": "min", "column": "big_amount", "alias": "min_big"}],
                "order_by": [{"column": "grp", "direction": "asc"}],
            },
        )
        assert res.status == "ok"
        payload = res.payload
        assert payload["cell_values_truncated"] is True
        assert payload["preview_truncated"] is False
        assert payload["result_truncated"] is False

        # Exact integer strings stay lossless strings (never clipped or cast to float).
        col_reps = {c["name"]: c["json_representation"] for c in payload["columns"]}
        assert col_reps["min_big"] == "exact_int_string"
        assert col_reps["event_date"] == "iso_date"
        rows_by_grp = {row["grp"]: row for row in payload["rows"]}
        assert rows_by_grp["A"]["min_big"] == "9007199254740993"
        assert rows_by_grp["A"]["event_date"] == "2025-01-10"
        assert rows_by_grp["B"]["min_big"] == "9007199254740999"
        assert rows_by_grp["C"]["min_big"] == "-9007199254740995"
        assert rows_by_grp["C"]["event_date"] is None
        assert len(rows_by_grp["B"]["note"]) == 40
        assert rows_by_grp["B"]["note"].endswith("...")
        # Multibyte Unicode + JSON escapes round-trip validly.
        assert json.loads(res.serialized_json) == payload
        assert res.serialized_bytes == utf8_byte_length(res.serialized_json)

        # Descriptive stats on > 2^53 column preserves precision limitations and exact strings.
        stats = run_filtered_descriptive_stats(ctx, arguments={"column": "big_amount"})
        assert stats.status == "ok"
        assert stats.payload["min"] == "-9007199254740995"
        assert stats.payload["max"] == "9007199254740999"
        assert stats.payload["mean"] is None
        assert len(stats.payload["precision_limitations"]) >= 1


def test_serializer_distinguishes_engine_vs_preview_truncation_and_handles_tight_byte_caps() -> (
    None
):
    lines = ["grp,val"] + [f"g{i:02d},{i}" for i in range(15)]
    csv_bytes = ("\n".join(lines) + "\n").encode("utf-8")

    with AnalyticalSession.from_csv(io.BytesIO(csv_bytes), source_name="many.csv") as session:
        # Engine limit=10 truncates engine result (15 groups -> 10 returned, result_truncated=True);
        # preview limit max_llm_rows=4 further truncates preview (preview_truncated=True).
        cfg = ToolExecutionConfig(max_llm_rows=4, max_llm_payload_bytes=16_384)
        ctx = AnalyticalToolContext(session, config=cfg)
        res = run_grouped_aggregation(
            ctx,
            arguments={
                "group_by": ["grp"],
                "aggregations": [{"op": "sum", "column": "val", "alias": "s"}],
                "limit": 10,
            },
        )
        assert res.status == "ok"
        assert res.payload["result_truncated"] is True
        assert res.payload["returned_row_count"] == 10
        assert res.payload["preview_truncated"] is True
        assert res.payload["preview_row_count"] == 4
        assert len(res.payload["rows"]) == 4

        # Authoritative store still retains all 10 engine rows!
        stored = ctx.get_evidence(res.evidence_id)  # type: ignore[arg-type]
        assert stored is not None
        assert stored.result.returned_row_count == 10
        assert len(stored.result.rows) == 10
        ctx.release()

        # Byte cap tight enough to fit mandatory metadata + some rows, but NOT all rows.
        # Build base evidence first to pick an exact intermediate byte budget.
        _, full_ev = (
            None,
            ctx.list_evidence()[0],
        )
        base_cfg = ToolExecutionConfig(max_llm_rows=10, max_llm_payload_bytes=16_384)
        _, base_json, full_bytes = serialize_tabular_evidence_result(
            AnalyticalToolName.GROUPED_AGGREGATION, full_ev, base_cfg
        )
        empty_ev = full_ev.model_copy(
            update={
                "result": full_ev.result.model_copy(
                    update={
                        "rows": [],
                        "returned_row_count": 0,
                        "truncated": False,
                        "total_matching_row_count": 0,
                    }
                )
            }
        )
        _, _, empty_bytes = serialize_tabular_evidence_result(
            AnalyticalToolName.GROUPED_AGGREGATION, empty_ev, base_cfg
        )
        tight_cap = max(512, empty_bytes + 60)
        assert tight_cap < full_bytes
        tight_cfg = ToolExecutionConfig(max_llm_rows=10, max_llm_payload_bytes=tight_cap)
        p_tight, j_tight, b_tight = serialize_tabular_evidence_result(
            AnalyticalToolName.GROUPED_AGGREGATION, full_ev, tight_cfg
        )
        assert b_tight <= tight_cap
        assert p_tight["preview_truncated"] is True
        assert p_tight["preview_row_count"] < 10
        assert json.loads(j_tight) == p_tight

        # Precision-sensitive row that cannot fit is omitted cleanly (never clipped).
        huge_decimal_ev = full_ev.model_copy(
            update={
                "result": full_ev.result.model_copy(
                    update={
                        "columns": [
                            full_ev.result.columns[0],
                            full_ev.result.columns[1].model_copy(
                                update={"json_representation": "decimal_string"}
                            ),
                        ],
                        "rows": [{"grp": "g00", "s": "9" * 300}],
                        "returned_row_count": 1,
                        "truncated": False,
                        "total_matching_row_count": 1,
                    }
                )
            }
        )
        just_meta_cap = max(512, empty_bytes + 80)
        p_omit, _, b_omit = serialize_tabular_evidence_result(
            AnalyticalToolName.GROUPED_AGGREGATION,
            huge_decimal_ev,
            ToolExecutionConfig(max_llm_payload_bytes=just_meta_cap),
        )
        assert b_omit <= just_meta_cap
        assert p_omit["rows"] == []
        assert p_omit["preview_row_count"] == 0
        assert p_omit["preview_truncated"] is True

        # Mandatory metadata overflow raises ToolPayloadLimitError and produces clean error result.
        overflow_ctx = AnalyticalToolContext(
            session,
            config=ToolExecutionConfig(max_llm_payload_bytes=512),
        )
        overflow_res = run_inspect_schema(overflow_ctx)
        assert overflow_res.status == "error"
        assert overflow_res.evidence_id is None
        assert overflow_res.error is not None
        assert overflow_res.error.error_code == ToolErrorCode.PAYLOAD_BUDGET_EXCEEDED
        assert overflow_res.serialized_bytes <= 512
        # Store must NOT contain unreturned evidence after serialization failure.
        assert overflow_ctx.get_counters().evidence_record_count == 0
        assert overflow_ctx.get_counters().serialization_failures == 1

        # Verify bounded error envelopes fit at minimum 512-byte cap.
        err = ToolErrorResult(
            tool="grouped_aggregation",
            error_code=ToolErrorCode.PAYLOAD_BUDGET_EXCEEDED,
            message="Mandatory tool result metadata exceeded the configured payload byte budget.",
            retryable=False,
        )
        _, err_json, err_bytes = serialize_error_envelope(err, max_payload_bytes=512)
        assert err_bytes <= 512
        assert json.loads(err_json)["error_code"] == "PAYLOAD_BUDGET_EXCEEDED"

        # Non-finite float rejected rather than emitting invalid JSON.
        nan_ev = full_ev.model_copy(
            update={
                "result": full_ev.result.model_copy(
                    update={
                        "rows": [{"grp": "g00", "s": float("nan")}],
                        "returned_row_count": 1,
                        "truncated": False,
                        "total_matching_row_count": 1,
                    }
                )
            }
        )
        with pytest.raises(ToolPayloadLimitError):
            serialize_tabular_evidence_result(
                AnalyticalToolName.GROUPED_AGGREGATION, nan_ev, base_cfg
            )
