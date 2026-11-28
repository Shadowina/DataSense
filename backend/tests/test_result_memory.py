"""Tests for TD-007 incremental bounded result fetching and serialized byte controls."""

from __future__ import annotations

import io
import json
import threading

import pytest

from datasense.analytics import (
    AnalyticalSession,
    AnalyticsConfig,
    ResultLimitExceededError,
)
from datasense.validation import execute_validated_sql


def test_incremental_fetch_aborts_early_when_byte_limit_exceeded() -> None:
    # 500 rows with 120-byte payloads (~70KB total), but byte cap is only 1,500 bytes.
    rows = ["k,payload"] + [f"k{i:04d}," + ("a" * 120) for i in range(500)]
    csv_text = "\n".join(rows) + "\n"

    cfg = AnalyticsConfig(max_result_rows=500, max_serialized_result_bytes=1_500)
    with AnalyticalSession.from_csv(io.StringIO(csv_text), analytics_config=cfg) as session:
        with pytest.raises(ResultLimitExceededError) as exc_info:
            execute_validated_sql(session, "SELECT k, payload FROM dataset ORDER BY k ASC")

        assert exc_info.value.code == "RESULT_LIMIT_EXCEEDED"
        collected = exc_info.value.details.get("rows_collected_before_abort")
        assert isinstance(collected, int)
        # Incremental collection must abort after ~10 rows instead of materializing all 500 rows.
        assert collected < 20

        # Session must remain healthy and usable after an incremental byte-limit abort.
        ev_ok = execute_validated_sql(session, "SELECT COUNT(*) AS cnt FROM dataset")
        assert ev_ok.result.rows == [{"cnt": 500}]


def test_uniform_exact_int_serialization_preserved_across_fetch_batches() -> None:
    # 90 rows spans multiple _FETCH_BATCH_SIZE=64 batches; put an unsafe JS int in row 80.
    unsafe_int = (2**53) + 5
    lines = ["idx,val"]
    for i in range(90):
        val = unsafe_int if i == 80 else i
        lines.append(f"{i},{val}")
    csv_text = "\n".join(lines) + "\n"

    cfg = AnalyticsConfig(max_result_rows=200)
    with AnalyticalSession.from_csv(io.StringIO(csv_text), analytics_config=cfg) as session:
        ev = execute_validated_sql(session, "SELECT idx, val FROM dataset ORDER BY idx ASC")
        assert ev.result.returned_row_count == 90
        assert ev.result.truncated is False
        assert ev.result.total_matching_row_count == 90

        col_meta = {c.name: c for c in ev.result.columns}
        assert col_meta["idx"].json_representation == "int"
        assert col_meta["val"].json_representation == "exact_int_string"
        assert ev.result.rows[0]["val"] == "0"
        assert ev.result.rows[80]["val"] == str(unsafe_int)

        actual_bytes = len(
            json.dumps(ev.result.rows, allow_nan=False, separators=(",", ":")).encode("utf-8")
        )
        assert ev.result.serialized_bytes == actual_bytes


def test_post_normalization_byte_limit_catches_quote_and_escape_expansion() -> None:
    # Strings containing quotes expand when JSON-escaped (each '"' becomes '\"'),
    # so incremental lower-bound passes while exact post-normalization byte limit enforces cap.
    quoted_text = '""""""'  # 6 bytes raw -> 12 bytes escaped in JSON.
    row_line = f'"{quoted_text.replace(chr(34), chr(34) * 2)}"'
    csv_text = "s\n" + "\n".join([row_line for _ in range(30)]) + "\n"

    # Compute expected serialized rows payload byte length independently (not via engine).
    expected_rows = [{"s": quoted_text} for _ in range(30)]
    independent_exact_bytes = len(
        json.dumps(expected_rows, allow_nan=False, separators=(",", ":")).encode("utf-8")
    )
    assert independent_exact_bytes > 300

    # Cap exactly equal to independent serialized byte length must succeed.
    exact_cfg = AnalyticsConfig(max_serialized_result_bytes=independent_exact_bytes)
    with AnalyticalSession.from_csv(io.StringIO(csv_text), analytics_config=exact_cfg) as session:
        ev = execute_validated_sql(session, "SELECT s FROM dataset")
        assert ev.result.serialized_bytes == independent_exact_bytes
        assert ev.result.returned_row_count == 30

    # Cap 1 byte below independent serialized byte length must fail cleanly.
    tight_cfg = AnalyticsConfig(max_serialized_result_bytes=independent_exact_bytes - 1)
    with AnalyticalSession.from_csv(io.StringIO(csv_text), analytics_config=tight_cfg) as session:
        with pytest.raises(ResultLimitExceededError) as exc_info:
            execute_validated_sql(session, "SELECT s FROM dataset")
        assert exc_info.value.code == "RESULT_LIMIT_EXCEEDED"


def test_unicode_multibyte_and_single_oversized_cell_cleanup_and_recovery() -> None:
    val = "🔥é" * 5
    csv_text = "s\n" + "\n".join([val for _ in range(10)]) + "\n"
    expected_bytes = len(
        json.dumps([{"s": val} for _ in range(10)], allow_nan=False, separators=(",", ":")).encode(
            "utf-8"
        )
    )
    with AnalyticalSession.from_csv(
        io.StringIO(csv_text),
        analytics_config=AnalyticsConfig(max_serialized_result_bytes=expected_bytes),
    ) as session:
        ev = execute_validated_sql(session, "SELECT s FROM dataset")
        assert ev.result.serialized_bytes == expected_bytes

    with (
        AnalyticalSession.from_csv(
            io.StringIO(csv_text),
            analytics_config=AnalyticsConfig(max_serialized_result_bytes=expected_bytes - 1),
        ) as session,
        pytest.raises(ResultLimitExceededError),
    ):
        execute_validated_sql(session, "SELECT s FROM dataset")

    # Oversized single cell aborts incrementally, cleans up timer thread, and recovers.
    huge_csv = "s\n" + ("x" * 100_000) + "\n"
    with AnalyticalSession.from_csv(
        io.StringIO(huge_csv),
        analytics_config=AnalyticsConfig(max_serialized_result_bytes=512),
    ) as session:
        threads_before = threading.active_count()
        with pytest.raises(ResultLimitExceededError) as exc_info:
            execute_validated_sql(session, "SELECT s FROM dataset")
        assert exc_info.value.details.get("rows_collected_before_abort") == 0
        assert threading.active_count() <= threads_before

        ev_ok = execute_validated_sql(session, "SELECT COUNT(*) AS cnt FROM dataset")
        assert ev_ok.result.rows == [{"cnt": 1}]


def test_multi_batch_truncation_metadata_is_exact() -> None:
    # 140 rows with max_result_rows=100 spans 2 batches of 64 and probes row 101.
    lines = ["i"] + [str(i) for i in range(140)]
    csv_text = "\n".join(lines) + "\n"

    cfg = AnalyticsConfig(max_result_rows=100)
    with AnalyticalSession.from_csv(io.StringIO(csv_text), analytics_config=cfg) as session:
        ev = execute_validated_sql(session, "SELECT i FROM dataset ORDER BY i ASC")
        assert ev.result.returned_row_count == 100
        assert ev.result.truncated is True
        assert ev.result.total_matching_row_count is None
        assert ev.result.rows[0]["i"] == 0
        assert ev.result.rows[-1]["i"] == 99
