"""Tests for Phase 2.4.2 error sanitization, control propagation, and import isolation."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from datasense.analytics import (
    AnalyticalSession,
    DatasetRegistrationError,
    QueryExecutionError,
    QueryTimeoutError,
    ResultLimitExceededError,
    SessionClosedError,
    UnsupportedOperationError,
)
from datasense.tools import (
    AnalyticalToolContext,
    ToolErrorCode,
    classify_analytical_exception,
    run_count_rows,
)
from datasense.validation.exceptions import SQLValidationError, SQLValidationErrorCode

SECRET_SENTINEL = "SUPER_SECRET_SENTINEL_KEY_9912345_DO_NOT_LEAK"
SAMPLE_CSV = b"region,rev\nNorth,10.0\nSouth,20.0\n"


@pytest.mark.parametrize(
    ("exc", "expected_code"),
    [
        (
            UnsupportedOperationError(SECRET_SENTINEL, details={"k": SECRET_SENTINEL}),
            ToolErrorCode.UNSUPPORTED_OPERATION,
        ),
        (
            QueryTimeoutError(SECRET_SENTINEL, details={"k": SECRET_SENTINEL}),
            ToolErrorCode.QUERY_TIMEOUT,
        ),
        (
            ResultLimitExceededError(SECRET_SENTINEL, details={"k": SECRET_SENTINEL}),
            ToolErrorCode.RESULT_LIMIT_EXCEEDED,
        ),
        (
            QueryExecutionError(SECRET_SENTINEL, details={"k": SECRET_SENTINEL}),
            ToolErrorCode.QUERY_EXECUTION_ERROR,
        ),
        (DatasetRegistrationError(SECRET_SENTINEL), ToolErrorCode.DATASET_REGISTRATION_ERROR),
        (SessionClosedError(SECRET_SENTINEL), ToolErrorCode.SESSION_CLOSED),
        (
            SQLValidationError(SQLValidationErrorCode.UNAUTHORIZED_TABLE, SECRET_SENTINEL),
            ToolErrorCode.SQL_VALIDATION_ERROR,
        ),
        (RuntimeError(SECRET_SENTINEL), ToolErrorCode.INTERNAL_TOOL_ERROR),
    ],
)
def test_error_sanitization_never_leaks_secret_sentinels(
    exc: Exception,
    expected_code: ToolErrorCode,
) -> None:
    assert classify_analytical_exception(exc) == expected_code

    with AnalyticalSession.from_csv(io.BytesIO(SAMPLE_CSV), source_name="sec.csv") as session:
        ctx = AnalyticalToolContext(session)
        with patch("datasense.tools.executors.count_rows", side_effect=exc):
            res = run_count_rows(ctx)

        assert res.status == "error"
        assert res.evidence_id is None
        assert res.error is not None
        assert res.error.error_code == expected_code
        # Verify zero secret leakage across serialized JSON, payload, error model, and repr.
        assert SECRET_SENTINEL not in res.serialized_json
        assert SECRET_SENTINEL not in json.dumps(res.payload)
        assert SECRET_SENTINEL not in repr(res)
        assert SECRET_SENTINEL not in str(res.error)
        for audit in ctx.get_audit_log():
            assert SECRET_SENTINEL not in repr(audit)


def test_secret_sentinel_in_invalid_arguments_never_leaks() -> None:
    with AnalyticalSession.from_csv(io.BytesIO(SAMPLE_CSV), source_name="sec.csv") as session:
        ctx = AnalyticalToolContext(session)
        res = run_count_rows(
            ctx,
            arguments={
                "filters": [{"column": SECRET_SENTINEL, "op": "eq", "value": SECRET_SENTINEL}],
                SECRET_SENTINEL: SECRET_SENTINEL,
            },
        )
        assert res.status == "error"
        assert res.error is not None
        assert res.error.error_code == ToolErrorCode.INVALID_TOOL_INPUT
        assert SECRET_SENTINEL not in res.serialized_json
        assert SECRET_SENTINEL not in repr(res)


@pytest.mark.parametrize("control_exc_cls", [KeyboardInterrupt, SystemExit])
def test_process_control_exceptions_are_not_swallowed_and_preserve_counter_conservation(
    control_exc_cls: type[BaseException],
) -> None:
    with AnalyticalSession.from_csv(io.BytesIO(SAMPLE_CSV), source_name="ctrl.csv") as session:
        ctx = AnalyticalToolContext(session)
        with (
            patch("datasense.tools.executors.count_rows", side_effect=control_exc_cls()),
            pytest.raises(control_exc_cls),
        ):
            run_count_rows(ctx)

        # Lock was released, budget was NOT restored, conservation invariant holds, no dangling ID.
        c = ctx.get_counters()
        assert c.admitted_attempts == 1
        assert c.admitted_attempts_by_tool["count_rows"] == 1
        assert c.interrupted_admitted_attempts == 1
        assert c.successful_responses == 0
        assert c.failed_admitted_attempts == 0
        assert (
            c.successful_responses + c.failed_admitted_attempts + c.interrupted_admitted_attempts
            == c.admitted_attempts
        )
        assert c.evidence_record_count == 0
        assert ctx.get_audit_log()[-1].outcome == "interrupted_execution"

        # Subsequent valid execution succeeds cleanly (lock was released properly).
        ok = run_count_rows(
            ctx, arguments={"filters": [{"column": "region", "op": "eq", "value": "North"}]}
        )
        assert ok.status == "ok" and ok.evidence_id is not None
        assert ctx.has_evidence(ok.evidence_id)
        c2 = ctx.get_counters()
        assert (
            c2.successful_responses + c2.failed_admitted_attempts + c2.interrupted_admitted_attempts
            == c2.admitted_attempts
            == 2
        )


def test_counter_conservation_across_all_post_admission_failure_modes() -> None:
    """Verify exact counter conservation and zero dangling evidence across every failure stage."""
    with AnalyticalSession.from_csv(io.BytesIO(SAMPLE_CSV), source_name="cons.csv") as session:
        from datasense.analytics import count_rows as direct_count_rows
        from datasense.tools import PerToolLimits, ToolExecutionConfig, run_inspect_schema

        cfg = ToolExecutionConfig(
            max_total_tool_calls=10,
            max_identical_calls=2,
            max_evidence_records=1,
            per_tool_limits=PerToolLimits(count_rows=8, inspect_schema=2),
        )
        ctx = AnalyticalToolContext(session, config=cfg)

        # 1. Controlled analytical exception
        r_ctrl = run_count_rows(
            ctx, arguments={"filters": [{"column": "missing", "op": "eq", "value": "x"}]}
        )
        assert r_ctrl.status == "error" and r_ctrl.evidence_id is None

        # 2. Unexpected Exception
        with patch("datasense.tools.executors.count_rows", side_effect=RuntimeError("boom")):
            r_unexp = run_count_rows(
                ctx, arguments={"filters": [{"column": "region", "op": "eq", "value": "North"}]}
            )
        assert r_unexp.status == "error" and r_unexp.evidence_id is None

        # 3. Evidence validation failure (corrupt evidence_id="")
        _, real_ev = direct_count_rows(session)
        bad_ev = real_ev.model_copy(update={"evidence_id": "   "})
        with patch("datasense.tools.executors.count_rows", return_value=(2, bad_ev)):
            r_ev_bad = run_count_rows(
                ctx, arguments={"filters": [{"column": "region", "op": "eq", "value": "South"}]}
            )
        assert r_ev_bad.status == "error" and r_ev_bad.evidence_id is None

        # 4. Serialization failure (simulated ToolPayloadLimitError)
        from datasense.tools import ToolPayloadLimitError

        with patch(
            "datasense.tools.executors.serialize_count_rows_result",
            side_effect=ToolPayloadLimitError(),
        ):
            r_ser = run_count_rows(
                ctx, arguments={"filters": [{"column": "rev", "op": "gt", "value": 5.0}]}
            )
        assert r_ser.status == "error" and r_ser.evidence_id is None

        # 5. One valid success fills max_evidence_records=1
        r_ok = run_inspect_schema(ctx)
        assert r_ok.status == "ok" and r_ok.evidence_id is not None

        # 6. Evidence-store capacity exceeded on next valid computation
        r_cap = run_count_rows(
            ctx, arguments={"filters": [{"column": "rev", "op": "gt", "value": 15.0}]}
        )
        assert r_cap.status == "error" and r_cap.evidence_id is None
        assert r_cap.error is not None
        assert r_cap.error.error_code == ToolErrorCode.EVIDENCE_STORE_LIMIT_EXCEEDED

        # 7. Process-control KeyboardInterrupt after admission
        with (
            patch("datasense.tools.executors.count_rows", side_effect=KeyboardInterrupt()),
            pytest.raises(KeyboardInterrupt),
        ):
            run_count_rows(
                ctx, arguments={"filters": [{"column": "rev", "op": "gt", "value": 1.0}]}
            )

        c = ctx.get_counters()
        assert c.admitted_attempts == 7
        assert c.successful_responses == 1
        assert c.failed_admitted_attempts == 5
        assert c.interrupted_admitted_attempts == 1
        assert (
            c.successful_responses + c.failed_admitted_attempts + c.interrupted_admitted_attempts
            == c.admitted_attempts
        )
        assert c.evidence_record_count == 1
        assert ctx.has_evidence(r_ok.evidence_id)


def test_fresh_subprocess_import_isolation_no_crewai_no_storage_no_network(
    tmp_path: Path,
) -> None:
    storage_dir = tmp_path / "crewai_storage"
    local_appdata = tmp_path / "localappdata"
    local_appdata.mkdir(parents=True, exist_ok=True)

    probe_code = """
import io, json, socket, sys

net_attempts = []
_orig_cc = socket.create_connection
_orig_gai = socket.getaddrinfo
_orig_conn = socket.socket.connect

def _is_loopback(host):
    return str(host).lower() in ("127.0.0.1", "::1", "localhost", "")

def _g_cc(addr, *a, **kw):
    if not _is_loopback(addr[0]):
        net_attempts.append(("create_connection", addr))
        raise RuntimeError("Blocked external connection")
    return _orig_cc(addr, *a, **kw)

def _g_gai(host, port, *a, **kw):
    if not _is_loopback(host):
        net_attempts.append(("getaddrinfo", (host, port)))
        raise RuntimeError("Blocked external DNS")
    return _orig_gai(host, port, *a, **kw)

def _g_conn(self, addr):
    if isinstance(addr, tuple) and len(addr) >= 1 and not _is_loopback(addr[0]):
        net_attempts.append(("connect", addr))
        raise RuntimeError("Blocked external connect")
    return _orig_conn(self, addr)

socket.create_connection = _g_cc
socket.getaddrinfo = _g_gai
socket.socket.connect = _g_conn

import datasense.tools
import datasense.tools.config
import datasense.tools.context
import datasense.tools.exceptions
import datasense.tools.executors
import datasense.tools.schemas
import datasense.tools.serializer
from datasense.analytics import AnalyticalSession
from datasense.llm.runtime import get_crewai_runtime_state
from datasense.tools import AnalyticalToolContext, run_count_rows, run_inspect_schema

with AnalyticalSession.from_csv(io.BytesIO(b"a,b\\n1,2\\n3,4\\n"), source_name="iso.csv") as s:
    ctx = AnalyticalToolContext(s)
    r1 = run_inspect_schema(ctx)
    r2 = run_count_rows(ctx)

print(json.dumps({
    "crewai_loaded": any(
        m == "crewai" or m.startswith("crewai.") for m in sys.modules
    ),
    "crewai_core_loaded": any(
        m == "crewai_core" or m.startswith("crewai_core.") for m in sys.modules
    ),
    "runtime_state_is_none": get_crewai_runtime_state() is None,
    "net_attempts": net_attempts,
    "r1_ok": r1.status == "ok",
    "r2_ok": r2.status == "ok",
}))
"""

    env = dict(os.environ)
    for key in (
        "LLM_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "DATASENSE_RUN_LIVE_LLM_TESTS",
    ):
        env.pop(key, None)
    env["DATASENSE_RUN_LIVE_LLM_TESTS"] = "false"
    env["CREWAI_STORAGE_DIR"] = str(storage_dir)
    env["LOCALAPPDATA"] = str(local_appdata)
    backend_src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = backend_src + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )

    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed: {proc.stderr}"
    data = json.loads(proc.stdout.strip())
    assert data["crewai_loaded"] is False
    assert data["crewai_core_loaded"] is False
    assert data["runtime_state_is_none"] is True
    assert data["net_attempts"] == []
    assert data["r1_ok"] is True
    assert data["r2_ok"] is True
    assert not storage_dir.exists()
    assert list(local_appdata.rglob("*")) == []
