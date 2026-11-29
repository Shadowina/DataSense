"""Tests for Phase 2.4.3 CrewAI BaseTool adapters, contracts, validation, and isolation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from datasense.tools import (
    ANALYTICAL_TOOL_DESCRIPTIONS,
    APPROVED_ANALYTICAL_TOOL_ORDER,
    APPROVED_STRUCTURED_TOOL_ORDER,
)


def _run_isolated_python(tmp_path: Path, code: str, *, timeout: int = 45) -> dict[str, object]:
    storage_dir = tmp_path / "crewai_storage"
    local_appdata = tmp_path / "localappdata"
    local_appdata.mkdir(parents=True, exist_ok=True)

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
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed (rc={proc.returncode}):\n{proc.stderr}"
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    return json.loads(lines[-1])


def test_tool_descriptions_are_safe_accurate_and_bounded() -> None:
    assert len(APPROVED_STRUCTURED_TOOL_ORDER) == 5
    assert len(APPROVED_ANALYTICAL_TOOL_ORDER) == 6
    assert set(ANALYTICAL_TOOL_DESCRIPTIONS.keys()) == set(APPROVED_ANALYTICAL_TOOL_ORDER)
    for tool_name, desc in ANALYTICAL_TOOL_DESCRIPTIONS.items():
        lowered = desc.lower()
        assert "arbitrary sql" not in lowered
        assert "python" not in lowered
        assert "filesystem" not in lowered
        assert "network" not in lowered
        assert "api_key" not in lowered
        if tool_name.value == "execute_validated_sql":
            assert "read-only" in lowered
            assert "select" in lowered
            assert "prefer structured tools" in lowered
            assert "rejected" in lowered
            assert "result_truncated" in lowered
        else:
            assert "execute_validated_sql" not in lowered
        if tool_name.value == "pearson_correlation":
            assert "does not prove causation" in lowered
        if tool_name.value == "grouped_aggregation":
            assert "truncated" in lowered


def test_importing_analytical_tools_and_invalid_contexts_do_not_import_crewai(
    tmp_path: Path,
) -> None:
    code = """
import io, json, sys
import datasense.tools
import datasense.tools.analytical_tools
from datasense.analytics import AnalyticalSession
from datasense.llm.runtime import get_crewai_runtime_state
from datasense.tools import (
    AnalyticalToolContext,
    ToolConfigurationError,
    ToolSessionError,
    build_analytical_tools,
)

errors = []
try:
    build_analytical_tools("not-a-context")  # type: ignore[arg-type]
except ToolSessionError as exc:
    errors.append(exc.code)

with AnalyticalSession.from_csv(io.BytesIO(b"a,b\\n1,2\\n"), source_name="t.csv") as s:
    ctx = AnalyticalToolContext(s)
    # Invalid enabled_tools allowlists must fail BEFORE importing CrewAI
    for bad_allowlist in ([], "count_rows", ["unknown_tool"], ["count_rows", "count_rows"]):
        try:
            build_analytical_tools(ctx, enabled_tools=bad_allowlist)  # type: ignore[arg-type]
        except ToolConfigurationError as exc:
            errors.append(exc.code)
    ctx.release()
    try:
        build_analytical_tools(ctx)
    except ToolSessionError as exc:
        errors.append(exc.code)
    ctx2 = AnalyticalToolContext(s)

# Session is now closed
try:
    build_analytical_tools(ctx2)
except ToolSessionError as exc:
    errors.append(exc.code)

print(json.dumps({
    "errors": errors,
    "crewai_loaded": any(m == "crewai" or m.startswith("crewai.") for m in sys.modules),
    "crewai_core_loaded": any(
        m == "crewai_core" or m.startswith("crewai_core.") for m in sys.modules
    ),
    "runtime_is_none": get_crewai_runtime_state() is None,
}))
"""
    data = _run_isolated_python(tmp_path, code)
    assert data["errors"] == [
        "TOOL_SESSION_ERROR",
        "TOOL_CONFIGURATION_ERROR",
        "TOOL_CONFIGURATION_ERROR",
        "TOOL_CONFIGURATION_ERROR",
        "TOOL_CONFIGURATION_ERROR",
        "TOOL_SESSION_ERROR",
        "TOOL_SESSION_ERROR",
    ]
    assert data["crewai_loaded"] is False
    assert data["crewai_core_loaded"] is False
    assert data["runtime_is_none"] is True
    assert not (tmp_path / "crewai_storage").exists()


def test_adapter_contracts_validation_sanitization_react_blocking_and_state_preservation(
    tmp_path: Path,
) -> None:
    code = """
import io, json, os
from pathlib import Path
from unittest.mock import patch
from datasense.analytics import AnalyticalSession
from datasense.llm import LLMConfig, build_crewai_llm
from datasense.tools import (
    APPROVED_STRUCTURED_TOOL_ORDER,
    AnalyticalToolContext,
    NATIVE_TOOL_CALLING_REQUIRED_CODE,
    ToolConfigurationError,
    build_analytical_tools,
    validate_native_tool_calling_llm,
)

SECRET = "SECRET_ADAPTER_SENTINEL_77412"
CSV = (
    b"region,units,revenue\\n"
    b"North,2,100.0\\n"
    b"North,4,200.0\\n"
    b"South,6,300.0\\n"
)

storage_dir = Path(os.environ["CREWAI_STORAGE_DIR"])

with AnalyticalSession.from_csv(io.BytesIO(CSV), source_name="unit.csv") as session:
    ctx = AnalyticalToolContext(session)
    tools = build_analytical_tools(ctx, storage_dir=storage_dir)

    from crewai.tools.tool_failure import ToolFailure
    from crewai.utilities.agent_utils import convert_tools_to_openai_schema
    from google.genai import types as genai_types

    tool_names = [t.name for t in tools]
    class_names = [type(t).__name__ for t in tools]
    shared_ctx = all(t._context is ctx for t in tools)

    # Verify serialization, OpenAI schema, Gemini FunctionDeclaration, and formatted_description
    # do NOT leak private context, session, or CSV paths.
    dumped = json.dumps([t.model_dump(mode="json") for t in tools])
    openai_tools, avail_fns, _ = convert_tools_to_openai_schema(tools)
    openai_json = json.dumps(openai_tools)
    descs = "\\n".join(t.to_structured_tool().formatted_description for t in tools)

    decl_names = []
    for item in openai_tools:
        fn = item["function"]
        decl = genai_types.FunctionDeclaration(
            name=fn["name"],
            description=fn["description"],
            parameters_json_schema=fn["parameters"] or None,
        )
        decl_names.append(decl.name)

    leaked = any(
        needle in blob
        for blob in (dumped, openai_json, descs)
        for needle in ("_context", "_session", "AnalyticalSession", "unit.csv")
    )

    by_name = {t.name: t for t in tools}

    # Execute all 6 tools through adapter.run(**kwargs)
    out_schema = json.loads(by_name["inspect_schema"].run())
    out_count = json.loads(
        by_name["count_rows"].run(filters=[{"column": "region", "op": "eq", "value": "North"}])
    )
    out_group = json.loads(
        by_name["grouped_aggregation"].run(
            group_by=["region"],
            aggregations=[{"op": "sum", "column": "revenue", "alias": "total_rev"}],
            order_by=[{"column": "total_rev", "direction": "desc"}],
        )
    )
    out_stats = json.loads(by_name["filtered_descriptive_stats"].run(column="revenue"))
    out_corr = json.loads(
        by_name["pearson_correlation"].run(column_x="units", column_y="revenue")
    )
    out_sql = json.loads(
        by_name["execute_validated_sql"].run(
            sql="SELECT region, SUM(revenue) AS rev FROM dataset GROUP BY region ORDER BY rev DESC"
        )
    )

    # Explicit 5-tool structured subset preserves allowlist and shares exact context
    tools_five = build_analytical_tools(
        ctx, enabled_tools=APPROVED_STRUCTURED_TOOL_ORDER, storage_dir=storage_dir
    )
    five_subset_names = [t.name for t in tools_five]
    five_subset_shared = all(t._context is ctx for t in tools_five)

    # Recreating adapters for same context must NOT reset budgets or evidence
    tools_recreated = build_analytical_tools(ctx, storage_dir=storage_dir)
    recreated_usage = {t.name: t.current_usage_count for t in tools_recreated}

    # Strict argument & sanitization checks (including empty schema extra key + positional args)
    fail_empty_extra = by_name["inspect_schema"].run(**{SECRET: SECRET})
    fail_nested_extra = by_name["count_rows"].run(
        filters=[{"column": "region", "op": "eq", "value": SECRET, SECRET: 1}]
    )
    fail_bool_limit = by_name["grouped_aggregation"].run(
        group_by=["region"], aggregations=[{"op": "count"}], limit=True
    )
    fail_str_limit = by_name["grouped_aggregation"].run(
        group_by=["region"], aggregations=[{"op": "count"}], limit="5"
    )
    fail_nan = by_name["count_rows"].run(
        filters=[{"column": "revenue", "op": "gt", "value": float("nan")}]
    )
    fail_positional = by_name["filtered_descriptive_stats"].run("revenue")

    with patch("datasense.tools.executors.count_rows", side_effect=RuntimeError(SECRET)):
        fail_secret_exc = by_name["count_rows"].run(
            filters=[{"column": "region", "op": "eq", "value": "South"}]
        )

    failures = [
        fail_empty_extra,
        fail_nested_extra,
        fail_bool_limit,
        fail_str_limit,
        fail_nan,
        fail_positional,
        fail_secret_exc,
    ]
    all_tool_failures = all(isinstance(f, ToolFailure) for f in failures)
    secret_leaked = any(SECRET in repr(f) or SECRET in f.as_agent_message() for f in failures)

    # ReAct text fallback path (CrewStructuredTool.invoke) is blocked fail-closed
    st_count = by_name["count_rows"].to_structured_tool()
    react_res = st_count.invoke({"filters": None})
    react_blocked = (
        isinstance(react_res, ToolFailure)
        and react_res.code == NATIVE_TOOL_CALLING_REQUIRED_CODE
    )

    # KeyboardInterrupt propagates untouched and preserves counter conservation
    ki_propagated = False
    with patch("datasense.tools.executors.inspect_schema", side_effect=KeyboardInterrupt()):
        try:
            by_name["inspect_schema"].run()
        except KeyboardInterrupt:
            ki_propagated = True

    # Native LLM validator accepts GeminiCompletion and rejects non-native LLM
    llm_cfg = LLMConfig.from_mapping(
        {
            "provider": "gemini",
            "model": "gemini-3.5-flash-lite",
            "api_key": "synthetic-offline-key-only",
        }
    )
    with patch("google.genai.Client"):
        gemini_llm = build_crewai_llm(llm_cfg, storage_dir=storage_dir)
    validate_native_tool_calling_llm(gemini_llm)

    class _FakeNonNative:
        def supports_function_calling(self) -> bool:
            return False

    non_native_rejected = False
    try:
        validate_native_tool_calling_llm(_FakeNonNative())
    except ToolConfigurationError:
        non_native_rejected = True

    c = ctx.get_counters()
    print(json.dumps({
        "tool_names": tool_names,
        "class_names": class_names,
        "decl_names": decl_names,
        "shared_ctx": shared_ctx,
        "leaked": leaked,
        "available_fns_are_run": all(fn.__name__ == "run" for fn in avail_fns.values()),
        "schema_row_count": out_schema["row_count"],
        "count_north": out_count["row_count"],
        "group_top": out_group["rows"][0],
        "stats_mean": out_stats["mean"],
        "corr_r": out_corr["pearson_r"],
        "sql_top": out_sql["rows"][0],
        "five_subset_names": five_subset_names,
        "five_subset_shared": five_subset_shared,
        "recreated_usage": recreated_usage,
        "all_tool_failures": all_tool_failures,
        "secret_leaked": secret_leaked,
        "react_blocked": react_blocked,
        "ki_propagated": ki_propagated,
        "non_native_rejected": non_native_rejected,
        "session_open": not session.is_closed,
        "conservation_ok": (
            c.successful_responses + c.failed_admitted_attempts + c.interrupted_admitted_attempts
            == c.admitted_attempts
        ),
        "evidence_count": c.evidence_record_count,
    }))
"""
    data = _run_isolated_python(tmp_path, code)
    assert data["tool_names"] == [
        "inspect_schema",
        "count_rows",
        "grouped_aggregation",
        "filtered_descriptive_stats",
        "pearson_correlation",
        "execute_validated_sql",
    ]
    assert data["class_names"] == [
        "InspectSchemaTool",
        "CountRowsTool",
        "GroupedAggregationTool",
        "FilteredDescriptiveStatsTool",
        "PearsonCorrelationTool",
        "ExecuteValidatedSQLTool",
    ]
    assert data["decl_names"] == data["tool_names"]
    assert data["shared_ctx"] is True
    assert data["leaked"] is False
    assert data["available_fns_are_run"] is True
    assert data["schema_row_count"] == 3
    assert data["count_north"] == 2
    assert data["group_top"] == {"region": "North", "total_rev": 300.0}
    assert data["stats_mean"] == 200.0
    assert data["corr_r"] == 1.0
    assert data["sql_top"] == {"region": "North", "rev": 300.0}
    assert data["five_subset_names"] == [
        "inspect_schema",
        "count_rows",
        "grouped_aggregation",
        "filtered_descriptive_stats",
        "pearson_correlation",
    ]
    assert data["five_subset_shared"] is True
    assert data["recreated_usage"] == {
        "inspect_schema": 1,
        "count_rows": 1,
        "grouped_aggregation": 1,
        "filtered_descriptive_stats": 1,
        "pearson_correlation": 1,
        "execute_validated_sql": 1,
    }
    assert data["all_tool_failures"] is True
    assert data["secret_leaked"] is False
    assert data["react_blocked"] is True
    assert data["ki_propagated"] is True
    assert data["non_native_rejected"] is True
    assert data["session_open"] is True
    assert data["conservation_ok"] is True
    assert data["evidence_count"] == 6


def test_adapter_bypass_models_concurrent_worker_threads_and_closed_session(
    tmp_path: Path,
) -> None:
    code = """
import concurrent.futures, io, json, os, threading
from pathlib import Path
from datasense.analytics import AnalyticalSession
from datasense.tools import (
    AnalyticalToolContext,
    ToolExecutionConfig,
    ToolFilterInput,
    build_analytical_tools,
)

CSV = (
    b"region,units,revenue\\n"
    b"North,2,100.0\\n"
    b"North,4,200.0\\n"
    b"South,6,300.0\\n"
)
storage_dir = Path(os.environ["CREWAI_STORAGE_DIR"])
main_tid = threading.get_ident()

with AnalyticalSession.from_csv(io.BytesIO(CSV), source_name="conc.csv") as session:
    cfg = ToolExecutionConfig(max_total_tool_calls=6, max_identical_calls=2)
    ctx = AnalyticalToolContext(session, config=cfg)
    tools = build_analytical_tools(ctx, storage_dir=storage_dir)
    by_name = {t.name: t for t in tools}

    # Bypass-constructed invalid model, unexpected attribute, and mutated nested input
    bypass_filter = ToolFilterInput.model_construct(
        column="region", op="is_null", value="FORBIDDEN"
    )
    fail_bypass = by_name["count_rows"].run(filters=[bypass_filter])

    attr_filter = ToolFilterInput(column="region", op="eq", value="North")
    object.__setattr__(attr_filter, "unexpected_attr", "x")
    fail_attr = by_name["count_rows"].run(filters=[attr_filter])

    mutated_filters = [{"column": "region", "op": "eq", "value": "North"}]
    mutated_filters.append("not-a-filter")
    fail_mutated = by_name["count_rows"].run(filters=mutated_filters)

    # Representative concurrent worker-thread execution through adapters
    barrier = threading.Barrier(2, timeout=10.0)
    in_flight = 0
    max_in_flight = 0
    in_flight_lock = threading.Lock()
    worker_tids = []

    orig_count = session._execute_trusted_sql
    def _wrapped_sql(*a, **kw):
        global in_flight, max_in_flight
        with in_flight_lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            worker_tids.append(threading.get_ident())
        try:
            return orig_count(*a, **kw)
        finally:
            with in_flight_lock:
                in_flight -= 1

    session._execute_trusted_sql = _wrapped_sql

    def _worker(region_val):
        barrier.wait()
        return json.loads(
            by_name["count_rows"].run(
                filters=[{"column": "region", "op": "eq", "value": region_val}]
            )
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_worker, "North")
        f2 = pool.submit(_worker, "South")
        r1 = f1.result(timeout=15.0)
        r2 = f2.result(timeout=15.0)

    # Closing application-owned session while context is unreleased yields SESSION_CLOSED
    session.close()
    fail_closed = by_name["inspect_schema"].run()

    print(json.dumps({
        "bypass_code": getattr(fail_bypass, "code", None),
        "attr_code": getattr(fail_attr, "code", None),
        "mutated_code": getattr(fail_mutated, "code", None),
        "r1_rows": r1["row_count"],
        "r2_rows": r2["row_count"],
        "max_in_flight": max_in_flight,
        "distinct_worker_threads": len(set(worker_tids)) == 2 and main_tid not in worker_tids,
        "closed_code": getattr(fail_closed, "code", None),
        "admitted": ctx.get_counters().admitted_attempts,
        "evidence_count": len(ctx.list_evidence()),
    }))
"""
    data = _run_isolated_python(tmp_path, code)
    assert data["bypass_code"] == "INVALID_TOOL_INPUT"
    assert data["attr_code"] == "INVALID_TOOL_INPUT"
    assert data["mutated_code"] == "INVALID_TOOL_INPUT"
    assert data["r1_rows"] == 2
    assert data["r2_rows"] == 1
    assert data["max_in_flight"] == 1
    assert data["distinct_worker_threads"] is True
    assert data["closed_code"] == "SESSION_CLOSED"
    assert data["admitted"] == 2
    assert data["evidence_count"] == 2


def test_native_capability_provider_identity_and_usage_accounting_concurrency(
    tmp_path: Path,
) -> None:
    code = """
import io, json, os, sys, threading
from pathlib import Path
from unittest.mock import patch
from datasense.analytics import AnalyticalSession
from datasense.llm import (
    LLMConfig,
    LLMInitializationError,
    build_crewai_llm,
    validate_native_gemini_llm,
)
from datasense.tools import (
    AnalyticalToolContext,
    PerToolLimits,
    ToolConfigurationError,
    ToolExecutionConfig,
    build_analytical_tools,
    validate_native_tool_calling_llm,
)

# 1. Pre-import provider-identity check fails closed WITHOUT importing CrewAI
pre_import_rejected = False
try:
    validate_native_gemini_llm(object())
except LLMInitializationError:
    pre_import_rejected = True
crewai_loaded_before = any(m == "crewai" or m.startswith("crewai.") for m in sys.modules)

# 2. Strict boolean capability check rejects truthy non-booleans, False, None, and exceptions
class _CapStub:
    def __init__(self, val, *, boom=False):
        self._val = val
        self._boom = boom
    def supports_function_calling(self):
        if self._boom:
            raise RuntimeError("boom")
        return self._val

rejected_truthy = []
for bad in (1, "true", "false", [0], object(), None, False):
    try:
        validate_native_tool_calling_llm(_CapStub(bad))
    except ToolConfigurationError:
        rejected_truthy.append(type(bad).__name__)
boom_rejected = False
try:
    validate_native_tool_calling_llm(_CapStub(True, boom=True))
except ToolConfigurationError:
    boom_rejected = True
validate_native_tool_calling_llm(_CapStub(True))

storage_dir = Path(os.environ["CREWAI_STORAGE_DIR"])
CSV = b"region,val\\nNorth,10\\nSouth,20\\n"

with AnalyticalSession.from_csv(io.BytesIO(CSV), source_name="acct.csv") as session:
    # 3. Provider identity vs capability distinction
    llm_cfg = LLMConfig.from_mapping({
        "provider": "gemini",
        "model": "gemini-3.5-flash-lite",
        "api_key": "synthetic-offline-key-only",
    })
    with patch("google.genai.Client"):
        gemini_llm = build_crewai_llm(llm_cfg, storage_dir=storage_dir)
    validate_native_gemini_llm(gemini_llm)
    validate_native_tool_calling_llm(gemini_llm)

    from crewai.llms.base_llm import BaseLLM

    class _NonGeminiNativeCapable(BaseLLM):
        def __init__(self):
            super().__init__(model="other-provider")
        def supports_function_calling(self) -> bool:
            return True
        def call(self, messages, **kwargs):
            return "ok"

    other_llm = _NonGeminiNativeCapable()
    validate_native_tool_calling_llm(other_llm)  # capability-only passes
    other_provider_rejected = False
    try:
        validate_native_gemini_llm(other_llm)
    except LLMInitializationError:
        other_provider_rejected = True

    litellm_rejected = False
    gemini_llm.is_litellm = True
    try:
        validate_native_gemini_llm(gemini_llm)
    except LLMInitializationError as exc:
        litellm_rejected = exc.details.get("reason") == "unexpected_litellm_fallback"
    gemini_llm.is_litellm = False

    vertex_rejected = False
    gemini_llm.use_vertexai = True
    try:
        validate_native_gemini_llm(gemini_llm)
    except LLMInitializationError as exc:
        vertex_rejected = exc.details.get("reason") == "unexpected_vertexai_mode"
    gemini_llm.use_vertexai = False

    # 4. Monotonic _sync_usage_count prevents regression under interleaved concurrency
    cfg = ToolExecutionConfig(
        max_total_tool_calls=6,
        max_identical_calls=2,
        per_tool_limits=PerToolLimits(count_rows=3),
    )
    ctx = AnalyticalToolContext(session, config=cfg)
    tools = build_analytical_tools(ctx, storage_dir=storage_dir)
    count_tool = {t.name: t for t in tools}["count_rows"]

    # Admitted #1 -> admitted=1, current_usage_count=1
    json.loads(count_tool.run(filters=[{"column": "region", "op": "eq", "value": "North"}]))

    # Pause Thread 1 right after reading stale admitted=1 before acquiring _usage_lock
    orig_get_counters = ctx.get_counters
    t1_read = threading.Event()
    t1_release = threading.Event()
    paused_once = {"done": False}

    def _pausing_get_counters():
        res = orig_get_counters()
        if not paused_once["done"]:
            paused_once["done"] = True
            t1_read.set()
            t1_release.wait(timeout=10.0)
        return res

    ctx.get_counters = _pausing_get_counters
    t1 = threading.Thread(target=count_tool._sync_usage_count)
    t1.start()
    assert t1_read.wait(timeout=10.0)
    ctx.get_counters = orig_get_counters

    # While t1 holds stale admitted=1, execute admitted #2 -> current_usage_count becomes 2
    json.loads(count_tool.run(filters=[{"column": "region", "op": "eq", "value": "South"}]))
    usage_before_stale = count_tool.current_usage_count
    t1_release.set()
    t1.join(timeout=10.0)
    usage_after_stale = count_tool.current_usage_count

    # 5. Failed admitted attempt (#3) consumes per-tool limit and updates usage count
    fail_admitted = count_tool.run(
        filters=[{"column": "missing_col", "op": "eq", "value": "x"}]
    )
    usage_after_failed_admitted = count_tool.current_usage_count

    # 6. Tampering framework counter downward CANNOT authorize execution
    count_tool.current_usage_count = 0
    fail_after_tamper = count_tool.run()
    usage_resynced_after_tamper = count_tool.current_usage_count

    # 7. Recreating adapters CANNOT restore consumed per-tool budget
    recreated = {t.name: t for t in build_analytical_tools(ctx, storage_dir=storage_dir)}
    recreated_count = recreated["count_rows"]
    recreated_initial_usage = recreated_count.current_usage_count
    fail_recreated = recreated_count.run()

    print(json.dumps({
        "pre_import_rejected": pre_import_rejected,
        "crewai_loaded_before": crewai_loaded_before,
        "rejected_truthy_count": len(rejected_truthy),
        "boom_rejected": boom_rejected,
        "other_provider_rejected": other_provider_rejected,
        "litellm_rejected": litellm_rejected,
        "vertex_rejected": vertex_rejected,
        "usage_before_stale": usage_before_stale,
        "usage_after_stale": usage_after_stale,
        "fail_admitted_code": getattr(fail_admitted, "code", None),
        "usage_after_failed_admitted": usage_after_failed_admitted,
        "fail_after_tamper_code": getattr(fail_after_tamper, "code", None),
        "usage_resynced_after_tamper": usage_resynced_after_tamper,
        "recreated_initial_usage": recreated_initial_usage,
        "fail_recreated_code": getattr(fail_recreated, "code", None),
        "core_admitted": ctx.get_counters().admitted_attempts_by_tool["count_rows"],
        "core_per_tool_rejections": ctx.get_counters().per_tool_budget_rejections,
    }))
"""
    data = _run_isolated_python(tmp_path, code)
    assert data["pre_import_rejected"] is True
    assert data["crewai_loaded_before"] is False
    assert data["rejected_truthy_count"] == 7
    assert data["boom_rejected"] is True
    assert data["other_provider_rejected"] is True
    assert data["litellm_rejected"] is True
    assert data["vertex_rejected"] is True
    assert data["usage_before_stale"] == 2
    assert data["usage_after_stale"] == 2
    assert data["fail_admitted_code"] == "UNSUPPORTED_OPERATION"
    assert data["usage_after_failed_admitted"] == 3
    assert data["fail_after_tamper_code"] == "PER_TOOL_BUDGET_EXCEEDED"
    assert data["usage_resynced_after_tamper"] == 3
    assert data["recreated_initial_usage"] == 3
    assert data["fail_recreated_code"] == "PER_TOOL_BUDGET_EXCEEDED"
    assert data["core_admitted"] == 3
    assert data["core_per_tool_rejections"] == 2
