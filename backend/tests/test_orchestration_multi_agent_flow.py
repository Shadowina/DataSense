"""Real pinned-framework offline integration tests for Phase 3.6 Multi-Agent CrewAI Flow.

Exercises actual CrewAI `Flow`, `Agent`, `Task`, sequential `Crew`, native `GeminiCompletion`,
`build_budgeted_crewai_llm()`, `ProviderRequestBudget`, `StageScopedProviderBudget`,
`AnalyticalToolContext`, `AnalyticalSession`, all 4 real stage runners (`run_investigation_planner`,
`run_data_analyst_stage`, `run_verification_analyst_stage`, `run_report_generator_stage`),
and `run_multi_agent_investigation()`.

Mocks ONLY the external `google.genai.Client` boundary inside isolated child subprocesses with:
- Isolated temporary `LOCALAPPDATA` and `CREWAI_STORAGE_DIR` (zero repository artifacts).
- Scrubbed provider credentials and `DATASENSE_RUN_LIVE_LLM_TESTS=false`.
- Windows-safe external network/DNS guard (loopback-only for asyncio ProactorEventLoop).

Covers all 23 required offline integration scenarios from Phase 3.6 Section 23.
NOTE: Mocked-SDK offline tests verify orchestration contracts, acyclic routing, stage-scoped
budget reservations, resource ownership, handoff revalidation, chart validation, and accounting
only; they do NOT claim live Gemini execution or real-model analytical quality.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

BACKEND_SRC = str(Path(__file__).resolve().parents[1] / "src")
DUMMY_SECRET = "AIzaSy_DUMMY_FLOW_INTEGRATION_998877"

_FLOW_PREAMBLE = """
import io, json, os, re, socket, sys
from pathlib import Path
from unittest.mock import patch

net_attempts = []
_orig_cc = socket.create_connection
_orig_gai = socket.getaddrinfo
_orig_conn = socket.socket.connect

def _is_loopback(host):
    return str(host).lower() in ("127.0.0.1", "::1", "localhost", "")

def _g_cc(addr, *a, **kw):
    if not _is_loopback(addr[0]):
        net_attempts.append(("create_connection", addr))
        raise RuntimeError(f"Blocked external connection: {addr}")
    return _orig_cc(addr, *a, **kw)

def _g_gai(host, port, *a, **kw):
    if not _is_loopback(host):
        net_attempts.append(("getaddrinfo", (host, port)))
        raise RuntimeError(f"Blocked external DNS: {host}:{port}")
    return _orig_gai(host, port, *a, **kw)

def _g_conn(self, addr):
    if isinstance(addr, tuple) and len(addr) >= 1 and not _is_loopback(addr[0]):
        net_attempts.append(("connect", addr))
        raise RuntimeError(f"Blocked external connect: {addr}")
    return _orig_conn(self, addr)

socket.create_connection = _g_cc
socket.getaddrinfo = _g_gai
socket.socket.connect = _g_conn

storage_dir = Path(os.environ["CREWAI_STORAGE_DIR"])

from datasense.analytics import AnalyticalSession
from datasense.llm import (
    LLMConfig,
    ProviderRequestBudgetConfig,
)
from datasense.orchestration import (
    MultiAgentStageName,
    MultiAgentWorkflowConfig,
    MultiAgentWorkflowStatus,
    OrchestrationAuthenticationError,
    OrchestrationBudgetExceededError,
    OrchestrationContextOverflowError,
    OrchestrationIntegrityError,
    OrchestrationOutputError,
    OrchestrationPlanningError,
    OrchestrationProviderError,
    OrchestrationRateLimitError,
    OrchestrationStateError,
    OrchestrationTimeoutError,
    OrchestrationVerificationError,
    ReAnalysisAdmissionStatus,
    ReportAnswerCompleteness,
    ReportAnswerStatus,
    VerificationDecision,
    run_multi_agent_investigation,
)
from datasense.tools import (
    AnalyticalToolContext,
    AnalyticalToolName,
    ToolExecutionConfig,
)

assert "crewai" not in sys.modules
assert "google.genai" not in sys.modules

import httpx
from google.genai import errors as genai_errors
from google.genai import types as genai_types

SAMPLE_CSV = (
    "order_id,region,revenue,quantity\\n"
    "ORD-1,North,100.50,2\\n"
    "ORD-2,South,250.00,5\\n"
    "ORD-3,North,150.50,3\\n"
    "ORD-4,East,400.00,4\\n"
)

def _open_session(csv_text=SAMPLE_CSV):
    return AnalyticalSession.from_csv(io.BytesIO(csv_text.encode("utf-8")))

def _text_resp(payload):
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return genai_types.GenerateContentResponse(
        candidates=[
            genai_types.Candidate(
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part(text=text)],
                ),
                finish_reason="STOP",
            )
        ],
        usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
            prompt_token_count=40,
            candidates_token_count=30,
            total_token_count=70,
        ),
    )

def _fc_resp(name, args):
    return genai_types.GenerateContentResponse(
        candidates=[
            genai_types.Candidate(
                content=genai_types.Content(
                    role="model",
                    parts=[
                        genai_types.Part(
                            function_call=genai_types.FunctionCall(name=name, args=args)
                        )
                    ],
                ),
                finish_reason="STOP",
            )
        ],
        usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
            prompt_token_count=40,
            candidates_token_count=20,
            total_token_count=60,
        ),
    )

_EV_RE = re.compile(r'"evidence_id"\\s*:\\s*"([^"]+)"')

def _extract_evidence_ids(contents):
    found = []
    for c in contents or []:
        for p in getattr(c, "parts", None) or []:
            txt = getattr(p, "text", None)
            if isinstance(txt, str):
                for m in _EV_RE.findall(txt):
                    if m not in found:
                        found.append(m)
            fr = getattr(p, "function_response", None)
            if fr is not None:
                blob = json.dumps(fr.response or {}, default=str)
                for m in _EV_RE.findall(blob):
                    if m not in found:
                        found.append(m)
    return found

class _ScriptedGenAIClient:
    def __init__(self, handler):
        self._handler = handler
        self.calls = 0
        self.models = self
        self.aio = self

    def generate_content(self, *args, **kwargs):
        self.calls += 1
        return self._handler(self.calls, args, kwargs)

    def count_tokens(self, *args, **kwargs):
        self.calls += 1
        return genai_types.CountTokensResponse(total_tokens=100)

    def generate_content_stream(self, *args, **kwargs):
        raise AssertionError("Streaming must never be invoked")

def _plan_exec_two_steps():
    return {
        "plan_status": "executable",
        "objective": "Count total orders and compute total revenue by region.",
        "steps": [
            {
                "step_id": "step_count",
                "purpose": "Count all orders in the dataset.",
                "operation": "count_rows",
                "required_columns": [],
                "expected_output_type": "scalar_value",
                "depends_on": [],
                "filter_columns": [],
                "notes": None,
            },
            {
                "step_id": "step_agg",
                "purpose": "Compute sum of revenue grouped by region.",
                "operation": "grouped_aggregation",
                "required_columns": ["region", "revenue"],
                "expected_output_type": "tabular_cell",
                "depends_on": ["step_count"],
                "filter_columns": [],
                "notes": None,
            },
        ],
        "limitations": ["Dataset contains four sample orders."],
        "clarification_request": None,
        "unsupported_reason": None,
    }

def _llm_cfg():
    return LLMConfig(api_key=os.environ["TEST_DUMMY_KEY"])
"""


def _run_subprocess(tmp_path: Path, body: str) -> None:
    env = dict(os.environ)
    for key in (
        "CREWAI_DISABLE_TELEMETRY",
        "CREWAI_TRACING_ENABLED",
        "OTEL_SDK_DISABLED",
        "PYTHON_DOTENV_DISABLED",
        "CREWAI_DISABLE_VERSION_CHECK",
        "CREWAI_STORAGE_DIR",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "GOOGLE_GENAI_USE_VERTEXAI",
        "LLM_API_KEY",
        "CREWAI_USER_PAT",
    ):
        env.pop(key, None)
    env["DATASENSE_RUN_LIVE_LLM_TESTS"] = "false"
    env["TEST_DUMMY_KEY"] = DUMMY_SECRET
    local_appdata = tmp_path / "local_appdata"
    local_appdata.mkdir(parents=True, exist_ok=True)
    storage_dir = tmp_path / "crewai_storage"
    storage_dir.mkdir(parents=True, exist_ok=True)
    env["LOCALAPPDATA"] = str(local_appdata)
    env["CREWAI_STORAGE_DIR"] = str(storage_dir)
    env["PYTHONPATH"] = BACKEND_SRC

    script = _FLOW_PREAMBLE + "\n" + body + "\nassert not net_attempts, net_attempts\n"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed (exit {proc.returncode}).\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_flow_happy_path_short_circuits_and_consecutive_sessions(tmp_path: Path) -> None:
    """Scenarios 1, 2, 3, and 21: 1-round happy path with chart, Planner clarification &
    unsupported short-circuits, and consecutive investigations on the same caller-owned session."""
    body = """
session = _open_session()
try:
    # --- Scenario 1: Successful 1-round workflow with verified findings and bar chart ---
    ev_seen = []
    def h_one_round(call_no, args, kwargs):
        contents = kwargs.get("contents", args)
        eids = _extract_evidence_ids(contents)
        for e in eids:
            if e not in ev_seen:
                ev_seen.append(e)
        if call_no == 1:
            return _text_resp(_plan_exec_two_steps())
        if call_no == 2:
            return _fc_resp("count_rows", {})
        if call_no == 3:
            return _fc_resp(
                "grouped_aggregation",
                {
                    "group_by": ["region"],
                    "aggregations": [{"op": "sum", "column": "revenue", "alias": "total_revenue"}],
                    "order_by": [{"column": "total_revenue", "direction": "desc"}],
                },
            )
        if call_no == 4:
            ev_count, ev_agg = ev_seen[0], ev_seen[1]
            return _text_resp({
                "answer_status": "answered",
                "candidate_claims": [
                    {
                        "claim_type": "scalar_value",
                        "label": "Total order count",
                        "evidence_id": ev_count,
                        "column": "row_count",
                        "value_type": "int",
                        "claimed_value": 4,
                    },
                    {
                        "claim_type": "tabular_cell",
                        "label": "East total revenue",
                        "evidence_id": ev_agg,
                        "column": "total_revenue",
                        "row_key_column": "region",
                        "row_key_value": "East",
                        "value_type": "float",
                        "claimed_value": 400.0,
                    },
                ],
                "executed_step_ids": ["step_count", "step_agg"],
                "skipped_step_ids": [],
                "unanswered_aspects": [],
                "unverified_narrative": "There are 4 orders and East leads revenue at 400.0.",
                "limitations": ["Sample dataset has 4 rows."],
            })
        if call_no == 5:
            return _text_resp({
                "decision": "accept",
                "accepted_finding_refs": [
                    {"round_number": 1, "finding_id": "F1"},
                    {"round_number": 1, "finding_id": "F2"},
                ],
                "excluded_findings": [],
                "relevance_assessment": "Both findings answer order count and revenue.",
                "methodology_assessment": "Deterministic row count and grouped sum used.",
                "completeness_assessment": "Complete answer for the question.",
                "causal_overclaim_detected": False,
                "identified_gaps": [],
                "identified_limitations": ["Small sample size."],
                "reanalysis_request": None,
            })
        if call_no == 6:
            ev_agg = ev_seen[1]
            return _text_resp({
                "title": "Regional Revenue Overview",
                "executive_summary": "The dataset has 4 orders; East leads with 400.0 revenue.",
                "methodology_summary": "Row counting and grouped revenue aggregation by region.",
                "referenced_finding_refs": [
                    {"round_number": 1, "finding_id": "F2"},
                    {"round_number": 1, "finding_id": "F1"},
                ],
                "interpretations": ["East leads total revenue among the three regions."],
                "suggested_limitations": ["Small four-order dataset."],
                "suggested_follow_ups": ["Compare average order value per region."],
                "chart_specs": [
                    {
                        "chart_id": "rev_by_region",
                        "chart_type": "bar",
                        "evidence_id": ev_agg,
                        "x_column": "region",
                        "y_column": "total_revenue",
                        "series_column": None,
                        "title": "Total Revenue by Region",
                        "x_label": "Region",
                        "y_label": "Total Revenue",
                        "description": "Bar chart comparing summed revenue across regions.",
                    }
                ],
            })
        raise AssertionError(f"Unexpected SDK call #{call_no}")

    fake = _ScriptedGenAIClient(h_one_round)
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake):
        st1 = run_multi_agent_investigation(
            session,
            "How many orders are there and what is total revenue by region?",
            llm_config=_llm_cfg(),
            storage_dir=storage_dir,
        )

    assert not session.is_closed
    assert st1.status is MultiAgentWorkflowStatus.COMPLETED
    assert st1.answer_status is ReportAnswerStatus.ANSWERED
    assert st1.answer_completeness is ReportAnswerCompleteness.COMPLETE
    assert st1.reanalysis_rounds_executed == 0
    assert st1.report is not None
    assert len(st1.report.verified_findings) == 2
    assert len(st1.report.validated_chart_specs) == 1
    chart_pts = st1.get_chart_data("rev_by_region")
    assert chart_pts is not None and len(chart_pts) == 3
    assert st1.get_evidence(ev_seen[0]) is not None
    assert st1.get_evidence(ev_seen[1]) is not None
    assert [s.stage for s in st1.stage_summaries] == [
        MultiAgentStageName.INITIALIZE,
        MultiAgentStageName.PLANNER,
        MultiAgentStageName.ANALYST_ROUND_1,
        MultiAgentStageName.VERIFIER_ROUND_1,
        MultiAgentStageName.REPORTER,
        MultiAgentStageName.FINALIZE,
    ]
    assert fake.calls == 6
    assert st1.metrics is not None
    assert st1.metrics.provider_counters.attempted_requests == 6
    assert st1.metrics.provider_counters.succeeded_requests == 6
    assert st1.metrics.provider_counters.in_flight_requests == 0
    assert st1.metrics.tool_calls_admitted == 2
    assert st1.metrics.evidence_record_count == 2
    assert st1.metrics.retained_report_evidence_count == 2
    assert st1.metrics.native_tool_calling_verified is True

    # --- Scenario 2: Planner clarification short-circuit (1 SDK call, 0 tools) ---
    fake_clar = _ScriptedGenAIClient(
        lambda n, a, kw: _text_resp({
            "plan_status": "needs_clarification",
            "objective": "Clarify performance metric.",
            "steps": [],
            "limitations": ["Metric name 'performance' is ambiguous."],
            "clarification_request": "Specify whether performance means revenue or quantity.",
            "unsupported_reason": None,
        })
    )
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_clar):
        st_clar = run_multi_agent_investigation(
            session,
            "Which region has the best performance?",
            llm_config=_llm_cfg(),
            storage_dir=storage_dir,
        )
    assert not session.is_closed
    assert fake_clar.calls == 1
    assert st_clar.status is MultiAgentWorkflowStatus.COMPLETED
    assert st_clar.answer_status is ReportAnswerStatus.NEEDS_CLARIFICATION
    assert st_clar.answer_completeness is ReportAnswerCompleteness.INSUFFICIENT
    assert st_clar.report is not None
    assert st_clar.report.rounds_analyzed == 0
    assert st_clar.report.effective_verification_decision is None
    assert st_clar.report.report_generation_mode == "deterministic_non_answer"
    assert st_clar.report.verified_findings == ()
    assert st_clar.report.evidence_records == ()
    assert st_clar.report.unverified_commentary.planner_clarification_request == (
        "Specify whether performance means revenue or quantity."
    )
    assert st_clar.metrics is not None
    assert st_clar.metrics.tool_calls_admitted == 0
    assert st_clar.metrics.evidence_record_count == 0
    assert [s.stage for s in st_clar.stage_summaries] == [
        MultiAgentStageName.INITIALIZE,
        MultiAgentStageName.PLANNER,
        MultiAgentStageName.PLANNER_NON_ANSWER,
        MultiAgentStageName.FINALIZE,
    ]

    # --- Scenario 3: Planner unsupported short-circuit (1 SDK call, 0 tools) ---
    fake_unsup = _ScriptedGenAIClient(
        lambda n, a, kw: _text_resp({
            "plan_status": "unsupported",
            "objective": "Assess churn.",
            "steps": [],
            "limitations": ["No churn column registered."],
            "clarification_request": None,
            "unsupported_reason": "Dataset does not contain customer churn labels.",
        })
    )
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_unsup):
        st_unsup = run_multi_agent_investigation(
            session,
            "What is our customer churn rate?",
            llm_config=_llm_cfg(),
            storage_dir=storage_dir,
        )
    assert fake_unsup.calls == 1
    assert st_unsup.status is MultiAgentWorkflowStatus.COMPLETED
    assert st_unsup.answer_status is ReportAnswerStatus.UNSUPPORTED
    assert st_unsup.report is not None
    assert st_unsup.report.rounds_analyzed == 0
    assert st_unsup.report.effective_verification_decision is None
    assert st_unsup.report.unverified_commentary.planner_unsupported_reason == (
        "Dataset does not contain customer churn labels."
    )

    # --- Scenario 21: Consecutive investigation on same session (zero cross-run leakage!) ---
    ev_seen_2 = []
    def h_second_run(call_no, args, kwargs):
        for e in _extract_evidence_ids(kwargs.get("contents", args)):
            if e not in ev_seen_2:
                ev_seen_2.append(e)
        if call_no == 1:
            return _text_resp({
                "plan_status": "executable",
                "objective": "Count total orders.",
                "steps": [{
                    "step_id": "step_count",
                    "purpose": "Count rows.",
                    "operation": "count_rows",
                    "required_columns": [],
                    "expected_output_type": "scalar_value",
                    "depends_on": [],
                    "filter_columns": [],
                    "notes": None,
                }],
                "limitations": [],
                "clarification_request": None,
                "unsupported_reason": None,
            })
        if call_no == 2:
            return _fc_resp("count_rows", {})
        if call_no == 3:
            return _text_resp({
                "answer_status": "answered",
                "candidate_claims": [{
                    "claim_type": "scalar_value",
                    "label": "Order count",
                    "evidence_id": ev_seen_2[0],
                    "column": "row_count",
                    "value_type": "int",
                    "claimed_value": 4,
                }],
                "executed_step_ids": ["step_count"],
                "skipped_step_ids": [],
                "unanswered_aspects": [],
                "unverified_narrative": "There are 4 orders.",
                "limitations": [],
            })
        if call_no == 4:
            return _text_resp({
                "decision": "accept",
                "accepted_finding_refs": [{"round_number": 1, "finding_id": "F1"}],
                "excluded_findings": [],
                "relevance_assessment": "Answers order count.",
                "methodology_assessment": "Row count tool used.",
                "completeness_assessment": "Complete.",
                "causal_overclaim_detected": False,
                "identified_gaps": [],
                "identified_limitations": [],
                "reanalysis_request": None,
            })
        if call_no == 5:
            return _text_resp({
                "title": "Order Count",
                "executive_summary": "There are 4 orders.",
                "methodology_summary": "Counted all rows.",
                "referenced_finding_refs": [{"round_number": 1, "finding_id": "F1"}],
                "interpretations": [],
                "suggested_limitations": [],
                "suggested_follow_ups": [],
                "chart_specs": [],
            })
        raise AssertionError(f"Unexpected call {call_no}")

    fake2 = _ScriptedGenAIClient(h_second_run)
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake2):
        st2 = run_multi_agent_investigation(
            session,
            "How many total orders exist?",
            llm_config=_llm_cfg(),
            storage_dir=storage_dir,
        )
    assert not session.is_closed
    assert st2.status is MultiAgentWorkflowStatus.COMPLETED
    assert st2.metrics is not None and st2.metrics.evidence_record_count == 1
    assert st2.get_evidence(ev_seen[1]) is None  # Evidence from run 1 never leaks into run 2!
    assert st2.get_evidence(ev_seen_2[0]) is not None
finally:
    session.close()
"""
    _run_subprocess(tmp_path, body)


def test_flow_two_round_reanalysis_and_denial_policies(tmp_path: Path) -> None:
    """Scenarios 4, 5, 6, and 7: Successful 2-round workflow with overlapping local F1 IDs,
    Round 2 denied by provider reservations, Round 2 denied by tool budget, and Round 2
    further-analysis request denied cleanly."""
    body = """
session = _open_session()
try:
    def _reanalysis_plan_req():
        return {
            "objective": "Compute descriptive statistics for quantity.",
            "proposed_steps": [{
                "step_id": "step_qty",
                "purpose": "Descriptive stats on quantity.",
                "operation": "filtered_descriptive_stats",
                "required_columns": ["quantity"],
                "expected_output_type": "distribution",
                "depends_on": [],
                "filter_columns": [],
                "notes": None,
            }],
            "target_step_ids": ["step_count"],
            "additional_checks": ["Check average quantity across orders."],
            "reason": "Quantity distribution was not yet computed.",
        }

    # --- Scenarios 4 & 7: 2-round workflow with overlapping (1, F1) & (2, F1) AND Round 2
    # further-analysis request deterministically denied (no 3rd round!) ---
    ev_seen = []
    def h_two_round(call_no, args, kwargs):
        for e in _extract_evidence_ids(kwargs.get("contents", args)):
            if e not in ev_seen:
                ev_seen.append(e)
        if call_no == 1:  # Planner
            return _text_resp({
                "plan_status": "executable",
                "objective": "Count orders first.",
                "steps": [{
                    "step_id": "step_count",
                    "purpose": "Count rows.",
                    "operation": "count_rows",
                    "required_columns": [],
                    "expected_output_type": "scalar_value",
                    "depends_on": [],
                    "filter_columns": [],
                    "notes": None,
                }],
                "limitations": [],
                "clarification_request": None,
                "unsupported_reason": None,
            })
        if call_no == 2:  # Analyst Rd 1 tool call
            return _fc_resp("count_rows", {})
        if call_no == 3:  # Analyst Rd 1 final -> (1, F1)
            return _text_resp({
                "answer_status": "answered",
                "candidate_claims": [{
                    "claim_type": "scalar_value",
                    "label": "Total order count",
                    "evidence_id": ev_seen[0],
                    "column": "row_count",
                    "value_type": "int",
                    "claimed_value": 4,
                }],
                "executed_step_ids": ["step_count"],
                "skipped_step_ids": [],
                "unanswered_aspects": ["Average quantity not yet checked."],
                "unverified_narrative": "There are 4 orders; quantity was not yet analyzed.",
                "limitations": [],
            })
        if call_no == 4:  # Verifier Rd 1 -> REQUEST_REANALYSIS (admitted! 16-4=12 >= 8)
            return _text_resp({
                "decision": "request_reanalysis",
                "accepted_finding_refs": [{"round_number": 1, "finding_id": "F1"}],
                "excluded_findings": [],
                "relevance_assessment": "Count is relevant but quantity stats are missing.",
                "methodology_assessment": "Need descriptive stats on quantity.",
                "completeness_assessment": "Partial without quantity.",
                "causal_overclaim_detected": False,
                "identified_gaps": ["Missing quantity statistics."],
                "identified_limitations": [],
                "reanalysis_request": _reanalysis_plan_req(),
            })
        if call_no == 5:  # Analyst Rd 2 tool call (reuses same tool_context!)
            return _fc_resp("filtered_descriptive_stats", {"column": "quantity"})
        if call_no == 6:  # Analyst Rd 2 final -> (2, F1) overlapping local ID!
            return _text_resp({
                "answer_status": "answered",
                "candidate_claims": [{
                    "claim_type": "scalar_value",
                    "label": "Mean quantity",
                    "evidence_id": ev_seen[1],
                    "column": "mean_val",
                    "value_type": "float",
                    "claimed_value": 3.5,
                }],
                "executed_step_ids": ["step_qty"],
                "skipped_step_ids": [],
                "unanswered_aspects": [],
                "unverified_narrative": "Mean quantity is 3.5.",
                "limitations": [],
            })
        if call_no == 7:  # Verifier Rd 2 tries to request 3rd round -> MUST BE DENIED cleanly!
            return _text_resp({
                "decision": "request_reanalysis",
                "accepted_finding_refs": [
                    {"round_number": 1, "finding_id": "F1"},
                    {"round_number": 2, "finding_id": "F1"},
                ],
                "excluded_findings": [],
                "relevance_assessment": "Round 1 count and Round 2 quantity are relevant.",
                "methodology_assessment": "Both rounds used approved deterministic operations.",
                "completeness_assessment": "Answers both count and mean quantity.",
                "causal_overclaim_detected": False,
                "identified_gaps": [],
                "identified_limitations": [],
                "reanalysis_request": _reanalysis_plan_req(),
            })
        if call_no == 8:  # Reporter (receives BOTH (1, F1) and (2, F1) + Round 2 denial caveat!)
            return _text_resp({
                "title": "Orders and Quantity Summary",
                "executive_summary": "The dataset has 4 orders with mean quantity 3.5.",
                "methodology_summary": "Two analytical rounds: row count and quantity statistics.",
                "referenced_finding_refs": [
                    {"round_number": 1, "finding_id": "F1"},
                    {"round_number": 2, "finding_id": "F1"},
                ],
                "interpretations": ["Mean order quantity across the 4 orders is 3.5."],
                "suggested_limitations": [],
                "suggested_follow_ups": [],
                "chart_specs": [],
            })
        raise AssertionError(f"Unexpected call {call_no}")

    fake_2r = _ScriptedGenAIClient(h_two_round)
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_2r):
        st_2r = run_multi_agent_investigation(
            session,
            "How many orders exist and what is the average quantity?",
            llm_config=_llm_cfg(),
            storage_dir=storage_dir,
        )
    assert fake_2r.calls == 8
    assert st_2r.status is MultiAgentWorkflowStatus.COMPLETED
    assert st_2r.answer_status is ReportAnswerStatus.ANSWERED
    assert st_2r.reanalysis_rounds_executed == 1
    assert st_2r.current_round == 2
    assert st_2r.plan is not None and st_2r.reanalysis_plan is not None
    assert len(st_2r.verification_history) == 2
    vh0, vh1 = st_2r.verification_history
    assert vh0.admission_decision.status is ReAnalysisAdmissionStatus.ADMITTED
    assert vh1.admission_decision.status is ReAnalysisAdmissionStatus.DENIED
    assert "max_reanalysis_rounds_reached" in vh1.admission_decision.denial_reasons
    assert st_2r.verification_history[1].effective_decision is VerificationDecision.ACCEPT
    assert st_2r.report is not None
    assert st_2r.report.rounds_analyzed == 2
    refs = [f.composite_finding_ref for f in st_2r.report.verified_findings]
    assert refs == [(1, "F1"), (2, "F1")]
    assert any("Re-analysis denied:" in lim for lim in st_2r.report.deterministic_limitations)
    assert [s.stage for s in st_2r.stage_summaries] == [
        MultiAgentStageName.INITIALIZE,
        MultiAgentStageName.PLANNER,
        MultiAgentStageName.ANALYST_ROUND_1,
        MultiAgentStageName.VERIFIER_ROUND_1,
        MultiAgentStageName.ANALYST_ROUND_2,
        MultiAgentStageName.VERIFIER_ROUND_2,
        MultiAgentStageName.REPORTER,
        MultiAgentStageName.FINALIZE,
    ]
    assert st_2r.metrics is not None
    assert st_2r.metrics.provider_counters.attempted_requests == 8
    assert st_2r.metrics.tool_calls_admitted == 2
    assert st_2r.metrics.evidence_record_count == 2

    # --- Scenario 5: Re-analysis denied by conservative provider reservation (< 8 remaining) ---
    # Global cap = 10: Planner(1) + Analyst Rd1(2) + Verifier Rd1(1) = 4 used -> 6 remaining < 8!
    ev_s5 = []
    def h_deny_provider(call_no, args, kwargs):
        for e in _extract_evidence_ids(kwargs.get("contents", args)):
            if e not in ev_s5:
                ev_s5.append(e)
        if call_no <= 4:
            return h_two_round(call_no, args, kwargs) if call_no != 3 else _text_resp({
                "answer_status": "answered",
                "candidate_claims": [{
                    "claim_type": "scalar_value",
                    "label": "Total order count",
                    "evidence_id": ev_s5[0],
                    "column": "row_count",
                    "value_type": "int",
                    "claimed_value": 4,
                }],
                "executed_step_ids": ["step_count"],
                "skipped_step_ids": [],
                "unanswered_aspects": ["Quantity not checked."],
                "unverified_narrative": "4 orders.",
                "limitations": [],
            })
        if call_no == 5:  # Goes straight to Reporter (NO Round 2!)
            return _text_resp({
                "title": "Partial Order Count Report",
                "executive_summary": "Found 4 orders; re-analysis denied by provider budget.",
                "methodology_summary": "One round of row counting.",
                "referenced_finding_refs": [{"round_number": 1, "finding_id": "F1"}],
                "interpretations": [],
                "suggested_limitations": [],
                "suggested_follow_ups": [],
                "chart_specs": [],
            })
        raise AssertionError(f"Unexpected call {call_no}")

    fake_s5 = _ScriptedGenAIClient(h_deny_provider)
    cfg_s5 = MultiAgentWorkflowConfig(
        provider_budget=ProviderRequestBudgetConfig(max_provider_requests=10),
    )
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_s5):
        st_s5 = run_multi_agent_investigation(
            session,
            "How many orders exist and what is mean quantity?",
            config=cfg_s5,
            llm_config=_llm_cfg(),
            storage_dir=storage_dir,
        )
    assert fake_s5.calls == 5
    assert st_s5.status is MultiAgentWorkflowStatus.COMPLETED
    assert st_s5.reanalysis_rounds_executed == 0
    adm_s5 = st_s5.verification_history[0].admission_decision
    assert adm_s5.status is ReAnalysisAdmissionStatus.DENIED
    assert "insufficient_provider_budget" in adm_s5.denial_reasons
    assert st_s5.report is not None
    assert any("Re-analysis denied:" in lim for lim in st_s5.report.deterministic_limitations)

    # --- Scenario 6: Re-analysis denied by exhausted total tool budget ---
    ev_s6 = []
    def h_deny_tool(call_no, args, kwargs):
        for e in _extract_evidence_ids(kwargs.get("contents", args)):
            if e not in ev_s6:
                ev_s6.append(e)
        if call_no == 3:
            return _text_resp({
                "answer_status": "answered",
                "candidate_claims": [{
                    "claim_type": "scalar_value",
                    "label": "Total order count",
                    "evidence_id": ev_s6[0],
                    "column": "row_count",
                    "value_type": "int",
                    "claimed_value": 4,
                }],
                "executed_step_ids": ["step_count"],
                "skipped_step_ids": [],
                "unanswered_aspects": ["Quantity not checked."],
                "unverified_narrative": "4 orders.",
                "limitations": [],
            })
        return h_deny_provider(call_no, args, kwargs)

    fake_s6 = _ScriptedGenAIClient(h_deny_tool)
    cfg_s6 = MultiAgentWorkflowConfig(
        tool_execution=ToolExecutionConfig(max_total_tool_calls=1),
    )
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_s6):
        st_s6 = run_multi_agent_investigation(
            session,
            "How many orders exist and what is mean quantity?",
            config=cfg_s6,
            llm_config=_llm_cfg(),
            storage_dir=storage_dir,
        )
    assert fake_s6.calls == 5
    assert st_s6.status is MultiAgentWorkflowStatus.COMPLETED
    assert st_s6.reanalysis_rounds_executed == 0
    adm_s6 = st_s6.verification_history[0].admission_decision
    assert "insufficient_total_tool_budget" in adm_s6.denial_reasons
finally:
    session.close()
"""
    _run_subprocess(tmp_path, body)


def test_flow_insufficient_evidence_zero_sdk_non_answer_and_partial_claim_rejection(
    tmp_path: Path,
) -> None:
    """Scenarios 8, 9, and 11: Insufficient evidence with accepted partial findings,
    zero-finding deterministic non-answer on exhausted settled budget (0 Reporter SDK calls),
    and invalid Analyst claim isolated while valid claim succeeds."""
    body = """
session = _open_session()
try:
    def _single_step_plan():
        return {
            "plan_status": "executable",
            "objective": "Count total orders.",
            "steps": [{
                "step_id": "step_count",
                "purpose": "Count rows.",
                "operation": "count_rows",
                "required_columns": [],
                "expected_output_type": "scalar_value",
                "depends_on": [],
                "filter_columns": [],
                "notes": None,
            }],
            "limitations": [],
            "clarification_request": None,
            "unsupported_reason": None,
        }

    # --- Scenarios 8 & 11: 1 wrong claim rejected + 1 valid claim accepted ->
    # INSUFFICIENT_EVIDENCE with accepted partial finding (model-assisted Reporter) ---
    ev_s8 = []
    def h_partial(call_no, args, kwargs):
        for e in _extract_evidence_ids(kwargs.get("contents", args)):
            if e not in ev_s8:
                ev_s8.append(e)
        if call_no == 1:
            return _text_resp(_single_step_plan())
        if call_no == 2:
            return _fc_resp("count_rows", {})
        if call_no == 3:
            return _text_resp({
                "answer_status": "answered",
                "candidate_claims": [
                    {
                        "claim_type": "scalar_value",
                        "label": "Wrong order count",
                        "evidence_id": ev_s8[0],
                        "column": "row_count",
                        "value_type": "int",
                        "claimed_value": 999,
                    },
                    {
                        "claim_type": "scalar_value",
                        "label": "Verified order count",
                        "evidence_id": ev_s8[0],
                        "column": "row_count",
                        "value_type": "int",
                        "claimed_value": 4,
                    },
                ],
                "executed_step_ids": ["step_count"],
                "skipped_step_ids": [],
                "unanswered_aspects": ["Profit margin cannot be computed."],
                "unverified_narrative": "Count is 4.",
                "limitations": [],
            })
        if call_no == 4:
            return _text_resp({
                "decision": "insufficient_evidence",
                "accepted_finding_refs": [{"round_number": 1, "finding_id": "F1"}],
                "excluded_findings": [],
                "relevance_assessment": "Order count is relevant context only.",
                "methodology_assessment": "Row count verified; profit columns absent.",
                "completeness_assessment": "Insufficient to answer profit question.",
                "causal_overclaim_detected": False,
                "identified_gaps": ["Missing cost/profit columns."],
                "identified_limitations": [],
                "reanalysis_request": None,
            })
        if call_no == 5:
            return _text_resp({
                "title": "Partial Evidence Report",
                "executive_summary": "Order count (4) verified; profit cannot be answered.",
                "methodology_summary": "Counted orders; missing cost data blocked profit calc.",
                "referenced_finding_refs": [{"round_number": 1, "finding_id": "F1"}],
                "interpretations": [],
                "suggested_limitations": [],
                "suggested_follow_ups": ["Provide unit cost data."],
                "chart_specs": [],
            })
        raise AssertionError(f"Unexpected call {call_no}")

    fake_s8 = _ScriptedGenAIClient(h_partial)
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_s8):
        st_s8 = run_multi_agent_investigation(
            session,
            "What is our order count and net profit margin?",
            llm_config=_llm_cfg(),
            storage_dir=storage_dir,
        )
    assert fake_s8.calls == 5
    assert st_s8.status is MultiAgentWorkflowStatus.COMPLETED
    assert st_s8.answer_status is ReportAnswerStatus.INSUFFICIENT_EVIDENCE
    assert st_s8.answer_completeness is ReportAnswerCompleteness.INSUFFICIENT
    assert st_s8.report is not None
    assert st_s8.report.report_generation_mode == "model_assisted"
    assert len(st_s8.report.verified_findings) == 1
    assert st_s8.report.verified_findings[0].finding.verified_value == 4
    analyst_summary = [
        s for s in st_s8.stage_summaries if s.stage is MultiAgentStageName.ANALYST_ROUND_1
    ][0]
    assert analyst_summary.accepted_finding_count == 1
    assert analyst_summary.rejected_claim_count == 1

    # --- Scenario 9: Zero-finding deterministic non-answer with EXHAUSTED settled budget! ---
    # Global cap = 4: Planner(1) + Analyst Rd1(2) + Verifier Rd1(1) = 4/4 (remaining = 0, settled!).
    # Reporter MUST take deterministic non-answer path with 0 SDK calls and SUCCEED!
    ev_s9 = []
    def h_zero_det(call_no, args, kwargs):
        for e in _extract_evidence_ids(kwargs.get("contents", args)):
            if e not in ev_s9:
                ev_s9.append(e)
        if call_no == 1:
            return _text_resp(_single_step_plan())
        if call_no == 2:
            return _fc_resp("count_rows", {})
        if call_no == 3:
            return _text_resp({
                "answer_status": "insufficient_evidence",
                "candidate_claims": [{
                    "claim_type": "scalar_value",
                    "label": "Wrong claim",
                    "evidence_id": ev_s9[0],
                    "column": "row_count",
                    "value_type": "int",
                    "claimed_value": 12345,
                }],
                "executed_step_ids": ["step_count"],
                "skipped_step_ids": [],
                "unanswered_aspects": ["No valid claim verified."],
                "unverified_narrative": "Unable to verify.",
                "limitations": [],
            })
        if call_no == 4:
            return _text_resp({
                "decision": "insufficient_evidence",
                "accepted_finding_refs": [],
                "excluded_findings": [],
                "relevance_assessment": "No verified findings available.",
                "methodology_assessment": "Candidate claim failed deterministic verification.",
                "completeness_assessment": "Insufficient.",
                "causal_overclaim_detected": False,
                "identified_gaps": ["No verified findings."],
                "identified_limitations": [],
                "reanalysis_request": None,
            })
        raise AssertionError(f"Reporter must not call SDK on zero-finding path (call {call_no})")

    fake_s9 = _ScriptedGenAIClient(h_zero_det)
    cfg_s9 = MultiAgentWorkflowConfig(
        provider_budget=ProviderRequestBudgetConfig(max_provider_requests=4),
        min_analyst_round1_requests=1,
        min_verifier_round1_reserve=1,
        min_reporter_reserve=0,
        max_reanalysis_rounds=0,
    )
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_s9):
        st_s9 = run_multi_agent_investigation(
            session,
            "Count orders.",
            config=cfg_s9,
            llm_config=_llm_cfg(),
            storage_dir=storage_dir,
        )
    assert fake_s9.calls == 4
    assert st_s9.status is MultiAgentWorkflowStatus.COMPLETED
    assert st_s9.answer_status is ReportAnswerStatus.INSUFFICIENT_EVIDENCE
    assert st_s9.report is not None
    assert st_s9.report.report_generation_mode == "deterministic_non_answer"
    assert st_s9.report.verified_findings == ()
    assert st_s9.report.evidence_records == ()
    assert st_s9.metrics is not None
    assert st_s9.metrics.provider_counters.attempted_requests == 4
    assert st_s9.metrics.provider_counters.max_provider_requests == 4
    assert st_s9.metrics.provider_counters.in_flight_requests == 0
    rep_summary = [s for s in st_s9.stage_summaries if s.stage is MultiAgentStageName.REPORTER][0]
    assert rep_summary.provider_requests_attempted == 0
    assert rep_summary.provider_allowance == 0
finally:
    session.close()
"""
    _run_subprocess(tmp_path, body)


def test_flow_stage_validation_and_integrity_failures(tmp_path: Path) -> None:
    """Scenarios 10, 12, 13, 14, and 18: Invalid Planner output, fatal Analyst integrity
    failure, invalid Verification Analyst output, invalid Reporter chart/finding ref, and
    native tool-calling downgrade."""
    body = """
session = _open_session()
try:
    # --- Scenario 10: Invalid Planner output (unknown column) ---
    fake_bad_plan = _ScriptedGenAIClient(
        lambda n, a, kw: _text_resp({
            "plan_status": "executable",
            "objective": "Inspect nonexistent column.",
            "steps": [{
                "step_id": "step_bad",
                "purpose": "Bad column.",
                "operation": "filtered_descriptive_stats",
                "required_columns": ["does_not_exist"],
                "expected_output_type": "distribution",
                "depends_on": [],
                "filter_columns": [],
                "notes": None,
            }],
            "limitations": [],
            "clarification_request": None,
            "unsupported_reason": None,
        })
    )
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_bad_plan):
        st_bad_plan = run_multi_agent_investigation(
            session, "Analyze nonexistent column.", llm_config=_llm_cfg(), storage_dir=storage_dir
        )
    assert st_bad_plan.status is MultiAgentWorkflowStatus.FAILED
    assert st_bad_plan.report is None
    assert st_bad_plan.failure is not None
    assert st_bad_plan.failure.error_type == "OrchestrationPlanningError"
    assert st_bad_plan.failure.reason == "unknown_required_column"
    assert not session.is_closed

    # --- Scenario 13: Invalid Verification Analyst output (unknown finding ref) ---
    ev_13 = []
    def h_bad_ver(call_no, args, kwargs):
        for e in _extract_evidence_ids(kwargs.get("contents", args)):
            if e not in ev_13:
                ev_13.append(e)
        if call_no == 1:
            return _text_resp(_plan_exec_two_steps())
        if call_no == 2:
            return _fc_resp("count_rows", {})
        if call_no == 3:
            return _text_resp({
                "answer_status": "answered",
                "candidate_claims": [{
                    "claim_type": "scalar_value",
                    "label": "Total orders",
                    "evidence_id": ev_13[0],
                    "column": "row_count",
                    "value_type": "int",
                    "claimed_value": 4,
                }],
                "executed_step_ids": ["step_count"],
                "skipped_step_ids": ["step_agg"],
                "unanswered_aspects": [],
                "unverified_narrative": "4 orders.",
                "limitations": [],
            })
        if call_no == 4:
            return _text_resp({
                "decision": "accept",
                "accepted_finding_refs": [{"round_number": 1, "finding_id": "F99"}],
                "excluded_findings": [],
                "relevance_assessment": "Invalid ref.",
                "methodology_assessment": "Invalid ref.",
                "completeness_assessment": "Invalid ref.",
                "causal_overclaim_detected": False,
                "identified_gaps": [],
                "identified_limitations": [],
                "reanalysis_request": None,
            })
        raise AssertionError(f"Unexpected call {call_no}")

    fake_13 = _ScriptedGenAIClient(h_bad_ver)
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_13):
        st_13 = run_multi_agent_investigation(
            session, "Count orders.", llm_config=_llm_cfg(), storage_dir=storage_dir
        )
    assert st_13.status is MultiAgentWorkflowStatus.FAILED
    assert st_13.report is None
    assert st_13.failure is not None
    assert st_13.failure.error_type == "OrchestrationVerificationError"
    assert st_13.failure.reason == "invalid_finding_reference"
    assert st_13.metrics is not None and st_13.metrics.retained_report_evidence_count == 0

    # --- Scenario 14: Invalid Reporter chart (unknown column / non-numeric Y) ---
    ev_14 = []
    def h_bad_chart(call_no, args, kwargs):
        for e in _extract_evidence_ids(kwargs.get("contents", args)):
            if e not in ev_14:
                ev_14.append(e)
        if call_no <= 3:
            if call_no == 3:
                return _text_resp({
                    "answer_status": "answered",
                    "candidate_claims": [{
                        "claim_type": "scalar_value",
                        "label": "Total orders",
                        "evidence_id": ev_14[0],
                        "column": "row_count",
                        "value_type": "int",
                        "claimed_value": 4,
                    }],
                    "executed_step_ids": ["step_count"],
                    "skipped_step_ids": ["step_agg"],
                    "unanswered_aspects": [],
                    "unverified_narrative": "4 orders.",
                    "limitations": [],
                })
            return h_bad_ver(call_no, args, kwargs)
        if call_no == 4:
            return _text_resp({
                "decision": "accept",
                "accepted_finding_refs": [{"round_number": 1, "finding_id": "F1"}],
                "excluded_findings": [],
                "relevance_assessment": "Relevant.",
                "methodology_assessment": "Valid.",
                "completeness_assessment": "Complete.",
                "causal_overclaim_detected": False,
                "identified_gaps": [],
                "identified_limitations": [],
                "reanalysis_request": None,
            })
        if call_no == 5:
            return _text_resp({
                "title": "Bad Chart Report",
                "executive_summary": "Count is 4.",
                "methodology_summary": "Counted rows.",
                "referenced_finding_refs": [{"round_number": 1, "finding_id": "F1"}],
                "interpretations": [],
                "suggested_limitations": [],
                "suggested_follow_ups": [],
                "chart_specs": [{
                    "chart_id": "bad_chart",
                    "chart_type": "bar",
                    "evidence_id": ev_14[0],
                    "x_column": "missing_col",
                    "y_column": "row_count",
                    "series_column": None,
                    "title": "Bad",
                    "x_label": "X",
                    "y_label": "Y",
                    "description": None,
                }],
            })
        raise AssertionError(f"Unexpected call {call_no}")

    fake_14 = _ScriptedGenAIClient(h_bad_chart)
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_14):
        st_14 = run_multi_agent_investigation(
            session, "Count orders.", llm_config=_llm_cfg(), storage_dir=storage_dir
        )
    assert st_14.status is MultiAgentWorkflowStatus.FAILED
    assert st_14.report is None
    assert st_14.failure is not None
    assert st_14.failure.error_type == "OrchestrationVerificationError"
    assert st_14.get_evidence(ev_14[0]) is None

    # --- Scenario 12: Fatal Analyst integrity failure (corrupt retained EvidenceRecord) ---
    orig_get_ev = AnalyticalToolContext.get_evidence
    def _corrupt_get_ev(self, evidence_id):
        rec = orig_get_ev(self, evidence_id)
        if rec is not None:
            return rec.model_copy(update={"dataset_fingerprint": "corrupted_fp_999"})
        return None

    ev_12 = []
    def h_corrupt(call_no, args, kwargs):
        for e in _extract_evidence_ids(kwargs.get("contents", args)):
            if e not in ev_12:
                ev_12.append(e)
        if call_no == 3:
            return _text_resp({
                "answer_status": "answered",
                "candidate_claims": [{
                    "claim_type": "scalar_value",
                    "label": "Total orders",
                    "evidence_id": ev_12[0],
                    "column": "row_count",
                    "value_type": "int",
                    "claimed_value": 4,
                }],
                "executed_step_ids": ["step_count"],
                "skipped_step_ids": ["step_agg"],
                "unanswered_aspects": [],
                "unverified_narrative": "4 orders.",
                "limitations": [],
            })
        return h_bad_ver(call_no, args, kwargs)

    fake_12 = _ScriptedGenAIClient(h_corrupt)
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_12), patch.object(
        AnalyticalToolContext, "get_evidence", _corrupt_get_ev
    ):
        st_12 = run_multi_agent_investigation(
            session, "Count orders.", llm_config=_llm_cfg(), storage_dir=storage_dir
        )
    assert st_12.status is MultiAgentWorkflowStatus.FAILED
    assert st_12.report is None
    assert st_12.failure is not None
    assert st_12.failure.error_type == "OrchestrationIntegrityError"
    assert st_12.failure.reason == "evidence_dataset_mismatch"

    # --- Scenario 18: Mid-run native tool-calling downgrade detected ---
    fake_18 = _ScriptedGenAIClient(h_bad_ver)
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_18), patch(
        "datasense.orchestration.analyst_stage._check_native_execution_integrity",
        return_value=False,
    ):
        st_18 = run_multi_agent_investigation(
            session, "Count orders.", llm_config=_llm_cfg(), storage_dir=storage_dir
        )
    assert st_18.status is MultiAgentWorkflowStatus.FAILED
    assert st_18.report is None
    assert st_18.failure is not None
    assert st_18.failure.error_type == "OrchestrationIntegrityError"
    assert st_18.failure.reason == "native_tool_calling_downgraded"
    assert not session.is_closed
finally:
    session.close()
"""
    _run_subprocess(tmp_path, body)


def test_flow_budget_exhaustion_swallowed_failure_overflow_and_provider_errors(
    tmp_path: Path,
) -> None:
    """Scenarios 15, 16, 17, and 19: Stage-scoped budget exhaustion, framework-swallowed
    budget failure, fail-fast context overflow without summarization, and auth / rate-limit /
    timeout / generic provider errors (all sanitized, zero secret leakage)."""
    body = """
session = _open_session()
secret = os.environ["TEST_DUMMY_KEY"]
try:
    # --- Scenario 15: Actual stage-scoped budget exhaustion (Analyst Rd 1 cap = 2, global = 16) ---
    def h_stage_cap(call_no, args, kwargs):
        if call_no == 1:
            return _text_resp(_plan_exec_two_steps())
        # Analyst keeps calling tools until its stage cap of 2 blocks the 3rd attempt!
        if call_no == 2:
            return _fc_resp("count_rows", {})
        if call_no == 3:
            return _fc_resp(
                "grouped_aggregation",
                {
                    "group_by": ["region"],
                    "aggregations": [{"op": "sum", "column": "revenue", "alias": "total_revenue"}],
                },
            )
        raise AssertionError(f"Stage cap MUST block call #{call_no} BEFORE reaching SDK!")

    fake_15 = _ScriptedGenAIClient(h_stage_cap)
    cfg_15 = MultiAgentWorkflowConfig(
        provider_budget=ProviderRequestBudgetConfig(max_provider_requests=16),
        analyst_round1_max_provider_requests=2,
        min_analyst_round1_requests=2,
    )
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_15):
        st_15 = run_multi_agent_investigation(
            session,
            "Count and aggregate.",
            config=cfg_15,
            llm_config=_llm_cfg(),
            storage_dir=storage_dir,
        )
    assert fake_15.calls == 3  # 1 Planner + 2 Analyst (3rd Analyst call blocked before SDK!)
    assert st_15.status is MultiAgentWorkflowStatus.FAILED
    assert st_15.report is None
    assert st_15.failure is not None
    assert st_15.failure.error_type == "OrchestrationBudgetExceededError"
    assert st_15.failure.reason == "stage_provider_budget_exceeded"
    assert st_15.metrics is not None
    assert st_15.metrics.provider_counters.attempted_requests == 3
    assert st_15.metrics.provider_counters.blocked_requests == 1
    assert st_15.metrics.provider_counters.in_flight_requests == 0

    # --- Scenario 16a: Genuinely framework-swallowed provider budget failure ---
    # Analyst Round 1 cap = 2: call 1 Planner returns valid plan, call 2 Analyst calls count_rows
    # (1/2), call 3 Analyst returns plain prose (2/2). CrewAI's _structured_final_answer and
    # Converter.to_pydantic then attempt 4 further SDK calls (1 + 3) that are blocked by
    # StageScopedProviderBudget and swallowed inside CrewAI so crew.kickoff() returns normally;
    # run_data_analyst_stage()'s post-kickoff blocked_requests gate MUST fail closed with
    # OrchestrationBudgetExceededError (NOT misclassify as OrchestrationOutputError)!
    def h_swallowed_budget(call_no, args, kwargs):
        if call_no == 1:
            return _text_resp(_plan_exec_two_steps())
        if call_no == 2:
            return _fc_resp("count_rows", {})
        if call_no == 3:
            return _text_resp("There are 4 orders in total across all regions.")
        raise AssertionError(f"Budget must block swallowed conversion call #{call_no} before SDK!")

    fake_16a = _ScriptedGenAIClient(h_swallowed_budget)
    cfg_16a = MultiAgentWorkflowConfig(
        provider_budget=ProviderRequestBudgetConfig(max_provider_requests=16),
        analyst_round1_max_provider_requests=2,
        min_analyst_round1_requests=2,
    )
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_16a):
        st_16a = run_multi_agent_investigation(
            session,
            "Count orders.",
            config=cfg_16a,
            llm_config=_llm_cfg(),
            storage_dir=storage_dir,
        )
    assert fake_16a.calls == 3
    assert st_16a.status is MultiAgentWorkflowStatus.FAILED
    assert st_16a.report is None
    assert st_16a.failure is not None
    assert st_16a.failure.error_type == "OrchestrationBudgetExceededError"
    assert st_16a.failure.reason == "stage_provider_budget_exceeded"
    assert st_16a.metrics is not None
    assert st_16a.metrics.provider_counters.attempted_requests == 3
    assert st_16a.metrics.provider_counters.succeeded_requests == 3
    assert st_16a.metrics.provider_counters.blocked_requests == 4
    assert st_16a.metrics.provider_counters.in_flight_requests == 0

    # --- Scenario 16b: Ordinary invalid structured-output failure on native Planner call 1 ---
    # Zero-tool native GeminiCompletion fails JSON/Pydantic validation on call 1 with 0 blocked
    # budget requests, distinguishing invalid structured output from swallowed budget exhaustion.
    fake_16b = _ScriptedGenAIClient(lambda n, a, kw: _text_resp("not valid json plan at all"))
    cfg_16b = MultiAgentWorkflowConfig(planner_max_provider_requests=1)
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_16b):
        st_16b = run_multi_agent_investigation(
            session, "Count orders.", config=cfg_16b, llm_config=_llm_cfg(), storage_dir=storage_dir
        )
    assert fake_16b.calls == 1
    assert st_16b.status is MultiAgentWorkflowStatus.FAILED
    assert st_16b.report is None
    assert st_16b.failure is not None
    assert st_16b.failure.error_type == "OrchestrationOutputError"
    assert st_16b.failure.reason == "invalid_structured_output"
    assert st_16b.metrics is not None
    assert st_16b.metrics.provider_counters.attempted_requests == 1
    assert st_16b.metrics.provider_counters.blocked_requests == 0
    assert st_16b.metrics.provider_counters.in_flight_requests == 0

    # --- Scenario 17: Fail-fast context overflow without summarization retry ---
    def h_overflow(call_no, args, kwargs):
        if call_no == 1:
            raise genai_errors.ClientError(
                400,
                {"error": {"message": f"input token count exceeds maximum context {secret}"}},
            )
        raise AssertionError("Fail-fast overflow MUST NOT retry or summarize!")

    fake_17 = _ScriptedGenAIClient(h_overflow)
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_17):
        st_17 = run_multi_agent_investigation(
            session, "Count orders.", llm_config=_llm_cfg(), storage_dir=storage_dir
        )
    assert fake_17.calls == 1
    assert st_17.status is MultiAgentWorkflowStatus.FAILED
    assert st_17.failure is not None
    assert st_17.failure.error_type == "OrchestrationContextOverflowError"
    assert secret not in st_17.failure.message
    assert st_17.metrics is not None
    assert st_17.metrics.provider_counters.context_overflow_failures == 1

    # --- Scenario 19: Authentication, Rate-Limit, Timeout, and Provider errors ---
    cases = [
        (
            lambda n, a, kw: (_ for _ in ()).throw(
                genai_errors.ClientError(
                    401,
                    {"error": {"message": f"Invalid key {secret}", "status": "UNAUTHENTICATED"}},
                )
            ),
            OrchestrationAuthenticationError,
            "OrchestrationAuthenticationError",
        ),
        (
            lambda n, a, kw: (_ for _ in ()).throw(
                genai_errors.ClientError(
                    429,
                    {"error": {"message": f"Rate limit {secret}", "status": "RESOURCE_EXHAUSTED"}},
                )
            ),
            OrchestrationRateLimitError,
            "OrchestrationRateLimitError",
        ),
        (
            lambda n, a, kw: (_ for _ in ()).throw(httpx.ReadTimeout(f"timeout {secret}")),
            OrchestrationTimeoutError,
            "OrchestrationTimeoutError",
        ),
        (
            lambda n, a, kw: (_ for _ in ()).throw(
                genai_errors.ServerError(
                    500, {"error": {"message": f"internal {secret}", "status": "INTERNAL"}}
                )
            ),
            OrchestrationProviderError,
            "OrchestrationProviderError",
        ),
    ]
    for err_handler, expected_cls, expected_name in cases:
        # Cap planner at 1 so 429 doesn't burn retries unnecessarily in CrewAI retry loop.
        tight_cfg = MultiAgentWorkflowConfig(planner_max_provider_requests=1)
        fake_err = _ScriptedGenAIClient(err_handler)
        with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_err):
            st_err = run_multi_agent_investigation(
                session,
                "Count orders.",
                config=tight_cfg,
                llm_config=_llm_cfg(),
                storage_dir=storage_dir,
            )
        assert st_err.status is MultiAgentWorkflowStatus.FAILED
        assert st_err.failure is not None
        assert secret not in st_err.failure.message
        # For 429 with planner_max=1, CrewAI retry loop may hit budget OR surface 429.
        if expected_cls is OrchestrationRateLimitError:
            assert st_err.failure.error_type in (
                "OrchestrationRateLimitError",
                "OrchestrationBudgetExceededError",
            )
        else:
            assert st_err.failure.error_type == expected_name
            # Also verify raise_on_failure=True raises sanitized exception with __cause__ is None.
            fake_err2 = _ScriptedGenAIClient(err_handler)
            with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_err2):
                raised = None
                try:
                    run_multi_agent_investigation(
                        session,
                        "Count orders.",
                        config=tight_cfg,
                        llm_config=_llm_cfg(),
                        storage_dir=storage_dir,
                        raise_on_failure=True,
                    )
                except expected_cls as exc:
                    raised = exc
                assert raised is not None
                assert raised.__cause__ is None
                assert raised.__context__ is None
                assert secret not in str(raised)

    # Confirm 429 classifies as OrchestrationRateLimitError when retries aren't blocked:
    def h_429_fast(call_no, args, kwargs):
        raise genai_errors.ClientError(
            429, {"error": {"message": f"Quota exceeded {secret}", "status": "RESOURCE_EXHAUSTED"}}
        )
    fake_429 = _ScriptedGenAIClient(h_429_fast)
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_429), patch(
        "time.sleep", return_value=None
    ):
        st_429 = run_multi_agent_investigation(
            session,
            "Count orders.",
            config=MultiAgentWorkflowConfig(planner_max_provider_requests=6),
            llm_config=_llm_cfg(),
            storage_dir=storage_dir,
        )
    assert st_429.status is MultiAgentWorkflowStatus.FAILED
    assert st_429.failure is not None
    assert st_429.failure.error_type == "OrchestrationRateLimitError"
    assert secret not in st_429.failure.message
finally:
    session.close()
"""
    _run_subprocess(tmp_path, body)


def test_flow_interruptions_and_duplicate_stage_protection(tmp_path: Path) -> None:
    """Scenarios 20 and 22: KeyboardInterrupt and SystemExit propagate cleanly while releasing
    AnalyticalToolContext and keeping caller session open; duplicate stage / reporting events
    fail closed with OrchestrationStateError."""
    body = """
session = _open_session()
try:
    # --- Scenario 20a: KeyboardInterrupt propagates and releases tool_context cleanly ---
    def h_kbi(call_no, args, kwargs):
        raise KeyboardInterrupt("simulated ctrl-c")

    fake_kbi = _ScriptedGenAIClient(h_kbi)
    kbi_caught = False
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_kbi):
        try:
            run_multi_agent_investigation(
                session, "Count orders.", llm_config=_llm_cfg(), storage_dir=storage_dir
            )
        except KeyboardInterrupt:
            kbi_caught = True
    assert kbi_caught is True
    assert not session.is_closed
    # Prove AnalyticalToolContext was released in finally: we can bind a fresh context immediately!
    probe_ctx = AnalyticalToolContext(session, config=ToolExecutionConfig())
    probe_ctx.release()

    # --- Scenario 20b: SystemExit propagates and releases tool_context cleanly ---
    def h_sysexit(call_no, args, kwargs):
        raise SystemExit(2)

    fake_sys = _ScriptedGenAIClient(h_sysexit)
    sysexit_code = None
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_sys):
        try:
            run_multi_agent_investigation(
                session, "Count orders.", llm_config=_llm_cfg(), storage_dir=storage_dir
            )
        except SystemExit as exc:
            sysexit_code = exc.code
    assert sysexit_code == 2
    assert not session.is_closed
    probe_ctx2 = AnalyticalToolContext(session, config=ToolExecutionConfig())
    probe_ctx2.release()

    # --- Scenario 22: Duplicate stage / reporting / finalization protection on real Flow ---
    from datasense.llm.runtime import initialize_crewai_runtime
    from datasense.orchestration.multi_agent_flow import _get_multi_agent_flow_class
    from datasense.orchestration.workflow_models import MultiAgentWorkflowState
    from datasense.orchestration.investigation_models import revalidate_investigation_input
    from datasense.llm.budget import ProviderRequestBudget

    initialize_crewai_runtime(storage_dir=storage_dir)
    flow_cls = _get_multi_agent_flow_class()
    ctx = AnalyticalToolContext(session, config=ToolExecutionConfig())
    try:
        init_state = MultiAgentWorkflowState(
            question="Count orders.",
            dataset_fingerprint=ctx.dataset_fingerprint,
            dataset_profile_id=ctx.dataset_profile_id,
            status=MultiAgentWorkflowStatus.PENDING,
        )
        flow = flow_cls(initial_state=init_state, tracing=False)
        flow._question_input = revalidate_investigation_input("Count orders.")
        flow._config = MultiAgentWorkflowConfig()
        flow._llm_config = _llm_cfg()
        flow._storage_dir = storage_dir
        flow._provider_budget = ProviderRequestBudget(flow._config.provider_budget)
        flow._tool_context = ctx
        import time as _time
        flow._workflow_started_monotonic = _time.monotonic()
        flow._executed_nodes = set()
        flow._reporting_executed = False
        flow._finalization_executed = False

        # First call to initialize_workflow succeeds (PENDING -> PLANNING).
        assert flow.initialize_workflow() == "initialized"
        assert flow.state.status is MultiAgentWorkflowStatus.PLANNING

        # Second unexpected framework delivery of initialize_workflow MUST fail closed!
        dup_err = None
        try:
            flow.initialize_workflow()
        except OrchestrationStateError as exc:
            dup_err = exc
        assert dup_err is not None
        assert dup_err.details.get("reason") == "duplicate_stage_execution"

        # Simulate duplicate reporting protection (run_reporting_round1 then run_reporting_round2):
        flow._reporting_executed = True
        dup_rep = None
        try:
            flow.run_reporting_round2()
        except OrchestrationStateError as exc:
            dup_rep = exc
        assert dup_rep is not None
        assert dup_rep.details.get("reason") == "duplicate_reporting_execution"
    finally:
        ctx.release()
finally:
    session.close()
"""
    _run_subprocess(tmp_path, body)


def test_flow_fresh_process_import_isolation(tmp_path: Path) -> None:
    """Scenario 23: Fresh-process import isolation verifies zero eager CrewAI/google-genai
    imports and zero .crewai_storage creation."""
    env = dict(os.environ)
    for key in (
        "CREWAI_DISABLE_TELEMETRY",
        "CREWAI_TRACING_ENABLED",
        "OTEL_SDK_DISABLED",
        "PYTHON_DOTENV_DISABLED",
        "CREWAI_DISABLE_VERSION_CHECK",
        "CREWAI_STORAGE_DIR",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "LLM_API_KEY",
    ):
        env.pop(key, None)
    env["DATASENSE_RUN_LIVE_LLM_TESTS"] = "false"
    env["PYTHONPATH"] = BACKEND_SRC
    env["LOCALAPPDATA"] = str(tmp_path / "local_appdata")

    code = (
        "import sys; "
        "import datasense.llm, datasense.orchestration, "
        "datasense.orchestration.workflow_models, datasense.orchestration.multi_agent_flow; "
        "leaked = [m for m in sys.modules if m == 'crewai' or m.startswith('crewai.') "
        "or m == 'google' or m.startswith('google.')]; "
        "assert not leaked, leaked"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert not (tmp_path / ".crewai_storage").exists()


def test_flow_acceptance_item1_item3_item4_and_item5_regressions(tmp_path: Path) -> None:
    """Focused acceptance regressions (Items 1, 3, 4, 5):
    - Item 1: Default reservation policy rejects executable 4-request run at Round 1 Analyst;
      1-request global budget succeeds for Planner clarification & unsupported short-circuits.
    - Item 3: Duplicate Planner/Analyst/reporting/finalization events, post-COMPLETED duplicate
      events (must NOT return stale report), and multi-threaded concurrent claim atomicity.
    - Item 4: Deterministic clock-based cooperative deadline expiry during Round 1 Verifier
      (never admits Round 2), during Reporter (never publishes COMPLETED), and before Planner
      non-answer finalization.
    - Item 5: Exact-once AnalyticalToolContext.release() across exit paths & snapshot isolation."""
    body = """
import threading
import time as _time
from datasense.orchestration import StageExecutionSummary

session = _open_session()
try:
    # --- Item 1a: Default reserves (2 Verifier + 2 Reporter = 4) reject 4-req executable run ---
    def h_exec_1(call_no, args, kwargs):
        if call_no == 1:
            return _text_resp(_plan_exec_two_steps())
        raise AssertionError(f"Analyst must not call SDK when reserve blocks it ({call_no})")

    fake_def4 = _ScriptedGenAIClient(h_exec_1)
    cfg_def4 = MultiAgentWorkflowConfig(
        provider_budget=ProviderRequestBudgetConfig(max_provider_requests=4),
    )
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_def4):
        st_def4 = run_multi_agent_investigation(
            session,
            "Count orders.",
            config=cfg_def4,
            llm_config=_llm_cfg(),
            storage_dir=storage_dir,
        )
    assert fake_def4.calls == 1
    assert st_def4.status is MultiAgentWorkflowStatus.FAILED
    assert st_def4.report is None
    assert st_def4.failure is not None
    assert st_def4.failure.error_type == "OrchestrationBudgetExceededError"
    assert st_def4.failure.reason == "downstream_reservation_protected"
    assert st_def4.metrics is not None
    assert st_def4.metrics.tool_calls_admitted == 0
    assert st_def4.metrics.evidence_record_count == 0
    assert not session.is_closed

    # --- Item 1b: 1-request global budget succeeds for Planner clarification & unsupported ---
    cfg_1req = MultiAgentWorkflowConfig(
        provider_budget=ProviderRequestBudgetConfig(max_provider_requests=1),
    )
    fake_1clar = _ScriptedGenAIClient(
        lambda n, a, kw: _text_resp({
            "plan_status": "needs_clarification",
            "objective": "Clarify.",
            "steps": [],
            "limitations": [],
            "clarification_request": "Clarify metric.",
            "unsupported_reason": None,
        })
    )
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_1clar):
        st_1clar = run_multi_agent_investigation(
            session, "Best metric?", config=cfg_1req, llm_config=_llm_cfg(), storage_dir=storage_dir
        )
    assert fake_1clar.calls == 1
    assert st_1clar.status is MultiAgentWorkflowStatus.COMPLETED
    assert st_1clar.answer_status is ReportAnswerStatus.NEEDS_CLARIFICATION

    fake_1unsup = _ScriptedGenAIClient(
        lambda n, a, kw: _text_resp({
            "plan_status": "unsupported",
            "objective": "Unsupported.",
            "steps": [],
            "limitations": [],
            "clarification_request": None,
            "unsupported_reason": "No churn column.",
        })
    )
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_1unsup):
        st_1unsup = run_multi_agent_investigation(
            session, "Churn rate?", config=cfg_1req, llm_config=_llm_cfg(), storage_dir=storage_dir
        )
    assert fake_1unsup.calls == 1
    assert st_1unsup.status is MultiAgentWorkflowStatus.COMPLETED
    assert st_1unsup.answer_status is ReportAnswerStatus.UNSUPPORTED

    # --- Item 3: Duplicate Planner/Analyst/reporting/finalization & concurrency ---
    from datasense.llm.runtime import initialize_crewai_runtime
    from datasense.orchestration.multi_agent_flow import _get_multi_agent_flow_class
    from datasense.orchestration.workflow_models import MultiAgentWorkflowState
    from datasense.orchestration.investigation_models import revalidate_investigation_input
    from datasense.llm.budget import ProviderRequestBudget

    initialize_crewai_runtime(storage_dir=storage_dir)
    flow_cls = _get_multi_agent_flow_class()

    # 3a: Concurrent duplicate claims under threading.Barrier(8) — strictly 1 wins, 7 rejected!
    ctx_c = AnalyticalToolContext(session, config=ToolExecutionConfig())
    try:
        init_st = MultiAgentWorkflowState(
            question="Count orders.",
            dataset_fingerprint=ctx_c.dataset_fingerprint,
            dataset_profile_id=ctx_c.dataset_profile_id,
            status=MultiAgentWorkflowStatus.PENDING,
        )
        flow_c = flow_cls(initial_state=init_st, tracing=False)
        flow_c._claim_lock = threading.Lock()
        flow_c._executed_nodes = set()
        flow_c._reporting_executed = False
        flow_c._finalization_executed = False

        barrier = threading.Barrier(8)
        counts = [0, 0]
        c_lock = threading.Lock()

        def _race(fn):
            barrier.wait()
            try:
                fn()
                with c_lock:
                    counts[0] += 1
            except OrchestrationStateError:
                with c_lock:
                    counts[1] += 1

        threads = [
            threading.Thread(target=_race, args=(lambda: flow_c._claim_node_once("run_planning"),))
            for _ in range(8)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        assert counts == [1, 7]

        counts[0] = 0
        counts[1] = 0
        barrier2 = threading.Barrier(8)
        def _race2():
            barrier2.wait()
            try:
                flow_c._claim_reporting_and_finalization_once()
                with c_lock:
                    counts[0] += 1
            except OrchestrationStateError:
                with c_lock:
                    counts[1] += 1

        threads2 = [threading.Thread(target=_race2) for _ in range(8)]
        for t in threads2:
            t.start()
        for t in threads2:
            t.join(timeout=5.0)
        assert counts == [1, 7]
    finally:
        ctx_c.release()

    # 3b: Real Flow duplicate Planner, Analyst, and post-COMPLETED duplicate event (0 extra calls!)
    ev_dup = []
    def h_dup_test(call_no, args, kwargs):
        for e in _extract_evidence_ids(kwargs.get("contents", args)):
            if e not in ev_dup:
                ev_dup.append(e)
        if call_no == 1:
            return _text_resp({
                "plan_status": "executable",
                "objective": "Count orders.",
                "steps": [{
                    "step_id": "step_count",
                    "purpose": "Count rows.",
                    "operation": "count_rows",
                    "required_columns": [],
                    "expected_output_type": "scalar_value",
                    "depends_on": [],
                    "filter_columns": [],
                    "notes": None,
                }],
                "limitations": [],
                "clarification_request": None,
                "unsupported_reason": None,
            })
        if call_no == 2:
            return _fc_resp("count_rows", {})
        if call_no == 3:
            return _text_resp({
                "answer_status": "answered",
                "candidate_claims": [{
                    "claim_type": "scalar_value",
                    "label": "Order count",
                    "evidence_id": ev_dup[0],
                    "column": "row_count",
                    "value_type": "int",
                    "claimed_value": 4,
                }],
                "executed_step_ids": ["step_count"],
                "skipped_step_ids": [],
                "unanswered_aspects": [],
                "unverified_narrative": "4 orders.",
                "limitations": [],
            })
        if call_no == 4:
            return _text_resp({
                "decision": "accept",
                "accepted_finding_refs": [{"round_number": 1, "finding_id": "F1"}],
                "excluded_findings": [],
                "relevance_assessment": "Answers count.",
                "methodology_assessment": "Row count.",
                "completeness_assessment": "Complete.",
                "causal_overclaim_detected": False,
                "identified_gaps": [],
                "identified_limitations": [],
                "reanalysis_request": None,
            })
        if call_no == 5:
            return _text_resp({
                "title": "Count Report",
                "executive_summary": "4 orders.",
                "methodology_summary": "Counted rows.",
                "referenced_finding_refs": [{"round_number": 1, "finding_id": "F1"}],
                "interpretations": [],
                "suggested_limitations": [],
                "suggested_follow_ups": [],
                "chart_specs": [],
            })
        raise AssertionError(f"Duplicate event must NOT trigger SDK call #{call_no}")

    fake_dup = _ScriptedGenAIClient(h_dup_test)
    ctx_d = AnalyticalToolContext(session, config=ToolExecutionConfig())
    try:
        init_d = MultiAgentWorkflowState(
            question="Count orders.",
            dataset_fingerprint=ctx_d.dataset_fingerprint,
            dataset_profile_id=ctx_d.dataset_profile_id,
            status=MultiAgentWorkflowStatus.PENDING,
        )
        flow_d = flow_cls(initial_state=init_d, tracing=False)
        flow_d._question_input = revalidate_investigation_input("Count orders.")
        flow_d._config = MultiAgentWorkflowConfig()
        flow_d._llm_config = _llm_cfg()
        flow_d._storage_dir = storage_dir
        flow_d._provider_budget = ProviderRequestBudget(flow_d._config.provider_budget)
        flow_d._tool_context = ctx_d
        flow_d._workflow_started_monotonic = _time.monotonic()
        flow_d._claim_lock = threading.Lock()
        flow_d._executed_nodes = set()
        flow_d._reporting_executed = False
        flow_d._finalization_executed = False

        with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_dup):
            assert flow_d.initialize_workflow() == "initialized"
            assert flow_d.run_planning() == "plan_ready"
            # Duplicate Planner fails closed with 0 extra SDK calls!
            pre_calls = fake_dup.calls
            try:
                flow_d.run_planning()
                raise AssertionError("Expected duplicate Planner rejection")
            except OrchestrationStateError as exc:
                assert exc.details.get("reason") == "duplicate_stage_execution"
            assert fake_dup.calls == pre_calls

            assert flow_d.run_round1_analysis() == "round1_analyzed"
            # Duplicate Analyst fails closed with 0 extra SDK/tool calls!
            pre_calls = fake_dup.calls
            pre_tools = ctx_d.get_counters().admitted_attempts
            try:
                flow_d.run_round1_analysis()
                raise AssertionError("Expected duplicate Analyst rejection")
            except OrchestrationStateError as exc:
                assert exc.details.get("reason") == "duplicate_stage_execution"
            assert fake_dup.calls == pre_calls
            assert ctx_d.get_counters().admitted_attempts == pre_tools

            assert flow_d.run_round1_verification() == "proceed_to_report_round1"
            done_st = flow_d.run_reporting_round1()
            assert done_st.status is MultiAgentWorkflowStatus.COMPLETED

            # Post-COMPLETED duplicate reporting & finalization fail closed (0 extra calls)!
            pre_calls = fake_dup.calls
            try:
                flow_d.run_reporting_round1()
                raise AssertionError("Expected post-COMPLETED duplicate reporting rejection")
            except OrchestrationStateError as exc:
                assert exc.details.get("reason") == "duplicate_reporting_execution"
            try:
                flow_d.finalize_planner_clarification()
                raise AssertionError("Expected post-COMPLETED duplicate finalization rejection")
            except OrchestrationStateError as exc:
                assert exc.details.get("reason") == "duplicate_finalization_execution"
            assert fake_dup.calls == pre_calls

            # Item 5 defensive snapshot isolation: mutating returned evidence copy doesn't leak!
            ev_copy1 = done_st.get_evidence(ev_dup[0])
            assert ev_copy1 is not None
            ev_copy1.result.rows[0]["row_count"] = 999999
            ev_copy2 = done_st.get_evidence(ev_dup[0])
            assert ev_copy2 is not None and ev_copy2.result.rows[0]["row_count"] == 4
    finally:
        ctx_d.release()

    # 3c: Public run_multi_agent_investigation() post-COMPLETED duplicate exception propagation
    # Even when raise_on_failure=False, a duplicate delivery after COMPLETED must raise
    # OrchestrationStateError rather than returning the stale COMPLETED state, while releasing
    # AnalyticalToolContext once and leaving the caller session open.
    post_done_release_calls = [0]
    _orig_ctx_release_3c = AnalyticalToolContext.release
    def _counting_release_3c(self):
        post_done_release_calls[0] += 1
        return _orig_ctx_release_3c(self)

    orig_kickoff = flow_cls.kickoff
    def _kickoff_then_duplicate_post_completed(self, *args, **kwargs):
        res = orig_kickoff(self, *args, **kwargs)
        assert self.state.status is MultiAgentWorkflowStatus.COMPLETED
        # Simulate an unexpected late framework redelivery after terminal COMPLETED state:
        self.run_reporting_round1()
        return res

    ev_3c = []
    def h_3c(call_no, args, kwargs):
        for e in _extract_evidence_ids(kwargs.get("contents", args)):
            if e not in ev_3c:
                ev_3c.append(e)
        if call_no == 3:
            return _text_resp({
                "answer_status": "answered",
                "candidate_claims": [{
                    "claim_type": "scalar_value",
                    "label": "Order count",
                    "evidence_id": ev_3c[0],
                    "column": "row_count",
                    "value_type": "int",
                    "claimed_value": 4,
                }],
                "executed_step_ids": ["step_count"],
                "skipped_step_ids": [],
                "unanswered_aspects": [],
                "unverified_narrative": "4 orders.",
                "limitations": [],
            })
        return h_dup_test(call_no, args, kwargs)

    fake_3c = _ScriptedGenAIClient(h_3c)
    post_done_exc = None
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_3c), patch.object(
        flow_cls, "kickoff", _kickoff_then_duplicate_post_completed
    ), patch.object(AnalyticalToolContext, "release", _counting_release_3c):
        try:
            run_multi_agent_investigation(
                session,
                "Count orders.",
                llm_config=_llm_cfg(),
                storage_dir=storage_dir,
                raise_on_failure=False,
            )
        except OrchestrationStateError as exc:
            post_done_exc = exc
    assert post_done_exc is not None
    assert post_done_exc.details.get("reason") == "duplicate_reporting_execution"
    assert fake_3c.calls == 5
    assert post_done_release_calls[0] == 1
    assert not session.is_closed

    # --- Item 4 & Item 5: Deterministic clock-based deadline expiry + exact-once release() ---
    release_calls = [0]
    orig_release = AnalyticalToolContext.release
    def _counting_release(self):
        release_calls[0] += 1
        return orig_release(self)

    # 4a: Deadline expires DURING Round 1 Verifier -> NEVER admits Round 2!
    clock_now = [1000.0]
    ev_dl1 = []
    def h_dl_ver(call_no, args, kwargs):
        for e in _extract_evidence_ids(kwargs.get("contents", args)):
            if e not in ev_dl1:
                ev_dl1.append(e)
        if call_no == 1:
            return _text_resp({
                "plan_status": "executable",
                "objective": "Count orders.",
                "steps": [{
                    "step_id": "step_count",
                    "purpose": "Count rows.",
                    "operation": "count_rows",
                    "required_columns": [],
                    "expected_output_type": "scalar_value",
                    "depends_on": [],
                    "filter_columns": [],
                    "notes": None,
                }],
                "limitations": [],
                "clarification_request": None,
                "unsupported_reason": None,
            })
        if call_no == 2:
            return _fc_resp("count_rows", {})
        if call_no == 3:
            return _text_resp({
                "answer_status": "answered",
                "candidate_claims": [{
                    "claim_type": "scalar_value",
                    "label": "Order count",
                    "evidence_id": ev_dl1[0],
                    "column": "row_count",
                    "value_type": "int",
                    "claimed_value": 4,
                }],
                "executed_step_ids": ["step_count"],
                "skipped_step_ids": [],
                "unanswered_aspects": ["Quantity missing."],
                "unverified_narrative": "4 orders.",
                "limitations": [],
            })
        if call_no == 4:
            # Advance synthetic clock past 10.0s cooperative deadline DURING Round 1 Verifier!
            clock_now[0] = 1015.0
            return _text_resp({
                "decision": "request_reanalysis",
                "accepted_finding_refs": [{"round_number": 1, "finding_id": "F1"}],
                "excluded_findings": [],
                "relevance_assessment": "Count relevant.",
                "methodology_assessment": "Need quantity.",
                "completeness_assessment": "Partial.",
                "causal_overclaim_detected": False,
                "identified_gaps": ["Quantity missing."],
                "identified_limitations": [],
                "reanalysis_request": {
                    "objective": "Quantity stats.",
                    "proposed_steps": [{
                        "step_id": "step_qty",
                        "purpose": "Quantity stats.",
                        "operation": "filtered_descriptive_stats",
                        "required_columns": ["quantity"],
                        "expected_output_type": "distribution",
                        "depends_on": [],
                        "filter_columns": [],
                        "notes": None,
                    }],
                    "target_step_ids": ["step_count"],
                    "additional_checks": ["Check quantity."],
                    "reason": "Need quantity.",
                },
            })
        raise AssertionError(f"Round 2 must not run after workflow deadline ({call_no})")

    release_calls[0] = 0
    fake_dl1 = _ScriptedGenAIClient(h_dl_ver)
    cfg_dl = MultiAgentWorkflowConfig(cooperative_workflow_deadline_seconds=10.0)
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_dl1), patch(
        "datasense.orchestration.multi_agent_flow.time.monotonic",
        side_effect=lambda: clock_now[0],
    ), patch.object(AnalyticalToolContext, "release", _counting_release):
        st_dl1 = run_multi_agent_investigation(
            session,
            "Count and quantity?",
            config=cfg_dl,
            llm_config=_llm_cfg(),
            storage_dir=storage_dir,
        )
    assert fake_dl1.calls == 4
    assert release_calls[0] == 1
    assert not session.is_closed
    assert st_dl1.status is MultiAgentWorkflowStatus.FAILED
    assert st_dl1.reanalysis_rounds_executed == 0
    assert st_dl1.report is None
    assert st_dl1.failure is not None
    assert st_dl1.failure.error_type == "OrchestrationTimeoutError"
    assert st_dl1.failure.reason == "workflow_deadline_exceeded"
    assert st_dl1.metrics is not None and st_dl1.metrics.retained_report_evidence_count == 0

    # 4b: Deadline expires DURING Reporter -> completed report MUST NOT be published!
    clock_now[0] = 2000.0
    ev_dl2 = []
    def h_dl_rep(call_no, args, kwargs):
        for e in _extract_evidence_ids(kwargs.get("contents", args)):
            if e not in ev_dl2:
                ev_dl2.append(e)
        if call_no <= 3:
            if call_no == 3:
                return _text_resp({
                    "answer_status": "answered",
                    "candidate_claims": [{
                        "claim_type": "scalar_value",
                        "label": "Order count",
                        "evidence_id": ev_dl2[0],
                        "column": "row_count",
                        "value_type": "int",
                        "claimed_value": 4,
                    }],
                    "executed_step_ids": ["step_count"],
                    "skipped_step_ids": [],
                    "unanswered_aspects": [],
                    "unverified_narrative": "4 orders.",
                    "limitations": [],
                })
            return h_dl_ver(call_no, args, kwargs)
        if call_no == 4:
            return _text_resp({
                "decision": "accept",
                "accepted_finding_refs": [{"round_number": 1, "finding_id": "F1"}],
                "excluded_findings": [],
                "relevance_assessment": "Answers count.",
                "methodology_assessment": "Row count.",
                "completeness_assessment": "Complete.",
                "causal_overclaim_detected": False,
                "identified_gaps": [],
                "identified_limitations": [],
                "reanalysis_request": None,
            })
        if call_no == 5:
            # Expire deadline DURING Reporter LLM call!
            clock_now[0] = 2015.0
            return _text_resp({
                "title": "Late Report",
                "executive_summary": "4 orders.",
                "methodology_summary": "Counted rows.",
                "referenced_finding_refs": [{"round_number": 1, "finding_id": "F1"}],
                "interpretations": [],
                "suggested_limitations": [],
                "suggested_follow_ups": [],
                "chart_specs": [],
            })
        raise AssertionError(f"Unexpected call {call_no}")

    release_calls[0] = 0
    fake_dl2 = _ScriptedGenAIClient(h_dl_rep)
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_dl2), patch(
        "datasense.orchestration.multi_agent_flow.time.monotonic",
        side_effect=lambda: clock_now[0],
    ), patch.object(AnalyticalToolContext, "release", _counting_release):
        st_dl2 = run_multi_agent_investigation(
            session, "Count orders.", config=cfg_dl, llm_config=_llm_cfg(), storage_dir=storage_dir
        )
    assert fake_dl2.calls == 5
    assert release_calls[0] == 1
    assert not session.is_closed
    assert st_dl2.status is MultiAgentWorkflowStatus.FAILED
    assert st_dl2.report is None
    assert st_dl2.failure is not None
    assert st_dl2.failure.error_type == "OrchestrationTimeoutError"
    assert st_dl2.failure.reason == "workflow_deadline_exceeded"
    assert st_dl2.metrics is not None and st_dl2.metrics.retained_report_evidence_count == 0

    # 4c: Deadline expires during Planner on clarification short-circuit -> fails closed!
    clock_now[0] = 3000.0
    def h_dl_clar(call_no, args, kwargs):
        clock_now[0] = 3015.0
        return _text_resp({
            "plan_status": "needs_clarification",
            "objective": "Clarify.",
            "steps": [],
            "limitations": [],
            "clarification_request": "Clarify metric.",
            "unsupported_reason": None,
        })
    release_calls[0] = 0
    fake_dl3 = _ScriptedGenAIClient(h_dl_clar)
    with patch("google.genai.Client", side_effect=lambda *a, **kw: fake_dl3), patch(
        "datasense.orchestration.multi_agent_flow.time.monotonic",
        side_effect=lambda: clock_now[0],
    ), patch.object(AnalyticalToolContext, "release", _counting_release):
        st_dl3 = run_multi_agent_investigation(
            session, "Best metric?", config=cfg_dl, llm_config=_llm_cfg(), storage_dir=storage_dir
        )
    assert fake_dl3.calls == 1
    assert release_calls[0] == 1
    assert st_dl3.status is MultiAgentWorkflowStatus.FAILED
    assert st_dl3.report is None
    assert st_dl3.failure is not None
    assert st_dl3.failure.error_type == "OrchestrationTimeoutError"
    assert st_dl3.failure.reason == "workflow_deadline_exceeded"
finally:
    session.close()
"""
    _run_subprocess(tmp_path, body)
