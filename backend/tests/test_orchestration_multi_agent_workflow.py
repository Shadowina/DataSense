"""Deterministic unit tests for Phase 3.6 multi-agent workflow contracts, state machine,
stage-scoped provider reservations, Planner non-answer reports, and metrics reconciliation.

Zero CrewAI or google-genai imports:
- Every test in this module runs offline without importing `crewai` or `google.genai`,
  without touching credentials, and without initiating network requests.
- Covers Phase 3.6 Section 22 (A–F).
"""

from __future__ import annotations

import io
import json
import sys
import threading

import pytest
from pydantic import ValidationError

from datasense.analytics import AnalyticalSession
from datasense.llm import (
    DEFAULT_MAX_PROVIDER_REQUESTS,
    MAX_ALLOWED_PROVIDER_REQUESTS,
    MIN_ALLOWED_PROVIDER_REQUESTS,
    LLMConfig,
    LLMConfigurationError,
    LLMProviderBudgetExceededError,
    ProviderRequestBudget,
    ProviderRequestBudgetConfig,
    ProviderRequestCounters,
    ProviderRequestKind,
    StageScopedProviderBudget,
)
from datasense.orchestration import (
    ALLOWED_MULTI_AGENT_TRANSITIONS,
    DEFAULT_MULTI_AGENT_MAX_PROVIDER_REQUESTS,
    CandidateInvestigationPlan,
    ExpectedStepOutputType,
    FinalAnalyticalReport,
    FindingRef,
    FlowFailureInfo,
    MultiAgentExecutionMetrics,
    MultiAgentStageName,
    MultiAgentWorkflowConfig,
    MultiAgentWorkflowState,
    MultiAgentWorkflowStatus,
    OrchestrationBudgetExceededError,
    OrchestrationInputError,
    OrchestrationStateError,
    PlanDecision,
    PlannedOperationCategory,
    PlanStep,
    ReAnalysisAdmissionStatus,
    ReportAnswerCompleteness,
    ReportAnswerStatus,
    StageExecutionSummary,
    UnverifiedReportCommentary,
    VerificationDecision,
    build_bounded_dataset_context,
    build_deterministic_planner_non_answer_report,
    compute_stage_provider_allocation,
    evaluate_reanalysis_admission,
    revalidate_multi_agent_workflow_config,
    revalidate_multi_agent_workflow_state,
    run_multi_agent_investigation,
    validate_investigation_plan,
)
from datasense.orchestration.multi_agent_flow import _sanitize_workflow_error
from datasense.orchestration.verification_models import ValidatedReAnalysisRequest
from datasense.tools import (
    AnalyticalToolContext,
    AnalyticalToolName,
    ToolExecutionConfig,
    execute_analytical_tool,
)

SAMPLE_CSV = (
    "order_id,region,revenue,quantity\n"
    "ORD-1,North,100.50,2\n"
    "ORD-2,South,250.00,5\n"
    "ORD-3,North,150.50,3\n"
    "ORD-4,East,400.00,4\n"
)


def _open_ctx(csv_text: str = SAMPLE_CSV) -> tuple[AnalyticalSession, AnalyticalToolContext]:
    session = AnalyticalSession.from_csv(io.BytesIO(csv_text.encode("utf-8")))
    return session, AnalyticalToolContext(session, config=ToolExecutionConfig())


def _make_executable_plan(tool_ctx: AnalyticalToolContext):
    bounded = build_bounded_dataset_context(
        tool_ctx.get_dataset_profile(),
        tool_ctx.get_dataset_schema(),
    )
    cand = CandidateInvestigationPlan(
        plan_status=PlanDecision.EXECUTABLE,
        objective="Count orders and sum revenue by region.",
        steps=[
            PlanStep(
                step_id="step_count",
                purpose="Count total orders.",
                operation=PlannedOperationCategory.COUNT_ROWS,
                required_columns=[],
                expected_output_type=ExpectedStepOutputType.SCALAR_VALUE,
            ),
            PlanStep(
                step_id="step_agg",
                purpose="Sum revenue by region.",
                operation=PlannedOperationCategory.GROUPED_AGGREGATION,
                required_columns=["region", "revenue"],
                expected_output_type=ExpectedStepOutputType.TABULAR_CELL,
            ),
        ],
    )
    return validate_investigation_plan(cand, context=bounded), bounded


def _make_non_answer_plan(
    tool_ctx: AnalyticalToolContext,
    *,
    decision: PlanDecision,
):
    bounded = build_bounded_dataset_context(
        tool_ctx.get_dataset_profile(),
        tool_ctx.get_dataset_schema(),
    )
    if decision is PlanDecision.NEEDS_CLARIFICATION:
        cand = CandidateInvestigationPlan(
            plan_status=PlanDecision.NEEDS_CLARIFICATION,
            objective="Clarify target metric.",
            steps=[],
            clarification_request="Please specify whether 'performance' means revenue or quantity.",
            limitations=["Question metric is ambiguous."],
        )
    else:
        cand = CandidateInvestigationPlan(
            plan_status=PlanDecision.UNSUPPORTED,
            objective="Assess unsupported external forecast.",
            steps=[],
            unsupported_reason="Dataset has no customer churn or external marketing columns.",
            limitations=["Requested fields are absent from schema."],
        )
    return validate_investigation_plan(cand, context=bounded), bounded


def _zero_provider_counters(max_req: int = 16) -> ProviderRequestCounters:
    return ProviderRequestCounters(
        max_provider_requests=max_req,
        attempted_requests=0,
        succeeded_requests=0,
        failed_requests=0,
        interrupted_requests=0,
        in_flight_requests=0,
        blocked_requests=0,
        context_overflow_failures=0,
        sync_generate_content_attempts=0,
        sync_generate_content_stream_attempts=0,
        async_generate_content_attempts=0,
        async_generate_content_stream_attempts=0,
        sync_count_tokens_attempts=0,
        async_count_tokens_attempts=0,
    )


def _sample_assessment(
    *,
    dataset_fp: str,
    profile_id: str,
    current_round: int = 1,
    effective: VerificationDecision = VerificationDecision.ACCEPT,
    admitted: bool = False,
    admitted_plan=None,
):
    from datasense.orchestration import (
        ReAnalysisAdmissionDecision,
        ValidatedVerificationAssessment,
    )

    if admitted:
        adm = ReAnalysisAdmissionDecision(
            status=ReAnalysisAdmissionStatus.ADMITTED,
            admitted=True,
            denial_reasons=(),
            denial_messages=(),
            remaining_provider_requests=10,
            required_provider_requests=8,
            remaining_total_tool_calls=10,
            required_min_tool_calls=1,
            remaining_wall_clock_seconds=50.0,
            admitted_plan=admitted_plan,
            admitted_stage_tools=(AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS,),
        )
        vreq = ValidatedReAnalysisRequest(
            validated_plan=admitted_plan,
            permitted_tools=(AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS,),
            target_step_ids=("step_count",),
            additional_checks=("Inspect quantity distribution.",),
            reason="Need quantity summary.",
        )
        cand_dec = VerificationDecision.REQUEST_REANALYSIS
        eff_dec = VerificationDecision.REQUEST_REANALYSIS
    else:
        adm = ReAnalysisAdmissionDecision(
            status=ReAnalysisAdmissionStatus.NOT_REQUESTED,
            admitted=False,
            denial_reasons=(),
            denial_messages=(),
            remaining_provider_requests=10,
            required_provider_requests=0,
            remaining_total_tool_calls=10,
            required_min_tool_calls=0,
            remaining_wall_clock_seconds=50.0,
            admitted_plan=None,
            admitted_stage_tools=(),
        )
        vreq = None
        cand_dec = effective
        eff_dec = effective

    return ValidatedVerificationAssessment(
        current_round=current_round,
        dataset_fingerprint=dataset_fp,
        dataset_profile_id=profile_id,
        candidate_decision=cand_dec,
        effective_decision=eff_dec,
        accepted_finding_refs=(FindingRef(round_number=1, finding_id="F1"),)
        if eff_dec is VerificationDecision.ACCEPT
        else (),
        excluded_findings=(),
        relevance_assessment="Findings directly address the question.",
        methodology_assessment="Approved analytical operations were used.",
        completeness_assessment="Complete for the stated dataset scope.",
        causal_overclaim_detected=False,
        identified_gaps=(),
        identified_limitations=(),
        validated_reanalysis_request=vreq,
        admission_decision=adm,
    )


# ---------------------------------------------------------------------------
# A. State Machine & Config Contracts
# ---------------------------------------------------------------------------


def test_workflow_config_defaults_bounds_global_range_and_bypass_rejection() -> None:
    cfg = MultiAgentWorkflowConfig()
    assert DEFAULT_MULTI_AGENT_MAX_PROVIDER_REQUESTS == 16
    assert DEFAULT_MAX_PROVIDER_REQUESTS == 10
    assert MIN_ALLOWED_PROVIDER_REQUESTS == 1
    assert MAX_ALLOWED_PROVIDER_REQUESTS == 30
    assert cfg.provider_budget.max_provider_requests == 16
    assert cfg.required_provider_requests_for_reanalysis == 8
    assert cfg.to_verifier_config().min_provider_requests_for_reanalysis == 8

    # 16 is provisional default, NOT max supported global limit (30 is supported!).
    cfg_30 = MultiAgentWorkflowConfig(
        provider_budget=ProviderRequestBudgetConfig(max_provider_requests=30)
    )
    assert cfg_30.provider_budget.max_provider_requests == 30
    assert (
        revalidate_multi_agent_workflow_config(cfg_30).provider_budget.max_provider_requests == 30
    )

    # Cross-field consistency checks.
    with pytest.raises(ValidationError):
        MultiAgentWorkflowConfig(
            analyst_round1_max_provider_requests=2,
            min_analyst_round1_requests=3,
        )
    with pytest.raises(ValidationError):
        MultiAgentWorkflowConfig(
            verifier_round1_max_provider_requests=1,
            min_verifier_round1_reserve=2,
        )
    with pytest.raises(ValidationError):
        MultiAgentWorkflowConfig(
            reporter_max_provider_requests=1,
            min_reporter_reserve=2,
        )
    # Conservative Round 2 required capacity must stay within Phase 3.4 4..16 range when enabled.
    with pytest.raises(ValidationError):
        MultiAgentWorkflowConfig(
            analyst_round2_max_provider_requests=1,
            min_verifier_round2_reserve=1,
            min_reporter_reserve=0,
            max_reanalysis_rounds=1,
        )
    # Allowed when re-analysis is disabled (max_reanalysis_rounds=0).
    cfg_no_re = MultiAgentWorkflowConfig(
        provider_budget=ProviderRequestBudgetConfig(max_provider_requests=4),
        analyst_round1_max_provider_requests=2,
        min_analyst_round1_requests=1,
        min_verifier_round1_reserve=1,
        min_reporter_reserve=0,
        max_reanalysis_rounds=0,
    )
    assert cfg_no_re.max_reanalysis_rounds == 0

    # Reject fail_fast=False, invalid deadline, and model_construct / extra attr bypasses.
    with pytest.raises(ValidationError):
        MultiAgentWorkflowConfig(fail_fast_on_context_overflow=False)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        MultiAgentWorkflowConfig(cooperative_workflow_deadline_seconds=1.0)
    bypass = MultiAgentWorkflowConfig.model_construct(max_reanalysis_rounds=99)
    with pytest.raises(OrchestrationInputError):
        revalidate_multi_agent_workflow_config(bypass)
    extra = MultiAgentWorkflowConfig()
    object.__setattr__(extra, "rogue_field", 123)
    with pytest.raises(OrchestrationInputError):
        revalidate_multi_agent_workflow_config(extra)


def test_state_machine_valid_transitions_invalid_transitions_and_terminal_immutability() -> None:
    session, tool_ctx = _open_ctx()
    try:
        plan, bounded = _make_executable_plan(tool_ctx)
        reanalysis_plan = validate_investigation_plan(
            CandidateInvestigationPlan(
                plan_status=PlanDecision.EXECUTABLE,
                objective="Compute quantity stats.",
                steps=[
                    PlanStep(
                        step_id="step_qty",
                        purpose="Compute quantity stats.",
                        operation=PlannedOperationCategory.FILTERED_DESCRIPTIVE_STATS,
                        required_columns=["quantity"],
                        expected_output_type=ExpectedStepOutputType.DISTRIBUTION,
                    )
                ],
            ),
            context=bounded,
        )
        clar_plan, _ = _make_non_answer_plan(tool_ctx, decision=PlanDecision.NEEDS_CLARIFICATION)
        clar_report = build_deterministic_planner_non_answer_report(
            "What is the performance?", clar_plan, bounded
        )

        # 1. PENDING -> PLANNING -> COMPLETED (Planner short-circuit)
        s0 = MultiAgentWorkflowState(
            question="What is the performance?",
            dataset_fingerprint=bounded.dataset_fingerprint,
            dataset_profile_id=bounded.dataset_profile_id,
        )
        assert s0.status is MultiAgentWorkflowStatus.PENDING
        assert s0.get_evidence("ev_1") is None
        assert s0.get_chart_data("c1") is None

        s1 = s0.transition_to(MultiAgentWorkflowStatus.PLANNING)
        assert s1.status is MultiAgentWorkflowStatus.PLANNING

        planner_summary = StageExecutionSummary(
            stage=MultiAgentStageName.PLANNER,
            round_number=0,
            status="completed",
            elapsed_ms=10.0,
            provider_allowance=2,
            provider_requests_attempted=1,
            provider_requests_succeeded=1,
        )
        pc_1 = _zero_provider_counters().model_copy(
            update={
                "attempted_requests": 1,
                "succeeded_requests": 1,
                "sync_generate_content_attempts": 1,
            }
        )
        clar_metrics = MultiAgentExecutionMetrics(
            provider_counters=pc_1,
            tool_calls_admitted=0,
            tool_calls_succeeded=0,
            tool_calls_failed=0,
            tool_calls_interrupted=0,
            evidence_record_count=0,
            retained_report_evidence_count=0,
            recoverable_tool_failures=0,
            rounds_analyzed=0,
            reanalysis_rounds_executed=0,
            native_tool_calling_verified=False,
            tool_context_elapsed_seconds=0.0,
            total_elapsed_ms=12.0,
            stage_summaries=(planner_summary,),
        )
        s_clar_done = s1.transition_to(
            MultiAgentWorkflowStatus.COMPLETED,
            plan=clar_plan,
            report=clar_report,
            answer_status=ReportAnswerStatus.NEEDS_CLARIFICATION,
            answer_completeness=ReportAnswerCompleteness.INSUFFICIENT,
            stage_summaries=(planner_summary,),
            metrics=clar_metrics,
        )
        assert s_clar_done.status is MultiAgentWorkflowStatus.COMPLETED
        assert s_clar_done.answer_status is ReportAnswerStatus.NEEDS_CLARIFICATION
        assert s_clar_done.report is not None and s_clar_done.report.rounds_analyzed == 0

        # Terminal COMPLETED cannot transition anywhere!
        for target in MultiAgentWorkflowStatus:
            assert target not in ALLOWED_MULTI_AGENT_TRANSITIONS[MultiAgentWorkflowStatus.COMPLETED]
            with pytest.raises(OrchestrationStateError) as exc_info:
                s_clar_done.transition_to(target)
            assert exc_info.value.details.get("reason") == "invalid_state_transition"

        # 2. Full 2-round transitions:
        # PENDING -> PLANNING -> ANALYZING -> VERIFYING -> REANALYZING -> VERIFYING -> REPORTING
        s_an1 = s1.transition_to(
            MultiAgentWorkflowStatus.ANALYZING,
            plan=plan,
            current_round=1,
            reanalysis_rounds_executed=0,
        )
        s_ver1 = s_an1.transition_to(MultiAgentWorkflowStatus.VERIFYING)
        a1 = _sample_assessment(
            dataset_fp=bounded.dataset_fingerprint,
            profile_id=bounded.dataset_profile_id,
            current_round=1,
            admitted=True,
            admitted_plan=reanalysis_plan,
        )
        # Cannot jump from VERIFYING to REPORTING while admitted re-analysis is unresolved!
        with pytest.raises(OrchestrationStateError):
            s_ver1.transition_to(
                MultiAgentWorkflowStatus.REPORTING,
                verification_history=(a1,),
            )

        s_rean = s_ver1.transition_to(
            MultiAgentWorkflowStatus.REANALYZING,
            reanalysis_plan=reanalysis_plan,
            current_round=2,
            reanalysis_rounds_executed=1,
            verification_history=(a1,),
        )
        s_ver2 = s_rean.transition_to(MultiAgentWorkflowStatus.VERIFYING)
        a2 = _sample_assessment(
            dataset_fp=bounded.dataset_fingerprint,
            profile_id=bounded.dataset_profile_id,
            current_round=2,
            effective=VerificationDecision.ACCEPT,
            admitted=False,
        )
        s_rep = s_ver2.transition_to(
            MultiAgentWorkflowStatus.REPORTING,
            verification_history=(a1, a2),
        )
        assert s_rep.status is MultiAgentWorkflowStatus.REPORTING

        # Forbidden reverse / skip transitions.
        for bad_target in (
            MultiAgentWorkflowStatus.PENDING,
            MultiAgentWorkflowStatus.PLANNING,
            MultiAgentWorkflowStatus.ANALYZING,
            MultiAgentWorkflowStatus.REANALYZING,
        ):
            with pytest.raises(OrchestrationStateError):
                s_rep.transition_to(bad_target)

        # Transition to FAILED works; FAILED is terminal and retains no report/evidence.
        fail_info = FlowFailureInfo(
            error_code="ORCHESTRATION_EXECUTION_ERROR",
            error_type="OrchestrationExecutionError",
            message="Controlled failure.",
            reason="execution_failed",
        )
        s_failed = s_rep.transition_to(MultiAgentWorkflowStatus.FAILED, failure=fail_info)
        assert s_failed.status is MultiAgentWorkflowStatus.FAILED
        assert s_failed.report is None
        assert s_failed.answer_status is None
        assert s_failed.get_evidence("ev_1") is None
        for target in MultiAgentWorkflowStatus:
            with pytest.raises(OrchestrationStateError):
                s_failed.transition_to(target)

        # Corrupt / bypassed state is NEVER silently repaired or forced into FAILED!
        corrupt = MultiAgentWorkflowState.model_construct(
            id="x",
            question="Q",
            dataset_fingerprint=bounded.dataset_fingerprint,
            dataset_profile_id=bounded.dataset_profile_id,
            status=MultiAgentWorkflowStatus.COMPLETED,
            report=None,
            failure=None,
            verification_history=[],  # list instead of tuple!
            tool_failures=(),
            stage_summaries=(),
        )
        with pytest.raises(OrchestrationStateError) as corr_exc:
            revalidate_multi_agent_workflow_state(corrupt)
        assert corr_exc.value.details.get("reason") == "corrupt_workflow_state"
        with pytest.raises(OrchestrationStateError) as corr_tr:
            corrupt.transition_to(MultiAgentWorkflowStatus.FAILED, failure=fail_info)
        assert corr_tr.value.details.get("reason") == "corrupt_workflow_state"
    finally:
        tool_ctx.release()
        session.close()


# ---------------------------------------------------------------------------
# B. StageScopedProviderBudget Reservations, Atomicity & Conservation
# ---------------------------------------------------------------------------


def test_stage_scoped_budget_ceilings_downstream_reserves_release_and_conservation() -> None:
    global_budget = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=16))

    # Reject nested StageScopedProviderBudget wrapping and bad parameters.
    planner_scope = StageScopedProviderBudget(
        global_budget,
        stage_name="planner",
        stage_max_requests=2,
        downstream_reserved_requests=0,
    )
    with pytest.raises(LLMConfigurationError):
        StageScopedProviderBudget(planner_scope, stage_name="nested", stage_max_requests=1)
    with pytest.raises(LLMConfigurationError):
        StageScopedProviderBudget(global_budget, stage_name="Bad Name!", stage_max_requests=1)
    with pytest.raises(LLMConfigurationError):
        StageScopedProviderBudget(global_budget, stage_name="x", stage_max_requests=-1)

    # Planner uses 1 of 2; unused allowance (1) is released without phantom attempt!
    assert planner_scope.effective_allowance == 2
    assert planner_scope.remaining_requests == 2
    with planner_scope:
        planner_scope.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
        assert global_budget.get_counters().in_flight_requests == 1
        assert planner_scope.get_stage_counters().in_flight_requests == 1
        planner_scope.record_success()
        # Double-settlement is strictly rejected!
        with pytest.raises(LLMConfigurationError) as dbl_exc:
            planner_scope.record_success()
        assert dbl_exc.value.details.get("reason") == "provider_request_double_settlement"

    assert planner_scope.released is True
    assert planner_scope.remaining_requests == 0
    assert global_budget.remaining_requests == 15
    assert global_budget.get_counters().attempted_requests == 1

    # Post-release reservation fails closed and records blocked request (no attempt consumed).
    with pytest.raises(LLMProviderBudgetExceededError) as rel_exc:
        planner_scope.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
    assert rel_exc.value.details.get("reason") == "stage_budget_released"
    assert global_budget.get_counters().attempted_requests == 1
    assert global_budget.get_counters().blocked_requests == 1

    # Round 1 Analyst: ceiling=6, downstream reserve=4 (2 Verifier + 2 Reporter).
    analyst_r1 = StageScopedProviderBudget(
        global_budget,
        stage_name="analyst_round_1",
        stage_max_requests=6,
        downstream_reserved_requests=4,
    )
    assert analyst_r1.effective_allowance == 6
    with analyst_r1:
        for _ in range(6):
            analyst_r1.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
            analyst_r1.record_success()
        # 7th request hits stage ceiling (NOT global exhaustion!).
        with pytest.raises(LLMProviderBudgetExceededError) as stage_exc:
            analyst_r1.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
        assert stage_exc.value.details.get("reason") == "stage_provider_budget_exceeded"
        assert analyst_r1.last_block_reason == "stage_provider_budget_exceeded"

    # Global remaining = 16 - 7 = 9.
    assert global_budget.remaining_requests == 9

    # Downstream reservation protection test on a tight budget:
    tight_global = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=6))
    tight_analyst = StageScopedProviderBudget(
        tight_global,
        stage_name="analyst_round_1",
        stage_max_requests=6,
        downstream_reserved_requests=4,
    )
    assert tight_analyst.effective_allowance == 2
    with tight_analyst:
        tight_analyst.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
        tight_analyst.record_failure(is_context_overflow=True)
        tight_analyst.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
        tight_analyst.record_interrupted()
        # 3rd request MUST be blocked to protect the 4 mandatory downstream requests!
        with pytest.raises(LLMProviderBudgetExceededError) as down_exc:
            tight_analyst.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
        assert down_exc.value.details.get("reason") == "downstream_reservation_protected"
    # Verify exact conservation across failed + interrupted + overflow + blocked.
    sc = tight_analyst.get_stage_counters()
    gc = tight_global.get_counters()
    assert sc.attempted_requests == gc.attempted_requests == 2
    assert sc.failed_requests == gc.failed_requests == 1
    assert sc.interrupted_requests == gc.interrupted_requests == 1
    assert sc.context_overflow_failures == gc.context_overflow_failures == 1
    assert sc.blocked_requests == gc.blocked_requests == 1
    assert sc.in_flight_requests == gc.in_flight_requests == 0
    assert tight_global.remaining_requests == 4  # All 4 downstream requests preserved!

    # Exhausted global budget gives provider_request_budget_exceeded.
    tiny = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=1))
    tiny_scope = StageScopedProviderBudget(
        tiny, stage_name="reporter", stage_max_requests=2, downstream_reserved_requests=0
    )
    with tiny_scope:
        tiny_scope.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
        tiny_scope.record_success()
        with pytest.raises(LLMProviderBudgetExceededError) as exh_exc:
            tiny_scope.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
        assert exh_exc.value.details.get("reason") == "provider_request_budget_exceeded"


def test_stage_scoped_budget_atomic_concurrency() -> None:
    global_budget = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=10))
    scope = StageScopedProviderBudget(
        global_budget,
        stage_name="analyst_round_1",
        stage_max_requests=6,
        downstream_reserved_requests=6,  # Leaves exactly 4 usable globally!
    )
    assert scope.effective_allowance == 4
    barrier = threading.Barrier(12)
    admitted = 0
    blocked = 0
    lock = threading.Lock()

    def worker() -> None:
        nonlocal admitted, blocked
        barrier.wait()
        try:
            scope.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
            with lock:
                admitted += 1
            scope.record_success()
        except LLMProviderBudgetExceededError:
            with lock:
                blocked += 1

    threads = [threading.Thread(target=worker) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    scope.release()

    assert admitted == 4
    assert blocked == 8
    assert global_budget.remaining_requests == 6
    sc = scope.get_stage_counters()
    gc = global_budget.get_counters()
    assert sc.attempted_requests == gc.attempted_requests == 4
    assert sc.succeeded_requests == gc.succeeded_requests == 4
    assert sc.blocked_requests == gc.blocked_requests == 8
    assert sc.in_flight_requests == gc.in_flight_requests == 0


# ---------------------------------------------------------------------------
# C. Synchronized Conservative Round 2 Admission (StageScopedProviderBudget + Phase 3.4 Policy)
# ---------------------------------------------------------------------------


def test_reanalysis_admission_synchronized_with_stage_scoped_verifier_budget() -> None:
    session, tool_ctx = _open_ctx()
    try:
        _, bounded = _make_executable_plan(tool_ctx)
        reanalysis_plan = validate_investigation_plan(
            CandidateInvestigationPlan(
                plan_status=PlanDecision.EXECUTABLE,
                objective="Compute quantity stats.",
                steps=[
                    PlanStep(
                        step_id="re_qty",
                        purpose="Compute quantity descriptive stats.",
                        operation=PlannedOperationCategory.FILTERED_DESCRIPTIVE_STATS,
                        required_columns=["quantity"],
                        expected_output_type=ExpectedStepOutputType.DISTRIBUTION,
                    )
                ],
            ),
            context=bounded,
        )
        vreq = ValidatedReAnalysisRequest(
            validated_plan=reanalysis_plan,
            permitted_tools=(AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS,),
            target_step_ids=(),
            additional_checks=("Inspect quantity.",),
            reason="Need quantity check.",
        )
        wf_cfg = MultiAgentWorkflowConfig()  # Conservative Round 2 threshold = 4 + 2 + 2 = 8.
        ver_cfg = wf_cfg.to_verifier_config()
        assert ver_cfg.min_provider_requests_for_reanalysis == 8

        # Case 1: 8 global requests remaining -> ADMITTED even inside Verifier scope (cap 2)!
        g_ok = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=16))
        for _ in range(7):
            g_ok.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
            g_ok.record_success()
        v_scope_ok = StageScopedProviderBudget(
            g_ok,
            stage_name="verifier_round_1",
            stage_max_requests=2,
            downstream_reserved_requests=2,
        )
        with v_scope_ok:
            v_scope_ok.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
            v_scope_ok.record_success()
            # Stage remaining is only 1, while global remaining is 8!
            assert v_scope_ok.remaining_requests == 1
            assert v_scope_ok.global_remaining_requests == 8
            adm_ok = evaluate_reanalysis_admission(
                vreq,
                current_round=1,
                tool_context=tool_ctx,
                provider_budget=v_scope_ok,
                config=ver_cfg,
            )
            assert adm_ok.admitted is True
            assert adm_ok.remaining_provider_requests == 8
            assert adm_ok.required_provider_requests == 8

        # Confirm Flow Round 2 Analyst allocation gets full 4 requests while reserving 4!
        c2, r2, eff2 = compute_stage_provider_allocation(
            g_ok, stage=MultiAgentStageName.ANALYST_ROUND_2, config=wf_cfg
        )
        assert (c2, r2, eff2) == (4, 4, 4)

        # Case 2: 7 global requests remaining -> DENIED (no reduced Round 2 allocation admitted!).
        g_low = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=16))
        for _ in range(9):
            g_low.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
            g_low.record_success()
        assert g_low.remaining_requests == 7
        adm_low = evaluate_reanalysis_admission(
            vreq,
            current_round=1,
            tool_context=tool_ctx,
            provider_budget=g_low,
            config=ver_cfg,
        )
        assert adm_low.admitted is False
        assert "insufficient_provider_budget" in adm_low.denial_reasons

        # Case 3: Round 2 NEVER admits a third round!
        adm_r2 = evaluate_reanalysis_admission(
            vreq,
            current_round=2,
            tool_context=tool_ctx,
            provider_budget=g_ok,
            config=ver_cfg,
        )
        assert adm_r2.admitted is False
        assert "max_reanalysis_rounds_reached" in adm_r2.denial_reasons
    finally:
        tool_ctx.release()
        session.close()


# ---------------------------------------------------------------------------
# D. Lifecycle, Pre-flight Validation & Consecutive Session Reuse
# ---------------------------------------------------------------------------


def test_preflight_validation_session_ownership_and_consecutive_context_isolation() -> None:
    session = AnalyticalSession.from_csv(io.BytesIO(SAMPLE_CSV.encode("utf-8")))
    try:
        # Invalid session / raise_on_failure / llm_config / missing key fail BEFORE CrewAI import!
        with pytest.raises(OrchestrationInputError) as e1:
            run_multi_agent_investigation("not-a-session", "Count rows.")  # type: ignore[arg-type]
        assert e1.value.details.get("reason") == "invalid_session_type"

        with pytest.raises(OrchestrationInputError) as e2:
            run_multi_agent_investigation(session, "Count rows.", raise_on_failure="yes")  # type: ignore[arg-type]
        assert e2.value.details.get("reason") == "invalid_raise_on_failure_type"

        with pytest.raises(OrchestrationInputError) as e3:
            run_multi_agent_investigation(session, "Count rows.", llm_config="bad")  # type: ignore[arg-type]
        assert e3.value.details.get("reason") == "invalid_llm_config_type"

        no_key_cfg = LLMConfig(api_key=None)
        with pytest.raises(LLMConfigurationError) as e4:
            run_multi_agent_investigation(session, "Count rows.", llm_config=no_key_cfg)
        assert e4.value.details.get("env_var") == "LLM_API_KEY"
        assert not session.is_closed

        # Active context already bound to session fails cleanly without closing session!
        active_ctx = AnalyticalToolContext(session, config=ToolExecutionConfig())
        try:
            with pytest.raises(OrchestrationInputError) as e5:
                run_multi_agent_investigation(
                    session,
                    "Count rows.",
                    llm_config=LLMConfig(api_key="AIzaSy_DUMMY_PREFLIGHT_123"),
                )
            assert e5.value.details.get("reason") == "active_context_already_bound"
            assert not session.is_closed
        finally:
            active_ctx.release()

        # Consecutive investigations on same caller-owned session isolate evidence completely!
        ctx_a = AnalyticalToolContext(session, config=ToolExecutionConfig())
        try:
            resp_a = execute_analytical_tool(ctx_a, AnalyticalToolName.COUNT_ROWS, {})
            ev_a_id = resp_a.evidence_id
            assert ev_a_id is not None
        finally:
            ctx_a.release()

        ctx_b = AnalyticalToolContext(session, config=ToolExecutionConfig())
        try:
            assert ctx_b.list_evidence_ids() == ()
            assert ctx_b.get_evidence(ev_a_id) is None
        finally:
            ctx_b.release()
        assert not session.is_closed
    finally:
        session.close()

    # Closed session rejected immediately.
    with pytest.raises(OrchestrationInputError) as e_closed:
        run_multi_agent_investigation(
            session,
            "Count rows.",
            llm_config=LLMConfig(api_key="AIzaSy_DUMMY_PREFLIGHT_123"),
        )
    assert e_closed.value.details.get("reason") == "session_closed"


# ---------------------------------------------------------------------------
# E. Planner Non-Answer Short-Circuit & Metrics Reconciliation
# ---------------------------------------------------------------------------


def test_planner_non_answer_reports_and_metrics_reconciliation() -> None:
    session, tool_ctx = _open_ctx()
    try:
        clar_plan, bounded = _make_non_answer_plan(
            tool_ctx, decision=PlanDecision.NEEDS_CLARIFICATION
        )
        unsup_plan, _ = _make_non_answer_plan(tool_ctx, decision=PlanDecision.UNSUPPORTED)
        exec_plan, _ = _make_executable_plan(tool_ctx)

        r_clar = build_deterministic_planner_non_answer_report(
            "What is the best performance?", clar_plan, bounded
        )
        assert r_clar.answer_status is ReportAnswerStatus.NEEDS_CLARIFICATION
        assert r_clar.answer_completeness is ReportAnswerCompleteness.INSUFFICIENT
        assert r_clar.rounds_analyzed == 0
        assert r_clar.effective_verification_decision is None
        assert r_clar.report_generation_mode == "deterministic_non_answer"
        assert r_clar.verified_findings == ()
        assert r_clar.evidence_records == ()
        assert r_clar.validated_chart_specs == ()
        assert (
            r_clar.unverified_commentary.planner_clarification_request
            == clar_plan.clarification_request
        )
        assert r_clar.unverified_commentary.planner_unsupported_reason is None
        assert r_clar.unverified_commentary.suggested_limitations == clar_plan.limitations

        r_unsup = build_deterministic_planner_non_answer_report(
            "Predict customer churn.", unsup_plan, bounded
        )
        assert r_unsup.answer_status is ReportAnswerStatus.UNSUPPORTED
        assert r_unsup.rounds_analyzed == 0
        assert r_unsup.effective_verification_decision is None
        assert (
            r_unsup.unverified_commentary.planner_unsupported_reason
            == unsup_plan.unsupported_reason
        )
        assert r_unsup.unverified_commentary.planner_clarification_request is None

        # Executable plan rejected by Planner non-answer assembler.
        with pytest.raises(OrchestrationStateError):
            build_deterministic_planner_non_answer_report("Count rows.", exec_plan, bounded)

        # Cannot fabricate VerificationDecision on NEEDS_CLARIFICATION report.
        with pytest.raises(ValidationError):
            FinalAnalyticalReport(
                report_title="Bad",
                question="Q",
                dataset_fingerprint=bounded.dataset_fingerprint,
                dataset_profile_id=bounded.dataset_profile_id,
                rounds_analyzed=0,
                effective_verification_decision=VerificationDecision.INSUFFICIENT_EVIDENCE,
                answer_status=ReportAnswerStatus.NEEDS_CLARIFICATION,
                answer_completeness=ReportAnswerCompleteness.INSUFFICIENT,
                report_generation_mode="deterministic_non_answer",
                unverified_commentary=UnverifiedReportCommentary(
                    executive_summary="E",
                    methodology_summary="M",
                    planner_clarification_request="Clarify.",
                ),
            )

        # Metrics reconciliation catches global vs stage mismatch.
        pc_2 = _zero_provider_counters().model_copy(
            update={
                "attempted_requests": 2,
                "succeeded_requests": 2,
                "sync_generate_content_attempts": 2,
            }
        )
        s_only_1 = StageExecutionSummary(
            stage=MultiAgentStageName.PLANNER,
            round_number=0,
            status="completed",
            elapsed_ms=5.0,
            provider_allowance=2,
            provider_requests_attempted=1,
            provider_requests_succeeded=1,
        )
        with pytest.raises(ValidationError):
            MultiAgentExecutionMetrics(
                provider_counters=pc_2,
                tool_calls_admitted=0,
                tool_calls_succeeded=0,
                tool_calls_failed=0,
                tool_calls_interrupted=0,
                evidence_record_count=0,
                retained_report_evidence_count=0,
                recoverable_tool_failures=0,
                rounds_analyzed=0,
                reanalysis_rounds_executed=0,
                native_tool_calling_verified=False,
                tool_context_elapsed_seconds=0.0,
                total_elapsed_ms=5.0,
                stage_summaries=(s_only_1,),
            )
    finally:
        tool_ctx.release()
        session.close()


# ---------------------------------------------------------------------------
# F. Privacy, Sanitization & Zero Eager Framework Imports
# ---------------------------------------------------------------------------


def test_error_sanitization_no_secrets_and_zero_eager_framework_imports() -> None:
    secret_token = "AIzaSy_SECRET_SHOULD_NEVER_APPEAR_999"
    raw_err = OrchestrationBudgetExceededError(
        f"Provider rejected key={secret_token} raw prompt='SELECT * FROM secret'",
        details={
            "reason": "downstream_reservation_protected",
            "secret": secret_token,
            "max_provider_requests": 16,
        },
    )
    sanitized_exc, failure_info = _sanitize_workflow_error(raw_err)
    assert isinstance(sanitized_exc, OrchestrationBudgetExceededError)
    assert sanitized_exc.__cause__ is None
    assert sanitized_exc.__context__ is None
    assert secret_token not in str(sanitized_exc)
    assert secret_token not in failure_info.message
    assert failure_info.reason == "downstream_reservation_protected"
    assert "secret" not in sanitized_exc.details

    # Confirm zero eager CrewAI or google.genai imports during all deterministic tests!
    assert "crewai" not in sys.modules
    assert "google.genai" not in sys.modules


def test_acceptance_item1_default_vs_custom_budget_arithmetic() -> None:
    """Item 1: Default policy blocks 4-request executable run; 1-request Planner short-circuit
    remains viable; custom Scenario 9 config legitimately yields (2, 2, 1, 0)."""
    default_cfg = MultiAgentWorkflowConfig(
        provider_budget=ProviderRequestBudgetConfig(max_provider_requests=4)
    )
    g_def = ProviderRequestBudget(default_cfg.provider_budget)
    assert compute_stage_provider_allocation(
        g_def, stage=MultiAgentStageName.PLANNER, config=default_cfg
    ) == (2, 0, 2)
    g_def.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
    g_def.record_success()
    # After Planner consumes 1/4 (3 remaining), default reserve=4 leaves effective=0 < 2!
    assert compute_stage_provider_allocation(
        g_def, stage=MultiAgentStageName.ANALYST_ROUND_1, config=default_cfg
    ) == (6, 4, 0)

    # 1-request global budget still admits Planner (downstream_reserve=0 -> effective=1).
    one_req_cfg = MultiAgentWorkflowConfig(
        provider_budget=ProviderRequestBudgetConfig(max_provider_requests=1)
    )
    g_one = ProviderRequestBudget(one_req_cfg.provider_budget)
    assert compute_stage_provider_allocation(
        g_one, stage=MultiAgentStageName.PLANNER, config=one_req_cfg
    ) == (2, 0, 1)

    # Custom tight Scenario 9 config: max=4, min_analyst_r1=1, min_verifier_r1=1, min_reporter=0.
    s9_cfg = MultiAgentWorkflowConfig(
        provider_budget=ProviderRequestBudgetConfig(max_provider_requests=4),
        min_analyst_round1_requests=1,
        min_verifier_round1_reserve=1,
        min_reporter_reserve=0,
        max_reanalysis_rounds=0,
    )
    g_s9 = ProviderRequestBudget(s9_cfg.provider_budget)
    assert compute_stage_provider_allocation(
        g_s9, stage=MultiAgentStageName.PLANNER, config=s9_cfg
    ) == (2, 0, 2)
    g_s9.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
    g_s9.record_success()
    assert compute_stage_provider_allocation(
        g_s9, stage=MultiAgentStageName.ANALYST_ROUND_1, config=s9_cfg
    ) == (6, 1, 2)
    for _ in range(2):
        g_s9.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
        g_s9.record_success()
    assert compute_stage_provider_allocation(
        g_s9, stage=MultiAgentStageName.VERIFIER_ROUND_1, config=s9_cfg
    ) == (2, 0, 1)
    g_s9.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
    g_s9.record_success()
    assert g_s9.remaining_requests == 0
    assert compute_stage_provider_allocation(
        g_s9,
        stage=MultiAgentStageName.REPORTER,
        config=s9_cfg,
        zero_sdk_deterministic_reporter=True,
    ) == (0, 0, 0)


def test_acceptance_item2_settlement_boundaries_invalid_kind_release_and_stream_init() -> None:
    """Item 2: Distinguish aggregate counter conservation from SDK-wrapper per-request settlement;
    verify invalid kind zero-mutation, post-release settlement of in-flight calls, and bad stream
    __iter__ settlement."""
    from types import SimpleNamespace

    from datasense.llm.budget import _BudgetedModels

    g = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=6))
    scope = StageScopedProviderBudget(
        g, stage_name="analyst_round_1", stage_max_requests=4, downstream_reserved_requests=0
    )

    # 1. Invalid ProviderRequestKind leaves both stage and global counters completely untouched.
    with pytest.raises(LLMConfigurationError) as bad_kind:
        scope.reserve("not_a_kind")  # type: ignore[arg-type]
    assert bad_kind.value.details.get("reason") == "invalid_provider_request_kind"
    assert g.get_counters().attempted_requests == 0
    assert g.get_counters().blocked_requests == 0
    assert scope.get_stage_counters().attempted_requests == 0
    assert scope.get_stage_counters().blocked_requests == 0

    # 2. Release blocks NEW reservations while allowing an already-in-flight call to settle!
    scope.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
    scope.release()
    assert scope.get_stage_counters().in_flight_requests == 1
    with pytest.raises(LLMProviderBudgetExceededError) as rel_err:
        scope.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
    assert rel_err.value.details.get("reason") == "stage_budget_released"
    scope.record_success()
    assert scope.get_stage_counters().in_flight_requests == 0
    assert g.get_counters().in_flight_requests == 0
    assert g.get_counters().succeeded_requests == 1

    # 3. Documented limitation of direct low-level API: aggregate conservation (settled < attempted)
    # permits settling twice while 2 requests are simultaneously in flight, rejecting on the 3rd.
    scope2 = StageScopedProviderBudget(
        g, stage_name="verifier_round_1", stage_max_requests=4, downstream_reserved_requests=0
    )
    scope2.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
    scope2.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
    scope2.record_success()
    scope2.record_success()  # Aggregate settled == attempted == 2.
    with pytest.raises(LLMConfigurationError) as over_err:
        scope2.record_success()
    assert over_err.value.details.get("reason") == "provider_request_double_settlement"
    scope2.release()

    # 4. SDK wrapper guarantees per-request settlement even if raw stream __iter__ raises!
    class _BrokenStream:
        def __iter__(self):
            raise RuntimeError("stream iter failed")

    raw_models = SimpleNamespace(generate_content_stream=lambda *a, **kw: _BrokenStream())
    g_stream = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=2))
    bm = _BudgetedModels(raw_models, g_stream, fail_fast_on_context_overflow=True)
    with pytest.raises(RuntimeError, match="stream iter failed"):
        bm.generate_content_stream()
    sc = g_stream.get_counters()
    assert sc.attempted_requests == 1
    assert sc.failed_requests == 1
    assert sc.in_flight_requests == 0


def test_acceptance_item5_stage_history_order_round_tool_reconciliation_and_snapshots() -> None:
    """Item 5: Enforce stage-round consistency, canonical non-duplicate stage history, full tool
    outcome reconciliation, and defensive snapshot isolation."""
    # 1. Stage-round mismatch rejected.
    with pytest.raises(ValidationError):
        StageExecutionSummary(
            stage=MultiAgentStageName.ANALYST_ROUND_1,
            round_number=2,
            status="completed",
            elapsed_ms=1.0,
        )
    with pytest.raises(ValidationError):
        StageExecutionSummary(
            stage=MultiAgentStageName.PLANNER,
            round_number=1,
            status="completed",
            elapsed_ms=1.0,
        )

    # 2. Stage tool conservation: succeeded + failed + interrupted must equal admitted.
    with pytest.raises(ValidationError):
        StageExecutionSummary(
            stage=MultiAgentStageName.ANALYST_ROUND_1,
            round_number=1,
            status="completed",
            elapsed_ms=1.0,
            tool_calls_admitted=2,
            tool_calls_succeeded=1,
            tool_calls_failed=0,
            tool_calls_interrupted=0,
        )

    s_init = StageExecutionSummary(
        stage=MultiAgentStageName.INITIALIZE, round_number=0, status="completed", elapsed_ms=1.0
    )
    s_plan = StageExecutionSummary(
        stage=MultiAgentStageName.PLANNER, round_number=0, status="completed", elapsed_ms=1.0
    )
    s_pna = StageExecutionSummary(
        stage=MultiAgentStageName.PLANNER_NON_ANSWER,
        round_number=0,
        status="completed",
        elapsed_ms=1.0,
    )
    s_a1 = StageExecutionSummary(
        stage=MultiAgentStageName.ANALYST_ROUND_1,
        round_number=1,
        status="completed",
        elapsed_ms=1.0,
        tool_calls_admitted=1,
        tool_calls_succeeded=1,
        evidence_created_count=1,
    )
    s_plan_fail = StageExecutionSummary(
        stage=MultiAgentStageName.PLANNER,
        round_number=0,
        status="failed",
        elapsed_ms=1.0,
        failure_reason="invalid_plan",
    )

    def _mk_metrics(
        summaries,
        *,
        t_adm=0,
        t_suc=0,
        t_fail=0,
        t_int=0,
        by_tool=(),
        ev=0,
    ):
        return MultiAgentExecutionMetrics(
            provider_counters=_zero_provider_counters(),
            tool_calls_admitted=t_adm,
            tool_calls_succeeded=t_suc,
            tool_calls_failed=t_fail,
            tool_calls_interrupted=t_int,
            tool_calls_by_tool=by_tool,
            evidence_record_count=ev,
            retained_report_evidence_count=0,
            recoverable_tool_failures=0,
            rounds_analyzed=1 if s_a1 in summaries else 0,
            reanalysis_rounds_executed=0,
            native_tool_calling_verified=False,
            tool_context_elapsed_seconds=0.0,
            total_elapsed_ms=2.0,
            stage_summaries=summaries,
        )

    # Duplicate stage rejected.
    with pytest.raises(ValidationError):
        _mk_metrics((s_init, s_plan, s_plan))
    # Out-of-order stages rejected.
    with pytest.raises(ValidationError):
        _mk_metrics((s_plan, s_init))
    # Conflicting branches (planner_non_answer + analyst_round_1) rejected.
    with pytest.raises(ValidationError):
        _mk_metrics(
            (s_init, s_plan, s_pna, s_a1), t_adm=1, t_suc=1, by_tool=(("count_rows", 1),), ev=1
        )
    # Stage after failed stage rejected.
    with pytest.raises(ValidationError):
        _mk_metrics(
            (s_init, s_plan_fail, s_a1), t_adm=1, t_suc=1, by_tool=(("count_rows", 1),), ev=1
        )
    # Tool outcome mismatch (stage succeeded=1 vs global failed=1) rejected.
    with pytest.raises(ValidationError):
        _mk_metrics(
            (s_init, s_plan, s_a1), t_adm=1, t_suc=0, t_fail=1, by_tool=(("count_rows", 1),), ev=1
        )
    # tool_calls_by_tool sum mismatch rejected.
    with pytest.raises(ValidationError):
        _mk_metrics((s_init, s_plan, s_a1), t_adm=1, t_suc=1, by_tool=(), ev=1)
    # Valid sequence passes.
    valid_m = _mk_metrics(
        (s_init, s_plan, s_a1), t_adm=1, t_suc=1, by_tool=(("count_rows", 1),), ev=1
    )
    assert valid_m.tool_calls_admitted == 1


# ---------------------------------------------------------------------------
# G. Phase 3.7 Application-Facing JSON Serialization & Precision Verification
# ---------------------------------------------------------------------------


def test_application_facing_json_serialization_all_outcomes_and_precision() -> None:
    """Verify safe, lossless JSON serialization (`model_dump(mode='json')` + `json.dumps`)
    across all application-facing terminal workflow states (complete answered + chart + rich
    types, partial answer, Planner clarification, Planner unsupported, insufficient evidence,
    and controlled failure) with zero runtime/secret leakage and authoritative vs. unverified
    separation."""
    from datasense.orchestration import (
        AnalystStageMetrics,
        CandidateAnalysisOutput,
        CandidateAnalyticalReport,
        CandidateChartSpec,
        CandidateEvidenceClaim,
        CandidateVerificationAssessment,
        ChartType,
        ClaimType,
        ClaimValueType,
        DataAnalystStageResult,
        SanitizedToolFailureSummary,
        VerificationAnalystStageResult,
        VerifierStageMetrics,
        build_deterministic_non_answer_report,
        revalidate_analyst_handoff,
        revalidate_reporting_handoff,
        validate_and_assemble_report,
        validate_verification_assessment,
        verify_candidate_analysis_claims,
    )

    rich_csv = (
        "order_date,recorded_at,region,exact_units,revenue\n"
        "2025-01-10,2025-01-10T10:00:00+02:00,North,9007199254740993,100.5\n"
        "2025-01-11,2025-01-11T12:30:00+00:00,South,9007199254740995,250.25\n"
        "2025-01-12,2025-01-12T15:45:00-05:00,East,9007199254740997,\n"
    )
    session, tool_ctx = _open_ctx(rich_csv)
    try:
        bounded = build_bounded_dataset_context(
            tool_ctx.get_dataset_profile(),
            tool_ctx.get_dataset_schema(),
        )
        exec_plan = validate_investigation_plan(
            CandidateInvestigationPlan(
                plan_status=PlanDecision.EXECUTABLE,
                objective="Aggregate revenue by region and inspect exact integer/temporal records.",
                steps=[
                    PlanStep(
                        step_id="step_agg",
                        purpose="Sum revenue by region.",
                        operation=PlannedOperationCategory.GROUPED_AGGREGATION,
                        required_columns=["region", "revenue"],
                        expected_output_type=ExpectedStepOutputType.TABULAR_CELL,
                    ),
                    PlanStep(
                        step_id="step_sql",
                        purpose=(
                            "Inspect temporal, exact_int_string, decimal_string, and null cells."
                        ),
                        operation=PlannedOperationCategory.VALIDATED_SQL_QUERY,
                        required_columns=["order_date", "recorded_at", "exact_units", "revenue"],
                        expected_output_type=ExpectedStepOutputType.TABULAR_CELL,
                        depends_on=["step_agg"],
                    ),
                ],
            ),
            context=bounded,
        )

        # Execute real deterministic tools to obtain genuine DuckDB EvidenceRecords.
        agg_res = execute_analytical_tool(
            tool_ctx,
            AnalyticalToolName.GROUPED_AGGREGATION,
            {
                "group_by": ["region"],
                "aggregations": [{"op": "sum", "column": "revenue", "alias": "total_revenue"}],
                "order_by": [{"column": "total_revenue", "direction": "desc"}],
            },
        )
        assert agg_res.status == "ok" and agg_res.evidence_id is not None

        sql_res = execute_analytical_tool(
            tool_ctx,
            AnalyticalToolName.EXECUTE_VALIDATED_SQL,
            {
                "sql": (
                    "SELECT order_date, recorded_at, exact_units, revenue, "
                    "12345678901234567890.12345 AS exact_dec "
                    "FROM dataset ORDER BY order_date ASC"
                )
            },
        )
        assert sql_res.status == "ok" and sql_res.evidence_id is not None

        cand_analysis = CandidateAnalysisOutput(
            answer_status="answered",
            candidate_claims=[
                CandidateEvidenceClaim(
                    claim_type=ClaimType.TABULAR_CELL,
                    label="South total revenue",
                    evidence_id=agg_res.evidence_id,
                    column="total_revenue",
                    row_key_column="region",
                    row_key_value="South",
                    value_type=ClaimValueType.FLOAT,
                    claimed_value=250.25,
                ),
                CandidateEvidenceClaim(
                    claim_type=ClaimType.TABULAR_CELL,
                    label="First exact large integer unit count",
                    evidence_id=sql_res.evidence_id,
                    column="exact_units",
                    row_index=0,
                    value_type=ClaimValueType.EXACT_INT_STRING,
                    claimed_value="9007199254740993",
                ),
                CandidateEvidenceClaim(
                    claim_type=ClaimType.TABULAR_CELL,
                    label="Exact decimal value for first row",
                    evidence_id=sql_res.evidence_id,
                    column="exact_dec",
                    row_index=0,
                    value_type=ClaimValueType.DECIMAL_STRING,
                    claimed_value="12345678901234567890.12345",
                ),
                CandidateEvidenceClaim(
                    claim_type=ClaimType.TABULAR_CELL,
                    label="Missing East revenue cell",
                    evidence_id=sql_res.evidence_id,
                    column="revenue",
                    row_index=2,
                    value_type=ClaimValueType.NULL,
                    claimed_value=None,
                ),
            ],
            executed_step_ids=["step_agg", "step_sql"],
            skipped_step_ids=[],
            unanswered_aspects=[],
            unverified_narrative="Unverified analyst commentary.",
            limitations=[],
        )
        ver_det = verify_candidate_analysis_claims(
            cand_analysis,
            context=tool_ctx,
            round_number=1,
            valid_plan_step_ids=frozenset({"step_agg", "step_sql"}),
        )
        assert ver_det.accepted_claim_count == 4

        pc_1 = _zero_provider_counters().model_copy(
            update={
                "attempted_requests": 1,
                "succeeded_requests": 1,
                "sync_generate_content_attempts": 1,
            }
        )
        analyst_stage_res = DataAnalystStageResult(
            round_number=1,
            question="Revenue by region and exact order records?",
            dataset_fingerprint=bounded.dataset_fingerprint,
            dataset_profile_id=bounded.dataset_profile_id,
            permitted_stage_tools=(
                AnalyticalToolName.INSPECT_SCHEMA,
                AnalyticalToolName.GROUPED_AGGREGATION,
                AnalyticalToolName.EXECUTE_VALIDATED_SQL,
            ),
            verification=ver_det,
            unverified_narrative="Unverified analyst commentary.",
            tool_failures=(),
            metrics=AnalystStageMetrics(
                provider_requests_used=1,
                provider_counters=pc_1,
                tool_calls_admitted_delta=2,
                tool_calls_succeeded_delta=2,
                tool_calls_failed_delta=0,
                tool_calls_interrupted_delta=0,
                tool_calls_by_tool_delta=(
                    ("grouped_aggregation", 1),
                    ("execute_validated_sql", 1),
                ),
                cumulative_tool_calls_admitted=2,
                evidence_created_in_stage=(agg_res.evidence_id, sql_res.evidence_id),
                evidence_created_count=2,
                cumulative_evidence_count=2,
                accepted_claim_count=4,
                rejected_claim_count=0,
                recoverable_tool_failures=0,
                native_tool_calling_verified=True,
                elapsed_ms=12.0,
            ),
        )

        all_refs = [
            FindingRef(round_number=1, finding_id="F1"),
            FindingRef(round_number=1, finding_id="F2"),
            FindingRef(round_number=1, finding_id="F3"),
            FindingRef(round_number=1, finding_id="F4"),
        ]
        cand_ver_complete = CandidateVerificationAssessment(
            decision=VerificationDecision.ACCEPT,
            accepted_finding_refs=all_refs,
            excluded_findings=[],
            relevance_assessment="All findings are directly relevant.",
            methodology_assessment="Approved deterministic tools used.",
            completeness_assessment="Complete.",
            causal_overclaim_detected=False,
            identified_gaps=[],
            identified_limitations=[],
            reanalysis_request=None,
        )
        cand_ver_partial = CandidateVerificationAssessment(
            decision=VerificationDecision.ACCEPT,
            accepted_finding_refs=[FindingRef(round_number=1, finding_id="F1")],
            excluded_findings=[],
            relevance_assessment="Revenue aggregation is relevant.",
            methodology_assessment="Approved grouped aggregation used.",
            completeness_assessment="Partial due to missing margin column.",
            causal_overclaim_detected=False,
            identified_gaps=["Profit margin not present in dataset."],
            identified_limitations=[],
            reanalysis_request=None,
        )

        budget_for_ver = ProviderRequestBudget(
            ProviderRequestBudgetConfig(max_provider_requests=16)
        )
        analyst_handoff = revalidate_analyst_handoff(
            "Revenue by region and exact order records?",
            exec_plan,
            (analyst_stage_res,),
            tool_context=tool_ctx,
        )
        val_ver_complete = validate_verification_assessment(
            cand_ver_complete,
            handoff=analyst_handoff,
            tool_context=tool_ctx,
            provider_budget=budget_for_ver,
        )
        val_ver_partial = validate_verification_assessment(
            cand_ver_partial,
            handoff=analyst_handoff,
            tool_context=tool_ctx,
            provider_budget=budget_for_ver,
        )
        ver_metrics = VerifierStageMetrics(
            provider_counters=pc_1,
            provider_requests_used=1,
            tool_calls_admitted_delta=0,
            evidence_created_count=0,
            cumulative_tool_calls_admitted=2,
            cumulative_evidence_count=2,
            verified_findings_reviewed=4,
            rejected_claims_reviewed=0,
            verification_input_bytes=256,
            elapsed_ms=5.0,
        )
        agg_ev = tool_ctx.get_evidence(agg_res.evidence_id)
        assert agg_ev is not None
        agg_ref = [
            ref for ref in ver_det.evidence_references if ref.evidence_id == agg_res.evidence_id
        ][0]
        ver_stage_complete = VerificationAnalystStageResult(
            current_round=1,
            question="Revenue by region and exact order records?",
            dataset_fingerprint=bounded.dataset_fingerprint,
            dataset_profile_id=bounded.dataset_profile_id,
            assessment=val_ver_complete,
            accepted_verified_findings=ver_det.verified_findings,
            evidence_references=ver_det.evidence_references,
            evidence_records=ver_det.evidence_records,
            metrics=ver_metrics,
        )
        ver_stage_partial = VerificationAnalystStageResult(
            current_round=1,
            question="Revenue by region and exact order records?",
            dataset_fingerprint=bounded.dataset_fingerprint,
            dataset_profile_id=bounded.dataset_profile_id,
            assessment=val_ver_partial,
            accepted_verified_findings=(ver_det.verified_findings[0],),
            evidence_references=(agg_ref,),
            evidence_records=(agg_ev,),
            metrics=ver_metrics,
        )

        cand_rep_complete = CandidateAnalyticalReport(
            title="Model-Suggested Regional Revenue Headline",
            executive_summary="South leads revenue at 250.25; exact IDs and dates preserved.",
            methodology_summary="Grouped revenue aggregation and validated SQL inspection.",
            referenced_finding_refs=all_refs,
            interpretations=["East has a missing revenue value."],
            suggested_limitations=["Only three synthetic rows."],
            suggested_follow_ups=["Investigate missing East revenue."],
            chart_specs=[
                CandidateChartSpec(
                    chart_id="rev_by_region",
                    chart_type=ChartType.BAR,
                    evidence_id=agg_res.evidence_id,
                    x_column="region",
                    y_column="total_revenue",
                    series_column=None,
                    title="Suggested Bar Title",
                    x_label="Region",
                    y_label="Total Revenue",
                    description="Bar comparison of regional revenue.",
                )
            ],
        )
        rep_handoff_complete = revalidate_reporting_handoff(
            "Revenue by region and exact order records?",
            exec_plan,
            (analyst_stage_res,),
            ver_stage_complete,
            tool_context=tool_ctx,
        )
        report_complete = validate_and_assemble_report(
            cand_rep_complete,
            handoff=rep_handoff_complete,
            tool_context=tool_ctx,
        )

        cand_rep_partial = CandidateAnalyticalReport(
            title="Model-Suggested Partial Headline",
            executive_summary="South revenue is 250.25; margin gap remains.",
            methodology_summary="Grouped revenue aggregation.",
            referenced_finding_refs=[FindingRef(round_number=1, finding_id="F1")],
            interpretations=[],
            suggested_limitations=[],
            suggested_follow_ups=[],
            chart_specs=[],
        )
        rep_handoff_partial = revalidate_reporting_handoff(
            "Revenue by region and exact order records?",
            exec_plan,
            (analyst_stage_res,),
            ver_stage_partial,
            tool_context=tool_ctx,
        )
        report_partial = validate_and_assemble_report(
            cand_rep_partial,
            handoff=rep_handoff_partial,
            tool_context=tool_ctx,
        )

        # Insufficient evidence (zero-finding deterministic non-answer).
        cand_ver_insuff = CandidateVerificationAssessment(
            decision=VerificationDecision.INSUFFICIENT_EVIDENCE,
            accepted_finding_refs=[],
            excluded_findings=[],
            relevance_assessment="No relevant findings.",
            methodology_assessment="No findings accepted.",
            completeness_assessment="Insufficient.",
            causal_overclaim_detected=False,
            identified_gaps=["Required metrics unavailable."],
            identified_limitations=["Insufficient verified evidence."],
            reanalysis_request=None,
        )
        val_ver_insuff = validate_verification_assessment(
            cand_ver_insuff,
            handoff=analyst_handoff,
            tool_context=tool_ctx,
            provider_budget=budget_for_ver,
        )
        ver_stage_insuff = VerificationAnalystStageResult(
            current_round=1,
            question="Revenue by region and exact order records?",
            dataset_fingerprint=bounded.dataset_fingerprint,
            dataset_profile_id=bounded.dataset_profile_id,
            assessment=val_ver_insuff,
            metrics=ver_metrics,
        )
        rep_handoff_insuff = revalidate_reporting_handoff(
            "Revenue by region and exact order records?",
            exec_plan,
            (analyst_stage_res,),
            ver_stage_insuff,
            tool_context=tool_ctx,
        )
        report_insuff = build_deterministic_non_answer_report(
            rep_handoff_insuff,
            tool_context=tool_ctx,
        )

        # Planner clarification & unsupported deterministic non-answer reports.
        clar_plan, _ = _make_non_answer_plan(tool_ctx, decision=PlanDecision.NEEDS_CLARIFICATION)
        unsup_plan, _ = _make_non_answer_plan(tool_ctx, decision=PlanDecision.UNSUPPORTED)
        report_clar = build_deterministic_planner_non_answer_report(
            "Best performance?", clar_plan, bounded
        )
        report_unsup = build_deterministic_planner_non_answer_report(
            "Predict churn?", unsup_plan, bounded
        )

        # Build valid reconciled metrics for completed & failed MultiAgentWorkflowState snapshots.
        s_init = StageExecutionSummary(
            stage=MultiAgentStageName.INITIALIZE, round_number=0, status="completed", elapsed_ms=1.0
        )
        s_plan = StageExecutionSummary(
            stage=MultiAgentStageName.PLANNER,
            round_number=0,
            status="completed",
            elapsed_ms=2.0,
            provider_allowance=2,
            provider_requests_attempted=1,
            provider_requests_succeeded=1,
        )
        s_pna = StageExecutionSummary(
            stage=MultiAgentStageName.PLANNER_NON_ANSWER,
            round_number=0,
            status="completed",
            elapsed_ms=0.5,
        )
        s_a1 = StageExecutionSummary(
            stage=MultiAgentStageName.ANALYST_ROUND_1,
            round_number=1,
            status="completed",
            elapsed_ms=12.0,
            provider_allowance=6,
            downstream_reserved_requests=4,
            provider_requests_attempted=2,
            provider_requests_succeeded=2,
            tool_calls_admitted=2,
            tool_calls_succeeded=2,
            evidence_created_count=2,
            accepted_finding_count=4,
        )
        s_v1 = StageExecutionSummary(
            stage=MultiAgentStageName.VERIFIER_ROUND_1,
            round_number=1,
            status="completed",
            elapsed_ms=5.0,
            provider_allowance=2,
            downstream_reserved_requests=2,
            provider_requests_attempted=1,
            provider_requests_succeeded=1,
            reanalysis_admission_status=ReAnalysisAdmissionStatus.NOT_REQUESTED,
        )
        s_rep = StageExecutionSummary(
            stage=MultiAgentStageName.REPORTER,
            round_number=0,
            status="completed",
            elapsed_ms=4.0,
            provider_allowance=2,
            provider_requests_attempted=1,
            provider_requests_succeeded=1,
        )
        s_rep_det = StageExecutionSummary(
            stage=MultiAgentStageName.REPORTER,
            round_number=0,
            status="completed",
            elapsed_ms=0.5,
            provider_allowance=0,
        )
        s_fin = StageExecutionSummary(
            stage=MultiAgentStageName.FINALIZE, round_number=0, status="completed", elapsed_ms=0.5
        )
        s_fail = StageExecutionSummary(
            stage=MultiAgentStageName.PLANNER,
            round_number=0,
            status="failed",
            elapsed_ms=3.0,
            provider_allowance=2,
            provider_requests_attempted=1,
            provider_requests_failed=1,
            failure_reason="provider_api_error",
        )

        def _pc(attempted: int, succeeded: int, failed: int = 0) -> ProviderRequestCounters:
            return _zero_provider_counters().model_copy(
                update={
                    "attempted_requests": attempted,
                    "succeeded_requests": succeeded,
                    "failed_requests": failed,
                    "sync_generate_content_attempts": attempted,
                }
            )

        metrics_complete = MultiAgentExecutionMetrics(
            provider_counters=_pc(5, 5),
            tool_calls_admitted=2,
            tool_calls_succeeded=2,
            tool_calls_failed=0,
            tool_calls_interrupted=0,
            tool_calls_by_tool=(("grouped_aggregation", 1), ("execute_validated_sql", 1)),
            evidence_record_count=2,
            retained_report_evidence_count=len(report_complete.evidence_records),
            recoverable_tool_failures=0,
            rounds_analyzed=1,
            reanalysis_rounds_executed=0,
            native_tool_calling_verified=True,
            tool_context_elapsed_seconds=0.05,
            total_elapsed_ms=25.0,
            stage_summaries=(s_init, s_plan, s_a1, s_v1, s_rep, s_fin),
        )
        metrics_partial = metrics_complete.model_copy(
            update={"retained_report_evidence_count": len(report_partial.evidence_records)}
        )
        metrics_insuff = MultiAgentExecutionMetrics(
            provider_counters=_pc(4, 4),
            tool_calls_admitted=2,
            tool_calls_succeeded=2,
            tool_calls_failed=0,
            tool_calls_interrupted=0,
            tool_calls_by_tool=(("grouped_aggregation", 1), ("execute_validated_sql", 1)),
            evidence_record_count=2,
            retained_report_evidence_count=0,
            recoverable_tool_failures=0,
            rounds_analyzed=1,
            reanalysis_rounds_executed=0,
            native_tool_calling_verified=True,
            tool_context_elapsed_seconds=0.05,
            total_elapsed_ms=20.0,
            stage_summaries=(s_init, s_plan, s_a1, s_v1, s_rep_det, s_fin),
        )
        metrics_planner_na = MultiAgentExecutionMetrics(
            provider_counters=_pc(1, 1),
            tool_calls_admitted=0,
            tool_calls_succeeded=0,
            tool_calls_failed=0,
            tool_calls_interrupted=0,
            tool_calls_by_tool=(),
            evidence_record_count=0,
            retained_report_evidence_count=0,
            recoverable_tool_failures=0,
            rounds_analyzed=0,
            reanalysis_rounds_executed=0,
            native_tool_calling_verified=False,
            tool_context_elapsed_seconds=0.0,
            total_elapsed_ms=4.0,
            stage_summaries=(s_init, s_plan, s_pna, s_fin),
        )
        metrics_failed = MultiAgentExecutionMetrics(
            provider_counters=_pc(1, 0, failed=1),
            tool_calls_admitted=0,
            tool_calls_succeeded=0,
            tool_calls_failed=0,
            tool_calls_interrupted=0,
            tool_calls_by_tool=(),
            evidence_record_count=0,
            retained_report_evidence_count=0,
            recoverable_tool_failures=0,
            rounds_analyzed=0,
            reanalysis_rounds_executed=0,
            native_tool_calling_verified=False,
            tool_context_elapsed_seconds=0.0,
            total_elapsed_ms=4.0,
            stage_summaries=(s_init, s_fail),
        )

        states = {
            "complete": MultiAgentWorkflowState(
                question="Revenue by region and exact order records?",
                dataset_fingerprint=bounded.dataset_fingerprint,
                dataset_profile_id=bounded.dataset_profile_id,
                status=MultiAgentWorkflowStatus.COMPLETED,
                answer_status=report_complete.answer_status,
                answer_completeness=report_complete.answer_completeness,
                current_round=1,
                reanalysis_rounds_executed=0,
                plan=exec_plan,
                verification_history=(val_ver_complete,),
                report=report_complete,
                tool_failures=(
                    SanitizedToolFailureSummary(
                        tool_name="execute_validated_sql",
                        code="UNAUTHORIZED_COLUMN",
                        reason="TOOL_EXECUTION_ERROR",
                        message="Sanitized tool error.",
                        retryable=True,
                    ),
                ),
                stage_summaries=metrics_complete.stage_summaries,
                metrics=metrics_complete,
            ).to_snapshot(),
            "partial": MultiAgentWorkflowState(
                question="Revenue by region and exact order records?",
                dataset_fingerprint=bounded.dataset_fingerprint,
                dataset_profile_id=bounded.dataset_profile_id,
                status=MultiAgentWorkflowStatus.COMPLETED,
                answer_status=report_partial.answer_status,
                answer_completeness=report_partial.answer_completeness,
                current_round=1,
                reanalysis_rounds_executed=0,
                plan=exec_plan,
                verification_history=(val_ver_partial,),
                report=report_partial,
                stage_summaries=metrics_partial.stage_summaries,
                metrics=metrics_partial,
            ).to_snapshot(),
            "clarification": MultiAgentWorkflowState(
                question="Best performance?",
                dataset_fingerprint=bounded.dataset_fingerprint,
                dataset_profile_id=bounded.dataset_profile_id,
                status=MultiAgentWorkflowStatus.COMPLETED,
                answer_status=report_clar.answer_status,
                answer_completeness=report_clar.answer_completeness,
                current_round=0,
                reanalysis_rounds_executed=0,
                plan=clar_plan,
                report=report_clar,
                stage_summaries=metrics_planner_na.stage_summaries,
                metrics=metrics_planner_na,
            ).to_snapshot(),
            "unsupported": MultiAgentWorkflowState(
                question="Predict churn?",
                dataset_fingerprint=bounded.dataset_fingerprint,
                dataset_profile_id=bounded.dataset_profile_id,
                status=MultiAgentWorkflowStatus.COMPLETED,
                answer_status=report_unsup.answer_status,
                answer_completeness=report_unsup.answer_completeness,
                current_round=0,
                reanalysis_rounds_executed=0,
                plan=unsup_plan,
                report=report_unsup,
                stage_summaries=metrics_planner_na.stage_summaries,
                metrics=metrics_planner_na,
            ).to_snapshot(),
            "insufficient": MultiAgentWorkflowState(
                question="Revenue by region and exact order records?",
                dataset_fingerprint=bounded.dataset_fingerprint,
                dataset_profile_id=bounded.dataset_profile_id,
                status=MultiAgentWorkflowStatus.COMPLETED,
                answer_status=report_insuff.answer_status,
                answer_completeness=report_insuff.answer_completeness,
                current_round=1,
                reanalysis_rounds_executed=0,
                plan=exec_plan,
                verification_history=(val_ver_insuff,),
                report=report_insuff,
                stage_summaries=metrics_insuff.stage_summaries,
                metrics=metrics_insuff,
            ).to_snapshot(),
            "failed": MultiAgentWorkflowState(
                question="Revenue by region and exact order records?",
                dataset_fingerprint=bounded.dataset_fingerprint,
                dataset_profile_id=bounded.dataset_profile_id,
                status=MultiAgentWorkflowStatus.FAILED,
                failure=FlowFailureInfo(
                    error_code="ORCHESTRATION_PROVIDER_ERROR",
                    error_type="OrchestrationProviderError",
                    message="LLM provider request failed during workflow execution.",
                    reason="provider_api_error",
                    http_status=503,
                ),
                stage_summaries=metrics_failed.stage_summaries,
                metrics=metrics_failed,
            ).to_snapshot(),
        }

        forbidden_markers = (
            "AIzaSy",
            "DuckDBPyConnection",
            "AnalyticalSession",
            "AnalyticalToolContext",
            "tool_args",
            "Traceback",
            "crewai",
            "GeminiCompletion",
        )

        serialized: dict[str, dict[str, object]] = {}
        for label, st in states.items():
            dumped = st.model_dump(mode="json")
            raw_json = json.dumps(dumped, allow_nan=False)
            parsed = json.loads(raw_json)
            serialized[label] = parsed
            for marker in forbidden_markers:
                assert marker not in raw_json, f"Forbidden marker '{marker}' leaked in '{label}'"
            # Confirm strict round-trip validation of serialized JSON back into Pydantic model.
            rehydrated = MultiAgentWorkflowState.model_validate(parsed)
            assert rehydrated.status is st.status
            assert rehydrated.answer_status is st.answer_status
            assert rehydrated.answer_completeness is st.answer_completeness

        # Verify exact precision & type fidelity in the serialized complete report.
        comp = serialized["complete"]
        assert comp["status"] == "completed"
        assert comp["answer_status"] == "answered"
        assert comp["answer_completeness"] == "complete"
        rep_json = comp["report"]
        assert isinstance(rep_json, dict)
        assert rep_json["report_title"] != "Model-Suggested Regional Revenue Headline"
        assert (
            rep_json["unverified_commentary"]["suggested_title"]
            == "Model-Suggested Regional Revenue Headline"
        )
        # Composite round/finding references preserved cleanly.
        vf_refs = [(f["round_number"], f["finding_id"]) for f in rep_json["verified_findings"]]
        assert vf_refs == [(1, "F1"), (1, "F2"), (1, "F3"), (1, "F4")]
        assert rep_json["verified_findings"][1]["finding"]["verified_value"] == "9007199254740993"
        assert (
            rep_json["verified_findings"][2]["finding"]["verified_value"]
            == "12345678901234567890.12345"
        )
        assert rep_json["verified_findings"][3]["finding"]["verified_value"] is None

        # Verify EvidenceRecord JSON representations (ISO date, UTC ISO datetime, exact_int_string,
        # decimal_string, null, finite float).
        sql_ev_json = [
            rec for rec in rep_json["evidence_records"] if rec["evidence_id"] == sql_res.evidence_id
        ][0]
        col_reps = {c["name"]: c["json_representation"] for c in sql_ev_json["result"]["columns"]}
        assert col_reps["order_date"] == "iso_date"
        assert col_reps["recorded_at"] == "iso_datetime"
        assert col_reps["exact_units"] == "exact_int_string"
        assert col_reps["exact_dec"] == "decimal_string"
        assert col_reps["revenue"] == "float"
        rows = sql_ev_json["result"]["rows"]
        assert rows[0]["order_date"] == "2025-01-10"
        assert rows[0]["recorded_at"].endswith("+00:00")
        assert rows[0]["exact_units"] == "9007199254740993"
        assert rows[0]["exact_dec"] == "12345678901234567890.12345"
        assert rows[0]["revenue"] == 100.5
        assert rows[2]["revenue"] is None

        # Verify validated ChartSpec has zero embedded data arrays & chart extraction is JSON-safe.
        charts = rep_json["validated_chart_specs"]
        assert len(charts) == 1
        assert charts[0]["chart_type"] == "bar"
        assert charts[0]["authoritative_title"] != "Suggested Bar Title"
        assert charts[0]["unverified_presentation"]["suggested_title"] == "Suggested Bar Title"
        assert "data" not in charts[0] and "points" not in charts[0] and "rows" not in charts[0]
        chart_pts = states["complete"].get_chart_data("rev_by_region")
        assert chart_pts is not None and len(chart_pts) == 2
        assert json.dumps(list(chart_pts), allow_nan=False)

        # Verify remaining outcomes serialize expected semantic/technical fields.
        assert serialized["partial"]["answer_completeness"] == "partial"
        assert serialized["clarification"]["answer_status"] == "needs_clarification"
        assert serialized["clarification"]["report"]["rounds_analyzed"] == 0
        assert serialized["clarification"]["report"]["effective_verification_decision"] is None
        assert serialized["unsupported"]["answer_status"] == "unsupported"
        assert serialized["insufficient"]["answer_status"] == "insufficient_evidence"
        assert serialized["insufficient"]["report"]["verified_findings"] == []
        assert serialized["failed"]["status"] == "failed"
        assert serialized["failed"]["report"] is None
        assert states["failed"].get_evidence(agg_res.evidence_id) is None

        # Confirm zero eager framework imports.
        assert "crewai" not in sys.modules
        assert "google.genai" not in sys.modules
    finally:
        tool_ctx.release()
        session.close()
