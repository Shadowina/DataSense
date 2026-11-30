"""Deterministic offline tests for Phase 3.5 reporting handoff, chart validation & assembly.

Zero CrewAI or google-genai imports:
- Covers Section 19 (A–F) and Section 15 (public trust boundaries) without invoking CrewAI
  or any external LLM provider.
"""

from __future__ import annotations

import io
import json
import sys
from typing import Any

import pytest
from pydantic import ValidationError

from datasense.analytics import AnalyticalSession
from datasense.analytics.config import AnalyticsConfig
from datasense.llm import (
    ProviderRequestBudget,
    ProviderRequestBudgetConfig,
)
from datasense.orchestration import (
    AcceptedFindingsBundle,
    AnalystStageMetrics,
    CandidateAnalysisOutput,
    CandidateAnalyticalReport,
    CandidateChartSpec,
    CandidateEvidenceClaim,
    CandidateInvestigationPlan,
    CandidateVerificationAssessment,
    ChartType,
    ClaimType,
    ClaimValueType,
    DataAnalystStageResult,
    ExcludedFindingEntry,
    ExpectedStepOutputType,
    FinalAnalyticalReport,
    FindingRef,
    OrchestrationInputError,
    OrchestrationIntegrityError,
    OrchestrationOutputError,
    OrchestrationStateError,
    OrchestrationVerificationError,
    PlanDecision,
    PlannedOperationCategory,
    PlanStep,
    ReAnalysisRequest,
    ReportAnswerCompleteness,
    ReportAnswerStatus,
    ReporterStageConfig,
    RevalidatedReportingHandoff,
    VerificationAnalystStageResult,
    VerificationDecision,
    VerifierStageConfig,
    VerifierStageMetrics,
    build_bounded_dataset_context,
    build_bounded_report_input,
    build_deterministic_non_answer_report,
    extract_chart_data,
    revalidate_analyst_handoff,
    revalidate_candidate_analytical_report,
    revalidate_reporting_handoff,
    validate_and_assemble_report,
    validate_candidate_report,
    validate_chart_spec,
    validate_investigation_plan,
    validate_verification_assessment,
    verify_candidate_analysis_claims,
)
from datasense.tools import (
    AnalyticalToolContext,
    AnalyticalToolName,
    ToolExecutionConfig,
    execute_analytical_tool,
)

SALES_CSV = (
    "order_id,sale_date,region,revenue,quantity\n"
    "ORD-1,2025-01-01,North,100.50,2\n"
    "ORD-2,2025-01-02,South,250.00,5\n"
    "ORD-3,2025-01-03,North,150.50,3\n"
    "ORD-4,2025-01-04,East,400.00,4\n"
)

BIGINT_CSV = "category,big_total\nAlpha,9007199254740993\nBeta,9007199254740999\n"

NULL_AND_SERIES_CSV = (
    "sale_date,region,revenue,quantity\n"
    "2025-01-01,North,100.0,2\n"
    "2025-01-02,North,,3\n"
    "2025-01-03,North,200.0,4\n"
    "2025-01-01,South,150.0,3\n"
    "2025-01-03,South,300.0,6\n"
)


def _open_ctx(
    csv_text: str = SALES_CSV,
    *,
    analytical_config: AnalyticsConfig | None = None,
    tool_config: ToolExecutionConfig | None = None,
) -> tuple[AnalyticalSession, AnalyticalToolContext]:
    session = AnalyticalSession.from_csv(
        io.BytesIO(csv_text.encode("utf-8")),
        analytics_config=analytical_config,
    )
    return session, AnalyticalToolContext(session, config=tool_config or ToolExecutionConfig())


def _make_plan(
    tool_ctx: AnalyticalToolContext,
    *,
    steps: list[PlanStep] | None = None,
    objective: str = "Count orders and summarize revenue by region.",
):
    bounded = build_bounded_dataset_context(
        tool_ctx.get_dataset_profile(),
        tool_ctx.get_dataset_schema(),
    )
    cand = CandidateInvestigationPlan(
        plan_status=PlanDecision.EXECUTABLE,
        objective=objective,
        steps=steps
        or [
            PlanStep(
                step_id="step_count",
                purpose="Count total rows.",
                operation=PlannedOperationCategory.COUNT_ROWS,
                required_columns=[],
                expected_output_type=ExpectedStepOutputType.SCALAR_VALUE,
            ),
            PlanStep(
                step_id="step_agg",
                purpose="Aggregate revenue by region.",
                operation=PlannedOperationCategory.GROUPED_AGGREGATION,
                required_columns=["region", "revenue"],
                expected_output_type=ExpectedStepOutputType.TOP_RANKED_CELL,
                depends_on=["step_count"],
            ),
        ],
    )
    return validate_investigation_plan(cand, context=bounded)


def _make_analyst_result(
    tool_ctx: AnalyticalToolContext,
    budget: ProviderRequestBudget,
    question: str,
    *,
    claims: list[CandidateEvidenceClaim],
    executed_step_ids: list[str],
    permitted_stage_tools: tuple[AnalyticalToolName, ...],
    round_number: int = 1,
    answer_status: str = "answered",
    unanswered_aspects: list[str] | None = None,
    unverified_narrative: str = "ANALYST_INTERNAL_NARRATIVE_SENTINEL",
) -> DataAnalystStageResult:
    cand_out = CandidateAnalysisOutput(
        answer_status=answer_status,  # type: ignore[arg-type]
        candidate_claims=claims,
        executed_step_ids=executed_step_ids,
        skipped_step_ids=[],
        unanswered_aspects=unanswered_aspects or [],
        unverified_narrative=unverified_narrative,
        limitations=[],
    )
    ver = verify_candidate_analysis_claims(
        cand_out,
        context=tool_ctx,
        round_number=round_number,
    )
    tc = tool_ctx.get_counters()
    ev_ids = tuple(rec.evidence_id for rec in ver.evidence_records)
    metrics = AnalystStageMetrics(
        provider_counters=budget.get_counters(),
        provider_requests_used=0,
        tool_calls_admitted_delta=0,
        tool_calls_succeeded_delta=0,
        tool_calls_failed_delta=0,
        tool_calls_interrupted_delta=0,
        tool_calls_by_tool_delta=(),
        cumulative_tool_calls_admitted=tc.admitted_attempts,
        evidence_created_in_stage=ev_ids,
        evidence_created_count=len(ev_ids),
        cumulative_evidence_count=tc.evidence_record_count,
        accepted_claim_count=ver.accepted_claim_count,
        rejected_claim_count=ver.rejected_claim_count,
        recoverable_tool_failures=0,
        elapsed_ms=5.0,
    )
    return DataAnalystStageResult(
        question=question,
        round_number=round_number,
        dataset_fingerprint=tool_ctx.dataset_fingerprint,
        dataset_profile_id=tool_ctx.dataset_profile_id,
        permitted_stage_tools=permitted_stage_tools,
        verification=ver,
        untrusted_executed_step_ids=tuple(executed_step_ids),
        untrusted_skipped_step_ids=(),
        unanswered_aspects=tuple(unanswered_aspects or ()),
        unverified_narrative=unverified_narrative,
        candidate_limitations=(),
        tool_failures=(),
        metrics=metrics,
    )


def _make_verification_stage_result(
    question: str,
    plan: Any,
    analyst_results: list[DataAnalystStageResult],
    candidate_assessment: CandidateVerificationAssessment,
    *,
    tool_ctx: AnalyticalToolContext,
    budget: ProviderRequestBudget,
    reanalysis_plan: Any = None,
    verifier_config: VerifierStageConfig | None = None,
) -> VerificationAnalystStageResult:
    handoff = revalidate_analyst_handoff(
        question,
        plan,
        analyst_results,
        tool_context=tool_ctx,
        reanalysis_plan=reanalysis_plan,
        config=verifier_config,
    )
    validated = validate_verification_assessment(
        candidate_assessment,
        handoff=handoff,
        tool_context=tool_ctx,
        provider_budget=budget,
        config=verifier_config,
    )
    accepted_findings = tuple(
        handoff.verified_findings_by_ref[ref.as_tuple()] for ref in validated.accepted_finding_refs
    )
    ev_records = []
    ev_refs = []
    seen = set()
    for item in accepted_findings:
        eid = item.finding.evidence_id
        if eid in seen:
            continue
        seen.add(eid)
        ev = handoff.authoritative_evidence_by_id[eid]
        ev_records.append(ev.model_copy(deep=True))
        from datasense.orchestration import EvidenceReferenceSummary

        ev_refs.append(
            EvidenceReferenceSummary(
                evidence_id=ev.evidence_id,
                operation_type=ev.operation_type,
                dataset_fingerprint=ev.dataset_fingerprint,
                dataset_profile_id=ev.dataset_profile_id,
                query_fingerprint=ev.query_fingerprint,
                returned_row_count=ev.result.returned_row_count,
                truncated=ev.result.truncated,
                warnings=list(ev.warnings),
                precision_limitations=list(ev.precision_limitations),
            )
        )
    tc = tool_ctx.get_counters()
    metrics = VerifierStageMetrics(
        provider_counters=budget.get_counters(),
        provider_requests_used=1,
        tool_calls_admitted_delta=0,
        evidence_created_count=0,
        cumulative_tool_calls_admitted=tc.admitted_attempts,
        cumulative_evidence_count=tc.evidence_record_count,
        verified_findings_reviewed=len(handoff.verified_findings_by_ref),
        rejected_claims_reviewed=sum(len(r.verification.rejected_claims) for r in analyst_results),
        verification_input_bytes=512,
        elapsed_ms=3.0,
    )
    return VerificationAnalystStageResult(
        question=question,
        current_round=handoff.current_round,
        dataset_fingerprint=tool_ctx.dataset_fingerprint,
        dataset_profile_id=tool_ctx.dataset_profile_id,
        assessment=validated,
        accepted_verified_findings=accepted_findings,
        evidence_references=tuple(ev_refs),
        evidence_records=tuple(ev_records),
        metrics=metrics,
    )


def _standard_setup(
    question: str = "What is total row count and highest-revenue region?",
):
    session, tool_ctx = _open_ctx(SALES_CSV)
    budget = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=16))
    plan = _make_plan(tool_ctx)
    r_cnt = execute_analytical_tool(tool_ctx, AnalyticalToolName.COUNT_ROWS, {})
    r_agg = execute_analytical_tool(
        tool_ctx,
        AnalyticalToolName.GROUPED_AGGREGATION,
        {
            "group_by": ["region"],
            "aggregations": [{"op": "sum", "column": "revenue", "alias": "total_revenue"}],
            "order_by": [{"column": "total_revenue", "direction": "desc"}],
        },
    )
    assert r_cnt.evidence_id and r_agg.evidence_id
    analyst_res = _make_analyst_result(
        tool_ctx,
        budget,
        question,
        claims=[
            CandidateEvidenceClaim(
                claim_type=ClaimType.SCALAR_VALUE,
                label="Total rows",
                evidence_id=r_cnt.evidence_id,
                column="row_count",
                row_index=0,
                value_type=ClaimValueType.INT,
                claimed_value=4,
            ),
            CandidateEvidenceClaim(
                claim_type=ClaimType.TOP_RANKED_CELL,
                label="Top revenue region",
                evidence_id=r_agg.evidence_id,
                column="total_revenue",
                row_index=0,
                row_key_column="region",
                row_key_value="East",
                rank_direction="desc",
                value_type=ClaimValueType.FLOAT,
                claimed_value=400.0,
            ),
        ],
        executed_step_ids=["step_count", "step_agg"],
        permitted_stage_tools=(
            AnalyticalToolName.INSPECT_SCHEMA,
            AnalyticalToolName.COUNT_ROWS,
            AnalyticalToolName.GROUPED_AGGREGATION,
        ),
    )
    return session, tool_ctx, budget, plan, analyst_res, r_cnt.evidence_id, r_agg.evidence_id


def test_reporting_handoff_single_and_two_round_overlapping_ids_and_exclusion() -> None:
    """Section 19A: Single-round, two-round overlapping IDs, exclusion/omission & bounded input."""
    session, tool_ctx, budget, plan, res1, ev_cnt, ev_agg = _standard_setup()
    try:
        # Execute Round 2 with its own distinct reanalysis_plan and overlapping local F1!
        r_stats = execute_analytical_tool(
            tool_ctx,
            AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS,
            {"column": "quantity"},
        )
        assert r_stats.evidence_id
        re_plan = _make_plan(
            tool_ctx,
            objective="Inspect quantity distribution.",
            steps=[
                PlanStep(
                    step_id="re_qty",
                    purpose="Compute quantity descriptive stats.",
                    operation=PlannedOperationCategory.FILTERED_DESCRIPTIVE_STATS,
                    required_columns=["quantity"],
                    expected_output_type=ExpectedStepOutputType.DISTRIBUTION,
                )
            ],
        )
        res2 = _make_analyst_result(
            tool_ctx,
            budget,
            "What is total row count and highest-revenue region?",
            claims=[
                CandidateEvidenceClaim(
                    claim_type=ClaimType.SCALAR_VALUE,
                    label="Max quantity",
                    evidence_id=r_stats.evidence_id,
                    column="max_val",
                    row_index=0,
                    value_type=ClaimValueType.INT,
                    claimed_value=5,
                ),
                # Rejected claim (wrong value) must NEVER enter AcceptedFindingsBundle.
                CandidateEvidenceClaim(
                    claim_type=ClaimType.SCALAR_VALUE,
                    label="Bad min quantity",
                    evidence_id=r_stats.evidence_id,
                    column="min_val",
                    row_index=0,
                    value_type=ClaimValueType.INT,
                    claimed_value=999,
                ),
            ],
            executed_step_ids=["re_qty"],
            permitted_stage_tools=(
                AnalyticalToolName.INSPECT_SCHEMA,
                AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS,
            ),
            round_number=2,
        )
        # Accept (1, F2) and (2, F1); explicitly exclude (1, F1) — tests overlapping local IDs
        # and verifies excluded + rejected findings never enter AcceptedFindingsBundle!
        cand_assess = CandidateVerificationAssessment(
            decision=VerificationDecision.ACCEPT,
            accepted_finding_refs=[
                FindingRef(round_number=1, finding_id="F2"),
                FindingRef(round_number=2, finding_id="F1"),
            ],
            excluded_findings=[
                ExcludedFindingEntry(
                    finding_ref=FindingRef(round_number=1, finding_id="F1"),
                    reason="Row count is ancillary context.",
                )
            ],
            relevance_assessment="Both accepted findings address the question.",
            methodology_assessment="Grouped aggregation and descriptive stats are appropriate.",
            completeness_assessment="Findings answer the primary question.",
            causal_overclaim_detected=False,
        )
        ver_res = _make_verification_stage_result(
            "What is total row count and highest-revenue region?",
            plan,
            [res1, res2],
            cand_assess,
            tool_ctx=tool_ctx,
            budget=budget,
            reanalysis_plan=re_plan,
        )

        handoff = revalidate_reporting_handoff(
            "What is total row count and highest-revenue region?",
            plan,
            [res1, res2],
            ver_res,
            tool_context=tool_ctx,
            reanalysis_plan=re_plan,
        )
        assert isinstance(handoff, RevalidatedReportingHandoff)
        assert isinstance(handoff.bundle, AcceptedFindingsBundle)
        refs = [f.composite_finding_ref for f in handoff.bundle.accepted_verified_findings]
        assert refs == [(1, "F2"), (2, "F1")]
        # Excluded (1, F1) evidence ev_cnt MUST NOT enter authorized reporting evidence!
        ev_ids = {rec.evidence_id for rec in handoff.bundle.evidence_records}
        assert ev_ids == {ev_agg, r_stats.evidence_id}
        assert ev_cnt not in ev_ids

        # Omitted finding test: accept ONLY (1, F2), omit (1, F1) and (2, F1) entirely.
        cand_omit = CandidateVerificationAssessment(
            decision=VerificationDecision.ACCEPT,
            accepted_finding_refs=[FindingRef(round_number=1, finding_id="F2")],
            excluded_findings=[],
            relevance_assessment="Top region directly answers question.",
            methodology_assessment="Grouped aggregation is sound.",
            completeness_assessment="Complete for top region.",
            causal_overclaim_detected=False,
        )
        ver_omit = _make_verification_stage_result(
            "What is total row count and highest-revenue region?",
            plan,
            [res1, res2],
            cand_omit,
            tool_ctx=tool_ctx,
            budget=budget,
            reanalysis_plan=re_plan,
        )
        handoff_omit = revalidate_reporting_handoff(
            "What is total row count and highest-revenue region?",
            plan,
            [res1, res2],
            ver_omit,
            tool_context=tool_ctx,
            reanalysis_plan=re_plan,
        )
        assert [
            f.composite_finding_ref for f in handoff_omit.bundle.accepted_verified_findings
        ] == [(1, "F2")]

        # Bounded report input excludes Analyst narrative and raw CSV/row dumps, and fails closed
        # on tight byte cap!
        bounded_in = build_bounded_report_input(handoff)
        serialized = json.dumps(bounded_in.model_dump(mode="json"))
        assert "ANALYST_INTERNAL_NARRATIVE_SENTINEL" not in serialized
        assert "ORD-1" not in serialized
        assert "rows" not in serialized
        assert len(bounded_in.authorized_chart_evidence) == 2

        # Trigger UTF-8 payload overflow with a small allowed cap (2048 bytes).
        big_assess = CandidateVerificationAssessment(
            decision=VerificationDecision.ACCEPT,
            accepted_finding_refs=[
                FindingRef(round_number=1, finding_id="F2"),
                FindingRef(round_number=2, finding_id="F1"),
            ],
            excluded_findings=[],
            relevance_assessment="R" * 750,
            methodology_assessment="M" * 750,
            completeness_assessment="C" * 750,
            causal_overclaim_detected=False,
        )
        ver_big = _make_verification_stage_result(
            "What is total row count and highest-revenue region?",
            plan,
            [res1, res2],
            big_assess,
            tool_ctx=tool_ctx,
            budget=budget,
            reanalysis_plan=re_plan,
        )
        big_handoff = revalidate_reporting_handoff(
            "What is total row count and highest-revenue region?",
            plan,
            [res1, res2],
            ver_big,
            tool_context=tool_ctx,
            reanalysis_plan=re_plan,
        )
        with pytest.raises(OrchestrationInputError) as exc_info:
            build_bounded_report_input(
                big_handoff,
                config=ReporterStageConfig(max_report_input_bytes=2048),
            )
        assert exc_info.value.details.get("reason") == "report_input_payload_exceeded"
    finally:
        tool_ctx.release()
        session.close()


def test_reporting_handoff_tampering_bypass_and_lifecycle_guards() -> None:
    """Sections 15 & 19A: Forged findings, mutated evidence, bypasses, trust boundaries."""
    q = "What is total row count and highest-revenue region?"
    session, tool_ctx, budget, plan, res1, ev_cnt, ev_agg = _standard_setup(q)
    try:
        cand_assess = CandidateVerificationAssessment(
            decision=VerificationDecision.ACCEPT,
            accepted_finding_refs=[
                FindingRef(round_number=1, finding_id="F1"),
                FindingRef(round_number=1, finding_id="F2"),
            ],
            excluded_findings=[],
            relevance_assessment="Relevant.",
            methodology_assessment="Appropriate.",
            completeness_assessment="Complete.",
            causal_overclaim_detected=False,
        )
        ver_res = _make_verification_stage_result(
            q, plan, [res1], cand_assess, tool_ctx=tool_ctx, budget=budget
        )
        valid_handoff = revalidate_reporting_handoff(
            q, plan, [res1], ver_res, tool_context=tool_ctx
        )

        # 1. Forged verified_value in VerificationAnalystStageResult.
        bad_f = ver_res.accepted_verified_findings[0].finding.model_copy(
            update={"verified_value": 999}
        )
        bad_item = ver_res.accepted_verified_findings[0].model_copy(update={"finding": bad_f})
        forged_ver = ver_res.model_copy(
            update={"accepted_verified_findings": (bad_item, ver_res.accepted_verified_findings[1])}
        )
        with pytest.raises(OrchestrationIntegrityError) as exc:
            revalidate_reporting_handoff(q, plan, [res1], forged_ver, tool_context=tool_ctx)
        assert exc.value.details.get("reason") == "forged_verified_finding"

        # 2. Altered rendered_statement in VerificationAnalystStageResult.
        bad_stmt = ver_res.accepted_verified_findings[0].finding.model_copy(
            update={"rendered_statement": "FORGED STATEMENT: 999"}
        )
        forged_stmt_ver = ver_res.model_copy(
            update={
                "accepted_verified_findings": (
                    ver_res.accepted_verified_findings[0].model_copy(update={"finding": bad_stmt}),
                    ver_res.accepted_verified_findings[1],
                )
            }
        )
        with pytest.raises(OrchestrationIntegrityError) as exc:
            revalidate_reporting_handoff(q, plan, [res1], forged_stmt_ver, tool_context=tool_ctx)
        assert exc.value.details.get("reason") == "forged_verified_finding"

        # 3. Mutated detached evidence_records row value.
        mut_ver = ver_res.model_copy(deep=True)
        mut_ver.evidence_records[0].result.rows[0]["row_count"] = 123456
        with pytest.raises(OrchestrationIntegrityError) as exc:
            revalidate_reporting_handoff(q, plan, [res1], mut_ver, tool_context=tool_ctx)
        assert exc.value.details.get("reason") == "mutated_evidence_snapshot"

        # 4a. Internally inconsistent dataset identity via model_construct bypass -> corrupt.
        bad_ds_ver = VerificationAnalystStageResult.model_construct(
            question=ver_res.question,
            current_round=ver_res.current_round,
            dataset_fingerprint="deadbeef" * 4,
            dataset_profile_id=ver_res.dataset_profile_id,
            assessment=ver_res.assessment.model_copy(
                update={"dataset_fingerprint": "deadbeef" * 4}
            ),
            accepted_verified_findings=ver_res.accepted_verified_findings,
            evidence_references=ver_res.evidence_references,
            evidence_records=ver_res.evidence_records,
            metrics=ver_res.metrics,
        )
        with pytest.raises(OrchestrationIntegrityError) as exc:
            revalidate_reporting_handoff(q, plan, [res1], bad_ds_ver, tool_context=tool_ctx)
        assert exc.value.details.get("reason") == "corrupt_reporting_handoff"

        # 4b. Consistently forged wrong dataset identity -> evidence_dataset_mismatch.
        wrong_fp = "deadbeef" * 4
        wrong_ds_ver = VerificationAnalystStageResult(
            question=ver_res.question,
            current_round=ver_res.current_round,
            dataset_fingerprint=wrong_fp,
            dataset_profile_id=ver_res.dataset_profile_id,
            assessment=ver_res.assessment.model_copy(update={"dataset_fingerprint": wrong_fp}),
            accepted_verified_findings=ver_res.accepted_verified_findings,
            evidence_references=tuple(
                ref.model_copy(update={"dataset_fingerprint": wrong_fp})
                for ref in ver_res.evidence_references
            ),
            evidence_records=tuple(
                rec.model_copy(update={"dataset_fingerprint": wrong_fp})
                for rec in ver_res.evidence_records
            ),
            metrics=ver_res.metrics,
        )
        with pytest.raises(OrchestrationIntegrityError) as exc:
            revalidate_reporting_handoff(q, plan, [res1], wrong_ds_ver, tool_context=tool_ctx)
        assert exc.value.details.get("reason") == "evidence_dataset_mismatch"

        # 5. Tampered assessment stripping mandatory deterministic caveats!
        cand_partial = CandidateVerificationAssessment(
            decision=VerificationDecision.ACCEPT,
            accepted_finding_refs=[FindingRef(round_number=1, finding_id="F1")],
            excluded_findings=[],
            relevance_assessment="Partial.",
            methodology_assessment="Sound.",
            completeness_assessment="Incomplete.",
            causal_overclaim_detected=True,
            identified_gaps=["Missing margin breakdown."],
        )
        ver_partial = _make_verification_stage_result(
            q, plan, [res1], cand_partial, tool_ctx=tool_ctx, budget=budget
        )
        stripped_assess = ver_partial.assessment.model_copy(update={"identified_limitations": ()})
        stripped_ver = ver_partial.model_copy(update={"assessment": stripped_assess})
        with pytest.raises(OrchestrationIntegrityError) as exc:
            revalidate_reporting_handoff(q, plan, [res1], stripped_ver, tool_context=tool_ctx)
        assert exc.value.details.get("reason") == "missing_mandatory_limitations"

        # 6. ReporterStageConfig bypass fail_fast_on_context_overflow=False rejected!
        bad_cfg = ReporterStageConfig.model_construct(
            **{**ReporterStageConfig().model_dump(), "fail_fast_on_context_overflow": False}
        )
        with pytest.raises(OrchestrationInputError) as exc:
            revalidate_reporting_handoff(
                q, plan, [res1], ver_res, tool_context=tool_ctx, config=bad_cfg
            )
        assert exc.value.details.get("reason") == "invalid_reporter_config"

        # 7. Public trust boundaries defeat forged RevalidatedReportingHandoff!
        forged_bundle = valid_handoff.bundle.model_copy(
            update={"answer_completeness": ReportAnswerCompleteness.PARTIAL}
        )
        forged_handoff = RevalidatedReportingHandoff(
            question_input=valid_handoff.question_input,
            dataset_context=valid_handoff.dataset_context,
            validated_plan=valid_handoff.validated_plan,
            reanalysis_plan=valid_handoff.reanalysis_plan,
            analyst_results=valid_handoff.analyst_results,
            verification_result=valid_handoff.verification_result,
            bundle=forged_bundle,
            accepted_findings_by_ref=valid_handoff.accepted_findings_by_ref,
            authorized_evidence_by_id=valid_handoff.authorized_evidence_by_id,
        )
        valid_cand_report = CandidateAnalyticalReport(
            title="Sales Summary",
            executive_summary="Total rows is 4 and East leads.",
            methodology_summary="Count and grouped aggregation.",
            referenced_finding_refs=[
                FindingRef(round_number=1, finding_id="F1"),
                FindingRef(round_number=1, finding_id="F2"),
            ],
        )
        valid_chart = CandidateChartSpec(
            chart_id="rev_bar",
            chart_type=ChartType.BAR,
            title="Revenue by Region",
            evidence_id=ev_agg,
            x_column="region",
            y_column="total_revenue",
        )
        with pytest.raises(OrchestrationIntegrityError):
            validate_chart_spec(valid_chart, handoff=forged_handoff, tool_context=tool_ctx)
        with pytest.raises(OrchestrationIntegrityError):
            validate_candidate_report(
                valid_cand_report, handoff=forged_handoff, tool_context=tool_ctx
            )
        with pytest.raises(OrchestrationIntegrityError):
            validate_and_assemble_report(
                valid_cand_report, handoff=forged_handoff, tool_context=tool_ctx
            )

        # 8. Released context & closed session rejected cleanly!
        tool_ctx.release()
        with pytest.raises(OrchestrationStateError) as exc:
            revalidate_reporting_handoff(q, plan, [res1], ver_res, tool_context=tool_ctx)
        assert exc.value.details.get("reason") == "context_released"
    finally:
        if not tool_ctx.is_released:
            tool_ctx.release()
        session.close()

    # Closed session check on a fresh context.
    session2, tool_ctx2, budget2, plan2, res2_1, _, _ = _standard_setup(q)
    ver_res2 = _make_verification_stage_result(
        q,
        plan2,
        [res2_1],
        CandidateVerificationAssessment(
            decision=VerificationDecision.ACCEPT,
            accepted_finding_refs=[FindingRef(round_number=1, finding_id="F1")],
            excluded_findings=[],
            relevance_assessment="Ok.",
            methodology_assessment="Ok.",
            completeness_assessment="Ok.",
            causal_overclaim_detected=False,
        ),
        tool_ctx=tool_ctx2,
        budget=budget2,
    )
    session2.close()
    try:
        with pytest.raises(OrchestrationStateError) as exc:
            revalidate_reporting_handoff(q, plan2, [res2_1], ver_res2, tool_context=tool_ctx2)
        assert exc.value.details.get("reason") == "session_closed"
    finally:
        tool_ctx2.release()


def test_reporting_eligibility_answerability_and_non_answer_assembly() -> None:
    """Section 19B: Complete, partial, insufficient (with/without findings), denied & admitted."""
    q = "What is total row count and highest-revenue region?"
    session, tool_ctx, budget, plan, res1, ev_cnt, ev_agg = _standard_setup(q)
    try:
        # 1. Complete accepted assessment.
        ver_complete = _make_verification_stage_result(
            q,
            plan,
            [res1],
            CandidateVerificationAssessment(
                decision=VerificationDecision.ACCEPT,
                accepted_finding_refs=[
                    FindingRef(round_number=1, finding_id="F1"),
                    FindingRef(round_number=1, finding_id="F2"),
                ],
                excluded_findings=[],
                relevance_assessment="Addresses question.",
                methodology_assessment="Sound.",
                completeness_assessment="Complete.",
                causal_overclaim_detected=False,
            ),
            tool_ctx=tool_ctx,
            budget=budget,
        )
        h_comp = revalidate_reporting_handoff(q, plan, [res1], ver_complete, tool_context=tool_ctx)
        assert h_comp.bundle.answer_status is ReportAnswerStatus.ANSWERED
        assert h_comp.bundle.answer_completeness is ReportAnswerCompleteness.COMPLETE

        # 2. Partial accepted assessment (identified_gaps present).
        ver_partial = _make_verification_stage_result(
            q,
            plan,
            [res1],
            CandidateVerificationAssessment(
                decision=VerificationDecision.ACCEPT,
                accepted_finding_refs=[FindingRef(round_number=1, finding_id="F2")],
                excluded_findings=[],
                relevance_assessment="Partial.",
                methodology_assessment="Sound.",
                completeness_assessment="Partial.",
                causal_overclaim_detected=False,
                identified_gaps=["Monthly trend not analyzed."],
            ),
            tool_ctx=tool_ctx,
            budget=budget,
        )
        h_part = revalidate_reporting_handoff(q, plan, [res1], ver_partial, tool_context=tool_ctx)
        assert h_part.bundle.answer_status is ReportAnswerStatus.ANSWERED
        assert h_part.bundle.answer_completeness is ReportAnswerCompleteness.PARTIAL

        # 3. Unresolved admitted REQUEST_REANALYSIS -> rejected fail-closed!
        ver_admitted = _make_verification_stage_result(
            q,
            plan,
            [res1],
            CandidateVerificationAssessment(
                decision=VerificationDecision.REQUEST_REANALYSIS,
                accepted_finding_refs=[FindingRef(round_number=1, finding_id="F1")],
                excluded_findings=[],
                relevance_assessment="Needs extra stats.",
                methodology_assessment="Need quantity distribution.",
                completeness_assessment="Incomplete.",
                causal_overclaim_detected=False,
                reanalysis_request=ReAnalysisRequest(
                    objective="Inspect quantity distribution.",
                    proposed_steps=[
                        PlanStep(
                            step_id="re_qty",
                            purpose="Describe quantity.",
                            operation=PlannedOperationCategory.FILTERED_DESCRIPTIVE_STATS,
                            required_columns=["quantity"],
                            expected_output_type=ExpectedStepOutputType.DISTRIBUTION,
                        )
                    ],
                    target_step_ids=["step_agg"],
                    additional_checks=["Check quantity spread."],
                    reason="Need quantity context.",
                ),
            ),
            tool_ctx=tool_ctx,
            budget=budget,
        )
        assert ver_admitted.assessment.effective_decision is VerificationDecision.REQUEST_REANALYSIS
        with pytest.raises(OrchestrationStateError) as exc:
            revalidate_reporting_handoff(q, plan, [res1], ver_admitted, tool_context=tool_ctx)
        assert exc.value.details.get("reason") == "unresolved_admitted_reanalysis"

        # 4. Denied re-analysis with accepted findings -> partial + preserves denial caveat!
        tight_budget = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=2))
        ver_denied_acc = _make_verification_stage_result(
            q,
            plan,
            [res1],
            CandidateVerificationAssessment(
                decision=VerificationDecision.REQUEST_REANALYSIS,
                accepted_finding_refs=[FindingRef(round_number=1, finding_id="F2")],
                excluded_findings=[],
                relevance_assessment="Partial.",
                methodology_assessment="Sound.",
                completeness_assessment="Partial.",
                causal_overclaim_detected=False,
                reanalysis_request=ReAnalysisRequest(
                    objective="Inspect quantity distribution.",
                    proposed_steps=[
                        PlanStep(
                            step_id="re_qty",
                            purpose="Describe quantity.",
                            operation=PlannedOperationCategory.FILTERED_DESCRIPTIVE_STATS,
                            required_columns=["quantity"],
                            expected_output_type=ExpectedStepOutputType.DISTRIBUTION,
                        )
                    ],
                    target_step_ids=["step_agg"],
                    additional_checks=["Check quantity spread."],
                    reason="Need quantity context.",
                ),
            ),
            tool_ctx=tool_ctx,
            budget=tight_budget,
        )
        h_denied_acc = revalidate_reporting_handoff(
            q, plan, [res1], ver_denied_acc, tool_context=tool_ctx
        )
        assert h_denied_acc.bundle.answer_status is ReportAnswerStatus.ANSWERED
        assert h_denied_acc.bundle.answer_completeness is ReportAnswerCompleteness.PARTIAL
        assert any(
            "Re-analysis denied:" in lim
            for lim in h_denied_acc.bundle.mandatory_deterministic_limitations
        )

        # 5. INSUFFICIENT_EVIDENCE with useful accepted partial findings (no completeness promo!).
        ver_insuff_part = _make_verification_stage_result(
            q,
            plan,
            [res1],
            CandidateVerificationAssessment(
                decision=VerificationDecision.INSUFFICIENT_EVIDENCE,
                accepted_finding_refs=[FindingRef(round_number=1, finding_id="F1")],
                excluded_findings=[],
                relevance_assessment="Only count verified.",
                methodology_assessment="Incomplete.",
                completeness_assessment="Insufficient.",
                causal_overclaim_detected=False,
                identified_gaps=["Missing profit data."],
            ),
            tool_ctx=tool_ctx,
            budget=budget,
        )
        h_insuff_part = revalidate_reporting_handoff(
            q, plan, [res1], ver_insuff_part, tool_context=tool_ctx
        )
        cand_overclaim = CandidateAnalyticalReport(
            title="Complete Answer",
            executive_summary="This is a 100% complete answer proving region causes revenue!",
            methodology_summary="Used count.",
            referenced_finding_refs=[FindingRef(round_number=1, finding_id="F1")],
        )
        rep_insuff_part = validate_and_assemble_report(
            cand_overclaim, handoff=h_insuff_part, tool_context=tool_ctx
        )
        assert rep_insuff_part.answer_status is ReportAnswerStatus.INSUFFICIENT_EVIDENCE
        assert rep_insuff_part.answer_completeness is ReportAnswerCompleteness.INSUFFICIENT
        assert len(rep_insuff_part.verified_findings) == 1
        assert rep_insuff_part.unverified_commentary.executive_summary.startswith("This is a 100%")

        # 6. INSUFFICIENT_EVIDENCE without accepted findings -> deterministic non-answer report!
        ver_insuff_zero = _make_verification_stage_result(
            q,
            plan,
            [res1],
            CandidateVerificationAssessment(
                decision=VerificationDecision.REQUEST_REANALYSIS,
                accepted_finding_refs=[],
                excluded_findings=[],
                relevance_assessment="No relevant findings.",
                methodology_assessment="Needs new check.",
                completeness_assessment="Insufficient.",
                causal_overclaim_detected=False,
                identified_gaps=["Profit column missing."],
                reanalysis_request=ReAnalysisRequest(
                    objective="Inspect quantity distribution.",
                    proposed_steps=[
                        PlanStep(
                            step_id="re_qty",
                            purpose="Describe quantity.",
                            operation=PlannedOperationCategory.FILTERED_DESCRIPTIVE_STATS,
                            required_columns=["quantity"],
                            expected_output_type=ExpectedStepOutputType.DISTRIBUTION,
                        )
                    ],
                    target_step_ids=["step_agg"],
                    additional_checks=["Check quantity."],
                    reason="Fallback check.",
                ),
            ),
            tool_ctx=tool_ctx,
            budget=tight_budget,
        )
        h_zero = revalidate_reporting_handoff(
            q, plan, [res1], ver_insuff_zero, tool_context=tool_ctx
        )
        det_report = build_deterministic_non_answer_report(h_zero, tool_context=tool_ctx)
        assert det_report.report_generation_mode == "deterministic_non_answer"
        assert det_report.answer_status is ReportAnswerStatus.INSUFFICIENT_EVIDENCE
        assert det_report.answer_completeness is ReportAnswerCompleteness.INSUFFICIENT
        assert det_report.verified_findings == ()
        assert det_report.evidence_records == ()
        assert det_report.validated_chart_specs == ()
        assert any("Re-analysis denied:" in lim for lim in det_report.deterministic_limitations)

        # Charts are forbidden when zero accepted findings exist.
        with pytest.raises(OrchestrationVerificationError) as exc:
            validate_and_assemble_report(
                CandidateAnalyticalReport(
                    title="Attempted Chart",
                    executive_summary="No findings.",
                    methodology_summary="None.",
                    referenced_finding_refs=[],
                    chart_specs=[
                        CandidateChartSpec(
                            chart_id="bad_c",
                            chart_type=ChartType.BAR,
                            title="Unauthorized Chart",
                            evidence_id=ev_agg,
                            x_column="region",
                            y_column="total_revenue",
                        )
                    ],
                ),
                handoff=h_zero,
                tool_context=tool_ctx,
            )
        assert exc.value.details.get("reason") == "unauthorized_chart_evidence"
    finally:
        tool_ctx.release()
        session.close()


def test_candidate_report_validation_and_segregated_prose() -> None:
    """Section 19C: Order preservation, bad/duplicate refs, extra fields & prose segregation."""
    q = "What is total row count and highest-revenue region?"
    session, tool_ctx, budget, plan, res1, ev_cnt, ev_agg = _standard_setup(q)
    try:
        ver_res = _make_verification_stage_result(
            q,
            plan,
            [res1],
            CandidateVerificationAssessment(
                decision=VerificationDecision.ACCEPT,
                accepted_finding_refs=[
                    FindingRef(round_number=1, finding_id="F1"),
                    FindingRef(round_number=1, finding_id="F2"),
                ],
                excluded_findings=[],
                relevance_assessment="Relevant.",
                methodology_assessment="Sound.",
                completeness_assessment="Complete.",
                causal_overclaim_detected=False,
            ),
            tool_ctx=tool_ctx,
            budget=budget,
        )
        handoff = revalidate_reporting_handoff(q, plan, [res1], ver_res, tool_context=tool_ctx)

        # Model selects only (1, F2) for presentation order -> application puts (1, F2) first
        # AND preserves (1, F1) so accepted findings are NEVER silently omitted!
        cand = CandidateAnalyticalReport(
            title="Regional Revenue Report",
            executive_summary="East generated 9999999 dollars and caused sales growth.",
            methodology_summary="Computed counts and sums.",
            referenced_finding_refs=[FindingRef(round_number=1, finding_id="F2")],
            interpretations=["East shows the highest observed revenue."],
            suggested_limitations=["Small sample size of 4 rows."],
            suggested_follow_ups=["Break down revenue by month."],
        )
        report = validate_and_assemble_report(cand, handoff=handoff, tool_context=tool_ctx)
        assert [f.composite_finding_ref for f in report.verified_findings] == [(1, "F2"), (1, "F1")]
        # Authoritative value remains 400.0; unverified model number 9999999 stays in commentary!
        assert report.verified_findings[0].finding.verified_value == 400.0
        assert "9999999" not in report.verified_findings[0].finding.rendered_statement
        assert "9999999" in report.unverified_commentary.executive_summary
        assert report.unverified_commentary.causal_overclaim_flagged_by_verifier is False
        assert "does NOT prove absence of causal overclaiming" in report.report_verification_notice

        # Unknown finding reference rejected.
        with pytest.raises(OrchestrationVerificationError) as exc:
            validate_candidate_report(
                CandidateAnalyticalReport(
                    title="Bad Ref",
                    executive_summary="Summary.",
                    methodology_summary="Method.",
                    referenced_finding_refs=[FindingRef(round_number=1, finding_id="F99")],
                ),
                handoff=handoff,
                tool_context=tool_ctx,
            )
        assert exc.value.details.get("reason") == "invalid_finding_reference"

        # Duplicate finding references rejected at schema level.
        with pytest.raises(ValidationError):
            CandidateAnalyticalReport(
                title="Dup Ref",
                executive_summary="Summary.",
                methodology_summary="Method.",
                referenced_finding_refs=[
                    FindingRef(round_number=1, finding_id="F1"),
                    FindingRef(round_number=1, finding_id="F1"),
                ],
            )

        # Attempts to inject authoritative fields or embedded chart arrays fail closed!
        with pytest.raises(ValidationError):
            CandidateAnalyticalReport.model_validate(
                {
                    "title": "Injected",
                    "executive_summary": "Summary.",
                    "methodology_summary": "Method.",
                    "answer_status": "answered",
                }
            )
        with pytest.raises(ValidationError):
            CandidateChartSpec.model_validate(
                {
                    "chart_id": "bad_arr",
                    "chart_type": "bar",
                    "title": "Fake",
                    "evidence_id": ev_agg,
                    "x_column": "region",
                    "y_column": "total_revenue",
                    "data": [{"x": "East", "y": 99999}],
                }
            )

        # Bypassed model_construct CandidateAnalyticalReport rejected by independent revalidator!
        bypassed = CandidateAnalyticalReport.model_construct(
            title="",
            executive_summary="S",
            methodology_summary="M",
            referenced_finding_refs=[],
            interpretations=[],
            suggested_limitations=[],
            suggested_follow_ups=[],
            chart_specs=[],
        )
        with pytest.raises(OrchestrationOutputError):
            revalidate_candidate_analytical_report(bypassed)
    finally:
        tool_ctx.release()
        session.close()


def test_chart_validation_bar_line_scatter_precision_nulls_and_truncation() -> None:
    """Section 19D: Comprehensive bar/line/scatter, ordering, precision, nulls & truncation."""
    q = "Analyze revenue by region, over time, and versus quantity."
    session, tool_ctx = _open_ctx(SALES_CSV)
    budget = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=16))
    try:
        plan = _make_plan(
            tool_ctx,
            steps=[
                PlanStep(
                    step_id="step_sql",
                    purpose="Run validated SQL views for region, trend, and scatter.",
                    operation=PlannedOperationCategory.VALIDATED_SQL_QUERY,
                    required_columns=["sale_date", "region", "revenue", "quantity"],
                    expected_output_type=ExpectedStepOutputType.TABULAR_CELL,
                )
            ],
        )
        # 1. Bar evidence (aggregated by region, explicit LIMIT 2 for scope caveat test).
        r_bar = execute_analytical_tool(
            tool_ctx,
            AnalyticalToolName.EXECUTE_VALIDATED_SQL,
            {
                "sql": (
                    "SELECT region, SUM(revenue) AS total_revenue "
                    "FROM dataset GROUP BY region ORDER BY total_revenue DESC LIMIT 2"
                )
            },
        )
        # 2. Line evidence (explicitly ordered by sale_date ASC).
        r_line = execute_analytical_tool(
            tool_ctx,
            AnalyticalToolName.EXECUTE_VALIDATED_SQL,
            {"sql": "SELECT sale_date, revenue FROM dataset ORDER BY sale_date ASC"},
        )
        # 3. Line evidence DESCENDING (invalid ordering for line chart).
        r_line_desc = execute_analytical_tool(
            tool_ctx,
            AnalyticalToolName.EXECUTE_VALIDATED_SQL,
            {"sql": "SELECT sale_date, revenue FROM dataset ORDER BY sale_date DESC"},
        )
        # 4. Unordered SQL (invalid for line; dup region invalid for bar; valid scatter).
        r_scatter = execute_analytical_tool(
            tool_ctx,
            AnalyticalToolName.EXECUTE_VALIDATED_SQL,
            {"sql": "SELECT region, quantity, revenue FROM dataset"},
        )
        # 5. Unaccepted evidence (not referenced by any accepted finding).
        r_unaccepted = execute_analytical_tool(
            tool_ctx,
            AnalyticalToolName.GROUPED_AGGREGATION,
            {
                "group_by": ["region"],
                "aggregations": [{"op": "sum", "column": "quantity", "alias": "total_qty"}],
            },
        )
        assert all(r.evidence_id for r in (r_bar, r_line, r_line_desc, r_scatter, r_unaccepted))

        analyst_res = _make_analyst_result(
            tool_ctx,
            budget,
            q,
            claims=[
                CandidateEvidenceClaim(
                    claim_type=ClaimType.TABULAR_CELL,
                    label="Top bar cell",
                    evidence_id=r_bar.evidence_id,  # type: ignore[arg-type]
                    column="total_revenue",
                    row_index=0,
                    value_type=ClaimValueType.FLOAT,
                    claimed_value=400.0,
                ),
                CandidateEvidenceClaim(
                    claim_type=ClaimType.TABULAR_CELL,
                    label="First line cell",
                    evidence_id=r_line.evidence_id,  # type: ignore[arg-type]
                    column="revenue",
                    row_index=0,
                    value_type=ClaimValueType.FLOAT,
                    claimed_value=100.5,
                ),
                CandidateEvidenceClaim(
                    claim_type=ClaimType.TABULAR_CELL,
                    label="Desc line cell",
                    evidence_id=r_line_desc.evidence_id,  # type: ignore[arg-type]
                    column="revenue",
                    row_index=0,
                    value_type=ClaimValueType.FLOAT,
                    claimed_value=400.0,
                ),
                CandidateEvidenceClaim(
                    claim_type=ClaimType.TABULAR_CELL,
                    label="Scatter row",
                    evidence_id=r_scatter.evidence_id,  # type: ignore[arg-type]
                    column="quantity",
                    row_index=0,
                    value_type=ClaimValueType.INT,
                    claimed_value=2,
                ),
            ],
            executed_step_ids=["step_sql"],
            permitted_stage_tools=(
                AnalyticalToolName.INSPECT_SCHEMA,
                AnalyticalToolName.EXECUTE_VALIDATED_SQL,
            ),
        )
        ver_res = _make_verification_stage_result(
            q,
            plan,
            [analyst_res],
            CandidateVerificationAssessment(
                decision=VerificationDecision.ACCEPT,
                accepted_finding_refs=[
                    FindingRef(round_number=1, finding_id="F1"),
                    FindingRef(round_number=1, finding_id="F2"),
                    FindingRef(round_number=1, finding_id="F3"),
                    FindingRef(round_number=1, finding_id="F4"),
                ],
                excluded_findings=[],
                relevance_assessment="Relevant.",
                methodology_assessment="Sound.",
                completeness_assessment="Complete.",
                causal_overclaim_detected=False,
            ),
            tool_ctx=tool_ctx,
            budget=budget,
        )
        handoff = revalidate_reporting_handoff(
            q, plan, [analyst_res], ver_res, tool_context=tool_ctx
        )

        # Valid bar (with SQL LIMIT scope caveat), valid line, and valid scatter!
        bar_cand = CandidateChartSpec(
            chart_id="bar_rev",
            chart_type=ChartType.BAR,
            title="Top 2 Regions by Revenue",
            evidence_id=r_bar.evidence_id,  # type: ignore[arg-type]
            x_column="region",
            y_column="total_revenue",
        )
        line_cand = CandidateChartSpec(
            chart_id="line_rev",
            chart_type=ChartType.LINE,
            title="Revenue Over Time",
            evidence_id=r_line.evidence_id,  # type: ignore[arg-type]
            x_column="sale_date",
            y_column="revenue",
        )
        scatter_cand = CandidateChartSpec(
            chart_id="scatter_qv_r",
            chart_type=ChartType.SCATTER,
            title="Quantity vs Revenue",
            evidence_id=r_scatter.evidence_id,  # type: ignore[arg-type]
            x_column="quantity",
            y_column="revenue",
        )
        rep = validate_and_assemble_report(
            CandidateAnalyticalReport(
                title="Complete Multi-Chart Report",
                executive_summary="Summary.",
                methodology_summary="SQL views.",
                referenced_finding_refs=[
                    FindingRef(round_number=1, finding_id="F1"),
                    FindingRef(round_number=1, finding_id="F2"),
                    FindingRef(round_number=1, finding_id="F3"),
                    FindingRef(round_number=1, finding_id="F4"),
                ],
                chart_specs=[bar_cand, line_cand, scatter_cand],
            ),
            handoff=handoff,
            tool_context=tool_ctx,
        )
        assert len(rep.validated_chart_specs) == 3
        assert any("LIMIT 2" in c for c in rep.validated_chart_specs[0].scope_caveats)
        assert rep.get_chart_data("bar_rev") == (
            {"x": "East", "y": 400.0},
            {"x": "North", "y": 251.0},
        )
        assert rep.get_chart_data("line_rev") == (
            {"x": "2025-01-01", "y": 100.5},
            {"x": "2025-01-02", "y": 250.0},
            {"x": "2025-01-03", "y": 150.5},
            {"x": "2025-01-04", "y": 400.0},
        )
        assert len(rep.get_chart_data("scatter_qv_r") or ()) == 4

        # Invalid chart rejections:
        # a. Unauthorized evidence_id (exists in context, not accepted).
        with pytest.raises(OrchestrationVerificationError) as exc:
            validate_chart_spec(
                CandidateChartSpec(
                    chart_id="unauth",
                    chart_type=ChartType.BAR,
                    title="Unauth",
                    evidence_id=r_unaccepted.evidence_id,  # type: ignore[arg-type]
                    x_column="region",
                    y_column="total_qty",
                ),
                handoff=handoff,
                tool_context=tool_ctx,
            )
        assert exc.value.details.get("reason") == "unauthorized_chart_evidence"

        # b. Missing column.
        with pytest.raises(OrchestrationVerificationError) as exc:
            validate_chart_spec(
                CandidateChartSpec(
                    chart_id="miss_col",
                    chart_type=ChartType.BAR,
                    title="Missing",
                    evidence_id=r_bar.evidence_id,  # type: ignore[arg-type]
                    x_column="nonexistent",
                    y_column="total_revenue",
                ),
                handoff=handoff,
                tool_context=tool_ctx,
            )
        assert exc.value.details.get("reason") == "unknown_chart_column"

        # c. Non-numeric Y-axis.
        with pytest.raises(OrchestrationVerificationError) as exc:
            validate_chart_spec(
                CandidateChartSpec(
                    chart_id="non_num_y",
                    chart_type=ChartType.BAR,
                    title="Bad Y",
                    evidence_id=r_bar.evidence_id,  # type: ignore[arg-type]
                    x_column="total_revenue",
                    y_column="region",
                ),
                handoff=handoff,
                tool_context=tool_ctx,
            )
        assert exc.value.details.get("reason") == "invalid_chart_axis_type"

        # d. Non-numeric X-axis for scatter.
        with pytest.raises(OrchestrationVerificationError) as exc:
            validate_chart_spec(
                CandidateChartSpec(
                    chart_id="bad_scat",
                    chart_type=ChartType.SCATTER,
                    title="Bad Scatter",
                    evidence_id=r_scatter.evidence_id,  # type: ignore[arg-type]
                    x_column="region",
                    y_column="revenue",
                ),
                handoff=handoff,
                tool_context=tool_ctx,
            )
        assert exc.value.details.get("reason") == "invalid_chart_axis_type"

        # e. Line chart descending order rejected (no silent sorting!).
        with pytest.raises(OrchestrationVerificationError) as exc:
            validate_chart_spec(
                CandidateChartSpec(
                    chart_id="bad_line_desc",
                    chart_type=ChartType.LINE,
                    title="Descending Line",
                    evidence_id=r_line_desc.evidence_id,  # type: ignore[arg-type]
                    x_column="sale_date",
                    y_column="revenue",
                ),
                handoff=handoff,
                tool_context=tool_ctx,
            )
        assert exc.value.details.get("reason") == "invalid_line_chart_ordering"

        # f. Line chart without ORDER BY rejected!
        with pytest.raises(OrchestrationVerificationError) as exc:
            validate_chart_spec(
                CandidateChartSpec(
                    chart_id="no_order_line",
                    chart_type=ChartType.LINE,
                    title="No Order",
                    evidence_id=r_scatter.evidence_id,  # type: ignore[arg-type]
                    x_column="quantity",
                    y_column="revenue",
                ),
                handoff=handoff,
                tool_context=tool_ctx,
            )
        assert exc.value.details.get("reason") == "invalid_line_chart_ordering"

        # g. Duplicate unaggregated categories on bar chart rejected!
        with pytest.raises(OrchestrationVerificationError) as exc:
            validate_chart_spec(
                CandidateChartSpec(
                    chart_id="dup_bar",
                    chart_type=ChartType.BAR,
                    title="Unaggregated",
                    evidence_id=r_scatter.evidence_id,  # type: ignore[arg-type]
                    x_column="region",
                    y_column="revenue",
                ),
                handoff=handoff,
                tool_context=tool_ctx,
            )
        assert exc.value.details.get("reason") == "duplicate_bar_category"

        # h. Excessive point limit rejected!
        with pytest.raises(OrchestrationVerificationError) as exc:
            validate_chart_spec(
                scatter_cand,
                handoff=handoff,
                tool_context=tool_ctx,
                config=ReporterStageConfig(max_chart_points=2),
            )
        assert exc.value.details.get("reason") == "chart_point_limit_exceeded"

        # i. Unsafe URL/script rejected at schema level!
        with pytest.raises(ValidationError):
            CandidateChartSpec(
                chart_id="xss_chart",
                chart_type=ChartType.BAR,
                title="https://evil.example/chart",
                evidence_id=r_bar.evidence_id,  # type: ignore[arg-type]
                x_column="region",
                y_column="total_revenue",
            )
    finally:
        tool_ctx.release()
        session.close()

    # Precision-sensitive exact_int_string (> 2^53) preserved losslessly!
    s_big, ctx_big = _open_ctx(BIGINT_CSV)
    b_big = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=16))
    try:
        p_big = _make_plan(
            ctx_big,
            steps=[
                PlanStep(
                    step_id="step_big",
                    purpose="Select exact large integers.",
                    operation=PlannedOperationCategory.VALIDATED_SQL_QUERY,
                    required_columns=["category", "big_total"],
                    expected_output_type=ExpectedStepOutputType.TABULAR_CELL,
                )
            ],
        )
        r_big = execute_analytical_tool(
            ctx_big,
            AnalyticalToolName.EXECUTE_VALIDATED_SQL,
            {"sql": "SELECT category, big_total FROM dataset ORDER BY category ASC"},
        )
        assert r_big.evidence_id
        a_big = _make_analyst_result(
            ctx_big,
            b_big,
            "Show big totals.",
            claims=[
                CandidateEvidenceClaim(
                    claim_type=ClaimType.TABULAR_CELL,
                    label="Alpha big total",
                    evidence_id=r_big.evidence_id,
                    column="big_total",
                    row_index=0,
                    value_type=ClaimValueType.EXACT_INT_STRING,
                    claimed_value="9007199254740993",
                )
            ],
            executed_step_ids=["step_big"],
            permitted_stage_tools=(
                AnalyticalToolName.INSPECT_SCHEMA,
                AnalyticalToolName.EXECUTE_VALIDATED_SQL,
            ),
        )
        v_big = _make_verification_stage_result(
            "Show big totals.",
            p_big,
            [a_big],
            CandidateVerificationAssessment(
                decision=VerificationDecision.ACCEPT,
                accepted_finding_refs=[FindingRef(round_number=1, finding_id="F1")],
                excluded_findings=[],
                relevance_assessment="Ok.",
                methodology_assessment="Ok.",
                completeness_assessment="Ok.",
                causal_overclaim_detected=False,
            ),
            tool_ctx=ctx_big,
            budget=b_big,
        )
        h_big = revalidate_reporting_handoff(
            "Show big totals.", p_big, [a_big], v_big, tool_context=ctx_big
        )
        spec_big = validate_chart_spec(
            CandidateChartSpec(
                chart_id="big_bar",
                chart_type=ChartType.BAR,
                title="Exact Big Totals",
                evidence_id=r_big.evidence_id,
                x_column="category",
                y_column="big_total",
            ),
            handoff=h_big,
            tool_context=ctx_big,
        )
        assert spec_big.precision_sensitive is True
        assert spec_big.y_column_type == "exact_int_string"
        assert any("precision loss" in c for c in spec_big.scope_caveats)
        ev_big = ctx_big.get_evidence(r_big.evidence_id)
        assert ev_big is not None
        pts = extract_chart_data(spec_big, ev_big)
        assert pts == (
            {"x": "Alpha", "y": "9007199254740993"},
            {"x": "Beta", "y": "9007199254740999"},
        )
        assert isinstance(pts[0]["y"], str)
    finally:
        ctx_big.release()
        s_big.close()

    # NULL row handling + multi-series line chart + engine truncation default rejection!
    s_null, ctx_null = _open_ctx(
        NULL_AND_SERIES_CSV,
        analytical_config=AnalyticsConfig(max_result_rows=3),
    )
    b_null = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=16))
    try:
        p_null = _make_plan(
            ctx_null,
            steps=[
                PlanStep(
                    step_id="step_ns",
                    purpose="Inspect series and truncated views.",
                    operation=PlannedOperationCategory.VALIDATED_SQL_QUERY,
                    required_columns=["sale_date", "region", "revenue"],
                    expected_output_type=ExpectedStepOutputType.TABULAR_CELL,
                )
            ],
        )
        # Non-truncated 3-row North series with 1 NULL revenue row -> 2 valid points + null caveat!
        r_north = execute_analytical_tool(
            ctx_null,
            AnalyticalToolName.EXECUTE_VALIDATED_SQL,
            {
                "sql": (
                    "SELECT sale_date, region, revenue FROM dataset "
                    "WHERE region = 'North' ORDER BY sale_date ASC"
                )
            },
        )
        # Truncated query (5 matching rows > max_result_rows=3 -> truncated=True)!
        r_trunc = execute_analytical_tool(
            ctx_null,
            AnalyticalToolName.EXECUTE_VALIDATED_SQL,
            {"sql": "SELECT sale_date, region, revenue FROM dataset ORDER BY sale_date ASC"},
        )
        assert r_north.evidence_id and r_trunc.evidence_id
        a_null = _make_analyst_result(
            ctx_null,
            b_null,
            "Inspect North trend.",
            claims=[
                CandidateEvidenceClaim(
                    claim_type=ClaimType.TABULAR_CELL,
                    label="North day 1",
                    evidence_id=r_north.evidence_id,
                    column="revenue",
                    row_index=0,
                    value_type=ClaimValueType.FLOAT,
                    claimed_value=100.0,
                ),
                CandidateEvidenceClaim(
                    claim_type=ClaimType.TABULAR_CELL,
                    label="Truncated row 0",
                    evidence_id=r_trunc.evidence_id,
                    column="revenue",
                    row_index=0,
                    value_type=ClaimValueType.FLOAT,
                    claimed_value=100.0,
                ),
            ],
            executed_step_ids=["step_ns"],
            permitted_stage_tools=(
                AnalyticalToolName.INSPECT_SCHEMA,
                AnalyticalToolName.EXECUTE_VALIDATED_SQL,
            ),
        )
        v_null = _make_verification_stage_result(
            "Inspect North trend.",
            p_null,
            [a_null],
            CandidateVerificationAssessment(
                decision=VerificationDecision.ACCEPT,
                accepted_finding_refs=[
                    FindingRef(round_number=1, finding_id="F1"),
                    FindingRef(round_number=1, finding_id="F2"),
                ],
                excluded_findings=[],
                relevance_assessment="Ok.",
                methodology_assessment="Ok.",
                completeness_assessment="Ok.",
                causal_overclaim_detected=False,
            ),
            tool_ctx=ctx_null,
            budget=b_null,
        )
        h_null = revalidate_reporting_handoff(
            "Inspect North trend.", p_null, [a_null], v_null, tool_context=ctx_null
        )
        spec_north = validate_chart_spec(
            CandidateChartSpec(
                chart_id="north_line",
                chart_type=ChartType.LINE,
                title="North Revenue Trend",
                evidence_id=r_north.evidence_id,
                x_column="sale_date",
                y_column="revenue",
                series_column="region",
            ),
            handoff=h_null,
            tool_context=ctx_null,
        )
        assert spec_north.point_count == 2
        assert spec_north.null_row_count == 1
        assert any("NULL" in c for c in spec_north.scope_caveats)

        # Truncated evidence rejected by default!
        trunc_cand = CandidateChartSpec(
            chart_id="trunc_line",
            chart_type=ChartType.LINE,
            title="Truncated",
            evidence_id=r_trunc.evidence_id,
            x_column="sale_date",
            y_column="revenue",
            series_column="region",
        )
        with pytest.raises(OrchestrationVerificationError) as exc:
            validate_chart_spec(trunc_cand, handoff=h_null, tool_context=ctx_null)
        assert exc.value.details.get("reason") == "truncated_chart_evidence"

        # Explicitly opted-in truncated chart preserves truncation caveat!
        spec_trunc_opt = validate_chart_spec(
            trunc_cand,
            handoff=h_null,
            tool_context=ctx_null,
            config=ReporterStageConfig(allow_truncated_chart_evidence=True),
        )
        assert spec_trunc_opt.evidence_truncated is True
        assert any("engine-truncated" in c for c in spec_trunc_opt.scope_caveats)
    finally:
        ctx_null.release()
        s_null.close()


def test_report_assembly_caveats_overflow_post_release_evidence_and_isolation() -> None:
    """Sections 19E & 19F: Mandatory caveats, overflow fail-closed, post-release snapshots."""
    q = "What is total row count and highest-revenue region?"
    session, tool_ctx, budget, plan, res1, ev_cnt, ev_agg = _standard_setup(q)
    try:
        # 20 model-generated suggested_limitations MUST NOT displace mandatory deterministic
        # caveats because deterministic_limitations and unverified_commentary are separate!
        ver_res = _make_verification_stage_result(
            q,
            plan,
            [res1],
            CandidateVerificationAssessment(
                decision=VerificationDecision.ACCEPT,
                accepted_finding_refs=[
                    FindingRef(round_number=1, finding_id="F1"),
                    FindingRef(round_number=1, finding_id="F2"),
                ],
                excluded_findings=[],
                relevance_assessment="Partial.",
                methodology_assessment="Sound.",
                completeness_assessment="Partial.",
                causal_overclaim_detected=True,
                identified_gaps=["Gap A"],
                identified_limitations=[f"Verifier unverified note {i}" for i in range(10)],
            ),
            tool_ctx=tool_ctx,
            budget=budget,
        )
        handoff = revalidate_reporting_handoff(q, plan, [res1], ver_res, tool_context=tool_ctx)
        pre_tool_attempts = tool_ctx.get_counters().admitted_attempts
        pre_provider_attempts = budget.get_counters().attempted_requests

        report = validate_and_assemble_report(
            CandidateAnalyticalReport(
                title="Caveat Preservation Report",
                executive_summary="Summary.",
                methodology_summary="Method.",
                referenced_finding_refs=[
                    FindingRef(round_number=1, finding_id="F1"),
                    FindingRef(round_number=1, finding_id="F2"),
                ],
                suggested_limitations=[f"Reporter suggested limitation {i}" for i in range(20)],
                chart_specs=[
                    CandidateChartSpec(
                        chart_id="rev_bar",
                        chart_type=ChartType.BAR,
                        title="Revenue by Region",
                        evidence_id=ev_agg,
                        x_column="region",
                        y_column="total_revenue",
                    )
                ],
            ),
            handoff=handoff,
            tool_context=tool_ctx,
        )
        assert isinstance(report, FinalAnalyticalReport)
        # Zero tool or provider calls during deterministic assembly.
        assert tool_ctx.get_counters().admitted_attempts == pre_tool_attempts
        assert budget.get_counters().attempted_requests == pre_provider_attempts
        # Mandatory caveats intact in deterministic_limitations!
        assert any("causal overclaim" in c.lower() for c in report.deterministic_limitations)
        assert any("partial factual support" in c.lower() for c in report.deterministic_limitations)
        assert len(report.unverified_commentary.suggested_limitations) == 20

        # Defensive deep-copy snapshot: mutating returned evidence does not affect report.
        snap = report.get_evidence(ev_agg)
        assert snap is not None
        snap.result.rows[0]["total_revenue"] = -9999.0
        fresh_snap = report.get_evidence(ev_agg)
        assert fresh_snap is not None
        assert fresh_snap.result.rows[0]["total_revenue"] == 400.0

        # Mandatory deterministic limitations overflow (>20 mandatory caveats) fails closed!
        overflow_det_lims = tuple(f"Mandatory deterministic caveat #{i}" for i in range(20))
        res_over = res1.model_copy(
            update={
                "verification": res1.verification.model_copy(
                    update={"deterministic_limitations": overflow_det_lims}
                )
            }
        )
        ver_over = ver_res.model_copy(
            update={
                "assessment": ver_res.assessment.model_copy(
                    update={"identified_limitations": overflow_det_lims}
                )
            }
        )
        with pytest.raises(OrchestrationIntegrityError) as exc:
            revalidate_reporting_handoff(q, plan, [res_over], ver_over, tool_context=tool_ctx)
        assert exc.value.details.get("reason") == "mandatory_limitations_capacity_exceeded"

        # Release context and close session -> report evidence & chart data STILL usable!
        tool_ctx.release()
        session.close()
        post_ev = report.get_evidence(ev_agg)
        assert post_ev is not None
        assert post_ev.evidence_id == ev_agg
        assert report.get_chart_data("rev_bar") == (
            {"x": "East", "y": 400.0},
            {"x": "North", "y": 251.0},
            {"x": "South", "y": 250.0},
        )
        assert report.get_evidence("nonexistent") is None
        assert report.get_chart_data("nonexistent") is None
    finally:
        if not tool_ctx.is_released:
            tool_ctx.release()
        if not session.is_closed:
            session.close()

    # Framework isolation: zero CrewAI or google.genai imports during deterministic suite.
    assert "crewai" not in sys.modules
    assert "google.genai" not in sys.modules


def test_chart_edge_cases_empty_all_null_nonfinite_and_decimal_string() -> None:
    """Section 19D edge cases: empty 0-row, all-NULL, non-finite float, and decimal_string."""
    from datasense.analytics.models import EvidenceRecord, QueryResult, ResultColumn
    from datasense.orchestration.report_validator import _validate_chart_spec_against_evidence

    session, tool_ctx = _open_ctx(SALES_CSV)
    try:
        base_res = execute_analytical_tool(
            tool_ctx,
            AnalyticalToolName.GROUPED_AGGREGATION,
            {
                "group_by": ["region"],
                "aggregations": [{"op": "sum", "column": "revenue", "alias": "total_revenue"}],
            },
        )
        assert base_res.evidence_id
        base_ev = tool_ctx.get_evidence(base_res.evidence_id)
        assert base_ev is not None

        def _make_ev(
            eid: str, cols: list[ResultColumn], rows: list[dict[str, Any]]
        ) -> EvidenceRecord:
            return base_ev.model_copy(
                update={
                    "evidence_id": eid,
                    "result": QueryResult(
                        columns=cols,
                        rows=rows,
                        returned_row_count=len(rows),
                        truncated=False,
                        total_matching_row_count=len(rows),
                        serialized_bytes=len(json.dumps(rows, allow_nan=True).encode("utf-8")),
                    ),
                }
            )

        # 1. Empty 0-row evidence -> empty_chart_evidence.
        ev_empty = _make_ev(
            "ev-empty-001",
            [
                ResultColumn(name="region", duckdb_type="VARCHAR", json_representation="str"),
                ResultColumn(
                    name="total_revenue", duckdb_type="DOUBLE", json_representation="float"
                ),
            ],
            [],
        )
        tool_ctx._evidence_by_id["ev-empty-001"] = ev_empty  # type: ignore[attr-defined]
        with pytest.raises(OrchestrationVerificationError) as exc:
            _validate_chart_spec_against_evidence(
                CandidateChartSpec(
                    chart_id="empty_c",
                    chart_type=ChartType.BAR,
                    title="Empty",
                    evidence_id="ev-empty-001",
                    x_column="region",
                    y_column="total_revenue",
                ),
                authorized_evidence_by_id={"ev-empty-001": ev_empty},
                tool_context=tool_ctx,
                config=ReporterStageConfig(),
            )
        assert exc.value.details.get("reason") == "empty_chart_evidence"

        # 2. All-NULL Y values -> null_chart_axis_values.
        ev_allnull = _make_ev(
            "ev-null-002",
            [
                ResultColumn(name="region", duckdb_type="VARCHAR", json_representation="str"),
                ResultColumn(
                    name="total_revenue", duckdb_type="DOUBLE", json_representation="float"
                ),
            ],
            [
                {"region": "North", "total_revenue": None},
                {"region": "South", "total_revenue": None},
            ],
        )
        tool_ctx._evidence_by_id["ev-null-002"] = ev_allnull  # type: ignore[attr-defined]
        with pytest.raises(OrchestrationVerificationError) as exc:
            _validate_chart_spec_against_evidence(
                CandidateChartSpec(
                    chart_id="null_c",
                    chart_type=ChartType.BAR,
                    title="All Null",
                    evidence_id="ev-null-002",
                    x_column="region",
                    y_column="total_revenue",
                ),
                authorized_evidence_by_id={"ev-null-002": ev_allnull},
                tool_context=tool_ctx,
                config=ReporterStageConfig(),
            )
        assert exc.value.details.get("reason") == "null_chart_axis_values"

        # 3. Non-finite NaN cell -> fails closed (corrupt_authoritative_evidence or non_finite).
        ev_nan = _make_ev(
            "ev-nan-003",
            [
                ResultColumn(name="region", duckdb_type="VARCHAR", json_representation="str"),
                ResultColumn(
                    name="total_revenue", duckdb_type="DOUBLE", json_representation="float"
                ),
            ],
            [{"region": "North", "total_revenue": float("nan")}],
        )
        tool_ctx._evidence_by_id["ev-nan-003"] = ev_nan  # type: ignore[attr-defined]
        with pytest.raises((OrchestrationIntegrityError, OrchestrationVerificationError)):
            _validate_chart_spec_against_evidence(
                CandidateChartSpec(
                    chart_id="nan_c",
                    chart_type=ChartType.BAR,
                    title="NaN Chart",
                    evidence_id="ev-nan-003",
                    x_column="region",
                    y_column="total_revenue",
                ),
                authorized_evidence_by_id={"ev-nan-003": ev_nan},
                tool_context=tool_ctx,
                config=ReporterStageConfig(),
            )

        # 4. Exact decimal_string preserved losslessly with precision_sensitive=True!
        ev_dec = _make_ev(
            "ev-dec-004",
            [
                ResultColumn(name="region", duckdb_type="VARCHAR", json_representation="str"),
                ResultColumn(
                    name="exact_rev",
                    duckdb_type="DECIMAL(38,6)",
                    json_representation="decimal_string",
                ),
            ],
            [
                {"region": "East", "exact_rev": "12345678901234567890.123456"},
                {"region": "North", "exact_rev": "98765432109876543210.654321"},
            ],
        )
        tool_ctx._evidence_by_id["ev-dec-004"] = ev_dec  # type: ignore[attr-defined]
        spec_dec = _validate_chart_spec_against_evidence(
            CandidateChartSpec(
                chart_id="dec_bar",
                chart_type=ChartType.BAR,
                title="Exact Decimal Revenue",
                evidence_id="ev-dec-004",
                x_column="region",
                y_column="exact_rev",
            ),
            authorized_evidence_by_id={"ev-dec-004": ev_dec},
            tool_context=tool_ctx,
            config=ReporterStageConfig(),
        )
        assert spec_dec.precision_sensitive is True
        assert spec_dec.y_column_type == "decimal_string"
        pts_dec = extract_chart_data(spec_dec, ev_dec)
        assert pts_dec == (
            {"x": "East", "y": "12345678901234567890.123456"},
            {"x": "North", "y": "98765432109876543210.654321"},
        )
        assert isinstance(pts_dec[0]["y"], str)
    finally:
        tool_ctx.release()
        session.close()


def test_focused_acceptance_unverified_presentation_metadata() -> None:
    """Section 3: Adversarial report/chart titles, misleading axis labels & candidate units."""
    q = "What is total row count and highest-revenue region?"
    session, tool_ctx, budget, plan, res1, ev_cnt, ev_agg = _standard_setup(q)
    try:
        ver_res = _make_verification_stage_result(
            q,
            plan,
            [res1],
            CandidateVerificationAssessment(
                decision=VerificationDecision.ACCEPT,
                accepted_finding_refs=[
                    FindingRef(round_number=1, finding_id="F1"),
                    FindingRef(round_number=1, finding_id="F2"),
                ],
                excluded_findings=[],
                relevance_assessment="Relevant.",
                methodology_assessment="Sound.",
                completeness_assessment="Complete.",
                causal_overclaim_detected=False,
            ),
            tool_ctx=tool_ctx,
            budget=budget,
        )
        handoff = revalidate_reporting_handoff(q, plan, [res1], ver_res, tool_context=tool_ctx)

        adversarial_cand = CandidateAnalyticalReport(
            title="Revenue Doubled 200% Because Marketing Caused East Growth",
            executive_summary="Marketing campaigns caused East revenue to double.",
            methodology_summary="Count and grouped sum.",
            referenced_finding_refs=[
                FindingRef(round_number=1, finding_id="F2"),
                FindingRef(round_number=1, finding_id="F1"),
            ],
            chart_specs=[
                CandidateChartSpec(
                    chart_id="adv_bar",
                    chart_type=ChartType.BAR,
                    title="Causal Proof: East Profit Tripled to 10B USD",
                    evidence_id=ev_agg,
                    x_column="region",
                    y_column="total_revenue",
                    x_label="Marketing Territory (EMEA)",
                    y_label="Net Profit (USD Billions)",
                    description="Proves advertising caused higher profit.",
                )
            ],
        )
        report = validate_and_assemble_report(
            adversarial_cand, handoff=handoff, tool_context=tool_ctx
        )

        # Authoritative report title is strictly application-owned neutral text.
        assert report.report_title == "Analytical Investigation Report (Answered - Complete)"
        assert "Doubled" not in report.report_title
        assert "Caused" not in report.report_title
        assert (
            report.unverified_commentary.suggested_title
            == "Revenue Doubled 200% Because Marketing Caused East Growth"
        )

        # Chart structure & neutral labels are strictly separated from unverified presentation!
        chart = report.validated_chart_specs[0]
        assert chart.authoritative_title == "Bar chart: total_revenue by region"
        assert chart.authoritative_x_label == "region"
        assert chart.authoritative_y_label == "total_revenue"
        assert "Tripled" not in chart.authoritative_title
        assert "Billions" not in chart.authoritative_y_label
        assert (
            chart.unverified_presentation.suggested_title
            == "Causal Proof: East Profit Tripled to 10B USD"
        )
        assert chart.unverified_presentation.suggested_x_label == "Marketing Territory (EMEA)"
        assert chart.unverified_presentation.suggested_y_label == "Net Profit (USD Billions)"
        assert (
            chart.unverified_presentation.suggested_description
            == "Proves advertising caused higher profit."
        )
        assert "UNVERIFIED" in chart.unverified_presentation.unverified_presentation_notice
        assert "unverified_presentation" in report.report_verification_notice
        assert "JavaScript Number" in report.report_verification_notice
        # Authoritative numeric value remains untouched.
        assert report.verified_findings[0].finding.verified_value == 400.0
    finally:
        tool_ctx.release()
        session.close()


def test_focused_acceptance_handoff_provenance_and_tampering_matrix() -> None:
    """Section 4: Substitution, addition/removal, decision/denial tampering & bundle bypass."""
    from types import MappingProxyType

    q = "What is total row count and highest-revenue region?"
    session, tool_ctx, budget, plan, res1, ev_cnt, ev_agg = _standard_setup(q)
    try:
        # Accept ONLY (1, F2); exclude (1, F1) so (1, F1) is genuinely verified but unaccepted.
        ver_only_f2 = _make_verification_stage_result(
            q,
            plan,
            [res1],
            CandidateVerificationAssessment(
                decision=VerificationDecision.ACCEPT,
                accepted_finding_refs=[FindingRef(round_number=1, finding_id="F2")],
                excluded_findings=[
                    ExcludedFindingEntry(
                        finding_ref=FindingRef(round_number=1, finding_id="F1"),
                        reason="Excluded count finding.",
                    )
                ],
                relevance_assessment="F2 answers question.",
                methodology_assessment="Sound.",
                completeness_assessment="Complete.",
                causal_overclaim_detected=False,
            ),
            tool_ctx=tool_ctx,
            budget=budget,
        )
        h_valid = revalidate_reporting_handoff(q, plan, [res1], ver_only_f2, tool_context=tool_ctx)
        f1_item = res1.verification.verified_findings[0]
        f2_item = res1.verification.verified_findings[1]
        ev_cnt_rec = tool_ctx.get_evidence(ev_cnt)
        assert ev_cnt_rec is not None

        valid_cand = CandidateAnalyticalReport(
            title="Valid",
            executive_summary="Summary.",
            methodology_summary="Method.",
            referenced_finding_refs=[FindingRef(round_number=1, finding_id="F2")],
        )

        # 1. Substitution of genuine verified-but-unaccepted F1 into bundle -> rejected!
        ev_cnt_ref = res1.verification.evidence_references[0]
        sub_bundle = h_valid.bundle.model_copy(
            update={
                "accepted_verified_findings": (f1_item,),
                "evidence_references": (ev_cnt_ref,),
                "evidence_records": (ev_cnt_rec,),
            }
        )
        sub_handoff = RevalidatedReportingHandoff(
            question_input=h_valid.question_input,
            dataset_context=h_valid.dataset_context,
            validated_plan=h_valid.validated_plan,
            reanalysis_plan=h_valid.reanalysis_plan,
            analyst_results=h_valid.analyst_results,
            verification_result=h_valid.verification_result,
            bundle=sub_bundle,
            accepted_findings_by_ref=MappingProxyType({(1, "F1"): f1_item}),
            authorized_evidence_by_id=MappingProxyType({ev_cnt: ev_cnt_rec}),
        )
        with pytest.raises(OrchestrationIntegrityError) as exc:
            validate_and_assemble_report(valid_cand, handoff=sub_handoff, tool_context=tool_ctx)
        assert exc.value.details.get("reason") == "corrupt_reporting_handoff"

        # 2. Addition of excluded F1 alongside F2 in bundle -> rejected!
        add_bundle = h_valid.bundle.model_copy(
            update={
                "accepted_verified_findings": (f2_item, f1_item),
                "evidence_references": (h_valid.bundle.evidence_references[0], ev_cnt_ref),
                "evidence_records": (h_valid.bundle.evidence_records[0], ev_cnt_rec),
            }
        )
        add_handoff = RevalidatedReportingHandoff(
            question_input=h_valid.question_input,
            dataset_context=h_valid.dataset_context,
            validated_plan=h_valid.validated_plan,
            reanalysis_plan=h_valid.reanalysis_plan,
            analyst_results=h_valid.analyst_results,
            verification_result=h_valid.verification_result,
            bundle=add_bundle,
            accepted_findings_by_ref=MappingProxyType({(1, "F2"): f2_item, (1, "F1"): f1_item}),
            authorized_evidence_by_id=MappingProxyType(
                {ev_agg: h_valid.bundle.evidence_records[0], ev_cnt: ev_cnt_rec}
            ),
        )
        with pytest.raises(OrchestrationIntegrityError):
            validate_candidate_report(valid_cand, handoff=add_handoff, tool_context=tool_ctx)

        # 3. Removal of accepted finding from bundle (changed to INSUFFICIENT_EVIDENCE) -> rejected!
        rem_bundle = AcceptedFindingsBundle(
            question=h_valid.bundle.question,
            dataset_fingerprint=h_valid.bundle.dataset_fingerprint,
            dataset_profile_id=h_valid.bundle.dataset_profile_id,
            rounds_analyzed=1,
            effective_verification_decision=VerificationDecision.INSUFFICIENT_EVIDENCE,
            answer_status=ReportAnswerStatus.INSUFFICIENT_EVIDENCE,
            answer_completeness=ReportAnswerCompleteness.INSUFFICIENT,
            accepted_verified_findings=(),
            evidence_references=(),
            evidence_records=(),
            data_quality_observations=h_valid.bundle.data_quality_observations,
            mandatory_deterministic_limitations=h_valid.bundle.mandatory_deterministic_limitations,
            unverified_verifier_commentary=h_valid.bundle.unverified_verifier_commentary,
        )
        rem_handoff = RevalidatedReportingHandoff(
            question_input=h_valid.question_input,
            dataset_context=h_valid.dataset_context,
            validated_plan=h_valid.validated_plan,
            reanalysis_plan=h_valid.reanalysis_plan,
            analyst_results=h_valid.analyst_results,
            verification_result=h_valid.verification_result,
            bundle=rem_bundle,
            accepted_findings_by_ref=MappingProxyType({}),
            authorized_evidence_by_id=MappingProxyType({}),
        )
        with pytest.raises(OrchestrationIntegrityError):
            build_deterministic_non_answer_report(rem_handoff, tool_context=tool_ctx)

        # 4. Modified effective_decision (candidate=ACCEPT changed to INSUFFICIENT) -> rejected!
        bad_eff = ver_only_f2.model_copy(
            update={
                "assessment": ver_only_f2.assessment.model_copy(
                    update={"effective_decision": VerificationDecision.INSUFFICIENT_EVIDENCE}
                )
            }
        )
        with pytest.raises(OrchestrationIntegrityError) as exc:
            revalidate_reporting_handoff(q, plan, [res1], bad_eff, tool_context=tool_ctx)
        assert exc.value.details.get("reason") == "invalid_final_assessment_decision"

        # 5. Tampered review-count metrics -> rejected!
        bad_metrics = ver_only_f2.model_copy(
            update={
                "metrics": ver_only_f2.metrics.model_copy(update={"verified_findings_reviewed": 9})
            }
        )
        with pytest.raises(OrchestrationIntegrityError) as exc:
            revalidate_reporting_handoff(q, plan, [res1], bad_metrics, tool_context=tool_ctx)
        assert exc.value.details.get("reason") == "corrupt_reporting_handoff"

        # 6. Removed re-analysis request on denied REQUEST_REANALYSIS -> rejected!
        tight_b = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=2))
        ver_denied = _make_verification_stage_result(
            q,
            plan,
            [res1],
            CandidateVerificationAssessment(
                decision=VerificationDecision.REQUEST_REANALYSIS,
                accepted_finding_refs=[FindingRef(round_number=1, finding_id="F2")],
                excluded_findings=[],
                relevance_assessment="Partial.",
                methodology_assessment="Sound.",
                completeness_assessment="Partial.",
                causal_overclaim_detected=False,
                reanalysis_request=ReAnalysisRequest(
                    objective="Inspect quantity.",
                    proposed_steps=[
                        PlanStep(
                            step_id="re_q",
                            purpose="Describe quantity.",
                            operation=PlannedOperationCategory.FILTERED_DESCRIPTIVE_STATS,
                            required_columns=["quantity"],
                            expected_output_type=ExpectedStepOutputType.DISTRIBUTION,
                        )
                    ],
                    target_step_ids=["step_agg"],
                    additional_checks=["Check quantity."],
                    reason="Need quantity.",
                ),
            ),
            tool_ctx=tool_ctx,
            budget=tight_b,
        )
        no_req_denied = ver_denied.model_copy(
            update={
                "assessment": ver_denied.assessment.model_copy(
                    update={"validated_reanalysis_request": None}
                )
            }
        )
        with pytest.raises(OrchestrationIntegrityError) as exc:
            revalidate_reporting_handoff(q, plan, [res1], no_req_denied, tool_context=tool_ctx)
        assert exc.value.details.get("reason") == "invalid_final_assessment_decision"

        # 7. model_construct-bypassed AcceptedFindingsBundle passed to build_bounded_report_input!
        bypass_bundle = AcceptedFindingsBundle.model_construct(
            **{
                **h_valid.bundle.model_dump(),
                "answer_status": ReportAnswerStatus.INSUFFICIENT_EVIDENCE,
            }
        )
        bypass_handoff = RevalidatedReportingHandoff(
            question_input=h_valid.question_input,
            dataset_context=h_valid.dataset_context,
            validated_plan=h_valid.validated_plan,
            reanalysis_plan=h_valid.reanalysis_plan,
            analyst_results=h_valid.analyst_results,
            verification_result=h_valid.verification_result,
            bundle=bypass_bundle,
            accepted_findings_by_ref=h_valid.accepted_findings_by_ref,
            authorized_evidence_by_id=h_valid.authorized_evidence_by_id,
        )
        with pytest.raises(OrchestrationIntegrityError) as exc:
            build_bounded_report_input(bypass_handoff)
        assert exc.value.details.get("reason") == "corrupt_reporting_handoff"
    finally:
        tool_ctx.release()
        session.close()


def test_focused_acceptance_detached_chart_extraction_invariants() -> None:
    """Section 5: Detached chart extraction validation, forged ChartSpec, mutated cells & copies."""
    from datasense.orchestration import ChartSpec

    q = "What is total row count and highest-revenue region?"
    session, tool_ctx, budget, plan, res1, ev_cnt, ev_agg = _standard_setup(q)
    try:
        ver_res = _make_verification_stage_result(
            q,
            plan,
            [res1],
            CandidateVerificationAssessment(
                decision=VerificationDecision.ACCEPT,
                accepted_finding_refs=[
                    FindingRef(round_number=1, finding_id="F1"),
                    FindingRef(round_number=1, finding_id="F2"),
                ],
                excluded_findings=[],
                relevance_assessment="Relevant.",
                methodology_assessment="Sound.",
                completeness_assessment="Complete.",
                causal_overclaim_detected=False,
            ),
            tool_ctx=tool_ctx,
            budget=budget,
        )
        handoff = revalidate_reporting_handoff(q, plan, [res1], ver_res, tool_context=tool_ctx)
        spec = validate_chart_spec(
            CandidateChartSpec(
                chart_id="rev_bar",
                chart_type=ChartType.BAR,
                title="Revenue",
                evidence_id=ev_agg,
                x_column="region",
                y_column="total_revenue",
            ),
            handoff=handoff,
            tool_context=tool_ctx,
        )
        ev_agg_rec = tool_ctx.get_evidence(ev_agg)
        ev_cnt_rec = tool_ctx.get_evidence(ev_cnt)
        assert ev_agg_rec is not None and ev_cnt_rec is not None

        # 1. Defensive return copies: mutating extracted point does not mutate stored record.
        pts = extract_chart_data(
            spec,
            ev_agg_rec,
            expected_dataset_fingerprint=ev_agg_rec.dataset_fingerprint,
            expected_dataset_profile_id=ev_agg_rec.dataset_profile_id,
        )
        pts[0]["y"] = -12345.0
        pts_fresh = extract_chart_data(spec, ev_agg_rec)
        assert pts_fresh[0]["y"] == 400.0

        # 2. Mismatched evidence record (wrong evidence_id) -> rejected.
        with pytest.raises(OrchestrationIntegrityError) as exc:
            extract_chart_data(spec, ev_cnt_rec)
        assert exc.value.details.get("reason") == "forged_evidence_reference"

        # 3. Wrong expected dataset fingerprint -> rejected.
        with pytest.raises(OrchestrationIntegrityError) as exc:
            extract_chart_data(spec, ev_agg_rec, expected_dataset_fingerprint="00" * 16)
        assert exc.value.details.get("reason") == "evidence_dataset_mismatch"

        # 4. Forged ChartSpec (mismatched y_column_type) -> rejected.
        bad_type_spec = spec.model_copy(update={"y_column_type": "int"})
        with pytest.raises(OrchestrationIntegrityError) as exc:
            extract_chart_data(bad_type_spec, ev_agg_rec)
        assert exc.value.details.get("reason") == "invalid_chart_axis_type"

        # 5. Forged ChartSpec via model_construct (invalid point_count=0) -> rejected.
        bypass_spec = ChartSpec.model_construct(**{**spec.model_dump(), "point_count": 0})
        with pytest.raises(OrchestrationIntegrityError) as exc:
            extract_chart_data(bypass_spec, ev_agg_rec)
        assert exc.value.details.get("reason") == "corrupt_chart_spec"

        # 6. Altered nested cell (NaN injected) -> rejected!
        nan_ev = ev_agg_rec.model_copy(deep=True)
        nan_ev.result.rows[0]["total_revenue"] = float("nan")
        with pytest.raises(OrchestrationIntegrityError) as exc:
            extract_chart_data(spec, nan_ev)
        assert exc.value.details.get("reason") in (
            "non_finite_chart_value",
            "mutated_evidence_snapshot",
        )

        # 7. Altered nested cell creating duplicate bar category -> rejected!
        dup_ev = ev_agg_rec.model_copy(deep=True)
        dup_ev.result.rows[1]["region"] = dup_ev.result.rows[0]["region"]
        with pytest.raises(OrchestrationIntegrityError) as exc:
            extract_chart_data(spec, dup_ev)
        assert exc.value.details.get("reason") == "duplicate_bar_category"

        # 8. Inconsistent point_count after dropping a row -> rejected!
        short_ev = ev_agg_rec.model_copy(deep=True)
        short_ev.result.rows.pop()
        short_ev.result.returned_row_count = len(short_ev.result.rows)
        short_ev.result.total_matching_row_count = len(short_ev.result.rows)
        with pytest.raises(OrchestrationIntegrityError) as exc:
            extract_chart_data(spec, short_ev)
        assert exc.value.details.get("reason") == "mutated_evidence_snapshot"

        # 9. Mutated retained EvidenceRecord inside FinalAnalyticalReport caught by get_chart_data!
        report = validate_and_assemble_report(
            CandidateAnalyticalReport(
                title="T",
                executive_summary="S",
                methodology_summary="M",
                referenced_finding_refs=[
                    FindingRef(round_number=1, finding_id="F1"),
                    FindingRef(round_number=1, finding_id="F2"),
                ],
                chart_specs=[
                    CandidateChartSpec(
                        chart_id="rev_bar",
                        chart_type=ChartType.BAR,
                        title="Revenue",
                        evidence_id=ev_agg,
                        x_column="region",
                        y_column="total_revenue",
                    )
                ],
            ),
            handoff=handoff,
            tool_context=tool_ctx,
        )
        # Mutate the retained evidence record in place -> get_chart_data fails closed!
        target_rec = next(r for r in report.evidence_records if r.evidence_id == ev_agg)
        target_rec.result.rows[0]["total_revenue"] = float("inf")
        with pytest.raises(OrchestrationIntegrityError) as exc:
            report.get_chart_data("rev_bar")
        assert exc.value.details.get("reason") in (
            "non_finite_chart_value",
            "mutated_evidence_snapshot",
        )
    finally:
        tool_ctx.release()
        session.close()


def test_focused_acceptance_deterministic_non_answer_exhausted_budget_and_no_creds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Section 2: Zero-SDK deterministic non-answer works with exhausted budget & absent creds."""
    from datasense.llm import ProviderRequestKind
    from datasense.orchestration import run_report_generator_stage

    for var in ("LLM_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    q = "What is total row count and highest-revenue region?"
    session, tool_ctx, _, plan, res1, _, _ = _standard_setup(q)
    try:
        # Exhausted (remaining_requests == 0) but SETTLED (in_flight_requests == 0) budget!
        exhausted_budget = ProviderRequestBudget(
            ProviderRequestBudgetConfig(max_provider_requests=1)
        )
        exhausted_budget.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
        exhausted_budget.record_success()
        assert exhausted_budget.remaining_requests == 0

        ver_zero = _make_verification_stage_result(
            q,
            plan,
            [res1],
            CandidateVerificationAssessment(
                decision=VerificationDecision.INSUFFICIENT_EVIDENCE,
                accepted_finding_refs=[],
                excluded_findings=[],
                relevance_assessment="R" * 780,
                methodology_assessment="M" * 780,
                completeness_assessment="C" * 780,
                causal_overclaim_detected=False,
                identified_gaps=["Missing profit data."],
            ),
            tool_ctx=tool_ctx,
            budget=exhausted_budget,
        )
        pre_tools = tool_ctx.get_counters().admitted_attempts
        pre_ev = tool_ctx.list_evidence_ids()

        # Succeeds even with exhausted budget, llm_config=None (absent credentials), AND a tight
        # max_report_input_bytes=2048 that would fail model prompt construction!
        stage_res = run_report_generator_stage(
            q,
            plan,
            [res1],
            ver_zero,
            tool_context=tool_ctx,
            provider_budget=exhausted_budget,
            llm_config=None,
            config=ReporterStageConfig(max_report_input_bytes=2048),
        )
        assert stage_res.metrics.deterministic_non_answer_used is True
        assert stage_res.metrics.provider_requests_used == 0
        assert stage_res.metrics.report_input_bytes == 0
        assert stage_res.metrics.tool_calls_admitted_delta == 0
        assert stage_res.metrics.evidence_created_count == 0
        assert tool_ctx.get_counters().admitted_attempts == pre_tools
        assert tool_ctx.list_evidence_ids() == pre_ev
        assert stage_res.report.report_generation_mode == "deterministic_non_answer"
        assert stage_res.report.answer_status is ReportAnswerStatus.INSUFFICIENT_EVIDENCE
        assert stage_res.report.verified_findings == ()
        assert "crewai" not in sys.modules
        assert "google.genai" not in sys.modules

        # Unsettled accounting (in_flight_requests != 0) MUST still be rejected!
        unsettled_budget = ProviderRequestBudget(
            ProviderRequestBudgetConfig(max_provider_requests=2)
        )
        unsettled_budget.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
        try:
            with pytest.raises(OrchestrationIntegrityError) as exc:
                run_report_generator_stage(
                    q,
                    plan,
                    [res1],
                    ver_zero,
                    tool_context=tool_ctx,
                    provider_budget=unsettled_budget,
                    llm_config=None,
                )
            assert exc.value.details.get("reason") == "outstanding_provider_requests"
        finally:
            unsettled_budget.record_success()
    finally:
        tool_ctx.release()
        session.close()
