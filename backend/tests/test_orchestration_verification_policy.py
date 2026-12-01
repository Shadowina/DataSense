"""Deterministic offline unit tests for Phase 3.4 authoritative handoff revalidation,
composite finding references, candidate assessment validation, and bounded re-analysis
admission policy (zero CrewAI or google-genai imports).

Covers Section 15 A–E:
- A. Handoff integrity (valid Analyst result, forged model_construct/model_copy objects,
     altered verified values & rendered statements, mutated detached evidence snapshots,
     missing authoritative evidence, evidence_id substitution, dataset fingerprint/profile
     mismatch, same-dataset cross-investigation evidence, inconsistent counters, released
     context, closed session).
- B. Finding references (valid composite references, round-local ID overlap across Round 1 &
     Round 2, unknown IDs, incorrect round numbers, duplicate/overlapping/bare references,
     rejected claims presented as verified).
- C. Assessment validation (fully supported, partially supported, zero verified findings,
     accepted findings with unanswered aspects, malformed/bypass output, causal overclaim
     handling & unsupported causal operation attempts, invalid additional analytical intent,
     disabled ops / invalid columns / precision-incompatible columns / payload byte bounds).
- D. Re-analysis admission (Round 1 admitted, Round 2 denied, disabled re-analysis,
     insufficient provider reserve, exhausted total/per-tool/evidence budgets, deterministic
     duplicate-call exhaustion, expired/insufficient cooperative wall-clock, non-executable
     plan, outstanding in_flight_requests, zero tool/LLM execution during evaluation).
- E. Ownership & compatibility (caller context active, session open, existing evidence and
     counters preserved, defensive snapshot isolation, zero CrewAI/google-genai imports).
"""

from __future__ import annotations

import io
import sys
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from datasense.analytics import AnalyticalSession
from datasense.llm import (
    LLMConfig,
    ProviderRequestBudget,
    ProviderRequestBudgetConfig,
    ProviderRequestKind,
)
from datasense.orchestration import (
    AnalystStageMetrics,
    CandidateAnalysisOutput,
    CandidateEvidenceClaim,
    CandidateInvestigationPlan,
    CandidateVerificationAssessment,
    ClaimType,
    ClaimValueType,
    DataAnalystStageResult,
    ExcludedFindingEntry,
    ExpectedStepOutputType,
    FindingRef,
    OrchestrationBudgetExceededError,
    OrchestrationInputError,
    OrchestrationIntegrityError,
    OrchestrationOutputError,
    OrchestrationPlanningError,
    OrchestrationStateError,
    OrchestrationVerificationError,
    PlanDecision,
    PlannedOperationCategory,
    PlanStep,
    ReAnalysisAdmissionStatus,
    ReAnalysisRequest,
    RevalidatedAnalystHandoff,
    ValidatedReAnalysisRequest,
    VerificationDecision,
    VerifierStageConfig,
    build_bounded_dataset_context,
    build_bounded_verification_input,
    derive_stage_permitted_tools,
    evaluate_reanalysis_admission,
    revalidate_analyst_handoff,
    revalidate_candidate_verification_assessment,
    revalidate_verifier_stage_config,
    run_verification_analyst_stage,
    validate_investigation_plan,
    validate_verification_assessment,
    verify_candidate_analysis_claims,
)
from datasense.tools import (
    AnalyticalToolContext,
    AnalyticalToolName,
    PerToolLimits,
    ToolExecutionConfig,
    execute_analytical_tool,
)

_SYNTHETIC_CSV = (
    "order_id,region,revenue,quantity,big_metric\n"
    "ORD-1,North,100.50,2,9007199254740995\n"
    "ORD-2,South,250.00,5,9007199254740997\n"
    "ORD-3,North,150.50,3,9007199254740999\n"
    "ORD-4,East,400.00,4,9007199254741001\n"
)


def _open_ctx(
    csv_text: str = _SYNTHETIC_CSV,
    *,
    tool_config: ToolExecutionConfig | None = None,
    clock=None,
) -> tuple[AnalyticalSession, AnalyticalToolContext]:
    session = AnalyticalSession.from_csv(io.BytesIO(csv_text.encode("utf-8")))
    kwargs = {"config": tool_config}
    if clock is not None:
        kwargs["clock"] = clock
    return session, AnalyticalToolContext(session, **kwargs)


def _make_plan(tool_ctx: AnalyticalToolContext, *, include_sql: bool = False):
    bounded = build_bounded_dataset_context(
        tool_ctx.get_dataset_profile(),
        tool_ctx.get_dataset_schema(),
    )
    steps = [
        PlanStep(
            step_id="step_count",
            purpose="Count all orders.",
            operation=PlannedOperationCategory.COUNT_ROWS,
            required_columns=[],
            expected_output_type=ExpectedStepOutputType.SCALAR_VALUE,
        ),
        PlanStep(
            step_id="step_agg",
            purpose="Sum revenue by region.",
            operation=PlannedOperationCategory.GROUPED_AGGREGATION,
            required_columns=["region", "revenue"],
            expected_output_type=ExpectedStepOutputType.TOP_RANKED_CELL,
            depends_on=["step_count"],
        ),
    ]
    if include_sql:
        steps.append(
            PlanStep(
                step_id="step_sql",
                purpose="Inspect SQL summary.",
                operation=PlannedOperationCategory.VALIDATED_SQL_QUERY,
                required_columns=["revenue"],
                expected_output_type=ExpectedStepOutputType.SCALAR_VALUE,
                depends_on=["step_agg"],
            )
        )
    cand = CandidateInvestigationPlan(
        plan_status=PlanDecision.EXECUTABLE,
        objective="Count orders and identify top revenue region.",
        steps=steps,
    )
    return validate_investigation_plan(cand, context=bounded), bounded


def _build_real_analyst_result(
    tool_ctx: AnalyticalToolContext,
    budget: ProviderRequestBudget,
    *,
    question: str = "What is the total order count and top revenue region?",
    round_number: int = 1,
    include_invalid_claim: bool = False,
    unanswered_aspects: tuple[str, ...] = (),
    zero_claims: bool = False,
) -> DataAnalystStageResult:
    """Create a genuine DataAnalystStageResult backed by real deterministic DuckDB tools."""
    pre_counters = tool_ctx.get_counters()
    pre_eids = set(tool_ctx.list_evidence_ids())

    claims: list[CandidateEvidenceClaim] = []
    if not zero_claims:
        r_count = execute_analytical_tool(tool_ctx, AnalyticalToolName.COUNT_ROWS, {})
        assert r_count.status == "ok" and r_count.evidence_id is not None
        r_agg = execute_analytical_tool(
            tool_ctx,
            AnalyticalToolName.GROUPED_AGGREGATION,
            {
                "group_by": ["region"],
                "aggregations": [{"op": "sum", "column": "revenue", "alias": "total_revenue"}],
                "order_by": [{"column": "total_revenue", "direction": "desc"}],
            },
        )
        assert r_agg.status == "ok" and r_agg.evidence_id is not None
        claims.extend(
            [
                CandidateEvidenceClaim(
                    claim_type=ClaimType.SCALAR_VALUE,
                    label="Total orders",
                    evidence_id=r_count.evidence_id,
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
            ]
        )
        if include_invalid_claim:
            claims.append(
                CandidateEvidenceClaim(
                    claim_type=ClaimType.SCALAR_VALUE,
                    label="Wrong count",
                    evidence_id=r_count.evidence_id,
                    column="row_count",
                    row_index=0,
                    value_type=ClaimValueType.INT,
                    claimed_value=999,
                )
            )

    cand_out = CandidateAnalysisOutput(
        answer_status="insufficient_evidence" if zero_claims else "answered",
        candidate_claims=claims,
        executed_step_ids=[] if zero_claims else ["step_count", "step_agg"],
        skipped_step_ids=["step_count", "step_agg"] if zero_claims else [],
        unanswered_aspects=list(unanswered_aspects),
        unverified_narrative="Synthetic narrative that must not leak into Verifier input.",
        limitations=[],
    )
    ver = verify_candidate_analysis_claims(
        cand_out,
        context=tool_ctx,
        round_number=round_number,
        valid_plan_step_ids=frozenset({"step_count", "step_agg"}),
    )

    post_counters = tool_ctx.get_counters()
    new_eids = tuple(eid for eid in tool_ctx.list_evidence_ids() if eid not in pre_eids)
    by_tool_deltas = tuple(
        sorted(
            (
                t,
                post_counters.admitted_attempts_by_tool.get(t, 0)
                - pre_counters.admitted_attempts_by_tool.get(t, 0),
            )
            for t in post_counters.admitted_attempts_by_tool
            if (
                post_counters.admitted_attempts_by_tool.get(t, 0)
                - pre_counters.admitted_attempts_by_tool.get(t, 0)
            )
            > 0
        )
    )
    metrics = AnalystStageMetrics(
        provider_counters=budget.get_counters(),
        provider_requests_used=0,
        tool_calls_admitted_delta=post_counters.admitted_attempts - pre_counters.admitted_attempts,
        tool_calls_succeeded_delta=(
            post_counters.successful_responses - pre_counters.successful_responses
        ),
        tool_calls_failed_delta=(
            post_counters.failed_admitted_attempts - pre_counters.failed_admitted_attempts
        ),
        tool_calls_interrupted_delta=(
            post_counters.interrupted_admitted_attempts - pre_counters.interrupted_admitted_attempts
        ),
        tool_calls_by_tool_delta=by_tool_deltas,
        cumulative_tool_calls_admitted=post_counters.admitted_attempts,
        evidence_created_in_stage=new_eids,
        evidence_created_count=len(new_eids),
        cumulative_evidence_count=post_counters.evidence_record_count,
        accepted_claim_count=ver.accepted_claim_count,
        rejected_claim_count=ver.rejected_claim_count,
        recoverable_tool_failures=0,
        elapsed_ms=12.5,
    )
    return DataAnalystStageResult(
        question=question,
        round_number=round_number,
        dataset_fingerprint=tool_ctx.dataset_fingerprint,
        dataset_profile_id=tool_ctx.dataset_profile_id,
        permitted_stage_tools=(
            AnalyticalToolName.INSPECT_SCHEMA,
            AnalyticalToolName.COUNT_ROWS,
            AnalyticalToolName.GROUPED_AGGREGATION,
        ),
        verification=ver,
        untrusted_executed_step_ids=tuple(cand_out.executed_step_ids),
        untrusted_skipped_step_ids=tuple(cand_out.skipped_step_ids),
        unanswered_aspects=unanswered_aspects,
        unverified_narrative=cand_out.unverified_narrative,
        candidate_limitations=(),
        tool_failures=(),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# Section 15 A: Authoritative Handoff Integrity
# ---------------------------------------------------------------------------


def test_handoff_revalidation_defeats_forged_values_mutations_and_cross_investigation() -> None:
    session, tool_ctx = _open_ctx()
    other_session, other_ctx = _open_ctx()  # Identical CSV, DIFFERENT investigation context!
    try:
        plan, _ = _make_plan(tool_ctx)
        budget = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=16))
        q = "What is the total order count and top revenue region?"
        res = _build_real_analyst_result(tool_ctx, budget, question=q, round_number=1)

        # 1. Valid Analyst result passes independent authoritative revalidation.
        handoff = revalidate_analyst_handoff(q, plan, res, tool_context=tool_ctx)
        assert handoff.current_round == 1
        assert set(handoff.verified_findings_by_ref.keys()) == {(1, "F1"), (1, "F2")}

        # Bounded input excludes raw EvidenceRecord rows & unverified Analyst narrative!
        b_input = build_bounded_verification_input(handoff)
        dumped = b_input.model_dump_json()
        assert "Synthetic narrative that must not leak" not in dumped
        assert "ORD-1" not in dumped

        # Tight payload byte cap fails closed instead of silently truncating findings.
        with pytest.raises(OrchestrationInputError) as exc_bytes:
            build_bounded_verification_input(
                handoff, config=VerifierStageConfig(max_verification_input_bytes=2_048)
            )
        assert exc_bytes.value.details["reason"] == "verification_input_payload_exceeded"

        # 2. Forged model_construct / model_copy bypass rejected.
        bypass_res = DataAnalystStageResult.model_construct(
            **{f: getattr(res, f) for f in DataAnalystStageResult.model_fields},
        )
        object.__setattr__(bypass_res, "__pydantic_extra__", {"injected": 1})
        with pytest.raises(OrchestrationIntegrityError):
            revalidate_analyst_handoff(q, plan, bypass_res, tool_context=tool_ctx)

        # 3. Altered verified_value (even within 1e-9 float tolerance!) rejected!
        f2 = res.verification.verified_findings[1]
        forged_val_finding = f2.finding.model_copy(update={"verified_value": 400.0 + 1e-10})
        forged_val_item = f2.model_copy(update={"finding": forged_val_finding})
        forged_val_ver = res.verification.model_copy(
            update={"verified_findings": (res.verification.verified_findings[0], forged_val_item)}
        )
        forged_val_res = res.model_copy(update={"verification": forged_val_ver})
        with pytest.raises(OrchestrationIntegrityError) as exc_val:
            revalidate_analyst_handoff(q, plan, forged_val_res, tool_context=tool_ctx)
        assert exc_val.value.details["reason"] == "forged_verified_finding"

        # 4. Altered rendered_statement rejected!
        f1 = res.verification.verified_findings[0]
        forged_stmt = f1.finding.model_copy(update={"rendered_statement": "FORGED STATEMENT"})
        forged_stmt_ver = res.verification.model_copy(
            update={
                "verified_findings": (
                    f1.model_copy(update={"finding": forged_stmt}),
                    f2,
                )
            }
        )
        with pytest.raises(OrchestrationIntegrityError) as exc_stmt:
            revalidate_analyst_handoff(
                q,
                plan,
                res.model_copy(update={"verification": forged_stmt_ver}),
                tool_context=tool_ctx,
            )
        assert exc_stmt.value.details["reason"] == "forged_verified_finding"

        # 5. Mutated detached evidence_records snapshot caught against authoritative store!
        mutated_res = res.model_copy(deep=True)
        mutated_res.verification.evidence_records[0].result.rows[0]["row_count"] = 999999
        with pytest.raises(OrchestrationIntegrityError) as exc_mut:
            revalidate_analyst_handoff(q, plan, mutated_res, tool_context=tool_ctx)
        assert exc_mut.value.details["reason"] == "mutated_evidence_snapshot"

        # 6a. Same-CSV different-profile session fails closed as evidence_dataset_mismatch!
        other_res = _build_real_analyst_result(other_ctx, budget, question=q, round_number=1)
        assert other_res.dataset_fingerprint == tool_ctx.dataset_fingerprint
        with pytest.raises(OrchestrationIntegrityError) as exc_xprof:
            revalidate_analyst_handoff(q, plan, other_res, tool_context=tool_ctx)
        assert exc_xprof.value.details["reason"] == "evidence_dataset_mismatch"

        # 6b. True same-session cross-investigation evidence (IDENTICAL fingerprint AND
        #     IDENTICAL dataset_profile_id, different investigation context) fails closed as
        #     missing_authoritative_evidence!
        other_ctx.release()
        fresh_same_session_ctx = AnalyticalToolContext(other_session)
        try:
            other_plan, _ = _make_plan(fresh_same_session_ctx)
            assert other_res.dataset_fingerprint == fresh_same_session_ctx.dataset_fingerprint
            assert other_res.dataset_profile_id == fresh_same_session_ctx.dataset_profile_id
            with pytest.raises(OrchestrationIntegrityError) as exc_xinv:
                revalidate_analyst_handoff(
                    q, other_plan, other_res, tool_context=fresh_same_session_ctx
                )
            assert exc_xinv.value.details["reason"] == "missing_authoritative_evidence"
        finally:
            fresh_same_session_ctx.release()

        # 7. Evidence ID substitution in active context store fails closed!
        orig_ev = tool_ctx.get_evidence(f1.finding.evidence_id)
        assert orig_ev is not None
        swapped = orig_ev.model_copy(update={"evidence_id": "ev-substituted"})
        with patch.object(tool_ctx, "get_evidence", return_value=swapped):
            with pytest.raises(OrchestrationIntegrityError) as exc_sub:
                revalidate_analyst_handoff(q, plan, res, tool_context=tool_ctx)
            assert exc_sub.value.details["reason"] == "corrupt_authoritative_evidence"

        # 8. Dataset fingerprint / profile mismatch rejected!
        bad_fp_res = res.model_copy(update={"dataset_fingerprint": "0" * 64})
        with pytest.raises(OrchestrationIntegrityError) as exc_fp:
            revalidate_analyst_handoff(q, plan, bad_fp_res, tool_context=tool_ctx)
        assert exc_fp.value.details["reason"] == "evidence_dataset_mismatch"

        # 9. Inconsistent counters (accepted_claim_count tampered via model_copy) rejected!
        bad_cnt_ver = res.verification.model_copy(update={"accepted_claim_count": 99})
        bad_cnt_res = res.model_copy(update={"verification": bad_cnt_ver})
        with pytest.raises(OrchestrationIntegrityError) as exc_cnt:
            revalidate_analyst_handoff(q, plan, bad_cnt_res, tool_context=tool_ctx)
        assert exc_cnt.value.details["reason"] == "corrupt_analyst_handoff"

        # 10. Released context & closed session fail closed before CrewAI import!
        other_ctx.release()
        with pytest.raises(OrchestrationStateError) as exc_rel:
            revalidate_analyst_handoff(q, plan, res, tool_context=other_ctx)
        assert exc_rel.value.details["reason"] == "context_released"

        other_ctx_2 = AnalyticalToolContext(other_session)
        other_session.close()
        with pytest.raises(OrchestrationStateError) as exc_closed:
            revalidate_analyst_handoff(q, plan, res, tool_context=other_ctx_2)
        assert exc_closed.value.details["reason"] == "session_closed"
        other_ctx_2.release()
    finally:
        tool_ctx.release()
        session.close()
        other_ctx.release()
        other_session.close()


# ---------------------------------------------------------------------------
# Section 15 B & C: Composite Finding References & Assessment Validation
# ---------------------------------------------------------------------------


def test_composite_finding_refs_and_assessment_validation_rules() -> None:
    session, tool_ctx = _open_ctx()
    try:
        plan, _ = _make_plan(tool_ctx)
        budget = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=16))
        q = "What is the total order count and top revenue region?"

        # Build TWO consecutive rounds with overlapping local IDs ("F1", "F2") + 1 rejected claim!
        res_r1 = _build_real_analyst_result(
            tool_ctx,
            budget,
            question=q,
            round_number=1,
            include_invalid_claim=True,
            unanswered_aspects=("Quantity breakdown was not checked.",),
        )
        res_r2 = _build_real_analyst_result(
            tool_ctx,
            budget,
            question=q,
            round_number=2,
            include_invalid_claim=False,
        )
        handoff_2r = revalidate_analyst_handoff(q, plan, (res_r1, res_r2), tool_context=tool_ctx)
        assert handoff_2r.current_round == 2
        assert set(handoff_2r.verified_findings_by_ref.keys()) == {
            (1, "F1"),
            (1, "F2"),
            (2, "F1"),
            (2, "F2"),
        }

        # 1. Valid multi-round acceptance referencing distinct composite refs + exclusion!
        cand_ok = CandidateVerificationAssessment(
            decision=VerificationDecision.ACCEPT,
            accepted_finding_refs=[
                FindingRef(round_number=1, finding_id="F1"),
                FindingRef(round_number=2, finding_id="F2"),
            ],
            excluded_findings=[
                ExcludedFindingEntry(
                    finding_ref=FindingRef(round_number=1, finding_id="F2"),
                    reason="Superseded by Round 2 verified finding.",
                )
            ],
            relevance_assessment="Findings directly address count and top revenue region.",
            methodology_assessment="Grouped sum and row count are appropriate.",
            completeness_assessment="Quantity breakdown remains unanswered.",
            causal_overclaim_detected=True,
            identified_gaps=["Quantity per region not computed."],
            identified_limitations=["Small sample dataset."],
        )
        validated_ok = validate_verification_assessment(
            cand_ok, handoff=handoff_2r, tool_context=tool_ctx, provider_budget=budget
        )
        assert validated_ok.effective_decision is VerificationDecision.ACCEPT
        assert tuple(r.as_tuple() for r in validated_ok.accepted_finding_refs) == (
            (1, "F1"),
            (2, "F2"),
        )
        assert validated_ok.admission_decision.status is ReAnalysisAdmissionStatus.NOT_REQUESTED
        # Mandatory causal overclaim & partial-completeness caveats preserved deterministically!
        assert any("does not establish causation" in m for m in validated_ok.identified_limitations)
        assert any("partial factual support" in m for m in validated_ok.identified_limitations)

        # 2. Bare string finding ref rejected at schema level (no ambiguous bare IDs!).
        with pytest.raises(ValidationError):
            CandidateVerificationAssessment(
                decision=VerificationDecision.ACCEPT,
                accepted_finding_refs=["F1"],  # type: ignore[list-item]
                relevance_assessment="ok",
                methodology_assessment="ok",
                completeness_assessment="ok",
                causal_overclaim_detected=False,
            )

        # 3. Duplicate or overlapping accepted/excluded refs rejected!
        with pytest.raises(ValidationError):
            CandidateVerificationAssessment(
                decision=VerificationDecision.ACCEPT,
                accepted_finding_refs=[
                    FindingRef(round_number=1, finding_id="F1"),
                    FindingRef(round_number=1, finding_id="F1"),
                ],
                relevance_assessment="ok",
                methodology_assessment="ok",
                completeness_assessment="ok",
                causal_overclaim_detected=False,
            )

        # 4. Unknown finding ID / rejected claim presented as F3 / wrong round number rejected!
        handoff_1r = revalidate_analyst_handoff(q, plan, res_r1, tool_context=tool_ctx)
        for bad_ref in (
            FindingRef(round_number=1, finding_id="F3"),  # Rejected claim index 2 is NOT F3!
            FindingRef(round_number=2, finding_id="F1"),  # Round 2 doesn't exist in 1-round handoff
            FindingRef(round_number=1, finding_id="F99"),
        ):
            bad_cand = CandidateVerificationAssessment(
                decision=VerificationDecision.ACCEPT,
                accepted_finding_refs=[bad_ref],
                relevance_assessment="ok",
                methodology_assessment="ok",
                completeness_assessment="ok",
                causal_overclaim_detected=False,
            )
            with pytest.raises(OrchestrationVerificationError) as exc_ref:
                validate_verification_assessment(
                    bad_cand, handoff=handoff_1r, tool_context=tool_ctx, provider_budget=budget
                )
            assert exc_ref.value.details["reason"] == "invalid_finding_reference"

        # 5. Zero verified findings cannot be accepted!
        res_empty = _build_real_analyst_result(
            tool_ctx, budget, question=q, round_number=1, zero_claims=True
        )
        handoff_empty = revalidate_analyst_handoff(q, plan, res_empty, tool_context=tool_ctx)
        cand_fake_accept = CandidateVerificationAssessment(
            decision=VerificationDecision.ACCEPT,
            accepted_finding_refs=[FindingRef(round_number=1, finding_id="F1")],
            relevance_assessment="ok",
            methodology_assessment="ok",
            completeness_assessment="ok",
            causal_overclaim_detected=False,
        )
        with pytest.raises(OrchestrationVerificationError):
            validate_verification_assessment(
                cand_fake_accept,
                handoff=handoff_empty,
                tool_context=tool_ctx,
                provider_budget=budget,
            )

        # 6. Malformed bypass-constructed assessment rejected by independent revalidation!
        bypass_cand = CandidateVerificationAssessment.model_construct(
            decision=VerificationDecision.ACCEPT,
            accepted_finding_refs=[],  # Violates non-empty accept invariant!
            excluded_findings=[],
            relevance_assessment="ok",
            methodology_assessment="ok",
            completeness_assessment="ok",
            causal_overclaim_detected=False,
            identified_gaps=[],
            identified_limitations=[],
            reanalysis_request=None,
        )
        with pytest.raises(OrchestrationOutputError):
            revalidate_candidate_verification_assessment(bypass_cand)

        # 7. Invalid additional analytical intent (disabled op, unknown column, >2^53 correlation,
        #    unknown target_step_id) fails as OrchestrationVerificationError (never repaired!).
        def _reanalysis_cand(steps, target_step_ids=None):
            return CandidateVerificationAssessment(
                decision=VerificationDecision.REQUEST_REANALYSIS,
                accepted_finding_refs=[FindingRef(round_number=1, finding_id="F1")],
                relevance_assessment="Partial.",
                methodology_assessment="Needs follow-up.",
                completeness_assessment="Incomplete.",
                causal_overclaim_detected=False,
                reanalysis_request=ReAnalysisRequest(
                    objective="Run additional analysis.",
                    proposed_steps=steps,
                    target_step_ids=target_step_ids or [],
                    additional_checks=["Check extra metric."],
                    reason="Gap identified.",
                ),
            )

        # Unknown column:
        with pytest.raises(OrchestrationVerificationError) as exc_col:
            validate_verification_assessment(
                _reanalysis_cand(
                    [
                        PlanStep(
                            step_id="re_1",
                            purpose="Stats on nonexistent column.",
                            operation=PlannedOperationCategory.FILTERED_DESCRIPTIVE_STATS,
                            required_columns=["no_such_column"],
                            expected_output_type=ExpectedStepOutputType.DISTRIBUTION,
                        )
                    ]
                ),
                handoff=handoff_1r,
                tool_context=tool_ctx,
                provider_budget=budget,
            )
        assert exc_col.value.details["reason"] == "unknown_required_column"

        # Disabled operation (SQL disabled in VerifierStageConfig):
        no_sql_cfg = VerifierStageConfig(
            enabled_tools=(
                AnalyticalToolName.INSPECT_SCHEMA,
                AnalyticalToolName.COUNT_ROWS,
                AnalyticalToolName.GROUPED_AGGREGATION,
                AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS,
                AnalyticalToolName.PEARSON_CORRELATION,
            )
        )
        with pytest.raises(OrchestrationVerificationError) as exc_dis:
            validate_verification_assessment(
                _reanalysis_cand(
                    [
                        PlanStep(
                            step_id="re_sql",
                            purpose="Try SQL despite disabled policy.",
                            operation=PlannedOperationCategory.VALIDATED_SQL_QUERY,
                            required_columns=["revenue"],
                            expected_output_type=ExpectedStepOutputType.SCALAR_VALUE,
                        )
                    ]
                ),
                handoff=handoff_1r,
                tool_context=tool_ctx,
                provider_budget=budget,
                config=no_sql_cfg,
            )
        assert exc_dis.value.details["reason"] == "operation_disabled"

        # Precision-incompatible >2^53 column for pearson_correlation:
        with pytest.raises(OrchestrationVerificationError) as exc_prec:
            validate_verification_assessment(
                _reanalysis_cand(
                    [
                        PlanStep(
                            step_id="re_corr",
                            purpose="Correlate revenue and >2^53 big_metric.",
                            operation=PlannedOperationCategory.PEARSON_CORRELATION,
                            required_columns=["revenue", "big_metric"],
                            expected_output_type=ExpectedStepOutputType.CORRELATION,
                        )
                    ]
                ),
                handoff=handoff_1r,
                tool_context=tool_ctx,
                provider_budget=budget,
            )
        assert exc_prec.value.details["reason"] == "precision_incompatible_column"

        # Unknown target_step_id:
        with pytest.raises(OrchestrationVerificationError) as exc_tgt:
            validate_verification_assessment(
                _reanalysis_cand(
                    [
                        PlanStep(
                            step_id="re_stats",
                            purpose="Descriptive stats on quantity.",
                            operation=PlannedOperationCategory.FILTERED_DESCRIPTIVE_STATS,
                            required_columns=["quantity"],
                            expected_output_type=ExpectedStepOutputType.DISTRIBUTION,
                        )
                    ],
                    target_step_ids=["invented_step"],
                ),
                handoff=handoff_1r,
                tool_context=tool_ctx,
                provider_budget=budget,
            )
        assert exc_tgt.value.details["reason"] == "unknown_target_step_id"

        # Locked fail_fast_on_context_overflow=True in VerifierStageConfig:
        with pytest.raises(ValidationError):
            VerifierStageConfig(fail_fast_on_context_overflow=False)  # type: ignore[arg-type]
        forged_vcfg = VerifierStageConfig().model_copy(
            update={"fail_fast_on_context_overflow": False}
        )
        with pytest.raises(OrchestrationInputError):
            revalidate_verifier_stage_config(forged_vcfg)
    finally:
        tool_ctx.release()
        session.close()


# ---------------------------------------------------------------------------
# Section 15 D & E: Re-analysis Admission Policy & Caller Ownership
# ---------------------------------------------------------------------------


def test_reanalysis_admission_policy_matrix_and_zero_execution_guarantee() -> None:
    now = [10.0]
    session, tool_ctx = _open_ctx(
        tool_config=ToolExecutionConfig(
            max_total_tool_calls=6,
            per_tool_limits=PerToolLimits(
                inspect_schema=2,
                count_rows=2,
                grouped_aggregation=3,
                filtered_descriptive_stats=1,
                pearson_correlation=2,
                execute_validated_sql=2,
            ),
            max_identical_calls=2,
            max_tool_wall_clock_seconds=60.0,
            max_evidence_records=6,
        ),
        clock=lambda: now[0],
    )
    try:
        plan, bounded = _make_plan(tool_ctx)
        budget = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=16))
        q = "What is the total order count and top revenue region?"
        res_r1 = _build_real_analyst_result(tool_ctx, budget, question=q, round_number=1)
        handoff_r1 = revalidate_analyst_handoff(q, plan, res_r1, tool_context=tool_ctx)

        stats_plan = validate_investigation_plan(
            CandidateInvestigationPlan(
                plan_status=PlanDecision.EXECUTABLE,
                objective="Compute descriptive stats for quantity.",
                steps=[
                    PlanStep(
                        step_id="re_stats",
                        purpose="Distribution of quantity.",
                        operation=PlannedOperationCategory.FILTERED_DESCRIPTIVE_STATS,
                        required_columns=["quantity"],
                        expected_output_type=ExpectedStepOutputType.DISTRIBUTION,
                    )
                ],
            ),
            context=bounded,
        )
        valid_req = ValidatedReAnalysisRequest(
            validated_plan=stats_plan,
            permitted_tools=derive_stage_permitted_tools(stats_plan),
            target_step_ids=("step_agg",),
            additional_checks=("Inspect quantity distribution.",),
            reason="Quantity distribution needed.",
        )

        # Record counters before admission checks to prove ZERO tool execution / ZERO LLM calls!
        pre_admitted = tool_ctx.get_counters().admitted_attempts
        pre_ev_ids = tool_ctx.list_evidence_ids()
        pre_sdk = budget.get_counters().attempted_requests

        # 1. Round 1 with sufficient resources -> ADMITTED!
        dec_ok = evaluate_reanalysis_admission(
            valid_req, current_round=1, tool_context=tool_ctx, provider_budget=budget
        )
        assert dec_ok.status is ReAnalysisAdmissionStatus.ADMITTED
        assert dec_ok.admitted is True
        assert dec_ok.admitted_plan == stats_plan
        assert dec_ok.admitted_stage_tools == (
            AnalyticalToolName.INSPECT_SCHEMA,
            AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS,
        )

        # 2. Round 2 -> ALWAYS DENIED (never authorizes 3rd analytical round)!
        dec_r2 = evaluate_reanalysis_admission(
            valid_req, current_round=2, tool_context=tool_ctx, provider_budget=budget
        )
        assert dec_r2.status is ReAnalysisAdmissionStatus.DENIED
        assert dec_r2.admitted is False
        assert "max_reanalysis_rounds_reached" in dec_r2.denial_reasons

        # 3. Disabled re-analysis (max_reanalysis_rounds=0) -> DENIED!
        dec_dis = evaluate_reanalysis_admission(
            valid_req,
            current_round=1,
            tool_context=tool_ctx,
            provider_budget=budget,
            config=VerifierStageConfig(max_reanalysis_rounds=0),
        )
        assert "reanalysis_disabled" in dec_dis.denial_reasons

        # 4. Insufficient provider capacity / downstream reserve (< 4 remaining) -> DENIED!
        tiny_budget = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=3))
        dec_prov = evaluate_reanalysis_admission(
            valid_req, current_round=1, tool_context=tool_ctx, provider_budget=tiny_budget
        )
        assert dec_prov.status is ReAnalysisAdmissionStatus.DENIED
        assert "insufficient_provider_budget" in dec_prov.denial_reasons

        # Verify safe downgrade via validate_verification_assessment (ordinary denial, NOT crash)!
        cand_re = CandidateVerificationAssessment(
            decision=VerificationDecision.REQUEST_REANALYSIS,
            accepted_finding_refs=[FindingRef(round_number=1, finding_id="F1")],
            relevance_assessment="Partial.",
            methodology_assessment="Good so far.",
            completeness_assessment="Need quantity stats.",
            causal_overclaim_detected=False,
            reanalysis_request=ReAnalysisRequest(
                objective="Compute descriptive stats for quantity.",
                proposed_steps=[
                    PlanStep(
                        step_id="re_stats",
                        purpose="Distribution of quantity.",
                        operation=PlannedOperationCategory.FILTERED_DESCRIPTIVE_STATS,
                        required_columns=["quantity"],
                        expected_output_type=ExpectedStepOutputType.DISTRIBUTION,
                    )
                ],
                target_step_ids=["step_agg"],
                additional_checks=["Inspect quantity distribution."],
                reason="Quantity distribution needed.",
            ),
        )
        val_denied = validate_verification_assessment(
            cand_re, handoff=handoff_r1, tool_context=tool_ctx, provider_budget=tiny_budget
        )
        assert val_denied.candidate_decision is VerificationDecision.REQUEST_REANALYSIS
        assert val_denied.effective_decision is VerificationDecision.ACCEPT
        assert val_denied.admission_decision.status is ReAnalysisAdmissionStatus.DENIED
        assert any("Re-analysis denied:" in m for m in val_denied.identified_limitations)

        # 5. Non-executable plan -> DENIED!
        clar_plan = validate_investigation_plan(
            CandidateInvestigationPlan(
                plan_status=PlanDecision.NEEDS_CLARIFICATION,
                objective="Unclear.",
                steps=[],
                clarification_request="Which column?",
            ),
            context=bounded,
        )
        non_exec_req = ValidatedReAnalysisRequest(
            validated_plan=clar_plan,
            permitted_tools=(AnalyticalToolName.COUNT_ROWS,),
            additional_checks=("Clarify.",),
            reason="Need clarity.",
        )
        dec_nonexec = evaluate_reanalysis_admission(
            non_exec_req, current_round=1, tool_context=tool_ctx, provider_budget=budget
        )
        assert "reanalysis_plan_not_executable" in dec_nonexec.denial_reasons

        # 6. Outstanding provider requests -> fatal OrchestrationIntegrityError!
        b_inflight = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=16))
        b_inflight.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
        with pytest.raises(OrchestrationIntegrityError) as exc_inf:
            evaluate_reanalysis_admission(
                valid_req, current_round=1, tool_context=tool_ctx, provider_budget=b_inflight
            )
        assert exc_inf.value.details["reason"] == "outstanding_provider_requests"

        # Verify pre-stage gate on run_verification_analyst_stage fails before CrewAI import!
        llm_cfg = LLMConfig.from_mapping(
            {
                "provider": "gemini",
                "model": "gemini-3.5-flash-lite",
                "api_key": "AIzaSy_DUMMY_VERIFIER_UNIT_123456",
            }
        )
        with pytest.raises(OrchestrationIntegrityError):
            run_verification_analyst_stage(
                q,
                plan,
                res_r1,
                tool_context=tool_ctx,
                provider_budget=b_inflight,
                llm_config=llm_cfg,
            )
        b_empty = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=1))
        b_empty.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
        b_empty.record_success()
        with pytest.raises(OrchestrationBudgetExceededError):
            run_verification_analyst_stage(
                q, plan, res_r1, tool_context=tool_ctx, provider_budget=b_empty, llm_config=llm_cfg
            )

        # Confirm ZERO tool admissions, ZERO new evidence, ZERO SDK calls during policy checks!
        assert tool_ctx.get_counters().admitted_attempts == pre_admitted
        assert tool_ctx.list_evidence_ids() == pre_ev_ids
        assert budget.get_counters().attempted_requests == pre_sdk

        # 7. Exhaust per-tool limit for filtered_descriptive_stats (limit=1) -> DENIED!
        r_st = execute_analytical_tool(
            tool_ctx, AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS, {"column": "revenue"}
        )
        assert r_st.status == "ok"
        dec_per_tool = evaluate_reanalysis_admission(
            valid_req, current_round=1, tool_context=tool_ctx, provider_budget=budget
        )
        assert "insufficient_per_tool_budget" in dec_per_tool.denial_reasons

        # 8. Deterministic duplicate-call exhaustion (count_rows called 2x == max_identical_calls)!
        r_c2 = execute_analytical_tool(tool_ctx, AnalyticalToolName.COUNT_ROWS, {})
        assert r_c2.status == "ok"
        count_plan = validate_investigation_plan(
            CandidateInvestigationPlan(
                plan_status=PlanDecision.EXECUTABLE,
                objective="Recount rows.",
                steps=[
                    PlanStep(
                        step_id="re_cnt",
                        purpose="Count rows again.",
                        operation=PlannedOperationCategory.COUNT_ROWS,
                        required_columns=[],
                        expected_output_type=ExpectedStepOutputType.SCALAR_VALUE,
                    )
                ],
            ),
            context=bounded,
        )
        dup_req = ValidatedReAnalysisRequest(
            validated_plan=count_plan,
            permitted_tools=(AnalyticalToolName.COUNT_ROWS,),
            additional_checks=("Recount.",),
            reason="Test duplicate admission.",
        )
        dec_dup = evaluate_reanalysis_admission(
            dup_req, current_round=1, tool_context=tool_ctx, provider_budget=budget
        )
        assert "duplicate_call_limit_exhausted" in dec_dup.denial_reasons

        # 9. Insufficient remaining wall-clock (<5s) and expired cooperative time budget!
        now[0] = 67.0  # elapsed = 57.0s -> remaining = 3.0s < 5.0s
        dec_low_time = evaluate_reanalysis_admission(
            valid_req, current_round=1, tool_context=tool_ctx, provider_budget=budget
        )
        assert "insufficient_remaining_wall_clock" in dec_low_time.denial_reasons

        now[0] = 75.0  # elapsed = 65.0s > 60.0s -> expired!
        dec_exp_time = evaluate_reanalysis_admission(
            valid_req, current_round=1, tool_context=tool_ctx, provider_budget=budget
        )
        assert "cooperative_time_budget_expired" in dec_exp_time.denial_reasons

        # 10. Exhausted total tool budget -> DENIED!
        now[0] = 15.0  # reset clock within budget
        for _ in range(2):
            execute_analytical_tool(tool_ctx, AnalyticalToolName.INSPECT_SCHEMA, {})
        dec_total = evaluate_reanalysis_admission(
            valid_req, current_round=1, tool_context=tool_ctx, provider_budget=budget
        )
        assert "insufficient_total_tool_budget" in dec_total.denial_reasons
        assert "insufficient_evidence_store_capacity" in dec_total.denial_reasons

        # Caller ownership preserved & zero framework imports!
        assert tool_ctx.is_released is False
        assert session.is_closed is False
        assert "crewai" not in sys.modules
        assert "google.genai" not in sys.modules
    finally:
        tool_ctx.release()
        session.close()


# ---------------------------------------------------------------------------
# Phase 3.4 Focused Acceptance Regressions (Items 1–6)
# ---------------------------------------------------------------------------


def test_provider_capacity_boundaries_0_to_5_and_config_min_floor() -> None:
    """Item 1: Enforce min_provider_requests_for_reanalysis >= 4 and test capacities 0..5."""
    for bad_min in (0, 1, 2, 3, 17, True):
        with pytest.raises(ValidationError):
            VerifierStageConfig(min_provider_requests_for_reanalysis=bad_min)  # type: ignore[arg-type]

    forged_cfg = VerifierStageConfig().model_copy(
        update={"min_provider_requests_for_reanalysis": 2}
    )
    with pytest.raises(OrchestrationInputError):
        revalidate_verifier_stage_config(forged_cfg)

    session, tool_ctx = _open_ctx()
    try:
        _, bounded = _make_plan(tool_ctx)
        stats_plan = validate_investigation_plan(
            CandidateInvestigationPlan(
                plan_status=PlanDecision.EXECUTABLE,
                objective="Compute quantity stats.",
                steps=[
                    PlanStep(
                        step_id="re_qty",
                        purpose="Quantity stats.",
                        operation=PlannedOperationCategory.FILTERED_DESCRIPTIVE_STATS,
                        required_columns=["quantity"],
                        expected_output_type=ExpectedStepOutputType.DISTRIBUTION,
                    )
                ],
            ),
            context=bounded,
        )
        req = ValidatedReAnalysisRequest(
            validated_plan=stats_plan,
            permitted_tools=derive_stage_permitted_tools(stats_plan),
            additional_checks=("Inspect quantity distribution.",),
            reason="Quantity stats needed.",
        )

        # Test exact remaining capacities 0, 1, 2, 3 (DENIED) and 4, 5 (ADMITTED).
        for remaining in (0, 1, 2, 3, 4, 5):
            budget = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=10))
            for _ in range(10 - remaining):
                budget.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
                budget.record_success()
            assert budget.remaining_requests == remaining
            decision = evaluate_reanalysis_admission(
                req, current_round=1, tool_context=tool_ctx, provider_budget=budget
            )
            if remaining < 4:
                assert decision.status is ReAnalysisAdmissionStatus.DENIED
                assert decision.admitted is False
                assert "insufficient_provider_budget" in decision.denial_reasons
            else:
                assert decision.status is ReAnalysisAdmissionStatus.ADMITTED
                assert decision.admitted is True
                assert decision.admitted_plan == stats_plan
    finally:
        tool_ctx.release()
        session.close()


def test_assessment_decision_consistency_matrix_and_omitted_findings() -> None:
    """Item 2: Verify all 8 decision cases and confirm omitted findings are never accepted."""
    session, tool_ctx = _open_ctx()
    try:
        plan, _ = _make_plan(tool_ctx)
        budget = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=16))
        q = "What is the total order count and top revenue region?"
        res_r1 = _build_real_analyst_result(
            tool_ctx,
            budget,
            question=q,
            round_number=1,
            unanswered_aspects=("Quantity breakdown not checked.",),
        )
        handoff = revalidate_analyst_handoff(q, plan, res_r1, tool_context=tool_ctx)
        re_req = ReAnalysisRequest(
            objective="Compute quantity stats.",
            proposed_steps=[
                PlanStep(
                    step_id="re_qty",
                    purpose="Quantity stats.",
                    operation=PlannedOperationCategory.FILTERED_DESCRIPTIVE_STATS,
                    required_columns=["quantity"],
                    expected_output_type=ExpectedStepOutputType.DISTRIBUTION,
                )
            ],
            target_step_ids=["step_agg"],
            additional_checks=["Inspect quantity."],
            reason="Quantity missing.",
        )

        # Case 2 & 3: ACCEPT with zero accepted refs OR all findings excluded -> rejected!
        with pytest.raises(ValidationError):
            CandidateVerificationAssessment(
                decision=VerificationDecision.ACCEPT,
                accepted_finding_refs=[],
                excluded_findings=[
                    ExcludedFindingEntry(
                        finding_ref=FindingRef(round_number=1, finding_id="F1"),
                        reason="Excluded.",
                    ),
                    ExcludedFindingEntry(
                        finding_ref=FindingRef(round_number=1, finding_id="F2"),
                        reason="Excluded.",
                    ),
                ],
                relevance_assessment="ok",
                methodology_assessment="ok",
                completeness_assessment="ok",
                causal_overclaim_detected=False,
            )

        # Case 5: REQUEST_REANALYSIS with zero accepted findings & valid intent -> ADMITTED!
        cand_re_zero = CandidateVerificationAssessment(
            decision=VerificationDecision.REQUEST_REANALYSIS,
            accepted_finding_refs=[],
            excluded_findings=[],
            relevance_assessment="Existing findings insufficient.",
            methodology_assessment="Need quantity stats.",
            completeness_assessment="Incomplete.",
            causal_overclaim_detected=False,
            reanalysis_request=re_req,
        )
        val_re_zero = validate_verification_assessment(
            cand_re_zero, handoff=handoff, tool_context=tool_ctx, provider_budget=budget
        )
        assert val_re_zero.effective_decision is VerificationDecision.REQUEST_REANALYSIS
        assert val_re_zero.admission_decision.admitted is True

        # Case 7: Denied re-analysis without accepted findings -> INSUFFICIENT_EVIDENCE!
        tiny_budget = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=3))
        val_denied_zero = validate_verification_assessment(
            cand_re_zero, handoff=handoff, tool_context=tool_ctx, provider_budget=tiny_budget
        )
        assert val_denied_zero.candidate_decision is VerificationDecision.REQUEST_REANALYSIS
        assert val_denied_zero.effective_decision is VerificationDecision.INSUFFICIENT_EVIDENCE
        assert val_denied_zero.admission_decision.status is ReAnalysisAdmissionStatus.DENIED

        # Case 8: INSUFFICIENT_EVIDENCE preserving valid partial finding (F2 omitted -> NOT
        # silently accepted!).
        cand_insuff_partial = CandidateVerificationAssessment(
            decision=VerificationDecision.INSUFFICIENT_EVIDENCE,
            accepted_finding_refs=[FindingRef(round_number=1, finding_id="F1")],
            excluded_findings=[],
            relevance_assessment="Count is useful partial context.",
            methodology_assessment="Sound.",
            completeness_assessment="Main question remains unanswered.",
            causal_overclaim_detected=False,
            identified_gaps=["Missing quantity analysis."],
        )
        val_insuff = validate_verification_assessment(
            cand_insuff_partial, handoff=handoff, tool_context=tool_ctx, provider_budget=budget
        )
        assert val_insuff.effective_decision is VerificationDecision.INSUFFICIENT_EVIDENCE
        assert tuple(r.as_tuple() for r in val_insuff.accepted_finding_refs) == ((1, "F1"),)
        assert (1, "F2") not in {r.as_tuple() for r in val_insuff.accepted_finding_refs}
    finally:
        tool_ctx.release()
        session.close()


def test_public_policy_trust_boundaries_defeat_forged_handoff_and_reanalysis_request() -> None:
    """Item 3: Public admission & assessment validation reject forged/bypassed policy objects."""
    session, tool_ctx = _open_ctx()
    try:
        plan, bounded = _make_plan(tool_ctx)
        budget = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=16))
        q = "What is the total order count and top revenue region?"
        res_r1 = _build_real_analyst_result(tool_ctx, budget, question=q, round_number=1)
        handoff = revalidate_analyst_handoff(q, plan, res_r1, tool_context=tool_ctx)

        stats_plan = validate_investigation_plan(
            CandidateInvestigationPlan(
                plan_status=PlanDecision.EXECUTABLE,
                objective="Stats.",
                steps=[
                    PlanStep(
                        step_id="re_qty",
                        purpose="Quantity stats.",
                        operation=PlannedOperationCategory.FILTERED_DESCRIPTIVE_STATS,
                        required_columns=["quantity"],
                        expected_output_type=ExpectedStepOutputType.DISTRIBUTION,
                    )
                ],
            ),
            context=bounded,
        )

        # 1. Forged ValidatedReAnalysisRequest with mismatched/inflated permitted_tools -> fail!
        inflated_req = ValidatedReAnalysisRequest(
            validated_plan=stats_plan,
            permitted_tools=(
                AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS,
                AnalyticalToolName.EXECUTE_VALIDATED_SQL,
            ),
            additional_checks=("Stats.",),
            reason="Inflated permissions.",
        )
        with pytest.raises(OrchestrationIntegrityError) as exc_perm:
            evaluate_reanalysis_admission(
                inflated_req, current_round=1, tool_context=tool_ctx, provider_budget=budget
            )
        assert exc_perm.value.details["reason"] == "mismatched_reanalysis_permissions"

        # 2. Forged ValidatedReAnalysisRequest with wrong-dataset plan -> OrchestrationPlanningError
        wrong_ds_plan = stats_plan.model_copy(update={"dataset_fingerprint": "0" * 64})
        wrong_ds_req = ValidatedReAnalysisRequest(
            validated_plan=wrong_ds_plan,
            permitted_tools=derive_stage_permitted_tools(stats_plan),
            additional_checks=("Stats.",),
            reason="Wrong dataset.",
        )
        with pytest.raises(OrchestrationPlanningError):
            evaluate_reanalysis_admission(
                wrong_ds_req, current_round=1, tool_context=tool_ctx, provider_budget=budget
            )

        # 3. model_construct bypass on ValidatedReAnalysisRequest -> OrchestrationIntegrityError!
        bypass_req = ValidatedReAnalysisRequest.model_construct(
            validated_plan=stats_plan,
            permitted_tools=[AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS],  # list not tuple!
            target_step_ids=(),
            additional_checks=("Stats.",),
            reason="Bypass.",
        )
        with pytest.raises(OrchestrationIntegrityError) as exc_byp:
            evaluate_reanalysis_admission(
                bypass_req, current_round=1, tool_context=tool_ctx, provider_budget=budget
            )
        assert exc_byp.value.details["reason"] == "corrupt_reanalysis_request"

        # 4. Direct forged RevalidatedAnalystHandoff with altered finding -> rejected by BOTH
        #    validate_verification_assessment() AND build_bounded_verification_input()!
        f1 = handoff.verified_findings_by_ref[(1, "F1")]
        forged_f1 = f1.model_copy(
            update={"finding": f1.finding.model_copy(update={"verified_value": 999999})}
        )
        forged_handoff = RevalidatedAnalystHandoff(
            question_input=handoff.question_input,
            dataset_context=handoff.dataset_context,
            validated_plan=handoff.validated_plan,
            analyst_results=handoff.analyst_results,
            verified_findings_by_ref={
                (1, "F1"): forged_f1,
                (1, "F2"): handoff.verified_findings_by_ref[(1, "F2")],
            },
            authoritative_evidence_by_id=handoff.authoritative_evidence_by_id,
            current_round=1,
        )
        cand = CandidateVerificationAssessment(
            decision=VerificationDecision.ACCEPT,
            accepted_finding_refs=[FindingRef(round_number=1, finding_id="F1")],
            relevance_assessment="ok",
            methodology_assessment="ok",
            completeness_assessment="ok",
            causal_overclaim_detected=False,
        )
        with pytest.raises(OrchestrationIntegrityError):
            validate_verification_assessment(
                cand, handoff=forged_handoff, tool_context=tool_ctx, provider_budget=budget
            )
        with pytest.raises(OrchestrationIntegrityError):
            build_bounded_verification_input(forged_handoff)
    finally:
        tool_ctx.release()
        session.close()


def test_multi_round_plan_provenance_distinct_and_overlapping_steps() -> None:
    """Item 4: Original step_count plan (Rd 1) + distinct re_qty plan (Rd 2) & error cases."""
    session, tool_ctx = _open_ctx()
    try:
        bounded = build_bounded_dataset_context(
            tool_ctx.get_dataset_profile(),
            tool_ctx.get_dataset_schema(),
        )
        orig_plan = validate_investigation_plan(
            CandidateInvestigationPlan(
                plan_status=PlanDecision.EXECUTABLE,
                objective="Count orders.",
                steps=[
                    PlanStep(
                        step_id="step_count",
                        purpose="Count rows.",
                        operation=PlannedOperationCategory.COUNT_ROWS,
                        required_columns=[],
                        expected_output_type=ExpectedStepOutputType.SCALAR_VALUE,
                    )
                ],
            ),
            context=bounded,
        )
        re_plan = validate_investigation_plan(
            CandidateInvestigationPlan(
                plan_status=PlanDecision.EXECUTABLE,
                objective="Compute quantity distribution.",
                steps=[
                    PlanStep(
                        step_id="re_qty",
                        purpose="Quantity descriptive stats.",
                        operation=PlannedOperationCategory.FILTERED_DESCRIPTIVE_STATS,
                        required_columns=["quantity"],
                        expected_output_type=ExpectedStepOutputType.DISTRIBUTION,
                    )
                ],
            ),
            context=bounded,
        )
        budget = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=16))
        q = "Count rows and inspect quantity distribution."

        # Round 1 executes count_rows under orig_plan.
        r_cnt = execute_analytical_tool(tool_ctx, AnalyticalToolName.COUNT_ROWS, {})
        assert r_cnt.status == "ok" and r_cnt.evidence_id
        v1 = verify_candidate_analysis_claims(
            CandidateAnalysisOutput(
                answer_status="answered",
                candidate_claims=[
                    CandidateEvidenceClaim(
                        claim_type=ClaimType.SCALAR_VALUE,
                        label="Total rows",
                        evidence_id=r_cnt.evidence_id,
                        column="row_count",
                        row_index=0,
                        value_type=ClaimValueType.INT,
                        claimed_value=4,
                    )
                ],
                executed_step_ids=["step_count"],
                unverified_narrative="4 rows.",
            ),
            context=tool_ctx,
            round_number=1,
            valid_plan_step_ids=frozenset({"step_count"}),
        )
        res_r1 = DataAnalystStageResult(
            question=q,
            round_number=1,
            dataset_fingerprint=tool_ctx.dataset_fingerprint,
            dataset_profile_id=tool_ctx.dataset_profile_id,
            permitted_stage_tools=(
                AnalyticalToolName.INSPECT_SCHEMA,
                AnalyticalToolName.COUNT_ROWS,
            ),
            verification=v1,
            untrusted_executed_step_ids=("step_count",),
            unverified_narrative="4 rows.",
            metrics=AnalystStageMetrics(
                provider_counters=budget.get_counters(),
                provider_requests_used=0,
                tool_calls_admitted_delta=1,
                tool_calls_succeeded_delta=1,
                tool_calls_failed_delta=0,
                tool_calls_interrupted_delta=0,
                tool_calls_by_tool_delta=(("count_rows", 1),),
                cumulative_tool_calls_admitted=1,
                evidence_created_in_stage=(r_cnt.evidence_id,),
                evidence_created_count=1,
                cumulative_evidence_count=1,
                accepted_claim_count=1,
                rejected_claim_count=0,
                recoverable_tool_failures=0,
                elapsed_ms=2.0,
            ),
        )

        # Round 2 executes filtered_descriptive_stats under re_plan (step_id="re_qty").
        r_qty = execute_analytical_tool(
            tool_ctx, AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS, {"column": "quantity"}
        )
        assert r_qty.status == "ok" and r_qty.evidence_id
        v2 = verify_candidate_analysis_claims(
            CandidateAnalysisOutput(
                answer_status="answered",
                candidate_claims=[
                    CandidateEvidenceClaim(
                        claim_type=ClaimType.SCALAR_VALUE,
                        label="Max quantity",
                        evidence_id=r_qty.evidence_id,
                        column="max",
                        row_index=0,
                        value_type=ClaimValueType.INT,
                        claimed_value=5,
                    )
                ],
                executed_step_ids=["re_qty"],
                unverified_narrative="Max qty is 5.",
            ),
            context=tool_ctx,
            round_number=2,
            valid_plan_step_ids=frozenset({"re_qty"}),
        )
        res_r2 = DataAnalystStageResult(
            question=q,
            round_number=2,
            dataset_fingerprint=tool_ctx.dataset_fingerprint,
            dataset_profile_id=tool_ctx.dataset_profile_id,
            permitted_stage_tools=(
                AnalyticalToolName.INSPECT_SCHEMA,
                AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS,
            ),
            verification=v2,
            untrusted_executed_step_ids=("re_qty",),
            unverified_narrative="Max qty is 5.",
            metrics=AnalystStageMetrics(
                provider_counters=budget.get_counters(),
                provider_requests_used=0,
                tool_calls_admitted_delta=1,
                tool_calls_succeeded_delta=1,
                tool_calls_failed_delta=0,
                tool_calls_interrupted_delta=0,
                tool_calls_by_tool_delta=(("filtered_descriptive_stats", 1),),
                cumulative_tool_calls_admitted=2,
                evidence_created_in_stage=(r_qty.evidence_id,),
                evidence_created_count=1,
                cumulative_evidence_count=2,
                accepted_claim_count=1,
                rejected_claim_count=0,
                recoverable_tool_failures=0,
                elapsed_ms=2.0,
            ),
        )

        # 1. Valid multi-round handoff distinguishes both plans, tools, and per-round steps!
        handoff = revalidate_analyst_handoff(
            q, orig_plan, (res_r1, res_r2), tool_context=tool_ctx, reanalysis_plan=re_plan
        )
        assert handoff.reanalysis_plan == re_plan
        b_in = build_bounded_verification_input(handoff)
        assert b_in.validated_plan_summary.execution_order == ("step_count",)
        assert b_in.admitted_reanalysis_plan_summary is not None
        assert b_in.admitted_reanalysis_plan_summary.execution_order == ("re_qty",)
        assert len(b_in.round_summaries) == 2
        assert b_in.round_summaries[0].plan_role == "original_plan"
        assert b_in.round_summaries[0].untrusted_executed_step_ids == ("step_count",)
        assert b_in.round_summaries[1].plan_role == "reanalysis_plan"
        assert b_in.round_summaries[1].untrusted_executed_step_ids == ("re_qty",)
        assert b_in.round_summaries[1].permitted_stage_tools == (
            AnalyticalToolName.INSPECT_SCHEMA,
            AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS,
        )

        # 2. Unknown step_id in Round 2 (e.g. omitting reanalysis_plan so re_qty isn't in orig_plan)
        with pytest.raises(OrchestrationIntegrityError) as exc_step:
            revalidate_analyst_handoff(q, orig_plan, (res_r1, res_r2), tool_context=tool_ctx)
        assert exc_step.value.details["reason"] == "unknown_plan_step_id"

        # 3. Mismatched round-specific permitted_stage_tools (granting SQL to Round 2) -> rejected!
        bad_perm_r2 = res_r2.model_copy(
            update={
                "permitted_stage_tools": (
                    AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS,
                    AnalyticalToolName.EXECUTE_VALIDATED_SQL,
                )
            }
        )
        with pytest.raises(OrchestrationIntegrityError) as exc_rperm:
            revalidate_analyst_handoff(
                q, orig_plan, (res_r1, bad_perm_r2), tool_context=tool_ctx, reanalysis_plan=re_plan
            )
        assert exc_rperm.value.details["reason"] == "mismatched_round_permitted_tools"

        # 4. Dangling reanalysis_plan without Round 2 result -> rejected!
        with pytest.raises(OrchestrationInputError) as exc_dang:
            revalidate_analyst_handoff(
                q, orig_plan, res_r1, tool_context=tool_ctx, reanalysis_plan=re_plan
            )
        assert exc_dang.value.details["reason"] == "unexpected_reanalysis_plan"

        # 5. Overlapping step_id ("step_count") across Round 1 and Round 2 plans is supported
        #    unambiguously via per-round round_summaries without losing plan_role provenance!
        overlap_re_plan = validate_investigation_plan(
            CandidateInvestigationPlan(
                plan_status=PlanDecision.EXECUTABLE,
                objective="Compute quantity distribution using overlapping step_id.",
                steps=[
                    PlanStep(
                        step_id="step_count",
                        purpose="Quantity descriptive stats.",
                        operation=PlannedOperationCategory.FILTERED_DESCRIPTIVE_STATS,
                        required_columns=["quantity"],
                        expected_output_type=ExpectedStepOutputType.DISTRIBUTION,
                    )
                ],
            ),
            context=bounded,
        )
        overlap_r2 = res_r2.model_copy(update={"untrusted_executed_step_ids": ("step_count",)})
        overlap_handoff = revalidate_analyst_handoff(
            q,
            orig_plan,
            (res_r1, overlap_r2),
            tool_context=tool_ctx,
            reanalysis_plan=overlap_re_plan,
        )
        b_ov = build_bounded_verification_input(overlap_handoff)
        assert b_ov.round_summaries[0].plan_role == "original_plan"
        assert b_ov.round_summaries[0].untrusted_executed_step_ids == ("step_count",)
        assert b_ov.round_summaries[1].plan_role == "reanalysis_plan"
        assert b_ov.round_summaries[1].untrusted_executed_step_ids == ("step_count",)
        assert b_ov.round_summaries[1].permitted_stage_tools != (
            b_ov.round_summaries[0].permitted_stage_tools
        )
    finally:
        tool_ctx.release()
        session.close()


def test_mandatory_caveat_priority_overflow_and_filtered_count_rows_duplicate_admission() -> None:
    """Items 5 & 6: Mandatory caveats beat model prose, fail on overflow; filtered count_rows ok."""
    session, tool_ctx = _open_ctx(
        tool_config=ToolExecutionConfig(
            max_total_tool_calls=12,
            per_tool_limits=PerToolLimits(
                inspect_schema=2,
                count_rows=4,
                grouped_aggregation=6,
                filtered_descriptive_stats=6,
                pearson_correlation=4,
                execute_validated_sql=4,
            ),
            max_identical_calls=2,
        )
    )
    try:
        plan, bounded = _make_plan(tool_ctx)
        budget = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=16))
        q = "What is the total order count and top revenue region?"
        res_r1 = _build_real_analyst_result(
            tool_ctx,
            budget,
            question=q,
            round_number=1,
            include_invalid_claim=True,
            unanswered_aspects=("Quantity breakdown not computed.",),
        )
        handoff = revalidate_analyst_handoff(q, plan, res_r1, tool_context=tool_ctx)

        # Item 5a: Model supplies 20 model-generated limitations alongside mandatory causal,
        # partial-completeness, and re-analysis denial caveats -> ALL mandatory caveats survive!
        tiny_budget = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=3))
        cand_full_lims = CandidateVerificationAssessment(
            decision=VerificationDecision.REQUEST_REANALYSIS,
            accepted_finding_refs=[FindingRef(round_number=1, finding_id="F1")],
            relevance_assessment="Partial.",
            methodology_assessment="Correlational.",
            completeness_assessment="Incomplete.",
            causal_overclaim_detected=True,
            identified_gaps=["Quantity missing."],
            identified_limitations=[f"Model limitation #{i}" for i in range(1, 21)],
            reanalysis_request=ReAnalysisRequest(
                objective="Compute quantity stats.",
                proposed_steps=[
                    PlanStep(
                        step_id="re_qty",
                        purpose="Quantity stats.",
                        operation=PlannedOperationCategory.FILTERED_DESCRIPTIVE_STATS,
                        required_columns=["quantity"],
                        expected_output_type=ExpectedStepOutputType.DISTRIBUTION,
                    )
                ],
                target_step_ids=["step_agg"],
                additional_checks=["Inspect quantity."],
                reason="Quantity missing.",
            ),
        )
        val_merged = validate_verification_assessment(
            cand_full_lims, handoff=handoff, tool_context=tool_ctx, provider_budget=tiny_budget
        )
        assert len(val_merged.identified_limitations) == 20
        assert any("Re-analysis denied:" in m for m in val_merged.identified_limitations)
        assert any("does not establish causation" in m for m in val_merged.identified_limitations)
        assert any("partial factual support" in m for m in val_merged.identified_limitations)
        assert any(
            "failed deterministic verification" in m for m in val_merged.identified_limitations
        )

        # Item 5b: Mandatory deterministic limitations exceeding 20 fail closed instead of dropping!
        over_lims = tuple(f"Mandatory handoff caveat #{i}" for i in range(1, 21))
        over_ver = res_r1.verification.model_copy(update={"deterministic_limitations": over_lims})
        over_res = res_r1.model_copy(update={"verification": over_ver})
        over_handoff = revalidate_analyst_handoff(q, plan, over_res, tool_context=tool_ctx)
        with pytest.raises(OrchestrationIntegrityError) as exc_ovf:
            validate_verification_assessment(
                cand_full_lims,
                handoff=over_handoff,
                tool_context=tool_ctx,
                provider_budget=tiny_budget,
            )
        assert exc_ovf.value.details["reason"] == "mandatory_limitations_capacity_exceeded"

        # Item 6: Exhaust unfiltered count_rows({}) (max_identical_calls=2), then verify:
        # (a) parameterless count_rows IS denied (duplicate_call_limit_exhausted);
        # (b) filtered count_rows (filter_columns=['region']) is NOT falsely denied!
        r_c2 = execute_analytical_tool(tool_ctx, AnalyticalToolName.COUNT_ROWS, {})
        assert r_c2.status == "ok"

        unfiltered_plan = validate_investigation_plan(
            CandidateInvestigationPlan(
                plan_status=PlanDecision.EXECUTABLE,
                objective="Count all rows.",
                steps=[
                    PlanStep(
                        step_id="re_cnt_all",
                        purpose="Count all rows.",
                        operation=PlannedOperationCategory.COUNT_ROWS,
                        required_columns=[],
                        expected_output_type=ExpectedStepOutputType.SCALAR_VALUE,
                    )
                ],
            ),
            context=bounded,
        )
        dec_unfilt = evaluate_reanalysis_admission(
            ValidatedReAnalysisRequest(
                validated_plan=unfiltered_plan,
                permitted_tools=derive_stage_permitted_tools(unfiltered_plan),
                additional_checks=("Recount.",),
                reason="Test unfiltered duplicate.",
            ),
            current_round=1,
            tool_context=tool_ctx,
            provider_budget=budget,
        )
        assert "duplicate_call_limit_exhausted" in dec_unfilt.denial_reasons

        filtered_plan = validate_investigation_plan(
            CandidateInvestigationPlan(
                plan_status=PlanDecision.EXECUTABLE,
                objective="Count rows for East region.",
                steps=[
                    PlanStep(
                        step_id="re_cnt_east",
                        purpose="Count rows filtered by region.",
                        operation=PlannedOperationCategory.COUNT_ROWS,
                        required_columns=[],
                        filter_columns=["region"],
                        expected_output_type=ExpectedStepOutputType.SCALAR_VALUE,
                    )
                ],
            ),
            context=bounded,
        )
        dec_filt = evaluate_reanalysis_admission(
            ValidatedReAnalysisRequest(
                validated_plan=filtered_plan,
                permitted_tools=derive_stage_permitted_tools(filtered_plan),
                additional_checks=("Count East orders.",),
                reason="Filtered count needed.",
            ),
            current_round=1,
            tool_context=tool_ctx,
            provider_budget=budget,
        )
        assert dec_filt.status is ReAnalysisAdmissionStatus.ADMITTED
        assert dec_filt.admitted is True
        assert "duplicate_call_limit_exhausted" not in dec_filt.denial_reasons
    finally:
        tool_ctx.release()
        session.close()
