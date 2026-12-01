"""Deterministic offline unit tests for Phase 3.3 validated-plan handoff revalidation,
least-privilege tool derivation, context ownership, and claim-level verification
(zero CrewAI or google-genai imports).

Covers Section 15 A–E:
- A. Validated-plan handoff (executable, non-executable, forged nested fields, wrong resolved
     tool mapping, altered execution order, dataset/profile mismatches, disabled ops, bypasses,
     least-privilege stage tool derivation).
- B. Context & ownership (active, released, closed session, pre-CrewAI validation without
     closing/releasing caller-owned resources, defensive snapshots).
- C. Claim-level verification (all correct, mixed correct/incorrect, all incorrect ->
     downgraded effective_answer_status, wrong value, unknown/cross-investigation ID,
     cross-dataset store mismatch -> fatal OrchestrationIntegrityError, ambiguous rows/columns,
     exact int/decimal/null/bool/temporal/non-finite, clipped preview vs. authoritative truth,
     truncated/tied/LIMIT-1 rankings, corrupt authoritative evidence -> fatal integrity error).
- D. Phase 2 regression (fail-closed verify_candidate_output still rejects mixed invalid claims).
- E. Accounting & boundary checks (AnalystStageMetrics conservation, nonzero pre-stage
     in_flight_requests rejected pre-CrewAI, zero framework imports).
"""

from __future__ import annotations

import io
import sys
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from datasense.analytics import AnalyticalSession
from datasense.analytics.models import EvidenceRecord, QueryResult
from datasense.llm import (
    LLMConfig,
    ProviderRequestBudget,
    ProviderRequestBudgetConfig,
    ProviderRequestKind,
)
from datasense.orchestration import (
    DEFAULT_FLOAT_ABS_TOLERANCE,
    DEFAULT_FLOAT_REL_TOLERANCE,
    AnalystStageConfig,
    AnalystStageMetrics,
    CandidateAnalysisOutput,
    CandidateEvidenceClaim,
    CandidateInvestigationOutput,
    CandidateInvestigationPlan,
    ClaimType,
    ClaimValueType,
    DeterministicVerificationResult,
    ExpectedStepOutputType,
    IndexedVerifiedFinding,
    InvestigationConfig,
    OrchestrationBudgetExceededError,
    OrchestrationInputError,
    OrchestrationIntegrityError,
    OrchestrationOutputError,
    OrchestrationPlanningError,
    OrchestrationStateError,
    OrchestrationVerificationError,
    PlanDecision,
    PlannedOperationCategory,
    PlannerConfig,
    PlanStep,
    ValidatedInvestigationPlan,
    ValidatedPlanStep,
    build_bounded_dataset_context,
    derive_stage_permitted_tools,
    revalidate_analyst_stage_config,
    revalidate_candidate_analysis_output,
    revalidate_validated_plan,
    run_data_analyst_stage,
    validate_investigation_plan,
    verify_candidate_analysis_claims,
    verify_candidate_output,
)
from datasense.tools import (
    AnalyticalToolContext,
    AnalyticalToolName,
    ToolExecutionConfig,
    execute_analytical_tool,
)

_SYNTHETIC_CSV = (
    "order_id,region,revenue,quantity,is_vip,order_date,order_ts,big_metric,notes\n"
    "ORD-1,North,100.50,2,true,2026-01-01,2026-01-01T10:00:00Z,9007199254740995,"
    + ("A" * 320)
    + "\n"
    "ORD-2,South,250.00,5,false,2026-01-02,2026-01-02T11:30:00Z,9007199254740997,short\n"
    "ORD-3,North,150.50,3,true,2026-01-03,2026-01-03T12:00:00Z,9007199254740999,\n"
    "ORD-4,East,400.00,4,false,2026-01-04,2026-01-04T13:15:00Z,9007199254741001,note4\n"
)


def _open_session_and_context(
    csv_text: str = _SYNTHETIC_CSV,
    *,
    tool_config: ToolExecutionConfig | None = None,
) -> tuple[AnalyticalSession, AnalyticalToolContext]:
    session = AnalyticalSession.from_csv(io.BytesIO(csv_text.encode("utf-8")))
    ctx = AnalyticalToolContext(session, config=tool_config)
    return session, ctx


def _make_valid_plan(
    tool_context: AnalyticalToolContext,
    *,
    include_sql: bool = False,
) -> tuple[ValidatedInvestigationPlan, object]:
    bounded = build_bounded_dataset_context(
        tool_context.get_dataset_profile(),
        tool_context.get_dataset_schema(),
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
                purpose="Run custom read-only SQL breakdown.",
                operation=PlannedOperationCategory.VALIDATED_SQL_QUERY,
                required_columns=["region", "revenue"],
                expected_output_type=ExpectedStepOutputType.TABULAR_CELL,
                depends_on=["step_agg"],
            )
        )
    candidate = CandidateInvestigationPlan(
        plan_status=PlanDecision.EXECUTABLE,
        objective="Count rows and find top revenue region.",
        steps=steps,
    )
    return validate_investigation_plan(candidate, context=bounded), bounded


# ---------------------------------------------------------------------------
# Section 15 A: Validated-plan handoff & least-privilege tool derivation
# ---------------------------------------------------------------------------


def test_validated_plan_revalidation_and_least_privilege_tool_derivation() -> None:
    session, tool_ctx = _open_session_and_context()
    try:
        plan, bounded = _make_valid_plan(tool_ctx, include_sql=False)

        # 1. Valid executable plan passes independent revalidation.
        revalidated = revalidate_validated_plan(plan, context=bounded)
        assert revalidated.execution_order == ("step_count", "step_agg")
        assert revalidated.dataset_fingerprint == bounded.dataset_fingerprint

        # 2. Least-privilege tool derivation narrows strictly to planned tools (+ optional schema).
        tools_with_schema = derive_stage_permitted_tools(
            revalidated,
            allow_supporting_inspect_schema=True,
        )
        assert tools_with_schema == (
            AnalyticalToolName.INSPECT_SCHEMA,
            AnalyticalToolName.COUNT_ROWS,
            AnalyticalToolName.GROUPED_AGGREGATION,
        )
        assert AnalyticalToolName.EXECUTE_VALIDATED_SQL not in tools_with_schema

        tools_strict = derive_stage_permitted_tools(
            revalidated,
            allow_supporting_inspect_schema=False,
        )
        assert tools_strict == (
            AnalyticalToolName.COUNT_ROWS,
            AnalyticalToolName.GROUPED_AGGREGATION,
        )

        # 3. Non-executable plans rejected when require_executable=True.
        clar_plan = validate_investigation_plan(
            CandidateInvestigationPlan(
                plan_status=PlanDecision.NEEDS_CLARIFICATION,
                objective="Clarify metric.",
                steps=[],
                clarification_request="Revenue or quantity?",
            ),
            context=bounded,
        )
        with pytest.raises(OrchestrationPlanningError) as exc_info:
            revalidate_validated_plan(clar_plan, context=bounded, require_executable=True)
        assert exc_info.value.details["reason"] == "non_executable_plan"

        # 4. Forged resolved tool_name mapping rejected (model_copy bypass).
        forged_step = plan.steps[0].model_copy(
            update={"tool_name": AnalyticalToolName.EXECUTE_VALIDATED_SQL}
        )
        forged_tool_plan = plan.model_copy(update={"steps": (forged_step, plan.steps[1])})
        with pytest.raises(OrchestrationPlanningError) as exc_info:
            revalidate_validated_plan(forged_tool_plan, context=bounded)
        assert exc_info.value.details["reason"] == "invalid_resolved_tool_mapping"

        # 5. Altered execution_order rejected without silent repair.
        altered_order_plan = plan.model_copy(update={"execution_order": ("step_agg", "step_count")})
        with pytest.raises(OrchestrationPlanningError) as exc_info:
            revalidate_validated_plan(altered_order_plan, context=bounded)
        assert exc_info.value.details["reason"] == "inconsistent_execution_order"

        # 6. Dataset fingerprint & profile ID mismatches rejected.
        bad_fp = plan.model_copy(update={"dataset_fingerprint": "0" * 64})
        with pytest.raises(OrchestrationPlanningError) as exc_info:
            revalidate_validated_plan(bad_fp, context=bounded)
        assert exc_info.value.details["reason"] == "plan_dataset_fingerprint_mismatch"

        bad_prof = plan.model_copy(update={"dataset_profile_id": "forged-profile-id"})
        with pytest.raises(OrchestrationPlanningError) as exc_info:
            revalidate_validated_plan(bad_prof, context=bounded)
        assert exc_info.value.details["reason"] == "plan_dataset_profile_mismatch"

        # 7. Disabled operation category rejected when current config disables SQL.
        sql_plan, _ = _make_valid_plan(tool_ctx, include_sql=True)
        no_sql_planner_cfg = PlannerConfig(
            enabled_tools=(
                AnalyticalToolName.INSPECT_SCHEMA,
                AnalyticalToolName.COUNT_ROWS,
                AnalyticalToolName.GROUPED_AGGREGATION,
                AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS,
                AnalyticalToolName.PEARSON_CORRELATION,
            )
        )
        with pytest.raises(OrchestrationPlanningError) as exc_info:
            revalidate_validated_plan(sql_plan, context=bounded, config=no_sql_planner_cfg)
        assert exc_info.value.details["reason"] == "operation_disabled"

        # 8. model_construct bypass & forged nested extra attribute rejected.
        forged_nested = ValidatedPlanStep.model_construct(
            step_id="step_count",
            purpose="Forged.",
            operation=PlannedOperationCategory.COUNT_ROWS,
            tool_name=AnalyticalToolName.COUNT_ROWS,
            required_columns=[],  # list instead of tuple!
            expected_output_type=ExpectedStepOutputType.SCALAR_VALUE,
            depends_on=(),
            filter_columns=(),
            notes=None,
        )
        forged_construct = ValidatedInvestigationPlan.model_construct(
            plan_status=PlanDecision.EXECUTABLE,
            objective="Forged.",
            steps=(forged_nested,),
            execution_order=("step_count",),
            limitations=(),
            clarification_request=None,
            unsupported_reason=None,
            dataset_fingerprint=bounded.dataset_fingerprint,
            dataset_profile_id=bounded.dataset_profile_id,
            enabled_tools=plan.enabled_tools,
            validation_notes=plan.validation_notes,
        )
        with pytest.raises(OrchestrationPlanningError):
            revalidate_validated_plan(forged_construct, context=bounded)

        # 9. AnalystStageConfig rejects fail_fast_on_context_overflow=False & bypasses.
        with pytest.raises(ValidationError):
            AnalystStageConfig(fail_fast_on_context_overflow=False)  # type: ignore[arg-type]
        forged_cfg = AnalystStageConfig().model_copy(
            update={"fail_fast_on_context_overflow": False}
        )
        with pytest.raises(OrchestrationInputError):
            revalidate_analyst_stage_config(forged_cfg)
    finally:
        tool_ctx.release()
        session.close()


# ---------------------------------------------------------------------------
# Section 15 B & E: Context ownership, pre-CrewAI checks, & accounting invariants
# ---------------------------------------------------------------------------


def test_context_ownership_pre_crewai_gates_and_metric_conservation() -> None:
    session, tool_ctx = _open_session_and_context()
    try:
        plan, _ = _make_valid_plan(tool_ctx)
        llm_cfg = LLMConfig.from_mapping(
            {
                "provider": "gemini",
                "model": "gemini-3.5-flash-lite",
                "api_key": "AIzaSy_DUMMY_UNIT_TEST_KEY_123456",
            }
        )

        # 1. Pre-stage nonzero in_flight_requests rejected BEFORE CrewAI import.
        b_inflight = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=16))
        b_inflight.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
        with pytest.raises(OrchestrationIntegrityError) as exc_info:
            run_data_analyst_stage(
                "Count rows.",
                plan,
                tool_context=tool_ctx,
                provider_budget=b_inflight,
                llm_config=llm_cfg,
            )
        assert exc_info.value.details["reason"] == "outstanding_provider_requests"
        assert "crewai" not in sys.modules
        assert tool_ctx.is_released is False
        assert session.is_closed is False

        # 2. Pre-exhausted budget rejected BEFORE CrewAI import without releasing context.
        b_empty = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=1))
        b_empty.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
        b_empty.record_success()
        with pytest.raises(OrchestrationBudgetExceededError):
            run_data_analyst_stage(
                "Count rows.",
                plan,
                tool_context=tool_ctx,
                provider_budget=b_empty,
                llm_config=llm_cfg,
            )
        assert "crewai" not in sys.modules
        assert tool_ctx.is_released is False
        assert session.is_closed is False

        # 3. Released context rejected BEFORE CrewAI import; session stays open.
        tool_ctx.release()
        b_ok = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=16))
        with pytest.raises(OrchestrationStateError) as exc_info:
            run_data_analyst_stage(
                "Count rows.",
                plan,
                tool_context=tool_ctx,
                provider_budget=b_ok,
                llm_config=llm_cfg,
            )
        assert exc_info.value.details["reason"] == "context_released"
        assert session.is_closed is False
        assert "crewai" not in sys.modules

        # 4. Closed session rejected BEFORE CrewAI import.
        tool_ctx_2 = AnalyticalToolContext(session)
        session.close()
        with pytest.raises(OrchestrationStateError) as exc_info:
            run_data_analyst_stage(
                "Count rows.",
                plan,
                tool_context=tool_ctx_2,
                provider_budget=b_ok,
                llm_config=llm_cfg,
            )
        assert exc_info.value.details["reason"] == "session_closed"
        assert tool_ctx_2.is_released is False
        assert "crewai" not in sys.modules
        tool_ctx_2.release()

        # 5. AnalystStageMetrics enforces tool outcome conservation invariant.
        with pytest.raises(ValidationError):
            AnalystStageMetrics(
                provider_counters=b_ok.get_counters(),
                provider_requests_used=1,
                tool_calls_admitted_delta=3,
                tool_calls_succeeded_delta=1,
                tool_calls_failed_delta=1,
                tool_calls_interrupted_delta=0,  # 1+1+0 != 3!
                tool_calls_by_tool_delta=(("count_rows", 3),),
                cumulative_tool_calls_admitted=3,
                evidence_created_in_stage=(),
                evidence_created_count=0,
                cumulative_evidence_count=0,
                accepted_claim_count=0,
                rejected_claim_count=0,
                recoverable_tool_failures=0,
                elapsed_ms=10.0,
            )
    finally:
        tool_ctx.release()
        session.close()


# ---------------------------------------------------------------------------
# Section 15 C & D: Claim-level verification & Phase 2 fail-closed regression
# ---------------------------------------------------------------------------


def test_claim_level_verification_mixed_all_types_clipping_and_phase2_parity() -> None:
    session, tool_ctx = _open_session_and_context(
        tool_config=ToolExecutionConfig(max_llm_cell_chars=32)
    )
    try:
        # Execute real deterministic tools to populate authoritative EvidenceRecords.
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

        # Validated SQL returning bool, exact_int_string (>2^53), null, iso_date, iso_datetime,
        # and a 320-char string (clipped to 32 chars in LLM preview, unclipped in authoritative!).
        r_sql = execute_analytical_tool(
            tool_ctx,
            AnalyticalToolName.EXECUTE_VALIDATED_SQL,
            {
                "sql": (
                    "SELECT order_id, is_vip, order_date, order_ts, big_metric, notes "
                    "FROM dataset ORDER BY order_id ASC"
                )
            },
        )
        assert r_sql.status == "ok" and r_sql.evidence_id is not None
        # Confirm preview clipped notes while authoritative EvidenceRecord preserved full 320 'A's.
        assert "A" * 320 not in r_sql.serialized_json
        auth_sql = tool_ctx.get_evidence(r_sql.evidence_id)
        assert auth_sql is not None
        assert auth_sql.result.rows[0]["notes"] == "A" * 320

        # LIMIT 1 query (unverifiable ties for top_ranked_cell).
        r_lim1 = execute_analytical_tool(
            tool_ctx,
            AnalyticalToolName.EXECUTE_VALIDATED_SQL,
            {"sql": "SELECT region, revenue FROM dataset ORDER BY revenue DESC LIMIT 1"},
        )
        assert r_lim1.status == "ok" and r_lim1.evidence_id is not None

        # Build claims covering exact types + clipped preview vs authoritative truth.
        valid_claims = [
            CandidateEvidenceClaim(
                claim_type=ClaimType.SCALAR_VALUE,
                label="Total rows",
                evidence_id=r_count.evidence_id,
                column="row_count",
                row_index=0,
                value_type=ClaimValueType.INT,
                claimed_value=4,
            ),
            CandidateEvidenceClaim(
                claim_type=ClaimType.TOP_RANKED_CELL,
                label="Top region revenue",
                evidence_id=r_agg.evidence_id,
                column="total_revenue",
                row_index=0,
                row_key_column="region",
                row_key_value="East",
                rank_direction="desc",
                value_type=ClaimValueType.FLOAT,
                claimed_value=400.0,
            ),
            CandidateEvidenceClaim(
                claim_type=ClaimType.TABULAR_CELL,
                label="VIP flag row 0",
                evidence_id=r_sql.evidence_id,
                column="is_vip",
                row_index=0,
                row_key_column="order_id",
                row_key_value="ORD-1",
                value_type=ClaimValueType.BOOL,
                claimed_value=True,
            ),
            CandidateEvidenceClaim(
                claim_type=ClaimType.TABULAR_CELL,
                label="Big int row 0",
                evidence_id=r_sql.evidence_id,
                column="big_metric",
                row_index=0,
                row_key_column="order_id",
                row_key_value="ORD-1",
                value_type=ClaimValueType.EXACT_INT_STRING,
                claimed_value="9007199254740995",
            ),
            CandidateEvidenceClaim(
                claim_type=ClaimType.TABULAR_CELL,
                label="Null notes row 2",
                evidence_id=r_sql.evidence_id,
                column="notes",
                row_index=2,
                row_key_column="order_id",
                row_key_value="ORD-3",
                value_type=ClaimValueType.NULL,
                claimed_value=None,
            ),
            CandidateEvidenceClaim(
                claim_type=ClaimType.TABULAR_CELL,
                label="Order date row 0",
                evidence_id=r_sql.evidence_id,
                column="order_date",
                row_index=0,
                row_key_column="order_id",
                row_key_value="ORD-1",
                value_type=ClaimValueType.ISO_DATE,
                claimed_value="2026-01-01",
            ),
            CandidateEvidenceClaim(
                claim_type=ClaimType.TABULAR_CELL,
                label="Order ts row 0",
                evidence_id=r_sql.evidence_id,
                column="order_ts",
                row_index=0,
                row_key_column="order_id",
                row_key_value="ORD-1",
                value_type=ClaimValueType.ISO_DATETIME,
                claimed_value="2026-01-01T10:00:00+00:00",
            ),
            CandidateEvidenceClaim(
                claim_type=ClaimType.TABULAR_CELL,
                label="Full unclipped note row 0",
                evidence_id=r_sql.evidence_id,
                column="notes",
                row_index=0,
                row_key_column="order_id",
                row_key_value="ORD-1",
                value_type=ClaimValueType.STR,
                claimed_value="A" * 320,
            ),
        ]

        # 1. All claims correct -> all accepted with F1..F8.
        all_ok_out = CandidateAnalysisOutput(
            answer_status="answered",
            candidate_claims=valid_claims,
            executed_step_ids=["step_count", "step_agg"],
            unverified_narrative="All claims verified.",
        )
        res_all_ok = verify_candidate_analysis_claims(all_ok_out, context=tool_ctx)
        assert res_all_ok.accepted_claim_count == len(valid_claims)
        assert res_all_ok.rejected_claim_count == 0
        assert res_all_ok.all_claims_verified is True
        assert res_all_ok.effective_answer_status == "answered"
        assert tuple(f.finding_id for f in res_all_ok.verified_findings) == tuple(
            f"F{i}" for i in range(1, len(valid_claims) + 1)
        )
        # Defensive snapshot check: mutating returned evidence copy does not affect stored copy.
        ev_copy = res_all_ok.get_evidence(r_count.evidence_id)
        assert ev_copy is not None
        ev_copy.result.rows[0]["row_count"] = 999999
        ev_copy_2 = res_all_ok.get_evidence(r_count.evidence_id)
        assert ev_copy_2 is not None and ev_copy_2.result.rows[0]["row_count"] == 4

        # 2. Mixed valid + multiple invalid claims (wrong value, unknown ID, LIMIT 1 ranking,
        #    bool-vs-int mismatch, bad column, out-of-bounds row).
        invalid_claims = [
            CandidateEvidenceClaim(
                claim_type=ClaimType.SCALAR_VALUE,
                label="Wrong count",
                evidence_id=r_count.evidence_id,
                column="row_count",
                row_index=0,
                value_type=ClaimValueType.INT,
                claimed_value=999,
            ),
            CandidateEvidenceClaim(
                claim_type=ClaimType.SCALAR_VALUE,
                label="Cross-investigation unknown ID",
                evidence_id="ev-from-other-investigation",
                column="row_count",
                row_index=0,
                value_type=ClaimValueType.INT,
                claimed_value=4,
            ),
            CandidateEvidenceClaim(
                claim_type=ClaimType.TOP_RANKED_CELL,
                label="Limit 1 ranking",
                evidence_id=r_lim1.evidence_id,
                column="revenue",
                row_index=0,
                row_key_column="region",
                row_key_value="East",
                rank_direction="desc",
                value_type=ClaimValueType.FLOAT,
                claimed_value=400.0,
            ),
            CandidateEvidenceClaim(
                claim_type=ClaimType.TABULAR_CELL,
                label="Int claimed for bool column",
                evidence_id=r_sql.evidence_id,
                column="is_vip",
                row_index=0,
                value_type=ClaimValueType.INT,
                claimed_value=1,
            ),
            CandidateEvidenceClaim(
                claim_type=ClaimType.TABULAR_CELL,
                label="Unknown column",
                evidence_id=r_sql.evidence_id,
                column="no_such_col",
                row_index=0,
                value_type=ClaimValueType.INT,
                claimed_value=1,
            ),
            CandidateEvidenceClaim(
                claim_type=ClaimType.TABULAR_CELL,
                label="Bad row index",
                evidence_id=r_sql.evidence_id,
                column="order_id",
                row_index=99,
                value_type=ClaimValueType.STR,
                claimed_value="ORD-1",
            ),
        ]
        mixed_out = CandidateAnalysisOutput(
            answer_status="answered",
            candidate_claims=[valid_claims[0], *invalid_claims, valid_claims[1]],
            unverified_narrative="Mixed candidate claims.",
        )
        res_mixed = verify_candidate_analysis_claims(mixed_out, context=tool_ctx)
        assert res_mixed.accepted_claim_count == 2
        assert res_mixed.rejected_claim_count == 6
        assert res_mixed.total_claims_evaluated == 8
        assert res_mixed.all_claims_verified is False
        assert res_mixed.effective_answer_status == "answered"
        assert tuple(f.finding_id for f in res_mixed.verified_findings) == ("F1", "F2")
        assert tuple(f.claim_index for f in res_mixed.verified_findings) == (0, 7)
        assert [r.reason for r in res_mixed.rejected_claims] == [
            "claim_value_mismatch",
            "unknown_evidence_id",
            "unverifiable_top_rank_ties",
            "claim_value_mismatch",
            "unknown_evidence_column",
            "invalid_evidence_row_index",
        ]

        # 3. All claims invalid -> effective_answer_status MUST downgrade to insufficient_evidence!
        all_bad_out = CandidateAnalysisOutput(
            answer_status="answered",
            candidate_claims=[invalid_claims[0], invalid_claims[1]],
            unverified_narrative="All claims wrong.",
        )
        res_all_bad = verify_candidate_analysis_claims(all_bad_out, context=tool_ctx)
        assert res_all_bad.accepted_claim_count == 0
        assert res_all_bad.rejected_claim_count == 2
        assert res_all_bad.candidate_answer_status == "answered"
        assert res_all_bad.effective_answer_status == "insufficient_evidence"
        assert res_all_bad.evidence_records == ()

        # 4. Phase 2 fail-closed regression: verify_candidate_output MUST still raise on mixed!
        p2_mixed = CandidateInvestigationOutput(
            answer_status="answered",
            candidate_claims=[valid_claims[0], invalid_claims[0]],
            unverified_narrative="Mixed Phase 2 claims.",
        )
        with pytest.raises(OrchestrationVerificationError) as exc_info:
            verify_candidate_output(p2_mixed, context=tool_ctx)
        assert exc_info.value.details["reason"] == "claim_value_mismatch"

        # 5. Unknown plan step_id in executed_step_ids rejected cleanly as OutputError.
        bad_step_out = CandidateAnalysisOutput(
            answer_status="insufficient_evidence",
            candidate_claims=[],
            executed_step_ids=["invented_step"],
            unverified_narrative="No claims.",
        )
        with pytest.raises(OrchestrationOutputError) as exc_info:
            revalidate_candidate_analysis_output(
                bad_step_out,
                valid_plan_step_ids=frozenset({"step_count"}),
            )
        assert exc_info.value.details["reason"] == "unknown_plan_step_id"
    finally:
        tool_ctx.release()
        session.close()


def test_fatal_verification_integrity_errors_are_never_downgraded_to_rejected_claims() -> None:
    session, tool_ctx = _open_session_and_context()
    try:
        r_count = execute_analytical_tool(tool_ctx, AnalyticalToolName.COUNT_ROWS, {})
        assert r_count.status == "ok" and r_count.evidence_id is not None
        claim = CandidateEvidenceClaim(
            claim_type=ClaimType.SCALAR_VALUE,
            label="Total rows",
            evidence_id=r_count.evidence_id,
            column="row_count",
            row_index=0,
            value_type=ClaimValueType.INT,
            claimed_value=4,
        )
        out = CandidateAnalysisOutput(
            answer_status="answered",
            candidate_claims=[claim],
            unverified_narrative="Check integrity.",
        )

        # 1. Dataset identity mismatch in authoritative store -> fatal OrchestrationIntegrityError.
        orig = tool_ctx.get_evidence(r_count.evidence_id)
        assert orig is not None
        wrong_ds_ev = orig.model_copy(update={"dataset_fingerprint": "f" * 64})
        with patch.object(tool_ctx, "get_evidence", return_value=wrong_ds_ev):
            with pytest.raises(OrchestrationIntegrityError) as exc_info:
                verify_candidate_analysis_claims(out, context=tool_ctx)
            assert exc_info.value.details["reason"] == "evidence_dataset_mismatch"

        # 2. Corrupt authoritative EvidenceRecord (missing column key in row) -> fatal error.
        corrupt_result = QueryResult.model_construct(
            columns=orig.result.columns,
            rows=[{"wrong_key": 4}],
            returned_row_count=1,
            truncated=False,
            total_matching_row_count=1,
            serialized_bytes=16,
        )
        corrupt_ev = EvidenceRecord.model_construct(
            evidence_id=orig.evidence_id,
            dataset_profile_id=orig.dataset_profile_id,
            dataset_fingerprint=orig.dataset_fingerprint,
            operation_type=orig.operation_type,
            executed_query=orig.executed_query,
            parameters=orig.parameters,
            query_fingerprint=orig.query_fingerprint,
            result=corrupt_result,
            execution_ms=orig.execution_ms,
            policy=orig.policy,
            validation=orig.validation,
            warnings=orig.warnings,
            precision_limitations=orig.precision_limitations,
        )
        with patch.object(tool_ctx, "get_evidence", return_value=corrupt_ev):
            with pytest.raises(OrchestrationIntegrityError) as exc_info:
                verify_candidate_analysis_claims(out, context=tool_ctx)
            assert exc_info.value.details["reason"] == "corrupt_authoritative_evidence"

        # 3. Unexpected internal exception -> fatal OrchestrationIntegrityError.
        with patch.object(tool_ctx, "get_evidence", side_effect=RuntimeError("internal boom")):
            with pytest.raises(OrchestrationIntegrityError) as exc_info:
                verify_candidate_analysis_claims(out, context=tool_ctx)
            assert exc_info.value.details["reason"] == "verification_internal_error"
            assert "internal boom" not in str(exc_info.value)

        assert "crewai" not in sys.modules
        assert "google.genai" not in sys.modules
    finally:
        tool_ctx.release()
        session.close()


def test_numerical_tolerance_policy_round_identity_provisional_status_and_snapshot_integrity() -> (
    None
):
    """Focused acceptance regressions for Items 1, 2, 3, and 4 (zero CrewAI imports)."""
    # Item 1: Confirm exact Phase 2 default tolerance constants are reused without relaxation.
    default_cfg = AnalystStageConfig()
    assert default_cfg.float_abs_tolerance == DEFAULT_FLOAT_ABS_TOLERANCE == 1e-9
    assert default_cfg.float_rel_tolerance == DEFAULT_FLOAT_REL_TOLERANCE == 1e-6
    with pytest.raises(ValidationError):
        AnalystStageConfig(float_abs_tolerance=1e-2)  # exceeds MAX_FLOAT_ABS_TOLERANCE (1e-3)
    with pytest.raises(ValidationError):
        AnalystStageConfig(float_rel_tolerance=0.1)  # exceeds MAX_FLOAT_REL_TOLERANCE (1e-2)

    session, tool_ctx = _open_session_and_context()
    try:
        r_count = execute_analytical_tool(tool_ctx, AnalyticalToolName.COUNT_ROWS, {})
        assert r_count.status == "ok" and r_count.evidence_id is not None

        # Near-zero float (0.0) scalar evidence & exact >2^53 integer evidence via DuckDB.
        r_zero = execute_analytical_tool(
            tool_ctx,
            AnalyticalToolName.EXECUTE_VALIDATED_SQL,
            {"sql": "SELECT MIN(revenue - revenue) AS zero_float FROM dataset"},
        )
        assert r_zero.status == "ok" and r_zero.evidence_id is not None

        r_big = execute_analytical_tool(
            tool_ctx,
            AnalyticalToolName.EXECUTE_VALIDATED_SQL,
            {"sql": "SELECT order_id, big_metric FROM dataset ORDER BY order_id ASC"},
        )
        assert r_big.status == "ok" and r_big.evidence_id is not None

        # 5e-7 is rejected under approved default abs_tol=1e-9, accepted only under looser 1e-6.
        claim_near_zero_loose = CandidateEvidenceClaim(
            claim_type=ClaimType.SCALAR_VALUE,
            label="Near-zero float 5e-7",
            evidence_id=r_zero.evidence_id,
            column="zero_float",
            row_index=0,
            value_type=ClaimValueType.FLOAT,
            claimed_value=5e-7,
        )
        claim_near_zero_tight = CandidateEvidenceClaim(
            claim_type=ClaimType.SCALAR_VALUE,
            label="Near-zero float 5e-10",
            evidence_id=r_zero.evidence_id,
            column="zero_float",
            row_index=0,
            value_type=ClaimValueType.FLOAT,
            claimed_value=5e-10,
        )
        claim_exact_int_off = CandidateEvidenceClaim(
            claim_type=ClaimType.TABULAR_CELL,
            label="Exact big int off by 1",
            evidence_id=r_big.evidence_id,
            column="big_metric",
            row_index=0,
            row_key_column="order_id",
            row_key_value="ORD-1",
            value_type=ClaimValueType.EXACT_INT_STRING,
            claimed_value="9007199254740996",
        )

        # Phase 2 & Phase 3 default policy (1e-9 abs / 1e-6 rel): 5e-7 REJECTED in both.
        with pytest.raises(OrchestrationVerificationError) as p2_exc:
            verify_candidate_output(
                CandidateInvestigationOutput(
                    answer_status="answered",
                    candidate_claims=[claim_near_zero_loose],
                    unverified_narrative="Near zero.",
                ),
                context=tool_ctx,
            )
        assert p2_exc.value.details["reason"] == "claim_value_mismatch"

        p3_default_loose = verify_candidate_analysis_claims(
            CandidateAnalysisOutput(
                answer_status="answered",
                candidate_claims=[claim_near_zero_loose],
                unverified_narrative="Near zero.",
            ),
            context=tool_ctx,
        )
        assert p3_default_loose.accepted_claim_count == 0
        assert p3_default_loose.rejected_claims[0].reason == "claim_value_mismatch"
        assert p3_default_loose.effective_answer_status == "insufficient_evidence"

        # Under looser caller tolerance (1e-6 abs): 5e-7 ACCEPTED in both Phase 2 and Phase 3,
        # preserving authoritative value 0.0 (not 5e-7), while exact decimal remains rejected.
        p2_looser = verify_candidate_output(
            CandidateInvestigationOutput(
                answer_status="answered",
                candidate_claims=[claim_near_zero_loose],
                unverified_narrative="Near zero looser.",
            ),
            context=tool_ctx,
            config=InvestigationConfig(float_abs_tolerance=1e-6),
        )
        p3_looser = verify_candidate_analysis_claims(
            CandidateAnalysisOutput(
                answer_status="answered",
                candidate_claims=[claim_near_zero_loose, claim_exact_int_off],
                unverified_narrative="Near zero looser.",
            ),
            context=tool_ctx,
            float_abs_tolerance=1e-6,
        )
        assert p2_looser.verified_findings[0].verified_value == 0.0
        assert p3_looser.accepted_claim_count == 1
        assert p3_looser.verified_findings[0].finding.verified_value == 0.0
        assert "0" in p3_looser.verified_findings[0].finding.rendered_statement
        assert "5e-07" not in p3_looser.verified_findings[0].finding.rendered_statement
        assert p3_looser.rejected_claims[0].reason == "claim_value_mismatch"

        # Within default 1e-9 (5e-10): ACCEPTED in both Phase 2 and Phase 3 with exact parity.
        p2_tight = verify_candidate_output(
            CandidateInvestigationOutput(
                answer_status="answered",
                candidate_claims=[claim_near_zero_tight],
                unverified_narrative="Tight.",
            ),
            context=tool_ctx,
        )
        p3_tight = verify_candidate_analysis_claims(
            CandidateAnalysisOutput(
                answer_status="answered",
                candidate_claims=[claim_near_zero_tight],
                unverified_narrative="Tight.",
            ),
            context=tool_ctx,
        )
        assert p2_tight.verified_findings[0].verified_value == 0.0
        assert (
            p3_tight.verified_findings[0].finding.verified_value
            == p2_tight.verified_findings[0].verified_value
        )
        assert (
            p3_tight.verified_findings[0].finding.rendered_statement
            == p2_tight.verified_findings[0].rendered_statement
        )

        # Item 2: Overlapping round-local finding IDs ("F1", "F2") across Round 1 & Round 2
        # have distinct authoritative composite identities (round_number, finding_id).
        count_claim = CandidateEvidenceClaim(
            claim_type=ClaimType.SCALAR_VALUE,
            label="Total rows",
            evidence_id=r_count.evidence_id,
            column="row_count",
            row_index=0,
            value_type=ClaimValueType.INT,
            claimed_value=4,
        )
        two_claim_out = CandidateAnalysisOutput(
            answer_status="answered",
            candidate_claims=[count_claim, claim_near_zero_tight],
            unverified_narrative="Two claims.",
        )
        vr1 = verify_candidate_analysis_claims(two_claim_out, context=tool_ctx, round_number=1)
        vr2 = verify_candidate_analysis_claims(two_claim_out, context=tool_ctx, round_number=2)
        assert tuple(f.finding_id for f in vr1.verified_findings) == ("F1", "F2")
        assert tuple(f.finding_id for f in vr2.verified_findings) == ("F1", "F2")
        refs_r1 = {f.composite_finding_ref for f in vr1.verified_findings}
        refs_r2 = {f.composite_finding_ref for f in vr2.verified_findings}
        assert refs_r1 == {(1, "F1"), (1, "F2")}
        assert refs_r2 == {(2, "F1"), (2, "F2")}
        assert refs_r1.isdisjoint(refs_r2)

        # Mismatched finding round_number rejected by DeterministicVerificationResult invariant.
        wrong_round_finding = IndexedVerifiedFinding(
            round_number=2,
            finding_id="F1",
            claim_index=0,
            finding=vr1.verified_findings[0].finding,
        )
        with pytest.raises(ValidationError):
            DeterministicVerificationResult(
                round_number=1,
                dataset_fingerprint=vr1.dataset_fingerprint,
                dataset_profile_id=vr1.dataset_profile_id,
                candidate_answer_status="answered",
                effective_answer_status="answered",
                verified_findings=(wrong_round_finding,),
                rejected_claims=(),
                evidence_references=(vr1.evidence_references[0],),
                evidence_records=(vr1.evidence_records[0],),
                accepted_claim_count=1,
                rejected_claim_count=0,
                total_claims_evaluated=1,
                all_claims_verified=True,
            )

        # Item 3: Provisional status & completeness boundaries (zero claims & unanswered_aspects).
        for non_ans_status in ("insufficient_evidence", "unsupported"):
            vr_zero = verify_candidate_analysis_claims(
                CandidateAnalysisOutput(
                    answer_status=non_ans_status,
                    candidate_claims=[],
                    unverified_narrative="No claims.",
                ),
                context=tool_ctx,
            )
            assert vr_zero.candidate_answer_status == non_ans_status
            assert vr_zero.effective_answer_status == non_ans_status
            assert vr_zero.verified_findings == ()
            assert vr_zero.rejected_claims == ()
            assert vr_zero.all_claims_verified is False

        vr_unanswered = verify_candidate_analysis_claims(
            CandidateAnalysisOutput(
                answer_status="answered",
                candidate_claims=[count_claim],
                unanswered_aspects=["Regional trend over time was not analyzed."],
                unverified_narrative="Partial answer.",
            ),
            context=tool_ctx,
        )
        assert vr_unanswered.effective_answer_status == "answered"
        assert vr_unanswered.all_claims_verified is True
        assert any(
            "unanswered_aspects" in lim and "not full semantic completeness" in lim
            for lim in vr_unanswered.deterministic_limitations
        )

        # Item 4: Mismatched EvidenceRecord.evidence_id & non-finite values fail closed as
        # OrchestrationIntegrityError (in both Phase 2 and Phase 3), and detached snapshot
        # mutation never alters caller-owned AnalyticalToolContext.
        orig = tool_ctx.get_evidence(r_count.evidence_id)
        assert orig is not None
        swapped_id_ev = orig.model_copy(update={"evidence_id": "ev-swapped-id"})
        with patch.object(tool_ctx, "get_evidence", return_value=swapped_id_ev):
            with pytest.raises(OrchestrationIntegrityError) as p3_swap_exc:
                verify_candidate_analysis_claims(
                    CandidateAnalysisOutput(
                        answer_status="answered",
                        candidate_claims=[count_claim],
                        unverified_narrative="Swapped ID.",
                    ),
                    context=tool_ctx,
                )
            assert p3_swap_exc.value.details["reason"] == "corrupt_authoritative_evidence"
            with pytest.raises(OrchestrationIntegrityError) as p2_swap_exc:
                verify_candidate_output(
                    CandidateInvestigationOutput(
                        answer_status="answered",
                        candidate_claims=[count_claim],
                        unverified_narrative="Swapped ID.",
                    ),
                    context=tool_ctx,
                )
            assert p2_swap_exc.value.details["reason"] == "corrupt_authoritative_evidence"

        nan_result = QueryResult.model_construct(
            columns=orig.result.columns,
            rows=[{"row_count": float("nan")}],
            returned_row_count=1,
            truncated=False,
            total_matching_row_count=1,
            serialized_bytes=16,
        )
        nan_ev = EvidenceRecord.model_construct(
            evidence_id=orig.evidence_id,
            dataset_profile_id=orig.dataset_profile_id,
            dataset_fingerprint=orig.dataset_fingerprint,
            operation_type=orig.operation_type,
            executed_query=orig.executed_query,
            parameters=orig.parameters,
            query_fingerprint=orig.query_fingerprint,
            result=nan_result,
            execution_ms=orig.execution_ms,
            policy=orig.policy,
            validation=orig.validation,
            warnings=orig.warnings,
            precision_limitations=orig.precision_limitations,
        )
        with patch.object(tool_ctx, "get_evidence", return_value=nan_ev):
            with pytest.raises(OrchestrationIntegrityError) as nan_exc:
                verify_candidate_analysis_claims(
                    CandidateAnalysisOutput(
                        answer_status="answered",
                        candidate_claims=[count_claim],
                        unverified_narrative="NaN evidence.",
                    ),
                    context=tool_ctx,
                )
            assert nan_exc.value.details["reason"] == "corrupt_authoritative_evidence"

        # Detached snapshot isolation: direct mutation on vr1.evidence_records cannot mutate
        # AnalyticalToolContext; get_evidence() copy mutation isolates both.
        copy_via_getter = vr1.get_evidence(r_count.evidence_id)
        assert copy_via_getter is not None
        copy_via_getter.result.rows[0]["row_count"] = 123456
        assert vr1.evidence_records[0].result.rows[0]["row_count"] == 4
        vr1.evidence_records[0].result.rows[0]["row_count"] = -999
        fresh_ctx_ev = tool_ctx.get_evidence(r_count.evidence_id)
        assert fresh_ctx_ev is not None and fresh_ctx_ev.result.rows[0]["row_count"] == 4
    finally:
        tool_ctx.release()
        session.close()
