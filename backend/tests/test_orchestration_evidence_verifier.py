"""Deterministic unit tests for Phase 2.4.5 investigation models, verifier, and sanitization.

Zero CrewAI imports in this entire test module.
"""

from __future__ import annotations

import io
import sys
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from datasense.analytics import (
    AnalyticalSession,
)
from datasense.llm import LLMConfig, LLMConfigurationError, ProviderRequestBudgetConfig
from datasense.orchestration import (
    VERIFICATION_SCOPE_NOTICE,
    AnalyticalInvestigationFlowState,
    CandidateEvidenceClaim,
    CandidateInvestigationOutput,
    ClaimType,
    ClaimValueType,
    FlowFailureInfo,
    InvestigationConfig,
    InvestigationExecutionMetrics,
    InvestigationQuestionInput,
    InvestigationStatus,
    OrchestrationInputError,
    OrchestrationOutputError,
    OrchestrationStateError,
    OrchestrationVerificationError,
    RankingScope,
    SanitizedToolFailureSummary,
    revalidate_candidate_output,
    revalidate_investigation_config,
    revalidate_investigation_flow_state,
    revalidate_investigation_input,
    run_analytical_investigation,
    verify_candidate_output,
)
from datasense.orchestration.analytical_harness import _sanitize_tool_failure_record
from datasense.tools import (
    NATIVE_TOOL_CALLING_REQUIRED_CODE,
    AnalyticalToolContext,
    AnalyticalToolName,
    PerToolLimits,
    ToolExecutionConfig,
    execute_analytical_tool,
)

SALES_CSV = (
    "region,revenue,units,event_date,event_ts,active,big_count,note\n"
    "North,100.5,10,2025-01-05,2025-01-05T10:00:00Z,true,9007199254740993,"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ_UNCLIPPED_LONG_NOTE_PAYLOAD\n"
    "North,200.25,20,2025-01-06,2025-01-06T12:30:00Z,true,9007199254740994,short\n"
    "South,50.0,5,2025-01-07,2025-01-07T08:15:00Z,false,9007199254740995,south_note\n"
    "West,300.0,30,2025-01-08,2025-01-08T16:45:00Z,true,9007199254740996,west_note\n"
)


def _make_session(csv_text: str = SALES_CSV) -> AnalyticalSession:
    return AnalyticalSession.from_csv(io.BytesIO(csv_text.encode("utf-8")), source_name="sales.csv")


def _sample_metrics(*, native_verified: bool = True) -> InvestigationExecutionMetrics:
    from datasense.llm import ProviderRequestCounters

    return InvestigationExecutionMetrics(
        provider=ProviderRequestCounters(
            max_provider_requests=10,
            attempted_requests=2,
            succeeded_requests=2,
            failed_requests=0,
            interrupted_requests=0,
            blocked_requests=0,
            context_overflow_failures=0,
            sync_generate_content_attempts=2,
            sync_generate_content_stream_attempts=0,
            async_generate_content_attempts=0,
            async_generate_content_stream_attempts=0,
            sync_count_tokens_attempts=0,
            async_count_tokens_attempts=0,
        ),
        tool_calls_requested_by_model=2,
        tool_calls_rejected_pre_admission=0,
        tool_calls_admitted=2,
        tool_calls_succeeded=2,
        tool_calls_failed_admitted=0,
        tool_calls_interrupted=0,
        tool_calls_by_tool={name.value: 0 for name in AnalyticalToolName},
        evidence_records_retained=1,
        evidence_total_bytes=512,
        recoverable_tool_failures=0,
        native_tool_calling_verified=native_verified,
    )


def test_zero_crewai_imports_and_model_validation_and_transitions() -> None:
    assert "crewai" not in sys.modules

    # Schema generation is clean JSON Schema for Gemini structured output.
    schema = CandidateInvestigationOutput.model_json_schema()
    assert "properties" in schema
    assert "candidate_claims" in schema["properties"]

    # Question input validation & bypass rejection.
    q = revalidate_investigation_input("  What is total revenue by region?  ")
    assert q.question == "What is total revenue by region?"
    with pytest.raises(OrchestrationInputError):
        revalidate_investigation_input("   ")
    with pytest.raises(OrchestrationInputError):
        revalidate_investigation_input("bad\x00question")
    bypass_q = InvestigationQuestionInput.model_construct(question="")
    with pytest.raises(OrchestrationInputError):
        revalidate_investigation_input(bypass_q)

    # Config validation & bypass rejection.
    cfg = InvestigationConfig()
    assert cfg.provider_budget.max_provider_requests == 10
    assert cfg.fail_fast_on_context_overflow is True
    with pytest.raises(OrchestrationInputError):
        InvestigationConfig.from_mapping({"max_iter": True})
    with pytest.raises(OrchestrationInputError):
        InvestigationConfig.from_mapping({"enabled_tools": ["nonexistent_tool"]})
    bypass_cfg = InvestigationConfig.model_construct(
        provider_budget=ProviderRequestBudgetConfig(),
        tool_config=ToolExecutionConfig(),
        enabled_tools=None,
        max_iter=999,
        fail_fast_on_context_overflow=True,
        float_abs_tolerance=1e-9,
        float_rel_tolerance=1e-6,
    )
    with pytest.raises(OrchestrationInputError):
        revalidate_investigation_config(bypass_cfg)

    # Flow state atomic lifecycle transitions.
    pending = AnalyticalInvestigationFlowState(
        question="Total revenue?",
        dataset_fingerprint="fp-1",
        dataset_profile_id="prof-1",
    )
    assert pending.status is InvestigationStatus.PENDING
    assert pending.is_terminal is False
    with pytest.raises(OrchestrationStateError):
        pending.transition_to_verifying(metrics=_sample_metrics())

    running = pending.transition_to_running()
    assert running.status is InvestigationStatus.RUNNING
    assert running.id == pending.id

    verifying = running.transition_to_verifying(metrics=_sample_metrics())
    assert verifying.status is InvestigationStatus.VERIFYING

    failure = FlowFailureInfo(
        error_code="ORCHESTRATION_VERIFICATION_ERROR",
        error_type="OrchestrationVerificationError",
        message="Candidate analytical findings failed deterministic evidence verification.",
        reason="claim_value_mismatch",
    )
    failed = verifying.transition_to_failed(failure)
    assert failed.status is InvestigationStatus.FAILED
    assert failed.is_terminal is True
    with pytest.raises(OrchestrationStateError):
        failed.transition_to_failed(failure)

    # Defensive snapshot revalidation.
    snap = failed.to_snapshot()
    assert snap == failed
    assert snap is not failed

    bypass_state = AnalyticalInvestigationFlowState.model_construct(
        id="s1",
        question="q",
        dataset_fingerprint="fp",
        dataset_profile_id="p",
        status=InvestigationStatus.COMPLETED,
        outcome=None,
        failure=None,
        tool_failures=[],
        metrics=None,
    )
    with pytest.raises(OrchestrationStateError):
        revalidate_investigation_flow_state(bypass_state)

    assert "crewai" not in sys.modules


def test_candidate_claim_strict_typing_rejects_bool_int_coercion_and_non_finite() -> None:
    # bool MUST NOT coerce to int.
    with pytest.raises(ValidationError):
        CandidateEvidenceClaim(
            claim_type=ClaimType.SCALAR_VALUE,
            label="Row count",
            evidence_id="ev-1",
            column="row_count",
            value_type=ClaimValueType.INT,
            claimed_value=True,
        )

    # int 1 MUST NOT coerce to bool.
    with pytest.raises(ValidationError):
        CandidateEvidenceClaim(
            claim_type=ClaimType.SCALAR_VALUE,
            label="Active flag",
            evidence_id="ev-1",
            column="active",
            value_type=ClaimValueType.BOOL,
            claimed_value=1,
        )

    # Non-finite float rejected.
    with pytest.raises(ValidationError):
        CandidateEvidenceClaim(
            claim_type=ClaimType.SCALAR_VALUE,
            label="Bad float",
            evidence_id="ev-1",
            column="mean",
            value_type=ClaimValueType.FLOAT,
            claimed_value=float("nan"),
        )

    # "answered" with empty candidate_claims rejected.
    with pytest.raises(ValidationError):
        CandidateInvestigationOutput(
            answer_status="answered",
            candidate_claims=[],
            unverified_narrative="Trust me, total is 650.75.",
        )

    # Bypass-constructed candidate output rejected by revalidate_candidate_output.
    bypass = CandidateInvestigationOutput.model_construct(
        answer_status="answered",
        candidate_claims=[],
        unverified_narrative="Bypassed",
        limitations=[],
    )
    with pytest.raises(OrchestrationOutputError):
        revalidate_candidate_output(bypass)


def test_verify_scalar_tabular_top_ranked_and_typed_values_against_authoritative_evidence() -> None:
    with _make_session() as session:
        # Tight max_llm_cell_chars=16 clips preview strings; EvidenceRecord stays unclipped.
        tool_cfg = ToolExecutionConfig(max_llm_cell_chars=16)
        ctx = AnalyticalToolContext(session, config=tool_cfg)
        try:
            count_res = execute_analytical_tool(ctx, AnalyticalToolName.COUNT_ROWS, {})
            assert count_res.status == "ok" and count_res.evidence_id

            group_res = execute_analytical_tool(
                ctx,
                AnalyticalToolName.GROUPED_AGGREGATION,
                {
                    "group_by": ["region"],
                    "aggregations": [{"op": "sum", "column": "revenue", "alias": "total_rev"}],
                    "order_by": [{"column": "total_rev", "direction": "desc"}],
                },
            )
            assert group_res.status == "ok" and group_res.evidence_id

            sql_res = execute_analytical_tool(
                ctx,
                AnalyticalToolName.EXECUTE_VALIDATED_SQL,
                {
                    "sql": (
                        "SELECT region, revenue, event_date, event_ts, active, big_count, note "
                        "FROM dataset WHERE region = 'North' ORDER BY revenue ASC"
                    )
                },
            )
            assert sql_res.status == "ok" and sql_res.evidence_id
            # Confirm the model-visible preview clipped the long note!
            assert (
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ_UNCLIPPED_LONG_NOTE_PAYLOAD"
                not in sql_res.serialized_json
            )

            ev_sql = ctx.get_evidence(sql_res.evidence_id)
            assert ev_sql is not None
            ev_group = ctx.get_evidence(group_res.evidence_id)
            assert ev_group is not None

            # North total_rev (300.75) is top-ranked DESC (North=300.75 > West=300.0 > South=50.0).
            candidate = CandidateInvestigationOutput(
                answer_status="answered",
                candidate_claims=[
                    CandidateEvidenceClaim(
                        claim_type=ClaimType.SCALAR_VALUE,
                        label="Total row count",
                        evidence_id=count_res.evidence_id,
                        column="row_count",
                        value_type=ClaimValueType.INT,
                        claimed_value=4,
                    ),
                    CandidateEvidenceClaim(
                        claim_type=ClaimType.TOP_RANKED_CELL,
                        label="Highest revenue region",
                        evidence_id=group_res.evidence_id,
                        column="total_rev",
                        row_index=0,
                        row_key_column="region",
                        row_key_value="North",
                        rank_direction="desc",
                        value_type=ClaimValueType.FLOAT,
                        claimed_value=300.75,
                    ),
                    CandidateEvidenceClaim(
                        claim_type=ClaimType.TABULAR_CELL,
                        label="South total revenue",
                        evidence_id=group_res.evidence_id,
                        column="total_rev",
                        row_index=2,
                        row_key_column="region",
                        row_key_value="South",
                        value_type=ClaimValueType.FLOAT,
                        claimed_value=50.0,
                    ),
                    CandidateEvidenceClaim(
                        claim_type=ClaimType.TABULAR_CELL,
                        label="Exact 64-bit integer count",
                        evidence_id=sql_res.evidence_id,
                        column="big_count",
                        row_index=0,
                        value_type=ClaimValueType.EXACT_INT_STRING,
                        claimed_value="9007199254740993",
                    ),
                    CandidateEvidenceClaim(
                        claim_type=ClaimType.TABULAR_CELL,
                        label="ISO date check",
                        evidence_id=sql_res.evidence_id,
                        column="event_date",
                        row_index=0,
                        value_type=ClaimValueType.ISO_DATE,
                        claimed_value="2025-01-05",
                    ),
                    CandidateEvidenceClaim(
                        claim_type=ClaimType.TABULAR_CELL,
                        label="ISO datetime check",
                        evidence_id=sql_res.evidence_id,
                        column="event_ts",
                        row_index=0,
                        value_type=ClaimValueType.ISO_DATETIME,
                        claimed_value="2025-01-05T10:00:00Z",
                    ),
                    CandidateEvidenceClaim(
                        claim_type=ClaimType.TABULAR_CELL,
                        label="Active boolean flag",
                        evidence_id=sql_res.evidence_id,
                        column="active",
                        row_index=0,
                        value_type=ClaimValueType.BOOL,
                        claimed_value=True,
                    ),
                    CandidateEvidenceClaim(
                        claim_type=ClaimType.TABULAR_CELL,
                        label="Authoritative unclipped string",
                        evidence_id=sql_res.evidence_id,
                        column="note",
                        row_index=0,
                        value_type=ClaimValueType.STR,
                        claimed_value="ABCDEFGHIJKLMNOPQRSTUVWXYZ_UNCLIPPED_LONG_NOTE_PAYLOAD",
                    ),
                ],
                unverified_narrative="North leads slightly over West.",
                limitations=["Synthetic 4-row sample."],
            )

            outcome = verify_candidate_output(candidate, context=ctx)
            assert outcome.answer_status == "answered"
            assert len(outcome.verified_findings) == 8
            assert len(outcome.evidence_references) == 3
            assert outcome.verification_scope_notice == VERIFICATION_SCOPE_NOTICE
            assert outcome.unverified_model_narrative == "North leads slightly over West."
            assert (
                "[top-ranked desc; cited query result]"
                in outcome.verified_findings[1].rendered_statement
            )
            assert outcome.verified_findings[1].ranking_scope is RankingScope.CITED_QUERY_RESULT
            assert len(outcome.evidence_records) == 3
            retrieved = outcome.get_evidence(count_res.evidence_id)
            assert retrieved is not None and retrieved.result.rows[0]["row_count"] == 4
            assert count_res.evidence_id in outcome.verified_findings[0].rendered_statement

            # Preview-clipped string MUST fail verification (authoritative unclipped truth wins).
            clipped_candidate = CandidateInvestigationOutput(
                answer_status="answered",
                candidate_claims=[
                    CandidateEvidenceClaim(
                        claim_type=ClaimType.TABULAR_CELL,
                        label="Clipped string claim",
                        evidence_id=sql_res.evidence_id,
                        column="note",
                        row_index=0,
                        value_type=ClaimValueType.STR,
                        claimed_value="ABC...[truncated]",
                    )
                ],
                unverified_narrative="Clipped preview value.",
            )
            with pytest.raises(OrchestrationVerificationError) as exc_clip:
                verify_candidate_output(clipped_candidate, context=ctx)
            assert exc_clip.value.details["reason"] == "claim_value_mismatch"
        finally:
            ctx.release()


def test_verify_rejects_hallucination_invented_id_wrong_ordering_truncation_and_ambiguity() -> None:
    with _make_session() as session:
        ctx = AnalyticalToolContext(session)
        try:
            count_res = execute_analytical_tool(ctx, AnalyticalToolName.COUNT_ROWS, {})
            unordered_res = execute_analytical_tool(
                ctx,
                AnalyticalToolName.EXECUTE_VALIDATED_SQL,
                {"sql": "SELECT region, revenue FROM dataset"},
            )
            asc_res = execute_analytical_tool(
                ctx,
                AnalyticalToolName.GROUPED_AGGREGATION,
                {
                    "group_by": ["region"],
                    "aggregations": [{"op": "sum", "column": "revenue", "alias": "total_rev"}],
                    "order_by": [{"column": "total_rev", "direction": "asc"}],
                },
            )
            assert count_res.evidence_id and unordered_res.evidence_id and asc_res.evidence_id

            # 1. Wrong scalar number.
            with pytest.raises(OrchestrationVerificationError) as exc_val:
                verify_candidate_output(
                    CandidateInvestigationOutput(
                        answer_status="answered",
                        candidate_claims=[
                            CandidateEvidenceClaim(
                                claim_type=ClaimType.SCALAR_VALUE,
                                label="Wrong count",
                                evidence_id=count_res.evidence_id,
                                column="row_count",
                                value_type=ClaimValueType.INT,
                                claimed_value=999,
                            )
                        ],
                        unverified_narrative="999 rows",
                    ),
                    context=ctx,
                )
            assert exc_val.value.details["reason"] == "claim_value_mismatch"

            # 2. Invented evidence ID.
            with pytest.raises(OrchestrationVerificationError) as exc_id:
                verify_candidate_output(
                    CandidateInvestigationOutput(
                        answer_status="answered",
                        candidate_claims=[
                            CandidateEvidenceClaim(
                                claim_type=ClaimType.SCALAR_VALUE,
                                label="Invented ID",
                                evidence_id="ev_does_not_exist",
                                column="row_count",
                                value_type=ClaimValueType.INT,
                                claimed_value=4,
                            )
                        ],
                        unverified_narrative="Invented.",
                    ),
                    context=ctx,
                )
            assert exc_id.value.details["reason"] == "unknown_evidence_id"

            # 3. scalar_value referencing multi-row table -> ambiguous_scalar_evidence.
            with pytest.raises(OrchestrationVerificationError) as exc_scalar:
                verify_candidate_output(
                    CandidateInvestigationOutput(
                        answer_status="answered",
                        candidate_claims=[
                            CandidateEvidenceClaim(
                                claim_type=ClaimType.SCALAR_VALUE,
                                label="Ambiguous scalar",
                                evidence_id=unordered_res.evidence_id,
                                column="revenue",
                                value_type=ClaimValueType.FLOAT,
                                claimed_value=100.5,
                            )
                        ],
                        unverified_narrative="Ambiguous.",
                    ),
                    context=ctx,
                )
            assert exc_scalar.value.details["reason"] == "ambiguous_scalar_evidence"

            # 4. Ambiguous row_key_value ("North" appears twice in unordered_res).
            with pytest.raises(OrchestrationVerificationError) as exc_key:
                verify_candidate_output(
                    CandidateInvestigationOutput(
                        answer_status="answered",
                        candidate_claims=[
                            CandidateEvidenceClaim(
                                claim_type=ClaimType.TABULAR_CELL,
                                label="Duplicate key",
                                evidence_id=unordered_res.evidence_id,
                                column="revenue",
                                row_index=0,
                                row_key_column="region",
                                row_key_value="North",
                                value_type=ClaimValueType.FLOAT,
                                claimed_value=100.5,
                            )
                        ],
                        unverified_narrative="Ambiguous key.",
                    ),
                    context=ctx,
                )
            assert exc_key.value.details["reason"] == "ambiguous_row_key"

            # 5. top_ranked_cell on unordered SQL -> missing_or_mismatched_order_by.
            with pytest.raises(OrchestrationVerificationError) as exc_ord:
                verify_candidate_output(
                    CandidateInvestigationOutput(
                        answer_status="answered",
                        candidate_claims=[
                            CandidateEvidenceClaim(
                                claim_type=ClaimType.TOP_RANKED_CELL,
                                label="Unordered top claim",
                                evidence_id=unordered_res.evidence_id,
                                column="revenue",
                                row_index=0,
                                rank_direction="desc",
                                value_type=ClaimValueType.FLOAT,
                                claimed_value=100.5,
                            )
                        ],
                        unverified_narrative="Unordered.",
                    ),
                    context=ctx,
                )
            assert exc_ord.value.details["reason"] == "missing_or_mismatched_order_by"

            # 6. top_ranked_cell claiming desc on asc-ordered query -> mismatched ORDER BY.
            with pytest.raises(OrchestrationVerificationError) as exc_dir:
                verify_candidate_output(
                    CandidateInvestigationOutput(
                        answer_status="answered",
                        candidate_claims=[
                            CandidateEvidenceClaim(
                                claim_type=ClaimType.TOP_RANKED_CELL,
                                label="Wrong direction",
                                evidence_id=asc_res.evidence_id,
                                column="total_rev",
                                row_index=0,
                                rank_direction="desc",
                                value_type=ClaimValueType.FLOAT,
                                claimed_value=50.0,
                            )
                        ],
                        unverified_narrative="Wrong direction.",
                    ),
                    context=ctx,
                )
            assert exc_dir.value.details["reason"] == "missing_or_mismatched_order_by"

            # 7. Unknown column & out-of-bounds row_index.
            with pytest.raises(OrchestrationVerificationError) as exc_col:
                verify_candidate_output(
                    CandidateInvestigationOutput(
                        answer_status="answered",
                        candidate_claims=[
                            CandidateEvidenceClaim(
                                claim_type=ClaimType.SCALAR_VALUE,
                                label="Bad col",
                                evidence_id=count_res.evidence_id,
                                column="nonexistent",
                                value_type=ClaimValueType.INT,
                                claimed_value=4,
                            )
                        ],
                        unverified_narrative="Bad col.",
                    ),
                    context=ctx,
                )
            assert exc_col.value.details["reason"] == "unknown_evidence_column"

            with pytest.raises(OrchestrationVerificationError) as exc_row:
                verify_candidate_output(
                    CandidateInvestigationOutput(
                        answer_status="answered",
                        candidate_claims=[
                            CandidateEvidenceClaim(
                                claim_type=ClaimType.TABULAR_CELL,
                                label="OOB row",
                                evidence_id=asc_res.evidence_id,
                                column="total_rev",
                                row_index=99,
                                value_type=ClaimValueType.FLOAT,
                                claimed_value=50.0,
                            )
                        ],
                        unverified_narrative="OOB.",
                    ),
                    context=ctx,
                )
            assert exc_row.value.details["reason"] == "invalid_evidence_row_index"
        finally:
            ctx.release()


def test_verify_decimal_null_truncation_caveat_and_float_tolerance() -> None:
    csv_text = "grp,val\nA,10\nB,20\nC,\n"
    with AnalyticalSession.from_csv(
        io.BytesIO(csv_text.encode("utf-8")), source_name="t.csv"
    ) as session:
        # Truncate at 2 rows in engine policy to test truncation caveat & top_ranked rejection.
        from datasense.analytics import AnalyticsConfig

        with AnalyticalSession.from_csv(
            io.BytesIO(csv_text.encode("utf-8")),
            analytics_config=AnalyticsConfig(max_result_rows=2),
            source_name="t_trunc.csv",
        ) as trunc_session:
            ctx = AnalyticalToolContext(trunc_session)
            try:
                sql_trunc = execute_analytical_tool(
                    ctx,
                    AnalyticalToolName.EXECUTE_VALIDATED_SQL,
                    {"sql": "SELECT grp, val FROM dataset ORDER BY val DESC"},
                )
                assert sql_trunc.status == "ok" and sql_trunc.evidence_id
                ev = ctx.get_evidence(sql_trunc.evidence_id)
                assert ev is not None and ev.result.truncated is True

                # top_ranked_cell MUST fail on truncated result.
                with pytest.raises(OrchestrationVerificationError) as exc_tr:
                    verify_candidate_output(
                        CandidateInvestigationOutput(
                            answer_status="answered",
                            candidate_claims=[
                                CandidateEvidenceClaim(
                                    claim_type=ClaimType.TOP_RANKED_CELL,
                                    label="Top on truncated",
                                    evidence_id=sql_trunc.evidence_id,
                                    column="val",
                                    row_index=0,
                                    rank_direction="desc",
                                    value_type=ClaimValueType.INT,
                                    claimed_value=20,
                                )
                            ],
                            unverified_narrative="Truncated top.",
                        ),
                        context=ctx,
                    )
                assert exc_tr.value.details["reason"] == "truncated_ranking_evidence"

                # tabular_cell succeeds on truncated result and propagates truncation caveat.
                outcome = verify_candidate_output(
                    CandidateInvestigationOutput(
                        answer_status="answered",
                        candidate_claims=[
                            CandidateEvidenceClaim(
                                claim_type=ClaimType.TABULAR_CELL,
                                label="Row 0 val",
                                evidence_id=sql_trunc.evidence_id,
                                column="val",
                                row_index=0,
                                row_key_column="grp",
                                row_key_value="B",
                                value_type=ClaimValueType.INT,
                                claimed_value=20,
                            )
                        ],
                        unverified_narrative="B has 20.",
                    ),
                    context=ctx,
                )
                assert outcome.verified_findings[0].evidence_truncated is True
                assert any("truncated" in lim.lower() for lim in outcome.limitations)
            finally:
                ctx.release()

        # Test NULL value & DECIMAL (SUM on BIGINT returns HUGEINT/exact or AVG float tolerance).
        ctx2 = AnalyticalToolContext(session)
        try:
            null_res = execute_analytical_tool(
                ctx2,
                AnalyticalToolName.EXECUTE_VALIDATED_SQL,
                {"sql": "SELECT grp, val FROM dataset WHERE grp = 'C'"},
            )
            stats_res = execute_analytical_tool(
                ctx2,
                AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS,
                {"column": "val"},
            )
            assert null_res.evidence_id and stats_res.evidence_id

            outcome2 = verify_candidate_output(
                CandidateInvestigationOutput(
                    answer_status="answered",
                    candidate_claims=[
                        CandidateEvidenceClaim(
                            claim_type=ClaimType.SCALAR_VALUE,
                            label="Null val for C",
                            evidence_id=null_res.evidence_id,
                            column="val",
                            value_type=ClaimValueType.NULL,
                            claimed_value=None,
                        ),
                        CandidateEvidenceClaim(
                            claim_type=ClaimType.SCALAR_VALUE,
                            label="Mean within tolerance",
                            evidence_id=stats_res.evidence_id,
                            column="mean",
                            value_type=ClaimValueType.FLOAT,
                            claimed_value=15.0 + 1e-10,
                        ),
                    ],
                    unverified_narrative="C is null, mean is 15.",
                ),
                context=ctx2,
            )
            assert outcome2.verified_findings[0].verified_value is None
            assert outcome2.verified_findings[1].verified_value == 15.0

            # Float outside configured tolerance fails!
            with pytest.raises(OrchestrationVerificationError) as exc_tol:
                verify_candidate_output(
                    CandidateInvestigationOutput(
                        answer_status="answered",
                        candidate_claims=[
                            CandidateEvidenceClaim(
                                claim_type=ClaimType.SCALAR_VALUE,
                                label="Mean outside tolerance",
                                evidence_id=stats_res.evidence_id,
                                column="mean",
                                value_type=ClaimValueType.FLOAT,
                                claimed_value=15.1,
                            )
                        ],
                        unverified_narrative="Wrong mean.",
                    ),
                    context=ctx2,
                )
            assert exc_tol.value.details["reason"] == "claim_value_mismatch"
        finally:
            ctx2.release()


def test_sanitize_tool_failure_record_strips_tool_args_details_and_secrets() -> None:
    secret = "SECRET_SENTINEL_991122"
    raw_rec = SimpleNamespace(
        tool_name="execute_validated_sql",
        tool_args={"sql": f"SELECT '{secret}' FROM dataset"},
        agent_role=f"role_{secret}",
        task_name=f"task_{secret}",
        failure=SimpleNamespace(
            code="UNSUPPORTED_STATEMENT",
            reason=SimpleNamespace(value="tool_reported"),
            message=f"Raw error containing {secret}",
            retryable=True,
            details={"raw": secret},
        ),
    )
    sanitized = _sanitize_tool_failure_record(raw_rec)
    assert isinstance(sanitized, SanitizedToolFailureSummary)
    assert sanitized.tool_name == "execute_validated_sql"
    assert sanitized.code == "UNSUPPORTED_STATEMENT"
    assert sanitized.retryable is False
    assert secret not in sanitized.model_dump_json()

    # Unknown tool name + native tool calling required code.
    raw_native = SimpleNamespace(
        tool_name=f"evil_{secret}",
        tool_args={"x": secret},
        failure=SimpleNamespace(
            code=NATIVE_TOOL_CALLING_REQUIRED_CODE,
            reason="tool_reported",
            message=f"leaked {secret}",
            retryable=True,
        ),
    )
    sanitized_native = _sanitize_tool_failure_record(raw_native)
    assert sanitized_native.tool_name == "unknown_tool"
    assert sanitized_native.code == NATIVE_TOOL_CALLING_REQUIRED_CODE
    assert sanitized_native.retryable is False
    assert secret not in sanitized_native.model_dump_json()


def test_harness_caller_validation_fails_before_crewai_import_and_preserves_session() -> None:
    assert "crewai" not in sys.modules
    with _make_session() as session:
        # Invalid session type.
        with pytest.raises(OrchestrationInputError):
            run_analytical_investigation("not-a-session", "Question?")  # type: ignore[arg-type]

        # Blank question.
        with pytest.raises(OrchestrationInputError):
            run_analytical_investigation(session, "   ", llm_config=LLMConfig(api_key="dummy"))

        # Invalid raise_on_failure type.
        with pytest.raises(OrchestrationInputError):
            run_analytical_investigation(
                session,
                "Valid?",
                llm_config=LLMConfig(api_key="dummy"),
                raise_on_failure="yes",  # type: ignore[arg-type]
            )

        # Missing API key fails BEFORE importing CrewAI.
        with pytest.raises(LLMConfigurationError):
            run_analytical_investigation(session, "Valid?", llm_config=LLMConfig(api_key=None))

        # Active context already bound fails cleanly without closing session.
        existing_ctx = AnalyticalToolContext(session)
        try:
            with pytest.raises(OrchestrationInputError) as exc_bound:
                run_analytical_investigation(
                    session,
                    "Valid?",
                    llm_config=LLMConfig(api_key="dummy"),
                )
            assert exc_bound.value.details["reason"] == "active_context_already_bound"
            assert session.is_closed is False
        finally:
            existing_ctx.release()

    # Closed session rejected before CrewAI import.
    assert session.is_closed is True
    with pytest.raises(OrchestrationInputError) as exc_closed:
        run_analytical_investigation(session, "Valid?", llm_config=LLMConfig(api_key="dummy"))
    assert exc_closed.value.details["reason"] == "session_closed"
    assert "crewai" not in sys.modules


def test_ranking_claim_adversarial_matrix_and_scalar_query_scope() -> None:
    """Exercise all 12 adversarial ranking cases and filtered scalar_value scope rendering."""
    adv_csv = (
        "region,revenue,units,cost\n"
        "North,300.0,10,100.0\n"
        "West,300.0,40,120.0\n"
        "South,50.0,5,25.0\n"
        "East,,2,10.0\n"
    )
    with AnalyticalSession.from_csv(
        io.BytesIO(adv_csv.encode("utf-8")), source_name="adv.csv"
    ) as s:
        ctx = AnalyticalToolContext(
            s,
            config=ToolExecutionConfig(
                max_total_tool_calls=20,
                max_evidence_records=20,
                per_tool_limits=PerToolLimits(execute_validated_sql=15),
            ),
        )
        try:
            # 1. WHERE filter excluding dataset-wide max (300.0) -> filtered_query_result scope.
            where_res = execute_analytical_tool(
                ctx,
                AnalyticalToolName.EXECUTE_VALIDATED_SQL,
                {
                    "sql": (
                        "SELECT region, revenue FROM dataset "
                        "WHERE region IN ('South', 'East') ORDER BY revenue DESC NULLS LAST"
                    )
                },
            )
            assert where_res.status == "ok" and where_res.evidence_id
            where_out = verify_candidate_output(
                CandidateInvestigationOutput(
                    answer_status="answered",
                    candidate_claims=[
                        CandidateEvidenceClaim(
                            claim_type=ClaimType.TOP_RANKED_CELL,
                            label="Top filtered revenue",
                            evidence_id=where_res.evidence_id,
                            column="revenue",
                            row_index=0,
                            row_key_column="region",
                            row_key_value="South",
                            rank_direction="desc",
                            value_type=ClaimValueType.FLOAT,
                            claimed_value=50.0,
                        )
                    ],
                    unverified_narrative="South is highest in subset.",
                ),
                context=ctx,
            )
            assert (
                where_out.verified_findings[0].ranking_scope is RankingScope.FILTERED_QUERY_RESULT
            )
            assert "not dataset-wide" in where_out.verified_findings[0].rendered_statement
            assert any("where/having" in lim.lower() for lim in where_out.limitations)

            # 2. HAVING filter restricting eligible groups -> filtered_query_result scope.
            having_res = execute_analytical_tool(
                ctx,
                AnalyticalToolName.EXECUTE_VALIDATED_SQL,
                {
                    "sql": (
                        "SELECT region, SUM(units) AS total_units FROM dataset "
                        "GROUP BY region HAVING SUM(units) < 20 ORDER BY total_units DESC"
                    )
                },
            )
            assert having_res.status == "ok" and having_res.evidence_id
            having_out = verify_candidate_output(
                CandidateInvestigationOutput(
                    answer_status="answered",
                    candidate_claims=[
                        CandidateEvidenceClaim(
                            claim_type=ClaimType.TOP_RANKED_CELL,
                            label="Top HAVING-filtered units",
                            evidence_id=having_res.evidence_id,
                            column="total_units",
                            row_index=0,
                            row_key_column="region",
                            row_key_value="North",
                            rank_direction="desc",
                            value_type=ClaimValueType.INT,
                            claimed_value=10,
                        )
                    ],
                    unverified_narrative="North leads under HAVING < 20.",
                ),
                context=ctx,
            )
            assert (
                having_out.verified_findings[0].ranking_scope is RankingScope.FILTERED_QUERY_RESULT
            )
            assert "not dataset-wide" in having_out.verified_findings[0].rendered_statement

            # 3. Explicit LIMIT 2 without engine truncation (West=40 > North=10) -> passes.
            lim2_res = execute_analytical_tool(
                ctx,
                AnalyticalToolName.EXECUTE_VALIDATED_SQL,
                {
                    "sql": (
                        "SELECT region, units FROM dataset ORDER BY units DESC, region ASC LIMIT 2"
                    )
                },
            )
            assert lim2_res.status == "ok" and lim2_res.evidence_id
            lim2_out = verify_candidate_output(
                CandidateInvestigationOutput(
                    answer_status="answered",
                    candidate_claims=[
                        CandidateEvidenceClaim(
                            claim_type=ClaimType.TOP_RANKED_CELL,
                            label="Top units with LIMIT 2",
                            evidence_id=lim2_res.evidence_id,
                            column="units",
                            row_index=0,
                            row_key_column="region",
                            row_key_value="West",
                            rank_direction="desc",
                            value_type=ClaimValueType.INT,
                            claimed_value=40,
                        )
                    ],
                    unverified_narrative="West has 40 units.",
                ),
                context=ctx,
            )
            assert lim2_out.verified_findings[0].ranking_scope is RankingScope.CITED_QUERY_RESULT
            assert any("sql limit 2" in lim.lower() for lim in lim2_out.limitations)

            # 4. LIMIT 1 with valid DESC ORDER BY -> rejected (ties unobservable), works as scalar.
            lim1_res = execute_analytical_tool(
                ctx,
                AnalyticalToolName.EXECUTE_VALIDATED_SQL,
                {"sql": "SELECT region, units FROM dataset ORDER BY units DESC LIMIT 1"},
            )
            assert lim1_res.status == "ok" and lim1_res.evidence_id
            with pytest.raises(OrchestrationVerificationError) as exc_lim1:
                verify_candidate_output(
                    CandidateInvestigationOutput(
                        answer_status="answered",
                        candidate_claims=[
                            CandidateEvidenceClaim(
                                claim_type=ClaimType.TOP_RANKED_CELL,
                                label="LIMIT 1 top claim",
                                evidence_id=lim1_res.evidence_id,
                                column="units",
                                row_index=0,
                                row_key_column="region",
                                row_key_value="West",
                                rank_direction="desc",
                                value_type=ClaimValueType.INT,
                                claimed_value=40,
                            )
                        ],
                        unverified_narrative="LIMIT 1 top.",
                    ),
                    context=ctx,
                )
            assert exc_lim1.value.details["reason"] == "unverifiable_top_rank_ties"

            # Same LIMIT 1 result is cleanly verifiable as tabular_cell / scalar_value.
            lim1_scalar = verify_candidate_output(
                CandidateInvestigationOutput(
                    answer_status="answered",
                    candidate_claims=[
                        CandidateEvidenceClaim(
                            claim_type=ClaimType.SCALAR_VALUE,
                            label="First row units",
                            evidence_id=lim1_res.evidence_id,
                            column="units",
                            value_type=ClaimValueType.INT,
                            claimed_value=40,
                        )
                    ],
                    unverified_narrative="First row has 40.",
                ),
                context=ctx,
            )
            assert "[scalar query result]" in lim1_scalar.verified_findings[0].rendered_statement

            # 5. Multiple ORDER BY where primary is region (not units) -> rejected.
            multi_bad = execute_analytical_tool(
                ctx,
                AnalyticalToolName.EXECUTE_VALIDATED_SQL,
                {"sql": "SELECT region, units FROM dataset ORDER BY region ASC, units DESC"},
            )
            assert multi_bad.status == "ok" and multi_bad.evidence_id
            with pytest.raises(OrchestrationVerificationError) as exc_multi:
                verify_candidate_output(
                    CandidateInvestigationOutput(
                        answer_status="answered",
                        candidate_claims=[
                            CandidateEvidenceClaim(
                                claim_type=ClaimType.TOP_RANKED_CELL,
                                label="Wrong primary ORDER BY",
                                evidence_id=multi_bad.evidence_id,
                                column="units",
                                row_index=0,
                                rank_direction="desc",
                                value_type=ClaimValueType.INT,
                                claimed_value=2,
                            )
                        ],
                        unverified_narrative="Bad primary order.",
                    ),
                    context=ctx,
                )
            assert exc_multi.value.details["reason"] == "missing_or_mismatched_order_by"

            # 6. Ordering by a different column/expression (`ORDER BY units DESC` claiming revenue)
            #    is rejected by the verifier; aliasing onto a source column (`cost AS revenue`)
            #    is already blocked earlier by SQL validation.
            shadow_sql_res = execute_analytical_tool(
                ctx,
                AnalyticalToolName.EXECUTE_VALIDATED_SQL,
                {"sql": "SELECT region, cost AS revenue FROM dataset ORDER BY revenue DESC"},
            )
            assert shadow_sql_res.status == "error"

            other_order_res = execute_analytical_tool(
                ctx,
                AnalyticalToolName.EXECUTE_VALIDATED_SQL,
                {"sql": "SELECT region, units, revenue FROM dataset ORDER BY units DESC"},
            )
            assert other_order_res.status == "ok" and other_order_res.evidence_id
            with pytest.raises(OrchestrationVerificationError) as exc_other:
                verify_candidate_output(
                    CandidateInvestigationOutput(
                        answer_status="answered",
                        candidate_claims=[
                            CandidateEvidenceClaim(
                                claim_type=ClaimType.TOP_RANKED_CELL,
                                label="Ordered by units not revenue",
                                evidence_id=other_order_res.evidence_id,
                                column="revenue",
                                row_index=0,
                                rank_direction="desc",
                                value_type=ClaimValueType.FLOAT,
                                claimed_value=300.0,
                            )
                        ],
                        unverified_narrative="Ordered by wrong column.",
                    ),
                    context=ctx,
                )
            assert exc_other.value.details["reason"] == "missing_or_mismatched_order_by"

            # 7. Tied top values (North=300.0 and West=300.0) -> rejected fail-closed!
            tie_res = execute_analytical_tool(
                ctx,
                AnalyticalToolName.EXECUTE_VALIDATED_SQL,
                {
                    "sql": (
                        "SELECT region, revenue FROM dataset "
                        "ORDER BY revenue DESC NULLS LAST, region ASC"
                    )
                },
            )
            assert tie_res.status == "ok" and tie_res.evidence_id
            with pytest.raises(OrchestrationVerificationError) as exc_tie:
                verify_candidate_output(
                    CandidateInvestigationOutput(
                        answer_status="answered",
                        candidate_claims=[
                            CandidateEvidenceClaim(
                                claim_type=ClaimType.TOP_RANKED_CELL,
                                label="Claiming unique winner despite tie",
                                evidence_id=tie_res.evidence_id,
                                column="revenue",
                                row_index=0,
                                row_key_column="region",
                                row_key_value="North",
                                rank_direction="desc",
                                value_type=ClaimValueType.FLOAT,
                                claimed_value=300.0,
                            )
                        ],
                        unverified_narrative="North wins uniquely.",
                    ),
                    context=ctx,
                )
            assert exc_tie.value.details["reason"] == "tied_top_ranked_value"

            # Tied rows ARE cleanly citable via tabular_cell without claiming unique rank.
            tie_tab = verify_candidate_output(
                CandidateInvestigationOutput(
                    answer_status="answered",
                    candidate_claims=[
                        CandidateEvidenceClaim(
                            claim_type=ClaimType.TABULAR_CELL,
                            label="North revenue (tied)",
                            evidence_id=tie_res.evidence_id,
                            column="revenue",
                            row_index=0,
                            row_key_column="region",
                            row_key_value="North",
                            value_type=ClaimValueType.FLOAT,
                            claimed_value=300.0,
                        ),
                        CandidateEvidenceClaim(
                            claim_type=ClaimType.TABULAR_CELL,
                            label="West revenue (tied)",
                            evidence_id=tie_res.evidence_id,
                            column="revenue",
                            row_index=1,
                            row_key_column="region",
                            row_key_value="West",
                            value_type=ClaimValueType.FLOAT,
                            claimed_value=300.0,
                        ),
                    ],
                    unverified_narrative="North and West tie at 300.0.",
                ),
                context=ctx,
            )
            assert len(tie_tab.verified_findings) == 2

            # 8. NULLS FIRST putting East (NULL) at row 0 -> rejected (null_top_ranked_value).
            null_top_res = execute_analytical_tool(
                ctx,
                AnalyticalToolName.EXECUTE_VALIDATED_SQL,
                {"sql": "SELECT region, revenue FROM dataset ORDER BY revenue DESC NULLS FIRST"},
            )
            assert null_top_res.status == "ok" and null_top_res.evidence_id
            with pytest.raises(OrchestrationVerificationError) as exc_null:
                verify_candidate_output(
                    CandidateInvestigationOutput(
                        answer_status="answered",
                        candidate_claims=[
                            CandidateEvidenceClaim(
                                claim_type=ClaimType.TOP_RANKED_CELL,
                                label="Null top row",
                                evidence_id=null_top_res.evidence_id,
                                column="revenue",
                                row_index=0,
                                rank_direction="desc",
                                value_type=ClaimValueType.NULL,
                                claimed_value=None,
                            )
                        ],
                        unverified_narrative="Null top.",
                    ),
                    context=ctx,
                )
            assert exc_null.value.details["reason"] == "null_top_ranked_value"

            # 9. Single-row filtered result (no LIMIT 1) -> filtered_single_row_query_result.
            single_res = execute_analytical_tool(
                ctx,
                AnalyticalToolName.EXECUTE_VALIDATED_SQL,
                {
                    "sql": (
                        "SELECT region, revenue FROM dataset "
                        "WHERE region = 'South' ORDER BY revenue DESC"
                    )
                },
            )
            assert single_res.status == "ok" and single_res.evidence_id
            single_out = verify_candidate_output(
                CandidateInvestigationOutput(
                    answer_status="answered",
                    candidate_claims=[
                        CandidateEvidenceClaim(
                            claim_type=ClaimType.TOP_RANKED_CELL,
                            label="Single filtered row",
                            evidence_id=single_res.evidence_id,
                            column="revenue",
                            row_index=0,
                            row_key_column="region",
                            row_key_value="South",
                            rank_direction="desc",
                            value_type=ClaimValueType.FLOAT,
                            claimed_value=50.0,
                        )
                    ],
                    unverified_narrative="Only South matched.",
                ),
                context=ctx,
            )
            assert (
                single_out.verified_findings[0].ranking_scope
                is RankingScope.FILTERED_SINGLE_ROW_QUERY_RESULT
            )

            # 10. Filtered scalar_value renders [filtered scalar query result].
            filt_count = execute_analytical_tool(
                ctx,
                AnalyticalToolName.COUNT_ROWS,
                {"filters": [{"column": "region", "op": "eq", "value": "North"}]},
            )
            assert filt_count.status == "ok" and filt_count.evidence_id
            fc_out = verify_candidate_output(
                CandidateInvestigationOutput(
                    answer_status="answered",
                    candidate_claims=[
                        CandidateEvidenceClaim(
                            claim_type=ClaimType.SCALAR_VALUE,
                            label="Filtered North count",
                            evidence_id=filt_count.evidence_id,
                            column="row_count",
                            value_type=ClaimValueType.INT,
                            claimed_value=1,
                        )
                    ],
                    unverified_narrative="1 North row.",
                ),
                context=ctx,
            )
            assert (
                "[filtered scalar query result]" in fc_out.verified_findings[0].rendered_statement
            )
        finally:
            ctx.release()


def test_typed_numerical_edge_cases_and_authoritative_value_rendering() -> None:
    """Verify exact vs float boundaries, extreme/near-zero floats, and authoritative rendering."""
    num_csv = (
        "label,big_val,tiny_val,zero_val,int_val,big_exact\n"
        "row_a,1e150,1e-12,0.0,42,9007199254740993\n"
        "row_b,2e150,1e-300,-0.0,100,9007199254740995\n"
    )
    with AnalyticalSession.from_csv(
        io.BytesIO(num_csv.encode("utf-8")), source_name="num.csv"
    ) as s:
        ctx = AnalyticalToolContext(s)
        try:
            res = execute_analytical_tool(
                ctx,
                AnalyticalToolName.EXECUTE_VALIDATED_SQL,
                {
                    "sql": (
                        "SELECT label, big_val, tiny_val, zero_val, int_val, big_exact "
                        "FROM dataset ORDER BY int_val ASC"
                    )
                },
            )
            assert res.status == "ok" and res.evidence_id

            # Exact int and exact_int_string NEVER enter float tolerance path.
            for col, val in (("int_val", 42.0), ("big_exact", 9007199254740993.0)):
                with pytest.raises(OrchestrationVerificationError) as exc_exact:
                    verify_candidate_output(
                        CandidateInvestigationOutput(
                            answer_status="answered",
                            candidate_claims=[
                                CandidateEvidenceClaim(
                                    claim_type=ClaimType.TABULAR_CELL,
                                    label="Float on exact column",
                                    evidence_id=res.evidence_id,
                                    column=col,
                                    row_index=0,
                                    value_type=ClaimValueType.FLOAT,
                                    claimed_value=val,
                                )
                            ],
                            unverified_narrative="Approximate exact int.",
                        ),
                        context=ctx,
                    )
                assert exc_exact.value.details["reason"] == "claim_value_mismatch"

            # Very large, very small, and near-zero finite floats within tolerance pass, AND
            # verified_value + rendered_statement expose the AUTHORITATIVE value (not perturbed).
            perturbed_big = 1e150 * (1.0 + 1e-7)
            perturbed_zero = 5e-10
            out = verify_candidate_output(
                CandidateInvestigationOutput(
                    answer_status="answered",
                    candidate_claims=[
                        CandidateEvidenceClaim(
                            claim_type=ClaimType.TABULAR_CELL,
                            label="Large finite float",
                            evidence_id=res.evidence_id,
                            column="big_val",
                            row_index=0,
                            value_type=ClaimValueType.FLOAT,
                            claimed_value=perturbed_big,
                        ),
                        CandidateEvidenceClaim(
                            claim_type=ClaimType.TABULAR_CELL,
                            label="Tiny finite float",
                            evidence_id=res.evidence_id,
                            column="tiny_val",
                            row_index=1,
                            value_type=ClaimValueType.FLOAT,
                            claimed_value=1e-300,
                        ),
                        CandidateEvidenceClaim(
                            claim_type=ClaimType.TABULAR_CELL,
                            label="Near-zero finite float",
                            evidence_id=res.evidence_id,
                            column="zero_val",
                            row_index=0,
                            value_type=ClaimValueType.FLOAT,
                            claimed_value=perturbed_zero,
                        ),
                    ],
                    unverified_narrative="Extreme finite floats.",
                ),
                context=ctx,
            )
            assert out.verified_findings[0].verified_value == 1e150
            assert "1e+150" in out.verified_findings[0].rendered_statement
            assert out.verified_findings[1].verified_value == 1e-300
            assert out.verified_findings[2].verified_value == 0.0
            assert "zero_val=0.0" in out.verified_findings[2].rendered_statement

            # Near-zero outside abs_tol (5e-9 > 1e-9) MUST fail!
            with pytest.raises(OrchestrationVerificationError) as exc_zero:
                verify_candidate_output(
                    CandidateInvestigationOutput(
                        answer_status="answered",
                        candidate_claims=[
                            CandidateEvidenceClaim(
                                claim_type=ClaimType.TABULAR_CELL,
                                label="Outside near-zero abs tol",
                                evidence_id=res.evidence_id,
                                column="zero_val",
                                row_index=0,
                                value_type=ClaimValueType.FLOAT,
                                claimed_value=5e-9,
                            )
                        ],
                        unverified_narrative="Too far from zero.",
                    ),
                    context=ctx,
                )
            assert exc_zero.value.details["reason"] == "claim_value_mismatch"
        finally:
            ctx.release()


def test_evidence_retention_snapshot_isolation_and_failed_state_contract() -> None:
    """Completed outcomes retain deep-copied EvidenceRecords; failed states return None."""
    with _make_session() as session:
        ctx = AnalyticalToolContext(session)
        try:
            count_res = execute_analytical_tool(ctx, AnalyticalToolName.COUNT_ROWS, {})
            assert count_res.status == "ok" and count_res.evidence_id
            outcome = verify_candidate_output(
                CandidateInvestigationOutput(
                    answer_status="answered",
                    candidate_claims=[
                        CandidateEvidenceClaim(
                            claim_type=ClaimType.SCALAR_VALUE,
                            label="Total rows",
                            evidence_id=count_res.evidence_id,
                            column="row_count",
                            value_type=ClaimValueType.INT,
                            claimed_value=4,
                        )
                    ],
                    unverified_narrative="4 rows.",
                ),
                context=ctx,
            )
        finally:
            ctx.release()

        # Context is now released; caller retrieves authoritative EvidenceRecord from outcome/state.
        state = (
            AnalyticalInvestigationFlowState(
                question="Row count?",
                dataset_fingerprint=outcome.dataset_fingerprint,
                dataset_profile_id=outcome.dataset_profile_id,
            )
            .transition_to_running()
            .transition_to_verifying(metrics=_sample_metrics())
            .transition_to_completed(outcome=outcome, metrics=_sample_metrics())
        )
        snap = state.to_snapshot()
        ev1 = snap.get_evidence(count_res.evidence_id)
        assert ev1 is not None
        assert ev1.executed_query.startswith("SELECT COUNT(*)")
        assert ev1.result.rows[0]["row_count"] == 4

        # Mutating caller's copy MUST NOT mutate retained state or subsequent reads.
        ev1.result.rows[0]["row_count"] = 99999
        ev2 = snap.get_evidence(count_res.evidence_id)
        assert ev2 is not None and ev2.result.rows[0]["row_count"] == 4
        assert snap.get_evidence("ev_unknown") is None

        # FAILED states do not retain EvidenceRecords publicly.
        failed_state = AnalyticalInvestigationFlowState(
            question="Row count?",
            dataset_fingerprint=outcome.dataset_fingerprint,
            dataset_profile_id=outcome.dataset_profile_id,
        ).transition_to_failed(
            FlowFailureInfo(
                error_code="ORCHESTRATION_EXECUTION_ERROR",
                error_type="OrchestrationExecutionError",
                message="Analytical investigation execution failed.",
                reason="execution_failed",
            )
        )
        assert failed_state.get_evidence(count_res.evidence_id) is None
