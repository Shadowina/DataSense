"""Deterministic reporting handoff revalidation, chart validation, and report assembly (Phase 3.5).

Zero CrewAI or google-genai imports:
- Independently revalidates `VerificationAnalystStageResult`, `ValidatedVerificationAssessment`,
  `DataAnalystStageResult`s, `ValidatedInvestigationPlan`(s), and cited `EvidenceRecord`s against
  the active authoritative `AnalyticalToolContext` BEFORE importing CrewAI or invoking any LLM.
- Ensures ONLY findings explicitly accepted by the validated assessment enter
  `AcceptedFindingsBundle` and `FinalAnalyticalReport` (never silently promoting rejected,
  excluded, or omitted findings).
- Validates every `CandidateChartSpec` deterministically against authoritative `EvidenceRecord`
  columns, row values, ordering semantics, precision rules, null counts, and truncation scope,
  failing closed (`OrchestrationVerificationError`) on invalid or misleading chart recommendations
  rather than silently repairing or publishing invalid charts.
- Assembles `FinalAnalyticalReport` deterministically from authoritative values, keeping
  verified findings, evidence snapshots, validated chart specs, data quality observations, and
  mandatory deterministic limitations structurally segregated from `UnverifiedReportCommentary`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import Any

import sqlglot
from pydantic import ValidationError
from sqlglot import exp

from datasense.analytics.models import EvidenceRecord, ResultColumn
from datasense.llm.budget import ProviderRequestCounters
from datasense.orchestration.analysis_models import (
    DataAnalystStageResult,
    IndexedVerifiedFinding,
)
from datasense.orchestration.evidence_verifier import _verify_authoritative_evidence_integrity
from datasense.orchestration.exceptions import (
    OrchestrationError,
    OrchestrationInputError,
    OrchestrationIntegrityError,
    OrchestrationOutputError,
    OrchestrationStateError,
    OrchestrationVerificationError,
)
from datasense.orchestration.investigation_models import (
    EvidenceReferenceSummary,
    InvestigationQuestionInput,
)
from datasense.orchestration.models import _extract_strict_model_payload
from datasense.orchestration.planning_models import (
    BoundedDatasetContext,
    ValidatedInvestigationPlan,
)
from datasense.orchestration.report_models import (
    MAX_CHART_POINTS_CEILING,
    MAX_CHART_SCOPE_CAVEATS,
    MAX_CHART_SERIES_CEILING,
    MAX_REPORT_DETERMINISTIC_LIMITATIONS,
    REPORT_VERIFICATION_NOTICE,
    UNVERIFIED_COMMENTARY_NOTICE,
    UNVERIFIED_PRESENTATION_NOTICE,
    AcceptedFindingsBundle,
    BoundedChartEvidenceMetadata,
    BoundedEvidenceColumnMeta,
    BoundedReportInput,
    BoundedUnverifiedVerifierSummary,
    CandidateAnalyticalReport,
    CandidateChartSpec,
    ChartSpec,
    ChartType,
    FinalAnalyticalReport,
    ReportAnswerCompleteness,
    ReportAnswerStatus,
    ReporterStageConfig,
    UnverifiedChartPresentation,
    UnverifiedReportCommentary,
    ValidatedReportRecommendations,
    _extract_strict_candidate_chart_spec,
    revalidate_candidate_analytical_report,
    revalidate_reporter_stage_config,
)
from datasense.orchestration.verification_models import (
    BoundedVerifiedFindingView,
    ExcludedFindingEntry,
    FindingRef,
    ReAnalysisAdmissionDecision,
    ReAnalysisAdmissionStatus,
    ValidatedVerificationAssessment,
    VerificationAnalystStageResult,
    VerificationDecision,
    VerifierStageConfig,
    VerifierStageMetrics,
)
from datasense.orchestration.verification_policy import (
    _CAUSAL_OVERCLAIM_CAVEAT,
    _PARTIAL_COMPLETENESS_CAVEAT,
    _append_unique_bounded,
    _extract_strict_node,
    _require_active_tool_context,
    _revalidate_validated_reanalysis_request,
    _strict_values_equal,
    revalidate_analyst_handoff,
)
from datasense.tools.context import AnalyticalToolContext

_EXACT_INT_STR_RE = re.compile(r"^-?[0-9]+$")
_ISO_DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")

_NUMERIC_JSON_REPS: frozenset[str] = frozenset(
    {"int", "float", "exact_int_string", "decimal_string"}
)
_BAR_X_JSON_REPS: frozenset[str] = frozenset(
    {"str", "bool", "int", "exact_int_string", "iso_date", "iso_datetime"}
)
_LINE_X_JSON_REPS: frozenset[str] = frozenset(
    {"iso_date", "iso_datetime", "int", "float", "exact_int_string", "decimal_string"}
)
_SERIES_JSON_REPS: frozenset[str] = frozenset(
    {"str", "bool", "int", "exact_int_string", "iso_date"}
)
_PRECISION_SENSITIVE_REPS: frozenset[str] = frozenset({"exact_int_string", "decimal_string"})

_INSUFFICIENT_NO_FINDINGS_CAVEAT = (
    "Insufficient verified evidence to answer the question; no accepted verified findings "
    "are available for reporting."
)
_INSUFFICIENT_PARTIAL_FINDINGS_CAVEAT = (
    "Available accepted verified findings are insufficient for a complete answer to the "
    "question; retained partial findings should be interpreted strictly within their stated scope."
)


@dataclass(frozen=True)
class RevalidatedReportingHandoff:
    """Authoritative, independently revalidated reporting handoff bundle for Report Generator.

    Exposes read-only `MappingProxyType` views over accepted findings and authorized evidence.
    Public `validate_chart_spec()`, `validate_candidate_report()`,
    `validate_and_assemble_report()`, and `build_deterministic_non_answer_report()` still
    independently re-verify handoff provenance against the active `AnalyticalToolContext`.
    """

    question_input: InvestigationQuestionInput
    dataset_context: BoundedDatasetContext
    validated_plan: ValidatedInvestigationPlan
    reanalysis_plan: ValidatedInvestigationPlan | None
    analyst_results: tuple[DataAnalystStageResult, ...]
    verification_result: VerificationAnalystStageResult
    bundle: AcceptedFindingsBundle
    accepted_findings_by_ref: Mapping[tuple[int, str], IndexedVerifiedFinding]
    authorized_evidence_by_id: Mapping[str, EvidenceRecord]


def _fail_integrity(reason: str, message: str, **extra: Any) -> OrchestrationIntegrityError:
    details: dict[str, Any] = {"reason": reason}
    for key, val in extra.items():
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            details[key] = val
    err = OrchestrationIntegrityError(message, details=details)
    err.__cause__ = None
    err.__context__ = None
    return err


def _fail_input(reason: str, message: str) -> OrchestrationInputError:
    err = OrchestrationInputError(message, details={"reason": reason})
    err.__cause__ = None
    err.__context__ = None
    return err


def _fail_state(reason: str, message: str) -> OrchestrationStateError:
    err = OrchestrationStateError(message, details={"reason": reason})
    err.__cause__ = None
    err.__context__ = None
    return err


def _fail_verification(reason: str, message: str) -> OrchestrationVerificationError:
    err = OrchestrationVerificationError(message, details={"reason": reason})
    err.__cause__ = None
    err.__context__ = None
    return err


def _normalize_caveat_key(text: str) -> str:
    return " ".join(text.strip().split()).casefold()


def _extract_sql_order_by_columns(executed_query: str) -> tuple[str, ...]:
    """Extract ordered column/alias names from the top-level SQL ORDER BY clause via SQLGlot."""
    if not isinstance(executed_query, str) or not executed_query.strip():
        return ()
    try:
        parsed = sqlglot.parse_one(executed_query, read="duckdb")
    except Exception:
        return ()
    if not isinstance(parsed, exp.Select):
        return ()
    order_clause = parsed.args.get("order")
    if not isinstance(order_clause, exp.Order):
        return ()

    # Map normalized projection SQL back to output alias/column name for ORDER BY expressions.
    alias_by_expr_sql: dict[str, str] = {}
    for proj in parsed.expressions:
        if isinstance(proj, exp.Alias):
            alias_name = proj.alias
            if alias_name:
                alias_by_expr_sql[proj.this.sql(dialect="duckdb")] = alias_name
        elif isinstance(proj, exp.Column) and proj.name:
            alias_by_expr_sql[proj.sql(dialect="duckdb")] = proj.name

    ordered_cols: list[str] = []
    for ordered in order_clause.expressions:
        if not isinstance(ordered, exp.Ordered):
            continue
        expr = ordered.this
        name: str | None = None
        if isinstance(expr, exp.Column) and expr.name:
            name = expr.name
        else:
            name = alias_by_expr_sql.get(expr.sql(dialect="duckdb"))
        if name and name not in ordered_cols:
            ordered_cols.append(name)
    return tuple(ordered_cols)


def _query_has_filter_clause(executed_query: str) -> bool:
    """Return True if the executed SQL query includes a WHERE or HAVING filter clause."""
    if not isinstance(executed_query, str) or not executed_query.strip():
        return False
    try:
        parsed = sqlglot.parse_one(executed_query, read="duckdb")
    except Exception:
        return False
    if not isinstance(parsed, exp.Select):
        return False
    return parsed.args.get("where") is not None or parsed.args.get("having") is not None


def _revalidate_verification_result_structure(
    raw_verification: Any,
) -> tuple[VerificationAnalystStageResult, ValidatedVerificationAssessment]:
    """Independently revalidate detached VerificationAnalystStageResult structure (anti-bypass)."""
    if type(raw_verification) is not VerificationAnalystStageResult:
        raise _fail_input(
            "invalid_verification_result_type",
            "verification_result must be a validated VerificationAnalystStageResult instance.",
        )

    res_payload, res_err = _extract_strict_model_payload(
        raw_verification, VerificationAnalystStageResult
    )
    if res_err is not None or res_payload is None:
        raise _fail_integrity(
            "corrupt_reporting_handoff",
            "VerificationAnalystStageResult failed strict structural integrity validation.",
        )
    for tuple_field in ("accepted_verified_findings", "evidence_references", "evidence_records"):
        if not isinstance(res_payload.get(tuple_field), tuple):
            raise _fail_integrity(
                "corrupt_reporting_handoff",
                "VerificationAnalystStageResult collection fields must be immutable tuples.",
            )

    assess_payload = _extract_strict_node(
        res_payload.get("assessment"),
        ValidatedVerificationAssessment,
        reason="corrupt_reporting_handoff",
    )
    for a_tuple_field in (
        "accepted_finding_refs",
        "excluded_findings",
        "identified_gaps",
        "identified_limitations",
    ):
        if not isinstance(assess_payload.get(a_tuple_field), tuple):
            raise _fail_integrity(
                "corrupt_reporting_handoff",
                "ValidatedVerificationAssessment collection fields must be immutable tuples.",
            )

    rebuilt_accepted_refs: list[FindingRef] = []
    for raw_ref in assess_payload["accepted_finding_refs"]:
        ref_payload = _extract_strict_node(raw_ref, FindingRef, reason="corrupt_reporting_handoff")
        try:
            rebuilt_accepted_refs.append(FindingRef.model_validate(ref_payload))
        except ValidationError:
            raise _fail_integrity(
                "corrupt_reporting_handoff",
                "Accepted FindingRef failed independent schema revalidation.",
            ) from None

    rebuilt_excluded: list[ExcludedFindingEntry] = []
    for raw_excl in assess_payload["excluded_findings"]:
        excl_payload = _extract_strict_node(
            raw_excl, ExcludedFindingEntry, reason="corrupt_reporting_handoff"
        )
        ref_payload = _extract_strict_node(
            excl_payload.get("finding_ref"), FindingRef, reason="corrupt_reporting_handoff"
        )
        try:
            clean_ref = FindingRef.model_validate(ref_payload)
            rebuilt_excluded.append(
                ExcludedFindingEntry.model_validate(
                    {"finding_ref": clean_ref, "reason": excl_payload["reason"]}
                )
            )
        except ValidationError:
            raise _fail_integrity(
                "corrupt_reporting_handoff",
                "ExcludedFindingEntry failed independent schema revalidation.",
            ) from None

    adm_payload = _extract_strict_node(
        assess_payload.get("admission_decision"),
        ReAnalysisAdmissionDecision,
        reason="corrupt_reporting_handoff",
    )
    for adm_tuple_field in ("denial_reasons", "denial_messages", "admitted_stage_tools"):
        if not isinstance(adm_payload.get(adm_tuple_field), tuple):
            raise _fail_integrity(
                "corrupt_reporting_handoff",
                "ReAnalysisAdmissionDecision collection fields must be immutable tuples.",
            )
    try:
        clean_admission = ReAnalysisAdmissionDecision.model_validate(adm_payload)
    except ValidationError:
        raise _fail_integrity(
            "corrupt_reporting_handoff",
            "ReAnalysisAdmissionDecision failed independent schema revalidation.",
        ) from None

    metrics_payload = _extract_strict_node(
        res_payload.get("metrics"), VerifierStageMetrics, reason="corrupt_reporting_handoff"
    )
    pc_payload = _extract_strict_node(
        metrics_payload.get("provider_counters"),
        ProviderRequestCounters,
        reason="corrupt_reporting_handoff",
    )
    try:
        clean_pc = ProviderRequestCounters.model_validate(pc_payload)
        metrics_rebuilt = dict(metrics_payload)
        metrics_rebuilt["provider_counters"] = clean_pc
        clean_metrics = VerifierStageMetrics.model_validate(metrics_rebuilt)
    except ValidationError:
        raise _fail_integrity(
            "corrupt_reporting_handoff",
            "VerifierStageMetrics failed independent schema revalidation.",
        ) from None

    try:
        clean_assessment = ValidatedVerificationAssessment.model_validate(
            {
                "current_round": assess_payload["current_round"],
                "dataset_fingerprint": assess_payload["dataset_fingerprint"],
                "dataset_profile_id": assess_payload["dataset_profile_id"],
                "candidate_decision": assess_payload["candidate_decision"],
                "effective_decision": assess_payload["effective_decision"],
                "accepted_finding_refs": tuple(rebuilt_accepted_refs),
                "excluded_findings": tuple(rebuilt_excluded),
                "relevance_assessment": assess_payload["relevance_assessment"],
                "methodology_assessment": assess_payload["methodology_assessment"],
                "completeness_assessment": assess_payload["completeness_assessment"],
                "causal_overclaim_detected": assess_payload["causal_overclaim_detected"],
                "identified_gaps": assess_payload["identified_gaps"],
                "identified_limitations": assess_payload["identified_limitations"],
                "validated_reanalysis_request": assess_payload["validated_reanalysis_request"],
                "admission_decision": clean_admission,
                "semantic_verification_notice": assess_payload["semantic_verification_notice"],
            }
        )
    except ValidationError:
        raise _fail_integrity(
            "corrupt_reporting_handoff",
            "ValidatedVerificationAssessment failed independent schema revalidation.",
        ) from None

    # Validate outer VerificationAnalystStageResult fields while keeping raw evidence/findings
    # ready for authoritative cross-checking against AnalyticalToolContext below.
    try:
        clean_result = VerificationAnalystStageResult.model_validate(
            {
                "question": res_payload["question"],
                "current_round": res_payload["current_round"],
                "dataset_fingerprint": res_payload["dataset_fingerprint"],
                "dataset_profile_id": res_payload["dataset_profile_id"],
                "assessment": clean_assessment,
                "accepted_verified_findings": res_payload["accepted_verified_findings"],
                "evidence_references": res_payload["evidence_references"],
                "evidence_records": res_payload["evidence_records"],
                "metrics": clean_metrics,
            }
        )
    except ValidationError:
        raise _fail_integrity(
            "corrupt_reporting_handoff",
            "VerificationAnalystStageResult failed independent cross-field revalidation.",
        ) from None

    return clean_result, clean_assessment


def revalidate_reporting_handoff(
    question: str | InvestigationQuestionInput,
    validated_plan: ValidatedInvestigationPlan,
    analyst_results: DataAnalystStageResult | Sequence[DataAnalystStageResult],
    verification_result: VerificationAnalystStageResult,
    *,
    tool_context: AnalyticalToolContext,
    reanalysis_plan: ValidatedInvestigationPlan | None = None,
    config: ReporterStageConfig | None = None,
) -> RevalidatedReportingHandoff:
    """Independently revalidate the complete Phase 3.5 reporting handoff against `tool_context`.

    Authoritative Checks Performed (Zero LLM Calls, Zero Tool Execution):
    1. Revalidates `question`, `validated_plan`, optional Round 2 `reanalysis_plan`, and all
       detached `DataAnalystStageResult`s against active `AnalyticalToolContext` via Phase 3.4
       `revalidate_analyst_handoff()` (re-verifying every finding with 0.0 float tolerance).
    2. Independently revalidates detached `VerificationAnalystStageResult` and nested
       `ValidatedVerificationAssessment`, `ReAnalysisAdmissionDecision`, and `VerifierStageMetrics`
       against `model_construct`/`model_copy` bypasses and nested mutations.
    3. Rejects unresolved admitted re-analysis decisions (`effective_decision='request_reanalysis'`
       or `admission_decision.admitted=True`) fail-closed (`unresolved_admitted_reanalysis`).
    4. Verifies exact alignment between `assessment.accepted_finding_refs`,
       `verification_result.accepted_verified_findings`, and authoritative findings from
       `analyst_handoff`; ensures rejected, excluded, and omitted findings NEVER enter
       `AcceptedFindingsBundle`.
    5. Verifies every detached `EvidenceRecord` and `EvidenceReferenceSummary` against active
       `AnalyticalToolContext` (defeating row/warning/metadata mutations and substituted evidence).
    6. Reconstructs authoritative answerability (`answer_status`, `answer_completeness`),
       mandatory deterministic limitations (failing closed if tampered/missing or exceeding
       capacity), and canonical `data_quality_observations`.

    Trusted-Input Provenance Boundary:
    - Authoritative `AnalyticalToolContext` validates dataset metadata, evidence integrity,
      numerical findings, and cross-stage consistency (catching partial/inconsistent tampering
      of findings, evidence, decisions, metrics, or mandatory caveats).
    - Because `AnalyticalToolContext` retains executed evidence rather than Verification
      Analyst LLM selections, detached validation cannot distinguish a coherently fabricated
      `VerificationAnalystStageResult` (where ALL nested assessment, finding, evidence, and
      caveat fields were replaced consistently in-process) from a prior Verifier run without
      cryptographic signing or a global registry. Callers (including the Phase 3.6 Flow) MUST
      pass the unmodified `VerificationAnalystStageResult` returned directly by
      `run_verification_analyst_stage()`.
    """
    validated_config = revalidate_reporter_stage_config(config)
    active_context = _require_active_tool_context(tool_context)

    verifier_cfg = VerifierStageConfig(
        max_context_payload_bytes=validated_config.max_context_payload_bytes,
        max_plan_steps=validated_config.max_plan_steps,
        max_reanalysis_steps=validated_config.max_reanalysis_steps,
        enabled_tools=validated_config.enabled_tools,
        allow_supporting_inspect_schema=validated_config.allow_supporting_inspect_schema,
    )
    analyst_handoff = revalidate_analyst_handoff(
        question,
        validated_plan,
        analyst_results,
        tool_context=active_context,
        config=verifier_cfg,
        reanalysis_plan=reanalysis_plan,
    )

    clean_ver_result, clean_assessment = _revalidate_verification_result_structure(
        verification_result
    )

    # Check question, round, and dataset identity alignment.
    if clean_ver_result.question != analyst_handoff.question_input.question:
        raise _fail_integrity(
            "handoff_question_mismatch",
            "VerificationAnalystStageResult question does not match investigation question.",
        )
    if clean_ver_result.current_round != analyst_handoff.current_round:
        raise _fail_integrity(
            "corrupt_reporting_handoff",
            "VerificationAnalystStageResult current_round does not match Analyst handoff round.",
        )
    if (
        clean_ver_result.dataset_fingerprint != analyst_handoff.dataset_context.dataset_fingerprint
        or clean_ver_result.dataset_profile_id != analyst_handoff.dataset_context.dataset_profile_id
    ):
        raise _fail_integrity(
            "evidence_dataset_mismatch",
            "VerificationAnalystStageResult dataset identity does not match active dataset.",
        )

    # Reject unresolved admitted re-analysis decisions at the reporting boundary.
    if (
        clean_assessment.effective_decision is VerificationDecision.REQUEST_REANALYSIS
        or clean_assessment.admission_decision.admitted
    ):
        raise _fail_state(
            "unresolved_admitted_reanalysis",
            "Report Generator cannot finalize an unresolved admitted re-analysis decision; "
            "complete the admitted re-analysis round or deny re-analysis first.",
        )

    # Verify final assessment decision, admission status, and re-analysis request consistency.
    if clean_assessment.candidate_decision is VerificationDecision.REQUEST_REANALYSIS:
        if clean_assessment.admission_decision.status is not ReAnalysisAdmissionStatus.DENIED:
            raise _fail_integrity(
                "invalid_final_assessment_decision",
                "Downgraded REQUEST_REANALYSIS assessment must carry DENIED admission status.",
            )
        if clean_assessment.validated_reanalysis_request is None:
            raise _fail_integrity(
                "invalid_final_assessment_decision",
                "Denied REQUEST_REANALYSIS assessment must preserve validated_reanalysis_request.",
            )
        _revalidate_validated_reanalysis_request(
            clean_assessment.validated_reanalysis_request,
            active_context=active_context,
            validated_config=verifier_cfg,
        )
        expected_downgrade = (
            VerificationDecision.ACCEPT
            if len(clean_assessment.accepted_finding_refs) > 0
            else VerificationDecision.INSUFFICIENT_EVIDENCE
        )
        if clean_assessment.effective_decision is not expected_downgrade:
            raise _fail_integrity(
                "invalid_final_assessment_decision",
                "Denied REQUEST_REANALYSIS effective_decision does not match accepted findings.",
            )
    else:
        if clean_assessment.effective_decision is not clean_assessment.candidate_decision:
            raise _fail_integrity(
                "invalid_final_assessment_decision",
                "Non-reanalysis assessment effective_decision must match candidate_decision.",
            )
        if (
            clean_assessment.admission_decision.status
            is not ReAnalysisAdmissionStatus.NOT_REQUESTED
            or clean_assessment.validated_reanalysis_request is not None
        ):
            raise _fail_integrity(
                "invalid_final_assessment_decision",
                "Non-reanalysis assessment cannot carry re-analysis request or admission status.",
            )

    if (
        clean_assessment.effective_decision is VerificationDecision.ACCEPT
        and len(clean_assessment.accepted_finding_refs) == 0
    ):
        raise _fail_integrity(
            "invalid_final_assessment_decision",
            "Effective ACCEPT assessment requires at least one accepted verified finding.",
        )

    # Verify VerificationAnalystStageResult review-count metrics match analyst_handoff.
    expected_reviewed_findings = len(analyst_handoff.verified_findings_by_ref)
    expected_reviewed_rejections = sum(
        len(res.verification.rejected_claims) for res in analyst_handoff.analyst_results
    )
    if (
        clean_ver_result.metrics.verified_findings_reviewed != expected_reviewed_findings
        or clean_ver_result.metrics.rejected_claims_reviewed != expected_reviewed_rejections
    ):
        raise _fail_integrity(
            "corrupt_reporting_handoff",
            "VerificationAnalystStageResult review counts diverged from Analyst handoff.",
        )

    # Verify every accepted & excluded FindingRef exists in authoritative analyst_handoff.
    all_valid_refs = analyst_handoff.verified_findings_by_ref
    for ref in clean_assessment.accepted_finding_refs:
        if ref.as_tuple() not in all_valid_refs:
            raise _fail_integrity(
                "invalid_finding_reference",
                "Verification assessment accepted a finding reference absent from Analyst handoff.",
            )
    for excl in clean_assessment.excluded_findings:
        if excl.finding_ref.as_tuple() not in all_valid_refs:
            raise _fail_integrity(
                "invalid_finding_reference",
                "Verification assessment excluded a finding reference absent from Analyst handoff.",
            )

    # Verify every accepted_verified_finding matches authoritative reconstructed finding exactly!
    accepted_findings: list[IndexedVerifiedFinding] = []
    accepted_by_ref: dict[tuple[int, str], IndexedVerifiedFinding] = {}
    for idx, (ref, detached_item) in enumerate(
        zip(
            clean_assessment.accepted_finding_refs,
            clean_ver_result.accepted_verified_findings,
            strict=True,
        )
    ):
        auth_item = all_valid_refs[ref.as_tuple()]
        df = detached_item.finding
        af = auth_item.finding
        if (
            detached_item.round_number != auth_item.round_number
            or detached_item.finding_id != auth_item.finding_id
            or detached_item.claim_index != auth_item.claim_index
            or df.claim_type != af.claim_type
            or df.label != af.label
            or df.evidence_id != af.evidence_id
            or df.operation_type != af.operation_type
            or df.column != af.column
            or df.row_index != af.row_index
            or df.row_key_column != af.row_key_column
            or not _strict_values_equal(df.row_key_value, af.row_key_value)
            or df.rank_direction != af.rank_direction
            or df.ranking_scope != af.ranking_scope
            or df.value_type != af.value_type
            or not _strict_values_equal(df.verified_value, af.verified_value)
            or df.rendered_statement != af.rendered_statement
            or df.evidence_truncated != af.evidence_truncated
            or df.evidence_warnings != af.evidence_warnings
            or df.precision_limitations != af.precision_limitations
        ):
            raise _fail_integrity(
                "forged_verified_finding",
                "VerificationAnalystStageResult accepted finding diverged from authoritative "
                "reconstructed evidence.",
                claim_index=idx,
            )
        accepted_findings.append(auth_item)
        accepted_by_ref[ref.as_tuple()] = auth_item

    # Verify detached evidence_records & evidence_references against active AnalyticalToolContext.
    expected_cited_ids: list[str] = []
    for item in accepted_findings:
        eid = item.finding.evidence_id
        if eid not in expected_cited_ids:
            expected_cited_ids.append(eid)

    detached_ev_ids = [rec.evidence_id for rec in clean_ver_result.evidence_records]
    if set(detached_ev_ids) != set(expected_cited_ids):
        raise _fail_integrity(
            "forged_evidence_reference",
            "VerificationAnalystStageResult evidence_records do not align with accepted findings.",
        )

    authorized_evidence_by_id: dict[str, EvidenceRecord] = {}
    rebuilt_ev_records: list[EvidenceRecord] = []
    rebuilt_ev_refs: list[EvidenceReferenceSummary] = []

    for idx, (raw_rec, raw_ref) in enumerate(
        zip(
            clean_ver_result.evidence_records,
            clean_ver_result.evidence_references,
            strict=True,
        )
    ):
        try:
            rec_payload = AnalyticalToolContext._extract_verified_evidence_payload(raw_rec)
            detached_rec = EvidenceRecord.model_validate(rec_payload)
        except Exception:
            raise _fail_integrity(
                "mutated_evidence_snapshot",
                "Detached reporting EvidenceRecord failed structural integrity validation.",
                claim_index=idx,
            ) from None

        raw_auth_ev = active_context.get_evidence(detached_rec.evidence_id)
        if raw_auth_ev is None:
            raise _fail_integrity(
                "missing_authoritative_evidence",
                "Accepted evidence is missing from active AnalyticalToolContext.",
                claim_index=idx,
            )
        auth_ev = _verify_authoritative_evidence_integrity(
            raw_auth_ev,
            expected_evidence_id=detached_rec.evidence_id,
            context=active_context,
            claim_index=idx,
            fatal_on_dataset_mismatch=True,
        )

        if detached_rec.model_dump(mode="json") != auth_ev.model_dump(mode="json"):
            raise _fail_integrity(
                "mutated_evidence_snapshot",
                "Detached reporting EvidenceRecord diverged from authoritative stored record.",
                claim_index=idx,
            )

        expected_ref = EvidenceReferenceSummary(
            evidence_id=auth_ev.evidence_id,
            operation_type=auth_ev.operation_type,
            dataset_fingerprint=auth_ev.dataset_fingerprint,
            dataset_profile_id=auth_ev.dataset_profile_id,
            query_fingerprint=auth_ev.query_fingerprint,
            returned_row_count=auth_ev.result.returned_row_count,
            truncated=auth_ev.result.truncated,
            warnings=list(auth_ev.warnings),
            precision_limitations=list(auth_ev.precision_limitations),
        )
        if raw_ref.model_dump(mode="json") != expected_ref.model_dump(mode="json"):
            raise _fail_integrity(
                "forged_evidence_reference",
                "Detached EvidenceReferenceSummary diverged from authoritative EvidenceRecord.",
                claim_index=idx,
            )

        authorized_evidence_by_id[auth_ev.evidence_id] = auth_ev
        rebuilt_ev_records.append(auth_ev.model_copy(deep=True))
        rebuilt_ev_refs.append(expected_ref)

    # Derive authoritative answerability status & completeness (NEVER model-promoted).
    has_unanswered = any(bool(res.unanswered_aspects) for res in analyst_handoff.analyst_results)
    was_reanalysis_denied = (
        clean_assessment.candidate_decision is VerificationDecision.REQUEST_REANALYSIS
        and clean_assessment.admission_decision.status is ReAnalysisAdmissionStatus.DENIED
    )
    if clean_assessment.effective_decision is VerificationDecision.ACCEPT:
        answer_status = ReportAnswerStatus.ANSWERED
        if clean_assessment.identified_gaps or has_unanswered or was_reanalysis_denied:
            answer_completeness = ReportAnswerCompleteness.PARTIAL
        else:
            answer_completeness = ReportAnswerCompleteness.COMPLETE
    else:
        answer_status = ReportAnswerStatus.INSUFFICIENT_EVIDENCE
        answer_completeness = ReportAnswerCompleteness.INSUFFICIENT

    # Reconstruct mandatory deterministic caveats in strict priority order and confirm
    # VerificationAnalystStageResult has not been tampered with to strip mandatory caveats.
    expected_from_verifier: list[str] = []
    mandatory_limitations: list[str] = []
    seen_mandatory: set[str] = set()

    if was_reanalysis_denied:
        for msg in clean_assessment.admission_decision.denial_messages:
            caveat = f"Re-analysis denied: {msg}"
            expected_from_verifier.append(caveat)
            _append_unique_bounded(
                mandatory_limitations,
                seen_mandatory,
                caveat,
                max_items=MAX_REPORT_DETERMINISTIC_LIMITATIONS,
                fail_on_overflow=True,
            )

    if clean_assessment.causal_overclaim_detected:
        expected_from_verifier.append(_CAUSAL_OVERCLAIM_CAVEAT)
        _append_unique_bounded(
            mandatory_limitations,
            seen_mandatory,
            _CAUSAL_OVERCLAIM_CAVEAT,
            max_items=MAX_REPORT_DETERMINISTIC_LIMITATIONS,
            fail_on_overflow=True,
        )

    if clean_assessment.effective_decision is VerificationDecision.ACCEPT and (
        bool(clean_assessment.identified_gaps) or has_unanswered
    ):
        expected_from_verifier.append(_PARTIAL_COMPLETENESS_CAVEAT)

    if answer_status is ReportAnswerStatus.INSUFFICIENT_EVIDENCE:
        status_caveat = (
            _INSUFFICIENT_PARTIAL_FINDINGS_CAVEAT
            if accepted_findings
            else _INSUFFICIENT_NO_FINDINGS_CAVEAT
        )
        _append_unique_bounded(
            mandatory_limitations,
            seen_mandatory,
            status_caveat,
            max_items=MAX_REPORT_DETERMINISTIC_LIMITATIONS,
            fail_on_overflow=True,
        )
    elif answer_completeness is ReportAnswerCompleteness.PARTIAL:
        _append_unique_bounded(
            mandatory_limitations,
            seen_mandatory,
            _PARTIAL_COMPLETENESS_CAVEAT,
            max_items=MAX_REPORT_DETERMINISTIC_LIMITATIONS,
            fail_on_overflow=True,
        )

    for res in analyst_handoff.analyst_results:
        for lim in res.verification.deterministic_limitations:
            expected_from_verifier.append(lim)
            _append_unique_bounded(
                mandatory_limitations,
                seen_mandatory,
                lim,
                max_items=MAX_REPORT_DETERMINISTIC_LIMITATIONS,
                fail_on_overflow=True,
            )

    # Confirm mandatory Phase 3.4 caveats were not stripped from assessment.identified_limitations.
    present_verifier_lim_keys = {
        _normalize_caveat_key(lim) for lim in clean_assessment.identified_limitations
    }
    for req_lim in expected_from_verifier:
        clean_req = " ".join(req_lim.strip().split())
        if len(clean_req) > 400:
            clean_req = clean_req[:397] + "..."
        if clean_req.casefold() not in present_verifier_lim_keys:
            raise _fail_integrity(
                "missing_mandatory_limitations",
                "VerificationAnalystStageResult is missing mandatory deterministic limitations.",
            )

    # Propagate any accepted-evidence warnings/precision/truncation caveats not already present.
    for ev in rebuilt_ev_records:
        if ev.result.truncated:
            _append_unique_bounded(
                mandatory_limitations,
                seen_mandatory,
                f"Evidence {ev.evidence_id} result was truncated by engine row limits.",
                max_items=MAX_REPORT_DETERMINISTIC_LIMITATIONS,
                fail_on_overflow=True,
            )
        for warning in ev.warnings:
            _append_unique_bounded(
                mandatory_limitations,
                seen_mandatory,
                f"Evidence {ev.evidence_id} warning: {warning}",
                max_items=MAX_REPORT_DETERMINISTIC_LIMITATIONS,
                fail_on_overflow=True,
            )
        for prec in ev.precision_limitations:
            _append_unique_bounded(
                mandatory_limitations,
                seen_mandatory,
                f"Evidence {ev.evidence_id} precision limitation: {prec}",
                max_items=MAX_REPORT_DETERMINISTIC_LIMITATIONS,
                fail_on_overflow=True,
            )

    # Segregate unverified model-generated limitations carried from the Verification Analyst.
    unverified_verifier_lims: list[str] = []
    seen_unver: set[str] = set()
    for lim in clean_assessment.identified_limitations:
        folded = _normalize_caveat_key(lim)
        if folded in seen_mandatory or folded in seen_unver:
            continue
        seen_unver.add(folded)
        unverified_verifier_lims.append(lim)

    verifier_commentary = BoundedUnverifiedVerifierSummary(
        relevance_assessment=clean_assessment.relevance_assessment,
        methodology_assessment=clean_assessment.methodology_assessment,
        completeness_assessment=clean_assessment.completeness_assessment,
        causal_overclaim_detected=clean_assessment.causal_overclaim_detected,
        identified_gaps=clean_assessment.identified_gaps,
        unverified_limitations=tuple(unverified_verifier_lims),
    )

    bundle = AcceptedFindingsBundle(
        question=analyst_handoff.question_input.question,
        dataset_fingerprint=analyst_handoff.dataset_context.dataset_fingerprint,
        dataset_profile_id=analyst_handoff.dataset_context.dataset_profile_id,
        rounds_analyzed=analyst_handoff.current_round,
        effective_verification_decision=clean_assessment.effective_decision,
        answer_status=answer_status,
        answer_completeness=answer_completeness,
        accepted_verified_findings=tuple(accepted_findings),
        evidence_references=tuple(rebuilt_ev_refs),
        evidence_records=tuple(rebuilt_ev_records),
        data_quality_observations=analyst_handoff.dataset_context.quality_warnings,
        mandatory_deterministic_limitations=tuple(mandatory_limitations),
        unverified_verifier_commentary=verifier_commentary,
    )

    # Reconstruct clean VerificationAnalystStageResult with fresh deep copies.
    rebuilt_ver_result = VerificationAnalystStageResult(
        question=clean_ver_result.question,
        current_round=clean_ver_result.current_round,
        dataset_fingerprint=clean_ver_result.dataset_fingerprint,
        dataset_profile_id=clean_ver_result.dataset_profile_id,
        assessment=clean_assessment,
        accepted_verified_findings=tuple(accepted_findings),
        evidence_references=tuple(rebuilt_ev_refs),
        evidence_records=tuple(rec.model_copy(deep=True) for rec in rebuilt_ev_records),
        metrics=clean_ver_result.metrics,
    )

    return RevalidatedReportingHandoff(
        question_input=analyst_handoff.question_input,
        dataset_context=analyst_handoff.dataset_context,
        validated_plan=analyst_handoff.validated_plan,
        reanalysis_plan=analyst_handoff.reanalysis_plan,
        analyst_results=analyst_handoff.analyst_results,
        verification_result=rebuilt_ver_result,
        bundle=bundle,
        accepted_findings_by_ref=MappingProxyType(accepted_by_ref),
        authorized_evidence_by_id=MappingProxyType(authorized_evidence_by_id),
    )


def _check_reporting_handoff_structure(handoff: Any) -> RevalidatedReportingHandoff:
    """Verify structural consistency of a `RevalidatedReportingHandoff` (without tool_context)."""
    if type(handoff) is not RevalidatedReportingHandoff:
        raise _fail_input(
            "invalid_reporting_handoff",
            "handoff must be a RevalidatedReportingHandoff returned by "
            "revalidate_reporting_handoff().",
        )
    if type(handoff.bundle) is not AcceptedFindingsBundle:
        raise _fail_integrity(
            "corrupt_reporting_handoff",
            "RevalidatedReportingHandoff bundle must be an AcceptedFindingsBundle.",
        )
    bundle_payload, bundle_err = _extract_strict_model_payload(
        handoff.bundle, AcceptedFindingsBundle
    )
    if bundle_err is not None or bundle_payload is None:
        raise _fail_integrity(
            "corrupt_reporting_handoff",
            "RevalidatedReportingHandoff bundle failed strict structural integrity validation.",
        )
    for b_tuple_field in (
        "accepted_verified_findings",
        "evidence_references",
        "evidence_records",
        "data_quality_observations",
        "mandatory_deterministic_limitations",
    ):
        if not isinstance(bundle_payload.get(b_tuple_field), tuple):
            raise _fail_integrity(
                "corrupt_reporting_handoff",
                "AcceptedFindingsBundle collection fields must be immutable tuples.",
            )
    try:
        AcceptedFindingsBundle.model_validate(bundle_payload)
    except ValidationError:
        raise _fail_integrity(
            "corrupt_reporting_handoff",
            "AcceptedFindingsBundle failed independent schema revalidation.",
        ) from None

    if not isinstance(handoff.accepted_findings_by_ref, MappingProxyType) or not isinstance(
        handoff.authorized_evidence_by_id, MappingProxyType
    ):
        raise _fail_integrity(
            "corrupt_reporting_handoff",
            "RevalidatedReportingHandoff mappings must be read-only MappingProxyType views.",
        )

    expected_by_ref = {
        item.composite_finding_ref: item for item in handoff.bundle.accepted_verified_findings
    }
    if dict(handoff.accepted_findings_by_ref) != expected_by_ref:
        raise _fail_integrity(
            "corrupt_reporting_handoff",
            "RevalidatedReportingHandoff accepted_findings_by_ref diverged from bundle.",
        )
    expected_ev_by_id = {rec.evidence_id: rec for rec in handoff.bundle.evidence_records}
    if set(handoff.authorized_evidence_by_id.keys()) != set(expected_ev_by_id.keys()):
        raise _fail_integrity(
            "corrupt_reporting_handoff",
            "RevalidatedReportingHandoff authorized_evidence_by_id diverged from bundle.",
        )
    for eid, rec in expected_ev_by_id.items():
        mapped = handoff.authorized_evidence_by_id[eid]
        if type(mapped) is not EvidenceRecord or mapped.model_dump(mode="json") != rec.model_dump(
            mode="json"
        ):
            raise _fail_integrity(
                "corrupt_reporting_handoff",
                "RevalidatedReportingHandoff evidence mapping diverged from bundle record.",
            )
    return handoff


def _reverify_handoff_against_context(
    handoff: Any,
    *,
    tool_context: AnalyticalToolContext,
    config: ReporterStageConfig,
) -> RevalidatedReportingHandoff:
    """Independently re-verify a supplied `RevalidatedReportingHandoff` against `tool_context`."""
    checked = _check_reporting_handoff_structure(handoff)
    active_context = _require_active_tool_context(tool_context)

    fresh = revalidate_reporting_handoff(
        checked.question_input,
        checked.validated_plan,
        checked.analyst_results,
        checked.verification_result,
        tool_context=active_context,
        reanalysis_plan=checked.reanalysis_plan,
        config=config,
    )
    if checked.bundle.model_dump(mode="json") != fresh.bundle.model_dump(mode="json"):
        raise _fail_integrity(
            "corrupt_reporting_handoff",
            "Supplied RevalidatedReportingHandoff bundle diverged from authoritative revalidation.",
        )
    return fresh


def _summarize_evidence_for_chart_selection(
    evidence: EvidenceRecord,
) -> BoundedChartEvidenceMetadata:
    """Build bounded structural metadata for one authorized EvidenceRecord (zero raw rows)."""
    col_metas: list[BoundedEvidenceColumnMeta] = []
    rows = evidence.result.rows
    for col in evidence.result.columns:
        non_null = 0
        null_cnt = 0
        distinct_vals: set[tuple[str, Any]] = set()
        for row in rows:
            val = row.get(col.name)
            if val is None:
                null_cnt += 1
            else:
                non_null += 1
                distinct_vals.add((type(val).__name__, val))
        col_metas.append(
            BoundedEvidenceColumnMeta(
                name=col.name,
                duckdb_type=col.duckdb_type,
                json_representation=col.json_representation,
                non_null_count=non_null,
                null_count=null_cnt,
                distinct_count=len(distinct_vals),
            )
        )

    explicit_limit = evidence.validation.explicit_limit if evidence.validation is not None else None
    ordered_by = _extract_sql_order_by_columns(evidence.executed_query)
    return BoundedChartEvidenceMetadata(
        evidence_id=evidence.evidence_id,
        operation_type=evidence.operation_type,
        returned_row_count=evidence.result.returned_row_count,
        truncated=evidence.result.truncated,
        explicit_limit=explicit_limit,
        ordered_by_columns=ordered_by,
        columns=tuple(col_metas),
        warnings=tuple(evidence.warnings),
        precision_limitations=tuple(evidence.precision_limitations),
    )


def build_bounded_report_input(
    handoff: RevalidatedReportingHandoff,
    *,
    config: ReporterStageConfig | None = None,
) -> BoundedReportInput:
    """Build bounded Report Generator input payload without raw evidence rows or CSV dumps.

    Trust Boundary:
    - Formatter that does NOT take `AnalyticalToolContext`; callers MUST pass a
      `RevalidatedReportingHandoff` obtained from `revalidate_reporting_handoff()`.
    - Verifies structural consistency of `handoff` and enforces `config.max_report_input_bytes`
      fail-closed (`OrchestrationInputError(reason="report_input_payload_exceeded")`) without
      silently dropping mandatory findings or limitations.
    """
    checked = _check_reporting_handoff_structure(handoff)
    validated_config = revalidate_reporter_stage_config(config)
    bundle = checked.bundle

    finding_views: list[BoundedVerifiedFindingView] = []
    for item in bundle.accepted_verified_findings:
        f = item.finding
        finding_views.append(
            BoundedVerifiedFindingView(
                round_number=item.round_number,
                finding_id=item.finding_id,
                claim_type=f.claim_type,
                label=f.label,
                evidence_id=f.evidence_id,
                operation_type=f.operation_type,
                column=f.column,
                row_index=f.row_index,
                row_key_column=f.row_key_column,
                row_key_value=f.row_key_value,
                rank_direction=f.rank_direction,
                ranking_scope=f.ranking_scope,
                value_type=f.value_type,
                verified_value=f.verified_value,
                rendered_statement=f.rendered_statement,
                evidence_truncated=f.evidence_truncated,
                evidence_warnings=tuple(f.evidence_warnings),
                precision_limitations=tuple(f.precision_limitations),
            )
        )

    chart_evidence_meta = tuple(
        _summarize_evidence_for_chart_selection(ev) for ev in bundle.evidence_records
    )

    bounded = BoundedReportInput(
        question=bundle.question,
        dataset_fingerprint=bundle.dataset_fingerprint,
        dataset_profile_id=bundle.dataset_profile_id,
        rounds_analyzed=bundle.rounds_analyzed,
        effective_verification_decision=bundle.effective_verification_decision,
        answer_status=bundle.answer_status,
        answer_completeness=bundle.answer_completeness,
        accepted_findings=tuple(finding_views),
        authorized_chart_evidence=chart_evidence_meta,
        data_quality_observations=bundle.data_quality_observations,
        mandatory_deterministic_limitations=bundle.mandatory_deterministic_limitations,
        unverified_verifier_commentary=bundle.unverified_verifier_commentary,
    )

    if bounded.serialized_json_bytes() > validated_config.max_report_input_bytes:
        raise _fail_input(
            "report_input_payload_exceeded",
            "Bounded report input exceeds configured UTF-8 byte payload limit.",
        )
    return bounded


# ---------------------------------------------------------------------------
# Deterministic ChartSpec validation & authoritative data extraction
# ---------------------------------------------------------------------------


def _parse_typed_chart_value(
    value: Any,
    col_meta: ResultColumn,
    *,
    require_numeric: bool = False,
) -> tuple[Any, bool]:
    """Validate one non-null cell strictly against `col_meta.json_representation`.

    Returns `(comparable_key, is_precision_sensitive)`.
    NEVER coerces `exact_int_string` or `decimal_string` to lossy `float`!
    """
    rep = col_meta.json_representation

    if rep == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise _fail_verification(
                "invalid_chart_axis_type",
                "Chart axis value does not match declared integer representation.",
            )
        return (value, False)

    if rep == "exact_int_string":
        if not isinstance(value, str) or not _EXACT_INT_STR_RE.match(value):
            raise _fail_verification(
                "invalid_chart_axis_type",
                "Chart axis value does not match exact_int_string representation.",
            )
        return (int(value), True)

    if rep == "decimal_string":
        if not isinstance(value, str) or not value.strip():
            raise _fail_verification(
                "invalid_chart_axis_type",
                "Chart axis value does not match decimal_string representation.",
            )
        try:
            dec = Decimal(value)
        except InvalidOperation:
            raise _fail_verification(
                "invalid_chart_axis_type",
                "Chart axis decimal_string value is not a valid Decimal.",
            ) from None
        if not dec.is_finite():
            raise _fail_verification(
                "non_finite_chart_value",
                "Chart axis contains a non-finite decimal value.",
            )
        return (dec, True)

    if rep == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _fail_verification(
                "invalid_chart_axis_type",
                "Chart axis value does not match declared float representation.",
            )
        fval = float(value)
        if not math.isfinite(fval):
            raise _fail_verification(
                "non_finite_chart_value",
                "Chart axis contains a non-finite float (NaN or Infinity).",
            )
        return (fval, False)

    if require_numeric:
        raise _fail_verification(
            "invalid_chart_axis_type",
            "Numeric chart axis cannot use a non-numeric evidence column.",
        )

    if rep == "iso_date":
        if not isinstance(value, str) or not _ISO_DATE_RE.match(value):
            raise _fail_verification(
                "invalid_chart_axis_type",
                "Chart axis value does not match iso_date representation.",
            )
        try:
            return (date.fromisoformat(value), False)
        except ValueError:
            raise _fail_verification(
                "invalid_chart_axis_type",
                "Chart axis contains an invalid ISO calendar date.",
            ) from None

    if rep == "iso_datetime":
        if not isinstance(value, str) or ("T" not in value and " " not in value):
            raise _fail_verification(
                "invalid_chart_axis_type",
                "Chart axis value does not match iso_datetime representation.",
            )
        try:
            return (datetime.fromisoformat(value), False)
        except ValueError:
            raise _fail_verification(
                "invalid_chart_axis_type",
                "Chart axis contains an invalid ISO-8601 datetime.",
            ) from None

    if rep == "bool":
        if not isinstance(value, bool):
            raise _fail_verification(
                "invalid_chart_axis_type",
                "Chart axis value does not match declared boolean representation.",
            )
        return (value, False)

    if rep == "str":
        if not isinstance(value, str):
            raise _fail_verification(
                "invalid_chart_axis_type",
                "Chart axis value does not match declared string representation.",
            )
        return (value, False)

    raise _fail_verification(
        "invalid_chart_axis_type",
        "Unsupported evidence column json_representation for chart axis.",
    )


def _build_neutral_chart_title(
    chart_type: ChartType,
    x_column: str,
    y_column: str,
    series_column: str | None,
) -> str:
    """Build an application-owned neutral chart title strictly from validated metadata."""
    prefix = {
        ChartType.BAR: "Bar chart",
        ChartType.LINE: "Line chart",
        ChartType.SCATTER: "Scatter plot",
    }[chart_type]
    raw = (
        f"{prefix}: {y_column} vs {x_column} by {series_column}"
        if series_column is not None
        else f"{prefix}: {y_column} by {x_column}"
    )
    return raw[:160]


def _build_neutral_report_title(
    answer_status: ReportAnswerStatus,
    answer_completeness: ReportAnswerCompleteness,
) -> str:
    """Build an application-owned neutral report title strictly from authoritative status."""
    if answer_status is ReportAnswerStatus.ANSWERED:
        if answer_completeness is ReportAnswerCompleteness.COMPLETE:
            return "Analytical Investigation Report (Answered - Complete)"
        return "Analytical Investigation Report (Answered - Partial)"
    if answer_status is ReportAnswerStatus.INSUFFICIENT_EVIDENCE:
        return "Analytical Investigation Report (Insufficient Verified Evidence)"
    if answer_status is ReportAnswerStatus.NEEDS_CLARIFICATION:
        return "Analytical Investigation Report (Clarification Required)"
    return "Analytical Investigation Report (Unsupported Question)"


def _revalidate_chart_spec_structure(chart_spec: Any) -> ChartSpec:
    """Independently revalidate a detached `ChartSpec` against bypass construction."""
    if type(chart_spec) is not ChartSpec:
        raise _fail_input("invalid_chart_spec", "chart_spec must be a validated ChartSpec.")
    payload, err = _extract_strict_model_payload(chart_spec, ChartSpec)
    if err is not None or payload is None:
        raise _fail_integrity(
            "corrupt_chart_spec",
            "ChartSpec failed strict structural integrity validation.",
        )
    if not isinstance(payload.get("scope_caveats"), tuple):
        raise _fail_integrity(
            "corrupt_chart_spec",
            "ChartSpec scope_caveats must be an immutable tuple.",
        )
    raw_pres = payload.get("unverified_presentation")
    if type(raw_pres) is not UnverifiedChartPresentation:
        raise _fail_integrity(
            "corrupt_chart_spec",
            "ChartSpec unverified_presentation must be an UnverifiedChartPresentation.",
        )
    pres_payload, pres_err = _extract_strict_model_payload(raw_pres, UnverifiedChartPresentation)
    if pres_err is not None or pres_payload is None:
        raise _fail_integrity(
            "corrupt_chart_spec",
            "ChartSpec unverified_presentation failed strict structural integrity validation.",
        )
    try:
        clean_pres = UnverifiedChartPresentation.model_validate(pres_payload)
        rebuilt = dict(payload)
        rebuilt["unverified_presentation"] = clean_pres
        return ChartSpec.model_validate(rebuilt)
    except ValidationError:
        raise _fail_integrity(
            "corrupt_chart_spec",
            "ChartSpec failed independent schema revalidation.",
        ) from None


def _validate_chart_spec_against_evidence(
    candidate_chart: Any,
    *,
    authorized_evidence_by_id: Mapping[str, EvidenceRecord],
    tool_context: AnalyticalToolContext,
    config: ReporterStageConfig,
) -> ChartSpec:
    """Validate one `CandidateChartSpec` against authoritative evidence in `tool_context`."""
    raw_payload = _extract_strict_candidate_chart_spec(candidate_chart)
    try:
        clean_chart = CandidateChartSpec.model_validate(raw_payload)
    except ValidationError:
        raise _fail_verification(
            "invalid_chart_spec",
            "Candidate chart specification failed schema validation.",
        ) from None

    if config.max_charts == 0:
        raise _fail_verification(
            "chart_spec_limit_exceeded",
            "Charts are disabled by ReporterStageConfig (max_charts=0).",
        )

    if clean_chart.evidence_id not in authorized_evidence_by_id:
        raise _fail_verification(
            "unauthorized_chart_evidence",
            "Chart specification references an evidence_id not authorized by accepted findings.",
        )

    raw_auth_ev = tool_context.get_evidence(clean_chart.evidence_id)
    if raw_auth_ev is None:
        raise _fail_integrity(
            "missing_authoritative_evidence",
            "Authorized chart evidence is missing from active AnalyticalToolContext.",
        )
    evidence = _verify_authoritative_evidence_integrity(
        raw_auth_ev,
        expected_evidence_id=clean_chart.evidence_id,
        context=tool_context,
        claim_index=0,
        fatal_on_dataset_mismatch=True,
    )

    # Truncation policy: reject engine-truncated evidence by default to prevent misleading plots.
    if evidence.result.truncated and not config.allow_truncated_chart_evidence:
        raise _fail_verification(
            "truncated_chart_evidence",
            "Chart cannot be created from engine-truncated evidence under default policy.",
        )

    if evidence.result.returned_row_count == 0 or not evidence.result.rows:
        raise _fail_verification(
            "empty_chart_evidence",
            "Chart specification references an evidence result with zero rows.",
        )

    col_map = {col.name: col for col in evidence.result.columns}
    x_col = col_map.get(clean_chart.x_column)
    y_col = col_map.get(clean_chart.y_column)
    if x_col is None or y_col is None:
        raise _fail_verification(
            "unknown_chart_column",
            "Chart specification references an x_column or y_column absent from evidence.",
        )
    series_col: ResultColumn | None = None
    if clean_chart.series_column is not None:
        series_col = col_map.get(clean_chart.series_column)
        if series_col is None:
            raise _fail_verification(
                "unknown_chart_column",
                "Chart specification references a series_column absent from evidence.",
            )

    # Check axis column type compatibility.
    if y_col.json_representation not in _NUMERIC_JSON_REPS:
        raise _fail_verification(
            "invalid_chart_axis_type",
            "Chart y_column must use an approved numeric evidence representation.",
        )

    if clean_chart.chart_type is ChartType.BAR:
        if x_col.json_representation not in _BAR_X_JSON_REPS:
            raise _fail_verification(
                "invalid_chart_axis_type",
                "Bar chart x_column must use a discrete categorical, temporal, or integer column.",
            )
    elif clean_chart.chart_type is ChartType.LINE:
        if x_col.json_representation not in _LINE_X_JSON_REPS:
            raise _fail_verification(
                "invalid_chart_axis_type",
                "Line chart x_column must use an ordered temporal or numeric column.",
            )
    elif (
        clean_chart.chart_type is ChartType.SCATTER
        and x_col.json_representation not in _NUMERIC_JSON_REPS
    ):
        raise _fail_verification(
            "invalid_chart_axis_type",
            "Scatter chart x_column must use an approved numeric evidence representation.",
        )

    if series_col is not None and series_col.json_representation not in _SERIES_JSON_REPS:
        raise _fail_verification(
            "invalid_chart_axis_type",
            "Chart series_column must use a discrete grouping representation.",
        )

    # For line charts, require explicit SQL ORDER BY on x_column so row ordering is deterministic.
    if clean_chart.chart_type is ChartType.LINE:
        ordered_cols = _extract_sql_order_by_columns(evidence.executed_query)
        if clean_chart.x_column not in ordered_cols:
            raise _fail_verification(
                "invalid_line_chart_ordering",
                "Line chart requires evidence with an explicit SQL ORDER BY on x_column.",
            )

    # Validate every cell strictly (non-finite rejection, exact types, nulls, ordering, bounds).
    valid_points = 0
    null_row_count = 0
    precision_sensitive = (
        x_col.json_representation in _PRECISION_SENSITIVE_REPS
        or y_col.json_representation in _PRECISION_SENSITIVE_REPS
    )
    distinct_series: set[Any] = set()
    seen_bar_keys: set[tuple[Any, ...]] = set()
    last_line_x_by_series: dict[Any, Any] = {}

    for row in evidence.result.rows:
        raw_x = row.get(x_col.name)
        raw_y = row.get(y_col.name)
        raw_s = row.get(series_col.name) if series_col is not None else None

        # Always inspect non-null values even if another axis cell in the same row is null,
        # so non-finite floats never slip past validation.
        x_key: Any = None
        y_key: Any = None
        s_key: Any = None
        if raw_x is not None:
            x_key, x_prec = _parse_typed_chart_value(
                raw_x,
                x_col,
                require_numeric=(clean_chart.chart_type is ChartType.SCATTER),
            )
            precision_sensitive = precision_sensitive or x_prec
        if raw_y is not None:
            y_key, y_prec = _parse_typed_chart_value(raw_y, y_col, require_numeric=True)
            precision_sensitive = precision_sensitive or y_prec
        if series_col is not None and raw_s is not None:
            s_key, _ = _parse_typed_chart_value(raw_s, series_col, require_numeric=False)

        if raw_x is None or raw_y is None or (series_col is not None and raw_s is None):
            null_row_count += 1
            continue

        valid_points += 1
        if valid_points > config.max_chart_points:
            raise _fail_verification(
                "chart_point_limit_exceeded",
                "Evidence row count exceeds maximum allowed points for one chart.",
            )

        if series_col is not None:
            distinct_series.add((type(s_key).__name__, s_key))
            if len(distinct_series) > config.max_chart_series:
                raise _fail_verification(
                    "chart_series_limit_exceeded",
                    "Distinct series count exceeds maximum allowed series for one chart.",
                )

        if clean_chart.chart_type is ChartType.BAR:
            bar_key = (
                (type(x_key).__name__, x_key, type(s_key).__name__, s_key)
                if series_col is not None
                else (type(x_key).__name__, x_key)
            )
            if bar_key in seen_bar_keys:
                raise _fail_verification(
                    "duplicate_bar_category",
                    "Bar chart evidence contains duplicate unaggregated x_column categories.",
                )
            seen_bar_keys.add(bar_key)

        if clean_chart.chart_type is ChartType.LINE:
            series_bucket = (type(s_key).__name__, s_key) if series_col is not None else None
            if series_bucket in last_line_x_by_series:
                prev_x = last_line_x_by_series[series_bucket]
                try:
                    strictly_increasing = bool(x_key > prev_x)
                except TypeError:
                    raise _fail_verification(
                        "invalid_line_chart_ordering",
                        "Line chart x_column contains incomparable mixed timezone or value types.",
                    ) from None
                if not strictly_increasing:
                    raise _fail_verification(
                        "invalid_line_chart_ordering",
                        "Line chart x_column values must be strictly increasing per series "
                        "without silent sorting.",
                    )
            last_line_x_by_series[series_bucket] = x_key

    min_points = 2 if clean_chart.chart_type in (ChartType.LINE, ChartType.SCATTER) else 1
    if valid_points < min_points:
        if null_row_count > 0:
            raise _fail_verification(
                "null_chart_axis_values",
                "Insufficient non-null plottable rows remain after excluding NULL axis values.",
            )
        raise _fail_verification(
            "empty_chart_evidence",
            f"{clean_chart.chart_type.value} chart requires at least {min_points} valid data "
            "points.",
        )

    # Assemble deterministic scope caveats (bounded).
    scope_caveats: list[str] = []
    seen_caveats: set[str] = set()
    if evidence.result.truncated:
        _append_unique_bounded(
            scope_caveats,
            seen_caveats,
            "Chart is based on engine-truncated evidence; total matching rows are unknown.",
            max_items=MAX_CHART_SCOPE_CAVEATS,
        )
    if evidence.validation is not None and evidence.validation.explicit_limit is not None:
        _append_unique_bounded(
            scope_caveats,
            seen_caveats,
            f"Chart displays up to SQL LIMIT {evidence.validation.explicit_limit} rows from "
            "the cited query result, not necessarily all dataset groups.",
            max_items=MAX_CHART_SCOPE_CAVEATS,
        )
    if _query_has_filter_clause(evidence.executed_query):
        _append_unique_bounded(
            scope_caveats,
            seen_caveats,
            "Chart reflects a filtered query result (WHERE/HAVING), not necessarily the full "
            "dataset.",
            max_items=MAX_CHART_SCOPE_CAVEATS,
        )
    if null_row_count > 0:
        _append_unique_bounded(
            scope_caveats,
            seen_caveats,
            f"Excluded {null_row_count} row(s) containing NULL values in chart columns; "
            "NULLs are not imputed or interpolated.",
            max_items=MAX_CHART_SCOPE_CAVEATS,
        )
    if precision_sensitive:
        _append_unique_bounded(
            scope_caveats,
            seen_caveats,
            "Axis uses exact string representation (exact_int_string/decimal_string) to "
            "prevent IEEE-754 float64 precision loss.",
            max_items=MAX_CHART_SCOPE_CAVEATS,
        )
    for prec in evidence.precision_limitations:
        _append_unique_bounded(scope_caveats, seen_caveats, prec, max_items=MAX_CHART_SCOPE_CAVEATS)
    for warn in evidence.warnings:
        _append_unique_bounded(scope_caveats, seen_caveats, warn, max_items=MAX_CHART_SCOPE_CAVEATS)

    auth_title = _build_neutral_chart_title(
        clean_chart.chart_type,
        x_col.name,
        y_col.name,
        series_col.name if series_col is not None else None,
    )
    presentation = UnverifiedChartPresentation(
        suggested_title=clean_chart.title,
        suggested_x_label=clean_chart.x_label,
        suggested_y_label=clean_chart.y_label,
        suggested_description=clean_chart.description,
        unverified_presentation_notice=UNVERIFIED_PRESENTATION_NOTICE,
    )

    return ChartSpec(
        chart_id=clean_chart.chart_id,
        chart_type=clean_chart.chart_type,
        evidence_id=evidence.evidence_id,
        x_column=x_col.name,
        x_column_type=x_col.json_representation,
        y_column=y_col.name,
        y_column_type=y_col.json_representation,
        series_column=series_col.name if series_col is not None else None,
        series_column_type=series_col.json_representation if series_col is not None else None,
        authoritative_title=auth_title,
        authoritative_x_label=x_col.name,
        authoritative_y_label=y_col.name,
        point_count=valid_points,
        null_row_count=null_row_count,
        precision_sensitive=precision_sensitive,
        evidence_truncated=evidence.result.truncated,
        scope_caveats=tuple(scope_caveats),
        unverified_presentation=presentation,
    )


def validate_chart_spec(
    candidate_chart: CandidateChartSpec,
    *,
    handoff: RevalidatedReportingHandoff,
    tool_context: AnalyticalToolContext,
    config: ReporterStageConfig | None = None,
) -> ChartSpec:
    """Public deterministic validator for one `CandidateChartSpec` against active `tool_context`.

    Trust Boundary:
    - Independently re-verifies `handoff` against active `tool_context` so forged bundles or
      unauthorized evidence IDs can never validate a chart.
    - Fails closed (`OrchestrationVerificationError`) on invalid, unauthorized, non-finite,
      improperly ordered, empty, truncated (by default), or over-limit chart recommendations.
    """
    validated_config = revalidate_reporter_stage_config(config)
    fresh_handoff = _reverify_handoff_against_context(
        handoff, tool_context=tool_context, config=validated_config
    )
    return _validate_chart_spec_against_evidence(
        candidate_chart,
        authorized_evidence_by_id=fresh_handoff.authorized_evidence_by_id,
        tool_context=tool_context,
        config=validated_config,
    )


def extract_chart_data(
    chart_spec: ChartSpec,
    evidence_record: EvidenceRecord,
    *,
    expected_dataset_fingerprint: str | None = None,
    expected_dataset_profile_id: str | None = None,
) -> tuple[dict[str, Any], ...]:
    """Deterministically validate and extract typed chart points from a detached `EvidenceRecord`.

    Detached Structural Validation & Honest Trust Boundary:
    - Independently revalidates `chart_spec` and `evidence_record` against bypass construction
      and nested cell mutation, checking evidence identity, optional dataset identity, column
      names and exact `json_representation` parity, chart-type axis compatibility, truncation
      parity, explicit SQL `ORDER BY` and strictly increasing series ordering for `line` charts,
      unique unaggregated categories for `bar` charts, non-finite rejection on every row,
      precision-sensitive `exact_int_string`/`decimal_string` integrity (NEVER coerced to
      lossy float), point/null/series counts, and extraction bounds.
    - Returns fresh defensive point dicts.
    - **Honest boundary:** Detached structural validation catches corrupted, mutated, or
      mismatched inputs, but does NOT establish historical authenticity of a coherently forged
      detached `EvidenceRecord` without an active `AnalyticalToolContext`.
    - **Phase 4 rendering note:** `exact_int_string` and `decimal_string` values are returned
      losslessly as exact strings (`precision_sensitive=True`); arbitrary exact strings are NOT
      automatically safe to plot as JavaScript `Number` values and require an explicit safe
      rendering policy in Phase 4.
    """
    clean_spec = _revalidate_chart_spec_structure(chart_spec)
    if type(evidence_record) is not EvidenceRecord:
        raise _fail_input(
            "invalid_evidence_record", "evidence_record must be a validated EvidenceRecord."
        )
    try:
        rec_payload = AnalyticalToolContext._extract_verified_evidence_payload(evidence_record)
        clean_ev = EvidenceRecord.model_validate(rec_payload)
    except Exception:
        raise _fail_integrity(
            "mutated_evidence_snapshot",
            "EvidenceRecord failed detached structural integrity validation.",
        ) from None

    if clean_spec.evidence_id != clean_ev.evidence_id:
        raise _fail_integrity(
            "forged_evidence_reference",
            "ChartSpec evidence_id does not match the supplied EvidenceRecord.",
        )
    if (
        expected_dataset_fingerprint is not None
        and clean_ev.dataset_fingerprint != expected_dataset_fingerprint
    ) or (
        expected_dataset_profile_id is not None
        and clean_ev.dataset_profile_id != expected_dataset_profile_id
    ):
        raise _fail_integrity(
            "evidence_dataset_mismatch",
            "EvidenceRecord dataset identity does not match expected report dataset identity.",
        )
    if clean_ev.result.truncated != clean_spec.evidence_truncated:
        raise _fail_integrity(
            "mutated_evidence_snapshot",
            "EvidenceRecord truncation state diverged from validated ChartSpec.",
        )

    col_map = {col.name: col for col in clean_ev.result.columns}
    x_col = col_map.get(clean_spec.x_column)
    y_col = col_map.get(clean_spec.y_column)
    if x_col is None or y_col is None:
        raise _fail_integrity(
            "unknown_chart_column",
            "EvidenceRecord is missing columns referenced by ChartSpec.",
        )
    if (
        x_col.json_representation != clean_spec.x_column_type
        or y_col.json_representation != clean_spec.y_column_type
    ):
        raise _fail_integrity(
            "invalid_chart_axis_type",
            "EvidenceRecord column representations diverged from validated ChartSpec.",
        )

    series_col: ResultColumn | None = None
    if clean_spec.series_column is not None:
        series_col = col_map.get(clean_spec.series_column)
        if series_col is None:
            raise _fail_integrity(
                "unknown_chart_column",
                "EvidenceRecord is missing series_column referenced by ChartSpec.",
            )
        if series_col.json_representation != clean_spec.series_column_type:
            raise _fail_integrity(
                "invalid_chart_axis_type",
                "EvidenceRecord series_column representation diverged from validated ChartSpec.",
            )

    # Re-check chart-type axis compatibility & line ORDER BY provenance.
    if y_col.json_representation not in _NUMERIC_JSON_REPS:
        raise _fail_integrity(
            "invalid_chart_axis_type",
            "ChartSpec y_column does not use an approved numeric representation.",
        )
    if clean_spec.chart_type is ChartType.BAR and x_col.json_representation not in _BAR_X_JSON_REPS:
        raise _fail_integrity(
            "invalid_chart_axis_type",
            "Bar ChartSpec x_column does not use a valid discrete representation.",
        )
    if (
        clean_spec.chart_type is ChartType.LINE
        and x_col.json_representation not in _LINE_X_JSON_REPS
    ):
        raise _fail_integrity(
            "invalid_chart_axis_type",
            "Line ChartSpec x_column does not use an ordered temporal or numeric representation.",
        )
    if (
        clean_spec.chart_type is ChartType.SCATTER
        and x_col.json_representation not in _NUMERIC_JSON_REPS
    ):
        raise _fail_integrity(
            "invalid_chart_axis_type",
            "Scatter ChartSpec x_column does not use an approved numeric representation.",
        )
    if series_col is not None and series_col.json_representation not in _SERIES_JSON_REPS:
        raise _fail_integrity(
            "invalid_chart_axis_type",
            "ChartSpec series_column does not use a valid discrete grouping representation.",
        )
    if clean_spec.chart_type is ChartType.LINE:
        ordered_cols = _extract_sql_order_by_columns(clean_ev.executed_query)
        if clean_spec.x_column not in ordered_cols:
            raise _fail_integrity(
                "invalid_line_chart_ordering",
                "Line chart evidence is missing explicit SQL ORDER BY on x_column.",
            )

    expected_prec = (
        x_col.json_representation in _PRECISION_SENSITIVE_REPS
        or y_col.json_representation in _PRECISION_SENSITIVE_REPS
    )
    if expected_prec != clean_spec.precision_sensitive:
        raise _fail_integrity(
            "corrupt_chart_spec",
            "ChartSpec precision_sensitive flag diverged from authoritative column types.",
        )

    points: list[dict[str, Any]] = []
    null_rows = 0
    distinct_series: set[Any] = set()
    seen_bar_keys: set[tuple[Any, ...]] = set()
    last_line_x_by_series: dict[Any, Any] = {}

    for row in clean_ev.result.rows:
        raw_x = row.get(x_col.name)
        raw_y = row.get(y_col.name)
        raw_s = row.get(series_col.name) if series_col is not None else None

        x_key: Any = None
        y_key: Any = None
        s_key: Any = None
        try:
            if raw_x is not None:
                x_key, _ = _parse_typed_chart_value(
                    raw_x,
                    x_col,
                    require_numeric=(clean_spec.chart_type is ChartType.SCATTER),
                )
            if raw_y is not None:
                y_key, _ = _parse_typed_chart_value(raw_y, y_col, require_numeric=True)
            if series_col is not None and raw_s is not None:
                s_key, _ = _parse_typed_chart_value(raw_s, series_col, require_numeric=False)
        except OrchestrationVerificationError as exc:
            reason = exc.details.get("reason")
            clean_reason = reason if isinstance(reason, str) else "mutated_evidence_snapshot"
            raise _fail_integrity(
                clean_reason,
                "Detached chart evidence contained invalid or non-finite cell values.",
            ) from None

        if raw_x is None or raw_y is None or (series_col is not None and raw_s is None):
            null_rows += 1
            continue

        if len(points) >= MAX_CHART_POINTS_CEILING:
            raise _fail_integrity(
                "chart_point_limit_exceeded",
                "Detached chart evidence exceeded maximum supported point ceiling.",
            )

        if series_col is not None:
            distinct_series.add((type(s_key).__name__, s_key))
            if len(distinct_series) > MAX_CHART_SERIES_CEILING:
                raise _fail_integrity(
                    "chart_series_limit_exceeded",
                    "Detached chart evidence exceeded maximum supported series ceiling.",
                )

        if clean_spec.chart_type is ChartType.BAR:
            bar_key = (
                (type(x_key).__name__, x_key, type(s_key).__name__, s_key)
                if series_col is not None
                else (type(x_key).__name__, x_key)
            )
            if bar_key in seen_bar_keys:
                raise _fail_integrity(
                    "duplicate_bar_category",
                    "Detached bar chart evidence contains duplicate x_column categories.",
                )
            seen_bar_keys.add(bar_key)

        if clean_spec.chart_type is ChartType.LINE:
            series_bucket = (type(s_key).__name__, s_key) if series_col is not None else None
            if series_bucket in last_line_x_by_series:
                prev_x = last_line_x_by_series[series_bucket]
                try:
                    strictly_inc = bool(x_key > prev_x)
                except TypeError:
                    raise _fail_integrity(
                        "invalid_line_chart_ordering",
                        "Detached line chart x_column contains incomparable values.",
                    ) from None
                if not strictly_inc:
                    raise _fail_integrity(
                        "invalid_line_chart_ordering",
                        "Detached line chart x_column values are not strictly increasing.",
                    )
            last_line_x_by_series[series_bucket] = x_key

        if series_col is not None:
            points.append({"x": raw_x, "y": raw_y, "series": raw_s})
        else:
            points.append({"x": raw_x, "y": raw_y})

    min_points = 2 if clean_spec.chart_type in (ChartType.LINE, ChartType.SCATTER) else 1
    if (
        len(points) < min_points
        or len(points) != clean_spec.point_count
        or null_rows != clean_spec.null_row_count
    ):
        raise _fail_integrity(
            "mutated_evidence_snapshot",
            "EvidenceRecord row counts diverged from validated ChartSpec metadata.",
        )
    return tuple(points)


# ---------------------------------------------------------------------------
# Candidate report validation & deterministic final report assembly
# ---------------------------------------------------------------------------


def _validate_candidate_against_fresh_handoff(
    candidate: Any,
    *,
    fresh_handoff: RevalidatedReportingHandoff,
    tool_context: AnalyticalToolContext,
    config: ReporterStageConfig,
) -> ValidatedReportRecommendations:
    clean_candidate = revalidate_candidate_analytical_report(candidate)
    valid_accepted_refs = fresh_handoff.accepted_findings_by_ref

    # Reject unknown, rejected, excluded, omitted, or wrong-round finding references.
    ordered_refs: list[FindingRef] = []
    seen_keys: set[tuple[int, str]] = set()
    for ref in clean_candidate.referenced_finding_refs:
        key = ref.as_tuple()
        if key not in valid_accepted_refs:
            raise _fail_verification(
                "invalid_finding_reference",
                "Candidate report referenced a finding not present in the accepted findings set.",
            )
        seen_keys.add(key)
        ordered_refs.append(ref)

    # Preserve 100% of accepted authoritative findings: append any remaining accepted findings
    # in canonical accepted order so the model can never silently omit accepted findings.
    for item in fresh_handoff.bundle.accepted_verified_findings:
        key = item.composite_finding_ref
        if key not in seen_keys:
            seen_keys.add(key)
            ordered_refs.append(
                FindingRef(round_number=item.round_number, finding_id=item.finding_id)
            )

    if len(clean_candidate.chart_specs) > config.max_charts:
        raise _fail_verification(
            "chart_spec_limit_exceeded",
            "Candidate report exceeded configured max_charts limit.",
        )

    if len(fresh_handoff.bundle.accepted_verified_findings) == 0 and clean_candidate.chart_specs:
        raise _fail_verification(
            "unauthorized_chart_evidence",
            "Cannot include charts in a report with zero accepted verified findings.",
        )

    validated_charts: list[ChartSpec] = []
    for raw_chart in clean_candidate.chart_specs:
        validated_charts.append(
            _validate_chart_spec_against_evidence(
                raw_chart,
                authorized_evidence_by_id=fresh_handoff.authorized_evidence_by_id,
                tool_context=tool_context,
                config=config,
            )
        )

    return ValidatedReportRecommendations(
        candidate_report=clean_candidate,
        ordered_finding_refs=tuple(ordered_refs),
        validated_chart_specs=tuple(validated_charts),
    )


def validate_candidate_report(
    candidate: CandidateAnalyticalReport,
    *,
    handoff: RevalidatedReportingHandoff,
    tool_context: AnalyticalToolContext,
    config: ReporterStageConfig | None = None,
) -> ValidatedReportRecommendations:
    """Independently validate `CandidateAnalyticalReport` against authoritative `tool_context`.

    Trust Boundary:
    - Independently re-verifies `handoff` against active `tool_context` so forged bundles can
      never validate unauthorized findings or charts.
    - Rejects malformed/bypass candidates (`OrchestrationOutputError`) and invalid finding
      references or invalid `CandidateChartSpec`s (`OrchestrationVerificationError`).
    """
    validated_config = revalidate_reporter_stage_config(config)
    fresh_handoff = _reverify_handoff_against_context(
        handoff, tool_context=tool_context, config=validated_config
    )
    return _validate_candidate_against_fresh_handoff(
        candidate,
        fresh_handoff=fresh_handoff,
        tool_context=tool_context,
        config=validated_config,
    )


def _assemble_report_from_fresh_handoff(
    *,
    fresh_handoff: RevalidatedReportingHandoff,
    report_title: str,
    report_generation_mode: str,
    ordered_finding_refs: tuple[FindingRef, ...],
    validated_chart_specs: tuple[ChartSpec, ...],
    unverified_commentary: UnverifiedReportCommentary,
) -> FinalAnalyticalReport:
    """Deterministically assemble `FinalAnalyticalReport` from authoritative handoff state."""
    bundle = fresh_handoff.bundle
    ordered_findings = tuple(
        fresh_handoff.accepted_findings_by_ref[ref.as_tuple()] for ref in ordered_finding_refs
    )

    # Fresh defensive deep copies of retained authoritative evidence (1-to-1 with references).
    ev_records: list[EvidenceRecord] = []
    ev_refs: list[EvidenceReferenceSummary] = []
    seen_ev_ids: set[str] = set()
    for item in ordered_findings:
        eid = item.finding.evidence_id
        if eid in seen_ev_ids:
            continue
        seen_ev_ids.add(eid)
        auth_ev = fresh_handoff.authorized_evidence_by_id[eid]
        ev_records.append(auth_ev.model_copy(deep=True))
        ev_refs.append(
            EvidenceReferenceSummary(
                evidence_id=auth_ev.evidence_id,
                operation_type=auth_ev.operation_type,
                dataset_fingerprint=auth_ev.dataset_fingerprint,
                dataset_profile_id=auth_ev.dataset_profile_id,
                query_fingerprint=auth_ev.query_fingerprint,
                returned_row_count=auth_ev.result.returned_row_count,
                truncated=auth_ev.result.truncated,
                warnings=list(auth_ev.warnings),
                precision_limitations=list(auth_ev.precision_limitations),
            )
        )

    # Preserve mandatory deterministic limitations strictly ahead of any optional chart caveats
    # (never mixing unverified model-generated limitations into deterministic_limitations!).
    det_limitations: list[str] = []
    seen_lim: set[str] = set()
    for lim in bundle.mandatory_deterministic_limitations:
        _append_unique_bounded(
            det_limitations,
            seen_lim,
            lim,
            max_items=MAX_REPORT_DETERMINISTIC_LIMITATIONS,
            fail_on_overflow=True,
        )
    for chart in validated_chart_specs:
        if chart.evidence_truncated:
            _append_unique_bounded(
                det_limitations,
                seen_lim,
                f"Chart '{chart.chart_id}' uses engine-truncated evidence {chart.evidence_id}.",
                max_items=MAX_REPORT_DETERMINISTIC_LIMITATIONS,
                fail_on_overflow=True,
            )

    return FinalAnalyticalReport(
        report_title=report_title,
        question=bundle.question,
        dataset_fingerprint=bundle.dataset_fingerprint,
        dataset_profile_id=bundle.dataset_profile_id,
        rounds_analyzed=bundle.rounds_analyzed,
        effective_verification_decision=bundle.effective_verification_decision,
        answer_status=bundle.answer_status,
        answer_completeness=bundle.answer_completeness,
        report_generation_mode=report_generation_mode,  # type: ignore[arg-type]
        verified_findings=ordered_findings,
        evidence_references=tuple(ev_refs),
        evidence_records=tuple(ev_records),
        validated_chart_specs=validated_chart_specs,
        data_quality_observations=bundle.data_quality_observations,
        deterministic_limitations=tuple(det_limitations),
        unverified_commentary=unverified_commentary,
        report_verification_notice=REPORT_VERIFICATION_NOTICE,
    )


def validate_and_assemble_report(
    candidate: CandidateAnalyticalReport,
    *,
    handoff: RevalidatedReportingHandoff,
    tool_context: AnalyticalToolContext,
    config: ReporterStageConfig | None = None,
) -> FinalAnalyticalReport:
    """Validate candidate recommendations and deterministically assemble `FinalAnalyticalReport`.

    Trust Boundary:
    - Independently re-verifies `handoff` against active `tool_context`.
    - Keeps authoritative verified findings, evidence records, validated charts, data quality
      observations, answerability status, and mandatory deterministic limitations strictly
      separate from `UnverifiedReportCommentary`.
    - Never promotes model-generated prose (including numerical or causal assertions) into
      authoritative verified findings, and never allows model-generated limitations to crowd
      out mandatory deterministic caveats.
    """
    validated_config = revalidate_reporter_stage_config(config)
    fresh_handoff = _reverify_handoff_against_context(
        handoff, tool_context=tool_context, config=validated_config
    )
    recs = _validate_candidate_against_fresh_handoff(
        candidate,
        fresh_handoff=fresh_handoff,
        tool_context=tool_context,
        config=validated_config,
    )
    clean_cand = recs.candidate_report
    verifier_summary = fresh_handoff.bundle.unverified_verifier_commentary

    # Keep unverified model-generated limitations segregated (Reporter + Verifier non-mandatory).
    suggested_lims: list[str] = []
    seen_sugg: set[str] = set()
    for lim in clean_cand.suggested_limitations:
        _append_unique_bounded(suggested_lims, seen_sugg, lim, max_items=20)
    for lim in verifier_summary.unverified_limitations:
        _append_unique_bounded(suggested_lims, seen_sugg, lim, max_items=20)

    commentary = UnverifiedReportCommentary(
        suggested_title=clean_cand.title,
        executive_summary=clean_cand.executive_summary,
        methodology_summary=clean_cand.methodology_summary,
        interpretations=tuple(clean_cand.interpretations),
        suggested_limitations=tuple(suggested_lims),
        suggested_follow_ups=tuple(clean_cand.suggested_follow_ups),
        verification_gaps_unverified=verifier_summary.identified_gaps,
        causal_overclaim_flagged_by_verifier=verifier_summary.causal_overclaim_detected,
        unverified_content_notice=UNVERIFIED_COMMENTARY_NOTICE,
    )

    neutral_title = _build_neutral_report_title(
        fresh_handoff.bundle.answer_status,
        fresh_handoff.bundle.answer_completeness,
    )
    return _assemble_report_from_fresh_handoff(
        fresh_handoff=fresh_handoff,
        report_title=neutral_title,
        report_generation_mode="model_assisted",
        ordered_finding_refs=recs.ordered_finding_refs,
        validated_chart_specs=recs.validated_chart_specs,
        unverified_commentary=commentary,
    )


def build_deterministic_non_answer_report(
    handoff: RevalidatedReportingHandoff,
    *,
    tool_context: AnalyticalToolContext,
    config: ReporterStageConfig | None = None,
) -> FinalAnalyticalReport:
    """Assemble a deterministic `FinalAnalyticalReport` when zero accepted findings exist.

    Requires `answer_status == INSUFFICIENT_EVIDENCE` and zero accepted verified findings.
    Executes ZERO LLM SDK calls and ZERO analytical tools, preserving all mandatory
    deterministic limitations, data quality observations, and clearly labeled unverified
    Verification Analyst commentary.
    """
    validated_config = revalidate_reporter_stage_config(config)
    fresh_handoff = _reverify_handoff_against_context(
        handoff, tool_context=tool_context, config=validated_config
    )
    bundle = fresh_handoff.bundle
    if (
        bundle.answer_status is not ReportAnswerStatus.INSUFFICIENT_EVIDENCE
        or len(bundle.accepted_verified_findings) != 0
    ):
        raise _fail_state(
            "invalid_non_answer_handoff",
            "Deterministic non-answer report requires INSUFFICIENT_EVIDENCE with zero accepted "
            "findings.",
        )

    verifier_summary = bundle.unverified_verifier_commentary
    commentary = UnverifiedReportCommentary(
        suggested_title=None,
        executive_summary=(
            "The investigation could not establish verified findings sufficient to answer the "
            "question. Review the deterministic limitations and unverified verification gaps "
            "below before drawing conclusions."
        ),
        methodology_summary=(
            f"Automated deterministic non-answer assembly after {bundle.rounds_analyzed} "
            "analytical round(s) yielded zero accepted independently verified findings. "
            f"Unverified Verification Analyst summary: {verifier_summary.methodology_assessment}"
        )[:1000],
        interpretations=(),
        suggested_limitations=verifier_summary.unverified_limitations,
        suggested_follow_ups=(),
        verification_gaps_unverified=verifier_summary.identified_gaps,
        causal_overclaim_flagged_by_verifier=verifier_summary.causal_overclaim_detected,
        unverified_content_notice=UNVERIFIED_COMMENTARY_NOTICE,
    )

    neutral_title = _build_neutral_report_title(
        bundle.answer_status,
        bundle.answer_completeness,
    )
    return _assemble_report_from_fresh_handoff(
        fresh_handoff=fresh_handoff,
        report_title=neutral_title,
        report_generation_mode="deterministic_non_answer",
        ordered_finding_refs=(),
        validated_chart_specs=(),
        unverified_commentary=commentary,
    )


def build_deterministic_planner_non_answer_report(
    question: str | InvestigationQuestionInput,
    validated_plan: ValidatedInvestigationPlan,
    dataset_context: BoundedDatasetContext,
) -> FinalAnalyticalReport:
    """Deterministically assemble a non-answer report for Planner short-circuit decisions.

    Supports ONLY validated `PlanDecision.NEEDS_CLARIFICATION` and `PlanDecision.UNSUPPORTED`
    plans (Phase 3.6):
    - Executes ZERO LLM SDK calls and ZERO analytical tools.
    - Independently revalidates `question`, `dataset_context`, and `validated_plan` against
      bypass construction and dataset identity mismatch.
    - Never fabricates accepted findings, `EvidenceRecord`s, charts, or a
      `VerificationDecision` (`rounds_analyzed=0`, `effective_verification_decision=None`).
    - Places model-generated planner reasons (`clarification_request` / `unsupported_reason`)
      and planner limitations strictly inside `UnverifiedReportCommentary` so they remain
      explicitly labeled as unverified model-assisted assessments.
    """
    from datasense.orchestration.investigation_models import revalidate_investigation_input
    from datasense.orchestration.planning_models import (
        PlanDecision,
        revalidate_bounded_dataset_context,
    )

    question_input = revalidate_investigation_input(question)
    clean_context = revalidate_bounded_dataset_context(dataset_context)

    if type(validated_plan) is not ValidatedInvestigationPlan:
        raise _fail_input(
            "invalid_validated_plan",
            "validated_plan must be a ValidatedInvestigationPlan instance.",
        )
    plan_payload, plan_err = _extract_strict_model_payload(
        validated_plan, ValidatedInvestigationPlan
    )
    if plan_err is not None or plan_payload is None:
        raise _fail_integrity(
            "corrupt_validated_plan",
            "ValidatedInvestigationPlan failed strict structural integrity validation.",
        )
    for tuple_field in (
        "steps",
        "execution_order",
        "limitations",
        "enabled_tools",
        "validation_notes",
    ):
        if not isinstance(plan_payload.get(tuple_field), tuple):
            raise _fail_integrity(
                "corrupt_validated_plan",
                "ValidatedInvestigationPlan collection fields must be immutable tuples.",
            )
    try:
        clean_plan = ValidatedInvestigationPlan.model_validate(plan_payload)
    except ValidationError:
        raise _fail_integrity(
            "corrupt_validated_plan",
            "ValidatedInvestigationPlan failed independent schema revalidation.",
        ) from None

    if (
        clean_plan.dataset_fingerprint != clean_context.dataset_fingerprint
        or clean_plan.dataset_profile_id != clean_context.dataset_profile_id
    ):
        raise _fail_integrity(
            "plan_dataset_mismatch",
            "ValidatedInvestigationPlan dataset identity does not match active dataset context.",
        )

    if clean_plan.plan_status not in (PlanDecision.NEEDS_CLARIFICATION, PlanDecision.UNSUPPORTED):
        raise _fail_state(
            "invalid_planner_non_answer_status",
            "Planner non-answer assembly requires NEEDS_CLARIFICATION or UNSUPPORTED.",
        )

    is_clarification = clean_plan.plan_status is PlanDecision.NEEDS_CLARIFICATION
    answer_status = (
        ReportAnswerStatus.NEEDS_CLARIFICATION
        if is_clarification
        else ReportAnswerStatus.UNSUPPORTED
    )
    report_title = (
        "Analytical Report — Clarification Needed"
        if is_clarification
        else "Analytical Report — Unsupported Question"
    )

    det_limitations: list[str] = []
    seen_lim: set[str] = set()
    primary_caveat = (
        "Investigation stopped after planning because the Investigation Planner requested "
        "clarification; zero analytical queries, tools, or verification rounds were executed."
        if is_clarification
        else "Investigation stopped after planning because the Investigation Planner marked "
        "the question unsupported for the available dataset metadata; zero analytical queries, "
        "tools, or verification rounds were executed."
    )
    _append_unique_bounded(
        det_limitations,
        seen_lim,
        primary_caveat,
        max_items=MAX_REPORT_DETERMINISTIC_LIMITATIONS,
        fail_on_overflow=True,
    )
    for note in clean_plan.validation_notes:
        _append_unique_bounded(
            det_limitations,
            seen_lim,
            note,
            max_items=MAX_REPORT_DETERMINISTIC_LIMITATIONS,
            fail_on_overflow=True,
        )

    if is_clarification:
        exec_summary = (
            "The Investigation Planner determined that additional clarification is required "
            "before executing analytical tools. See the unverified model-assisted clarification "
            "request below."
        )
        method_summary = (
            "Deterministic short-circuit after Investigation Planning (0 analytical rounds, "
            "0 analytical tools executed, 0 verification rounds, 0 Report Generator LLM calls). "
            "The clarification request below is an unverified model-assisted planning assessment."
        )
        follow_ups = (
            (clean_plan.clarification_request,)
            if clean_plan.clarification_request is not None
            else ()
        )
    else:
        exec_summary = (
            "The Investigation Planner determined that the question cannot be answered from the "
            "registered dataset metadata. See the unverified model-assisted unsupported reason "
            "below."
        )
        method_summary = (
            "Deterministic short-circuit after Investigation Planning (0 analytical rounds, "
            "0 analytical tools executed, 0 verification rounds, 0 Report Generator LLM calls). "
            "The unsupported reason below is an unverified model-assisted planning assessment."
        )
        follow_ups = ()

    commentary = UnverifiedReportCommentary(
        suggested_title=None,
        executive_summary=exec_summary,
        methodology_summary=method_summary,
        interpretations=(),
        suggested_limitations=clean_plan.limitations,
        suggested_follow_ups=follow_ups,
        verification_gaps_unverified=(),
        causal_overclaim_flagged_by_verifier=False,
        planner_clarification_request=clean_plan.clarification_request
        if is_clarification
        else None,
        planner_unsupported_reason=None if is_clarification else clean_plan.unsupported_reason,
        unverified_content_notice=UNVERIFIED_COMMENTARY_NOTICE,
    )

    return FinalAnalyticalReport(
        report_title=report_title,
        question=question_input.question,
        dataset_fingerprint=clean_context.dataset_fingerprint,
        dataset_profile_id=clean_context.dataset_profile_id,
        rounds_analyzed=0,
        effective_verification_decision=None,
        answer_status=answer_status,
        answer_completeness=ReportAnswerCompleteness.INSUFFICIENT,
        report_generation_mode="deterministic_non_answer",
        verified_findings=(),
        evidence_references=(),
        evidence_records=(),
        validated_chart_specs=(),
        data_quality_observations=clean_context.quality_warnings,
        deterministic_limitations=tuple(det_limitations),
        unverified_commentary=commentary,
        report_verification_notice=REPORT_VERIFICATION_NOTICE,
    )


__all__ = [
    "OrchestrationError",
    "OrchestrationOutputError",
    "RevalidatedReportingHandoff",
    "build_bounded_report_input",
    "build_deterministic_non_answer_report",
    "build_deterministic_planner_non_answer_report",
    "extract_chart_data",
    "revalidate_reporting_handoff",
    "validate_and_assemble_report",
    "validate_candidate_report",
    "validate_chart_spec",
]
