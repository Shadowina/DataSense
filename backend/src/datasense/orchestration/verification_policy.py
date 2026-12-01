"""Deterministic handoff revalidation, assessment validation, and re-analysis admission policy.

Zero CrewAI or google-genai imports:
- Independently revalidates detached `DataAnalystStageResult` / `DeterministicVerificationResult`
  snapshots against the active authoritative `AnalyticalToolContext` by reconstructing every
  verified finding through existing `_verify_single_claim()` (exact 0.0 float tolerance so
  altered `verified_value` or `rendered_statement` fields always fail closed as
  `OrchestrationIntegrityError`).
- Validates every `CandidateVerificationAssessment` against exact composite `(round_number,
  finding_id)` references, rejecting bare/unknown/wrong-round/duplicate/rejected-claim IDs.
- Validates any proposed `ReAnalysisRequest.proposed_steps` through Phase 3.2
  `validate_investigation_plan()` without broadening tool permissions beyond application or
  investigation allowlists.
- Evaluates deterministic re-analysis admission rules (`evaluate_reanalysis_admission`) using
  authoritative `ProviderRequestBudget` and `AnalyticalToolContext` counters — zero LLM calls,
  zero analytical tool execution, zero context/session mutations.
- Clearly distinguishes:
  1. Valid recommendation (`ValidatedReAnalysisRequest` backed by `ValidatedInvestigationPlan`),
  2. Admitted recommendation (`ReAnalysisAdmissionDecision.admitted=True`),
  3. Denied valid recommendation (`ReAnalysisAdmissionDecision.status="denied"`, ordinary policy
     denial with safe downgrade — never a fatal crash), and
  4. Executed analytical round (deferred to future Phase 3.6 Flow; never executed here).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from pydantic import ValidationError

from datasense.analytics.models import EvidenceRecord
from datasense.llm.budget import ProviderRequestBudget, ProviderRequestCounters
from datasense.orchestration.analysis_models import (
    AnalystStageMetrics,
    ClaimRejectionRecord,
    DataAnalystStageResult,
    DeterministicVerificationResult,
    IndexedVerifiedFinding,
)
from datasense.orchestration.evidence_verifier import (
    _verify_authoritative_evidence_integrity,
    _verify_single_claim,
)
from datasense.orchestration.exceptions import (
    OrchestrationError,
    OrchestrationInputError,
    OrchestrationIntegrityError,
    OrchestrationPlanningError,
    OrchestrationStateError,
    OrchestrationVerificationError,
)
from datasense.orchestration.investigation_models import (
    MAX_INVESTIGATION_LIMITATION_LENGTH,
    MAX_INVESTIGATION_LIMITATIONS,
    CandidateEvidenceClaim,
    EvidenceReferenceSummary,
    InvestigationConfig,
    InvestigationQuestionInput,
    SanitizedToolFailureSummary,
    VerifiedAnalyticalFinding,
    revalidate_investigation_input,
)
from datasense.orchestration.models import _extract_strict_model_payload
from datasense.orchestration.plan_validator import (
    derive_stage_permitted_tools,
    revalidate_validated_plan,
    validate_investigation_plan,
)
from datasense.orchestration.planning_models import (
    APPROVED_PLANNING_TOOL_ORDER,
    BoundedDatasetContext,
    CandidateInvestigationPlan,
    PlanDecision,
    PlannedOperationCategory,
    PlannerConfig,
    ValidatedInvestigationPlan,
    build_bounded_dataset_context,
)
from datasense.orchestration.verification_models import (
    BoundedAnalysisRoundSummary,
    BoundedPlanStepSummary,
    BoundedPlanSummary,
    BoundedVerificationInput,
    BoundedVerifiedFindingView,
    CandidateVerificationAssessment,
    ReAnalysisAdmissionDecision,
    ReAnalysisAdmissionStatus,
    ValidatedReAnalysisRequest,
    ValidatedVerificationAssessment,
    VerificationDecision,
    VerifierStageConfig,
    revalidate_candidate_verification_assessment,
    revalidate_verifier_stage_config,
)
from datasense.tools.config import AnalyticalToolName
from datasense.tools.context import AnalyticalToolContext
from datasense.tools.exceptions import ToolBudgetExceededError, ToolSessionError
from datasense.tools.schemas import (
    build_canonical_request_key,
    validate_tool_arguments,
)

_DENIAL_MESSAGES: dict[str, str] = {
    "reanalysis_disabled": "Re-analysis is disabled by application configuration.",
    "max_reanalysis_rounds_reached": (
        "Maximum analytical rounds reached; Round 2 cannot authorize a third analytical round."
    ),
    "insufficient_provider_budget": (
        "Remaining provider request budget is below the required reserve for re-analysis, "
        "subsequent verification, and report generation."
    ),
    "insufficient_total_tool_budget": (
        "Remaining total analytical tool admissions are insufficient for the proposed steps."
    ),
    "insufficient_per_tool_budget": (
        "Remaining per-tool analytical admissions are insufficient for one or more proposed tools."
    ),
    "insufficient_evidence_store_capacity": (
        "Remaining authoritative evidence store capacity is insufficient for the proposed steps."
    ),
    "duplicate_call_limit_exhausted": (
        "Deterministically known canonical duplicate-call limit is already exhausted for a "
        "proposed parameterless analytical operation."
    ),
    "cooperative_time_budget_expired": (
        "Cooperative analytical tool wall-clock time budget has expired."
    ),
    "insufficient_remaining_wall_clock": (
        "Remaining cooperative analytical tool wall-clock time is below the configured admission "
        "minimum for re-analysis."
    ),
    "reanalysis_plan_not_executable": (
        "Proposed additional analytical plan is not in executable status."
    ),
    "operation_disabled": (
        "One or more proposed analytical tools are disabled by application configuration."
    ),
}

_EXACT_REVERIFY_CONFIG = InvestigationConfig(
    float_abs_tolerance=0.0,
    float_rel_tolerance=0.0,
)

_CAUSAL_OVERCLAIM_CAVEAT = (
    "Potential causal overclaim detected; observational or correlational dataset evidence "
    "does not establish causation."
)

_PARTIAL_COMPLETENESS_CAVEAT = (
    "Accepted findings provide partial factual support; identified gaps or unanswered "
    "aspects remain."
)


@dataclass(frozen=True)
class RevalidatedAnalystHandoff:
    """Authoritative, independently revalidated handoff bundle for Verification Analyst.

    Exposes read-only `MappingProxyType` views over verified findings and authoritative
    evidence. Public `validate_verification_assessment()` still independently re-verifies
    handoff objects against the active `AnalyticalToolContext` so forged or tampered
    handoffs can never promote altered findings.
    """

    question_input: InvestigationQuestionInput
    dataset_context: BoundedDatasetContext
    validated_plan: ValidatedInvestigationPlan
    analyst_results: tuple[DataAnalystStageResult, ...]
    verified_findings_by_ref: Mapping[tuple[int, str], IndexedVerifiedFinding]
    authoritative_evidence_by_id: Mapping[str, EvidenceRecord]
    current_round: int
    reanalysis_plan: ValidatedInvestigationPlan | None = None


def _fail_integrity(reason: str, message: str, **extra: Any) -> OrchestrationIntegrityError:
    details: dict[str, Any] = {"reason": reason}
    for k, v in extra.items():
        if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
            details[k] = v
    err = OrchestrationIntegrityError(message, details=details)
    err.__cause__ = None
    err.__context__ = None
    return err


def _fail_input(reason: str, message: str) -> OrchestrationInputError:
    err = OrchestrationInputError(message, details={"reason": reason})
    err.__cause__ = None
    err.__context__ = None
    return err


def _fail_verification(reason: str, message: str) -> OrchestrationVerificationError:
    err = OrchestrationVerificationError(message, details={"reason": reason})
    err.__cause__ = None
    err.__context__ = None
    return err


def _require_active_tool_context(tool_context: Any) -> AnalyticalToolContext:
    if not isinstance(tool_context, AnalyticalToolContext):
        raise _fail_input(
            "invalid_tool_context",
            "tool_context must be an application-owned AnalyticalToolContext instance.",
        )
    if tool_context.is_released:
        err = OrchestrationStateError(
            "AnalyticalToolContext has already been released.",
            details={"reason": "context_released"},
        )
        err.__cause__ = None
        err.__context__ = None
        raise err
    if tool_context.is_session_closed:
        err = OrchestrationStateError(
            "Bound AnalyticalSession is closed.",
            details={"reason": "session_closed"},
        )
        err.__cause__ = None
        err.__context__ = None
        raise err
    return tool_context


def _require_settled_provider_budget(provider_budget: Any) -> ProviderRequestBudget:
    if not isinstance(provider_budget, ProviderRequestBudget):
        raise _fail_input(
            "invalid_provider_budget",
            "provider_budget must be an application-owned ProviderRequestBudget instance.",
        )
    counters = provider_budget.get_counters()
    if counters.in_flight_requests != 0:
        raise _fail_integrity(
            "outstanding_provider_requests",
            "Shared provider budget has unsettled in-flight requests.",
        )
    return provider_budget


def _strict_values_equal(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    return bool(left == right)


def _extract_strict_node(obj: Any, expected_cls: type[Any], *, reason: str) -> dict[str, Any]:
    if type(obj) is not expected_cls:
        raise _fail_input(
            reason,
            f"Expected exact {expected_cls.__name__} instance in analyst handoff.",
        )
    payload, err_kind = _extract_strict_model_payload(obj, expected_cls)
    if err_kind is not None or payload is None:
        raise _fail_integrity(
            "corrupt_analyst_handoff",
            f"{expected_cls.__name__} failed strict structural integrity validation.",
        )
    return payload


def _revalidate_single_analyst_result(
    raw_result: Any,
    *,
    question_input: InvestigationQuestionInput,
    dataset_context: BoundedDatasetContext,
    tool_context: AnalyticalToolContext,
) -> tuple[
    DataAnalystStageResult,
    tuple[IndexedVerifiedFinding, ...],
    dict[str, EvidenceRecord],
]:
    """Independently revalidate one detached `DataAnalystStageResult` against active context."""
    res_payload = _extract_strict_node(
        raw_result,
        DataAnalystStageResult,
        reason="invalid_analyst_result_type",
    )

    # Verify nested tuple containers & nested model types strictly (anti-bypass).
    for tuple_field in (
        "permitted_stage_tools",
        "untrusted_executed_step_ids",
        "untrusted_skipped_step_ids",
        "unanswered_aspects",
        "candidate_limitations",
        "tool_failures",
    ):
        if not isinstance(res_payload.get(tuple_field), tuple):
            raise _fail_integrity(
                "corrupt_analyst_handoff",
                "DataAnalystStageResult collection fields must be immutable tuples.",
            )

    rebuilt_tool_failures: list[SanitizedToolFailureSummary] = []
    for tf in res_payload["tool_failures"]:
        tf_payload = _extract_strict_node(
            tf, SanitizedToolFailureSummary, reason="corrupt_analyst_handoff"
        )
        try:
            rebuilt_tool_failures.append(SanitizedToolFailureSummary.model_validate(tf_payload))
        except ValidationError:
            raise _fail_integrity(
                "corrupt_analyst_handoff",
                "SanitizedToolFailureSummary failed independent revalidation.",
            ) from None

    metrics_payload = _extract_strict_node(
        res_payload.get("metrics"), AnalystStageMetrics, reason="corrupt_analyst_handoff"
    )
    pc_payload = _extract_strict_node(
        metrics_payload.get("provider_counters"),
        ProviderRequestCounters,
        reason="corrupt_analyst_handoff",
    )
    try:
        clean_pc = ProviderRequestCounters.model_validate(pc_payload)
        metrics_rebuilt = dict(metrics_payload)
        metrics_rebuilt["provider_counters"] = clean_pc
        clean_metrics = AnalystStageMetrics.model_validate(metrics_rebuilt)
    except ValidationError:
        raise _fail_integrity(
            "corrupt_analyst_handoff",
            "AnalystStageMetrics failed independent revalidation.",
        ) from None

    ver_payload = _extract_strict_node(
        res_payload.get("verification"),
        DeterministicVerificationResult,
        reason="corrupt_analyst_handoff",
    )
    for ver_tuple_field in (
        "verified_findings",
        "rejected_claims",
        "evidence_references",
        "evidence_records",
        "deterministic_limitations",
    ):
        if not isinstance(ver_payload.get(ver_tuple_field), tuple):
            raise _fail_integrity(
                "corrupt_analyst_handoff",
                "DeterministicVerificationResult collections must be immutable tuples.",
            )

    # Validate dataset identity & question match before checking findings.
    if res_payload.get("question") != question_input.question:
        raise _fail_integrity(
            "handoff_question_mismatch",
            "DataAnalystStageResult question does not match investigation question.",
        )
    if (
        res_payload.get("dataset_fingerprint") != dataset_context.dataset_fingerprint
        or ver_payload.get("dataset_fingerprint") != dataset_context.dataset_fingerprint
    ):
        raise _fail_integrity(
            "evidence_dataset_mismatch",
            "DataAnalystStageResult dataset_fingerprint does not match active dataset.",
        )
    if (
        res_payload.get("dataset_profile_id") != dataset_context.dataset_profile_id
        or ver_payload.get("dataset_profile_id") != dataset_context.dataset_profile_id
    ):
        raise _fail_integrity(
            "evidence_dataset_mismatch",
            "DataAnalystStageResult dataset_profile_id does not match active dataset.",
        )

    round_num = res_payload.get("round_number")
    if isinstance(round_num, bool) or round_num not in (1, 2):
        raise _fail_integrity(
            "corrupt_analyst_handoff",
            "DataAnalystStageResult round_number must be 1 or 2.",
        )
    if ver_payload.get("round_number") != round_num:
        raise _fail_integrity(
            "corrupt_analyst_handoff",
            "DeterministicVerificationResult round_number does not match stage round_number.",
        )

    # Revalidate rejected claims strictly.
    rebuilt_rejections: list[ClaimRejectionRecord] = []
    for rej in ver_payload["rejected_claims"]:
        rej_payload = _extract_strict_node(
            rej, ClaimRejectionRecord, reason="corrupt_analyst_handoff"
        )
        try:
            rebuilt_rejections.append(ClaimRejectionRecord.model_validate(rej_payload))
        except ValidationError:
            raise _fail_integrity(
                "corrupt_analyst_handoff",
                "ClaimRejectionRecord failed independent revalidation.",
            ) from None

    # Authoritatively re-verify EVERY IndexedVerifiedFinding against active AnalyticalToolContext!
    rebuilt_findings: list[IndexedVerifiedFinding] = []
    auth_evidence_by_id: dict[str, EvidenceRecord] = {}
    for idx, raw_item in enumerate(ver_payload["verified_findings"]):
        item_payload = _extract_strict_node(
            raw_item, IndexedVerifiedFinding, reason="corrupt_analyst_handoff"
        )
        finding_payload = _extract_strict_node(
            item_payload.get("finding"),
            VerifiedAnalyticalFinding,
            reason="corrupt_analyst_handoff",
        )
        try:
            detached_finding = VerifiedAnalyticalFinding.model_validate(finding_payload)
            detached_item = IndexedVerifiedFinding.model_validate(
                {
                    "round_number": item_payload["round_number"],
                    "finding_id": item_payload["finding_id"],
                    "claim_index": item_payload["claim_index"],
                    "finding": detached_finding,
                }
            )
        except ValidationError:
            raise _fail_integrity(
                "corrupt_analyst_handoff",
                "IndexedVerifiedFinding failed independent schema revalidation.",
                claim_index=idx,
            ) from None

        if detached_item.round_number != round_num:
            raise _fail_integrity(
                "corrupt_analyst_handoff",
                "IndexedVerifiedFinding round_number does not match stage round_number.",
                claim_index=idx,
            )

        # Reconstruct CandidateEvidenceClaim and re-verify authoritatively with 0.0 float tol!
        try:
            recheck_claim = CandidateEvidenceClaim(
                claim_type=detached_finding.claim_type,
                label=detached_finding.label,
                evidence_id=detached_finding.evidence_id,
                column=detached_finding.column,
                row_index=detached_finding.row_index,
                row_key_column=detached_finding.row_key_column,
                row_key_value=detached_finding.row_key_value,
                rank_direction=detached_finding.rank_direction,
                value_type=detached_finding.value_type,
                claimed_value=detached_finding.verified_value,
            )
        except ValidationError:
            raise _fail_integrity(
                "forged_verified_finding",
                "VerifiedAnalyticalFinding failed claim reconstruction integrity check.",
                claim_index=idx,
            ) from None

        try:
            reconstructed_finding, auth_ev, _caveats = _verify_single_claim(
                claim=recheck_claim,
                claim_index=idx,
                context=tool_context,
                config=_EXACT_REVERIFY_CONFIG,
                fatal_on_dataset_mismatch=True,
            )
        except OrchestrationIntegrityError:
            raise
        except OrchestrationVerificationError as exc:
            reason = exc.details.get("reason")
            if reason == "unknown_evidence_id":
                raise _fail_integrity(
                    "missing_authoritative_evidence",
                    "Verified finding references evidence not retained in active context.",
                    claim_index=idx,
                ) from None
            raise _fail_integrity(
                "forged_verified_finding",
                "Verified finding did not match authoritative evidence in active context.",
                claim_index=idx,
            ) from None

        # Compare every authoritative field (never trust forged verified_value/rendered_statement!).
        if (
            detached_finding.operation_type != reconstructed_finding.operation_type
            or not _strict_values_equal(
                detached_finding.verified_value, reconstructed_finding.verified_value
            )
            or not _strict_values_equal(
                detached_finding.row_key_value, reconstructed_finding.row_key_value
            )
            or detached_finding.ranking_scope != reconstructed_finding.ranking_scope
            or detached_finding.rendered_statement != reconstructed_finding.rendered_statement
            or detached_finding.evidence_truncated != reconstructed_finding.evidence_truncated
            or detached_finding.evidence_warnings != reconstructed_finding.evidence_warnings
            or detached_finding.precision_limitations != reconstructed_finding.precision_limitations
        ):
            raise _fail_integrity(
                "forged_verified_finding",
                "Detached verified finding fields diverged from authoritative reconstruction.",
                claim_index=idx,
            )

        auth_evidence_by_id.setdefault(auth_ev.evidence_id, auth_ev)
        rebuilt_findings.append(
            IndexedVerifiedFinding(
                round_number=detached_item.round_number,
                finding_id=detached_item.finding_id,
                claim_index=detached_item.claim_index,
                finding=reconstructed_finding,
            )
        )

    # Verify detached evidence_records against authoritative active AnalyticalToolContext.
    detached_records = ver_payload["evidence_records"]
    detached_refs = ver_payload["evidence_references"]
    if len(detached_records) != len(detached_refs):
        raise _fail_integrity(
            "corrupt_analyst_handoff",
            "evidence_references and evidence_records counts do not match.",
        )

    rebuilt_records: list[EvidenceRecord] = []
    rebuilt_refs: list[EvidenceReferenceSummary] = []
    for idx, (raw_rec, raw_ref) in enumerate(zip(detached_records, detached_refs, strict=True)):
        try:
            rec_payload = AnalyticalToolContext._extract_verified_evidence_payload(raw_rec)
            detached_rec = EvidenceRecord.model_validate(rec_payload)
        except Exception:
            raise _fail_integrity(
                "mutated_evidence_snapshot",
                "Detached EvidenceRecord snapshot failed structural integrity check.",
                claim_index=idx,
            ) from None

        ref_payload = _extract_strict_node(
            raw_ref, EvidenceReferenceSummary, reason="corrupt_analyst_handoff"
        )
        try:
            detached_ref = EvidenceReferenceSummary.model_validate(ref_payload)
        except ValidationError:
            raise _fail_integrity(
                "forged_evidence_reference",
                "EvidenceReferenceSummary failed independent schema revalidation.",
                claim_index=idx,
            ) from None

        if detached_rec.evidence_id != detached_ref.evidence_id:
            raise _fail_integrity(
                "forged_evidence_reference",
                "evidence_references and evidence_records ordering/IDs do not align.",
                claim_index=idx,
            )

        raw_auth_ev = tool_context.get_evidence(detached_rec.evidence_id)
        if raw_auth_ev is None:
            raise _fail_integrity(
                "missing_authoritative_evidence",
                "Detached EvidenceRecord is missing from active AnalyticalToolContext.",
                claim_index=idx,
            )
        auth_ev = _verify_authoritative_evidence_integrity(
            raw_auth_ev,
            expected_evidence_id=detached_rec.evidence_id,
            context=tool_context,
            claim_index=idx,
            fatal_on_dataset_mismatch=True,
        )

        # Reject any mutation to detached EvidenceRecord rows, warnings, columns, or metadata!
        if detached_rec.model_dump(mode="json") != auth_ev.model_dump(mode="json"):
            raise _fail_integrity(
                "mutated_evidence_snapshot",
                "Detached EvidenceRecord snapshot diverged from authoritative stored record.",
                claim_index=idx,
            )

        # Reject any forged EvidenceReferenceSummary metadata!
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
        if detached_ref.model_dump(mode="json") != expected_ref.model_dump(mode="json"):
            raise _fail_integrity(
                "forged_evidence_reference",
                "EvidenceReferenceSummary diverged from authoritative EvidenceRecord.",
                claim_index=idx,
            )

        auth_evidence_by_id[auth_ev.evidence_id] = auth_ev
        rebuilt_records.append(auth_ev.model_copy(deep=True))
        rebuilt_refs.append(expected_ref)

    # Reconstruct full DeterministicVerificationResult & DataAnalystStageResult cleanly.
    try:
        rebuilt_verification = DeterministicVerificationResult.model_validate(
            {
                "round_number": ver_payload["round_number"],
                "dataset_fingerprint": ver_payload["dataset_fingerprint"],
                "dataset_profile_id": ver_payload["dataset_profile_id"],
                "candidate_answer_status": ver_payload["candidate_answer_status"],
                "effective_answer_status": ver_payload["effective_answer_status"],
                "verified_findings": tuple(rebuilt_findings),
                "rejected_claims": tuple(rebuilt_rejections),
                "evidence_references": tuple(rebuilt_refs),
                "evidence_records": tuple(rebuilt_records),
                "accepted_claim_count": ver_payload["accepted_claim_count"],
                "rejected_claim_count": ver_payload["rejected_claim_count"],
                "total_claims_evaluated": ver_payload["total_claims_evaluated"],
                "all_claims_verified": ver_payload["all_claims_verified"],
                "deterministic_limitations": ver_payload["deterministic_limitations"],
                "verification_scope_notice": ver_payload["verification_scope_notice"],
            }
        )
        rebuilt_result = DataAnalystStageResult.model_validate(
            {
                "question": res_payload["question"],
                "round_number": res_payload["round_number"],
                "dataset_fingerprint": res_payload["dataset_fingerprint"],
                "dataset_profile_id": res_payload["dataset_profile_id"],
                "permitted_stage_tools": res_payload["permitted_stage_tools"],
                "verification": rebuilt_verification,
                "untrusted_executed_step_ids": res_payload["untrusted_executed_step_ids"],
                "untrusted_skipped_step_ids": res_payload["untrusted_skipped_step_ids"],
                "unanswered_aspects": res_payload["unanswered_aspects"],
                "unverified_narrative": res_payload["unverified_narrative"],
                "candidate_limitations": res_payload["candidate_limitations"],
                "tool_failures": tuple(rebuilt_tool_failures),
                "metrics": clean_metrics,
            }
        )
    except ValidationError:
        raise _fail_integrity(
            "corrupt_analyst_handoff",
            "DataAnalystStageResult failed independent cross-field invariant revalidation.",
        ) from None

    return rebuilt_result, tuple(rebuilt_findings), auth_evidence_by_id


def _validate_round_plan_alignment(
    rebuilt_res: DataAnalystStageResult,
    *,
    round_plan: ValidatedInvestigationPlan,
    config: VerifierStageConfig,
) -> None:
    """Validate round-specific step-ID assertions and permitted_stage_tools against round_plan."""
    valid_step_ids = {step.step_id for step in round_plan.steps}
    reported_exec = set(rebuilt_res.untrusted_executed_step_ids)
    reported_skip = set(rebuilt_res.untrusted_skipped_step_ids)
    if reported_exec & reported_skip:
        raise _fail_integrity(
            "corrupt_analyst_handoff",
            "Round executed and skipped step assertions must be disjoint.",
        )
    if not (reported_exec | reported_skip).issubset(valid_step_ids):
        raise _fail_integrity(
            "unknown_plan_step_id",
            "Round step assertions referenced a step_id not present in that round's plan.",
        )

    allowed_with_schema = derive_stage_permitted_tools(
        round_plan,
        application_enabled_tools=config.enabled_tools,
        allow_supporting_inspect_schema=True,
    )
    allowed_without_schema = derive_stage_permitted_tools(
        round_plan,
        application_enabled_tools=config.enabled_tools,
        allow_supporting_inspect_schema=False,
    )
    if rebuilt_res.permitted_stage_tools not in (allowed_with_schema, allowed_without_schema):
        raise _fail_integrity(
            "mismatched_round_permitted_tools",
            "Round permitted_stage_tools does not match the tools permitted for that round's plan.",
        )


def revalidate_analyst_handoff(
    question: str | InvestigationQuestionInput,
    validated_plan: ValidatedInvestigationPlan,
    analyst_results: DataAnalystStageResult | Sequence[DataAnalystStageResult],
    *,
    tool_context: AnalyticalToolContext,
    config: VerifierStageConfig | None = None,
    reanalysis_plan: ValidatedInvestigationPlan | None = None,
) -> RevalidatedAnalystHandoff:
    """Independently revalidate question, plan(s), and detached Analyst stage results.

    Multi-round plan provenance:
    - `validated_plan` is the original Round 1 `ValidatedInvestigationPlan`.
    - When Round 2 executed an admitted follow-up plan distinct from the original plan, callers
      (including the future Phase 3.6 Flow) MUST supply `reanalysis_plan`. Both plans are
      independently revalidated against authoritative dataset metadata from `tool_context`, and
      Round 2's `permitted_stage_tools` and untrusted step-ID assertions are validated against
      `reanalysis_plan` (while Round 1 validates against `validated_plan`).
    - Resolves all cited evidence directly from active `AnalyticalToolContext` and reconstructs
      every verified finding through `_verify_single_claim()` with 0.0 float tolerance.
    """
    question_input = revalidate_investigation_input(question)
    validated_config = revalidate_verifier_stage_config(config)
    active_context = _require_active_tool_context(tool_context)

    context_read_err: OrchestrationError | None = None
    dataset_context: BoundedDatasetContext | None = None
    try:
        profile_snapshot = active_context.get_dataset_profile()
        schema_snapshot = active_context.get_dataset_schema()
        dataset_context = build_bounded_dataset_context(
            profile_snapshot,
            schema_snapshot,
            max_payload_bytes=validated_config.max_context_payload_bytes,
        )
    except ToolBudgetExceededError:
        context_read_err = OrchestrationStateError(
            "AnalyticalToolContext was released before Verification Analyst handoff.",
            details={"reason": "context_released"},
        )
    except ToolSessionError:
        context_read_err = OrchestrationStateError(
            "Bound AnalyticalSession is closed and cannot supply dataset metadata.",
            details={"reason": "session_closed"},
        )
    if context_read_err is not None or dataset_context is None:
        assert context_read_err is not None
        context_read_err.__cause__ = None
        context_read_err.__context__ = None
        raise context_read_err

    plan_check_cfg = PlannerConfig(
        max_plan_steps=validated_config.max_plan_steps,
        enabled_tools=validated_config.enabled_tools,
        fail_fast_on_context_overflow=True,
        max_context_payload_bytes=validated_config.max_context_payload_bytes,
    )
    revalidated_plan = revalidate_validated_plan(
        validated_plan,
        context=dataset_context,
        config=plan_check_cfg,
        require_executable=True,
    )

    revalidated_reanalysis_plan: ValidatedInvestigationPlan | None = None
    if reanalysis_plan is not None:
        intersected_tools = tuple(
            tool
            for tool in APPROVED_PLANNING_TOOL_ORDER
            if tool in validated_config.enabled_tools and tool in revalidated_plan.enabled_tools
        )
        if not intersected_tools:
            raise _fail_verification(
                "operation_disabled",
                "No analytical tools remain enabled for re-analysis plan revalidation.",
            )
        reanalysis_plan_cfg = PlannerConfig(
            max_plan_steps=validated_config.max_reanalysis_steps,
            enabled_tools=intersected_tools,
            fail_fast_on_context_overflow=True,
            max_context_payload_bytes=validated_config.max_context_payload_bytes,
        )
        revalidated_reanalysis_plan = revalidate_validated_plan(
            reanalysis_plan,
            context=dataset_context,
            config=reanalysis_plan_cfg,
            require_executable=True,
        )

    if isinstance(analyst_results, DataAnalystStageResult):
        raw_results_seq: tuple[Any, ...] = (analyst_results,)
    elif isinstance(analyst_results, (list, tuple)):
        raw_results_seq = tuple(analyst_results)
    else:
        raise _fail_input(
            "invalid_analyst_result_type",
            "analyst_results must be a DataAnalystStageResult or sequence of 1..2 results.",
        )

    if not (1 <= len(raw_results_seq) <= 2):
        raise _fail_input(
            "invalid_analyst_results_count",
            "analyst_results must contain 1 or 2 DataAnalystStageResult entries.",
        )

    rebuilt_results: list[DataAnalystStageResult] = []
    verified_by_ref: dict[tuple[int, str], IndexedVerifiedFinding] = {}
    auth_evidence_by_id: dict[str, EvidenceRecord] = {}
    seen_rounds: list[int] = []

    for raw_res in raw_results_seq:
        rebuilt_res, rebuilt_findings, round_auth_ev = _revalidate_single_analyst_result(
            raw_res,
            question_input=question_input,
            dataset_context=dataset_context,
            tool_context=active_context,
        )
        if rebuilt_res.round_number in seen_rounds:
            raise _fail_integrity(
                "duplicate_analysis_round",
                "analyst_results contained duplicate analytical round numbers.",
            )
        if seen_rounds and rebuilt_res.round_number <= seen_rounds[-1]:
            raise _fail_integrity(
                "unordered_analysis_rounds",
                "analyst_results must be ordered in strictly ascending round_number order.",
            )
        round_plan = (
            revalidated_reanalysis_plan
            if (rebuilt_res.round_number == 2 and revalidated_reanalysis_plan is not None)
            else revalidated_plan
        )
        _validate_round_plan_alignment(
            rebuilt_res,
            round_plan=round_plan,
            config=validated_config,
        )
        seen_rounds.append(rebuilt_res.round_number)
        rebuilt_results.append(rebuilt_res)
        for item in rebuilt_findings:
            key = item.composite_finding_ref
            if key in verified_by_ref:
                raise _fail_integrity(
                    "duplicate_finding_reference",
                    "Duplicate composite (round_number, finding_id) detected in handoff.",
                )
            verified_by_ref[key] = item
        auth_evidence_by_id.update(round_auth_ev)

    if revalidated_reanalysis_plan is not None and 2 not in seen_rounds:
        raise _fail_input(
            "unexpected_reanalysis_plan",
            "reanalysis_plan may only be supplied when a Round 2 Analyst result is present.",
        )

    return RevalidatedAnalystHandoff(
        question_input=question_input,
        dataset_context=dataset_context,
        validated_plan=revalidated_plan,
        analyst_results=tuple(rebuilt_results),
        verified_findings_by_ref=MappingProxyType(verified_by_ref),
        authoritative_evidence_by_id=MappingProxyType(auth_evidence_by_id),
        current_round=seen_rounds[-1],
        reanalysis_plan=revalidated_reanalysis_plan,
    )


def _append_unique_bounded(
    target: list[str],
    seen_folded: set[str],
    text: str,
    *,
    max_items: int = MAX_INVESTIGATION_LIMITATIONS,
    max_len: int = MAX_INVESTIGATION_LIMITATION_LENGTH,
    fail_on_overflow: bool = False,
) -> None:
    clean = " ".join(text.strip().split())
    if not clean:
        return
    if len(clean) > max_len:
        clean = clean[: max_len - 3] + "..."
    folded = clean.casefold()
    if folded in seen_folded:
        return
    if len(target) >= max_items:
        if fail_on_overflow:
            raise _fail_integrity(
                "mandatory_limitations_capacity_exceeded",
                "Mandatory deterministic limitations exceeded maximum bounded capacity.",
            )
        return
    seen_folded.add(folded)
    target.append(clean)


def _summarize_plan(plan: ValidatedInvestigationPlan) -> BoundedPlanSummary:
    return BoundedPlanSummary(
        objective=plan.objective,
        execution_order=plan.execution_order,
        steps=tuple(
            BoundedPlanStepSummary(
                step_id=step.step_id,
                purpose=step.purpose,
                operation=step.operation,
                tool_name=step.tool_name,
                required_columns=step.required_columns,
                filter_columns=step.filter_columns,
                expected_output_type=step.expected_output_type,
                depends_on=step.depends_on,
            )
            for step in plan.get_ordered_steps()
        ),
        limitations=plan.limitations,
    )


def build_bounded_verification_input(
    handoff: RevalidatedAnalystHandoff,
    *,
    config: VerifierStageConfig | None = None,
) -> BoundedVerificationInput:
    """Build bounded semantic-assessment payload without raw rows or arbitrary narratives.

    Trust boundary:
    - Formats an already-revalidated `RevalidatedAnalystHandoff` returned by
      `revalidate_analyst_handoff()` (does not take `AnalyticalToolContext`). Independently
      verifies structural consistency between `handoff.analyst_results` and
      `handoff.verified_findings_by_ref`.
    - Enforces UTF-8 serialized byte limit (`config.max_verification_input_bytes`) and fails
      closed (`OrchestrationInputError(reason="verification_input_payload_exceeded")`) rather
      than silently truncating away required verified findings or evidence scope.
    """
    if type(handoff) is not RevalidatedAnalystHandoff:
        raise _fail_input(
            "invalid_verification_handoff",
            "handoff must be a RevalidatedAnalystHandoff returned by revalidate_analyst_handoff().",
        )
    validated_config = revalidate_verifier_stage_config(config)

    expected_refs_from_results: dict[tuple[int, str], IndexedVerifiedFinding] = {}
    for res in handoff.analyst_results:
        for item in res.verification.verified_findings:
            expected_refs_from_results[item.composite_finding_ref] = item
    if dict(handoff.verified_findings_by_ref) != expected_refs_from_results:
        raise _fail_integrity(
            "corrupt_analyst_handoff",
            "RevalidatedAnalystHandoff verified_findings_by_ref diverged from analyst_results.",
        )

    plan = handoff.validated_plan
    plan_summary = _summarize_plan(plan)
    reanalysis_summary = (
        _summarize_plan(handoff.reanalysis_plan) if handoff.reanalysis_plan is not None else None
    )

    finding_views: list[BoundedVerifiedFindingView] = []
    evidence_summaries_by_id: dict[str, EvidenceReferenceSummary] = {}
    rejected_claims: list[ClaimRejectionRecord] = []
    unanswered_aspects: list[str] = []
    seen_unanswered: set[str] = set()
    det_limitations: list[str] = []
    seen_det_lim: set[str] = set()
    executed_steps: list[str] = []
    skipped_steps: list[str] = []
    round_summaries: list[BoundedAnalysisRoundSummary] = []

    for res in handoff.analyst_results:
        plan_role = (
            "reanalysis_plan"
            if (res.round_number == 2 and handoff.reanalysis_plan is not None)
            else "original_plan"
        )
        round_summaries.append(
            BoundedAnalysisRoundSummary(
                round_number=res.round_number,
                plan_role=plan_role,
                permitted_stage_tools=res.permitted_stage_tools,
                untrusted_executed_step_ids=res.untrusted_executed_step_ids,
                untrusted_skipped_step_ids=res.untrusted_skipped_step_ids,
                unanswered_aspects=res.unanswered_aspects,
                accepted_claim_count=res.verification.accepted_claim_count,
                rejected_claim_count=res.verification.rejected_claim_count,
            )
        )
        for item in res.verification.verified_findings:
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
        for ref in res.verification.evidence_references:
            evidence_summaries_by_id.setdefault(ref.evidence_id, ref)
        rejected_claims.extend(res.verification.rejected_claims)
        for aspect in res.unanswered_aspects:
            _append_unique_bounded(unanswered_aspects, seen_unanswered, aspect, max_items=15)
        for lim in res.verification.deterministic_limitations:
            _append_unique_bounded(det_limitations, seen_det_lim, lim, fail_on_overflow=True)
        for sid in res.untrusted_executed_step_ids:
            if sid not in executed_steps:
                executed_steps.append(sid)
        for sid in res.untrusted_skipped_step_ids:
            if sid not in skipped_steps and sid not in executed_steps:
                skipped_steps.append(sid)

    intersected_tools = tuple(
        tool
        for tool in APPROVED_PLANNING_TOOL_ORDER
        if tool in validated_config.enabled_tools and tool in plan.enabled_tools
    )

    bounded = BoundedVerificationInput(
        question=handoff.question_input.question,
        current_round=handoff.current_round,
        dataset_fingerprint=handoff.dataset_context.dataset_fingerprint,
        dataset_profile_id=handoff.dataset_context.dataset_profile_id,
        validated_plan_summary=plan_summary,
        admitted_reanalysis_plan_summary=reanalysis_summary,
        round_summaries=tuple(round_summaries),
        verified_findings=tuple(finding_views),
        evidence_summaries=tuple(evidence_summaries_by_id.values()),
        rejected_claims=tuple(rejected_claims),
        unanswered_aspects=tuple(unanswered_aspects),
        untrusted_executed_step_ids=tuple(executed_steps),
        untrusted_skipped_step_ids=tuple(skipped_steps),
        deterministic_limitations=tuple(det_limitations),
        available_columns=handoff.dataset_context.columns,
        permitted_reanalysis_tools=intersected_tools,
    )

    if bounded.serialized_json_bytes() > validated_config.max_verification_input_bytes:
        raise _fail_input(
            "verification_input_payload_exceeded",
            "Bounded verification input exceeds configured UTF-8 byte payload limit.",
        )
    return bounded


def _parameterless_canonical_key(tool_name: AnalyticalToolName) -> str:
    validated = validate_tool_arguments(tool_name, {})
    return build_canonical_request_key(tool_name, validated)


def _revalidate_validated_reanalysis_request(
    raw_req: Any,
    *,
    active_context: AnalyticalToolContext,
    validated_config: VerifierStageConfig,
) -> ValidatedReAnalysisRequest:
    """Independently revalidate a `ValidatedReAnalysisRequest` against active context & policy.

    Ensures public `evaluate_reanalysis_admission()` can NEVER admit a forged, wrong-dataset,
    bypass-constructed, or permission-inflated additional plan merely because its type is
    named `ValidatedReAnalysisRequest`.
    """
    if type(raw_req) is not ValidatedReAnalysisRequest:
        raise _fail_input(
            "invalid_reanalysis_request_type",
            "validated_reanalysis_request must be None or a ValidatedReAnalysisRequest.",
        )
    req_payload, req_err = _extract_strict_model_payload(raw_req, ValidatedReAnalysisRequest)
    if req_err is not None or req_payload is None:
        raise _fail_integrity(
            "corrupt_reanalysis_request",
            "ValidatedReAnalysisRequest failed strict structural integrity validation.",
        )
    for tuple_field in ("permitted_tools", "target_step_ids", "additional_checks"):
        if not isinstance(req_payload.get(tuple_field), tuple):
            raise _fail_integrity(
                "corrupt_reanalysis_request",
                "ValidatedReAnalysisRequest collection fields must be immutable tuples.",
            )

    context_read_err: OrchestrationError | None = None
    dataset_context: BoundedDatasetContext | None = None
    try:
        dataset_context = build_bounded_dataset_context(
            active_context.get_dataset_profile(),
            active_context.get_dataset_schema(),
            max_payload_bytes=validated_config.max_context_payload_bytes,
        )
    except ToolBudgetExceededError:
        context_read_err = OrchestrationStateError(
            "AnalyticalToolContext was released before re-analysis admission.",
            details={"reason": "context_released"},
        )
    except ToolSessionError:
        context_read_err = OrchestrationStateError(
            "Bound AnalyticalSession is closed and cannot supply dataset metadata.",
            details={"reason": "session_closed"},
        )
    if context_read_err is not None or dataset_context is None:
        assert context_read_err is not None
        context_read_err.__cause__ = None
        context_read_err.__context__ = None
        raise context_read_err

    # Independently revalidate validated_plan against active dataset and max_reanalysis_steps
    # (allow non-executable plans through to the admission decision so they receive an explicit
    # DENIED("reanalysis_plan_not_executable") while forged/invalid plans fail closed!).
    plan_cfg = PlannerConfig(
        max_plan_steps=validated_config.max_reanalysis_steps,
        enabled_tools=APPROVED_PLANNING_TOOL_ORDER,
        fail_fast_on_context_overflow=True,
        max_context_payload_bytes=validated_config.max_context_payload_bytes,
    )
    revalidated_plan = revalidate_validated_plan(
        req_payload.get("validated_plan"),
        context=dataset_context,
        config=plan_cfg,
        require_executable=False,
    )

    # For executable plans, confirm supplied permitted_tools matches derived stage permissions
    # (never allow inflated or forged permitted_tools!).
    if revalidated_plan.plan_status is PlanDecision.EXECUTABLE and revalidated_plan.steps:
        allowed_with = derive_stage_permitted_tools(
            revalidated_plan,
            application_enabled_tools=APPROVED_PLANNING_TOOL_ORDER,
            allow_supporting_inspect_schema=True,
        )
        allowed_without = derive_stage_permitted_tools(
            revalidated_plan,
            application_enabled_tools=APPROVED_PLANNING_TOOL_ORDER,
            allow_supporting_inspect_schema=False,
        )
        if req_payload["permitted_tools"] not in (allowed_with, allowed_without):
            raise _fail_integrity(
                "mismatched_reanalysis_permissions",
                "ValidatedReAnalysisRequest permitted_tools does not match validated_plan.",
            )

    try:
        return ValidatedReAnalysisRequest.model_validate(
            {
                "validated_plan": revalidated_plan,
                "permitted_tools": req_payload["permitted_tools"],
                "target_step_ids": req_payload["target_step_ids"],
                "additional_checks": req_payload["additional_checks"],
                "reason": req_payload["reason"],
            }
        )
    except ValidationError:
        raise _fail_integrity(
            "corrupt_reanalysis_request",
            "ValidatedReAnalysisRequest failed independent schema revalidation.",
        ) from None


def evaluate_reanalysis_admission(
    validated_reanalysis_request: ValidatedReAnalysisRequest | None,
    *,
    current_round: int,
    tool_context: AnalyticalToolContext,
    provider_budget: ProviderRequestBudget,
    config: VerifierStageConfig | None = None,
) -> ReAnalysisAdmissionDecision:
    """Deterministically evaluate whether a validated re-analysis recommendation may be admitted.

    Trust Boundary & Guarantees:
    - Independently revalidates `validated_reanalysis_request` and its nested
      `ValidatedInvestigationPlan` against active `tool_context` metadata so forged, bypassed,
      wrong-dataset, invalid-column, or permission-inflated plans ALWAYS fail closed.
    - Executes ZERO analytical tools and ZERO LLM SDK calls.
    - Never mutates `tool_context`, `provider_budget`, or `AnalyticalSession`.
    - Enforces `in_flight_requests == 0` and active/open context/session invariants.
    - Round 2 NEVER authorizes a third analytical round (`max_reanalysis_rounds_reached`).
    - Evaluates admission-time minimum capacity only; does NOT reserve runtime provider quota
      or guarantee Round 2 completion. `required_min_tool_calls` is a planned-step lower-bound
      estimate (`len(plan.steps)`), not a guaranteed count of runtime calls. Supporting
      `inspect_schema` is permitted when enabled, not mandatory.
    """
    if isinstance(current_round, bool) or current_round not in (1, 2):
        raise _fail_input("invalid_round_number", "current_round must be 1 or 2.")

    validated_config = revalidate_verifier_stage_config(config)
    active_context = _require_active_tool_context(tool_context)
    settled_budget = _require_settled_provider_budget(provider_budget)

    tool_cfg = active_context.config
    tool_counters = active_context.get_counters()
    remaining_provider = settled_budget.global_remaining_requests
    remaining_total_tools = max(0, tool_cfg.max_total_tool_calls - tool_counters.admitted_attempts)
    remaining_wall_clock = max(
        0.0, tool_cfg.max_tool_wall_clock_seconds - tool_counters.elapsed_seconds
    )

    if validated_reanalysis_request is None:
        return ReAnalysisAdmissionDecision(
            status=ReAnalysisAdmissionStatus.NOT_REQUESTED,
            admitted=False,
            denial_reasons=(),
            denial_messages=(),
            remaining_provider_requests=remaining_provider,
            required_provider_requests=0,
            remaining_total_tool_calls=remaining_total_tools,
            required_min_tool_calls=0,
            remaining_wall_clock_seconds=round(remaining_wall_clock, 3),
            admitted_plan=None,
            admitted_stage_tools=(),
        )

    clean_request = _revalidate_validated_reanalysis_request(
        validated_reanalysis_request,
        active_context=active_context,
        validated_config=validated_config,
    )

    plan = clean_request.validated_plan
    required_min_tools = len(plan.steps)
    required_provider = validated_config.min_provider_requests_for_reanalysis

    denial_reasons: list[str] = []

    if plan.plan_status is not PlanDecision.EXECUTABLE or required_min_tools == 0:
        denial_reasons.append("reanalysis_plan_not_executable")

    if validated_config.max_reanalysis_rounds == 0:
        denial_reasons.append("reanalysis_disabled")
    elif current_round >= 2 or current_round > validated_config.max_reanalysis_rounds:
        denial_reasons.append("max_reanalysis_rounds_reached")

    if remaining_provider < required_provider:
        denial_reasons.append("insufficient_provider_budget")

    if remaining_total_tools < required_min_tools:
        denial_reasons.append("insufficient_total_tool_budget")

    # Per-tool remaining admission limits & application allowlist check.
    needed_by_tool: Counter[AnalyticalToolName] = Counter(step.tool_name for step in plan.steps)
    for tool_name, needed_count in needed_by_tool.items():
        if tool_name not in validated_config.enabled_tools:
            if "operation_disabled" not in denial_reasons:
                denial_reasons.append("operation_disabled")
            continue
        limit = tool_cfg.per_tool_limits.limit_for(tool_name)
        used = tool_counters.admitted_attempts_by_tool.get(tool_name.value, 0)
        if (
            max(0, limit - used) < needed_count
            and "insufficient_per_tool_budget" not in denial_reasons
        ):
            denial_reasons.append("insufficient_per_tool_budget")

    # Authoritative evidence store admission checks: record-slot lower bound + non-zero remaining
    # byte budget (exact future result byte sizes remain runtime checks in AnalyticalToolContext).
    remaining_evidence_slots = max(
        0, tool_cfg.max_evidence_records - tool_counters.evidence_record_count
    )
    remaining_evidence_bytes = max(
        0, tool_cfg.max_total_evidence_bytes - tool_counters.evidence_total_bytes
    )
    if remaining_evidence_slots < required_min_tools or remaining_evidence_bytes <= 0:
        denial_reasons.append("insufficient_evidence_store_capacity")

    # Cooperative wall-clock time budget check (admission check only, NOT hard OS cancellation).
    if remaining_wall_clock <= 0.0:
        denial_reasons.append("cooperative_time_budget_expired")
    elif remaining_wall_clock < validated_config.min_remaining_wall_clock_seconds:
        denial_reasons.append("insufficient_remaining_wall_clock")

    # Deterministically knowable duplicate-call restriction check ONLY for operations guaranteed
    # to invoke exact parameterless `{}`: `inspect_schema`, or `count_rows` with NEITHER
    # `filter_columns` NOR `required_columns` (never falsely deny potentially filtered counts!).
    no_arg_counts: Counter[AnalyticalToolName] = Counter()
    for step in plan.steps:
        if step.operation is PlannedOperationCategory.INSPECT_SCHEMA:
            no_arg_counts[AnalyticalToolName.INSPECT_SCHEMA] += 1
        elif (
            step.operation is PlannedOperationCategory.COUNT_ROWS
            and not step.filter_columns
            and not step.required_columns
        ):
            no_arg_counts[AnalyticalToolName.COUNT_ROWS] += 1
    for tool_name, planned_count in no_arg_counts.items():
        canon_key = _parameterless_canonical_key(tool_name)
        already_used = active_context.get_canonical_call_count(canon_key)
        if (
            already_used + planned_count > tool_cfg.max_identical_calls
            and "duplicate_call_limit_exhausted" not in denial_reasons
        ):
            denial_reasons.append("duplicate_call_limit_exhausted")

    if denial_reasons:
        return ReAnalysisAdmissionDecision(
            status=ReAnalysisAdmissionStatus.DENIED,
            admitted=False,
            denial_reasons=tuple(denial_reasons),
            denial_messages=tuple(_DENIAL_MESSAGES[r] for r in denial_reasons),
            remaining_provider_requests=remaining_provider,
            required_provider_requests=required_provider,
            remaining_total_tool_calls=remaining_total_tools,
            required_min_tool_calls=required_min_tools,
            remaining_wall_clock_seconds=round(remaining_wall_clock, 3),
            admitted_plan=None,
            admitted_stage_tools=(),
        )

    admitted_tools = derive_stage_permitted_tools(
        plan,
        application_enabled_tools=validated_config.enabled_tools,
        allow_supporting_inspect_schema=validated_config.allow_supporting_inspect_schema,
    )
    return ReAnalysisAdmissionDecision(
        status=ReAnalysisAdmissionStatus.ADMITTED,
        admitted=True,
        denial_reasons=(),
        denial_messages=(),
        remaining_provider_requests=remaining_provider,
        required_provider_requests=required_provider,
        remaining_total_tool_calls=remaining_total_tools,
        required_min_tool_calls=required_min_tools,
        remaining_wall_clock_seconds=round(remaining_wall_clock, 3),
        admitted_plan=plan,
        admitted_stage_tools=admitted_tools,
    )


def validate_verification_assessment(
    candidate: CandidateVerificationAssessment,
    *,
    handoff: RevalidatedAnalystHandoff,
    tool_context: AnalyticalToolContext,
    provider_budget: ProviderRequestBudget,
    config: VerifierStageConfig | None = None,
) -> ValidatedVerificationAssessment:
    """Deterministically validate `CandidateVerificationAssessment` and apply admission policy.

    Trust Boundary:
    - Independently re-verifies `handoff` against active `tool_context` via
      `revalidate_analyst_handoff()` so a forged or mutated `RevalidatedAnalystHandoff` can
      NEVER promote altered findings into a validated assessment.

    Failure vs. Policy Denial Semantics:
    - Malformed/bypass `candidate` -> `OrchestrationOutputError`.
    - Unknown/wrong-round/duplicate/rejected-claim finding references, acceptance with zero
      verified findings, or malformed/unauthorized proposed re-analysis steps ->
      `OrchestrationVerificationError` (never silently repaired).
    - Unsettled `in_flight_requests`, forged handoff, mandatory-caveat overflow, or released
      context / closed session -> `OrchestrationIntegrityError` / `OrchestrationStateError`.
    - Structurally valid & authorized re-analysis recommendation denied due to round cap or
      resource exhaustion -> ordinary valid policy denial (`admission_decision.status="denied"`)
      with safe downgrade of `effective_decision` to `"accept"` (if verified findings were
      accepted) or `"insufficient_evidence"` (if none were accepted).
    """
    if type(handoff) is not RevalidatedAnalystHandoff:
        raise _fail_input(
            "invalid_verification_handoff",
            "handoff must be a RevalidatedAnalystHandoff returned by revalidate_analyst_handoff().",
        )
    validated_config = revalidate_verifier_stage_config(config)
    active_context = _require_active_tool_context(tool_context)
    settled_budget = _require_settled_provider_budget(provider_budget)

    # Independently re-verify handoff against authoritative active AnalyticalToolContext!
    fresh_handoff = revalidate_analyst_handoff(
        handoff.question_input,
        handoff.validated_plan,
        handoff.analyst_results,
        tool_context=active_context,
        config=validated_config,
        reanalysis_plan=handoff.reanalysis_plan,
    )
    if handoff.current_round != fresh_handoff.current_round or dict(
        handoff.verified_findings_by_ref
    ) != dict(fresh_handoff.verified_findings_by_ref):
        raise _fail_integrity(
            "corrupt_analyst_handoff",
            "Supplied RevalidatedAnalystHandoff diverged from authoritative revalidation.",
        )

    clean_candidate = revalidate_candidate_verification_assessment(candidate)

    # Validate every composite FindingRef against the authoritative verified finding set.
    valid_refs = set(fresh_handoff.verified_findings_by_ref.keys())
    for ref in clean_candidate.accepted_finding_refs:
        if ref.as_tuple() not in valid_refs:
            raise _fail_verification(
                "invalid_finding_reference",
                "Accepted finding reference does not exist in the verified findings set.",
            )
    for entry in clean_candidate.excluded_findings:
        if entry.finding_ref.as_tuple() not in valid_refs:
            raise _fail_verification(
                "invalid_finding_reference",
                "Excluded finding reference does not exist in the verified findings set.",
            )

    if clean_candidate.decision is VerificationDecision.ACCEPT and (
        not valid_refs or len(clean_candidate.accepted_finding_refs) == 0
    ):
        raise _fail_verification(
            "cannot_accept_without_verified_findings",
            "Cannot accept findings when zero deterministically verified findings exist.",
        )

    validated_req: ValidatedReAnalysisRequest | None = None
    if clean_candidate.decision is VerificationDecision.REQUEST_REANALYSIS:
        req = clean_candidate.reanalysis_request
        assert req is not None  # Enforced by CandidateVerificationAssessment invariant.

        orig_step_ids = {step.step_id for step in fresh_handoff.validated_plan.steps}
        for target_sid in req.target_step_ids:
            if target_sid not in orig_step_ids:
                raise _fail_verification(
                    "unknown_target_step_id",
                    "Re-analysis target_step_ids referenced a step not in the validated plan.",
                )

        if len(req.proposed_steps) > validated_config.max_reanalysis_steps:
            raise _fail_verification(
                "reanalysis_step_limit_exceeded",
                "Re-analysis proposed_steps exceeded configured max_reanalysis_steps.",
            )

        # Intersect with BOTH application config AND original validated plan enabled_tools so
        # re-analysis can NEVER broaden tool permissions.
        intersected_tools = tuple(
            tool
            for tool in APPROVED_PLANNING_TOOL_ORDER
            if tool in validated_config.enabled_tools
            and tool in fresh_handoff.validated_plan.enabled_tools
        )
        if not intersected_tools:
            raise _fail_verification(
                "operation_disabled",
                "No analytical tools remain enabled for re-analysis under application policy.",
            )

        reanalysis_planner_cfg = PlannerConfig(
            max_plan_steps=validated_config.max_reanalysis_steps,
            enabled_tools=intersected_tools,
            fail_fast_on_context_overflow=True,
            max_context_payload_bytes=validated_config.max_context_payload_bytes,
        )
        reanalysis_candidate_plan = CandidateInvestigationPlan(
            plan_status=PlanDecision.EXECUTABLE,
            objective=req.objective,
            steps=list(req.proposed_steps),
        )
        try:
            validated_reanalysis_plan = validate_investigation_plan(
                reanalysis_candidate_plan,
                context=fresh_handoff.dataset_context,
                config=reanalysis_planner_cfg,
            )
        except OrchestrationPlanningError as exc:
            reason = exc.details.get("reason")
            clean_reason = reason if isinstance(reason, str) else "invalid_reanalysis_plan"
            raise _fail_verification(
                clean_reason,
                "Proposed re-analysis plan failed deterministic plan validation.",
            ) from None

        reanalysis_tools = derive_stage_permitted_tools(
            validated_reanalysis_plan,
            application_enabled_tools=intersected_tools,
            allow_supporting_inspect_schema=validated_config.allow_supporting_inspect_schema,
        )
        validated_req = ValidatedReAnalysisRequest(
            validated_plan=validated_reanalysis_plan,
            permitted_tools=reanalysis_tools,
            target_step_ids=tuple(req.target_step_ids),
            additional_checks=tuple(req.additional_checks),
            reason=req.reason,
        )

    admission = evaluate_reanalysis_admission(
        validated_req,
        current_round=fresh_handoff.current_round,
        tool_context=active_context,
        provider_budget=settled_budget,
        config=validated_config,
    )

    # Determine application-approved effective_decision and merge limitations in strict
    # priority tiers so mandatory deterministic caveats NEVER silently disappear:
    # - Tier 1 (mandatory policy caveats): re-analysis denial, non-causation, partial status.
    # - Tier 2 (mandatory handoff deterministic caveats): rejected claims, ranking/truncation/
    #   precision/warnings from Round 1 & Round 2.
    #   (If Tier 1 + Tier 2 alone exceed MAX_INVESTIGATION_LIMITATIONS -> fail closed!)
    # - Tier 3 (unverified model-generated limitations): fill remaining capacity only.
    effective_decision = clean_candidate.decision
    merged_limitations: list[str] = []
    seen_lim: set[str] = set()

    if (
        clean_candidate.decision is VerificationDecision.REQUEST_REANALYSIS
        and not admission.admitted
    ):
        if len(clean_candidate.accepted_finding_refs) > 0:
            effective_decision = VerificationDecision.ACCEPT
        else:
            effective_decision = VerificationDecision.INSUFFICIENT_EVIDENCE
        for msg in admission.denial_messages:
            _append_unique_bounded(
                merged_limitations,
                seen_lim,
                f"Re-analysis denied: {msg}",
                fail_on_overflow=True,
            )

    if clean_candidate.causal_overclaim_detected:
        _append_unique_bounded(
            merged_limitations,
            seen_lim,
            _CAUSAL_OVERCLAIM_CAVEAT,
            fail_on_overflow=True,
        )

    has_unanswered = any(bool(res.unanswered_aspects) for res in fresh_handoff.analyst_results)
    if effective_decision is VerificationDecision.ACCEPT and (
        bool(clean_candidate.identified_gaps) or has_unanswered
    ):
        _append_unique_bounded(
            merged_limitations,
            seen_lim,
            _PARTIAL_COMPLETENESS_CAVEAT,
            fail_on_overflow=True,
        )

    for res in fresh_handoff.analyst_results:
        for lim in res.verification.deterministic_limitations:
            _append_unique_bounded(merged_limitations, seen_lim, lim, fail_on_overflow=True)

    for lim in clean_candidate.identified_limitations:
        _append_unique_bounded(merged_limitations, seen_lim, lim, fail_on_overflow=False)

    return ValidatedVerificationAssessment(
        current_round=fresh_handoff.current_round,
        dataset_fingerprint=fresh_handoff.dataset_context.dataset_fingerprint,
        dataset_profile_id=fresh_handoff.dataset_context.dataset_profile_id,
        candidate_decision=clean_candidate.decision,
        effective_decision=effective_decision,
        accepted_finding_refs=tuple(clean_candidate.accepted_finding_refs),
        excluded_findings=tuple(clean_candidate.excluded_findings),
        relevance_assessment=clean_candidate.relevance_assessment,
        methodology_assessment=clean_candidate.methodology_assessment,
        completeness_assessment=clean_candidate.completeness_assessment,
        causal_overclaim_detected=clean_candidate.causal_overclaim_detected,
        identified_gaps=tuple(clean_candidate.identified_gaps),
        identified_limitations=tuple(merged_limitations),
        validated_reanalysis_request=validated_req,
        admission_decision=admission,
    )
