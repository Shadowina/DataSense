"""Strict, framework-independent Data Analyst & claim-level verification contracts (Phase 3.3).

Zero CrewAI or google-genai imports:
- Importing this module does NOT import `crewai`, `google.genai`, read credentials, touch
  the filesystem, or initiate provider requests.
- Reuses Phase 2.4.5 `CandidateEvidenceClaim`, `VerifiedAnalyticalFinding`,
  `EvidenceReferenceSummary`, `SanitizedToolFailureSummary`, and `VERIFICATION_SCOPE_NOTICE`
  without duplicating claim or evidence schemas.
- Separates untrusted model-generated `CandidateAnalysisOutput` (and untrusted step completion
  assertions) from application-owned `IndexedVerifiedFinding`, `ClaimRejectionRecord`,
  `DeterministicVerificationResult`, `AnalystStageConfig`, `AnalystStageMetrics`, and
  `DataAnalystStageResult`.
- Application-owned contracts use deeply immutable `tuple[...]` containers; candidate models
  retain `list[...]` for Gemini `response_json_schema` compatibility paired with strict
  independent anti-bypass revalidation and defensive cloning at trust boundaries.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from datasense.analytics.models import EvidenceRecord
from datasense.llm.budget import ProviderRequestCounters
from datasense.orchestration.exceptions import (
    OrchestrationInputError,
    OrchestrationOutputError,
)
from datasense.orchestration.investigation_models import (
    DEFAULT_FLOAT_ABS_TOLERANCE,
    DEFAULT_FLOAT_REL_TOLERANCE,
    MAX_CANDIDATE_CLAIMS,
    MAX_CLAIM_LABEL_LENGTH,
    MAX_EVIDENCE_ID_LENGTH,
    MAX_FLOAT_ABS_TOLERANCE,
    MAX_FLOAT_REL_TOLERANCE,
    MAX_INVESTIGATION_LIMITATION_LENGTH,
    MAX_INVESTIGATION_LIMITATIONS,
    MAX_NARRATIVE_LENGTH,
    MAX_TOOL_FAILURES_RETAINED,
    VERIFICATION_SCOPE_NOTICE,
    CandidateEvidenceClaim,
    EvidenceReferenceSummary,
    SanitizedToolFailureSummary,
    VerifiedAnalyticalFinding,
    _validate_strict_finite_float_bounds,
)
from datasense.orchestration.models import (
    MAX_FAILURE_MESSAGE_LENGTH,
    MAX_FAILURE_REASON_LENGTH,
    _collect_sanitized_validation_details,
    _extract_strict_model_payload,
    _has_control_chars,
    _validate_bounded_text,
    _validate_bounded_unique_str_list,
)
from datasense.orchestration.planning_models import (
    APPROVED_PLANNING_TOOL_ORDER,
    DEFAULT_MAX_DATASET_CONTEXT_BYTES,
    DEFAULT_MAX_PLAN_STEPS,
    MAX_BOUNDED_IDENTIFIER_LENGTH,
    MAX_DATASET_CONTEXT_BYTES,
    MAX_PLAN_STEPS,
    MIN_DATASET_CONTEXT_BYTES,
    MIN_PLAN_STEPS,
    _validate_enabled_tools_input,
    _validate_step_id,
    _validate_strict_int_bounds,
    _validate_strict_non_negative_int,
)
from datasense.tools.config import AnalyticalToolName

# ---------------------------------------------------------------------------
# Documented bounds & defaults (Phase 3.3)
# ---------------------------------------------------------------------------

DEFAULT_ANALYST_MAX_ITER = 8
MIN_ANALYST_MAX_ITER = 1
MAX_ANALYST_MAX_ITER = 15

MIN_ANALYSIS_ROUND = 1
MAX_ANALYSIS_ROUND = 2

MAX_UNANSWERED_ASPECTS = 15
MAX_UNANSWERED_ASPECT_LENGTH = 300

_FINDING_ID_RE = re.compile(r"^F[1-9][0-9]*$")

# Allowlisted deterministic per-claim rejection reasons (never includes fatal integrity errors).
ALLOWED_CLAIM_REJECTION_REASONS: frozenset[str] = frozenset(
    {
        "unknown_evidence_id",
        "unknown_evidence_column",
        "invalid_evidence_row_index",
        "ambiguous_scalar_evidence",
        "unknown_row_key_column",
        "row_key_mismatch",
        "ambiguous_row_key",
        "truncated_ranking_evidence",
        "precision_limited_ranking_evidence",
        "invalid_rank_direction",
        "missing_or_mismatched_order_by",
        "null_top_ranked_value",
        "tied_top_ranked_value",
        "unverifiable_top_rank_ties",
        "ranking_order_inconsistent",
        "non_comparable_ranking_values",
        "claim_value_mismatch",
    }
)


# ---------------------------------------------------------------------------
# Untrusted model-generated Data Analyst output contract
# ---------------------------------------------------------------------------


def _validate_unique_step_id_list(value: Any, *, field_name: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list of step IDs.")
    if len(value) > MAX_PLAN_STEPS:
        raise ValueError(f"{field_name} must contain at most {MAX_PLAN_STEPS} items.")
    seen: set[str] = set()
    normalized: list[str] = []
    for item in value:
        sid = _validate_step_id(item, field_name=f"{field_name} item")
        if sid in seen:
            raise ValueError(f"{field_name} must not contain duplicate step IDs.")
        seen.add(sid)
        normalized.append(sid)
    return normalized


class CandidateAnalysisOutput(BaseModel):
    """Untrusted structured output emitted by the Phase 3.3 Data Analyst Crew.

    - Reuses `CandidateEvidenceClaim` from Phase 2.4.5 directly.
    - `executed_step_ids` and `skipped_step_ids` are model-asserted completion claims and remain
      strictly untrusted; they do not establish deterministic step execution.
    - Never carries authoritative counters, evidence snapshots, dataset identity, verified
      status, or tool permissions.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    answer_status: Literal["answered", "insufficient_evidence", "unsupported"]
    candidate_claims: list[CandidateEvidenceClaim] = Field(default_factory=list)
    executed_step_ids: list[str] = Field(default_factory=list)
    skipped_step_ids: list[str] = Field(default_factory=list)
    unanswered_aspects: list[str] = Field(default_factory=list)
    unverified_narrative: str
    limitations: list[str] = Field(default_factory=list)

    @field_validator("candidate_claims", mode="before")
    @classmethod
    def _validate_candidate_claims(cls, value: Any) -> list[Any]:
        if not isinstance(value, list):
            raise ValueError("candidate_claims must be a list.")
        if len(value) > MAX_CANDIDATE_CLAIMS:
            raise ValueError(f"candidate_claims must contain at most {MAX_CANDIDATE_CLAIMS} items.")
        return list(value)

    @field_validator("executed_step_ids", mode="before")
    @classmethod
    def _validate_executed_step_ids(cls, value: Any) -> list[str]:
        return _validate_unique_step_id_list(value, field_name="executed_step_ids")

    @field_validator("skipped_step_ids", mode="before")
    @classmethod
    def _validate_skipped_step_ids(cls, value: Any) -> list[str]:
        return _validate_unique_step_id_list(value, field_name="skipped_step_ids")

    @field_validator("unanswered_aspects", mode="before")
    @classmethod
    def _validate_unanswered_aspects(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("unanswered_aspects must be a list of strings.")
        if len(value) == 0:
            return []
        return _validate_bounded_unique_str_list(
            value,
            field_name="unanswered_aspects",
            min_items=1,
            max_items=MAX_UNANSWERED_ASPECTS,
            max_item_length=MAX_UNANSWERED_ASPECT_LENGTH,
        )

    @field_validator("unverified_narrative", mode="before")
    @classmethod
    def _validate_narrative(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="unverified_narrative",
            max_length=MAX_NARRATIVE_LENGTH,
            allow_newlines=True,
        )

    @field_validator("limitations", mode="before")
    @classmethod
    def _validate_limitations(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("limitations must be a list of strings.")
        if len(value) == 0:
            return []
        return _validate_bounded_unique_str_list(
            value,
            field_name="limitations",
            min_items=1,
            max_items=MAX_INVESTIGATION_LIMITATIONS,
            max_item_length=MAX_INVESTIGATION_LIMITATION_LENGTH,
        )

    @model_validator(mode="after")
    def _validate_analysis_invariants(self) -> CandidateAnalysisOutput:
        if self.answer_status == "answered" and len(self.candidate_claims) == 0:
            raise ValueError("answer_status='answered' requires at least one candidate claim.")
        overlap = set(self.executed_step_ids) & set(self.skipped_step_ids)
        if overlap:
            raise ValueError("executed_step_ids and skipped_step_ids must be disjoint.")
        return self


def revalidate_candidate_analysis_output(
    value: Any,
    *,
    valid_plan_step_ids: frozenset[str] | None = None,
) -> CandidateAnalysisOutput:
    """Independently revalidate `CandidateAnalysisOutput` with defensive cloning.

    Rejects wrong types, `model_construct` / `model_copy` bypasses, extra attributes, malformed
    nested `CandidateEvidenceClaim` objects, mutated lists, and (when `valid_plan_step_ids` is
    supplied) references to unknown plan step IDs.
    """
    if type(value) is not CandidateAnalysisOutput:
        raise OrchestrationOutputError(
            "Candidate analysis output must be a validated CandidateAnalysisOutput.",
            details={"reason": "unexpected_output_type"},
        )
    payload, err_kind = _extract_strict_model_payload(
        value,
        CandidateAnalysisOutput,
        list_fields=frozenset(
            {
                "candidate_claims",
                "executed_step_ids",
                "skipped_step_ids",
                "unanswered_aspects",
                "limitations",
            }
        ),
    )
    if err_kind == "unexpected_fields":
        raise OrchestrationOutputError(
            "Candidate analysis output contained unexpected extra fields.",
            details={"reason": "unexpected_output_fields"},
        )
    if err_kind == "incomplete_fields" or payload is None:
        raise OrchestrationOutputError(
            "Candidate analysis output is missing required fields.",
            details={"reason": "incomplete_structured_output"},
        )

    raw_claims = payload.get("candidate_claims")
    if not isinstance(raw_claims, list):
        raise OrchestrationOutputError(
            "Candidate analysis output has invalid candidate_claims.",
            details={"reason": "invalid_structured_output"},
        )
    rebuilt_claims: list[dict[str, Any]] = []
    for item in raw_claims:
        if type(item) is not CandidateEvidenceClaim:
            raise OrchestrationOutputError(
                "Candidate claim has unexpected type.",
                details={"reason": "invalid_structured_output"},
            )
        claim_payload, claim_err = _extract_strict_model_payload(item, CandidateEvidenceClaim)
        if claim_err is not None or claim_payload is None:
            raise OrchestrationOutputError(
                "Candidate claim contained unexpected or missing fields.",
                details={"reason": "unexpected_output_fields"},
            )
        rebuilt_claims.append(claim_payload)

    rebuilt = dict(payload)
    rebuilt["candidate_claims"] = rebuilt_claims

    failure_details: dict[str, Any] | None = None
    validated: CandidateAnalysisOutput | None = None
    try:
        validated = CandidateAnalysisOutput.model_validate(rebuilt)
    except ValidationError as exc:
        failure_details = _collect_sanitized_validation_details(
            exc, CandidateAnalysisOutput, reason="invalid_structured_output"
        )
    if validated is None:
        raise OrchestrationOutputError(
            "Candidate analysis output failed independent schema revalidation.",
            details=failure_details,
        )

    if valid_plan_step_ids is not None:
        all_reported = set(validated.executed_step_ids) | set(validated.skipped_step_ids)
        if not all_reported.issubset(valid_plan_step_ids):
            raise OrchestrationOutputError(
                "Candidate analysis output referenced an unknown plan step identifier.",
                details={"reason": "unknown_plan_step_id"},
            )

    return validated


# ---------------------------------------------------------------------------
# Application-owned deterministic claim-level verification contracts
# ---------------------------------------------------------------------------


class IndexedVerifiedFinding(BaseModel):
    """Application-owned verified finding with a round-local `finding_id` and `round_number`.

    Identity scope:
    - `finding_id` (`"F1"`, `"F2"`, ...) is strictly **round-local** within one
      `DeterministicVerificationResult`.
    - Across multi-round investigations (`round_number` in `1..2`), the authoritative
      unambiguous finding reference for downstream handoff (e.g., Phase 3.4 Verification
      Analyst) is the composite pair `(round_number, finding_id)` exposed via
      `composite_finding_ref`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    round_number: int = 1
    finding_id: str
    claim_index: int
    finding: VerifiedAnalyticalFinding

    @field_validator("round_number", mode="before")
    @classmethod
    def _validate_round_number(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="round_number",
            min_value=MIN_ANALYSIS_ROUND,
            max_value=MAX_ANALYSIS_ROUND,
        )

    @field_validator("finding_id", mode="before")
    @classmethod
    def _validate_finding_id(cls, value: Any) -> str:
        if not isinstance(value, str) or not _FINDING_ID_RE.match(value):
            raise ValueError("finding_id must match ^F[1-9][0-9]*$.")
        return value

    @field_validator("claim_index", mode="before")
    @classmethod
    def _validate_claim_index(cls, value: Any) -> int:
        return _validate_strict_non_negative_int(value, field_name="claim_index")

    @property
    def composite_finding_ref(self) -> tuple[int, str]:
        """Authoritative cross-round composite finding reference `(round_number, finding_id)`."""
        return (self.round_number, self.finding_id)


class ClaimRejectionRecord(BaseModel):
    """Application-owned, sanitized record for a single deterministically rejected claim."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    claim_index: int
    label: str
    evidence_id: str
    reason: str
    message: str

    @field_validator("claim_index", mode="before")
    @classmethod
    def _validate_claim_index(cls, value: Any) -> int:
        return _validate_strict_non_negative_int(value, field_name="claim_index")

    @field_validator("label", mode="before")
    @classmethod
    def _validate_label(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="label",
            max_length=MAX_CLAIM_LABEL_LENGTH,
        )

    @field_validator("evidence_id", mode="before")
    @classmethod
    def _validate_evidence_id(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="evidence_id",
            max_length=MAX_EVIDENCE_ID_LENGTH,
        )

    @field_validator("reason", mode="before")
    @classmethod
    def _validate_reason(cls, value: Any) -> str:
        clean = _validate_bounded_text(
            value,
            field_name="reason",
            max_length=MAX_FAILURE_REASON_LENGTH,
        )
        if clean not in ALLOWED_CLAIM_REJECTION_REASONS:
            raise ValueError("reason must be an allowlisted deterministic claim rejection code.")
        return clean

    @field_validator("message", mode="before")
    @classmethod
    def _validate_message(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="message",
            max_length=MAX_FAILURE_MESSAGE_LENGTH,
        )


class DeterministicVerificationResult(BaseModel):
    """Application-owned claim-level verification outcome separating accepted & rejected claims.

    Status & Completeness Semantics:
    - `candidate_answer_status` is strictly an **untrusted model-generated** proposed status.
    - `effective_answer_status` is strictly a **deterministic provisional status**, NOT an
      authoritative final completeness decision. It enforces only the structural floor that
      `"answered"` downgrades to `"insufficient_evidence"` when zero claims pass verification.
      Having `effective_answer_status == "answered"` with one or more accepted claims establishes
      factual support for those accepted claims only — it NEVER implies that the entire user
      question has been semantically answered (especially when `rejected_claims` or
      `unanswered_aspects` are non-empty).

    Snapshot & Mutability Semantics:
    - `evidence_records` is an immutable `tuple[EvidenceRecord, ...]` holding **detached
      deep-copied snapshots** isolated from the caller-owned `AnalyticalToolContext`, NOT
      recursively immutable objects (nested Phase 2 `EvidenceRecord.result.rows`, `columns`,
      `warnings`, `precision_limitations`, and Phase 2 `list` fields on `VerifiedAnalyticalFinding`
      and `EvidenceReferenceSummary` remain mutable Python containers).
    - Direct mutation of `verification.evidence_records` cannot mutate `AnalyticalToolContext`;
      prefer `get_evidence(evidence_id)` for fresh defensive deep copies. Downstream handoffs
      (Phases 3.4–3.6) MUST independently revalidate detached snapshots before trusting them.

    Invariants:
    - Any claim failing deterministic verification lands strictly in `rejected_claims` and NEVER
      enters `verified_findings`.
    - When `verified_findings` is empty, `effective_answer_status` can NEVER be `"answered"`.
    - `all_claims_verified` is `True` iff `accepted_claim_count > 0` and
      `rejected_claim_count == 0`.
    - Every `IndexedVerifiedFinding` carries `item.round_number == self.round_number`; its
      round-local `finding_id` paired with `round_number` (`composite_finding_ref`) is the
      unambiguous cross-round reference.
    - `evidence_records` contains detached deep copies strictly for evidence cited by accepted
      findings, 1-to-1 with `evidence_references`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    round_number: int = 1
    dataset_fingerprint: str
    dataset_profile_id: str
    candidate_answer_status: Literal["answered", "insufficient_evidence", "unsupported"]
    effective_answer_status: Literal["answered", "insufficient_evidence", "unsupported"]
    verified_findings: tuple[IndexedVerifiedFinding, ...] = ()
    rejected_claims: tuple[ClaimRejectionRecord, ...] = ()
    evidence_references: tuple[EvidenceReferenceSummary, ...] = ()
    evidence_records: tuple[EvidenceRecord, ...] = ()
    accepted_claim_count: int = 0
    rejected_claim_count: int = 0
    total_claims_evaluated: int = 0
    all_claims_verified: bool = False
    deterministic_limitations: tuple[str, ...] = ()
    verification_scope_notice: str = VERIFICATION_SCOPE_NOTICE

    @field_validator("round_number", mode="before")
    @classmethod
    def _validate_round_number(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="round_number",
            min_value=MIN_ANALYSIS_ROUND,
            max_value=MAX_ANALYSIS_ROUND,
        )

    @field_validator("dataset_fingerprint", "dataset_profile_id", mode="before")
    @classmethod
    def _validate_ids(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="dataset identifier",
            max_length=MAX_BOUNDED_IDENTIFIER_LENGTH,
        )

    @field_validator(
        "accepted_claim_count",
        "rejected_claim_count",
        "total_claims_evaluated",
        mode="before",
    )
    @classmethod
    def _validate_counts(cls, value: Any) -> int:
        return _validate_strict_non_negative_int(value, field_name="claim count")

    @field_validator("all_claims_verified", mode="before")
    @classmethod
    def _validate_all_verified(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError("all_claims_verified must be a strict boolean.")
        return value

    @model_validator(mode="after")
    def _check_verification_invariants(self) -> DeterministicVerificationResult:
        if self.accepted_claim_count != len(self.verified_findings):
            raise ValueError("accepted_claim_count must match len(verified_findings).")
        if self.rejected_claim_count != len(self.rejected_claims):
            raise ValueError("rejected_claim_count must match len(rejected_claims).")
        if self.total_claims_evaluated != self.accepted_claim_count + self.rejected_claim_count:
            raise ValueError(
                "total_claims_evaluated must equal accepted_claim_count + rejected_claim_count."
            )
        if len(self.verified_findings) == 0 and self.effective_answer_status == "answered":
            raise ValueError(
                "effective_answer_status cannot be 'answered' when zero claims are verified."
            )
        expected_all_verified = self.accepted_claim_count > 0 and self.rejected_claim_count == 0
        if self.all_claims_verified != expected_all_verified:
            raise ValueError(
                "all_claims_verified must be True iff accepted_claim_count > 0 and "
                "rejected_claim_count == 0."
            )
        finding_ids = [item.finding_id for item in self.verified_findings]
        if len(set(finding_ids)) != len(finding_ids):
            raise ValueError("verified_findings finding_ids must be unique.")
        for item in self.verified_findings:
            if item.round_number != self.round_number:
                raise ValueError("Every verified finding round_number must match result round.")

        accepted_indices = {item.claim_index for item in self.verified_findings}
        rejected_indices = {item.claim_index for item in self.rejected_claims}
        if accepted_indices & rejected_indices:
            raise ValueError("A claim_index cannot be both accepted and rejected.")

        ref_ids = [ref.evidence_id for ref in self.evidence_references]
        rec_ids = [rec.evidence_id for rec in self.evidence_records]
        if len(set(ref_ids)) != len(ref_ids) or ref_ids != rec_ids:
            raise ValueError("evidence_references and evidence_records must align 1-to-1.")
        ref_id_set = set(ref_ids)
        for item in self.verified_findings:
            if item.finding.evidence_id not in ref_id_set:
                raise ValueError(
                    "Every verified finding evidence_id must exist in evidence_records."
                )
        for rec in self.evidence_records:
            if (
                rec.dataset_fingerprint != self.dataset_fingerprint
                or rec.dataset_profile_id != self.dataset_profile_id
            ):
                raise ValueError("Retained EvidenceRecord dataset identity mismatch.")
        return self

    def get_evidence(self, evidence_id: str) -> EvidenceRecord | None:
        """Return a fresh defensive deep-copy snapshot of cited authoritative evidence, or None."""
        if not isinstance(evidence_id, str) or not evidence_id:
            return None
        for rec in self.evidence_records:
            if rec.evidence_id == evidence_id:
                return rec.model_copy(deep=True)
        return None


# ---------------------------------------------------------------------------
# Application-owned Analyst stage configuration, metrics, & result contracts
# ---------------------------------------------------------------------------


class AnalystStageConfig(BaseModel):
    """Frozen, validated application-owned configuration for the Phase 3.3 Data Analyst stage.

    - `fail_fast_on_context_overflow` is locked strictly to `Literal[True] = True` because
      automatic context summarization (`respect_context_window=True`) and compaction
      (`use_better_compaction=True`) are prohibited in the Data Analyst stage.
    - `enabled_tools` is the outer application-approved tool allowlist; actual stage tools are
      computed by intersecting planned tools (plus optional supporting `inspect_schema`) with
      `enabled_tools` and `validated_plan.enabled_tools`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    round_number: int = 1
    enabled_tools: tuple[AnalyticalToolName, ...] = APPROVED_PLANNING_TOOL_ORDER
    allow_supporting_inspect_schema: bool = True
    max_plan_steps: int = DEFAULT_MAX_PLAN_STEPS
    max_iter: int = DEFAULT_ANALYST_MAX_ITER
    fail_fast_on_context_overflow: Literal[True] = True
    max_context_payload_bytes: int = DEFAULT_MAX_DATASET_CONTEXT_BYTES
    float_abs_tolerance: float = DEFAULT_FLOAT_ABS_TOLERANCE
    float_rel_tolerance: float = DEFAULT_FLOAT_REL_TOLERANCE

    @field_validator("round_number", mode="before")
    @classmethod
    def _validate_round_number(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="round_number",
            min_value=MIN_ANALYSIS_ROUND,
            max_value=MAX_ANALYSIS_ROUND,
        )

    @field_validator("enabled_tools", mode="before")
    @classmethod
    def _validate_enabled_tools_field(cls, value: Any) -> tuple[AnalyticalToolName, ...]:
        return _validate_enabled_tools_input(value)

    @field_validator("allow_supporting_inspect_schema", mode="before")
    @classmethod
    def _validate_supporting_flag(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError("allow_supporting_inspect_schema must be a strict boolean.")
        return value

    @field_validator("max_plan_steps", mode="before")
    @classmethod
    def _validate_max_plan_steps(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_plan_steps",
            min_value=MIN_PLAN_STEPS,
            max_value=MAX_PLAN_STEPS,
        )

    @field_validator("max_iter", mode="before")
    @classmethod
    def _validate_max_iter(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_iter",
            min_value=MIN_ANALYST_MAX_ITER,
            max_value=MAX_ANALYST_MAX_ITER,
        )

    @field_validator("fail_fast_on_context_overflow", mode="before")
    @classmethod
    def _validate_fail_fast(cls, value: Any) -> Literal[True]:
        if value is not True:
            raise ValueError(
                "fail_fast_on_context_overflow must be True for Data Analyst stage; "
                "automatic context summarization and compaction are prohibited."
            )
        return True

    @field_validator("max_context_payload_bytes", mode="before")
    @classmethod
    def _validate_max_context_bytes(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_context_payload_bytes",
            min_value=MIN_DATASET_CONTEXT_BYTES,
            max_value=MAX_DATASET_CONTEXT_BYTES,
        )

    @field_validator("float_abs_tolerance", mode="before")
    @classmethod
    def _validate_float_abs_tol(cls, value: Any) -> float:
        return _validate_strict_finite_float_bounds(
            value,
            field_name="float_abs_tolerance",
            min_inclusive=0.0,
            max_inclusive=MAX_FLOAT_ABS_TOLERANCE,
        )

    @field_validator("float_rel_tolerance", mode="before")
    @classmethod
    def _validate_float_rel_tol(cls, value: Any) -> float:
        return _validate_strict_finite_float_bounds(
            value,
            field_name="float_rel_tolerance",
            min_inclusive=0.0,
            max_inclusive=MAX_FLOAT_REL_TOLERANCE,
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> AnalystStageConfig:
        """Sanitized programmatic constructor for `AnalystStageConfig`."""
        if not isinstance(data, Mapping):
            raise OrchestrationInputError(
                "Analyst stage configuration must be a mapping.",
                details={"reason": "invalid_analyst_config"},
            )
        failure_details: dict[str, Any] | None = None
        try:
            return cls(**data)
        except ValidationError as exc:
            failure_details = _collect_sanitized_validation_details(
                exc, cls, reason="invalid_analyst_config"
            )
        raise OrchestrationInputError("Invalid AnalystStageConfig.", details=failure_details)


def revalidate_analyst_stage_config(value: Any) -> AnalystStageConfig:
    """Independently revalidate an `AnalystStageConfig` against bypass construction."""
    if value is None:
        return AnalystStageConfig()
    if type(value) is not AnalystStageConfig:
        raise OrchestrationInputError(
            "config must be None or a validated AnalystStageConfig instance.",
            details={"reason": "invalid_analyst_config_type"},
        )
    payload, err_kind = _extract_strict_model_payload(value, AnalystStageConfig)
    if err_kind is not None or payload is None:
        raise OrchestrationInputError(
            "AnalystStageConfig failed strict integrity validation.",
            details={"reason": "invalid_analyst_config"},
        )
    if payload.get("fail_fast_on_context_overflow") is not True:
        raise OrchestrationInputError(
            "AnalystStageConfig requires fail_fast_on_context_overflow=True.",
            details={"reason": "invalid_analyst_config"},
        )
    failure_details: dict[str, Any] | None = None
    try:
        return AnalystStageConfig.model_validate(payload)
    except ValidationError as exc:
        failure_details = _collect_sanitized_validation_details(
            exc, AnalystStageConfig, reason="invalid_analyst_config"
        )
    raise OrchestrationInputError(
        "AnalystStageConfig failed independent schema revalidation.",
        details=failure_details,
    )


class AnalystStageMetrics(BaseModel):
    """Application-owned stage-specific deltas & cumulative accounting for Data Analyst."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    provider_counters: ProviderRequestCounters
    provider_requests_used: int
    tool_calls_admitted_delta: int
    tool_calls_succeeded_delta: int
    tool_calls_failed_delta: int
    tool_calls_interrupted_delta: int
    tool_calls_by_tool_delta: tuple[tuple[str, int], ...] = ()
    cumulative_tool_calls_admitted: int
    evidence_created_in_stage: tuple[str, ...] = ()
    evidence_created_count: int
    cumulative_evidence_count: int
    accepted_claim_count: int
    rejected_claim_count: int
    recoverable_tool_failures: int
    native_tool_calling_verified: Literal[True] = True
    elapsed_ms: float

    @field_validator(
        "provider_requests_used",
        "tool_calls_admitted_delta",
        "tool_calls_succeeded_delta",
        "tool_calls_failed_delta",
        "tool_calls_interrupted_delta",
        "cumulative_tool_calls_admitted",
        "evidence_created_count",
        "cumulative_evidence_count",
        "accepted_claim_count",
        "rejected_claim_count",
        "recoverable_tool_failures",
        mode="before",
    )
    @classmethod
    def _validate_counts(cls, value: Any) -> int:
        return _validate_strict_non_negative_int(value, field_name="metric counter")

    @field_validator("elapsed_ms", mode="before")
    @classmethod
    def _validate_elapsed_ms(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("elapsed_ms must be a finite non-negative number.")
        fval = float(value)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError("elapsed_ms must be a finite non-negative number.")
        return fval

    @model_validator(mode="after")
    def _check_metric_conservation(self) -> AnalystStageMetrics:
        if (
            self.tool_calls_succeeded_delta
            + self.tool_calls_failed_delta
            + self.tool_calls_interrupted_delta
            != self.tool_calls_admitted_delta
        ):
            raise ValueError("Tool outcome deltas must sum to tool_calls_admitted_delta.")
        if self.evidence_created_count != len(self.evidence_created_in_stage):
            raise ValueError("evidence_created_count must match len(evidence_created_in_stage).")
        if self.evidence_created_count > self.cumulative_evidence_count:
            raise ValueError("evidence_created_count cannot exceed cumulative_evidence_count.")
        if self.tool_calls_admitted_delta > self.cumulative_tool_calls_admitted:
            raise ValueError(
                "tool_calls_admitted_delta cannot exceed cumulative_tool_calls_admitted."
            )
        if (
            sum(count for _, count in self.tool_calls_by_tool_delta)
            != self.tool_calls_admitted_delta
        ):
            raise ValueError(
                "Sum of tool_calls_by_tool_delta must equal tool_calls_admitted_delta."
            )
        return self


class DataAnalystStageResult(BaseModel):
    """Application-owned detached snapshot returned by `run_data_analyst_stage()`.

    Snapshot semantics:
    - Detached from `AnalyticalToolContext` (mutating fields or nested lists inside
      `verification.evidence_records` cannot alter the caller-owned context), NOT recursively
      immutable. Callers should access evidence through `get_evidence(evidence_id)` for fresh
      defensive deep copies, and downstream handoffs (Phases 3.4–3.6) MUST independently
      revalidate detached snapshots before trusting them.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    question: str
    round_number: int
    dataset_fingerprint: str
    dataset_profile_id: str
    permitted_stage_tools: tuple[AnalyticalToolName, ...]
    verification: DeterministicVerificationResult
    untrusted_executed_step_ids: tuple[str, ...] = ()
    untrusted_skipped_step_ids: tuple[str, ...] = ()
    unanswered_aspects: tuple[str, ...] = ()
    unverified_narrative: str
    candidate_limitations: tuple[str, ...] = ()
    tool_failures: tuple[SanitizedToolFailureSummary, ...] = ()
    metrics: AnalystStageMetrics

    @field_validator("question", mode="before")
    @classmethod
    def _validate_question(cls, value: Any) -> str:
        if (
            not isinstance(value, str)
            or not value.strip()
            or _has_control_chars(value, allow_newlines=True)
        ):
            raise ValueError("question must be a valid nonblank string.")
        return value.strip()

    @field_validator("round_number", mode="before")
    @classmethod
    def _validate_round_number(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="round_number",
            min_value=MIN_ANALYSIS_ROUND,
            max_value=MAX_ANALYSIS_ROUND,
        )

    @field_validator("tool_failures", mode="before")
    @classmethod
    def _validate_tool_failures(cls, value: Any) -> tuple[Any, ...]:
        if not isinstance(value, (list, tuple)):
            raise ValueError("tool_failures must be a sequence.")
        if len(value) > MAX_TOOL_FAILURES_RETAINED:
            raise ValueError(
                f"tool_failures must contain at most {MAX_TOOL_FAILURES_RETAINED} items."
            )
        return tuple(value)

    @model_validator(mode="after")
    def _check_result_consistency(self) -> DataAnalystStageResult:
        if self.verification.round_number != self.round_number:
            raise ValueError("verification.round_number must match DataAnalystStageResult round.")
        if (
            self.verification.dataset_fingerprint != self.dataset_fingerprint
            or self.verification.dataset_profile_id != self.dataset_profile_id
        ):
            raise ValueError("verification dataset identity must match DataAnalystStageResult.")
        if (
            self.metrics.accepted_claim_count != self.verification.accepted_claim_count
            or self.metrics.rejected_claim_count != self.verification.rejected_claim_count
        ):
            raise ValueError("metrics claim counts must match verification claim counts.")
        return self

    def get_evidence(self, evidence_id: str) -> EvidenceRecord | None:
        """Return a fresh defensive deep-copy snapshot of cited authoritative evidence, or None."""
        return self.verification.get_evidence(evidence_id)
