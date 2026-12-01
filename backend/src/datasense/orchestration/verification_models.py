"""Strict, framework-independent Verification Analyst & re-analysis policy contracts (Phase 3.4).

Zero CrewAI or google-genai imports:
- Importing this module does NOT import `crewai`, `google.genai`, read credentials, touch
  the filesystem, or initiate provider requests.
- Separates untrusted model-generated `CandidateVerificationAssessment` / `ReAnalysisRequest`
  from application-owned `BoundedVerificationInput`, `ValidatedReAnalysisRequest`,
  `ReAnalysisAdmissionDecision`, `ValidatedVerificationAssessment`, `VerifierStageConfig`,
  `VerifierStageMetrics`, and `VerificationAnalystStageResult`.
- Preserves composite cross-round finding identity `(round_number, finding_id)` via strict
  `FindingRef(round_number, finding_id)` objects — never allowing ambiguous bare finding IDs.
- Application-owned contracts use deeply immutable `tuple[...]` containers; candidate models
  retain `list[...]` for Gemini `response_json_schema` compatibility paired with strict
  independent anti-bypass revalidation and defensive cloning at trust boundaries.
- Semantic completeness assessment is model-assisted and is NOT a deterministic correctness
  guarantee; deterministic factual verification (`evidence_verifier.py`) remains authoritative.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from enum import StrEnum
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
from datasense.orchestration.analysis_models import (
    MAX_ANALYSIS_ROUND,
    MIN_ANALYSIS_ROUND,
    ClaimRejectionRecord,
    IndexedVerifiedFinding,
)
from datasense.orchestration.exceptions import (
    OrchestrationInputError,
    OrchestrationOutputError,
)
from datasense.orchestration.investigation_models import (
    DEFAULT_FLOAT_ABS_TOLERANCE,
    DEFAULT_FLOAT_REL_TOLERANCE,
    MAX_CLAIM_LABEL_LENGTH,
    MAX_COLUMN_IDENTIFIER_LENGTH,
    MAX_EVIDENCE_ID_LENGTH,
    MAX_FLOAT_ABS_TOLERANCE,
    MAX_FLOAT_REL_TOLERANCE,
    MAX_INVESTIGATION_LIMITATION_LENGTH,
    MAX_INVESTIGATION_LIMITATIONS,
    MAX_QUESTION_LENGTH,
    MAX_RENDERED_STATEMENT_LENGTH,
    ClaimType,
    ClaimValueType,
    EvidenceReferenceSummary,
    RankingScope,
    StrictClaimScalarValue,
    _validate_strict_finite_float_bounds,
)
from datasense.orchestration.models import (
    _collect_sanitized_validation_details,
    _extract_strict_model_payload,
    _validate_bounded_text,
    _validate_bounded_unique_str_list,
)
from datasense.orchestration.planning_models import (
    APPROVED_PLANNING_TOOL_ORDER,
    DEFAULT_MAX_DATASET_CONTEXT_BYTES,
    MAX_BOUNDED_IDENTIFIER_LENGTH,
    MAX_DATASET_CONTEXT_BYTES,
    MAX_PLAN_OBJECTIVE_LENGTH,
    MAX_PLAN_STEPS,
    MIN_DATASET_CONTEXT_BYTES,
    BoundedColumnSummary,
    ExpectedStepOutputType,
    PlannedOperationCategory,
    PlanStep,
    ValidatedInvestigationPlan,
    _validate_enabled_tools_input,
    _validate_step_id,
    _validate_strict_int_bounds,
    _validate_strict_non_negative_int,
)
from datasense.tools.config import AnalyticalToolName

# ---------------------------------------------------------------------------
# Documented bounds & defaults (Phase 3.4)
# ---------------------------------------------------------------------------

DEFAULT_VERIFIER_MAX_ITER = 3
MIN_VERIFIER_MAX_ITER = 1
MAX_VERIFIER_MAX_ITER = 10

DEFAULT_MAX_VERIFICATION_INPUT_BYTES = 32_768
MIN_VERIFICATION_INPUT_BYTES = 2_048
MAX_VERIFICATION_INPUT_BYTES = 65_536

DEFAULT_MAX_REANALYSIS_ROUNDS = 1
MIN_REANALYSIS_ROUNDS = 0
MAX_REANALYSIS_ROUNDS = 1

DEFAULT_MAX_REANALYSIS_STEPS = 4
MIN_REANALYSIS_STEPS = 1
MAX_REANALYSIS_STEPS = 6

# Approved provisional minimum admission capacity from docs/MULTI_AGENT_WORKFLOW_DESIGN.md
# Sections 4.4 & 5.2: >= 2 (Analyst Rd 2) + 1 (Verifier Rd 2) + 1 (Report Generator) = 4.
# Enforces an admission-time floor of 4; actual runtime downstream reservation is deferred to
# Phase 3.6 Flow integration.
DEFAULT_MIN_PROVIDER_REQUESTS_FOR_REANALYSIS = 4
MIN_PROVIDER_RESERVE_FOR_REANALYSIS = 4
MAX_PROVIDER_RESERVE_FOR_REANALYSIS = 16

# Provisionally approved configurable default cooperative wall-clock floor for admitting Round 2.
DEFAULT_MIN_REMAINING_WALL_CLOCK_SECONDS = 5.0
MAX_MIN_REMAINING_WALL_CLOCK_SECONDS = 600.0

MAX_ASSESSMENT_TEXT_LENGTH = 800
MAX_EXCLUSION_REASON_LENGTH = 300
MAX_EXCLUDED_FINDINGS = 50
MAX_ACCEPTED_FINDINGS = 50
MAX_IDENTIFIED_GAPS = 15
MAX_IDENTIFIED_GAP_LENGTH = 300
MAX_REANALYSIS_TARGET_STEPS = 4
MAX_REANALYSIS_CHECKS = 4
MAX_REANALYSIS_CHECK_LENGTH = 300
MAX_REANALYSIS_REASON_LENGTH = 400

_FINDING_ID_RE = re.compile(r"^F[1-9][0-9]*$")

SEMANTIC_VERIFICATION_NOTICE = (
    "Verification Analyst semantic assessment is model-assisted and evaluates analytical "
    "relevance, completeness, methodology, and limitations relative to the user's question; "
    "it is NOT a deterministic correctness guarantee. `causal_overclaim_detected` is an "
    "untrusted model assessment (False does not prove absence of causal overclaiming), and "
    "all model-generated prose (relevance, methodology, completeness, identified gaps, and "
    "model limitations) is unverified prose, never independently verified factual claims. "
    "Deterministic factual verification against authoritative DuckDB EvidenceRecords remains "
    "solely authoritative for numerical accuracy, provenance, and query scope."
)

ALLOWED_ADMISSION_DENIAL_REASONS: frozenset[str] = frozenset(
    {
        "max_reanalysis_rounds_reached",
        "reanalysis_disabled",
        "insufficient_provider_budget",
        "insufficient_total_tool_budget",
        "insufficient_per_tool_budget",
        "insufficient_evidence_store_capacity",
        "duplicate_call_limit_exhausted",
        "cooperative_time_budget_expired",
        "insufficient_remaining_wall_clock",
        "reanalysis_plan_not_executable",
        "operation_disabled",
    }
)


class VerificationDecision(StrEnum):
    """Approved Verification Analyst candidate and effective decisions."""

    ACCEPT = "accept"
    REQUEST_REANALYSIS = "request_reanalysis"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class ReAnalysisAdmissionStatus(StrEnum):
    """Application-owned deterministic admission outcome for a re-analysis recommendation."""

    NOT_REQUESTED = "not_requested"
    ADMITTED = "admitted"
    DENIED = "denied"


# ---------------------------------------------------------------------------
# Composite cross-round finding reference & untrusted candidate assessment
# ---------------------------------------------------------------------------


class FindingRef(BaseModel):
    """Strict composite cross-round finding reference `(round_number, finding_id)`.

    Eliminates ambiguity across multi-round analyses where both Round 1 and Round 2 emit
    round-local finding IDs (`"F1"`, `"F2"`, ...). Bare string IDs are rejected.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    round_number: int
    finding_id: str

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

    def as_tuple(self) -> tuple[int, str]:
        """Return canonical composite identity tuple `(round_number, finding_id)`."""
        return (self.round_number, self.finding_id)


class ExcludedFindingEntry(BaseModel):
    """Model-proposed exclusion of one verified finding with a bounded rationale."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    finding_ref: FindingRef
    reason: str

    @field_validator("reason", mode="before")
    @classmethod
    def _validate_reason(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="reason",
            max_length=MAX_EXCLUSION_REASON_LENGTH,
        )


def _validate_unique_target_step_ids(value: Any) -> list[str]:
    if not isinstance(value, list):
        raise ValueError("target_step_ids must be a list of step IDs.")
    if len(value) > MAX_REANALYSIS_TARGET_STEPS:
        raise ValueError(
            f"target_step_ids must contain at most {MAX_REANALYSIS_TARGET_STEPS} items."
        )
    seen: set[str] = set()
    normalized: list[str] = []
    for item in value:
        sid = _validate_step_id(item, field_name="target_step_ids item")
        if sid in seen:
            raise ValueError("target_step_ids must not contain duplicate step IDs.")
        seen.add(sid)
        normalized.append(sid)
    return normalized


class ReAnalysisRequest(BaseModel):
    """Untrusted model-generated bounded recommendation for one additional analytical round.

    Reuses Phase 3.2 `PlanStep` for `proposed_steps` so every proposed analytical operation,
    column, filter, output type, precision constraint, and dependency is validated by the
    exact same deterministic `validate_investigation_plan()` rules.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    objective: str
    proposed_steps: list[PlanStep]
    target_step_ids: list[str] = Field(default_factory=list)
    additional_checks: list[str]
    reason: str

    @field_validator("objective", mode="before")
    @classmethod
    def _validate_objective(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="objective",
            max_length=MAX_PLAN_OBJECTIVE_LENGTH,
        )

    @field_validator("proposed_steps", mode="before")
    @classmethod
    def _validate_proposed_steps(cls, value: Any) -> list[Any]:
        if not isinstance(value, list):
            raise ValueError("proposed_steps must be a list of PlanStep items.")
        if not (MIN_REANALYSIS_STEPS <= len(value) <= MAX_REANALYSIS_STEPS):
            raise ValueError(
                f"proposed_steps must contain between {MIN_REANALYSIS_STEPS} and "
                f"{MAX_REANALYSIS_STEPS} steps."
            )
        return list(value)

    @field_validator("target_step_ids", mode="before")
    @classmethod
    def _validate_target_steps(cls, value: Any) -> list[str]:
        return _validate_unique_target_step_ids(value)

    @field_validator("additional_checks", mode="before")
    @classmethod
    def _validate_additional_checks(cls, value: Any) -> list[str]:
        return _validate_bounded_unique_str_list(
            value,
            field_name="additional_checks",
            min_items=1,
            max_items=MAX_REANALYSIS_CHECKS,
            max_item_length=MAX_REANALYSIS_CHECK_LENGTH,
        )

    @field_validator("reason", mode="before")
    @classmethod
    def _validate_reason(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="reason",
            max_length=MAX_REANALYSIS_REASON_LENGTH,
        )


class CandidateVerificationAssessment(BaseModel):
    """Untrusted structured output emitted by the Phase 3.4 Verification Analyst Crew.

    - Uses `list[...]` containers for Gemini `response_json_schema` compatibility and is
      independently cloned and revalidated via `revalidate_candidate_verification_assessment()`.
    - Never carries authoritative factual verification status, provider/tool counters,
      dataset identity, evidence records, permissions, remaining budgets, or workflow transitions.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    decision: VerificationDecision
    accepted_finding_refs: list[FindingRef] = Field(default_factory=list)
    excluded_findings: list[ExcludedFindingEntry] = Field(default_factory=list)
    relevance_assessment: str
    methodology_assessment: str
    completeness_assessment: str
    causal_overclaim_detected: bool
    identified_gaps: list[str] = Field(default_factory=list)
    identified_limitations: list[str] = Field(default_factory=list)
    reanalysis_request: ReAnalysisRequest | None = None

    @field_validator("accepted_finding_refs", mode="before")
    @classmethod
    def _validate_accepted_refs(cls, value: Any) -> list[Any]:
        if not isinstance(value, list):
            raise ValueError("accepted_finding_refs must be a list of FindingRef objects.")
        if len(value) > MAX_ACCEPTED_FINDINGS:
            raise ValueError(
                f"accepted_finding_refs must contain at most {MAX_ACCEPTED_FINDINGS} items."
            )
        return list(value)

    @field_validator("excluded_findings", mode="before")
    @classmethod
    def _validate_excluded(cls, value: Any) -> list[Any]:
        if not isinstance(value, list):
            raise ValueError("excluded_findings must be a list of ExcludedFindingEntry objects.")
        if len(value) > MAX_EXCLUDED_FINDINGS:
            raise ValueError(
                f"excluded_findings must contain at most {MAX_EXCLUDED_FINDINGS} items."
            )
        return list(value)

    @field_validator(
        "relevance_assessment",
        "methodology_assessment",
        "completeness_assessment",
        mode="before",
    )
    @classmethod
    def _validate_assessment_prose(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="assessment text",
            max_length=MAX_ASSESSMENT_TEXT_LENGTH,
            allow_newlines=True,
        )

    @field_validator("causal_overclaim_detected", mode="before")
    @classmethod
    def _validate_causal_flag(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError("causal_overclaim_detected must be a strict boolean.")
        return value

    @field_validator("identified_gaps", mode="before")
    @classmethod
    def _validate_gaps(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("identified_gaps must be a list of strings.")
        if len(value) == 0:
            return []
        return _validate_bounded_unique_str_list(
            value,
            field_name="identified_gaps",
            min_items=1,
            max_items=MAX_IDENTIFIED_GAPS,
            max_item_length=MAX_IDENTIFIED_GAP_LENGTH,
        )

    @field_validator("identified_limitations", mode="before")
    @classmethod
    def _validate_limitations(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("identified_limitations must be a list of strings.")
        if len(value) == 0:
            return []
        return _validate_bounded_unique_str_list(
            value,
            field_name="identified_limitations",
            min_items=1,
            max_items=MAX_INVESTIGATION_LIMITATIONS,
            max_item_length=MAX_INVESTIGATION_LIMITATION_LENGTH,
        )

    @model_validator(mode="after")
    def _check_candidate_invariants(self) -> CandidateVerificationAssessment:
        accepted_keys = [ref.as_tuple() for ref in self.accepted_finding_refs]
        if len(set(accepted_keys)) != len(accepted_keys):
            raise ValueError("accepted_finding_refs must not contain duplicate references.")

        excluded_keys = [entry.finding_ref.as_tuple() for entry in self.excluded_findings]
        if len(set(excluded_keys)) != len(excluded_keys):
            raise ValueError("excluded_findings must not contain duplicate finding references.")

        if set(accepted_keys) & set(excluded_keys):
            raise ValueError(
                "A finding reference cannot appear in both accepted_finding_refs and "
                "excluded_findings."
            )

        if self.decision is VerificationDecision.ACCEPT and len(self.accepted_finding_refs) == 0:
            raise ValueError(
                "decision='accept' requires at least one accepted verified finding reference."
            )

        if self.decision is VerificationDecision.REQUEST_REANALYSIS:
            if self.reanalysis_request is None:
                raise ValueError(
                    "decision='request_reanalysis' requires a populated reanalysis_request."
                )
        elif self.reanalysis_request is not None:
            raise ValueError(
                "reanalysis_request is permitted ONLY when decision='request_reanalysis'."
            )
        return self


def _extract_strict_finding_ref(item: Any) -> dict[str, Any]:
    if type(item) is not FindingRef:
        raise OrchestrationOutputError(
            "Finding reference has unexpected type; composite FindingRef is required.",
            details={"reason": "invalid_finding_reference"},
        )
    payload, err = _extract_strict_model_payload(item, FindingRef)
    if err is not None or payload is None:
        raise OrchestrationOutputError(
            "Finding reference contained unexpected or missing fields.",
            details={"reason": "unexpected_output_fields"},
        )
    return payload


def _extract_strict_reanalysis_request(req: Any) -> dict[str, Any]:
    if type(req) is not ReAnalysisRequest:
        raise OrchestrationOutputError(
            "reanalysis_request has unexpected type.",
            details={"reason": "invalid_structured_output"},
        )
    req_payload, req_err = _extract_strict_model_payload(
        req,
        ReAnalysisRequest,
        list_fields=frozenset({"proposed_steps", "target_step_ids", "additional_checks"}),
    )
    if req_err is not None or req_payload is None:
        raise OrchestrationOutputError(
            "reanalysis_request contained unexpected or missing fields.",
            details={"reason": "unexpected_output_fields"},
        )
    raw_steps = req_payload.get("proposed_steps")
    if not isinstance(raw_steps, list):
        raise OrchestrationOutputError(
            "reanalysis_request proposed_steps must be a list.",
            details={"reason": "invalid_structured_output"},
        )
    rebuilt_steps: list[dict[str, Any]] = []
    for step in raw_steps:
        if type(step) is not PlanStep:
            raise OrchestrationOutputError(
                "Proposed re-analysis step has unexpected type.",
                details={"reason": "invalid_structured_output"},
            )
        sp, sp_err = _extract_strict_model_payload(
            step,
            PlanStep,
            list_fields=frozenset({"required_columns", "depends_on", "filter_columns"}),
        )
        if sp_err is not None or sp is None:
            raise OrchestrationOutputError(
                "Proposed re-analysis step contained unexpected or missing fields.",
                details={"reason": "unexpected_output_fields"},
            )
        rebuilt_steps.append(sp)
    rebuilt_req = dict(req_payload)
    rebuilt_req["proposed_steps"] = rebuilt_steps
    return rebuilt_req


def revalidate_candidate_verification_assessment(
    value: Any,
) -> CandidateVerificationAssessment:
    """Independently revalidate `CandidateVerificationAssessment` against bypass construction.

    Defensively clones every nested `FindingRef`, `ExcludedFindingEntry`, `ReAnalysisRequest`,
    and `PlanStep` and rejects wrong types, `model_construct`/`model_copy` bypasses, extra
    attributes, and mutated lists.
    """
    if type(value) is not CandidateVerificationAssessment:
        raise OrchestrationOutputError(
            "Candidate assessment must be a validated CandidateVerificationAssessment.",
            details={"reason": "unexpected_output_type"},
        )
    payload, err_kind = _extract_strict_model_payload(
        value,
        CandidateVerificationAssessment,
        list_fields=frozenset(
            {
                "accepted_finding_refs",
                "excluded_findings",
                "identified_gaps",
                "identified_limitations",
            }
        ),
    )
    if err_kind == "unexpected_fields":
        raise OrchestrationOutputError(
            "Candidate assessment contained unexpected extra fields.",
            details={"reason": "unexpected_output_fields"},
        )
    if err_kind == "incomplete_fields" or payload is None:
        raise OrchestrationOutputError(
            "Candidate assessment is missing required fields.",
            details={"reason": "incomplete_structured_output"},
        )

    raw_accepted = payload.get("accepted_finding_refs")
    raw_excluded = payload.get("excluded_findings")
    if not isinstance(raw_accepted, list) or not isinstance(raw_excluded, list):
        raise OrchestrationOutputError(
            "Candidate assessment finding reference lists are invalid.",
            details={"reason": "invalid_structured_output"},
        )

    rebuilt_accepted = [_extract_strict_finding_ref(item) for item in raw_accepted]
    rebuilt_excluded: list[dict[str, Any]] = []
    for entry in raw_excluded:
        if type(entry) is not ExcludedFindingEntry:
            raise OrchestrationOutputError(
                "Excluded finding entry has unexpected type.",
                details={"reason": "invalid_structured_output"},
            )
        ep, ep_err = _extract_strict_model_payload(entry, ExcludedFindingEntry)
        if ep_err is not None or ep is None:
            raise OrchestrationOutputError(
                "Excluded finding entry contained unexpected or missing fields.",
                details={"reason": "unexpected_output_fields"},
            )
        rebuilt_entry = dict(ep)
        rebuilt_entry["finding_ref"] = _extract_strict_finding_ref(ep.get("finding_ref"))
        rebuilt_excluded.append(rebuilt_entry)

    rebuilt = dict(payload)
    rebuilt["accepted_finding_refs"] = rebuilt_accepted
    rebuilt["excluded_findings"] = rebuilt_excluded

    raw_req = payload.get("reanalysis_request")
    if raw_req is not None:
        rebuilt["reanalysis_request"] = _extract_strict_reanalysis_request(raw_req)

    failure_details: dict[str, Any] | None = None
    validated: CandidateVerificationAssessment | None = None
    try:
        validated = CandidateVerificationAssessment.model_validate(rebuilt)
    except ValidationError as exc:
        failure_details = _collect_sanitized_validation_details(
            exc, CandidateVerificationAssessment, reason="invalid_structured_output"
        )
    if validated is None:
        raise OrchestrationOutputError(
            "Candidate assessment failed independent schema revalidation.",
            details=failure_details,
        )
    return validated


# ---------------------------------------------------------------------------
# Application-owned bounded Verification Analyst input contracts
# ---------------------------------------------------------------------------


class BoundedPlanStepSummary(BaseModel):
    """Immutable bounded summary of one validated investigation plan step."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    step_id: str
    purpose: str
    operation: PlannedOperationCategory
    tool_name: AnalyticalToolName
    required_columns: tuple[str, ...]
    filter_columns: tuple[str, ...]
    expected_output_type: ExpectedStepOutputType
    depends_on: tuple[str, ...]


class BoundedPlanSummary(BaseModel):
    """Immutable bounded summary of the validated investigation plan."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    objective: str
    execution_order: tuple[str, ...]
    steps: tuple[BoundedPlanStepSummary, ...]
    limitations: tuple[str, ...] = ()


class BoundedVerifiedFindingView(BaseModel):
    """Bounded authoritative verified-finding view sent to the Verification Analyst.

    Includes only authoritative verified fields and deterministic statements — never raw
    EvidenceRecord rows or full dataset dumps.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    round_number: int
    finding_id: str
    claim_type: ClaimType
    label: str
    evidence_id: str
    operation_type: str
    column: str
    row_index: int = Field(ge=0)
    row_key_column: str | None = None
    row_key_value: StrictClaimScalarValue = None
    rank_direction: Literal["asc", "desc"] | None = None
    ranking_scope: RankingScope | None = None
    value_type: ClaimValueType
    verified_value: StrictClaimScalarValue = None
    rendered_statement: str
    evidence_truncated: bool
    evidence_warnings: tuple[str, ...] = ()
    precision_limitations: tuple[str, ...] = ()

    @field_validator("label", mode="before")
    @classmethod
    def _validate_label(cls, value: Any) -> str:
        return _validate_bounded_text(value, field_name="label", max_length=MAX_CLAIM_LABEL_LENGTH)

    @field_validator("evidence_id", mode="before")
    @classmethod
    def _validate_evidence_id(cls, value: Any) -> str:
        return _validate_bounded_text(
            value, field_name="evidence_id", max_length=MAX_EVIDENCE_ID_LENGTH
        )

    @field_validator("column", mode="before")
    @classmethod
    def _validate_column(cls, value: Any) -> str:
        return _validate_bounded_text(
            value, field_name="column", max_length=MAX_COLUMN_IDENTIFIER_LENGTH
        )

    @field_validator("rendered_statement", mode="before")
    @classmethod
    def _validate_rendered(cls, value: Any) -> str:
        return _validate_bounded_text(
            value, field_name="rendered_statement", max_length=MAX_RENDERED_STATEMENT_LENGTH
        )

    @property
    def composite_finding_ref(self) -> tuple[int, str]:
        return (self.round_number, self.finding_id)


class BoundedAnalysisRoundSummary(BaseModel):
    """Per-round plan provenance and untrusted step-completion assertions for one round.

    Preserves round-specific permitted tools and separates original investigation plan steps
    from admitted Round 2 additional-analysis plan steps even if step IDs overlap across rounds.
    `untrusted_executed_step_ids` and `untrusted_skipped_step_ids` are model-asserted only and
    do NOT constitute authoritative execution evidence.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    round_number: int
    plan_role: Literal["original_plan", "reanalysis_plan"]
    permitted_stage_tools: tuple[AnalyticalToolName, ...] = ()
    untrusted_executed_step_ids: tuple[str, ...] = ()
    untrusted_skipped_step_ids: tuple[str, ...] = ()
    unanswered_aspects: tuple[str, ...] = ()
    accepted_claim_count: int = 0
    rejected_claim_count: int = 0

    @field_validator("round_number", mode="before")
    @classmethod
    def _validate_round_num(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="round_number",
            min_value=MIN_ANALYSIS_ROUND,
            max_value=MAX_ANALYSIS_ROUND,
        )

    @field_validator("accepted_claim_count", "rejected_claim_count", mode="before")
    @classmethod
    def _validate_counts(cls, value: Any) -> int:
        return _validate_strict_non_negative_int(value, field_name="round claim count")


class BoundedVerificationInput(BaseModel):
    """Application-owned bounded semantic-assessment payload constructed after handoff checks.

    Never includes raw `EvidenceRecord` objects, raw CSV rows, category value previews,
    SQL exceptions, credentials, or internal runtime objects.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    question: str
    current_round: int
    dataset_fingerprint: str
    dataset_profile_id: str
    validated_plan_summary: BoundedPlanSummary
    admitted_reanalysis_plan_summary: BoundedPlanSummary | None = None
    round_summaries: tuple[BoundedAnalysisRoundSummary, ...] = ()
    verified_findings: tuple[BoundedVerifiedFindingView, ...] = ()
    evidence_summaries: tuple[EvidenceReferenceSummary, ...] = ()
    rejected_claims: tuple[ClaimRejectionRecord, ...] = ()
    unanswered_aspects: tuple[str, ...] = ()
    untrusted_executed_step_ids: tuple[str, ...] = ()
    untrusted_skipped_step_ids: tuple[str, ...] = ()
    deterministic_limitations: tuple[str, ...] = ()
    available_columns: tuple[BoundedColumnSummary, ...] = ()
    permitted_reanalysis_tools: tuple[AnalyticalToolName, ...] = ()

    @field_validator("question", mode="before")
    @classmethod
    def _validate_question(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="question",
            max_length=MAX_QUESTION_LENGTH,
            allow_newlines=True,
        )

    @field_validator("current_round", mode="before")
    @classmethod
    def _validate_round(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="current_round",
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

    def serialized_json_bytes(self) -> int:
        """Return exact deterministic UTF-8 JSON payload size in bytes."""
        raw = json.dumps(
            self.model_dump(mode="json"),
            ensure_ascii=True,
            separators=(",", ":"),
        )
        return len(raw.encode("utf-8"))


# ---------------------------------------------------------------------------
# Application-owned policy decisions, configuration, metrics & stage result
# ---------------------------------------------------------------------------


class ValidatedReAnalysisRequest(BaseModel):
    """Application-validated re-analysis recommendation backed by a `ValidatedInvestigationPlan`.

    Distinguishes a **structurally valid recommendation** (validated against dataset schema,
    operation rules, precision constraints, and application-approved tools) from an **admitted
    recommendation** (`ReAnalysisAdmissionDecision.admitted=True`) and an **executed round**
    (deferred to the future Phase 3.6 multi-agent Flow).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    validated_plan: ValidatedInvestigationPlan
    permitted_tools: tuple[AnalyticalToolName, ...]
    target_step_ids: tuple[str, ...] = ()
    additional_checks: tuple[str, ...]
    reason: str

    @field_validator("reason", mode="before")
    @classmethod
    def _validate_reason(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="reason",
            max_length=MAX_REANALYSIS_REASON_LENGTH,
        )


class ReAnalysisAdmissionDecision(BaseModel):
    """Application-owned deterministic admission or denial decision for re-analysis.

    Resource & Estimation Semantics:
    - Evaluates **point-in-time admission-time minimum capacity**, NOT actual runtime downstream
      reservation (deferred to Phase 3.6 Flow) and NOT a guarantee of Round 2 completion.
    - Hard runtime enforcement remains with the shared investigation-wide `ProviderRequestBudget`
      and `AnalyticalToolContext`.
    - `required_min_tool_calls` is a planned-step lower-bound estimate (`len(plan.steps)`), not
      a guaranteed count of runtime calls. Supporting `inspect_schema` is permitted when enabled,
      not mandatory. Cooperative wall-clock checks do NOT provide hard OS cancellation (`TD-008`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    status: ReAnalysisAdmissionStatus
    admitted: bool
    denial_reasons: tuple[str, ...] = ()
    denial_messages: tuple[str, ...] = ()
    remaining_provider_requests: int = 0
    required_provider_requests: int = 0
    remaining_total_tool_calls: int = 0
    required_min_tool_calls: int = 0
    remaining_wall_clock_seconds: float = 0.0
    admitted_plan: ValidatedInvestigationPlan | None = None
    admitted_stage_tools: tuple[AnalyticalToolName, ...] = ()

    @field_validator("admitted", mode="before")
    @classmethod
    def _validate_admitted(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError("admitted must be a strict boolean.")
        return value

    @field_validator(
        "remaining_provider_requests",
        "required_provider_requests",
        "remaining_total_tool_calls",
        "required_min_tool_calls",
        mode="before",
    )
    @classmethod
    def _validate_counts(cls, value: Any) -> int:
        return _validate_strict_non_negative_int(value, field_name="resource count")

    @field_validator("remaining_wall_clock_seconds", mode="before")
    @classmethod
    def _validate_wall_clock(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("remaining_wall_clock_seconds must be a finite non-negative number.")
        fval = float(value)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError("remaining_wall_clock_seconds must be a finite non-negative number.")
        return fval

    @field_validator("denial_reasons", mode="before")
    @classmethod
    def _validate_denial_reasons(cls, value: Any) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)):
            raise ValueError("denial_reasons must be a sequence of allowlisted reason codes.")
        cleaned: list[str] = []
        for item in value:
            if not isinstance(item, str) or item not in ALLOWED_ADMISSION_DENIAL_REASONS:
                raise ValueError("denial_reasons contains an unrecognized denial reason code.")
            if item not in cleaned:
                cleaned.append(item)
        return tuple(cleaned)

    @model_validator(mode="after")
    def _check_admission_invariants(self) -> ReAnalysisAdmissionDecision:
        if self.status is ReAnalysisAdmissionStatus.NOT_REQUESTED:
            if (
                self.admitted
                or self.denial_reasons
                or self.admitted_plan is not None
                or self.admitted_stage_tools
            ):
                raise ValueError("NOT_REQUESTED decision cannot set admitted, denials, or plan.")
        elif self.status is ReAnalysisAdmissionStatus.ADMITTED:
            if not self.admitted or self.denial_reasons or self.admitted_plan is None:
                raise ValueError("ADMITTED decision requires admitted=True and admitted_plan.")
            if not self.admitted_stage_tools:
                raise ValueError("ADMITTED decision requires non-empty admitted_stage_tools.")
        elif self.status is ReAnalysisAdmissionStatus.DENIED:
            if self.admitted or not self.denial_reasons or self.admitted_plan is not None:
                raise ValueError(
                    "DENIED decision requires admitted=False, denial_reasons, and no admitted_plan."
                )
            if self.admitted_stage_tools:
                raise ValueError("DENIED decision must not populate admitted_stage_tools.")
        return self


class ValidatedVerificationAssessment(BaseModel):
    """Application-validated semantic assessment paired with deterministic admission policy.

    Partition & Prose Semantics:
    - `accepted_finding_refs` and `excluded_findings` are strictly disjoint subsets of the
      supplied verified findings (an exhaustive partition is not required). Any verified finding
      omitted from both lists is treated strictly as unselected/not accepted and NEVER silently
      enters `accepted_verified_findings`.
    - `causal_overclaim_detected` is an untrusted model assessment (False is NOT proof that no
      causal overclaim exists). `relevance_assessment`, `methodology_assessment`,
      `completeness_assessment`, `identified_gaps`, and model-generated limitations are unverified
      prose and MUST NOT be treated as independently verified factual claims in Phase 3.5.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    current_round: int
    dataset_fingerprint: str
    dataset_profile_id: str
    candidate_decision: VerificationDecision
    effective_decision: VerificationDecision
    accepted_finding_refs: tuple[FindingRef, ...] = ()
    excluded_findings: tuple[ExcludedFindingEntry, ...] = ()
    relevance_assessment: str
    methodology_assessment: str
    completeness_assessment: str
    causal_overclaim_detected: bool
    identified_gaps: tuple[str, ...] = ()
    identified_limitations: tuple[str, ...] = ()
    validated_reanalysis_request: ValidatedReAnalysisRequest | None = None
    admission_decision: ReAnalysisAdmissionDecision
    semantic_verification_notice: str = SEMANTIC_VERIFICATION_NOTICE

    @field_validator("current_round", mode="before")
    @classmethod
    def _validate_round(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="current_round",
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

    @model_validator(mode="after")
    def _check_validated_invariants(self) -> ValidatedVerificationAssessment:
        accepted_keys = {ref.as_tuple() for ref in self.accepted_finding_refs}
        excluded_keys = {entry.finding_ref.as_tuple() for entry in self.excluded_findings}
        if len(accepted_keys) != len(self.accepted_finding_refs):
            raise ValueError("accepted_finding_refs must not contain duplicates.")
        if len(excluded_keys) != len(self.excluded_findings):
            raise ValueError("excluded_findings must not contain duplicates.")
        if accepted_keys & excluded_keys:
            raise ValueError("accepted_finding_refs and excluded_findings must be disjoint.")

        if (
            self.effective_decision is VerificationDecision.ACCEPT
            and len(self.accepted_finding_refs) == 0
        ):
            raise ValueError(
                "effective_decision='accept' requires at least one verified finding reference."
            )
        if self.effective_decision is VerificationDecision.REQUEST_REANALYSIS:
            if not self.admission_decision.admitted or self.validated_reanalysis_request is None:
                raise ValueError(
                    "effective_decision='request_reanalysis' requires an admitted "
                    "ValidatedReAnalysisRequest."
                )
        elif self.admission_decision.admitted:
            raise ValueError(
                "An admitted re-analysis decision must correspond to "
                "effective_decision='request_reanalysis'."
            )
        return self


class VerifierStageConfig(BaseModel):
    """Frozen, validated application-owned configuration for the Phase 3.4 Verification Analyst."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    max_iter: int = DEFAULT_VERIFIER_MAX_ITER
    fail_fast_on_context_overflow: Literal[True] = True
    max_context_payload_bytes: int = DEFAULT_MAX_DATASET_CONTEXT_BYTES
    max_verification_input_bytes: int = DEFAULT_MAX_VERIFICATION_INPUT_BYTES
    max_plan_steps: int = MAX_PLAN_STEPS
    max_reanalysis_rounds: int = DEFAULT_MAX_REANALYSIS_ROUNDS
    max_reanalysis_steps: int = DEFAULT_MAX_REANALYSIS_STEPS
    min_provider_requests_for_reanalysis: int = DEFAULT_MIN_PROVIDER_REQUESTS_FOR_REANALYSIS
    min_remaining_wall_clock_seconds: float = DEFAULT_MIN_REMAINING_WALL_CLOCK_SECONDS
    enabled_tools: tuple[AnalyticalToolName, ...] = APPROVED_PLANNING_TOOL_ORDER
    allow_supporting_inspect_schema: bool = True
    float_abs_tolerance: float = DEFAULT_FLOAT_ABS_TOLERANCE
    float_rel_tolerance: float = DEFAULT_FLOAT_REL_TOLERANCE

    @field_validator("max_iter", mode="before")
    @classmethod
    def _validate_max_iter(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_iter",
            min_value=MIN_VERIFIER_MAX_ITER,
            max_value=MAX_VERIFIER_MAX_ITER,
        )

    @field_validator("fail_fast_on_context_overflow", mode="before")
    @classmethod
    def _validate_fail_fast(cls, value: Any) -> Literal[True]:
        if value is not True:
            raise ValueError(
                "fail_fast_on_context_overflow must be True for Verification Analyst stage; "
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

    @field_validator("max_verification_input_bytes", mode="before")
    @classmethod
    def _validate_max_input_bytes(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_verification_input_bytes",
            min_value=MIN_VERIFICATION_INPUT_BYTES,
            max_value=MAX_VERIFICATION_INPUT_BYTES,
        )

    @field_validator("max_plan_steps", mode="before")
    @classmethod
    def _validate_max_plan_steps(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_plan_steps",
            min_value=1,
            max_value=MAX_PLAN_STEPS,
        )

    @field_validator("max_reanalysis_rounds", mode="before")
    @classmethod
    def _validate_max_reanalysis_rounds(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_reanalysis_rounds",
            min_value=MIN_REANALYSIS_ROUNDS,
            max_value=MAX_REANALYSIS_ROUNDS,
        )

    @field_validator("max_reanalysis_steps", mode="before")
    @classmethod
    def _validate_max_reanalysis_steps(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_reanalysis_steps",
            min_value=MIN_REANALYSIS_STEPS,
            max_value=MAX_REANALYSIS_STEPS,
        )

    @field_validator("min_provider_requests_for_reanalysis", mode="before")
    @classmethod
    def _validate_min_provider_reserve(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="min_provider_requests_for_reanalysis",
            min_value=MIN_PROVIDER_RESERVE_FOR_REANALYSIS,
            max_value=MAX_PROVIDER_RESERVE_FOR_REANALYSIS,
        )

    @field_validator("min_remaining_wall_clock_seconds", mode="before")
    @classmethod
    def _validate_min_wall_clock(cls, value: Any) -> float:
        return _validate_strict_finite_float_bounds(
            value,
            field_name="min_remaining_wall_clock_seconds",
            min_inclusive=0.0,
            max_inclusive=MAX_MIN_REMAINING_WALL_CLOCK_SECONDS,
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
    def from_mapping(cls, data: Mapping[str, Any]) -> VerifierStageConfig:
        """Sanitized programmatic constructor for `VerifierStageConfig`."""
        if not isinstance(data, Mapping):
            raise OrchestrationInputError(
                "Verifier stage configuration must be a mapping.",
                details={"reason": "invalid_verifier_config"},
            )
        failure_details: dict[str, Any] | None = None
        try:
            return cls(**data)
        except ValidationError as exc:
            failure_details = _collect_sanitized_validation_details(
                exc, cls, reason="invalid_verifier_config"
            )
        raise OrchestrationInputError("Invalid VerifierStageConfig.", details=failure_details)


def revalidate_verifier_stage_config(value: Any) -> VerifierStageConfig:
    """Independently revalidate a `VerifierStageConfig` against bypass construction."""
    if value is None:
        return VerifierStageConfig()
    if type(value) is not VerifierStageConfig:
        raise OrchestrationInputError(
            "config must be None or a validated VerifierStageConfig instance.",
            details={"reason": "invalid_verifier_config_type"},
        )
    payload, err_kind = _extract_strict_model_payload(value, VerifierStageConfig)
    if err_kind is not None or payload is None:
        raise OrchestrationInputError(
            "VerifierStageConfig failed strict integrity validation.",
            details={"reason": "invalid_verifier_config"},
        )
    if payload.get("fail_fast_on_context_overflow") is not True:
        raise OrchestrationInputError(
            "VerifierStageConfig requires fail_fast_on_context_overflow=True.",
            details={"reason": "invalid_verifier_config"},
        )
    failure_details: dict[str, Any] | None = None
    try:
        return VerifierStageConfig.model_validate(payload)
    except ValidationError as exc:
        failure_details = _collect_sanitized_validation_details(
            exc, VerifierStageConfig, reason="invalid_verifier_config"
        )
    raise OrchestrationInputError(
        "VerifierStageConfig failed independent schema revalidation.",
        details=failure_details,
    )


class VerifierStageMetrics(BaseModel):
    """Application-owned stage-specific deltas & cumulative accounting for Verification Analyst."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    provider_counters: ProviderRequestCounters
    provider_requests_used: int
    tool_calls_admitted_delta: Literal[0] = 0
    evidence_created_count: Literal[0] = 0
    cumulative_tool_calls_admitted: int
    cumulative_evidence_count: int
    verified_findings_reviewed: int
    rejected_claims_reviewed: int
    verification_input_bytes: int
    elapsed_ms: float

    @field_validator(
        "provider_requests_used",
        "cumulative_tool_calls_admitted",
        "cumulative_evidence_count",
        "verified_findings_reviewed",
        "rejected_claims_reviewed",
        "verification_input_bytes",
        mode="before",
    )
    @classmethod
    def _validate_counts(cls, value: Any) -> int:
        return _validate_strict_non_negative_int(value, field_name="metric counter")

    @field_validator("tool_calls_admitted_delta", "evidence_created_count", mode="before")
    @classmethod
    def _validate_zero_invariants(cls, value: Any) -> Literal[0]:
        if isinstance(value, bool) or value != 0:
            raise ValueError("Verification Analyst stage must admit 0 tools and create 0 evidence.")
        return 0

    @field_validator("elapsed_ms", mode="before")
    @classmethod
    def _validate_elapsed_ms(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("elapsed_ms must be a finite non-negative number.")
        fval = float(value)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError("elapsed_ms must be a finite non-negative number.")
        return fval


class VerificationAnalystStageResult(BaseModel):
    """Application-owned detached snapshot returned by `run_verification_analyst_stage()`.

    Snapshot semantics:
    - `accepted_verified_findings` and `evidence_records` are reconstructed directly from
      authoritative `AnalyticalToolContext` evidence (never trusting unverified detached inputs).
    - `evidence_records` are detached deep-copied snapshots isolated from `AnalyticalToolContext`,
      NOT recursively immutable; use `get_evidence(evidence_id)` for fresh copies and revalidate
      at downstream Phase 3.5/3.6 handoffs.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    question: str
    current_round: int
    dataset_fingerprint: str
    dataset_profile_id: str
    assessment: ValidatedVerificationAssessment
    accepted_verified_findings: tuple[IndexedVerifiedFinding, ...] = ()
    evidence_references: tuple[EvidenceReferenceSummary, ...] = ()
    evidence_records: tuple[EvidenceRecord, ...] = ()
    metrics: VerifierStageMetrics

    @field_validator("question", mode="before")
    @classmethod
    def _validate_question(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="question",
            max_length=MAX_QUESTION_LENGTH,
            allow_newlines=True,
        )

    @field_validator("current_round", mode="before")
    @classmethod
    def _validate_round(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="current_round",
            min_value=MIN_ANALYSIS_ROUND,
            max_value=MAX_ANALYSIS_ROUND,
        )

    @model_validator(mode="after")
    def _check_stage_result_consistency(self) -> VerificationAnalystStageResult:
        if self.assessment.current_round != self.current_round:
            raise ValueError("assessment.current_round must match stage current_round.")
        if (
            self.assessment.dataset_fingerprint != self.dataset_fingerprint
            or self.assessment.dataset_profile_id != self.dataset_profile_id
        ):
            raise ValueError("assessment dataset identity must match stage dataset identity.")

        expected_refs = tuple(ref.as_tuple() for ref in self.assessment.accepted_finding_refs)
        actual_refs = tuple(item.composite_finding_ref for item in self.accepted_verified_findings)
        if actual_refs != expected_refs:
            raise ValueError(
                "accepted_verified_findings must align 1-to-1 with "
                "assessment.accepted_finding_refs."
            )

        ref_ids = [ref.evidence_id for ref in self.evidence_references]
        rec_ids = [rec.evidence_id for rec in self.evidence_records]
        if len(set(ref_ids)) != len(ref_ids) or ref_ids != rec_ids:
            raise ValueError("evidence_references and evidence_records must align 1-to-1.")
        ref_id_set = set(ref_ids)
        for item in self.accepted_verified_findings:
            if item.finding.evidence_id not in ref_id_set:
                raise ValueError(
                    "Every accepted verified finding evidence_id must exist in evidence_records."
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
