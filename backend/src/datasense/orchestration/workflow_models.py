"""Strict, framework-independent Phase 3.6 multi-agent workflow contracts and state machine.

Zero CrewAI or google-genai imports:
- Importing this module does NOT import `crewai`, `google.genai`, read credentials, touch
  the filesystem, or initiate provider requests.
- Enforces strict `extra="forbid"`, `frozen=True`, `hide_input_in_errors=True` Pydantic
  contracts with independent anti-bypass revalidation (`revalidate_multi_agent_workflow_config`,
  `revalidate_multi_agent_workflow_state`) rejecting `model_construct`, `model_copy`, extra
  attributes, non-tuple collections, and invalid nested objects.
- Snapshot semantics: frozen models and tuple containers paired with defensive deep-copy
  snapshots (`to_snapshot()`, `get_evidence()`, `get_chart_data()`) isolate callers from
  workflow-owned runtime objects, NOT recursive Python immutability (nested Phase 2
  `EvidenceRecord` fields contain standard Python lists/dicts).
- Global provider budget semantics: `ProviderRequestBudgetConfig` supports `1..30` global
  SDK requests (`MIN_ALLOWED_PROVIDER_REQUESTS..MAX_ALLOWED_PROVIDER_REQUESTS`); the
  provisional Phase 3.6 multi-agent default is `16` (`DEFAULT_MULTI_AGENT_MAX_PROVIDER_REQUESTS`),
  which is NOT the maximum supported global limit.
- Cooperative deadline semantics: `cooperative_workflow_deadline_seconds` (when configured)
  is evaluated strictly at deterministic stage boundaries and does NOT provide hard OS-level
  process termination or mid-call cancellation (`TD-008` remains mandatory in Phase 4).
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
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
from datasense.llm.budget import (
    MAX_ALLOWED_PROVIDER_REQUESTS,
    MIN_ALLOWED_PROVIDER_REQUESTS,
    ProviderRequestBudgetConfig,
    ProviderRequestCounters,
    revalidate_provider_request_budget_config,
)
from datasense.orchestration.analysis_models import (
    DEFAULT_ANALYST_MAX_ITER,
    MAX_ANALYSIS_ROUND,
    MAX_ANALYST_MAX_ITER,
    MIN_ANALYSIS_ROUND,
    MIN_ANALYST_MAX_ITER,
    AnalystStageConfig,
)
from datasense.orchestration.exceptions import (
    OrchestrationInputError,
    OrchestrationStateError,
)
from datasense.orchestration.investigation_models import (
    DEFAULT_FLOAT_ABS_TOLERANCE,
    DEFAULT_FLOAT_REL_TOLERANCE,
    MAX_FLOAT_ABS_TOLERANCE,
    MAX_FLOAT_REL_TOLERANCE,
    MAX_QUESTION_LENGTH,
    SanitizedToolFailureSummary,
    _validate_strict_finite_float_bounds,
)
from datasense.orchestration.models import (
    MAX_FLOW_ID_LENGTH,
    FlowFailureInfo,
    _extract_strict_model_payload,
    _validate_bounded_text,
)
from datasense.orchestration.planning_models import (
    APPROVED_PLANNING_TOOL_ORDER,
    DEFAULT_MAX_DATASET_CONTEXT_BYTES,
    DEFAULT_MAX_PLAN_STEPS,
    DEFAULT_PLANNER_MAX_ITER,
    MAX_BOUNDED_IDENTIFIER_LENGTH,
    MAX_DATASET_CONTEXT_BYTES,
    MAX_PLAN_STEPS,
    MAX_PLANNER_MAX_ITER,
    MIN_DATASET_CONTEXT_BYTES,
    MIN_PLAN_STEPS,
    MIN_PLANNER_MAX_ITER,
    PlanDecision,
    PlannerConfig,
    ValidatedInvestigationPlan,
    _validate_enabled_tools_input,
    _validate_strict_int_bounds,
    _validate_strict_non_negative_int,
)
from datasense.orchestration.report_models import (
    DEFAULT_MAX_CHART_POINTS,
    DEFAULT_MAX_CHART_SERIES,
    DEFAULT_MAX_REPORT_INPUT_BYTES,
    DEFAULT_REPORTER_MAX_ITER,
    MAX_CHART_POINTS_CEILING,
    MAX_CHART_SERIES_CEILING,
    MAX_REPORT_CHARTS,
    MAX_REPORT_INPUT_BYTES,
    MAX_REPORTER_MAX_ITER,
    MIN_CHART_POINTS_CONFIG,
    MIN_CHART_SERIES_CONFIG,
    MIN_REPORT_INPUT_BYTES,
    MIN_REPORTER_MAX_ITER,
    FinalAnalyticalReport,
    ReportAnswerCompleteness,
    ReportAnswerStatus,
    ReporterStageConfig,
)
from datasense.orchestration.verification_models import (
    ALLOWED_ADMISSION_DENIAL_REASONS,
    DEFAULT_MAX_REANALYSIS_ROUNDS,
    DEFAULT_MAX_REANALYSIS_STEPS,
    DEFAULT_MAX_VERIFICATION_INPUT_BYTES,
    DEFAULT_MIN_REMAINING_WALL_CLOCK_SECONDS,
    DEFAULT_VERIFIER_MAX_ITER,
    MAX_MIN_REMAINING_WALL_CLOCK_SECONDS,
    MAX_PROVIDER_RESERVE_FOR_REANALYSIS,
    MAX_REANALYSIS_ROUNDS,
    MAX_REANALYSIS_STEPS,
    MAX_VERIFICATION_INPUT_BYTES,
    MAX_VERIFIER_MAX_ITER,
    MIN_PROVIDER_RESERVE_FOR_REANALYSIS,
    MIN_REANALYSIS_ROUNDS,
    MIN_REANALYSIS_STEPS,
    MIN_VERIFICATION_INPUT_BYTES,
    MIN_VERIFIER_MAX_ITER,
    ReAnalysisAdmissionStatus,
    ValidatedVerificationAssessment,
    VerificationDecision,
    VerifierStageConfig,
)
from datasense.tools.config import (
    AnalyticalToolName,
    ToolExecutionConfig,
    revalidate_tool_execution_config,
)

# ---------------------------------------------------------------------------
# Documented provisional defaults & bounds (Phase 3.6)
# ---------------------------------------------------------------------------

# Provisional investigation default (within existing ProviderRequestBudgetConfig 1..30 range;
# 16 is NOT the maximum supported global limit).
DEFAULT_MULTI_AGENT_MAX_PROVIDER_REQUESTS = 16

# Provisional advisory stage ceilings (sum = 18; bounded dynamically by actual global limit
# and mandatory downstream reservations, never guaranteed additive allocations).
DEFAULT_PLANNER_MAX_PROVIDER_REQUESTS = 2
DEFAULT_ANALYST_ROUND1_MAX_PROVIDER_REQUESTS = 6
DEFAULT_VERIFIER_ROUND1_MAX_PROVIDER_REQUESTS = 2
DEFAULT_ANALYST_ROUND2_MAX_PROVIDER_REQUESTS = 4
DEFAULT_VERIFIER_ROUND2_MAX_PROVIDER_REQUESTS = 2
DEFAULT_REPORTER_MAX_PROVIDER_REQUESTS = 2

# Provisional mandatory downstream reserves (conservative Round 2 policy: 4 Analyst Rd 2 +
# 2 Verifier Rd 2 + 2 Reporter = 8 minimum remaining requests to admit Round 2).
DEFAULT_MIN_ANALYST_ROUND1_REQUESTS = 2
DEFAULT_MIN_VERIFIER_ROUND1_RESERVE = 2
DEFAULT_MIN_VERIFIER_ROUND2_RESERVE = 2
DEFAULT_MIN_REPORTER_RESERVE = 2

MIN_DOWNSTREAM_VERIFIER_RESERVE = 1
MAX_DOWNSTREAM_VERIFIER_RESERVE = 4
MIN_DOWNSTREAM_REPORTER_RESERVE = 0
MAX_DOWNSTREAM_REPORTER_RESERVE = 4
MIN_ANALYST_ROUND1_REQUIRED_REQUESTS = 1
MAX_ANALYST_ROUND1_REQUIRED_REQUESTS = 6

DEFAULT_ANALYST_ROUND2_MAX_ITER = 5

DEFAULT_WORKFLOW_COOPERATIVE_DEADLINE_SECONDS: float = 180.0
MIN_WORKFLOW_COOPERATIVE_DEADLINE_SECONDS: float = 5.0
MAX_WORKFLOW_COOPERATIVE_DEADLINE_SECONDS: float = 600.0

MAX_WORKFLOW_STAGE_SUMMARIES = 12
MAX_WORKFLOW_TOOL_FAILURES = 64
MAX_STAGE_FAILURE_REASON_LENGTH = 100


class MultiAgentWorkflowStatus(StrEnum):
    """Technical execution lifecycle states for `MultiAgentInvestigationFlow` (Phase 3.6).

    Technical status is strictly separate from semantic `ReportAnswerStatus`:
    - `COMPLETED` means the workflow finished deterministically with a valid
      `FinalAnalyticalReport` (which may be `answered`, `insufficient_evidence`,
      `needs_clarification`, or `unsupported`).
    - `FAILED` means a controlled fatal failure occurred; zero successful report or retained
      evidence snapshots are exposed.
    """

    PENDING = "pending"
    PLANNING = "planning"
    ANALYZING = "analyzing"
    VERIFYING = "verifying"
    REANALYZING = "reanalyzing"
    REPORTING = "reporting"
    COMPLETED = "completed"
    FAILED = "failed"


ALLOWED_MULTI_AGENT_TRANSITIONS: Mapping[
    MultiAgentWorkflowStatus, frozenset[MultiAgentWorkflowStatus]
] = MappingProxyType(
    {
        MultiAgentWorkflowStatus.PENDING: frozenset(
            {
                MultiAgentWorkflowStatus.PLANNING,
                MultiAgentWorkflowStatus.FAILED,
            }
        ),
        MultiAgentWorkflowStatus.PLANNING: frozenset(
            {
                MultiAgentWorkflowStatus.ANALYZING,
                MultiAgentWorkflowStatus.COMPLETED,
                MultiAgentWorkflowStatus.FAILED,
            }
        ),
        MultiAgentWorkflowStatus.ANALYZING: frozenset(
            {
                MultiAgentWorkflowStatus.VERIFYING,
                MultiAgentWorkflowStatus.FAILED,
            }
        ),
        MultiAgentWorkflowStatus.VERIFYING: frozenset(
            {
                MultiAgentWorkflowStatus.REANALYZING,
                MultiAgentWorkflowStatus.REPORTING,
                MultiAgentWorkflowStatus.FAILED,
            }
        ),
        MultiAgentWorkflowStatus.REANALYZING: frozenset(
            {
                MultiAgentWorkflowStatus.VERIFYING,
                MultiAgentWorkflowStatus.FAILED,
            }
        ),
        MultiAgentWorkflowStatus.REPORTING: frozenset(
            {
                MultiAgentWorkflowStatus.COMPLETED,
                MultiAgentWorkflowStatus.FAILED,
            }
        ),
        MultiAgentWorkflowStatus.COMPLETED: frozenset(),
        MultiAgentWorkflowStatus.FAILED: frozenset(),
    }
)


class MultiAgentStageName(StrEnum):
    """Canonical stage identifiers recorded in `StageExecutionSummary`."""

    INITIALIZE = "initialize"
    PLANNER = "planner"
    PLANNER_NON_ANSWER = "planner_non_answer"
    ANALYST_ROUND_1 = "analyst_round_1"
    VERIFIER_ROUND_1 = "verifier_round_1"
    ANALYST_ROUND_2 = "analyst_round_2"
    VERIFIER_ROUND_2 = "verifier_round_2"
    REPORTER = "reporter"
    FINALIZE = "finalize"


_EXPECTED_STAGE_ROUND: Mapping[MultiAgentStageName, int] = MappingProxyType(
    {
        MultiAgentStageName.INITIALIZE: 0,
        MultiAgentStageName.PLANNER: 0,
        MultiAgentStageName.PLANNER_NON_ANSWER: 0,
        MultiAgentStageName.ANALYST_ROUND_1: 1,
        MultiAgentStageName.VERIFIER_ROUND_1: 1,
        MultiAgentStageName.ANALYST_ROUND_2: 2,
        MultiAgentStageName.VERIFIER_ROUND_2: 2,
        MultiAgentStageName.REPORTER: 0,
        MultiAgentStageName.FINALIZE: 0,
    }
)

_CANONICAL_STAGE_ORDER_RANK: Mapping[MultiAgentStageName, int] = MappingProxyType(
    {
        MultiAgentStageName.INITIALIZE: 0,
        MultiAgentStageName.PLANNER: 1,
        MultiAgentStageName.PLANNER_NON_ANSWER: 2,
        MultiAgentStageName.ANALYST_ROUND_1: 2,
        MultiAgentStageName.VERIFIER_ROUND_1: 3,
        MultiAgentStageName.ANALYST_ROUND_2: 4,
        MultiAgentStageName.VERIFIER_ROUND_2: 5,
        MultiAgentStageName.REPORTER: 6,
        MultiAgentStageName.FINALIZE: 7,
    }
)

_ANALYSIS_PIPELINE_STAGES: frozenset[MultiAgentStageName] = frozenset(
    {
        MultiAgentStageName.ANALYST_ROUND_1,
        MultiAgentStageName.VERIFIER_ROUND_1,
        MultiAgentStageName.ANALYST_ROUND_2,
        MultiAgentStageName.VERIFIER_ROUND_2,
        MultiAgentStageName.REPORTER,
    }
)


def _validate_stage_summary_sequence(
    summaries: tuple[StageExecutionSummary, ...],
) -> None:
    """Enforce unique stages, valid canonical order, branch exclusivity, and post-failure stop."""
    seen: set[MultiAgentStageName] = set()
    prev_rank = -1
    saw_failure = False
    for item in summaries:
        if saw_failure:
            raise ValueError("stage_summaries cannot contain stages after a failed stage.")
        if item.stage in seen:
            raise ValueError(f"Duplicate stage '{item.stage.value}' in stage_summaries.")
        rank = _CANONICAL_STAGE_ORDER_RANK[item.stage]
        if rank <= prev_rank:
            raise ValueError("stage_summaries stages are out of valid canonical execution order.")
        if (
            item.stage is MultiAgentStageName.ANALYST_ROUND_2
            and MultiAgentStageName.VERIFIER_ROUND_1 not in seen
        ):
            raise ValueError(
                "analyst_round_2 requires verifier_round_1 earlier in stage_summaries."
            )
        if (
            item.stage is MultiAgentStageName.VERIFIER_ROUND_2
            and MultiAgentStageName.ANALYST_ROUND_2 not in seen
        ):
            raise ValueError(
                "verifier_round_2 requires analyst_round_2 earlier in stage_summaries."
            )
        if (
            item.stage is MultiAgentStageName.REPORTER
            and MultiAgentStageName.VERIFIER_ROUND_1 not in seen
        ):
            raise ValueError("reporter requires verifier_round_1 earlier in stage_summaries.")
        seen.add(item.stage)
        prev_rank = rank
        if item.status == "failed":
            saw_failure = True

    if MultiAgentStageName.PLANNER_NON_ANSWER in seen and (seen & _ANALYSIS_PIPELINE_STAGES):
        raise ValueError(
            "planner_non_answer cannot coexist with analysis, verification, or reporting stages."
        )


def _default_multi_agent_provider_budget_config() -> ProviderRequestBudgetConfig:
    return ProviderRequestBudgetConfig(
        max_provider_requests=DEFAULT_MULTI_AGENT_MAX_PROVIDER_REQUESTS
    )


def _validate_strict_non_negative_finite_float(value: Any, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite non-negative number.")
    as_float = float(value)
    if not math.isfinite(as_float) or as_float < 0.0:
        raise ValueError(f"{field_name} must be a finite non-negative number.")
    return as_float


class MultiAgentWorkflowConfig(BaseModel):
    """Application-owned configuration for `run_multi_agent_investigation()` (Phase 3.6).

    Provisional Provider Allocation & Reservation Policy:
    - Global budget (`provider_budget.max_provider_requests`): configurable `1..30`,
      provisional multi-agent default `16`.
    - Advisory stage ceilings (default `2 / 6 / 2 / 4 / 2 / 2`, summing to `18`): strictly
      bounded by global remaining capacity minus mandatory downstream reserves.
    - Mandatory downstream reservations:
      - Before Round 1 Analyst: reserves `min_verifier_round1_reserve + min_reporter_reserve`
        (default `2 + 2 = 4`) and requires usable allowance `>= min_analyst_round1_requests`
        (default `2`).
      - Before Round 1 Verifier: reserves `min_reporter_reserve` (default `2`).
      - Round 2 Admission: requires `global_remaining >= analyst_round2_max_provider_requests +
        min_verifier_round2_reserve + min_reporter_reserve` (default `4 + 2 + 2 = 8`), directly
        synchronized with Phase 3.4 `VerifierStageConfig.min_provider_requests_for_reanalysis`.
        Reduced Round 2 allocations are NOT admitted by default; if fewer requests remain,
        re-analysis is denied cleanly rather than admitting work that cannot complete.
      - Before Round 2 Analyst: reserves `min_verifier_round2_reserve + min_reporter_reserve`
        (default `2 + 2 = 4`).
      - Before Round 2 Verifier: reserves `min_reporter_reserve` (default `2`).
      - Report Generator: reserves `0` downstream; zero-finding deterministic non-answer path
        requires `0` remaining provider requests (provided accounting is settled).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    provider_budget: ProviderRequestBudgetConfig = Field(
        default_factory=_default_multi_agent_provider_budget_config
    )
    tool_execution: ToolExecutionConfig = Field(default_factory=ToolExecutionConfig)

    # Advisory stage ceilings (each 1..30).
    planner_max_provider_requests: int = DEFAULT_PLANNER_MAX_PROVIDER_REQUESTS
    analyst_round1_max_provider_requests: int = DEFAULT_ANALYST_ROUND1_MAX_PROVIDER_REQUESTS
    verifier_round1_max_provider_requests: int = DEFAULT_VERIFIER_ROUND1_MAX_PROVIDER_REQUESTS
    analyst_round2_max_provider_requests: int = DEFAULT_ANALYST_ROUND2_MAX_PROVIDER_REQUESTS
    verifier_round2_max_provider_requests: int = DEFAULT_VERIFIER_ROUND2_MAX_PROVIDER_REQUESTS
    reporter_max_provider_requests: int = DEFAULT_REPORTER_MAX_PROVIDER_REQUESTS

    # Mandatory downstream reserves & minimum Stage-2 start requirement.
    min_analyst_round1_requests: int = DEFAULT_MIN_ANALYST_ROUND1_REQUESTS
    min_verifier_round1_reserve: int = DEFAULT_MIN_VERIFIER_ROUND1_RESERVE
    min_verifier_round2_reserve: int = DEFAULT_MIN_VERIFIER_ROUND2_RESERVE
    min_reporter_reserve: int = DEFAULT_MIN_REPORTER_RESERVE

    # Stage & analytical controls.
    enabled_tools: tuple[AnalyticalToolName, ...] = APPROVED_PLANNING_TOOL_ORDER
    allow_supporting_inspect_schema: bool = True
    max_plan_steps: int = DEFAULT_MAX_PLAN_STEPS
    max_reanalysis_rounds: int = DEFAULT_MAX_REANALYSIS_ROUNDS
    max_reanalysis_steps: int = DEFAULT_MAX_REANALYSIS_STEPS

    planner_max_iter: int = DEFAULT_PLANNER_MAX_ITER
    analyst_round1_max_iter: int = DEFAULT_ANALYST_MAX_ITER
    analyst_round2_max_iter: int = DEFAULT_ANALYST_ROUND2_MAX_ITER
    verifier_max_iter: int = DEFAULT_VERIFIER_MAX_ITER
    reporter_max_iter: int = DEFAULT_REPORTER_MAX_ITER

    max_context_payload_bytes: int = DEFAULT_MAX_DATASET_CONTEXT_BYTES
    max_verification_input_bytes: int = DEFAULT_MAX_VERIFICATION_INPUT_BYTES
    max_report_input_bytes: int = DEFAULT_MAX_REPORT_INPUT_BYTES

    min_remaining_wall_clock_seconds: float = DEFAULT_MIN_REMAINING_WALL_CLOCK_SECONDS
    cooperative_workflow_deadline_seconds: float | None = (
        DEFAULT_WORKFLOW_COOPERATIVE_DEADLINE_SECONDS
    )

    float_abs_tolerance: float = DEFAULT_FLOAT_ABS_TOLERANCE
    float_rel_tolerance: float = DEFAULT_FLOAT_REL_TOLERANCE

    max_charts: int = MAX_REPORT_CHARTS
    max_chart_points: int = DEFAULT_MAX_CHART_POINTS
    max_chart_series: int = DEFAULT_MAX_CHART_SERIES
    allow_truncated_chart_evidence: bool = False
    use_deterministic_report_when_no_accepted_findings: bool = True
    fail_fast_on_context_overflow: Literal[True] = True

    @field_validator("provider_budget", mode="before")
    @classmethod
    def _check_provider_budget(cls, value: Any) -> ProviderRequestBudgetConfig:
        if type(value) is not ProviderRequestBudgetConfig:
            raise ValueError("provider_budget must be a ProviderRequestBudgetConfig instance.")
        return revalidate_provider_request_budget_config(value)

    @field_validator("tool_execution", mode="before")
    @classmethod
    def _check_tool_execution(cls, value: Any) -> ToolExecutionConfig:
        if type(value) is not ToolExecutionConfig:
            raise ValueError("tool_execution must be a ToolExecutionConfig instance.")
        return revalidate_tool_execution_config(value)

    @field_validator(
        "planner_max_provider_requests",
        "analyst_round1_max_provider_requests",
        "verifier_round1_max_provider_requests",
        "analyst_round2_max_provider_requests",
        "verifier_round2_max_provider_requests",
        "reporter_max_provider_requests",
        mode="before",
    )
    @classmethod
    def _check_stage_ceilings(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="stage max provider requests",
            min_value=MIN_ALLOWED_PROVIDER_REQUESTS,
            max_value=MAX_ALLOWED_PROVIDER_REQUESTS,
        )

    @field_validator("min_analyst_round1_requests", mode="before")
    @classmethod
    def _check_min_analyst_r1(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="min_analyst_round1_requests",
            min_value=MIN_ANALYST_ROUND1_REQUIRED_REQUESTS,
            max_value=MAX_ANALYST_ROUND1_REQUIRED_REQUESTS,
        )

    @field_validator("min_verifier_round1_reserve", "min_verifier_round2_reserve", mode="before")
    @classmethod
    def _check_min_verifier_reserves(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="min_verifier_reserve",
            min_value=MIN_DOWNSTREAM_VERIFIER_RESERVE,
            max_value=MAX_DOWNSTREAM_VERIFIER_RESERVE,
        )

    @field_validator("min_reporter_reserve", mode="before")
    @classmethod
    def _check_min_reporter_reserve(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="min_reporter_reserve",
            min_value=MIN_DOWNSTREAM_REPORTER_RESERVE,
            max_value=MAX_DOWNSTREAM_REPORTER_RESERVE,
        )

    @field_validator("enabled_tools", mode="before")
    @classmethod
    def _check_enabled_tools(cls, value: Any) -> tuple[AnalyticalToolName, ...]:
        return _validate_enabled_tools_input(value)

    @field_validator(
        "allow_supporting_inspect_schema",
        "allow_truncated_chart_evidence",
        "use_deterministic_report_when_no_accepted_findings",
        mode="before",
    )
    @classmethod
    def _check_strict_bools(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError("Configuration flag must be a strict boolean.")
        return value

    @field_validator("fail_fast_on_context_overflow", mode="before")
    @classmethod
    def _check_fail_fast(cls, value: Any) -> Literal[True]:
        if value is not True:
            raise ValueError("fail_fast_on_context_overflow must be True in Phase 3.")
        return True

    @field_validator("max_plan_steps", mode="before")
    @classmethod
    def _check_max_plan_steps(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_plan_steps",
            min_value=MIN_PLAN_STEPS,
            max_value=MAX_PLAN_STEPS,
        )

    @field_validator("max_reanalysis_rounds", mode="before")
    @classmethod
    def _check_max_reanalysis_rounds(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_reanalysis_rounds",
            min_value=MIN_REANALYSIS_ROUNDS,
            max_value=MAX_REANALYSIS_ROUNDS,
        )

    @field_validator("max_reanalysis_steps", mode="before")
    @classmethod
    def _check_max_reanalysis_steps(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_reanalysis_steps",
            min_value=MIN_REANALYSIS_STEPS,
            max_value=MAX_REANALYSIS_STEPS,
        )

    @field_validator("planner_max_iter", mode="before")
    @classmethod
    def _check_planner_iter(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="planner_max_iter",
            min_value=MIN_PLANNER_MAX_ITER,
            max_value=MAX_PLANNER_MAX_ITER,
        )

    @field_validator("analyst_round1_max_iter", "analyst_round2_max_iter", mode="before")
    @classmethod
    def _check_analyst_iter(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="analyst_max_iter",
            min_value=MIN_ANALYST_MAX_ITER,
            max_value=MAX_ANALYST_MAX_ITER,
        )

    @field_validator("verifier_max_iter", mode="before")
    @classmethod
    def _check_verifier_iter(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="verifier_max_iter",
            min_value=MIN_VERIFIER_MAX_ITER,
            max_value=MAX_VERIFIER_MAX_ITER,
        )

    @field_validator("reporter_max_iter", mode="before")
    @classmethod
    def _check_reporter_iter(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="reporter_max_iter",
            min_value=MIN_REPORTER_MAX_ITER,
            max_value=MAX_REPORTER_MAX_ITER,
        )

    @field_validator("max_context_payload_bytes", mode="before")
    @classmethod
    def _check_context_bytes(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_context_payload_bytes",
            min_value=MIN_DATASET_CONTEXT_BYTES,
            max_value=MAX_DATASET_CONTEXT_BYTES,
        )

    @field_validator("max_verification_input_bytes", mode="before")
    @classmethod
    def _check_ver_bytes(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_verification_input_bytes",
            min_value=MIN_VERIFICATION_INPUT_BYTES,
            max_value=MAX_VERIFICATION_INPUT_BYTES,
        )

    @field_validator("max_report_input_bytes", mode="before")
    @classmethod
    def _check_rep_bytes(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_report_input_bytes",
            min_value=MIN_REPORT_INPUT_BYTES,
            max_value=MAX_REPORT_INPUT_BYTES,
        )

    @field_validator("min_remaining_wall_clock_seconds", mode="before")
    @classmethod
    def _check_min_wall_clock(cls, value: Any) -> float:
        return _validate_strict_finite_float_bounds(
            value,
            field_name="min_remaining_wall_clock_seconds",
            min_inclusive=0.0,
            max_inclusive=MAX_MIN_REMAINING_WALL_CLOCK_SECONDS,
        )

    @field_validator("cooperative_workflow_deadline_seconds", mode="before")
    @classmethod
    def _check_deadline(cls, value: Any) -> float | None:
        if value is None:
            return None
        return _validate_strict_finite_float_bounds(
            value,
            field_name="cooperative_workflow_deadline_seconds",
            min_inclusive=MIN_WORKFLOW_COOPERATIVE_DEADLINE_SECONDS,
            max_inclusive=MAX_WORKFLOW_COOPERATIVE_DEADLINE_SECONDS,
        )

    @field_validator("float_abs_tolerance", mode="before")
    @classmethod
    def _check_abs_tol(cls, value: Any) -> float:
        return _validate_strict_finite_float_bounds(
            value,
            field_name="float_abs_tolerance",
            min_inclusive=0.0,
            max_inclusive=MAX_FLOAT_ABS_TOLERANCE,
        )

    @field_validator("float_rel_tolerance", mode="before")
    @classmethod
    def _check_rel_tol(cls, value: Any) -> float:
        return _validate_strict_finite_float_bounds(
            value,
            field_name="float_rel_tolerance",
            min_inclusive=0.0,
            max_inclusive=MAX_FLOAT_REL_TOLERANCE,
        )

    @field_validator("max_charts", mode="before")
    @classmethod
    def _check_max_charts(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_charts",
            min_value=0,
            max_value=MAX_REPORT_CHARTS,
        )

    @field_validator("max_chart_points", mode="before")
    @classmethod
    def _check_max_chart_points(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_chart_points",
            min_value=MIN_CHART_POINTS_CONFIG,
            max_value=MAX_CHART_POINTS_CEILING,
        )

    @field_validator("max_chart_series", mode="before")
    @classmethod
    def _check_max_chart_series(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_chart_series",
            min_value=MIN_CHART_SERIES_CONFIG,
            max_value=MAX_CHART_SERIES_CEILING,
        )

    @model_validator(mode="after")
    def _check_cross_field_consistency(self) -> MultiAgentWorkflowConfig:
        if self.min_analyst_round1_requests > self.analyst_round1_max_provider_requests:
            raise ValueError(
                "min_analyst_round1_requests cannot exceed analyst_round1_max_provider_requests."
            )
        if self.min_verifier_round1_reserve > self.verifier_round1_max_provider_requests:
            raise ValueError(
                "min_verifier_round1_reserve cannot exceed verifier_round1_max_provider_requests."
            )
        if self.min_verifier_round2_reserve > self.verifier_round2_max_provider_requests:
            raise ValueError(
                "min_verifier_round2_reserve cannot exceed verifier_round2_max_provider_requests."
            )
        if self.min_reporter_reserve > self.reporter_max_provider_requests:
            raise ValueError("min_reporter_reserve cannot exceed reporter_max_provider_requests.")
        req_reanalysis = self.required_provider_requests_for_reanalysis
        if self.max_reanalysis_rounds >= 1 and not (
            MIN_PROVIDER_RESERVE_FOR_REANALYSIS
            <= req_reanalysis
            <= MAX_PROVIDER_RESERVE_FOR_REANALYSIS
        ):
            raise ValueError(
                "Conservative Round 2 required capacity "
                "(analyst_round2_max_provider_requests + min_verifier_round2_reserve + "
                "min_reporter_reserve) must be between "
                f"{MIN_PROVIDER_RESERVE_FOR_REANALYSIS} and "
                f"{MAX_PROVIDER_RESERVE_FOR_REANALYSIS} when re-analysis is enabled."
            )
        return self

    @property
    def required_provider_requests_for_reanalysis(self) -> int:
        """Total remaining global requests required to admit a full Round 2 cycle.

        Default conservative policy:
        `analyst_round2_max_provider_requests (4) + min_verifier_round2_reserve (2) +
        min_reporter_reserve (2) = 8`.
        """
        return (
            self.analyst_round2_max_provider_requests
            + self.min_verifier_round2_reserve
            + self.min_reporter_reserve
        )

    def to_planner_config(self) -> PlannerConfig:
        """Build the validated Phase 3.2 `PlannerConfig` for this workflow."""
        return PlannerConfig(
            max_plan_steps=self.max_plan_steps,
            enabled_tools=self.enabled_tools,
            max_iter=self.planner_max_iter,
            fail_fast_on_context_overflow=True,
            max_context_payload_bytes=self.max_context_payload_bytes,
        )

    def to_analyst_config(self, *, round_number: int) -> AnalystStageConfig:
        """Build the validated Phase 3.3 `AnalystStageConfig` for Round 1 or Round 2."""
        if isinstance(round_number, bool) or round_number not in (1, 2):
            raise OrchestrationInputError(
                "round_number must be 1 or 2.",
                details={"reason": "invalid_round_number"},
            )
        max_iter = (
            self.analyst_round1_max_iter if round_number == 1 else self.analyst_round2_max_iter
        )
        max_steps = self.max_plan_steps if round_number == 1 else self.max_reanalysis_steps
        return AnalystStageConfig(
            round_number=round_number,
            enabled_tools=self.enabled_tools,
            allow_supporting_inspect_schema=self.allow_supporting_inspect_schema,
            max_plan_steps=max_steps,
            max_iter=max_iter,
            fail_fast_on_context_overflow=True,
            max_context_payload_bytes=self.max_context_payload_bytes,
            float_abs_tolerance=self.float_abs_tolerance,
            float_rel_tolerance=self.float_rel_tolerance,
        )

    def to_verifier_config(self) -> VerifierStageConfig:
        """Build the validated Phase 3.4 `VerifierStageConfig` synchronized with Flow reserves."""
        min_req = (
            self.required_provider_requests_for_reanalysis
            if self.max_reanalysis_rounds >= 1
            else MIN_PROVIDER_RESERVE_FOR_REANALYSIS
        )
        return VerifierStageConfig(
            enabled_tools=self.enabled_tools,
            allow_supporting_inspect_schema=self.allow_supporting_inspect_schema,
            max_plan_steps=self.max_plan_steps,
            max_reanalysis_rounds=self.max_reanalysis_rounds,
            max_reanalysis_steps=self.max_reanalysis_steps,
            min_provider_requests_for_reanalysis=min_req,
            min_remaining_wall_clock_seconds=self.min_remaining_wall_clock_seconds,
            max_verification_input_bytes=self.max_verification_input_bytes,
            max_context_payload_bytes=self.max_context_payload_bytes,
            max_iter=self.verifier_max_iter,
            fail_fast_on_context_overflow=True,
        )

    def to_reporter_config(self) -> ReporterStageConfig:
        """Build the validated Phase 3.5 `ReporterStageConfig` for this workflow."""
        return ReporterStageConfig(
            enabled_tools=self.enabled_tools,
            allow_supporting_inspect_schema=self.allow_supporting_inspect_schema,
            max_plan_steps=self.max_plan_steps,
            max_reanalysis_steps=self.max_reanalysis_steps,
            max_report_input_bytes=self.max_report_input_bytes,
            max_context_payload_bytes=self.max_context_payload_bytes,
            max_charts=self.max_charts,
            max_chart_points=self.max_chart_points,
            max_chart_series=self.max_chart_series,
            allow_truncated_chart_evidence=self.allow_truncated_chart_evidence,
            use_deterministic_report_when_no_accepted_findings=(
                self.use_deterministic_report_when_no_accepted_findings
            ),
            max_iter=self.reporter_max_iter,
            fail_fast_on_context_overflow=True,
        )


def revalidate_multi_agent_workflow_config(
    config: MultiAgentWorkflowConfig | None,
) -> MultiAgentWorkflowConfig:
    """Independently revalidate `MultiAgentWorkflowConfig` against bypass construction."""
    if config is None:
        return MultiAgentWorkflowConfig()
    if type(config) is not MultiAgentWorkflowConfig:
        raise OrchestrationInputError(
            "config must be None or a validated MultiAgentWorkflowConfig instance.",
            details={"reason": "invalid_workflow_config"},
        )
    payload, err = _extract_strict_model_payload(config, MultiAgentWorkflowConfig)
    if err is not None or payload is None:
        raise OrchestrationInputError(
            "MultiAgentWorkflowConfig failed strict structural integrity validation.",
            details={"reason": "invalid_workflow_config"},
        )
    try:
        clean_provider = revalidate_provider_request_budget_config(payload["provider_budget"])
        clean_tool = revalidate_tool_execution_config(payload["tool_execution"])
        rebuilt = dict(payload)
        rebuilt["provider_budget"] = clean_provider
        rebuilt["tool_execution"] = clean_tool
        return MultiAgentWorkflowConfig.model_validate(rebuilt)
    except Exception:
        raise OrchestrationInputError(
            "MultiAgentWorkflowConfig failed independent schema revalidation.",
            details={"reason": "invalid_workflow_config"},
        ) from None


class StageExecutionSummary(BaseModel):
    """Bounded, sanitized per-stage execution and resource accounting record (Phase 3.6).

    Never exposes raw prompts, tool arguments, SQL exceptions, provider response bodies,
    framework objects, or credentials.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    stage: MultiAgentStageName
    round_number: int = Field(default=0, ge=0, le=MAX_ANALYSIS_ROUND)
    status: Literal["completed", "skipped", "failed"]
    elapsed_ms: float = Field(default=0.0, ge=0.0)
    provider_allowance: int = Field(default=0, ge=0)
    downstream_reserved_requests: int = Field(default=0, ge=0)
    provider_requests_attempted: int = Field(default=0, ge=0)
    provider_requests_succeeded: int = Field(default=0, ge=0)
    provider_requests_failed: int = Field(default=0, ge=0)
    provider_requests_interrupted: int = Field(default=0, ge=0)
    provider_requests_in_flight: int = Field(default=0, ge=0)
    provider_requests_blocked: int = Field(default=0, ge=0)
    context_overflow_failures: int = Field(default=0, ge=0)
    tool_calls_admitted: int = Field(default=0, ge=0)
    tool_calls_succeeded: int = Field(default=0, ge=0)
    tool_calls_failed: int = Field(default=0, ge=0)
    tool_calls_interrupted: int = Field(default=0, ge=0)
    evidence_created_count: int = Field(default=0, ge=0)
    accepted_finding_count: int = Field(default=0, ge=0)
    rejected_claim_count: int = Field(default=0, ge=0)
    reanalysis_admission_status: ReAnalysisAdmissionStatus | None = None
    reanalysis_denial_reasons: tuple[str, ...] = ()
    failure_reason: str | None = None

    @field_validator("round_number", mode="before")
    @classmethod
    def _check_round(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value, field_name="round_number", min_value=0, max_value=MAX_ANALYSIS_ROUND
        )

    @field_validator("elapsed_ms", mode="before")
    @classmethod
    def _check_elapsed(cls, value: Any) -> float:
        return _validate_strict_non_negative_finite_float(value, field_name="elapsed_ms")

    @field_validator(
        "provider_allowance",
        "downstream_reserved_requests",
        "provider_requests_attempted",
        "provider_requests_succeeded",
        "provider_requests_failed",
        "provider_requests_interrupted",
        "provider_requests_in_flight",
        "provider_requests_blocked",
        "context_overflow_failures",
        "tool_calls_admitted",
        "tool_calls_succeeded",
        "tool_calls_failed",
        "tool_calls_interrupted",
        "evidence_created_count",
        "accepted_finding_count",
        "rejected_claim_count",
        mode="before",
    )
    @classmethod
    def _check_non_neg_ints(cls, value: Any) -> int:
        return _validate_strict_non_negative_int(value, field_name="stage metric counter")

    @field_validator("failure_reason", mode="before")
    @classmethod
    def _check_failure_reason(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_bounded_text(
            value,
            field_name="failure_reason",
            max_length=MAX_STAGE_FAILURE_REASON_LENGTH,
        )

    @field_validator("reanalysis_denial_reasons", mode="before")
    @classmethod
    def _check_denial_reasons(cls, value: Any) -> tuple[str, ...]:
        if isinstance(value, tuple):
            items = value
        elif isinstance(value, list):
            items = tuple(value)
        else:
            raise ValueError("reanalysis_denial_reasons must be a tuple of allowlisted reasons.")
        for item in items:
            if not isinstance(item, str) or item not in ALLOWED_ADMISSION_DENIAL_REASONS:
                raise ValueError("reanalysis_denial_reasons contains an unknown denial reason.")
        return items

    @model_validator(mode="after")
    def _check_stage_conservation(self) -> StageExecutionSummary:
        expected_round = _EXPECTED_STAGE_ROUND[self.stage]
        if self.round_number != expected_round:
            raise ValueError(
                f"Stage '{self.stage.value}' requires round_number == {expected_round}."
            )
        provider_sum = (
            self.provider_requests_succeeded
            + self.provider_requests_failed
            + self.provider_requests_interrupted
            + self.provider_requests_in_flight
        )
        if provider_sum != self.provider_requests_attempted:
            raise ValueError(
                "Stage provider accounting must satisfy "
                "succeeded + failed + interrupted + in_flight == attempted."
            )
        tool_sum = self.tool_calls_succeeded + self.tool_calls_failed + self.tool_calls_interrupted
        if tool_sum != self.tool_calls_admitted:
            raise ValueError(
                "Stage tool accounting must satisfy "
                "succeeded + failed + interrupted == tool_calls_admitted."
            )
        if self.status == "failed" and self.failure_reason is None:
            raise ValueError("Failed stage summary must include a sanitized failure_reason.")
        if self.status != "failed" and self.failure_reason is not None:
            raise ValueError("Non-failed stage summary must not set failure_reason.")
        return self


class MultiAgentExecutionMetrics(BaseModel):
    """Cumulative, reconciled multi-agent execution and resource metrics (Phase 3.6).

    Accounting & Measurement Boundaries:
    - `provider_counters` reflects the single authoritative global `ProviderRequestBudget`
      counting reachable `google.genai.Client` SDK invocations; it does NOT represent
      measured monetary billing cost.
    - Stage-level provider, tool, and evidence deltas are strictly reconciled against the
      global totals inside this validator.
    - `tool_context_elapsed_seconds` reflects cooperative `AnalyticalToolContext` elapsed time;
      `total_elapsed_ms` reflects end-to-end orchestration wall time from Flow start to finish.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    provider_counters: ProviderRequestCounters
    tool_calls_admitted: int = Field(ge=0)
    tool_calls_succeeded: int = Field(ge=0)
    tool_calls_failed: int = Field(ge=0)
    tool_calls_interrupted: int = Field(ge=0)
    tool_calls_by_tool: tuple[tuple[str, int], ...] = ()
    evidence_record_count: int = Field(ge=0)
    retained_report_evidence_count: int = Field(ge=0)
    recoverable_tool_failures: int = Field(ge=0)
    rounds_analyzed: int = Field(ge=0, le=MAX_ANALYSIS_ROUND)
    reanalysis_rounds_executed: int = Field(ge=0, le=MAX_REANALYSIS_ROUNDS)
    native_tool_calling_verified: bool
    tool_context_elapsed_seconds: float = Field(ge=0.0)
    total_elapsed_ms: float = Field(ge=0.0)
    stage_summaries: tuple[StageExecutionSummary, ...] = ()

    @field_validator(
        "tool_calls_admitted",
        "tool_calls_succeeded",
        "tool_calls_failed",
        "tool_calls_interrupted",
        "evidence_record_count",
        "retained_report_evidence_count",
        "recoverable_tool_failures",
        mode="before",
    )
    @classmethod
    def _check_non_neg_ints(cls, value: Any) -> int:
        return _validate_strict_non_negative_int(value, field_name="workflow metric counter")

    @field_validator("rounds_analyzed", mode="before")
    @classmethod
    def _check_rounds_analyzed(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value, field_name="rounds_analyzed", min_value=0, max_value=MAX_ANALYSIS_ROUND
        )

    @field_validator("reanalysis_rounds_executed", mode="before")
    @classmethod
    def _check_reanalysis_rounds(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="reanalysis_rounds_executed",
            min_value=0,
            max_value=MAX_REANALYSIS_ROUNDS,
        )

    @field_validator("native_tool_calling_verified", mode="before")
    @classmethod
    def _check_native_flag(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError("native_tool_calling_verified must be a strict boolean.")
        return value

    @field_validator("tool_context_elapsed_seconds", "total_elapsed_ms", mode="before")
    @classmethod
    def _check_elapsed(cls, value: Any) -> float:
        return _validate_strict_non_negative_finite_float(value, field_name="elapsed duration")

    @field_validator("tool_calls_by_tool", mode="before")
    @classmethod
    def _check_by_tool(cls, value: Any) -> tuple[tuple[str, int], ...]:
        if not isinstance(value, (tuple, list)):
            raise ValueError("tool_calls_by_tool must be a sequence of (tool_name, count) pairs.")
        out: list[tuple[str, int]] = []
        seen: set[str] = set()
        for pair in value:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("tool_calls_by_tool entries must be (tool_name, count) pairs.")
            name, count = pair
            if not isinstance(name, str) or not name or name in seen:
                raise ValueError("tool_calls_by_tool names must be unique non-empty strings.")
            cnt = _validate_strict_non_negative_int(count, field_name="tool count")
            seen.add(name)
            out.append((name, cnt))
        return tuple(out)

    @model_validator(mode="after")
    def _check_reconciliation(self) -> MultiAgentExecutionMetrics:
        pc = self.provider_counters
        if (
            pc.succeeded_requests
            + pc.failed_requests
            + pc.interrupted_requests
            + pc.in_flight_requests
            != pc.attempted_requests
        ):
            raise ValueError("Global provider_counters failed request conservation invariant.")
        if pc.attempted_requests > pc.max_provider_requests:
            raise ValueError("Global attempted_requests cannot exceed max_provider_requests.")
        if len(self.stage_summaries) > MAX_WORKFLOW_STAGE_SUMMARIES:
            raise ValueError(
                f"stage_summaries must contain at most {MAX_WORKFLOW_STAGE_SUMMARIES} records."
            )
        _validate_stage_summary_sequence(self.stage_summaries)

        stage_attempted = sum(s.provider_requests_attempted for s in self.stage_summaries)
        stage_succeeded = sum(s.provider_requests_succeeded for s in self.stage_summaries)
        stage_failed = sum(s.provider_requests_failed for s in self.stage_summaries)
        stage_interrupted = sum(s.provider_requests_interrupted for s in self.stage_summaries)
        stage_in_flight = sum(s.provider_requests_in_flight for s in self.stage_summaries)
        stage_blocked = sum(s.provider_requests_blocked for s in self.stage_summaries)
        stage_overflow = sum(s.context_overflow_failures for s in self.stage_summaries)
        if (
            stage_attempted != pc.attempted_requests
            or stage_succeeded != pc.succeeded_requests
            or stage_failed != pc.failed_requests
            or stage_interrupted != pc.interrupted_requests
            or stage_in_flight != pc.in_flight_requests
            or stage_blocked != pc.blocked_requests
            or stage_overflow != pc.context_overflow_failures
        ):
            raise ValueError(
                "Cumulative stage provider summaries failed reconciliation with global "
                "ProviderRequestCounters."
            )

        if (
            self.tool_calls_succeeded + self.tool_calls_failed + self.tool_calls_interrupted
            != self.tool_calls_admitted
        ):
            raise ValueError(
                "Global tool accounting must satisfy "
                "succeeded + failed + interrupted == tool_calls_admitted."
            )
        if sum(cnt for _, cnt in self.tool_calls_by_tool) != self.tool_calls_admitted:
            raise ValueError("tool_calls_by_tool counts must sum to global tool_calls_admitted.")
        if (
            sum(s.tool_calls_admitted for s in self.stage_summaries) != self.tool_calls_admitted
            or sum(s.tool_calls_succeeded for s in self.stage_summaries)
            != self.tool_calls_succeeded
            or sum(s.tool_calls_failed for s in self.stage_summaries) != self.tool_calls_failed
            or sum(s.tool_calls_interrupted for s in self.stage_summaries)
            != self.tool_calls_interrupted
        ):
            raise ValueError(
                "Cumulative stage tool summaries failed reconciliation with global tool totals."
            )
        if (
            sum(s.evidence_created_count for s in self.stage_summaries)
            != self.evidence_record_count
        ):
            raise ValueError(
                "Cumulative stage evidence_created_count failed reconciliation with global total."
            )
        if self.retained_report_evidence_count > self.evidence_record_count:
            raise ValueError(
                "retained_report_evidence_count cannot exceed total evidence_record_count."
            )
        if self.reanalysis_rounds_executed == 1 and self.rounds_analyzed < 2:
            raise ValueError("reanalysis_rounds_executed=1 requires rounds_analyzed == 2.")
        if self.reanalysis_rounds_executed == 0 and self.rounds_analyzed > 1:
            raise ValueError("reanalysis_rounds_executed=0 requires rounds_analyzed <= 1.")
        return self


class MultiAgentWorkflowState(BaseModel):
    """Application-owned frozen workflow state for `MultiAgentInvestigationFlow` (Phase 3.6).

    Privacy & Ownership Guarantees:
    - Never holds `AnalyticalSession`, `AnalyticalToolContext`, `ProviderRequestBudget`,
      `GeminiCompletion`, raw CrewAI `Flow`/`Crew`/`TaskOutput`, credentials, or unrestricted
      prompts.
    - Terminal `COMPLETED` states expose authorized cited evidence strictly through defensive
      deep-copy accessors (`get_evidence()`, `get_chart_data()`) backed by `self.report`.
    - Terminal `FAILED` states retain zero `report` and zero `EvidenceRecord` snapshots.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str
    dataset_fingerprint: str
    dataset_profile_id: str
    status: MultiAgentWorkflowStatus = MultiAgentWorkflowStatus.PENDING
    answer_status: ReportAnswerStatus | None = None
    answer_completeness: ReportAnswerCompleteness | None = None
    current_round: int = Field(default=0, ge=0, le=MAX_ANALYSIS_ROUND)
    reanalysis_rounds_executed: int = Field(default=0, ge=0, le=MAX_REANALYSIS_ROUNDS)
    plan: ValidatedInvestigationPlan | None = None
    reanalysis_plan: ValidatedInvestigationPlan | None = None
    verification_history: tuple[ValidatedVerificationAssessment, ...] = ()
    report: FinalAnalyticalReport | None = None
    failure: FlowFailureInfo | None = None
    tool_failures: tuple[SanitizedToolFailureSummary, ...] = ()
    stage_summaries: tuple[StageExecutionSummary, ...] = ()
    metrics: MultiAgentExecutionMetrics | None = None

    @field_validator("id", mode="before")
    @classmethod
    def _check_id(cls, value: Any) -> str:
        return _validate_bounded_text(value, field_name="id", max_length=MAX_FLOW_ID_LENGTH)

    @field_validator("question", mode="before")
    @classmethod
    def _check_question(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="question",
            max_length=MAX_QUESTION_LENGTH,
            allow_newlines=True,
        )

    @field_validator("dataset_fingerprint", "dataset_profile_id", mode="before")
    @classmethod
    def _check_dataset_ids(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="dataset identifier",
            max_length=MAX_BOUNDED_IDENTIFIER_LENGTH,
        )

    @field_validator("current_round", mode="before")
    @classmethod
    def _check_current_round(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value, field_name="current_round", min_value=0, max_value=MAX_ANALYSIS_ROUND
        )

    @field_validator("reanalysis_rounds_executed", mode="before")
    @classmethod
    def _check_reanalysis_rounds(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="reanalysis_rounds_executed",
            min_value=0,
            max_value=MAX_REANALYSIS_ROUNDS,
        )

    @model_validator(mode="after")
    def _check_state_invariants(self) -> MultiAgentWorkflowState:
        if len(self.verification_history) > MAX_ANALYSIS_ROUND:
            raise ValueError(
                f"verification_history must contain at most {MAX_ANALYSIS_ROUND} assessments."
            )
        if len(self.tool_failures) > MAX_WORKFLOW_TOOL_FAILURES:
            raise ValueError(
                f"tool_failures must contain at most {MAX_WORKFLOW_TOOL_FAILURES} entries."
            )
        if len(self.stage_summaries) > MAX_WORKFLOW_STAGE_SUMMARIES:
            raise ValueError(
                f"stage_summaries must contain at most {MAX_WORKFLOW_STAGE_SUMMARIES} entries."
            )
        _validate_stage_summary_sequence(self.stage_summaries)

        # Dataset identity consistency across attached plans and assessments.
        if self.plan is not None and (
            self.plan.dataset_fingerprint != self.dataset_fingerprint
            or self.plan.dataset_profile_id != self.dataset_profile_id
        ):
            raise ValueError("Attached plan dataset identity does not match workflow state.")
        if self.reanalysis_plan is not None and (
            self.reanalysis_plan.dataset_fingerprint != self.dataset_fingerprint
            or self.reanalysis_plan.dataset_profile_id != self.dataset_profile_id
        ):
            raise ValueError(
                "Attached reanalysis_plan dataset identity does not match workflow state."
            )
        for idx, assessment in enumerate(self.verification_history, start=1):
            if assessment.current_round != idx:
                raise ValueError(
                    "verification_history assessments must have ascending rounds (1, then 2)."
                )
            if (
                assessment.dataset_fingerprint != self.dataset_fingerprint
                or assessment.dataset_profile_id != self.dataset_profile_id
            ):
                raise ValueError(
                    "Attached verification assessment dataset identity does not match state."
                )

        st = self.status
        if st is MultiAgentWorkflowStatus.COMPLETED:
            if self.report is None:
                raise ValueError("COMPLETED workflow state must contain a FinalAnalyticalReport.")
            if self.failure is not None:
                raise ValueError("COMPLETED workflow state must not contain failure info.")
            if self.metrics is None:
                raise ValueError(
                    "COMPLETED workflow state must contain MultiAgentExecutionMetrics."
                )
            if self.plan is None:
                raise ValueError("COMPLETED workflow state must retain the validated plan.")
            if self.answer_status is not self.report.answer_status:
                raise ValueError("COMPLETED answer_status must match report.answer_status.")
            if self.answer_completeness is not self.report.answer_completeness:
                raise ValueError(
                    "COMPLETED answer_completeness must match report.answer_completeness."
                )
            if (
                self.report.question != self.question
                or self.report.dataset_fingerprint != self.dataset_fingerprint
                or self.report.dataset_profile_id != self.dataset_profile_id
            ):
                raise ValueError("COMPLETED report identity does not match workflow state.")
            if self.metrics.provider_counters.in_flight_requests != 0:
                raise ValueError("COMPLETED workflow must have zero unsettled in-flight requests.")
            if self.metrics.retained_report_evidence_count != len(self.report.evidence_records):
                raise ValueError(
                    "COMPLETED metrics.retained_report_evidence_count must match report evidence."
                )
            if self.metrics.stage_summaries != self.stage_summaries:
                raise ValueError("COMPLETED metrics.stage_summaries must match state summaries.")
            if self.report.rounds_analyzed == 0:
                if self.report.answer_status not in (
                    ReportAnswerStatus.NEEDS_CLARIFICATION,
                    ReportAnswerStatus.UNSUPPORTED,
                ):
                    raise ValueError(
                        "Zero-round COMPLETED report must have NEEDS_CLARIFICATION or UNSUPPORTED."
                    )
                if len(self.verification_history) != 0 or self.reanalysis_rounds_executed != 0:
                    raise ValueError(
                        "Planner short-circuit COMPLETED state must not carry verification history."
                    )
            else:
                if self.metrics.native_tool_calling_verified is not True:
                    raise ValueError(
                        "Post-analysis COMPLETED workflow requires native_tool_calling_verified."
                    )
                if len(self.verification_history) != self.report.rounds_analyzed:
                    raise ValueError(
                        "COMPLETED verification_history length must match report.rounds_analyzed."
                    )
        elif st is MultiAgentWorkflowStatus.FAILED:
            if self.failure is None:
                raise ValueError("FAILED workflow state must contain sanitized FlowFailureInfo.")
            if self.report is not None:
                raise ValueError("FAILED workflow state must not expose a FinalAnalyticalReport.")
            if self.answer_status is not None or self.answer_completeness is not None:
                raise ValueError("FAILED workflow state must not set semantic answer status.")
            if self.metrics is not None:
                if self.metrics.retained_report_evidence_count != 0:
                    raise ValueError("FAILED workflow state must retain zero report evidence.")
                if self.metrics.stage_summaries != self.stage_summaries:
                    raise ValueError("FAILED metrics.stage_summaries must match state summaries.")
        else:
            if self.report is not None:
                raise ValueError("Non-terminal workflow state must not contain a final report.")
            if self.failure is not None:
                raise ValueError("Non-terminal workflow state must not contain failure info.")
            if self.answer_status is not None or self.answer_completeness is not None:
                raise ValueError(
                    "Non-terminal workflow state must not set final semantic answer status."
                )
            if st is MultiAgentWorkflowStatus.PENDING:
                if (
                    self.plan is not None
                    or self.current_round != 0
                    or self.reanalysis_rounds_executed != 0
                ):
                    raise ValueError("PENDING state must have no plan and zero analytical rounds.")
            elif st is MultiAgentWorkflowStatus.PLANNING:
                if self.current_round != 0 or self.reanalysis_rounds_executed != 0:
                    raise ValueError("PLANNING state must have zero analytical rounds.")
            elif st is MultiAgentWorkflowStatus.ANALYZING:
                if self.plan is None or self.plan.plan_status is not PlanDecision.EXECUTABLE:
                    raise ValueError("ANALYZING state requires an executable validated plan.")
                if self.current_round != MIN_ANALYSIS_ROUND or self.reanalysis_rounds_executed != 0:
                    raise ValueError("ANALYZING state requires current_round=1 and reanalysis=0.")
            elif st is MultiAgentWorkflowStatus.VERIFYING:
                if self.plan is None or self.current_round not in (1, 2):
                    raise ValueError("VERIFYING state requires a plan and current_round in (1, 2).")
            elif st is MultiAgentWorkflowStatus.REANALYZING:
                if (
                    self.plan is None
                    or self.reanalysis_plan is None
                    or self.reanalysis_plan.plan_status is not PlanDecision.EXECUTABLE
                ):
                    raise ValueError(
                        "REANALYZING state requires both original and executable reanalysis plans."
                    )
                if self.current_round != 2 or self.reanalysis_rounds_executed != 1:
                    raise ValueError("REANALYZING state requires current_round=2 and reanalysis=1.")
                if len(self.verification_history) != 1:
                    raise ValueError(
                        "REANALYZING state requires Round 1 assessment in verification_history."
                    )
            elif st is MultiAgentWorkflowStatus.REPORTING:
                if self.plan is None or len(self.verification_history) not in (1, 2):
                    raise ValueError("REPORTING state requires plan and verification assessment.")
                final_assessment = self.verification_history[-1]
                if (
                    final_assessment.effective_decision is VerificationDecision.REQUEST_REANALYSIS
                    or final_assessment.admission_decision.admitted is True
                ):
                    raise ValueError(
                        "REPORTING state cannot proceed with an unresolved admitted re-analysis."
                    )
        return self

    def transition_to(
        self,
        target_status: MultiAgentWorkflowStatus,
        **updates: Any,
    ) -> MultiAgentWorkflowState:
        """Atomically validate current state, enforce transition table, and build next state.

        Never silently repairs corrupted/bypassed state or forces it into `FAILED`.
        """
        validated_current = revalidate_multi_agent_workflow_state(self)
        if not isinstance(target_status, MultiAgentWorkflowStatus):
            raise OrchestrationStateError(
                "Target workflow status must be a valid MultiAgentWorkflowStatus.",
                details={"reason": "invalid_state_transition"},
            )
        allowed = ALLOWED_MULTI_AGENT_TRANSITIONS[validated_current.status]
        if target_status not in allowed:
            raise OrchestrationStateError(
                f"Forbidden workflow state transition from {validated_current.status.value} "
                f"to {target_status.value}.",
                details={
                    "reason": "invalid_state_transition",
                    "from_status": validated_current.status.value,
                    "to_status": target_status.value,
                },
            )
        payload = {
            field: validated_current.__dict__[field]
            for field in MultiAgentWorkflowState.model_fields
        }
        payload.update(updates)
        payload["status"] = target_status
        try:
            return MultiAgentWorkflowState.model_validate(payload)
        except ValidationError:
            raise OrchestrationStateError(
                f"Workflow state invariants violated on transition to {target_status.value}.",
                details={
                    "reason": "invalid_state_transition",
                    "from_status": validated_current.status.value,
                    "to_status": target_status.value,
                },
            ) from None

    def to_snapshot(self) -> MultiAgentWorkflowState:
        """Return a freshly validated defensive deep-copy snapshot of this workflow state."""
        validated = revalidate_multi_agent_workflow_state(self)
        return validated.model_copy(deep=True)

    def get_evidence(self, evidence_id: str) -> EvidenceRecord | None:
        """Return a fresh defensive deep-copy EvidenceRecord on COMPLETED runs only, else None."""
        if self.status is not MultiAgentWorkflowStatus.COMPLETED or self.report is None:
            return None
        return self.report.get_evidence(evidence_id)

    def get_chart_data(self, chart_id: str) -> tuple[dict[str, Any], ...] | None:
        """Return freshly extracted validated chart points on COMPLETED runs only, else None."""
        if self.status is not MultiAgentWorkflowStatus.COMPLETED or self.report is None:
            return None
        return self.report.get_chart_data(chart_id)


def revalidate_multi_agent_workflow_state(state: Any) -> MultiAgentWorkflowState:
    """Independently revalidate `MultiAgentWorkflowState` against bypass/corruption."""
    if type(state) is not MultiAgentWorkflowState:
        raise OrchestrationStateError(
            "Workflow state must be a validated MultiAgentWorkflowState instance.",
            details={"reason": "corrupt_workflow_state"},
        )
    payload, err = _extract_strict_model_payload(state, MultiAgentWorkflowState)
    if err is not None or payload is None:
        raise OrchestrationStateError(
            "MultiAgentWorkflowState failed strict structural integrity validation.",
            details={"reason": "corrupt_workflow_state"},
        )
    for tuple_field in ("verification_history", "tool_failures", "stage_summaries"):
        if not isinstance(payload.get(tuple_field), tuple):
            raise OrchestrationStateError(
                "MultiAgentWorkflowState collection fields must be tuples.",
                details={"reason": "corrupt_workflow_state"},
            )
    try:
        # Validate nested models strictly to catch model_construct bypasses on nested fields.
        rebuilt = dict(payload)
        if rebuilt["plan"] is not None:
            if type(rebuilt["plan"]) is not ValidatedInvestigationPlan:
                raise ValueError("plan type mismatch")
            plan_p, plan_e = _extract_strict_model_payload(
                rebuilt["plan"], ValidatedInvestigationPlan
            )
            if plan_e is not None or plan_p is None:
                raise ValueError("plan bypass")
            rebuilt["plan"] = ValidatedInvestigationPlan.model_validate(plan_p)
        if rebuilt["reanalysis_plan"] is not None:
            if type(rebuilt["reanalysis_plan"]) is not ValidatedInvestigationPlan:
                raise ValueError("reanalysis_plan type mismatch")
            rp_p, rp_e = _extract_strict_model_payload(
                rebuilt["reanalysis_plan"], ValidatedInvestigationPlan
            )
            if rp_e is not None or rp_p is None:
                raise ValueError("reanalysis_plan bypass")
            rebuilt["reanalysis_plan"] = ValidatedInvestigationPlan.model_validate(rp_p)

        clean_history: list[ValidatedVerificationAssessment] = []
        for item in rebuilt["verification_history"]:
            if type(item) is not ValidatedVerificationAssessment:
                raise ValueError("verification_history item type mismatch")
            hp, he = _extract_strict_model_payload(item, ValidatedVerificationAssessment)
            if he is not None or hp is None:
                raise ValueError("verification_history item bypass")
            clean_history.append(ValidatedVerificationAssessment.model_validate(hp))
        rebuilt["verification_history"] = tuple(clean_history)

        clean_tool_failures: list[SanitizedToolFailureSummary] = []
        for tf in rebuilt["tool_failures"]:
            if type(tf) is not SanitizedToolFailureSummary:
                raise ValueError("tool_failures item type mismatch")
            tfp, tfe = _extract_strict_model_payload(tf, SanitizedToolFailureSummary)
            if tfe is not None or tfp is None:
                raise ValueError("tool_failures item bypass")
            clean_tool_failures.append(SanitizedToolFailureSummary.model_validate(tfp))
        rebuilt["tool_failures"] = tuple(clean_tool_failures)

        clean_summaries: list[StageExecutionSummary] = []
        for sm in rebuilt["stage_summaries"]:
            if type(sm) is not StageExecutionSummary:
                raise ValueError("stage_summaries item type mismatch")
            smp, sme = _extract_strict_model_payload(sm, StageExecutionSummary)
            if sme is not None or smp is None:
                raise ValueError("stage_summaries item bypass")
            clean_summaries.append(StageExecutionSummary.model_validate(smp))
        rebuilt["stage_summaries"] = tuple(clean_summaries)

        if rebuilt["report"] is not None:
            if type(rebuilt["report"]) is not FinalAnalyticalReport:
                raise ValueError("report type mismatch")
            rep_p, rep_e = _extract_strict_model_payload(rebuilt["report"], FinalAnalyticalReport)
            if rep_e is not None or rep_p is None:
                raise ValueError("report bypass")
            rebuilt["report"] = FinalAnalyticalReport.model_validate(rep_p)

        if rebuilt["failure"] is not None:
            if type(rebuilt["failure"]) is not FlowFailureInfo:
                raise ValueError("failure type mismatch")
            fp, fe = _extract_strict_model_payload(rebuilt["failure"], FlowFailureInfo)
            if fe is not None or fp is None:
                raise ValueError("failure bypass")
            rebuilt["failure"] = FlowFailureInfo.model_validate(fp)

        if rebuilt["metrics"] is not None:
            if type(rebuilt["metrics"]) is not MultiAgentExecutionMetrics:
                raise ValueError("metrics type mismatch")
            mp, me = _extract_strict_model_payload(rebuilt["metrics"], MultiAgentExecutionMetrics)
            if me is not None or mp is None:
                raise ValueError("metrics bypass")
            if type(mp["provider_counters"]) is not ProviderRequestCounters:
                raise ValueError("provider_counters type mismatch")
            pcp, pce = _extract_strict_model_payload(
                mp["provider_counters"], ProviderRequestCounters
            )
            if pce is not None or pcp is None:
                raise ValueError("provider_counters bypass")
            mp_clean = dict(mp)
            mp_clean["provider_counters"] = ProviderRequestCounters.model_validate(pcp)
            rebuilt["metrics"] = MultiAgentExecutionMetrics.model_validate(mp_clean)

        return MultiAgentWorkflowState.model_validate(rebuilt)
    except Exception:
        raise OrchestrationStateError(
            "MultiAgentWorkflowState failed independent schema revalidation.",
            details={"reason": "corrupt_workflow_state"},
        ) from None


__all__ = [
    "ALLOWED_MULTI_AGENT_TRANSITIONS",
    "DEFAULT_ANALYST_ROUND1_MAX_PROVIDER_REQUESTS",
    "DEFAULT_ANALYST_ROUND2_MAX_ITER",
    "DEFAULT_ANALYST_ROUND2_MAX_PROVIDER_REQUESTS",
    "DEFAULT_MIN_ANALYST_ROUND1_REQUESTS",
    "DEFAULT_MIN_REPORTER_RESERVE",
    "DEFAULT_MIN_VERIFIER_ROUND1_RESERVE",
    "DEFAULT_MIN_VERIFIER_ROUND2_RESERVE",
    "DEFAULT_MULTI_AGENT_MAX_PROVIDER_REQUESTS",
    "DEFAULT_PLANNER_MAX_PROVIDER_REQUESTS",
    "DEFAULT_REPORTER_MAX_PROVIDER_REQUESTS",
    "DEFAULT_VERIFIER_ROUND1_MAX_PROVIDER_REQUESTS",
    "DEFAULT_VERIFIER_ROUND2_MAX_PROVIDER_REQUESTS",
    "DEFAULT_WORKFLOW_COOPERATIVE_DEADLINE_SECONDS",
    "MAX_STAGE_FAILURE_REASON_LENGTH",
    "MAX_WORKFLOW_COOPERATIVE_DEADLINE_SECONDS",
    "MAX_WORKFLOW_STAGE_SUMMARIES",
    "MAX_WORKFLOW_TOOL_FAILURES",
    "MIN_WORKFLOW_COOPERATIVE_DEADLINE_SECONDS",
    "MultiAgentExecutionMetrics",
    "MultiAgentStageName",
    "MultiAgentWorkflowConfig",
    "MultiAgentWorkflowState",
    "MultiAgentWorkflowStatus",
    "StageExecutionSummary",
    "revalidate_multi_agent_workflow_config",
    "revalidate_multi_agent_workflow_state",
]
