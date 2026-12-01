"""Application-controlled Phase 3.6 multi-agent CrewAI Flow integration.

Architecture & Safety Guarantees:
- **Zero eager CrewAI or google-genai imports**: Importing this module does NOT import
  `crewai`, `google.genai`, read credentials, touch the filesystem, or initiate provider
  requests. CrewAI `Flow`, `@start`, `@listen`, and `@router` are lazily imported only inside
  `_get_multi_agent_flow_class()` after `initialize_crewai_runtime()` and pre-flight validation.
- **Strictly acyclic Flow DAG (zero `or_()` racing/rearming groups)**:
  1. `@start() initialize_workflow` (`PENDING -> PLANNING`)
  2. `@router(initialize_workflow) run_planning` ->
     `"plan_ready"` | `"plan_needs_clarification"` | `"plan_unsupported"` | `"workflow_failed"`
  3. `@listen("plan_needs_clarification") finalize_planner_clarification` (`PLANNING -> COMPLETED`)
     `@listen("plan_unsupported") finalize_planner_unsupported` (`PLANNING -> COMPLETED`)
  4. `@listen("plan_ready") run_round1_analysis` (`ANALYZING -> VERIFYING`)
  5. `@router(run_round1_analysis) run_round1_verification` ->
     `"reanalyze_once"` | `"proceed_to_report_round1"` | `"workflow_failed"`
  6. `@listen("reanalyze_once") run_round2_analysis` (`REANALYZING -> VERIFYING`)
  7. `@router(run_round2_analysis) run_round2_verification` ->
     `"proceed_to_report_round2"` | `"workflow_failed"`
  8. `@listen("proceed_to_report_round1") run_reporting_round1` (`REPORTING -> COMPLETED`)
     `@listen("proceed_to_report_round2") run_reporting_round2` (`REPORTING -> COMPLETED`)
- **Application-owned execution safety**: Every Flow method enforces `_claim_node_once()`
  and exact `MultiAgentWorkflowStatus` preconditions so duplicate framework events, duplicate
  reporting, or duplicate finalization fail closed with `OrchestrationStateError`.
- **Single-resource ownership**: Caller owns `AnalyticalSession` (never closed); workflow owns
  exactly one `AnalyticalToolContext` and one global `ProviderRequestBudget` reused across all
  stages and rounds, releasing `AnalyticalToolContext` in a guaranteed `finally:` path and
  releasing each `StageScopedProviderBudget` immediately on stage exit.
- **Cooperative workflow deadline**: When `config.cooperative_workflow_deadline_seconds` is
  configured, elapsed time is checked cooperatively at deterministic stage boundaries. This is
  NOT hard OS process termination (`TD-008` remains mandatory in Phase 4).
- **Process-control safety**: `KeyboardInterrupt` and `SystemExit` are never swallowed or
  converted into ordinary `COMPLETED`/`FAILED` outcomes; they propagate cleanly after
  releasing active stage budgets and `AnalyticalToolContext`.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

from pydantic import ValidationError

from datasense.analytics.session import AnalyticalSession
from datasense.llm.budget import (
    ProviderRequestBudget,
    StageProviderBudgetCounters,
    StageScopedProviderBudget,
)
from datasense.llm.config import LLMConfig
from datasense.llm.exceptions import (
    LLMConfigurationError,
    LLMContextOverflowError,
    LLMError,
    LLMInitializationError,
    LLMProviderBudgetExceededError,
    LLMProviderError,
    LLMTimeoutError,
)
from datasense.llm.runtime import initialize_crewai_runtime
from datasense.orchestration.analysis_models import DataAnalystStageResult
from datasense.orchestration.analyst_stage import run_data_analyst_stage
from datasense.orchestration.exceptions import (
    OrchestrationAuthenticationError,
    OrchestrationBudgetExceededError,
    OrchestrationContextOverflowError,
    OrchestrationError,
    OrchestrationExecutionError,
    OrchestrationInputError,
    OrchestrationIntegrityError,
    OrchestrationOutputError,
    OrchestrationPlanningError,
    OrchestrationProviderError,
    OrchestrationRateLimitError,
    OrchestrationStateError,
    OrchestrationTimeoutError,
    OrchestrationVerificationError,
)
from datasense.orchestration.investigation_models import (
    InvestigationQuestionInput,
    SanitizedToolFailureSummary,
    revalidate_investigation_input,
)
from datasense.orchestration.models import FlowFailureInfo
from datasense.orchestration.planner_stage import run_investigation_planner
from datasense.orchestration.planning_models import (
    BoundedDatasetContext,
    PlanDecision,
    ValidatedInvestigationPlan,
    build_bounded_dataset_context,
)
from datasense.orchestration.report_models import FinalAnalyticalReport
from datasense.orchestration.report_validator import build_deterministic_planner_non_answer_report
from datasense.orchestration.reporter_stage import run_report_generator_stage
from datasense.orchestration.smoke_crew import _classify_execution_error
from datasense.orchestration.verification_models import (
    ReAnalysisAdmissionStatus,
    VerificationAnalystStageResult,
    VerificationDecision,
)
from datasense.orchestration.verifier_stage import run_verification_analyst_stage
from datasense.orchestration.workflow_models import (
    MAX_WORKFLOW_TOOL_FAILURES,
    MultiAgentExecutionMetrics,
    MultiAgentStageName,
    MultiAgentWorkflowConfig,
    MultiAgentWorkflowState,
    MultiAgentWorkflowStatus,
    StageExecutionSummary,
    revalidate_multi_agent_workflow_config,
    revalidate_multi_agent_workflow_state,
)
from datasense.tools.context import AnalyticalToolContext
from datasense.tools.exceptions import ToolConfigurationError, ToolSessionError

_MULTI_AGENT_FLOW_LOCK = threading.Lock()
_MULTI_AGENT_FLOW_CLASS: type[Any] | None = None

_ALLOWED_WORKFLOW_FAILURE_REASONS: frozenset[str] = frozenset(
    {
        # Input / configuration / lifecycle
        "invalid_session_type",
        "session_closed",
        "active_context_already_bound",
        "invalid_raise_on_failure_type",
        "invalid_llm_config_type",
        "invalid_workflow_config",
        "invalid_planner_config",
        "invalid_analyst_config",
        "invalid_verifier_config",
        "invalid_reporter_config",
        "invalid_provider_budget",
        "invalid_question",
        "invalid_round_number",
        "missing_api_key",
        "dataset_context_payload_exceeded",
        "verification_input_payload_exceeded",
        "report_input_payload_exceeded",
        # State machine / duplicate-stage / Flow integrity
        "invalid_initial_state",
        "invalid_state_transition",
        "invalid_terminal_state",
        "inconsistent_terminal_result",
        "corrupt_workflow_state",
        "duplicate_stage_execution",
        "duplicate_reporting_execution",
        "duplicate_finalization_execution",
        "unresolved_admitted_reanalysis",
        "reanalysis_admission_inconsistency",
        "max_reanalysis_rounds_violated",
        "invalid_planner_non_answer_status",
        "workflow_deadline_exceeded",
        # Budget / reservations / context overflow
        "provider_request_budget_exceeded",
        "stage_provider_budget_exceeded",
        "downstream_reservation_protected",
        "stage_budget_released",
        "provider_context_overflow",
        "outstanding_provider_requests",
        # Native / tool / stage integrity
        "native_tool_calling_downgraded",
        "native_function_calling_required",
        "unauthorized_planner_tools",
        "unauthorized_verifier_tools",
        "unauthorized_verifier_tool_execution",
        "unauthorized_reporter_tools",
        "unauthorized_reporter_tool_execution",
        "invalid_llm_type",
        "streaming_llm_not_supported",
        "double_budget_wrapper_rejected",
        # Planning / verification / reporting validation
        "invalid_validated_plan",
        "corrupt_validated_plan",
        "plan_dataset_mismatch",
        "non_executable_plan",
        "invalid_plan",
        "invalid_plan_steps",
        "invalid_plan_step_limit",
        "unknown_column",
        "unknown_required_column",
        "unknown_filter_column",
        "invalid_operation_columns",
        "operation_disabled",
        "plan_dependency_cycle",
        "unknown_dependency",
        "corrupt_evidence_record",
        "evidence_dataset_mismatch",
        "corrupt_analyst_handoff",
        "handoff_question_mismatch",
        "invalid_verification_handoff",
        "corrupt_verification_result",
        "invalid_finding_reference",
        "cannot_accept_without_verified_findings",
        "unknown_target_step_id",
        "reanalysis_step_limit_exceeded",
        "invalid_reanalysis_plan",
        "mandatory_limitations_capacity_exceeded",
        "corrupt_reporting_handoff",
        "missing_mandatory_limitations",
        "invalid_chart_spec",
        "invalid_chart_axis_type",
        "invalid_chart_ordering",
        "invalid_chart_evidence",
        "truncated_chart_evidence",
        "chart_limit_exceeded",
        "chart_non_finite_value",
        "chart_all_null_values",
        "chart_duplicate_categories",
        "chart_too_many_points",
        "chart_too_many_series",
        "invalid_non_answer_handoff",
        # Structured output & provider / runtime errors
        "missing_crew_output",
        "missing_structured_output",
        "unexpected_output_type",
        "unexpected_output_fields",
        "invalid_structured_output",
        "authentication_failed",
        "rate_limited",
        "provider_timeout",
        "provider_error",
        "crewai_flow_import_failed",
        "crewai_planner_import_failed",
        "crewai_analyst_import_failed",
        "crewai_verifier_import_failed",
        "crewai_reporter_import_failed",
        "execution_failed",
        "unexpected_internal_error",
    }
)


def _iter_error_chain(error: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _sanitize_workflow_error(
    exc: OrchestrationError | LLMError,
) -> tuple[OrchestrationError | LLMError, FlowFailureInfo]:
    """Re-wrap any orchestration/LLM error into a strictly sanitized controlled exception."""
    raw_details = getattr(exc, "details", None)
    details_dict = raw_details if isinstance(raw_details, dict) else {}

    raw_reason = details_dict.get("reason")
    reason: str | None = (
        raw_reason
        if isinstance(raw_reason, str) and raw_reason in _ALLOWED_WORKFLOW_FAILURE_REASONS
        else None
    )

    raw_http_status = details_dict.get("http_status")
    http_status: int | None = (
        raw_http_status
        if isinstance(raw_http_status, int)
        and not isinstance(raw_http_status, bool)
        and 100 <= raw_http_status <= 599
        else None
    )

    sanitized_details: dict[str, Any] = {}
    if reason is not None:
        sanitized_details["reason"] = reason
    if http_status is not None:
        sanitized_details["http_status"] = http_status
    for numeric_key in (
        "max_provider_requests",
        "stage_max_requests",
        "downstream_reserved_requests",
    ):
        val = details_dict.get(numeric_key)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            sanitized_details[numeric_key] = val

    # Order from most specific to most general!
    canonical_map: tuple[tuple[type[BaseException], type[Any], str, str], ...] = (
        (
            OrchestrationBudgetExceededError,
            OrchestrationBudgetExceededError,
            "ORCHESTRATION_BUDGET_EXCEEDED_ERROR",
            "Provider request budget or stage reservation denied execution.",
        ),
        (
            LLMProviderBudgetExceededError,
            OrchestrationBudgetExceededError,
            "ORCHESTRATION_BUDGET_EXCEEDED_ERROR",
            "Provider request budget or stage reservation denied execution.",
        ),
        (
            OrchestrationContextOverflowError,
            OrchestrationContextOverflowError,
            "ORCHESTRATION_CONTEXT_OVERFLOW_ERROR",
            "Prompt size exceeded model context capacity (fail-fast policy).",
        ),
        (
            LLMContextOverflowError,
            OrchestrationContextOverflowError,
            "ORCHESTRATION_CONTEXT_OVERFLOW_ERROR",
            "Prompt size exceeded model context capacity (fail-fast policy).",
        ),
        (
            OrchestrationAuthenticationError,
            OrchestrationAuthenticationError,
            "ORCHESTRATION_AUTHENTICATION_ERROR",
            "LLM provider rejected authentication credentials.",
        ),
        (
            OrchestrationRateLimitError,
            OrchestrationRateLimitError,
            "ORCHESTRATION_RATE_LIMIT_ERROR",
            "LLM provider rate limit exceeded during multi-agent workflow.",
        ),
        (
            OrchestrationTimeoutError,
            OrchestrationTimeoutError,
            "ORCHESTRATION_TIMEOUT_ERROR",
            "Multi-agent workflow exceeded configured provider or cooperative time limit.",
        ),
        (
            LLMTimeoutError,
            OrchestrationTimeoutError,
            "ORCHESTRATION_TIMEOUT_ERROR",
            "LLM provider request timed out during multi-agent workflow.",
        ),
        (
            OrchestrationPlanningError,
            OrchestrationPlanningError,
            "ORCHESTRATION_PLANNING_ERROR",
            "Candidate investigation plan failed deterministic validation.",
        ),
        (
            OrchestrationVerificationError,
            OrchestrationVerificationError,
            "ORCHESTRATION_VERIFICATION_ERROR",
            (
                "Candidate findings, verification assessment, or report failed "
                "deterministic validation."
            ),
        ),
        (
            OrchestrationOutputError,
            OrchestrationOutputError,
            "ORCHESTRATION_OUTPUT_ERROR",
            "Agent stage returned missing or malformed structured output.",
        ),
        (
            OrchestrationIntegrityError,
            OrchestrationIntegrityError,
            "ORCHESTRATION_INTEGRITY_ERROR",
            "Multi-agent execution or evidence integrity invariant was violated.",
        ),
        (
            OrchestrationStateError,
            OrchestrationStateError,
            "ORCHESTRATION_STATE_ERROR",
            "Multi-agent workflow state machine or lifecycle invariant was violated.",
        ),
        (
            OrchestrationInputError,
            OrchestrationInputError,
            "ORCHESTRATION_INPUT_ERROR",
            "Multi-agent workflow input or configuration is invalid.",
        ),
        (
            LLMConfigurationError,
            OrchestrationInputError,
            "ORCHESTRATION_INPUT_ERROR",
            "LLM configuration or credentials are invalid for multi-agent workflow.",
        ),
        (
            LLMInitializationError,
            OrchestrationExecutionError,
            "ORCHESTRATION_EXECUTION_ERROR",
            "Failed to initialize budgeted native Gemini LLM.",
        ),
        (
            OrchestrationProviderError,
            OrchestrationProviderError,
            "ORCHESTRATION_PROVIDER_ERROR",
            "LLM provider returned an execution error during multi-agent workflow.",
        ),
        (
            LLMProviderError,
            OrchestrationProviderError,
            "ORCHESTRATION_PROVIDER_ERROR",
            "LLM provider returned an execution error during multi-agent workflow.",
        ),
        (
            OrchestrationExecutionError,
            OrchestrationExecutionError,
            "ORCHESTRATION_EXECUTION_ERROR",
            "Multi-agent workflow execution failed.",
        ),
    )

    matched_cls: type[Any] = OrchestrationExecutionError
    canonical_code = "ORCHESTRATION_EXECUTION_ERROR"
    canonical_message = "Multi-agent workflow execution failed."
    for check_cls, out_cls, code, msg in canonical_map:
        if isinstance(exc, check_cls):
            matched_cls = out_cls
            canonical_code = code
            canonical_message = msg
            break

    if reason is None:
        default_reason_by_cls: dict[type[Any], str] = {
            OrchestrationBudgetExceededError: "provider_request_budget_exceeded",
            OrchestrationContextOverflowError: "provider_context_overflow",
            OrchestrationAuthenticationError: "authentication_failed",
            OrchestrationRateLimitError: "rate_limited",
            OrchestrationTimeoutError: "provider_timeout",
            OrchestrationPlanningError: "invalid_plan",
            OrchestrationVerificationError: "invalid_structured_output",
            OrchestrationOutputError: "invalid_structured_output",
            OrchestrationIntegrityError: "unexpected_internal_error",
            OrchestrationStateError: "invalid_state_transition",
            OrchestrationInputError: "invalid_workflow_config",
            OrchestrationProviderError: "provider_error",
            OrchestrationExecutionError: "execution_failed",
        }
        reason = default_reason_by_cls.get(matched_cls, "execution_failed")
        sanitized_details["reason"] = reason

    sanitized_exc = matched_cls(canonical_message, details=sanitized_details)
    sanitized_exc.__cause__ = None
    sanitized_exc.__context__ = None

    failure_info = FlowFailureInfo(
        error_code=canonical_code,
        error_type=matched_cls.__name__,
        message=canonical_message,
        reason=reason,
        http_status=http_status,
    )
    return sanitized_exc, failure_info


def _classify_workflow_exception(
    exc: Exception,
) -> tuple[OrchestrationError | LLMError, FlowFailureInfo]:
    """Map any exception raised during workflow execution to a sanitized controlled error."""
    for item in _iter_error_chain(exc):
        if isinstance(item, LLMProviderBudgetExceededError):
            return _sanitize_workflow_error(item)
        if isinstance(item, LLMContextOverflowError):
            return _sanitize_workflow_error(item)
        if isinstance(item, (OrchestrationError, LLMError)):
            return _sanitize_workflow_error(item)
        if isinstance(item, ToolSessionError):
            return _sanitize_workflow_error(
                OrchestrationStateError(
                    "AnalyticalToolContext or bound session became unavailable.",
                    details={"reason": "session_closed"},
                )
            )
        if isinstance(item, ToolConfigurationError):
            return _sanitize_workflow_error(
                OrchestrationInputError(
                    "Analytical tool configuration is invalid.",
                    details={"reason": "invalid_workflow_config"},
                )
            )

    exc_cls, _smoke_msg, details = _classify_execution_error(exc)
    mapped = exc_cls("Multi-agent workflow execution failed.", details=details)
    return _sanitize_workflow_error(mapped)


def _stage_summary_from_budget(
    *,
    stage: MultiAgentStageName,
    round_number: int,
    status: str,
    elapsed_ms: float,
    stage_counters: StageProviderBudgetCounters | None = None,
    tool_calls_admitted: int = 0,
    tool_calls_succeeded: int = 0,
    tool_calls_failed: int = 0,
    tool_calls_interrupted: int = 0,
    evidence_created_count: int = 0,
    accepted_finding_count: int = 0,
    rejected_claim_count: int = 0,
    reanalysis_admission_status: ReAnalysisAdmissionStatus | None = None,
    reanalysis_denial_reasons: tuple[str, ...] = (),
    failure_reason: str | None = None,
) -> StageExecutionSummary:
    """Build a bounded `StageExecutionSummary` from authoritative stage counters and deltas."""
    return StageExecutionSummary(
        stage=stage,
        round_number=round_number,
        status=status,  # type: ignore[arg-type]
        elapsed_ms=round(max(0.0, elapsed_ms), 3),
        provider_allowance=stage_counters.effective_allowance if stage_counters else 0,
        downstream_reserved_requests=(
            stage_counters.downstream_reserved_requests if stage_counters else 0
        ),
        provider_requests_attempted=stage_counters.attempted_requests if stage_counters else 0,
        provider_requests_succeeded=stage_counters.succeeded_requests if stage_counters else 0,
        provider_requests_failed=stage_counters.failed_requests if stage_counters else 0,
        provider_requests_interrupted=stage_counters.interrupted_requests if stage_counters else 0,
        provider_requests_in_flight=stage_counters.in_flight_requests if stage_counters else 0,
        provider_requests_blocked=stage_counters.blocked_requests if stage_counters else 0,
        context_overflow_failures=(
            stage_counters.context_overflow_failures if stage_counters else 0
        ),
        tool_calls_admitted=tool_calls_admitted,
        tool_calls_succeeded=tool_calls_succeeded,
        tool_calls_failed=tool_calls_failed,
        tool_calls_interrupted=tool_calls_interrupted,
        evidence_created_count=evidence_created_count,
        accepted_finding_count=accepted_finding_count,
        rejected_claim_count=rejected_claim_count,
        reanalysis_admission_status=reanalysis_admission_status,
        reanalysis_denial_reasons=reanalysis_denial_reasons,
        failure_reason=failure_reason,
    )


def compute_stage_provider_allocation(
    global_budget: ProviderRequestBudget,
    *,
    stage: MultiAgentStageName,
    config: MultiAgentWorkflowConfig,
    zero_sdk_deterministic_reporter: bool = False,
) -> tuple[int, int, int]:
    """Deterministically compute `(stage_ceiling, downstream_reserve, effective_allowance)`.

    Pure inspection helper (does NOT reserve or mutate `global_budget`).
    Returns:
    - `stage_ceiling`: configured advisory ceiling for the stage (`0` for zero-SDK reporter).
    - `downstream_reserve`: mandatory downstream capacity protected while this stage runs.
    - `effective_allowance`: `min(stage_ceiling, max(0, global_remaining - downstream_reserve))`.
    """
    global_remaining = global_budget.global_remaining_requests
    if stage is MultiAgentStageName.PLANNER:
        ceiling = config.planner_max_provider_requests
        reserve = 0
    elif stage is MultiAgentStageName.ANALYST_ROUND_1:
        ceiling = config.analyst_round1_max_provider_requests
        reserve = config.min_verifier_round1_reserve + config.min_reporter_reserve
    elif stage is MultiAgentStageName.VERIFIER_ROUND_1:
        ceiling = config.verifier_round1_max_provider_requests
        reserve = config.min_reporter_reserve
    elif stage is MultiAgentStageName.ANALYST_ROUND_2:
        ceiling = config.analyst_round2_max_provider_requests
        reserve = config.min_verifier_round2_reserve + config.min_reporter_reserve
    elif stage is MultiAgentStageName.VERIFIER_ROUND_2:
        ceiling = config.verifier_round2_max_provider_requests
        reserve = config.min_reporter_reserve
    elif stage is MultiAgentStageName.REPORTER:
        ceiling = 0 if zero_sdk_deterministic_reporter else config.reporter_max_provider_requests
        reserve = 0
    else:
        ceiling = 0
        reserve = 0
    usable = max(0, global_remaining - reserve)
    effective = min(ceiling, usable)
    return ceiling, reserve, effective


def _get_multi_agent_flow_class() -> type[Any]:
    """Lazily import CrewAI `Flow`, `start`, `listen`, `router` and build Flow class once."""
    global _MULTI_AGENT_FLOW_CLASS
    if _MULTI_AGENT_FLOW_CLASS is not None:
        return _MULTI_AGENT_FLOW_CLASS

    with _MULTI_AGENT_FLOW_LOCK:
        if _MULTI_AGENT_FLOW_CLASS is not None:
            return _MULTI_AGENT_FLOW_CLASS

        import_err_type: str | None = None
        Flow_cls: Any = None
        start_dec: Any = None
        listen_dec: Any = None
        router_dec: Any = None
        PrivateAttr_fn: Any = None
        try:
            from crewai.flow import Flow as _Flow
            from crewai.flow import listen as _listen
            from crewai.flow import router as _router
            from crewai.flow import start as _start
            from pydantic import PrivateAttr as _PrivateAttr

            Flow_cls = _Flow
            start_dec = _start
            listen_dec = _listen
            router_dec = _router
            PrivateAttr_fn = _PrivateAttr
        except Exception as exc:
            import_err_type = type(exc).__name__

        if import_err_type is not None or Flow_cls is None:
            raise OrchestrationExecutionError(
                "Failed to import CrewAI Flow primitives for multi-agent workflow.",
                details={
                    "reason": "crewai_flow_import_failed",
                    "error_type": import_err_type or "ImportError",
                },
            )

        class MultiAgentInvestigationFlow(Flow_cls[MultiAgentWorkflowState]):  # type: ignore[misc]
            """Acyclic, application-controlled CrewAI Flow coordinating all four Phase 3 agents.

            Strictly avoids cyclic `or_()` listener rearming; enforces application-owned
            `_executed_nodes` and status preconditions on every node so unexpected duplicate
            events fail closed.
            """

            _skip_auto_memory: ClassVar[bool] = True

            _question_input: InvestigationQuestionInput | None = PrivateAttr_fn(default=None)
            _config: MultiAgentWorkflowConfig | None = PrivateAttr_fn(default=None)
            _llm_config: LLMConfig | None = PrivateAttr_fn(default=None)
            _storage_dir: str | Path | None = PrivateAttr_fn(default=None)
            _provider_budget: ProviderRequestBudget | None = PrivateAttr_fn(default=None)
            _tool_context: AnalyticalToolContext | None = PrivateAttr_fn(default=None)
            _dataset_context: BoundedDatasetContext | None = PrivateAttr_fn(default=None)
            _validated_plan: ValidatedInvestigationPlan | None = PrivateAttr_fn(default=None)
            _reanalysis_plan: ValidatedInvestigationPlan | None = PrivateAttr_fn(default=None)
            _round1_analyst_result: DataAnalystStageResult | None = PrivateAttr_fn(default=None)
            _round2_analyst_result: DataAnalystStageResult | None = PrivateAttr_fn(default=None)
            _final_verification_result: VerificationAnalystStageResult | None = PrivateAttr_fn(
                default=None
            )
            _tool_failures: list[SanitizedToolFailureSummary] = PrivateAttr_fn(default_factory=list)
            _stage_summaries: list[StageExecutionSummary] = PrivateAttr_fn(default_factory=list)
            _native_verified: bool = PrivateAttr_fn(default=False)
            _workflow_started_monotonic: float = PrivateAttr_fn(default=0.0)
            _claim_lock: threading.Lock = PrivateAttr_fn(default_factory=threading.Lock)
            _executed_nodes: set[str] = PrivateAttr_fn(default_factory=set)
            _reporting_executed: bool = PrivateAttr_fn(default=False)
            _finalization_executed: bool = PrivateAttr_fn(default=False)
            _terminal_error: OrchestrationError | LLMError | None = PrivateAttr_fn(default=None)

            def _claim_node_once(self, node_name: str) -> None:
                duplicate = False
                with self._claim_lock:
                    if node_name in self._executed_nodes:
                        duplicate = True
                    else:
                        self._executed_nodes.add(node_name)
                if duplicate:
                    raise OrchestrationStateError(
                        f"Duplicate execution of workflow node '{node_name}' rejected.",
                        details={"reason": "duplicate_stage_execution"},
                    )

            def _claim_reporting_once(self) -> None:
                duplicate = False
                with self._claim_lock:
                    if self._reporting_executed:
                        duplicate = True
                    else:
                        self._reporting_executed = True
                if duplicate:
                    raise OrchestrationStateError(
                        "Duplicate Report Generator execution rejected.",
                        details={"reason": "duplicate_reporting_execution"},
                    )

            def _claim_finalization_once(self) -> None:
                duplicate = False
                with self._claim_lock:
                    if self._finalization_executed:
                        duplicate = True
                    else:
                        self._finalization_executed = True
                if duplicate:
                    raise OrchestrationStateError(
                        "Duplicate workflow finalization rejected.",
                        details={"reason": "duplicate_finalization_execution"},
                    )

            def _claim_reporting_and_finalization_once(self) -> None:
                err_reason: str | None = None
                err_msg = ""
                with self._claim_lock:
                    if self._reporting_executed:
                        err_reason = "duplicate_reporting_execution"
                        err_msg = "Duplicate Report Generator execution rejected."
                    elif self._finalization_executed:
                        err_reason = "duplicate_finalization_execution"
                        err_msg = "Duplicate workflow finalization rejected."
                    else:
                        self._reporting_executed = True
                        self._finalization_executed = True
                if err_reason is not None:
                    raise OrchestrationStateError(err_msg, details={"reason": err_reason})

            def _claim_node_and_finalization_once(self, node_name: str) -> None:
                err_reason: str | None = None
                err_msg = ""
                with self._claim_lock:
                    if node_name in self._executed_nodes:
                        err_reason = "duplicate_stage_execution"
                        err_msg = f"Duplicate execution of workflow node '{node_name}' rejected."
                    elif self._finalization_executed:
                        err_reason = "duplicate_finalization_execution"
                        err_msg = "Duplicate workflow finalization rejected."
                    else:
                        self._executed_nodes.add(node_name)
                        self._finalization_executed = True
                if err_reason is not None:
                    raise OrchestrationStateError(err_msg, details={"reason": err_reason})

            def _check_cooperative_deadline(self) -> None:
                cfg = self._config
                if cfg is None or cfg.cooperative_workflow_deadline_seconds is None:
                    return
                elapsed = time.monotonic() - self._workflow_started_monotonic
                if elapsed > cfg.cooperative_workflow_deadline_seconds:
                    raise OrchestrationTimeoutError(
                        "Multi-agent workflow exceeded cooperative wall-clock deadline.",
                        details={"reason": "workflow_deadline_exceeded"},
                    )

            def _require_settled_global_budget(self) -> ProviderRequestBudget:
                budget = self._provider_budget
                if type(budget) is not ProviderRequestBudget:
                    raise OrchestrationIntegrityError(
                        "Authoritative global ProviderRequestBudget is missing or invalid.",
                        details={"reason": "invalid_provider_budget"},
                    )
                if budget.get_counters().in_flight_requests != 0:
                    raise OrchestrationIntegrityError(
                        "Global provider budget has unsettled in-flight requests at boundary.",
                        details={"reason": "outstanding_provider_requests"},
                    )
                return budget

            def _build_metrics(
                self,
                *,
                retained_report_evidence_count: int,
                rounds_analyzed: int,
                reanalysis_rounds_executed: int,
            ) -> MultiAgentExecutionMetrics | None:
                budget = self._provider_budget
                tool_ctx = self._tool_context
                if budget is None or tool_ctx is None:
                    return None
                pc = budget.get_counters()
                tc = tool_ctx.get_counters()
                by_tool = tuple(
                    sorted(
                        (tool_name, count)
                        for tool_name, count in tc.admitted_attempts_by_tool.items()
                        if count > 0
                    )
                )
                total_elapsed_ms = round(
                    max(0.0, (time.monotonic() - self._workflow_started_monotonic) * 1000.0),
                    3,
                )
                return MultiAgentExecutionMetrics(
                    provider_counters=pc,
                    tool_calls_admitted=tc.admitted_attempts,
                    tool_calls_succeeded=tc.successful_responses,
                    tool_calls_failed=tc.failed_admitted_attempts,
                    tool_calls_interrupted=tc.interrupted_admitted_attempts,
                    tool_calls_by_tool=by_tool,
                    evidence_record_count=tc.evidence_record_count,
                    retained_report_evidence_count=retained_report_evidence_count,
                    recoverable_tool_failures=len(self._tool_failures),
                    rounds_analyzed=rounds_analyzed,
                    reanalysis_rounds_executed=reanalysis_rounds_executed,
                    native_tool_calling_verified=self._native_verified,
                    tool_context_elapsed_seconds=round(max(0.0, tc.elapsed_seconds), 3),
                    total_elapsed_ms=total_elapsed_ms,
                    stage_summaries=tuple(self._stage_summaries),
                )

            def _record_failure_and_transition(
                self,
                controlled_exc: OrchestrationError | LLMError,
                failure_info: FlowFailureInfo,
            ) -> None:
                self._terminal_error = controlled_exc
                # Independently revalidate current state — NEVER silently repair corrupted state!
                current = revalidate_multi_agent_workflow_state(self._state)
                if current.status in (
                    MultiAgentWorkflowStatus.COMPLETED,
                    MultiAgentWorkflowStatus.FAILED,
                ):
                    return
                rounds_done = 0
                if self._round2_analyst_result is not None:
                    rounds_done = 2
                elif self._round1_analyst_result is not None:
                    rounds_done = 1
                reanalysis_done = 1 if self._round2_analyst_result is not None else 0
                metrics: MultiAgentExecutionMetrics | None = None
                try:
                    metrics = self._build_metrics(
                        retained_report_evidence_count=0,
                        rounds_analyzed=rounds_done,
                        reanalysis_rounds_executed=reanalysis_done,
                    )
                except ValidationError:
                    metrics = None
                self._state = current.transition_to(
                    MultiAgentWorkflowStatus.FAILED,
                    failure=failure_info,
                    report=None,
                    answer_status=None,
                    answer_completeness=None,
                    tool_failures=tuple(self._tool_failures[:MAX_WORKFLOW_TOOL_FAILURES]),
                    stage_summaries=tuple(self._stage_summaries),
                    metrics=metrics,
                )

            # -----------------------------------------------------------------
            # Node 1: Initialization (`PENDING -> PLANNING`)
            # -----------------------------------------------------------------
            @start_dec()
            def initialize_workflow(self) -> str:
                self._claim_node_once("initialize_workflow")
                started = time.monotonic()
                controlled_exc: OrchestrationError | LLMError | None = None
                failure_info: FlowFailureInfo | None = None
                try:
                    current = revalidate_multi_agent_workflow_state(self._state)
                    if current.status is not MultiAgentWorkflowStatus.PENDING:
                        raise OrchestrationStateError(
                            "Multi-agent workflow must start from PENDING state.",
                            details={"reason": "invalid_initial_state"},
                        )
                    self._check_cooperative_deadline()
                    self._require_settled_global_budget()
                    tool_ctx = self._tool_context
                    cfg = self._config
                    if tool_ctx is None or cfg is None or self._question_input is None:
                        raise OrchestrationStateError(
                            "Multi-agent workflow runtime dependencies were not initialized.",
                            details={"reason": "invalid_initial_state"},
                        )
                    dataset_context = build_bounded_dataset_context(
                        tool_ctx.get_dataset_profile(),
                        tool_ctx.get_dataset_schema(),
                        max_payload_bytes=cfg.max_context_payload_bytes,
                    )
                    if (
                        dataset_context.dataset_fingerprint != current.dataset_fingerprint
                        or dataset_context.dataset_profile_id != current.dataset_profile_id
                    ):
                        raise OrchestrationIntegrityError(
                            "Dataset context identity diverged from workflow state.",
                            details={"reason": "evidence_dataset_mismatch"},
                        )
                    self._dataset_context = dataset_context
                    elapsed_ms = (time.monotonic() - started) * 1000.0
                    self._stage_summaries.append(
                        _stage_summary_from_budget(
                            stage=MultiAgentStageName.INITIALIZE,
                            round_number=0,
                            status="completed",
                            elapsed_ms=elapsed_ms,
                        )
                    )
                    self._state = current.transition_to(
                        MultiAgentWorkflowStatus.PLANNING,
                        stage_summaries=tuple(self._stage_summaries),
                    )
                    return "initialized"
                except Exception as exc:
                    controlled_exc, failure_info = _classify_workflow_exception(exc)

                elapsed_ms = (time.monotonic() - started) * 1000.0
                self._stage_summaries.append(
                    _stage_summary_from_budget(
                        stage=MultiAgentStageName.INITIALIZE,
                        round_number=0,
                        status="failed",
                        elapsed_ms=elapsed_ms,
                        failure_reason=failure_info.reason or "execution_failed",
                    )
                )
                self._record_failure_and_transition(controlled_exc, failure_info)
                return "workflow_failed"

            # -----------------------------------------------------------------
            # Node 2: Investigation Planning (`PLANNING -> ANALYZING | COMPLETED | FAILED`)
            # -----------------------------------------------------------------
            @router_dec(initialize_workflow)
            def run_planning(self) -> str:
                self._claim_node_once("run_planning")
                current = revalidate_multi_agent_workflow_state(self._state)
                if current.status is MultiAgentWorkflowStatus.FAILED:
                    return "workflow_failed"

                started = time.monotonic()
                stage_budget: StageScopedProviderBudget | None = None
                controlled_exc: OrchestrationError | LLMError | None = None
                failure_info: FlowFailureInfo | None = None
                try:
                    if current.status is not MultiAgentWorkflowStatus.PLANNING:
                        raise OrchestrationStateError(
                            "Planner stage requires PLANNING workflow state.",
                            details={"reason": "invalid_state_transition"},
                        )
                    self._check_cooperative_deadline()
                    global_budget = self._require_settled_global_budget()
                    cfg = self._config
                    dataset_context = self._dataset_context
                    question_input = self._question_input
                    if cfg is None or dataset_context is None or question_input is None:
                        raise OrchestrationStateError(
                            "Planner stage missing initialized dataset context or config.",
                            details={"reason": "invalid_initial_state"},
                        )

                    ceiling, reserve, _ = compute_stage_provider_allocation(
                        global_budget,
                        stage=MultiAgentStageName.PLANNER,
                        config=cfg,
                    )
                    stage_budget = StageScopedProviderBudget(
                        global_budget,
                        stage_name=MultiAgentStageName.PLANNER.value,
                        stage_max_requests=ceiling,
                        downstream_reserved_requests=reserve,
                    )
                    with stage_budget:
                        planner_result = run_investigation_planner(
                            question_input,
                            dataset_context,
                            provider_budget=stage_budget,
                            llm_config=self._llm_config,
                            config=cfg.to_planner_config(),
                            storage_dir=self._storage_dir,
                        )
                    self._check_cooperative_deadline()
                    plan = planner_result.plan
                    self._validated_plan = plan
                    elapsed_ms = (time.monotonic() - started) * 1000.0
                    self._stage_summaries.append(
                        _stage_summary_from_budget(
                            stage=MultiAgentStageName.PLANNER,
                            round_number=0,
                            status="completed",
                            elapsed_ms=elapsed_ms,
                            stage_counters=stage_budget.get_stage_counters(),
                        )
                    )
                    if plan.plan_status is PlanDecision.EXECUTABLE:
                        self._state = current.transition_to(
                            MultiAgentWorkflowStatus.ANALYZING,
                            plan=plan,
                            current_round=1,
                            reanalysis_rounds_executed=0,
                            stage_summaries=tuple(self._stage_summaries),
                        )
                        return "plan_ready"
                    if plan.plan_status is PlanDecision.NEEDS_CLARIFICATION:
                        return "plan_needs_clarification"
                    if plan.plan_status is PlanDecision.UNSUPPORTED:
                        return "plan_unsupported"
                    raise OrchestrationPlanningError(
                        "Validated plan returned unrecognized decision.",
                        details={"reason": "invalid_plan"},
                    )
                except Exception as exc:
                    controlled_exc, failure_info = _classify_workflow_exception(exc)

                elapsed_ms = (time.monotonic() - started) * 1000.0
                self._stage_summaries.append(
                    _stage_summary_from_budget(
                        stage=MultiAgentStageName.PLANNER,
                        round_number=0,
                        status="failed",
                        elapsed_ms=elapsed_ms,
                        stage_counters=(
                            stage_budget.get_stage_counters() if stage_budget is not None else None
                        ),
                        failure_reason=failure_info.reason or "execution_failed",
                    )
                )
                self._record_failure_and_transition(controlled_exc, failure_info)
                return "workflow_failed"

            # -----------------------------------------------------------------
            # Node 3a/3b: Planner Non-Answer Deterministic Short-Circuit (`PLANNING -> COMPLETED`)
            # -----------------------------------------------------------------
            def _finalize_planner_non_answer(
                self,
                *,
                expected_decision: PlanDecision,
            ) -> MultiAgentWorkflowState:
                self._claim_node_and_finalization_once("finalize_planner_non_answer")
                started = time.monotonic()
                controlled_exc: OrchestrationError | LLMError | None = None
                failure_info: FlowFailureInfo | None = None
                try:
                    current = revalidate_multi_agent_workflow_state(self._state)
                    if current.status is not MultiAgentWorkflowStatus.PLANNING:
                        raise OrchestrationStateError(
                            "Planner non-answer short-circuit requires PLANNING workflow state.",
                            details={"reason": "invalid_state_transition"},
                        )
                    self._require_settled_global_budget()
                    self._check_cooperative_deadline()
                    tool_ctx = self._tool_context
                    plan = self._validated_plan
                    dataset_context = self._dataset_context
                    question_input = self._question_input
                    if (
                        tool_ctx is None
                        or plan is None
                        or dataset_context is None
                        or question_input is None
                    ):
                        raise OrchestrationStateError(
                            "Planner non-answer short-circuit missing validated plan or context.",
                            details={"reason": "invalid_state_transition"},
                        )
                    if plan.plan_status is not expected_decision:
                        raise OrchestrationStateError(
                            "Planner short-circuit branch did not match validated plan status.",
                            details={"reason": "invalid_planner_non_answer_status"},
                        )
                    tc = tool_ctx.get_counters()
                    if tc.admitted_attempts != 0 or len(tool_ctx.list_evidence_ids()) != 0:
                        raise OrchestrationIntegrityError(
                            "Planner short-circuit detected unauthorized tool admissions.",
                            details={"reason": "unauthorized_planner_tools"},
                        )
                    det_report = build_deterministic_planner_non_answer_report(
                        question_input,
                        plan,
                        dataset_context,
                    )
                    self._check_cooperative_deadline()
                    elapsed_ms = (time.monotonic() - started) * 1000.0
                    self._stage_summaries.append(
                        _stage_summary_from_budget(
                            stage=MultiAgentStageName.PLANNER_NON_ANSWER,
                            round_number=0,
                            status="completed",
                            elapsed_ms=elapsed_ms,
                        )
                    )
                    self._stage_summaries.append(
                        _stage_summary_from_budget(
                            stage=MultiAgentStageName.FINALIZE,
                            round_number=0,
                            status="completed",
                            elapsed_ms=0.0,
                        )
                    )
                    metrics = self._build_metrics(
                        retained_report_evidence_count=0,
                        rounds_analyzed=0,
                        reanalysis_rounds_executed=0,
                    )
                    self._state = current.transition_to(
                        MultiAgentWorkflowStatus.COMPLETED,
                        plan=plan,
                        report=det_report,
                        answer_status=det_report.answer_status,
                        answer_completeness=det_report.answer_completeness,
                        stage_summaries=tuple(self._stage_summaries),
                        metrics=metrics,
                    )
                    return self._state.to_snapshot()
                except Exception as exc:
                    controlled_exc, failure_info = _classify_workflow_exception(exc)

                elapsed_ms = (time.monotonic() - started) * 1000.0
                self._stage_summaries.append(
                    _stage_summary_from_budget(
                        stage=MultiAgentStageName.PLANNER_NON_ANSWER,
                        round_number=0,
                        status="failed",
                        elapsed_ms=elapsed_ms,
                        failure_reason=failure_info.reason or "execution_failed",
                    )
                )
                self._record_failure_and_transition(controlled_exc, failure_info)
                return self._state.to_snapshot()

            @listen_dec("plan_needs_clarification")
            def finalize_planner_clarification(self) -> MultiAgentWorkflowState:
                return self._finalize_planner_non_answer(
                    expected_decision=PlanDecision.NEEDS_CLARIFICATION
                )

            @listen_dec("plan_unsupported")
            def finalize_planner_unsupported(self) -> MultiAgentWorkflowState:
                return self._finalize_planner_non_answer(expected_decision=PlanDecision.UNSUPPORTED)

            # -----------------------------------------------------------------
            # Node 4: Round 1 Data Analyst (`ANALYZING -> VERIFYING`)
            # -----------------------------------------------------------------
            @listen_dec("plan_ready")
            def run_round1_analysis(self) -> str:
                self._claim_node_once("run_round1_analysis")
                started = time.monotonic()
                stage_budget: StageScopedProviderBudget | None = None
                pre_tool = (
                    self._tool_context.get_counters() if self._tool_context is not None else None
                )
                pre_ev_ids = (
                    self._tool_context.list_evidence_ids() if self._tool_context is not None else ()
                )
                controlled_exc: OrchestrationError | LLMError | None = None
                failure_info: FlowFailureInfo | None = None
                try:
                    current = revalidate_multi_agent_workflow_state(self._state)
                    if (
                        current.status is not MultiAgentWorkflowStatus.ANALYZING
                        or current.current_round != 1
                        or current.reanalysis_rounds_executed != 0
                    ):
                        raise OrchestrationStateError(
                            "Round 1 Data Analyst requires ANALYZING workflow state (round 1).",
                            details={"reason": "invalid_state_transition"},
                        )
                    self._check_cooperative_deadline()
                    global_budget = self._require_settled_global_budget()
                    cfg = self._config
                    tool_ctx = self._tool_context
                    plan = self._validated_plan
                    question_input = self._question_input
                    if cfg is None or tool_ctx is None or plan is None or question_input is None:
                        raise OrchestrationStateError(
                            "Round 1 Analyst missing initialized context or validated plan.",
                            details={"reason": "invalid_state_transition"},
                        )

                    ceiling, reserve, effective = compute_stage_provider_allocation(
                        global_budget,
                        stage=MultiAgentStageName.ANALYST_ROUND_1,
                        config=cfg,
                    )
                    stage_budget = StageScopedProviderBudget(
                        global_budget,
                        stage_name=MultiAgentStageName.ANALYST_ROUND_1.value,
                        stage_max_requests=ceiling,
                        downstream_reserved_requests=reserve,
                    )
                    with stage_budget:
                        if effective < cfg.min_analyst_round1_requests:
                            denial_reason = (
                                stage_budget.denial_reason_if_exhausted()
                                if stage_budget.remaining_requests <= 0
                                else "downstream_reservation_protected"
                            )
                            raise OrchestrationBudgetExceededError(
                                "Insufficient provider budget for Round 1 Data Analyst after "
                                "reserving mandatory downstream verification and reporting stages.",
                                details={
                                    "reason": denial_reason,
                                    "max_provider_requests": global_budget.max_provider_requests,
                                    "stage_max_requests": ceiling,
                                    "downstream_reserved_requests": reserve,
                                },
                            )
                        analyst_result = run_data_analyst_stage(
                            question_input,
                            plan,
                            tool_context=tool_ctx,
                            provider_budget=stage_budget,
                            llm_config=self._llm_config,
                            config=cfg.to_analyst_config(round_number=1),
                            storage_dir=self._storage_dir,
                        )
                    self._check_cooperative_deadline()
                    self._round1_analyst_result = analyst_result
                    self._native_verified = bool(
                        analyst_result.metrics.native_tool_calling_verified
                    )
                    for tf in analyst_result.tool_failures:
                        if len(self._tool_failures) < MAX_WORKFLOW_TOOL_FAILURES:
                            self._tool_failures.append(tf)
                    elapsed_ms = (time.monotonic() - started) * 1000.0
                    self._stage_summaries.append(
                        _stage_summary_from_budget(
                            stage=MultiAgentStageName.ANALYST_ROUND_1,
                            round_number=1,
                            status="completed",
                            elapsed_ms=elapsed_ms,
                            stage_counters=stage_budget.get_stage_counters(),
                            tool_calls_admitted=analyst_result.metrics.tool_calls_admitted_delta,
                            tool_calls_succeeded=analyst_result.metrics.tool_calls_succeeded_delta,
                            tool_calls_failed=analyst_result.metrics.tool_calls_failed_delta,
                            tool_calls_interrupted=(
                                analyst_result.metrics.tool_calls_interrupted_delta
                            ),
                            evidence_created_count=analyst_result.metrics.evidence_created_count,
                            accepted_finding_count=analyst_result.metrics.accepted_claim_count,
                            rejected_claim_count=analyst_result.metrics.rejected_claim_count,
                        )
                    )
                    self._state = current.transition_to(
                        MultiAgentWorkflowStatus.VERIFYING,
                        tool_failures=tuple(self._tool_failures),
                        stage_summaries=tuple(self._stage_summaries),
                    )
                    return "round1_analyzed"
                except Exception as exc:
                    controlled_exc, failure_info = _classify_workflow_exception(exc)

                elapsed_ms = (time.monotonic() - started) * 1000.0
                tool_ctx = self._tool_context
                t_adm = t_suc = t_fail = t_int = ev_cnt = 0
                if tool_ctx is not None and pre_tool is not None:
                    post_tool = tool_ctx.get_counters()
                    t_adm = max(0, post_tool.admitted_attempts - pre_tool.admitted_attempts)
                    t_suc = max(0, post_tool.successful_responses - pre_tool.successful_responses)
                    t_fail = max(
                        0, post_tool.failed_admitted_attempts - pre_tool.failed_admitted_attempts
                    )
                    t_int = max(
                        0,
                        post_tool.interrupted_admitted_attempts
                        - pre_tool.interrupted_admitted_attempts,
                    )
                    pre_set = set(pre_ev_ids)
                    ev_cnt = sum(1 for eid in tool_ctx.list_evidence_ids() if eid not in pre_set)
                self._stage_summaries.append(
                    _stage_summary_from_budget(
                        stage=MultiAgentStageName.ANALYST_ROUND_1,
                        round_number=1,
                        status="failed",
                        elapsed_ms=elapsed_ms,
                        stage_counters=(
                            stage_budget.get_stage_counters() if stage_budget is not None else None
                        ),
                        tool_calls_admitted=t_adm,
                        tool_calls_succeeded=t_suc,
                        tool_calls_failed=t_fail,
                        tool_calls_interrupted=t_int,
                        evidence_created_count=ev_cnt,
                        failure_reason=failure_info.reason or "execution_failed",
                    )
                )
                self._record_failure_and_transition(controlled_exc, failure_info)
                return "workflow_failed"

            # -----------------------------------------------------------------
            # Node 5: Round 1 Verification Analyst (`VERIFYING -> REANALYZING | REPORTING`)
            # -----------------------------------------------------------------
            @router_dec(run_round1_analysis)
            def run_round1_verification(self) -> str:
                self._claim_node_once("run_round1_verification")
                current = revalidate_multi_agent_workflow_state(self._state)
                if current.status is MultiAgentWorkflowStatus.FAILED:
                    return "workflow_failed"

                started = time.monotonic()
                stage_budget: StageScopedProviderBudget | None = None
                controlled_exc: OrchestrationError | LLMError | None = None
                failure_info: FlowFailureInfo | None = None
                try:
                    if (
                        current.status is not MultiAgentWorkflowStatus.VERIFYING
                        or current.current_round != 1
                        or len(current.verification_history) != 0
                    ):
                        raise OrchestrationStateError(
                            "Round 1 Verification Analyst requires VERIFYING state (round 1).",
                            details={"reason": "invalid_state_transition"},
                        )
                    self._check_cooperative_deadline()
                    global_budget = self._require_settled_global_budget()
                    cfg = self._config
                    tool_ctx = self._tool_context
                    plan = self._validated_plan
                    round1_result = self._round1_analyst_result
                    question_input = self._question_input
                    if (
                        cfg is None
                        or tool_ctx is None
                        or plan is None
                        or round1_result is None
                        or question_input is None
                    ):
                        raise OrchestrationStateError(
                            "Round 1 Verifier missing initialized Round 1 Analyst result.",
                            details={"reason": "invalid_state_transition"},
                        )

                    ceiling, reserve, _ = compute_stage_provider_allocation(
                        global_budget,
                        stage=MultiAgentStageName.VERIFIER_ROUND_1,
                        config=cfg,
                    )
                    stage_budget = StageScopedProviderBudget(
                        global_budget,
                        stage_name=MultiAgentStageName.VERIFIER_ROUND_1.value,
                        stage_max_requests=ceiling,
                        downstream_reserved_requests=reserve,
                    )
                    with stage_budget:
                        ver_result = run_verification_analyst_stage(
                            question_input,
                            plan,
                            (round1_result,),
                            tool_context=tool_ctx,
                            provider_budget=stage_budget,
                            reanalysis_plan=None,
                            llm_config=self._llm_config,
                            config=cfg.to_verifier_config(),
                            storage_dir=self._storage_dir,
                        )
                    self._check_cooperative_deadline()

                    self._final_verification_result = ver_result
                    assessment = ver_result.assessment
                    admission = assessment.admission_decision
                    elapsed_ms = (time.monotonic() - started) * 1000.0
                    self._stage_summaries.append(
                        _stage_summary_from_budget(
                            stage=MultiAgentStageName.VERIFIER_ROUND_1,
                            round_number=1,
                            status="completed",
                            elapsed_ms=elapsed_ms,
                            stage_counters=stage_budget.get_stage_counters(),
                            accepted_finding_count=len(ver_result.accepted_verified_findings),
                            reanalysis_admission_status=admission.status,
                            reanalysis_denial_reasons=admission.denial_reasons,
                        )
                    )
                    next_history = (*current.verification_history, assessment)

                    if admission.admitted is True:
                        admitted_plan = admission.admitted_plan
                        if (
                            cfg.max_reanalysis_rounds < 1
                            or current.reanalysis_rounds_executed != 0
                            or assessment.effective_decision
                            is not VerificationDecision.REQUEST_REANALYSIS
                            or admitted_plan is None
                            or global_budget.remaining_requests
                            < cfg.required_provider_requests_for_reanalysis
                        ):
                            raise OrchestrationIntegrityError(
                                "Re-analysis admission disagreed with Flow reservation policy.",
                                details={"reason": "reanalysis_admission_inconsistency"},
                            )
                        self._reanalysis_plan = admitted_plan
                        self._state = current.transition_to(
                            MultiAgentWorkflowStatus.REANALYZING,
                            reanalysis_plan=admitted_plan,
                            current_round=2,
                            reanalysis_rounds_executed=1,
                            verification_history=next_history,
                            stage_summaries=tuple(self._stage_summaries),
                        )
                        return "reanalyze_once"

                    if assessment.effective_decision is VerificationDecision.REQUEST_REANALYSIS:
                        raise OrchestrationIntegrityError(
                            "Verification assessment left REQUEST_REANALYSIS unresolved.",
                            details={"reason": "unresolved_admitted_reanalysis"},
                        )
                    self._state = current.transition_to(
                        MultiAgentWorkflowStatus.REPORTING,
                        verification_history=next_history,
                        stage_summaries=tuple(self._stage_summaries),
                    )
                    return "proceed_to_report_round1"
                except Exception as exc:
                    controlled_exc, failure_info = _classify_workflow_exception(exc)

                elapsed_ms = (time.monotonic() - started) * 1000.0
                self._stage_summaries.append(
                    _stage_summary_from_budget(
                        stage=MultiAgentStageName.VERIFIER_ROUND_1,
                        round_number=1,
                        status="failed",
                        elapsed_ms=elapsed_ms,
                        stage_counters=(
                            stage_budget.get_stage_counters() if stage_budget is not None else None
                        ),
                        failure_reason=failure_info.reason or "execution_failed",
                    )
                )
                self._record_failure_and_transition(controlled_exc, failure_info)
                return "workflow_failed"

            # -----------------------------------------------------------------
            # Node 6: Round 2 Data Analyst (`REANALYZING -> VERIFYING`)
            # -----------------------------------------------------------------
            @listen_dec("reanalyze_once")
            def run_round2_analysis(self) -> str:
                self._claim_node_once("run_round2_analysis")
                started = time.monotonic()
                stage_budget: StageScopedProviderBudget | None = None
                pre_tool = (
                    self._tool_context.get_counters() if self._tool_context is not None else None
                )
                pre_ev_ids = (
                    self._tool_context.list_evidence_ids() if self._tool_context is not None else ()
                )
                controlled_exc: OrchestrationError | LLMError | None = None
                failure_info: FlowFailureInfo | None = None
                try:
                    current = revalidate_multi_agent_workflow_state(self._state)
                    if (
                        current.status is not MultiAgentWorkflowStatus.REANALYZING
                        or current.current_round != 2
                        or current.reanalysis_rounds_executed != 1
                    ):
                        raise OrchestrationStateError(
                            "Round 2 Data Analyst requires REANALYZING workflow state (round 2).",
                            details={"reason": "invalid_state_transition"},
                        )
                    self._check_cooperative_deadline()
                    global_budget = self._require_settled_global_budget()
                    cfg = self._config
                    tool_ctx = self._tool_context
                    reanalysis_plan = self._reanalysis_plan
                    question_input = self._question_input
                    if (
                        cfg is None
                        or tool_ctx is None
                        or reanalysis_plan is None
                        or question_input is None
                    ):
                        raise OrchestrationStateError(
                            "Round 2 Analyst missing admitted re-analysis plan or context.",
                            details={"reason": "invalid_state_transition"},
                        )

                    ceiling, reserve, effective = compute_stage_provider_allocation(
                        global_budget,
                        stage=MultiAgentStageName.ANALYST_ROUND_2,
                        config=cfg,
                    )
                    stage_budget = StageScopedProviderBudget(
                        global_budget,
                        stage_name=MultiAgentStageName.ANALYST_ROUND_2.value,
                        stage_max_requests=ceiling,
                        downstream_reserved_requests=reserve,
                    )
                    with stage_budget:
                        if effective < cfg.analyst_round2_max_provider_requests:
                            raise OrchestrationIntegrityError(
                                "Admitted Round 2 lacks required provider allowance after "
                                "mandatory downstream reservations.",
                                details={"reason": "reanalysis_admission_inconsistency"},
                            )
                        analyst_result = run_data_analyst_stage(
                            question_input,
                            reanalysis_plan,
                            tool_context=tool_ctx,
                            provider_budget=stage_budget,
                            llm_config=self._llm_config,
                            config=cfg.to_analyst_config(round_number=2),
                            storage_dir=self._storage_dir,
                        )
                    self._check_cooperative_deadline()
                    self._round2_analyst_result = analyst_result
                    self._native_verified = self._native_verified and bool(
                        analyst_result.metrics.native_tool_calling_verified
                    )
                    for tf in analyst_result.tool_failures:
                        if len(self._tool_failures) < MAX_WORKFLOW_TOOL_FAILURES:
                            self._tool_failures.append(tf)
                    elapsed_ms = (time.monotonic() - started) * 1000.0
                    self._stage_summaries.append(
                        _stage_summary_from_budget(
                            stage=MultiAgentStageName.ANALYST_ROUND_2,
                            round_number=2,
                            status="completed",
                            elapsed_ms=elapsed_ms,
                            stage_counters=stage_budget.get_stage_counters(),
                            tool_calls_admitted=analyst_result.metrics.tool_calls_admitted_delta,
                            tool_calls_succeeded=analyst_result.metrics.tool_calls_succeeded_delta,
                            tool_calls_failed=analyst_result.metrics.tool_calls_failed_delta,
                            tool_calls_interrupted=(
                                analyst_result.metrics.tool_calls_interrupted_delta
                            ),
                            evidence_created_count=analyst_result.metrics.evidence_created_count,
                            accepted_finding_count=analyst_result.metrics.accepted_claim_count,
                            rejected_claim_count=analyst_result.metrics.rejected_claim_count,
                        )
                    )
                    self._state = current.transition_to(
                        MultiAgentWorkflowStatus.VERIFYING,
                        tool_failures=tuple(self._tool_failures),
                        stage_summaries=tuple(self._stage_summaries),
                    )
                    return "round2_analyzed"
                except Exception as exc:
                    controlled_exc, failure_info = _classify_workflow_exception(exc)

                elapsed_ms = (time.monotonic() - started) * 1000.0
                tool_ctx = self._tool_context
                t_adm = t_suc = t_fail = t_int = ev_cnt = 0
                if tool_ctx is not None and pre_tool is not None:
                    post_tool = tool_ctx.get_counters()
                    t_adm = max(0, post_tool.admitted_attempts - pre_tool.admitted_attempts)
                    t_suc = max(0, post_tool.successful_responses - pre_tool.successful_responses)
                    t_fail = max(
                        0, post_tool.failed_admitted_attempts - pre_tool.failed_admitted_attempts
                    )
                    t_int = max(
                        0,
                        post_tool.interrupted_admitted_attempts
                        - pre_tool.interrupted_admitted_attempts,
                    )
                    pre_set = set(pre_ev_ids)
                    ev_cnt = sum(1 for eid in tool_ctx.list_evidence_ids() if eid not in pre_set)
                self._stage_summaries.append(
                    _stage_summary_from_budget(
                        stage=MultiAgentStageName.ANALYST_ROUND_2,
                        round_number=2,
                        status="failed",
                        elapsed_ms=elapsed_ms,
                        stage_counters=(
                            stage_budget.get_stage_counters() if stage_budget is not None else None
                        ),
                        tool_calls_admitted=t_adm,
                        tool_calls_succeeded=t_suc,
                        tool_calls_failed=t_fail,
                        tool_calls_interrupted=t_int,
                        evidence_created_count=ev_cnt,
                        failure_reason=failure_info.reason or "execution_failed",
                    )
                )
                self._record_failure_and_transition(controlled_exc, failure_info)
                return "workflow_failed"

            # -----------------------------------------------------------------
            # Node 7: Round 2 Final Verification Analyst (`VERIFYING -> REPORTING`)
            # -----------------------------------------------------------------
            @router_dec(run_round2_analysis)
            def run_round2_verification(self) -> str:
                self._claim_node_once("run_round2_verification")
                current = revalidate_multi_agent_workflow_state(self._state)
                if current.status is MultiAgentWorkflowStatus.FAILED:
                    return "workflow_failed"

                started = time.monotonic()
                stage_budget: StageScopedProviderBudget | None = None
                controlled_exc: OrchestrationError | LLMError | None = None
                failure_info: FlowFailureInfo | None = None
                try:
                    if (
                        current.status is not MultiAgentWorkflowStatus.VERIFYING
                        or current.current_round != 2
                        or current.reanalysis_rounds_executed != 1
                        or len(current.verification_history) != 1
                    ):
                        raise OrchestrationStateError(
                            "Round 2 Verification Analyst requires VERIFYING state (round 2).",
                            details={"reason": "invalid_state_transition"},
                        )
                    self._check_cooperative_deadline()
                    global_budget = self._require_settled_global_budget()
                    cfg = self._config
                    tool_ctx = self._tool_context
                    plan = self._validated_plan
                    reanalysis_plan = self._reanalysis_plan
                    r1 = self._round1_analyst_result
                    r2 = self._round2_analyst_result
                    question_input = self._question_input
                    if (
                        cfg is None
                        or tool_ctx is None
                        or plan is None
                        or reanalysis_plan is None
                        or r1 is None
                        or r2 is None
                        or question_input is None
                    ):
                        raise OrchestrationStateError(
                            "Round 2 Verifier missing combined Round 1 and Round 2 results.",
                            details={"reason": "invalid_state_transition"},
                        )

                    ceiling, reserve, _ = compute_stage_provider_allocation(
                        global_budget,
                        stage=MultiAgentStageName.VERIFIER_ROUND_2,
                        config=cfg,
                    )
                    stage_budget = StageScopedProviderBudget(
                        global_budget,
                        stage_name=MultiAgentStageName.VERIFIER_ROUND_2.value,
                        stage_max_requests=ceiling,
                        downstream_reserved_requests=reserve,
                    )
                    with stage_budget:
                        ver_result = run_verification_analyst_stage(
                            question_input,
                            plan,
                            (r1, r2),
                            tool_context=tool_ctx,
                            provider_budget=stage_budget,
                            reanalysis_plan=reanalysis_plan,
                            llm_config=self._llm_config,
                            config=cfg.to_verifier_config(),
                            storage_dir=self._storage_dir,
                        )
                    self._check_cooperative_deadline()

                    assessment = ver_result.assessment
                    admission = assessment.admission_decision
                    if (
                        admission.admitted is True
                        or assessment.effective_decision is VerificationDecision.REQUEST_REANALYSIS
                    ):
                        raise OrchestrationIntegrityError(
                            "Third analytical round is strictly prohibited by workflow policy.",
                            details={"reason": "max_reanalysis_rounds_violated"},
                        )

                    self._final_verification_result = ver_result
                    elapsed_ms = (time.monotonic() - started) * 1000.0
                    self._stage_summaries.append(
                        _stage_summary_from_budget(
                            stage=MultiAgentStageName.VERIFIER_ROUND_2,
                            round_number=2,
                            status="completed",
                            elapsed_ms=elapsed_ms,
                            stage_counters=stage_budget.get_stage_counters(),
                            accepted_finding_count=len(ver_result.accepted_verified_findings),
                            reanalysis_admission_status=admission.status,
                            reanalysis_denial_reasons=admission.denial_reasons,
                        )
                    )
                    next_history = (*current.verification_history, assessment)
                    self._state = current.transition_to(
                        MultiAgentWorkflowStatus.REPORTING,
                        verification_history=next_history,
                        stage_summaries=tuple(self._stage_summaries),
                    )
                    return "proceed_to_report_round2"
                except Exception as exc:
                    controlled_exc, failure_info = _classify_workflow_exception(exc)

                elapsed_ms = (time.monotonic() - started) * 1000.0
                self._stage_summaries.append(
                    _stage_summary_from_budget(
                        stage=MultiAgentStageName.VERIFIER_ROUND_2,
                        round_number=2,
                        status="failed",
                        elapsed_ms=elapsed_ms,
                        stage_counters=(
                            stage_budget.get_stage_counters() if stage_budget is not None else None
                        ),
                        failure_reason=failure_info.reason or "execution_failed",
                    )
                )
                self._record_failure_and_transition(controlled_exc, failure_info)
                return "workflow_failed"

            # -----------------------------------------------------------------
            # Node 8a/8b: Report Generator & Finalization (`REPORTING -> COMPLETED`)
            # -----------------------------------------------------------------
            def _execute_reporting_and_finalize(
                self,
                *,
                expected_rounds: int,
            ) -> MultiAgentWorkflowState:
                self._claim_reporting_and_finalization_once()
                started = time.monotonic()
                stage_budget: StageScopedProviderBudget | None = None
                controlled_exc: OrchestrationError | LLMError | None = None
                failure_info: FlowFailureInfo | None = None
                try:
                    current = revalidate_multi_agent_workflow_state(self._state)
                    if (
                        current.status is not MultiAgentWorkflowStatus.REPORTING
                        or len(current.verification_history) != expected_rounds
                        or current.current_round != expected_rounds
                    ):
                        raise OrchestrationStateError(
                            "Report Generator stage requires REPORTING state matching round count.",
                            details={"reason": "invalid_state_transition"},
                        )
                    self._check_cooperative_deadline()
                    global_budget = self._require_settled_global_budget()
                    cfg = self._config
                    tool_ctx = self._tool_context
                    plan = self._validated_plan
                    final_ver = self._final_verification_result
                    r1 = self._round1_analyst_result
                    r2 = self._round2_analyst_result
                    question_input = self._question_input
                    if (
                        cfg is None
                        or tool_ctx is None
                        or plan is None
                        or final_ver is None
                        or r1 is None
                        or question_input is None
                    ):
                        raise OrchestrationStateError(
                            "Report Generator missing unmodified stage artifacts.",
                            details={"reason": "invalid_state_transition"},
                        )
                    if expected_rounds == 2:
                        if r2 is None or self._reanalysis_plan is None:
                            raise OrchestrationStateError(
                                "Round 2 reporting missing Round 2 analyst result or plan.",
                                details={"reason": "invalid_state_transition"},
                            )
                        analyst_results: tuple[DataAnalystStageResult, ...] = (r1, r2)
                        reanalysis_plan = self._reanalysis_plan
                    else:
                        analyst_results = (r1,)
                        reanalysis_plan = None

                    if (
                        final_ver.assessment.effective_decision
                        is VerificationDecision.REQUEST_REANALYSIS
                        or final_ver.assessment.admission_decision.admitted is True
                    ):
                        raise OrchestrationStateError(
                            "Report Generator cannot run with an unresolved admitted re-analysis.",
                            details={"reason": "unresolved_admitted_reanalysis"},
                        )

                    use_zero_sdk_deterministic = (
                        final_ver.assessment.effective_decision
                        is VerificationDecision.INSUFFICIENT_EVIDENCE
                        and len(final_ver.accepted_verified_findings) == 0
                        and cfg.use_deterministic_report_when_no_accepted_findings
                    )
                    ceiling, reserve, _ = compute_stage_provider_allocation(
                        global_budget,
                        stage=MultiAgentStageName.REPORTER,
                        config=cfg,
                        zero_sdk_deterministic_reporter=use_zero_sdk_deterministic,
                    )
                    stage_budget = StageScopedProviderBudget(
                        global_budget,
                        stage_name=MultiAgentStageName.REPORTER.value,
                        stage_max_requests=ceiling,
                        downstream_reserved_requests=reserve,
                    )
                    with stage_budget:
                        # Pass unmodified VerificationAnalystStageResult directly from Verifier.
                        # On zero-finding deterministic non-answer path, pass llm_config=None so
                        # credentials are never required or accessed.
                        reporter_result = run_report_generator_stage(
                            question_input,
                            plan,
                            analyst_results,
                            final_ver,
                            tool_context=tool_ctx,
                            provider_budget=stage_budget,
                            reanalysis_plan=reanalysis_plan,
                            llm_config=None if use_zero_sdk_deterministic else self._llm_config,
                            config=cfg.to_reporter_config(),
                            storage_dir=self._storage_dir,
                        )

                    self._require_settled_global_budget()
                    self._check_cooperative_deadline()
                    final_report: FinalAnalyticalReport = reporter_result.report
                    elapsed_ms = (time.monotonic() - started) * 1000.0
                    self._stage_summaries.append(
                        _stage_summary_from_budget(
                            stage=MultiAgentStageName.REPORTER,
                            round_number=0,
                            status="completed",
                            elapsed_ms=elapsed_ms,
                            stage_counters=stage_budget.get_stage_counters(),
                            accepted_finding_count=len(final_report.verified_findings),
                        )
                    )
                    self._stage_summaries.append(
                        _stage_summary_from_budget(
                            stage=MultiAgentStageName.FINALIZE,
                            round_number=0,
                            status="completed",
                            elapsed_ms=0.0,
                        )
                    )
                    metrics = self._build_metrics(
                        retained_report_evidence_count=len(final_report.evidence_records),
                        rounds_analyzed=expected_rounds,
                        reanalysis_rounds_executed=1 if expected_rounds == 2 else 0,
                    )
                    self._state = current.transition_to(
                        MultiAgentWorkflowStatus.COMPLETED,
                        report=final_report,
                        answer_status=final_report.answer_status,
                        answer_completeness=final_report.answer_completeness,
                        stage_summaries=tuple(self._stage_summaries),
                        metrics=metrics,
                    )
                    return self._state.to_snapshot()
                except Exception as exc:
                    controlled_exc, failure_info = _classify_workflow_exception(exc)

                elapsed_ms = (time.monotonic() - started) * 1000.0
                self._stage_summaries.append(
                    _stage_summary_from_budget(
                        stage=MultiAgentStageName.REPORTER,
                        round_number=0,
                        status="failed",
                        elapsed_ms=elapsed_ms,
                        stage_counters=(
                            stage_budget.get_stage_counters() if stage_budget is not None else None
                        ),
                        failure_reason=failure_info.reason or "execution_failed",
                    )
                )
                self._record_failure_and_transition(controlled_exc, failure_info)
                return self._state.to_snapshot()

            @listen_dec("proceed_to_report_round1")
            def run_reporting_round1(self) -> MultiAgentWorkflowState:
                return self._execute_reporting_and_finalize(expected_rounds=1)

            @listen_dec("proceed_to_report_round2")
            def run_reporting_round2(self) -> MultiAgentWorkflowState:
                return self._execute_reporting_and_finalize(expected_rounds=2)

        _MULTI_AGENT_FLOW_CLASS = MultiAgentInvestigationFlow
        return MultiAgentInvestigationFlow


def run_multi_agent_investigation(
    session: AnalyticalSession,
    question: str | InvestigationQuestionInput,
    *,
    config: MultiAgentWorkflowConfig | None = None,
    llm_config: LLMConfig | None = None,
    storage_dir: str | Path | None = None,
    raise_on_failure: bool = False,
) -> MultiAgentWorkflowState:
    """Run one bounded, application-controlled multi-agent analytical investigation (Phase 3.6).

    Ownership & Lifecycle Guarantees:
    - Caller owns `session` (`AnalyticalSession`); it is NEVER closed or replaced by this
      function on success, controlled failure, or interruption (`KeyboardInterrupt`/`SystemExit`).
    - Creates exactly ONE `AnalyticalToolContext` and ONE authoritative global
      `ProviderRequestBudget` per investigation, reusing both across all stages and rounds
      without resetting counters, elapsed time, evidence records, or duplicate-call tracking.
    - Guarantees `tool_context.release()` in a `finally:` block on EVERY exit path.
    - Returns a defensive deep-copy `MultiAgentWorkflowState` snapshot (`COMPLETED` with valid
      `FinalAnalyticalReport` and authorized cited evidence snapshots, or `FAILED` with
      sanitized `FlowFailureInfo` and zero retained evidence when `raise_on_failure=False`).
    """
    # 1. Pre-flight validation BEFORE importing CrewAI or creating AnalyticalToolContext.
    if not isinstance(session, AnalyticalSession):
        raise OrchestrationInputError(
            "session must be an open AnalyticalSession instance.",
            details={"reason": "invalid_session_type"},
        )
    if session.is_closed:
        raise OrchestrationInputError(
            "AnalyticalSession is closed.",
            details={"reason": "session_closed"},
        )
    if not isinstance(raise_on_failure, bool):
        raise OrchestrationInputError(
            "raise_on_failure must be a strict boolean.",
            details={"reason": "invalid_raise_on_failure_type"},
        )

    validated_question = revalidate_investigation_input(question)
    validated_config = revalidate_multi_agent_workflow_config(config)

    if llm_config is None:
        resolved_llm_config = LLMConfig.from_env()
    elif type(llm_config) is not LLMConfig:
        raise OrchestrationInputError(
            "llm_config must be None or a validated LLMConfig instance.",
            details={"reason": "invalid_llm_config_type"},
        )
    else:
        resolved_llm_config = llm_config

    # Fail fast on missing credentials BEFORE importing CrewAI or binding tool context.
    resolved_llm_config.require_api_key()

    # 2. Allocate single global ProviderRequestBudget and single AnalyticalToolContext.
    global_budget = ProviderRequestBudget(validated_config.provider_budget)
    tool_context: AnalyticalToolContext | None = None
    try:
        tool_context = AnalyticalToolContext(session, config=validated_config.tool_execution)
    except ToolSessionError:
        raise OrchestrationInputError(
            "Cannot bind AnalyticalToolContext to the supplied session.",
            details={"reason": "session_closed"},
        ) from None
    except ToolConfigurationError:
        raise OrchestrationInputError(
            "An active AnalyticalToolContext is already bound to this session or config invalid.",
            details={"reason": "active_context_already_bound"},
        ) from None

    # 3. Execute inside strict try/finally guaranteeing tool_context.release() on ALL exits.
    # Cooperative workflow clock starts immediately upon binding workflow-owned resources so
    # runtime initialization and dataset-context construction are included.
    workflow_started_monotonic = time.monotonic()
    try:
        initialize_crewai_runtime(storage_dir=storage_dir)
        flow_cls = _get_multi_agent_flow_class()

        initial_state = MultiAgentWorkflowState(
            question=validated_question.question,
            dataset_fingerprint=tool_context.dataset_fingerprint,
            dataset_profile_id=tool_context.dataset_profile_id,
            status=MultiAgentWorkflowStatus.PENDING,
        )
        flow = flow_cls(initial_state=initial_state, tracing=False)
        flow._question_input = validated_question
        flow._config = validated_config
        flow._llm_config = resolved_llm_config
        flow._storage_dir = storage_dir
        flow._provider_budget = global_budget
        flow._tool_context = tool_context
        flow._dataset_context = None
        flow._validated_plan = None
        flow._reanalysis_plan = None
        flow._round1_analyst_result = None
        flow._round2_analyst_result = None
        flow._final_verification_result = None
        flow._tool_failures = []
        flow._stage_summaries = []
        flow._native_verified = False
        flow._workflow_started_monotonic = workflow_started_monotonic
        flow._claim_lock = threading.Lock()
        flow._executed_nodes = set()
        flow._reporting_executed = False
        flow._finalization_executed = False
        flow._terminal_error = None

        captured_exc: OrchestrationError | LLMError | None = None
        captured_failure: FlowFailureInfo | None = None
        kickoff_result: Any = None
        try:
            # Never pass untrusted inputs dict to Flow.kickoff().
            kickoff_result = flow.kickoff()
        except Exception as exc:
            captured_exc, captured_failure = _classify_workflow_exception(exc)

        if captured_exc is not None and captured_failure is not None:
            # Never silently repair corrupted state or return a stale COMPLETED state after a
            # post-completion integrity/duplicate-execution violation!
            current_after_err = revalidate_multi_agent_workflow_state(flow.state)
            if current_after_err.status is MultiAgentWorkflowStatus.COMPLETED:
                raise captured_exc
            flow._record_failure_and_transition(captured_exc, captured_failure)
            if raise_on_failure:
                raise captured_exc
            final_failed = revalidate_multi_agent_workflow_state(flow.state)
            return final_failed.to_snapshot()

        final_state = revalidate_multi_agent_workflow_state(getattr(flow, "state", None))
        if final_state.status is MultiAgentWorkflowStatus.FAILED:
            terminal_err = getattr(flow, "_terminal_error", None)
            if isinstance(terminal_err, (OrchestrationError, LLMError)):
                sanitized_exc, _ = _sanitize_workflow_error(terminal_err)
            else:
                sanitized_exc, _ = _sanitize_workflow_error(
                    OrchestrationExecutionError(
                        "Multi-agent workflow execution failed.",
                        details={"reason": "execution_failed"},
                    )
                )
            if raise_on_failure:
                raise sanitized_exc
            return final_state.to_snapshot()

        if final_state.status is not MultiAgentWorkflowStatus.COMPLETED:
            state_exc, failure_info = _sanitize_workflow_error(
                OrchestrationStateError(
                    f"Multi-agent workflow ended in non-terminal state {final_state.status.value}.",
                    details={"reason": "invalid_terminal_state"},
                )
            )
            flow._record_failure_and_transition(state_exc, failure_info)
            if raise_on_failure:
                raise state_exc
            return revalidate_multi_agent_workflow_state(flow.state).to_snapshot()

        validated_result = revalidate_multi_agent_workflow_state(kickoff_result)
        if validated_result != final_state:
            state_exc, _ = _sanitize_workflow_error(
                OrchestrationStateError(
                    "Multi-agent workflow kickoff result diverged from validated terminal state.",
                    details={"reason": "inconsistent_terminal_result"},
                )
            )
            raise state_exc

        return final_state.to_snapshot()
    finally:
        if tool_context is not None:
            tool_context.release()


__all__ = [
    "compute_stage_provider_allocation",
    "run_multi_agent_investigation",
]
