"""Deterministic, framework-independent investigation plan validator (Phase 3.2).

Zero CrewAI, google-genai, or DuckDB execution:
- Importing and calling `validate_investigation_plan()` makes zero LLM calls, runs zero
  DuckDB queries, and never opens, modifies, or closes an `AnalyticalSession` or
  `AnalyticalToolContext`.
- Distinguishes structurally valid, executable plans from semantic proof that a plan will
  answer the user's question: deterministic validation checks schema alignment, approved
  operations, enabled tools, column existence and analytical type compatibility, step bounds,
  and DAG acyclicity, without attempting keyword-based pseudo-semantic intent inference.
- Never silently drops invalid steps or repairs malformed plans; fails closed with sanitized
  `OrchestrationPlanningError` (subclass of `OrchestrationOutputError`) carrying allowlisted
  reason codes and zero raw untrusted input values.
- Deterministic topological sorting policy:
  Uses Kahn's algorithm with a min-heap keyed by each step's original declaration index in
  `candidate.steps`. Whenever multiple independent steps are simultaneously ready (all their
  dependencies satisfied), they are ordered strictly in ascending declaration order.
"""

from __future__ import annotations

import heapq
from typing import Any

from datasense.analytics.models import NUMERIC_DUCKDB_TYPES
from datasense.orchestration.exceptions import (
    OrchestrationOutputError,
    OrchestrationPlanningError,
)
from datasense.orchestration.planning_models import (
    MAX_VALIDATION_NOTES,
    OPERATION_TO_ANALYTICAL_TOOL,
    BoundedColumnSummary,
    BoundedDatasetContext,
    CandidateInvestigationPlan,
    ExpectedStepOutputType,
    PlanDecision,
    PlannedOperationCategory,
    PlannerConfig,
    ValidatedInvestigationPlan,
    ValidatedPlanStep,
    revalidate_bounded_dataset_context,
    revalidate_candidate_plan,
    revalidate_planner_config,
)

PLAN_STRUCTURAL_SCOPE_NOTE = (
    "Deterministic plan validation verifies schema alignment, enabled analytical operations, "
    "column existence, DuckDB type compatibility, step bounds, and DAG acyclicity only; it "
    "does not execute queries or certify that the plan semantically answers the user question."
)

_ALLOWED_OUTPUT_TYPES_BY_OPERATION: dict[
    PlannedOperationCategory, frozenset[ExpectedStepOutputType]
] = {
    PlannedOperationCategory.INSPECT_SCHEMA: frozenset({ExpectedStepOutputType.SCHEMA}),
    PlannedOperationCategory.COUNT_ROWS: frozenset({ExpectedStepOutputType.SCALAR_VALUE}),
    PlannedOperationCategory.GROUPED_AGGREGATION: frozenset(
        {
            ExpectedStepOutputType.TABULAR_CELL,
            ExpectedStepOutputType.TOP_RANKED_CELL,
            ExpectedStepOutputType.SCALAR_VALUE,
        }
    ),
    PlannedOperationCategory.FILTERED_DESCRIPTIVE_STATS: frozenset(
        {
            ExpectedStepOutputType.DISTRIBUTION,
            ExpectedStepOutputType.SCALAR_VALUE,
        }
    ),
    PlannedOperationCategory.PEARSON_CORRELATION: frozenset(
        {
            ExpectedStepOutputType.CORRELATION,
            ExpectedStepOutputType.SCALAR_VALUE,
        }
    ),
    PlannedOperationCategory.VALIDATED_SQL_QUERY: frozenset(
        {
            ExpectedStepOutputType.SCALAR_VALUE,
            ExpectedStepOutputType.TABULAR_CELL,
            ExpectedStepOutputType.TOP_RANKED_CELL,
            ExpectedStepOutputType.DISTRIBUTION,
        }
    ),
}


def _append_unique_note(notes: list[str], note: str) -> None:
    if len(notes) >= MAX_VALIDATION_NOTES:
        return
    folded = note.casefold()
    if any(existing.casefold() == folded for existing in notes):
        return
    notes.append(note)


def _validate_step_operation_compatibility(
    *,
    step_index: int,
    step_id: str,
    operation: PlannedOperationCategory,
    expected_output_type: ExpectedStepOutputType,
    required_cols: list[BoundedColumnSummary],
    filter_cols: list[BoundedColumnSummary],
    validation_notes: list[str],
) -> None:
    """Validate operation-specific column cardinality, output type, and analytical types."""
    allowed_outputs = _ALLOWED_OUTPUT_TYPES_BY_OPERATION[operation]
    if expected_output_type not in allowed_outputs:
        raise OrchestrationPlanningError(
            "Planned step expected_output_type is incompatible with its analytical operation.",
            details={
                "reason": "incompatible_expected_output_type",
                "step_index": step_index,
            },
        )

    if operation == PlannedOperationCategory.INSPECT_SCHEMA:
        if required_cols:
            raise OrchestrationPlanningError(
                "inspect_schema steps must not specify required_columns.",
                details={
                    "reason": "invalid_operation_columns",
                    "step_index": step_index,
                },
            )
        if filter_cols:
            raise OrchestrationPlanningError(
                "inspect_schema steps must not specify filter_columns.",
                details={
                    "reason": "invalid_operation_filters",
                    "step_index": step_index,
                },
            )
        return

    if operation == PlannedOperationCategory.COUNT_ROWS:
        # Column-independent row counting (`SELECT COUNT(*)`) is represented here rather than
        # via `validated_sql_query`: `required_columns` may be empty (0..15 verified registered
        # columns) and optional `filter_columns` (0..10 verified registered columns) express
        # filtered counting.
        return

    if operation == PlannedOperationCategory.GROUPED_AGGREGATION:
        if not required_cols:
            raise OrchestrationPlanningError(
                "grouped_aggregation steps require at least one registered column.",
                details={
                    "reason": "missing_required_columns",
                    "step_index": step_index,
                },
            )
        if any(col.exceeds_float64_exact_int for col in required_cols):
            _append_unique_note(
                validation_notes,
                f"Step '{step_id}' references an integer column exceeding +/-2^53; float-cast "
                "aggregations (avg, median, stddev) are restricted while count/min/max/sum remain "
                "available.",
            )
        if any(col.fallback_applied for col in required_cols):
            _append_unique_note(
                validation_notes,
                f"Step '{step_id}' references a column materialized with VARCHAR fallback.",
            )
        return

    if operation == PlannedOperationCategory.FILTERED_DESCRIPTIVE_STATS:
        if not required_cols:
            raise OrchestrationPlanningError(
                "filtered_descriptive_stats steps require exactly one numeric registered column.",
                details={
                    "reason": "missing_required_columns",
                    "step_index": step_index,
                },
            )
        if len(required_cols) != 1:
            raise OrchestrationPlanningError(
                "filtered_descriptive_stats steps must specify exactly one target column.",
                details={
                    "reason": "invalid_operation_columns",
                    "step_index": step_index,
                },
            )
        target = required_cols[0]
        if target.duckdb_type not in NUMERIC_DUCKDB_TYPES:
            raise OrchestrationPlanningError(
                "filtered_descriptive_stats requires a numeric DuckDB column "
                "(BIGINT, HUGEINT, or DOUBLE).",
                details={
                    "reason": "incompatible_column_type",
                    "step_index": step_index,
                },
            )
        if target.exceeds_float64_exact_int:
            _append_unique_note(
                validation_notes,
                f"Step '{step_id}' targets an integer column exceeding +/-2^53; "
                "filtered_descriptive_stats will return exact counts/min/max only and withhold "
                "float-cast statistics (mean, median, std, quartiles).",
            )
        return

    if operation == PlannedOperationCategory.PEARSON_CORRELATION:
        if len(required_cols) < 2:
            raise OrchestrationPlanningError(
                "pearson_correlation steps require two distinct numeric registered columns.",
                details={
                    "reason": "missing_required_columns",
                    "step_index": step_index,
                },
            )
        if len(required_cols) > 2:
            raise OrchestrationPlanningError(
                "pearson_correlation steps must specify exactly two target columns.",
                details={
                    "reason": "invalid_operation_columns",
                    "step_index": step_index,
                },
            )
        for col in required_cols:
            if col.duckdb_type not in NUMERIC_DUCKDB_TYPES:
                raise OrchestrationPlanningError(
                    "pearson_correlation requires numeric DuckDB columns "
                    "(BIGINT, HUGEINT, or DOUBLE).",
                    details={
                        "reason": "incompatible_column_type",
                        "step_index": step_index,
                    },
                )
            if col.exceeds_float64_exact_int:
                raise OrchestrationPlanningError(
                    "pearson_correlation is unavailable for integer columns exceeding "
                    "IEEE-754 float64 exact integer precision (+/-2^53).",
                    details={
                        "reason": "precision_incompatible_column",
                        "step_index": step_index,
                    },
                )
        return

    if operation == PlannedOperationCategory.VALIDATED_SQL_QUERY:
        # Intentionally requires >= 1 registered column: column-independent operations such as
        # total row counting (`COUNT(*)`) or schema inspection must use the dedicated structured
        # categories (`count_rows` / `inspect_schema`) rather than escalating to validated SQL.
        if not required_cols:
            raise OrchestrationPlanningError(
                "validated_sql_query steps require at least one registered column.",
                details={
                    "reason": "missing_required_columns",
                    "step_index": step_index,
                },
            )
        if any(col.exceeds_float64_exact_int for col in required_cols):
            _append_unique_note(
                validation_notes,
                f"Step '{step_id}' references an integer column exceeding +/-2^53; downstream "
                "SQL validation enforces conservative float-cast precision restrictions.",
            )
        if any(col.fallback_applied for col in required_cols):
            _append_unique_note(
                validation_notes,
                f"Step '{step_id}' references a column materialized with VARCHAR fallback.",
            )
        return


def _compute_deterministic_topological_order(
    steps: list[ValidatedPlanStep],
) -> tuple[str, ...]:
    """Return a deterministic topological order using Kahn's algorithm.

    Tie-breaking policy:
    Independent ready steps (in-degree == 0) are popped from a min-heap keyed by their
    original declaration index (`0 .. len(steps) - 1`), ensuring stable, reproducible
    execution ordering regardless of hash randomization.
    """
    index_by_id: dict[str, int] = {step.step_id: idx for idx, step in enumerate(steps)}
    in_degree: dict[str, int] = {}
    dependents: dict[str, list[str]] = {step.step_id: [] for step in steps}

    for idx, step in enumerate(steps):
        seen_deps: set[str] = set()
        for dep_id in step.depends_on:
            if dep_id == step.step_id:
                raise OrchestrationPlanningError(
                    "Candidate plan step cannot depend on itself.",
                    details={"reason": "self_dependency", "step_index": idx},
                )
            if dep_id in seen_deps:
                raise OrchestrationPlanningError(
                    "Candidate plan step contains duplicate dependency references.",
                    details={"reason": "duplicate_dependency", "step_index": idx},
                )
            if dep_id not in index_by_id:
                raise OrchestrationPlanningError(
                    "Candidate plan step references a nonexistent dependency step.",
                    details={"reason": "unknown_dependency_step", "step_index": idx},
                )
            seen_deps.add(dep_id)
            dependents[dep_id].append(step.step_id)
        in_degree[step.step_id] = len(seen_deps)

    ready_heap: list[tuple[int, str]] = [
        (index_by_id[step.step_id], step.step_id) for step in steps if in_degree[step.step_id] == 0
    ]
    heapq.heapify(ready_heap)

    ordered: list[str] = []
    while ready_heap:
        _, current_id = heapq.heappop(ready_heap)
        ordered.append(current_id)
        for dependent_id in dependents[current_id]:
            in_degree[dependent_id] -= 1
            if in_degree[dependent_id] == 0:
                heapq.heappush(ready_heap, (index_by_id[dependent_id], dependent_id))

    if len(ordered) != len(steps):
        raise OrchestrationPlanningError(
            "Candidate investigation plan contains a cyclic dependency graph.",
            details={"reason": "dependency_cycle"},
        )
    return tuple(ordered)


def validate_investigation_plan(
    candidate: CandidateInvestigationPlan | Any,
    *,
    context: BoundedDatasetContext,
    config: PlannerConfig | None = None,
) -> ValidatedInvestigationPlan:
    """Deterministically validate a `CandidateInvestigationPlan` against dataset metadata.

    Validation boundaries:
    - Invalid/forged `context` or `config` raise sanitized `OrchestrationInputError`.
    - Invalid/forged/bypass-constructed `candidate` plans raise sanitized
      `OrchestrationPlanningError` (subclass of `OrchestrationOutputError`) without leaking
      raw untrusted values, silently dropping steps, or repairing malformed plans.
    - Valid `needs_clarification` and `unsupported` decisions are legitimate planning
      outcomes and return a `ValidatedInvestigationPlan` with zero steps.
    - Makes zero LLM calls and executes zero DuckDB/tool operations.
    """
    clean_context = revalidate_bounded_dataset_context(context)
    clean_config = revalidate_planner_config(config)

    candidate_error_reason: str | None = None
    try:
        clean_candidate = revalidate_candidate_plan(candidate)
    except OrchestrationOutputError as exc:
        raw_reason = exc.details.get("reason")
        candidate_error_reason = (
            raw_reason if isinstance(raw_reason, str) else "invalid_candidate_plan"
        )
    if candidate_error_reason is not None:
        raise OrchestrationPlanningError(
            "Candidate investigation plan failed strict structural validation.",
            details={"reason": candidate_error_reason},
        )

    validation_notes: list[str] = [PLAN_STRUCTURAL_SCOPE_NOTE]

    if clean_candidate.plan_status in (
        PlanDecision.NEEDS_CLARIFICATION,
        PlanDecision.UNSUPPORTED,
    ):
        return ValidatedInvestigationPlan(
            plan_status=clean_candidate.plan_status,
            objective=clean_candidate.objective,
            steps=(),
            execution_order=(),
            limitations=tuple(clean_candidate.limitations),
            clarification_request=clean_candidate.clarification_request,
            unsupported_reason=clean_candidate.unsupported_reason,
            dataset_fingerprint=clean_context.dataset_fingerprint,
            dataset_profile_id=clean_context.dataset_profile_id,
            enabled_tools=clean_config.enabled_tools,
            validation_notes=tuple(validation_notes),
        )

    # Executable plan validation.
    if len(clean_candidate.steps) > clean_config.max_plan_steps:
        raise OrchestrationPlanningError(
            "Candidate investigation plan exceeds configured maximum step count.",
            details={
                "reason": "plan_step_limit_exceeded",
                "max_plan_steps": clean_config.max_plan_steps,
            },
        )

    registered_by_name: dict[str, BoundedColumnSummary] = {
        col.name: col for col in clean_context.columns
    }
    enabled_tool_set = set(clean_config.enabled_tools)

    seen_step_ids: set[str] = set()
    validated_steps: list[ValidatedPlanStep] = []

    for idx, step in enumerate(clean_candidate.steps):
        if step.step_id in seen_step_ids:
            raise OrchestrationPlanningError(
                "Candidate investigation plan contains duplicate step identifiers.",
                details={"reason": "duplicate_step_id", "step_index": idx},
            )
        seen_step_ids.add(step.step_id)

        tool_name = OPERATION_TO_ANALYTICAL_TOOL.get(step.operation)
        if tool_name is None:
            raise OrchestrationPlanningError(
                "Candidate plan step specifies an unsupported analytical operation.",
                details={"reason": "unknown_operation", "step_index": idx},
            )
        if tool_name not in enabled_tool_set:
            raise OrchestrationPlanningError(
                "Candidate plan step requires an analytical tool disabled by configuration.",
                details={"reason": "operation_disabled", "step_index": idx},
            )

        required_col_objs: list[BoundedColumnSummary] = []
        for col_name in step.required_columns:
            reg_col = registered_by_name.get(col_name)
            if reg_col is None:
                raise OrchestrationPlanningError(
                    "Candidate plan step references an unknown required column.",
                    details={"reason": "unknown_required_column", "step_index": idx},
                )
            required_col_objs.append(reg_col)

        filter_col_objs: list[BoundedColumnSummary] = []
        for col_name in step.filter_columns:
            reg_col = registered_by_name.get(col_name)
            if reg_col is None:
                raise OrchestrationPlanningError(
                    "Candidate plan step references an unknown filter column.",
                    details={"reason": "unknown_filter_column", "step_index": idx},
                )
            filter_col_objs.append(reg_col)

        _validate_step_operation_compatibility(
            step_index=idx,
            step_id=step.step_id,
            operation=step.operation,
            expected_output_type=step.expected_output_type,
            required_cols=required_col_objs,
            filter_cols=filter_col_objs,
            validation_notes=validation_notes,
        )

        validated_steps.append(
            ValidatedPlanStep(
                step_id=step.step_id,
                purpose=step.purpose,
                operation=step.operation,
                tool_name=tool_name,
                required_columns=tuple(step.required_columns),
                expected_output_type=step.expected_output_type,
                depends_on=tuple(step.depends_on),
                filter_columns=tuple(step.filter_columns),
                notes=step.notes,
            )
        )

    execution_order = _compute_deterministic_topological_order(validated_steps)

    return ValidatedInvestigationPlan(
        plan_status=PlanDecision.EXECUTABLE,
        objective=clean_candidate.objective,
        steps=tuple(validated_steps),
        execution_order=execution_order,
        limitations=tuple(clean_candidate.limitations),
        clarification_request=None,
        unsupported_reason=None,
        dataset_fingerprint=clean_context.dataset_fingerprint,
        dataset_profile_id=clean_context.dataset_profile_id,
        enabled_tools=clean_config.enabled_tools,
        validation_notes=tuple(validation_notes),
    )
