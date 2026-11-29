"""Framework-neutral deterministic execution boundary for approved tools (Phases 2.4.2–2.4.4).

Design guarantees:
- Zero CrewAI imports.
- Dispatches strictly the six approved deterministic operations:
  `inspect_schema`, `count_rows`, `grouped_aggregation`, `filtered_descriptive_stats`,
  `pearson_correlation` (from `datasense.analytics`), and `execute_validated_sql`
  (from `datasense.validation`, preserving Phase 2.2 read-only SQL policy and precision checks).
- Does NOT expose unrestricted SQL, private `_execute_trusted_sql`, raw DuckDB connections,
  arbitrary callables, or arbitrary Python execution.
- Independently validates every argument payload before admitting execution.
- Returns sanitized `ToolExecutionResult` objects with clean error codes and fixed public
  messages; never propagates raw exception text, paths, SQL literals, or credentials, and
  never catches `KeyboardInterrupt` / `SystemExit`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from pydantic import BaseModel

from datasense.analytics.models import (
    CorrelationSummary,
    DatasetSchema,
    DescriptiveStatsSummary,
    EvidenceRecord,
)
from datasense.analytics.operations import (
    count_rows,
    filtered_descriptive_stats,
    grouped_aggregation,
    inspect_schema,
    pearson_correlation,
)
from datasense.analytics.session import AnalyticalSession
from datasense.tools.config import (
    APPROVED_ANALYTICAL_TOOLS,
    AnalyticalToolName,
    ToolExecutionConfig,
)
from datasense.tools.context import AnalyticalToolContext
from datasense.tools.exceptions import (
    ToolErrorCode,
    ToolSessionError,
    classify_analytical_exception,
    get_canonical_error_policy,
)
from datasense.tools.schemas import (
    CountRowsInput,
    ExecuteValidatedSQLInput,
    FilteredDescriptiveStatsInput,
    GroupedAggregationInput,
    InspectSchemaInput,
    PearsonCorrelationInput,
    ToolErrorResult,
    ToolExecutionResult,
    build_canonical_request_key,
    build_canonical_sql_request_key,
    validate_tool_arguments,
)
from datasense.tools.serializer import (
    serialize_correlation_result,
    serialize_count_rows_result,
    serialize_descriptive_stats_result,
    serialize_error_envelope,
    serialize_inspect_schema_result,
    serialize_tabular_evidence_result,
)
from datasense.validation import SQLValidationError, execute_validated_sql, validate_sql


def _build_error_execution_result(
    *,
    tool_label: str,
    error_code: ToolErrorCode,
    max_payload_bytes: int,
) -> ToolExecutionResult:
    message, retryable = get_canonical_error_policy(error_code)
    error = ToolErrorResult(
        tool=tool_label,
        error_code=error_code,
        message=message,
        retryable=retryable,
    )
    payload, serialized_json, serialized_bytes = serialize_error_envelope(
        error, max_payload_bytes=max_payload_bytes
    )
    return ToolExecutionResult(
        status="error",
        tool=tool_label,
        payload=payload,
        serialized_json=serialized_json,
        serialized_bytes=serialized_bytes,
        error=error,
    )


def _resolve_approved_tool_name(
    tool_name: str | AnalyticalToolName,
) -> AnalyticalToolName | None:
    if isinstance(tool_name, AnalyticalToolName):
        return tool_name if tool_name in APPROVED_ANALYTICAL_TOOLS else None
    if isinstance(tool_name, str):
        try:
            candidate = AnalyticalToolName(tool_name)
        except ValueError:
            return None
        return candidate if candidate in APPROVED_ANALYTICAL_TOOLS else None
    return None


def execute_analytical_tool(
    context: AnalyticalToolContext,
    tool_name: str | AnalyticalToolName,
    arguments: Mapping[str, Any] | BaseModel | None = None,
) -> ToolExecutionResult:
    """Execute one approved analytical operation through the deterministic core.

    Parameters are explicitly typed and validated; positional variadic arguments and arbitrary
    callables are not accepted.
    """
    if not isinstance(context, AnalyticalToolContext):
        raise ToolSessionError("context must be an AnalyticalToolContext instance.")

    max_payload_bytes = context.config.max_llm_payload_bytes
    resolved_tool = _resolve_approved_tool_name(tool_name)
    if resolved_tool is None:
        context._record_pre_admission_rejection(
            tool="unknown",
            is_unknown_tool=True,
            error_code=ToolErrorCode.UNKNOWN_TOOL,
        )
        return _build_error_execution_result(
            tool_label="unknown",
            error_code=ToolErrorCode.UNKNOWN_TOOL,
            max_payload_bytes=max_payload_bytes,
        )

    try:
        validated_input = validate_tool_arguments(resolved_tool, arguments)
        canonical_key = build_canonical_request_key(resolved_tool, validated_input)
    except Exception:
        context._record_pre_admission_rejection(
            tool=resolved_tool.value,
            is_unknown_tool=False,
            error_code=ToolErrorCode.INVALID_TOOL_INPUT,
        )
        return _build_error_execution_result(
            tool_label=resolved_tool.value,
            error_code=ToolErrorCode.INVALID_TOOL_INPUT,
            max_payload_bytes=max_payload_bytes,
        )

    canonical_key_fn: Callable[[AnalyticalSession], str] | None = None
    if isinstance(validated_input, ExecuteValidatedSQLInput):

        def _resolve_sql_canonical_key(session: AnalyticalSession) -> str:
            try:
                validated = validate_sql(
                    validated_input.sql,
                    session.schema,
                    max_result_rows=session.config.max_result_rows,
                    max_result_columns=session.config.max_result_columns,
                )
                return build_canonical_sql_request_key(canonical_sql=validated.approved_sql)
            except SQLValidationError:
                return build_canonical_sql_request_key(raw_sql=validated_input.sql)

        canonical_key_fn = _resolve_sql_canonical_key

    def _run_op(session: AnalyticalSession) -> tuple[EvidenceRecord, Any]:
        if isinstance(validated_input, InspectSchemaInput):
            schema, evidence = inspect_schema(session)
            return evidence, schema
        if isinstance(validated_input, CountRowsInput):
            filter_specs = validated_input.to_filter_specs()
            count_val, evidence = count_rows(session, filters=filter_specs)
            return evidence, (count_val, len(filter_specs) if filter_specs else 0)
        if isinstance(validated_input, GroupedAggregationInput):
            evidence = grouped_aggregation(session, **validated_input.to_engine_kwargs())
            return evidence, None
        if isinstance(validated_input, FilteredDescriptiveStatsInput):
            summary = filtered_descriptive_stats(
                session,
                column=validated_input.column,
                filters=validated_input.to_filter_specs(),
            )
            return summary.evidence, summary
        if isinstance(validated_input, PearsonCorrelationInput):
            summary = pearson_correlation(
                session,
                column_x=validated_input.column_x,
                column_y=validated_input.column_y,
                filters=validated_input.to_filter_specs(),
            )
            return summary.evidence, summary
        if isinstance(validated_input, ExecuteValidatedSQLInput):
            evidence = execute_validated_sql(session, validated_input.sql)
            return evidence, None
        raise ValueError("Unsupported validated analytical tool input.")

    def _serialize_op(
        evidence: EvidenceRecord,
        aux: Any,
        cfg: ToolExecutionConfig,
    ) -> tuple[dict[str, Any], str, int]:
        if resolved_tool is AnalyticalToolName.INSPECT_SCHEMA:
            assert isinstance(aux, DatasetSchema)
            return serialize_inspect_schema_result(aux, evidence, cfg)
        if resolved_tool is AnalyticalToolName.COUNT_ROWS:
            count_val, filter_count = aux
            return serialize_count_rows_result(
                count_val, filter_count=filter_count, evidence=evidence, config=cfg
            )
        if resolved_tool in (
            AnalyticalToolName.GROUPED_AGGREGATION,
            AnalyticalToolName.EXECUTE_VALIDATED_SQL,
        ):
            return serialize_tabular_evidence_result(resolved_tool, evidence, cfg)
        if resolved_tool is AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS:
            assert isinstance(aux, DescriptiveStatsSummary)
            return serialize_descriptive_stats_result(
                aux.model_copy(update={"evidence": evidence}), cfg
            )
        if resolved_tool is AnalyticalToolName.PEARSON_CORRELATION:
            assert isinstance(aux, CorrelationSummary)
            return serialize_correlation_result(aux.model_copy(update={"evidence": evidence}), cfg)
        raise ValueError("Unsupported analytical tool serialization path.")

    error_code: ToolErrorCode | None = None
    try:
        stored_evidence, payload, serialized_json, serialized_bytes = (
            context._run_serialized_operation(
                tool_name=resolved_tool,
                canonical_key=canonical_key,
                operation_fn=_run_op,
                serialize_fn=_serialize_op,
                canonical_key_fn=canonical_key_fn,
            )
        )
    except Exception as exc:
        error_code = classify_analytical_exception(exc)

    if error_code is not None:
        return _build_error_execution_result(
            tool_label=resolved_tool.value,
            error_code=error_code,
            max_payload_bytes=max_payload_bytes,
        )

    return ToolExecutionResult(
        status="ok",
        tool=resolved_tool.value,
        evidence_id=stored_evidence.evidence_id,
        operation_type=stored_evidence.operation_type,
        dataset_fingerprint=stored_evidence.dataset_fingerprint,
        query_fingerprint=stored_evidence.query_fingerprint,
        payload=payload,
        serialized_json=serialized_json,
        serialized_bytes=serialized_bytes,
        error=None,
    )


def run_inspect_schema(
    context: AnalyticalToolContext,
    *,
    arguments: Mapping[str, Any] | InspectSchemaInput | None = None,
) -> ToolExecutionResult:
    """Execute inspect_schema through the deterministic tool boundary."""
    return execute_analytical_tool(context, AnalyticalToolName.INSPECT_SCHEMA, arguments)


def run_count_rows(
    context: AnalyticalToolContext,
    *,
    arguments: Mapping[str, Any] | CountRowsInput | None = None,
) -> ToolExecutionResult:
    """Execute count_rows through the deterministic tool boundary."""
    return execute_analytical_tool(context, AnalyticalToolName.COUNT_ROWS, arguments)


def run_grouped_aggregation(
    context: AnalyticalToolContext,
    *,
    arguments: Mapping[str, Any] | GroupedAggregationInput,
) -> ToolExecutionResult:
    """Execute grouped_aggregation through the deterministic tool boundary."""
    return execute_analytical_tool(context, AnalyticalToolName.GROUPED_AGGREGATION, arguments)


def run_filtered_descriptive_stats(
    context: AnalyticalToolContext,
    *,
    arguments: Mapping[str, Any] | FilteredDescriptiveStatsInput,
) -> ToolExecutionResult:
    """Execute filtered_descriptive_stats through the deterministic tool boundary."""
    return execute_analytical_tool(
        context, AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS, arguments
    )


def run_pearson_correlation(
    context: AnalyticalToolContext,
    *,
    arguments: Mapping[str, Any] | PearsonCorrelationInput,
) -> ToolExecutionResult:
    """Execute pearson_correlation through the deterministic tool boundary."""
    return execute_analytical_tool(context, AnalyticalToolName.PEARSON_CORRELATION, arguments)


def run_execute_validated_sql(
    context: AnalyticalToolContext,
    *,
    arguments: Mapping[str, Any] | ExecuteValidatedSQLInput,
) -> ToolExecutionResult:
    """Execute execute_validated_sql through the deterministic tool boundary."""
    return execute_analytical_tool(context, AnalyticalToolName.EXECUTE_VALIDATED_SQL, arguments)
