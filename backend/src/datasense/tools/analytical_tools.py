"""Thin, lazy CrewAI BaseTool adapters for the six approved analytical tools (Phases 2.4.3–2.4.4).

Design & Compatibility Guarantees (verified against crewai==1.15.45 & google-genai==1.65.0):
- **Zero eager CrewAI import**: Importing this module (or `datasense.tools`) does NOT import
  `crewai`, `crewai_core`, initialize runtime storage, read credentials, or initiate network
  requests. CrewAI classes are imported lazily only inside `get_analytical_tool_classes()` and
  `build_analytical_tools()` AFTER `initialize_crewai_runtime()` runs.
- **Thin delegation**: All six adapters (five structured analytical tools + `execute_validated_sql`)
  delegate validation, locking, budgets, canonical duplicate protection, SQLGlot/DuckDB execution,
  defensive-snapshot evidence retention, and bounded JSON serialization strictly to
  `datasense.tools.executors.execute_analytical_tool()`.
- **Private context binding**: All tools returned by `build_analytical_tools()` share one
  application-owned `AnalyticalToolContext` stored via Pydantic `PrivateAttr`. `PrivateAttr`
  excludes context/session references from `args_schema`, OpenAI/Gemini `FunctionDeclaration`
  schemas, `formatted_description`, and `model_dump(mode="json")`, but is NOT a security sandbox
  against malicious in-process code.
- **Native function calling enforced; ReAct text fallback blocked fail-closed**:
  - Callers should validate provider identity via `datasense.llm.validate_native_gemini_llm(llm)`
    and native capability via `validate_native_tool_calling_llm(llm)`.
  - On CrewAI `1.15.45`'s native path, `AgentExecutor` calls `available_functions[name]` which
    invokes `tool.run(**args_dict)`. On ReAct fallback (or mid-run text-tool downgrade),
    `ToolUsage._use` strips unknown arguments and invokes `structured_tool.invoke()` -> `func`.
    Overriding `to_structured_tool()` on `_AnalyticalBaseTool` binds `func` to a fail-closed
    handler returning `ToolFailure(code="NATIVE_TOOL_CALLING_REQUIRED")`, preventing silent ReAct
    execution without modifying CrewAI source or monkeypatching.
- **Strict argument validation & sanitized framework error handling**:
  - Overriding `run()` bypasses CrewAI's default `BaseTool._validate_kwargs()` (which skips empty
    schemas like `InspectSchemaInput` and echoes raw Pydantic `ValidationError` text) and routes
    raw kwargs directly to `execute_analytical_tool()`, translating `ToolErrorResult` into a
    sanitized CrewAI `ToolFailure` without leaking raw untrusted inputs or secrets.
  - Process-control exceptions (`KeyboardInterrupt`, `SystemExit`) are never caught or converted.
- **Compaction & caching controls**:
  - Every adapter sets module-level `cache_function=_disable_tool_cache` (preserving CrewAI's
    `SerializableCallable` JSON serialization) and `max_usage_count` matching the configured
    per-tool limit (which also keeps CrewAI multi-tool batches sequential).
  - Analytical `Agent` instances MUST set supported CrewAI `1.15.45` `use_better_compaction=False`
    and `cache=False` (provided in `ANALYTICAL_AGENT_SAFE_DEFAULTS`) to prevent CrewAI from
    spilling analytical outputs to disk or injecting `DeferredToolResultReader`.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

from pydantic import BaseModel, PrivateAttr

from datasense.llm import initialize_crewai_runtime
from datasense.tools.config import APPROVED_ANALYTICAL_TOOLS, AnalyticalToolName
from datasense.tools.context import AnalyticalToolContext
from datasense.tools.exceptions import (
    ToolConfigurationError,
    ToolErrorCode,
    ToolSessionError,
    get_canonical_error_policy,
)
from datasense.tools.executors import execute_analytical_tool
from datasense.tools.schemas import (
    CountRowsInput,
    ExecuteValidatedSQLInput,
    FilteredDescriptiveStatsInput,
    GroupedAggregationInput,
    InspectSchemaInput,
    PearsonCorrelationInput,
    ToolErrorResult,
)

NATIVE_TOOL_CALLING_REQUIRED_CODE = "NATIVE_TOOL_CALLING_REQUIRED"
_NATIVE_TOOL_CALLING_REQUIRED_MESSAGE = (
    "Analytical tools require native function calling; text tool fallback is not permitted."
)

# Ordered tuple of the five structured predefined tools (Phase 2.4.3 subset).
APPROVED_STRUCTURED_TOOL_ORDER: tuple[AnalyticalToolName, ...] = (
    AnalyticalToolName.INSPECT_SCHEMA,
    AnalyticalToolName.COUNT_ROWS,
    AnalyticalToolName.GROUPED_AGGREGATION,
    AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS,
    AnalyticalToolName.PEARSON_CORRELATION,
)

# Ordered tuple of all six approved analytical tools (Phase 2.4.4 full tool set).
APPROVED_ANALYTICAL_TOOL_ORDER: tuple[AnalyticalToolName, ...] = (
    *APPROVED_STRUCTURED_TOOL_ORDER,
    AnalyticalToolName.EXECUTE_VALIDATED_SQL,
)

# Model-facing descriptions explaining scope and constraints without exposing internals or
# suggesting unrestricted SQL, Python, filesystem, network, or causal claims.
ANALYTICAL_TOOL_DESCRIPTIONS: MappingProxyType[AnalyticalToolName, str] = MappingProxyType(
    {
        AnalyticalToolName.INSPECT_SCHEMA: (
            "Inspect the active registered dataset schema: table name, row count, column names, "
            "inferred types, DuckDB types, nullability, fallbacks, and numerical precision notes. "
            "Call this before referencing column names in other tools."
        ),
        AnalyticalToolName.COUNT_ROWS: (
            "Count exact rows in the active registered dataset matching optional typed column "
            "filters (eq, neq, gt, gte, lt, lte, is_null, is_not_null). Returns an authoritative "
            "evidence_id and bounded JSON data."
        ),
        AnalyticalToolName.GROUPED_AGGREGATION: (
            "Compute grouped aggregations (count, count_distinct, sum, avg, min, max, median, "
            "stddev) over the active registered dataset with optional filters, deterministic "
            "ordering, and row limit (1 to 200). Returned previews may be truncated by engine or "
            "preview limits; inspect result_truncated and preview_truncated flags."
        ),
        AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS: (
            "Compute deterministic descriptive statistics (filtered_row_count, non_null_count, "
            "null_count, min, max, mean, median, std, q25, q75) for one numeric column with "
            "optional filters. Float-cast statistics are withheld on integer columns exceeding "
            "IEEE-754 float64 exact integer precision (±2^53)."
        ),
        AnalyticalToolName.PEARSON_CORRELATION: (
            "Compute pairwise Pearson correlation (pearson_r) and valid complete non-null pair "
            "count between two numeric columns with optional filters. Correlation measures linear "
            "association only and does not prove causation; unavailable when fewer than 2 valid "
            "pairs, zero variance, or ±2^53 precision safeguards apply."
        ),
        AnalyticalToolName.EXECUTE_VALIDATED_SQL: (
            "Execute a single approved read-only DuckDB SELECT query over the active registered "
            "dataset table when the structured tools (inspect_schema, count_rows, "
            "grouped_aggregation, filtered_descriptive_stats, pearson_correlation) cannot "
            "express the analysis. Prefer structured tools whenever they can answer the question. "
            "Queries referencing other tables, multiple statements, writes, CTEs, joins, "
            "subqueries, set operations, window functions, casts, OFFSET, or disallowed "
            "functions are rejected; SQL policy, ±2^53 precision safeguards, row/byte limits, "
            "and truncation flags (result_truncated, preview_truncated) apply."
        ),
    }
)

# Verified supported crewai==1.15.45 Agent/Crew safety defaults for analytical tool execution.
ANALYTICAL_AGENT_SAFE_DEFAULTS: MappingProxyType[str, Any] = MappingProxyType(
    {
        "allow_delegation": False,
        "allow_code_execution": False,
        "verbose": False,
        "max_iter": 10,
        "max_retry_limit": 0,
        "cache": False,
        "reasoning": False,
        "use_better_compaction": False,
    }
)

ANALYTICAL_CREW_SAFE_DEFAULTS: MappingProxyType[str, Any] = MappingProxyType(
    {
        "tracing": False,
        "memory": False,
        "cache": False,
        "share_crew": False,
        "verbose": False,
        "planning": False,
    }
)

_TOOL_CLASSES_LOCK = threading.Lock()
_TOOL_CLASSES: dict[AnalyticalToolName, type[Any]] | None = None


def _disable_tool_cache(_args: dict[str, Any], _result: Any) -> bool:
    """Module-level SerializableCallable disabling CrewAI tool result caching."""
    return False


def validate_native_tool_calling_llm(llm: Any) -> None:
    """Verify an LLM declares native function-calling capability (strict boolean `True`).

    This checks advertised native tool-calling capability only — NOT provider identity.
    Provider identity (native CrewAI `GeminiCompletion`, excluding LiteLLM and Vertex AI) is
    enforced by `datasense.llm.build_crewai_llm()` and `datasense.llm.validate_native_gemini_llm()`
    at the LLM/orchestration boundary. Truthy non-boolean return values (e.g., `1`, `"false"`)
    are rejected.
    """
    supports_fn = getattr(llm, "supports_function_calling", None)
    if not callable(supports_fn):
        raise ToolConfigurationError(
            "Analytical agents require an LLM implementing supports_function_calling()."
        )
    try:
        raw_supported = supports_fn()
    except Exception:
        raw_supported = False
    if raw_supported is not True:
        raise ToolConfigurationError(
            "Analytical agents require native function calling; text-only/ReAct LLMs are rejected."
        )


def _validate_active_context(context: AnalyticalToolContext) -> None:
    """Validate context ownership and active state BEFORE importing or initializing CrewAI."""
    if not isinstance(context, AnalyticalToolContext):
        raise ToolSessionError("build_analytical_tools requires an AnalyticalToolContext instance.")
    if context.is_released:
        raise ToolSessionError(
            "Cannot construct analytical tools for a released AnalyticalToolContext."
        )
    if context.is_session_closed:
        raise ToolSessionError("Cannot construct analytical tools for a closed AnalyticalSession.")


def _validate_enabled_tools(
    enabled_tools: Sequence[AnalyticalToolName | str] | None,
) -> tuple[AnalyticalToolName, ...]:
    """Validate an optional application-owned tool allowlist BEFORE importing CrewAI."""
    if enabled_tools is None:
        return APPROVED_ANALYTICAL_TOOL_ORDER
    if isinstance(enabled_tools, (str, bytes)) or not isinstance(enabled_tools, Sequence):
        raise ToolConfigurationError(
            "enabled_tools must be None or a non-empty sequence of approved AnalyticalToolName "
            "values."
        )
    if len(enabled_tools) == 0:
        raise ToolConfigurationError("enabled_tools must include at least one approved tool.")

    resolved: list[AnalyticalToolName] = []
    seen: set[AnalyticalToolName] = set()
    for item in enabled_tools:
        if isinstance(item, AnalyticalToolName):
            tool_name = item
        elif isinstance(item, str):
            try:
                tool_name = AnalyticalToolName(item)
            except ValueError as exc:
                raise ToolConfigurationError(
                    "enabled_tools contains an unrecognized analytical tool name."
                ) from exc
        else:
            raise ToolConfigurationError(
                "enabled_tools entries must be AnalyticalToolName or approved tool name strings."
            )
        if tool_name not in APPROVED_ANALYTICAL_TOOLS:
            raise ToolConfigurationError(
                "enabled_tools contains a tool outside the approved allowlist."
            )
        if tool_name in seen:
            raise ToolConfigurationError(
                "enabled_tools must not contain duplicate analytical tool names."
            )
        seen.add(tool_name)
        resolved.append(tool_name)
    return tuple(resolved)


def _load_tool_classes(
    *, storage_dir: str | Path | None = None
) -> dict[AnalyticalToolName, type[Any]]:
    """Lazily initialize CrewAI runtime and build the six concrete BaseTool subclasses."""
    initialize_crewai_runtime(storage_dir=storage_dir)

    global _TOOL_CLASSES
    with _TOOL_CLASSES_LOCK:
        if _TOOL_CLASSES is not None:
            return dict(_TOOL_CLASSES)

        from crewai.tools import BaseTool
        from crewai.tools.structured_tool import CrewStructuredTool
        from crewai.tools.tool_failure import ToolFailure, ToolFailureReason

        def _map_error_to_tool_failure(error: ToolErrorResult) -> ToolFailure:
            code = error.error_code
            if code is ToolErrorCode.INVALID_TOOL_INPUT:
                reason = ToolFailureReason.INVALID_INPUT
            elif code is ToolErrorCode.UNKNOWN_TOOL:
                reason = ToolFailureReason.UNKNOWN_TOOL
            elif code in (ToolErrorCode.BUDGET_EXCEEDED, ToolErrorCode.PER_TOOL_BUDGET_EXCEEDED):
                reason = ToolFailureReason.USAGE_LIMIT
            elif code is ToolErrorCode.DUPLICATE_CALL_LIMIT:
                reason = ToolFailureReason.REPEATED_CALL
            else:
                reason = ToolFailureReason.TOOL_REPORTED
            return ToolFailure(
                message=error.message,
                reason=reason,
                code=code.value,
                retryable=error.retryable,
            )

        class _AnalyticalBaseTool(BaseTool):
            """Shared thin BaseTool base binding one application-owned AnalyticalToolContext."""

            _tool_name: ClassVar[AnalyticalToolName]
            _context: AnalyticalToolContext = PrivateAttr()

            def __init__(self, *, context: AnalyticalToolContext) -> None:
                _validate_active_context(context)
                tool_name = self._tool_name
                counters = context.get_counters()
                per_tool_limit = context.config.per_tool_limits.limit_for(tool_name)
                super().__init__(
                    cache_function=_disable_tool_cache,
                    max_usage_count=per_tool_limit,
                    current_usage_count=counters.admitted_attempts_by_tool[tool_name.value],
                    result_as_answer=False,
                )
                self._context = context

            def _sync_usage_count(self) -> None:
                # Acquire context lock and release it BEFORE acquiring CrewAI's `_usage_lock`
                # so lock acquisition is strictly disjoint (no lock inversion / deadlock), and
                # update monotonically so concurrent calls can never regress `current_usage_count`.
                admitted = self._context.get_counters().admitted_attempts_by_tool[
                    self._tool_name.value
                ]
                with self._usage_lock:
                    if admitted > self.current_usage_count:
                        self.current_usage_count = admitted

            def _reject_text_tool_fallback(self, *_args: Any, **_kwargs: Any) -> ToolFailure:
                """Fail closed if CrewAI attempts ReAct text-tool execution."""
                return ToolFailure(
                    message=_NATIVE_TOOL_CALLING_REQUIRED_MESSAGE,
                    reason=ToolFailureReason.TOOL_REPORTED,
                    code=NATIVE_TOOL_CALLING_REQUIRED_CODE,
                    retryable=False,
                )

            def to_structured_tool(self) -> CrewStructuredTool:
                """Build CrewStructuredTool metadata while blocking ReAct text-tool fallback."""
                self._set_args_schema()
                structured_tool = CrewStructuredTool(
                    name=self.name,
                    description=self.description,
                    args_schema=self.args_schema,
                    result_schema=self.result_schema,
                    func=self._reject_text_tool_fallback,
                    result_as_answer=False,
                    max_usage_count=self.max_usage_count,
                    current_usage_count=self.current_usage_count,
                    cache_function=_disable_tool_cache,
                    tool_failure_policy=self.tool_failure_policy,
                )
                structured_tool._original_tool = self
                return structured_tool

            def run(self, *args: Any, **kwargs: Any) -> str | ToolFailure:
                """Execute strictly via deterministic core without CrewAI pre-coercion or leaks."""
                if args:
                    self._context._record_pre_admission_rejection(
                        tool=self._tool_name.value,
                        is_unknown_tool=False,
                        error_code=ToolErrorCode.INVALID_TOOL_INPUT,
                    )
                    message, retryable = get_canonical_error_policy(
                        ToolErrorCode.INVALID_TOOL_INPUT
                    )
                    return ToolFailure(
                        message=message,
                        reason=ToolFailureReason.INVALID_INPUT,
                        code=ToolErrorCode.INVALID_TOOL_INPUT.value,
                        retryable=retryable,
                    )

                result = execute_analytical_tool(self._context, self._tool_name, kwargs)
                self._sync_usage_count()

                if result.status == "ok":
                    return result.serialized_json

                assert result.error is not None
                return _map_error_to_tool_failure(result.error)

            def _run(self, *args: Any, **kwargs: Any) -> str | ToolFailure:
                return self.run(*args, **kwargs)

        class InspectSchemaTool(_AnalyticalBaseTool):
            """CrewAI BaseTool adapter for deterministic inspect_schema."""

            _tool_name: ClassVar[AnalyticalToolName] = AnalyticalToolName.INSPECT_SCHEMA
            name: str = AnalyticalToolName.INSPECT_SCHEMA.value
            description: str = ANALYTICAL_TOOL_DESCRIPTIONS[AnalyticalToolName.INSPECT_SCHEMA]
            args_schema: type[BaseModel] = InspectSchemaInput

        class CountRowsTool(_AnalyticalBaseTool):
            """CrewAI BaseTool adapter for deterministic count_rows."""

            _tool_name: ClassVar[AnalyticalToolName] = AnalyticalToolName.COUNT_ROWS
            name: str = AnalyticalToolName.COUNT_ROWS.value
            description: str = ANALYTICAL_TOOL_DESCRIPTIONS[AnalyticalToolName.COUNT_ROWS]
            args_schema: type[BaseModel] = CountRowsInput

        class GroupedAggregationTool(_AnalyticalBaseTool):
            """CrewAI BaseTool adapter for deterministic grouped_aggregation."""

            _tool_name: ClassVar[AnalyticalToolName] = AnalyticalToolName.GROUPED_AGGREGATION
            name: str = AnalyticalToolName.GROUPED_AGGREGATION.value
            description: str = ANALYTICAL_TOOL_DESCRIPTIONS[AnalyticalToolName.GROUPED_AGGREGATION]
            args_schema: type[BaseModel] = GroupedAggregationInput

        class FilteredDescriptiveStatsTool(_AnalyticalBaseTool):
            """CrewAI BaseTool adapter for deterministic filtered_descriptive_stats."""

            _tool_name: ClassVar[AnalyticalToolName] = AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS
            name: str = AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS.value
            description: str = ANALYTICAL_TOOL_DESCRIPTIONS[
                AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS
            ]
            args_schema: type[BaseModel] = FilteredDescriptiveStatsInput

        class PearsonCorrelationTool(_AnalyticalBaseTool):
            """CrewAI BaseTool adapter for deterministic pearson_correlation."""

            _tool_name: ClassVar[AnalyticalToolName] = AnalyticalToolName.PEARSON_CORRELATION
            name: str = AnalyticalToolName.PEARSON_CORRELATION.value
            description: str = ANALYTICAL_TOOL_DESCRIPTIONS[AnalyticalToolName.PEARSON_CORRELATION]
            args_schema: type[BaseModel] = PearsonCorrelationInput

        class ExecuteValidatedSQLTool(_AnalyticalBaseTool):
            """CrewAI BaseTool adapter for deterministic execute_validated_sql."""

            _tool_name: ClassVar[AnalyticalToolName] = AnalyticalToolName.EXECUTE_VALIDATED_SQL
            name: str = AnalyticalToolName.EXECUTE_VALIDATED_SQL.value
            description: str = ANALYTICAL_TOOL_DESCRIPTIONS[
                AnalyticalToolName.EXECUTE_VALIDATED_SQL
            ]
            args_schema: type[BaseModel] = ExecuteValidatedSQLInput

        _TOOL_CLASSES = {
            AnalyticalToolName.INSPECT_SCHEMA: InspectSchemaTool,
            AnalyticalToolName.COUNT_ROWS: CountRowsTool,
            AnalyticalToolName.GROUPED_AGGREGATION: GroupedAggregationTool,
            AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS: FilteredDescriptiveStatsTool,
            AnalyticalToolName.PEARSON_CORRELATION: PearsonCorrelationTool,
            AnalyticalToolName.EXECUTE_VALIDATED_SQL: ExecuteValidatedSQLTool,
        }
        return dict(_TOOL_CLASSES)


def get_analytical_tool_classes(
    *,
    storage_dir: str | Path | None = None,
) -> dict[AnalyticalToolName, type[Any]]:
    """Return all six approved CrewAI BaseTool adapter classes after runtime initialization."""
    return _load_tool_classes(storage_dir=storage_dir)


def build_analytical_tools(
    context: AnalyticalToolContext,
    *,
    enabled_tools: Sequence[AnalyticalToolName | str] | None = None,
    storage_dir: str | Path | None = None,
) -> list[Any]:
    """Construct approved CrewAI BaseTool adapters bound to one AnalyticalToolContext.

    - Validates `context` and `enabled_tools` BEFORE importing CrewAI.
    - When `enabled_tools` is None, builds all six approved tools
      (`APPROVED_ANALYTICAL_TOOL_ORDER`).
    - When `enabled_tools` is provided, enforces the strict application-owned allowlist and rejects
      unknown or duplicate tool names with `ToolConfigurationError`.
    - All returned tools share the exact same application-owned `AnalyticalToolContext`.
    - Never creates, replaces, or closes `AnalyticalSession`, and never resets budgets or evidence.
    """
    _validate_active_context(context)
    selected_tools = _validate_enabled_tools(enabled_tools)
    tool_classes = _load_tool_classes(storage_dir=storage_dir)
    return [tool_classes[name](context=context) for name in selected_tools]
