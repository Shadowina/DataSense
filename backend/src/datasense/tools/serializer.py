"""Precision-preserving, UTF-8 byte-bounded result serialization for datasense.tools (Phase 2.4.2).

Design guarantees:
- Zero CrewAI imports.
- Deterministic JSON serialization (`allow_nan=False`, `ensure_ascii=False`, compact separators)
  enforcing actual UTF-8 byte lengths (`len(s.encode("utf-8"))`), accounting for JSON escaping,
  multibyte Unicode, nested structures, and mandatory metadata overhead.
- Keeps engine truncation (`result_truncated`) distinct from LLM preview truncation
  (`preview_truncated`) and string cell clipping (`cell_values_truncated`).
- Preserves `exact_int_string` and `decimal_string` losslessly: never clips exact numeric strings
  and never converts them to floats.
- Never silently truncates `evidence_id`, `dataset_fingerprint`, `query_fingerprint`,
  `operation_type`, column metadata (`json_representation`), `warnings`, or `precision_limitations`.
  If mandatory metadata alone exceeds `max_llm_payload_bytes`, raises `ToolPayloadLimitError`.
- Bounding per-result payloads does NOT claim to guarantee prevention of CrewAI compaction or
  accumulated-context overflow (those are Phase 2.4.3+ integration gates).
"""

from __future__ import annotations

import json
import math
from typing import Any

from datasense.analytics.models import (
    CorrelationSummary,
    DatasetSchema,
    DescriptiveStatsSummary,
    EvidenceRecord,
    ResultColumn,
)
from datasense.tools.config import AnalyticalToolName, ToolExecutionConfig
from datasense.tools.exceptions import ToolPayloadLimitError
from datasense.tools.schemas import UNTRUSTED_DATA_NOTICE, ToolErrorResult

_EXACT_PROTECTED_REPRESENTATIONS: frozenset[str] = frozenset(
    {
        "exact_int_string",
        "decimal_string",
        "int",
        "float",
        "bool",
        "iso_date",
        "iso_datetime",
        "null",
    }
)


def canonical_json_dumps(payload: Any) -> str:
    """Serialize payload deterministically as strict RFC-8259 JSON (no NaN/Infinity)."""
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def utf8_byte_length(text: str) -> int:
    """Return exact UTF-8 byte length of a string."""
    return len(text.encode("utf-8"))


def _validate_finite_json_numbers(obj: Any) -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ToolPayloadLimitError()
    if isinstance(obj, dict):
        for val in obj.values():
            _validate_finite_json_numbers(val)
    elif isinstance(obj, list):
        for item in obj:
            _validate_finite_json_numbers(item)


def _finalize_checked_envelope(
    payload: dict[str, Any],
    *,
    max_payload_bytes: int,
) -> tuple[dict[str, Any], str, int]:
    _validate_finite_json_numbers(payload)
    try:
        serialized = canonical_json_dumps(payload)
    except (TypeError, ValueError) as exc:
        raise ToolPayloadLimitError() from exc
    byte_len = utf8_byte_length(serialized)
    if byte_len > max_payload_bytes:
        raise ToolPayloadLimitError()
    return payload, serialized, byte_len


def _clip_ordinary_string(value: str, max_chars: int) -> tuple[str, bool]:
    if len(value) <= max_chars:
        return value, False
    if max_chars <= 3:
        return value[:max_chars], True
    return value[: max_chars - 3] + "...", True


def _serialize_result_columns(columns: list[ResultColumn]) -> list[dict[str, str]]:
    return [
        {
            "name": col.name,
            "duckdb_type": col.duckdb_type,
            "json_representation": col.json_representation,
        }
        for col in columns
    ]


def serialize_error_envelope(
    error: ToolErrorResult,
    *,
    max_payload_bytes: int,
) -> tuple[dict[str, Any], str, int]:
    """Serialize a ToolErrorResult deterministically within max_payload_bytes."""
    payload = error.model_dump(mode="json")
    serialized = canonical_json_dumps(payload)
    byte_len = utf8_byte_length(serialized)
    if byte_len <= max_payload_bytes:
        return payload, serialized, byte_len

    # Guaranteed compact fallback preserving error_code and retryable for very small budgets.
    minimal_payload: dict[str, Any] = {
        "status": "error",
        "tool": error.tool[:64],
        "error_code": error.error_code.value,
        "message": "Tool execution failed.",
        "retryable": error.retryable,
    }
    minimal_serialized = canonical_json_dumps(minimal_payload)
    minimal_bytes = utf8_byte_length(minimal_serialized)
    if minimal_bytes <= max_payload_bytes:
        return minimal_payload, minimal_serialized, minimal_bytes
    raise ToolPayloadLimitError()


def serialize_inspect_schema_result(
    schema: DatasetSchema,
    evidence: EvidenceRecord,
    config: ToolExecutionConfig,
) -> tuple[dict[str, Any], str, int]:
    """Serialize authoritative inspect_schema output into a bounded LLM-facing envelope."""
    columns_payload = [
        {
            "name": col.name,
            "inferred_type": col.inferred_type.value,
            "duckdb_type": col.duckdb_type.value,
            "nullable": col.nullable,
            "non_null_count": col.non_null_count,
            "null_count": col.null_count,
            "exceeds_float64_exact_int": col.exceeds_float64_exact_int,
            "fallback_applied": col.fallback_applied,
            "fallback_reason": col.fallback_reason,
            "precision_note": col.precision_note,
        }
        for col in schema.columns
    ]
    payload: dict[str, Any] = {
        "status": "ok",
        "tool": AnalyticalToolName.INSPECT_SCHEMA.value,
        "operation_type": evidence.operation_type,
        "evidence_id": evidence.evidence_id,
        "dataset_fingerprint": evidence.dataset_fingerprint,
        "query_fingerprint": evidence.query_fingerprint,
        "table_name": schema.table_name,
        "row_count": schema.row_count,
        "column_count": schema.column_count,
        "columns": columns_payload,
        "result_truncated": evidence.result.truncated,
        "preview_truncated": False,
        "cell_values_truncated": False,
        "warnings": list(evidence.warnings),
        "precision_limitations": list(evidence.precision_limitations),
        "data_notice": UNTRUSTED_DATA_NOTICE,
    }
    return _finalize_checked_envelope(payload, max_payload_bytes=config.max_llm_payload_bytes)


def serialize_count_rows_result(
    row_count: int,
    *,
    filter_count: int,
    evidence: EvidenceRecord,
    config: ToolExecutionConfig,
) -> tuple[dict[str, Any], str, int]:
    """Serialize authoritative count_rows output into a bounded LLM-facing envelope."""
    payload: dict[str, Any] = {
        "status": "ok",
        "tool": AnalyticalToolName.COUNT_ROWS.value,
        "operation_type": evidence.operation_type,
        "evidence_id": evidence.evidence_id,
        "dataset_fingerprint": evidence.dataset_fingerprint,
        "query_fingerprint": evidence.query_fingerprint,
        "row_count": row_count,
        "filter_count": filter_count,
        "result_truncated": evidence.result.truncated,
        "preview_truncated": False,
        "cell_values_truncated": False,
        "warnings": list(evidence.warnings),
        "precision_limitations": list(evidence.precision_limitations),
        "data_notice": UNTRUSTED_DATA_NOTICE,
    }
    return _finalize_checked_envelope(payload, max_payload_bytes=config.max_llm_payload_bytes)


def serialize_tabular_evidence_result(
    tool_name: AnalyticalToolName,
    evidence: EvidenceRecord,
    config: ToolExecutionConfig,
) -> tuple[dict[str, Any], str, int]:
    """Serialize tabular EvidenceRecord (e.g., grouped_aggregation) with exact UTF-8 byte checks.

    - Ordinary `'str'` cells above `max_llm_cell_chars` clip with `cell_values_truncated=True`.
    - Exact numeric representations (`exact_int_string`, `decimal_string`) are NEVER clipped or
      converted to floats. If a row cannot fit completely within `max_llm_payload_bytes`, that
      row (and subsequent rows) are omitted with `preview_truncated=True`.
    - Mandatory metadata (evidence ID, fingerprints, columns, warnings, precision limitations,
      truncation flags, untrusted-data notice) is NEVER silently truncated; if mandatory metadata
      with `rows=[]` exceeds `max_llm_payload_bytes`, raises `ToolPayloadLimitError`.
    """
    result = evidence.result
    col_representations = {col.name: col.json_representation for col in result.columns}
    columns_payload = _serialize_result_columns(result.columns)

    def _build_envelope(
        rows_preview: list[dict[str, Any]],
        *,
        preview_truncated: bool,
        cell_values_truncated: bool,
    ) -> dict[str, Any]:
        envelope: dict[str, Any] = {
            "status": "ok",
            "tool": tool_name.value,
            "operation_type": evidence.operation_type,
            "evidence_id": evidence.evidence_id,
            "dataset_fingerprint": evidence.dataset_fingerprint,
            "query_fingerprint": evidence.query_fingerprint,
            "columns": columns_payload,
            "rows": rows_preview,
            "returned_row_count": result.returned_row_count,
            "preview_row_count": len(rows_preview),
            "total_matching_row_count": result.total_matching_row_count,
            "result_truncated": result.truncated,
            "preview_truncated": preview_truncated,
            "cell_values_truncated": cell_values_truncated,
            "warnings": list(evidence.warnings),
            "precision_limitations": list(evidence.precision_limitations),
            "data_notice": UNTRUSTED_DATA_NOTICE,
        }
        if (
            tool_name is AnalyticalToolName.EXECUTE_VALIDATED_SQL
            and evidence.validation is not None
        ):
            envelope["executed_sql"] = evidence.executed_query
            envelope["explicit_limit"] = evidence.validation.explicit_limit
        return envelope

    # Verify mandatory empty-rows envelope fits BEFORE considering any data rows.
    initial_preview_truncated = result.returned_row_count > 0
    base_envelope = _build_envelope(
        [],
        preview_truncated=initial_preview_truncated,
        cell_values_truncated=False,
    )
    accepted_payload, accepted_json, accepted_bytes = _finalize_checked_envelope(
        base_envelope, max_payload_bytes=config.max_llm_payload_bytes
    )

    if result.returned_row_count == 0:
        return accepted_payload, accepted_json, accepted_bytes

    max_rows_to_consider = min(result.returned_row_count, config.max_llm_rows)
    accepted_rows: list[dict[str, Any]] = []
    any_cell_clipped = False

    for row_idx in range(max_rows_to_consider):
        raw_row = result.rows[row_idx]
        prepared_row: dict[str, Any] = {}
        row_clipped = False

        for col in result.columns:
            col_name = col.name
            cell_val = raw_row[col_name]
            rep = col_representations[col_name]
            if isinstance(cell_val, float) and not math.isfinite(cell_val):
                raise ToolPayloadLimitError()
            if (
                rep == "str"
                and rep not in _EXACT_PROTECTED_REPRESENTATIONS
                and isinstance(cell_val, str)
            ):
                clipped_val, was_clipped = _clip_ordinary_string(
                    cell_val, config.max_llm_cell_chars
                )
                prepared_row[col_name] = clipped_val
                if was_clipped:
                    row_clipped = True
            else:
                # Preserve exact_int_string, decimal_string, temporal ISO, scalars, and None.
                prepared_row[col_name] = cell_val

        candidate_rows = [*accepted_rows, prepared_row]
        candidate_clipped = any_cell_clipped or row_clipped
        candidate_preview_truncated = len(candidate_rows) < result.returned_row_count
        candidate_envelope = _build_envelope(
            candidate_rows,
            preview_truncated=candidate_preview_truncated,
            cell_values_truncated=candidate_clipped,
        )
        candidate_json = canonical_json_dumps(candidate_envelope)
        candidate_bytes = utf8_byte_length(candidate_json)

        if candidate_bytes <= config.max_llm_payload_bytes:
            accepted_rows = candidate_rows
            any_cell_clipped = candidate_clipped
            accepted_payload = candidate_envelope
            accepted_json = candidate_json
            accepted_bytes = candidate_bytes
        else:
            # Stop at the last complete row that fit; ensure preview_truncated=True fits too.
            final_envelope = _build_envelope(
                accepted_rows,
                preview_truncated=True,
                cell_values_truncated=any_cell_clipped,
            )
            return _finalize_checked_envelope(
                final_envelope, max_payload_bytes=config.max_llm_payload_bytes
            )

    return accepted_payload, accepted_json, accepted_bytes


def serialize_descriptive_stats_result(
    summary: DescriptiveStatsSummary,
    config: ToolExecutionConfig,
) -> tuple[dict[str, Any], str, int]:
    """Serialize authoritative DescriptiveStatsSummary preserving exact min/max representations."""
    evidence = summary.evidence
    payload: dict[str, Any] = {
        "status": "ok",
        "tool": AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS.value,
        "operation_type": evidence.operation_type,
        "evidence_id": evidence.evidence_id,
        "dataset_fingerprint": evidence.dataset_fingerprint,
        "query_fingerprint": evidence.query_fingerprint,
        "column": summary.column,
        "filtered_row_count": summary.filtered_row_count,
        "non_null_count": summary.non_null_count,
        "null_count": summary.null_count,
        "min": summary.min,
        "max": summary.max,
        "mean": summary.mean,
        "median": summary.median,
        "std": summary.std,
        "q25": summary.q25,
        "q75": summary.q75,
        "columns": _serialize_result_columns(evidence.result.columns),
        "result_truncated": evidence.result.truncated,
        "preview_truncated": False,
        "cell_values_truncated": False,
        "warnings": list(evidence.warnings),
        "precision_limitations": list(evidence.precision_limitations),
        "data_notice": UNTRUSTED_DATA_NOTICE,
    }
    return _finalize_checked_envelope(payload, max_payload_bytes=config.max_llm_payload_bytes)


def serialize_correlation_result(
    summary: CorrelationSummary,
    config: ToolExecutionConfig,
) -> tuple[dict[str, Any], str, int]:
    """Serialize authoritative CorrelationSummary into a bounded LLM-facing envelope."""
    evidence = summary.evidence
    payload: dict[str, Any] = {
        "status": "ok",
        "tool": AnalyticalToolName.PEARSON_CORRELATION.value,
        "operation_type": evidence.operation_type,
        "evidence_id": evidence.evidence_id,
        "dataset_fingerprint": evidence.dataset_fingerprint,
        "query_fingerprint": evidence.query_fingerprint,
        "column_x": summary.column_x,
        "column_y": summary.column_y,
        "total_row_count": summary.total_row_count,
        "valid_pair_count": summary.valid_pair_count,
        "pearson_r": summary.pearson_r,
        "available": summary.available,
        "unavailable_reason": summary.unavailable_reason,
        "columns": _serialize_result_columns(evidence.result.columns),
        "result_truncated": evidence.result.truncated,
        "preview_truncated": False,
        "cell_values_truncated": False,
        "warnings": list(evidence.warnings),
        "precision_limitations": list(evidence.precision_limitations),
        "data_notice": UNTRUSTED_DATA_NOTICE,
    }
    return _finalize_checked_envelope(payload, max_payload_bytes=config.max_llm_payload_bytes)
