"""Tests for Phase 2.4.2 ToolExecutionConfig, strict schemas, and canonicalization."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from datasense.analytics.models import AggregationOp, FilterOp
from datasense.tools import (
    AnalyticalToolName,
    CountRowsInput,
    ExecuteValidatedSQLInput,
    FilteredDescriptiveStatsInput,
    GroupedAggregationInput,
    InspectSchemaInput,
    PearsonCorrelationInput,
    PerToolLimits,
    ToolAggregationInput,
    ToolConfigurationError,
    ToolExecutionConfig,
    ToolFilterInput,
    ToolOrderInput,
    build_canonical_request_key,
    canonicalize_tool_arguments,
    validate_tool_arguments,
)
from datasense.tools.config import revalidate_tool_execution_config


def test_tool_execution_config_defaults_and_custom_valid() -> None:
    cfg = ToolExecutionConfig()
    assert cfg.max_total_tool_calls == 12
    assert cfg.max_identical_calls == 2
    assert cfg.max_tool_wall_clock_seconds == 60.0
    assert cfg.max_llm_rows == 50
    assert cfg.max_llm_cell_chars == 256
    assert cfg.max_llm_payload_bytes == 16_384
    assert cfg.max_evidence_records == 12
    assert cfg.max_total_evidence_bytes == 8 * 1024 * 1024
    assert cfg.max_audit_records == 64
    assert cfg.per_tool_limits.inspect_schema == 2
    assert cfg.per_tool_limits.count_rows == 4
    assert cfg.per_tool_limits.grouped_aggregation == 6
    assert cfg.per_tool_limits.filtered_descriptive_stats == 6
    assert cfg.per_tool_limits.pearson_correlation == 4
    assert cfg.per_tool_limits.execute_validated_sql == 4

    custom = ToolExecutionConfig.from_mapping(
        {
            "max_total_tool_calls": 6,
            "max_identical_calls": 1,
            "max_tool_wall_clock_seconds": 30,
            "max_llm_rows": 10,
            "max_llm_cell_chars": 64,
            "max_llm_payload_bytes": 2048,
            "max_evidence_records": 6,
            "max_total_evidence_bytes": 16_384,
            "max_audit_records": 16,
            "per_tool_limits": {"inspect_schema": 1, "count_rows": 3},
        }
    )
    assert custom.max_total_tool_calls == 6
    assert custom.max_tool_wall_clock_seconds == 30.0
    assert custom.per_tool_limits.inspect_schema == 1
    assert custom.per_tool_limits.count_rows == 3


@pytest.mark.parametrize(
    "bad_mapping",
    [
        {"max_total_tool_calls": True},
        {"max_total_tool_calls": "12"},
        {"max_total_tool_calls": 0},
        {"max_total_tool_calls": 31},
        {"max_identical_calls": False},
        {"max_identical_calls": 0},
        {"max_tool_wall_clock_seconds": True},
        {"max_tool_wall_clock_seconds": 0.0},
        {"max_tool_wall_clock_seconds": -5.0},
        {"max_tool_wall_clock_seconds": float("nan")},
        {"max_tool_wall_clock_seconds": float("inf")},
        {"max_tool_wall_clock_seconds": float("-inf")},
        {"max_llm_rows": True},
        {"max_llm_rows": 0},
        {"max_llm_cell_chars": 8},
        {"max_llm_payload_bytes": 256},
        {"max_llm_cell_chars": 1024, "max_llm_payload_bytes": 512},
        {"max_total_tool_calls": 12, "max_audit_records": 5},
        {"max_evidence_records": 0},
        {"max_total_evidence_bytes": 512},
        {"per_tool_limits": {"inspect_schema": True}},
        {"per_tool_limits": {"unknown_tool": 2}},
        {"unexpected_field": 123},
    ],
)
def test_tool_execution_config_rejects_invalid_and_sanitizes_from_mapping(
    bad_mapping: dict[str, object],
) -> None:
    with pytest.raises(ToolConfigurationError) as exc_info:
        ToolExecutionConfig.from_mapping(bad_mapping)
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None
    assert "unexpected_field" not in str(exc_info.value)


def test_tool_execution_config_rejects_bypass_constructed_models() -> None:
    bypass_limits = PerToolLimits.model_construct(
        inspect_schema=0,
        count_rows=4,
        grouped_aggregation=6,
        filtered_descriptive_stats=6,
        pearson_correlation=4,
        execute_validated_sql=4,
    )
    bypass_cfg = ToolExecutionConfig.model_construct(
        max_total_tool_calls=12,
        per_tool_limits=bypass_limits,
        max_identical_calls=2,
        max_tool_wall_clock_seconds=60.0,
        max_llm_rows=50,
        max_llm_cell_chars=256,
        max_llm_payload_bytes=16_384,
        max_evidence_records=12,
        max_total_evidence_bytes=8 * 1024 * 1024,
        max_audit_records=64,
    )
    with pytest.raises(ToolConfigurationError):
        revalidate_tool_execution_config(bypass_cfg)

    with pytest.raises(ValidationError):
        ToolExecutionConfig().max_total_tool_calls = 99  # type: ignore[misc]


def test_strict_schemas_reject_unknown_coerced_nonfinite_and_invalid_op_pairs() -> None:
    # Unknown fields at top level and nested levels.
    with pytest.raises(ValueError):
        validate_tool_arguments(AnalyticalToolName.INSPECT_SCHEMA, {"extra": 1})
    with pytest.raises(ValueError):
        validate_tool_arguments(
            AnalyticalToolName.COUNT_ROWS,
            {"filters": [{"column": "region", "op": "eq", "value": "North", "extra": 1}]},
        )
    with pytest.raises(ValueError):
        validate_tool_arguments(
            AnalyticalToolName.GROUPED_AGGREGATION,
            {
                "group_by": ["region"],
                "aggregations": [{"op": "sum", "column": "rev", "bad": 1}],
            },
        )
    with pytest.raises(ValueError):
        validate_tool_arguments(
            AnalyticalToolName.GROUPED_AGGREGATION,
            {
                "group_by": ["region"],
                "aggregations": [{"op": "count"}],
                "order_by": [{"column": "count_all", "direction": "asc", "extra": True}],
            },
        )

    # Boolean / string coercion rejections.
    with pytest.raises(ValueError):
        validate_tool_arguments(
            AnalyticalToolName.GROUPED_AGGREGATION,
            {"group_by": ["region"], "aggregations": [{"op": "count"}], "limit": True},
        )
    with pytest.raises(ValueError):
        validate_tool_arguments(
            AnalyticalToolName.GROUPED_AGGREGATION,
            {"group_by": ["region"], "aggregations": [{"op": "count"}], "limit": "10"},
        )

    # Non-finite float and invalid operator/value combinations.
    for bad_filter in (
        {"column": "rev", "op": "gt", "value": float("nan")},
        {"column": "rev", "op": "gt", "value": float("inf")},
        {"column": "rev", "op": "is_null", "value": "unexpected"},
        {"column": "rev", "op": "eq", "value": None},
        {"column": "   ", "op": "is_null"},
        {"column": "rev\n", "op": "is_null"},
        {"column": "rev", "op": "like", "value": "%a%"},
    ):
        with pytest.raises(ValueError):
            validate_tool_arguments(AnalyticalToolName.COUNT_ROWS, {"filters": [bad_filter]})

    # Aggregation non-count missing column.
    with pytest.raises(ValueError):
        validate_tool_arguments(
            AnalyticalToolName.GROUPED_AGGREGATION,
            {"group_by": ["region"], "aggregations": [{"op": "sum"}]},
        )

    # Schema-only SQL input validates bounds and rejects empty/NUL/extra.
    sql_in = validate_tool_arguments(
        AnalyticalToolName.EXECUTE_VALIDATED_SQL,
        {"sql": "SELECT COUNT(*) FROM dataset"},
    )
    assert isinstance(sql_in, ExecuteValidatedSQLInput)
    with pytest.raises(ValueError):
        validate_tool_arguments(AnalyticalToolName.EXECUTE_VALIDATED_SQL, {"sql": "   "})
    with pytest.raises(ValueError):
        validate_tool_arguments(AnalyticalToolName.EXECUTE_VALIDATED_SQL, {"sql": "SELECT 1\x00"})


def test_bypass_constructed_and_mutated_nested_inputs_are_rejected_and_cloned() -> None:
    # Bypass-constructed top-level model with invalid limit.
    bad_grouped = GroupedAggregationInput.model_construct(
        group_by=["region"],
        aggregations=[ToolAggregationInput(op=AggregationOp.COUNT)],
        filters=None,
        order_by=None,
        limit=9999,
    )
    with pytest.raises(ValueError):
        validate_tool_arguments(AnalyticalToolName.GROUPED_AGGREGATION, bad_grouped)

    # Bypass-constructed nested filter with missing value on EQ.
    bad_filter = ToolFilterInput.model_construct(column="region", op=FilterOp.EQ, value=None)
    bad_count = CountRowsInput.model_construct(filters=[bad_filter])
    with pytest.raises(ValueError):
        validate_tool_arguments(AnalyticalToolName.COUNT_ROWS, bad_count)

    # Extra attribute injected via object.__setattr__.
    good = InspectSchemaInput()
    object.__setattr__(good, "injected", "bad")
    with pytest.raises(ValueError):
        validate_tool_arguments(AnalyticalToolName.INSPECT_SCHEMA, good)

    # Mutated nested list in an already-constructed model.
    valid_grouped = GroupedAggregationInput(
        group_by=["region"],
        aggregations=[ToolAggregationInput(op=AggregationOp.COUNT)],
    )
    valid_grouped.group_by.append("   ")
    with pytest.raises(ValueError):
        validate_tool_arguments(AnalyticalToolName.GROUPED_AGGREGATION, valid_grouped)

    # Defensive copy: caller mutating source list after validation does not alter validated model.
    source_filters = [{"column": "region", "op": "eq", "value": "North"}]
    validated = validate_tool_arguments(AnalyticalToolName.COUNT_ROWS, {"filters": source_filters})
    assert isinstance(validated, CountRowsInput)
    source_filters.append({"column": "region", "op": "eq", "value": "South"})
    assert validated.filters is not None and len(validated.filters) == 1


def test_preserves_scalar_and_temporal_types_and_canonical_duplicate_keys() -> None:
    # Date, naive datetime, aware datetime, bool, int, float, str preserved strictly.
    d_in = validate_tool_arguments(
        AnalyticalToolName.COUNT_ROWS,
        {
            "filters": [
                {"column": "d", "op": "gte", "value": date(2025, 1, 15)},
                {"column": "ts", "op": "lt", "value": datetime(2025, 1, 15, 12, 0)},
                {
                    "column": "tstz",
                    "op": "eq",
                    "value": datetime(2025, 1, 15, 14, 0, tzinfo=timezone(timedelta(hours=2))),
                },
                {"column": "flag", "op": "eq", "value": True},
                {"column": "qty", "op": "eq", "value": 1},
                {"column": "amt", "op": "eq", "value": 1.0},
                {"column": "code", "op": "eq", "value": "1"},
            ]
        },
    )
    assert isinstance(d_in, CountRowsInput)
    specs = d_in.to_filter_specs()
    assert specs is not None
    assert type(specs[0].value) is date
    assert type(specs[1].value) is datetime and specs[1].value.tzinfo is None
    assert type(specs[2].value) is datetime and specs[2].value.tzinfo is not None
    assert type(specs[3].value) is bool
    assert type(specs[4].value) is int
    assert type(specs[5].value) is float
    assert type(specs[6].value) is str

    # Equivalent empty filters and omitted defaults produce identical canonical keys.
    k_none = build_canonical_request_key(
        AnalyticalToolName.COUNT_ROWS,
        validate_tool_arguments(AnalyticalToolName.COUNT_ROWS, None),
    )
    k_empty = build_canonical_request_key(
        AnalyticalToolName.COUNT_ROWS,
        validate_tool_arguments(AnalyticalToolName.COUNT_ROWS, {"filters": []}),
    )
    k_null = build_canonical_request_key(
        AnalyticalToolName.COUNT_ROWS,
        validate_tool_arguments(AnalyticalToolName.COUNT_ROWS, {"filters": None}),
    )
    assert k_none == k_empty == k_null

    # Equivalent aware datetimes in different offsets canonicalize identically (UTC).
    k_utc = build_canonical_request_key(
        AnalyticalToolName.COUNT_ROWS,
        CountRowsInput(
            filters=[
                ToolFilterInput(
                    column="ts",
                    op=FilterOp.EQ,
                    value=datetime(2025, 1, 15, 12, 0, tzinfo=UTC),
                )
            ]
        ),
    )
    k_plus2 = build_canonical_request_key(
        AnalyticalToolName.COUNT_ROWS,
        CountRowsInput(
            filters=[
                ToolFilterInput(
                    column="ts",
                    op=FilterOp.EQ,
                    value=datetime(2025, 1, 15, 14, 0, tzinfo=timezone(timedelta(hours=2))),
                )
            ]
        ),
    )
    assert k_utc == k_plus2

    # Grouped aggregation default limit=50 and direction="asc" canonicalize identically.
    g_default = validate_tool_arguments(
        AnalyticalToolName.GROUPED_AGGREGATION,
        {
            "group_by": ["region"],
            "aggregations": [{"op": "count"}],
            "order_by": [{"column": "region"}],
        },
    )
    g_explicit = validate_tool_arguments(
        AnalyticalToolName.GROUPED_AGGREGATION,
        {
            "group_by": ["region"],
            "aggregations": [{"op": "count", "column": None, "alias": None}],
            "filters": [],
            "order_by": [{"column": "region", "direction": "asc"}],
            "limit": 50,
        },
    )
    assert build_canonical_request_key(
        AnalyticalToolName.GROUPED_AGGREGATION, g_default
    ) == build_canonical_request_key(AnalyticalToolName.GROUPED_AGGREGATION, g_explicit)

    # Distinct scalar types (True vs 1 vs 1.0 vs "1") NEVER collide.
    keys = {
        build_canonical_request_key(
            AnalyticalToolName.COUNT_ROWS,
            CountRowsInput(filters=[ToolFilterInput(column="x", op=FilterOp.EQ, value=v)]),
        )
        for v in (True, 1, 1.0, "1")
    }
    assert len(keys) == 4

    # Negative zero normalizes to float 0.0 and remains distinct from integer 0 and string "0".
    k_neg_zero = build_canonical_request_key(
        AnalyticalToolName.COUNT_ROWS,
        CountRowsInput(filters=[ToolFilterInput(column="x", op=FilterOp.EQ, value=-0.0)]),
    )
    k_pos_zero = build_canonical_request_key(
        AnalyticalToolName.COUNT_ROWS,
        CountRowsInput(filters=[ToolFilterInput(column="x", op=FilterOp.EQ, value=0.0)]),
    )
    k_int_zero = build_canonical_request_key(
        AnalyticalToolName.COUNT_ROWS,
        CountRowsInput(filters=[ToolFilterInput(column="x", op=FilterOp.EQ, value=0)]),
    )
    assert k_neg_zero == k_pos_zero
    assert k_neg_zero != k_int_zero

    # Temporal distinctions: date vs naive datetime vs aware datetime vs ISO temporal strings.
    temporal_keys = {
        build_canonical_request_key(
            AnalyticalToolName.COUNT_ROWS,
            CountRowsInput(filters=[ToolFilterInput(column="t", op=FilterOp.EQ, value=v)]),
        )
        for v in (
            date(2025, 1, 15),
            datetime(2025, 1, 15, 0, 0),
            datetime(2025, 1, 15, 0, 0, tzinfo=UTC),
            "2025-01-15",
            "2025-01-15T00:00:00",
            "2025-01-15T00:00:00Z",
        )
    }
    assert len(temporal_keys) == 6

    # Distinct list orders NEVER collide.
    g_ab = GroupedAggregationInput(
        group_by=["a", "b"],
        aggregations=[ToolAggregationInput(op=AggregationOp.COUNT)],
    )
    g_ba = GroupedAggregationInput(
        group_by=["b", "a"],
        aggregations=[ToolAggregationInput(op=AggregationOp.COUNT)],
    )
    assert build_canonical_request_key(
        AnalyticalToolName.GROUPED_AGGREGATION, g_ab
    ) != build_canonical_request_key(AnalyticalToolName.GROUPED_AGGREGATION, g_ba)

    # Distinct SQL string literal whitespace NEVER collapses.
    sql_a = canonicalize_tool_arguments(
        AnalyticalToolName.EXECUTE_VALIDATED_SQL,
        ExecuteValidatedSQLInput(sql="SELECT 'a  b' FROM dataset"),
    )
    sql_b = canonicalize_tool_arguments(
        AnalyticalToolName.EXECUTE_VALIDATED_SQL,
        ExecuteValidatedSQLInput(sql="SELECT 'a b' FROM dataset"),
    )
    assert sql_a != sql_b

    # Smoke check remaining schema classes.
    assert isinstance(
        validate_tool_arguments(
            AnalyticalToolName.FILTERED_DESCRIPTIVE_STATS, {"column": "revenue"}
        ),
        FilteredDescriptiveStatsInput,
    )
    assert isinstance(
        validate_tool_arguments(
            AnalyticalToolName.PEARSON_CORRELATION,
            {"column_x": "units", "column_y": "revenue"},
        ),
        PearsonCorrelationInput,
    )
    assert isinstance(ToolOrderInput(column="revenue").to_order_spec().direction, str)
