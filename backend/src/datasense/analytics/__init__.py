"""Deterministic DuckDB analytical execution engine for DataSense (Phase 2.1)."""

from datasense.analytics.config import AnalyticsConfig
from datasense.analytics.exceptions import (
    AnalyticsError,
    DatasetRegistrationError,
    QueryExecutionError,
    QueryTimeoutError,
    ResultLimitExceededError,
    SessionClosedError,
    UnsupportedOperationError,
)
from datasense.analytics.models import (
    AggregationOp,
    AggregationSpec,
    CorrelationSummary,
    DatasetSchema,
    DescriptiveStatsSummary,
    DuckDBType,
    EvidenceRecord,
    ExecutionPolicyMetadata,
    FilterOp,
    FilterSpec,
    OrderSpec,
    QueryResult,
    RegisteredColumn,
    ResultColumn,
    TypedParameter,
)
from datasense.analytics.operations import (
    count_rows,
    filtered_descriptive_stats,
    grouped_aggregation,
    inspect_schema,
    pearson_correlation,
)
from datasense.analytics.session import AnalyticalSession

__all__ = [
    "AggregationOp",
    "AggregationSpec",
    "AnalyticalSession",
    "AnalyticsConfig",
    "AnalyticsError",
    "CorrelationSummary",
    "DatasetRegistrationError",
    "DatasetSchema",
    "DescriptiveStatsSummary",
    "DuckDBType",
    "EvidenceRecord",
    "ExecutionPolicyMetadata",
    "FilterOp",
    "FilterSpec",
    "OrderSpec",
    "QueryExecutionError",
    "QueryResult",
    "QueryTimeoutError",
    "RegisteredColumn",
    "ResultColumn",
    "ResultLimitExceededError",
    "SessionClosedError",
    "TypedParameter",
    "UnsupportedOperationError",
    "count_rows",
    "filtered_descriptive_stats",
    "grouped_aggregation",
    "inspect_schema",
    "pearson_correlation",
]
