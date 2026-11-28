"""Positive SQLGlot AST node and argument allowlists and function policies (Phase 2.2)."""

from __future__ import annotations

from typing import Any

from sqlglot import exp

SQL_POLICY_VERSION = "datasense.sql_policy.v1"
SQL_DIALECT = "duckdb"

# Only these clause keys are permitted on the root exp.Select node.
# All other Select clauses (with_, joins, laterals, qualify, windows, offset, sample,
# locks, into, hint, prewhere, exclude, operation_modifiers, kind, etc.) are rejected.
ALLOWED_SELECT_ARG_KEYS: frozenset[str] = frozenset(
    {
        "expressions",
        "from_",
        "where",
        "group",
        "having",
        "order",
        "limit",
        "distinct",
    }
)

# Positive allowlist of SQLGlot AST node classes permitted anywhere in an approved query.
# Any AST node class not listed here (Command, Anonymous, Subquery, CTE, Join, Union,
# Cast, TryCast, Window, ReadCSV, GenerateSeries, Pragma, Attach, Copy, Set, Drop,
# Insert, Update, Delete, Rand, CurrentTimestamp, Lambda, Array, etc.) is rejected.
ALLOWED_AST_NODE_TYPES: tuple[type[exp.Expression], ...] = (
    # Core query structure
    exp.Select,
    exp.From,
    exp.Table,
    exp.TableAlias,
    exp.Where,
    exp.Group,
    exp.Having,
    exp.Order,
    exp.Ordered,
    exp.Limit,
    exp.Distinct,
    # Identifiers, aliases, wildcards, literals
    exp.Column,
    exp.Identifier,
    exp.Alias,
    exp.Star,
    exp.Literal,
    exp.Boolean,
    exp.Null,
    exp.Var,  # Permitted ONLY inside exp.Extract (part) and TimestampTrunc/DateTrunc (unit)
    # Logical & comparison expressions
    exp.And,
    exp.Or,
    exp.Not,
    exp.Paren,
    exp.EQ,
    exp.NEQ,
    exp.GT,
    exp.GTE,
    exp.LT,
    exp.LTE,
    exp.Is,
    exp.In,
    exp.Between,
    exp.Like,
    exp.ILike,
    # Restricted arithmetic & conditional expressions
    exp.Add,
    exp.Sub,
    exp.Mul,
    exp.Div,
    exp.Neg,
    exp.Case,
    exp.If,
    # Approved aggregate functions
    exp.Count,
    exp.Sum,
    exp.Min,
    exp.Max,
    exp.Avg,
    exp.Median,
    exp.Stddev,
    exp.StddevSamp,
    # Approved deterministic scalar functions
    exp.Abs,
    exp.Round,
    exp.Floor,
    exp.Ceil,
    exp.Lower,
    exp.Upper,
    exp.Trim,
    exp.Length,
    exp.Coalesce,
    exp.Nullif,
    exp.Extract,
    exp.TimestampTrunc,
    exp.DateTrunc,
)

# Exhaustive positive allowlist of permitted argument keys for EVERY allowed AST node class.
# Any argument key outside a node's permitted set with a non-None value (including False, 0,
# or "") is rejected fail-closed unless explicitly authorized as an inert parser default flag
# in ALLOWED_INERT_FLAG_VALUES below.
ALLOWED_NODE_ARG_KEYS: dict[type[exp.Expression], frozenset[str]] = {
    # Core query structure
    exp.Select: ALLOWED_SELECT_ARG_KEYS,
    exp.From: frozenset({"this"}),
    exp.Table: frozenset({"this", "alias"}),
    exp.TableAlias: frozenset({"this"}),
    exp.Where: frozenset({"this"}),
    exp.Group: frozenset({"expressions"}),
    exp.Having: frozenset({"this"}),
    exp.Order: frozenset({"expressions"}),
    exp.Ordered: frozenset({"this", "desc", "nulls_first"}),
    exp.Limit: frozenset({"expression"}),
    exp.Distinct: frozenset({"expressions"}),
    # Identifiers, aliases, wildcards, literals
    exp.Column: frozenset({"this", "table"}),
    exp.Identifier: frozenset({"this", "quoted"}),
    exp.Alias: frozenset({"this", "alias"}),
    exp.Star: frozenset(),
    exp.Literal: frozenset({"this", "is_string"}),
    exp.Boolean: frozenset({"this"}),
    exp.Null: frozenset(),
    exp.Var: frozenset({"this"}),
    # Logical & comparison expressions
    exp.And: frozenset({"this", "expression"}),
    exp.Or: frozenset({"this", "expression"}),
    exp.Not: frozenset({"this"}),
    exp.Paren: frozenset({"this"}),
    exp.EQ: frozenset({"this", "expression"}),
    exp.NEQ: frozenset({"this", "expression"}),
    exp.GT: frozenset({"this", "expression"}),
    exp.GTE: frozenset({"this", "expression"}),
    exp.LT: frozenset({"this", "expression"}),
    exp.LTE: frozenset({"this", "expression"}),
    exp.Is: frozenset({"this", "expression"}),
    exp.In: frozenset({"this", "expressions"}),
    exp.Between: frozenset({"this", "low", "high"}),
    exp.Like: frozenset({"this", "expression", "negate"}),
    exp.ILike: frozenset({"this", "expression", "negate"}),
    # Restricted arithmetic & conditional expressions
    exp.Add: frozenset({"this", "expression"}),
    exp.Sub: frozenset({"this", "expression"}),
    exp.Mul: frozenset({"this", "expression"}),
    exp.Div: frozenset({"this", "expression"}),
    exp.Neg: frozenset({"this"}),
    exp.Case: frozenset({"this", "ifs", "default"}),
    exp.If: frozenset({"this", "true", "false"}),
    # Approved aggregate functions (strict 1-arg signatures; no extra expressions/modifiers)
    exp.Count: frozenset({"this"}),
    exp.Sum: frozenset({"this"}),
    exp.Min: frozenset({"this"}),
    exp.Max: frozenset({"this"}),
    exp.Avg: frozenset({"this"}),
    exp.Median: frozenset({"this"}),
    exp.Stddev: frozenset({"this"}),
    exp.StddevSamp: frozenset({"this"}),
    # Approved deterministic scalar functions (strict signatures; blocks LENGTH(x,1), FLOOR(x,1))
    exp.Abs: frozenset({"this"}),
    exp.Round: frozenset({"this", "decimals"}),
    exp.Floor: frozenset({"this"}),
    exp.Ceil: frozenset({"this"}),
    exp.Lower: frozenset({"this"}),
    exp.Upper: frozenset({"this"}),
    exp.Trim: frozenset({"this", "expression"}),
    exp.Length: frozenset({"this"}),
    exp.Coalesce: frozenset({"this", "expressions"}),
    exp.Nullif: frozenset({"this", "expression"}),
    exp.Extract: frozenset({"this", "expression"}),
    exp.TimestampTrunc: frozenset({"this", "unit"}),
    exp.DateTrunc: frozenset({"this", "unit"}),
}

# Exact inert parser-default flag values that SQLGlot attaches automatically under DuckDB
# dialect (checked by exact type and value; any non-default value fails closed).
ALLOWED_INERT_FLAG_VALUES: dict[tuple[type[exp.Expression], str], tuple[Any, ...]] = {
    (exp.Between, "symmetric"): (False,),
    (exp.Coalesce, "is_null"): (False,),
    (exp.Coalesce, "is_nvl"): (False,),
    (exp.Count, "big_int"): (True,),
    (exp.Div, "safe"): (False,),
    (exp.Div, "typed"): (False,),
    (exp.Is, "negate"): (False,),
}

# Empty list parser defaults permitted on specific node arguments (e.g., Count(expressions=[])).
ALLOWED_EMPTY_LIST_DEFAULTS: frozenset[tuple[type[exp.Expression], str]] = frozenset(
    {
        (exp.Count, "expressions"),
    }
)

AGGREGATE_NODE_TYPES: tuple[type[exp.Expression], ...] = (
    exp.Count,
    exp.Sum,
    exp.Min,
    exp.Max,
    exp.Avg,
    exp.Median,
    exp.Stddev,
    exp.StddevSamp,
)

FLOAT_CAST_AGGREGATE_TYPES: tuple[type[exp.Expression], ...] = (
    exp.Avg,
    exp.Median,
    exp.Stddev,
    exp.StddevSamp,
)

SCALAR_FUNCTION_NODE_TYPES: tuple[type[exp.Expression], ...] = (
    exp.Abs,
    exp.Round,
    exp.Floor,
    exp.Ceil,
    exp.Lower,
    exp.Upper,
    exp.Trim,
    exp.Length,
    exp.Coalesce,
    exp.Nullif,
    exp.Extract,
    exp.TimestampTrunc,
    exp.DateTrunc,
)

ALL_FUNCTION_NODE_TYPES: tuple[type[exp.Expression], ...] = (
    *AGGREGATE_NODE_TYPES,
    *SCALAR_FUNCTION_NODE_TYPES,
)

ALLOWED_DATE_EXTRACT_PARTS: frozenset[str] = frozenset(
    {"YEAR", "QUARTER", "MONTH", "DAY", "DOW", "DOY", "WEEK"}
)
ALLOWED_TIME_EXTRACT_PARTS: frozenset[str] = frozenset({"HOUR", "MINUTE", "SECOND"})

ALLOWED_DATE_TRUNC_UNITS: frozenset[str] = frozenset({"year", "quarter", "month", "week", "day"})
ALLOWED_TIME_TRUNC_UNITS: frozenset[str] = frozenset({"hour", "minute", "second"})
