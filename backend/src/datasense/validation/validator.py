"""Restrictive, schema-aware SQLGlot AST validator and controlled DuckDB SQL executor.

Security & precision model:
- Uses SQLGlot with the DuckDB dialect, a positive AST node-class allowlist
  (`ALLOWED_AST_NODE_TYPES`), and an exhaustive per-node-class argument allowlist
  (`ALLOWED_NODE_ARG_KEYS`).
- Inspects every node and every non-None argument in the entire AST (fail-closed).
- Binds table/column resolution, type compatibility, and numerical precision rules directly
  to the active `DatasetSchema` and `RegisteredColumn` metadata.
- Generates comment-free canonical DuckDB SQL (`comments=False`) and performs a single
  non-recursive round-trip validation pass over the generated canonical SQL before approval.
- Executes ONLY the canonical DuckDB SQL generated directly from the validated AST, never
  the raw unvalidated input string.
- Does NOT constitute a complete security sandbox on its own; restricted to controlled
  internal development use until process-level isolation is introduced in a later phase.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from datasense.analytics.models import (
    DatasetSchema,
    DuckDBType,
    EvidenceRecord,
    RegisteredColumn,
    ValidationMetadata,
)
from datasense.analytics.session import AnalyticalSession
from datasense.profiling.models import InferredType
from datasense.validation.config import SQLValidationConfig
from datasense.validation.exceptions import SQLValidationError, SQLValidationErrorCode
from datasense.validation.models import ValidatedQuery
from datasense.validation.policy import (
    AGGREGATE_NODE_TYPES,
    ALL_FUNCTION_NODE_TYPES,
    ALLOWED_AST_NODE_TYPES,
    ALLOWED_DATE_EXTRACT_PARTS,
    ALLOWED_DATE_TRUNC_UNITS,
    ALLOWED_EMPTY_LIST_DEFAULTS,
    ALLOWED_INERT_FLAG_VALUES,
    ALLOWED_NODE_ARG_KEYS,
    ALLOWED_TIME_EXTRACT_PARTS,
    ALLOWED_TIME_TRUNC_UNITS,
    FLOAT_CAST_AGGREGATE_TYPES,
    SQL_DIALECT,
    SQL_POLICY_VERSION,
)

# IEEE-754 float64 exact integer representation boundary (±2^53).
FLOAT64_EXACT_INT_MAX = 2**53

# Upper bound for compile-time literal integer constant folding to avoid bignum CPU abuse.
_MAX_CONST_FOLD_ABS = 10**40

_SAFE_FUNC_LABEL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,39}$")

_ALLOWED_NODE_TYPE_SET: frozenset[type[exp.Expression]] = frozenset(ALLOWED_AST_NODE_TYPES)
_AGGREGATE_NODE_TYPE_SET: frozenset[type[exp.Expression]] = frozenset(AGGREGATE_NODE_TYPES)
_FLOAT_CAST_AGG_TYPE_SET: frozenset[type[exp.Expression]] = frozenset(FLOAT_CAST_AGGREGATE_TYPES)
_ALL_FUNCTION_TYPE_SET: frozenset[type[exp.Expression]] = frozenset(ALL_FUNCTION_NODE_TYPES)

_COMPARISON_NODE_TYPES: frozenset[type[exp.Expression]] = frozenset(
    {exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE}
)
_ORDERABLE_COMPARISON_TYPES: frozenset[type[exp.Expression]] = frozenset(
    {exp.GT, exp.GTE, exp.LT, exp.LTE}
)
_ARITHMETIC_NODE_TYPES: frozenset[type[exp.Expression]] = frozenset(
    {exp.Add, exp.Sub, exp.Mul, exp.Div}
)
_ROOT_CLAUSE_NODE_TYPES: dict[type[exp.Expression], str] = {
    exp.From: "from_",
    exp.Where: "where",
    exp.Group: "group",
    exp.Having: "having",
    exp.Order: "order",
    exp.Limit: "limit",
}

_STDDEV_CANCELLATION_NOTE = (
    "Standard deviation uses IEEE-754 float64 arithmetic; high-magnitude, low-variance "
    "inputs may suffer rounding or catastrophic cancellation even within ±2^53."
)


class _ValKind(StrEnum):
    INT = "INT"
    FLOAT = "FLOAT"
    BOOL = "BOOL"
    STR = "STR"
    IDENTIFIER = "IDENTIFIER"
    DATE = "DATE"
    TIMESTAMP = "TIMESTAMP"
    TIMESTAMPTZ = "TIMESTAMPTZ"
    NULL = "NULL"


@dataclass(frozen=True)
class _ExprInfo:
    kind: _ValKind
    exceeds_f64_exact_int: bool = False
    has_aggregate: bool = False
    is_literal: bool = False
    literal_value: Any = None


@dataclass(frozen=True)
class _ValidationPassResult:
    approved_sql: str
    table_name: str
    referenced_columns: list[str]
    output_columns: list[str]
    explicit_limit: int | None
    effective_max_rows: int
    ast_node_count: int
    ast_max_depth: int
    function_call_count: int
    precision_limitations: list[str]
    warnings: list[str]
    had_wildcard_expansion: bool


def _unwrap_parens(node: exp.Expression) -> exp.Expression:
    """Strip redundant outer exp.Paren wrappers."""
    current = node
    while type(current) is exp.Paren and current.this is not None:
        current = current.this
    return current


def _sanitize_func_label(raw: str) -> str:
    """Return a safe short function identifier for error messages without echoing raw paths/text."""
    if _SAFE_FUNC_LABEL_RE.match(raw):
        return raw
    return "<unnamed>"


def _column_to_expr_info(col: RegisteredColumn) -> _ExprInfo:
    if col.inferred_type == InferredType.IDENTIFIER and col.duckdb_type == DuckDBType.VARCHAR:
        return _ExprInfo(kind=_ValKind.IDENTIFIER)
    mapping = {
        DuckDBType.BIGINT: _ValKind.INT,
        DuckDBType.HUGEINT: _ValKind.INT,
        DuckDBType.DOUBLE: _ValKind.FLOAT,
        DuckDBType.BOOLEAN: _ValKind.BOOL,
        DuckDBType.DATE: _ValKind.DATE,
        DuckDBType.TIMESTAMP: _ValKind.TIMESTAMP,
        DuckDBType.TIMESTAMPTZ: _ValKind.TIMESTAMPTZ,
        DuckDBType.VARCHAR: _ValKind.STR,
    }
    return _ExprInfo(
        kind=mapping[col.duckdb_type],
        exceeds_f64_exact_int=col.exceeds_float64_exact_int,
    )


def _is_valid_temporal_literal(kind: _ValKind, value: str) -> bool:
    raw = value.strip()
    if not raw:
        return False
    try:
        if kind == _ValKind.DATE:
            if len(raw) != 10:
                return False
            date.fromisoformat(raw)
            return True
        if kind == _ValKind.TIMESTAMP:
            dt = datetime.fromisoformat(raw)
            return dt.tzinfo is None
        if kind == _ValKind.TIMESTAMPTZ:
            dt = datetime.fromisoformat(raw)
            return dt.tzinfo is not None
    except ValueError:
        return False
    return False


def _merge_compatible_types(a: _ExprInfo, b: _ExprInfo, *, context: str) -> _ExprInfo:
    """Conservatively combine two branch/coalesce expression types."""
    has_agg = a.has_aggregate or b.has_aggregate
    if a.kind == _ValKind.NULL:
        return _ExprInfo(
            kind=b.kind,
            exceeds_f64_exact_int=b.exceeds_f64_exact_int,
            has_aggregate=has_agg,
        )
    if b.kind == _ValKind.NULL:
        return _ExprInfo(
            kind=a.kind,
            exceeds_f64_exact_int=a.exceeds_f64_exact_int,
            has_aggregate=has_agg,
        )
    if a.kind == b.kind:
        return _ExprInfo(
            kind=a.kind,
            exceeds_f64_exact_int=a.exceeds_f64_exact_int or b.exceeds_f64_exact_int,
            has_aggregate=has_agg,
        )
    if {a.kind, b.kind} == {_ValKind.STR, _ValKind.IDENTIFIER}:
        return _ExprInfo(kind=_ValKind.STR, has_aggregate=has_agg)
    if {a.kind, b.kind} == {_ValKind.INT, _ValKind.FLOAT}:
        if a.exceeds_f64_exact_int or b.exceeds_f64_exact_int:
            raise SQLValidationError(
                SQLValidationErrorCode.PRECISION_POLICY_VIOLATION,
                f"Cannot combine float expression with an integer that may exceed float64 exact "
                f"precision (±2^53) in {context}.",
                details={"context": context},
            )
        return _ExprInfo(kind=_ValKind.FLOAT, has_aggregate=has_agg)
    raise SQLValidationError(
        SQLValidationErrorCode.TYPE_MISMATCH,
        f"Incompatible expression types ({a.kind.value} vs {b.kind.value}) in {context}.",
        details={"context": context, "left_type": a.kind.value, "right_type": b.kind.value},
    )


def _check_comparable(
    left: _ExprInfo,
    right: _ExprInfo,
    *,
    ordered: bool,
    context: str,
) -> None:
    """Validate that two operands can be safely compared without implicit unsafe conversion."""
    if left.kind == _ValKind.NULL or right.kind == _ValKind.NULL:
        raise SQLValidationError(
            SQLValidationErrorCode.TYPE_MISMATCH,
            f"NULL literal is not permitted in {context}; use IS NULL or IS NOT NULL.",
            details={"context": context},
        )

    if left.kind == _ValKind.BOOL or right.kind == _ValKind.BOOL:
        if left.kind != right.kind:
            other_kind = right.kind.value if left.kind == _ValKind.BOOL else left.kind.value
            raise SQLValidationError(
                SQLValidationErrorCode.TYPE_MISMATCH,
                f"Cannot compare BOOLEAN with {other_kind}.",
                details={"context": context},
            )
        if ordered:
            raise SQLValidationError(
                SQLValidationErrorCode.TYPE_MISMATCH,
                f"Ordered comparison ({context}) is not supported for BOOLEAN expressions.",
                details={"context": context},
            )
        return

    if left.kind in (_ValKind.INT, _ValKind.FLOAT) and right.kind in (_ValKind.INT, _ValKind.FLOAT):
        if left.kind != right.kind and (left.exceeds_f64_exact_int or right.exceeds_f64_exact_int):
            raise SQLValidationError(
                SQLValidationErrorCode.PRECISION_POLICY_VIOLATION,
                f"Cannot compare float expression with an integer that may exceed float64 exact "
                f"precision (±2^53) in {context}.",
                details={"context": context},
            )
        return

    if left.kind in (_ValKind.STR, _ValKind.IDENTIFIER) and right.kind in (
        _ValKind.STR,
        _ValKind.IDENTIFIER,
    ):
        return

    temporal_kinds = (_ValKind.DATE, _ValKind.TIMESTAMP, _ValKind.TIMESTAMPTZ)
    if left.kind in temporal_kinds and right.kind == left.kind:
        return

    if (
        left.kind in temporal_kinds
        and right.kind == _ValKind.STR
        and right.is_literal
        and isinstance(right.literal_value, str)
    ):
        if _is_valid_temporal_literal(left.kind, right.literal_value):
            return
        raise SQLValidationError(
            SQLValidationErrorCode.TYPE_MISMATCH,
            f"String literal is not a valid {left.kind.value} ISO format in {context}.",
            details={"context": context, "expected_type": left.kind.value},
        )

    if (
        right.kind in temporal_kinds
        and left.kind == _ValKind.STR
        and left.is_literal
        and isinstance(left.literal_value, str)
    ):
        if _is_valid_temporal_literal(right.kind, left.literal_value):
            return
        raise SQLValidationError(
            SQLValidationErrorCode.TYPE_MISMATCH,
            f"String literal is not a valid {right.kind.value} ISO format in {context}.",
            details={"context": context, "expected_type": right.kind.value},
        )

    raise SQLValidationError(
        SQLValidationErrorCode.TYPE_MISMATCH,
        f"Incompatible types ({left.kind.value} and {right.kind.value}) in {context}.",
        details={"context": context, "left_type": left.kind.value, "right_type": right.kind.value},
    )


def _is_inert_default_arg(
    node_type: type[exp.Expression],
    arg_key: str,
    arg_val: Any,
) -> bool:
    """Explicitly check whether an unlisted arg holds an exact inert parser default value.

    Never uses truthiness: False, 0, and "" are NOT treated as absent unless explicitly
    authorized by exact type and value in ALLOWED_INERT_FLAG_VALUES.
    """
    if arg_val is None:
        return True
    if (node_type, arg_key) in ALLOWED_EMPTY_LIST_DEFAULTS:
        return isinstance(arg_val, list) and len(arg_val) == 0
    allowed_vals = ALLOWED_INERT_FLAG_VALUES.get((node_type, arg_key))
    if allowed_vals is not None:
        return any(type(arg_val) is type(v) and arg_val == v for v in allowed_vals)
    return False


def _walk_and_check_ast(
    root: exp.Select,
    cfg: SQLValidationConfig,
    *,
    max_ast_nodes_override: int | None = None,
) -> tuple[int, int, int]:
    """Iteratively walk the entire AST enforcing node allowlist, arg allowlist, and limits."""
    max_nodes = max_ast_nodes_override if max_ast_nodes_override is not None else cfg.max_ast_nodes
    node_count = 0
    max_depth = 0
    function_call_count = 0

    stack: list[tuple[exp.Expression, int]] = [(root, 1)]
    while stack:
        node, depth = stack.pop()
        node_count += 1
        if depth > max_depth:
            max_depth = depth

        if node_count > max_nodes:
            raise SQLValidationError(
                SQLValidationErrorCode.COMPLEXITY_LIMIT_EXCEEDED,
                f"Query AST node count exceeded maximum of {cfg.max_ast_nodes}.",
                details={"max_ast_nodes": cfg.max_ast_nodes},
            )
        if depth > cfg.max_ast_depth:
            raise SQLValidationError(
                SQLValidationErrorCode.COMPLEXITY_LIMIT_EXCEEDED,
                f"Query AST nesting depth exceeded maximum of {cfg.max_ast_depth}.",
                details={"max_ast_depth": cfg.max_ast_depth},
            )

        node_type = type(node)
        if node_type not in _ALLOWED_NODE_TYPE_SET:
            if isinstance(node, (exp.Anonymous, exp.Func)):
                raw_label = node.name if isinstance(node, exp.Anonymous) else node_type.__name__
                func_label = _sanitize_func_label(raw_label)
                raise SQLValidationError(
                    SQLValidationErrorCode.UNSUPPORTED_FUNCTION,
                    f"Unsupported SQL function '{func_label}'.",
                    details={"function": func_label},
                )
            raise SQLValidationError(
                SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
                f"Unsupported SQL AST construct '{node_type.__name__}'.",
                details={"construct": node_type.__name__},
            )

        if node_type in _ALL_FUNCTION_TYPE_SET:
            function_call_count += 1
            if function_call_count > cfg.max_function_calls:
                raise SQLValidationError(
                    SQLValidationErrorCode.COMPLEXITY_LIMIT_EXCEEDED,
                    f"Query function call count exceeded maximum of {cfg.max_function_calls}.",
                    details={"max_function_calls": cfg.max_function_calls},
                )

        if node_type is exp.Select and node is not root:
            raise SQLValidationError(
                SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
                "Nested SELECT statements and subqueries are not permitted.",
                details={"construct": "Select"},
            )

        _validate_node_structural_invariants(node, root)

        children: list[exp.Expression] = []
        for value in node.args.values():
            if isinstance(value, exp.Expression):
                children.append(value)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, exp.Expression):
                        children.append(item)
        for child in reversed(children):
            stack.append((child, depth + 1))

    return node_count, max_depth, function_call_count


def _validate_node_structural_invariants(node: exp.Expression, root: exp.Select) -> None:
    """Enforce exhaustive positive per-node argument allowlists and positional invariants."""
    node_type = type(node)
    allowed_keys = ALLOWED_NODE_ARG_KEYS.get(node_type)
    if allowed_keys is None:
        raise SQLValidationError(
            SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
            f"Unsupported SQL AST construct '{node_type.__name__}'.",
            details={"construct": node_type.__name__},
        )

    # 1. Exhaustive positive per-node argument key & inert-default verification.
    for arg_key, arg_val in node.args.items():
        if arg_key in allowed_keys:
            continue
        if _is_inert_default_arg(node_type, arg_key, arg_val):
            continue
        # Preserve specific error codes for schema/catalog qualifiers and column-list aliases.
        if node_type in (exp.Table, exp.Column) and arg_key in ("db", "catalog"):
            raise SQLValidationError(
                SQLValidationErrorCode.UNAUTHORIZED_TABLE,
                "Schema- or catalog-qualified references are not permitted.",
                details={"reason": "qualified_schema_or_catalog"},
            )
        if node_type is exp.TableAlias and arg_key == "columns":
            raise SQLValidationError(
                SQLValidationErrorCode.INVALID_ALIAS,
                "Only simple table aliases without column lists are supported.",
                details={"construct": "TableAlias.columns"},
            )
        raise SQLValidationError(
            SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
            f"Unsupported SQL argument '{arg_key}' on '{node_type.__name__}'.",
            details={"construct": f"{node_type.__name__}.{arg_key}"},
        )

    # 2. Validate exact types for boolean metadata flags inside allowed_keys.
    if node_type is exp.Ordered:
        for flag_key in ("desc", "nulls_first"):
            flag_val = node.args.get(flag_key)
            if flag_val is not None and type(flag_val) is not bool:
                raise SQLValidationError(
                    SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
                    f"Invalid modifier '{flag_key}' on ORDER BY item.",
                    details={"construct": f"Ordered.{flag_key}"},
                )
    elif node_type in (exp.Like, exp.ILike):
        neg_val = node.args.get("negate")
        if neg_val is not None and type(neg_val) is not bool:
            raise SQLValidationError(
                SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
                f"Invalid negate modifier on {node_type.__name__}.",
            )
    elif node_type is exp.Identifier:
        q_val = node.args.get("quoted")
        if q_val is not None and type(q_val) is not bool:
            raise SQLValidationError(
                SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
                "Invalid quoted flag on identifier.",
            )
    elif node_type is exp.Literal:
        if type(node.args.get("is_string")) is not bool:
            raise SQLValidationError(
                SQLValidationErrorCode.SQL_PARSE_ERROR,
                "Malformed SQL literal node.",
            )
    elif node_type is exp.Boolean and type(node.args.get("this")) is not bool:
        raise SQLValidationError(
            SQLValidationErrorCode.SQL_PARSE_ERROR,
            "Malformed SQL boolean literal node.",
        )

    # 3. Positional invariants for clause, alias, keyword, distinct, and wildcard nodes.
    if node_type in _ROOT_CLAUSE_NODE_TYPES:
        expected_key = _ROOT_CLAUSE_NODE_TYPES[node_type]
        if node.parent is not root or node.arg_key != expected_key:
            raise SQLValidationError(
                SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
                f"Clause '{node_type.__name__}' is only permitted at the top level of SELECT.",
                details={"construct": node_type.__name__},
            )

    elif node_type is exp.Alias:
        if node.parent is not root or node.arg_key != "expressions":
            raise SQLValidationError(
                SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
                "Column aliases are only permitted on top-level SELECT projections.",
                details={"construct": "Alias"},
            )

    elif node_type is exp.TableAlias:
        if type(node.parent) is not exp.Table or node.arg_key != "alias":
            raise SQLValidationError(
                SQLValidationErrorCode.INVALID_ALIAS,
                "Table aliases are only permitted on the FROM table reference.",
                details={"construct": "TableAlias"},
            )

    elif node_type is exp.Var:
        parent = node.parent
        allowed_extract_var = type(parent) is exp.Extract and node.arg_key == "this"
        allowed_trunc_var = (
            type(parent) in (exp.TimestampTrunc, exp.DateTrunc) and node.arg_key == "unit"
        )
        if not (allowed_extract_var or allowed_trunc_var):
            raise SQLValidationError(
                SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
                "Bare SQL keyword/variable token is not permitted in this position.",
                details={"construct": "Var"},
            )

    elif node_type is exp.Distinct:
        parent = node.parent
        is_select_distinct = parent is root and node.arg_key == "distinct" and not node.expressions
        is_count_distinct = (
            type(parent) is exp.Count
            and node.arg_key == "this"
            and len(node.expressions) == 1
            and node.this is None
        )
        if not (is_select_distinct or is_count_distinct):
            raise SQLValidationError(
                SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
                "DISTINCT is only supported as SELECT DISTINCT or single-argument COUNT(DISTINCT).",
                details={"construct": "Distinct"},
            )

    elif node_type is exp.Star:
        parent = node.parent
        is_count_star = type(parent) is exp.Count and node.arg_key == "this"
        is_select_star = parent is root and node.arg_key == "expressions"
        is_qualified_select_star = (
            type(parent) is exp.Column
            and node.arg_key == "this"
            and parent.parent is root
            and parent.arg_key == "expressions"
        )
        if not (is_count_star or is_select_star or is_qualified_select_star):
            raise SQLValidationError(
                SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
                "Wildcard '*' is only permitted in SELECT * or COUNT(*).",
                details={"construct": "Star"},
            )

    elif node_type is exp.Ordered and (
        type(node.parent) is not exp.Order or node.parent.parent is not root
    ):
        raise SQLValidationError(
            SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
            "ORDER BY modifiers are only permitted in the top-level ORDER BY clause.",
            details={"construct": "Ordered"},
        )


class _QueryAnalyzer:
    """Schema-aware, conservative type and precision validator over a parsed SELECT AST."""

    def __init__(
        self,
        stmt: exp.Select,
        schema: DatasetSchema,
        cfg: SQLValidationConfig,
        allowed_qualifier: str,
        table_alias: str | None,
    ) -> None:
        self.stmt = stmt
        self.schema = schema
        self.cfg = cfg
        self.allowed_qualifier = allowed_qualifier
        self.table_alias = table_alias
        self.col_map: dict[str, RegisteredColumn] = {
            col.name.lower(): col for col in schema.columns
        }
        self.referenced_columns: list[str] = []
        self._referenced_set: set[str] = set()
        self.warnings: list[str] = []
        self.precision_limitations: list[str] = []

    def _record_column(self, col: RegisteredColumn) -> None:
        if col.name not in self._referenced_set:
            self._referenced_set.add(col.name)
            self.referenced_columns.append(col.name)

    def _add_precision_note(self, note: str) -> None:
        if note not in self.precision_limitations:
            self.precision_limitations.append(note)

    def _resolve_source_column(self, node: exp.Column) -> RegisteredColumn:
        if node.args.get("db") or node.args.get("catalog"):
            raise SQLValidationError(
                SQLValidationErrorCode.UNAUTHORIZED_TABLE,
                "Schema- or catalog-qualified column references are not permitted.",
                details={"reason": "qualified_schema_or_catalog"},
            )
        if node.table:
            if node.table.lower() != self.allowed_qualifier.lower():
                raise SQLValidationError(
                    SQLValidationErrorCode.UNAUTHORIZED_TABLE,
                    "Unauthorized table qualifier in column reference.",
                    details={"authorized_qualifier": self.allowed_qualifier},
                )
            node.set("table", exp.Identifier(this=self.allowed_qualifier, quoted=True))

        col_name = node.name
        reg_col = self.col_map.get(col_name.lower())
        if reg_col is None:
            raise SQLValidationError(
                SQLValidationErrorCode.UNAUTHORIZED_COLUMN,
                "Referenced column does not exist in the registered dataset schema.",
                details={"reason": "unknown_column"},
            )
        node.set("this", exp.Identifier(this=reg_col.name, quoted=True))
        self._record_column(reg_col)
        return reg_col

    def analyze_expr(
        self,
        node: exp.Expression,
        *,
        allow_aggregates: bool,
        in_aggregate: bool = False,
        order_by_aliases: dict[str, tuple[str, _ExprInfo, str | None]] | None = None,
    ) -> _ExprInfo:
        node_type = type(node)

        if node_type is exp.Paren:
            return self.analyze_expr(
                node.this,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )

        if node_type is exp.Column:
            if order_by_aliases is not None and not node.table and not node.args.get("db"):
                key = node.name.lower()
                if key in order_by_aliases:
                    canonical_alias, alias_info, alias_source_col = order_by_aliases[key]
                    source_col = self.col_map.get(key)
                    if source_col is not None and alias_source_col != source_col.name:
                        raise SQLValidationError(
                            SQLValidationErrorCode.INVALID_ALIAS,
                            "Ambiguous ORDER BY alias shadows a different dataset column; "
                            "use a distinct alias or qualify the source column.",
                            details={"clause": "ORDER BY"},
                        )
                    node.set("this", exp.Identifier(this=canonical_alias, quoted=True))
                    return alias_info
            reg_col = self._resolve_source_column(node)
            return _column_to_expr_info(reg_col)

        if node_type is exp.Null:
            return _ExprInfo(kind=_ValKind.NULL, is_literal=True)

        if node_type is exp.Boolean:
            return _ExprInfo(kind=_ValKind.BOOL, is_literal=True, literal_value=bool(node.this))

        if node_type is exp.Literal:
            if node.is_string:
                return _ExprInfo(kind=_ValKind.STR, is_literal=True, literal_value=str(node.this))
            raw = str(node.this)
            if "." not in raw and "e" not in raw.lower():
                try:
                    int_val = int(raw)
                except ValueError as exc:
                    raise SQLValidationError(
                        SQLValidationErrorCode.SQL_PARSE_ERROR,
                        "Invalid numeric literal.",
                    ) from exc
                return _ExprInfo(
                    kind=_ValKind.INT,
                    exceeds_f64_exact_int=abs(int_val) > FLOAT64_EXACT_INT_MAX,
                    is_literal=True,
                    literal_value=int_val if abs(int_val) <= _MAX_CONST_FOLD_ABS else None,
                )
            try:
                float_val = float(raw)
            except ValueError as exc:
                raise SQLValidationError(
                    SQLValidationErrorCode.SQL_PARSE_ERROR,
                    "Invalid floating-point literal.",
                ) from exc
            if not math.isfinite(float_val):
                raise SQLValidationError(
                    SQLValidationErrorCode.TYPE_MISMATCH,
                    "Non-finite floating-point literals are not permitted.",
                )
            return _ExprInfo(kind=_ValKind.FLOAT, is_literal=True, literal_value=float_val)

        if node_type is exp.Neg:
            inner = self.analyze_expr(
                node.this,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            if inner.kind not in (_ValKind.INT, _ValKind.FLOAT):
                raise SQLValidationError(
                    SQLValidationErrorCode.TYPE_MISMATCH,
                    f"Unary negation requires a numeric expression, got {inner.kind.value}.",
                    details={"operand_type": inner.kind.value},
                )
            neg_val = (
                -inner.literal_value
                if inner.is_literal and inner.literal_value is not None
                else None
            )
            exceeds = inner.exceeds_f64_exact_int
            if isinstance(neg_val, int):
                exceeds = abs(neg_val) > FLOAT64_EXACT_INT_MAX
            return _ExprInfo(
                kind=inner.kind,
                exceeds_f64_exact_int=exceeds,
                has_aggregate=inner.has_aggregate,
                is_literal=inner.is_literal,
                literal_value=neg_val,
            )

        if node_type in _ARITHMETIC_NODE_TYPES:
            return self._analyze_arithmetic(
                node,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )

        if node_type in _COMPARISON_NODE_TYPES:
            left = self.analyze_expr(
                node.this,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            right = self.analyze_expr(
                node.expression,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            _check_comparable(
                left,
                right,
                ordered=node_type in _ORDERABLE_COMPARISON_TYPES,
                context=node_type.__name__,
            )
            return _ExprInfo(
                kind=_ValKind.BOOL,
                has_aggregate=left.has_aggregate or right.has_aggregate,
            )

        if node_type is exp.Between:
            target = self.analyze_expr(
                node.this,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            low = self.analyze_expr(
                node.args["low"],
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            high = self.analyze_expr(
                node.args["high"],
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            _check_comparable(target, low, ordered=True, context="BETWEEN")
            _check_comparable(target, high, ordered=True, context="BETWEEN")
            return _ExprInfo(
                kind=_ValKind.BOOL,
                has_aggregate=target.has_aggregate or low.has_aggregate or high.has_aggregate,
            )

        if node_type is exp.In:
            items = node.expressions
            if not items:
                raise SQLValidationError(
                    SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
                    "IN expression requires at least one item.",
                )
            if len(items) > self.cfg.max_in_list_items:
                raise SQLValidationError(
                    SQLValidationErrorCode.COMPLEXITY_LIMIT_EXCEEDED,
                    f"IN list contains {len(items)} items, exceeding maximum of "
                    f"{self.cfg.max_in_list_items}.",
                    details={
                        "in_list_items": len(items),
                        "max_in_list_items": self.cfg.max_in_list_items,
                    },
                )
            target = self.analyze_expr(
                node.this,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            has_agg = target.has_aggregate
            for item in items:
                item_info = self.analyze_expr(
                    item,
                    allow_aggregates=allow_aggregates,
                    in_aggregate=in_aggregate,
                    order_by_aliases=order_by_aliases,
                )
                _check_comparable(target, item_info, ordered=False, context="IN")
                has_agg = has_agg or item_info.has_aggregate
            return _ExprInfo(kind=_ValKind.BOOL, has_aggregate=has_agg)

        if node_type in (exp.Like, exp.ILike):
            left = self.analyze_expr(
                node.this,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            right = self.analyze_expr(
                node.expression,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            if left.kind not in (_ValKind.STR, _ValKind.IDENTIFIER) or right.kind not in (
                _ValKind.STR,
                _ValKind.IDENTIFIER,
            ):
                raise SQLValidationError(
                    SQLValidationErrorCode.TYPE_MISMATCH,
                    f"{node_type.__name__.upper()} requires string operands.",
                    details={"left_type": left.kind.value, "right_type": right.kind.value},
                )
            return _ExprInfo(
                kind=_ValKind.BOOL,
                has_aggregate=left.has_aggregate or right.has_aggregate,
            )

        if node_type is exp.Is:
            if type(node.expression) is not exp.Null:
                raise SQLValidationError(
                    SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
                    "IS operator is only supported for explicit IS NULL / IS NOT NULL checks.",
                )
            left = self.analyze_expr(
                node.this,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            return _ExprInfo(kind=_ValKind.BOOL, has_aggregate=left.has_aggregate)

        if node_type in (exp.And, exp.Or):
            left = self.analyze_expr(
                node.this,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            right = self.analyze_expr(
                node.expression,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            if left.kind != _ValKind.BOOL or right.kind != _ValKind.BOOL:
                raise SQLValidationError(
                    SQLValidationErrorCode.TYPE_MISMATCH,
                    f"Logical {node_type.__name__.upper()} requires BOOLEAN operands.",
                    details={"left_type": left.kind.value, "right_type": right.kind.value},
                )
            return _ExprInfo(
                kind=_ValKind.BOOL,
                has_aggregate=left.has_aggregate or right.has_aggregate,
            )

        if node_type is exp.Not:
            inner = self.analyze_expr(
                node.this,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            if inner.kind != _ValKind.BOOL:
                raise SQLValidationError(
                    SQLValidationErrorCode.TYPE_MISMATCH,
                    f"Logical NOT requires a BOOLEAN operand, got {inner.kind.value}.",
                    details={"operand_type": inner.kind.value},
                )
            return _ExprInfo(kind=_ValKind.BOOL, has_aggregate=inner.has_aggregate)

        if node_type is exp.Case:
            return self._analyze_case(
                node,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )

        if node_type is exp.If:
            return self._analyze_if(
                node,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )

        if node_type in _AGGREGATE_NODE_TYPE_SET:
            return self._analyze_aggregate(
                node,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
            )

        return self._analyze_scalar_function(
            node,
            allow_aggregates=allow_aggregates,
            in_aggregate=in_aggregate,
            order_by_aliases=order_by_aliases,
        )

    def _analyze_arithmetic(
        self,
        node: exp.Expression,
        *,
        allow_aggregates: bool,
        in_aggregate: bool,
        order_by_aliases: dict[str, tuple[str, _ExprInfo, str | None]] | None,
    ) -> _ExprInfo:
        left = self.analyze_expr(
            node.this,
            allow_aggregates=allow_aggregates,
            in_aggregate=in_aggregate,
            order_by_aliases=order_by_aliases,
        )
        right = self.analyze_expr(
            node.expression,
            allow_aggregates=allow_aggregates,
            in_aggregate=in_aggregate,
            order_by_aliases=order_by_aliases,
        )
        for operand in (left, right):
            if operand.kind == _ValKind.IDENTIFIER:
                raise SQLValidationError(
                    SQLValidationErrorCode.TYPE_MISMATCH,
                    "Identifier columns cannot be used in numeric arithmetic expressions.",
                    details={"operand_type": "IDENTIFIER"},
                )
            if operand.kind not in (_ValKind.INT, _ValKind.FLOAT):
                raise SQLValidationError(
                    SQLValidationErrorCode.TYPE_MISMATCH,
                    f"Arithmetic operator '{type(node).__name__}' requires numeric operands, "
                    f"got {operand.kind.value}.",
                    details={"operator": type(node).__name__, "operand_type": operand.kind.value},
                )

        exceeds = left.exceeds_f64_exact_int or right.exceeds_f64_exact_int
        has_agg = left.has_aggregate or right.has_aggregate
        if type(node) is exp.Div:
            if exceeds:
                raise SQLValidationError(
                    SQLValidationErrorCode.PRECISION_POLICY_VIOLATION,
                    "Floating-point division over integer expressions that may exceed float64 "
                    "exact precision (±2^53) is rejected by numerical precision policy.",
                    details={"operator": "Div"},
                )
            return _ExprInfo(kind=_ValKind.FLOAT, has_aggregate=has_agg)

        if left.kind == _ValKind.FLOAT or right.kind == _ValKind.FLOAT:
            if exceeds:
                raise SQLValidationError(
                    SQLValidationErrorCode.PRECISION_POLICY_VIOLATION,
                    "Mixing floating-point values with integer expressions that may exceed "
                    "float64 exact precision (±2^53) is rejected by numerical precision policy.",
                    details={"operator": type(node).__name__},
                )
            return _ExprInfo(kind=_ValKind.FLOAT, has_aggregate=has_agg)

        # Both operands are INT under Add, Sub, or Mul:
        # 1. Exact compile-time constant folding for bounded integer literals.
        if (
            left.is_literal
            and right.is_literal
            and isinstance(left.literal_value, int)
            and isinstance(right.literal_value, int)
        ):
            if type(node) is exp.Add:
                folded = left.literal_value + right.literal_value
            elif type(node) is exp.Sub:
                folded = left.literal_value - right.literal_value
            else:
                folded = left.literal_value * right.literal_value
            if abs(folded) <= _MAX_CONST_FOLD_ABS:
                return _ExprInfo(
                    kind=_ValKind.INT,
                    exceeds_f64_exact_int=abs(folded) > FLOAT64_EXACT_INT_MAX,
                    has_aggregate=has_agg,
                    is_literal=True,
                    literal_value=folded,
                )
            return _ExprInfo(kind=_ValKind.INT, exceeds_f64_exact_int=True, has_aggregate=has_agg)

        # 2. Derived non-literal integer arithmetic (+, -, *) is NOT closed under ±2^53.
        #    Conservatively mark exceeds_f64_exact_int=True so downstream float-based
        #    statistics, float division, float comparisons, and ROUND/FLOOR/CEIL are blocked,
        #    while exact integer selection, MIN, MAX, SUM, COUNT remain allowed.
        return _ExprInfo(kind=_ValKind.INT, exceeds_f64_exact_int=True, has_aggregate=has_agg)

    def _analyze_case(
        self,
        node: exp.Case,
        *,
        allow_aggregates: bool,
        in_aggregate: bool,
        order_by_aliases: dict[str, tuple[str, _ExprInfo, str | None]] | None,
    ) -> _ExprInfo:
        ifs = node.args.get("ifs") or []
        if not ifs:
            raise SQLValidationError(
                SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
                "CASE expression requires at least one WHEN branch.",
            )

        target_info: _ExprInfo | None = None
        if node.this is not None:
            target_info = self.analyze_expr(
                node.this,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )

        result_info: _ExprInfo | None = None
        has_agg = target_info.has_aggregate if target_info is not None else False

        for branch in ifs:
            cond_info = self.analyze_expr(
                branch.this,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            has_agg = has_agg or cond_info.has_aggregate
            if target_info is None:
                if cond_info.kind != _ValKind.BOOL:
                    raise SQLValidationError(
                        SQLValidationErrorCode.TYPE_MISMATCH,
                        f"CASE WHEN condition must be BOOLEAN, got {cond_info.kind.value}.",
                    )
            else:
                _check_comparable(target_info, cond_info, ordered=False, context="CASE WHEN")

            then_expr = branch.args.get("true")
            if then_expr is None:
                raise SQLValidationError(
                    SQLValidationErrorCode.SQL_PARSE_ERROR,
                    "CASE WHEN branch is missing THEN expression.",
                )
            then_info = self.analyze_expr(
                then_expr,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            result_info = (
                then_info
                if result_info is None
                else _merge_compatible_types(result_info, then_info, context="CASE")
            )

        default_expr = node.args.get("default")
        if default_expr is not None:
            default_info = self.analyze_expr(
                default_expr,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            assert result_info is not None
            result_info = _merge_compatible_types(result_info, default_info, context="CASE ELSE")

        assert result_info is not None
        return _ExprInfo(
            kind=result_info.kind,
            exceeds_f64_exact_int=result_info.exceeds_f64_exact_int,
            has_aggregate=has_agg or result_info.has_aggregate,
        )

    def _analyze_if(
        self,
        node: exp.If,
        *,
        allow_aggregates: bool,
        in_aggregate: bool,
        order_by_aliases: dict[str, tuple[str, _ExprInfo, str | None]] | None,
    ) -> _ExprInfo:
        cond = self.analyze_expr(
            node.this,
            allow_aggregates=allow_aggregates,
            in_aggregate=in_aggregate,
            order_by_aliases=order_by_aliases,
        )
        if cond.kind != _ValKind.BOOL:
            raise SQLValidationError(
                SQLValidationErrorCode.TYPE_MISMATCH,
                f"IF condition must be BOOLEAN, got {cond.kind.value}.",
            )
        true_expr = node.args.get("true")
        false_expr = node.args.get("false")
        if true_expr is None or false_expr is None:
            raise SQLValidationError(
                SQLValidationErrorCode.SQL_PARSE_ERROR,
                "IF expression requires both true and false branches.",
            )
        t_info = self.analyze_expr(
            true_expr,
            allow_aggregates=allow_aggregates,
            in_aggregate=in_aggregate,
            order_by_aliases=order_by_aliases,
        )
        f_info = self.analyze_expr(
            false_expr,
            allow_aggregates=allow_aggregates,
            in_aggregate=in_aggregate,
            order_by_aliases=order_by_aliases,
        )
        merged = _merge_compatible_types(t_info, f_info, context="IF")
        return _ExprInfo(
            kind=merged.kind,
            exceeds_f64_exact_int=merged.exceeds_f64_exact_int,
            has_aggregate=cond.has_aggregate or merged.has_aggregate,
        )

    def _analyze_aggregate(
        self,
        node: exp.Expression,
        *,
        allow_aggregates: bool,
        in_aggregate: bool,
    ) -> _ExprInfo:
        node_type = type(node)
        if not allow_aggregates:
            raise SQLValidationError(
                SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
                f"Aggregate function '{node_type.__name__.upper()}' is not permitted "
                "in this clause.",
                details={"function": node_type.__name__.upper()},
            )
        if in_aggregate:
            raise SQLValidationError(
                SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
                "Nested aggregate functions are not permitted.",
                details={"function": node_type.__name__.upper()},
            )

        if node_type is exp.Count:
            arg = node.this
            if arg is None:
                raise SQLValidationError(
                    SQLValidationErrorCode.SQL_PARSE_ERROR,
                    "COUNT requires an argument or '*'.",
                )
            if type(arg) is exp.Star:
                return _ExprInfo(kind=_ValKind.INT, has_aggregate=True)
            if type(arg) is exp.Distinct:
                inner = self.analyze_expr(
                    arg.expressions[0], allow_aggregates=False, in_aggregate=True
                )
                if inner.kind == _ValKind.NULL:
                    raise SQLValidationError(
                        SQLValidationErrorCode.TYPE_MISMATCH,
                        "COUNT(DISTINCT NULL) is not permitted.",
                    )
                return _ExprInfo(kind=_ValKind.INT, has_aggregate=True)
            inner = self.analyze_expr(arg, allow_aggregates=False, in_aggregate=True)
            if inner.kind == _ValKind.NULL:
                raise SQLValidationError(
                    SQLValidationErrorCode.TYPE_MISMATCH,
                    "COUNT(NULL) is not permitted.",
                )
            return _ExprInfo(kind=_ValKind.INT, has_aggregate=True)

        arg = node.this
        if arg is None:
            raise SQLValidationError(
                SQLValidationErrorCode.SQL_PARSE_ERROR,
                f"Aggregate function '{node_type.__name__.upper()}' requires an argument.",
            )
        inner = self.analyze_expr(arg, allow_aggregates=False, in_aggregate=True)

        if node_type in (exp.Min, exp.Max):
            if inner.kind == _ValKind.NULL:
                raise SQLValidationError(
                    SQLValidationErrorCode.TYPE_MISMATCH,
                    f"{node_type.__name__.upper()}(NULL) is not permitted.",
                )
            return _ExprInfo(
                kind=inner.kind,
                exceeds_f64_exact_int=inner.exceeds_f64_exact_int,
                has_aggregate=True,
            )

        if inner.kind == _ValKind.IDENTIFIER:
            raise SQLValidationError(
                SQLValidationErrorCode.TYPE_MISMATCH,
                f"Numeric aggregate '{node_type.__name__.upper()}' is not permitted on "
                "identifier columns.",
                details={"function": node_type.__name__.upper(), "operand_type": "IDENTIFIER"},
            )
        if inner.kind not in (_ValKind.INT, _ValKind.FLOAT):
            raise SQLValidationError(
                SQLValidationErrorCode.TYPE_MISMATCH,
                f"Aggregate '{node_type.__name__.upper()}' requires a numeric expression, "
                f"got {inner.kind.value}.",
                details={
                    "function": node_type.__name__.upper(),
                    "operand_type": inner.kind.value,
                },
            )

        if node_type is exp.Sum:
            # SUM over integers returns HUGEINT in DuckDB and can exceed ±2^53 even when
            # individual row inputs fit within ±2^53. Mark conservatively so downstream
            # float division (e.g. SUM(int_col) / COUNT(*)) or float mixing is blocked.
            return _ExprInfo(
                kind=inner.kind,
                exceeds_f64_exact_int=(inner.kind == _ValKind.INT),
                has_aggregate=True,
            )

        if node_type in _FLOAT_CAST_AGG_TYPE_SET:
            if inner.exceeds_f64_exact_int:
                raise SQLValidationError(
                    SQLValidationErrorCode.PRECISION_POLICY_VIOLATION,
                    f"Float-based aggregate '{node_type.__name__.upper()}' is blocked for "
                    "expressions that may exceed float64 exact integer precision (±2^53).",
                    details={"function": node_type.__name__.upper()},
                )
            if node_type in (exp.Stddev, exp.StddevSamp):
                self._add_precision_note(_STDDEV_CANCELLATION_NOTE)
            return _ExprInfo(kind=_ValKind.FLOAT, has_aggregate=True)

        raise SQLValidationError(
            SQLValidationErrorCode.UNSUPPORTED_FUNCTION,
            f"Unsupported aggregate function '{node_type.__name__}'.",
        )

    def _analyze_scalar_function(
        self,
        node: exp.Expression,
        *,
        allow_aggregates: bool,
        in_aggregate: bool,
        order_by_aliases: dict[str, tuple[str, _ExprInfo, str | None]] | None,
    ) -> _ExprInfo:
        node_type = type(node)

        if node_type is exp.Abs:
            inner = self.analyze_expr(
                node.this,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            if inner.kind == _ValKind.IDENTIFIER:
                raise SQLValidationError(
                    SQLValidationErrorCode.TYPE_MISMATCH,
                    "ABS cannot be applied to identifier columns.",
                )
            if inner.kind not in (_ValKind.INT, _ValKind.FLOAT):
                raise SQLValidationError(
                    SQLValidationErrorCode.TYPE_MISMATCH,
                    f"ABS requires a numeric expression, got {inner.kind.value}.",
                )
            abs_lit = (
                abs(inner.literal_value)
                if inner.is_literal and isinstance(inner.literal_value, (int, float))
                else None
            )
            return _ExprInfo(
                kind=inner.kind,
                exceeds_f64_exact_int=inner.exceeds_f64_exact_int,
                has_aggregate=inner.has_aggregate,
                is_literal=inner.is_literal,
                literal_value=abs_lit,
            )

        if node_type in (exp.Round, exp.Floor, exp.Ceil):
            inner = self.analyze_expr(
                node.this,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            if inner.kind == _ValKind.IDENTIFIER:
                raise SQLValidationError(
                    SQLValidationErrorCode.TYPE_MISMATCH,
                    f"{node_type.__name__.upper()} cannot be applied to identifier columns.",
                )
            if inner.kind not in (_ValKind.INT, _ValKind.FLOAT):
                raise SQLValidationError(
                    SQLValidationErrorCode.TYPE_MISMATCH,
                    f"{node_type.__name__.upper()} requires a numeric expression, "
                    f"got {inner.kind.value}.",
                )
            if inner.exceeds_f64_exact_int:
                raise SQLValidationError(
                    SQLValidationErrorCode.PRECISION_POLICY_VIOLATION,
                    f"{node_type.__name__.upper()} is blocked on integer expressions that may "
                    "exceed float64 exact precision (±2^53).",
                    details={"function": node_type.__name__.upper()},
                )
            if node_type is exp.Round:
                decimals = node.args.get("decimals")
                if decimals is not None:
                    dec_info = self.analyze_expr(
                        decimals,
                        allow_aggregates=False,
                        in_aggregate=in_aggregate,
                    )
                    if (
                        dec_info.kind != _ValKind.INT
                        or not dec_info.is_literal
                        or not isinstance(dec_info.literal_value, int)
                        or not (-15 <= dec_info.literal_value <= 15)
                    ):
                        raise SQLValidationError(
                            SQLValidationErrorCode.TYPE_MISMATCH,
                            "ROUND precision argument must be an integer literal "
                            "between -15 and 15.",
                        )
            # DuckDB FLOOR/CEIL convert integers to DOUBLE; classify conservatively as FLOAT.
            return _ExprInfo(kind=_ValKind.FLOAT, has_aggregate=inner.has_aggregate)

        if node_type in (exp.Lower, exp.Upper, exp.Trim):
            inner = self.analyze_expr(
                node.this,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            if inner.kind not in (_ValKind.STR, _ValKind.IDENTIFIER):
                raise SQLValidationError(
                    SQLValidationErrorCode.TYPE_MISMATCH,
                    f"{node_type.__name__.upper()} requires a string expression, "
                    f"got {inner.kind.value}.",
                )
            if node_type is exp.Trim and node.expression is not None:
                chars_info = self.analyze_expr(
                    node.expression,
                    allow_aggregates=False,
                    in_aggregate=in_aggregate,
                )
                if chars_info.kind != _ValKind.STR or not chars_info.is_literal:
                    raise SQLValidationError(
                        SQLValidationErrorCode.TYPE_MISMATCH,
                        "Optional second argument to TRIM must be a string literal.",
                    )
            return _ExprInfo(kind=_ValKind.STR, has_aggregate=inner.has_aggregate)

        if node_type is exp.Length:
            inner = self.analyze_expr(
                node.this,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            if inner.kind not in (_ValKind.STR, _ValKind.IDENTIFIER):
                raise SQLValidationError(
                    SQLValidationErrorCode.TYPE_MISMATCH,
                    f"LENGTH requires a string expression, got {inner.kind.value}.",
                )
            return _ExprInfo(kind=_ValKind.INT, has_aggregate=inner.has_aggregate)

        if node_type is exp.Coalesce:
            args: list[exp.Expression] = []
            if node.this is not None:
                args.append(node.this)
            args.extend(node.expressions)
            if len(args) < 2:
                raise SQLValidationError(
                    SQLValidationErrorCode.SQL_PARSE_ERROR,
                    "COALESCE requires at least two arguments.",
                )
            acc = self.analyze_expr(
                args[0],
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            for item in args[1:]:
                nxt = self.analyze_expr(
                    item,
                    allow_aggregates=allow_aggregates,
                    in_aggregate=in_aggregate,
                    order_by_aliases=order_by_aliases,
                )
                acc = _merge_compatible_types(acc, nxt, context="COALESCE")
            return acc

        if node_type is exp.Nullif:
            if node.this is None or node.expression is None:
                raise SQLValidationError(
                    SQLValidationErrorCode.SQL_PARSE_ERROR,
                    "NULLIF requires exactly two arguments.",
                )
            left = self.analyze_expr(
                node.this,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            right = self.analyze_expr(
                node.expression,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            _check_comparable(left, right, ordered=False, context="NULLIF")
            return _ExprInfo(
                kind=left.kind,
                exceeds_f64_exact_int=left.exceeds_f64_exact_int,
                has_aggregate=left.has_aggregate or right.has_aggregate,
            )

        if node_type is exp.Extract:
            part_node = node.this
            if type(part_node) is not exp.Var:
                raise SQLValidationError(
                    SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
                    "EXTRACT requires an allowlisted date/time part keyword.",
                )
            part = part_node.name.upper()
            target = self.analyze_expr(
                node.expression,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            if target.kind == _ValKind.DATE:
                allowed = ALLOWED_DATE_EXTRACT_PARTS
            elif target.kind in (_ValKind.TIMESTAMP, _ValKind.TIMESTAMPTZ):
                allowed = ALLOWED_DATE_EXTRACT_PARTS | ALLOWED_TIME_EXTRACT_PARTS
            else:
                raise SQLValidationError(
                    SQLValidationErrorCode.TYPE_MISMATCH,
                    f"EXTRACT requires a DATE, TIMESTAMP, or TIMESTAMPTZ expression, "
                    f"got {target.kind.value}.",
                )
            if part not in allowed:
                raise SQLValidationError(
                    SQLValidationErrorCode.TYPE_MISMATCH,
                    f"EXTRACT part is not permitted for {target.kind.value}.",
                    details={"target_type": target.kind.value},
                )
            return _ExprInfo(kind=_ValKind.INT, has_aggregate=target.has_aggregate)

        if node_type in (exp.TimestampTrunc, exp.DateTrunc):
            unit_node = node.args.get("unit")
            if type(unit_node) is exp.Var:
                unit = unit_node.name.lower()
            elif type(unit_node) is exp.Literal and unit_node.is_string:
                unit = str(unit_node.this).lower()
            else:
                raise SQLValidationError(
                    SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
                    "DATE_TRUNC requires a literal date/time truncation unit.",
                )
            target = self.analyze_expr(
                node.this,
                allow_aggregates=allow_aggregates,
                in_aggregate=in_aggregate,
                order_by_aliases=order_by_aliases,
            )
            if target.kind == _ValKind.DATE:
                allowed = ALLOWED_DATE_TRUNC_UNITS
            elif target.kind in (_ValKind.TIMESTAMP, _ValKind.TIMESTAMPTZ):
                allowed = ALLOWED_DATE_TRUNC_UNITS | ALLOWED_TIME_TRUNC_UNITS
            else:
                raise SQLValidationError(
                    SQLValidationErrorCode.TYPE_MISMATCH,
                    f"DATE_TRUNC requires a DATE, TIMESTAMP, or TIMESTAMPTZ expression, "
                    f"got {target.kind.value}.",
                )
            if unit not in allowed:
                raise SQLValidationError(
                    SQLValidationErrorCode.TYPE_MISMATCH,
                    f"DATE_TRUNC unit is not permitted for {target.kind.value}.",
                    details={"target_type": target.kind.value},
                )
            out_kind = _ValKind.TIMESTAMP if target.kind == _ValKind.DATE else target.kind
            return _ExprInfo(kind=out_kind, has_aggregate=target.has_aggregate)

        raise SQLValidationError(
            SQLValidationErrorCode.UNSUPPORTED_FUNCTION,
            f"Unsupported scalar expression '{node_type.__name__}'.",
            details={"construct": node_type.__name__},
        )


def _validate_from_clause(
    stmt: exp.Select,
    schema: DatasetSchema,
) -> tuple[str, str | None]:
    """Validate and canonicalize the single FROM table reference against DatasetSchema."""
    from_clause = stmt.args.get("from_")
    if from_clause is None or type(from_clause) is not exp.From:
        raise SQLValidationError(
            SQLValidationErrorCode.UNAUTHORIZED_TABLE,
            "Queries must explicitly select FROM the registered dataset table.",
        )

    table = from_clause.this
    if type(table) is not exp.Table:
        raise SQLValidationError(
            SQLValidationErrorCode.UNAUTHORIZED_TABLE,
            "Only direct table references to the registered dataset are permitted in FROM.",
        )
    if type(table.this) is not exp.Identifier:
        raise SQLValidationError(
            SQLValidationErrorCode.UNAUTHORIZED_TABLE,
            "External file paths and table-valued expressions are not permitted in FROM.",
        )
    if table.db or table.catalog:
        raise SQLValidationError(
            SQLValidationErrorCode.UNAUTHORIZED_TABLE,
            "Schema- or catalog-qualified table references are not permitted.",
        )

    if table.this.name.lower() != schema.table_name.lower():
        raise SQLValidationError(
            SQLValidationErrorCode.UNAUTHORIZED_TABLE,
            "Access to the requested table is not authorized; only the registered dataset "
            "table may be queried.",
            details={"authorized_table": schema.table_name},
        )

    table.set("this", exp.Identifier(this=schema.table_name, quoted=True))

    table_alias: str | None = None
    alias_node = table.args.get("alias")
    if alias_node is not None:
        if type(alias_node) is not exp.TableAlias or alias_node.args.get("columns"):
            raise SQLValidationError(
                SQLValidationErrorCode.INVALID_ALIAS,
                "Only simple table aliases without column lists are supported.",
            )
        alias_ident = alias_node.this
        if type(alias_ident) is not exp.Identifier or not alias_ident.name.strip():
            raise SQLValidationError(
                SQLValidationErrorCode.INVALID_ALIAS,
                "Table alias must be a non-empty identifier.",
            )
        table_alias = alias_ident.name
        alias_node.set("this", exp.Identifier(this=table_alias, quoted=True))

    allowed_qualifier = table_alias if table_alias is not None else schema.table_name
    return allowed_qualifier, table_alias


def _expand_select_wildcards(
    stmt: exp.Select,
    schema: DatasetSchema,
    cfg: SQLValidationConfig,
    *,
    allowed_qualifier: str,
    table_alias: str | None,
    max_result_columns: int | None,
) -> bool:
    """Expand SELECT * or SELECT alias.* strictly to authorized schema columns.

    Returns True when at least one wildcard was expanded.
    """
    max_cols = cfg.max_selected_expressions
    if max_result_columns is not None:
        max_cols = min(max_cols, max_result_columns)

    had_wildcard = False
    expanded: list[exp.Expression] = []
    for expr in stmt.expressions:
        is_bare_star = type(expr) is exp.Star
        is_qual_star = type(expr) is exp.Column and type(expr.this) is exp.Star
        if is_bare_star or is_qual_star:
            had_wildcard = True
            if not cfg.allow_select_star:
                raise SQLValidationError(
                    SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
                    "SELECT * is disabled by the active SQL validation configuration.",
                )
            if is_qual_star:
                assert isinstance(expr, exp.Column)
                if expr.args.get("db") or expr.args.get("catalog"):
                    raise SQLValidationError(
                        SQLValidationErrorCode.UNAUTHORIZED_TABLE,
                        "Schema- or catalog-qualified wildcards are not permitted.",
                    )
                if expr.table.lower() != allowed_qualifier.lower():
                    raise SQLValidationError(
                        SQLValidationErrorCode.UNAUTHORIZED_TABLE,
                        "Unauthorized table qualifier in wildcard expansion.",
                        details={"authorized_qualifier": allowed_qualifier},
                    )
            for reg_col in schema.columns:
                qual_ident = (
                    exp.Identifier(this=table_alias, quoted=True)
                    if table_alias is not None
                    else None
                )
                expanded.append(
                    exp.Column(
                        this=exp.Identifier(this=reg_col.name, quoted=True),
                        table=qual_ident,
                    )
                )
        else:
            expanded.append(expr)

    if not expanded:
        raise SQLValidationError(
            SQLValidationErrorCode.SQL_PARSE_ERROR,
            "SELECT clause must project at least one expression.",
        )
    if len(expanded) > max_cols:
        raise SQLValidationError(
            SQLValidationErrorCode.COMPLEXITY_LIMIT_EXCEEDED,
            f"Query selects {len(expanded)} expressions, exceeding maximum of {max_cols}.",
            details={"selected_expressions": len(expanded), "max_selected_expressions": max_cols},
        )
    stmt.set("expressions", expanded)
    return had_wildcard


def _validate_limit_clause(
    stmt: exp.Select,
    cfg: SQLValidationConfig,
    *,
    max_result_rows: int | None,
) -> tuple[int | None, int]:
    """Validate optional bounded LIMIT and determine effective_max_rows without rewriting SQL."""
    bound = cfg.max_query_limit
    if max_result_rows is not None:
        bound = min(bound, max_result_rows)

    limit_node = stmt.args.get("limit")
    if limit_node is None:
        return None, bound

    expr = limit_node.expression
    if type(expr) is exp.Neg and type(expr.this) is exp.Literal and not expr.this.is_string:
        raise SQLValidationError(
            SQLValidationErrorCode.SQL_LIMIT_EXCEEDED,
            "LIMIT must be a positive integer (>= 1).",
            details={"max_query_limit": bound},
        )
    if type(expr) is not exp.Literal or expr.is_string:
        raise SQLValidationError(
            SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
            "LIMIT must be a positive integer literal.",
        )
    raw = str(expr.this)
    if "." in raw or "e" in raw.lower():
        raise SQLValidationError(
            SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
            "LIMIT must be a positive integer literal.",
        )
    try:
        limit_val = int(raw)
    except ValueError as exc:
        raise SQLValidationError(
            SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
            "LIMIT must be a positive integer literal.",
        ) from exc

    if limit_val <= 0:
        raise SQLValidationError(
            SQLValidationErrorCode.SQL_LIMIT_EXCEEDED,
            "LIMIT must be a positive integer (>= 1).",
            details={"requested_limit": limit_val, "max_query_limit": bound},
        )
    if limit_val > bound:
        raise SQLValidationError(
            SQLValidationErrorCode.SQL_LIMIT_EXCEEDED,
            f"Requested LIMIT {limit_val} exceeds the maximum allowed limit of {bound}.",
            details={"requested_limit": limit_val, "max_query_limit": bound},
        )
    return limit_val, limit_val


def _validate_ast_once(
    sql: str,
    schema: DatasetSchema,
    cfg: SQLValidationConfig,
    *,
    max_result_rows: int | None = None,
    max_result_columns: int | None = None,
    max_ast_nodes_override: int | None = None,
    enforce_length_limit: bool = True,
) -> _ValidationPassResult:
    """Execute one full parse + AST + schema + type + precision + canonicalization pass."""
    if not isinstance(sql, str):
        raise SQLValidationError(
            SQLValidationErrorCode.SQL_PARSE_ERROR,
            "SQL input must be a string.",
        )
    if "\x00" in sql:
        raise SQLValidationError(
            SQLValidationErrorCode.SQL_PARSE_ERROR,
            "SQL input must not contain NUL bytes.",
        )
    if not sql.strip():
        raise SQLValidationError(
            SQLValidationErrorCode.EMPTY_SQL,
            "SQL input must not be empty.",
        )
    if enforce_length_limit and len(sql) > cfg.max_sql_length:
        raise SQLValidationError(
            SQLValidationErrorCode.SQL_TOO_LONG,
            f"SQL input length ({len(sql)} characters) exceeds maximum of "
            f"{cfg.max_sql_length} characters.",
            details={"sql_length": len(sql), "max_sql_length": cfg.max_sql_length},
        )

    try:
        parsed_statements = sqlglot.parse(
            sql,
            read=SQL_DIALECT,
            error_level=sqlglot.ErrorLevel.RAISE,
        )
    except RecursionError as exc:
        raise SQLValidationError(
            SQLValidationErrorCode.COMPLEXITY_LIMIT_EXCEEDED,
            "SQL expression nesting exceeded parser recursion limits.",
        ) from exc
    except SqlglotError as exc:
        raise SQLValidationError(
            SQLValidationErrorCode.SQL_PARSE_ERROR,
            "SQL syntax could not be parsed under the DuckDB dialect.",
        ) from exc

    non_empty = [s for s in parsed_statements if s is not None]
    if not non_empty:
        raise SQLValidationError(
            SQLValidationErrorCode.EMPTY_SQL,
            "SQL input contains no executable statement.",
        )
    if len(non_empty) > 1 or (len(parsed_statements) > 2) or (parsed_statements[0] is None):
        raise SQLValidationError(
            SQLValidationErrorCode.MULTIPLE_STATEMENTS,
            "Only a single SQL statement is permitted.",
            details={"statement_count": len(non_empty)},
        )

    root = non_empty[0]
    if type(root) is not exp.Select:
        raise SQLValidationError(
            SQLValidationErrorCode.UNSUPPORTED_STATEMENT,
            f"Only read-only SELECT statements are permitted; got '{type(root).__name__}'.",
            details={"statement_type": type(root).__name__},
        )

    node_count, max_depth, function_call_count = _walk_and_check_ast(
        root,
        cfg,
        max_ast_nodes_override=max_ast_nodes_override,
    )

    allowed_qualifier, table_alias = _validate_from_clause(root, schema)

    had_wildcard = _expand_select_wildcards(
        root,
        schema,
        cfg,
        allowed_qualifier=allowed_qualifier,
        table_alias=table_alias,
        max_result_columns=max_result_columns,
    )

    analyzer = _QueryAnalyzer(
        stmt=root,
        schema=schema,
        cfg=cfg,
        allowed_qualifier=allowed_qualifier,
        table_alias=table_alias,
    )

    # 1. Validate WHERE clause (boolean, no aggregates).
    where_clause = root.args.get("where")
    if where_clause is not None:
        where_info = analyzer.analyze_expr(where_clause.this, allow_aggregates=False)
        if where_info.kind != _ValKind.BOOL:
            raise SQLValidationError(
                SQLValidationErrorCode.TYPE_MISMATCH,
                f"WHERE clause must evaluate to BOOLEAN, got {where_info.kind.value}.",
                details={"clause": "WHERE", "actual_type": where_info.kind.value},
            )

    # 2. Validate GROUP BY clause (no aggregates, no positional literals, bounded count).
    group_clause = root.args.get("group")
    if group_clause is not None:
        group_exprs = group_clause.expressions
        if len(group_exprs) > cfg.max_group_by_expressions:
            raise SQLValidationError(
                SQLValidationErrorCode.COMPLEXITY_LIMIT_EXCEEDED,
                f"GROUP BY contains {len(group_exprs)} expressions, exceeding maximum of "
                f"{cfg.max_group_by_expressions}.",
                details={
                    "group_by_expressions": len(group_exprs),
                    "max_group_by_expressions": cfg.max_group_by_expressions,
                },
            )
        for gexpr in group_exprs:
            if type(_unwrap_parens(gexpr)) is exp.Literal:
                raise SQLValidationError(
                    SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
                    "Positional or literal GROUP BY references are not permitted; specify "
                    "explicit column expressions.",
                    details={"clause": "GROUP BY"},
                )
            analyzer.analyze_expr(gexpr, allow_aggregates=False)

    # 3. Validate SELECT projections, aliases, and paren-normalized output collisions.
    output_columns: list[str] = []
    seen_output_lower: set[str] = set()
    order_by_aliases: dict[str, tuple[str, _ExprInfo, str | None]] = {}

    for proj in root.expressions:
        if type(proj) is exp.Alias:
            alias_ident = proj.args.get("alias")
            if type(alias_ident) is not exp.Identifier or not alias_ident.name.strip():
                raise SQLValidationError(
                    SQLValidationErrorCode.INVALID_ALIAS,
                    "Column alias must be a non-empty identifier.",
                )
            alias_name = alias_ident.name
            proj.set("alias", exp.Identifier(this=alias_name, quoted=True))
            inner_expr = proj.this
            expr_info = analyzer.analyze_expr(inner_expr, allow_aggregates=True)
            unwrapped_inner = _unwrap_parens(inner_expr)
            source_col_name = unwrapped_inner.name if type(unwrapped_inner) is exp.Column else None
            out_name = alias_name
            lower_key = out_name.lower()
            if lower_key in seen_output_lower:
                raise SQLValidationError(
                    SQLValidationErrorCode.ALIAS_COLLISION,
                    "Duplicate or case-insensitively colliding output column name.",
                    details={"clause": "SELECT"},
                )
            seen_output_lower.add(lower_key)
            output_columns.append(out_name)
            order_by_aliases[lower_key] = (alias_name, expr_info, source_col_name)
        else:
            expr_info = analyzer.analyze_expr(proj, allow_aggregates=True)
            unwrapped_proj = _unwrap_parens(proj)
            if type(unwrapped_proj) is exp.Column:
                out_name = unwrapped_proj.name
            else:
                out_name = unwrapped_proj.sql(dialect=SQL_DIALECT, identify=True, comments=False)
            lower_key = out_name.lower()
            if lower_key in seen_output_lower:
                raise SQLValidationError(
                    SQLValidationErrorCode.ALIAS_COLLISION,
                    "Duplicate or case-insensitively colliding projected output; "
                    "provide distinct column aliases.",
                    details={"clause": "SELECT"},
                )
            seen_output_lower.add(lower_key)
            output_columns.append(out_name)

    # 4. Validate HAVING clause (boolean, aggregates allowed).
    having_clause = root.args.get("having")
    if having_clause is not None:
        having_info = analyzer.analyze_expr(having_clause.this, allow_aggregates=True)
        if having_info.kind != _ValKind.BOOL:
            raise SQLValidationError(
                SQLValidationErrorCode.TYPE_MISMATCH,
                f"HAVING clause must evaluate to BOOLEAN, got {having_info.kind.value}.",
                details={"clause": "HAVING", "actual_type": having_info.kind.value},
            )

    # 5. Validate ORDER BY clause (no positional literals, safe alias/column resolution).
    order_clause = root.args.get("order")
    if order_clause is not None:
        for ordered_node in order_clause.expressions:
            target = ordered_node.this if type(ordered_node) is exp.Ordered else ordered_node
            if type(_unwrap_parens(target)) is exp.Literal:
                raise SQLValidationError(
                    SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
                    "Positional or literal ORDER BY references are not permitted; specify "
                    "explicit column names or output aliases.",
                    details={"clause": "ORDER BY"},
                )
            analyzer.analyze_expr(
                target,
                allow_aggregates=True,
                order_by_aliases=order_by_aliases,
            )

    # 6. Validate bounded LIMIT without rewriting aggregation semantics.
    explicit_limit, effective_max_rows = _validate_limit_clause(
        root,
        cfg,
        max_result_rows=max_result_rows,
    )

    # Generate comment-free canonical DuckDB SQL directly from the validated AST.
    approved_sql = root.sql(dialect=SQL_DIALECT, identify=True, comments=False)

    return _ValidationPassResult(
        approved_sql=approved_sql,
        table_name=schema.table_name,
        referenced_columns=list(analyzer.referenced_columns),
        output_columns=output_columns,
        explicit_limit=explicit_limit,
        effective_max_rows=effective_max_rows,
        ast_node_count=node_count,
        ast_max_depth=max_depth,
        function_call_count=function_call_count,
        precision_limitations=analyzer.precision_limitations,
        warnings=analyzer.warnings,
        had_wildcard_expansion=had_wildcard,
    )


def validate_sql(
    sql: str,
    schema: DatasetSchema,
    *,
    config: SQLValidationConfig | None = None,
    max_result_rows: int | None = None,
    max_result_columns: int | None = None,
) -> ValidatedQuery:
    """Validate candidate DuckDB SQL and perform single-pass canonical SQL round-trip verification.

    Returns an immutable `ValidatedQuery` containing comment-free canonical DuckDB SQL generated
    directly from the validated AST. Raises `SQLValidationError` with a stable
    `SQLValidationErrorCode` on any violation.
    """
    cfg = config or SQLValidationConfig()

    pass1 = _validate_ast_once(
        sql,
        schema,
        cfg,
        max_result_rows=max_result_rows,
        max_result_columns=max_result_columns,
    )

    # Single non-recursive round-trip verification over generated canonical SQL:
    # ensures SQLGlot's DuckDB generator did not emit unauthorized constructs/functions or
    # alter schema/type/limit semantics.
    roundtrip_node_cap = (
        cfg.max_ast_nodes + (3 * len(schema.columns))
        if pass1.had_wildcard_expansion
        else cfg.max_ast_nodes
    )
    try:
        pass2 = _validate_ast_once(
            pass1.approved_sql,
            schema,
            cfg,
            max_result_rows=max_result_rows,
            max_result_columns=max_result_columns,
            max_ast_nodes_override=roundtrip_node_cap,
            enforce_length_limit=not pass1.had_wildcard_expansion,
        )
    except SQLValidationError as exc:
        raise SQLValidationError(
            SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
            "Canonical SQL failed round-trip policy verification.",
            details={"roundtrip_error_code": exc.code},
        ) from exc

    if (
        pass2.approved_sql != pass1.approved_sql
        or pass2.table_name != pass1.table_name
        or set(pass2.referenced_columns) != set(pass1.referenced_columns)
        or pass2.output_columns != pass1.output_columns
        or pass2.explicit_limit != pass1.explicit_limit
        or pass2.effective_max_rows != pass1.effective_max_rows
    ):
        raise SQLValidationError(
            SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
            "Canonical SQL round-trip verification detected a representation mismatch.",
            details={"reason": "canonical_mismatch"},
        )

    validation_metadata = ValidationMetadata(
        policy_version=SQL_POLICY_VERSION,
        dialect=SQL_DIALECT,
        max_sql_length=cfg.max_sql_length,
        max_ast_nodes=cfg.max_ast_nodes,
        max_ast_depth=cfg.max_ast_depth,
        max_selected_expressions=cfg.max_selected_expressions,
        max_query_limit=cfg.max_query_limit,
        explicit_limit=pass2.explicit_limit,
        effective_max_rows=pass2.effective_max_rows,
        referenced_tables=[pass2.table_name],
        referenced_columns=list(pass2.referenced_columns),
    )

    return ValidatedQuery(
        approved_sql=pass2.approved_sql,
        dialect=SQL_DIALECT,
        policy_version=SQL_POLICY_VERSION,
        dataset_fingerprint=schema.dataset_fingerprint,
        table_name=pass2.table_name,
        referenced_columns=list(pass2.referenced_columns),
        output_columns=pass2.output_columns,
        explicit_limit=pass2.explicit_limit,
        effective_max_rows=pass2.effective_max_rows,
        ast_node_count=pass1.ast_node_count,
        ast_max_depth=pass1.ast_max_depth,
        function_call_count=pass1.function_call_count,
        validation_metadata=validation_metadata,
        precision_limitations=pass2.precision_limitations,
        warnings=pass2.warnings,
    )


def execute_validated_sql(
    session: AnalyticalSession,
    sql: str,
    *,
    validation_config: SQLValidationConfig | None = None,
) -> EvidenceRecord:
    """Validate candidate SQL against the active session and execute ONLY the approved SQL.

    Security contract:
    - Always re-validates candidate SQL against a fresh snapshot of `session.schema` and
      `session.config`.
    - Does NOT accept a caller-supplied `ValidatedQuery` and exposes NO validation-bypass flag.
    - Executes strictly `validated.approved_sql` after single-pass canonical round-trip checks.
    - Restricted to controlled internal development use; not a standalone OS security sandbox.
    """
    validated = validate_sql(
        sql,
        session.schema,
        config=validation_config,
        max_result_rows=session.config.max_result_rows,
        max_result_columns=session.config.max_result_columns,
    )
    return session._execute_trusted_sql(
        validated.approved_sql,
        operation_type="validated_sql",
        max_rows_override=validated.effective_max_rows,
        extra_warnings=validated.warnings,
        extra_precision_notes=validated.precision_limitations,
        validation=validated.validation_metadata,
    )
