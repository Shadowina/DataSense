"""Deterministic evidence verification against authoritative AnalyticalToolContext records.

Design & Truth Guarantees (Phase 2.4.5):
- **Zero CrewAI imports**.
- **Authoritative evidence only**: Reads retained `EvidenceRecord` defensive snapshots exclusively
  from `AnalyticalToolContext.get_evidence(evidence_id)` — NEVER from model-visible JSON tool
  previews or unverified narrative text. Preview clipping (`max_llm_cell_chars`, `max_llm_rows`,
  `preview_truncated`) never replaces authoritative truth.
- **Supported claim types**:
  1. `scalar_value`: Single-row, non-truncated evidence result (`len(rows) == 1`, `truncated=False`,
     `row_index == 0`).
  2. `tabular_cell`: Exact `(row_index, column)` lookup, with optional `row_key_column` /
     `row_key_value` verification requiring exact typed match and uniqueness across returned rows.
  3. `top_ranked_cell`: Top-ranked (`row_index == 0`) claim requiring ALL of:
     - `result.truncated is False` (complete result under query policy),
     - Explicit SQL `ORDER BY` clause parsed via SQLGlot whose primary ordering expression matches
       `claim.column` (by alias/column name or underlying projected expression) and whose direction
       matches `claim.rank_direction`,
     - Non-null ranked value (and no invalidating precision limitation on the evidence),
     - Consistency across all returned non-null rows in the authoritative result (row 0 achieves
       the claimed extremum),
     - Optional unique `row_key_column` / `row_key_value` match when specified.
- **Strict typed comparison**:
  - `bool` is never treated as `int`.
  - `int`, `exact_int_string`, `decimal_string` (via `Decimal`), `bool`, `str`, `iso_date`,
    `iso_datetime` (via ISO-8601 parsing with matching tz-awareness), and `null` require exact
    typed equality matching the column's `json_representation`.
  - `float` requires finite values and uses explicit bounded `math.isclose(..., rel_tol=...,
    abs_tol=...)` ONLY on `float` (or float-valued `mixed`) columns — never on `exact_int_string`
    or `decimal_string`.
- **Segregated narrative & deterministic rendering**:
  - Every `VerifiedAnalyticalFinding` carries a deterministically rendered `rendered_statement`
    constructed from verified fields and `evidence_id`.
  - `unverified_model_narrative` is preserved separately as an explicitly unverified field.
  - Truncation, warning, and precision-limitation caveats from cited evidence are deterministically
    propagated to `VerifiedInvestigationOutcome.limitations`.
- **Honest scope**: Verification checks factual alignment against authoritative DuckDB results for
  supported claim types only; it does NOT certify statistical methodology or causal inference.
"""

from __future__ import annotations

import math
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any

import sqlglot
from sqlglot import exp

from datasense.analytics.models import EvidenceRecord, ResultColumn
from datasense.orchestration.exceptions import (
    OrchestrationInputError,
    OrchestrationVerificationError,
)
from datasense.orchestration.investigation_models import (
    MAX_INVESTIGATION_LIMITATION_LENGTH,
    MAX_INVESTIGATION_LIMITATIONS,
    MAX_RENDERED_STATEMENT_LENGTH,
    VERIFICATION_SCOPE_NOTICE,
    CandidateEvidenceClaim,
    CandidateInvestigationOutput,
    ClaimType,
    ClaimValueType,
    EvidenceReferenceSummary,
    InvestigationConfig,
    RankingScope,
    VerifiedAnalyticalFinding,
    VerifiedInvestigationOutcome,
    revalidate_candidate_output,
    revalidate_investigation_config,
)
from datasense.tools.context import AnalyticalToolContext


def _fail_verification(
    reason: str,
    message: str,
    *,
    claim_index: int | None = None,
) -> OrchestrationVerificationError:
    details: dict[str, Any] = {"reason": reason}
    if claim_index is not None:
        details["claim_index"] = claim_index
    err = OrchestrationVerificationError(message, details=details)
    err.__cause__ = None
    err.__context__ = None
    return err


_DESCRIPTIVE_STATS_COLUMN_ALIASES: dict[str, str] = {
    "min": "min_val",
    "max": "max_val",
    "mean": "mean_val",
    "median": "median_val",
    "std": "std_val",
    "q25": "q25_val",
    "q75": "q75_val",
}


def _find_result_column(evidence: EvidenceRecord, column_name: str) -> ResultColumn | None:
    for col in evidence.result.columns:
        if col.name == column_name:
            return col
    if evidence.operation_type == "filtered_descriptive_stats":
        mapped = _DESCRIPTIVE_STATS_COLUMN_ALIASES.get(column_name)
        if mapped is not None:
            for col in evidence.result.columns:
                if col.name == mapped:
                    return col
    return None


def _compare_typed_value(
    *,
    value_type: ClaimValueType,
    claimed_value: Any,
    actual_value: Any,
    column_meta: ResultColumn,
    config: InvestigationConfig,
) -> bool:
    """Strictly compare claimed value against authoritative EvidenceRecord cell value."""
    rep = column_meta.json_representation

    if value_type is ClaimValueType.NULL:
        return claimed_value is None and actual_value is None

    if actual_value is None:
        return False

    if value_type is ClaimValueType.BOOL:
        if rep not in ("bool", "mixed"):
            return False
        return (
            isinstance(actual_value, bool)
            and isinstance(claimed_value, bool)
            and (claimed_value is actual_value)
        )

    if value_type is ClaimValueType.INT:
        if rep not in ("int", "mixed"):
            return False
        if isinstance(actual_value, bool) or not isinstance(actual_value, int):
            return False
        if isinstance(claimed_value, bool) or not isinstance(claimed_value, int):
            return False
        return claimed_value == actual_value

    if value_type is ClaimValueType.EXACT_INT_STRING:
        if rep != "exact_int_string":
            return False
        return (
            isinstance(actual_value, str)
            and isinstance(claimed_value, str)
            and (claimed_value == actual_value)
        )

    if value_type is ClaimValueType.DECIMAL_STRING:
        if rep != "decimal_string":
            return False
        if not isinstance(actual_value, str) or not isinstance(claimed_value, str):
            return False
        try:
            d_claimed = Decimal(claimed_value)
            d_actual = Decimal(actual_value)
        except InvalidOperation:
            return False
        if not (d_claimed.is_finite() and d_actual.is_finite()):
            return False
        return d_claimed == d_actual

    if value_type is ClaimValueType.FLOAT:
        if rep not in ("float", "mixed"):
            return False
        if isinstance(actual_value, bool) or not isinstance(actual_value, (int, float)):
            return False
        if rep == "mixed" and not isinstance(actual_value, float):
            return False
        if isinstance(claimed_value, bool) or not isinstance(claimed_value, (int, float)):
            return False
        f_actual = float(actual_value)
        f_claimed = float(claimed_value)
        if not (math.isfinite(f_actual) and math.isfinite(f_claimed)):
            return False
        return math.isclose(
            f_claimed,
            f_actual,
            rel_tol=config.float_rel_tolerance,
            abs_tol=config.float_abs_tolerance,
        )

    if value_type is ClaimValueType.STR:
        if rep not in ("str", "mixed"):
            return False
        return (
            isinstance(actual_value, str)
            and isinstance(claimed_value, str)
            and (claimed_value == actual_value)
        )

    if value_type is ClaimValueType.ISO_DATE:
        if rep != "iso_date":
            return False
        return (
            isinstance(actual_value, str)
            and isinstance(claimed_value, str)
            and (claimed_value == actual_value)
        )

    if value_type is ClaimValueType.ISO_DATETIME:
        if rep != "iso_datetime":
            return False
        if not isinstance(actual_value, str) or not isinstance(claimed_value, str):
            return False
        if claimed_value == actual_value:
            return True
        try:
            dt_claimed = datetime.fromisoformat(claimed_value)
            dt_actual = datetime.fromisoformat(actual_value)
        except ValueError:
            return False
        if (dt_claimed.tzinfo is None) != (dt_actual.tzinfo is None):
            return False
        return dt_claimed == dt_actual

    return False


def _compare_key_cell(
    *,
    key_value: Any,
    actual_value: Any,
    column_meta: ResultColumn,
    config: InvestigationConfig,
) -> bool:
    """Strictly compare an optional identifying row_key_value against a row cell."""
    if key_value is None:
        return actual_value is None
    if actual_value is None:
        return False

    rep = column_meta.json_representation
    if isinstance(key_value, bool):
        return (
            rep in ("bool", "mixed")
            and isinstance(actual_value, bool)
            and (key_value is actual_value)
        )
    if isinstance(key_value, int):
        return (
            rep in ("int", "mixed")
            and not isinstance(actual_value, bool)
            and isinstance(actual_value, int)
            and key_value == actual_value
        )
    if isinstance(key_value, float):
        if rep not in ("float", "mixed"):
            return False
        if isinstance(actual_value, bool) or not isinstance(actual_value, (int, float)):
            return False
        if rep == "mixed" and not isinstance(actual_value, float):
            return False
        f_actual = float(actual_value)
        return (
            math.isfinite(key_value)
            and math.isfinite(f_actual)
            and math.isclose(
                key_value,
                f_actual,
                rel_tol=config.float_rel_tolerance,
                abs_tol=config.float_abs_tolerance,
            )
        )
    if isinstance(key_value, str):
        if rep == "decimal_string" and isinstance(actual_value, str):
            try:
                d_key = Decimal(key_value)
                d_actual = Decimal(actual_value)
            except InvalidOperation:
                return False
            return d_key.is_finite() and d_actual.is_finite() and d_key == d_actual
        if rep == "iso_datetime" and isinstance(actual_value, str):
            if key_value == actual_value:
                return True
            try:
                dt_key = datetime.fromisoformat(key_value)
                dt_actual = datetime.fromisoformat(actual_value)
            except ValueError:
                return False
            if (dt_key.tzinfo is None) != (dt_actual.tzinfo is None):
                return False
            return dt_key == dt_actual
        if rep in ("str", "exact_int_string", "iso_date", "mixed"):
            return isinstance(actual_value, str) and key_value == actual_value
    return False


def _verify_row_key_uniqueness(
    *,
    claim: CandidateEvidenceClaim,
    evidence: EvidenceRecord,
    config: InvestigationConfig,
    claim_index: int,
) -> Any:
    if claim.row_key_column is None:
        return None
    key_col = _find_result_column(evidence, claim.row_key_column)
    if key_col is None:
        raise _fail_verification(
            "unknown_row_key_column",
            "Claim referenced a row_key_column not present in the authoritative EvidenceRecord.",
            claim_index=claim_index,
        )
    target_row = evidence.result.rows[claim.row_index]
    authoritative_key_value = target_row[key_col.name]
    if not _compare_key_cell(
        key_value=claim.row_key_value,
        actual_value=authoritative_key_value,
        column_meta=key_col,
        config=config,
    ):
        raise _fail_verification(
            "row_key_mismatch",
            "Claim row_key_value did not match the authoritative EvidenceRecord row.",
            claim_index=claim_index,
        )
    match_count = sum(
        1
        for row in evidence.result.rows
        if _compare_key_cell(
            key_value=claim.row_key_value,
            actual_value=row[key_col.name],
            column_meta=key_col,
            config=config,
        )
    )
    if match_count != 1:
        raise _fail_verification(
            "ambiguous_row_key",
            "Claim row_key_value matched multiple rows in the authoritative EvidenceRecord.",
            claim_index=claim_index,
        )
    if type(authoritative_key_value) is int and isinstance(claim.row_key_value, float):
        return float(authoritative_key_value)
    return authoritative_key_value


def _strip_alias_expr(node: exp.Expression) -> exp.Expression:
    if isinstance(node, exp.Alias):
        return node.this
    return node


def _extract_sql_limit_value(parsed: exp.Select, evidence: EvidenceRecord) -> int | None:
    if evidence.validation is not None and evidence.validation.explicit_limit is not None:
        return evidence.validation.explicit_limit
    limit_node = parsed.args.get("limit")
    if isinstance(limit_node, exp.Limit) and isinstance(limit_node.expression, exp.Literal):
        raw = limit_node.expression.this
        if isinstance(raw, str) and raw.isdigit():
            return int(raw)
    return None


def _parse_select_ast(executed_query: str) -> exp.Select | None:
    try:
        parsed = sqlglot.parse_one(executed_query, read="duckdb")
    except Exception:
        return None
    return parsed if isinstance(parsed, exp.Select) else None


def _query_has_filter_clauses(executed_query: str) -> bool:
    parsed = _parse_select_ast(executed_query)
    if parsed is None:
        return False
    return parsed.args.get("where") is not None or parsed.args.get("having") is not None


def _verify_sql_order_by_for_top_ranked(
    *,
    parsed: exp.Select,
    target_column: str,
    rank_direction: str,
    evidence: EvidenceRecord,
) -> bool:
    """Verify via SQLGlot AST that executed_query explicitly orders first by target_column.

    Rejects missing ORDER BY, wrong primary ordering column/expression, direction mismatch,
    and alias-shadowing ambiguity (e.g. `SELECT cost AS revenue ORDER BY revenue DESC` where
    a different expression is aliased onto another referenced source column name).
    """
    order_clause = parsed.args.get("order")
    if not isinstance(order_clause, exp.Order) or not order_clause.expressions:
        return False

    first_ordered = order_clause.expressions[0]
    if not isinstance(first_ordered, exp.Ordered):
        return False

    is_desc = bool(first_ordered.args.get("desc"))
    expected_desc = rank_direction == "desc"
    if is_desc != expected_desc:
        return False

    # Locate the projection defining target_column.
    target_proj: exp.Expression | None = None
    for proj in parsed.expressions:
        if proj.alias_or_name == target_column:
            target_proj = proj
            break
    if target_proj is None:
        return False

    inner_proj = _strip_alias_expr(target_proj)
    order_target = first_ordered.this

    # Match exact projection expression directly (e.g. ORDER BY SUM(revenue) DESC).
    if inner_proj.sql(dialect="duckdb") == order_target.sql(dialect="duckdb"):
        return True

    # Match column/alias identifier in ORDER BY, rejecting shadowed source-column collisions.
    if isinstance(order_target, exp.Column) and order_target.name == target_column:
        # If target_column is an alias for a DIFFERENT source column or expression, verify
        # target_column does not shadow another referenced source column name in the query.
        if not (isinstance(inner_proj, exp.Column) and inner_proj.name == target_column):
            source_cols = {
                col.name.casefold()
                for col in parsed.find_all(exp.Column)
                if col is not order_target
            }
            if evidence.validation is not None:
                source_cols.update(c.casefold() for c in evidence.validation.referenced_columns)
            if target_column.casefold() in source_cols:
                return False
        return True

    return False


def _comparable_rank_key(value: Any, rep: str) -> Any:
    if rep == "exact_int_string" and isinstance(value, str):
        return int(value)
    if rep == "decimal_string" and isinstance(value, str):
        return Decimal(value)
    if rep == "iso_datetime" and isinstance(value, str):
        return datetime.fromisoformat(value)
    return value


def _verify_top_ranked_claim(
    *,
    claim: CandidateEvidenceClaim,
    evidence: EvidenceRecord,
    col_meta: ResultColumn,
    config: InvestigationConfig,
    claim_index: int,
) -> tuple[RankingScope, Any, list[str]]:
    if evidence.result.truncated:
        raise _fail_verification(
            "truncated_ranking_evidence",
            "top_ranked_cell claims require non-truncated authoritative evidence.",
            claim_index=claim_index,
        )
    if evidence.precision_limitations:
        raise _fail_verification(
            "precision_limited_ranking_evidence",
            "top_ranked_cell claims cannot be certified when precision limitations apply.",
            claim_index=claim_index,
        )
    if claim.rank_direction not in ("asc", "desc"):
        raise _fail_verification(
            "invalid_rank_direction",
            "top_ranked_cell claims require an explicit asc or desc rank_direction.",
            claim_index=claim_index,
        )

    parsed = _parse_select_ast(evidence.executed_query)
    if parsed is None or not _verify_sql_order_by_for_top_ranked(
        parsed=parsed,
        target_column=col_meta.name,
        rank_direction=claim.rank_direction,
        evidence=evidence,
    ):
        raise _fail_verification(
            "missing_or_mismatched_order_by",
            "top_ranked_cell requires evidence explicitly ordered by the claimed column and "
            "direction.",
            claim_index=claim_index,
        )

    explicit_limit = _extract_sql_limit_value(parsed, evidence)
    if explicit_limit == 1:
        raise _fail_verification(
            "unverifiable_top_rank_ties",
            "top_ranked_cell cannot certify unique rank 1 from a LIMIT 1 query because potential "
            "tied rows are not observable; use scalar_value or tabular_cell instead.",
            claim_index=claim_index,
        )

    top_val = evidence.result.rows[0][col_meta.name]
    if top_val is None:
        raise _fail_verification(
            "null_top_ranked_value",
            "top_ranked_cell cannot certify a NULL top-ranked value.",
            claim_index=claim_index,
        )

    # Verify ordering consistency and absence of ties across returned non-null rows.
    try:
        top_key = _comparable_rank_key(top_val, col_meta.json_representation)
        for row in evidence.result.rows[1:]:
            other_val = row[col_meta.name]
            if other_val is None:
                continue
            other_key = _comparable_rank_key(other_val, col_meta.json_representation)
            if claim.rank_direction == "desc" and other_key > top_key:
                raise _fail_verification(
                    "ranking_order_inconsistent",
                    "Authoritative evidence rows contradict the claimed top descending rank.",
                    claim_index=claim_index,
                )
            if claim.rank_direction == "asc" and other_key < top_key:
                raise _fail_verification(
                    "ranking_order_inconsistent",
                    "Authoritative evidence rows contradict the claimed top ascending rank.",
                    claim_index=claim_index,
                )
            if other_key == top_key:
                raise _fail_verification(
                    "tied_top_ranked_value",
                    "Authoritative evidence contains tied top-ranked values; cite tied rows "
                    "explicitly with tabular_cell rather than claiming unique top rank.",
                    claim_index=claim_index,
                )
    except OrchestrationVerificationError:
        raise
    except Exception:
        raise _fail_verification(
            "non_comparable_ranking_values",
            "Authoritative evidence column values could not be deterministically ranked.",
            claim_index=claim_index,
        ) from None

    authoritative_key_value = _verify_row_key_uniqueness(
        claim=claim,
        evidence=evidence,
        config=config,
        claim_index=claim_index,
    )

    is_filtered = parsed.args.get("where") is not None or parsed.args.get("having") is not None
    is_single_row = len(evidence.result.rows) == 1
    extra_caveats: list[str] = []

    if is_filtered and is_single_row:
        scope = RankingScope.FILTERED_SINGLE_ROW_QUERY_RESULT
        extra_caveats.append(
            f"Ranking in evidence {evidence.evidence_id} reflects a single eligible row after "
            "query WHERE/HAVING filtering and does not establish a dataset-wide ranking."
        )
    elif is_filtered:
        scope = RankingScope.FILTERED_QUERY_RESULT
        extra_caveats.append(
            f"Ranking in evidence {evidence.evidence_id} reflects only rows/groups eligible after "
            "query WHERE/HAVING filtering and does not establish a dataset-wide ranking."
        )
    elif is_single_row:
        scope = RankingScope.SINGLE_ROW_CITED_QUERY_RESULT
        extra_caveats.append(
            f"Ranking in evidence {evidence.evidence_id} reflects a single-row cited query result."
        )
    else:
        scope = RankingScope.CITED_QUERY_RESULT

    if explicit_limit is not None:
        extra_caveats.append(
            f"Evidence {evidence.evidence_id} applied an explicit SQL LIMIT {explicit_limit} "
            "after ORDER BY (distinct from engine-level result truncation)."
        )

    return scope, authoritative_key_value, extra_caveats


_RANKING_SCOPE_LABELS: dict[RankingScope, str] = {
    RankingScope.CITED_QUERY_RESULT: "cited query result",
    RankingScope.FILTERED_QUERY_RESULT: "filtered query result; not dataset-wide",
    RankingScope.SINGLE_ROW_CITED_QUERY_RESULT: "single-row cited query result",
    RankingScope.FILTERED_SINGLE_ROW_QUERY_RESULT: (
        "filtered single-row query result; not dataset-wide"
    ),
}


def _format_verified_value(value: Any, value_type: ClaimValueType) -> str:
    if value is None or value_type is ClaimValueType.NULL:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        compact = value if len(value) <= 120 else f"{value[:117]}..."
        return compact
    return str(value)


def _render_verified_statement(
    *,
    claim: CandidateEvidenceClaim,
    verified_value: Any,
    authoritative_row_key_value: Any,
    ranking_scope: RankingScope | None,
    query_is_filtered: bool,
) -> str:
    val_str = _format_verified_value(verified_value, claim.value_type)
    parts: list[str] = [f"{claim.label}: {claim.column}={val_str}"]
    if claim.row_key_column is not None:
        key_str = _format_verified_value(authoritative_row_key_value, ClaimValueType.STR)
        parts.append(f"({claim.row_key_column}={key_str})")
    if claim.claim_type is ClaimType.SCALAR_VALUE:
        parts.append(
            "[filtered scalar query result]" if query_is_filtered else "[scalar query result]"
        )
    elif claim.claim_type is ClaimType.TABULAR_CELL:
        parts.append(f"[query result row {claim.row_index}]")
    elif (
        claim.claim_type is ClaimType.TOP_RANKED_CELL
        and claim.rank_direction is not None
        and ranking_scope is not None
    ):
        scope_label = _RANKING_SCOPE_LABELS[ranking_scope]
        parts.append(f"[top-ranked {claim.rank_direction}; {scope_label}]")
    parts.append(f"[evidence: {claim.evidence_id}]")
    statement = " ".join(parts)
    if len(statement) > MAX_RENDERED_STATEMENT_LENGTH:
        statement = statement[: MAX_RENDERED_STATEMENT_LENGTH - 3] + "..."
    return statement


def _append_unique_limitation(
    target: list[str],
    seen_casefold: set[str],
    text: str,
) -> None:
    if len(target) >= MAX_INVESTIGATION_LIMITATIONS:
        return
    clean = " ".join(text.strip().split())
    if not clean:
        return
    if len(clean) > MAX_INVESTIGATION_LIMITATION_LENGTH:
        clean = clean[: MAX_INVESTIGATION_LIMITATION_LENGTH - 3] + "..."
    folded = clean.casefold()
    if folded not in seen_casefold:
        seen_casefold.add(folded)
        target.append(clean)


def verify_candidate_output(
    candidate: CandidateInvestigationOutput,
    *,
    context: AnalyticalToolContext,
    config: InvestigationConfig | None = None,
) -> VerifiedInvestigationOutcome:
    """Deterministically verify model candidate claims against authoritative EvidenceRecords.

    Raises:
        OrchestrationInputError: If `context` or `config` is invalid.
        OrchestrationOutputError: If `candidate` fails independent strict schema revalidation.
        OrchestrationVerificationError: If any claim cannot be verified against authoritative
            evidence retained in `context`.
    """
    if not isinstance(context, AnalyticalToolContext):
        raise OrchestrationInputError(
            "verify_candidate_output requires a valid AnalyticalToolContext.",
            details={"reason": "invalid_tool_context"},
        )
    validated_config = (
        InvestigationConfig() if config is None else revalidate_investigation_config(config)
    )
    validated_candidate = revalidate_candidate_output(candidate)

    if validated_candidate.answer_status == "answered" and not validated_candidate.candidate_claims:
        raise _fail_verification(
            "missing_verifiable_claims",
            "An 'answered' investigation requires at least one deterministically verified claim.",
        )

    verified_findings: list[VerifiedAnalyticalFinding] = []
    cited_evidence_map: dict[str, EvidenceRecord] = {}
    deterministic_caveats: list[str] = []

    for idx, claim in enumerate(validated_candidate.candidate_claims):
        evidence = context.get_evidence(claim.evidence_id)
        if evidence is None:
            raise _fail_verification(
                "unknown_evidence_id",
                "Candidate claim referenced an evidence_id not retained in this investigation.",
                claim_index=idx,
            )

        if (
            evidence.dataset_fingerprint != context.dataset_fingerprint
            or evidence.dataset_profile_id != context.dataset_profile_id
        ):
            raise _fail_verification(
                "evidence_dataset_mismatch",
                "Authoritative evidence dataset identity did not match active investigation.",
                claim_index=idx,
            )

        col_meta = _find_result_column(evidence, claim.column)
        if col_meta is None:
            raise _fail_verification(
                "unknown_evidence_column",
                "Candidate claim referenced a column not present in the authoritative evidence.",
                claim_index=idx,
            )

        if (
            evidence.result.returned_row_count == 0
            or claim.row_index < 0
            or claim.row_index >= len(evidence.result.rows)
        ):
            raise _fail_verification(
                "invalid_evidence_row_index",
                "Candidate claim row_index is out of bounds for the authoritative evidence.",
                claim_index=idx,
            )

        ranking_scope: RankingScope | None = None
        authoritative_key_value: Any = None
        query_is_filtered = _query_has_filter_clauses(evidence.executed_query)

        if claim.claim_type is ClaimType.SCALAR_VALUE:
            if evidence.result.truncated or len(evidence.result.rows) != 1 or claim.row_index != 0:
                raise _fail_verification(
                    "ambiguous_scalar_evidence",
                    "scalar_value claims require an unambiguous single-row, non-truncated result.",
                    claim_index=idx,
                )
        elif claim.claim_type is ClaimType.TABULAR_CELL:
            authoritative_key_value = _verify_row_key_uniqueness(
                claim=claim,
                evidence=evidence,
                config=validated_config,
                claim_index=idx,
            )
        elif claim.claim_type is ClaimType.TOP_RANKED_CELL:
            ranking_scope, authoritative_key_value, rank_caveats = _verify_top_ranked_claim(
                claim=claim,
                evidence=evidence,
                col_meta=col_meta,
                config=validated_config,
                claim_index=idx,
            )
            deterministic_caveats.extend(rank_caveats)

        actual_value = evidence.result.rows[claim.row_index][col_meta.name]
        if not _compare_typed_value(
            value_type=claim.value_type,
            claimed_value=claim.claimed_value,
            actual_value=actual_value,
            column_meta=col_meta,
            config=validated_config,
        ):
            raise _fail_verification(
                "claim_value_mismatch",
                "Candidate claimed value did not match the authoritative EvidenceRecord value.",
                claim_index=idx,
            )

        # Normalize verified_value for float columns that stored an exact int in mixed/float.
        verified_val: bool | int | float | str | None = actual_value
        if claim.value_type is ClaimValueType.FLOAT and type(actual_value) is int:
            verified_val = float(actual_value)

        cited_evidence_map.setdefault(evidence.evidence_id, evidence)
        verified_findings.append(
            VerifiedAnalyticalFinding(
                claim_type=claim.claim_type,
                label=claim.label,
                evidence_id=evidence.evidence_id,
                operation_type=evidence.operation_type,
                column=claim.column,
                row_index=claim.row_index,
                row_key_column=claim.row_key_column,
                row_key_value=authoritative_key_value,
                rank_direction=claim.rank_direction,
                ranking_scope=ranking_scope,
                value_type=claim.value_type,
                verified_value=verified_val,
                rendered_statement=_render_verified_statement(
                    claim=claim,
                    verified_value=verified_val,
                    authoritative_row_key_value=authoritative_key_value,
                    ranking_scope=ranking_scope,
                    query_is_filtered=query_is_filtered,
                ),
                evidence_truncated=evidence.result.truncated,
                evidence_warnings=list(evidence.warnings),
                precision_limitations=list(evidence.precision_limitations),
            )
        )

    evidence_references: list[EvidenceReferenceSummary] = []
    evidence_records: list[EvidenceRecord] = []
    combined_limitations: list[str] = []
    seen_limitations: set[str] = set()

    for lim in validated_candidate.limitations:
        _append_unique_limitation(combined_limitations, seen_limitations, lim)
    for caveat in deterministic_caveats:
        _append_unique_limitation(combined_limitations, seen_limitations, caveat)

    for ev in cited_evidence_map.values():
        evidence_records.append(ev.model_copy(deep=True))
        evidence_references.append(
            EvidenceReferenceSummary(
                evidence_id=ev.evidence_id,
                operation_type=ev.operation_type,
                dataset_fingerprint=ev.dataset_fingerprint,
                dataset_profile_id=ev.dataset_profile_id,
                query_fingerprint=ev.query_fingerprint,
                returned_row_count=ev.result.returned_row_count,
                truncated=ev.result.truncated,
                warnings=list(ev.warnings),
                precision_limitations=list(ev.precision_limitations),
            )
        )
        if ev.result.truncated:
            _append_unique_limitation(
                combined_limitations,
                seen_limitations,
                f"Cited evidence {ev.evidence_id} was truncated at {ev.result.returned_row_count} "
                "rows under execution limits; results do not cover omitted rows.",
            )
        for warning in ev.warnings:
            _append_unique_limitation(
                combined_limitations,
                seen_limitations,
                f"Evidence {ev.evidence_id} warning: {warning}",
            )
        for plim in ev.precision_limitations:
            _append_unique_limitation(
                combined_limitations,
                seen_limitations,
                f"Evidence {ev.evidence_id} precision limitation: {plim}",
            )

    return VerifiedInvestigationOutcome(
        answer_status=validated_candidate.answer_status,
        dataset_fingerprint=context.dataset_fingerprint,
        dataset_profile_id=context.dataset_profile_id,
        verified_findings=verified_findings,
        evidence_references=evidence_references,
        evidence_records=evidence_records,
        limitations=combined_limitations,
        verification_scope_notice=VERIFICATION_SCOPE_NOTICE,
        unverified_model_narrative=validated_candidate.unverified_narrative,
    )
