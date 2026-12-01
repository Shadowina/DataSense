"""Strict, framework-independent Report Generator and final report contracts (Phase 3.5).

Zero CrewAI or google-genai imports:
- Importing this module does NOT import `crewai`, `google.genai`, read credentials, touch
  the filesystem, or initiate provider requests.
- Separates untrusted model-generated `CandidateAnalyticalReport` / `CandidateChartSpec`
  from application-owned `AcceptedFindingsBundle`, `BoundedReportInput`, `ChartSpec`,
  `UnverifiedReportCommentary`, `ValidatedReportRecommendations`, `FinalAnalyticalReport`,
  `ReporterStageConfig`, `ReporterStageMetrics`, and `ReportGeneratorStageResult`.
- Preserves composite cross-round finding identity `(round_number, finding_id)` via strict
  `FindingRef` objects and keeps authoritative verified facts, evidence snapshots, validated
  chart specifications, and deterministic limitations structurally segregated from unverified
  model-generated commentary.
- Distinguishes technical stage execution success from analytical answerability
  (`answer_status` and `answer_completeness`). Semantic completeness is model-assisted and
  is NOT a deterministically proven fact.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from datasense.analytics.models import EvidenceRecord
from datasense.llm.budget import ProviderRequestCounters
from datasense.orchestration.analysis_models import (
    MAX_ANALYSIS_ROUND,
    MIN_ANALYSIS_ROUND,
    IndexedVerifiedFinding,
)
from datasense.orchestration.exceptions import (
    OrchestrationInputError,
    OrchestrationOutputError,
)
from datasense.orchestration.investigation_models import (
    MAX_EVIDENCE_ID_LENGTH,
    MAX_INVESTIGATION_LIMITATION_LENGTH,
    MAX_INVESTIGATION_LIMITATIONS,
    MAX_QUESTION_LENGTH,
    EvidenceReferenceSummary,
)
from datasense.orchestration.models import (
    _collect_sanitized_validation_details,
    _extract_strict_model_payload,
    _validate_bounded_text,
    _validate_bounded_unique_str_list,
)
from datasense.orchestration.planning_models import (
    APPROVED_PLANNING_TOOL_ORDER,
    DEFAULT_MAX_DATASET_CONTEXT_BYTES,
    MAX_BOUNDED_COLUMN_NAME_LENGTH,
    MAX_BOUNDED_IDENTIFIER_LENGTH,
    MAX_DATASET_CONTEXT_BYTES,
    MAX_PLAN_STEPS,
    MIN_DATASET_CONTEXT_BYTES,
    BoundedQualityWarningSummary,
    _validate_enabled_tools_input,
    _validate_strict_int_bounds,
    _validate_strict_non_negative_int,
)
from datasense.orchestration.verification_models import (
    DEFAULT_MAX_REANALYSIS_STEPS,
    MAX_ACCEPTED_FINDINGS,
    MAX_ASSESSMENT_TEXT_LENGTH,
    MAX_IDENTIFIED_GAP_LENGTH,
    MAX_IDENTIFIED_GAPS,
    MAX_REANALYSIS_STEPS,
    MIN_REANALYSIS_STEPS,
    BoundedVerifiedFindingView,
    FindingRef,
    VerificationDecision,
    _extract_strict_finding_ref,
)
from datasense.tools.config import AnalyticalToolName

# ---------------------------------------------------------------------------
# Documented bounds & defaults (Phase 3.5)
# ---------------------------------------------------------------------------

DEFAULT_REPORTER_MAX_ITER = 3
MIN_REPORTER_MAX_ITER = 1
MAX_REPORTER_MAX_ITER = 10

DEFAULT_MAX_REPORT_INPUT_BYTES = 32_768
MIN_REPORT_INPUT_BYTES = 2_048
MAX_REPORT_INPUT_BYTES = 65_536

MAX_REPORT_TITLE_LENGTH = 160
MAX_EXECUTIVE_SUMMARY_LENGTH = 1_500
MAX_METHODOLOGY_SUMMARY_LENGTH = 1_000
MAX_INTERPRETATIONS = 10
MAX_INTERPRETATION_LENGTH = 400
MAX_SUGGESTED_LIMITATIONS = MAX_INVESTIGATION_LIMITATIONS
MAX_SUGGESTED_LIMITATION_LENGTH = MAX_INVESTIGATION_LIMITATION_LENGTH
MAX_FOLLOW_UP_QUESTIONS = 8
MAX_FOLLOW_UP_QUESTION_LENGTH = 300

MAX_REPORT_CHARTS = 4
MAX_CHART_ID_LENGTH = 32
MAX_CHART_TITLE_LENGTH = 160
MAX_CHART_LABEL_LENGTH = 100
MAX_CHART_DESCRIPTION_LENGTH = 300
DEFAULT_MAX_CHART_POINTS = 100
MIN_CHART_POINTS_CONFIG = 2
MAX_CHART_POINTS_CEILING = 500
DEFAULT_MAX_CHART_SERIES = 12
MIN_CHART_SERIES_CONFIG = 1
MAX_CHART_SERIES_CEILING = 50
MAX_CHART_SCOPE_CAVEATS = 12

MAX_REPORT_DETERMINISTIC_LIMITATIONS = MAX_INVESTIGATION_LIMITATIONS

_CHART_ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_UNSAFE_CHART_TEXT_RE = re.compile(
    r"(?:https?://|javascript:|data:|<\s*/?\s*script\b)",
    re.IGNORECASE,
)

REPORT_VERIFICATION_NOTICE = (
    "Authoritative verified_findings, evidence_references, evidence_records, "
    "validated_chart_specs (structure, column bindings, neutral authoritative_title and "
    "authoritative axis labels, point/null counts, and scope_caveats), "
    "data_quality_observations, and deterministic_limitations are assembled deterministically "
    "by DataSense from retained DuckDB EvidenceRecords. All model-generated prose and "
    "presentation metadata — including unverified_commentary (suggested_title, "
    "executive_summary, methodology_summary, interpretations, suggested_limitations, "
    "suggested_follow_ups, verification_gaps_unverified) and each chart's "
    "unverified_presentation (suggested_title, suggested_x_label, suggested_y_label, "
    "suggested_description) — is UNVERIFIED and must never be treated as independently "
    "verified factual conclusions. Answer completeness reflects model-assisted semantic "
    "verification, NOT a deterministically proven fact. Observational or correlational dataset "
    "evidence does not establish causation, and `causal_overclaim_flagged_by_verifier=False` "
    "is an untrusted model assessment that does NOT prove absence of causal overclaiming. "
    "Charts flagged `precision_sensitive=True` contain exact_int_string or decimal_string "
    "values that are NOT automatically safe to plot as JavaScript Number values and require "
    "an explicit safe rendering policy in Phase 4."
)

UNVERIFIED_COMMENTARY_NOTICE = (
    "All fields in this section (including suggested_title, executive_summary, "
    "methodology_summary, interpretations, suggested_limitations, suggested_follow_ups, and "
    "verification_gaps_unverified) are model-generated commentary/presentation text and remain "
    "UNVERIFIED even when referencing verified findings. Rely on `verified_findings`, "
    "`evidence_records`, `validated_chart_specs`, and `deterministic_limitations` for "
    "authoritative facts."
)

UNVERIFIED_PRESENTATION_NOTICE = (
    "Model-generated chart presentation text (suggested_title, suggested_x_label, "
    "suggested_y_label, suggested_description, including any implied units or causal phrasing) "
    "is UNVERIFIED. Validated chart structure and authoritative data values establish only "
    "column binding and data integrity against the cited EvidenceRecord, NOT semantic accuracy "
    "of model-generated titles or labels."
)


class ChartType(StrEnum):
    """Approved MVP chart types backed strictly by retained authoritative evidence."""

    BAR = "bar"
    LINE = "line"
    SCATTER = "scatter"


class ReportAnswerStatus(StrEnum):
    """Application-owned analytical answerability status (distinct from workflow status)."""

    ANSWERED = "answered"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    NEEDS_CLARIFICATION = "needs_clarification"
    UNSUPPORTED = "unsupported"


class ReportAnswerCompleteness(StrEnum):
    """Application-owned answer completeness classification (model-assisted, not proven)."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    INSUFFICIENT = "insufficient"


def _validate_safe_chart_text(
    value: Any,
    *,
    field_name: str,
    max_length: int,
    allow_newlines: bool = False,
) -> str:
    cleaned = _validate_bounded_text(
        value,
        field_name=field_name,
        max_length=max_length,
        allow_newlines=allow_newlines,
    )
    if _UNSAFE_CHART_TEXT_RE.search(cleaned):
        raise ValueError(f"{field_name} must not contain URLs, data URIs, or script markup.")
    return cleaned


def _validate_chart_id(value: Any) -> str:
    if not isinstance(value, str) or not _CHART_ID_RE.match(value):
        raise ValueError("chart_id must match ^[a-z][a-z0-9_]{0,31}$.")
    return value


# ---------------------------------------------------------------------------
# Untrusted model-generated candidate contracts (list[...] for Gemini schema)
# ---------------------------------------------------------------------------


class CandidateChartSpec(BaseModel):
    """Untrusted model-proposed chart reference over existing authoritative evidence.

    - Strictly forbids embedded data arrays, expressions, SQL, transformations, or URLs.
    - Must pass deterministic `validate_chart_spec()` against retained authoritative
      `EvidenceRecord`s before entering `FinalAnalyticalReport.validated_chart_specs`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    chart_id: str
    chart_type: ChartType
    title: str
    evidence_id: str
    x_column: str
    y_column: str
    series_column: str | None = None
    x_label: str | None = None
    y_label: str | None = None
    description: str | None = None

    @field_validator("chart_id", mode="before")
    @classmethod
    def _check_chart_id(cls, value: Any) -> str:
        return _validate_chart_id(value)

    @field_validator("title", mode="before")
    @classmethod
    def _check_title(cls, value: Any) -> str:
        return _validate_safe_chart_text(
            value,
            field_name="title",
            max_length=MAX_CHART_TITLE_LENGTH,
        )

    @field_validator("evidence_id", mode="before")
    @classmethod
    def _check_evidence_id(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="evidence_id",
            max_length=MAX_EVIDENCE_ID_LENGTH,
        )

    @field_validator("x_column", "y_column", mode="before")
    @classmethod
    def _check_axis_columns(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="chart column",
            max_length=MAX_BOUNDED_COLUMN_NAME_LENGTH,
        )

    @field_validator("series_column", mode="before")
    @classmethod
    def _check_series_column(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_bounded_text(
            value,
            field_name="series_column",
            max_length=MAX_BOUNDED_COLUMN_NAME_LENGTH,
        )

    @field_validator("x_label", "y_label", mode="before")
    @classmethod
    def _check_axis_labels(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_safe_chart_text(
            value,
            field_name="axis label",
            max_length=MAX_CHART_LABEL_LENGTH,
        )

    @field_validator("description", mode="before")
    @classmethod
    def _check_description(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_safe_chart_text(
            value,
            field_name="description",
            max_length=MAX_CHART_DESCRIPTION_LENGTH,
            allow_newlines=True,
        )

    @model_validator(mode="after")
    def _check_distinct_columns(self) -> CandidateChartSpec:
        if self.x_column == self.y_column:
            raise ValueError("x_column and y_column must be distinct columns.")
        if self.series_column is not None and self.series_column in (
            self.x_column,
            self.y_column,
        ):
            raise ValueError("series_column must be distinct from x_column and y_column.")
        return self


class CandidateAnalyticalReport(BaseModel):
    """Untrusted structured output emitted by the Phase 3.5 Report Generator Crew.

    - Uses `list[...]` containers for Gemini `response_json_schema` compatibility and is
      independently cloned and revalidated via `revalidate_candidate_analytical_report()`.
    - Never carries authoritative numerical findings, deterministic statements, evidence
      records, warnings, answer completeness, workflow status, resource counters, or chart
      data arrays.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    title: str
    executive_summary: str
    methodology_summary: str
    referenced_finding_refs: list[FindingRef] = Field(default_factory=list)
    interpretations: list[str] = Field(default_factory=list)
    suggested_limitations: list[str] = Field(default_factory=list)
    suggested_follow_ups: list[str] = Field(default_factory=list)
    chart_specs: list[CandidateChartSpec] = Field(default_factory=list)

    @field_validator("title", mode="before")
    @classmethod
    def _check_title(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="title",
            max_length=MAX_REPORT_TITLE_LENGTH,
        )

    @field_validator("executive_summary", mode="before")
    @classmethod
    def _check_exec_summary(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="executive_summary",
            max_length=MAX_EXECUTIVE_SUMMARY_LENGTH,
            allow_newlines=True,
        )

    @field_validator("methodology_summary", mode="before")
    @classmethod
    def _check_methodology(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="methodology_summary",
            max_length=MAX_METHODOLOGY_SUMMARY_LENGTH,
            allow_newlines=True,
        )

    @field_validator("referenced_finding_refs", mode="before")
    @classmethod
    def _check_finding_refs(cls, value: Any) -> list[Any]:
        if not isinstance(value, list):
            raise ValueError("referenced_finding_refs must be a list of FindingRef objects.")
        if len(value) > MAX_ACCEPTED_FINDINGS:
            raise ValueError(
                f"referenced_finding_refs must contain at most {MAX_ACCEPTED_FINDINGS} items."
            )
        return list(value)

    @field_validator("interpretations", mode="before")
    @classmethod
    def _check_interpretations(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("interpretations must be a list of strings.")
        if len(value) == 0:
            return []
        return _validate_bounded_unique_str_list(
            value,
            field_name="interpretations",
            min_items=1,
            max_items=MAX_INTERPRETATIONS,
            max_item_length=MAX_INTERPRETATION_LENGTH,
        )

    @field_validator("suggested_limitations", mode="before")
    @classmethod
    def _check_suggested_limitations(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("suggested_limitations must be a list of strings.")
        if len(value) == 0:
            return []
        return _validate_bounded_unique_str_list(
            value,
            field_name="suggested_limitations",
            min_items=1,
            max_items=MAX_SUGGESTED_LIMITATIONS,
            max_item_length=MAX_SUGGESTED_LIMITATION_LENGTH,
        )

    @field_validator("suggested_follow_ups", mode="before")
    @classmethod
    def _check_follow_ups(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("suggested_follow_ups must be a list of strings.")
        if len(value) == 0:
            return []
        return _validate_bounded_unique_str_list(
            value,
            field_name="suggested_follow_ups",
            min_items=1,
            max_items=MAX_FOLLOW_UP_QUESTIONS,
            max_item_length=MAX_FOLLOW_UP_QUESTION_LENGTH,
        )

    @field_validator("chart_specs", mode="before")
    @classmethod
    def _check_chart_specs(cls, value: Any) -> list[Any]:
        if not isinstance(value, list):
            raise ValueError("chart_specs must be a list of CandidateChartSpec objects.")
        if len(value) > MAX_REPORT_CHARTS:
            raise ValueError(f"chart_specs must contain at most {MAX_REPORT_CHARTS} items.")
        return list(value)

    @model_validator(mode="after")
    def _check_candidate_uniqueness(self) -> CandidateAnalyticalReport:
        ref_keys = [ref.as_tuple() for ref in self.referenced_finding_refs]
        if len(set(ref_keys)) != len(ref_keys):
            raise ValueError("referenced_finding_refs must not contain duplicate references.")
        chart_ids = [chart.chart_id for chart in self.chart_specs]
        if len(set(chart_ids)) != len(chart_ids):
            raise ValueError("chart_specs must not contain duplicate chart_id values.")
        return self


def _extract_strict_candidate_chart_spec(item: Any) -> dict[str, Any]:
    if type(item) is not CandidateChartSpec:
        raise OrchestrationOutputError(
            "Candidate chart specification has unexpected type.",
            details={"reason": "invalid_chart_spec"},
        )
    payload, err = _extract_strict_model_payload(item, CandidateChartSpec)
    if err is not None or payload is None:
        raise OrchestrationOutputError(
            "Candidate chart specification contained unexpected or missing fields.",
            details={"reason": "unexpected_output_fields"},
        )
    return payload


def revalidate_candidate_analytical_report(value: Any) -> CandidateAnalyticalReport:
    """Independently revalidate `CandidateAnalyticalReport` against bypass construction.

    Defensively clones every nested `FindingRef` and `CandidateChartSpec` and rejects
    wrong types, `model_construct`/`model_copy` bypasses, extra attributes, and mutated lists.
    """
    if type(value) is not CandidateAnalyticalReport:
        raise OrchestrationOutputError(
            "Candidate report must be a validated CandidateAnalyticalReport.",
            details={"reason": "unexpected_output_type"},
        )
    payload, err_kind = _extract_strict_model_payload(
        value,
        CandidateAnalyticalReport,
        list_fields=frozenset(
            {
                "referenced_finding_refs",
                "interpretations",
                "suggested_limitations",
                "suggested_follow_ups",
                "chart_specs",
            }
        ),
    )
    if err_kind == "unexpected_fields":
        raise OrchestrationOutputError(
            "Candidate report contained unexpected extra fields.",
            details={"reason": "unexpected_output_fields"},
        )
    if err_kind == "incomplete_fields" or payload is None:
        raise OrchestrationOutputError(
            "Candidate report is missing required fields.",
            details={"reason": "incomplete_structured_output"},
        )

    raw_refs = payload.get("referenced_finding_refs")
    raw_charts = payload.get("chart_specs")
    if not isinstance(raw_refs, list) or not isinstance(raw_charts, list):
        raise OrchestrationOutputError(
            "Candidate report collections are invalid.",
            details={"reason": "invalid_structured_output"},
        )

    rebuilt = dict(payload)
    rebuilt["referenced_finding_refs"] = [_extract_strict_finding_ref(item) for item in raw_refs]
    rebuilt["chart_specs"] = [_extract_strict_candidate_chart_spec(item) for item in raw_charts]

    failure_details: dict[str, Any] | None = None
    validated: CandidateAnalyticalReport | None = None
    try:
        validated = CandidateAnalyticalReport.model_validate(rebuilt)
    except ValidationError as exc:
        failure_details = _collect_sanitized_validation_details(
            exc, CandidateAnalyticalReport, reason="invalid_structured_output"
        )
    if validated is None:
        raise OrchestrationOutputError(
            "Candidate report failed independent schema revalidation.",
            details=failure_details,
        )
    return validated


# ---------------------------------------------------------------------------
# Application-owned validated chart, bounded input, bundle, and final report
# ---------------------------------------------------------------------------


class UnverifiedChartPresentation(BaseModel):
    """Explicitly segregated unverified model-generated presentation metadata for one chart.

    Valid chart structure and authoritative evidence values NEVER certify that model-generated
    titles, axis labels, implied units, or descriptions accurately describe the plotted data.
    Downstream consumers (Phase 4 UI) MUST render authoritative column/scope metadata alongside
    or in preference to unverified presentation suggestions.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    suggested_title: str
    suggested_x_label: str | None = None
    suggested_y_label: str | None = None
    suggested_description: str | None = None
    unverified_presentation_notice: str = UNVERIFIED_PRESENTATION_NOTICE

    @field_validator("suggested_title", mode="before")
    @classmethod
    def _check_suggested_title(cls, value: Any) -> str:
        return _validate_safe_chart_text(
            value,
            field_name="suggested_title",
            max_length=MAX_CHART_TITLE_LENGTH,
        )

    @field_validator("suggested_x_label", "suggested_y_label", mode="before")
    @classmethod
    def _check_suggested_labels(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_safe_chart_text(
            value,
            field_name="suggested axis label",
            max_length=MAX_CHART_LABEL_LENGTH,
        )

    @field_validator("suggested_description", mode="before")
    @classmethod
    def _check_suggested_desc(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_safe_chart_text(
            value,
            field_name="suggested_description",
            max_length=MAX_CHART_DESCRIPTION_LENGTH,
            allow_newlines=True,
        )

    @field_validator("unverified_presentation_notice", mode="before")
    @classmethod
    def _check_pres_notice(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="unverified_presentation_notice",
            max_length=1000,
        )


class ChartSpec(BaseModel):
    """Application-validated, evidence-backed chart specification (zero embedded data arrays).

    Structural Separation:
    - Authoritative validated structure & neutral labels (`chart_id`, `chart_type`,
      `evidence_id`, `x_column`, `x_column_type`, `y_column`, `y_column_type`,
      `series_column`, `series_column_type`, `authoritative_title`, `authoritative_x_label`,
      `authoritative_y_label`, `point_count`, `null_row_count`, `precision_sensitive`,
      `evidence_truncated`, `scope_caveats`) are derived strictly by deterministic validation
      against retained authoritative `EvidenceRecord`s.
    - All model-generated presentation text lives strictly inside `unverified_presentation`.
    - Charts with `precision_sensitive=True` carry `exact_int_string` or `decimal_string`
      values preserved as exact strings (never coerced to lossy float) and require an explicit
      safe rendering policy in Phase 4 (not automatically safe to plot as JavaScript Numbers).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    chart_id: str
    chart_type: ChartType
    evidence_id: str
    x_column: str
    x_column_type: str
    y_column: str
    y_column_type: str
    series_column: str | None = None
    series_column_type: str | None = None
    authoritative_title: str
    authoritative_x_label: str
    authoritative_y_label: str
    point_count: int
    null_row_count: int = 0
    precision_sensitive: bool = False
    evidence_truncated: bool = False
    scope_caveats: tuple[str, ...] = ()
    unverified_presentation: UnverifiedChartPresentation

    @field_validator("chart_id", mode="before")
    @classmethod
    def _check_chart_id(cls, value: Any) -> str:
        return _validate_chart_id(value)

    @field_validator("authoritative_title", mode="before")
    @classmethod
    def _check_auth_title(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="authoritative_title",
            max_length=MAX_CHART_TITLE_LENGTH,
        )

    @field_validator("authoritative_x_label", "authoritative_y_label", mode="before")
    @classmethod
    def _check_auth_labels(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="authoritative axis label",
            max_length=MAX_BOUNDED_COLUMN_NAME_LENGTH,
        )

    @field_validator("point_count", mode="before")
    @classmethod
    def _check_point_count(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="point_count",
            min_value=1,
            max_value=MAX_CHART_POINTS_CEILING,
        )

    @field_validator("null_row_count", mode="before")
    @classmethod
    def _check_null_row_count(cls, value: Any) -> int:
        return _validate_strict_non_negative_int(value, field_name="null_row_count")

    @field_validator("precision_sensitive", "evidence_truncated", mode="before")
    @classmethod
    def _check_bool_flags(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError("Boolean chart metadata flag must be a strict bool.")
        return value

    @model_validator(mode="after")
    def _check_chart_spec_invariants(self) -> ChartSpec:
        if self.x_column == self.y_column:
            raise ValueError("x_column and y_column must be distinct.")
        if self.series_column is not None:
            if self.series_column in (self.x_column, self.y_column):
                raise ValueError("series_column must be distinct from x_column and y_column.")
            if not self.series_column_type:
                raise ValueError("series_column_type is required when series_column is set.")
        elif self.series_column_type is not None:
            raise ValueError("series_column_type must be None when series_column is None.")
        if self.chart_type in (ChartType.LINE, ChartType.SCATTER) and self.point_count < 2:
            raise ValueError(f"{self.chart_type.value} chart requires at least 2 valid points.")
        if len(self.scope_caveats) > MAX_CHART_SCOPE_CAVEATS:
            raise ValueError(f"scope_caveats must contain at most {MAX_CHART_SCOPE_CAVEATS} items.")
        return self


class BoundedEvidenceColumnMeta(BaseModel):
    """Privacy-minimized column metadata for one authorized evidence result (no raw cells)."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    name: str
    duckdb_type: str
    json_representation: str
    non_null_count: int
    null_count: int
    distinct_count: int

    @field_validator("non_null_count", "null_count", "distinct_count", mode="before")
    @classmethod
    def _check_counts(cls, value: Any) -> int:
        return _validate_strict_non_negative_int(value, field_name="evidence column count")


class BoundedChartEvidenceMetadata(BaseModel):
    """Bounded structural metadata describing one authorized evidence result for chart selection.

    Contains ZERO raw evidence rows and ZERO unrestricted cell dumps.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    evidence_id: str
    operation_type: str
    returned_row_count: int
    truncated: bool
    explicit_limit: int | None = None
    ordered_by_columns: tuple[str, ...] = ()
    columns: tuple[BoundedEvidenceColumnMeta, ...] = ()
    warnings: tuple[str, ...] = ()
    precision_limitations: tuple[str, ...] = ()

    @field_validator("returned_row_count", mode="before")
    @classmethod
    def _check_row_count(cls, value: Any) -> int:
        return _validate_strict_non_negative_int(value, field_name="returned_row_count")

    @field_validator("truncated", mode="before")
    @classmethod
    def _check_truncated(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError("truncated must be a strict boolean.")
        return value


class BoundedUnverifiedVerifierSummary(BaseModel):
    """Explicitly labeled unverified commentary carried from the Verification Analyst."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    relevance_assessment: str
    methodology_assessment: str
    completeness_assessment: str
    causal_overclaim_detected: bool
    identified_gaps: tuple[str, ...] = ()
    unverified_limitations: tuple[str, ...] = ()

    @field_validator(
        "relevance_assessment",
        "methodology_assessment",
        "completeness_assessment",
        mode="before",
    )
    @classmethod
    def _check_prose(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="verifier commentary",
            max_length=MAX_ASSESSMENT_TEXT_LENGTH,
            allow_newlines=True,
        )

    @field_validator("causal_overclaim_detected", mode="before")
    @classmethod
    def _check_causal_flag(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError("causal_overclaim_detected must be a strict boolean.")
        return value


class BoundedReportInput(BaseModel):
    """Application-owned bounded payload passed to the Report Generator Crew.

    Includes ONLY accepted verified findings, authorized chart-selection evidence metadata
    (no raw rows), canonical data quality observations, mandatory deterministic limitations,
    and clearly labeled unverified Verification Analyst commentary.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    question: str
    dataset_fingerprint: str
    dataset_profile_id: str
    rounds_analyzed: int
    effective_verification_decision: VerificationDecision
    answer_status: ReportAnswerStatus
    answer_completeness: ReportAnswerCompleteness
    accepted_findings: tuple[BoundedVerifiedFindingView, ...] = ()
    authorized_chart_evidence: tuple[BoundedChartEvidenceMetadata, ...] = ()
    data_quality_observations: tuple[BoundedQualityWarningSummary, ...] = ()
    mandatory_deterministic_limitations: tuple[str, ...] = ()
    unverified_verifier_commentary: BoundedUnverifiedVerifierSummary

    @field_validator("question", mode="before")
    @classmethod
    def _check_question(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="question",
            max_length=MAX_QUESTION_LENGTH,
            allow_newlines=True,
        )

    @field_validator("rounds_analyzed", mode="before")
    @classmethod
    def _check_rounds(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="rounds_analyzed",
            min_value=MIN_ANALYSIS_ROUND,
            max_value=MAX_ANALYSIS_ROUND,
        )

    @field_validator("dataset_fingerprint", "dataset_profile_id", mode="before")
    @classmethod
    def _check_ids(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="dataset identifier",
            max_length=MAX_BOUNDED_IDENTIFIER_LENGTH,
        )

    def serialized_json_bytes(self) -> int:
        """Return exact deterministic UTF-8 JSON payload size in bytes."""
        raw = json.dumps(
            self.model_dump(mode="json"),
            ensure_ascii=True,
            separators=(",", ":"),
        )
        return len(raw.encode("utf-8"))


class AcceptedFindingsBundle(BaseModel):
    """Application-owned authoritative reporting bundle derived exclusively from accepted findings.

    Snapshot & Trust Semantics:
    - Contains ONLY findings explicitly accepted by the validated Verification Analyst
      assessment (never rejected, excluded, or omitted findings) and ONLY authoritative
      `EvidenceRecord` snapshots cited by those accepted findings.
    - `evidence_records` are detached defensive deep copies isolated from
      `AnalyticalToolContext`, NOT recursively immutable; use `get_evidence(evidence_id)`
      for fresh copies. Public validation/assembly entry points independently re-verify
      bundles against active `AnalyticalToolContext`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    question: str
    dataset_fingerprint: str
    dataset_profile_id: str
    rounds_analyzed: int
    effective_verification_decision: VerificationDecision
    answer_status: ReportAnswerStatus
    answer_completeness: ReportAnswerCompleteness
    accepted_verified_findings: tuple[IndexedVerifiedFinding, ...] = ()
    evidence_references: tuple[EvidenceReferenceSummary, ...] = ()
    evidence_records: tuple[EvidenceRecord, ...] = ()
    data_quality_observations: tuple[BoundedQualityWarningSummary, ...] = ()
    mandatory_deterministic_limitations: tuple[str, ...] = ()
    unverified_verifier_commentary: BoundedUnverifiedVerifierSummary

    @field_validator("question", mode="before")
    @classmethod
    def _check_question(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="question",
            max_length=MAX_QUESTION_LENGTH,
            allow_newlines=True,
        )

    @field_validator("rounds_analyzed", mode="before")
    @classmethod
    def _check_rounds(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="rounds_analyzed",
            min_value=MIN_ANALYSIS_ROUND,
            max_value=MAX_ANALYSIS_ROUND,
        )

    @field_validator("dataset_fingerprint", "dataset_profile_id", mode="before")
    @classmethod
    def _check_ids(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="dataset identifier",
            max_length=MAX_BOUNDED_IDENTIFIER_LENGTH,
        )

    @model_validator(mode="after")
    def _check_bundle_invariants(self) -> AcceptedFindingsBundle:
        if self.effective_verification_decision is VerificationDecision.REQUEST_REANALYSIS:
            raise ValueError(
                "AcceptedFindingsBundle cannot represent an unresolved REQUEST_REANALYSIS."
            )
        if self.effective_verification_decision is VerificationDecision.ACCEPT:
            if self.answer_status is not ReportAnswerStatus.ANSWERED:
                raise ValueError("Effective ACCEPT requires answer_status='answered'.")
            if self.answer_completeness is ReportAnswerCompleteness.INSUFFICIENT:
                raise ValueError("Effective ACCEPT cannot have answer_completeness='insufficient'.")
            if len(self.accepted_verified_findings) == 0:
                raise ValueError("Effective ACCEPT requires at least one accepted finding.")
        elif self.effective_verification_decision is VerificationDecision.INSUFFICIENT_EVIDENCE:
            if self.answer_status is not ReportAnswerStatus.INSUFFICIENT_EVIDENCE:
                raise ValueError(
                    "Effective INSUFFICIENT_EVIDENCE requires "
                    "answer_status='insufficient_evidence'."
                )
            if self.answer_completeness is not ReportAnswerCompleteness.INSUFFICIENT:
                raise ValueError(
                    "Effective INSUFFICIENT_EVIDENCE requires answer_completeness='insufficient'."
                )

        seen_refs: set[tuple[int, str]] = set()
        cited_evidence_ids: set[str] = set()
        for item in self.accepted_verified_findings:
            key = item.composite_finding_ref
            if key in seen_refs:
                raise ValueError("Duplicate composite finding reference in AcceptedFindingsBundle.")
            seen_refs.add(key)
            cited_evidence_ids.add(item.finding.evidence_id)

        ref_ids = [ref.evidence_id for ref in self.evidence_references]
        rec_ids = [rec.evidence_id for rec in self.evidence_records]
        if len(set(ref_ids)) != len(ref_ids) or ref_ids != rec_ids:
            raise ValueError("evidence_references and evidence_records must align 1-to-1.")
        if set(rec_ids) != cited_evidence_ids:
            raise ValueError(
                "AcceptedFindingsBundle evidence_records must match cited accepted findings 1-to-1."
            )
        for rec in self.evidence_records:
            if (
                rec.dataset_fingerprint != self.dataset_fingerprint
                or rec.dataset_profile_id != self.dataset_profile_id
            ):
                raise ValueError("Retained EvidenceRecord dataset identity mismatch.")

        if len(self.mandatory_deterministic_limitations) > MAX_REPORT_DETERMINISTIC_LIMITATIONS:
            raise ValueError(
                "mandatory_deterministic_limitations exceeded maximum bounded capacity."
            )
        return self

    def get_evidence(self, evidence_id: str) -> EvidenceRecord | None:
        """Return a fresh defensive deep-copy snapshot of authorized retained evidence, or None."""
        if not isinstance(evidence_id, str) or not evidence_id:
            return None
        for rec in self.evidence_records:
            if rec.evidence_id == evidence_id:
                return rec.model_copy(deep=True)
        return None


class UnverifiedReportCommentary(BaseModel):
    """Explicitly segregated unverified model-generated narrative & presentation section.

    Model-generated report title (`suggested_title`), executive summaries, methodology prose,
    interpretations, suggested limitations, and follow-up questions remain unverified even when
    they cite verified findings. None of these fields are authoritative factual findings.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    suggested_title: str | None = None
    executive_summary: str
    methodology_summary: str
    interpretations: tuple[str, ...] = ()
    suggested_limitations: tuple[str, ...] = ()
    suggested_follow_ups: tuple[str, ...] = ()
    verification_gaps_unverified: tuple[str, ...] = ()
    causal_overclaim_flagged_by_verifier: bool = False
    planner_clarification_request: str | None = None
    planner_unsupported_reason: str | None = None
    unverified_content_notice: str = UNVERIFIED_COMMENTARY_NOTICE

    @field_validator("planner_clarification_request", "planner_unsupported_reason", mode="before")
    @classmethod
    def _check_planner_reason(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_bounded_text(
            value,
            field_name="planner non-answer assessment",
            max_length=400,
            allow_newlines=True,
        )

    @field_validator("suggested_title", mode="before")
    @classmethod
    def _check_suggested_title(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_bounded_text(
            value,
            field_name="suggested_title",
            max_length=MAX_REPORT_TITLE_LENGTH,
        )

    @field_validator("executive_summary", mode="before")
    @classmethod
    def _check_exec(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="executive_summary",
            max_length=MAX_EXECUTIVE_SUMMARY_LENGTH,
            allow_newlines=True,
        )

    @field_validator("methodology_summary", mode="before")
    @classmethod
    def _check_method(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="methodology_summary",
            max_length=MAX_METHODOLOGY_SUMMARY_LENGTH,
            allow_newlines=True,
        )

    @field_validator("causal_overclaim_flagged_by_verifier", mode="before")
    @classmethod
    def _check_causal_flag(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError("causal_overclaim_flagged_by_verifier must be a strict boolean.")
        return value

    @field_validator("unverified_content_notice", mode="before")
    @classmethod
    def _check_notice(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="unverified_content_notice",
            max_length=1000,
        )

    @model_validator(mode="after")
    def _check_collection_bounds(self) -> UnverifiedReportCommentary:
        if len(self.interpretations) > MAX_INTERPRETATIONS:
            raise ValueError(f"interpretations must have at most {MAX_INTERPRETATIONS} entries.")
        if len(self.suggested_limitations) > MAX_SUGGESTED_LIMITATIONS:
            raise ValueError(
                f"suggested_limitations must have at most {MAX_SUGGESTED_LIMITATIONS} entries."
            )
        if len(self.suggested_follow_ups) > MAX_FOLLOW_UP_QUESTIONS:
            raise ValueError(
                f"suggested_follow_ups must have at most {MAX_FOLLOW_UP_QUESTIONS} entries."
            )
        if len(self.verification_gaps_unverified) > MAX_IDENTIFIED_GAPS:
            raise ValueError(
                f"verification_gaps_unverified must have at most {MAX_IDENTIFIED_GAPS} entries."
            )
        for gap in self.verification_gaps_unverified:
            _validate_bounded_text(
                gap, field_name="verification_gaps_unverified", max_length=MAX_IDENTIFIED_GAP_LENGTH
            )
        return self


class ValidatedReportRecommendations(BaseModel):
    """Application-validated candidate recommendations ready for deterministic final assembly."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    candidate_report: CandidateAnalyticalReport
    ordered_finding_refs: tuple[FindingRef, ...] = ()
    validated_chart_specs: tuple[ChartSpec, ...] = ()


class FinalAnalyticalReport(BaseModel):
    """Application-assembled authoritative final analytical report (Phase 3.5).

    Structural Separation Guarantees:
    - Authoritative deterministically verified fields (`verified_findings`,
      `evidence_references`, `evidence_records`, `validated_chart_specs`,
      `data_quality_observations`, `deterministic_limitations`, `answer_status`,
      `answer_completeness`, `report_verification_notice`) are constructed solely by the
      application from authoritative retained DuckDB evidence and validated policy gates.
    - All model-generated prose lives strictly inside `unverified_commentary`.
    - `evidence_records` retains bounded defensive deep copies of authorized evidence cited by
      accepted findings so the report remains self-contained for inspection and future chart
      rendering after `AnalyticalToolContext` is released.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    report_title: str
    question: str
    dataset_fingerprint: str
    dataset_profile_id: str
    rounds_analyzed: int
    effective_verification_decision: VerificationDecision | None = None
    answer_status: ReportAnswerStatus
    answer_completeness: ReportAnswerCompleteness
    report_generation_mode: Literal["model_assisted", "deterministic_non_answer"]
    verified_findings: tuple[IndexedVerifiedFinding, ...] = ()
    evidence_references: tuple[EvidenceReferenceSummary, ...] = ()
    evidence_records: tuple[EvidenceRecord, ...] = ()
    validated_chart_specs: tuple[ChartSpec, ...] = ()
    data_quality_observations: tuple[BoundedQualityWarningSummary, ...] = ()
    deterministic_limitations: tuple[str, ...] = ()
    unverified_commentary: UnverifiedReportCommentary
    report_verification_notice: str = REPORT_VERIFICATION_NOTICE

    @field_validator("report_title", mode="before")
    @classmethod
    def _check_title(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="report_title",
            max_length=MAX_REPORT_TITLE_LENGTH,
        )

    @field_validator("question", mode="before")
    @classmethod
    def _check_question(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="question",
            max_length=MAX_QUESTION_LENGTH,
            allow_newlines=True,
        )

    @field_validator("rounds_analyzed", mode="before")
    @classmethod
    def _check_rounds(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="rounds_analyzed",
            min_value=0,
            max_value=MAX_ANALYSIS_ROUND,
        )

    @field_validator("dataset_fingerprint", "dataset_profile_id", mode="before")
    @classmethod
    def _check_ids(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="dataset identifier",
            max_length=MAX_BOUNDED_IDENTIFIER_LENGTH,
        )

    @field_validator("report_verification_notice", mode="before")
    @classmethod
    def _check_notice(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="report_verification_notice",
            max_length=2000,
        )

    @model_validator(mode="after")
    def _check_report_invariants(self) -> FinalAnalyticalReport:
        if self.effective_verification_decision is VerificationDecision.REQUEST_REANALYSIS:
            raise ValueError(
                "FinalAnalyticalReport cannot represent an unresolved REQUEST_REANALYSIS."
            )
        if self.answer_status in (
            ReportAnswerStatus.NEEDS_CLARIFICATION,
            ReportAnswerStatus.UNSUPPORTED,
        ):
            if self.rounds_analyzed != 0:
                raise ValueError(
                    "Planner short-circuit non-answer reports must have rounds_analyzed == 0."
                )
            if self.effective_verification_decision is not None:
                raise ValueError(
                    "Planner short-circuit non-answer reports must not fabricate a "
                    "VerificationDecision."
                )
            if self.answer_completeness is not ReportAnswerCompleteness.INSUFFICIENT:
                raise ValueError(
                    "Planner short-circuit non-answer reports require insufficient completeness."
                )
            if self.report_generation_mode != "deterministic_non_answer":
                raise ValueError(
                    "Planner short-circuit non-answer reports must use deterministic_non_answer."
                )
            if len(self.verified_findings) != 0:
                raise ValueError(
                    "Planner short-circuit non-answer reports cannot contain verified findings."
                )
            if self.answer_status is ReportAnswerStatus.NEEDS_CLARIFICATION:
                if self.unverified_commentary.planner_clarification_request is None:
                    raise ValueError(
                        "answer_status='needs_clarification' requires "
                        "unverified_commentary.planner_clarification_request."
                    )
                if self.unverified_commentary.planner_unsupported_reason is not None:
                    raise ValueError(
                        "answer_status='needs_clarification' must not set "
                        "planner_unsupported_reason."
                    )
            else:
                if self.unverified_commentary.planner_unsupported_reason is None:
                    raise ValueError(
                        "answer_status='unsupported' requires "
                        "unverified_commentary.planner_unsupported_reason."
                    )
                if self.unverified_commentary.planner_clarification_request is not None:
                    raise ValueError(
                        "answer_status='unsupported' must not set planner_clarification_request."
                    )
        else:
            if not (MIN_ANALYSIS_ROUND <= self.rounds_analyzed <= MAX_ANALYSIS_ROUND):
                raise ValueError("Post-analysis reports require rounds_analyzed between 1 and 2.")
            if (
                self.unverified_commentary.planner_clarification_request is not None
                or self.unverified_commentary.planner_unsupported_reason is not None
            ):
                raise ValueError(
                    "Post-analysis reports must not populate planner short-circuit reason fields."
                )
            if self.answer_status is ReportAnswerStatus.ANSWERED:
                if self.effective_verification_decision is not VerificationDecision.ACCEPT:
                    raise ValueError("answer_status='answered' requires effective ACCEPT decision.")
                if len(self.verified_findings) == 0:
                    raise ValueError(
                        "answer_status='answered' requires at least one verified finding."
                    )
                if self.answer_completeness is ReportAnswerCompleteness.INSUFFICIENT:
                    raise ValueError(
                        "answer_status='answered' cannot have insufficient completeness."
                    )
            elif self.answer_status is ReportAnswerStatus.INSUFFICIENT_EVIDENCE:
                if (
                    self.effective_verification_decision
                    is not VerificationDecision.INSUFFICIENT_EVIDENCE
                ):
                    raise ValueError(
                        "answer_status='insufficient_evidence' requires "
                        "INSUFFICIENT_EVIDENCE decision."
                    )
                if self.answer_completeness is not ReportAnswerCompleteness.INSUFFICIENT:
                    raise ValueError(
                        "answer_status='insufficient_evidence' requires insufficient completeness."
                    )

        seen_refs: set[tuple[int, str]] = set()
        cited_evidence_ids: set[str] = set()
        for item in self.verified_findings:
            key = item.composite_finding_ref
            if key in seen_refs:
                raise ValueError("FinalAnalyticalReport contains duplicate finding references.")
            seen_refs.add(key)
            cited_evidence_ids.add(item.finding.evidence_id)

        ref_ids = [ref.evidence_id for ref in self.evidence_references]
        rec_ids = [rec.evidence_id for rec in self.evidence_records]
        if len(set(ref_ids)) != len(ref_ids) or ref_ids != rec_ids:
            raise ValueError("evidence_references and evidence_records must align 1-to-1.")
        if set(rec_ids) != cited_evidence_ids:
            raise ValueError(
                "evidence_records must align 1-to-1 with evidence cited by verified_findings."
            )
        for rec in self.evidence_records:
            if (
                rec.dataset_fingerprint != self.dataset_fingerprint
                or rec.dataset_profile_id != self.dataset_profile_id
            ):
                raise ValueError("Retained EvidenceRecord dataset identity mismatch.")

        if len(self.validated_chart_specs) > MAX_REPORT_CHARTS:
            raise ValueError(
                f"validated_chart_specs must contain at most {MAX_REPORT_CHARTS} charts."
            )
        seen_chart_ids: set[str] = set()
        for chart in self.validated_chart_specs:
            if chart.chart_id in seen_chart_ids:
                raise ValueError("validated_chart_specs must not contain duplicate chart_id.")
            seen_chart_ids.add(chart.chart_id)
            if chart.evidence_id not in cited_evidence_ids:
                raise ValueError(
                    "Every validated chart evidence_id must exist in retained evidence_records."
                )

        if len(self.verified_findings) == 0 and (
            len(self.validated_chart_specs) > 0 or len(self.evidence_records) > 0
        ):
            raise ValueError(
                "A report with zero verified findings cannot retain evidence records or charts."
            )

        if len(self.deterministic_limitations) > MAX_REPORT_DETERMINISTIC_LIMITATIONS:
            raise ValueError("deterministic_limitations exceeded maximum bounded capacity.")
        return self

    def get_evidence(self, evidence_id: str) -> EvidenceRecord | None:
        """Return a fresh defensive deep-copy snapshot of cited authoritative evidence, or None."""
        if not isinstance(evidence_id, str) or not evidence_id:
            return None
        for rec in self.evidence_records:
            if rec.evidence_id == evidence_id:
                return rec.model_copy(deep=True)
        return None

    def get_chart_data(self, chart_id: str) -> tuple[dict[str, Any], ...] | None:
        """Deterministically extract & validate typed chart points from retained evidence.

        Delegates to `extract_chart_data()` enforcing full detached structural validation
        (evidence/dataset identity, column types, ordering, non-finite rejection, exact
        `exact_int_string`/`decimal_string` preservation, truncation parity, and point/null
        counts) and returns fresh defensive point dicts. Detached structural validation does
        not prove authenticity of coherently forged evidence without an active context.
        """
        if not isinstance(chart_id, str) or not chart_id:
            return None
        target_chart: ChartSpec | None = None
        for chart in self.validated_chart_specs:
            if chart.chart_id == chart_id:
                target_chart = chart
                break
        if target_chart is None:
            return None
        evidence = self.get_evidence(target_chart.evidence_id)
        if evidence is None:
            return None
        from datasense.orchestration.report_validator import extract_chart_data

        return extract_chart_data(
            target_chart,
            evidence,
            expected_dataset_fingerprint=self.dataset_fingerprint,
            expected_dataset_profile_id=self.dataset_profile_id,
        )


# ---------------------------------------------------------------------------
# Stage configuration, metrics, and result contracts
# ---------------------------------------------------------------------------


class ReporterStageConfig(BaseModel):
    """Frozen, validated application-owned configuration for the Phase 3.5 Report Generator."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    max_iter: int = DEFAULT_REPORTER_MAX_ITER
    fail_fast_on_context_overflow: Literal[True] = True
    max_context_payload_bytes: int = DEFAULT_MAX_DATASET_CONTEXT_BYTES
    max_report_input_bytes: int = DEFAULT_MAX_REPORT_INPUT_BYTES
    max_plan_steps: int = MAX_PLAN_STEPS
    max_reanalysis_steps: int = DEFAULT_MAX_REANALYSIS_STEPS
    max_charts: int = MAX_REPORT_CHARTS
    max_chart_points: int = DEFAULT_MAX_CHART_POINTS
    max_chart_series: int = DEFAULT_MAX_CHART_SERIES
    allow_truncated_chart_evidence: bool = False
    use_deterministic_report_when_no_accepted_findings: bool = True
    enabled_tools: tuple[AnalyticalToolName, ...] = APPROVED_PLANNING_TOOL_ORDER
    allow_supporting_inspect_schema: bool = True

    @field_validator("max_iter", mode="before")
    @classmethod
    def _check_max_iter(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_iter",
            min_value=MIN_REPORTER_MAX_ITER,
            max_value=MAX_REPORTER_MAX_ITER,
        )

    @field_validator("fail_fast_on_context_overflow", mode="before")
    @classmethod
    def _check_fail_fast(cls, value: Any) -> Literal[True]:
        if value is not True:
            raise ValueError(
                "fail_fast_on_context_overflow must be True for Report Generator stage; "
                "automatic context summarization and compaction are prohibited."
            )
        return True

    @field_validator("max_context_payload_bytes", mode="before")
    @classmethod
    def _check_max_context_bytes(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_context_payload_bytes",
            min_value=MIN_DATASET_CONTEXT_BYTES,
            max_value=MAX_DATASET_CONTEXT_BYTES,
        )

    @field_validator("max_report_input_bytes", mode="before")
    @classmethod
    def _check_max_input_bytes(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_report_input_bytes",
            min_value=MIN_REPORT_INPUT_BYTES,
            max_value=MAX_REPORT_INPUT_BYTES,
        )

    @field_validator("max_plan_steps", mode="before")
    @classmethod
    def _check_max_plan_steps(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_plan_steps",
            min_value=1,
            max_value=MAX_PLAN_STEPS,
        )

    @field_validator("max_reanalysis_steps", mode="before")
    @classmethod
    def _check_max_reanalysis_steps(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_reanalysis_steps",
            min_value=MIN_REANALYSIS_STEPS,
            max_value=MAX_REANALYSIS_STEPS,
        )

    @field_validator("max_charts", mode="before")
    @classmethod
    def _check_max_charts(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_charts",
            min_value=0,
            max_value=MAX_REPORT_CHARTS,
        )

    @field_validator("max_chart_points", mode="before")
    @classmethod
    def _check_max_chart_points(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_chart_points",
            min_value=MIN_CHART_POINTS_CONFIG,
            max_value=MAX_CHART_POINTS_CEILING,
        )

    @field_validator("max_chart_series", mode="before")
    @classmethod
    def _check_max_chart_series(cls, value: Any) -> int:
        return _validate_strict_int_bounds(
            value,
            field_name="max_chart_series",
            min_value=MIN_CHART_SERIES_CONFIG,
            max_value=MAX_CHART_SERIES_CEILING,
        )

    @field_validator(
        "allow_truncated_chart_evidence",
        "use_deterministic_report_when_no_accepted_findings",
        "allow_supporting_inspect_schema",
        mode="before",
    )
    @classmethod
    def _check_bools(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError("ReporterStageConfig boolean option must be a strict bool.")
        return value

    @field_validator("enabled_tools", mode="before")
    @classmethod
    def _check_enabled_tools(cls, value: Any) -> tuple[AnalyticalToolName, ...]:
        return _validate_enabled_tools_input(value)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ReporterStageConfig:
        """Sanitized programmatic constructor for `ReporterStageConfig`."""
        if not isinstance(data, Mapping):
            raise OrchestrationInputError(
                "Reporter stage configuration must be a mapping.",
                details={"reason": "invalid_reporter_config"},
            )
        failure_details: dict[str, Any] | None = None
        try:
            return cls(**data)
        except ValidationError as exc:
            failure_details = _collect_sanitized_validation_details(
                exc, cls, reason="invalid_reporter_config"
            )
        raise OrchestrationInputError("Invalid ReporterStageConfig.", details=failure_details)


def revalidate_reporter_stage_config(value: Any) -> ReporterStageConfig:
    """Independently revalidate a `ReporterStageConfig` against bypass construction."""
    if value is None:
        return ReporterStageConfig()
    if type(value) is not ReporterStageConfig:
        raise OrchestrationInputError(
            "config must be None or a validated ReporterStageConfig instance.",
            details={"reason": "invalid_reporter_config_type"},
        )
    payload, err_kind = _extract_strict_model_payload(value, ReporterStageConfig)
    if err_kind is not None or payload is None:
        raise OrchestrationInputError(
            "ReporterStageConfig failed strict integrity validation.",
            details={"reason": "invalid_reporter_config"},
        )
    if payload.get("fail_fast_on_context_overflow") is not True:
        raise OrchestrationInputError(
            "ReporterStageConfig requires fail_fast_on_context_overflow=True.",
            details={"reason": "invalid_reporter_config"},
        )
    failure_details: dict[str, Any] | None = None
    try:
        return ReporterStageConfig.model_validate(payload)
    except ValidationError as exc:
        failure_details = _collect_sanitized_validation_details(
            exc, ReporterStageConfig, reason="invalid_reporter_config"
        )
    raise OrchestrationInputError(
        "ReporterStageConfig failed independent schema revalidation.",
        details=failure_details,
    )


class ReporterStageMetrics(BaseModel):
    """Application-owned stage-specific deltas & cumulative accounting for Report Generator."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    provider_counters: ProviderRequestCounters
    provider_requests_used: int
    tool_calls_admitted_delta: Literal[0] = 0
    evidence_created_count: Literal[0] = 0
    cumulative_tool_calls_admitted: int
    cumulative_evidence_count: int
    accepted_findings_reported: int
    validated_charts_count: int
    report_input_bytes: int
    deterministic_non_answer_used: bool = False
    elapsed_ms: float

    @field_validator(
        "provider_requests_used",
        "cumulative_tool_calls_admitted",
        "cumulative_evidence_count",
        "accepted_findings_reported",
        "validated_charts_count",
        "report_input_bytes",
        mode="before",
    )
    @classmethod
    def _check_counts(cls, value: Any) -> int:
        return _validate_strict_non_negative_int(value, field_name="metric counter")

    @field_validator("tool_calls_admitted_delta", "evidence_created_count", mode="before")
    @classmethod
    def _check_zero_invariants(cls, value: Any) -> Literal[0]:
        if isinstance(value, bool) or value != 0:
            raise ValueError("Report Generator stage must admit 0 tools and create 0 evidence.")
        return 0

    @field_validator("deterministic_non_answer_used", mode="before")
    @classmethod
    def _check_det_flag(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError("deterministic_non_answer_used must be a strict boolean.")
        return value

    @field_validator("elapsed_ms", mode="before")
    @classmethod
    def _check_elapsed_ms(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("elapsed_ms must be a finite non-negative number.")
        fval = float(value)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError("elapsed_ms must be a finite non-negative number.")
        return fval


class ReportGeneratorStageResult(BaseModel):
    """Application-owned result returned by `run_report_generator_stage()`."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    report: FinalAnalyticalReport
    metrics: ReporterStageMetrics

    @model_validator(mode="after")
    def _check_stage_result_alignment(self) -> ReportGeneratorStageResult:
        if len(self.report.verified_findings) != self.metrics.accepted_findings_reported:
            raise ValueError(
                "metrics.accepted_findings_reported must match len(report.verified_findings)."
            )
        if len(self.report.validated_chart_specs) != self.metrics.validated_charts_count:
            raise ValueError(
                "metrics.validated_charts_count must match len(report.validated_chart_specs)."
            )
        expected_det = self.report.report_generation_mode == "deterministic_non_answer"
        if self.metrics.deterministic_non_answer_used != expected_det:
            raise ValueError(
                "metrics.deterministic_non_answer_used must match report_generation_mode."
            )
        return self

    def get_evidence(self, evidence_id: str) -> EvidenceRecord | None:
        """Delegate defensive deep-copy evidence lookup to `self.report`."""
        return self.report.get_evidence(evidence_id)

    def get_chart_data(self, chart_id: str) -> tuple[dict[str, Any], ...] | None:
        """Delegate deterministic chart data extraction to `self.report`."""
        return self.report.get_chart_data(chart_id)
