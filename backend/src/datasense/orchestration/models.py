"""Strict Pydantic input and output models for the Phase 2.3.3 integration smoke crew.

Explicit validation limits (documented constants):
- `DatasetDescription`:
  - `dataset_name`: nonblank string, 1..128 chars, no control characters.
  - `row_count`: strict non-negative integer, 0..10_000_000_000 (rejects bool/float/str).
  - `columns`: 1..100 nonblank strings, each 1..128 chars, no control characters,
    no duplicate column names (exact or case-insensitive).
- `DatasetAssessment`:
  - `dataset_type`: nonblank string, 1..100 chars, no control characters.
  - `summary`: nonblank string, 1..1000 chars, no NUL/disallowed control characters.
  - `suggested_analyses`: 1..10 nonblank strings, each 1..300 chars, unique (case-insensitive).
  - `limitations`: 1..10 nonblank strings, each 1..300 chars, unique (case-insensitive).

Schema validity vs. semantic correctness:
- Passing `DatasetAssessment` validation guarantees only structural, type, length, and
  cardinality compliance. It does NOT guarantee semantic accuracy, analytical soundness,
  or that an LLM refrained from hallucinating beyond the supplied metadata; downstream
  verification and deterministic analytical tools remain required in production workflows.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from datasense.orchestration.exceptions import OrchestrationInputError

MAX_DATASET_NAME_LENGTH = 128
MAX_ROW_COUNT = 10_000_000_000
MIN_COLUMNS = 1
MAX_COLUMNS = 100
MAX_COLUMN_NAME_LENGTH = 128

MAX_DATASET_TYPE_LENGTH = 100
MAX_SUMMARY_LENGTH = 1000
MIN_SUGGESTED_ANALYSES = 1
MAX_SUGGESTED_ANALYSES = 10
MAX_SUGGESTED_ANALYSIS_LENGTH = 300
MIN_LIMITATIONS = 1
MAX_LIMITATIONS = 10
MAX_LIMITATION_LENGTH = 300


def _has_control_chars(value: str, *, allow_newlines: bool = False) -> bool:
    for ch in value:
        code = ord(ch)
        if allow_newlines and ch in ("\n", "\r", "\t"):
            continue
        if code < 32 or code == 127:
            return True
    return False


def _validate_bounded_text(
    value: Any,
    *,
    field_name: str,
    max_length: int,
    allow_newlines: bool = False,
) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    if _has_control_chars(value, allow_newlines=allow_newlines):
        raise ValueError(f"{field_name} must not contain control characters.")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be blank.")
    if len(stripped) > max_length:
        raise ValueError(f"{field_name} must be at most {max_length} characters.")
    return stripped


def _validate_bounded_unique_str_list(
    value: Any,
    *,
    field_name: str,
    min_items: int,
    max_items: int,
    max_item_length: int,
) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list of strings.")
    if not (min_items <= len(value) <= max_items):
        raise ValueError(f"{field_name} must contain between {min_items} and {max_items} items.")

    normalized: list[str] = []
    seen_casefold: set[str] = set()
    for item in value:
        clean = _validate_bounded_text(
            item,
            field_name=f"{field_name} item",
            max_length=max_item_length,
            allow_newlines=False,
        )
        folded = clean.casefold()
        if folded in seen_casefold:
            raise ValueError(f"{field_name} must not contain duplicate entries.")
        seen_casefold.add(folded)
        normalized.append(clean)
    return normalized


class DatasetDescription(BaseModel):
    """Frozen, strictly validated synthetic dataset metadata input."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    dataset_name: str
    row_count: int
    columns: list[str]

    @field_validator("dataset_name", mode="before")
    @classmethod
    def _validate_dataset_name(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="dataset_name",
            max_length=MAX_DATASET_NAME_LENGTH,
        )

    @field_validator("row_count", mode="before")
    @classmethod
    def _validate_row_count(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("row_count must be a non-negative integer.")
        if not (0 <= value <= MAX_ROW_COUNT):
            raise ValueError(f"row_count must be between 0 and {MAX_ROW_COUNT}.")
        return value

    @field_validator("columns", mode="before")
    @classmethod
    def _validate_columns(cls, value: Any) -> list[str]:
        return _validate_bounded_unique_str_list(
            value,
            field_name="columns",
            min_items=MIN_COLUMNS,
            max_items=MAX_COLUMNS,
            max_item_length=MAX_COLUMN_NAME_LENGTH,
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> DatasetDescription:
        """Sanitized public boundary for programmatic `DatasetDescription` construction.

        Never propagates raw Pydantic `ValidationError`, raw input values, arbitrary
        extra-field keys, or sensitive `__cause__`/`__context__` chains.
        """
        if not isinstance(data, Mapping):
            raise OrchestrationInputError(
                "Dataset description input must be a mapping.",
                details={"reason": "invalid_input_mapping"},
            )

        invalid_known: set[str] = set()
        has_unexpected = False
        try:
            return cls(**data)
        except ValidationError as exc:
            for err in exc.errors(include_input=False):
                loc = err.get("loc")
                if loc:
                    field_name = str(loc[0])
                    if field_name in cls.model_fields:
                        invalid_known.add(field_name)
                    else:
                        has_unexpected = True
                else:
                    has_unexpected = True

        details: dict[str, Any] = {}
        if invalid_known:
            details["invalid_fields"] = sorted(invalid_known)
        if has_unexpected:
            details["has_unexpected_fields"] = True
        raise OrchestrationInputError("Invalid dataset description input.", details=details)


class DatasetAssessment(BaseModel):
    """Frozen, strictly validated metadata-only assessment returned by the smoke crew.

    Represents a metadata-only assessment and must not claim that actual dataset rows
    were inspected or contain fabricated numerical findings or confidence scores.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    dataset_type: str
    summary: str
    suggested_analyses: list[str]
    limitations: list[str]

    @field_validator("dataset_type", mode="before")
    @classmethod
    def _validate_dataset_type(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="dataset_type",
            max_length=MAX_DATASET_TYPE_LENGTH,
        )

    @field_validator("summary", mode="before")
    @classmethod
    def _validate_summary(cls, value: Any) -> str:
        return _validate_bounded_text(
            value,
            field_name="summary",
            max_length=MAX_SUMMARY_LENGTH,
            allow_newlines=True,
        )

    @field_validator("suggested_analyses", mode="before")
    @classmethod
    def _validate_suggested_analyses(cls, value: Any) -> list[str]:
        return _validate_bounded_unique_str_list(
            value,
            field_name="suggested_analyses",
            min_items=MIN_SUGGESTED_ANALYSES,
            max_items=MAX_SUGGESTED_ANALYSES,
            max_item_length=MAX_SUGGESTED_ANALYSIS_LENGTH,
        )

    @field_validator("limitations", mode="before")
    @classmethod
    def _validate_limitations(cls, value: Any) -> list[str]:
        return _validate_bounded_unique_str_list(
            value,
            field_name="limitations",
            min_items=MIN_LIMITATIONS,
            max_items=MAX_LIMITATIONS,
            max_item_length=MAX_LIMITATION_LENGTH,
        )
