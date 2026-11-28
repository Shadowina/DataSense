"""Strict Pydantic models representing validated analytical SQL queries."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from datasense.analytics.models import ValidationMetadata


class ValidatedQuery(BaseModel):
    """Immutable output of schema- and policy-aware SQL validation.

    Note: `execute_validated_sql` does NOT accept a caller-supplied `ValidatedQuery`; it
    always re-validates candidate SQL against the active session to prevent forgery or
    schema-swap bypasses.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    approved_sql: str
    dialect: str
    policy_version: str
    dataset_fingerprint: str
    table_name: str
    referenced_columns: list[str]
    output_columns: list[str]
    explicit_limit: int | None = Field(default=None, ge=1)
    effective_max_rows: int = Field(ge=1)
    ast_node_count: int = Field(ge=1)
    ast_max_depth: int = Field(ge=1)
    function_call_count: int = Field(ge=0)
    validation_metadata: ValidationMetadata
    precision_limitations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
