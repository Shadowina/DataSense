"""Restrictive, schema-aware SQL validation and controlled execution (Phase 2.2)."""

from datasense.validation.config import SQLValidationConfig
from datasense.validation.exceptions import SQLValidationError, SQLValidationErrorCode
from datasense.validation.models import ValidatedQuery
from datasense.validation.policy import SQL_DIALECT, SQL_POLICY_VERSION
from datasense.validation.validator import execute_validated_sql, validate_sql

__all__ = [
    "SQLValidationConfig",
    "SQLValidationError",
    "SQLValidationErrorCode",
    "SQL_DIALECT",
    "SQL_POLICY_VERSION",
    "ValidatedQuery",
    "execute_validated_sql",
    "validate_sql",
]
