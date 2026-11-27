"""Configuration for the deterministic DuckDB analytical execution engine."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field, field_validator

_SAFE_TABLE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_SIZE_SPEC_RE = re.compile(r"^\d+(?:\.\d+)?\s*(?:B|KB|MB|GB|KiB|MiB|GiB)$", re.IGNORECASE)


class AnalyticsConfig(BaseModel):
    """Resource, result, and registration bounds for an AnalyticalSession.

    Note on resource boundaries:
    - `memory_limit` caps DuckDB's internal buffer manager, not total Python process memory.
    - `query_timeout_seconds` uses DuckDB's cooperative `connection.interrupt()` hook and
      is a best-effort cancellation safeguard rather than a hard OS-level deadline.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    table_name: str = Field(
        default="dataset",
        description="Controlled SQL table name under which the validated dataset is registered.",
    )
    memory_limit: str = Field(
        default="256MB",
        description="DuckDB buffer manager memory limit (does not bound total process RAM).",
    )
    threads: int = Field(default=2, ge=1, le=16)
    max_temp_directory_size: str = Field(
        default="0B",
        description="Maximum DuckDB temporary spill size ('0B' disables disk spilling).",
    )
    query_timeout_seconds: float = Field(default=15.0, gt=0.0, le=300.0)
    max_result_rows: int = Field(default=1000, ge=1, le=100_000)
    max_result_columns: int = Field(default=100, ge=1, le=500)
    max_serialized_result_bytes: int = Field(
        default=2 * 1024 * 1024,
        ge=256,
        le=50 * 1024 * 1024,
        description=(
            "Maximum UTF-8 byte length of the serialized QueryResult.rows JSON payload "
            "(does not include ResultColumn metadata or the outer EvidenceRecord envelope)."
        ),
    )

    @field_validator("table_name")
    @classmethod
    def _validate_table_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not _SAFE_TABLE_NAME_RE.match(cleaned):
            raise ValueError(
                "table_name must be a valid ASCII SQL identifier (1-64 chars, letters/digits/_)."
            )
        return cleaned

    @field_validator("memory_limit", "max_temp_directory_size")
    @classmethod
    def _validate_size_spec(cls, value: str, info: object) -> str:
        cleaned = value.strip()
        if not _SIZE_SPEC_RE.match(cleaned):
            field_name = getattr(info, "field_name", "size")
            raise ValueError(
                f"{field_name} must be a DuckDB byte-size string such as '0B', '256MB', or '1GB'."
            )
        return cleaned
