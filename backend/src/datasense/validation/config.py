"""Configuration for restrictive, schema-aware SQL validation (Phase 2.2)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SQLValidationConfig(BaseModel):
    """Configurable complexity, syntax, and result limits for SQL validation.

    OFFSET is rejected initially (`allow_offset=False`) to keep result bounds simple
    and deterministic.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_sql_length: int = Field(default=4_000, ge=32, le=50_000)
    max_ast_nodes: int = Field(default=200, ge=10, le=2_000)
    max_ast_depth: int = Field(default=16, ge=3, le=64)
    max_selected_expressions: int = Field(default=50, ge=1, le=500)
    max_group_by_expressions: int = Field(default=10, ge=1, le=50)
    max_function_calls: int = Field(default=30, ge=1, le=200)
    max_in_list_items: int = Field(default=50, ge=1, le=500)
    max_query_limit: int = Field(default=1_000, ge=1, le=100_000)
    allow_select_star: bool = True
    allow_offset: Literal[False] = False
