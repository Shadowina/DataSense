"""Opt-in live Gemini smoke test for the Phase 2.3.3 Dataset Assessment smoke crew.

This test is ALWAYS skipped during normal `pytest` execution and NEVER reads `.env` files
or makes external network calls unless explicitly enabled:

    $env:DATASENSE_RUN_LIVE_LLM_TESTS = "true"
    $env:LLM_API_KEY = "<your-gemini-api-key>"
    # Optional: $env:LLM_MODEL = "gemini-3.5-flash-lite"
    Set-Location backend
    .\\.venv\\Scripts\\python.exe -m pytest tests/test_orchestration_live_smoke.py -v -rs
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from datasense.llm import LLMConfig
from datasense.orchestration import DatasetAssessment, DatasetDescription, run_dataset_assessment

LIVE_OPT_IN_ENV = "DATASENSE_RUN_LIVE_LLM_TESTS"
LIVE_SMOKE_MAX_OUTPUT_TOKENS = 512


def _live_tests_enabled() -> bool:
    return os.environ.get(LIVE_OPT_IN_ENV, "").strip().lower() == "true"


@pytest.mark.live_llm
@pytest.mark.skipif(
    not _live_tests_enabled(),
    reason=f"Opt-in live Gemini smoke test disabled (set {LIVE_OPT_IN_ENV}=true to run).",
)
def test_live_gemini_dataset_assessment_smoke(tmp_path: Path) -> None:
    """Execute one minimal live Gemini DatasetAssessment call on synthetic metadata."""
    # Load strictly from explicit process environment variables (never auto-reads .env).
    env_cfg = LLMConfig.from_env()
    env_cfg.require_api_key()

    # Cap output tokens to keep the live smoke call small and bounded.
    bounded_cfg = LLMConfig.from_mapping(
        {
            "provider": env_cfg.provider,
            "model": env_cfg.model,
            "api_key": env_cfg.api_key,
            "temperature": env_cfg.temperature,
            "max_output_tokens": min(env_cfg.max_output_tokens, LIVE_SMOKE_MAX_OUTPUT_TOKENS),
            "timeout_seconds": env_cfg.timeout_seconds,
        }
    )

    synthetic_description = DatasetDescription(
        dataset_name="synthetic_retail_smoke",
        row_count=120,
        columns=["order_date", "region", "product_category", "units_sold", "revenue"],
    )

    assessment = run_dataset_assessment(
        synthetic_description,
        llm_config=bounded_cfg,
        storage_dir=tmp_path / "live_crewai_storage",
    )

    assert isinstance(assessment, DatasetAssessment)
    assert assessment.dataset_type
    assert assessment.summary
    assert len(assessment.suggested_analyses) >= 1
    assert len(assessment.limitations) >= 1
