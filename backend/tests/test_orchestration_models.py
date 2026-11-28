"""Offline unit tests for Phase 2.3.3 orchestration models, import hygiene, and validation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ValidationError

from datasense.orchestration import (
    MAX_COLUMN_NAME_LENGTH,
    MAX_COLUMNS,
    MAX_DATASET_NAME_LENGTH,
    MAX_DATASET_TYPE_LENGTH,
    MAX_LIMITATION_LENGTH,
    MAX_LIMITATIONS,
    MAX_ROW_COUNT,
    MAX_SUGGESTED_ANALYSES,
    MAX_SUGGESTED_ANALYSIS_LENGTH,
    MAX_SUMMARY_LENGTH,
    DatasetAssessment,
    DatasetDescription,
    OrchestrationInputError,
    OrchestrationOutputError,
    run_dataset_assessment,
)
from datasense.orchestration.smoke_crew import _validate_crew_output

DUMMY_SENSITIVE = "SYNTHETIC_SENSITIVE_VALUE_4455667788"


def test_dataset_description_valid_and_frozen() -> None:
    desc = DatasetDescription(
        dataset_name="  synthetic_sales.csv  ",
        row_count=0,
        columns=[" order_date ", "region", "revenue"],
    )
    assert desc.dataset_name == "synthetic_sales.csv"
    assert desc.row_count == 0
    assert desc.columns == ["order_date", "region", "revenue"]

    with pytest.raises(ValidationError):
        desc.dataset_name = "other"  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dataset_name": "", "row_count": 10, "columns": ["a"]},
        {"dataset_name": "   ", "row_count": 10, "columns": ["a"]},
        {"dataset_name": "sales\n", "row_count": 10, "columns": ["a"]},
        {"dataset_name": "x" * (MAX_DATASET_NAME_LENGTH + 1), "row_count": 10, "columns": ["a"]},
        {"dataset_name": "sales", "row_count": -1, "columns": ["a"]},
        {"dataset_name": "sales", "row_count": True, "columns": ["a"]},
        {"dataset_name": "sales", "row_count": 10.5, "columns": ["a"]},
        {"dataset_name": "sales", "row_count": "10", "columns": ["a"]},
        {"dataset_name": "sales", "row_count": MAX_ROW_COUNT + 1, "columns": ["a"]},
        {"dataset_name": "sales", "row_count": 10, "columns": []},
        {"dataset_name": "sales", "row_count": 10, "columns": "a"},
        {"dataset_name": "sales", "row_count": 10, "columns": ["a", ""]},
        {"dataset_name": "sales", "row_count": 10, "columns": ["a", "a"]},
        {"dataset_name": "sales", "row_count": 10, "columns": ["Revenue", "revenue"]},
        {"dataset_name": "sales", "row_count": 10, "columns": ["col\x00"]},
        {
            "dataset_name": "sales",
            "row_count": 10,
            "columns": ["c" * (MAX_COLUMN_NAME_LENGTH + 1)],
        },
        {
            "dataset_name": "sales",
            "row_count": 10,
            "columns": [f"c{i}" for i in range(MAX_COLUMNS + 1)],
        },
        {"dataset_name": "sales", "row_count": 10, "columns": ["a"], "extra_key": "nope"},
    ],
)
def test_dataset_description_rejects_invalid_inputs(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        DatasetDescription(**kwargs)  # type: ignore[arg-type]


def test_dataset_description_from_mapping_sanitizes_errors_and_clears_context() -> None:
    valid = DatasetDescription.from_mapping(
        {"dataset_name": "retail_sample", "row_count": 50, "columns": ["id", "amount"]}
    )
    assert valid.dataset_name == "retail_sample"
    assert valid.row_count == 50

    with pytest.raises(OrchestrationInputError) as non_map:
        DatasetDescription.from_mapping(["not", "a", "mapping"])  # type: ignore[arg-type]
    assert non_map.value.details == {"reason": "invalid_input_mapping"}
    assert non_map.value.__cause__ is None
    assert non_map.value.__context__ is None

    for bad in (
        {"dataset_name": f"{DUMMY_SENSITIVE}\n", "row_count": 1, "columns": ["a"]},
        {"dataset_name": "ok", "row_count": 1, "columns": ["a"], DUMMY_SENSITIVE: "x"},
        {"dataset_name": "ok", "row_count": 1, "columns": ["a"], "extra": DUMMY_SENSITIVE},
    ):
        with pytest.raises(OrchestrationInputError) as exc_info:
            DatasetDescription.from_mapping(bad)
        exc = exc_info.value
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        assert DUMMY_SENSITIVE not in str(exc)
        assert DUMMY_SENSITIVE not in repr(exc)
        assert DUMMY_SENSITIVE not in json.dumps(exc.details)
        assert DUMMY_SENSITIVE not in tb
        assert exc.__cause__ is None
        assert exc.__context__ is None


def test_dataset_assessment_valid_and_rejects_invalid_shapes() -> None:
    valid = DatasetAssessment(
        dataset_type="Retail transaction metadata",
        summary="Metadata describes sales columns; actual rows were not inspected.",
        suggested_analyses=["Aggregate revenue by region once data is available."],
        limitations=["Only schema metadata was supplied; no rows or values were inspected."],
    )
    assert valid.dataset_type == "Retail transaction metadata"

    with pytest.raises(ValidationError):
        valid.summary = "mutated"  # type: ignore[misc]

    invalid_payloads: list[dict[str, object]] = [
        {
            "dataset_type": "   ",
            "summary": "ok",
            "suggested_analyses": ["a"],
            "limitations": ["b"],
        },
        {
            "dataset_type": "x" * (MAX_DATASET_TYPE_LENGTH + 1),
            "summary": "ok",
            "suggested_analyses": ["a"],
            "limitations": ["b"],
        },
        {
            "dataset_type": "ok",
            "summary": "x" * (MAX_SUMMARY_LENGTH + 1),
            "suggested_analyses": ["a"],
            "limitations": ["b"],
        },
        {
            "dataset_type": "ok",
            "summary": "ok",
            "suggested_analyses": [],
            "limitations": ["b"],
        },
        {
            "dataset_type": "ok",
            "summary": "ok",
            "suggested_analyses": ["same", "SAME"],
            "limitations": ["b"],
        },
        {
            "dataset_type": "ok",
            "summary": "ok",
            "suggested_analyses": [f"a{i}" for i in range(MAX_SUGGESTED_ANALYSES + 1)],
            "limitations": ["b"],
        },
        {
            "dataset_type": "ok",
            "summary": "ok",
            "suggested_analyses": ["x" * (MAX_SUGGESTED_ANALYSIS_LENGTH + 1)],
            "limitations": ["b"],
        },
        {
            "dataset_type": "ok",
            "summary": "ok",
            "suggested_analyses": ["a"],
            "limitations": [],
        },
        {
            "dataset_type": "ok",
            "summary": "ok",
            "suggested_analyses": ["a"],
            "limitations": [f"l{i}" for i in range(MAX_LIMITATIONS + 1)],
        },
        {
            "dataset_type": "ok",
            "summary": "ok",
            "suggested_analyses": ["a"],
            "limitations": ["x" * (MAX_LIMITATION_LENGTH + 1)],
        },
        {
            "dataset_type": "ok",
            "summary": "ok",
            "suggested_analyses": ["a"],
            "limitations": ["b"],
            "confidence_score": 0.99,
        },
    ]
    for bad in invalid_payloads:
        with pytest.raises(ValidationError):
            DatasetAssessment(**bad)  # type: ignore[arg-type]


def test_independent_output_validator_rejects_missing_wrong_type_extra_and_corrupt_models() -> None:
    # 1. Missing output container or missing pydantic attribute
    with pytest.raises(OrchestrationOutputError) as e_none:
        _validate_crew_output(None)
    assert e_none.value.details == {"reason": "missing_crew_output"}

    with pytest.raises(OrchestrationOutputError) as e_missing:
        _validate_crew_output(SimpleNamespace(pydantic=None, raw=DUMMY_SENSITIVE))
    assert e_missing.value.details == {"reason": "missing_structured_output"}
    assert DUMMY_SENSITIVE not in str(e_missing.value)

    # 2. Wrong Pydantic model class
    class OtherModel(BaseModel):
        foo: str = "bar"

    with pytest.raises(OrchestrationOutputError) as e_wrong:
        _validate_crew_output(SimpleNamespace(pydantic=OtherModel()))
    assert e_wrong.value.details["reason"] == "unexpected_output_type"

    # 3. Corrupt model constructed via model_construct bypassing validators
    corrupt = DatasetAssessment.model_construct(
        dataset_type="   ",
        summary=DUMMY_SENSITIVE,
        suggested_analyses=[],
        limitations=["valid limitation"],
    )
    with pytest.raises(OrchestrationOutputError) as e_corrupt:
        _validate_crew_output(SimpleNamespace(pydantic=corrupt))
    assert e_corrupt.value.details["reason"] == "invalid_structured_output"
    assert set(e_corrupt.value.details["invalid_fields"]) == {
        "dataset_type",
        "suggested_analyses",
    }
    assert DUMMY_SENSITIVE not in str(e_corrupt.value)
    assert DUMMY_SENSITIVE not in json.dumps(e_corrupt.value.details)
    assert e_corrupt.value.__cause__ is None
    assert e_corrupt.value.__context__ is None

    # 4. Unexpected extra attribute smuggled onto a model instance
    smuggled = DatasetAssessment.model_construct(
        dataset_type="Tabular",
        summary="Metadata summary.",
        suggested_analyses=["Inspect column distributions."],
        limitations=["Metadata only."],
    )
    object.__setattr__(smuggled, "fabricated_metric", DUMMY_SENSITIVE)
    with pytest.raises(OrchestrationOutputError) as e_extra:
        _validate_crew_output(SimpleNamespace(pydantic=smuggled))
    assert e_extra.value.details["reason"] == "unexpected_output_fields"
    assert DUMMY_SENSITIVE not in str(e_extra.value)

    # 5. Unexpected extra field in __pydantic_extra__
    smuggled_extra = DatasetAssessment.model_construct(
        dataset_type="Tabular",
        summary="Metadata summary.",
        suggested_analyses=["Inspect column distributions."],
        limitations=["Metadata only."],
    )
    object.__setattr__(smuggled_extra, "__pydantic_extra__", {"confidence": DUMMY_SENSITIVE})
    with pytest.raises(OrchestrationOutputError) as e_pyd_extra:
        _validate_crew_output(SimpleNamespace(pydantic=smuggled_extra))
    assert e_pyd_extra.value.details["reason"] == "unexpected_output_fields"
    assert DUMMY_SENSITIVE not in str(e_pyd_extra.value)


def test_run_dataset_assessment_rejects_invalid_caller_arguments_without_crewai_import() -> None:
    desc = DatasetDescription(dataset_name="sample", row_count=5, columns=["a"])

    with pytest.raises(OrchestrationInputError) as e_desc:
        run_dataset_assessment({"dataset_name": "sample"})  # type: ignore[arg-type]
    assert e_desc.value.details == {"reason": "invalid_description_type"}

    with pytest.raises(OrchestrationInputError) as e_both:
        run_dataset_assessment(desc, llm_config=object(), llm=object())  # type: ignore[arg-type]
    assert e_both.value.details == {"reason": "ambiguous_llm_configuration"}

    with pytest.raises(OrchestrationInputError) as e_cfg:
        run_dataset_assessment(desc, llm_config="not-a-config")  # type: ignore[arg-type]
    assert e_cfg.value.details == {"reason": "invalid_llm_config_type"}


def test_importing_datasense_orchestration_has_no_crewai_import_or_storage_side_effects(
    tmp_path: Path,
) -> None:
    backend_src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    for key in (
        "CREWAI_DISABLE_TELEMETRY",
        "CREWAI_TRACING_ENABLED",
        "OTEL_SDK_DISABLED",
        "PYTHON_DOTENV_DISABLED",
        "CREWAI_STORAGE_DIR",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "GOOGLE_GENAI_USE_VERTEXAI",
        "LLM_API_KEY",
        "CREWAI_USER_PAT",
    ):
        env.pop(key, None)

    script = (
        "import sys, pathlib; "
        f"sys.path.insert(0, {backend_src!r}); "
        "import datasense.orchestration; "
        "assert 'crewai' not in sys.modules, 'crewai was imported eagerly'; "
        "assert 'crewai_core' not in sys.modules, 'crewai_core was imported eagerly'; "
        "assert not (pathlib.Path.cwd() / '.crewai_storage').exists(), "
        "'storage dir created eagerly'; "
        "print('ORCHESTRATION_IMPORT_CLEAN')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "ORCHESTRATION_IMPORT_CLEAN" in proc.stdout
