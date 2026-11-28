"""Offline unit tests for centralized LLMConfig validation, env loading, and secret redaction."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import traceback
from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from datasense.llm import (
    DEFAULT_LLM_MAX_OUTPUT_TOKENS,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_LLM_TEMPERATURE,
    DEFAULT_LLM_TIMEOUT_SECONDS,
    LLMConfig,
    LLMConfigurationError,
)

DUMMY_KEY = "AIzaSy_DUMMY_CONFIG_SECRET_987654321"


def test_default_config_values_and_derived_properties() -> None:
    cfg = LLMConfig()
    assert cfg.provider == DEFAULT_LLM_PROVIDER == "gemini"
    assert cfg.model == DEFAULT_LLM_MODEL == "gemini-3.5-flash-lite"
    assert cfg.crewai_model_name == "gemini/gemini-3.5-flash-lite"
    assert cfg.api_key is None
    assert cfg.has_api_key is False
    assert cfg.temperature == DEFAULT_LLM_TEMPERATURE == 0.1
    assert cfg.max_output_tokens == DEFAULT_LLM_MAX_OUTPUT_TOKENS == 1024
    assert cfg.timeout_seconds == DEFAULT_LLM_TIMEOUT_SECONDS == 30.0
    assert cfg.timeout_ms == 30_000


def test_model_normalization_and_provider_prefix_enforcement() -> None:
    c1 = LLMConfig(model="gemini/gemini-3.5-flash-lite")
    assert c1.model == "gemini-3.5-flash-lite"
    assert c1.crewai_model_name == "gemini/gemini-3.5-flash-lite"

    c2 = LLMConfig(model="  GEMINI/gemini-3.8-flash  ")
    assert c2.model == "gemini-3.8-flash"
    assert c2.crewai_model_name == "gemini/gemini-3.8-flash"

    for bad_model in (
        "",
        "   ",
        "openai/gpt-4.1-mini",
        "anthropic/claude-sonnet-4-5",
        "vertex_ai/gemini-3.5-flash-lite",
        "gemini/",
        "gemini/a/b",
        "bad model name",
        "gemini-3.5-flash-lite\n",
    ):
        with pytest.raises(ValidationError):
            LLMConfig(model=bad_model)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"provider": "openai"},
        {"provider": "anthropic"},
        {"provider": 123},
        {"temperature": -0.1},
        {"temperature": 2.1},
        {"temperature": math.nan},
        {"temperature": math.inf},
        {"temperature": -math.inf},
        {"temperature": True},
        {"temperature": "0.1"},
        {"max_output_tokens": 63},
        {"max_output_tokens": 16385},
        {"max_output_tokens": 100.5},
        {"max_output_tokens": True},
        {"max_output_tokens": "1024"},
        {"timeout_seconds": 0.0},
        {"timeout_seconds": -5.0},
        {"timeout_seconds": 300.1},
        {"timeout_seconds": math.nan},
        {"timeout_seconds": math.inf},
        {"timeout_seconds": False},
        {"timeout_seconds": "30"},
        {"max_retries": 2},
        {"max_token_budget": 1000},
    ],
)
def test_rejects_invalid_types_nonfinite_out_of_range_and_extra_fields(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        LLMConfig(**kwargs)  # type: ignore[arg-type]


def test_tiny_positive_timeout_never_converts_to_zero_ms() -> None:
    cfg = LLMConfig(timeout_seconds=0.0001)
    assert cfg.timeout_ms == 1


@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        "   ",
        f" {DUMMY_KEY}",
        f"{DUMMY_KEY}\n",
        f"{DUMMY_KEY}\x00",
        "YOUR_API_KEY",
        "your-api-key",
        12345,
    ],
)
def test_rejects_blank_malformed_and_placeholder_api_keys(bad_key: object) -> None:
    with pytest.raises(ValidationError) as exc_info:
        LLMConfig(api_key=bad_key)  # type: ignore[arg-type]
    assert DUMMY_KEY not in str(exc_info.value)


def test_config_is_frozen_and_excludes_secrets_from_serialization_and_repr() -> None:
    cfg = LLMConfig(api_key=SecretStr(DUMMY_KEY))
    assert cfg.has_api_key is True
    assert cfg.require_api_key() == DUMMY_KEY

    with pytest.raises(ValidationError):
        cfg.model = "gemini-3.8-flash"  # type: ignore[misc]

    dumped = cfg.model_dump()
    assert "api_key" not in dumped
    assert DUMMY_KEY not in json.dumps(dumped)
    assert DUMMY_KEY not in cfg.model_dump_json()
    assert DUMMY_KEY not in repr(cfg)
    assert DUMMY_KEY not in str(cfg)


def test_from_env_loading_precedence_and_no_unrelated_key_fallback(tmp_path: Path) -> None:
    # Unrelated provider keys must NEVER be silently consumed.
    cfg_no_key = LLMConfig.from_env(
        {
            "GEMINI_API_KEY": DUMMY_KEY,
            "GOOGLE_API_KEY": DUMMY_KEY,
            "OPENAI_API_KEY": DUMMY_KEY,
            "LLM_API_KEY": "",
        }
    )
    assert cfg_no_key.api_key is None
    assert cfg_no_key.has_api_key is False
    with pytest.raises(LLMConfigurationError) as req_exc:
        cfg_no_key.require_api_key()
    assert req_exc.value.code == "LLM_CONFIGURATION_ERROR"

    # Explicit env_file loading with process env override.
    env_file = tmp_path / "synthetic.env"
    env_file.write_text(
        "LLM_PROVIDER=gemini\n"
        "LLM_MODEL=gemini-3.8-flash\n"
        f"LLM_API_KEY={DUMMY_KEY}\n"
        "LLM_TEMPERATURE=0.25\n"
        "LLM_MAX_OUTPUT_TOKENS=2048\n"
        "LLM_TIMEOUT_SECONDS=45.5\n",
        encoding="utf-8",
    )
    cfg_file = LLMConfig.from_env({}, env_file=env_file)
    assert cfg_file.model == "gemini-3.8-flash"
    assert cfg_file.temperature == 0.25
    assert cfg_file.max_output_tokens == 2048
    assert cfg_file.timeout_seconds == 45.5
    assert cfg_file.require_api_key() == DUMMY_KEY

    cfg_override = LLMConfig.from_env(
        {"LLM_MODEL": "gemini/gemini-3.5-flash-lite"}, env_file=env_file
    )
    assert cfg_override.model == "gemini-3.5-flash-lite"

    # Missing explicit env_file fails cleanly.
    with pytest.raises(LLMConfigurationError):
        LLMConfig.from_env({}, env_file=tmp_path / "does_not_exist.env")


def test_from_env_errors_redact_sensitive_raw_values_and_clear_context() -> None:
    for sensitive_env in (
        {"LLM_API_KEY": f"  {DUMMY_KEY}  "},
        {"LLM_API_KEY": f"{DUMMY_KEY}\n"},
        {"LLM_API_KEY": f"{DUMMY_KEY}\x00"},
        {"LLM_TEMPERATURE": DUMMY_KEY},
        {"LLM_MAX_OUTPUT_TOKENS": DUMMY_KEY},
        {"LLM_TIMEOUT_SECONDS": DUMMY_KEY},
    ):
        with pytest.raises(LLMConfigurationError) as exc_info:
            LLMConfig.from_env(sensitive_env)
        exc = exc_info.value
        tb_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        assert DUMMY_KEY not in str(exc)
        assert DUMMY_KEY not in repr(exc)
        assert DUMMY_KEY not in json.dumps(exc.details)
        assert DUMMY_KEY not in tb_text
        assert exc.__cause__ is None
        assert exc.__context__ is None

    for bad_env in (
        {"LLM_TEMPERATURE": "nan"},
        {"LLM_TEMPERATURE": "not_a_float"},
        {"LLM_MAX_OUTPUT_TOKENS": "10.5"},
        {"LLM_TIMEOUT_SECONDS": "inf"},
        {"LLM_PROVIDER": "openai"},
    ):
        with pytest.raises(LLMConfigurationError) as exc_info:
            LLMConfig.from_env(bad_env)
        assert exc_info.value.__cause__ is None
        assert exc_info.value.__context__ is None


def test_from_mapping_sanitized_boundary_redacts_secrets_extra_keys_and_context() -> None:
    # Valid mapping preserves exact config behavior.
    cfg = LLMConfig.from_mapping(
        {
            "provider": "gemini",
            "model": "gemini/gemini-3.8-flash",
            "api_key": DUMMY_KEY,
            "temperature": 0.25,
            "max_output_tokens": 512,
            "timeout_seconds": 15.0,
        }
    )
    assert cfg.model == "gemini-3.8-flash"
    assert cfg.require_api_key() == DUMMY_KEY
    assert "api_key" not in cfg.model_dump()

    # Non-mapping input rejected cleanly.
    with pytest.raises(LLMConfigurationError) as bad_type_exc:
        LLMConfig.from_mapping(["not", "a", "mapping"])  # type: ignore[arg-type]
    assert bad_type_exc.value.details == {"reason": "invalid_config_mapping"}
    assert bad_type_exc.value.__cause__ is None
    assert bad_type_exc.value.__context__ is None

    # Malformed secrets, arbitrary extra-field keys, and extra-field values never leak.
    for bad_mapping in (
        {"api_key": f" {DUMMY_KEY}"},
        {"api_key": f"{DUMMY_KEY}\n"},
        {"api_key": f"{DUMMY_KEY}\x00"},
        {"unknown_field": DUMMY_KEY},
        {DUMMY_KEY: "unexpected_value"},
        {"api_key": f" {DUMMY_KEY}", DUMMY_KEY: DUMMY_KEY},
    ):
        with pytest.raises(LLMConfigurationError) as exc_info:
            LLMConfig.from_mapping(bad_mapping)
        exc = exc_info.value
        tb_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        assert DUMMY_KEY not in str(exc)
        assert DUMMY_KEY not in repr(exc)
        assert DUMMY_KEY not in json.dumps(exc.details)
        assert DUMMY_KEY not in tb_text
        assert exc.__cause__ is None
        assert exc.__context__ is None

    with pytest.raises(LLMConfigurationError) as extra_only:
        LLMConfig.from_mapping({DUMMY_KEY: "x"})
    assert extra_only.value.details == {"has_unexpected_fields": True}


def test_from_env_explicit_env_file_works_with_python_dotenv_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / "explicit.env"
    env_file.write_text(f"LLM_MODEL=gemini-3.8-flash\nLLM_API_KEY={DUMMY_KEY}\n", encoding="utf-8")
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    cfg = LLMConfig.from_env({}, env_file=env_file)
    assert cfg.model == "gemini-3.8-flash"
    assert cfg.require_api_key() == DUMMY_KEY

    # Corrupt binary env_file fails cleanly without leaking path or chaining __context__.
    bad_file = tmp_path / "corrupt.env"
    bad_file.write_bytes(b"\xff\xfe\x00\x80")
    with pytest.raises(LLMConfigurationError) as read_exc:
        LLMConfig.from_env({}, env_file=bad_file)
    assert read_exc.value.details.get("reason") == "env_file_read_failed"
    assert str(tmp_path) not in str(read_exc.value)
    assert read_exc.value.__cause__ is None
    assert read_exc.value.__context__ is None


def test_importing_datasense_llm_has_no_crewai_import_or_storage_side_effects(
    tmp_path: Path,
) -> None:
    # Run in a fresh subprocess with scrubbed env, bounded timeout, and cwd=tmp_path.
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
        "import datasense.llm; "
        "assert 'crewai' not in sys.modules, 'crewai was imported eagerly'; "
        "assert 'crewai_core' not in sys.modules, 'crewai_core was imported eagerly'; "
        "assert not (pathlib.Path.cwd() / '.crewai_storage').exists(), "
        "'storage dir created eagerly'; "
        "print('IMPORT_CLEAN')"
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
    assert "IMPORT_CLEAN" in proc.stdout
