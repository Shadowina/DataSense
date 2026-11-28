"""Centralized, frozen Pydantic LLM configuration for DataSense (Phase 2.3.2).

Design guarantees:
- Importing this module does NOT import CrewAI, read process environment variables, access
  credentials, write local files, or initiate network requests.
- `LLM_API_KEY` is the sole explicit credential source in `from_env()` (no silent fallback
  to unrelated environment variables such as `GEMINI_API_KEY`, `GOOGLE_API_KEY`, or
  `OPENAI_API_KEY`).
- Credentials are stored as `pydantic.SecretStr` with `exclude=True` so normal `model_dump()`
  and `model_dump_json()` exclude `api_key`, while `repr()` / `str()` mask it.
- **Sanitized public construction boundary:** External and application boundaries MUST use
  `LLMConfig.from_env()` or `LLMConfig.from_mapping()` rather than calling `LLMConfig(...)`
  directly. Direct Pydantic model construction retains standard Pydantic `ValidationError`
  behavior: although `hide_input_in_errors=True` suppresses raw values in `str(exc)` and
  `repr(exc)`, Pydantic's structured `ValidationError.errors()` and `ValidationError.json()`
  still include `'input'` by default. `from_env()` and `from_mapping()` never propagate raw
  `ValidationError` instances or sensitive `__cause__`/`__context__` chains.
- Only settings actually enforced by the verified native Gemini provider (`crewai==1.15.45`
  + `google-genai==1.65.0`) are exposed; unenforced top-level `max_retries` and workflow
  token budgets are intentionally omitted at this layer.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator

from datasense.llm.exceptions import LLMConfigurationError

DEFAULT_LLM_PROVIDER: Literal["gemini"] = "gemini"
DEFAULT_LLM_MODEL = "gemini-3.5-flash-lite"
DEFAULT_LLM_TEMPERATURE = 0.1
DEFAULT_LLM_MAX_OUTPUT_TOKENS = 1024
DEFAULT_LLM_TIMEOUT_SECONDS = 30.0

_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_PLACEHOLDER_KEYS = frozenset({"your_api_key", "your-api-key", "replace_me", "changeme"})


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


class LLMConfig(BaseModel):
    """Frozen, strictly validated LLM provider configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    provider: Literal["gemini"] = DEFAULT_LLM_PROVIDER
    model: str = DEFAULT_LLM_MODEL
    api_key: SecretStr | None = Field(default=None, exclude=True)
    temperature: float = DEFAULT_LLM_TEMPERATURE
    max_output_tokens: int = DEFAULT_LLM_MAX_OUTPUT_TOKENS
    timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS

    @field_validator("provider", mode="before")
    @classmethod
    def _validate_provider(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("LLM provider must be a string ('gemini').")
        normalized = value.strip().lower()
        if normalized != "gemini":
            raise ValueError("Unsupported LLM provider; only 'gemini' is currently supported.")
        return normalized

    @field_validator("model", mode="before")
    @classmethod
    def _validate_and_normalize_model(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("LLM model identifier must be a string.")
        if _has_control_chars(value):
            raise ValueError("LLM model identifier must not contain control characters.")
        stripped = value.strip()
        if not stripped:
            raise ValueError("LLM model identifier must be a non-empty valid model name.")
        if "/" in stripped:
            prefix, remainder = stripped.split("/", 1)
            if prefix.strip().lower() != "gemini":
                raise ValueError(
                    "Model identifier provider prefix conflicts with configured provider 'gemini'."
                )
            stripped = remainder.strip()
        if "/" in stripped or not _MODEL_ID_RE.match(stripped):
            raise ValueError(
                "LLM model identifier must be a valid Gemini model ID "
                "(letters, digits, '.', '_', '-')."
            )
        return stripped

    @field_validator("api_key", mode="before")
    @classmethod
    def _validate_api_key(cls, value: Any) -> SecretStr | None:
        if value is None:
            return None
        if isinstance(value, SecretStr):
            raw = value.get_secret_value()
        elif isinstance(value, str):
            raw = value
        else:
            raise ValueError("LLM api_key must be a string, SecretStr, or None.")

        if not raw or not raw.strip():
            raise ValueError("LLM api_key must not be empty or whitespace.")
        if _has_control_chars(raw) or raw != raw.strip():
            raise ValueError(
                "LLM api_key must not contain leading/trailing whitespace or control characters."
            )
        if raw.lower() in _PLACEHOLDER_KEYS:
            raise ValueError("LLM api_key must not be a placeholder value.")
        return SecretStr(raw)

    @field_validator("temperature", mode="before")
    @classmethod
    def _validate_temperature(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("temperature must be a finite number between 0.0 and 2.0.")
        fval = float(value)
        if not math.isfinite(fval) or not (0.0 <= fval <= 2.0):
            raise ValueError("temperature must be a finite number between 0.0 and 2.0.")
        return fval

    @field_validator("max_output_tokens", mode="before")
    @classmethod
    def _validate_max_output_tokens(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("max_output_tokens must be an integer between 64 and 16384.")
        if not (64 <= value <= 16384):
            raise ValueError("max_output_tokens must be an integer between 64 and 16384.")
        return value

    @field_validator("timeout_seconds", mode="before")
    @classmethod
    def _validate_timeout_seconds(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("timeout_seconds must be a finite number > 0.0 and <= 300.0.")
        fval = float(value)
        if not math.isfinite(fval) or not (0.0 < fval <= 300.0):
            raise ValueError("timeout_seconds must be a finite number > 0.0 and <= 300.0.")
        return fval

    @property
    def crewai_model_name(self) -> str:
        """Return canonical CrewAI native provider model string (`gemini/<model>`)."""
        return f"{self.provider}/{self.model}"

    @property
    def timeout_ms(self) -> int:
        """Convert positive timeout_seconds to integer milliseconds (guaranteed >= 1)."""
        return max(1, round(self.timeout_seconds * 1000))

    @property
    def has_api_key(self) -> bool:
        """Return True when a non-empty API key is configured."""
        return self.api_key is not None

    def require_api_key(self) -> str:
        """Return raw API key secret for provider construction or raise LLMConfigurationError."""
        if self.api_key is None:
            raise LLMConfigurationError(
                "LLM_API_KEY is required to construct a Gemini LLM instance.",
                details={"provider": self.provider, "env_var": "LLM_API_KEY"},
            )
        return self.api_key.get_secret_value()

    @classmethod
    def _validate_sanitized(cls, payload: Mapping[str, Any], *, message: str) -> LLMConfig:
        """Construct `LLMConfig` while translating validation failures into sanitized errors.

        Captures only allowlisted field names (never arbitrary extra-field keys or raw input
        values) inside the `except` block and raises `LLMConfigurationError` outside the
        handler so no raw `ValidationError` remains attached via `__cause__` or `__context__`.
        """
        invalid_known: set[str] = set()
        has_unexpected = False
        try:
            return cls(**payload)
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
        raise LLMConfigurationError(message, details=details)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> LLMConfig:
        """Sanitized public boundary for programmatic `LLMConfig` construction.

        Validates a configuration mapping without ever propagating raw Pydantic
        `ValidationError` objects, raw credentials, arbitrary extra-field keys, or
        sensitive `__cause__`/`__context__` chains.
        """
        if not isinstance(data, Mapping):
            raise LLMConfigurationError(
                "LLM configuration input must be a mapping.",
                details={"reason": "invalid_config_mapping"},
            )
        return cls._validate_sanitized(data, message="Invalid LLM configuration.")

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        env_file: str | Path | None = None,
    ) -> LLMConfig:
        """Load LLMConfig explicitly from process environment (and optional explicit env_file).

        - Never silently searches parent directories for `.env` files.
        - Never falls back to unrelated provider variables (`GEMINI_API_KEY`, `GOOGLE_API_KEY`,
          `OPENAI_API_KEY`).
        - Process `environ` values take precedence over values in an explicitly provided `env_file`.
        - An unset or empty (`""`) `LLM_API_KEY` produces `api_key=None` so configuration can be
          inspected safely without credentials; whitespace-only or malformed keys are rejected.
        - Note: `dotenv_values(env_path)` works even when `PYTHON_DOTENV_DISABLED=1` is set
          for CrewAI runtime isolation.
        """
        merged: dict[str, str] = {}
        if env_file is not None:
            env_path = Path(env_file)
            if not env_path.is_file():
                raise LLMConfigurationError(
                    "Specified environment file does not exist.",
                    details={"reason": "env_file_not_found"},
                )
            read_err_type: str | None = None
            raw_file_vals: dict[str, str | None] = {}
            try:
                raw_file_vals = dict(dotenv_values(env_path))
            except (OSError, UnicodeError) as exc:
                read_err_type = type(exc).__name__
            if read_err_type is not None:
                raise LLMConfigurationError(
                    "Failed to read specified environment file.",
                    details={"reason": "env_file_read_failed", "error_type": read_err_type},
                )
            for k, v in raw_file_vals.items():
                if v is not None:
                    merged[k] = v

        source_env = os.environ if environ is None else environ
        for env_key in (
            "LLM_PROVIDER",
            "LLM_MODEL",
            "LLM_API_KEY",
            "LLM_TEMPERATURE",
            "LLM_MAX_OUTPUT_TOKENS",
            "LLM_TIMEOUT_SECONDS",
        ):
            if env_key in source_env:
                merged[env_key] = source_env[env_key]

        payload: dict[str, Any] = {}

        if merged.get("LLM_PROVIDER", "") != "":
            payload["provider"] = merged["LLM_PROVIDER"]

        if merged.get("LLM_MODEL", "") != "":
            payload["model"] = merged["LLM_MODEL"]

        if "LLM_API_KEY" in merged:
            raw_key = merged["LLM_API_KEY"]
            if raw_key == "":
                payload["api_key"] = None
            else:
                payload["api_key"] = raw_key

        if merged.get("LLM_TEMPERATURE", "") != "":
            payload["temperature"] = _parse_env_float(merged["LLM_TEMPERATURE"], "LLM_TEMPERATURE")

        if merged.get("LLM_MAX_OUTPUT_TOKENS", "") != "":
            payload["max_output_tokens"] = _parse_env_int(
                merged["LLM_MAX_OUTPUT_TOKENS"], "LLM_MAX_OUTPUT_TOKENS"
            )

        if merged.get("LLM_TIMEOUT_SECONDS", "") != "":
            payload["timeout_seconds"] = _parse_env_float(
                merged["LLM_TIMEOUT_SECONDS"], "LLM_TIMEOUT_SECONDS"
            )

        return cls._validate_sanitized(payload, message="Invalid LLM environment configuration.")


def _parse_env_float(raw: str, env_name: str) -> float:
    parsed: float | None = None
    try:
        parsed = float(raw.strip())
    except (TypeError, ValueError, AttributeError):
        parsed = None
    if parsed is None or not math.isfinite(parsed):
        raise LLMConfigurationError(
            f"Environment variable '{env_name}' must be a valid finite number.",
            details={"env_var": env_name},
        )
    return parsed


def _parse_env_int(raw: str, env_name: str) -> int:
    if not isinstance(raw, str):
        raise LLMConfigurationError(
            f"Environment variable '{env_name}' must be a valid integer.",
            details={"env_var": env_name},
        )
    stripped = raw.strip()
    if not re.fullmatch(r"[+-]?\d+", stripped):
        raise LLMConfigurationError(
            f"Environment variable '{env_name}' must be a valid integer.",
            details={"env_var": env_name},
        )
    return int(stripped)
