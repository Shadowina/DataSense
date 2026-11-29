"""Native CrewAI Gemini LLM factory (Phase 2.3.2).

Verified parameter mapping & runtime semantics (`crewai==1.15.45` + `google-genai==1.65.0`):
- Uses CrewAI's native `GeminiCompletion` provider (`LLM(model="gemini/<model_id>")`);
  LiteLLM is neither installed nor used, and Vertex AI is disabled (`use_vertexai=False`).
- Forwards `temperature` and `max_output_tokens` explicitly (NOT `max_tokens`, which
  `GeminiCompletion` accepts on its model but silently ignores in `GenerateContentConfig`).
- Forwards HTTP timeout and retry controls through `client_params={"http_options":
  HttpOptions(timeout=config.timeout_ms, retry_options=HttpRetryOptions(attempts=1))}`
  (NOT top-level `timeout` / `max_retries`, which `GeminiCompletion` stores in
  `additional_params` and never forwards to `google.genai.Client`).
- Retry & timeout semantics:
  - `HttpOptions.timeout` is a per-HTTP-request timeout in milliseconds (guaranteed >= 1 ms),
    NOT a hard workflow or OS process deadline.
  - `HttpRetryOptions(attempts=1)` disables additional SDK-level HTTP retries so they do not
    multiply with CrewAI's built-in `BaseLLM.call` rate-limit retry wrapper (hardcoded to
    up to 3 total attempts on 429/rate-limit errors).
  - Future Agent/Task retry settings must account for CrewAI's built-in 3-attempt wrapper.
  - `TD-008` process-level isolation remains mandatory before public or multi-tenant use.
- Construction never performs an API request; each call returns a fresh LLM instance so
  per-run `token_usage` accounting never bleeds across runs.
- Upstream provider secret-exposure warning: the returned `GeminiCompletion` instance and
  its underlying `google.genai.Client` retain the raw API key in process memory (as a plain
  `str` field on CrewAI's `BaseLLM`). Callers MUST NOT log or serialize `repr(llm)`,
  `str(llm)`, `llm.model_dump()`, or arbitrary provider/client objects. Prefer explicitly
  selected non-sensitive diagnostics from `LLMConfig` (such as `provider`, `model`,
  `temperature`, `max_output_tokens`, `timeout_seconds`, and `has_api_key`).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from datasense.llm.config import LLMConfig
from datasense.llm.exceptions import LLMConfigurationError, LLMInitializationError
from datasense.llm.runtime import initialize_crewai_runtime


def validate_native_gemini_llm(llm: Any) -> None:
    """Verify an LLM instance is CrewAI's native GeminiCompletion without LiteLLM or Vertex AI.

    Preserves lazy import hygiene: if CrewAI's native Gemini provider module has not been imported
    yet, `llm` cannot be an approved `GeminiCompletion` instance, so validation fails closed
    without importing CrewAI or initializing runtime storage.
    """
    gemini_mod = sys.modules.get("crewai.llms.providers.gemini.completion")
    gemini_cls = getattr(gemini_mod, "GeminiCompletion", None) if gemini_mod is not None else None
    if gemini_cls is None or not isinstance(llm, gemini_cls):
        raise LLMInitializationError(
            "CrewAI did not resolve to the native GeminiCompletion provider.",
            details={"resolved_type": type(llm).__name__},
        )
    if getattr(llm, "is_litellm", False):
        raise LLMInitializationError(
            "Unexpected LiteLLM fallback detected; only the native Gemini provider is permitted.",
            details={"reason": "unexpected_litellm_fallback"},
        )
    if getattr(llm, "use_vertexai", False):
        raise LLMInitializationError(
            "Vertex AI mode is not enabled; expected native Gemini Developer API mode.",
            details={"reason": "unexpected_vertexai_mode"},
        )


def build_crewai_llm(
    config: LLMConfig,
    *,
    storage_dir: str | Path | None = None,
) -> Any:
    """Build a fresh native CrewAI Gemini LLM instance from validated `LLMConfig`.

    Initializes CrewAI privacy and storage environment settings before the first `crewai`
    import, validates non-blank credentials, enforces native `GeminiCompletion` selection
    without LiteLLM or Vertex AI, and forwards verified `google-genai` HTTP options.
    """
    if not isinstance(config, LLMConfig):
        raise LLMConfigurationError(
            "config must be an instance of LLMConfig.",
            details={"reason": "invalid_config_type"},
        )
    if config.provider != "gemini":
        raise LLMConfigurationError(
            "Only the native 'gemini' provider is supported.",
            details={"provider": config.provider},
        )

    api_key_secret = config.require_api_key()
    initialize_crewai_runtime(storage_dir=storage_dir)

    import_err_type: str | None = None
    LLM_cls: Any = None
    GeminiCompletion_cls: Any = None
    genai_types_mod: Any = None
    try:
        from crewai import LLM as _LLM
        from crewai.llms.providers.gemini.completion import (
            GeminiCompletion as _GeminiCompletion,
        )
        from google.genai import types as _genai_types

        LLM_cls = _LLM
        GeminiCompletion_cls = _GeminiCompletion
        genai_types_mod = _genai_types
    except Exception as exc:
        import_err_type = type(exc).__name__

    if import_err_type is not None:
        raise LLMInitializationError(
            "Failed to import CrewAI native Gemini provider dependencies.",
            details={"error_type": import_err_type},
        )

    timeout_ms = config.timeout_ms
    http_options = genai_types_mod.HttpOptions(
        timeout=timeout_ms,
        retry_options=genai_types_mod.HttpRetryOptions(attempts=1),
    )

    init_err_type: str | None = None
    llm: Any = None
    try:
        llm = LLM_cls(
            model=config.crewai_model_name,
            api_key=api_key_secret,
            temperature=config.temperature,
            max_output_tokens=config.max_output_tokens,
            use_vertexai=False,
            client_params={"http_options": http_options},
        )
    except Exception as exc:
        init_err_type = type(exc).__name__

    if init_err_type is not None:
        raise LLMInitializationError(
            "Failed to initialize native CrewAI Gemini LLM instance.",
            details={
                "provider": config.provider,
                "model": config.model,
                "error_type": init_err_type,
            },
        )

    if not isinstance(llm, GeminiCompletion_cls):
        raise LLMInitializationError(
            "CrewAI did not resolve to the native GeminiCompletion provider.",
            details={"resolved_type": type(llm).__name__},
        )
    validate_native_gemini_llm(llm)

    return llm
