"""Idempotent CrewAI runtime privacy and storage initialization (Phase 2.3.2).

Why this module exists:
- CrewAI reads `CREWAI_DISABLE_TELEMETRY`, `CREWAI_TRACING_ENABLED`, `OTEL_SDK_DISABLED`,
  `CREWAI_DISABLE_VERSION_CHECK`, and `CREWAI_STORAGE_DIR` when `crewai` is first imported
  and initialized.
- CrewAI's `ConsoleFormatter.handle_flow_started()` (invoked when a `Flow` emits
  `FlowStartedEvent`) otherwise calls `crewai_core.version.get_latest_version_from_pypi()`
  against `https://pypi.org/pypi/crewai/json` and writes `version_cache.json` under the user
  cache directory; setting `CREWAI_DISABLE_VERSION_CHECK=true` disables that outbound check.
- CrewAI also invokes `dotenv.load_dotenv()` at import time (`crewai/llm.py:90` and
  `crewai/project/crew_base.py:130`), which would otherwise walk parent directories and inject
  unrelated `.env` variables into `os.environ`. Setting `PYTHON_DOTENV_DISABLED=1` before the
  first CrewAI import disables `python-dotenv`'s `load_dotenv()` (`python-dotenv==1.2.4`)
  while preserving DataSense's explicit `dotenv_values(env_path)` loading in `LLMConfig.from_env()`.
- Even when CrewAI memory and caching are disabled (`memory=False, cache=False`), CrewAI
  still creates `latest_kickoff_task_outputs.db` and `memory/` inside `CREWAI_STORAGE_DIR`.
- On Windows, importing `crewai` also instantiates `EventListener -> TraceCollectionListener ->
  TokenManager`, which checks `LOCALAPPDATA/crewai/credentials`; tests isolate `LOCALAPPDATA`
  to a temporary directory.
- Disabling telemetry and tracing prevents anonymous CrewAI telemetry and CrewAI AMP trace
  uploads, but does NOT prevent prompts/content from being sent to the configured Gemini API
  during explicitly authorized LLM execution.
- Storage and privacy environment drift is validated at `initialize_crewai_runtime()` call
  boundaries, not continuously monitored via OS-level hooks.
- A successful write probe verifies writability at initialization time only and does not
  guarantee future filesystem availability or disk quota.
"""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
import threading
from collections.abc import MutableMapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from datasense.llm.exceptions import LLMInitializationError

CREWAI_PRIVACY_ENV_DEFAULTS: dict[str, str] = {
    "CREWAI_DISABLE_TELEMETRY": "true",
    "CREWAI_TRACING_ENABLED": "false",
    "OTEL_SDK_DISABLED": "true",
    "PYTHON_DOTENV_DISABLED": "1",
    "CREWAI_DISABLE_VERSION_CHECK": "true",
}

# Accepted truthy values per python-dotenv 1.2.4 `_load_dotenv_disabled()`.
_PYTHON_DOTENV_DISABLED_TRUTHY = frozenset({"1", "true", "t", "yes", "y"})
# Accepted truthy values per CrewAI `ConsoleFormatter._show_version_update_message_if_needed()`.
_VERSION_CHECK_DISABLED_TRUTHY = frozenset({"1", "true"})

DEFAULT_CREWAI_STORAGE_DIRNAME = ".crewai_storage"

_runtime_lock = threading.Lock()
_initialized_state: CrewAIRuntimeState | None = None


class CrewAIRuntimeState(BaseModel):
    """Immutable snapshot of DataSense's CrewAI privacy and storage initialization."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    initialized: bool
    telemetry_disabled: bool
    tracing_enabled: bool
    otel_sdk_disabled: bool
    dotenv_autoload_disabled: bool
    version_check_disabled: bool
    storage_dir: str


def _is_crewai_imported() -> bool:
    return "crewai" in sys.modules or "crewai_core" in sys.modules


def _env_value_matches_privacy_requirement(key: str, raw_value: str | None) -> bool:
    if raw_value is None:
        return False
    normalized = raw_value.strip().lower()
    if key == "PYTHON_DOTENV_DISABLED":
        return normalized in _PYTHON_DOTENV_DISABLED_TRUTHY
    if key == "CREWAI_DISABLE_VERSION_CHECK":
        return normalized in _VERSION_CHECK_DISABLED_TRUTHY
    return normalized == CREWAI_PRIVACY_ENV_DEFAULTS[key]


def _privacy_vars_match(env: MutableMapping[str, str]) -> bool:
    return all(
        _env_value_matches_privacy_requirement(key, env.get(key))
        for key in CREWAI_PRIVACY_ENV_DEFAULTS
    )


def get_default_crewai_storage_dir() -> Path:
    """Return a deterministic, working-directory-independent default CrewAI storage path.

    In a local source checkout (`<repo>/backend/src/datasense/llm/runtime.py`), anchors to
    `<repo>/.crewai_storage` regardless of the caller's current working directory (repo root,
    `backend/`, or elsewhere). When running from an installed package outside a source checkout,
    falls back to the OS temporary directory instead of assuming the installed package directory
    is writable. Production/deployed environments MUST set `CREWAI_STORAGE_DIR` (or `storage_dir`)
    explicitly.
    """
    module_path = Path(__file__).resolve()
    parents = module_path.parents
    if (
        len(parents) >= 5
        and parents[3].name == "backend"
        and (parents[3] / "pyproject.toml").is_file()
    ):
        return (parents[4] / DEFAULT_CREWAI_STORAGE_DIRNAME).resolve()
    return (Path(tempfile.gettempdir()) / "datasense_crewai_storage").resolve()


def _resolve_storage_dir(
    storage_dir: str | Path | None,
    env: MutableMapping[str, str],
) -> Path:
    if storage_dir is not None:
        raw = str(storage_dir).strip()
        if not raw:
            raise LLMInitializationError(
                "CrewAI storage directory path must not be blank.",
                details={"reason": "blank_storage_dir"},
            )
        candidate = Path(raw)
    elif env.get("CREWAI_STORAGE_DIR", "").strip():
        candidate = Path(env["CREWAI_STORAGE_DIR"].strip())
    else:
        candidate = get_default_crewai_storage_dir()

    resolved = candidate.resolve()
    lowered_parts = {part.lower() for part in resolved.parts}
    if "uploads" in lowered_parts:
        raise LLMInitializationError(
            "CrewAI storage directory must not be located inside a dataset uploads directory.",
            details={"reason": "invalid_storage_dir"},
        )
    return resolved


def _ensure_storage_dir_writable(resolved_dir: Path) -> None:
    """Create `resolved_dir` if needed and run a lightweight create-and-delete write probe.

    Raises sanitized `LLMInitializationError` without chaining raw `OSError` / OS paths.
    """
    if resolved_dir.exists() and not resolved_dir.is_dir():
        raise LLMInitializationError(
            "CrewAI runtime storage path exists and is not a directory.",
            details={"reason": "storage_dir_not_directory"},
        )

    mkdir_err_type: str | None = None
    try:
        resolved_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        mkdir_err_type = type(exc).__name__

    if mkdir_err_type is not None:
        raise LLMInitializationError(
            "Failed to initialize CrewAI runtime storage directory.",
            details={
                "reason": "storage_dir_creation_failed",
                "error_type": mkdir_err_type,
            },
        )

    probe_err_type: str | None = None
    probe_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(
            prefix=".datasense_write_probe_",
            dir=str(resolved_dir),
        )
        probe_path = Path(tmp_name)
        os.close(fd)
        probe_path.unlink()
        probe_path = None
    except OSError as exc:
        probe_err_type = type(exc).__name__
        if probe_path is not None:
            with contextlib.suppress(OSError):
                probe_path.unlink()

    if probe_err_type is not None:
        raise LLMInitializationError(
            "CrewAI runtime storage directory is not writable.",
            details={
                "reason": "storage_dir_not_writable",
                "error_type": probe_err_type,
            },
        )


def initialize_crewai_runtime(
    *,
    storage_dir: str | Path | None = None,
    environ: MutableMapping[str, str] | None = None,
) -> CrewAIRuntimeState:
    """Apply CrewAI privacy and storage settings idempotently before the first CrewAI import.

    Raises `LLMInitializationError` if:
    - `crewai` / `crewai_core` was already imported in this process before required privacy
      and storage environment variables were configured.
    - A conflicting `storage_dir` is requested, or `CREWAI_STORAGE_DIR` in the environment
      was removed or mutated after initialization (checked at initialization boundaries).
    - Existing environment variables explicitly conflict with privacy-disabled defaults, or
      privacy variables were altered or removed after initialization.
    - The storage path is invalid, inside an `uploads` directory, not a directory, cannot be
      created, or fails a lightweight write probe.
    """
    global _initialized_state

    env: MutableMapping[str, str] = os.environ if environ is None else environ
    use_global_cache = environ is None

    with _runtime_lock:
        if use_global_cache and _initialized_state is not None:
            env_storage_raw = env.get("CREWAI_STORAGE_DIR", "").strip()
            if not env_storage_raw:
                raise LLMInitializationError(
                    "CREWAI_STORAGE_DIR was removed or cleared after runtime initialization.",
                    details={"reason": "conflicting_storage_dir"},
                )
            env_storage_resolved = str(Path(env_storage_raw).resolve())
            if env_storage_resolved != _initialized_state.storage_dir:
                raise LLMInitializationError(
                    "CREWAI_STORAGE_DIR was altered after runtime initialization.",
                    details={"reason": "conflicting_storage_dir"},
                )
            if storage_dir is not None:
                requested_dir = _resolve_storage_dir(storage_dir, env)
                if str(requested_dir) != _initialized_state.storage_dir:
                    raise LLMInitializationError(
                        "CrewAI runtime is already initialized with a different storage directory.",
                        details={"reason": "conflicting_storage_dir"},
                    )
            if not _privacy_vars_match(env):
                raise LLMInitializationError(
                    "CrewAI privacy environment variables were altered after initialization.",
                    details={"reason": "conflicting_privacy_env"},
                )
            return _initialized_state

        resolved_dir = _resolve_storage_dir(storage_dir, env)

        if _is_crewai_imported():
            existing_storage = env.get("CREWAI_STORAGE_DIR", "").strip()
            storage_matches = bool(existing_storage) and (
                Path(existing_storage).resolve() == resolved_dir
            )
            if not _privacy_vars_match(env) or not storage_matches:
                raise LLMInitializationError(
                    "CrewAI was imported before DataSense runtime privacy and storage settings "
                    "were initialized; cannot guarantee telemetry and tracing are disabled.",
                    details={"reason": "premature_crewai_import"},
                )

        # Fail closed if caller explicitly set conflicting privacy/dotenv settings prior to init.
        for key, required_val in CREWAI_PRIVACY_ENV_DEFAULTS.items():
            existing_val = env.get(key)
            if existing_val is not None and not _env_value_matches_privacy_requirement(
                key, existing_val
            ):
                raise LLMInitializationError(
                    f"Environment variable '{key}' conflicts with required privacy default "
                    f"'{required_val}'.",
                    details={"env_var": key, "reason": "conflicting_privacy_env"},
                )

        _ensure_storage_dir_writable(resolved_dir)

        for key, required_val in CREWAI_PRIVACY_ENV_DEFAULTS.items():
            if not _env_value_matches_privacy_requirement(key, env.get(key)):
                env[key] = required_val
        env["CREWAI_STORAGE_DIR"] = str(resolved_dir)

        state = CrewAIRuntimeState(
            initialized=True,
            telemetry_disabled=_env_value_matches_privacy_requirement(
                "CREWAI_DISABLE_TELEMETRY", env.get("CREWAI_DISABLE_TELEMETRY")
            ),
            tracing_enabled=not _env_value_matches_privacy_requirement(
                "CREWAI_TRACING_ENABLED", env.get("CREWAI_TRACING_ENABLED")
            ),
            otel_sdk_disabled=_env_value_matches_privacy_requirement(
                "OTEL_SDK_DISABLED", env.get("OTEL_SDK_DISABLED")
            ),
            dotenv_autoload_disabled=_env_value_matches_privacy_requirement(
                "PYTHON_DOTENV_DISABLED", env.get("PYTHON_DOTENV_DISABLED")
            ),
            version_check_disabled=_env_value_matches_privacy_requirement(
                "CREWAI_DISABLE_VERSION_CHECK", env.get("CREWAI_DISABLE_VERSION_CHECK")
            ),
            storage_dir=str(resolved_dir),
        )
        if use_global_cache:
            _initialized_state = state
        return state


def get_crewai_runtime_state() -> CrewAIRuntimeState | None:
    """Return the active CrewAIRuntimeState snapshot if initialized, else None."""
    with _runtime_lock:
        return _initialized_state
