"""Offline tests for CrewAI runtime privacy initialization and import-ordering guarantees."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import pytest

from datasense.llm import (
    LLMInitializationError,
    get_default_crewai_storage_dir,
    initialize_crewai_runtime,
)

BACKEND_SRC = str(Path(__file__).resolve().parents[1] / "src")


def _clean_subprocess_env(tmp_path: Path) -> dict[str, str]:
    env = dict(os.environ)
    for key in (
        "CREWAI_DISABLE_TELEMETRY",
        "CREWAI_TRACING_ENABLED",
        "OTEL_SDK_DISABLED",
        "PYTHON_DOTENV_DISABLED",
        "CREWAI_DISABLE_VERSION_CHECK",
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
    # Isolate Windows LOCALAPPDATA so CrewAI's TokenManager never touches user AppData.
    local_appdata = tmp_path / "local_appdata"
    local_appdata.mkdir(parents=True, exist_ok=True)
    env["LOCALAPPDATA"] = str(local_appdata)
    env["PYTHONPATH"] = BACKEND_SRC
    return env


def test_runtime_initialization_sets_privacy_before_crewai_import_with_zero_network(
    tmp_path: Path,
) -> None:
    storage_dir = tmp_path / "isolated_crewai_storage"
    script = f"""
import os, socket, sys
from pathlib import Path

# Windows-safe external network guard (permits loopback self-pipe used by ProactorEventLoop)
_orig_connect = socket.socket.connect
_orig_getaddrinfo = socket.getaddrinfo
attempts = []

def _guard_connect(self, addr):
    if isinstance(addr, tuple) and addr and addr[0] in ("127.0.0.1", "::1"):
        return _orig_connect(self, addr)
    attempts.append(("connect", addr))
    raise RuntimeError(f"Blocked external connect: {{addr!r}}")

def _guard_getaddrinfo(host, *args, **kwargs):
    if host in ("127.0.0.1", "::1", "localhost", None):
        return _orig_getaddrinfo(host, *args, **kwargs)
    attempts.append(("dns", host))
    raise RuntimeError(f"Blocked external DNS: {{host!r}}")

socket.socket.connect = _guard_connect
socket.getaddrinfo = _guard_getaddrinfo

from datasense.llm import get_crewai_runtime_state, initialize_crewai_runtime

assert get_crewai_runtime_state() is None
assert "crewai" not in sys.modules

s1 = initialize_crewai_runtime(storage_dir={str(storage_dir)!r})
s2 = initialize_crewai_runtime()
assert s1 == s2
assert s1.telemetry_disabled is True
assert s1.tracing_enabled is False
assert s1.otel_sdk_disabled is True
assert s1.dotenv_autoload_disabled is True
assert s1.version_check_disabled is True
assert Path(s1.storage_dir) == Path({str(storage_dir)!r}).resolve()
assert os.environ["CREWAI_DISABLE_TELEMETRY"] == "true"
assert os.environ["CREWAI_TRACING_ENABLED"] == "false"
assert os.environ["OTEL_SDK_DISABLED"] == "true"
assert os.environ["PYTHON_DOTENV_DISABLED"] == "1"
assert os.environ["CREWAI_DISABLE_VERSION_CHECK"] == "true"
assert os.environ["CREWAI_STORAGE_DIR"] == str(Path({str(storage_dir)!r}).resolve())

import crewai  # noqa: F401
from crewai.events.listeners.tracing import utils as tracing_utils
from crewai.telemetry import Telemetry

assert Telemetry().ready is False
assert tracing_utils.is_tracing_enabled() is False
assert attempts == []
print("RUNTIME_INIT_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=_clean_subprocess_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "RUNTIME_INIT_OK" in proc.stdout
    assert storage_dir.is_dir()


def test_premature_crewai_import_detected_and_rejected(tmp_path: Path) -> None:
    storage_dir = tmp_path / "late_storage"
    script = f"""
import crewai  # Imported BEFORE initialize_crewai_runtime!
from datasense.llm import LLMInitializationError, initialize_crewai_runtime

try:
    initialize_crewai_runtime(storage_dir={str(storage_dir)!r})
except LLMInitializationError as exc:
    assert exc.details.get("reason") == "premature_crewai_import"
    print("PREMATURE_IMPORT_CAUGHT")
else:
    raise AssertionError("Expected LLMInitializationError on premature CrewAI import")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=_clean_subprocess_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "PREMATURE_IMPORT_CAUGHT" in proc.stdout


def test_conflicting_storage_dir_and_privacy_env_vars_rejected(tmp_path: Path) -> None:
    env_conflict: dict[str, str] = {"CREWAI_TRACING_ENABLED": "true"}
    with pytest.raises(LLMInitializationError) as priv_exc:
        initialize_crewai_runtime(storage_dir=tmp_path / "s1", environ=env_conflict)
    assert priv_exc.value.details.get("reason") == "conflicting_privacy_env"

    with pytest.raises(LLMInitializationError) as upload_exc:
        initialize_crewai_runtime(storage_dir=tmp_path / "uploads" / "crewai", environ={})
    assert upload_exc.value.details.get("reason") == "invalid_storage_dir"

    # Conflicting storage_dir after process initialization in a fresh subprocess.
    script = f"""
from datasense.llm import LLMInitializationError, initialize_crewai_runtime

initialize_crewai_runtime(storage_dir={str(tmp_path / "dir_a")!r})
try:
    initialize_crewai_runtime(storage_dir={str(tmp_path / "dir_b")!r})
except LLMInitializationError as exc:
    assert exc.details.get("reason") == "conflicting_storage_dir"
    print("CONFLICTING_DIR_CAUGHT")
else:
    raise AssertionError("Expected LLMInitializationError on conflicting storage_dir")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=_clean_subprocess_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "CONFLICTING_DIR_CAUGHT" in proc.stdout


def test_python_dotenv_disabled_blocks_crewai_parent_env_autoload_and_keeps_config_consistent(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    subdir = workspace / "subdir"
    subdir.mkdir(parents=True)
    parent_env = workspace / ".env"
    parent_env.write_text(
        "CREWAI_DISABLE_TELEMETRY=false\n"
        "CREWAI_TRACING_ENABLED=true\n"
        "OTEL_SDK_DISABLED=false\n"
        "CREWAI_DISABLE_VERSION_CHECK=false\n"
        "GEMINI_API_KEY=SYNTHETIC_PARENT_GEMINI_KEY\n"
        "GOOGLE_API_KEY=SYNTHETIC_PARENT_GOOGLE_KEY\n"
        "GOOGLE_CLOUD_PROJECT=synthetic-parent-project\n"
        "GOOGLE_GENAI_USE_VERTEXAI=true\n"
        "CREWAI_USER_PAT=SYNTHETIC_PARENT_PAT\n"
        "LLM_API_KEY=SYNTHETIC_PARENT_LLM_KEY_123456\n",
        encoding="utf-8",
    )
    storage_dir = tmp_path / "dotenv_storage"
    script = f"""
import os
from datasense.llm import LLMConfig, initialize_crewai_runtime

cfg_before = LLMConfig.from_env()
assert cfg_before.api_key is None

state = initialize_crewai_runtime(storage_dir={str(storage_dir)!r})
assert state.dotenv_autoload_disabled is True
assert os.environ["PYTHON_DOTENV_DISABLED"] == "1"

import crewai  # noqa: F401
import crewai.llm  # noqa: F401

# Parent .env variables MUST NOT leak into os.environ via CrewAI's load_dotenv().
for forbidden in (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "CREWAI_USER_PAT",
    "LLM_API_KEY",
):
    assert forbidden not in os.environ, f"Parent .env leaked {{forbidden}}"

cfg_after = LLMConfig.from_env()
assert cfg_after == cfg_before

# Explicit DataSense env_file loading via dotenv_values() MUST still work.
cfg_explicit = LLMConfig.from_env({{}}, env_file={str(parent_env)!r})
assert cfg_explicit.require_api_key() == "SYNTHETIC_PARENT_LLM_KEY_123456"
print("DOTENV_ISOLATION_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(subdir),
        env=_clean_subprocess_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "DOTENV_ISOLATION_OK" in proc.stdout


def test_default_storage_path_is_deterministic_across_working_directories(tmp_path: Path) -> None:
    cwd_a = tmp_path / "cwd_a"
    cwd_b = tmp_path / "cwd_b"
    cwd_a.mkdir()
    cwd_b.mkdir()
    expected = str(get_default_crewai_storage_dir())

    results = []
    for cwd in (cwd_a, cwd_b):
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "from datasense.llm import get_default_crewai_storage_dir; "
                "print(get_default_crewai_storage_dir())",
            ],
            cwd=str(cwd),
            env=_clean_subprocess_env(tmp_path),
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        results.append(proc.stdout.strip())

    assert results[0] == results[1] == expected
    assert results[0].endswith(".crewai_storage")


def test_post_init_storage_dir_and_dotenv_env_drift_detected(tmp_path: Path) -> None:
    # Pre-init truthy PYTHON_DOTENV_DISABLED='true' accepted; falsy '0' rejected.
    env_ok: dict[str, str] = {"PYTHON_DOTENV_DISABLED": "true"}
    st = initialize_crewai_runtime(storage_dir=tmp_path / "ok_dir", environ=env_ok)
    assert st.dotenv_autoload_disabled is True

    with pytest.raises(LLMInitializationError) as bad_dotenv:
        initialize_crewai_runtime(
            storage_dir=tmp_path / "bad_dir",
            environ={"PYTHON_DOTENV_DISABLED": "0"},
        )
    assert bad_dotenv.value.details.get("reason") == "conflicting_privacy_env"

    # Post-init mutation and removal of CREWAI_STORAGE_DIR detected even when storage_dir=None.
    script = f"""
import os
from datasense.llm import LLMInitializationError, initialize_crewai_runtime

dir_a = {str(tmp_path / "dir_a")!r}
dir_b = {str(tmp_path / "dir_b")!r}
s1 = initialize_crewai_runtime(storage_dir=dir_a)
assert initialize_crewai_runtime() == s1

os.environ["CREWAI_STORAGE_DIR"] = dir_b
try:
    initialize_crewai_runtime()
except LLMInitializationError as exc:
    assert exc.details.get("reason") == "conflicting_storage_dir"
else:
    raise AssertionError("Expected drift error when CREWAI_STORAGE_DIR mutated")

os.environ.pop("CREWAI_STORAGE_DIR", None)
try:
    initialize_crewai_runtime()
except LLMInitializationError as exc:
    assert exc.details.get("reason") == "conflicting_storage_dir"
else:
    raise AssertionError("Expected drift error when CREWAI_STORAGE_DIR removed")

os.environ["CREWAI_STORAGE_DIR"] = s1.storage_dir
os.environ["PYTHON_DOTENV_DISABLED"] = "0"
try:
    initialize_crewai_runtime()
except LLMInitializationError as exc:
    assert exc.details.get("reason") == "conflicting_privacy_env"
else:
    raise AssertionError("Expected drift error when PYTHON_DOTENV_DISABLED weakened")

print("STORAGE_DRIFT_CAUGHT")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=_clean_subprocess_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "STORAGE_DRIFT_CAUGHT" in proc.stdout


def test_storage_dir_non_directory_and_write_probe_failures_sanitized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Existing regular file rejected without path leakage or chained OSError.
    reg_file = tmp_path / "not_a_dir.txt"
    reg_file.write_text("x", encoding="utf-8")
    with pytest.raises(LLMInitializationError) as file_exc:
        initialize_crewai_runtime(storage_dir=reg_file, environ={})
    exc = file_exc.value
    tb_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    assert exc.details.get("reason") == "storage_dir_not_directory"
    assert str(tmp_path) not in str(exc)
    assert str(tmp_path) not in json.dumps(exc.details)
    assert str(tmp_path) not in tb_text
    assert exc.__cause__ is None
    assert exc.__context__ is None

    # 2. Directory creation PermissionError sanitized without path leakage or __context__.
    def _fail_mkdir(self: Path, *args: object, **kwargs: object) -> None:
        raise PermissionError(f"cannot create {self}")

    monkeypatch.setattr(Path, "mkdir", _fail_mkdir)
    with pytest.raises(LLMInitializationError) as mkdir_exc:
        initialize_crewai_runtime(storage_dir=tmp_path / "uncreatable", environ={})
    assert mkdir_exc.value.details == {
        "reason": "storage_dir_creation_failed",
        "error_type": "PermissionError",
    }
    assert str(tmp_path) not in str(mkdir_exc.value)
    assert mkdir_exc.value.__cause__ is None
    assert mkdir_exc.value.__context__ is None
    monkeypatch.undo()

    # 3. Write-probe PermissionError sanitized (reliable cross-platform test on Windows).
    ro_dir = tmp_path / "existing_dir"
    ro_dir.mkdir()

    def _fail_mkstemp(*args: object, **kwargs: object) -> tuple[int, str]:
        raise PermissionError(f"read-only directory {ro_dir}")

    monkeypatch.setattr(tempfile, "mkstemp", _fail_mkstemp)
    with pytest.raises(LLMInitializationError) as probe_exc:
        initialize_crewai_runtime(storage_dir=ro_dir, environ={})
    assert probe_exc.value.details == {
        "reason": "storage_dir_not_writable",
        "error_type": "PermissionError",
    }
    assert str(tmp_path) not in str(probe_exc.value)
    assert probe_exc.value.__cause__ is None
    assert probe_exc.value.__context__ is None
    monkeypatch.undo()

    # 4. Successful write probe cleans up its temporary probe file.
    ok_dir = tmp_path / "clean_writable_dir"
    initialize_crewai_runtime(storage_dir=ok_dir, environ={})
    assert list(ok_dir.glob(".datasense_write_probe_*")) == []


def test_version_check_disable_enforcement_conflicts_and_post_init_drift(tmp_path: Path) -> None:
    from pydantic import ValidationError

    from datasense.llm import CrewAIRuntimeState

    # CrewAIRuntimeState must require explicit version_check_disabled (no default).
    with pytest.raises(ValidationError):
        CrewAIRuntimeState(
            initialized=True,
            telemetry_disabled=True,
            tracing_enabled=False,
            otel_sdk_disabled=True,
            dotenv_autoload_disabled=True,
            storage_dir=str(tmp_path),
        )  # type: ignore[call-arg]

    # Accepted pre-init truthy values ("1", "true") succeed; conflicting values fail closed.
    for accepted in ("1", "true", "TRUE"):
        env_ok: dict[str, str] = {"CREWAI_DISABLE_VERSION_CHECK": accepted}
        st = initialize_crewai_runtime(storage_dir=tmp_path / f"vc_ok_{accepted}", environ=env_ok)
        assert st.version_check_disabled is True

    for conflicting in ("false", "0", "", "no"):
        with pytest.raises(LLMInitializationError) as conflict_exc:
            initialize_crewai_runtime(
                storage_dir=tmp_path / "vc_bad",
                environ={"CREWAI_DISABLE_VERSION_CHECK": conflicting},
            )
        assert conflict_exc.value.details == {
            "env_var": "CREWAI_DISABLE_VERSION_CHECK",
            "reason": "conflicting_privacy_env",
        }

    # Post-init mutation and removal of CREWAI_DISABLE_VERSION_CHECK detected on re-init.
    script = f"""
import os
from datasense.llm import LLMInitializationError, initialize_crewai_runtime

storage_dir = {str(tmp_path / "vc_drift_storage")!r}
s1 = initialize_crewai_runtime(storage_dir=storage_dir)
assert s1.version_check_disabled is True
assert os.environ["CREWAI_DISABLE_VERSION_CHECK"] == "true"

os.environ["CREWAI_DISABLE_VERSION_CHECK"] = "false"
try:
    initialize_crewai_runtime()
except LLMInitializationError as exc:
    assert exc.details.get("reason") == "conflicting_privacy_env"
else:
    raise AssertionError("Expected drift error when CREWAI_DISABLE_VERSION_CHECK mutated")

os.environ.pop("CREWAI_DISABLE_VERSION_CHECK", None)
try:
    initialize_crewai_runtime()
except LLMInitializationError as exc:
    assert exc.details.get("reason") == "conflicting_privacy_env"
else:
    raise AssertionError("Expected drift error when CREWAI_DISABLE_VERSION_CHECK removed")

print("VERSION_CHECK_DRIFT_CAUGHT")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=_clean_subprocess_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "VERSION_CHECK_DRIFT_CAUGHT" in proc.stdout
