"""Offline tests for native CrewAI Gemini factory construction and SDK parameter forwarding."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from datasense.llm import LLMConfig, LLMConfigurationError, build_crewai_llm

BACKEND_SRC = str(Path(__file__).resolve().parents[1] / "src")
DUMMY_SECRET = "AIzaSy_DUMMY_FACTORY_SECRET_1122334455"


def _isolated_env(tmp_path: Path) -> dict[str, str]:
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
    local_appdata = tmp_path / "local_appdata"
    local_appdata.mkdir(parents=True, exist_ok=True)
    env["LOCALAPPDATA"] = str(local_appdata)
    env["PYTHONPATH"] = BACKEND_SRC
    return env


def test_build_crewai_llm_rejects_missing_credentials_and_bad_config_type() -> None:
    cfg = LLMConfig()  # api_key=None
    with pytest.raises(LLMConfigurationError) as exc_info:
        build_crewai_llm(cfg)
    assert exc_info.value.code == "LLM_CONFIGURATION_ERROR"

    with pytest.raises(LLMConfigurationError):
        build_crewai_llm({"model": "gemini-3.5-flash-lite"})  # type: ignore[arg-type]


def test_factory_constructs_native_gemini_forwards_sdk_options_and_makes_no_network_calls(
    tmp_path: Path,
) -> None:
    storage_dir = tmp_path / "factory_storage"
    script = f"""
import json, socket
from unittest.mock import MagicMock
from pydantic import BaseModel, ConfigDict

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

from datasense.llm import LLMConfig, build_crewai_llm

cfg = LLMConfig(
    provider="gemini",
    model="gemini/gemini-3.5-flash-lite",
    api_key={DUMMY_SECRET!r},
    temperature=0.2,
    max_output_tokens=512,
    timeout_seconds=12.5,
)

llm1 = build_crewai_llm(cfg, storage_dir={str(storage_dir)!r})
llm2 = build_crewai_llm(cfg, storage_dir={str(storage_dir)!r})

from crewai.llms.providers.gemini.completion import GeminiCompletion
from google.genai import types as genai_types

# Fresh distinct native Gemini instances, no LiteLLM, no Vertex AI, zero network calls.
assert llm1 is not llm2
assert isinstance(llm1, GeminiCompletion)
assert llm1.is_litellm is False
assert llm1.use_vertexai is False
assert llm1.model == "gemini-3.5-flash-lite"
assert llm1.temperature == 0.2
assert llm1.max_output_tokens == 512
assert llm1.max_tokens is None
assert "timeout" not in llm1.additional_params
assert "max_retries" not in llm1.additional_params
assert attempts == []

# Inspect actual google.genai.Client HTTP options created by GeminiCompletion.
sync_client = llm1._get_sync_client()
http_opts = sync_client._api_client._http_options
assert http_opts.timeout == 12500
assert http_opts.retry_options is not None
assert http_opts.retry_options.attempts == 1
assert sync_client._api_client.vertexai is False
assert sync_client._api_client.api_key == {DUMMY_SECRET!r}
assert attempts == []

# Capture CrewAI event bus emissions synchronously without spawning background
# ProactorEventLoop threads or loopback socketpairs during offline unit tests.
from crewai.events.event_bus import crewai_event_bus

emitted_events = []
crewai_event_bus.emit = lambda source, event: emitted_events.append(type(event).__name__)

# Verify actual SDK generate_content forwarding via mocked client transport.
class ProbeSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: str

captured = []
fake_resp = genai_types.GenerateContentResponse(
    candidates=[
        genai_types.Candidate(
            content=genai_types.Content(
                role="model",
                parts=[genai_types.Part.from_text(text=json.dumps({{"status": "ok"}}))],
            ),
            finish_reason=genai_types.FinishReason.STOP,
        )
    ],
    usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
        prompt_token_count=10,
        candidates_token_count=5,
        total_token_count=15,
    ),
)
mock_client = MagicMock()
def _capture_gen(model=None, contents=None, config=None, **kw):
    captured.append({{"model": model, "config": config}})
    return fake_resp
mock_client.models.generate_content.side_effect = _capture_gen
llm1._get_sync_client = lambda: mock_client

result = llm1.call([{{"role": "user", "content": "ping"}}], response_model=ProbeSchema)
assert isinstance(result, ProbeSchema) and result.status == "ok"
assert len(captured) == 1
assert captured[0]["model"] == "gemini-3.5-flash-lite"
assert captured[0]["config"].temperature == 0.2
assert captured[0]["config"].max_output_tokens == 512
assert captured[0]["config"].response_mime_type == "application/json"
assert captured[0]["config"].response_json_schema is not None
assert "LLMCallStartedEvent" in emitted_events
assert "LLMCallCompletedEvent" in emitted_events
assert attempts == []
print("FACTORY_FORWARDING_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=_isolated_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "FACTORY_FORWARDING_OK" in proc.stdout


def test_factory_sanitizes_initialization_errors_without_leaking_secret(tmp_path: Path) -> None:
    storage_dir = tmp_path / "err_storage"
    # Run cleanly with runtime initialized before importing crewai, then patch crewai.LLM.
    script = f"""
import json, traceback
from unittest.mock import patch
from datasense.llm import (
    LLMConfig,
    LLMInitializationError,
    build_crewai_llm,
    initialize_crewai_runtime,
)

initialize_crewai_runtime(storage_dir={str(storage_dir)!r})
import crewai

secret = {DUMMY_SECRET!r}
cfg = LLMConfig(api_key=secret)

with patch("crewai.LLM", side_effect=RuntimeError(f"boom with {{secret}}")):
    try:
        build_crewai_llm(cfg, storage_dir={str(storage_dir)!r})
    except LLMInitializationError as exc:
        tb_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        assert secret not in str(exc)
        assert secret not in repr(exc)
        assert secret not in json.dumps(exc.details)
        assert secret not in tb_text
        assert exc.__cause__ is None
        assert exc.__context__ is None
        print("FACTORY_ERROR_SANITIZED")
    else:
        raise AssertionError("Expected LLMInitializationError")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=_isolated_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "FACTORY_ERROR_SANITIZED" in proc.stdout
