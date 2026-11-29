"""Unit and isolation tests for Phase 2.4.5 provider-request budget and budgeted Gemini wrapper."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from datasense.llm import (
    DEFAULT_MAX_PROVIDER_REQUESTS,
    MAX_ALLOWED_PROVIDER_REQUESTS,
    MIN_ALLOWED_PROVIDER_REQUESTS,
    LLMConfig,
    LLMConfigurationError,
    LLMContextOverflowError,
    LLMInitializationError,
    LLMProviderBudgetExceededError,
    ProviderRequestBudget,
    ProviderRequestBudgetConfig,
    ProviderRequestKind,
    attach_provider_request_budget,
    build_budgeted_crewai_llm,
    revalidate_provider_request_budget_config,
)
from datasense.llm.budget import _BudgetedGenAIClient

BACKEND_SRC = str(Path(__file__).resolve().parents[1] / "src")
DUMMY_SECRET = "AIzaSy_DUMMY_BUDGET_TEST_99887766"


def _isolated_env(tmp_path: Path) -> dict[str, str]:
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
        "DATASENSE_RUN_LIVE_LLM_TESTS",
    ):
        env.pop(key, None)
    local_appdata = tmp_path / "local_appdata"
    local_appdata.mkdir(parents=True, exist_ok=True)
    env["LOCALAPPDATA"] = str(local_appdata)
    env["PYTHONPATH"] = BACKEND_SRC
    return env


def test_budget_config_defaults_bounds_and_bypass_rejection() -> None:
    cfg = ProviderRequestBudgetConfig()
    assert cfg.max_provider_requests == DEFAULT_MAX_PROVIDER_REQUESTS == 10
    assert MIN_ALLOWED_PROVIDER_REQUESTS == 1
    assert MAX_ALLOWED_PROVIDER_REQUESTS == 30

    with pytest.raises(ValidationError):
        cfg.max_provider_requests = 5  # type: ignore[misc]

    for bad in (0, -1, 31, True, False, 5.0, "10", None):
        with pytest.raises(ValidationError):
            ProviderRequestBudgetConfig(max_provider_requests=bad)  # type: ignore[arg-type]

    with pytest.raises(LLMConfigurationError) as exc_info:
        ProviderRequestBudgetConfig.from_mapping({"max_provider_requests": 99, "secret": "leak"})
    assert "leak" not in str(exc_info.value)

    with pytest.raises(LLMConfigurationError):
        ProviderRequestBudgetConfig.from_mapping("not-a-mapping")  # type: ignore[arg-type]

    bypass = ProviderRequestBudgetConfig.model_construct(max_provider_requests=999)
    with pytest.raises(LLMConfigurationError):
        revalidate_provider_request_budget_config(bypass)

    extra = ProviderRequestBudgetConfig.model_construct(max_provider_requests=5)
    object.__setattr__(extra, "extra_x", 1)
    with pytest.raises(LLMConfigurationError):
        revalidate_provider_request_budget_config(extra)


def test_provider_request_budget_atomic_concurrency_and_accounting() -> None:
    budget = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=5))
    barrier = threading.Barrier(12)
    admitted = 0
    blocked = 0
    lock = threading.Lock()

    def worker() -> None:
        nonlocal admitted, blocked
        barrier.wait()
        try:
            budget.reserve(ProviderRequestKind.SYNC_GENERATE_CONTENT)
            with lock:
                admitted += 1
            budget.record_success()
        except LLMProviderBudgetExceededError:
            with lock:
                blocked += 1

    threads = [threading.Thread(target=worker) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert admitted == 5
    assert blocked == 7
    counters = budget.get_counters()
    assert counters.attempted_requests == 5
    assert counters.succeeded_requests == 5
    assert counters.failed_requests == 0
    assert counters.interrupted_requests == 0
    assert counters.blocked_requests == 7
    assert counters.sync_generate_content_attempts == 5
    assert budget.remaining_requests == 0


def test_budgeted_genai_client_covers_all_six_sdk_surfaces_and_exhaustion() -> None:
    class _FakeSyncModels:
        def generate_content(self, *args: Any, **kwargs: Any) -> str:
            return "sync_ok"

        def generate_content_stream(self, *args: Any, **kwargs: Any) -> Any:
            yield "chunk1"
            yield "chunk2"

        def count_tokens(self, *args: Any, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(total_tokens=42)

    class _FakeAsyncModels:
        async def generate_content(self, *args: Any, **kwargs: Any) -> str:
            return "async_ok"

        async def generate_content_stream(self, *args: Any, **kwargs: Any) -> Any:
            async def _gen() -> Any:
                yield "achunk1"

            return _gen()

        async def count_tokens(self, *args: Any, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(total_tokens=21)

    raw_client = SimpleNamespace(
        models=_FakeSyncModels(),
        aio=SimpleNamespace(models=_FakeAsyncModels()),
    )
    budget = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=6))
    wrapped = _BudgetedGenAIClient(raw_client, budget, fail_fast_on_context_overflow=True)

    assert repr(wrapped) == "<_BudgetedGenAIClient>"
    assert wrapped.models.generate_content() == "sync_ok"
    assert list(wrapped.models.generate_content_stream()) == ["chunk1", "chunk2"]
    assert wrapped.models.count_tokens().total_tokens == 42

    async def _run_async_calls() -> tuple[str, list[str], int]:
        a1 = await wrapped.aio.models.generate_content()
        stream = await wrapped.aio.models.generate_content_stream()
        chunks = [c async for c in stream]
        tok = await wrapped.aio.models.count_tokens()
        return a1, chunks, tok.total_tokens

    a1, chunks, tok_count = asyncio.run(_run_async_calls())
    assert a1 == "async_ok"
    assert chunks == ["achunk1"]
    assert tok_count == 21

    # 7th request MUST be blocked before calling underlying SDK.
    with pytest.raises(LLMProviderBudgetExceededError) as exc_info:
        wrapped.models.generate_content()
    assert exc_info.value.code == "LLM_PROVIDER_BUDGET_EXCEEDED"

    counters = budget.get_counters()
    assert counters.attempted_requests == 6
    assert counters.succeeded_requests == 6
    assert counters.failed_requests == 0
    assert counters.interrupted_requests == 0
    assert counters.blocked_requests == 1
    assert counters.sync_generate_content_attempts == 1
    assert counters.sync_generate_content_stream_attempts == 1
    assert counters.sync_count_tokens_attempts == 1
    assert counters.async_generate_content_attempts == 1
    assert counters.async_generate_content_stream_attempts == 1
    assert counters.async_count_tokens_attempts == 1

    # Reject double-wrapping.
    with pytest.raises(LLMInitializationError):
        _BudgetedGenAIClient(wrapped, budget, fail_fast_on_context_overflow=True)


def test_budgeted_client_context_overflow_fail_fast_vs_429_and_keyboard_interrupt() -> None:
    class _RateLimitErr(Exception):
        def __init__(self) -> None:
            self.code = 429
            self.status = "RESOURCE_EXHAUSTED"
            super().__init__("429 RESOURCE_EXHAUSTED: too many tokens per minute")

    class _OverflowErr(Exception):
        def __init__(self) -> None:
            self.code = 400
            self.status = "INVALID_ARGUMENT"
            self.message = (
                f"The input token count exceeds the maximum number of tokens. {DUMMY_SECRET}"
            )
            super().__init__(self.message)

    class _Models:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, mode: str) -> str:
            self.calls += 1
            if mode == "overflow":
                raise _OverflowErr()
            if mode == "429":
                raise _RateLimitErr()
            if mode == "interrupt":
                raise KeyboardInterrupt("user interrupt")
            return "ok"

    raw = SimpleNamespace(models=_Models(), aio=SimpleNamespace(models=_Models()))
    budget = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=5))
    wrapped = _BudgetedGenAIClient(raw, budget, fail_fast_on_context_overflow=True)

    # 1. Context overflow raises sanitized LLMContextOverflowError with zero secret or chain.
    with pytest.raises(LLMContextOverflowError) as overflow_exc:
        wrapped.models.generate_content("overflow")
    assert DUMMY_SECRET not in str(overflow_exc.value)
    assert overflow_exc.value.__cause__ is None
    assert overflow_exc.value.__context__ is None
    assert overflow_exc.value.details.get("http_status") == 400

    # 2. HTTP 429 is NOT misclassified as context overflow.
    with pytest.raises(_RateLimitErr):
        wrapped.models.generate_content("429")

    # 3. KeyboardInterrupt is NEVER swallowed, and increments interrupted_requests.
    with pytest.raises(KeyboardInterrupt):
        wrapped.models.generate_content("interrupt")

    counters = budget.get_counters()
    assert counters.attempted_requests == 3
    assert counters.succeeded_requests == 0
    assert counters.failed_requests == 2
    assert counters.interrupted_requests == 1
    assert counters.context_overflow_failures == 1
    assert (
        counters.succeeded_requests + counters.failed_requests + counters.interrupted_requests
        == counters.attempted_requests
    )


def test_attach_budget_rejects_bad_types_before_crewai_import() -> None:
    assert "crewai" not in sys.modules
    budget = ProviderRequestBudget()

    with pytest.raises(LLMConfigurationError):
        attach_provider_request_budget(object(), "not-a-budget")  # type: ignore[arg-type]

    with pytest.raises(LLMConfigurationError):
        build_budgeted_crewai_llm(
            LLMConfig(api_key=DUMMY_SECRET),
            budget="not-a-budget",  # type: ignore[arg-type]
        )

    with pytest.raises(LLMInitializationError):
        attach_provider_request_budget(object(), budget)

    assert "crewai" not in sys.modules


def test_build_budgeted_crewai_llm_enforces_native_gemini_and_blocks_double_wrap(
    tmp_path: Path,
) -> None:
    script = f"""
import json, sys
from types import SimpleNamespace
from datasense.llm import (
    LLMConfig,
    LLMInitializationError,
    ProviderRequestBudget,
    ProviderRequestBudgetConfig,
    attach_provider_request_budget,
    build_budgeted_crewai_llm,
)
from datasense.orchestration.analytical_harness import _validate_analytical_harness_llm
from datasense.tools import ToolConfigurationError

assert "crewai" not in sys.modules
cfg = LLMConfig(api_key={DUMMY_SECRET!r}, model="gemini-2.5-flash")
budget = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=4))
llm = build_budgeted_crewai_llm(cfg, budget=budget, storage_dir={str(tmp_path / "storage")!r})
_validate_analytical_harness_llm(llm)
same_sync_async_client = llm._get_sync_client() is llm._get_async_client()
stream_disabled = getattr(llm, "stream", False) is False

# Streaming mode enabled MUST be rejected by analytical harness validator.
llm.stream = True
stream_rejected = False
try:
    _validate_analytical_harness_llm(llm)
except LLMInitializationError:
    stream_rejected = True
llm.stream = False

# Double wrapping MUST fail closed.
double_wrap_rejected = False
try:
    attach_provider_request_budget(llm, ProviderRequestBudget())
except LLMInitializationError:
    double_wrap_rejected = True

# Fake non-Gemini BaseLLM MUST fail closed.
from crewai import BaseLLM
class _FakeBaseLLM(BaseLLM):
    def call(self, messages, **kwargs):
        return "hi"
    def supports_function_calling(self):
        return True

fake_rejected = False
try:
    _validate_analytical_harness_llm(_FakeBaseLLM(model="fake"))
except LLMInitializationError:
    fake_rejected = True

# Truthy non-boolean supports_function_calling() MUST fail closed.
llm.supports_function_calling = lambda: 1
truthy_non_bool_rejected = False
try:
    _validate_analytical_harness_llm(llm)
except ToolConfigurationError:
    truthy_non_bool_rejected = True

print(json.dumps({{
    "same_sync_async_client": same_sync_async_client,
    "stream_disabled": stream_disabled,
    "stream_rejected": stream_rejected,
    "double_wrap_rejected": double_wrap_rejected,
    "fake_rejected": fake_rejected,
    "truthy_non_bool_rejected": truthy_non_bool_rejected,
}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=_isolated_env(tmp_path),
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data == {
        "same_sync_async_client": True,
        "stream_disabled": True,
        "stream_rejected": True,
        "double_wrap_rejected": True,
        "fake_rejected": True,
        "truthy_non_bool_rejected": True,
    }


def test_streaming_lifecycle_accounting_all_paths_and_abandoned_in_flight() -> None:
    """Verify sync/async stream creation, iteration, close, error, interrupt, cancel, abandon."""

    class _SyncIter:
        def __init__(self, mode: str) -> None:
            self.mode = mode
            self.idx = 0
            self.closed = 0

        def __iter__(self) -> _SyncIter:
            return self

        def __next__(self) -> str:
            if self.mode == "iter_fail" and self.idx == 1:
                raise RuntimeError("mid-stream failure")
            if self.mode == "iter_ki" and self.idx == 1:
                raise KeyboardInterrupt("stream ctrl-c")
            if self.idx >= 2:
                raise StopIteration
            self.idx += 1
            return f"c{self.idx}"

        def close(self) -> None:
            self.closed += 1
            if self.mode == "close_fail":
                raise RuntimeError("close failure")

    class _AsyncIter:
        def __init__(self, mode: str) -> None:
            self.mode = mode
            self.idx = 0
            self.closed = 0

        def __aiter__(self) -> _AsyncIter:
            return self

        async def __anext__(self) -> str:
            if self.mode == "iter_fail" and self.idx == 1:
                raise RuntimeError("async mid-stream failure")
            if self.mode == "iter_cancel" and self.idx == 1:
                raise asyncio.CancelledError()
            if self.mode == "iter_sysexit" and self.idx == 1:
                raise SystemExit(2)
            if self.idx >= 2:
                raise StopAsyncIteration
            self.idx += 1
            return f"ac{self.idx}"

        async def aclose(self) -> None:
            self.closed += 1
            if self.mode == "close_fail":
                raise RuntimeError("aclose failure")

    class _SyncModels:
        def generate_content_stream(self, mode: str) -> Any:
            if mode == "create_fail":
                raise RuntimeError("create stream failure")
            return _SyncIter(mode)

    class _AsyncModels:
        async def generate_content_stream(self, mode: str) -> Any:
            if mode == "create_fail":
                raise RuntimeError("async create stream failure")
            return _AsyncIter(mode)

    raw = SimpleNamespace(models=_SyncModels(), aio=SimpleNamespace(models=_AsyncModels()))
    budget = ProviderRequestBudget(ProviderRequestBudgetConfig(max_provider_requests=20))
    wrapped = _BudgetedGenAIClient(raw, budget, fail_fast_on_context_overflow=True)

    # 1. Sync normal completion: in_flight == 1 mid-stream, 0 after exhaustion.
    s_ok = wrapped.models.generate_content_stream("ok")
    assert next(s_ok) == "c1"
    assert budget.get_counters().in_flight_requests == 1
    assert list(s_ok) == ["c2"]
    assert budget.get_counters().in_flight_requests == 0
    assert budget.get_counters().succeeded_requests == 1

    # 2. Sync creation failure.
    with pytest.raises(RuntimeError):
        wrapped.models.generate_content_stream("create_fail")

    # 3. Sync iteration failure.
    s_fail = wrapped.models.generate_content_stream("iter_fail")
    assert next(s_fail) == "c1"
    with pytest.raises(RuntimeError):
        next(s_fail)

    # 4. Sync early close + repeated close idempotence.
    s_early = wrapped.models.generate_content_stream("ok")
    assert next(s_early) == "c1"
    s_early.close()
    s_early.close()  # Must NOT double-settle!

    # 5. Sync close failure settles as failure, not success.
    s_cfail = wrapped.models.generate_content_stream("close_fail")
    with pytest.raises(RuntimeError):
        s_cfail.close()

    # 6. Sync KeyboardInterrupt during iteration settles as interrupted.
    s_ki = wrapped.models.generate_content_stream("iter_ki")
    assert next(s_ki) == "c1"
    with pytest.raises(KeyboardInterrupt):
        next(s_ki)

    # 7. Sync partial consumption abandoned without close retains in_flight reservation.
    s_abandoned = wrapped.models.generate_content_stream("ok")
    assert next(s_abandoned) == "c1"
    c_mid = budget.get_counters()
    assert c_mid.in_flight_requests == 1
    assert (
        c_mid.succeeded_requests
        + c_mid.failed_requests
        + c_mid.interrupted_requests
        + c_mid.in_flight_requests
        == c_mid.attempted_requests
    )
    # Closing later settles cleanly.
    s_abandoned.close()
    assert budget.get_counters().in_flight_requests == 0

    # 8. Async stream cases: normal, create_fail, iter_fail, early aclose + repeat,
    #    aclose_fail, CancelledError, SystemExit, and async context manager.
    async def _run_async() -> None:
        a_ok = await wrapped.aio.models.generate_content_stream("ok")
        assert await a_ok.__anext__() == "ac1"
        assert budget.get_counters().in_flight_requests == 1
        assert [c async for c in a_ok] == ["ac2"]

        with pytest.raises(RuntimeError):
            await wrapped.aio.models.generate_content_stream("create_fail")

        a_fail = await wrapped.aio.models.generate_content_stream("iter_fail")
        assert await a_fail.__anext__() == "ac1"
        with pytest.raises(RuntimeError):
            await a_fail.__anext__()

        async with await wrapped.aio.models.generate_content_stream("ok") as a_early:
            assert await a_early.__anext__() == "ac1"
        await a_early.aclose()  # Repeated aclose must NOT double-settle.

        a_cfail = await wrapped.aio.models.generate_content_stream("close_fail")
        with pytest.raises(RuntimeError):
            await a_cfail.aclose()

        a_cancel = await wrapped.aio.models.generate_content_stream("iter_cancel")
        assert await a_cancel.__anext__() == "ac1"
        with pytest.raises(asyncio.CancelledError):
            await a_cancel.__anext__()

        a_sys = await wrapped.aio.models.generate_content_stream("iter_sysexit")
        assert await a_sys.__anext__() == "ac1"
        with pytest.raises(SystemExit):
            await a_sys.__anext__()

    asyncio.run(_run_async())

    final = budget.get_counters()
    assert final.in_flight_requests == 0
    assert final.attempted_requests == 14
    assert final.succeeded_requests == 5
    assert final.failed_requests == 6
    assert final.interrupted_requests == 3
    assert (
        final.succeeded_requests + final.failed_requests + final.interrupted_requests
        == final.attempted_requests
    )
