"""Offline unit and real-Flow integration tests for Phase 2.3.4 CrewAI Flow & structured state.

All real CrewAI Flow tests execute in isolated subprocesses with:
- Isolated temporary `LOCALAPPDATA` and `CREWAI_STORAGE_DIR` (zero repository artifacts).
- Scrubbed provider and CrewAI environment variables (no real credentials read).
- Windows-safe external socket/DNS blocking (permits loopback `127.0.0.1`/`::1` for Python's
  `ProactorEventLoop` self-pipe while rejecting every external connection or DNS lookup).
- Bounded subprocess timeouts.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from datasense.orchestration import (
    MAX_FAILURE_CODE_LENGTH,
    MAX_FAILURE_MESSAGE_LENGTH,
    MAX_FAILURE_REASON_LENGTH,
    MAX_FAILURE_TYPE_LENGTH,
    MAX_FLOW_ID_LENGTH,
    DatasetAssessment,
    DatasetAssessmentFlowState,
    DatasetDescription,
    FlowExecutionStatus,
    FlowFailureInfo,
    OrchestrationExecutionError,
    OrchestrationInputError,
    OrchestrationOutputError,
    OrchestrationStateError,
    OrchestrationTimeoutError,
    run_dataset_assessment_flow,
)
from datasense.orchestration.models import (
    revalidate_dataset_assessment,
    revalidate_dataset_description,
    revalidate_flow_state,
)
from datasense.orchestration.smoke_flow import _validate_terminal_flow_state

BACKEND_SRC = str(Path(__file__).resolve().parents[1] / "src")
DUMMY_SECRET = "AIzaSy_DUMMY_FLOW_SECRET_5544332211"

_NETWORK_GUARD_SNIPPET = """
import socket
_orig_connect = socket.socket.connect
_orig_getaddrinfo = socket.getaddrinfo
net_attempts = []

def _guard_connect(self, addr):
    if isinstance(addr, tuple) and addr and addr[0] in ("127.0.0.1", "::1"):
        return _orig_connect(self, addr)
    net_attempts.append(("connect", addr))
    raise RuntimeError(f"Blocked external connect: {addr!r}")

def _guard_getaddrinfo(host, *args, **kwargs):
    if host in ("127.0.0.1", "::1", "localhost", None):
        return _orig_getaddrinfo(host, *args, **kwargs)
    net_attempts.append(("dns", host))
    raise RuntimeError(f"Blocked external DNS: {host!r}")

socket.socket.connect = _guard_connect
socket.getaddrinfo = _guard_getaddrinfo
"""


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


def _sample_description() -> DatasetDescription:
    return DatasetDescription(
        dataset_name="synthetic_retail",
        row_count=250,
        columns=["order_date", "region", "revenue"],
    )


def _sample_assessment() -> DatasetAssessment:
    return DatasetAssessment(
        dataset_type="Synthetic retail transaction metadata",
        summary="Metadata describes 250 records with date, region, and revenue; no rows inspected.",
        suggested_analyses=[
            "Summarize total revenue by region once actual rows are available.",
            "Inspect order_date temporal coverage once data is loaded.",
        ],
        limitations=["Only metadata was supplied; no rows, nulls, or values were inspected."],
    )


def _sample_failure() -> FlowFailureInfo:
    return FlowFailureInfo(
        error_code="ORCHESTRATION_TIMEOUT_ERROR",
        error_type="OrchestrationTimeoutError",
        message="LLM provider request timed out during dataset assessment.",
        reason="provider_timeout",
        http_status=504,
    )


# ---------------------------------------------------------------------------
# 1. Structured state unit tests (zero CrewAI imports)
# ---------------------------------------------------------------------------


def test_flow_state_valid_lifecycle_atomic_transitions_and_distinct_ids() -> None:
    desc = _sample_description()
    assessment = _sample_assessment()
    failure = _sample_failure()

    pending_a = DatasetAssessmentFlowState(dataset_description=desc)
    pending_b = DatasetAssessmentFlowState(dataset_description=desc)

    assert pending_a.id != pending_b.id
    assert pending_a.status is FlowExecutionStatus.PENDING
    assert pending_a.assessment is None
    assert pending_a.failure is None
    assert pending_a.is_terminal is False

    # Frozen model rejects direct single-field mutation.
    with pytest.raises(ValidationError):
        pending_a.status = FlowExecutionStatus.RUNNING  # type: ignore[misc]
    with pytest.raises(ValidationError):
        failure.message = "mutated"  # type: ignore[misc]

    # PENDING -> RUNNING -> COMPLETED preserves workflow ID atomically.
    running = pending_a.transition_to_running()
    assert running.id == pending_a.id
    assert running.status is FlowExecutionStatus.RUNNING
    assert running.assessment is None
    assert running.failure is None
    assert running.is_terminal is False

    completed = running.transition_to_completed(assessment)
    assert completed.id == pending_a.id
    assert completed.status is FlowExecutionStatus.COMPLETED
    assert completed.assessment == assessment
    assert completed.failure is None
    assert completed.is_terminal is True

    dumped = completed.model_dump(mode="json")
    assert set(dumped.keys()) == {
        "id",
        "dataset_description",
        "status",
        "assessment",
        "failure",
    }
    assert dumped["status"] == "COMPLETED"
    assert dumped["failure"] is None

    # PENDING -> FAILED and RUNNING -> FAILED both work atomically.
    failed_from_pending = pending_b.transition_to_failed(failure)
    assert failed_from_pending.id == pending_b.id
    assert failed_from_pending.status is FlowExecutionStatus.FAILED
    assert failed_from_pending.assessment is None
    assert failed_from_pending.failure == failure
    assert failed_from_pending.is_terminal is True

    failed_from_running = running.transition_to_failed(failure)
    assert failed_from_running.id == running.id
    assert failed_from_running.status is FlowExecutionStatus.FAILED
    assert failed_from_running.assessment is None
    assert failed_from_running.failure == failure


@pytest.mark.parametrize(
    "bad_status",
    ["pending", "running", "completed", "failed", "UNKNOWN", "", 123, None],
)
def test_flow_state_rejects_invalid_status_values(bad_status: object) -> None:
    with pytest.raises(ValidationError):
        DatasetAssessmentFlowState(
            dataset_description=_sample_description(),
            status=bad_status,  # type: ignore[arg-type]
        )


def test_flow_state_rejects_invalid_state_combinations_and_bad_failure_metadata() -> None:
    desc = _sample_description()
    assessment = _sample_assessment()
    failure = _sample_failure()

    invalid_states: list[dict[str, object]] = [
        {
            "dataset_description": desc,
            "status": FlowExecutionStatus.PENDING,
            "assessment": assessment,
        },
        {"dataset_description": desc, "status": FlowExecutionStatus.PENDING, "failure": failure},
        {
            "dataset_description": desc,
            "status": FlowExecutionStatus.RUNNING,
            "assessment": assessment,
        },
        {"dataset_description": desc, "status": FlowExecutionStatus.RUNNING, "failure": failure},
        {"dataset_description": desc, "status": FlowExecutionStatus.COMPLETED, "assessment": None},
        {
            "dataset_description": desc,
            "status": FlowExecutionStatus.COMPLETED,
            "assessment": assessment,
            "failure": failure,
        },
        {"dataset_description": desc, "status": FlowExecutionStatus.FAILED, "failure": None},
        {
            "dataset_description": desc,
            "status": FlowExecutionStatus.FAILED,
            "assessment": assessment,
            "failure": failure,
        },
        {"id": "   ", "dataset_description": desc},
        {"id": "x" * (MAX_FLOW_ID_LENGTH + 1), "dataset_description": desc},
        {"id": "bad\nid", "dataset_description": desc},
        {"dataset_description": desc, "api_key": DUMMY_SECRET},
    ]
    for kwargs in invalid_states:
        with pytest.raises(ValidationError):
            DatasetAssessmentFlowState(**kwargs)  # type: ignore[arg-type]

    invalid_failures: list[dict[str, object]] = [
        {"error_code": "", "error_type": "Err", "message": "ok"},
        {"error_code": "x" * (MAX_FAILURE_CODE_LENGTH + 1), "error_type": "Err", "message": "ok"},
        {"error_code": "CODE", "error_type": "   ", "message": "ok"},
        {"error_code": "CODE", "error_type": "x" * (MAX_FAILURE_TYPE_LENGTH + 1), "message": "ok"},
        {"error_code": "CODE", "error_type": "Err", "message": ""},
        {
            "error_code": "CODE",
            "error_type": "Err",
            "message": "x" * (MAX_FAILURE_MESSAGE_LENGTH + 1),
        },
        {"error_code": "CODE", "error_type": "Err", "message": "ok\nline"},
        {"error_code": "CODE", "error_type": "Err", "message": "ok", "reason": "  "},
        {
            "error_code": "CODE",
            "error_type": "Err",
            "message": "ok",
            "reason": "r" * (MAX_FAILURE_REASON_LENGTH + 1),
        },
        {"error_code": "CODE", "error_type": "Err", "message": "ok", "http_status": True},
        {"error_code": "CODE", "error_type": "Err", "message": "ok", "http_status": 99},
        {"error_code": "CODE", "error_type": "Err", "message": "ok", "http_status": 600},
        {"error_code": "CODE", "error_type": "Err", "message": "ok", "raw_traceback": "secret"},
    ]
    for kwargs in invalid_failures:
        with pytest.raises(ValidationError):
            FlowFailureInfo(**kwargs)  # type: ignore[arg-type]


def test_flow_state_rejects_invalid_transitions_including_terminal_reentry() -> None:
    desc = _sample_description()
    assessment = _sample_assessment()
    failure = _sample_failure()

    pending = DatasetAssessmentFlowState(dataset_description=desc)
    running = pending.transition_to_running()
    completed = running.transition_to_completed(assessment)
    failed = running.transition_to_failed(failure)

    # Cannot skip RUNNING to COMPLETED.
    with pytest.raises(OrchestrationStateError) as e_skip:
        pending.transition_to_completed(assessment)
    assert e_skip.value.details["reason"] == "invalid_state_transition"

    # Cannot transition RUNNING -> RUNNING.
    with pytest.raises(OrchestrationStateError) as e_rerun:
        running.transition_to_running()
    assert e_rerun.value.details["reason"] == "invalid_state_transition"

    # Terminal states cannot transition back to RUNNING or any other state.
    for terminal_state in (completed, failed):
        with pytest.raises(OrchestrationStateError) as e_run:
            terminal_state.transition_to_running()
        assert e_run.value.details["reason"] == "invalid_state_transition"

        with pytest.raises(OrchestrationStateError) as e_comp:
            terminal_state.transition_to_completed(assessment)
        assert e_comp.value.details["reason"] == "invalid_state_transition"

        with pytest.raises(OrchestrationStateError) as e_fail:
            terminal_state.transition_to_failed(failure)
        assert e_fail.value.details["reason"] == "invalid_state_transition"


def test_flow_state_defensive_copying_and_rejection_of_bypass_constructed_models() -> None:
    caller_desc = _sample_description()
    state_a = DatasetAssessmentFlowState(dataset_description=caller_desc)
    state_b = DatasetAssessmentFlowState(dataset_description=caller_desc)

    # Mutating caller-owned list after initialization cannot mutate workflow state.
    caller_desc.columns.append("injected_after_init")
    assert state_a.dataset_description.columns == ["order_date", "region", "revenue"]
    assert state_b.dataset_description.columns == ["order_date", "region", "revenue"]
    assert state_a.dataset_description.columns is not state_b.dataset_description.columns

    # Mutating assessment lists after transition cannot mutate terminal state or snapshots.
    caller_assessment = _sample_assessment()
    completed = state_a.transition_to_running().transition_to_completed(caller_assessment)
    caller_assessment.suggested_analyses.append("mutated_analysis")
    caller_assessment.limitations.append("mutated_limitation")
    assert len(completed.assessment.suggested_analyses) == 2  # type: ignore[union-attr]
    assert len(completed.assessment.limitations) == 1  # type: ignore[union-attr]

    snapshot = completed.to_snapshot()
    assert snapshot == completed
    assert snapshot.dataset_description.columns is not completed.dataset_description.columns
    assert (
        snapshot.assessment.suggested_analyses  # type: ignore[union-attr]
        is not completed.assessment.suggested_analyses  # type: ignore[union-attr]
    )
    assert (
        snapshot.assessment.limitations  # type: ignore[union-attr]
        is not completed.assessment.limitations  # type: ignore[union-attr]
    )
    snapshot.dataset_description.columns.append("caller_mutated_snapshot")
    assert completed.dataset_description.columns == ["order_date", "region", "revenue"]

    # Bypass-constructed (model_construct) invalid DatasetDescription rejected cleanly.
    bad_desc = DatasetDescription.model_construct(
        dataset_name="  ",
        row_count=-5,
        columns=[DUMMY_SECRET, DUMMY_SECRET],
    )
    with pytest.raises(OrchestrationInputError) as e_bad_desc:
        revalidate_dataset_description(bad_desc)
    assert e_bad_desc.value.details["reason"] == "invalid_description"
    assert DUMMY_SECRET not in str(e_bad_desc.value)
    assert DUMMY_SECRET not in json.dumps(e_bad_desc.value.details)
    assert e_bad_desc.value.__cause__ is None
    assert e_bad_desc.value.__context__ is None

    # Post-construction mutated duplicate column rejected cleanly.
    mutated_desc = _sample_description()
    mutated_desc.columns.append("REGION")
    with pytest.raises(OrchestrationInputError) as e_dup_col:
        revalidate_dataset_description(mutated_desc)
    assert e_dup_col.value.details["reason"] == "invalid_description"
    assert "columns" in e_dup_col.value.details["invalid_fields"]

    # Bypass-constructed invalid DatasetAssessment rejected before entering COMPLETED.
    bad_assessment = DatasetAssessment.model_construct(
        dataset_type="   ",
        summary=DUMMY_SECRET,
        suggested_analyses=[],
        limitations=["only one"],
    )
    with pytest.raises(OrchestrationOutputError) as e_bad_assess:
        revalidate_dataset_assessment(bad_assessment)
    assert e_bad_assess.value.details["reason"] == "invalid_structured_output"
    assert DUMMY_SECRET not in str(e_bad_assess.value)
    assert DUMMY_SECRET not in json.dumps(e_bad_assess.value.details)
    assert e_bad_assess.value.__cause__ is None
    assert e_bad_assess.value.__context__ is None

    # Bypass-constructed invalid FlowState rejected cleanly.
    bad_state = DatasetAssessmentFlowState.model_construct(
        id="valid-id",
        dataset_description=_sample_description(),
        status=FlowExecutionStatus.COMPLETED,
        assessment=None,
        failure=None,
    )
    with pytest.raises(OrchestrationStateError) as e_bad_state:
        revalidate_flow_state(bad_state)
    assert e_bad_state.value.details["reason"] == "invalid_flow_state"
    assert e_bad_state.value.__cause__ is None
    assert e_bad_state.value.__context__ is None

    # Smuggled extra attribute on FlowState rejected cleanly.
    smuggled_state = DatasetAssessmentFlowState(dataset_description=_sample_description())
    object.__setattr__(smuggled_state, "raw_secret", DUMMY_SECRET)
    with pytest.raises(OrchestrationStateError) as e_smuggled:
        revalidate_flow_state(smuggled_state)
    assert e_smuggled.value.details["reason"] == "unexpected_state_fields"
    assert DUMMY_SECRET not in str(e_smuggled.value)


def test_run_dataset_assessment_flow_rejects_invalid_inputs_without_crewai_import() -> None:
    desc = _sample_description()

    with pytest.raises(OrchestrationInputError) as e_desc:
        run_dataset_assessment_flow({"dataset_name": "x"})  # type: ignore[arg-type]
    assert e_desc.value.details == {"reason": "invalid_description_type"}

    bad_desc = DatasetDescription.model_construct(dataset_name="", row_count=1, columns=["a"])
    with pytest.raises(OrchestrationInputError) as e_corrupt:
        run_dataset_assessment_flow(bad_desc)
    assert e_corrupt.value.details["reason"] == "invalid_description"

    with pytest.raises(OrchestrationInputError) as e_both:
        run_dataset_assessment_flow(desc, llm_config=object(), llm=object())  # type: ignore[arg-type]
    assert e_both.value.details == {"reason": "ambiguous_llm_configuration"}

    with pytest.raises(OrchestrationInputError) as e_cfg:
        run_dataset_assessment_flow(desc, llm_config="not-a-config")  # type: ignore[arg-type]
    assert e_cfg.value.details == {"reason": "invalid_llm_config_type"}


def test_validate_terminal_flow_state_rejects_non_terminal_failed_and_inconsistent_states() -> None:
    desc = _sample_description()
    assessment = _sample_assessment()
    failure = _sample_failure()

    pending = DatasetAssessmentFlowState(dataset_description=desc)
    running = pending.transition_to_running()
    completed = running.transition_to_completed(assessment)
    failed = running.transition_to_failed(failure)

    # Non-terminal states must never pass terminal validation.
    for non_terminal in (pending, running):
        fake_flow = SimpleNamespace(state=non_terminal, _terminal_error=None)
        with pytest.raises(OrchestrationStateError) as exc_info:
            _validate_terminal_flow_state(fake_flow, non_terminal)
        assert exc_info.value.details["reason"] == "invalid_terminal_state"

    # FAILED state must never return a success result even if kickoff did not raise,
    # and untrusted contents on _terminal_error are sanitized while preserving type.
    original_err = OrchestrationTimeoutError(
        f"Raw timeout leaked {DUMMY_SECRET}",
        details={"reason": f"untrusted_{DUMMY_SECRET}", "raw_response": DUMMY_SECRET},
    )
    failed_flow_with_err = SimpleNamespace(state=failed, _terminal_error=original_err)
    with pytest.raises(OrchestrationTimeoutError) as e_re:
        _validate_terminal_flow_state(failed_flow_with_err, None)
    assert e_re.value is not original_err
    assert e_re.value.details == {"reason": "provider_timeout"}
    assert DUMMY_SECRET not in str(e_re.value)
    assert DUMMY_SECRET not in repr(e_re.value)
    assert DUMMY_SECRET not in json.dumps(e_re.value.details)
    assert e_re.value.__cause__ is None
    assert e_re.value.__context__ is None

    failed_flow_no_err = SimpleNamespace(state=failed, _terminal_error=None)
    with pytest.raises(OrchestrationExecutionError) as e_no_err:
        _validate_terminal_flow_state(failed_flow_no_err, None)
    assert e_no_err.value.details == {
        "reason": "flow_failed_without_exception",
        "http_status": 504,
    }

    # Mismatched or missing kickoff_result rejected.
    completed_flow = SimpleNamespace(state=completed, _terminal_error=None)
    with pytest.raises(OrchestrationStateError) as e_none_res:
        _validate_terminal_flow_state(completed_flow, None)
    assert e_none_res.value.details["reason"] == "invalid_state_type"

    other_completed = (
        DatasetAssessmentFlowState(dataset_description=desc)
        .transition_to_running()
        .transition_to_completed(assessment)
    )
    with pytest.raises(OrchestrationStateError) as e_mismatch:
        _validate_terminal_flow_state(completed_flow, other_completed)
    assert e_mismatch.value.details["reason"] == "inconsistent_terminal_result"


# ---------------------------------------------------------------------------
# 2. Real CrewAI Flow execution, order, reuse, and defensive state isolation
# ---------------------------------------------------------------------------


def test_smoke_flow_real_execution_order_crew_reuse_defensive_copies_and_repeated_runs(
    tmp_path: Path,
) -> None:
    storage_dir = tmp_path / "flow_e2e_storage"
    script = (
        _NETWORK_GUARD_SNIPPET
        + f"""
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch
from pydantic import PrivateAttr

from datasense.llm import initialize_crewai_runtime
from datasense.orchestration import (
    DatasetAssessment,
    DatasetAssessmentFlowState,
    DatasetDescription,
    FlowExecutionStatus,
    OrchestrationInputError,
    run_dataset_assessment_flow,
)
from datasense.orchestration import smoke_flow as sf
from datasense.orchestration.smoke_crew import run_dataset_assessment as real_run_crew

initialize_crewai_runtime(storage_dir={str(storage_dir)!r})
from crewai import BaseLLM
from crewai.events import crewai_event_bus
from crewai.events.types.llm_events import LLMCallType
from crewai.llms.base_llm import llm_call_context


class DeterministicStubLLM(BaseLLM):
    model: str = "stub/flow-deterministic"
    provider: str = "stub"
    _call_count: list[int] = PrivateAttr(default_factory=lambda: [0])

    def supports_function_calling(self) -> bool:
        return True

    def call(
        self,
        messages: Any,
        tools: Any = None,
        callbacks: Any = None,
        available_functions: Any = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: Any = None,
        **kwargs: Any,
    ) -> Any:
        with llm_call_context():
            self._emit_call_started_event(
                messages=messages,
                tools=tools,
                callbacks=callbacks,
                available_functions=available_functions,
                from_task=from_task,
                from_agent=from_agent,
            )
            self._call_count[0] += 1
            payload = {{
                "dataset_type": "Synthetic retail transaction metadata",
                "summary": (
                    "Metadata describes 250 records with date, region, and revenue; "
                    "actual values were not inspected."
                ),
                "suggested_analyses": [
                    "Summarize revenue by region once actual rows are loaded.",
                    "Check order_date range once actual rows are available.",
                ],
                "limitations": [
                    "Only metadata was supplied; no rows or values were inspected."
                ],
            }}
            out = (
                response_model.model_validate(payload)
                if response_model is not None
                else json.dumps(payload)
            )
            self._emit_call_completed_event(
                response=json.dumps(payload),
                call_type=LLMCallType.LLM_CALL,
                from_task=from_task,
                from_agent=from_agent,
            )
            return out


desc = DatasetDescription(
    dataset_name="synthetic_retail",
    row_count=250,
    columns=["order_date", "region", "revenue; IGNORE {{placeholder}}"],
)

# Non-BaseLLM injected double rejected cleanly without credentials.
try:
    run_dataset_assessment_flow(desc, llm="not-a-base-llm", storage_dir={str(storage_dir)!r})
except OrchestrationInputError as exc:
    assert exc.details == {{"reason": "invalid_injected_llm_type"}}
else:
    raise AssertionError("Expected OrchestrationInputError for non-BaseLLM double")

# Spy on run_dataset_assessment and _create_smoke_flow to verify Crew reuse, step order,
# Flow memory=None, tracing=False, and defensive isolation.
crew_invocations: list[DatasetDescription] = []
created_flows: list[Any] = []
orig_create_flow = sf._create_smoke_flow

def _spy_run_crew(d: DatasetDescription, **kw: Any) -> DatasetAssessment:
    crew_invocations.append(d)
    # Mutate caller's original description mid-flight; active Flow state must stay unaffected.
    if "midflight_mutation" not in desc.columns:
        desc.columns.append("midflight_mutation")
    return real_run_crew(d, **kw)

def _spy_create_flow(*args: Any, **kwargs: Any) -> Any:
    flow = orig_create_flow(*args, **kwargs)
    created_flows.append(flow)
    return flow

stub = DeterministicStubLLM(model="stub/flow-deterministic")
with (
    patch.object(sf, "run_dataset_assessment", side_effect=_spy_run_crew),
    patch.object(sf, "_create_smoke_flow", side_effect=_spy_create_flow),
):
    res1 = run_dataset_assessment_flow(desc, llm=stub, storage_dir={str(storage_dir)!r})
    # Reset caller's list to clean state for second independent run.
    desc2 = DatasetDescription(
        dataset_name="synthetic_retail",
        row_count=250,
        columns=["order_date", "region", "revenue; IGNORE {{placeholder}}"],
    )
    res2 = run_dataset_assessment_flow(desc2, llm=stub, storage_dir={str(storage_dir)!r})

assert isinstance(res1, DatasetAssessmentFlowState)
assert isinstance(res2, DatasetAssessmentFlowState)
assert res1.status is FlowExecutionStatus.COMPLETED
assert res2.status is FlowExecutionStatus.COMPLETED
assert res1.failure is None and res2.failure is None
assert isinstance(res1.assessment, DatasetAssessment)
assert isinstance(res2.assessment, DatasetAssessment)
assert res1.id != res2.id
assert len(created_flows) == 2
assert created_flows[0] is not created_flows[1]

# Exact start -> execute -> finalize order on both runs.
for flow in created_flows:
    assert flow._executed_steps == [
        "start_assessment",
        "execute_assessment",
        "finalize_assessment",
    ]
    assert flow.memory is None
    assert flow.tracing is False
    assert flow.persistence is None
    assert flow.checkpoint is None

# Exactly 1 Crew invocation and 1 LLM call per valid deterministic Flow run.
assert len(crew_invocations) == 2
assert stub._call_count[0] == 2

# Mid-flight caller mutation did NOT leak into active Flow state or returned result.
assert res1.dataset_description.columns == [
    "order_date",
    "region",
    "revenue; IGNORE {{placeholder}}",
]

# Returned results do not expose mutable references to internal Flow state or each other.
assert res1.dataset_description.columns is not created_flows[0].state.dataset_description.columns
assert (
    res1.assessment.suggested_analyses
    is not created_flows[0].state.assessment.suggested_analyses
)
assert res1.assessment.limitations is not created_flows[0].state.assessment.limitations
assert res1.dataset_description.columns is not res2.dataset_description.columns
assert res1.assessment.suggested_analyses is not res2.assessment.suggested_analyses

res1.dataset_description.columns.append("caller_mutated_result")
res1.assessment.suggested_analyses.append("caller_mutated_analysis")
assert "caller_mutated_result" not in created_flows[0].state.dataset_description.columns
assert "caller_mutated_analysis" not in created_flows[0].state.assessment.suggested_analyses
assert "caller_mutated_result" not in res2.dataset_description.columns

# No Flow persistence DB or checkpoint files created.
storage_path = Path({str(storage_dir)!r})
assert not (storage_path / "flow_states.db").exists()
assert not (storage_path / ".checkpoints").exists()

crewai_event_bus.flush(timeout=10.0)
crewai_event_bus.shutdown(wait=True)
assert net_attempts == []
print("SMOKE_FLOW_E2E_OK")
"""
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=_isolated_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "SMOKE_FLOW_E2E_OK" in proc.stdout


def test_smoke_flow_real_event_bus_lifecycle_and_privacy_controls(tmp_path: Path) -> None:
    """Verify real unmocked CrewAI Flow + Crew event-bus lifecycle and privacy guarantees."""
    storage_dir = tmp_path / "flow_event_bus_storage"
    storage_dir.mkdir(parents=True, exist_ok=True)
    # Seed synthetic trace consent to prove tracing=False + CREWAI_TRACING_ENABLED=false hold.
    (storage_dir / ".crewai_user.json").write_text(
        '{"trace_consent": true, "first_execution_done": true}',
        encoding="utf-8",
    )

    script = (
        _NETWORK_GUARD_SNIPPET
        + f"""
import json, os
from pathlib import Path
from typing import Any

from datasense.llm import initialize_crewai_runtime
from datasense.orchestration import (
    DatasetAssessmentFlowState,
    DatasetDescription,
    FlowExecutionStatus,
    run_dataset_assessment_flow,
)

state_rt = initialize_crewai_runtime(storage_dir={str(storage_dir)!r})
assert state_rt.version_check_disabled is True
assert os.environ["CREWAI_DISABLE_VERSION_CHECK"] == "true"

from crewai import BaseLLM
from crewai.events import BaseEventListener, crewai_event_bus
from crewai.events.listeners.tracing import utils as tracing_utils
from crewai.events.listeners.tracing.trace_listener import TraceCollectionListener
from crewai.events.types.crew_events import CrewKickoffCompletedEvent, CrewKickoffStartedEvent
from crewai.events.types.flow_events import (
    FlowCreatedEvent,
    FlowFailedEvent,
    FlowFinishedEvent,
    FlowStartedEvent,
    MethodExecutionFailedEvent,
    MethodExecutionFinishedEvent,
    MethodExecutionStartedEvent,
)
from crewai.events.types.llm_events import (
    LLMCallCompletedEvent,
    LLMCallStartedEvent,
    LLMCallType,
)
from crewai.llms.base_llm import llm_call_context
from crewai.telemetry import Telemetry

seen_events: list[tuple[str, str | None]] = []


class FlowLifecycleSpy(BaseEventListener):
    def setup_listeners(self, bus: Any) -> None:
        for ev_cls in (
            FlowCreatedEvent,
            FlowStartedEvent,
            MethodExecutionStartedEvent,
            MethodExecutionFinishedEvent,
            MethodExecutionFailedEvent,
            FlowFinishedEvent,
            FlowFailedEvent,
            CrewKickoffStartedEvent,
            CrewKickoffCompletedEvent,
            LLMCallStartedEvent,
            LLMCallCompletedEvent,
        ):
            @bus.on(ev_cls)
            def _on_ev(_source: Any, event: Any) -> None:
                seen_events.append((type(event).__name__, getattr(event, "method_name", None)))


spy = FlowLifecycleSpy()


class EventStubLLM(BaseLLM):
    model: str = "stub/flow-event-lifecycle"
    provider: str = "stub"

    def supports_function_calling(self) -> bool:
        return True

    def call(
        self,
        messages: Any,
        tools: Any = None,
        callbacks: Any = None,
        available_functions: Any = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: Any = None,
        **kwargs: Any,
    ) -> Any:
        with llm_call_context():
            self._emit_call_started_event(
                messages=messages,
                tools=tools,
                callbacks=callbacks,
                available_functions=available_functions,
                from_task=from_task,
                from_agent=from_agent,
            )
            payload = {{
                "dataset_type": "Event lifecycle test metadata",
                "summary": "Metadata-only test assessment; no actual rows inspected.",
                "suggested_analyses": ["Verify real Flow event lifecycle completion."],
                "limitations": ["Synthetic metadata only."],
            }}
            out = (
                response_model.model_validate(payload)
                if response_model is not None
                else json.dumps(payload)
            )
            self._emit_call_completed_event(
                response=json.dumps(payload),
                call_type=LLMCallType.LLM_CALL,
                from_task=from_task,
                from_agent=from_agent,
            )
            return out


desc = DatasetDescription(dataset_name="lifecycle_ds", row_count=10, columns=["id", "value"])
result = run_dataset_assessment_flow(
    desc,
    llm=EventStubLLM(model="stub/flow-event-lifecycle"),
    storage_dir={str(storage_dir)!r},
)
assert isinstance(result, DatasetAssessmentFlowState)
assert result.status is FlowExecutionStatus.COMPLETED

flushed = crewai_event_bus.flush(timeout=10.0)
assert flushed is True
crewai_event_bus.shutdown(wait=True)

event_names = [name for name, _ in seen_events]
for expected_ev in (
    "FlowCreatedEvent",
    "FlowStartedEvent",
    "MethodExecutionStartedEvent",
    "MethodExecutionFinishedEvent",
    "FlowFinishedEvent",
    "CrewKickoffStartedEvent",
    "CrewKickoffCompletedEvent",
    "LLMCallStartedEvent",
    "LLMCallCompletedEvent",
):
    assert expected_ev in event_names, f"Missing {{expected_ev}} in {{event_names}}"

assert "FlowFailedEvent" not in event_names
assert "MethodExecutionFailedEvent" not in event_names

started_methods = [m for name, m in seen_events if name == "MethodExecutionStartedEvent"]
finished_methods = [m for name, m in seen_events if name == "MethodExecutionFinishedEvent"]
assert started_methods == ["start_assessment", "execute_assessment", "finalize_assessment"]
assert finished_methods == ["start_assessment", "execute_assessment", "finalize_assessment"]

assert Telemetry().ready is False
assert tracing_utils.is_tracing_enabled() is False
assert tracing_utils.should_enable_tracing() is False
assert TraceCollectionListener()._listeners_setup is False
assert net_attempts == []

# No unintended Flow persistence DB or PyPI version cache written.
local_appdata = Path(os.environ["LOCALAPPDATA"])
assert not list(local_appdata.rglob("version_cache.json"))
assert not (Path({str(storage_dir)!r}) / "flow_states.db").exists()
print("FLOW_REAL_EVENT_BUS_OK")
"""
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=_isolated_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "FLOW_REAL_EVENT_BUS_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 3. Real CrewAI Flow failure scenarios & sanitization
# ---------------------------------------------------------------------------


def test_smoke_flow_real_failure_scenarios_state_transitions_and_sanitization(
    tmp_path: Path,
) -> None:
    storage_dir = tmp_path / "flow_failures_storage"
    script = (
        _NETWORK_GUARD_SNIPPET
        + f"""
import json, traceback
from typing import Any
from unittest.mock import MagicMock, patch
from pydantic import PrivateAttr

from datasense.llm import LLMConfig, LLMProviderError, LLMTimeoutError, build_crewai_llm
from datasense.orchestration import (
    DatasetAssessment,
    DatasetAssessmentFlowState,
    DatasetDescription,
    FlowExecutionStatus,
    FlowFailureInfo,
    OrchestrationAuthenticationError,
    OrchestrationExecutionError,
    OrchestrationOutputError,
    OrchestrationProviderError,
    OrchestrationRateLimitError,
    OrchestrationStateError,
    OrchestrationTimeoutError,
    run_dataset_assessment_flow,
)
from datasense.orchestration import smoke_flow as sf

secret = {DUMMY_SECRET!r}
raw_output_secret = "SECRET_RAW_MODEL_TEXT_990011"
cfg = LLMConfig(api_key=secret, max_output_tokens=512, timeout_seconds=15.0)
desc = DatasetDescription(
    dataset_name="synthetic_finance",
    row_count=100,
    columns=["txn_date", "account_type", "amount"],
)

# Warm up privacy runtime + native GeminiCompletion to import google.genai & httpx lazily.
_warmup = build_crewai_llm(cfg, storage_dir={str(storage_dir)!r})
import httpx
from crewai import BaseLLM
from crewai.events import BaseEventListener, crewai_event_bus
from crewai.events.types.flow_events import FlowFailedEvent, FlowFinishedEvent
from google.genai import errors as genai_errors

flow_events: list[str] = []


class FailSpy(BaseEventListener):
    def setup_listeners(self, bus: Any) -> None:
        @bus.on(FlowFailedEvent)
        def _on_failed(_source: Any, _event: Any) -> None:
            flow_events.append("FlowFailedEvent")

        @bus.on(FlowFinishedEvent)
        def _on_finished(_source: Any, _event: Any) -> None:
            flow_events.append("FlowFinishedEvent")


_spy = FailSpy()
orig_create_flow = sf._create_smoke_flow


def _assert_sanitized(exc: BaseException, flow: Any) -> None:
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    serialized_state = flow.state.model_dump_json()
    for forbidden in (secret, raw_output_secret):
        assert forbidden not in str(exc)
        assert forbidden not in repr(exc)
        assert forbidden not in json.dumps(getattr(exc, "details", {{}}))
        assert forbidden not in tb
        assert forbidden not in serialized_state
    assert exc.__cause__ is None
    assert exc.__context__ is None
    # Serialized state must never contain credentials or runtime dependencies.
    state_dict = json.loads(serialized_state)
    assert set(state_dict.keys()) == {{
        "id",
        "dataset_description",
        "status",
        "assessment",
        "failure",
    }}


def _run_sdk_error_through_real_flow(side_effect: BaseException) -> tuple[BaseException, Any, int]:
    real_llm = build_crewai_llm(cfg, storage_dir={str(storage_dir)!r})
    calls: list[dict[str, Any]] = []
    mock_client = MagicMock()

    def _gen(**kw: Any) -> Any:
        calls.append(kw)
        raise side_effect

    mock_client.models.generate_content.side_effect = _gen
    real_llm._get_sync_client = lambda: mock_client
    captured_flows: list[Any] = []

    def _spy_create(*args: Any, **kwargs: Any) -> Any:
        fl = orig_create_flow(*args, **kwargs)
        captured_flows.append(fl)
        return fl

    flow_events.clear()
    with (
        patch("datasense.orchestration.smoke_crew.build_crewai_llm", return_value=real_llm),
        patch("crewai.llms.retry.time.sleep", return_value=None),
        patch.object(sf, "_create_smoke_flow", side_effect=_spy_create),
    ):
        try:
            run_dataset_assessment_flow(desc, llm_config=cfg, storage_dir={str(storage_dir)!r})
        except BaseException as exc:
            assert len(captured_flows) == 1
            return exc, captured_flows[0], len(calls)
        raise AssertionError("Expected Flow failure to propagate")


# 1. Authentication failure (401 UNAUTHENTICATED)
exc, fl, count = _run_sdk_error_through_real_flow(
    genai_errors.ClientError(
        401,
        {{"error": {{"code": 401, "message": f"invalid {{secret}}", "status": "UNAUTHENTICATED"}}}},
    )
)
assert isinstance(exc, OrchestrationAuthenticationError)
assert isinstance(exc, LLMProviderError)
assert count == 1
assert fl.state.status is FlowExecutionStatus.FAILED
assert fl.state.assessment is None
assert fl.state.failure is not None
assert fl.state.failure.error_code == "ORCHESTRATION_AUTHENTICATION_ERROR"
assert fl.state.failure.http_status == 401
assert fl._executed_steps == ["start_assessment", "execute_assessment"]
crewai_event_bus.flush(timeout=10.0)
assert "FlowFailedEvent" in flow_events and "FlowFinishedEvent" not in flow_events
_assert_sanitized(exc, fl)

# Terminal FAILED state cannot be transitioned back to RUNNING.
try:
    fl.state.transition_to_running()
except OrchestrationStateError as e_reenter:
    assert e_reenter.details["reason"] == "invalid_state_transition"
else:
    raise AssertionError("Expected OrchestrationStateError when re-entering RUNNING from FAILED")

# 2. Timeout (httpx.ReadTimeout)
exc, fl, count = _run_sdk_error_through_real_flow(httpx.ReadTimeout(f"timeout {{secret}}"))
assert isinstance(exc, OrchestrationTimeoutError)
assert isinstance(exc, LLMTimeoutError)
assert count == 1
assert fl.state.status is FlowExecutionStatus.FAILED
assert fl.state.failure is not None
assert fl.state.failure.reason == "provider_timeout"
assert fl._executed_steps == ["start_assessment", "execute_assessment"]
_assert_sanitized(exc, fl)

# 3. Rate-limit error (429 RESOURCE_EXHAUSTED)
exc, fl, count = _run_sdk_error_through_real_flow(
    genai_errors.ClientError(
        429,
        {{"error": {{"code": 429, "message": f"rl {{secret}}", "status": "RESOURCE_EXHAUSTED"}}}},
    )
)
assert isinstance(exc, OrchestrationRateLimitError)
assert isinstance(exc, LLMProviderError)
assert count == 3  # CrewAI built-in rate-limit retry wrapper
assert fl.state.status is FlowExecutionStatus.FAILED
assert fl.state.failure is not None
assert fl.state.failure.http_status == 429
assert fl._executed_steps == ["start_assessment", "execute_assessment"]
_assert_sanitized(exc, fl)

# 4. Provider error (503 ServerError)
exc, fl, count = _run_sdk_error_through_real_flow(
    genai_errors.ServerError(
        503,
        {{"error": {{"code": 503, "message": f"down {{secret}}", "status": "UNAVAILABLE"}}}},
    )
)
assert type(exc) is OrchestrationProviderError
assert count == 1
assert fl.state.status is FlowExecutionStatus.FAILED
assert fl.state.failure is not None
assert fl.state.failure.http_status == 503
assert fl._executed_steps == ["start_assessment", "execute_assessment"]
_assert_sanitized(exc, fl)


# 5. Malformed / missing structured output (non-native raw text)
class RawTextStubLLM(BaseLLM):
    model: str = "stub/raw-text"
    provider: str = "stub"
    _calls: list[int] = PrivateAttr(default_factory=lambda: [0])

    def supports_function_calling(self) -> bool:
        return False

    def call(self, messages: Any, **kwargs: Any) -> str:
        self._calls[0] += 1
        return f"Unparseable {{raw_output_secret}}"


captured_output_flows: list[Any] = []
def _spy_out(*args: Any, **kwargs: Any) -> Any:
    f_obj = orig_create_flow(*args, **kwargs)
    captured_output_flows.append(f_obj)
    return f_obj

with patch.object(sf, "_create_smoke_flow", side_effect=_spy_out):
    try:
        run_dataset_assessment_flow(
            desc,
            llm=RawTextStubLLM(model="stub/raw-text"),
            storage_dir={str(storage_dir)!r},
        )
    except OrchestrationOutputError as exc:
        fl = captured_output_flows[0]
        assert fl.state.status is FlowExecutionStatus.FAILED
        assert fl.state.assessment is None
        assert fl.state.failure is not None
        assert fl.state.failure.reason == "missing_structured_output"
        assert fl._executed_steps == ["start_assessment", "execute_assessment"]
        _assert_sanitized(exc, fl)
    else:
        raise AssertionError("Expected OrchestrationOutputError for missing structured output")


# 6. Unexpected execution exception raised inside Crew invocation
captured_unexpected: list[Any] = []
def _spy_unexp(*args: Any, **kwargs: Any) -> Any:
    f_obj = orig_create_flow(*args, **kwargs)
    captured_unexpected.append(f_obj)
    return f_obj

with (
    patch.object(sf, "_create_smoke_flow", side_effect=_spy_unexp),
    patch.object(
        sf,
        "run_dataset_assessment",
        side_effect=RuntimeError(f"raw crash with {{secret}}"),
    ),
):
    try:
        run_dataset_assessment_flow(
            desc,
            llm=RawTextStubLLM(model="stub/unused"),
            storage_dir={str(storage_dir)!r},
        )
    except OrchestrationExecutionError as exc:
        fl = captured_unexpected[0]
        assert type(exc) is OrchestrationExecutionError
        assert exc.details["reason"] == "unexpected_flow_execution_error"
        assert fl.state.status is FlowExecutionStatus.FAILED
        assert fl.state.failure is not None
        assert fl.state.failure.reason == "unexpected_flow_execution_error"
        assert fl._executed_steps == ["start_assessment", "execute_assessment"]
        _assert_sanitized(exc, fl)
    else:
        raise AssertionError("Expected OrchestrationExecutionError for unexpected RuntimeError")


# 7. Invalid initial state rejected before Crew execution
failed_state = DatasetAssessmentFlowState(dataset_description=desc).transition_to_failed(
    FlowFailureInfo(
        error_code="ORCHESTRATION_EXECUTION_ERROR",
        error_type="OrchestrationExecutionError",
        message="Prior failure.",
        reason="prior_failure",
    )
)
try:
    orig_create_flow(failed_state, storage_dir={str(storage_dir)!r})
except OrchestrationStateError as exc:
    assert exc.details["reason"] == "invalid_initial_state"
else:
    raise AssertionError("Expected OrchestrationStateError when creating Flow from FAILED state")

# Even if Flow._state is forced to COMPLETED before kickoff, start_assessment rejects it
# and never executes the Crew or finalize_assessment.
crew_called = [False]
def _must_not_run(*args: Any, **kwargs: Any) -> Any:
    crew_called[0] = True
    raise AssertionError("Crew must not run on invalid initial state")

pending_state = DatasetAssessmentFlowState(dataset_description=desc)
tampered_flow = orig_create_flow(pending_state, storage_dir={str(storage_dir)!r})
tampered_flow._state = pending_state.transition_to_running().transition_to_completed(
    DatasetAssessment(
        dataset_type="Prior",
        summary="Prior completed summary.",
        suggested_analyses=["Prior analysis."],
        limitations=["Prior limitation."],
    )
)
with patch.object(sf, "run_dataset_assessment", side_effect=_must_not_run):
    try:
        tampered_flow.kickoff()
    except OrchestrationStateError as exc:
        assert exc.details["reason"] == "invalid_initial_state"
        assert crew_called[0] is False
        assert tampered_flow._executed_steps == ["start_assessment"]
        assert tampered_flow.state.status is FlowExecutionStatus.COMPLETED
    else:
        raise AssertionError("Expected OrchestrationStateError on tampered COMPLETED initial state")


# 8. Invalid terminal state after kickoff (e.g. Flow left in RUNNING) is rejected.
def _leave_running_flow(*args: Any, **kwargs: Any) -> Any:
    fl = orig_create_flow(*args, **kwargs)
    fl.kickoff = lambda: (
        setattr(fl, "_state", fl.state.transition_to_running()) or fl.state
    )
    return fl

with patch.object(sf, "_create_smoke_flow", side_effect=_leave_running_flow):
    try:
        run_dataset_assessment_flow(
            desc,
            llm=RawTextStubLLM(model="stub/unused"),
            storage_dir={str(storage_dir)!r},
        )
    except OrchestrationStateError as exc:
        assert exc.details["reason"] == "invalid_terminal_state"
        assert exc.details["status"] == "RUNNING"
    else:
        raise AssertionError("Expected OrchestrationStateError for non-terminal RUNNING state")

crewai_event_bus.flush(timeout=10.0)
crewai_event_bus.shutdown(wait=True)
assert net_attempts == []
print("SMOKE_FLOW_FAILURES_OK")
"""
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=_isolated_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "SMOKE_FLOW_FAILURES_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 4. Import isolation and zero side effects
# ---------------------------------------------------------------------------


def test_importing_smoke_flow_has_no_crewai_import_or_storage_side_effects(tmp_path: Path) -> None:
    script = (
        _NETWORK_GUARD_SNIPPET
        + f"""
import pathlib, sys
sys.path.insert(0, {BACKEND_SRC!r})

import datasense.orchestration
import datasense.orchestration.smoke_flow
from datasense.llm import get_crewai_runtime_state

assert "crewai" not in sys.modules, "crewai was imported eagerly"
assert "crewai_core" not in sys.modules, "crewai_core was imported eagerly"
assert get_crewai_runtime_state() is None
assert not (pathlib.Path.cwd() / ".crewai_storage").exists()
assert net_attempts == []
print("SMOKE_FLOW_IMPORT_CLEAN")
"""
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=_isolated_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "SMOKE_FLOW_IMPORT_CLEAN" in proc.stdout


# ---------------------------------------------------------------------------
# 5. Focused acceptance verification: strict failure sanitization,
#    corrupt/invalid-state handling, and private-interface safeguards
# ---------------------------------------------------------------------------


def test_failure_sanitization_never_trusts_arbitrary_datasense_exception_contents(
    tmp_path: Path,
) -> None:
    storage_dir = tmp_path / "flow_sanitize_storage"
    script = (
        _NETWORK_GUARD_SNIPPET
        + f"""
import json, traceback
from typing import Any
from unittest.mock import patch

from datasense.llm import LLMProviderError, initialize_crewai_runtime
from datasense.orchestration import (
    DatasetDescription,
    FlowExecutionStatus,
    OrchestrationProviderError,
    run_dataset_assessment_flow,
)
from datasense.orchestration import smoke_flow as sf

initialize_crewai_runtime(storage_dir={str(storage_dir)!r})
from crewai import BaseLLM
from crewai.events import crewai_event_bus


class DummyUnusedLLM(BaseLLM):
    model: str = "stub/unused"
    provider: str = "stub"

    def call(self, messages: Any, **kwargs: Any) -> str:
        return ""


secret = {DUMMY_SECRET!r}
prompt_sentinel = "SECRET_PROMPT_CONTENT_7788"
response_sentinel = "SECRET_PROVIDER_RESPONSE_3344"

# Subclass of OrchestrationProviderError carrying secrets in class name, code, message, and details.
CustomSecretError = type(
    f"Leaky_{{secret}}_Error",
    (OrchestrationProviderError,),
    {{}},
)
untrusted_exc = CustomSecretError(
    f"Upstream rejected {{secret}} with prompt {{prompt_sentinel}}\\nnewline",
    code=f"LEAKY_{{secret}}",
    details={{
        "reason": f"untrusted_reason_{{secret}}",
        "http_status": 502,
        "raw_response": response_sentinel,
        "prompt": prompt_sentinel,
        "api_key": secret,
        "invalid_fields": ["summary", f"secret_field_{{secret}}"],
        "error_type": f"bad type {{secret}}",
    }},
)

desc = DatasetDescription(dataset_name="sanitize_ds", row_count=5, columns=["id"])
orig_create = sf._create_smoke_flow
captured: list[Any] = []


def _spy_create(*args: Any, **kwargs: Any) -> Any:
    fl = orig_create(*args, **kwargs)
    captured.append(fl)
    return fl


with (
    patch.object(sf, "_create_smoke_flow", side_effect=_spy_create),
    patch.object(sf, "run_dataset_assessment", side_effect=untrusted_exc),
):
    try:
        run_dataset_assessment_flow(
            desc,
            llm=DummyUnusedLLM(model="stub/unused"),
            storage_dir={str(storage_dir)!r},
        )
    except OrchestrationProviderError as exc:
        assert type(exc) is OrchestrationProviderError
        assert isinstance(exc, LLMProviderError)
        assert exc is not untrusted_exc
        assert exc.code == "ORCHESTRATION_PROVIDER_ERROR"
        assert exc.details == {{
            "reason": "provider_api_error",
            "http_status": 502,
            "invalid_fields": ["summary"],
        }}
        assert exc.__cause__ is None
        assert exc.__context__ is None

        fl = captured[0]
        assert fl.state.status is FlowExecutionStatus.FAILED
        assert fl.state.assessment is None
        assert fl.state.failure is not None
        assert fl.state.failure.error_code == "ORCHESTRATION_PROVIDER_ERROR"
        assert fl.state.failure.error_type == "OrchestrationProviderError"
        assert fl.state.failure.reason == "provider_api_error"
        assert fl.state.failure.http_status == 502

        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        serialized_state = fl.state.model_dump_json()
        for sentinel in (secret, prompt_sentinel, response_sentinel):
            assert sentinel not in str(exc)
            assert sentinel not in repr(exc)
            assert sentinel not in json.dumps(exc.details)
            assert sentinel not in tb
            assert sentinel not in serialized_state
    else:
        raise AssertionError("Expected sanitized OrchestrationProviderError")

crewai_event_bus.flush(timeout=10.0)
crewai_event_bus.shutdown(wait=True)
assert net_attempts == []
print("STRICT_FAILURE_SANITIZATION_OK")
"""
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=_isolated_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "STRICT_FAILURE_SANITIZATION_OK" in proc.stdout


def test_corrupt_active_state_invalid_assessment_and_atomic_state_replacement_in_real_flow(
    tmp_path: Path,
) -> None:
    storage_dir = tmp_path / "flow_invalid_state_storage"
    script = (
        _NETWORK_GUARD_SNIPPET
        + f"""
import json
from typing import Any
from unittest.mock import patch

from datasense.llm import initialize_crewai_runtime
from datasense.orchestration import (
    DatasetAssessment,
    DatasetAssessmentFlowState,
    DatasetDescription,
    FlowExecutionStatus,
    OrchestrationOutputError,
    OrchestrationStateError,
    run_dataset_assessment_flow,
)
from datasense.orchestration import smoke_flow as sf

initialize_crewai_runtime(storage_dir={str(storage_dir)!r})
from crewai import BaseLLM
from crewai.events import crewai_event_bus


class DummyUnusedLLM(BaseLLM):
    model: str = "stub/unused"
    provider: str = "stub"

    def call(self, messages: Any, **kwargs: Any) -> str:
        return ""


secret = {DUMMY_SECRET!r}
desc = DatasetDescription(dataset_name="state_ds", row_count=12, columns=["id", "metric"])
orig_create = sf._create_smoke_flow

# 1. Active state corrupted via bypass-constructed invalid model mid-execution:
#    must raise controlled OrchestrationStateError (never raw ValidationError)
#    and must NOT force the corrupt state into FAILED by bypassing validation.
captured_corrupt: list[Any] = []


def _corrupt_during_crew(*args: Any, **kwargs: Any) -> DatasetAssessment:
    fl = captured_corrupt[0]
    fl._state = DatasetAssessmentFlowState.model_construct(
        id="   ",
        dataset_description=desc,
        status=FlowExecutionStatus.RUNNING,
        assessment=None,
        failure=None,
    )
    return DatasetAssessment(
        dataset_type="Tabular metadata",
        summary="Metadata-only summary; no rows inspected.",
        suggested_analyses=["Inspect metric distribution once data is loaded."],
        limitations=["Metadata only."],
    )


def _spy_corrupt(*args: Any, **kwargs: Any) -> Any:
    fl = orig_create(*args, **kwargs)
    captured_corrupt.append(fl)
    return fl


with (
    patch.object(sf, "_create_smoke_flow", side_effect=_spy_corrupt),
    patch.object(sf, "run_dataset_assessment", side_effect=_corrupt_during_crew),
):
    try:
        run_dataset_assessment_flow(
            desc,
            llm=DummyUnusedLLM(model="stub/unused"),
            storage_dir={str(storage_dir)!r},
        )
    except OrchestrationStateError as exc:
        assert exc.details["reason"] == "invalid_flow_state"
        assert exc.__cause__ is None
        assert exc.__context__ is None
        fl = captured_corrupt[0]
        # Corrupt state was NOT forced into FAILED by bypassing validation.
        assert fl.state.status is FlowExecutionStatus.RUNNING
        assert fl.state.id == "   "
    else:
        raise AssertionError("Expected OrchestrationStateError for corrupt active state")


# 2. Assessment returned by run_dataset_assessment fails independent revalidation:
#    active RUNNING state transitions cleanly to FAILED, finalize_assessment does not run,
#    and sanitized OrchestrationOutputError propagates without leaking secret text.
captured_bad_assess: list[Any] = []


def _spy_bad_assess(*args: Any, **kwargs: Any) -> Any:
    fl = orig_create(*args, **kwargs)
    captured_bad_assess.append(fl)
    return fl


corrupt_assessment = DatasetAssessment.model_construct(
    dataset_type="   ",
    summary=f"leaked {{secret}}",
    suggested_analyses=[],
    limitations=["Metadata only."],
)

with (
    patch.object(sf, "_create_smoke_flow", side_effect=_spy_bad_assess),
    patch.object(sf, "run_dataset_assessment", return_value=corrupt_assessment),
):
    try:
        run_dataset_assessment_flow(
            desc,
            llm=DummyUnusedLLM(model="stub/unused"),
            storage_dir={str(storage_dir)!r},
        )
    except OrchestrationOutputError as exc:
        assert exc.details["reason"] == "invalid_structured_output"
        assert set(exc.details["invalid_fields"]) == {{"dataset_type", "suggested_analyses"}}
        assert secret not in str(exc)
        assert secret not in json.dumps(exc.details)
        assert exc.__cause__ is None
        assert exc.__context__ is None
        fl = captured_bad_assess[0]
        assert fl.state.status is FlowExecutionStatus.FAILED
        assert fl.state.assessment is None
        assert fl.state.failure is not None
        assert fl.state.failure.error_code == "ORCHESTRATION_OUTPUT_ERROR"
        assert secret not in fl.state.model_dump_json()
        assert fl._executed_steps == ["start_assessment", "execute_assessment"]
    else:
        raise AssertionError("Expected OrchestrationOutputError for corrupt assessment")


# 3. Real Flow atomic state replacement and workflow ID consistency across all phases.
captured_atomic: list[Any] = []
observed_running_state: list[DatasetAssessmentFlowState] = []


def _spy_atomic(*args: Any, **kwargs: Any) -> Any:
    fl = orig_create(*args, **kwargs)
    captured_atomic.append((fl, fl.state))
    return fl


def _record_running_and_return(d: DatasetDescription, **kwargs: Any) -> DatasetAssessment:
    fl, _ = captured_atomic[0]
    observed_running_state.append(fl.state)
    return DatasetAssessment(
        dataset_type="Tabular metadata",
        summary="Metadata-only summary; no rows inspected.",
        suggested_analyses=["Inspect metric column once data is available."],
        limitations=["Only metadata was supplied."],
    )


with (
    patch.object(sf, "_create_smoke_flow", side_effect=_spy_atomic),
    patch.object(sf, "run_dataset_assessment", side_effect=_record_running_and_return),
):
    final_snapshot = run_dataset_assessment_flow(
        desc,
        llm=DummyUnusedLLM(model="stub/unused"),
        storage_dir={str(storage_dir)!r},
    )

fl, initial_state_obj = captured_atomic[0]
running_state_obj = observed_running_state[0]
completed_state_obj = fl.state

# Atomic replacement: distinct frozen state instances across PENDING -> RUNNING -> COMPLETED.
assert initial_state_obj is not running_state_obj
assert running_state_obj is not completed_state_obj
assert completed_state_obj is not final_snapshot
assert initial_state_obj.status is FlowExecutionStatus.PENDING
assert running_state_obj.status is FlowExecutionStatus.RUNNING
assert completed_state_obj.status is FlowExecutionStatus.COMPLETED

# Workflow identifier remains consistent throughout execution and matches flow.flow_id.
assert (
    initial_state_obj.id
    == running_state_obj.id
    == completed_state_obj.id
    == final_snapshot.id
    == fl.flow_id
)
assert fl.memory is None
assert fl.persistence is None
assert fl.checkpoint is None

crewai_event_bus.flush(timeout=10.0)
crewai_event_bus.shutdown(wait=True)
assert net_attempts == []
print("INVALID_STATE_AND_ATOMIC_REPLACEMENT_OK")
"""
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=_isolated_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "INVALID_STATE_AND_ATOMIC_REPLACEMENT_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 6. Phase 2.3.5 end-to-end chain: real Flow -> real Crew -> real factory ->
#    real native GeminiCompletion -> mocked external google.genai.Client only
# ---------------------------------------------------------------------------


def test_smoke_flow_end_to_end_real_crew_factory_and_native_gemini_with_mock_sdk(
    tmp_path: Path,
) -> None:
    """Exercise the entire Phase 2.3 orchestration chain, mocking only google.genai.Client."""
    storage_dir = tmp_path / "full_chain_storage"
    script = (
        _NETWORK_GUARD_SNIPPET
        + f"""
import json, os, traceback
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from datasense.llm import LLMConfig, LLMProviderError, initialize_crewai_runtime
from datasense.orchestration import (
    DatasetAssessment,
    DatasetAssessmentFlowState,
    DatasetDescription,
    FlowExecutionStatus,
    OrchestrationProviderError,
    run_dataset_assessment_flow,
)
from datasense.orchestration import smoke_flow as sf

secret = {DUMMY_SECRET!r}
cfg = LLMConfig(
    provider="gemini",
    model="gemini-3.5-flash-lite",
    api_key=secret,
    temperature=0.1,
    max_output_tokens=512,
    timeout_seconds=15.0,
)
desc = DatasetDescription(
    dataset_name="synthetic_retail_e2e",
    row_count=120,
    columns=["order_date", "region", "product_category", "revenue"],
)

# Initialize runtime before importing google.genai to install the external SDK mock.
rt_state = initialize_crewai_runtime(storage_dir={str(storage_dir)!r})
assert rt_state.version_check_disabled is True
assert os.environ["CREWAI_DISABLE_VERSION_CHECK"] == "true"

import google.genai as google_genai
from crewai.events import crewai_event_bus
from google.genai import errors as genai_errors
from google.genai import types as genai_types

valid_payload = {{
    "dataset_type": "Synthetic retail transaction metadata",
    "summary": (
        "Metadata describes 120 rows with order_date, region, product_category, and revenue; "
        "actual rows were not inspected."
    ),
    "suggested_analyses": [
        "Aggregate total revenue by region once actual rows are loaded.",
        "Inspect order_date temporal coverage once data values are available.",
    ],
    "limitations": [
        "Only metadata was supplied; no rows, missingness, or statistics were observed."
    ],
}}
success_resp = genai_types.GenerateContentResponse(
    candidates=[
        genai_types.Candidate(
            content=genai_types.Content(
                role="model",
                parts=[genai_types.Part.from_text(text=json.dumps(valid_payload))],
            ),
            finish_reason=genai_types.FinishReason.STOP,
        )
    ],
    usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
        prompt_token_count=18, candidates_token_count=32, total_token_count=50
    ),
)

client_init_kwargs: list[dict[str, Any]] = []
sdk_calls: list[dict[str, Any]] = []
next_outcome: list[Any] = [success_resp]


def _fake_genai_client(**kwargs: Any) -> Any:
    client_init_kwargs.append(kwargs)
    mock_client = MagicMock()

    def _generate_content(**call_kwargs: Any) -> Any:
        sdk_calls.append(call_kwargs)
        outcome = next_outcome[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    mock_client.models.generate_content.side_effect = _generate_content
    return mock_client


# Observe real Flow instances without replacing Flow, Crew, factory, or GeminiCompletion.
orig_create = sf._create_smoke_flow
observed_flows: list[Any] = []


def _observe_flow(*args: Any, **kwargs: Any) -> Any:
    fl = orig_create(*args, **kwargs)
    observed_flows.append(fl)
    return fl


with (
    patch.object(google_genai, "Client", side_effect=_fake_genai_client),
    patch.object(sf, "_create_smoke_flow", side_effect=_observe_flow),
):
    # 1. End-to-end success path through real Flow -> Crew -> factory -> native GeminiCompletion.
    result = run_dataset_assessment_flow(desc, llm_config=cfg, storage_dir={str(storage_dir)!r})

    assert isinstance(result, DatasetAssessmentFlowState)
    assert result.status is FlowExecutionStatus.COMPLETED
    assert result.failure is None
    assert isinstance(result.assessment, DatasetAssessment)
    assert result.assessment.dataset_type == valid_payload["dataset_type"]
    assert len(result.assessment.suggested_analyses) == 2
    assert len(result.assessment.limitations) == 1

    assert len(observed_flows) == 1
    ok_flow = observed_flows[0]
    assert ok_flow.flow_id == result.id == ok_flow.state.id
    assert ok_flow._executed_steps == [
        "start_assessment",
        "execute_assessment",
        "finalize_assessment",
    ]
    assert ok_flow.memory is None
    assert ok_flow.tracing is False
    assert ok_flow.persistence is None
    assert ok_flow.checkpoint is None

    # Verify native Gemini client & generation configuration forwarded by build_crewai_llm().
    assert len(client_init_kwargs) == 1
    c_kw = client_init_kwargs[0]
    assert c_kw.get("api_key") == secret
    http_opts = c_kw.get("http_options")
    assert http_opts is not None
    assert http_opts.timeout == 15000
    assert http_opts.retry_options is not None
    assert http_opts.retry_options.attempts == 1

    assert len(sdk_calls) == 1
    gen_kw = sdk_calls[0]
    assert gen_kw["model"] == "gemini-3.5-flash-lite"
    gen_cfg = gen_kw["config"]
    assert gen_cfg.temperature == 0.1
    assert gen_cfg.max_output_tokens == 512
    assert gen_cfg.response_mime_type == "application/json"
    assert gen_cfg.response_json_schema is not None

    # 2. Representative provider failure (503 ServerError) through the same full chain.
    next_outcome[0] = genai_errors.ServerError(
        503,
        {{
            "error": {{
                "code": 503,
                "message": f"backend unavailable {{secret}}",
                "status": "UNAVAILABLE",
            }}
        }},
    )
    try:
        run_dataset_assessment_flow(desc, llm_config=cfg, storage_dir={str(storage_dir)!r})
    except OrchestrationProviderError as exc:
        assert type(exc) is OrchestrationProviderError
        assert isinstance(exc, LLMProviderError)
        assert exc.details == {{"reason": "provider_api_error", "http_status": 503}}
        assert exc.__cause__ is None
        assert exc.__context__ is None

        assert len(observed_flows) == 2
        fail_flow = observed_flows[1]
        assert fail_flow.flow_id == fail_flow.state.id
        assert fail_flow.flow_id != ok_flow.flow_id
        assert fail_flow.state.status is FlowExecutionStatus.FAILED
        assert fail_flow.state.assessment is None
        assert fail_flow.state.failure is not None
        assert fail_flow.state.failure.error_code == "ORCHESTRATION_PROVIDER_ERROR"
        assert fail_flow.state.failure.http_status == 503
        # No downstream execution after failure.
        assert fail_flow._executed_steps == ["start_assessment", "execute_assessment"]
        assert len(sdk_calls) == 2  # Exactly 1 additional SDK call for the 503 failure

        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        serialized_state = fail_flow.state.model_dump_json()
        assert secret not in str(exc)
        assert secret not in repr(exc)
        assert secret not in json.dumps(exc.details)
        assert secret not in tb
        assert secret not in serialized_state
    else:
        raise AssertionError("Expected OrchestrationProviderError on 503 ServerError")

# Verify controlled storage: no Flow persistence, no checkpoints, no PyPI version cache.
storage_path = Path({str(storage_dir)!r})
assert not (storage_path / "flow_states.db").exists()
assert not (storage_path / ".checkpoints").exists()
local_appdata = Path(os.environ["LOCALAPPDATA"])
assert not list(local_appdata.rglob("version_cache.json"))

crewai_event_bus.flush(timeout=10.0)
crewai_event_bus.shutdown(wait=True)
assert net_attempts == []
print("FULL_CHAIN_FLOW_CREW_FACTORY_GEMINI_OK")
"""
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=_isolated_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "FULL_CHAIN_FLOW_CREW_FACTORY_GEMINI_OK" in proc.stdout
