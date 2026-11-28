"""Minimal CrewAI Flow orchestration smoke component (Phase 2.3.4).

Scope:
- Real CrewAI `Flow[DatasetAssessmentFlowState]` with explicit `@start` and `@listen`
  lifecycle methods orchestrating the verified Phase 2.3.3 `run_dataset_assessment()` Crew.
- Exists strictly to verify CrewAI Flow orchestration, atomic structured Pydantic state
  transitions, defensive copying of nested mutable values, failure propagation, and
  offline privacy/import isolation before introducing production tools and multi-agent flows.
- Does NOT recreate or duplicate Agent, Task, or Crew definitions; delegates directly to
  `run_dataset_assessment()`.

Verified CrewAI `1.15.45` Flow runtime behavior:
- Importing this module does NOT import CrewAI, read credentials, touch the filesystem,
  or initiate provider requests. The `Flow` subclass is constructed lazily only after
  `initialize_crewai_runtime()` executes.
- `Flow` auto-creates a `Memory(storage="lancedb")` instance unless `_skip_auto_memory = True`
  is declared on the subclass (`crewai/flow/runtime/__init__.py:898`). Setting
  `_skip_auto_memory: ClassVar[bool] = True` prevents unintended LanceDB memory creation and
  background `memory-save` threads while keeping `tracing=False` explicit on every instance.
- `Flow` emits `FlowStartedEvent`, which triggers `ConsoleFormatter` version checking against
  `pypi.org` unless `CREWAI_DISABLE_VERSION_CHECK=true` is set; `initialize_crewai_runtime()`
  enforces this before the first CrewAI import.
- `Flow.kickoff()` propagates exceptions raised in `@start` / `@listen` methods and emits
  `MethodExecutionFailedEvent` + `FlowFailedEvent` without executing downstream listeners.
  When invoked synchronously outside an active event loop, `Flow.kickoff()` executes
  `asyncio.run()` inside `except RuntimeError:` (`crewai/flow/runtime/__init__.py:2200`),
  which attaches `RuntimeError('no running event loop')` to `exc.__context__`;
  `run_dataset_assessment_flow()` clears that spurious runtime context before re-raising
  controlled exceptions outside `except` blocks.
- `run_dataset_assessment_flow()` never assumes `kickoff()` alone guarantees a valid outcome:
  it independently revalidates terminal state after `kickoff()`, preserves controlled
  exception types on failure, and returns a defensively copied `DatasetAssessmentFlowState`
  snapshot on success with zero shared mutable references.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any, ClassVar

from pydantic import ValidationError

from datasense.llm import (
    LLMConfig,
    LLMConfigurationError,
    LLMError,
    LLMInitializationError,
    LLMProviderError,
    LLMTimeoutError,
    initialize_crewai_runtime,
)
from datasense.orchestration.exceptions import (
    OrchestrationAuthenticationError,
    OrchestrationError,
    OrchestrationExecutionError,
    OrchestrationInputError,
    OrchestrationOutputError,
    OrchestrationProviderError,
    OrchestrationRateLimitError,
    OrchestrationStateError,
    OrchestrationTimeoutError,
)
from datasense.orchestration.models import (
    DatasetAssessment,
    DatasetAssessmentFlowState,
    DatasetDescription,
    FlowExecutionStatus,
    FlowFailureInfo,
    revalidate_dataset_assessment,
    revalidate_dataset_description,
    revalidate_flow_state,
)
from datasense.orchestration.smoke_crew import run_dataset_assessment

_FLOW_CLASS_LOCK = threading.Lock()
_SMOKE_FLOW_CLASS: type[Any] | None = None
_BASE_LLM_CLASS: type[Any] | None = None

_SAFE_ERROR_TYPE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_VALID_STATUS_NAMES = frozenset(member.value for member in FlowExecutionStatus)
_KNOWN_SCHEMA_FIELDS = frozenset(
    set(DatasetDescription.model_fields.keys())
    | set(DatasetAssessment.model_fields.keys())
    | set(DatasetAssessmentFlowState.model_fields.keys())
    | set(FlowFailureInfo.model_fields.keys())
)

# Explicit allowlist of safe, static diagnostic reason codes permitted in Flow state
# and public orchestration exceptions. Untrusted or unknown reasons are discarded.
_ALLOWED_FAILURE_REASONS: frozenset[str] = frozenset(
    {
        "invalid_description_type",
        "invalid_description",
        "unexpected_input_fields",
        "incomplete_description",
        "invalid_input_mapping",
        "ambiguous_llm_configuration",
        "invalid_llm_config_type",
        "invalid_injected_llm_type",
        "invalid_initial_state",
        "invalid_execution_state",
        "invalid_state_transition",
        "invalid_terminal_state",
        "inconsistent_terminal_result",
        "invalid_state_type",
        "unexpected_state_fields",
        "incomplete_state",
        "invalid_flow_state",
        "invalid_failure_info_type",
        "unexpected_failure_fields",
        "incomplete_failure_info",
        "invalid_failure_info",
        "missing_completed_snapshot",
        "structured_output_validation_failed",
        "missing_crew_output",
        "missing_structured_output",
        "unexpected_output_type",
        "unexpected_output_fields",
        "incomplete_structured_output",
        "invalid_structured_output",
        "provider_timeout",
        "provider_rate_limit",
        "provider_authentication_failed",
        "provider_api_error",
        "execution_failed",
        "crewai_import_failed",
        "crewai_flow_import_failed",
        "unexpected_flow_execution_error",
        "missing_validated_assessment",
        "flow_failed_without_exception",
        "missing_api_key",
        "invalid_config",
        "premature_crewai_import",
        "conflicting_privacy_env",
        "conflicting_storage_dir",
        "invalid_storage_dir",
        "blank_storage_dir",
        "storage_dir_not_directory",
        "storage_dir_creation_failed",
        "storage_dir_not_writable",
        "llm_initialization_failed",
    }
)

# Ordered from most specific to most general so isinstance() preserves the exact
# supported exception category while replacing arbitrary messages/codes with fixed text.
_CONTROLLED_ERROR_SPECS: tuple[
    tuple[type[OrchestrationError | LLMError], str, str, str],
    ...,
] = (
    (
        OrchestrationAuthenticationError,
        "ORCHESTRATION_AUTHENTICATION_ERROR",
        "LLM provider authentication failed during dataset assessment.",
        "provider_authentication_failed",
    ),
    (
        OrchestrationRateLimitError,
        "ORCHESTRATION_RATE_LIMIT_ERROR",
        "LLM provider rate limit exceeded during dataset assessment.",
        "provider_rate_limit",
    ),
    (
        OrchestrationTimeoutError,
        "ORCHESTRATION_TIMEOUT_ERROR",
        "LLM provider request timed out during dataset assessment.",
        "provider_timeout",
    ),
    (
        OrchestrationProviderError,
        "ORCHESTRATION_PROVIDER_ERROR",
        "LLM provider request failed during dataset assessment.",
        "provider_api_error",
    ),
    (
        OrchestrationStateError,
        "ORCHESTRATION_STATE_ERROR",
        "Dataset assessment workflow encountered an invalid state.",
        "invalid_flow_state",
    ),
    (
        OrchestrationOutputError,
        "ORCHESTRATION_OUTPUT_ERROR",
        "Model output failed DatasetAssessment schema validation.",
        "invalid_structured_output",
    ),
    (
        OrchestrationInputError,
        "ORCHESTRATION_INPUT_ERROR",
        "Dataset assessment workflow received invalid input.",
        "invalid_description",
    ),
    (
        OrchestrationExecutionError,
        "ORCHESTRATION_EXECUTION_ERROR",
        "Dataset assessment workflow execution failed.",
        "execution_failed",
    ),
    (
        OrchestrationError,
        "ORCHESTRATION_ERROR",
        "Dataset assessment orchestration failed.",
        "execution_failed",
    ),
    (
        LLMConfigurationError,
        "LLM_CONFIGURATION_ERROR",
        "LLM configuration or credentials are missing or invalid.",
        "invalid_config",
    ),
    (
        LLMInitializationError,
        "LLM_INITIALIZATION_ERROR",
        "CrewAI runtime privacy or LLM initialization failed.",
        "llm_initialization_failed",
    ),
    (
        LLMTimeoutError,
        "LLM_TIMEOUT_ERROR",
        "LLM provider request timed out during dataset assessment.",
        "provider_timeout",
    ),
    (
        LLMProviderError,
        "LLM_PROVIDER_ERROR",
        "LLM provider request failed during dataset assessment.",
        "provider_api_error",
    ),
    (
        LLMError,
        "LLM_ERROR",
        "LLM integration failed during dataset assessment.",
        "execution_failed",
    ),
)


def _sanitize_error_type_name(raw_type: Any) -> str | None:
    if isinstance(raw_type, str) and _SAFE_ERROR_TYPE_RE.match(raw_type):
        return raw_type
    return None


def _sanitize_controlled_error(
    exc: OrchestrationError | LLMError,
) -> tuple[OrchestrationError | LLMError, FlowFailureInfo]:
    """Reconstruct a strictly sanitized controlled exception and `FlowFailureInfo`.

    Never trusts arbitrary `exc.message`, `exc.code`, or `exc.details` values even on
    DataSense exception subclasses: maps to an explicitly supported exception class,
    fixed canonical message/code, and allowlisted diagnostic fields only.
    """
    matched_cls: type[OrchestrationError | LLMError] = OrchestrationExecutionError
    canonical_code = "ORCHESTRATION_EXECUTION_ERROR"
    canonical_message = "Dataset assessment workflow execution failed."
    default_reason = "execution_failed"

    for spec_cls, spec_code, spec_message, spec_reason in _CONTROLLED_ERROR_SPECS:
        if isinstance(exc, spec_cls):
            matched_cls = spec_cls
            canonical_code = spec_code
            canonical_message = spec_message
            default_reason = spec_reason
            break

    raw_details = getattr(exc, "details", None)
    details_map = raw_details if isinstance(raw_details, dict) else {}

    raw_reason = details_map.get("reason")
    reason = (
        raw_reason
        if isinstance(raw_reason, str) and raw_reason in _ALLOWED_FAILURE_REASONS
        else default_reason
    )

    raw_http_status = details_map.get("http_status")
    http_status = (
        raw_http_status
        if isinstance(raw_http_status, int)
        and not isinstance(raw_http_status, bool)
        and 100 <= raw_http_status <= 599
        else None
    )

    sanitized_details: dict[str, Any] = {"reason": reason}
    if http_status is not None:
        sanitized_details["http_status"] = http_status

    for status_key in ("status", "from_status", "to_status"):
        status_val = details_map.get(status_key)
        if isinstance(status_val, str) and status_val in _VALID_STATUS_NAMES:
            sanitized_details[status_key] = status_val

    raw_invalid_fields = details_map.get("invalid_fields")
    if isinstance(raw_invalid_fields, list):
        safe_fields = sorted(
            {
                field
                for field in raw_invalid_fields
                if isinstance(field, str) and field in _KNOWN_SCHEMA_FIELDS
            }
        )
        if safe_fields:
            sanitized_details["invalid_fields"] = safe_fields

    raw_has_unexpected = details_map.get("has_unexpected_fields")
    if isinstance(raw_has_unexpected, bool):
        sanitized_details["has_unexpected_fields"] = raw_has_unexpected

    raw_error_type = _sanitize_error_type_name(details_map.get("error_type"))
    if raw_error_type is not None:
        sanitized_details["error_type"] = raw_error_type

    sanitized_exc = matched_cls(canonical_message, details=sanitized_details)
    sanitized_exc.__cause__ = None
    sanitized_exc.__context__ = None

    failure_info = FlowFailureInfo(
        error_code=canonical_code,
        error_type=matched_cls.__name__,
        message=canonical_message,
        reason=reason,
        http_status=http_status,
    )
    return sanitized_exc, failure_info


def _unexpected_execution_error(
    error_type: str,
) -> tuple[OrchestrationExecutionError, FlowFailureInfo]:
    """Create a sanitized execution error and failure summary without embedding raw messages."""
    safe_type = _sanitize_error_type_name(error_type) or "Exception"
    controlled = OrchestrationExecutionError(
        "Dataset assessment workflow execution failed.",
        details={"reason": "unexpected_flow_execution_error", "error_type": safe_type},
    )
    sanitized_exc, failure_info = _sanitize_controlled_error(controlled)
    assert isinstance(sanitized_exc, OrchestrationExecutionError)
    return sanitized_exc, failure_info


def _get_crewai_flow_runtime() -> tuple[type[Any], type[Any]]:
    """Lazily import CrewAI Flow primitives and cache the concrete Flow subclass.

    Must only be called AFTER `initialize_crewai_runtime()` has succeeded.
    """
    global _SMOKE_FLOW_CLASS, _BASE_LLM_CLASS

    if _SMOKE_FLOW_CLASS is not None and _BASE_LLM_CLASS is not None:
        return _SMOKE_FLOW_CLASS, _BASE_LLM_CLASS

    with _FLOW_CLASS_LOCK:
        if _SMOKE_FLOW_CLASS is not None and _BASE_LLM_CLASS is not None:
            return _SMOKE_FLOW_CLASS, _BASE_LLM_CLASS

        import_err_type: str | None = None
        Flow_cls: Any = None
        BaseLLM_cls: Any = None
        start_dec: Any = None
        listen_dec: Any = None
        PrivateAttr_fn: Any = None
        try:
            from crewai import BaseLLM as _BaseLLM
            from crewai.flow import Flow as _Flow
            from crewai.flow import listen as _listen
            from crewai.flow import start as _start
            from pydantic import PrivateAttr as _PrivateAttr

            Flow_cls = _Flow
            BaseLLM_cls = _BaseLLM
            start_dec = _start
            listen_dec = _listen
            PrivateAttr_fn = _PrivateAttr
        except Exception as exc:
            import_err_type = type(exc).__name__

        if import_err_type is not None:
            raise OrchestrationExecutionError(
                "Failed to import CrewAI Flow orchestration components.",
                details={"reason": "crewai_flow_import_failed", "error_type": import_err_type},
            )

        class DatasetAssessmentSmokeFlow(Flow_cls[DatasetAssessmentFlowState]):  # type: ignore[misc]
            """Minimal CrewAI Flow orchestrating the Phase 2.3.3 dataset assessment Crew.

            Execution order:
            1. `start_assessment` (`@start`): validates initial `PENDING` state and atomically
               transitions `PENDING -> RUNNING`.
            2. `execute_assessment` (`@listen(start_assessment)`): invokes existing
               `run_dataset_assessment()` with a defensive copy of `dataset_description` and
               independently revalidates the returned `DatasetAssessment`.
            3. `finalize_assessment` (`@listen(execute_assessment)`): atomically transitions
               `RUNNING -> COMPLETED` and returns a defensive `DatasetAssessmentFlowState`
               snapshot.

            Provider config, injected test doubles, storage paths, and controlled failure objects
            live exclusively in `PrivateAttr` fields and NEVER enter serializable `self.state`.
            """

            _skip_auto_memory: ClassVar[bool] = True

            _llm_config: LLMConfig | None = PrivateAttr_fn(default=None)
            _llm: Any | None = PrivateAttr_fn(default=None)
            _storage_dir: str | Path | None = PrivateAttr_fn(default=None)
            _terminal_error: OrchestrationError | LLMError | None = PrivateAttr_fn(default=None)
            _executed_steps: list[str] = PrivateAttr_fn(default_factory=list)

            def _record_failure_and_transition(
                self,
                controlled_exc: OrchestrationError | LLMError,
                failure_info: FlowFailureInfo,
            ) -> None:
                self._terminal_error = controlled_exc
                # Transition to FAILED only when current state is valid and non-terminal;
                # never overwrite an already-terminal state or force a corrupt state into
                # FAILED by bypassing validation.
                try:
                    current = revalidate_flow_state(self._state)
                    if not current.is_terminal:
                        self._state = current.transition_to_failed(failure_info)
                except (OrchestrationError, LLMError, ValidationError):
                    return

            @start_dec()
            def start_assessment(self) -> str:
                self._executed_steps.append("start_assessment")
                controlled_exc: OrchestrationError | LLMError | None = None
                failure_info: FlowFailureInfo | None = None
                unexpected_err_type: str | None = None

                try:
                    current = revalidate_flow_state(self._state)
                    if current.status is not FlowExecutionStatus.PENDING:
                        raise OrchestrationStateError(
                            "Dataset assessment flow must start from PENDING state.",
                            details={
                                "reason": "invalid_initial_state",
                                "status": current.status.value,
                            },
                        )
                    self._state = current.transition_to_running()
                except (OrchestrationError, LLMError) as exc:
                    controlled_exc, failure_info = _sanitize_controlled_error(exc)
                except Exception as exc:
                    unexpected_err_type = type(exc).__name__

                if unexpected_err_type is not None:
                    controlled_exc, failure_info = _unexpected_execution_error(unexpected_err_type)

                if controlled_exc is not None and failure_info is not None:
                    self._record_failure_and_transition(controlled_exc, failure_info)
                    raise controlled_exc

                return FlowExecutionStatus.RUNNING.value

            @listen_dec(start_assessment)
            def execute_assessment(self) -> DatasetAssessment:
                self._executed_steps.append("execute_assessment")
                controlled_exc: OrchestrationError | LLMError | None = None
                failure_info: FlowFailureInfo | None = None
                unexpected_err_type: str | None = None
                validated_assessment: DatasetAssessment | None = None

                try:
                    current = revalidate_flow_state(self._state)
                    if current.status is not FlowExecutionStatus.RUNNING:
                        raise OrchestrationStateError(
                            "Dataset assessment execution requires RUNNING state.",
                            details={
                                "reason": "invalid_execution_state",
                                "status": current.status.value,
                            },
                        )
                    # Pass a defensive copy of dataset_description into the existing Crew.
                    crew_input = revalidate_dataset_description(current.dataset_description)
                    raw_assessment = run_dataset_assessment(
                        crew_input,
                        llm_config=self._llm_config,
                        llm=self._llm,
                        storage_dir=self._storage_dir,
                    )
                    validated_assessment = revalidate_dataset_assessment(raw_assessment)
                except (OrchestrationError, LLMError) as exc:
                    controlled_exc, failure_info = _sanitize_controlled_error(exc)
                except Exception as exc:
                    unexpected_err_type = type(exc).__name__

                if unexpected_err_type is not None:
                    controlled_exc, failure_info = _unexpected_execution_error(unexpected_err_type)

                if controlled_exc is not None and failure_info is not None:
                    self._record_failure_and_transition(controlled_exc, failure_info)
                    raise controlled_exc

                if validated_assessment is None:
                    controlled_exc, failure_info = _sanitize_controlled_error(
                        OrchestrationExecutionError(
                            "Dataset assessment workflow execution failed.",
                            details={"reason": "missing_validated_assessment"},
                        )
                    )
                    self._record_failure_and_transition(controlled_exc, failure_info)
                    raise controlled_exc

                return validated_assessment

            @listen_dec(execute_assessment)
            def finalize_assessment(
                self,
                assessment: DatasetAssessment,
            ) -> DatasetAssessmentFlowState:
                self._executed_steps.append("finalize_assessment")
                controlled_exc: OrchestrationError | LLMError | None = None
                failure_info: FlowFailureInfo | None = None
                unexpected_err_type: str | None = None
                completed_snapshot: DatasetAssessmentFlowState | None = None

                try:
                    current = revalidate_flow_state(self._state)
                    validated_assessment = revalidate_dataset_assessment(assessment)
                    completed_state = current.transition_to_completed(validated_assessment)
                    self._state = completed_state
                    completed_snapshot = completed_state.to_snapshot()
                except (OrchestrationError, LLMError) as exc:
                    controlled_exc, failure_info = _sanitize_controlled_error(exc)
                except Exception as exc:
                    unexpected_err_type = type(exc).__name__

                if unexpected_err_type is not None:
                    controlled_exc, failure_info = _unexpected_execution_error(unexpected_err_type)

                if controlled_exc is not None and failure_info is not None:
                    self._record_failure_and_transition(controlled_exc, failure_info)
                    raise controlled_exc

                if completed_snapshot is None:
                    controlled_exc, failure_info = _sanitize_controlled_error(
                        OrchestrationStateError(
                            "Dataset assessment workflow encountered an invalid state.",
                            details={"reason": "missing_completed_snapshot"},
                        )
                    )
                    self._record_failure_and_transition(controlled_exc, failure_info)
                    raise controlled_exc

                return completed_snapshot

        _SMOKE_FLOW_CLASS = DatasetAssessmentSmokeFlow
        _BASE_LLM_CLASS = BaseLLM_cls
        return _SMOKE_FLOW_CLASS, _BASE_LLM_CLASS


def _create_smoke_flow(
    initial_state: DatasetAssessmentFlowState,
    *,
    llm_config: LLMConfig | None = None,
    llm: Any | None = None,
    storage_dir: str | Path | None = None,
) -> Any:
    """Create a fresh CrewAI `DatasetAssessmentSmokeFlow` instance with explicit privacy controls.

    Assumes `initialize_crewai_runtime(storage_dir=storage_dir)` has already been called.
    """
    validated_initial = revalidate_flow_state(initial_state)
    if validated_initial.status is not FlowExecutionStatus.PENDING:
        raise OrchestrationStateError(
            "Dataset assessment flow must be initialized in PENDING state.",
            details={
                "reason": "invalid_initial_state",
                "status": validated_initial.status.value,
            },
        )

    flow_cls, _ = _get_crewai_flow_runtime()
    flow = flow_cls(initial_state=validated_initial, tracing=False)
    flow._llm_config = llm_config
    flow._llm = llm
    flow._storage_dir = storage_dir
    flow._terminal_error = None
    flow._executed_steps = []
    return flow


def _validate_terminal_flow_state(
    flow: Any,
    kickoff_result: Any,
) -> DatasetAssessmentFlowState:
    """Independently inspect and validate Flow terminal state after `flow.kickoff()`.

    Never returns an apparently successful result when internal state is `FAILED`,
    non-terminal (`PENDING`/`RUNNING`), missing a valid assessment, or inconsistent with
    the returned snapshot.
    """
    raw_state = getattr(flow, "state", None)
    final_state = revalidate_flow_state(raw_state)

    if final_state.status is FlowExecutionStatus.FAILED:
        terminal_error = getattr(flow, "_terminal_error", None)
        if isinstance(terminal_error, (OrchestrationError, LLMError)):
            sanitized_exc, _ = _sanitize_controlled_error(terminal_error)
            raise sanitized_exc
        failure = final_state.failure
        details: dict[str, Any] = {"reason": "flow_failed_without_exception"}
        if failure is not None and failure.http_status is not None:
            details["http_status"] = failure.http_status
        raise OrchestrationExecutionError(
            "Dataset assessment workflow execution failed.",
            details=details,
        )

    if final_state.status is not FlowExecutionStatus.COMPLETED:
        raise OrchestrationStateError(
            f"Dataset assessment flow ended in non-terminal state {final_state.status.value}.",
            details={
                "reason": "invalid_terminal_state",
                "status": final_state.status.value,
            },
        )

    validated_result = revalidate_flow_state(kickoff_result)
    if validated_result != final_state:
        raise OrchestrationStateError(
            "Dataset assessment flow result did not match validated terminal Flow state.",
            details={"reason": "inconsistent_terminal_result"},
        )

    # Independent defensive copy: callers receive zero mutable references to internal flow.state.
    return final_state.to_snapshot()


def run_dataset_assessment_flow(
    description: DatasetDescription,
    *,
    llm_config: LLMConfig | None = None,
    llm: Any | None = None,
    storage_dir: str | Path | None = None,
) -> DatasetAssessmentFlowState:
    """Execute the minimal CrewAI Flow around `run_dataset_assessment()` and return final state.

    Args:
        description: Validated `DatasetDescription` metadata input. Defensively revalidated
            and copied before Flow initialization so caller mutations cannot affect active state.
        llm_config: Optional `LLMConfig` passed through to `run_dataset_assessment()` when
            `llm` is not injected. When both `llm` and `llm_config` are `None`, loads config
            via `LLMConfig.from_env()`. Never stored in serializable Flow state.
        llm: Optional injected `crewai.BaseLLM` offline test double (no real credentials
            required). Mutually exclusive with `llm_config`. Never stored in serializable state.
        storage_dir: Optional explicit `CREWAI_STORAGE_DIR` passed to
            `initialize_crewai_runtime()` and `run_dataset_assessment()`.

    Returns:
        A defensively copied, independently validated `DatasetAssessmentFlowState` in
        `FlowExecutionStatus.COMPLETED` containing the validated `DatasetAssessment`.

    Raises:
        OrchestrationInputError: For invalid `description`, ambiguous LLM args, or bad types.
        OrchestrationStateError: For invalid initial, transition, or terminal state invariants.
        OrchestrationOutputError: For missing, malformed, or invalid structured LLM outputs.
        OrchestrationAuthenticationError | OrchestrationRateLimitError |
        OrchestrationTimeoutError | OrchestrationProviderError |
        OrchestrationExecutionError | LLMError: Preserved sanitized failure exceptions.
    """
    validated_description = revalidate_dataset_description(description)

    if llm is not None and llm_config is not None:
        raise OrchestrationInputError(
            "Provide either llm_config or an injected llm test double, not both.",
            details={"reason": "ambiguous_llm_configuration"},
        )

    resolved_config: LLMConfig | None = None
    if llm is None:
        if llm_config is None:
            resolved_config = LLMConfig.from_env()
        elif isinstance(llm_config, LLMConfig):
            resolved_config = llm_config
        else:
            raise OrchestrationInputError(
                "llm_config must be an LLMConfig instance.",
                details={"reason": "invalid_llm_config_type"},
            )

    # Initialize CrewAI runtime privacy and storage controls BEFORE importing CrewAI Flow.
    initialize_crewai_runtime(storage_dir=storage_dir)

    _, base_llm_cls = _get_crewai_flow_runtime()
    if llm is not None and not isinstance(llm, base_llm_cls):
        raise OrchestrationInputError(
            "Injected llm must be a CrewAI BaseLLM instance.",
            details={"reason": "invalid_injected_llm_type"},
        )

    initial_state = DatasetAssessmentFlowState(
        dataset_description=validated_description,
        status=FlowExecutionStatus.PENDING,
    )
    flow = _create_smoke_flow(
        initial_state,
        llm_config=resolved_config,
        llm=llm,
        storage_dir=storage_dir,
    )

    passthrough_error: OrchestrationError | LLMError | None = None
    unexpected_err_type: str | None = None
    kickoff_result: Any = None
    try:
        # Call kickoff() without an inputs dict so untrusted metadata never enters
        # CrewAI baggage or FlowStartedEvent.inputs.
        kickoff_result = flow.kickoff()
    except (OrchestrationError, LLMError) as exc:
        passthrough_error = exc
    except Exception as exc:
        unexpected_err_type = type(exc).__name__

    if passthrough_error is not None:
        sanitized_exc, failure_info = _sanitize_controlled_error(passthrough_error)
        flow._record_failure_and_transition(sanitized_exc, failure_info)
        # Re-raise the freshly reconstructed sanitized exception outside `except`,
        # ensuring both untrusted contents and CrewAI Flow.kickoff()'s spurious
        # `RuntimeError('no running event loop')` __context__ are stripped.
        raise sanitized_exc

    if unexpected_err_type is not None:
        controlled_exc, failure_info = _unexpected_execution_error(unexpected_err_type)
        flow._record_failure_and_transition(controlled_exc, failure_info)
        raise controlled_exc

    return _validate_terminal_flow_state(flow, kickoff_result)
