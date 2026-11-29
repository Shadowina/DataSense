# Testing and Evaluation Strategy

## 1. Test layers
### Unit tests
- CSV validation and parsing.
- Type inference.
- Missing-value and duplicate calculations.
- Numeric and categorical summaries.
- Date parsing.
- SQL policy validator.
- Pydantic output validation.

### Integration tests
- DuckDB loads only the intended dataset via single-pass `load_and_profile_csv` and immutable `ProfiledDataset` (verified row/NULL parity, type mappings, `VARCHAR` fallbacks, collision rejection, and integrity hash validation).
- Trusted analytical operations (`inspect_schema`, `count_rows`, `grouped_aggregation`, `filtered_descriptive_stats`, `pearson_correlation`) enforce strict `FilterSpec` type compatibility, column-level `±2^53` precision safeguards, uniform JavaScript safe integer (`±(2^53 - 1)`) JSON serialization, and reproducible `datasense.query.v2` `EvidenceRecord` outputs.
- Validated SQL execution (`execute_validated_sql`) enforces positive AST node-class and per-node argument allowlists, canonical comment-free SQL generation and single-pass round-trip verification, schema defensive-copy integrity, UTC timezone determinism (midnight/DST transitions and locked timezone override rejection), derived-integer `±2^53` precision safeguards against independent exact ground truth, paren-normalized duplicate projection detection, explicit `LIMIT` vs. engine truncation and zero-row/exact-cap boundaries, `datasense.query.v3` fingerprint semantics, incremental result-memory byte boundaries (computed independently via `json.dumps`, including multibyte Unicode and oversized single cells), cooperative timeout/recovery with timer thread cleanup, and non-leaking validation error hygiene.
- PostgreSQL persistence and ownership checks *(Phase 4)*.
- Upload lifecycle and deletion *(Phase 4)*.

### Current automated test status (as of Phase 2.3.5 closure)
- **Free-tier-first development constraint:** Offline deterministic testing is the default; live LLM calls require explicit developer authorization (`DATASENSE_RUN_LIVE_LLM_TESTS=true`), enforce bounded token usage (`<= 512` output tokens in the smoke test), use synthetic non-sensitive inputs only, and impose no requirement to enable paid billing. No live Gemini requests were executed for Phase 2.3.4 or Phase 2.3.5.
- **Baseline & Phase 2.3 closure totals:** `356` passing offline tests (`255` Phase 1–2.2 + `51` Phase 2.3.2 + `28` Phase 2.3.3 + `21` Phase 2.3.4 + `1` Phase 2.3.5 full-chain integration test) and `1` intentionally skipped opt-in live smoke test (`test_live_gemini_dataset_assessment_smoke`).
- **Phase 2.3.2 offline LLM tests (`test_llm_config.py`, `test_llm_runtime.py`, `test_llm_factory.py`):** Verify frozen `LLMConfig` validation, sanitized `from_env()` / `from_mapping()` boundaries without leaking raw secrets or sensitive `__cause__`/`__context__` chains, `SecretStr` exclusion vs. masking, lazy import hygiene, deterministic default storage path, idempotent pre-import CrewAI privacy/storage/`PYTHON_DOTENV_DISABLED=1`/`CREWAI_DISABLE_VERSION_CHECK=true` initialization, post-init storage and privacy drift detection, lightweight storage write-probe handling, premature-import rejection, native `GeminiCompletion` selection without LiteLLM/Vertex AI, exact `temperature`/`max_output_tokens`/`HttpOptions(timeout=ms, retry_options=HttpRetryOptions(attempts=1))` forwarding via mocked `google-genai` transport, and zero external network/DNS calls under Windows-safe loopback-permitting test guards with bounded subprocess timeouts.
- **Phase 2.3.3 offline orchestration integration tests (`test_orchestration_models.py`, `test_orchestration_smoke_crew.py`):**
  - Verify `DatasetDescription` and `DatasetAssessment` bounds, duplicate-column rejection, sanitized `from_mapping()`, lazy import hygiene (no eager `crewai` import), and independent `_validate_crew_output()` rejection of missing, wrong-type, extra-field, and `model_construct`-corrupted outputs.
  - Execute real `Agent`, `Task`, and sequential `Crew.kickoff()` in isolated subprocesses (with isolated temp `LOCALAPPDATA` / `CREWAI_STORAGE_DIR`, scrubbed credentials, bounded timeouts, and external socket/DNS blocking permitting Windows loopback `127.0.0.1`/`::1`): verifies injected `BaseLLM` execution without credentials, fresh Agent/Task instances per run, untrusted JSON prompt isolation (including braces/instruction-like column names), the **real unmocked CrewAI event bus lifecycle** (`emit`, `flush`, `shutdown`) with `tracing=False` and `Telemetry().ready is False`, malformed/missing/corrupt output rejection, mocked native `GeminiCompletion` provider timeout/auth/rate-limit/server/obscured error mapping with sanitized exceptions (`__cause__ is None`, `__context__ is None`), and measured LLM/SDK call counts (`1` on success/timeout/auth/503/native-malformed, `3` on HTTP `429` due to CrewAI's built-in retry wrapper, `4` on non-native raw text due to CrewAI's `Converter.to_pydantic()`).
- **Phase 2.3.4 offline CrewAI Flow & structured-state tests (`test_orchestration_smoke_flow.py`):**
  - *Structured state & defensive boundaries*: Verifies valid `PENDING -> RUNNING -> COMPLETED` and `PENDING | RUNNING -> FAILED` transitions, distinct UUID workflow IDs, frozen-model immutability, rejection of invalid status values and invalid cross-field combinations, rejection of invalid transitions including terminal re-entry (`COMPLETED`/`FAILED -> RUNNING`), defensive copying of nested lists (`columns`, `suggested_analyses`, `limitations`) against caller and post-return mutation, rejection of `model_construct` / extra-attribute / mutated-list bypasses, invalid caller inputs rejected without CrewAI import, and post-`kickoff()` rejection of non-terminal, `FAILED`, corrupt, or mismatched terminal states.
  - *Real CrewAI Flow execution, sanitization, & event-bus privacy*: Runs real `DatasetAssessmentSmokeFlow` (`Flow[DatasetAssessmentFlowState]`) in isolated subprocesses with injected offline `BaseLLM` test doubles and mocked native `GeminiCompletion` SDK errors under Windows-safe loopback-permitting socket/DNS guards: verifies exact `start_assessment -> execute_assessment -> finalize_assessment` execution order, atomic `Flow._state` replacement with consistent workflow `id` across all steps, reuse of `run_dataset_assessment()`, `1` LLM call per valid deterministic Flow invocation, independent repeated runs, real unmocked CrewAI Flow + Crew event-bus lifecycle (`FlowCreatedEvent`, `FlowStartedEvent`, `MethodExecutionStartedEvent`, `MethodExecutionFinishedEvent`, `FlowFinishedEvent`, `FlowFailedEvent`), `flow.memory is None`, `flow.tracing is False`, `CREWAI_DISABLE_VERSION_CHECK=true` (including pre-init conflict and post-init drift enforcement in `test_llm_runtime.py`), zero `pypi.org` or external network attempts, zero `flow_states.db` / `.checkpoints` / `version_cache.json` files, strict allowlisted failure sanitization (stripping untrusted messages/codes/details even on DataSense exception subclasses), refusal to force corrupt active states into `FAILED` by bypassing validation, sanitized failure transitions across authentication, timeout, rate-limit, provider, malformed-output, corrupt-assessment, unexpected-execution, invalid-initial-state, and invalid-terminal-state scenarios, zero execution of `finalize_assessment` after failure, and lazy import isolation for both `datasense.orchestration` and `datasense.orchestration.smoke_flow`.
  - *Phase 2.3.5 end-to-end chain integration (`test_smoke_flow_end_to_end_real_crew_factory_and_native_gemini_with_mock_sdk`)*: Exercises the complete unmocked orchestration stack (`run_dataset_assessment_flow` -> real `DatasetAssessmentSmokeFlow` -> real `run_dataset_assessment` -> real `Agent`/`Task`/`Crew` -> real `build_crewai_llm` -> real native `GeminiCompletion`) mocking **only** the external `google.genai.Client` constructor, verifying forwarded `api_key`, `HttpOptions(timeout=15000, retry_options=HttpRetryOptions(attempts=1))`, `model`, `temperature`, `max_output_tokens`, `response_mime_type`, `response_json_schema`, `1` SDK call on success, consistent workflow `id`, `COMPLETED` terminal snapshot, and `503 ServerError` sanitized failure propagation with zero downstream `finalize_assessment` execution and zero external network attempts.
- **Deprecation-warning investigation (Phase 2.3.5):**
  - *Root cause:* All `13` `DeprecationWarning`s observed during the developer's Phase 2.3.3 live smoke run (`function_calling_llm` ×7, `allow_code_execution` ×3, `reasoning` ×1, `multimodal` ×2) were reproduced identically offline against `crewai==1.15.45` + `pydantic==2.12.5` for both `run_dataset_assessment()` and `run_dataset_assessment_flow()`. Every warning originates inside CrewAI's own internal reads of its deprecated Pydantic fields (`crewai/agent/core.py:461,469,480,1403`, `crewai/crew.py:665,1694,1701,1702`, `crewai/crews/utils.py:87,372`).
  - *Why offline pytest reports `0` warnings while live smoke reported `13`:* `backend/pyproject.toml` configures **no** warning suppression (`filterwarnings` is absent). `test_orchestration_live_smoke.py` runs in-process inside pytest (where pytest captures `DeprecationWarning`), whereas offline `test_orchestration_smoke_crew.py` and `test_orchestration_smoke_flow.py` execute real Crew/Flow code inside isolated child subprocesses (`python -c ...`, where Python ignores `DeprecationWarning` for third-party modules by default and `subprocess.run(capture_output=True)` captures child stderr). No warnings are suppressed.
- **Opt-in live Gemini smoke test (`test_orchestration_live_smoke.py`, marked `@pytest.mark.live_llm`):**
  - Skipped unconditionally during normal `pytest` execution without reading credentials or initiating network requests.
  - Requires explicit opt-in (`DATASENSE_RUN_LIVE_LLM_TESTS=true`) and explicit `LLM_API_KEY` in process environment, caps output tokens (`<= 512`), uses synthetic non-sensitive metadata (`synthetic_retail_smoke`), initializes CrewAI privacy/temp storage, and performs no additional application retries.
  - **Windows PowerShell credential-input caveat and safe clipboard workaround:** Masked interactive PowerShell input can alter or truncate pasted API keys, causing HTTP `401`/`400` authentication failures. Instead of typing/pasting into a masked prompt or storing keys in shell history, copy the key to the clipboard, load it directly into the temporary process environment with `(Get-Clipboard -Raw).Trim()`, run the opt-in test, and immediately clear the temporary environment variables (`LLM_API_KEY`, `DATASENSE_RUN_LIVE_LLM_TESTS`, and `LLM_MODEL`) and overwrite the active clipboard with `Set-Clipboard -Value " "` (do **not** use `Set-Clipboard -Value ""`, which fails in Windows PowerShell with `ArgumentNullException`). Note that replacing active clipboard contents does **not** clear Windows clipboard history (`Win+V`); remove any retained credential entry from clipboard history manually.
    ```powershell
    $env:DATASENSE_RUN_LIVE_LLM_TESTS = "true"
    $env:LLM_API_KEY = (Get-Clipboard -Raw).Trim()
    # Optional: $env:LLM_MODEL = "gemini-3.5-flash-lite"
    Set-Location backend
    try {
        .\.venv\Scripts\python.exe -m pytest tests/test_orchestration_live_smoke.py -v -rs
    } finally {
        Remove-Item Env:\LLM_API_KEY, Env:\DATASENSE_RUN_LIVE_LLM_TESTS, Env:\LLM_MODEL -ErrorAction SilentlyContinue
        Set-Clipboard -Value " "
        Set-Location ..
    }
    ```
- **Developer-reported live smoke verification (Phase 2.3.3):**
  - Manually executed by the developer on Windows (`Python 3.12.10`) using `gemini-3.5-flash-lite` on the Google Gemini Developer API free tier with synthetic dataset metadata only: `test_live_gemini_dataset_assessment_smoke` — **`1 passed, 0 failed` in `9.39s`**.
  - Emitted **`13` CrewAI deprecation warnings**; investigated in Phase 2.3.5 and confirmed to originate inside upstream CrewAI `1.15.45` internals without unsafe DataSense calls (not suppressed; documented as an accepted compatibility limitation until a future CrewAI upgrade).
  - Initial HTTP `401` and `400` failures occurred under masked PowerShell input and were resolved via the clipboard-to-environment workaround above with zero application code or dependency changes.
  - Normal `pytest` execution continues to skip the live test by default.
- **Phase 2.4 analytical tool testing status & plan (`docs/ANALYTICAL_TOOL_DESIGN.md`):**
  - *Implemented framework-independent core tests (`2.4.2`, `51` passing offline tests across `test_tools_config_and_schemas.py`, `test_tools_execution_and_budgets.py`, `test_tools_evidence_and_serialization.py`, and `test_tools_errors_and_isolation.py`, bringing total offline count to `407` passed, `1` skipped):* Verifies `ToolExecutionConfig`/`PerToolLimits` validation and sanitized `from_mapping()`, strict narrow schemas (unknown keys, bool/str coercion, `NaN`/`Inf`, operator/value pairs, `model_construct` bypasses, mutated nested lists, defensive copies, temporal/scalar preservation, canonical duplicate keys including `-0.0` and distinct ISO string vs. Python temporal keys), all five predefined analytical operations against direct engine ground truth, borrowed-session ownership, released-context rejection (`CONTEXT_RELEASED`), concurrent release vs. execution serialization, single-context-per-session binding, rejection of unknown tools and deferred `execute_validated_sql`, total/per-tool/duplicate/cooperative-`time.monotonic()` budgets (with failed admitted attempts consuming budget and bounded audit log), deterministic `threading.Barrier` concurrency atomicity (core synchronization only, distinct from Phase `2.4.3` real CrewAI worker-thread gate), internal-only evidence retention (no public `retain_evidence()`), recursive anti-bypass verification of `EvidenceRecord` and nested models, defensive-snapshot evidence store isolation, cross-dataset and duplicate `evidence_id` rejection, record-count and cumulative-byte limits with zero dangling `evidence_id`s, lossless `exact_int_string` / `decimal_string` / `iso_date` / `null` serialization, ordinary string clipping, multibyte UTF-8 & JSON-escape byte checks, engine vs. preview truncation, precision-sensitive row omission, mandatory metadata overflow (`PAYLOAD_BUDGET_EXCEEDED`), bounded `512`-byte error envelopes, secret-sentinel zero-leakage error sanitization, `KeyboardInterrupt`/`SystemExit` propagation with `interrupted_admitted_attempts` conservation across all post-admission failure modes, and fresh-subprocess import isolation (`crewai`/`crewai_core` absent, zero storage artifacts, zero network attempts).
  - *Implemented Phase `2.4.3` CrewAI adapter & offline native-Gemini integration tests (`9` passing offline tests across `test_tools_adapters.py` [`5`] and `test_tools_crewai_native_integration.py` [`4`], bringing total offline count to `416` passed, `1` skipped):*
    - `test_tools_adapters.py`: Verifies safe/bounded tool descriptions (no SQL/Python/filesystem/network/causation overclaims), zero eager `crewai`/`crewai_core` import when importing `datasense.tools`/`analytical_tools` or rejecting invalid/released/closed contexts or non-Gemini LLMs, exact five tool names/classes/shared `PrivateAttr` context with zero schema/JSON/description leakage, execution of all five operations through `adapter.run(**kwargs)`, state preservation across adapter recreation, strict rejection + zero secret leakage for empty-schema extra keys, nested extra keys, `bool`/`str` coercion, `NaN`, positional arguments, bypass-constructed models, unexpected attributes, mutated nested inputs, and synthetic `RuntimeError(SECRET)`, fail-closed ReAct blocking on `CrewStructuredTool.invoke()` (`NATIVE_TOOL_CALLING_REQUIRED`), untouched `KeyboardInterrupt` propagation with counter conservation, strict boolean `validate_native_tool_calling_llm` capability validation (rejecting truthy non-booleans like `1`/`"false"`), distinct `validate_native_gemini_llm` provider-identity enforcement (rejecting LiteLLM, Vertex AI, and non-`GeminiCompletion` `BaseLLM`s), monotonic `_sync_usage_count()` under interleaved concurrency, tamper/recreation resistance of consumed per-tool budgets, concurrent `ThreadPoolExecutor(max_workers=2)` worker-thread serialization (`max_in_flight == 1`, two distinct worker threads off main thread on real `AnalyticalSession`), and `SESSION_CLOSED` after caller closes session.
    - `test_tools_crewai_native_integration.py`: Exercises real CrewAI `Agent`, `Task`, `Crew`, native `GeminiCompletion` (validated via both `validate_native_gemini_llm` and `validate_native_tool_calling_llm`), five adapters, `AnalyticalToolContext`, and `AnalyticalSession` in isolated child subprocesses (mocking **only** external `google.genai.Client`, isolating temp `CREWAI_STORAGE_DIR` and `LOCALAPPDATA`, with Windows loopback-permitting socket/DNS guards): covers Scenarios A–C (`count_rows`, multi-turn `inspect_schema` -> `grouped_aggregation` -> `output_pydantic`, 2-tool `filtered_descriptive_stats` + `pearson_correlation` batch kept on one `asyncio.to_thread` worker thread off main thread, measured SDK call counts `2`/`4`/`2`), Scenarios D–E (unknown `execute_validated_sql`, secret-bearing invalid/nested/context-override args with zero leakage in `ToolFailure.message`/details or `Part(function_response)`, prompt-injection headers/cells preserving 5-tool allowlist and `UNTRUSTED_DATA_NOTICE`, non-native ReAct LLM blocked with `0` admitted executions, duplicate calls defeating `cache=True` via `_disable_tool_cache`, failed admitted `UNSUPPORTED_OPERATION` consuming budget, total budget exhaustion, provider `503 ServerError`, and `CONTEXT_RELEASED` preserving retained evidence), Scenario F (multi-turn `>8 KiB` bounded payloads `<=16 KiB` under `use_better_compaction=False`, zero `DeferredToolResultReader` injection, zero disk spilling, `respect_context_window=True` async `GeminiCompletion.acall` context-overflow recovery, `Telemetry().ready is False`, `is_tracing_enabled() is False`, `CREWAI_DISABLE_VERSION_CHECK == "true"`, `net_attempts == []`), and focused boundary regressions (real mid-run `_downgrade_to_text_tool_calling()` blocking unknown extra args with `0` admitted post-downgrade calls and `NATIVE_TOOL_CALLING_REQUIRED`; repeated context-length overflow confirming `tool_names == []` on async summaries, in-place replacement of original JSON tool responses with lossy summary prose, unchanged authoritative evidence store, and `max_iter`-only loop termination; and framework pre-entry `max_usage_count` `USAGE_LIMIT` rejection vs. deterministic admission accounting).
  - *Remaining Phase `2.4.4`–`2.4.5` integration tests (planned):* Validated SQL tool adapter (`execute_validated_sql` with all `15` `SQLValidationErrorCode`s and adversarial SQL fixtures) and bounded Flow + analytical Agent harness (enforcing `validate_native_gemini_llm` + `validate_native_tool_calling_llm`, allowlisted extraction of sanitized failure fields from `TaskOutput.tool_failures`, and dedicated orchestration-level repeated-overflow / provider-call bounds).
  - *Unverified live schema risk:* Local `google.genai.types.FunctionDeclaration` validation does not prove live Google Gemini Developer API server-side acceptance of nested function schemas; live acceptance remains unverified and no live test is authorized now.
- **Event bus unit-test scope & remaining Phase 2.4+ testing guardrails:**
  - `test_llm_factory.py` retains synchronous `crewai_event_bus.emit` capture strictly for SDK option-forwarding unit tests; full unmocked event-bus verification runs in `test_orchestration_smoke_crew.py` and `test_orchestration_smoke_flow.py` with Windows loopback permitted and must be carried into future production Flow tests.
  - Upcoming Phase 2.4 analytical tools and Phase 3 production orchestration milestones MUST continue requiring explicit `tracing=False`, `_skip_auto_memory = True` (unless approved memory is explicitly configured), `CREWAI_DISABLE_VERSION_CHECK=true`, synthetic credentials with zero external network access in ordinary tests, structured-output validation, and `TD-008` process-level isolation in Phase 4.
- **Offline test guards vs. security:** Test socket/DNS guards verify accidental network isolation during unit/integration tests only and are **not** a production network egress or security boundary. Similarly, frozen outer Pydantic models and defensive snapshots prevent cross-boundary mutation without making nested Python lists deeply immutable, and atomic Flow state replacement does not make a single Flow instance thread-safe for concurrent sharing.
- **Important caveats**: Test counts are **not** measured line/branch code coverage (coverage instrumentation has not yet been collected). Passing offline tests and the developer's minimal live smoke test verifies only the covered contracts and minimal structured-output connectivity; it does **not** establish production readiness, analytical accuracy, complete security, or arbitrary-precision numerical accuracy (process-level isolation remains deferred to Phase 4 under `TD-008`, private CrewAI interface dependencies are tracked under `TD-010`, and benchmark evaluation is scheduled for Phase 5).

### Agent/Flow tests
- Planner cannot reference nonexistent columns.
- Analyst only invokes approved tools.
- Verifier rejects unsupported findings.
- Reporter does not introduce new metrics.
- Retry budget and execution budget are enforced.
- Provider timeouts and malformed outputs fail safely.

### Security tests
- Oversized file and malformed CSV.
- Path traversal filenames.
- Prompt injection text inside cells/headers.
- SQL writes, multiple statements, external file access, extension loading.
- Cross-user dataset access.
- Sensitive data leakage in logs/errors.

## 2. Benchmark
Create a synthetic retail dataset with deterministic ground truth:
- 10,000 rows.
- Transaction date, product, region, quantity, unit price, revenue, customer ID.
- Four quarters and multiple regions/categories.
- Controlled missing values, duplicate rows, and injected anomalies.
- Fixed random seed and documented generation script.

Create benchmark questions with expected answers and tolerances:
- Total revenue over a period.
- Highest-revenue region.
- Quarter-over-quarter change.
- Missing-value percentage.
- Product/category contribution.
- Average order value by region.
- Identify injected anomalies.

## 3. Metrics
- Numerical correctness: compare computed values with ground truth using metric-specific tolerances.
- Task completion: proportion of questions answered with required evidence.
- Evidence support: proportion of factual claims linked to correct evidence.
- Plan validity: required columns and supported operations only.
- SQL safety: all malicious/forbidden test cases rejected.
- Latency: median and p95 wall-clock time.
- Cost: estimated provider cost per completed question.
- Reliability: completed/failed/timeout rates.

## 4. Baselines
Compare:
A. Deterministic tools + one LLM planner/reporter.
B. CrewAI multi-agent workflow.
C. Deterministic pipeline with templated report (where applicable).

This helps determine whether multi-agent orchestration improves quality enough to justify extra latency and cost.

## 5. Initial targets (hypotheses, not claims)
- 100% pass rate on SQL policy/security test suite.
- >=95% numerical correctness on supported deterministic benchmark questions.
- >=90% evidence support.
- >=85% task completion on supported questions.
- No unbounded retries or unhandled test-suite failures.

Report actual results, sample size, model version, dataset version, and evaluation date. Never present targets as achieved results.
