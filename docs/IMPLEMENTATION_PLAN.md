# Implementation Plan

Build in vertical slices. Do not generate the entire application in one coding-agent prompt.

> **Roadmap governance**: The 7-phase sequence below (Phase 0 through Phase 6) is authoritative. Do not reorder phases or introduce new frameworks without explicit approval and a documented technical justification. Intentionally deferred engineering improvements are tracked in `docs/TECHNICAL_DEBT.md`.

---

## Phase 0 — Project foundations *(Completed)*
- Create repository and `README.md`.
- Add `.gitignore` and `.env.example`.
- Create backend package (`backend/src/datasense/`) and test structure (`backend/tests/`).
- Pin Python (`3.12`) and dependency versions (`requirements.txt`, `requirements-dev.txt`).
- Add formatter/linter (`ruff`) and `pytest` via `backend/pyproject.toml`.
- Add Docker Compose for PostgreSQL only when needed (deferred to Phase 4).
- **Exit**: Clean install, test/lint commands pass, no secrets tracked. *(Met)*

---

## Phase 1 — Deterministic CSV profiling *(Completed, including Phase 1.1 hardening)*
- Define strict JSON-serializable Pydantic schemas for `DatasetProfile`, `ColumnProfile`, `NumericStatistics`, `CategoricalStatistics`, `DateStatistics`, `MissingValuePolicy`, and `DataQualityWarning` with cross-field invariants.
- Implement bounded CSV loading (`load_csv`) with file-size, row, column, encoding, blank-record, and malformed-CSV checks plus source-name sanitization.
- Implement conservative type inference, exact Python `int` precision handling (`±2^53` / int64 safeguards), scaled float aggregation, semantic vs. raw distinct counts, conservative date/timezone handling, and conservative empty/whitespace missing-value defaults.
- Write synthetic fixtures and deterministic unit/regression tests (`44` tests passing under `pytest`, clean `ruff` and `pip check`).
- **Deferred technical debt**: Recorded in `docs/TECHNICAL_DEBT.md` (TD-001 through TD-006: streaming ingestion, per-column profiling memory overhead, DuckDB-backed profiling for large files, advanced identifier heuristics, delimiter/locale options, and shared profiling-to-DuckDB dataset handoff).
- **Exit**: Standalone deterministic profiler with stable JSON output and explicit error handling, independent of FastAPI, CrewAI, LLMs, and PostgreSQL. *(Met)*

---

## Phase 2 — CrewAI and analytical tools *(In Progress — Next: Phase 2.4)*

### Phase 2.1 — Analytical execution engine *(Completed, including audit remediation)*
- Integrated DuckDB (`duckdb==2.0.1`) in an isolated, per-dataset in-memory `AnalyticalSession` (`backend/src/datasense/analytics/`).
- Added internal single-pass `load_and_profile_csv` returning a deeply immutable `ProfiledDataset` snapshot (`dataset_fingerprint` + `profile_integrity_hash`), preserving backward compatibility of `profile_csv` and resolving `TD-006`.
- Implemented controlled typed DuckDB materialization (`materializer.py`) without calling DuckDB `read_csv`: explicit SQL types (`BIGINT`, `HUGEINT`, `DOUBLE`, `BOOLEAN`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `VARCHAR`), explicit `VARCHAR` fallbacks for partial dates, sub-microsecond timestamps, and `> 128`-bit integers, case-insensitive column-name collision rejection, and pre/post-insert row and `NULL` parity verification.
- Applied and verified engine-level security and resource controls before data insertion (`enable_external_access=false`, `python_enable_replacements=false`, extension loading/installation disabled, `memory_limit`, `threads`, `max_temp_directory_size`, `lock_configuration=true`), plus cooperative `connection.interrupt()` timeouts and result row, column, and serialized-row byte limits.
- Implemented trusted deterministic operations (`inspect_schema`, `count_rows`, `grouped_aggregation`, `filtered_descriptive_stats`, `pearson_correlation`) with strict `FilterSpec` column-type validation, case-insensitive output-alias collision rejection, and conservative column-level `±2^53` precision safeguards.
- Implemented strict JSON-safe `EvidenceRecord`, `QueryResult`, `TypedParameter`, and `datasense.query.v2` fingerprinting, with uniform column-level `exact_int_string` serialization outside JavaScript's safe integer range `±(2^53 - 1)`.
- **Verification**: `77` passing tests (`pytest -v`), clean `ruff check .`, clean `ruff format --check .`, and clean `pip check`.
- **Exit**: Validated CSV datasets load into DuckDB with profile-consistent types and produce deterministic, evidence-backed results on test fixtures. *(Met)*

### Phase 2.2 — SQL safety and validation *(Completed, including audit remediation — local verification and Git merge pending)*
- Integrated SQLGlot (`sqlglot==30.35.0`, DuckDB dialect) in a dedicated `backend/src/datasense/validation/` package (`config.py`, `exceptions.py`, `models.py`, `policy.py`, `validator.py`, `__init__.py`), preserving an acyclic `profiling -> analytics -> validation` dependency direction.
- Implemented fail-closed, positive AST node-class (`ALLOWED_AST_NODE_TYPES`) and per-node argument (`ALLOWED_NODE_ARG_KEYS`) allowlists enforcing single read-only `SELECT` queries over the active registered dataset, bounded complexity/length/`LIMIT` controls, explicit wildcard expansion, paren-normalized duplicate projection detection, strict operand/temporal typing, and 15 stable `SQLValidationErrorCode` values with non-leaking generic error messages.
- Preserved and hardened Phase 2.1 numerical precision safeguards with bounded compile-time literal folding, conservative derived-integer (`+`, `-`, `*`, `SUM(INT)`) `±2^53` restrictions, corrected `FLOOR`/`CEIL` DuckDB return-type handling, and float64 statistical cancellation notes on `STDDEV`/`STDDEV_SAMP`.
- Implemented comment-free canonical DuckDB SQL generation (`comments=False`), single-pass non-recursive canonical round-trip validation, and narrow controlled execution (`execute_validated_sql(session, sql)`) bound to a defensive deep copy of `session.schema` with no bypass flag or forged `ValidatedQuery` path.
- Pinned and verified DuckDB session `TimeZone = 'UTC'` before configuration locking (`ExecutionPolicyMetadata.timezone`), added `ValidationMetadata` (including `explicit_limit`) and `datasense.query.v3` fingerprinting, and mitigated `TD-007` via incremental bounded cursor fetching (`_FETCH_BATCH_SIZE = 64`) with running lower-bound byte checks and post-normalization exact byte enforcement.
- **Audit & remediation**: An independent read-only audit confirmed 0 Critical, 2 High, 4 Medium, and 2 Low findings (no blocking architectural issues); all 8 findings were remediated and verified with regression tests.
- **Reported verification**: `255` passing tests (`77` pre-Phase 2.2 + `133` initial Phase 2.2 + `45` remediation regression tests), clean `ruff check .`, clean `ruff format --check .`, and clean `pip check`. Local verification and Git merge from `feature/sql-validation` remain pending.
- **Exit**: Restrictive SQL validation, canonical round-trip checks, adversarial security/precision suites, and mitigated result-memory controls pass; validated execution remains restricted to controlled internal development use until Phase 4 process isolation (`TD-008`). *(Met, pending local verification and merge)*

### Phase 2.3 — CrewAI and Gemini integration *(Completed — merged into `main` via PR #3 at `653034c`; Next: Phase 2.4)*
- **Free-tier-first development constraint:** All Phase 2.3+ work follows a free-tier-first policy: offline deterministic testing by default, explicit developer authorization before any live LLM call, bounded output token usage, synthetic non-sensitive inputs only, and no requirement to enable paid billing.
- **2.3.1 & 2.3.1b (Completed):** Verified `crewai[google-genai]==1.15.45` (`google-genai==1.65.0`, native provider without LiteLLM) with `pydantic==2.12.5` / `pydantic_core==2.41.5` in an isolated Python 3.12.10 Windows environment (`0` OSV advisories across all 133 candidate packages; `255` existing tests passing). Identified silently ignored `max_tokens` / top-level `timeout` / `max_retries` on `GeminiCompletion` and verified `client_params={"http_options": HttpOptions(timeout=ms, retry_options=HttpRetryOptions(attempts=1))}` forwarding.
- **2.3.2 (Completed, committed at `49a9bad`):**
  - Introduced `backend/requirements.in` (including direct `python-dotenv==1.2.4`) and `backend/requirements-dev.in` with reproducible Windows + Python 3.12.10 lockfiles (`backend/requirements.txt`, `backend/requirements-dev.txt`, preserving `; sys_platform == "win32"` markers; Linux deployment not yet verified), harmonized lockfile regeneration and Git-based rollback (`b053db1`) documentation in `README.md`, and verified clean-room runtime-only and dev installations in fresh temporary virtual environments.
  - Adopted `crewai[google-genai]==1.15.45`, `google-genai==1.65.0`, `pydantic==2.12.5`, `pydantic_core==2.41.5` in `backend/.venv` (retaining `pip==26.3`, `duckdb==2.0.1`, `pandas==3.1.1`, `sqlglot==30.35.0`, and all 255 pre-existing tests passing).
  - Implemented and hardened `backend/src/datasense/llm/` (`config.py`, `exceptions.py`, `runtime.py`, `factory.py`, `__init__.py`): frozen `LLMConfig` with sanitized `from_env()` / `from_mapping()` boundaries and clean `__cause__`/`__context__` error hygiene, idempotent pre-import CrewAI privacy/storage/`PYTHON_DOTENV_DISABLED=1` initialization with deterministic project-derived default path, boundary drift checks, and lightweight write probes, native Gemini factory (`build_crewai_llm`), upstream provider secret-exposure documentation, and bounded offline unit/subprocess tests (`306` passing tests).
- **2.3.3 (Completed, committed at `20c0d35`):**
  - Implemented minimal CrewAI integration smoke package `backend/src/datasense/orchestration/` (`models.py`, `exceptions.py`, `smoke_crew.py`, `__init__.py`) with zero eager CrewAI imports: strict frozen `DatasetDescription` and `DatasetAssessment` models, single `Dataset Assessment Specialist` agent (`tools=[]`, `allow_delegation=False`, `allow_code_execution=False`, `max_iter=3`, `max_retry_limit=0`), single task (`output_pydantic=DatasetAssessment`, `guardrail_max_retries=0`, untrusted JSON metadata block), sequential crew (`tracing=False`, `memory=False`, `cache=False`, `share_crew=False`, `planning=False`), reusable `run_dataset_assessment(...)` interface with `BaseLLM` injection, independent output revalidation, and sanitized provider/execution error mapping.
  - Added offline unit/integration tests (`test_orchestration_models.py`, `test_orchestration_smoke_crew.py`) covering real unmocked CrewAI event-bus lifecycle, measured LLM/SDK call counts, and provider error boundaries (`334` passing offline tests, `1` skipped live test), plus an opt-in live Gemini smoke test (`test_orchestration_live_smoke.py`, skipped by default unless `DATASENSE_RUN_LIVE_LLM_TESTS=true`).
  - **Developer-reported live smoke verification:** The developer manually executed `test_live_gemini_dataset_assessment_smoke` on Windows (`Python 3.12.10`) using `gemini-3.5-flash-lite` on the Google Gemini Developer API free tier with synthetic dataset metadata only: **`1 passed, 0 failed` in `9.39s`**, emitting `13` CrewAI deprecation warnings (not suppressed; tracked for Phase 2.3.5). Initial HTTP `401`/`400` authentication failures were caused by masked PowerShell credential entry and resolved without code or dependency changes via temporary clipboard-to-environment loading (documented in `docs/TESTING_AND_EVALUATION.md`). Passing this smoke test confirms minimal structured-output connectivity only and does not establish production readiness or analytical accuracy.
- **2.3.4 (Completed, committed at `77e650a`):**
  - Implemented minimal CrewAI Flow smoke slice `backend/src/datasense/orchestration/smoke_flow.py` with structured Pydantic state (`FlowExecutionStatus`, `FlowFailureInfo`, `DatasetAssessmentFlowState` in `models.py`), `OrchestrationStateError` (`exceptions.py`), and public `run_dataset_assessment_flow(...)` entry point reusing Phase 2.3.3 `run_dataset_assessment()` without duplicating Agent, Task, or Crew definitions.
  - Enforced atomic multi-field state transitions (`PENDING -> RUNNING -> COMPLETED | FAILED`, rejecting terminal re-entry and invalid transitions; atomic per-step replacement on a fresh Flow instance, not thread-safe concurrent sharing), defensive copying and independent revalidation of nested mutable lists (`columns`, `suggested_analyses`, `limitations`) across Flow boundaries (distinct from deep container immutability), strict allowlisted failure sanitization (`_sanitize_controlled_error()`), non-secret `PrivateAttr` isolation for LLM dependencies, post-`kickoff()` terminal-state verification, and refusal to force corrupt/invalid states into `FAILED` by bypassing validation.
  - Hardened `initialize_crewai_runtime()` and `.env.example` with enforced `CREWAI_DISABLE_VERSION_CHECK=true` (pre-init conflict and post-init drift detection, preventing CrewAI `Flow`'s `ConsoleFormatter` PyPI network request and user-cache write) and set `_skip_auto_memory = True` on the Flow subclass (preventing auto-created LanceDB `Memory` and background `memory-save` threads; private CrewAI interface dependencies tracked in `docs/TECHNICAL_DEBT.md` `TD-010`), while preserving lazy import hygiene and explicit `tracing=False`.
  - Added offline unit and real-Flow integration tests (`backend/tests/test_orchestration_smoke_flow.py` and `test_llm_runtime.py`); verified at `355` passing offline tests, `1` skipped live test, and clean Ruff / `pip check` / `git diff --check`.
- **2.3.5 (Completed, committed at `a6a79eb` and merged at `653034c`):**
  - Investigated all `13` CrewAI `1.15.45` deprecation warnings (`function_calling_llm` ×7, `allow_code_execution` ×3, `reasoning` ×1, `multimodal` ×2) via source inspection and offline warning-capture probes: confirmed all `13` originate from CrewAI's internal reads of its own Pydantic `Field(..., deprecated=...)` attributes (`crewai/agent/core.py:461,469,480,1403`, `crewai/crew.py:665,1694,1701,1702`, `crewai/crews/utils.py:87,372`) rather than unsafe DataSense calls; retained explicit safety controls without suppressing warnings and recorded the upstream limitation.
  - Added `test_smoke_flow_end_to_end_real_crew_factory_and_native_gemini_with_mock_sdk` verifying the complete unmocked chain (`run_dataset_assessment_flow` -> real `Flow` -> real `Crew` -> real `build_crewai_llm` -> real native `GeminiCompletion` -> mocked external `google.genai.Client` only) across both success and `503` provider failure paths.
  - Verified lockfile parity (`129` runtime + `4` dev pins matching `backend/.venv`), privacy/storage controls, `TD-010` compatibility safeguards, Phase 2.4 package boundaries, and `356` passing offline tests (`1` skipped opt-in live test, `0` warnings, clean Ruff / `pip check` / `git diff --check`).
- **Exit**: Minimal CrewAI + Gemini call (both sequential Crew and Flow-orchestrated structured state) runs reproducibly with validated structured output under deterministic offline tests and developer-reported free-tier live smoke verification (`gemini-3.5-flash-lite`). *(Met — merged into `main` via PR #3 at `653034c`; does not establish production readiness, analytical accuracy, or public deployment security)*

### Phase 2.4 — Agent analytical tools *(In Progress — 2.4.1 & 2.4.2 committed, 2.4.3 completed pending review/commit; Next: 2.4.4)*
- **2.4.1 — Architecture and compatibility *(Completed, committed at `0d14792`)*:**
  - Audited implemented analytical and SQL validation interfaces (`datasense.analytics`, `datasense.validation`), verified baseline lockfiles and `356` passing offline tests (`1` skipped live test, `0` warnings) on `feature/agent-analytical-tools` (`653034c`).
  - Executed isolated offline CrewAI `1.15.45` + native `GeminiCompletion` compatibility probes (Probes A–E) verifying `BaseTool` validation, `PrivateAttr` session isolation, native `FunctionDeclaration` tool loops and two-phase `output_pydantic` handling, ReAct extra-key stripping vs. native strict validation, raw exception leakage vs. sanitized `ToolFailure`, `evidence_id`-varying repeated-call bypass, multi-tool batch threading (`ThreadPoolExecutor` when `max_usage_count is None`), `use_better_compaction` overflow behavior, and privacy/storage isolation (`0` external network attempts; observed `LOCALAPPDATA/crewai/credentials/secret.key`).
  - Documented the framework-independent tool architecture, native-path requirement, session ownership/locking and cross-thread verification requirements, atomic budget and canonical duplicate counters, bounded defensive-snapshot evidence store and deterministic serializer invariants, compaction/allowlist verification requirements, storage isolation rules, and offline testing plan in `docs/ANALYTICAL_TOOL_DESIGN.md` and aligned core docs (`docs/ARCHITECTURE.md`, `docs/AGENT_DESIGN.md`, `docs/TESTING_AND_EVALUATION.md`, `docs/TECHNICAL_DEBT.md`).
- **2.4.2 — Framework-independent deterministic tool core *(Completed, committed at `790393b`)*:**
  - Implemented `backend/src/datasense/tools/` (`__init__.py`, `config.py`, `schemas.py`, `context.py`, `serializer.py`, `exceptions.py`, `executors.py`) with zero `crewai` imports and zero SQL execution dispatch (`ExecuteValidatedSQLInput` schema-only).
  - Implemented `ToolExecutionConfig` / `PerToolLimits` (provisional defaults: `12` total admitted calls, `2` identical calls, `60.0s` cooperative `time.monotonic()` wall-clock budget, `50` preview rows, `256`-char ordinary string cell cap, `16,384`-byte UTF-8 LLM payload cap, `12` evidence records / `8 MiB` cumulative JSON byte cap, `64` bounded audit records), strict narrow input schemas with bypass-construction and nested-mutation rejection, single-context-per-session `AnalyticalToolContext` with non-reentrant `threading.Lock`, atomic budget + canonical duplicate reservation (failed admitted attempts consume budget), defensive-snapshot evidence store enforcing dataset identity and zero dangling `evidence_id`s, precision-preserving UTF-8 byte-bounded serializer aligned with authoritative `datasense.analytics.models` fields, and framework-neutral sanitized `ToolErrorCode`/`ToolErrorResult`/`ToolExecutionResult` mappings.
  - Added `51` deterministic offline tests (`test_tools_config_and_schemas.py`, `test_tools_execution_and_budgets.py`, `test_tools_evidence_and_serialization.py`, `test_tools_errors_and_isolation.py`), bringing total offline verification to `407` passing tests (`1` skipped live test, `0` warnings, clean Ruff / `pip check` / `git diff --check`).
- **2.4.3 — Five structured analytical CrewAI adapters and offline integration *(Completed, pending developer review and commit)*:**
  - Implemented lazy-imported CrewAI `BaseTool` adapters in `backend/src/datasense/tools/analytical_tools.py` (`InspectSchemaTool`, `CountRowsTool`, `GroupedAggregationTool`, `FilteredDescriptiveStatsTool`, `PearsonCorrelationTool`), public factory `build_analytical_tools(context, *, storage_dir=None)`, `get_analytical_tool_classes()`, `validate_native_tool_calling_llm()`, and safe defaults (`ANALYTICAL_AGENT_SAFE_DEFAULTS` with `use_better_compaction=False` / `cache=False`, `ANALYTICAL_CREW_SAFE_DEFAULTS`), preserving zero eager `crewai` import on `datasense.tools` and `datasense.tools.analytical_tools`.
  - Resolved Phase 2.4.1 integration gates offline against `crewai==1.15.45` and `google-genai==1.65.0` without modifying CrewAI source or monkeypatching: enforced native function calling and fail-closed ReAct blocking (`NATIVE_TOOL_CALLING_REQUIRED`), bypassed `BaseTool._validate_kwargs()` empty-schema skip and raw `ValidationError` leakage via `_AnalyticalBaseTool.run()`, verified real `AnalyticalSession` + DuckDB `2.0.1` execution on CrewAI `asyncio.to_thread` worker threads and concurrent `ThreadPoolExecutor` workers on Windows, verified supported `use_better_compaction=False` preventing disk spilling and `DeferredToolResultReader` injection plus async `respect_context_window=True` overflow summarization, documented private adapter hooks in `TD-010` and `ToolFailureRecord.tool_args` retention caveat, and verified Scenarios A–F end-to-end with mocked external `google.genai.Client` only and isolated `CREWAI_STORAGE_DIR`/`LOCALAPPDATA`.
  - Added `9` offline adapter and native-Gemini integration tests (`test_tools_adapters.py`, `test_tools_crewai_native_integration.py`) — including provider-identity (`validate_native_gemini_llm`) vs. strict boolean capability (`validate_native_tool_calling_llm`) checks, real mid-run `_downgrade_to_text_tool_calling()` blocking, monotonic concurrent `_sync_usage_count()` and tamper/recreation resistance, framework pre-entry `max_usage_count` rejection vs. deterministic admission, and repeated context-overflow summarization behavior — bringing total offline verification to `416` passing tests (`1` skipped live test, `0` warnings, clean Ruff / `pip check` / `git diff --check`). Live Gemini server-side function-schema acceptance remains unverified (no live test authorized).
- **2.4.4 — Validated SQL tool adapter *(Planned)*:** Implement the CrewAI `BaseTool` adapter for `execute_validated_sql` with strict `15`-code `SQLValidationError` sanitization and adversarial SQL, prompt-injection, truncation, and budget tests offline.
- **2.4.5 — Bounded integrated analytical harness and closure *(Planned)*:** Wire a bounded Flow + single analytical Agent/Crew harness over synthetic fixtures verifying end-to-end offline evidence lineage, deterministic ground truth, mandatory provider-identity + native-capability validation (`validate_native_gemini_llm` + `validate_native_tool_calling_llm`), allowlisted extraction of sanitized failure fields from `TaskOutput.tool_failures` (excluding raw `tool_args` / `details`), dedicated orchestration-level context-overflow / provider-call bounds, isolated `CREWAI_STORAGE_DIR`/`LOCALAPPDATA`, and Phase 2.4 closure (live Gemini function-schema verification remains unverified and requires explicit future developer authorization).
- **Exit**: Agent invokes approved tools to answer a bounded question with reproducible, verified evidence.

---

## Phase 3 — Multi-agent investigation workflow
- Implement typed CrewAI Flow state and lifecycle transitions (`RECEIVED -> ... -> COMPLETED` and terminal failure states per `docs/ARCHITECTURE.md`).
- Implement Investigation Planner, Data Analyst, Verification Analyst, and Report Generator roles per `docs/AGENT_DESIGN.md`.
- Add deterministic plan validation (columns and operations checked against dataset profile before execution).
- Enforce bounded retry/rework loops, tool-call budgets, wall-clock timeouts, and graceful failure on provider errors or malformed outputs.
- Persist/return ordered, redacted execution traces and evidence-linked reports.
- Mock LLM and tool dependencies in automated Flow tests.
- **Exit**: Natural-language question over a synthetic CSV produces a verified, evidence-linked structured report and execution trace locally.

---

## Phase 4 — FastAPI, PostgreSQL, React and application integration
- Add Docker Compose for local PostgreSQL (and Redis when asynchronous background jobs are introduced).
- Implement FastAPI service with `/api/v1` dataset upload, profiling, analysis, trace, deletion, and health endpoints per `docs/API_SPEC.md`.
- Implement private local storage adapter (outside public web root) and ownership abstraction, enforcing explicit path-disjointness (`is_relative_to`) between `CREWAI_STORAGE_DIR` and the actual configured dataset upload root.
- Implement PostgreSQL persistence and Alembic migrations per `docs/DATABASE_SCHEMA.md`.
- Implement process-level isolation for analytical execution (`TD-008` in `docs/TECHNICAL_DEBT.md`) using dedicated workers with OS-enforced memory, CPU, and wall-clock limits, hard timeout termination, and restricted privileges.
- Build React + TypeScript frontend: CSV upload, dataset explorer/profile view, analysis workspace, report/chart viewer, and execution trace display.
- Add asynchronous job handling and status polling once the synchronous vertical slice works.
- **Exit**: Complete browser-based user journey from CSV upload to verified report and trace backed by PostgreSQL, with successful process-level isolation and security verification (`TD-008`) required before enabling public or multi-tenant analytical execution.

---

## Phase 5 — Evaluation and reliability
- Build a deterministic synthetic retail benchmark dataset (10,000 rows, fixed seed, controlled missing values, duplicates, and injected anomalies) per `docs/TESTING_AND_EVALUATION.md`.
- Create benchmark question/expected-answer cases with metric-specific tolerances.
- Compare baselines (deterministic tools + single LLM vs. multi-agent CrewAI workflow vs. deterministic pipeline).
- Measure numerical correctness, task completion, evidence support, plan validity, SQL safety, latency, cost, and reliability.
- Expand adversarial CSV, prompt-injection, and SQL security test suites.
- **Exit**: Documented evaluation results, model/dataset versions, and known limitations.

---

## Phase 6 — Deployment and portfolio presentation
- Dockerise backend and frontend services and add CI checks (lint, format, tests).
- Deploy demo with private object storage, managed PostgreSQL, and environment/secret-manager credentials.
- Add architecture diagrams, screenshots, demo video, and reproducible local setup guide.
- **Exit**: Reproducible local run and public portfolio demo without exposed secrets.
