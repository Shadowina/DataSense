# Technical Debt Register

This document is the living technical debt register for DataSense. It records intentionally deferred engineering improvements identified during completed milestones and code audits.

## Classification Rules

To keep prioritization disciplined, this register distinguishes four categories:

1. **Genuine Technical Debt (tracked under Active Technical Debt Entries)**: Known engineering shortcuts or scalability/maintainability limitations that are intentionally deferred to keep early vertical slices small, testable, and aligned with the roadmap.
2. **Known Bugs**: Incorrect behavior, silent data corruption, security boundary flaws, or unhandled failures. Bugs are **not** deferred as technical debt; they are fixed before committing a milestone (as done in Phase 1.1, Phase 2.1, and Phase 2.2 audit remediation). *Currently open: none.*
3. **Documented Engine & MVP Policy Limitations (tracked separately below)**: Deliberate conservative policies or inherent embedded-engine boundaries (not bugs or shortcuts) that must be respected by downstream phases and user documentation.
4. **Intentional MVP Scope Limitations**: Features explicitly excluded from the first release by `docs/PROJECT_SPEC.md` and `README.md` (for example: Excel/PDF ingestion, multi-file joins, predictive model training, scheduled reports, arbitrary Python execution, multi-tenant enterprise administration). These are product scope decisions, not technical debt.

---

## Active Technical Debt Entries

### TD-001 — Full-buffer multi-representation CSV ingestion and in-memory batch insertion

- **Description**: `load_csv` materializes multiple full copies of the input payload in memory during validation and DataFrame creation, and Phase 2.1 DuckDB registration inserts rows in memory via batched Python tuples.
- **Current implementation and limitation**: In `backend/src/datasense/profiling/loader.py`, `_read_source` reads `raw_bytes` and decodes the full `text` string; `load_csv` wraps `text` in `io.StringIO`, collects parsed cells into `rows: list[list[str]]`, and constructs a Pandas `DataFrame` before releasing `text` and `rows`. In `backend/src/datasense/analytics/materializer.py`, `materialize_dataset_into_duckdb` converts columns into Python lists and inserts batches of 5,000 tuples via `executemany`. Although bounded by `max_file_size_bytes` (default 10 MiB) and `max_rows` (default 100,000), peak RAM significantly exceeds raw CSV size.
- **Reason for deferral**: The current design kept Phase 1.1 validation and Phase 2.1 PyArrow-free exact typed materialization simple, strict, and 100% deterministic.
- **Potential impact**: Elevated peak RAM usage and ingestion latency when approaching or raising the 10 MiB / 100,000-row ceiling, especially under concurrent uploads in Phase 4.
- **Priority**: Medium
- **Proposed improvement**: Stream bytes through a bounded byte-counting binary wrapper and `io.TextIOWrapper` directly into `csv.reader`, and evaluate columnar/bulk DuckDB loading once streaming ingestion is introduced.
- **Target milestone or conditions for revisiting**: Phase 4 (when multi-request API ingestion is introduced) or earlier if `max_file_size_bytes` / `max_rows` limits are raised above MVP defaults.
- **Status**: Open (Deferred from Phase 1.1; updated in Phase 2.1)

---

### TD-002 — Peak memory overhead during column-level Pandas profiling

- **Description**: Per-column profiling allocates multiple temporary Series copies (`non_null`, `stripped`, `stripped_lower`, regex masks, coerced numeric/date Series) and converts non-null cells via `.tolist()` for integer parsing and formula-prefix inspection.
- **Current implementation and limitation**: In `backend/src/datasense/profiling/profiler.py`, `_profile_column` operates eagerly on full-column Pandas Series and Python lists. For 100,000 rows × 100 columns, repeated temporary allocations increase latency and peak memory.
- **Reason for deferral**: Correctness and clarity (exact Python `int` parsing, scaled float aggregation, semantic vs. raw distinct counts, and safe formula scanning) were prioritized over micro-optimization in Phase 1/1.1.
- **Potential impact**: Higher profiling latency and memory spikes on wide or near-limit datasets.
- **Priority**: Low–Medium
- **Proposed improvement**: Vectorize formula-prefix checks, reuse stripped/lowercased Series where safe, and release per-column temporaries promptly; pair with DuckDB-backed profiling (TD-003) if dataset ceilings grow.
- **Target milestone or conditions for revisiting**: Phase 5 (Evaluation and reliability benchmarking) or if profiling latency exceeds acceptable bounds on the 10,000-row benchmark dataset.
- **Status**: Open (Deferred from Phase 1.1)

---

### TD-003 — Pandas-only profiling scalability (DuckDB-backed profiling for larger datasets)

- **Description**: Profiling remains implemented solely on an in-memory Pandas `DataFrame`, even though DuckDB (`duckdb==2.0.1`) is now integrated for Phase 2.1 analytics.
- **Current implementation and limitation**: `profile_csv` and `load_and_profile_csv` load the validated CSV into Pandas (`StringDtype`) and compute all profile statistics in Python/Pandas. This scales cleanly for MVP single-CSV sizes (≤ 10 MiB / ≤ 100,000 rows) but would not scale to hundreds of megabytes or millions of rows.
- **Reason for deferral**: Keeping Phase 1 profiling independent of DuckDB preserved clean module boundaries and guaranteed exact Phase 1.1 numerical precision contracts during Phase 2.1.
- **Potential impact**: Cannot support larger-than-RAM or multi-hundred-MB CSVs without revisiting the profiling backend.
- **Priority**: Low
- **Proposed improvement**: Evaluate offloading heavy profiling aggregations to DuckDB if dataset limits grow beyond MVP ceilings, while preserving Phase 1.1's exact precision and conservative inference guarantees.
- **Target milestone or conditions for revisiting**: Post-MVP or Phase 5 if larger dataset limits are required.
- **Status**: Open (Deferred from Phase 1.1; updated in Phase 2.1)

---

### TD-004 — Heuristic-only identifier inference

- **Description**: Identifier detection relies on column-name patterns, leading-zero numeric codes, and strictly monotonic pre-sorted integer sequences (≥ 20 rows, zero nulls).
- **Current implementation and limitation**: In `backend/src/datasense/profiling/profiler.py`, `_is_strong_identifier_name` matches a curated set of identifier names/prefixes/suffixes, and `_is_strictly_sequential_exact_ints` detects pre-sorted unit-step sequences. Shuffled sequential IDs (e.g., `1..25` out of order), sequences containing a missing value, domain-specific ID names not in the list (e.g., `ref`), and single-value string IDs (`raw_distinct_count < 2`) may not be flagged as identifiers.
- **Reason for deferral**: Simple, transparent rules are predictable, explainable, and avoid false positives on small synthetic measurement columns during Phase 1.
- **Potential impact**: Occasional non-standard ID columns may be profiled as `integer` or `categorical` without an `IDENTIFIER_LIKE_COLUMN` warning; downstream agents must still rely on column semantics and profile metadata.
- **Priority**: Low
- **Proposed improvement**: Add sorted-sequence detection (checking `sorted(unique_ints)` for contiguous unit steps), configurable identifier name patterns, and consistent single-value string-ID handling.
- **Target milestone or conditions for revisiting**: Phase 3 / Phase 5 (during agent evaluation on benchmark datasets if identifier misclassification causes analytical errors).
- **Status**: Open (Deferred from Phase 1.1)

---

### TD-005 — Single-delimiter (comma) and limited locale format support

- **Description**: Ingestion accepts standard RFC-4180 comma-delimited CSVs only, and type inference intentionally recognizes a conservative set of explicit ISO, named-month, and unambiguous slash date formats without stripping currency or thousands-separator formatting.
- **Current implementation and limitation**: `load_csv` hardcodes `delimiter=","` and Python's default `csv.field_size_limit()` (128 KiB). `_detect_date_series` does not parse dash-separated non-ISO dates (`DD-MM-YYYY`) or dot-separated European dates (`DD.MM.YYYY`), and formatted numeric strings (`$1,200.50`, `1,000`) remain `categorical`.
- **Reason for deferral**: Auto-sniffing delimiters and locale formats introduces silent misparsing risks that conflict with Phase 1's conservative deterministic design.
- **Potential impact**: European semicolon-delimited CSVs, tab-separated files, or currency-formatted numeric columns require pre-cleaning or remain typed as `categorical` until explicit configuration is supported.
- **Priority**: Low
- **Proposed improvement**: Add explicit optional `delimiter` configuration in `ProfilerConfig` (never silent guessing) and documentable opt-in date/number format extensions if user workflows require them.
- **Target milestone or conditions for revisiting**: Post-Phase 4 (after core end-to-end MVP workflow is proven).
- **Status**: Open (Deferred from Phase 1.1)

---

### TD-007 — Result-memory consumption before serialized byte-limit enforcement

- **Description**: Result rows and intermediate query state can still consume memory before Python-level `max_serialized_result_bytes` enforcement aborts collection.
- **Current implementation and limitation**: In Phase 2.2, `AnalyticalSession._execute_trusted_sql` replaced eager `fetchmany(effective_max_rows + 1)` with incremental bounded batch fetching (`_FETCH_BATCH_SIZE = 64`), applying a running UTF-8 lower-bound byte check (`_estimate_cell_min_serialized_bytes`) during collection and re-checking exact post-normalization `serialized_bytes` after uniform column-level `exact_int_string` encoding. SQLGlot function allowlisting also blocks string-amplification functions (e.g., `REPEAT`). However, **residual exposure remains**: (1) up to 64 rows in a single batch can be materialized by `cursor.fetchmany(64)` before Python inspects row 0, (2) a single oversized cell is allocated before byte checks can reject it, (3) DuckDB intermediate sort/hash/aggregation buffers and C++ allocations outside Python's allocator are bounded only by DuckDB's `memory_limit`, and (4) `max_serialized_result_bytes` bounds only the `QueryResult.rows` JSON payload, not the outer `EvidenceRecord`.
- **Reason for deferral**: Incremental batch fetching substantially reduces Python-side over-fetching without introducing streaming protocol complexity or an external worker architecture during Phase 2.2.
- **Potential impact**: Residual in-process memory spikes under adversarial or wide-cell queries; incremental fetching is **not** a complete process-memory bound.
- **Priority**: Medium (reduced from High after Phase 2.2 mitigation)
- **Proposed improvement**: Pair incremental fetching with OS-enforced process memory limits in an isolated worker (TD-008) and evaluate adaptive batch sizing / single-row fetch when wide text columns are projected.
- **Target milestone or conditions for revisiting**: Phase 4 (alongside process-level execution isolation in TD-008).
- **Status**: Mitigated (Phase 2.2 — not completely eliminated; residual exposure tracked for Phase 4)

---

### TD-008 — Process-level execution isolation and hard OS resource limits

- **Description**: Validated SQL, DuckDB analytical sessions, and untrusted CSV ingestion/profiling currently run in-process inside the Python application runtime, relying on SQLGlot AST validation, DuckDB configuration locking, DuckDB buffer `memory_limit` (which bounds only DuckDB's buffer manager, not total process or container RAM), and cooperative `connection.interrupt()` / `180s` / `60s` timeouts.
- **Current implementation and limitation**: Cooperative timeouts (`connection.interrupt()`, `ToolExecutionConfig.max_tool_wall_clock_seconds`, `MultiAgentWorkflowConfig.cooperative_workflow_deadline_seconds`) are best-effort and not hard OS execution deadlines; DuckDB's `256 MB` `memory_limit` does not cap total Python/Pandas/container RAM; native engine bugs, Pandas/CSV parser spikes (`TD-001`/`TD-002`), or result spikes (`TD-007`) affect the host Python process. SQLGlot AST validation, canonical round-trip checks, and DuckDB configuration locking are defence-in-depth controls and **do not constitute a complete security sandbox**.
- **Reason for deferral**: Introducing an ephemeral worker / container architecture was explicitly out of scope for Phase 2–3 local analytical engine work.
- **Potential impact**: In-process execution is unsuitable for untrusted public or multi-tenant workloads; both untrusted CSV profiling and analytical execution must remain restricted to controlled internal development use until isolated Linux container execution and verification are complete.
- **Priority**: High (mandatory before public or multi-tenant execution)
- **Approved Phase 4 architectural mitigation plan (Proposed — Not Implemented; see `docs/FULL_STACK_APPLICATION_DESIGN.md` Sections 5 & 6)**:
  - Isolate **both** untrusted CSV profiling (`--network=none`) and multi-agent analytical execution inside single-job, unprivileged ephemeral Linux containers managed exclusively by a dedicated trusted supervisor (zero Docker socket access in FastAPI or untrusted workers; zero DB credentials or unrelated datasets in workers).
  - Enforce hard cgroup memory caps with disabled swap, CPU throttling plus externally enforced aggregate container CPU-time accounting (noting that CPU quotas cap rate only and `RLIMIT_CPU` is per-process, not aggregate process-tree), external hard wall-clock termination (`docker kill`) with proven process-tree cleanup, corroborated OOM vs. supervisor-`SIGKILL` vs. ambiguous termination classification (exit code `137` alone is never proof of OOM), `--pids-limit`, non-root user, `--cap-drop=ALL`, `no-new-privileges`, seccomp, `--read-only` rootfs with bounded writable tmpfs/logs/IPC, single-file `:ro` dataset bind mount, orphan cleanup, and post-lock `clock_timestamp()` fenced result publication (`fencing_token` + `lease_owner` + unexpired lease + non-cancelled).
  - Evaluate the preferred trusted outbound LLM gateway (keeping real `LLM_API_KEY` outside untrusted workers) via offline compatibility probes before live analytical execution.
  - **Acceptance requirement to close `TD-008`:** Documentation does **not** resolve `TD-008`. Closing `TD-008` requires passing all real Linux container verification tests defined in `docs/FULL_STACK_APPLICATION_DESIGN.md` Section 5.4 and `docs/TESTING_AND_EVALUATION.md` (Phase 4.5 / 4.9).
- **Target milestone or conditions for revisiting**: Phase 4 (`4.5` isolated worker execution & `4.9` security closure — mandatory prior to enabling untrusted public or multi-tenant profiling or analytical execution).
- **Status**: **Open** *(Added in Phase 2.2; Phase 4 architecture specified in Phase 4.1B — NOT resolved)*

---

### TD-009 — Floating-point statistical cancellation and numerical stability evaluation

- **Description**: Standard IEEE-754 float64 statistical functions (`STDDEV`, `STDDEV_SAMP`, and float-cast aggregates) can exhibit severe rounding or catastrophic cancellation on high-magnitude, low-variance inputs even when all individual inputs fall within `±2^53`.
- **Current implementation and limitation**: Phase 2.2 audit probes demonstrated that `STDDEV_SAMP` on `[2^52 + 1, 2^52 + 2, 2^52 + 3]` (all inputs `< 2^53`) returned `0.7071067811865476` instead of exact `1.0` due to float64 ULP (`1.0` at `2^52`). Phase 2.2 remediation attaches an explicit `precision_limitations` warning whenever `STDDEV` or `STDDEV_SAMP` is invoked, without implementing an arbitrary-precision statistical engine.
- **Reason for deferral**: Evaluating numerical stability tolerances across representative analytical workloads belongs in systematic benchmark evaluation rather than ad-hoc SQL validator heuristics.
- **Potential impact**: High-magnitude, low-variance datasets can produce materially degraded float64 dispersion estimates if consumers assume `±2^53` guarantees statistical accuracy.
- **Priority**: Low–Medium
- **Proposed improvement**: Add high-magnitude/low-variance numerical stability test cases to the Phase 5 evaluation suite, quantify acceptable metric tolerances, and assess shifted/compensated variance computation if benchmark workloads require it.
- **Target milestone or conditions for revisiting**: Phase 5 (Evaluation and reliability).
- **Status**: Open (Added in Phase 2.2)

---

### TD-010 — Reliance on private CrewAI runtime attributes (`Flow._state`, `_skip_auto_memory`, `GeminiCompletion._client`, `BaseTool` adapter hooks) and internal module paths

- **Description**: Phase 2.3.4 `DatasetAssessmentSmokeFlow` (`backend/src/datasense/orchestration/smoke_flow.py`) and Phase 2.4.5 `AnalyticalInvestigationFlow` (`backend/src/datasense/orchestration/analytical_harness.py`) rely on two non-public `crewai==1.15.45` `Flow` runtime mechanics: replacing `self._state` for atomic multi-field transitions on frozen Pydantic state models (`crewai/flow/runtime/__init__.py:1866`) and setting `_skip_auto_memory: ClassVar[bool] = True` (`crewai/flow/runtime/__init__.py:898`) to prevent `Flow._flow_post_init()` from auto-instantiating `Memory(storage="lancedb")` and a background `memory-save` `ThreadPoolExecutor`. Phase 2.4.3 `_AnalyticalBaseTool` (`backend/src/datasense/tools/analytical_tools.py`) relies on three internal `BaseTool` / `CrewStructuredTool` mechanics (`self._set_args_schema()`, `self._usage_lock`, and `structured_tool._original_tool = self`) plus CrewAI `1.15.45`'s dispatch split (native tool execution invokes `tool.run`, whereas ReAct text-tool fallback invokes `CrewStructuredTool.func`) to block silent ReAct fallback fail-closed without monkeypatching CrewAI. Phase 2.4.5 `attach_provider_request_budget()` (`backend/src/datasense/llm/budget.py`) additionally wraps the single private instance attribute `GeminiCompletion._client` (returned by both `_get_sync_client()` and `_get_async_client()` in `crewai/llms/providers/gemini/completion.py:147-159`) with `_BudgetedGenAIClient` to enforce an application-owned per-investigation SDK request cap and fail-fast context-overflow translation across all sync/async/streaming/count_tokens paths without modifying or monkeypatching CrewAI classes, and `AnalyticalInvestigationFlow` inspects `agent.agent_executor.state.use_native_tools` after `crew.kickoff()` to verify native execution integrity. In addition, Phase 2.3.2–2.4.5 code imports internal CrewAI module paths (`crewai.llms.providers.gemini.completion.GeminiCompletion`, guarded `crewai.llms.base_llm.MissingAPIKeyError` and `crewai.utilities.converter.ConverterError`, and `crewai.tools.structured_tool.CrewStructuredTool` / `crewai.tools.tool_failure.ToolFailure` / `ToolFailureReason`).
- **Current implementation and limitation**: Installed `crewai==1.15.45` exposes `Flow.state` as a read-only `@property` returning `self._state` with no public atomic state-replacement API, provides no public `memory=False` flag on `Flow` (`memory=None` triggers auto-creation of `Memory`), provides no public per-investigation SDK request interceptor or non-`SystemExit` context-overflow hook on `GeminiCompletion`/`AgentExecutor`, and provides no public flag on `Agent`/`BaseTool` to prohibit ReAct fallback or prevent `BaseTool._validate_kwargs()` from skipping empty `args_schema` models. All private hooks, native `GeminiCompletion` selection, budgeted client wrapping, native-path integrity checks, and ReAct fail-closed blocking are verified and guarded by offline integration tests in `backend/tests/test_orchestration_smoke_flow.py`, `backend/tests/test_llm_factory.py`, `backend/tests/test_llm_provider_budget.py`, `backend/tests/test_tools_adapters.py`, `backend/tests/test_tools_crewai_native_integration.py`, `backend/tests/test_tools_sql_crewai_integration.py`, and `backend/tests/test_orchestration_analytical_harness.py`, but could break or change semantics across CrewAI upgrades.
- **Reason for deferral**: No demonstrably equivalent public `crewai==1.15.45` interface exists for atomic frozen-state replacement, disabling Flow auto-memory without creating unintended LanceDB storage and background threads, intercepting all sync/async/retry/summarization SDK calls on `GeminiCompletion` while preserving exact `GeminiCompletion` type identity, or blocking ReAct fallback cleanly without modifying CrewAI source or monkeypatching.
- **Potential impact**: Future CrewAI upgrades could rename or alter `_state`, `_skip_auto_memory`, `GeminiCompletion._client`, `agent_executor.state.use_native_tools`, `_set_args_schema`, `_usage_lock`, `_original_tool`, native vs. ReAct dispatch routing, or internal provider/tool/exception module paths, potentially causing state replacement failures, budget-wrapper initialization failures, unintended LanceDB memory creation, or weakening ReAct blocking.
- **Priority**: Medium
- **Proposed improvement**: Re-verify all private attributes, dispatch routing, and internal module imports (and check whether newer CrewAI releases provide public equivalents) before any CrewAI version upgrade; keep automated regression assertions on `flow.memory is None`, atomic state replacement, workflow ID consistency, native `GeminiCompletion` resolution, budgeted `_client` accounting across sync/async/retry/summarization paths, native-path integrity, and ReAct fallback rejection. Phase 3.1's proposed multi-agent workflow (`docs/MULTI_AGENT_WORKFLOW_DESIGN.md`) intentionally uses an acyclic Flow DAG to avoid relying on CrewAI's cyclic `or_()` listener re-arming internals while staying within the same already-tracked `TD-010` private interface surface.
- **Target milestone or conditions for revisiting**: Mandatory before any future CrewAI upgrade; reviewed across Phases 3.1–3.7 (`MultiAgentInvestigationFlow` in `multi_agent_flow.py` stays strictly within the same already-tracked `Flow._state`, `_skip_auto_memory`, `GeminiCompletion._client`, and `agent_executor.state.use_native_tools` private surface without adding new private dependencies).
- **Status**: Open (Added in Phase 2.3.4; verified and expanded in Phases 2.3.5, 2.4.3, and 2.4.5; confirmed unchanged surface in Phase 3.6–3.7)

---

## Resolved Technical Debt

### TD-006 — Shared validated-dataset handoff between profiling and DuckDB analytics

- **Description**: `profile_csv` previously discarded `LoadedCSV` after profiling, requiring a second CSV parse for analytical registration.
- **Resolution (Phase 2.1)**: Introduced internal single-pass `load_and_profile_csv` returning a deeply immutable `ProfiledDataset` snapshot (`_profile_json`, `MappingProxyType` of value tuples, `dataset_fingerprint`, and `profile_integrity_hash`), consumed directly by `AnalyticalSession` and validated in `validate_prepared_dataset` without re-parsing CSVs or changing `profile_csv`.
- **Status**: Resolved (Phase 2.1)

---

## Documented Engine & MVP Policy Limitations (Not Technical Debt)

The following constraints are intentional MVP policies or inherent embedded-engine properties rather than deferred shortcuts:

- **Non-sandbox in-process security boundary (controlled development use)**: SQLGlot AST validation, canonical round-trip checks, incremental fetching, and DuckDB configuration locking (`enable_external_access=false`, `python_enable_replacements=false`, disabled extensions, `TimeZone='UTC'`, `lock_configuration=true`) provide defence in depth but do not form a complete security sandbox. Hard process-level isolation is tracked in `TD-008`.
- **Cooperative query cancellation and buffer-only DuckDB memory cap**: DuckDB's `connection.interrupt()` is cooperative and `memory_limit` caps DuckDB's buffer manager rather than total Python process memory (hard OS limits tracked in `TD-008`; residual result-memory exposure tracked in `TD-007`).
- **Application-level prepared-dataset integrity**: `ProfiledDataset`'s defensive snapshot and `profile_integrity_hash` (along with `AnalyticalSession.schema`'s defensive deep copy) protect against accidental mutation or metadata drift across module boundaries, not against arbitrary malicious Python code executing inside the same process.
- **Conservative column-level and derived-integer precision policy**: Integer columns with any value outside IEEE-754 float64 exact integer precision (`±2^53`), as well as non-literal derived integer arithmetic (`+`, `-`, `*`) and `SUM(INT)`, conservatively block float-cast statistical aggregates (`AVG`, `MEDIAN`, `STDDEV`, `STDDEV_SAMP`, `QUANTILE_CONT`, `CORR`), float division (`/`), float-mixed operations, and `ROUND`/`FLOOR`/`CEIL`, while preserving exact integer expressions, `MIN`, `MAX`, `SUM`, `COUNT`, `COUNT DISTINCT`, and lossless `exact_int_string` serialization. General-purpose range inference and arbitrary-precision statistics are intentionally out of MVP scope.
- **Nondeterministic ordering when `ORDER BY` is absent or contains ties**: Queries omitting `ORDER BY` or sorting on keys with duplicate values may return rows in nondeterministic order (especially under `LIMIT` or engine row-cap truncation). Synthetic `ORDER BY` clauses are deliberately not injected so user/agent SQL semantics are not silently altered.
- **Extreme floating-point aggregation limitations**: DuckDB's `AVG` and `STDDEV_SAMP` on extreme finite `DOUBLE` values (e.g., `1e308`) may overflow internally to non-finite values; these are explicitly omitted as `None` with a warning rather than fabricating values.
- **Timestamp precision fallbacks**: DuckDB `TIMESTAMP`/`TIMESTAMPTZ` and Python `datetime` operate at microsecond precision; timestamps containing non-zero nanosecond digits fall back explicitly to `VARCHAR` with `fallback_applied=True` to avoid silent truncation.
- **Upstream CrewAI `1.15.45` deprecation warnings & local storage artifacts**: Executing `Agent` + `Crew` (directly or via `Flow`) emits `13` upstream `DeprecationWarning`s (`function_calling_llm` ×7, `allow_code_execution` ×3, `reasoning` ×1, `multimodal` ×2) from CrewAI's internal reads of its own Pydantic `Field(..., deprecated=...)` descriptors, and CrewAI's `Crew` runtime creates `latest_kickoff_task_outputs.db` and `memory/` inside the controlled `CREWAI_STORAGE_DIR` even with `memory=False, cache=False`. Warnings are intentionally not suppressed, explicit safety controls (`allow_code_execution=False`, `reasoning=False`) are retained, and re-evaluation is deferred to a future CrewAI upgrade.
- **In-process CrewAI orchestration & privacy boundaries**: `HttpOptions.timeout` is a per-HTTP-request cooperative timeout rather than a hard workflow deadline; CrewAI's `BaseLLM.call` performs up to 3 internal attempts on HTTP `429`; `initialize_crewai_runtime()` enforces privacy/storage drift at initialization boundaries rather than continuously via OS hooks; public exception sanitization does not control third-party internal logging; and offline test socket/DNS guards do not constitute production network isolation.
- **Validated SQL tool canonicalization, duplicate preprocessing, & in-process boundary (Phase `2.4.4`)**: `execute_validated_sql` inside `datasense.tools` computes canonical duplicate keys from `validate_sql()`'s comment-free DuckDB `approved_sql` (rechecking cooperative `time.monotonic()` elapsed time immediately before reservation, normalizing benign formatting/comments while preserving string-literal whitespace, quotes, case, and numeric literals) and then invokes public `execute_validated_sql(session, sql)` to preserve independent validation without any caller-supplied `ValidatedQuery` bypass. Repeated duplicate-rejected SQL requests (while total/per-tool/time budgets remain open) still invoke `validate_sql()` for canonical-key computation without consuming admitted analytical budgets (zero DuckDB calls, zero evidence created), bounded by per-call SQL length/AST limits, cooperative wall-clock expiry, `max_iter`, and the mandatory Phase `2.4.5` dedicated provider-request budget; general SQL semantic equivalence analysis is intentionally not performed (total/per-tool budgets remain authoritative), and SQL validation remains defence-in-depth restricted to controlled internal development use until Phase 4 `TD-008` process-level isolation.
- **Upstream CrewAI `1.15.45` tool-calling, failure-record, usage-accounting, & compaction boundaries (verified in Phases 2.4.1, 2.4.3, & 2.4.4)**: `AgentExecutor` runs synchronous tools via `asyncio.to_thread` (Phase `2.4.3` verified real worker-thread compatibility for `AnalyticalSession` + DuckDB `2.0.1` on Windows Python `3.12.10` across sequential, multi-tool batch with `max_usage_count`, and concurrent worker threads serialized by `AnalyticalToolContext`'s single lock; Linux deployment and OS-level isolation under `TD-008` remain for Phase 4) and parallelizes multi-tool batches in a `ThreadPoolExecutor` unless `max_usage_count` (or `result_as_answer`) is set; `ToolUsage._use` on non-native ReAct fallback and mid-run `_downgrade_to_text_tool_calling()` paths discards unknown extra arguments before `args_schema` validation (blocked fail-closed in Phase `2.4.3` via `to_structured_tool()` returning `NATIVE_TOOL_CALLING_REQUIRED`, paired with upfront `validate_native_gemini_llm` provider-identity and strict-boolean `validate_native_tool_calling_llm` capability checks, while `_AnalyticalBaseTool.run()` bypasses `BaseTool._validate_kwargs()`'s empty-schema skip and raw `ValidationError` leak); once `current_usage_count >= max_usage_count`, `AgentExecutor` (`agent_executor.py:2284`) rejects pre-entry with `ToolFailureReason.USAGE_LIMIT` without entering `AnalyticalToolContext` (so `per_tool_budget_rejections` does not increment for framework-blocked calls, while `AnalyticalToolContext` remains authoritative and monotonic `_sync_usage_count()` prevents concurrent counter regression); `TaskOutput.tool_failures[i].tool_args` (`crewai/tools/tool_failure.py:125`) retains the raw model-supplied input dict even when our adapter returns a sanitized `ToolFailure` (zero leakage in `ToolFailure.message`, `ToolFailure.details`, or Gemini `Part(function_response=...)`, so Phase `2.4.5` orchestration MUST perform allowlisted extraction of sanitized failure fields only before public state, persistence, or logs); `check_repeated_tool_call()` hashes `str(result)` and therefore does not trigger when each call emits a distinct UUID `evidence_id` (mitigated deterministically in `AnalyticalToolContext`); `Agent(use_better_compaction=False)` (supported public field in `ANALYTICAL_AGENT_SAFE_DEFAULTS`) disables `ToolResultArtifactStore` disk spilling and `DeferredToolResultReader` injection, while `respect_context_window=True` summarizes accumulated context-length overflows asynchronously via `GeminiCompletion.acall` with zero tool declarations and replaces prior non-system messages (including original JSON tool responses) in place with lossy summary prose — exact numbers/evidence IDs are NOT guaranteed in model-visible conversation (authoritative evidence store remains unchanged), `max_retry_limit` does not bound summarization, and repeated overflow is bounded only by `max_iter` (`>= 2` SDK calls per overflow round; `respect_context_window=False` raises `SystemExit`), requiring a dedicated orchestration-level bound in Phase `2.4.5`; CrewAI writes `<LOCALAPPDATA>/crewai/credentials/secret.key` outside `CREWAI_STORAGE_DIR` (requiring isolated `LOCALAPPDATA` in tests without touching genuine user credentials); DataSense does not claim control over arbitrary third-party internal logging; and live Gemini Developer API server-side acceptance of nested tool JSON Schemas remains unverified with no live test authorized now (see `docs/ANALYTICAL_TOOL_DESIGN.md`).
