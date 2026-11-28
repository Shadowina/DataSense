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

### Current automated test status (as of Phase 2.3.2 remediation)
- **Baseline preserved:** All `255` pre-existing Phase 1 / 1.1 / 2.1 / 2.2 tests continue to pass unchanged after adopting `crewai[google-genai]==1.15.45` and `pydantic==2.12.5`.
- **Phase 2.3.2 offline LLM tests (`test_llm_config.py`, `test_llm_runtime.py`, `test_llm_factory.py`):** Verify frozen `LLMConfig` validation, sanitized `from_env()` / `from_mapping()` boundaries without leaking raw secrets or sensitive `__cause__`/`__context__` chains, `SecretStr` exclusion vs. masking, lazy import hygiene, deterministic default storage path, idempotent pre-import CrewAI privacy/storage/`PYTHON_DOTENV_DISABLED=1` initialization, post-init storage and privacy drift detection, lightweight storage write-probe handling, premature-import rejection, native `GeminiCompletion` selection without LiteLLM/Vertex AI, exact `temperature`/`max_output_tokens`/`HttpOptions(timeout=ms, retry_options=HttpRetryOptions(attempts=1))` forwarding via mocked `google-genai` transport, and zero external network/DNS calls under Windows-safe loopback-permitting test guards with bounded subprocess timeouts.
- **Event bus unit-test scope & Phase 2.3.3+ testing guardrails:**
  - `test_llm_factory.py` captures `crewai_event_bus.emit` synchronously to keep unit tests deterministic in Windows sandboxes that block loopback `socketpair()`; this verifies SDK forwarding only and does **not** verify the complete asynchronous CrewAI event-bus lifecycle.
  - Upcoming orchestration milestones (Phase 2.3.3+) MUST include: (1) real non-mocked `crewai_event_bus` (`emit`, `flush`, `shutdown`) integration tests in a loopback-enabled environment, (2) explicit verification of `tracing=False` on Crews and Flows even when synthetic local CrewAI credentials exist, (3) provider execution error mapping (`LLMProviderError` / `LLMTimeoutError`) and CrewAI built-in rate-limit retry behavior without secret leakage, (4) explicit structured-output validation tests, and (5) synthetic credentials with zero external network access in all ordinary automated tests.
- **Offline test guards vs. security:** Test socket/DNS guards verify accidental network isolation during unit tests only and are **not** a production security boundary.
- **Pending live verification:** No live Gemini API requests are run in default `pytest`; live model reachability, authentication, and server-side structured-output compatibility for `gemini-3.5-flash-lite` remain pending an explicitly authorized live smoke test in Phase 2.3.3.
- **Important caveats**: Test counts are **not** measured line/branch code coverage (coverage instrumentation has not yet been collected). Passing these tests verifies the covered contracts and regression scenarios only; it does **not** establish complete security, arbitrary-precision numerical accuracy, or production readiness (process-level isolation remains deferred to Phase 4 under `TD-008`, and benchmark evaluation is scheduled for Phase 5).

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
