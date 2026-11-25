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
- SQL tools return bounded structured results (row truncation, column limits, serialized row byte limits, cooperative `connection.interrupt()` timeouts, and DuckDB hardening probes).
- PostgreSQL persistence and ownership checks.
- Upload lifecycle and deletion.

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
