# Architecture

## 1. Architectural approach
Use a **Flow-first CrewAI design**. The Flow owns lifecycle, state, branching, retries, and limits. A Crew is invoked for bounded reasoning tasks. Deterministic Python services perform data processing and calculations.

## 2. Logical components
- React + TypeScript: upload, dataset explorer, analysis workspace, report viewer.
- FastAPI: authentication boundary, request validation, dataset/analysis APIs.
- Application services: dataset lifecycle, analysis lifecycle, report persistence.
- Profiling engine: deterministic CSV inspection.
- DuckDB: isolated analytical querying over one dataset.
- CrewAI Flow: orchestration and state transitions.
- Agent tools: narrow, typed wrappers around approved operations.
- PostgreSQL: users, dataset metadata, analysis jobs, traces, findings, reports.
- Object storage/local private volume: original uploaded CSVs.
- Redis + worker: add when asynchronous execution is required.

## 3. Analysis lifecycle
`RECEIVED -> VALIDATED -> PROFILED -> PLANNED -> PLAN_VALIDATED -> ANALYSING -> VERIFYING -> (REANALYSING | REPORTING) -> COMPLETED`
Terminal failure states: `REJECTED`, `FAILED`, `CANCELLED`, `NEEDS_USER_INPUT`.

Retry policy:
- Maximum two re-analysis rounds initially.
- Maximum tool calls and wall-clock duration are configurable.
- Retry only for recoverable insufficiency or transient errors.
- Never retry validation/security failures as if they were model errors.

## 4. Trust boundaries
- Browser uploads are untrusted.
- CSV cells and column names are untrusted data, not instructions.
- LLM outputs are untrusted until schema-validated.
- Generated SQL is untrusted until parsed, policy-checked, and executed in a restricted context.
- Tool output is data; do not allow it to redefine agent instructions.

## 5. Analytical execution and SQL policy
### Implemented analytical contracts (Phase 2.1)
- **Shared single-pass ingestion**: `load_and_profile_csv` validates and profiles a CSV once, returning an immutable `ProfiledDataset` snapshot (`MappingProxyType` of normalized value tuples, immutable JSON snapshot of `DatasetProfile`, canonical SHA-256 `dataset_fingerprint`, and `profile_integrity_hash`). `AnalyticalSession` validates column names/order, counts, config, and both hashes before registration.
- **Typed DuckDB materialization**: Datasets are never re-parsed via DuckDB `read_csv`. Columns are materialized explicitly from `ProfiledDataset` into a single table (`"dataset"`) inside a dedicated `:memory:` DuckDB connection (`BIGINT`, `HUGEINT`, `DOUBLE`, `BOOLEAN`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `VARCHAR`). Partial dates, sub-microsecond timestamps, and `> 128`-bit integers fall back explicitly to `VARCHAR` so zero new `NULL`s are silently introduced; case-insensitive column-name collisions are rejected; pre- and post-insert row and `NULL` counts are verified against `DatasetProfile`.
- **Engine-level hardening (applied and locked before data insertion)**: `enable_external_access=false`, `python_enable_replacements=false`, community/unsigned/auto-loaded/auto-installed extensions disabled, bounded `memory_limit` (DuckDB buffer manager only), `threads`, `max_temp_directory_size='0B'`, and `lock_configuration=true`, paired with cooperative `connection.interrupt()` timeouts and result row, column, and serialized-row byte limits.
- **Structured evidence & fingerprinting (`datasense.query.v2`)**: Every analytical operation returns an `EvidenceRecord` containing `evidence_id`, `dataset_profile_id`, `dataset_fingerprint`, `operation_type`, `executed_query`, explicitly type-tagged `TypedParameter` entries (`null`, `bool`, `int`, `float`, `decimal`, `str`, `date`, `timestamp`, `timestamptz`), SHA-256 `query_fingerprint`, bounded `QueryResult`, `execution_ms`, verified `ExecutionPolicyMetadata`, warnings, and precision limitations.
- **Numerical precision & JSON serialization policies**:
  - *Statistical precision (`±2^53`)*: Integer columns with any value outside IEEE-754 float64 exact integer precision (`±2^53`) preserve exact `COUNT`, `COUNT_DISTINCT`, `MIN`, `MAX`, and `SUM`, while withholding float-cast SQL statistics (`AVG`, `MEDIAN`, `STDDEV_SAMP`, `QUANTILE_CONT`, `CORR`) with explicit precision notes.
  - *JSON interoperability (`±(2^53 - 1)`)*: If any integer in a returned result column falls outside JavaScript's safe integer range `[-(2^53 - 1), 2^53 - 1]`, all non-null integers in that returned column are serialized uniformly as exact decimal strings (`exact_int_string`). `Decimal` values serialize as exact strings (`decimal_string`), timezone-aware datetimes normalize to UTC ISO-8601, naive datetimes remain naive, and non-finite floats are omitted as `null` with warnings.

### SQL execution policy (Phase 2.2 target for untrusted/agent SQL)
- Use a dedicated DuckDB connection/context per analysis or isolated dataset.
- Allow a single read-only SELECT query over approved dataset views.
- Reject multiple statements, DDL, DML, ATTACH/DETACH, COPY, INSTALL/LOAD, external file reads, extension loading, and unsafe table functions.
- Apply statement timeout, memory/resource limits where supported, result-row limits, and query logging.
- Validate identifiers against the profiled schema; quote identifiers safely.
- Do not expose raw filesystem paths to the LLM.
- Treat SQLGlot parsing as one layer, not the sole security boundary.

## 6. Data handling
- Keep uploaded files outside static/public directories.
- Use generated IDs rather than user-supplied paths.
- Enforce ownership checks on every dataset and analysis lookup.
- Apply retention and deletion rules.
- Avoid logging raw rows, credentials, or full prompts containing private data.

## 7. Observability
Persist structured events: analysis ID, stage, agent, task, tool, status, duration, attempt number, validation outcome, model identifier, token/cost metadata when available. Store bounded summaries rather than sensitive full content by default.

## 8. Deployment shape
Local development: Docker Compose for PostgreSQL and later Redis; API and frontend may run locally at first. Production-style demo: containerised API, managed PostgreSQL, private object storage, frontend hosting, secrets from environment/secret manager.
