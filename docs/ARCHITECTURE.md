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
- **Engine-level hardening (applied and locked before data insertion)**: `enable_external_access=false`, `python_enable_replacements=false`, community/unsigned/auto-loaded/auto-installed extensions disabled, `TimeZone='UTC'` verified before locking (recorded in `ExecutionPolicyMetadata.timezone`), bounded `memory_limit` (DuckDB buffer manager only), `threads`, `max_temp_directory_size='0B'`, and `lock_configuration=true`, paired with cooperative `connection.interrupt()` timeouts, incremental bounded result fetching (`_FETCH_BATCH_SIZE = 64`), and result row, column, and serialized-row byte limits.
- **Defensive schema copying**: `AnalyticalSession.schema` returns a deep copy (`model_copy(deep=True)`) of `DatasetSchema` on every read (consistent with `AnalyticalSession.profile`) so external callers cannot mutate registered columns, table metadata, or precision flags on an active session.
- **Structured evidence & fingerprinting (`datasense.query.v2` for predefined operations)**: Every analytical operation returns an `EvidenceRecord` containing `evidence_id`, `dataset_profile_id`, `dataset_fingerprint`, `operation_type`, `executed_query`, explicitly type-tagged `TypedParameter` entries (`null`, `bool`, `int`, `float`, `decimal`, `str`, `date`, `timestamp`, `timestamptz`), SHA-256 `query_fingerprint`, bounded `QueryResult`, `execution_ms`, verified `ExecutionPolicyMetadata`, optional `ValidationMetadata`, warnings, and precision limitations.
- **Numerical precision & JSON serialization policies**:
  - *Statistical precision (`±2^53`)*: Integer columns with any value outside IEEE-754 float64 exact integer precision (`±2^53`) preserve exact `COUNT`, `COUNT_DISTINCT`, `MIN`, `MAX`, and `SUM`, while withholding float-cast SQL statistics (`AVG`, `MEDIAN`, `STDDEV_SAMP`, `QUANTILE_CONT`, `CORR`) with explicit precision notes.
  - *JSON interoperability (`±(2^53 - 1)`)*: If any integer in a returned result column falls outside JavaScript's safe integer range `[-(2^53 - 1), 2^53 - 1]`, all non-null integers in that returned column are serialized uniformly as exact decimal strings (`exact_int_string`). `Decimal` values serialize as exact strings (`decimal_string`), timezone-aware datetimes normalize to UTC ISO-8601, naive datetimes remain naive, and non-finite floats are omitted as `null` with warnings.

### Validated SQL execution pipeline (Phase 2.2 — implemented)
Validated analytical SQL flows through a dedicated, fail-closed pipeline separated cleanly into `backend/src/datasense/validation/` (`config.py`, `exceptions.py`, `models.py`, `policy.py`, `validator.py`), maintaining an acyclic dependency graph (`profiling -> analytics -> validation`):

`Candidate SQL -> SQLGlot parsing (DuckDB dialect) -> AST class & argument validation -> schema & type validation -> precision checks -> canonical SQL generation -> canonical round-trip validation -> controlled DuckDB execution -> EvidenceRecord`

- **Positive AST class and argument allowlists**: Every node in the parsed AST must match an exact class in `ALLOWED_AST_NODE_TYPES` (59 classes) and contain only argument keys permitted in `ALLOWED_NODE_ARG_KEYS` for that class. Non-`None` unlisted arguments—including `False`, `0`, and `""`—fail closed unless explicitly authorized by exact type and value in `ALLOWED_INERT_FLAG_VALUES` or `ALLOWED_EMPTY_LIST_DEFAULTS`. Positional invariants restrict clauses, `Alias`, `TableAlias`, `Var`, `Distinct`, and `Star` to approved locations.
- **Supported SQL subset and intentional restrictions**:
  - *Supported*: Single read-only `SELECT` (optional `DISTINCT`) over the registered dataset table (`FROM <table_name> [AS <simple_alias>]`), `WHERE`, `GROUP BY`, `HAVING`, `ORDER BY` (unambiguous source columns, expressions, or `SELECT` aliases), bounded `LIMIT <positive_int>`, controlled `SELECT *` / `alias.*` expansion into explicit schema columns, allowlisted comparisons/logical/null operators (`IS NULL`, `IS NOT NULL`, `BETWEEN`, bounded `IN`, `LIKE`, `ILIKE`), restricted arithmetic (`+`, `-`, `*`, `/`, unary `-`), `CASE`/`IF`, allowlisted aggregates (`COUNT(*)`, `COUNT(expr)`, single-arg `COUNT(DISTINCT expr)`, `SUM`, `MIN`, `MAX`, `AVG`, `MEDIAN`, `STDDEV`, `STDDEV_SAMP`), and allowlisted deterministic scalar functions (`ABS`, `ROUND`, `FLOOR`, `CEIL`, `LOWER`, `UPPER`, `TRIM`, `LENGTH`, `COALESCE`, `NULLIF`, `EXTRACT`, `DATE_TRUNC`).
  - *Rejected (fail-closed)*: Multiple statements, DDL/DML, transactions, `SET`/`PRAGMA`/`CALL`/`COPY`/`ATTACH`/`DETACH`/`INSTALL`/`LOAD`, external files, table-valued functions, system catalogs, `JOIN`, CTEs (`WITH`), subqueries, set operations (`UNION`/`INTERSECT`/`EXCEPT`), window functions (`OVER`), casts (`CAST`, `::`, `TRY_CAST`), `OFFSET`, `DISTINCT ON`, wildcard modifiers (`EXCLUDE`/`REPLACE`/`RENAME`/`ILIKE`), `FILTER (WHERE ...)`, `GROUPING SETS`/`CUBE`/`ROLLUP`/`ALL`, positional `GROUP BY`/`ORDER BY`, lambdas, non-deterministic functions (`RANDOM`, `NOW`, `CURRENT_TIMESTAMP`, `UUID`), and parenthesized or case-insensitive duplicate unaliased projections (`ALIAS_COLLISION`).
  - *Derived integer precision & statistical notes*: Literal-only integer arithmetic folds exactly within `abs(v) <= 10**40`; non-literal derived integer `+`/`-`/`*` and `SUM(INT)` conservatively block float-based statistics, `/`, float-mixed operations, and `ROUND`/`FLOOR`/`CEIL` (`PRECISION_POLICY_VIOLATION`), while preserving exact integer operations and lossless serialization. `STDDEV`/`STDDEV_SAMP` attach a float64 cancellation limitation note.
- **Canonical generation and round-trip verification**: Canonical DuckDB SQL is generated from the schema-canonicalized AST with `identify=True, comments=False` (stripping all SQL comments while preserving quoted string literals), then reparsed and re-validated in a single non-recursive pass to ensure generated SQL introduces no unauthorized constructs and matches table, column, output, and limit invariants.
- **Validation-to-execution binding**: `execute_validated_sql(session, sql, validation_config=...)` always re-validates candidate SQL against a fresh defensive copy of `session.schema` and `session.config`, exposes no bypass flag, rejects forged `ValidatedQuery` objects, and executes **only** `validated.approved_sql`.
- **Structured validation errors**: Failures raise `SQLValidationError` with one of 15 stable `SQLValidationErrorCode` values (`EMPTY_SQL`, `SQL_TOO_LONG`, `SQL_PARSE_ERROR`, `MULTIPLE_STATEMENTS`, `UNSUPPORTED_STATEMENT`, `UNSUPPORTED_SQL_CONSTRUCT`, `UNAUTHORIZED_TABLE`, `UNAUTHORIZED_COLUMN`, `UNSUPPORTED_FUNCTION`, `COMPLEXITY_LIMIT_EXCEEDED`, `SQL_LIMIT_EXCEEDED`, `TYPE_MISMATCH`, `PRECISION_POLICY_VIOLATION`, `ALIAS_COLLISION`, `INVALID_ALIAS`) using generic messages that avoid leaking raw filesystem paths, SQL literals, dataset values, or stack traces.
- **Incremental bounded result fetching**: `_execute_trusted_sql` fetches rows in bounded batches (`_FETCH_BATCH_SIZE = 64`) inside the timeout-protected block, tracking a guaranteed UTF-8 lower bound per row and aborting immediately with `ResultLimitExceededError` when `max_serialized_result_bytes` is exceeded, followed by uniform column-level `exact_int_string` normalization and an exact post-normalization serialized byte check.
- **LIMIT vs. engine truncation & `datasense.query.v3` fingerprint semantics**:
  - `ValidationMetadata` records `policy_version`, `dialect`, configured complexity/limit caps, `explicit_limit` (user-requested SQL `LIMIT`, or `None`), `effective_max_rows`, `referenced_tables`, and `referenced_columns`.
  - When no explicit SQL `LIMIT` is present, `LIMIT` is **not** injected into SQL; engine fetching stops at `effective_max_rows + 1` rows, setting `truncated=True` and `total_matching_row_count=None` when more rows exist without truncating aggregation inputs. When an explicit `LIMIT` fits within the engine cap, `truncated=False` and `total_matching_row_count` reflects the executed query's result count (not necessarily pre-`LIMIT` matching rows).
  - `datasense.query.v3` (used when `EvidenceRecord.validation` is present) hashes **precisely**: `schema_version` (`"datasense.query.v3"`), `operation_type`, `dataset_fingerprint`, comment-free canonical `sql`, typed `parameters`, `validation_policy_version`, `validation_dialect`, `explicit_limit`, `effective_max_rows`, and `timezone`. It does **not** include every environmental or validator setting (such as DuckDB version, `max_ast_nodes`, `max_serialized_result_bytes`, or host hardware) and does **not** guarantee identical row order when `ORDER BY` is absent or contains ties.
- **Security boundaries and limitations**: SQLGlot parsing, AST allowlisting, canonical round-trip validation, incremental fetching, and DuckDB configuration locking **do not constitute a complete security sandbox**. Residual in-process risks include native C++ engine issues, single oversized cells or first-batch (up to 64-row) allocations, DuckDB intermediate sort/hash buffers, and cooperative `connection.interrupt()` timeout lag. Accordingly, `execute_validated_sql` is restricted to **controlled internal development use**; process-level isolation with OS-enforced memory/CPU/wall-clock limits (`TD-008`) is mandatory before public or multi-tenant SQL execution.

### Centralized LLM configuration and native Gemini factory (Phase 2.3.2 — implemented and hardened)
- **Package isolation (`backend/src/datasense/llm/`)**: Contains `config.py`, `exceptions.py`, `runtime.py`, and `factory.py`, kept completely independent of `profiling`, `analytics`, and `validation` (zero circular dependencies). Importing `datasense.llm` does not import CrewAI, read credentials, touch the filesystem, or make network calls.
- **Sanitized configuration boundary (`LLMConfig`)**: Frozen Pydantic model (`extra="forbid"`, `hide_input_in_errors=True`) supporting `provider="gemini"`, normalized `model` (provisional default `gemini-3.5-flash-lite`), `api_key: SecretStr | None` (`exclude=True`), `temperature` (`0.0..2.0`, default `0.1`), `max_output_tokens` (`64..16384`, default `1024`), and `timeout_seconds` (`>0.0..300.0`, default `30.0`, converted to `timeout_ms >= 1`).
  - Normal `model_dump()` / `model_dump_json()` **exclude** `api_key`, while `repr()` / `str()` **mask** it.
  - External and application boundaries MUST construct configuration via `LLMConfig.from_env()` or `LLMConfig.from_mapping()`, which never propagate raw Pydantic `ValidationError` objects, never echo arbitrary extra-field key names, and raise sanitized `LLMConfigurationError` outside `except` blocks (leaving `__cause__` and `__context__` clean). Direct `LLMConfig(...)` construction retains standard Pydantic `ValidationError` behavior, where `exc.errors()` and `exc.json()` still include `'input'` by default in Pydantic `2.12.5`.
  - `LLMConfig.from_env()` reads only explicit `LLM_*` environment variables (and an optional explicit `env_file` path via `dotenv_values()` without searching parent directories) and never falls back to unrelated provider variables.
- **Runtime privacy, dotenv, and storage initialization (`initialize_crewai_runtime`)**: Idempotently configures `CREWAI_DISABLE_TELEMETRY=true`, `CREWAI_TRACING_ENABLED=false`, `OTEL_SDK_DISABLED=true`, `PYTHON_DOTENV_DISABLED=1` (disabling CrewAI's import-time `dotenv.load_dotenv()` while preserving DataSense's explicit `dotenv_values()`), and an explicit git-ignored `CREWAI_STORAGE_DIR` before the first `import crewai`.
  - Fails closed with sanitized `LLMInitializationError` (no raw `OSError` / filesystem paths chained on `__cause__` or `__context__`) on premature CrewAI import, conflicting privacy/dotenv settings, post-initialization drift in `CREWAI_STORAGE_DIR` or privacy env vars (checked at initialization boundaries, not continuously monitored), paths inside `uploads`, non-directory targets, or failed lightweight create-and-delete write probes (a write probe verifies writability at initialization time only and does not guarantee future filesystem availability).
  - Defaults to a deterministic, working-directory-independent project checkout path (`<repo>/.crewai_storage`, falling back to OS temp storage if installed outside a checkout rather than assuming `site-packages` is writable); deployed environments MUST set `CREWAI_STORAGE_DIR` (or `storage_dir`) explicitly. Phase 4 must additionally enforce explicit path-disjointness (`is_relative_to`) against the configured dataset upload root.
  - Disabling telemetry/tracing prevents anonymous CrewAI telemetry and CrewAI AMP trace uploads, but does not prevent prompts from being sent to Google's Gemini API during explicitly authorized LLM execution.
- **Native Gemini factory (`build_crewai_llm`)**: Lazily imports `crewai.LLM` and `google.genai.types` after runtime initialization, constructs a fresh `GeminiCompletion` instance per call (no LiteLLM, no Vertex AI, no network call at construction), forwards `temperature` and `max_output_tokens` (avoiding silently ignored `max_tokens`), and forwards `client_params={"http_options": HttpOptions(timeout=timeout_ms, retry_options=HttpRetryOptions(attempts=1))}` (avoiding silently ignored top-level `timeout` / `max_retries`). Initialization failures raise sanitized `LLMInitializationError` outside `except` blocks (`__cause__ is None`, `__context__ is None`).
- **Upstream provider secret exposure**: The returned `GeminiCompletion` instance and its underlying `google.genai.Client` retain the raw API key in process memory (and CrewAI's `BaseLLM.api_key` is a plain `str`). Callers MUST NOT log or serialize `repr(llm)`, `str(llm)`, `llm.model_dump()`, or arbitrary provider/client objects; use explicitly selected non-sensitive diagnostics from `LLMConfig` instead.
- **Retry, timeout, and upcoming orchestration guardrails (Phase 2.3.3+)**:
  - SDK `attempts=1` disables additional SDK-level retries so they do not multiply with CrewAI's built-in `BaseLLM.call` rate-limit retry wrapper (up to 3 total attempts on `429`/rate-limit errors). Do **not** add application-level retry loops without accounting for CrewAI's built-in retries.
  - `HttpOptions.timeout` is a per-HTTP-request millisecond timeout, not a hard workflow or process deadline (`TD-008` process-level isolation remains mandatory before public/multi-tenant use).
  - All future Crews and Flows MUST explicitly set `tracing=False`, enforce `initialize_crewai_runtime()` before CrewAI imports, construct config through sanitized `LLMConfig.from_env()` / `LLMConfig.from_mapping()`, avoid logging raw LLM/provider objects, and explicitly validate all structured outputs. Live Gemini API verification remains pending until Phase 2.3.3.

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
