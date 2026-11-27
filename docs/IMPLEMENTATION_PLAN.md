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

## Phase 2 — CrewAI and analytical tools *(In Progress — Next: Phase 2.2)*

### Phase 2.1 — Analytical execution engine *(Completed, including audit remediation)*
- Integrated DuckDB (`duckdb==2.0.1`) in an isolated, per-dataset in-memory `AnalyticalSession` (`backend/src/datasense/analytics/`).
- Added internal single-pass `load_and_profile_csv` returning a deeply immutable `ProfiledDataset` snapshot (`dataset_fingerprint` + `profile_integrity_hash`), preserving backward compatibility of `profile_csv` and resolving `TD-006`.
- Implemented controlled typed DuckDB materialization (`materializer.py`) without calling DuckDB `read_csv`: explicit SQL types (`BIGINT`, `HUGEINT`, `DOUBLE`, `BOOLEAN`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `VARCHAR`), explicit `VARCHAR` fallbacks for partial dates, sub-microsecond timestamps, and `> 128`-bit integers, case-insensitive column-name collision rejection, and pre/post-insert row and `NULL` parity verification.
- Applied and verified engine-level security and resource controls before data insertion (`enable_external_access=false`, `python_enable_replacements=false`, extension loading/installation disabled, `memory_limit`, `threads`, `max_temp_directory_size`, `lock_configuration=true`), plus cooperative `connection.interrupt()` timeouts and result row, column, and serialized-row byte limits.
- Implemented trusted deterministic operations (`inspect_schema`, `count_rows`, `grouped_aggregation`, `filtered_descriptive_stats`, `pearson_correlation`) with strict `FilterSpec` column-type validation, case-insensitive output-alias collision rejection, and conservative column-level `±2^53` precision safeguards.
- Implemented strict JSON-safe `EvidenceRecord`, `QueryResult`, `TypedParameter`, and `datasense.query.v2` fingerprinting, with uniform column-level `exact_int_string` serialization outside JavaScript's safe integer range `±(2^53 - 1)`.
- **Verification**: `77` passing tests (`pytest -v`), clean `ruff check .`, clean `ruff format --check .`, and clean `pip check`.
- **Exit**: Validated CSV datasets load into DuckDB with profile-consistent types and produce deterministic, evidence-backed results on test fixtures. *(Met)*

### Phase 2.2 — SQL safety and validation *(Next)*
- Integrate SQLGlot using the DuckDB dialect for AST parsing and structural validation.
- Enforce a single-statement, read-only `SELECT` query policy over approved dataset views/tables and approved SQL functions only.
- Combine SQLGlot AST checks with the engine-level DuckDB controls established in Phase 2.1 so SQL parsing is never the sole security boundary.
- Revisit result-memory controls (`TD-007`: incremental byte-budget accounting during fetch) before exposing LLM-generated SQL.
- Add adversarial SQL and security tests (DDL/DML, multi-statement, `ATTACH`/`COPY`, `read_csv`/`read_parquet`, extension loading, path traversal, unauthorized identifiers).
- **Exit**: 100% pass rate on the SQL policy and adversarial security test suite.

### Phase 2.3 — CrewAI and Gemini integration
- Verify CrewAI and Gemini provider compatibility with the existing Python 3.12 environment and pinned dependencies using current official documentation.
- Configure Gemini credentials securely via environment variables (never hardcoded or committed).
- Define typed Pydantic schemas for structured agent outputs.
- Establish a minimal, bounded CrewAI experiment with strict iteration/runtime budgets and mocked unit tests.
- **Exit**: Minimal CrewAI + Gemini call runs reproducibly with validated structured output locally and under deterministic offline tests.

### Phase 2.4 — Agent analytical tools
- Wrap approved deterministic analytical functions and validated read-only SQL execution as narrow, least-privilege CrewAI tools.
- Define strict Pydantic tool input and output contracts.
- Enforce SQL validation, execution restrictions, and tool-call budgets inside every tool boundary.
- Preserve structured evidence records and reproducibility metadata for every tool invocation.
- Test a bounded end-to-end analytical investigation against synthetic fixtures.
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
- Implement private local storage adapter (outside public web root) and ownership abstraction.
- Implement PostgreSQL persistence and Alembic migrations per `docs/DATABASE_SCHEMA.md`.
- Build React + TypeScript frontend: CSV upload, dataset explorer/profile view, analysis workspace, report/chart viewer, and execution trace display.
- Add asynchronous job handling and status polling once the synchronous vertical slice works.
- **Exit**: Complete browser-based user journey from CSV upload to verified report and trace backed by PostgreSQL.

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
