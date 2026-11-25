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

## 5. SQL execution policy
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
