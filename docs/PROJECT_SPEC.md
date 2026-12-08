# Product and Technical Specification

> **Implementation Status Notice:** Phases 0–3 (deterministic CSV validation & profiling, hardened in-memory DuckDB analytical engine, SQLGlot AST SQL validator, six analytical tools, and 4-agent CrewAI Flow orchestration) are **implemented, tested offline (`527` passed), and merged into `main` (`9477c44`)**. Full-stack application components (FastAPI `/api/v1`, PostgreSQL persistence & durable queue, authentication, private storage, `TD-008` isolated Linux container workers, preferred LLM gateway, and React + TypeScript UI) remain **Proposed (Phase 4 — Not Implemented)**; see `docs/FULL_STACK_APPLICATION_DESIGN.md`, `docs/API_SPEC.md`, and `docs/DATABASE_SCHEMA.md`.

## 1. Product
DataSense helps a user investigate a tabular dataset using natural-language questions. It combines deterministic data processing with a bounded multi-agent workflow.

## 2. Primary user journey
1. User uploads a CSV.
2. Backend validates and stores the file in a controlled location.
3. Profiling service detects columns, inferred types, missing values, duplicates, basic distributions, and date-like fields.
4. User asks a question about that dataset.
5. Orchestrator creates a structured investigation plan.
6. Analyst invokes approved tools to compute results.
7. Verifier checks that claims are supported by tool outputs.
8. Reporter produces a structured report with evidence and limitations.
9. UI displays report, charts, and an execution trace.

## 3. MVP requirements
### Dataset ingestion
- Accept CSV only.
- Enforce configurable maximum file size, row count, and column count.
- Validate extension and content; do not trust filename or browser MIME type.
- Handle encoding and malformed-row errors explicitly.
- Store uploads outside the public web root; generate server-side identifiers.
- Do not execute formulas, macros, or embedded content.
- Support deletion of dataset and derived records.

### Profiling
- Return row and column counts.
- Infer conservative column types.
- Report null count and null percentage per column.
- Report distinct count and duplicate-row count.
- For numeric columns: min, max, mean, median, standard deviation, quantiles.
- For categorical columns: top values with a cap.
- For date-like columns: min/max and parse success rate.
- Include warnings for high cardinality, ambiguous types, and unusable columns.
- Profiling must be deterministic and testable without an LLM.

### Analysis
- Accept a natural-language question tied to a dataset ID.
- Return a job/analysis ID and status.
- Produce structured plan, tool outputs, findings, verification status, report, and trace.
- Bound runtime, LLM calls, tool calls, rows returned, retries, and token/cost budgets.
- Explain when a question cannot be answered from available columns/data.

### Reporting
- Executive summary.
- Findings with numeric values and supporting evidence IDs.
- Charts expressed as validated chart specifications.
- Limitations and uncertainty.
- Suggested follow-up investigations.
- No causal claims from correlation alone.

## 4. Non-functional requirements
- Python type hints and Pydantic schemas at boundaries.
- Structured logging with request and analysis IDs.
- Unit, integration, API, security, and evaluation tests.
- Reproducible dependency lock.
- Docker-based local development.
- Clear setup instructions and `.env.example`.
- Graceful handling of provider timeouts, rate limits, and malformed model output.

## 5. Explicit non-goals
- Arbitrary generated Python execution.
- Unrestricted SQL or database access.
- Multi-dataset joins in MVP.
- Automated decisions with external consequences.
- Claims of production-grade security before a security review.

## 6. Definition of done
A user can upload a CSV, see its profile, ask a supported question, receive a verified report with reproducible evidence, inspect the execution trace, and run the application locally from documented instructions.
