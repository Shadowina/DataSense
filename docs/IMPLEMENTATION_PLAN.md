# Implementation Plan

Build in vertical slices. Do not generate the entire application in one coding-agent prompt.

## Phase 0 — Repository and environment
- Create repository and README.
- Add `.gitignore` and `.env.example`.
- Create backend package and test structure.
- Pin Python and dependency versions.
- Add formatter/linter and Pytest.
- Add Docker Compose for PostgreSQL only when needed.
Exit: clean install, test command works, no secrets tracked.

## Phase 1 — Deterministic profiling (first coding milestone)
- Define Pydantic schemas for profile and column profile.
- Implement CSV loading with size/row/column limits.
- Implement conservative type inference.
- Calculate nulls, distinct counts, duplicates, numeric stats, categorical top values, date ranges.
- Add warnings and stable error types.
- Write fixture-based unit tests.
Exit: CLI or Python test can profile a sample CSV and produce stable JSON.

## Phase 2 — API and persistence
- Add FastAPI health endpoint.
- Add upload endpoint and private local storage adapter.
- Add dataset metadata persistence.
- Add profile retrieval endpoint.
- Add ownership abstraction (even if single-user auth is initially deferred).
Exit: upload CSV through API and retrieve profile.

## Phase 3 — Analytical tools
- Load one dataset into controlled DuckDB context.
- Implement schema lookup and read-only query tool.
- Add SQL parsing/policy checks and resource limits.
- Implement statistics/correlation tools.
- Add tool unit/integration/security tests.
Exit: tools produce reproducible evidence on fixtures.

## Phase 4 — CrewAI orchestration
- Verify current CrewAI version and provider configuration.
- Implement typed plan/output schemas.
- Implement Planner, Analyst, Verifier, Reporter.
- Implement Flow state and bounded transitions.
- Mock LLM/tool dependencies in tests.
Exit: natural-language question produces structured report locally.

## Phase 5 — UI and jobs
- Create React + TypeScript app.
- Build upload, dataset explorer, analysis workspace, report view.
- Integrate API.
- Add asynchronous job handling and status polling.
- Add trace display.
Exit: complete browser-based user journey.

## Phase 6 — Evaluation and hardening
- Build synthetic benchmark dataset with known answers.
- Create question/expected-result cases.
- Compare single-agent/tool baseline with multi-agent workflow.
- Measure accuracy, task completion, latency, cost, tool calls, failure rate.
- Add adversarial CSV and SQL tests.
Exit: documented evaluation results and known limitations.

## Phase 7 — Release
- Dockerise services.
- Add CI checks.
- Deploy demo with private storage and managed DB.
- Add architecture diagrams, screenshots, demo video, setup guide.
Exit: reproducible local run and public demo without exposed secrets.

## First task only
Start with Phase 0 and Phase 1. Do not implement CrewAI yet. The first proof is a deterministic, well-tested profiler.
