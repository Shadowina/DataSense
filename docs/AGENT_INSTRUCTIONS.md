# Instructions for the Coding Agent

You are implementing DataSense, a portfolio-quality autonomous data analysis application.

## Working protocol
1. Read `README.md` and all relevant files under `docs/` before changing architecture.
2. Implement only the milestone explicitly requested by the developer.
3. Before coding, summarise the intended changes and list files to be created/modified.
4. Ask before introducing a new framework, database, service, or major dependency.
5. Prefer small, testable modules and typed interfaces.
6. Run relevant tests and report exact commands and results.
7. Do not claim tests passed unless they were actually run.
8. Update documentation when implementation changes a contract or decision.

## Engineering rules
- Python type hints throughout.
- Pydantic models at external and agent-output boundaries.
- Deterministic calculations in Python/DuckDB, not LLM prose.
- No arbitrary LLM-generated Python execution.
- SQL must pass explicit policy validation and run in a restricted DuckDB context.
- Treat uploaded data and model output as untrusted.
- Enforce file, row, column, time, memory, result, retry, and tool-call limits.
- Do not expose secrets or private file paths.
- Never commit `.env`, API keys, real personal datasets, or generated uploads.
- Add tests for every new core behavior.
- Avoid premature abstractions and unnecessary agent count.

## Historical Phase 0/1 constraints *(Completed — Retained for Historical Context)*
During Phase 0/1 initial engine bring-up, the following constraints applied and were satisfied:
- CrewAI, LangChain, Redis, PostgreSQL, and frontend dependencies were deferred while building the standalone deterministic CSV profiler (`datasense.profiling`) independent of FastAPI and any LLM provider.
- For **Phase 4** full-stack implementation (`4.2`–`4.9`), follow `docs/FULL_STACK_APPLICATION_DESIGN.md`, `docs/IMPLEMENTATION_PLAN.md`, `docs/API_SPEC.md`, `docs/DATABASE_SCHEMA.md`, and `docs/TECHNICAL_DEBT.md` (preserving existing Phase 0–3 engine pins and public interfaces unchanged, deferring Redis, and keeping `TD-008` isolation mandatory before untrusted execution).

## Completion report format
At the end of each milestone report:
- What changed.
- Files created/modified.
- Design decisions.
- Commands run.
- Tests and results.
- Known limitations.
- Recommended next task.
