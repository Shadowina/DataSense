# DataSense

**Your autonomous data analysis assistant.** Upload a dataset, ask a question, and let a controlled AI workflow investigate, analyse, verify, and explain the results.

## MVP scope
- Single-user, single-CSV exploratory analysis.
- Deterministic CSV validation and dataset profiling.
- CrewAI Flow orchestrating planning, analysis, verification, and reporting.
- Approved analytical tools backed by DuckDB and Python.
- Evidence-backed reports and execution traces.
- FastAPI backend and React + TypeScript frontend.
- PostgreSQL persistence; Redis/background jobs can be introduced after the synchronous vertical slice works.

## Non-goals for the first release
Excel/PDF ingestion, multi-file joins, predictive model training, scheduled reports, unrestricted Python execution, autonomous external actions, multi-tenant enterprise administration.

## Development principles
1. Computed facts come from deterministic tools, not LLM guesses.
2. Agents receive least-privilege tools and bounded budgets.
3. Every finding links to reproducible evidence.
4. Validate all uploaded files, generated SQL, and structured model outputs.
5. Build and test one vertical slice at a time.
6. Never commit secrets, private datasets, or generated user data.

See `docs/` for the implementation specification.
