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

## Current milestone status (Phase 2 closure — pending developer review/commit/merge)

- **Completed foundations:** Phase 0 (foundations), Phase 1 / 1.1 (deterministic CSV profiling), Phase 2.1 (isolated DuckDB analytical engine), Phase 2.2 (SQLGlot AST allowlist SQL validation and controlled execution), Phase 2.3 (CrewAI `1.15.45` + native `google-genai==1.65.0` integration, runtime privacy/storage initialization, minimal smoke Crew, and real CrewAI Flow with structured state), and **Phase 2.4** (framework-independent deterministic analytical tool core, all six least-privilege CrewAI `BaseTool` adapters, dedicated provider-request budget, controlled context-overflow policy, sanitized orchestration failure extraction, deterministic evidence verification, and bounded single-agent analytical investigation harness — technically complete, pending developer review/commit/merge).
- **Next milestone:** **Phase 3** — multi-agent investigation workflow (Investigation Planner, Data Analyst, Verification Analyst, Report Generator) orchestrated over the verified Phase 2 deterministic core, tool adapters, budgets, and evidence verification boundaries.
- **Free-tier-first development policy:** All automated tests run offline by default (`454` passing offline tests, `1` intentionally skipped opt-in live test). Live Gemini calls require explicit developer opt-in (`DATASENSE_RUN_LIVE_LLM_TESTS=true`), bounded output tokens, and synthetic non-sensitive inputs only.
- **Important scope note:** Passing offline tests and the developer-reported Phase 2.3.3 live smoke test (`gemini-3.5-flash-lite`) confirm deterministic offline foundations and minimal structured-output connectivity only—they do **not** establish live Gemini server-side acceptance of nested tool function schemas (unverified; no live test authorized), production readiness, analytical benchmark accuracy (Phase 5), Linux deployment parity, or public multi-tenant deployment security (`TD-008` process-level isolation remains mandatory in Phase 4).

## Backend dependency management and rollback

> **Verified platform scope:** Backend lockfiles (`backend/requirements.txt` and `backend/requirements-dev.txt`) are verified on **Windows (`win_amd64`) with Python 3.12.10 and `pip==26.3`**. Linux and macOS deployment lockfiles have **not** yet been verified.

### Reproducing the locked environment (fresh virtual environment)
Create a fresh Python 3.12.10 virtual environment and install directly from the committed lockfiles:

```powershell
py -3.12 -m venv backend\.venv
.\backend\.venv\Scripts\python.exe -m pip install --upgrade pip==26.3
# Runtime-only installation:
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
# Or full development + test installation (includes runtime lock via -r requirements.txt):
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements-dev.txt
.\backend\.venv\Scripts\python.exe -m pip check
```

### Regenerating lockfiles after intentional changes to `.in` files
Direct dependency inputs live in `backend/requirements.in` (runtime) and `backend/requirements-dev.in` (development). Do **not** treat `pip --report` JSON output as an installable lockfile. To regenerate both locks cleanly without polluting the active workspace:

1. Create a fresh temporary Python 3.12.10 virtual environment **outside** the repository and upgrade `pip==26.3`.
2. Install runtime inputs: `python -m pip install -r backend/requirements.in`, then run `python -m pip check`.
3. Export sorted `name==version` pins from `pip freeze --exclude-editable` (excluding `pip`) into `backend/requirements.txt`, preserving `; sys_platform == "win32"` markers on Windows-only packages (`colorama`, `pywin32`, or any newly added Windows-only distribution).
4. In the same temporary environment, install development inputs: `python -m pip install -r backend/requirements-dev.in`, then run `python -m pip check`.
5. Compute the disjoint set difference (packages added beyond `backend/requirements.txt`, excluding `pip`), verify zero version drift in runtime packages, and write `-r requirements.txt` followed by the sorted dev-only `name==version` pins to `backend/requirements-dev.txt`.
6. Verify clean-room reproducibility by installing `backend/requirements.txt` and `backend/requirements-dev.txt` into two fresh empty temporary virtual environments and running `pip check`, `pytest`, and `ruff`.

### Git-based rollback to the Phase 2.2 baseline (`b053db1`)
To roll the backend environment back to the verified Phase 2.2 pre-CrewAI dependency baseline (`b053db1`) without relying on any external scratch files:

```powershell
git checkout b053db1 -- backend/requirements.txt backend/requirements-dev.txt
Remove-Item -Recurse -Force backend\.venv
py -3.12 -m venv backend\.venv
.\backend\.venv\Scripts\python.exe -m pip install --upgrade pip==26.3
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements-dev.txt
.\backend\.venv\Scripts\python.exe -m pip check
```
