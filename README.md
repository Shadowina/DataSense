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

## Current milestone status (Phase 3 complete — Phase 3.7 accepted offline, merge into `main` pending)

- **Completed and tested offline (Phases 0–3):**
  - **Phase 0 & Phase 1 / 1.1:** Project foundations and deterministic CSV validation/profiling (`datasense.profiling`).
  - **Phase 2.1–2.4:** Hardened in-memory DuckDB analytical engine (`datasense.analytics`), fail-closed SQLGlot AST SQL validation (`datasense.validation`), centralized `LLMConfig` + CrewAI `1.15.45` / native `google-genai==1.65.0` privacy runtime and provider-request budget (`datasense.llm`), framework-independent analytical tool core + all six least-privilege CrewAI `BaseTool` adapters (`datasense.tools`), and the preserved Phase 2 single-agent analytical investigation harness (`run_analytical_investigation()`, retained as Baseline A for Phase 5 evaluation).
  - **Phase 3 (Complete — 3.1–3.6 committed through `a19480a`; 3.7 accepted offline; commit and merge into `main` pending):** Four-agent Flow-first analytical engine (`run_multi_agent_investigation()` in `datasense.orchestration`) orchestrating **Investigation Planner** (`tools=[]`), **Data Analyst** (least-privilege subset of the 6 approved tools + deterministic claim-level verification), **Verification Analyst** (`tools=[]`, non-overridable deterministic verification + bounded re-analysis admission), and **Report Generator** (`tools=[]`, fail-closed `ChartSpec` validation, neutral authoritative titles/labels segregated from `unverified_commentary`, and zero-SDK deterministic non-answer assembly) over a strictly acyclic CrewAI Flow DAG with a shared global provider budget (`1..30`, provisional default `16`), atomic `StageScopedProviderBudget` stage ceilings and mandatory downstream reserves, conservative Round 2 admission threshold (`8 = 4 + 2 + 2`), hard maximum of `2` analytical rounds (`1` re-analysis), `180.0s` cooperative workflow deadline, and independent `60.0s` cooperative analytical tool-context deadline.
- **Technical handover & next proposed milestone:** See `docs/PROJECT_HANDOVER.md` for the complete self-contained technical handover. **Phase 4 (Proposed — Not Implemented)** will build the FastAPI `/api/v1` service (`docs/API_SPEC.md`), PostgreSQL persistence (`docs/DATABASE_SCHEMA.md`), React + TypeScript frontend, and mandatory `TD-008` process-level analytical worker isolation.
- **Free-tier-first development policy:** All automated tests run offline by default (`527` passing offline tests, `1` intentionally skipped opt-in live smoke test, `0` warnings). Live Gemini calls require explicit developer opt-in (`DATASENSE_RUN_LIVE_LLM_TESTS=true`), bounded output tokens, and synthetic non-sensitive inputs only.
- **Important scope note:** Passing offline tests and the developer-reported Phase 2.3.3 live smoke test (`gemini-3.5-flash-lite`) confirm deterministic offline engine contracts and minimal structured-output connectivity only—they do **not** establish live Gemini server-side acceptance of nested tool function schemas (unverified; no live tool/multi-agent test authorized), production readiness, deployed status, analytical benchmark accuracy (Phase 5), Linux deployment parity, or public multi-tenant deployment security (`TD-008` process-level isolation and Phase 4 evidence access controls remain mandatory before public or multi-tenant deployment).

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
