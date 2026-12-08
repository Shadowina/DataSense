# DataSense — Technical Project Handover (Phase 3 Closure)

> **Purpose & Status Notice:** This document is the authoritative self-contained technical handover and source of truth for resuming DataSense development in a fresh session without relying on prior chat transcripts.
>
> **Implementation Status Taxonomy (used consistently throughout this document):**
> - **Implemented and tested (offline):** Built in `backend/src/datasense/` and verified by automated offline deterministic and mocked-SDK integration tests on Windows (`win_amd64`, Python `3.12.10`).
> - **Implemented but not live-model validated:** Real pinned `crewai==1.15.45` + native `google-genai==1.65.0` code paths tested offline with mocked external `google.genai.Client` only. No live Gemini API calls have been executed for Phase 2.4 tools or Phase 3 multi-agent stages; live Gemini server-side acceptance of nested tool function schemas and real-model analytical accuracy remain **unvalidated**.
> - **Proposed:** Designed or specified for future milestones (Phase 4 API/DB/UI/worker isolation, Phase 5 benchmarking, Phase 6 deployment) and **not implemented**.
> - **Deferred:** Intentionally postponed engineering improvements tracked in `docs/TECHNICAL_DEBT.md`.
> - **Outstanding security requirements:** Mandatory hardening gates (especially `TD-008` OS/process-level execution isolation and Phase 4 access controls) required before public or multi-tenant deployment.
>
> **Acceptance & Branch Status:** Phase 3 implementation (`3.1`–`3.7`) is **complete**, reviewed and accepted offline (`527` passed, `1` intentionally skipped, `0` reported pytest warnings; in-process CrewAI emits `13` upstream deprecation warnings), committed (`db87632` for Phase 3.7), pushed, and merged into `main` via **PR #5** at `9477c44`. **Phase 4.1A** (read-only repository audit) is **accepted**; **Phase 4.1B** (application architecture & documentation on `docs/phase-4-application-design`) is **current (pending review)**; Phases **4.2–4.9** remain **Proposed (Not Implemented)**. DataSense is **not** production-ready, Linux-verified, live-tool/multi-agent validated, or proven secure for untrusted public multi-tenant execution (`TD-008` remains **Open**).

---

## 1. Project Vision and MVP Scope

DataSense is a portfolio-quality autonomous tabular data analysis assistant: a user uploads a CSV dataset, asks a natural-language analytical question, and receives a deterministically verified, evidence-backed report with validated chart specifications and a sanitized execution trace.

### Core Engineering Principles
1. **Deterministic computation over LLM prose:** Profiling, statistical calculations, SQL validation, DuckDB execution, claim verification, and chart data extraction are performed strictly by deterministic Python and DuckDB code—never by LLM guesses.
2. **Flow-first bounded multi-agent orchestration:** A CrewAI `Flow` owns lifecycle state, atomic transitions, deterministic inter-stage validation gates, budgets, and failure sanitization. Each agent stage executes as an isolated, single-agent, single-task sequential `Crew` with least-privilege permissions.
3. **Untrusted-input discipline:** Uploaded CSV files, column headers, cell values, user questions, generated SQL, and all LLM structured outputs are treated as untrusted data until deterministically validated.
4. **Reproducible evidence & narrative separation:** Every accepted factual finding links to an authoritative DuckDB `EvidenceRecord`. Model-generated prose (`unverified_commentary`, `unverified_presentation`) is structurally segregated from authoritative verified facts.
5. **Free-tier-first development policy:** All automated tests run offline by default with zero external network access. Live Gemini calls require explicit developer authorization (`DATASENSE_RUN_LIVE_LLM_TESTS=true`), bounded output tokens, and synthetic non-sensitive inputs only.

### MVP Scope vs. Explicit Non-Goals
- **MVP Scope:** Single-user, single-CSV exploratory analysis; deterministic CSV validation & profiling; isolated DuckDB analytical engine with allowlisted read-only SQL; 4-agent CrewAI Flow (`Investigation Planner`, `Data Analyst`, `Verification Analyst`, `Report Generator`); evidence-backed reports, validated `ChartSpec`s, and sanitized execution traces; *(Proposed Phase 4)* FastAPI backend, PostgreSQL persistence, isolated analytical worker (`TD-008`), and React + TypeScript frontend.
- **Explicit Non-Goals (First Release):** Excel/PDF ingestion, multi-file joins, predictive model training, scheduled reports, arbitrary LLM-generated Python execution, unrestricted SQL/database access, autonomous external actions, multi-tenant enterprise administration, or claims of production-grade security prior to security review and `TD-008` worker isolation.

---

## 2. Current Development Status

| Area | Status | Evidence / Notes |
|---|---|---|
| Phase 0 — Project foundations | **Implemented and tested** | Committed & merged into `main`. |
| Phase 1 / 1.1 — Deterministic CSV profiling | **Implemented and tested** | Committed & merged into `main`. Independent of CrewAI, LLMs, DuckDB, FastAPI, PostgreSQL. |
| Phase 2.1 — Hardened DuckDB analytical engine | **Implemented and tested** | Committed & merged into `main`. Single-pass `ProfiledDataset`, locked in-memory DuckDB, `datasense.query.v2`. |
| Phase 2.2 — SQLGlot AST SQL safety & validation | **Implemented and tested** | Committed & merged into `main`. 59-node positive allowlist, 15 error codes, `datasense.query.v3`, `TD-007` mitigated. |
| Phase 2.3 — CrewAI + native Gemini integration & smoke Crew/Flow | **Implemented and tested** *(minimal live smoke verified once in 2.3.3 on `gemini-3.5-flash-lite`)* | Merged via PR #3 (`653034c`). Live smoke verified minimal structured-output connectivity only (not production readiness). |
| Phase 2.4 — Analytical tool core, 6 CrewAI adapters, provider budget, single-agent harness | **Implemented and tested (offline); Implemented but not live-model validated** | Merged via PR #4 (`8ed9ca4`). Single-agent `run_analytical_investigation()` preserved intact for Phase 5 Baseline A. |
| Phase 3.1 — Multi-agent architecture & workflow contracts | **Implemented (docs); merged into `main`** | Committed (`ebe7ade`), merged into `main` via PR #5 (`9477c44`). |
| Phase 3.2 — Investigation Planner & deterministic plan validator | **Implemented and tested (offline); Implemented but not live-model validated** | Committed (`715ea12`), merged into `main` via PR #5 (`9477c44`). Zero-tool Planner, value-minimized `BoundedDatasetContext`, Kahn DAG validator. |
| Phase 3.3 — Data Analyst & deterministic claim-level verification | **Implemented and tested (offline); Implemented but not live-model validated** | Committed (`bc713e5`), merged into `main` via PR #5 (`9477c44`). Least-privilege stage tools, composite `(round_number, finding_id)`, Phase 2 `1e-9`/`1e-6` tolerance parity. |
| Phase 3.4 — Verification Analyst & bounded re-analysis policy | **Implemented and tested (offline); Implemented but not live-model validated** | Committed (`679724f`), merged into `main` via PR #5 (`9477c44`). Zero-tool Verifier, authoritative handoff revalidation, deterministic Round 2 admission policy. |
| Phase 3.5 — Report Generator & evidence-backed report/chart assembly | **Implemented and tested (offline); Implemented but not live-model validated** | Committed (`1b6ac6e`), merged into `main` via PR #5 (`9477c44`). Zero-tool Reporter, fail-closed `ChartSpec`, detached `get_chart_data()`, zero-SDK deterministic non-answer path. |
| Phase 3.6 — Integrated Multi-Agent CrewAI Flow & stage-scoped budgets | **Implemented and tested (offline); Implemented but not live-model validated** | Committed (`a19480a`), merged into `main` via PR #5 (`9477c44`). Acyclic Flow DAG, `StageScopedProviderBudget`, `run_multi_agent_investigation()`. |
| Phase 3.7 — Integration closure, serialization verification, & handover | **Implemented and tested (offline); merged into `main`** | Committed (`db87632`), Phase 3 merged into `main` via PR #5 (`9477c44`). Traceability matrix, ambiguity closure, JSON serialization verification, offline Demos A–D, & `docs/PROJECT_HANDOVER.md`. |
| Phase 4 — Full-Stack Application Integration (`4.1`–`4.9`) | **In Progress (`4.1A` Accepted, `4.1B` Current Doc Milestone; `4.2`–`4.9` Proposed)** | Canonical design in `docs/FULL_STACK_APPLICATION_DESIGN.md`. **Outstanding security requirement:** `TD-008` (isolating both profiling and analysis) remains **Open** and mandatory before untrusted execution. |
| Phase 5 — Synthetic retail benchmark & baseline evaluation | **Proposed (Not Implemented)** | Compares deterministic baseline vs. Phase 2 single-agent vs. Phase 3 multi-agent. |
| Phase 6 — Containerized deployment & portfolio presentation | **Proposed (Not Implemented)** | Docker/CI, managed PostgreSQL, private object storage, secret manager. |

---

## 3. Repository Structure and Important Source Paths

```text
Datasense/
├── README.md
├── .env.example
├── .gitignore
├── docs/
│   ├── AGENT_DESIGN.md                   # Four-agent roles, Flow responsibilities, smoke/harness boundary
│   ├── AGENT_INSTRUCTIONS.md             # Working protocol and engineering rules
│   ├── ANALYTICAL_TOOL_DESIGN.md         # Phase 2.4 tool architecture & CrewAI 1.15.45 probes
│   ├── API_SPEC.md                       # [PROPOSED] Phase 4 FastAPI /api/v1 contract
│   ├── ARCHITECTURE.md                   # End-to-end implemented & proposed system architecture
│   ├── DATABASE_SCHEMA.md                # [PROPOSED] Phase 4 PostgreSQL schema & durable queue proposal
│   ├── FULL_STACK_APPLICATION_DESIGN.md  # [PROPOSED] Canonical Phase 4 architecture, ADRs, TD-008, gateway, queue, auth, UI
│   ├── IMPLEMENTATION_PLAN.md            # Authoritative 7-phase roadmap (Phase 0..6; Phase 4.1..4.9)
│   ├── MULTI_AGENT_WORKFLOW_DESIGN.md    # Phase 3 architecture, contracts, & budget/state design
│   ├── PROJECT_HANDOVER.md               # This technical handover document
│   ├── PROJECT_SPEC.md                   # Product & technical specification
│   ├── TECHNICAL_DEBT.md                 # Active TD-001..TD-010 (TD-006 resolved) & engine limits
│   └── TESTING_AND_EVALUATION.md         # Automated test inventory, live caveat, Phase 5 benchmark plan
└── backend/
    ├── pyproject.toml                    # Pytest & Ruff config (no warning suppression)
    ├── requirements.in / requirements-dev.in
    ├── requirements.txt / requirements-dev.txt  # 133 verified Windows Python 3.12.10 pins
    ├── src/datasense/
    │   ├── profiling/                    # Phase 1: config, exceptions, loader, models, profiler
    │   ├── analytics/                    # Phase 2.1: config, exceptions, materializer, models, operations, session
    │   ├── validation/                   # Phase 2.2: config, exceptions, models, policy, validator
    │   ├── llm/                          # Phases 2.3.2, 2.4.5, 3.6: config, exceptions, runtime, factory, budget
    │   ├── tools/                        # Phases 2.4.2–2.4.4: config, exceptions, schemas, context, serializer, executors, analytical_tools
    │   └── orchestration/                # Phases 2.3.3–2.4.5 & 3.2–3.6:
    │       ├── exceptions.py             # Sanitized Orchestration* exception hierarchy
    │       ├── models.py                 # Phase 2.3.3–2.3.4 smoke models + FlowFailureInfo
    │       ├── smoke_crew.py / smoke_flow.py  # Phase 2.3 integration smoke components
    │       ├── investigation_models.py   # Phase 2.4.5 shared claim/finding/question models & tolerances
    │       ├── evidence_verifier.py      # Deterministic verify_candidate_output (P2) & verify_candidate_analysis_claims (P3)
    │       ├── analytical_harness.py     # Preserved Phase 2.4.5 single-agent Flow (Baseline A for Phase 5)
    │       ├── planning_models.py        # Phase 3.2 BoundedDatasetContext & planning models
    │       ├── plan_validator.py         # Phase 3.2–3.3 deterministic plan validator, revalidator & stage tool derivation
    │       ├── planner_stage.py          # Phase 3.2 zero-tool Investigation Planner Crew stage
    │       ├── analysis_models.py        # Phase 3.3 CandidateAnalysisOutput, IndexedVerifiedFinding, metrics
    │       ├── analyst_stage.py          # Phase 3.3 least-privilege native-tool Data Analyst Crew stage
    │       ├── verification_models.py    # Phase 3.4 composite FindingRef, assessment, admission, config models
    │       ├── verification_policy.py    # Phase 3.4 handoff revalidation, assessment validation, Round 2 admission
    │       ├── verifier_stage.py         # Phase 3.4 zero-tool Verification Analyst Crew stage
    │       ├── report_models.py          # Phase 3.5 FinalAnalyticalReport, ChartSpec, segregated commentary
    │       ├── report_validator.py       # Phase 3.5–3.6 handoff revalidation, ChartSpec & report assembly, non-answer builders
    │       ├── reporter_stage.py         # Phase 3.5 zero-tool Report Generator Crew stage
    │       ├── workflow_models.py        # Phase 3.6 MultiAgentWorkflowConfig/State/Metrics, state machine
    │       └── multi_agent_flow.py       # Phase 3.6 acyclic MultiAgentInvestigationFlow & run_multi_agent_investigation()
    └── tests/                            # 37 test modules (527 passing offline tests + 1 skipped opt-in live test)
```

---

## 4. Actual Environment and Pinned Technology Stack

- **Verified Platform Scope:** **Windows (`win_amd64`), Python `3.12.10`, `pip==26.3`**. Linux and macOS lockfiles and runtime deployment parity have **not** yet been verified (deferred to Phase 4/6).
- **Dependency Lockfiles (`133` total unchanged pins):**
  - `backend/requirements.txt`: `129` pinned runtime distributions (preserving `; sys_platform == "win32"` markers on Windows-only packages).
  - `backend/requirements-dev.txt`: `-r requirements.txt` + `4` dev-only pins (`iniconfig==2.3.1`, `pluggy==1.7.0`, `pytest==9.2.0`, `ruff==0.17.6`).
- **Key Pinned Libraries:**
  - `crewai==1.15.45` (`crewai[google-genai]`, native provider without LiteLLM or Vertex AI)
  - `google-genai==1.65.0`
  - `pydantic==2.12.5` / `pydantic_core==2.41.5`
  - `duckdb==2.0.1`
  - `sqlglot==30.35.0`
  - `pandas==3.1.1`
  - `python-dotenv==1.2.4`
  - `pytest==9.2.0`, `ruff==0.17.6`
- **Virtual Environment:** Located at `backend\.venv\Scripts\python.exe` (never commit `backend\.venv`). Reproduce via instructions in `README.md`.

---

## 5. Accepted Milestone History

| Milestone | Commit / Ref | Summary |
|---|---|---|
| Phase 0–2.2 | `b053db1` (rollback ref) | Foundations, CSV profiling (1/1.1), DuckDB analytical engine (2.1), SQLGlot AST validation (2.2) — `255` tests. |
| Phase 2.3.2–2.3.5 | `49a9bad`, `20c0d35`, `77e650a`, `a6a79eb` -> merged `653034c` (PR #3) | CrewAI `1.15.45` + native `google-genai==1.65.0`, `datasense.llm`, smoke Crew/Flow, developer live smoke on `gemini-3.5-flash-lite`, deprecation-warning root-cause confirmation — `356` offline tests + `1` skipped live. |
| Phase 2.4.1–2.4.5 | `0d14792`, `790393b`, `c269f51`, `f702ea1`, `6b2f7f0` -> merged `8ed9ca4` (PR #4) | Compatibility probes, deterministic tool core, 6 CrewAI `BaseTool` adapters, `ProviderRequestBudget`, fail-fast context overflow, deterministic `verify_candidate_output()`, single-agent `run_analytical_investigation()` — `454` offline tests + `1` skipped live. |
| Phase 3.1 | `ebe7ade` | Multi-agent architecture, CrewAI Flow mechanics inspection, `docs/MULTI_AGENT_WORKFLOW_DESIGN.md`. |
| Phase 3.2 | `715ea12` | Investigation Planner, value-minimized `BoundedDatasetContext`, Kahn DAG validator — `469` offline tests. |
| Phase 3.3 | `bc713e5` | Data Analyst stage, independent plan revalidation, least-privilege stage tools, claim-level verification — `480` offline tests. |
| Phase 3.4 | `679724f` | Verification Analyst stage, authoritative handoff revalidation, composite `FindingRef`, Round 2 admission policy — `492` offline tests. |
| Phase 3.5 | `1b6ac6e` | Report Generator stage, `AcceptedFindingsBundle`, fail-closed `ChartSpec`, detached `get_chart_data()`, zero-SDK deterministic non-answer assembly — `507` offline tests. |
| Phase 3.6 | `a19480a` | Acyclic `MultiAgentInvestigationFlow`, `StageScopedProviderBudget`, `run_multi_agent_investigation()`, Planner non-answer short-circuit, atomic `_claim_lock` guards, cooperative deadlines — `526` offline tests. |
| Phase 3.7 | `db87632` -> Phase 3 merged `9477c44` (PR #5) | Integration traceability matrix, Scenario 15/16/post-`COMPLETED` runner closure, application-facing JSON serialization verification (`527` offline tests, `1` skipped, `0` warnings), offline Demonstrations A–D, documentation closure, and `docs/PROJECT_HANDOVER.md`. |

---

## 6. Current Branch and Committed HEAD

- **Phase 3 Baseline Branch & Committed HEAD (`main` / local `origin/main`):** `9477c44` (`Merge pull request #5 from Shadowina/feature/multi-agent-workflow`; remote GitHub currency not independently verified during offline audit)
- **Phase 3.7 Commit (on `feature/multi-agent-workflow`):** `db87632` (`test: finalize multi-agent integration and project handover`)
- **Active Documentation Branch (Phase 4.1B):** `docs/phase-4-application-design` (branched from `9477c44`)
- **Repository Status:** Phase 3 (`3.1`–`3.7`) is complete, accepted offline, committed, and merged into `main` via **PR #5** (`9477c44`). Phase 4.1A (audit) is accepted; Phase 4.1B (documentation-only design alignment) is pending review; Phase 4.2–4.9 implementation has not started.

---

## 7. Implemented Architecture and Component Responsibilities

### Dependency Direction (Strictly Acyclic, Zero Eager Framework Imports)
```text
profiling ──▶ analytics ──▶ validation ──▶ tools ──▶ orchestration
                                                        ▲
                                                       llm
```
Importing `datasense.profiling`, `datasense.analytics`, `datasense.validation`, `datasense.llm`, `datasense.tools`, or `datasense.orchestration` **never** imports `crewai` or `google.genai`, never reads credentials, never writes to disk, and never initiates network calls.

### Component Responsibilities
- **`datasense.profiling`:** Bounded RFC-4180 CSV ingestion (`load_csv`), public deterministic profiler (`profile_csv`), conservative type inference, exact Python `int` bounds, scaled float stats, missingness/duplicate/warning analysis. *(Internal single-pass helper `load_and_profile_csv` and `ProfiledDataset` live in `datasense.profiling.profiler` and are NOT public exports in `datasense.profiling.__all__`; Phase 4 workers use public `profile_csv()` and `AnalyticalSession.from_csv()`.)*
- **`datasense.analytics`:** Caller-owned `AnalyticalSession` wrapping a dedicated `:memory:` DuckDB `2.0.1` connection hardened and configuration-locked before data materialization; five trusted analytical operations (`inspect_schema`, `count_rows`, `grouped_aggregation`, `filtered_descriptive_stats`, `pearson_correlation`); `EvidenceRecord` (`datasense.query.v2`).
- **`datasense.validation`:** Fail-closed SQLGlot DuckDB AST allowlist (`59` node classes + strict per-node argument keys), schema/type/derived-integer precision validation, comment-free canonical SQL round-trip verification, and `execute_validated_sql(session, sql)` (`datasense.query.v3`).
- **`datasense.llm`:** Sanitized frozen `LLMConfig` (`from_env`/`from_mapping`), idempotent pre-import CrewAI privacy/storage initialization (`initialize_crewai_runtime`), native `GeminiCompletion` factory (`build_crewai_llm`), thread-safe global `ProviderRequestBudget` (`1..30`) + atomic `StageScopedProviderBudget`, and fail-fast `LLMContextOverflowError` proxy.
- **`datasense.tools`:** Framework-independent deterministic tool core (`AnalyticalToolContext`, `ToolExecutionConfig`, strict schemas, atomic total/per-tool/canonical-duplicate/cooperative-wall-clock budgets, defensive-snapshot evidence store, UTF-8 byte-bounded precision-preserving serializer) plus lazy CrewAI `BaseTool` adapters (`build_analytical_tools`, native function calling required, ReAct fallback blocked fail-closed).
- **`datasense.orchestration`:**
  - **Production 4-agent workflow (`run_multi_agent_investigation`):**
    1. **Investigation Planner (`tools=[]`):** Produces `CandidateInvestigationPlan` from value-minimized `BoundedDatasetContext` (zero raw rows, zero category values) -> validated deterministically via Kahn DAG sort into `ValidatedInvestigationPlan`. Short-circuits `needs_clarification`/`unsupported` directly to deterministic non-answer `FinalAnalyticalReport`.
    2. **Data Analyst (least-privilege subset of 6 approved tools):** Executes independently revalidated plan on workflow-owned `AnalyticalToolContext` -> deterministic claim-level `verify_candidate_analysis_claims()` separates accepted `IndexedVerifiedFinding`s (`(round_number, finding_id)`) from sanitized `ClaimRejectionRecord`s.
    3. **Verification Analyst (`tools=[]`):** Evaluates relevance, methodology, completeness, causal restraint, and gaps over authoritatively revalidated findings (never overrides deterministic factual verification) -> deterministic `evaluate_reanalysis_admission()` admits at most 1 bounded Round 2 only when budget, tool, evidence, time, and round limits permit.
    4. **Report Generator (`tools=[]`):** Produces structured commentary & optional `CandidateChartSpec`s over accepted findings only -> deterministic `validate_and_assemble_report()` validates charts fail-closed and segregates authoritative fields from `unverified_commentary`. Defaults to zero-SDK deterministic non-answer assembly when `INSUFFICIENT_EVIDENCE` has zero accepted findings.
  - **Preserved Phase 2 single-agent harness (`run_analytical_investigation`):** Kept untouched as Baseline A for Phase 5 evaluation.

---

## 8. Actual Public Engine Interfaces

> **FastAPI Readiness Confirmation:** Future Phase 4 FastAPI/worker integration depends **exclusively** on DataSense-owned Pydantic contracts and Python functions below—zero CrewAI runtime types (`Flow`, `Crew`, `Agent`, `Task`, `CrewOutput`, `BaseLLM`) or DuckDB connection handles cross the public boundary.

### Primary Entry Points
1. **CSV Profiling (`datasense.profiling`) & `AnalyticalSession` (`datasense.analytics`):**
   - `profile_csv(source: CSVSource, config: ProfilerConfig | None = None, *, source_name: str | None = None) -> DatasetProfile` (public profiling entrypoint for Phase 4 profiling workers).
   - `AnalyticalSession.from_csv(source: CSVSource, *, profiler_config: ProfilerConfig | None = None, analytics_config: AnalyticsConfig | None = None, source_name: str | None = None) -> AnalyticalSession` (`source` accepts file path or binary/text stream such as `io.BytesIO`, not raw CSV string; public entrypoint for Phase 4 analytical workers).
   - `AnalyticalSession.from_prepared(prepared: ProfiledDataset, *, analytics_config: AnalyticsConfig | None = None) -> AnalyticalSession` *(accepts internal `datasense.profiling.profiler.ProfiledDataset`, which is not exported in `datasense.profiling.__all__`; Phase 4 preserves public interfaces without promoting internal helpers)*.
   - Context manager (`with session:`), idempotent `close()`, read-only properties `is_closed`, `config`, `profile` (fresh copy), `dataset_fingerprint`, `schema` (defensive deep copy), `policy`.
   - **Private/Internal (NEVER expose to agents or API):** `_execute_trusted_sql`, `_conn`, `_prepared`.
2. **`LLMConfig`** (`datasense.llm`):
   - **Recommended public constructors (sanitized boundaries):**
     - `LLMConfig.from_env(environ: Mapping[str, str] | None = None, *, env_file: str | Path | None = None) -> LLMConfig`
     - `LLMConfig.from_mapping(data: Mapping[str, Any]) -> LLMConfig`
   - **Fields, defaults, and valid ranges:** `provider: Literal["gemini"] = "gemini"`, `model: str = "gemini-3.5-flash-lite"`, `api_key: SecretStr | None = None` (`exclude=True` in `model_dump`/`model_dump_json`; masked in `repr`/`str`), `temperature: float = 0.1` (`0.0..2.0`), `max_output_tokens: int = 1024` (`64..16384`), `timeout_seconds: float = 30.0` (`>0.0..300.0`).
   - **Environment variables read by `from_env()`:** `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY` *(required for workflow execution; no silent fallback to `GEMINI_API_KEY`, `GOOGLE_API_KEY`, or `OPENAI_API_KEY`)*, `LLM_TEMPERATURE`, `LLM_MAX_OUTPUT_TOKENS`, `LLM_TIMEOUT_SECONDS`. CrewAI privacy/runtime env vars managed by `initialize_crewai_runtime()`: `CREWAI_DISABLE_TELEMETRY=true`, `CREWAI_TRACING_ENABLED=false`, `OTEL_SDK_DISABLED=true`, `PYTHON_DOTENV_DISABLED=1`, `CREWAI_DISABLE_VERSION_CHECK=true`, `CREWAI_STORAGE_DIR` (optional override; must be explicit in deployed environments).
3. **`run_multi_agent_investigation`** (`datasense.orchestration`):
   ```python
   def run_multi_agent_investigation(
       session: AnalyticalSession,
       question: str | InvestigationQuestionInput,
       *,
       config: MultiAgentWorkflowConfig | None = None,
       llm_config: LLMConfig | None = None,
       storage_dir: str | Path | None = None,
       raise_on_failure: bool = False,
   ) -> MultiAgentWorkflowState
   ```
   - **Pre-flight errors (raised directly before CrewAI import or context binding):** `OrchestrationInputError` (bad `session`, closed session, bad `raise_on_failure`, bad `question`/`config`/`llm_config`, active `AnalyticalToolContext` already bound), `LLMConfigurationError` (invalid env config or missing `LLM_API_KEY`).
   - **Success return:** Defensive deep-copy `MultiAgentWorkflowState` with `status == MultiAgentWorkflowStatus.COMPLETED`, validated `report: FinalAnalyticalReport`, reconciled `metrics: MultiAgentExecutionMetrics`, `failure is None`, and defensive evidence/chart accessors (`state.get_evidence(eid)`, `state.get_chart_data(chart_id)`, `state.to_snapshot()`).
   - **Controlled failure behavior:** When `raise_on_failure=False` (default), returns a defensive deep-copy `MultiAgentWorkflowState` with `status == MultiAgentWorkflowStatus.FAILED`, sanitized `failure: FlowFailureInfo`, `report is None`, `0` retained evidence (`get_evidence(...) is None`), and reconciled `metrics`. When `raise_on_failure=True`, raises the sanitized `OrchestrationError`/`LLMError` (`__cause__ is None`, `__context__ is None`).
   - **Post-`COMPLETED` integrity / interruption propagation:** Even when `raise_on_failure=False`, a duplicate-execution or integrity exception raised *after* `COMPLETED` propagates `OrchestrationStateError` (never returns a stale `COMPLETED` state), and `KeyboardInterrupt`/`SystemExit` always propagate untouched after guaranteed `tool_context.release()`.
4. **`MultiAgentWorkflowConfig`** (`datasense.orchestration`): Frozen, `extra="forbid"`.
   - `provider_budget: ProviderRequestBudgetConfig` (`max_provider_requests` `1..30`, default **`16`**).
   - `tool_execution: ToolExecutionConfig` (`max_total_tool_calls=12`, `max_identical_calls=2`, `max_tool_wall_clock_seconds=60.0`, `max_evidence_records=12`, `max_total_evidence_bytes=8*1024*1024`).
   - Advisory stage ceilings (each `1..30`): Planner `2`, Analyst Rd 1 `6`, Verifier Rd 1 `2`, Analyst Rd 2 `4`, Verifier Rd 2 `2`, Reporter `2`.
   - Mandatory downstream reserves: `min_analyst_round1_requests=2` (`1..6`), `min_verifier_round1_reserve=2` (`1..4`), `min_verifier_round2_reserve=2` (`1..4`), `min_reporter_reserve=2` (`0..4`).
   - Rounds & iterations: `max_plan_steps=8` (`1..8`), `max_reanalysis_rounds=1` (`0..1`), `max_reanalysis_steps=4` (`1..6`), `planner_max_iter=3`, `analyst_round1_max_iter=8`, `analyst_round2_max_iter=5`, `verifier_max_iter=3`, `reporter_max_iter=3`.
   - Payload & chart controls: `max_context_payload_bytes=24_576`, `max_verification_input_bytes=32_768`, `max_report_input_bytes=32_768`, `max_charts=4` (`0..4`), `max_chart_points=100` (`2..500`), `max_chart_series=12` (`1..50`), `allow_truncated_chart_evidence=False`, `use_deterministic_report_when_no_accepted_findings=True`.
   - Tolerances & deadlines: `float_abs_tolerance=1e-9`, `float_rel_tolerance=1e-6`, `min_remaining_wall_clock_seconds=5.0`, `cooperative_workflow_deadline_seconds=180.0` (`5.0..600.0` or `None`).
   - Locked safety: `fail_fast_on_context_overflow: Literal[True] = True`.
5. **Key Output & Metrics Models (`datasense.orchestration`):**
   - `MultiAgentWorkflowState` (frozen; `to_snapshot()`, `get_evidence()`, `get_chart_data()`, `model_dump(mode="json")`).
   - `MultiAgentExecutionMetrics` & `StageExecutionSummary` (reconciled global vs. stage provider, tool-outcome, `tool_calls_by_tool`, and evidence counts).
   - `FinalAnalyticalReport` (frozen; `get_evidence()`, `get_chart_data()`, `model_dump(mode="json")`).
6. **Public Error Hierarchies:**
   - `datasense.profiling`: `ProfilingError`, `InvalidCSVError`, `EmptyDatasetError`, `FileSizeLimitExceededError`, `RowLimitExceededError`, `ColumnLimitExceededError`, `UnsupportedEncodingError`, `MalformedCSVError`.
   - `datasense.analytics`: `AnalyticsError`, `DatasetRegistrationError`, `SessionClosedError`, `QueryExecutionError`, `QueryTimeoutError`, `ResultLimitExceededError`, `UnsupportedOperationError`.
   - `datasense.validation`: `SQLValidationError` (`SQLValidationErrorCode` — 15 stable codes).
   - `datasense.llm`: `LLMError`, `LLMConfigurationError`, `LLMInitializationError`, `LLMProviderBudgetExceededError`, `LLMContextOverflowError`, `LLMProviderError`, `LLMTimeoutError`.
   - `datasense.orchestration`: `OrchestrationError`, `OrchestrationInputError`, `OrchestrationOutputError`, `OrchestrationPlanningError`, `OrchestrationVerificationError`, `OrchestrationBudgetExceededError`, `OrchestrationContextOverflowError`, `OrchestrationIntegrityError`, `OrchestrationStateError`, `OrchestrationAuthenticationError`, `OrchestrationRateLimitError`, `OrchestrationTimeoutError`, `OrchestrationProviderError`, `OrchestrationExecutionError`.
7. **Preserved Phase 2 Single-Agent Interface:** `run_analytical_investigation(session, question, *, config=None, llm_config=None, storage_dir=None, raise_on_failure=False) -> AnalyticalInvestigationFlowState` (untouched; Baseline A for Phase 5).
8. **Stable Public vs. Private/Internal Interfaces:** Treat package `__all__` exports as public. Do **not** couple Phase 4 code to private helpers (`_get_multi_agent_flow_class`, `_sanitize_workflow_error`, `AnalyticalSession._execute_trusted_sql`, `GeminiCompletion._client`, `Flow._state`, `_skip_auto_memory`).

---

## 9. End-to-End Workflow and State Transitions

### Acyclic CrewAI Flow DAG (`MultiAgentInvestigationFlow`)
```text
PENDING ──▶ PLANNING ──┬──(executable)──▶ ANALYZING (Rd 1) ──▶ VERIFYING (Rd 1)
                       │                                            │
                       │                        ┌──(admitted, cap=1)┴──(accept/denied/insufficient)──┐
                       │                        ▼                                                    │
                       │                  REANALYZING (Rd 2) ──▶ VERIFYING (Rd 2, no further loops) ─┤
                       │                                                                             ▼
                       └──(needs_clarification / unsupported: 0 tools, 0 extra SDK)──────────▶   REPORTING
                                                                                                     │
                                                                                                     ▼
                                                                                                 COMPLETED
(Any fatal error from any non-terminal state ──▶ FAILED with sanitized FlowFailureInfo, report=None, 0 evidence)
```

### Technical vs. Semantic Status Separation
- **Technical Lifecycle (`MultiAgentWorkflowStatus`):** `pending`, `planning`, `analyzing`, `verifying`, `reanalyzing`, `reporting`, `completed`, `failed`.
- **Semantic Answerability (`ReportAnswerStatus` + `ReportAnswerCompleteness`, present on `COMPLETED` reports only):**
  - `answered` + `complete` or `partial`
  - `insufficient_evidence` + `insufficient` *(may carry accepted partial findings via model-assisted Reporter, or zero findings via zero-SDK deterministic non-answer assembly)*
  - `needs_clarification` + `insufficient` *(Planner short-circuit: `rounds_analyzed=0`, `effective_verification_decision=None`, `0` tools, `0` extra SDK calls)*
  - `unsupported` + `insufficient` *(Planner short-circuit: `rounds_analyzed=0`, `effective_verification_decision=None`, `0` tools, `0` extra SDK calls)*
- **Duplicate-Execution Protection:** `_claim_lock: threading.Lock` + compound atomic `_claim_node_once()`, `_claim_reporting_and_finalization_once()`, and `_claim_node_and_finalization_once()` reject duplicate stage/reporting/finalization deliveries with `OrchestrationStateError`.

---

## 10. Deterministic Analytical and Verification Boundaries

- **DuckDB Hardening:** `:memory:` connection per `AnalyticalSession`, `enable_external_access=false`, `python_enable_replacements=false`, all extension loading/installation disabled, `TimeZone='UTC'`, `memory_limit='256MB'` (buffer manager only), `threads=2`, `max_temp_directory_size='0B'`, `lock_configuration=true` verified *before* dataset insertion.
- **SQL Policy (`datasense.validation`):** Single read-only `SELECT` over the single registered table only; `59`-class positive AST allowlist + strict per-node argument allowlist; blocks multi-statement, DDL/DML, `PRAGMA`/`SET`/`COPY`/`ATTACH`/`LOAD`, `JOIN`, CTEs, subqueries, `UNION`, window functions, `CAST`, `OFFSET`, non-deterministic functions; comment-free canonical round-trip validation before execution.
- **Numerical Precision & Lossless Serialization:**
  - Statistical boundary (`±2^53`): integer columns outside `±2^53` and derived integer `+`/`-`/`*`/`SUM(INT)` block float-cast stats (`AVG`, `MEDIAN`, `STDDEV`, `QUANTILE_CONT`, `CORR`) while keeping exact `COUNT`/`MIN`/`MAX`/`SUM`.
  - JSON boundary (`±(2^53 - 1)`): integer columns exceeding JS safe integer range serialize uniformly as `exact_int_string`; DuckDB `Decimal` serializes as `decimal_string`; non-finite floats serialize as `null` with warnings; `DATE` -> `iso_date`, `TIMESTAMPTZ` -> UTC `iso_datetime`.
- **Claim-Level Verification (`evidence_verifier.py`):** Verifies `scalar_value`, `tabular_cell`, and `top_ranked_cell` (enforcing non-truncated evidence, matching primary SQLGlot `ORDER BY`, non-`LIMIT 1` tie visibility, strict non-tied rank-1, explicit `RankingScope`) against authoritative unclipped `EvidenceRecord`s. Finite-float comparison uses `DEFAULT_FLOAT_ABS_TOLERANCE = 1e-9` and `DEFAULT_FLOAT_REL_TOLERANCE = 1e-6` (provisional policy; exact ints, `exact_int_string`, and `decimal_string` require exact match).
- **Non-Overridable Verification Separation:** The Verification Analyst LLM evaluates relevance, methodology, completeness, causal restraint, and gaps; it can **narrow** accepted findings or recommend at most 1 re-analysis round, but can **never** override deterministic rejections or alter `verified_value`/`evidence_id`.
- **Authoritative vs. Unverified Content Separation:** Neutral application-owned `report_title`, `verified_findings`, `evidence_records`, `validated_chart_specs` (with neutral `authoritative_title`/`authoritative_*_label`), `data_quality_observations`, and `deterministic_limitations` are strictly separated from `unverified_commentary: UnverifiedReportCommentary` (including `suggested_title`) and `ChartSpec.unverified_presentation`.

---

## 11. Provider, Tool, Evidence, and Time Budgets

| Resource | Default | Configurable Range | Scope & Enforcement Notes |
|---|---|---|---|
| Global provider SDK requests | **`16`** | `1..30` | Single atomic `ProviderRequestBudget` wrapping `GeminiCompletion._client` across all stages, retries, `_structured_final_answer`, `Converter`, and `count_tokens`. Counts reachable SDK invocations—**not** measured provider billing cost. |
| Advisory stage ceilings | `2 / 6 / 2 / 4 / 2 / 2` | `1..30` each | Planner / Analyst Rd 1 / Verifier Rd 1 / Analyst Rd 2 / Verifier Rd 2 / Reporter. Dynamically capped by `min(ceiling, max(0, global_remaining - downstream_reserve))`. |
| Mandatory downstream reserves | Analyst Rd 1: `4` (`min_use=2`); Verifier Rd 1: `2`; Analyst Rd 2: `4`; Verifier Rd 2: `2`; Planner/Reporter: `0` | Verifier `1..4`, Reporter `0..4`, Min Analyst Rd 1 `1..6` | Enforced atomically under root lock via `StageScopedProviderBudget`. `max_provider_requests=1` still allows Planner clarification/unsupported short-circuits; zero-SDK deterministic non-answer Reporter succeeds with `0` remaining settled requests. |
| Conservative Round 2 admission threshold | **`8`** (`4 + 2 + 2`) | Derived from `analyst_round2_max + min_verifier_round2_reserve + min_reporter_reserve` | Synchronized with Phase 3.4 `VerifierStageConfig`. Reduced Round 2 allocations are **not** admitted by default; cleanly denied with mandatory limitation. |
| Analytical rounds | Max **`2`** (`1` re-analysis) | `max_reanalysis_rounds` `0..1` | Enforced structurally by acyclic Flow DAG and policy gate. |
| Tool calls & duplicates | `12` total, `2` identical | `ToolExecutionConfig` | Shared across Data Analyst Rd 1 & Rd 2 without reset; failed admitted attempts consume budget; SQLGlot canonical duplicate keys for SQL. |
| Evidence store | `12` records, `8 MiB` JSON | `ToolExecutionConfig` | Bounded defensive-snapshot store; zero dangling `evidence_id`s; `16 KiB` UTF-8 LLM preview cap. |
| Cooperative tool-context clock | **`60.0s`** | `ToolExecutionConfig.max_tool_wall_clock_seconds` | Independent cooperative `time.monotonic()` clock checked before/during tool admission; DuckDB per-query cooperative `connection.interrupt()` (`15.0s`). |
| Cooperative workflow deadline | **`180.0s`** | `5.0..600.0` or `None` | Evaluated at stage boundaries (before/after each stage and before publishing `COMPLETED`). **Not** hard OS termination (`TD-008` mandatory in Phase 4). |

---

## 12. Error Handling and Resource Ownership

- **Ownership:** Caller owns `AnalyticalSession` (never closed by the engine). `run_multi_agent_investigation()` creates exactly one `AnalyticalToolContext` and one global `ProviderRequestBudget` per run and guarantees exact-once `tool_context.release()` in `finally:` on every exit path (`COMPLETED`, `FAILED`, `KeyboardInterrupt`, `SystemExit`, post-`COMPLETED` error).
- **Sanitization:** All controlled failures map onto fixed canonical messages and allowlisted reason/detail keys in `FlowFailureInfo` and raised `Orchestration*`/`LLM*` exceptions (`__cause__ is None`, `__context__ is None`). `TaskOutput.tool_failures` is extracted strictly into allowlisted `SanitizedToolFailureSummary` fields (stripping raw `tool_args` and raw `details`).
- **Failed State Privacy:** `FAILED` states retain `report=None` and **zero** `EvidenceRecord` snapshots (`state.get_evidence(...)` returns `None`).
- **Corrupt State Discipline:** Bypass-constructed or corrupted states are never silently repaired or forced into `FAILED`.

---

## 13. Report, Finding, Evidence, and Chart Contracts

- **`FinalAnalyticalReport`:** Carries neutral `report_title`, `question`, `dataset_fingerprint`, `dataset_profile_id`, `rounds_analyzed` (`0..2`), `effective_verification_decision` (`None` on Planner short-circuits), `answer_status`, `answer_completeness`, `report_generation_mode` (`"model_assisted"` | `"deterministic_non_answer"`), `verified_findings: tuple[IndexedVerifiedFinding, ...]`, 1-to-1 aligned `evidence_references` and `evidence_records`, `validated_chart_specs: tuple[ChartSpec, ...]`, `data_quality_observations`, `deterministic_limitations`, `unverified_commentary: UnverifiedReportCommentary`, and `report_verification_notice`.
- **Composite Finding Identity:** Each finding is uniquely addressed across rounds by `(round_number, finding_id)` (e.g., `(1, "F1")`, `(2, "F1")`).
- **`ChartSpec` (`bar`, `line`, `scatter`):** Zero embedded data arrays; validated fail-closed against authorized `EvidenceRecord`s (numeric Y, numeric scatter X, explicit SQLGlot `ORDER BY` + strictly increasing series for `line`, unique bar categories, non-finite rejection, explicit NULL counts, default rejection of engine-truncated evidence). Data is extracted strictly on demand via detached `report.get_chart_data(chart_id)` / `state.get_chart_data(chart_id)`.
- **JSON Serialization & Phase 4 Obligations:**
  - Verified lossless via `state.model_dump(mode="json")` + `json.dumps(..., allow_nan=False)` + `MultiAgentWorkflowState.model_validate(...)` round-trip across all six terminal outcomes (complete, partial, clarification, unsupported, insufficient evidence, failed), preserving `iso_date`, UTC `iso_datetime`, `exact_int_string`, `decimal_string`, `null`, finite `float`, enums, and composite round refs with zero runtime/secret leakage.
  - **Phase 4 safe rendering requirement:** Charts with `precision_sensitive=True` carry exact string values (`exact_int_string`/`decimal_string`) that must **not** be naively coerced to JavaScript IEEE-754 `Number` in the React frontend.
  - **Phase 4 evidence access-control requirement:** Authoritative `EvidenceRecord` snapshots inside completed reports may contain sensitive dataset values (such as categorical labels or filtered cells); dataset ownership, authorization, redaction, and safe evidence access are mandatory Phase 4 responsibilities.

---

## 14. Test Baseline and Reproducible Verification Commands

### Current Offline Baseline (Phase 3 Complete — Merged into `main` via PR #5 at `9477c44`)
- **Offline tests:** **`527` passing**, **`1` intentionally skipped** (`test_live_gemini_dataset_assessment_smoke`, opt-in via `DATASENSE_RUN_LIVE_LLM_TESTS=true`), **`0` warnings** (no warning suppression in `backend/pyproject.toml`).
  - Phase 1–2 closure: `454` | Phase 3.2: `15` | Phase 3.3: `11` | Phase 3.4: `12` | Phase 3.5: `15` | Phase 3.6: `19` | Phase 3.7 serialization gap test: `+1` (`527` total).
- **Important Caveat:** Test counts are **not** measured line/branch code coverage. Offline mocked-SDK tests verify deterministic contracts, budgets, routing, and sanitization only—they do **not** prove live Gemini schema acceptance, live analytical accuracy, or prompt-injection immunity.

### Reproducible Offline Verification Commands (Windows PowerShell)
Always run CrewAI-invoking tests with isolated temporary `LOCALAPPDATA`, `CREWAI_STORAGE_DIR`, `--basetemp`, scrubbed provider keys, and `DATASENSE_RUN_LIVE_LLM_TESTS="false"`:

```powershell
# 1. Full offline regression (527 passed, 1 skipped, 0 warnings)
$tmp = Join-Path $env:TEMP "datasense_verify"
New-Item -ItemType Directory -Force -Path $tmp, "$tmp\la", "$tmp\cs", "$tmp\bt" | Out-Null
$env:LOCALAPPDATA = "$tmp\la"
$env:CREWAI_STORAGE_DIR = "$tmp\cs"
$env:DATASENSE_RUN_LIVE_LLM_TESTS = "false"
Remove-Item Env:\LLM_API_KEY, Env:\GEMINI_API_KEY, Env:\GOOGLE_API_KEY, Env:\OPENAI_API_KEY -ErrorAction SilentlyContinue
try {
    .\backend\.venv\Scripts\python.exe -m pytest backend\tests -rs --basetemp="$tmp\bt"
} finally {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}

# 2. Lint, format, dependency integrity, and git hygiene
.\backend\.venv\Scripts\ruff.exe check backend
.\backend\.venv\Scripts\ruff.exe format --check backend
.\backend\.venv\Scripts\python.exe -m pip check
git diff --check

# 3. Fresh-process import isolation (must print: leaked: [])
$env:PYTHONPATH = "backend\src"
.\backend\.venv\Scripts\python.exe -c "import sys; import datasense.profiling, datasense.analytics, datasense.validation, datasense.llm, datasense.tools, datasense.tools.analytical_tools, datasense.orchestration, datasense.orchestration.multi_agent_flow; print('leaked:', [m for m in sys.modules if m in ('crewai','google') or m.startswith(('crewai.','google.'))])"
```

### Reproducible Offline Mocked-Provider Demonstrations (A–D)
All four demonstrations run the real CrewAI `Flow`, `Agent`, `Task`, `Crew`, native `GeminiCompletion`, SQLGlot, and DuckDB stack with **only** the external `google.genai.Client` boundary mocked:
- **Demo A (1-round + chart) & Demo C (Planner short-circuits):** `pytest backend\tests\test_orchestration_multi_agent_flow.py::test_flow_happy_path_short_circuits_and_consecutive_sessions -v`
- **Demo B (Bounded 2-round re-analysis + denial policies):** `pytest backend\tests\test_orchestration_multi_agent_flow.py::test_flow_two_round_reanalysis_and_denial_policies -v`
- **Demo C (Post-analysis insufficient evidence & zero-SDK non-answer):** `pytest backend\tests\test_orchestration_multi_agent_flow.py::test_flow_insufficient_evidence_zero_sdk_non_answer_and_partial_claim_rejection -v`
- **Demo D (Controlled provider-budget, swallowed-budget, overflow, & provider failures):** `pytest backend\tests\test_orchestration_multi_agent_flow.py::test_flow_budget_exhaustion_swallowed_failure_overflow_and_provider_errors -v`
- *(Optional future live smoke test—disabled by default, do not run without explicit developer approval; see `docs/TESTING_AND_EVALUATION.md` for safe Windows PowerShell clipboard handling):* `DATASENSE_RUN_LIVE_LLM_TESTS=true` + `LLM_API_KEY` on `backend/tests/test_orchestration_live_smoke.py`.

---

## 15. Known Limitations and Outstanding Technical Debt

Full tracking lives in `docs/TECHNICAL_DEBT.md`. Summary of open items:

| ID | Priority | Status | Summary & Revisitation Milestone |
|---|---|---|---|
| **TD-008** | **High (Mandatory Security Gate)** | **Open** | **Process-level execution isolation & hard OS limits** (Linux cgroups v2 / `RLIMIT_*` or Windows Job Objects, unprivileged worker, hard kill on timeout). In-process DuckDB + SQLGlot + cooperative `180s`/`60s`/`15s` timeouts are **NOT** a security sandbox. **Mandatory in Phase 4 before public or multi-tenant use.** |
| **TD-010** | **Medium** | **Open** | Reliance on private `crewai==1.15.45` mechanics (`Flow._state`, `_skip_auto_memory`, `GeminiCompletion._client`, `agent_executor.state.use_native_tools`, `BaseTool._set_args_schema`/`_usage_lock`/`_original_tool`, internal imports). Re-verify before any CrewAI upgrade. |
| **TD-007** | **Medium** | **Mitigated (residual exposure)** | Incremental 64-row fetching mitigates Python over-fetching, but single huge cells, 64-row batches, and DuckDB C++ sort/hash buffers remain bounded only by DuckDB `memory_limit` until paired with `TD-008` in Phase 4. |
| **TD-001** | Medium | Open | Full-buffer multi-representation CSV loading & in-memory batch DuckDB insertion; revisit in Phase 4 for concurrent API uploads. |
| **TD-002 / TD-003** | Low–Medium / Low | Open | Pandas-only eager profiling peak memory/scalability; revisit in Phase 5 / post-MVP if ceilings grow. |
| **TD-004** | Low | Open | Heuristic-only identifier inference; revisit in Phase 5 if benchmark datasets trigger misclassifications. |
| **TD-005** | Low | Open | Comma-only RFC-4180 CSV & conservative locale formats; revisit post-Phase 4. |
| **TD-009** | Low–Medium | Open | IEEE-754 float64 statistical cancellation on high-magnitude low-variance `STDDEV`/`STDDEV_SAMP`; evaluate in Phase 5. |

**Additional Documented Limitations:**
- Live Gemini Developer API server-side acceptance of nested tool JSON Schemas is **unverified** (no live tool test authorized yet).
- Real-model analytical quality, prompt-injection resistance, and chart-rejection availability trade-offs are **not** established by mocked-SDK tests (Phase 5).
- Executing CrewAI `1.15.45` emits `13` upstream `DeprecationWarning`s from CrewAI's own internal Pydantic reads (documented, intentionally unsuppressed).
- CrewAI writes `latest_kickoff_task_outputs.db` and `memory/` inside `CREWAI_STORAGE_DIR` plus `<LOCALAPPDATA>/crewai/credentials/secret.key` outside `CREWAI_STORAGE_DIR`.
- Lockfiles are verified on Windows (`win_amd64`) Python `3.12.10` only (Linux/macOS unverified).

---

## 16. Phase 4 Integration Boundary and Approved 9-Milestone Plan

Canonical architecture, ADRs, `TD-008` controls, preferred outbound LLM gateway, PostgreSQL durable job queue, cookie authentication, private storage, and React frontend design live in **`docs/FULL_STACK_APPLICATION_DESIGN.md`** (with detailed contracts in `docs/API_SPEC.md`, `docs/DATABASE_SCHEMA.md`, `docs/IMPLEMENTATION_PLAN.md`, and `docs/TESTING_AND_EVALUATION.md`).

### Proposed Application Integration Flow *(Approved Architecture — Not Implemented)*
```text
React + TypeScript + Vite Frontend
        │  (HTTPS / JSON + multipart CSV upload + Opaque Cookie + X-CSRF-Token)
        ▼
FastAPI API Boundary (/api/v1 — Separate Lightweight Dependency Env; No DuckDB/CrewAI/Docker)
        │  (Argon2id AuthN, Owner AuthZ, Synchronizer CSRF, Bounded Upload Stream <=10 MiB)
        ▼
PostgreSQL (Sync SQLAlchemy 2.x + Psycopg 3 + Alembic) + Private Dataset Storage
        │  (Users, Hashed Sessions, Datasets, Analyses, Shared Durable `jobs` Queue, Canonical Reports)
        ▼
Dedicated Trusted Worker Supervisor (Sole Docker Engine API Client; Leases, Fencing, Hard Kill)
        │  Spawns single-job unprivileged ephemeral Linux containers (RO single CSV, no DB creds):
        ├──▶ Profiling Worker (--network=none) ──▶ public `profile_csv()`
        └──▶ Analytical Worker (Gateway-only net) ──▶ `with AnalyticalSession.from_csv(): run_multi_agent_investigation()`
                     │  (Short-lived job token only; NO real LLM_API_KEY)
                     ▼
             Preferred Trusted Outbound LLM Gateway [Compatibility Unverified] ──▶ Google Gemini API
```

### Summary of Approved Phase 4 Architectural Decisions *(See `docs/FULL_STACK_APPLICATION_DESIGN.md`)*
1. **Separate API & worker dependency environments** connected by a lightweight, versioned interchange contract (preserving existing engine pins untouched).
2. **Synchronous SQLAlchemy 2.x + Psycopg 3 + Alembic** with short-lived transactions executed safely off FastAPI's async event loop.
3. **Preserved public AI-engine interfaces:** Workers call public `profile_csv()`, `AnalyticalSession.from_csv()`, `LLMConfig.from_mapping()`, and `run_multi_agent_investigation()` without expanding `datasense.profiling.__all__` or modifying `run_analytical_investigation()`.
4. **Dual `TD-008` Linux container isolation (Status: Open):** Both untrusted CSV profiling (`--network=none`) and analytical execution run in ephemeral unprivileged Linux containers managed solely by a dedicated trusted supervisor (zero Docker socket in FastAPI or workers; mandatory Linux verification gates required before closing `TD-008`).
5. **Preferred trusted outbound LLM gateway (Compatibility Unverified):** Real `LLM_API_KEY` stays outside untrusted workers; requires offline mock-gateway compatibility verification with pinned `crewai==1.15.45` + `google-genai==1.65.0` before live execution (no silent fallback to a key-exposing forward proxy).
6. **PostgreSQL durable `jobs` queue (`FOR UPDATE SKIP LOCKED`):** Shared typed queue with post-lock `clock_timestamp()` leases (`30s` provisional, never resurrecting expired leases), heartbeats (`10s` provisional), monotonic `fencing_token`, serialized cancellation/publication/recovery, shared atomic per-user + global admission caps (starting in `4.4` for profiling and `4.6` for analysis, hardened/stress-tested in `4.7`), and default `max_attempts=1`. Redis is deferred.
7. **Server-managed opaque cookie sessions:** `Argon2id` password hashing (library, cost parameters, password length bounds, and rate-limit thresholds provisional until Phase 4.3 review), 256-bit CSPRNG tokens (stored hashed), `HttpOnly`/`SameSite=Lax`/`Secure` cookies, browser-context-bound pre-auth CSRF (exact mechanism finalized in 4.3) + authenticated synchronizer `X-CSRF-Token` + `Origin` validation, strict owner-scoped persistence queries (`404` cross-user), `Cache-Control: no-store`, and dev-only gated registration.
8. **Four distinct state dimensions, versioned report projection, & frontend integrity:** Separate dataset readiness, durable job status, engine stages, and semantic `ReportAnswerStatus`/`ReportAnswerCompleteness`; validate complete worker results before deterministic persistence transformation into `reports.report_json` (`datasense.report_projection.v1`) + `evidence`; preserve authoritative-vs-unverified UI segregation and safe exact-string rendering for `precision_sensitive=True` charts.

### Approved Phase 4 Nine-Milestone Plan *(See `docs/IMPLEMENTATION_PLAN.md` for Full Acceptance Criteria)*
- **4.1 — Architecture and readiness:** `4.1A` Repository audit *(Accepted)*; `4.1B` Application architecture & documentation *(Current — Pending Review)*.
- **4.2 — FastAPI foundations:** Lightweight `/api/v1` app factory, config, `X-Request-Id`, sanitized error envelopes, CORS, `/health` & `/ready`, isolated API dependency verification.
- **4.3 — PostgreSQL and authentication:** Local PostgreSQL, sync SQLAlchemy 2.x + Psycopg 3 + Alembic migrations, Argon2id + opaque cookie sessions + pre-auth/authenticated CSRF + rate limits, ownership repositories, initial `jobs` schema & constraints.
- **4.4 — Private dataset storage:** Bounded `<= 10 MiB` streaming uploads, UUID storage keys, storage quotas, **atomic per-user & global profiling admission limits** (with rejected-admission cleanup & real PostgreSQL race tests), safe deletion, and `profile_dataset` job submission (zero in-process untrusted profiling).
- **4.5 — Isolated worker execution (`TD-008`):** Dedicated trusted supervisor, versioned IPC contracts, Linux container runtime & `527`-test Linux parity, isolated CSV profiling (`--network=none`), safe claiming + post-lock `clock_timestamp()` lease renewal + `fencing_token` + cancellation/hard-kill primitives + corroborated OOM/termination classification, `TD-008` verification suite, and offline preferred-gateway compatibility investigation.
- **4.6 — Analytical application integration:** Analysis endpoints enforcing the **shared atomic admission policy** from `4.4`, isolated analytical worker (`AnalyticalSession.from_csv` + `run_multi_agent_investigation`), offline mocked-provider execution, versioned report persistence transformation (`datasense.report_projection.v1`) + evidence/chart/trace endpoints, and real PostgreSQL race tests.
- **4.7 — Durable queue reliability:** Harden and stress-test **existing** admission, claiming, lease renewal/recovery, fencing/cancellation races, concurrency caps, bounded retries, and orphan cleanup across mixed profiling and analytical workloads on real PostgreSQL.
- **4.8 — React and TypeScript frontend (`4.8.1`–`4.8.4`):** Auth/CSRF foundation, dataset dashboard/upload/profile, analysis submission/polling/cancellation, and segregated report/chart (`precision_sensitive` safe)/evidence/trace viewer.
- **4.9 — Integration and security closure:** Full-stack E2E (mocked provider), Linux parity, real PostgreSQL, security regression, `TD-008` closure review, and Phase 5 handover.

---

## 17. Phase 5 Evaluation Objectives *(Proposed — Do Not Execute Yet)*

- Build a deterministic **10,000-row synthetic retail benchmark dataset** (fixed seed, four quarters, multiple regions/categories, controlled missing values, duplicate rows, and injected anomalies) with exact ground truth and metric-specific tolerances (`docs/TESTING_AND_EVALUATION.md`).
- Perform structured three-way comparative evaluation (no unmeasured claims of superiority before benchmarking):
  1. **Deterministic analytical baseline** (where applicable).
  2. **Single-agent analytical investigation** (`run_analytical_investigation()`, preserved Phase 2.4.5 harness).
  3. **Multi-agent analytical investigation** (`run_multi_agent_investigation()`, Phase 3.6 workflow).
- Measure numerical accuracy, task completion, evidence support, plan validity, SQL safety, chart-rejection availability trade-off, `TD-009` high-magnitude/low-variance statistical stability, latency, provider request count/cost, and reliability, plus expanded adversarial CSV, SQL, and prompt-injection suites.

---

## 18. Phase 6 Deployment and Portfolio Objectives *(Proposed)*

- Containerize backend API, analytical worker, and React frontend; add CI pipelines (Ruff lint/format, `pip check`, lockfile parity, offline pytest, import isolation).
- Verify Linux lockfiles and deployment parity.
- Deploy portfolio demo with managed PostgreSQL, private object storage, and secret-manager credentials (zero committed secrets or private data).
- Produce architecture diagrams, walkthrough screenshots/demo video, and a reproducible local setup guide.

---

## 19. Relevant Documentation Index

| Document | Role | Status |
|---|---|---|
| `README.md` | Quick overview, MVP scope, current milestone status, lockfile/rollback guide | Reconciled in Phase 4.1B |
| `docs/PROJECT_HANDOVER.md` | Self-contained technical handover for resuming in a new session | Merged at `9477c44`; reconciled & factual corrections applied in Phase 4.1B |
| `docs/FULL_STACK_APPLICATION_DESIGN.md` | Canonical Phase 4 application architecture, ADRs, `TD-008`, gateway, queue, auth, storage, frontend | **Proposed (Created in Phase 4.1B)** |
| `docs/PROJECT_SPEC.md` | Product requirements, non-functional requirements, explicit non-goals | Authoritative product spec (status header added in 4.1B) |
| `docs/ARCHITECTURE.md` | Full system architecture (Phases 1–3 implemented; Phase 4–6 proposed) | Reconciled in Phase 4.1B |
| `docs/AGENT_DESIGN.md` | Four production agents, Flow responsibilities, non-production smoke/harness | Reconciled in Phase 4.1B |
| `docs/ANALYTICAL_TOOL_DESIGN.md` | Phase 2.4 tool architecture, CrewAI `1.15.45` compatibility probes, tool contracts | Authoritative Phase 2.4 reference (status reconciled in 4.1B) |
| `docs/MULTI_AGENT_WORKFLOW_DESIGN.md` | Phase 3 contracts, state machine, budget policy, milestone criteria | Reconciled in Phase 4.1B |
| `docs/IMPLEMENTATION_PLAN.md` | Authoritative 7-phase roadmap (`Phase 0`..`Phase 6`, refined Phase `4.1`–`4.9`) | Updated in Phase 4.1B |
| `docs/TESTING_AND_EVALUATION.md` | Offline test layers, Phase 1–3 baseline, Phase 4 verification gates, Phase 5 benchmark | Updated in Phase 4.1B |
| `docs/TECHNICAL_DEBT.md` | Active debt (`TD-001`–`TD-010`, `TD-006` resolved, `TD-008` open) & engine policy limits | Updated in Phase 4.1B |
| `docs/API_SPEC.md` | Proposed Phase 4 `/api/v1` HTTP endpoints, auth/CSRF, & error envelope | **Proposed (Updated in Phase 4.1B — Not Implemented)** |
| `docs/DATABASE_SCHEMA.md` | Proposed Phase 4 PostgreSQL tables, durable queue, & canonical report schema | **Proposed (Updated in Phase 4.1B — Not Implemented)** |
| `docs/AGENT_INSTRUCTIONS.md` | Coding-agent working protocol and engineering rules | Authoritative protocol (historical Phase 0/1 note clarified in 4.1B) |

---

## 20. Development Workflow and Acceptance Rules

1. **Vertical slices only:** Implement strictly the milestone explicitly requested; never jump ahead across phases or introduce unapproved frameworks, databases, or major dependencies.
2. **Read actual code first:** Treat the repository implementation as authoritative for signatures and behavior; distinguish *Implemented and tested*, *Implemented but not live-model validated*, *Proposed*, *Deferred*, and *Outstanding security requirements*.
3. **Zero live calls without explicit developer approval:** All automated tests stay offline with mocked external `google.genai.Client` only, isolated temporary runtime directories (`LOCALAPPDATA`, `CREWAI_STORAGE_DIR`, `--basetemp`), and scrubbed credentials.
4. **Strict hygiene & zero warning suppression:** Never suppress warnings in `pyproject.toml`; always verify full offline `pytest`, `ruff check`, `ruff format --check`, `pip check`, lockfile parity, `git diff --check`, fresh-process import isolation, and absence of `.env` / `.crewai_storage` artifacts.
5. **Explicit developer approval before Git mutations:** Never commit, push, merge, or begin the next phase until the developer reviews and explicitly accepts the milestone completion report.
