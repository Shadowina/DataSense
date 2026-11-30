# Multi-Agent Analytical Workflow Design (Phase 3 Architecture & Contracts)

> **Implementation Status Notice:** This document is the authoritative Phase 3 architecture and contract specification for DataSense's multi-agent analytical workflow. **Phase 3.2 (Investigation Planner, `BoundedDatasetContext`, planning contracts, and deterministic plan validation) and Phase 3.3 (Data Analyst stage, independent validated-plan revalidation, least-privilege stage tool derivation, and deterministic claim-level verification) are _Implemented (Verified Offline)_** across `planning_models.py`, `plan_validator.py`, `planner_stage.py`, `analysis_models.py`, `evidence_verifier.py`, `analyst_stage.py`, and `exceptions.py`. **All Phase 3.4–3.7 components (Verification Analyst LLM agent, automatic bounded re-analysis loop, Report Generator, `ChartSpec`, and `MultiAgentInvestigationFlow`) described below remain _Proposed (Not Implemented)_** unless explicitly labeled **Verified Existing (Phase 1 / Phase 2)** or **Implemented (Phase 3.2 / 3.3)**. Do not treat proposed contracts as implemented production code until their respective milestones pass acceptance review.

---

## 1. Purpose, Scope, & Architectural Baseline

### 1.1 Verified Existing Foundations (Phases 1 & 2 — Implemented)
Phase 3 builds strictly on the verified, merged Phase 2 baseline (`8ed9ca4`, Windows `win_amd64`, Python `3.12.10`, `crewai==1.15.45`, `google-genai==1.65.0`, `pydantic==2.12.5`, `duckdb==2.0.1`, `sqlglot==30.35.0`, `454` passing offline tests + `1` skipped live test):

| Package | Reusable Existing Interfaces (Verified Implemented) | Reuse Role in Phase 3 |
|---|---|---|
| `datasense.profiling` | `DatasetProfile`, `ColumnProfile`, `DataQualityWarning`, `InferredType`, `WarningCode`, `load_and_profile_csv` | Supplies deterministic schema, summary stats, and quality warnings for Planner/Verifier/Reporter bounded metadata and deterministic report caveats. |
| `datasense.analytics` | `AnalyticalSession` (caller-owned), `DatasetSchema`, `RegisteredColumn`, `EvidenceRecord`, `QueryResult`, `ResultColumn`, `ExecutionPolicyMetadata`, `ValidationMetadata` | Supplies isolated in-memory DuckDB execution and immutable authoritative `EvidenceRecord` contracts. |
| `datasense.validation` | `execute_validated_sql`, `validate_sql`, `SQLValidationError`, `SQLValidationErrorCode` (15 stable codes) | Enforces read-only single-SELECT SQL policy (unchanged in Phase 3; `TD-008` deferred to Phase 4). |
| `datasense.llm` | `LLMConfig`, `initialize_crewai_runtime`, `validate_native_gemini_llm`, `ProviderRequestBudgetConfig` (`1..30`), `ProviderRequestBudget`, `ProviderRequestCounters`, `build_budgeted_crewai_llm`, `attach_provider_request_budget`, `LLMProviderBudgetExceededError`, `LLMContextOverflowError` | Supplies privacy runtime initialization, native `GeminiCompletion` enforcement, shared per-investigation SDK budgeting across sync/async paths, and fail-fast context-overflow handling. |
| `datasense.tools` | `AnalyticalToolContext`, `ToolExecutionConfig`, `PerToolLimits`, `AnalyticalToolName`, `APPROVED_ANALYTICAL_TOOL_ORDER`, `build_analytical_tools`, `validate_native_tool_calling_llm`, `ANALYTICAL_AGENT_SAFE_DEFAULTS`, `ANALYTICAL_CREW_SAFE_DEFAULTS`, `NATIVE_TOOL_CALLING_REQUIRED_CODE`, `ToolBudgetCounters`, `ToolAuditRecord` | Supplies the six approved least-privilege CrewAI `BaseTool` adapters, shared atomic execution budgets, canonical duplicate protection, and authoritative evidence store. |
| `datasense.orchestration` | `InvestigationQuestionInput`, `CandidateEvidenceClaim`, `CandidateInvestigationOutput`, `ClaimType`, `ClaimValueType`, `RankingScope`, `VerifiedAnalyticalFinding`, `EvidenceReferenceSummary`, `VerifiedInvestigationOutcome`, `SanitizedToolFailureSummary`, `InvestigationExecutionMetrics`, `FlowFailureInfo`, `verify_candidate_output`, `run_analytical_investigation` (single-agent baseline preserved for Phase 5) | Supplies deterministic evidence verification, claim/finding/evidence models, allowlisted tool-failure sanitization, native-path integrity checks, and the Phase 5 single-agent benchmark baseline. |

### 1.2 Explicit Non-Goals for Phase 3
- No FastAPI endpoints, PostgreSQL persistence, Alembic migrations, Redis/Celery background workers, or React frontend (Phase 4).
- No OS/process-level execution sandbox (`TD-008` remains mandatory in Phase 4 before public/multi-tenant exposure).
- No autonomous delegation, hierarchical manager agent, unrestricted agent-to-agent chat, arbitrary Python execution, or SQL policy broadening.
- No replacement or removal of `run_analytical_investigation()` (preserved intact as Baseline A for Phase 5 evaluation).

---

## 2. Pinned CrewAI `1.15.45` Compatibility Analysis & Recommended Architecture

### 2.1 Verified Framework Mechanics (`crewai==1.15.45`)
Direct inspection of installed `crewai==1.15.45` source establishes five key architectural constraints:

1. **`Process.hierarchical` is unsuitable (`crewai/crew.py:1541-1570`):** Forces `allow_delegation=True`, auto-creates a manager agent, injects delegation tools, and prevents deterministic application validation gates between agent stages.
2. **A single multi-agent `Process.sequential` Crew lacks deterministic inter-stage gates:** Passing multiple tasks in one `Crew` forwards raw text/Pydantic outputs directly via CrewAI `Task.context` without allowing deterministic Python plan validation, deterministic DuckDB evidence verification, remaining-budget checks, or bounded re-analysis routing between stages.
3. **Separate bounded one-agent `Process.sequential` Crews orchestrated by a single CrewAI `Flow` (`crewai/flow/flow.py`, `crewai/flow/runtime/__init__.py`) is the optimal pattern:**
   - The Flow (`_skip_auto_memory: ClassVar[bool] = True`, `tracing=False`, frozen Pydantic state replaced atomically via `self._state` per `TD-010`) owns lifecycle state, deterministic validation gates, routing, budget checks, and failure sanitization.
   - Each agent stage executes inside a fresh, single-agent, single-task `Crew(process=Process.sequential, **ANALYTICAL_CREW_SAFE_DEFAULTS)` with `allow_delegation=False`, `allow_code_execution=False`, `use_better_compaction=False`, `cache=False`, `max_retry_limit=0`, `guardrail_max_retries=0`, and `respect_context_window=False` (default fail-fast policy).
   - Non-tool stages (Planner, Verifier, Reporter) receive `tools=[]`; only the Data Analyst receives `build_analytical_tools(tool_context, enabled_tools=...)`.
4. **Acyclic Flow DAG vs. cyclic `@router` + `or_()` loops (`crewai/flow/runtime/__init__.py:1109-1185`, `agent_executor.py:1621-1626`):**
   - `crewai==1.15.45` implements cyclic `or_()` listener re-arming via `_rearm_or_listeners_for_trigger`, and CrewAI's own `AgentExecutor` documents edge cases where a label can re-trigger listeners in the same pass if not guarded.
   - Because Phase 3 caps re-analysis at **at most 1 round** (`max_reanalysis_rounds = 1` provisional default), an **explicit acyclic Flow DAG** with distinct router labels (`"plan_ready"`, `"plan_needs_clarification"`, `"plan_unsupported"`, `"proceed_to_report"`, `"reanalyze_once"`, `"finalize_insufficient"`, `"proceed_to_report_after_reanalysis"`, `"finalize_insufficient_after_reanalysis"`) combined with strict per-stage status precondition checks makes runaway loops and accidental double-execution structurally impossible.
5. **Post-kickoff error-swallowing guard (verified in Phase 2.4.5):** Because CrewAI catches broad `Exception` inside `AgentExecutor._structured_final_answer()` (`agent_executor.py:1891`) and `GeminiCompletion.get_input_tokens_count()` (`completion.py:193`), **every** Crew stage MUST run the post-`kickoff` budget (`blocked_requests > 0`) and fail-fast context-overflow (`context_overflow_failures > 0`) integrity gate; tool-using stages MUST additionally run `_check_native_execution_integrity()`.

### 2.2 Architecture Diagram (Proposed)

```mermaid
flowchart TD
    Caller["Application Caller (owns AnalyticalSession)"]
    Flow["MultiAgentInvestigationFlow (CrewAI Flow, _skip_auto_memory=True, tracing=False)"]
    Shared["Workflow-Owned Resources: 1x AnalyticalToolContext + 1x ProviderRequestBudget"]

    Caller -->|"open AnalyticalSession + question + MultiAgentWorkflowConfig"| Flow
    Flow -.->|"owns & releases in finally:"| Shared

    subgraph S1["Stage 1: Planning"]
        PCrew["Planner Crew (1 Agent, tools=[])"]
        PVal["Deterministic Plan Validator (schema, columns, ops, DAG, bounds)"]
        PCrew --> PVal
    end

    subgraph S2["Stage 2: Initial Analysis"]
        ACrew1["Data Analyst Crew Rd 1 (1 Agent, 6 native tools)"]
        DVer1["Deterministic Evidence Verifier (verify_candidate_output)"]
        ACrew1 --> DVer1
    end

    subgraph S3["Stage 3: Initial Verification"]
        VCrew1["Verification Analyst Crew Rd 1 (1 Agent, tools=[])"]
        VGate1["Deterministic Verification & Re-Analysis Policy Gate"]
        VCrew1 --> VGate1
    end

    subgraph S4["Stage 4: Bounded Re-Analysis (Optional, Max 1 Round)"]
        ACrew2["Data Analyst Crew Rd 2 (same context & budget)"]
        DVer2["Deterministic Evidence Verifier (verify_candidate_output)"]
        VCrew2["Verification Analyst Crew Rd 2 (1 Agent, tools=[])"]
        VGate2["Deterministic Final Verification Gate (no further loops)"]
        ACrew2 --> DVer2 --> VCrew2 --> VGate2
    end

    subgraph S5["Stage 5: Reporting & Assembly"]
        RCrew["Report Generator Crew (1 Agent, tools=[])"]
        RVal["Deterministic Report & ChartSpec Validator + Assembly"]
        RCrew --> RVal
    end

    Flow -->|"PENDING -> PLANNING"| PCrew
    PVal -->|"plan_ready -> ANALYZING"| ACrew1
    PVal -->|"plan_needs_clarification / plan_unsupported"| DetEnd["Deterministic Non-Answer Report Assembly -> COMPLETED"]
    DVer1 -->|"ANALYZING -> VERIFYING"| VCrew1
    VGate1 -->|"reanalyze_once (budget ok & round 0) -> REANALYZING"| ACrew2
    VGate1 -->|"proceed_to_report / finalize_insufficient -> REPORTING"| RCrew
    VGate2 -->|"proceed_to_report_after_reanalysis / finalize_insufficient_after_reanalysis -> REPORTING"| RCrew
    RVal -->|"REPORTING -> COMPLETED (with bounded EvidenceRecord snapshots)"| Out["Terminal MultiAgentWorkflowState"]
    DetEnd --> Out
    Flow -->|"Any fatal error -> FAILED (sanitized FlowFailureInfo, 0 retained EvidenceRecords)"| Out
```

---

## 3. Agent Responsibility & Permission Matrix (Proposed)

| Dimension | 1. Investigation Planner | 2. Data Analyst | 3. Verification Analyst | 4. Report Generator |
|---|---|---|---|---|
| **Primary Responsibility** | Translate question + bounded dataset metadata into an executable, bounded `CandidateInvestigationPlan` (or explicitly flag `needs_clarification` / `unsupported`). | Execute the validated plan (and optional bounded `ReAnalysisRequest`) using the six approved analytical tools; emit structured `CandidateAnalysisOutput` with exact evidence claims. | Evaluate relevance, methodology, completeness, limitations, and overclaiming on deterministically verified findings; decide `accept`, `request_reanalysis`, or `insufficient`. | Transform application-accepted findings, verification assessment, and bounded evidence summaries into a clear `CandidateAnalyticalReport` with optional validated `ChartSpec`s. |
| **Inputs (All Untrusted-Delimited)** | `InvestigationQuestionInput`, `BoundedDatasetContext` (schema, column types, null %, precision notes, quality warnings; no raw dataset dump). | `InvestigationQuestionInput`, `ValidatedInvestigationPlan`, `BoundedDatasetContext`, and (on Round 2 only) `ValidatedReAnalysisRequest` + prior verified finding summaries. | `InvestigationQuestionInput`, `ValidatedInvestigationPlan`, `DeterministicVerificationSummary` (accepted & deterministically rejected claims), `BoundedEvidenceSummary` (for cited evidence only), remaining budget summary. | `InvestigationQuestionInput`, `AcceptedFindingsBundle` (application-owned verified findings), `ValidatedVerificationAssessment`, `BoundedEvidenceSummary`, deterministic `DataQualityWarning` list. |
| **Allowed Tools** | **None (`tools=[]`)** | **6 approved tools only** (`inspect_schema`, `count_rows`, `grouped_aggregation`, `filtered_descriptive_stats`, `pearson_correlation`, `execute_validated_sql`) bound to shared `AnalyticalToolContext`. | **None (`tools=[]`)** | **None (`tools=[]`)** |
| **Explicitly Prohibited** | Executing tools/SQL; inventing columns/metrics; seeing raw CSV rows or credentials; delegating. | Unrestricted SQL; arbitrary Python; filesystem/network tools; modifying/closing `AnalyticalSession`; ReAct fallback; delegating. | Executing tools/SQL; overriding deterministic verification rejections; fabricating findings or modifying verified numeric values; delegating. | Executing tools/SQL; introducing unverified numbers as verified facts; modifying `verified_value`/`evidence_id`/`ranking_scope`; suppressing deterministic warnings; fabricating chart data; delegating. |
| **Structured Output (Candidate)** | `CandidateInvestigationPlan` | `CandidateAnalysisOutput` (wraps `CandidateInvestigationOutput` + step progress) | `CandidateVerificationAssessment` | `CandidateAnalyticalReport` |
| **Deterministic Gate After Stage** | `validate_investigation_plan()` checks schema, columns, approved operations, DAG acyclicity, bounds, and bypass protection -> `ValidatedInvestigationPlan`. | Native integrity check + swallowed-budget check + `verify_candidate_output()` against authoritative `AnalyticalToolContext` `EvidenceRecord`s -> `DeterministicVerificationResult`. | `validate_verification_assessment()` enforces no deterministic overrides, valid finding IDs, budget & round-cap eligibility -> `ValidatedVerificationAssessment`. | `validate_and_assemble_report()` attaches authoritative `VerifiedAnalyticalFinding`s & `EvidenceRecord` snapshots, validates every `ChartSpec` against authoritative evidence, merges deterministic caveats -> `FinalAnalyticalReport`. |
| **Failure Semantics** | Malformed/invalid plan -> `OrchestrationOutputError` (`FAILED`); valid `needs_clarification` / `unsupported` -> controlled non-answer terminal completion (`COMPLETED` with `answer_status`). | Recoverable tool failures logged sanitized in `tool_failures`; native downgrade -> `OrchestrationIntegrityError`; budget/overflow/provider/malformed -> `FAILED`. Deterministic claim mismatches feed into Verification Analyst (or fail closed if zero verifiable claims and no re-analysis allowed). | Malformed/override attempt -> `OrchestrationVerificationError` / `OrchestrationOutputError` (`FAILED`); valid `insufficient` -> proceed to bounded non-answer report. | Malformed output or invalid `ChartSpec` / unreferenced finding -> `OrchestrationOutputError` (`FAILED`). |

---

## 4. Structured Contracts (Phase 3.2 Implemented; Phases 3.3–3.6 Proposed)

Every model uses `ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)` and independent anti-bypass revalidation (`model_construct` / `model_copy` / extra-attribute / mutated-list rejection), preserving zero eager `crewai` or `google-genai` imports. Application-owned Phase 3.2 models use deeply immutable `tuple[...]` containers for nested sequences; candidate models (`PlanStep`, `CandidateInvestigationPlan`) retain `list[...]` for Gemini `response_json_schema` compatibility and are defensively cloned and revalidated at trust boundaries.

### 4.1 `BoundedDatasetContext` & `BoundedColumnSummary` — **Implemented (Phase 3.2: `planning_models.py`)**
- **Producer / Consumer:** Application (`build_bounded_dataset_context(profile: DatasetProfile, schema: DatasetSchema, *, max_payload_bytes: int = 24_576) -> BoundedDatasetContext`) -> Investigation Planner (implemented), Data Analyst & Verification Analyst (proposed).
- **Consistency & Privacy Invariants:** Independently revalidates `DatasetProfile` and `DatasetSchema` (including nested `ColumnProfile`, `RegisteredColumn`, `MissingValuePolicy`, `DataQualityWarning`, and statistics models) and verifies exact parity of `dataset_profile_id`, `row_count`, `column_count`, `missing_value_policy`, and exact verbatim column order, names, `inferred_type`, `non_null_count`, and `null_count`. Excludes ALL raw CSV rows, sample records, category-value previews (`category_values_omitted: Literal[True] = True` always for MVP — no `top_categories` field exists on `BoundedColumnSummary`), `source_name` (paths), credentials, and `AnalyticalSession`. Replaces unrestricted source-derived `DataQualityWarning.message` and `RegisteredColumn.precision_note` free text with static, application-owned canonical summaries keyed strictly by `WarningCode` and structured column flags.
- **Analytical Trade-Off (Documented Limitation):** Because all category values are omitted from planning metadata to prevent PII/sensitive-value exposure from low- or high-cardinality categorical columns, the Investigation Planner cannot determine actual category membership from metadata alone; the downstream Data Analyst investigates category membership through permitted analytical operations.
- **Fields & Bounds:**
  - `BoundedDatasetContext`: `dataset_fingerprint` (`1..128`), `dataset_profile_id` (`1..128`), `table_name` (`1..128`), `row_count` (`>=0`), `column_count` (`1..200`), `duplicate_row_count` (`>=0`), `total_missing_percentage` (`0.0..100.0`), `columns: tuple[BoundedColumnSummary, ...]` (exact verbatim registered names up to `256` chars, case-insensitive collision rejection, still treated as potentially sensitive untrusted data), `quality_warnings: tuple[BoundedQualityWarningSummary, ...]` (`<=25`, ordered `HIGH -> WARNING -> INFO`, canonical `summary` `<=200` chars), `category_values_omitted: Literal[True] = True`, `omitted_warnings_count`, `precision_notes_omitted`, `metadata_truncated`.
  - `BoundedColumnSummary`: `name` (verbatim, never silently truncated), `inferred_type`, `duckdb_type`, `nullable`, `non_null_count`, `null_count`, `missing_percentage`, `distinct_count`, `exceeds_float64_exact_int`, `fallback_applied`, `precision_note` (canonical, `<=256` or `None`).
- **UTF-8 Payload Enforcement (`1_024..65_536` bytes, default `24_576`):** Progressively sheds optional secondary metadata only (lowest-severity trailing warnings -> optional canonical precision notes) while updating `omitted_warnings_count`, `precision_notes_omitted`, and `metadata_truncated=True`. Never silently truncates column names into different identifiers; fails closed with `OrchestrationInputError(reason="dataset_context_payload_exceeded")` if mandatory column metadata still exceeds the byte limit.
- **Serialization Policy:** Compact ASCII JSON inside `<UNTRUSTED_DATASET_CONTEXT_JSON>` delimiters with explicit untrusted-data framing.

### 4.2 Planning Contracts & Deterministic Plan Validator — **Implemented (Phase 3.2: `planning_models.py`, `plan_validator.py`, `planner_stage.py`)**
- **Approved Operation Categories (`PlannedOperationCategory(StrEnum)`):**
  `inspect_schema`, `count_rows`, `grouped_aggregation`, `filtered_descriptive_stats`, `pearson_correlation`, `validated_sql_query` (mapped 1-to-1 via `OPERATION_TO_ANALYTICAL_TOOL` to `AnalyticalToolName`).
  *(Planning describes analytical intent only; the Planner NEVER emits raw executable SQL — SQL construction and SQLGlot validation remain downstream Data Analyst responsibilities. Column-independent dataset operations such as total row counting (`COUNT(*)`) or schema inspection are intentionally represented via `count_rows` / `inspect_schema` with `required_columns=[]`, whereas `validated_sql_query` requires `>=1` registered column.)*
- **`PlanStep` (Candidate) & `ValidatedPlanStep` (Application-Owned, deeply immutable tuples + resolved `tool_name`):**
  - `step_id: str` (`^[a-z][a-z0-9_]{0,31}$`, unique across plan), `purpose: str` (`1..300`), `operation: PlannedOperationCategory`, `required_columns: list[str]` (`0..15`, exact verbatim unique names up to `256` chars), `expected_output_type: ExpectedStepOutputType` (`schema`, `scalar_value`, `tabular_cell`, `top_ranked_cell`, `distribution`, `correlation`), `depends_on: list[str]` (`0..5`, unique, no self-dependency), `filter_columns: list[str]` (`0..10`), `notes: str | None` (`<=300`).
- **`CandidateInvestigationPlan` (Candidate) & `ValidatedInvestigationPlan` (Application-Owned):**
  - `plan_status: PlanDecision` (`"executable"`, `"needs_clarification"`, `"unsupported"`), `objective: str` (`1..400`), `steps` (`1..8` when `executable`, `0` otherwise), `limitations` (`0..15`, each `1..400`), `clarification_request: str | None` (`1..400` required ONLY when `needs_clarification`, forbidden otherwise), `unsupported_reason: str | None` (`1..400` required ONLY when `unsupported`, forbidden otherwise).
  - `ValidatedInvestigationPlan` adds application-owned `execution_order: tuple[str, ...]`, `dataset_fingerprint`, `dataset_profile_id`, `enabled_tools`, `validation_notes: tuple[str, ...]` (always including `PLAN_STRUCTURAL_SCOPE_NOTE`), and `get_ordered_steps()`.
- **Deterministic Validation (`validate_investigation_plan(candidate, *, context, config=None) -> ValidatedInvestigationPlan`):**
  1. Revalidates `context`, `config` (`PlannerConfig`: `max_plan_steps=6` in `1..8`, `enabled_tools`, `max_iter=3` in `1..10`, `fail_fast_on_context_overflow: Literal[True] = True` [rejects `False` and bypass copies], `max_context_payload_bytes=24_576`), and `candidate` against bypass construction and nested mutations (invalid `context`/`config` -> `OrchestrationInputError`; invalid `candidate` -> `OrchestrationPlanningError`, subclass of `OrchestrationOutputError`, `code="ORCHESTRATION_PLANNING_ERROR"`).
  2. Enforces `len(steps) <= config.max_plan_steps`, unique `step_id`s, approved operations enabled in `config.enabled_tools`, exact case-sensitive column existence for both `required_columns` and `filter_columns`, and coherent operation-specific compatibility (`inspect_schema`: 0 cols/filters + `schema`; `count_rows`: 0..15 cols, 0..10 filters, `scalar_value`; `grouped_aggregation`: `>=1` col of any registered type so `COUNT`/`MIN`/`MAX` on non-numeric columns are not falsely rejected, `{tabular_cell, top_ranked_cell, scalar_value}`; `filtered_descriptive_stats`: exactly `1` numeric `DuckDBType` col, `{distribution, scalar_value}`, adding precision note when `exceeds_float64_exact_int=True`; `pearson_correlation`: exactly `2` distinct numeric `DuckDBType` cols rejecting `exceeds_float64_exact_int=True`, `{correlation, scalar_value}`; `validated_sql_query`: `>=1` col, `{scalar_value, tabular_cell, top_ranked_cell, distribution}`).
  3. Rejects self-dependencies, duplicate dependencies, unknown `depends_on` references, and dependency cycles; computes deterministic `execution_order` via **Kahn's algorithm with a declaration-index min-heap** (stable tie-breaking: simultaneously ready independent steps execute in ascending original declaration index order).
  4. Never executes DuckDB queries, analytical tools, or LLM calls; never silently drops invalid steps or repairs malformed plans; clearly distinguishes structurally executable plans from plans proven to semantically answer the user's question.
- **Planner Stage Runner (`run_investigation_planner(question, dataset_context, *, provider_budget, llm_config=None, config=None, storage_dir=None) -> PlannerStageResult`):**
  - Single-agent sequential Crew (`PLANNER_AGENT_ROLE="Investigation Planner"`, `tools=[]`, `allow_delegation=False`, `allow_code_execution=False`, `memory=False`, `cache=False`, `reasoning=False`, `use_better_compaction=False`, `respect_context_window=False`, `knowledge_sources=None`, `max_retry_limit=0`, `guardrail_max_retries=0`, `kickoff()` with `inputs=None`).
  - Uses caller-supplied shared `ProviderRequestBudget` via `build_budgeted_crewai_llm(..., fail_fast_on_context_overflow=True)`, validates native Gemini identity + non-streaming (`validate_native_gemini_llm` + `stream is False`), requires `in_flight_requests == 0` BOTH before execution begins (with 0 SDK calls on violation) and before returning `PlannerStageResult`, checks pre-run budget exhaustion and post-kickoff `blocked_requests` and `context_overflow_failures` deltas, revalidates `CrewOutput.pydantic` independently (`OrchestrationOutputError`), validates deterministically (`OrchestrationPlanningError`), never owns/closes `AnalyticalSession` or `AnalyticalToolContext`, and propagates `KeyboardInterrupt`/`SystemExit` cleanly.
  - **Sequential Shared-Budget Attribution Boundary:** Stage-level counter attribution (`provider_requests_used`, `blocked_requests` / `context_overflow_failures` deltas) requires exclusive sequential use of the shared investigation `ProviderRequestBudget`. Thread-safe global accounting in `ProviderRequestBudget` does NOT imply concurrency-safe stage attribution.

### 4.3 Data Analyst Stage & Deterministic Claim-Level Verification — **Implemented (Phase 3.3: `analysis_models.py`, `plan_validator.py`, `evidence_verifier.py`, `analyst_stage.py`)**
- **Independent Validated-Plan Revalidation (`revalidate_validated_plan` in `plan_validator.py`):**
  - Revalidates supplied `ValidatedInvestigationPlan` at the Data Analyst trust boundary against authoritative dataset metadata derived directly from the caller-owned active `AnalyticalToolContext` (`get_dataset_profile()` + `get_dataset_schema()` -> `build_bounded_dataset_context()`), never trusting frozen models/tuples alone or silently repairing mismatched application-owned fields.
  - Reconstructs candidate planning intent and re-runs `validate_investigation_plan()`, verifying exact `dataset_fingerprint`, `dataset_profile_id`, `enabled_tools`, per-step resolved `tool_name`, `execution_order`, and `plan_status == "executable"` BEFORE CrewAI import or SDK invocation (`OrchestrationPlanningError` on mismatch/bypass).
- **Least-Privilege Stage Tool Derivation (`derive_stage_permitted_tools` in `plan_validator.py`):**
  - Collects only resolved `tool_name`s from `validated_plan.steps`, optionally adds read-only `inspect_schema` only when `AnalystStageConfig.allow_supporting_inspect_schema=True` AND enabled in both application and plan `enabled_tools`, and intersects strictly with application-approved `enabled_tools` in canonical order. Plan content can only narrow tool permissions and can NEVER broaden them.
  - *Honest boundary:* Tool-category allowlisting restricts permitted tools, NOT exact step-by-step column or filter compliance; model-asserted `executed_step_ids`/`skipped_step_ids` remain explicitly untrusted.
- **Candidate & Application-Owned Models (`analysis_models.py`):**
  - `CandidateAnalysisOutput` (untrusted `output_pydantic`, frozen, `extra="forbid"`, reuses Phase 2 `CandidateEvidenceClaim`): `answer_status`, `candidate_claims` (`0..25`; `>=1` when `"answered"`), `executed_step_ids` (`0..8`, unique plan `step_id`s), `skipped_step_ids` (`0..8`, disjoint), `unanswered_aspects` (`0..15`, each `1..300`), `unverified_narrative` (`1..2000`), `limitations` (`0..20`, each `1..400`), strictly revalidated via `revalidate_candidate_analysis_output()`.
  - `IndexedVerifiedFinding`: wraps Phase 2 `VerifiedAnalyticalFinding` (untouched) with `round_number` (`1..2`), round-local sequential `finding_id` (`"F1"`, `"F2"`, ...), `claim_index`, and read-only `composite_finding_ref -> (round_number, finding_id)`. **Cross-round identity requirement:** `finding_id` is strictly round-local; downstream stages (Phase 3.4 Verification Analyst handoff) MUST reference findings unambiguously via the composite `(round_number, finding_id)` pair.
  - `ClaimRejectionRecord`: `claim_index`, `label`, `evidence_id`, allowlisted `reason` (`ALLOWED_CLAIM_REJECTION_REASONS`), and canonical sanitized `message`.
  - `DeterministicVerificationResult`: `round_number` (`1..2`), `dataset_fingerprint`, `dataset_profile_id`, `candidate_answer_status` (untrusted model-generated proposal), `effective_answer_status` (**deterministic provisional status only — NOT an authoritative final semantic completeness decision**; enforces only the structural floor that `"answered"` downgrades to `"insufficient_evidence"` when `verified_findings` is empty, and appends a completeness caveat when `unanswered_aspects` is non-empty alongside `"answered"`), `verified_findings: tuple[IndexedVerifiedFinding, ...]`, `rejected_claims: tuple[ClaimRejectionRecord, ...]`, `evidence_references`, detached deep-copy `evidence_records` (`get_evidence()`), claim counts, `all_claims_verified` (`True` iff `accepted_claim_count > 0` and `rejected_claim_count == 0`), `deterministic_limitations`, `verification_scope_notice`.
  - *Detached snapshot mutability semantics:* `DeterministicVerificationResult.evidence_records` (and `DataAnalystStageResult`) hold **detached deep-copied snapshots** isolated from the caller-owned `AnalyticalToolContext`, NOT recursively immutable objects (nested Phase 2 `EvidenceRecord.result.rows`, `columns`, `warnings`, `precision_limitations`, and Phase 2 `list` fields remain mutable Python containers). Callers should use `get_evidence(evidence_id)` for fresh defensive deep copies, and downstream handoffs (Phases 3.4–3.6) MUST independently revalidate detached snapshots rather than relying on recursive immutability.
  - `AnalystStageConfig` (`round_number=1`, `enabled_tools`, `allow_supporting_inspect_schema=True`, `max_plan_steps=6`, `max_iter=8` in `1..15`, locked `fail_fast_on_context_overflow: Literal[True] = True`, `max_context_payload_bytes=24_576`, `float_abs_tolerance=DEFAULT_FLOAT_ABS_TOLERANCE` [`1e-9`, bounded `0..1e-3`], `float_rel_tolerance=DEFAULT_FLOAT_REL_TOLERANCE` [`1e-6`, bounded `0..1e-2`]), `AnalystStageMetrics` (stage provider/tool deltas, `evidence_created_in_stage` via `post_ids - pre_ids` vs. `cumulative_evidence_count`, conservation invariant), and `DataAnalystStageResult`.
- **Shared Claim-Verification Core & Partial vs. Fatal Semantics (`evidence_verifier.py`):**
  - Phase 2 fail-closed `verify_candidate_output()` is preserved intact and shares `_verify_single_claim()` and `_verify_authoritative_evidence_integrity()` with Phase 3.3 `verify_candidate_analysis_claims()`. Both paths enforce the exact Phase 2 numerical comparison policy (`DEFAULT_FLOAT_ABS_TOLERANCE=1e-9`, `DEFAULT_FLOAT_REL_TOLERANCE=1e-6`, exact `int`/`exact_int_string`/`decimal_string`, authoritative `EvidenceRecord` values preserved in verified findings and deterministic rendered statements).
  - Individual claim failures (`unknown_evidence_id`, `claim_value_mismatch`, `unknown_evidence_column`, `invalid_evidence_row_index`, `ambiguous_scalar_evidence`, `unknown_row_key_column`, `row_key_mismatch`, `ambiguous_row_key`, ranking/truncation/tie rejections) are isolated in `rejected_claims` and never enter `verified_findings`.
  - Fatal integrity failures (corrupt authoritative `EvidenceRecord` including mismatched `evidence_id` or non-finite values, authoritative dataset identity mismatch `evidence_dataset_mismatch`, released/invalid `AnalyticalToolContext`, closed session, malformed top-level `CandidateAnalysisOutput`, mid-run native downgrade, unsettled `in_flight_requests`, or unexpected internal verification exceptions) raise fatal controlled exceptions (`OrchestrationIntegrityError` / `OrchestrationStateError` / `OrchestrationOutputError`) and are NEVER downgraded into rejected claims.
- **Data Analyst Stage Runner (`run_data_analyst_stage` in `analyst_stage.py`):**
  - Single-agent sequential Crew (`role="Data Analyst"`, least-privilege `build_analytical_tools()`, `use_better_compaction=False`, `respect_context_window=False`, `max_retry_limit=0`, `guardrail_max_retries=0`, `kickoff()` with `inputs=None`), fresh native `GeminiCompletion` validated with both `validate_native_gemini_llm()` and `validate_native_tool_calling_llm()` + non-streaming + post-kickoff `_check_native_execution_integrity()`, pre-stage / pre-kickoff / post-stage `in_flight_requests == 0` sequential attribution boundary, blocked/overflow delta checks, and strict caller ownership (never resets budgets/evidence, never releases `tool_context`, never closes `AnalyticalSession`).
  - *Prompt-injection & evidence boundaries:* Untrusted `<UNTRUSTED_*_JSON>` delimiters are a defense-in-depth mitigation (not prompt-injection immunity); least-privilege tool allowlists and deterministic verification constrain observed effects, and mocked-SDK tests do not establish real-model prompt-injection resistance. All accepted evidence must belong to the current investigation's shared `AnalyticalToolContext` and dataset; Round 2 may cite evidence retained in Round 1 of the same investigation while `AnalystStageMetrics.evidence_created_in_stage` explicitly separates newly created stage evidence from cumulative evidence.

### 4.4 `CandidateVerificationAssessment`, `ReAnalysisRequest`, & `ValidatedVerificationAssessment`
- **`ReAnalysisRequest` (Bounded):**
  - `target_step_ids: list[str]` (`0..4` existing plan `step_id`s), `additional_checks: list[str]` (`1..4` nonblank bounded directives, each `1..300`, no raw SQL requirement), `target_columns: list[str]` (`0..10` valid schema columns), `reason: str` (`1..400`).
- **`CandidateVerificationAssessment` (Model-Generated):**
  - `decision: Literal["accept", "request_reanalysis", "insufficient_evidence"]`
  - `accepted_finding_ids: list[str]` (strict subset of application-provided `DeterministicVerificationResult.verified_findings` IDs!)
  - `excluded_finding_ids: list[str]` (disjoint subset of `verified_findings` IDs deemed irrelevant/methodologically flawed, with `exclusion_reasons: dict[str, str]` bounded `<= 25` entries)
  - `relevance_assessment: str` (`1..800`), `methodology_assessment: str` (`1..800`), `completeness_assessment: str` (`1..800`)
  - `causal_overclaim_detected: bool`, `identified_limitations: list[str]` (`0..20`)
  - `reanalysis_request: ReAnalysisRequest | None` (required when `decision == "request_reanalysis"`, forbidden otherwise).
- **`ValidatedVerificationAssessment` (Application-Owned Gate):**
  - Rejects any `accepted_finding_ids` not present in `DeterministicVerificationResult.verified_findings` (impossible to override a deterministic rejection!).
  - Validates every `target_columns` entry in `reanalysis_request` against `DatasetSchema` and every `target_step_ids` entry against `ValidatedInvestigationPlan`.
  - Evaluates deterministic re-analysis eligibility: permits `"reanalyze_once"` **only** when `decision == "request_reanalysis"`, `round_number == 1`, `max_reanalysis_rounds >= 1`, `provider_budget.remaining_requests >= min_provider_requests_for_reanalysis` (provisional: `4`: Analyst `>= 2` + Verifier `1` + Reporter `1`), AND `tool_context` has remaining `max_total_tool_calls >= 1` and remaining cooperative wall-clock time. Otherwise downgrades safely to `"insufficient_evidence"` (or `"accept"` if `accepted_finding_ids` is non-empty and caveats are documented) without failing unexpectedly or exceeding budgets!

### 4.5 `ChartSpec`, `CandidateAnalyticalReport`, & `FinalAnalyticalReport` *(Proposed — Phase 3.5, Not Implemented)*
- **Architecture Clarification (Carried Forward to Phase 3.5):** Authoritative deterministically verified report content (findings, `EvidenceRecord` snapshots, validated `ChartSpec`s, deterministic warnings) MUST remain structurally distinct from unverified generated model prose (`executive_summary`, `methodology_summary`, `unverified_interpretations`, `suggested_follow_ups`), and technical workflow completion status (`MultiAgentWorkflowStatus.COMPLETED` vs. `FAILED`) MUST remain distinct from analytical answerability status (`FinalAnalyticalReport.answer_status`: `answered`, `insufficient_evidence`, `needs_clarification`, `unsupported`).
- **`ChartSpec` (Proposed, Validated Against Authoritative Evidence Only):**
  - `chart_id: str` (`^[a-z][a-z0-9_]{0,31}$`), `chart_type: Literal["bar", "line", "scatter", "table"]`, `title: str` (`1..160`), `evidence_id: str` (MUST exist in retained authoritative `evidence_records`), `x_column: str` (MUST exist in `evidence.result.columns`), `y_column: str` (MUST exist in `evidence.result.columns`, numeric for `bar`/`line`/`scatter`), `series_column: str | None = None` (if set, MUST exist in `evidence.result.columns`), `x_label: str | None`, `y_label: str | None`, `caveat: str | None`.
  - **Zero embedded data arrays:** Chart data is sourced strictly from `evidence_records[evidence_id].result.rows` at rendering time (Phase 4 React frontend), making fabricated chart points impossible!
- **`CandidateAnalyticalReport` (Model-Generated):**
  - `title: str` (`1..160`), `executive_summary: str` (`1..1500`), `selected_finding_ids: list[str]` (subset of `ValidatedVerificationAssessment.accepted_finding_ids`), `methodology_summary: str` (`1..1000`), `interpretations: list[str]` (`0..10`, each `1..400`), `limitations: list[str]` (`0..20`), `suggested_follow_ups: list[str]` (`0..8`, each `1..300`), `chart_specs: list[ChartSpec]` (`0..4`).
- **`FinalAnalyticalReport` (Application-Assembled Authoritative Output):**
  - `report_title: str`, `question: str`, `answer_status: Literal["answered", "insufficient_evidence", "needs_clarification", "unsupported"]`, `dataset_fingerprint: str`, `dataset_profile_id: str`
  - **Authoritative Deterministically Verified Section:** `verified_findings: list[VerifiedAnalyticalFinding]` (copied directly from application-accepted findings with authoritative `verified_value` and deterministic `rendered_statement`), `evidence_references: list[EvidenceReferenceSummary]`, `evidence_records: list[EvidenceRecord]` (bounded defensive deep-copy snapshots, 1-to-1 with `evidence_references`, accessible via `get_evidence(evidence_id)`), `validated_chart_specs: list[ChartSpec]`, `data_quality_observations: list[DataQualityWarning]` (from `DatasetProfile.warnings`), `limitations: list[str]` (union of deterministic evidence/ranking/precision/budget caveats + verifier & reporter limitations).
  - **Explicitly Unverified Model Prose Section:** `executive_summary: str`, `methodology_summary: str`, `unverified_interpretations: list[str]`, `suggested_follow_ups: list[str]`, `report_verification_notice: str` (mandatory scope statement distinguishing deterministically verified findings/evidence/charts from unverified narrative prose).

### 4.6 `StageExecutionSummary`, `MultiAgentExecutionMetrics`, & `MultiAgentWorkflowState`
- **`StageExecutionSummary`:** `stage: str`, `round_number: int`, `status: Literal["completed", "skipped", "failed"]`, `provider_requests_used: int`, `tool_calls_admitted: int`, `elapsed_ms: float`.
- **`MultiAgentExecutionMetrics`:** Reuses `ProviderRequestCounters` (single investigation-wide counters) + `InvestigationExecutionMetrics` tool counters + `reanalysis_rounds_executed: int` (`0` or `1`) + `stage_summaries: list[StageExecutionSummary]`.
- **`MultiAgentWorkflowState` (Frozen Pydantic Flow State):**
  - `id: str` (UUID4), `question: str`, `dataset_fingerprint: str`, `dataset_profile_id: str`, `status: MultiAgentWorkflowStatus`
  - `plan: ValidatedInvestigationPlan | None = None`
  - `reanalysis_rounds_executed: int = Field(default=0, ge=0, le=1)`
  - `verification_history: list[ValidatedVerificationAssessment] = Field(default_factory=list)` (`<= 2`)
  - `report: FinalAnalyticalReport | None = None` (non-`None` iff `COMPLETED`)
  - `failure: FlowFailureInfo | None = None` (non-`None` iff `FAILED`)
  - `tool_failures: list[SanitizedToolFailureSummary] = Field(default_factory=list)`
  - `metrics: MultiAgentExecutionMetrics | None = None`
  - Convenience `get_evidence(evidence_id: str) -> EvidenceRecord | None` delegating to `self.report.get_evidence(evidence_id)` (`None` on non-`COMPLETED` / `FAILED` states).

---

## 5. Shared Provider-Request Budgeting Design

### 5.1 Compatibility with Existing `datasense.llm.budget` (Verified)
- Existing `ProviderRequestBudget` (`backend/src/datasense/llm/budget.py`) is thread-safe (`threading.Lock`), atomic, and tracks all six SDK surfaces (`sync/async` `generate_content`, `generate_content_stream`, `count_tokens`), `in_flight_requests`, `blocked_requests`, and `context_overflow_failures`.
- `build_budgeted_crewai_llm(llm_config, budget=shared_budget, storage_dir=..., fail_fast_on_context_overflow=True)` creates a **fresh native `GeminiCompletion` per stage** while attaching every stage's `_client` to the **exact same single investigation-wide `ProviderRequestBudget` instance**.
  - *Why fresh LLM per stage sharing one budget (recommended) over reusing one `GeminiCompletion` across all stages:* Preserves clean per-stage `token_usage` accounting, prevents any stale `response_format` or attribute carryover between non-tool structured-output stages and native tool-calling stages, preserves strict `validate_native_gemini_llm` + `validate_native_tool_calling_llm` + `llm.stream is False` checks per stage, and guarantees one atomic shared cap (`attempted_requests <= max_provider_requests`) across all 4 stages + re-analysis.
- **Optional Stage Sub-Caps (Phase 3.6 Extension Proposal — Not Implemented in 3.1):**
  - If stage sub-caps are desired so one stage cannot starve downstream stages, Phase 3.6 may introduce a thin `StageScopedProviderBudget` wrapper that checks `stage_attempted < stage_max_requests` **before** calling `shared_budget.reserve(kind)` — acting strictly as an additional restriction and **never** creating an independent quota pool.

### 5.2 Provisional Free-Tier-Friendly Budget Allocation

| Control | Single-Agent Harness (Existing) | Multi-Agent Workflow (Proposed Provisional Default) | Hard Ceiling / Notes |
|---|---|---|---|
| Investigation `max_provider_requests` | `10` | **`16`** (fits within existing `ProviderRequestBudgetConfig` ceiling `1..30`) | Shared across all 4 agents, 429 retries, `_structured_final_answer`, `Converter`, `count_tokens`, and optional summarization. |
| Advisory / optional stage sub-caps (subset of `16`) | N/A | Planner `<= 2`, Data Analyst Rd 1 `<= 6`, Verifier Rd 1 `<= 2`, Data Analyst Rd 2 `<= 4`, Verifier Rd 2 `<= 2`, Reporter `<= 2` | Sum of optional sub-caps (`18`) is strictly capped by the shared investigation limit (`16`); never additive quota. |
| Minimum reserve to permit re-analysis | N/A | `min_provider_requests_for_reanalysis = 4` (`>= 2` Analyst + `1` Verifier + `1` Reporter) | **Architecture clarification (Phases 3.4 & 3.6):** Downstream provider capacity (Verifier Rd 2 + Reporter) MUST be reserved before admitting re-analysis; advisory stage allowances are not guaranteed allocations. If `shared_budget.remaining_requests < 4`, re-analysis is skipped deterministically. |
| Tool calls (`ToolExecutionConfig`) | `12` total, `60.0s` cooperative | `12` total shared across Rd 1 + Rd 2, `60.0s` cooperative (`max_evidence_records=12`, `8 MiB`) | Unchanged from Phase 2.4; shared across Data Analyst Rd 1 & Rd 2. |
| `max_iter` per stage | `10` | Planner `3`, Data Analyst `8` (Rd 1) / `5` (Rd 2), Verifier `3`, Reporter `3` | All stages use `max_retry_limit=0`, `guardrail_max_retries=0`, `use_better_compaction=False`, `respect_context_window=False` (default). |

> **Honest Accounting Boundary:** `ProviderRequestBudget` counts and caps `google.genai.Client` SDK invocations across reachable sync/async CrewAI paths; it is **not** a universal OS-level HTTP packet counter or provider billing guarantee. Existing post-stage `blocked_requests > 0` and fail-fast `context_overflow_failures > 0` gates remain mandatory after every Crew kickoff.

---

## 6. Resource Ownership & Evidence Lifecycle Matrix (Proposed)

| Resource | Owner | Created By | Accessed By | Lifecycle / Cleanup Guarantee |
|---|---|---|---|---|
| `AnalyticalSession` | **Caller / Application** | Caller before workflow | Workflow (read-only metadata + bound to `AnalyticalToolContext`) | **Never closed or replaced** by workflow or agents. Must remain open during workflow. |
| `AnalyticalToolContext` | **Workflow (`run_multi_agent_investigation`)** | Workflow once per run | Data Analyst tools (Rd 1 & Rd 2 via `PrivateAttr`) + Deterministic Verifier (`get_evidence`) | Created once, shared across Rd 1 & Rd 2 (zero budget reset), released in `finally:` on EVERY exit (`COMPLETED`, `FAILED`, `KeyboardInterrupt`, `SystemExit`). Never exposed to Planner, Verifier, Reporter, or public state. |
| `ProviderRequestBudget` | **Workflow** | Workflow once per run | All 4 stages via `build_budgeted_crewai_llm(..., budget=shared_budget)` | Single atomic counter across all stages & re-analysis; only immutable `ProviderRequestCounters` enters public `metrics`. |
| `EvidenceRecord` (live store) | `AnalyticalToolContext` | Deterministic tool executions | Deterministic Verifier (`get_evidence`) | Bounded by `max_evidence_records` (`12`) & `max_total_evidence_bytes` (`8 MiB`); immutable defensive deep copies on write & read. |
| `EvidenceRecord` (terminal snapshots) | `FinalAnalyticalReport` (on `COMPLETED` only) | Deterministic Report Assembler | Caller via `state.get_evidence(eid)` / `report.get_evidence(eid)` | Retained **only** for `COMPLETED` runs (cited accepted evidence only, deep-copied). **`FAILED` and interrupted runs discard `AnalyticalToolContext` during cleanup and retain zero `EvidenceRecord`s in public state (`get_evidence()` returns `None`).** |
| Single-agent harness (`run_analytical_investigation`) | **Preserved untouched** | Caller directly | Phase 5 evaluation (Baseline A) | **Never** called internally by the multi-agent Flow; Phase 3.3 extracts reusable internal Data Analyst execution helpers instead. |

---

## 7. Workflow State Machine & Guarded Transitions (Proposed)

### 7.1 Lifecycle Statuses (`MultiAgentWorkflowStatus(StrEnum)`)
`PENDING` · `PLANNING` · `ANALYZING` · `VERIFYING` · `REANALYZING` · `REPORTING` · `COMPLETED` · `FAILED`

### 7.2 Allowed State-Transition Table

| From State | To State | Trigger / Guard | Required Invariants on Target State |
|---|---|---|---|
| `PENDING` | `PLANNING` | `@start initialize_workflow` | `plan=None`, `report=None`, `failure=None`, `reanalysis_rounds_executed=0` |
| `PLANNING` | `ANALYZING` | `plan_ready` (`ValidatedInvestigationPlan.plan_status == "executable"`) | `plan is not None` (`executable`), `report=None`, `failure=None` |
| `PLANNING` | `COMPLETED` | `plan_needs_clarification` / `plan_unsupported` (deterministic non-answer `FinalAnalyticalReport` assembled without extra LLM call) | `plan is not None`, `report is not None` (`answer_status in {"needs_clarification", "unsupported"}`, `verified_findings=[]`, `evidence_records=[]`), `failure=None`, `metrics is not None` |
| `ANALYZING` | `VERIFYING` | Round 1 Data Analyst Crew + native integrity + swallowed-budget gate + deterministic verification complete | `plan is not None`, `reanalysis_rounds_executed == 0`, `report=None`, `failure=None` |
| `VERIFYING` | `REANALYZING` | `reanalyze_once` (`reanalysis_rounds_executed == 0` AND `max_reanalysis_rounds >= 1` AND remaining provider/tool budgets sufficient) | `reanalysis_rounds_executed == 1`, `len(verification_history) == 1`, `report=None`, `failure=None` |
| `REANALYZING` | `VERIFYING` | Round 2 Data Analyst Crew (shared context/budget) + native integrity + swallowed-budget gate + deterministic verification complete | `reanalysis_rounds_executed == 1`, `report=None`, `failure=None` |
| `VERIFYING` | `REPORTING` | `proceed_to_report` / `finalize_insufficient` (Rd 1) OR `proceed_to_report_after_reanalysis` / `finalize_insufficient_after_reanalysis` (Rd 2) | `len(verification_history) in (1, 2)`, `report=None`, `failure=None` |
| `REPORTING` | `COMPLETED` | Report Generator Crew + swallowed-budget gate + deterministic report & `ChartSpec` validation/assembly complete | `report is not None`, `failure=None`, `metrics is not None`, `metrics.native_tool_calling_verified is True` |
| `PENDING` \| `PLANNING` \| `ANALYZING` \| `VERIFYING` \| `REANALYZING` \| `REPORTING` | `FAILED` | Any fatal controlled or unexpected error (provider, budget, context overflow, native integrity, malformed output, invalid plan/report) | `failure is not None` (sanitized `FlowFailureInfo`), `report=None`, `metrics` captured where initialized, zero retained `EvidenceRecord`s |
| `COMPLETED` \| `FAILED` | *(any)* | **Forbidden** | Raises `OrchestrationStateError` (`invalid_state_transition`). Corrupted/bypassed active state is never forced into `FAILED` by bypassing validation. |

---

## 8. Verification & Bounded Re-Analysis Policy (Proposed)

### 8.1 Clear Separation of Verification Authority

| Verification Dimension | Responsible Authority | Can Verification Analyst Override? |
|---|---|---|
| Numerical claim value accuracy (`int`, `exact_int_string`, `decimal_string`, bounded `float` tolerance, temporal, `bool`, `null`) | **Deterministic Verifier (`verify_candidate_output`)** | **NEVER** |
| Evidence provenance (`evidence_id` exists in active `AnalyticalToolContext`, matches `dataset_fingerprint` & `dataset_profile_id`) | **Deterministic Verifier** | **NEVER** |
| Query scope (`scalar_value` filtered vs. unfiltered; `top_ranked_cell` `ORDER BY`, `WHERE`/`HAVING`, ties, `LIMIT 1`, truncation) | **Deterministic Verifier** | **NEVER** |
| Analytical relevance to user's original question | **Verification Analyst (LLM)** | May **exclude** verified findings that do not answer the question (narrowing only). |
| Methodological appropriateness & answer completeness | **Verification Analyst (LLM)** | May request 1 bounded re-analysis round or mark `insufficient_evidence`. |
| Causal overclaiming in narrative & qualitative limitations | **Verification Analyst (LLM) + Deterministic Caveats** | May add limitations/flag causal overclaims; cannot remove deterministic caveats. |
| Unverified narrative segregation | **Application / Deterministic Report Assembly** | **NEVER** |

### 8.2 Safe Termination Rules
- **Maximum re-analysis rounds:** Provisional default `1` (configurable `0..1` in Phase 3; hard cap prevents multi-round loops).
- **Safe termination on insufficient budget or round limit:** If Verification Analyst requests re-analysis when `reanalysis_rounds_executed >= max_reanalysis_rounds` OR `provider_budget.remaining_requests < 4` OR `tool_context` has `0` remaining total calls / expired cooperative wall-clock, the deterministic policy gate **does not crash**: it appends an explicit budget/round-limit limitation and routes to `REPORTING` with `accepted_findings` (if sufficient) or `insufficient_evidence` (if no verified findings answer the question).
- **Zero verified claims after final round:** If `accepted_finding_ids` is empty after the final verification gate, `FinalAnalyticalReport.answer_status` MUST be `"insufficient_evidence"` (never `"answered"`).

---

## 9. Privacy, Untrusted Data, & Failure Boundaries

- **Runtime privacy preserved:** `initialize_crewai_runtime()` runs before any `import crewai` (`CREWAI_DISABLE_TELEMETRY=true`, `CREWAI_TRACING_ENABLED=false`, `OTEL_SDK_DISABLED=true`, `PYTHON_DOTENV_DISABLED=1`, `CREWAI_DISABLE_VERSION_CHECK=true`, explicit `CREWAI_STORAGE_DIR`); every Flow sets `_skip_auto_memory = True` and `tracing=False`; every `flow.kickoff()` and `crew.kickoff()` is invoked with no `inputs=` dict.
- **Untrusted inputs:** User questions, CSV headers, CSV cells, model-generated plans, candidate findings, verification prose, and candidate reports are all treated as untrusted data wrapped inside explicit delimiters (`<UNTRUSTED_*_JSON>`) and independently schema-revalidated (anti-bypass) at every stage boundary.
- **Sanitized public outputs:** Raw `CrewOutput`, raw `TaskOutput.tool_failures` (especially `tool_args` and `details`), SDK exception strings, tracebacks, prompts, API keys, and internal objects (`AnalyticalToolContext`, `AnalyticalSession`, `GeminiCompletion`) NEVER enter `MultiAgentWorkflowState` or raised exceptions.
- **Sensitive dataset values in evidence:** Authoritative `EvidenceRecord`s retained on `COMPLETED` `FinalAnalyticalReport.evidence_records` may contain sensitive dataset values (such as categorical labels or filtered cells) and remain subject to application-level ownership, redaction, and access controls (enforced at the API/persistence boundary in Phase 4).
- **Honest security boundaries:** Prompt delimiters and deterministic validators reduce risk but do **not** establish prompt-injection immunity; `TD-008` process-level isolation remains mandatory in Phase 4 before public/multi-tenant execution, and `TD-010` tracks private CrewAI runtime attributes.

---

## 10. Phase 3 Implementation Subdivision & Acceptance Criteria

| Milestone | Objective & Scope | Dependencies | Deliverables | Acceptance Criteria & Required Tests | Explicit Exclusions |
|---|---|---|---|---|---|
| **3.1** *(Completed)* | Architecture, pinned CrewAI compatibility, & workflow contracts | Phase 2 merged (`8ed9ca4`) | `docs/MULTI_AGENT_WORKFLOW_DESIGN.md` + aligned docs | Baseline `454` passed verified; all proposed contracts, matrices, & milestones documented; zero Python edits | Production agents, Flow code, deps, live API calls |
| **3.2** *(Completed — `715ea12`)* | Investigation Planner & deterministic plan validator | 3.1 (`ebe7ade`) | `planning_models.py`, `plan_validator.py`, `planner_stage.py`, `OrchestrationPlanningError`, unit + mocked-SDK Crew tests (`15` tests) | Valid/clarification/unsupported plans; zero category-value previews & canonical summaries; fail-fast overflow locked; zero pre/post `in_flight_requests`; zero tools; shared `ProviderRequestBudget`; lazy CrewAI import | Data Analyst, Verifier, Reporter, full Flow |
| **3.3** *(Implemented — Verified Offline)* | Data Analyst stage & deterministic claim-level verification | 3.2 (`715ea12`) | `analysis_models.py`, `analyst_stage.py`, `revalidate_validated_plan`, `derive_stage_permitted_tools`, `verify_candidate_analysis_claims`, defensive `AnalyticalToolContext` profile/schema/ID accessors, `11` new tests | Preserves Phase 2 `run_analytical_investigation()`, fail-closed `verify_candidate_output()`, and `1e-9` abs / `1e-6` rel float tolerance policy; independent plan revalidation; least-privilege stage tools; shared context/budget without reset or release; round-local `finding_id` with composite `(round_number, finding_id)` identity; provisional `effective_answer_status`; detached snapshot semantics; fatal integrity failures (including `evidence_id` mismatch) never downgraded; native integrity & swallowed-budget gates active | Verification Analyst LLM, automatic re-analysis, Reporter, full Flow |
| **3.4** | Verification Analyst & bounded re-analysis policy | 3.3 | Verification models (`CandidateVerificationAssessment`, `ReAnalysisRequest`, `ValidatedVerificationAssessment`), `verifier_stage.py`, deterministic policy gate, tests | Cannot override deterministic rejections; `tools=[]`; enforces `max_reanalysis_rounds=1` & budget reserve checks; safe downgrade on budget exhaustion | Reporter, full Flow |
| **3.5** | Report Generator & deterministic report/chart validator | 3.4 | `ChartSpec`, `CandidateAnalyticalReport`, `FinalAnalyticalReport`, `report_validator.py`, `reporter_stage.py`, tests | `tools=[]`; attaches authoritative `VerifiedAnalyticalFinding`s & `EvidenceRecord` snapshots; validates `ChartSpec` against authoritative evidence only; merges deterministic warnings; segregates unverified prose | Full Flow wiring, frontend chart rendering |
| **3.6** | Multi-agent CrewAI Flow integration | 3.2–3.5 | `MultiAgentWorkflowState`, `MultiAgentWorkflowConfig`, `MultiAgentInvestigationFlow`, public `run_multi_agent_investigation()`, optional `StageScopedProviderBudget`, unit + Flow tests | Acyclic Flow DAG (`PENDING -> ... -> COMPLETED / FAILED`), atomic frozen transitions, single shared budget & context, `finally:` cleanup, `FAILED` retains 0 `EvidenceRecord`s, `COMPLETED` exposes deep-copied `get_evidence()` | FastAPI, PostgreSQL, React, Phase 5 benchmarks |
| **3.7** | End-to-end integration testing, adversarial verification, & Phase 3 closure | 3.6 | Comprehensive mocked-SDK multi-agent offline suite (happy path, clarification, unsupported, deterministic rejection + 1 bounded re-analysis, budget exhaustion across stages, context overflow, mid-run native downgrade, prompt injection, secret redaction, consecutive-run isolation, `KeyboardInterrupt` cleanup) + Phase 3 closure docs | All Phase 1–3 tests passing offline (`0` warnings, `0` network, `0` repo artifacts), clean Ruff/`pip check`/lockfiles, Phase 3 closure report | Phase 4 (API/DB/UI/`TD-008`), Phase 5 benchmarks, live calls without explicit approval |
