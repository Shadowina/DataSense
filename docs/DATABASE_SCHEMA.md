# Database Schema Specification (Phase 4 — Proposed)

> **Status: Proposed (Phase 4 — Not Implemented).** No PostgreSQL tables, SQLAlchemy ORM models, or Alembic migrations exist yet. This specification defines the canonical Phase 4 persistence and durable queue contract aligned with `docs/FULL_STACK_APPLICATION_DESIGN.md` and `docs/API_SPEC.md`.

## 1. General Conventions

- **Engine & Tooling:** PostgreSQL (16+ target), synchronous SQLAlchemy 2.x, Psycopg 3 (`psycopg`), and Alembic as sole schema-migration owner (never auto-creating tables at runtime).
- **Identifiers & Timestamps:** UUID primary keys (`UUID`) and timezone-aware UTC timestamps (`TIMESTAMPTZ`). Ordinary audit `created_at` defaults may use `now()`, whereas **all time-sensitive lease acquisition, renewal, expiry, recovery, cancellation, and result-publication predicates MUST acquire the job row lock (`FOR UPDATE`) first and evaluate fresh database wall-clock time via `clock_timestamp()`** (because PostgreSQL `now()` / `CURRENT_TIMESTAMP` return transaction start time, not post-lock wall-clock time).
- **Cross-Owner Integrity:** Owned parent tables (`datasets`, `analyses`) declare composite unique keys `(id, user_id)` so child tables (`analyses`, `jobs`) enforce **composite foreign keys** `(dataset_id, user_id)` / `(analysis_id, user_id)`. This prevents cross-owner resource linking directly at the database level in addition to application-layer query scoping.
- **Short Transactions:** All writes occur inside short, explicit ACID transactions. Database transactions and row locks are **never** held across file streaming, LLM gateway calls, or container execution.
- **Bounded JSONB:** JSONB columns store strictly validated, byte-bounded payloads derived from Phase 1–3 Pydantic contracts—never unbounded raw CSV dumps, raw prompts, credentials, or raw CrewAI objects.

---

## 2. Table Specifications *(Proposed)*

### 2.1 `users`
- **Purpose:** Registered application user accounts owning datasets, analyses, sessions, and jobs.
- **Columns:**
  - `id` `UUID` PK, `NOT NULL`
  - `email` `VARCHAR(320)` `NOT NULL` (stored normalized lowercase/trimmed)
  - `password_hash` `TEXT` `NOT NULL` (encoded Argon2id hash with unique salt; never plaintext)
  - `is_active` `BOOLEAN` `NOT NULL` DEFAULT `true`
  - `created_at` `TIMESTAMPTZ` `NOT NULL`
  - `updated_at` `TIMESTAMPTZ` `NOT NULL`
- **Constraints & Indexes:**
  - `UNIQUE (email)` (case-normalized unique email)
  - `CHECK (length(btrim(email)) > 0)` and `CHECK (length(password_hash) > 0)`
- **Ownership, Lifecycle & Deletion:** Root owner entity. Deactivating or deleting a user revokes active `user_sessions` and requires explicit cleanup of owned private CSV files before or alongside cascading row deletion.
- **Sensitive Fields & Retention:** `email` (PII), `password_hash` (credential material — never logged or returned in API responses). Retain while account is active; purge on explicit account deletion policy.

### 2.2 `user_sessions`
- **Purpose:** Server-managed opaque cookie sessions enabling immediate server-side revocation, idle/absolute expiration, and session-fixation rotation.
- **Columns:**
  - `id` `UUID` PK, `NOT NULL`
  - `user_id` `UUID` FK -> `users(id)` `ON DELETE CASCADE`, `NOT NULL`
  - `token_hash` `CHAR(64)` `NOT NULL` (hex-encoded `SHA-256` or keyed `HMAC-SHA256` digest of 256-bit opaque session token; raw token is never stored)
  - `csrf_token_hash` `CHAR(64)` `NOT NULL` (digest or server-bound verifier for synchronizer CSRF token associated with this session)
  - `created_at` `TIMESTAMPTZ` `NOT NULL`
  - `last_seen_at` `TIMESTAMPTZ` `NOT NULL`
  - `expires_at` `TIMESTAMPTZ` `NOT NULL` (provisional absolute expiry: `created_at + 7 days`)
  - `idle_expires_at` `TIMESTAMPTZ` `NOT NULL` (provisional sliding idle expiry: `last_seen_at + 24 hours`, capped at `expires_at`)
  - `revoked_at` `TIMESTAMPTZ` `NULL`
- **Constraints & Indexes:**
  - `UNIQUE (token_hash)`
  - `CHECK (expires_at > created_at)` and `CHECK (idle_expires_at <= expires_at)`
  - Index on `(user_id)` for logout-all / revocation; partial index on `(expires_at)` `WHERE revoked_at IS NULL` for bounded expiration sweeps.
- **Ownership, Lifecycle & Deletion:** Owned by `user_id`. Valid iff `revoked_at IS NULL AND clock_timestamp() < expires_at AND clock_timestamp() < idle_expires_at`. Login rotates/creates a fresh row and invalidates any pre-authentication CSRF bootstrap state; logout sets `revoked_at = clock_timestamp()`. *(Note: Whether pre-authentication CSRF uses a short-lived server-stored bootstrap table or a stateless HMAC-signed double-submit cookie is subject to Phase 4.3 security review.)*
- **Sensitive Fields & Retention:** `token_hash`, `csrf_token_hash` (never logged or returned). Periodically delete expired/revoked rows past a short audit window (e.g., 7–30 days).

### 2.3 `datasets`
- **Purpose:** Authoritative metadata, private storage reference, ingestion readiness state, and deterministic `DatasetProfile` for uploaded CSV datasets.
- **Columns:**
  - `id` `UUID` PK, `NOT NULL`
  - `user_id` `UUID` FK -> `users(id)` `ON DELETE CASCADE`, `NOT NULL`
  - `original_filename` `VARCHAR(255)` `NOT NULL` (sanitized untrusted display label only; never used as a filesystem path)
  - `storage_key` `VARCHAR(255)` `NOT NULL` (server-generated private storage identifier outside public web root)
  - `file_size_bytes` `BIGINT` `NOT NULL`
  - `file_sha256` `CHAR(64)` `NOT NULL` (SHA-256 of raw uploaded CSV bytes computed during bounded streaming)
  - `status` `VARCHAR(32)` `NOT NULL` (`uploaded`, `profiling`, `ready`, `failed`, `deleting`)
  - `dataset_fingerprint` `CHAR(64)` `NULL` (canonical SHA-256 over normalized profiled dataset; populated when `ready` and verified against every analytical session)
  - `profile_id` `VARCHAR(128)` `NULL` (`DatasetProfile.profile_id`, populated when `ready`)
  - `row_count` `INTEGER` `NULL`
  - `column_count` `INTEGER` `NULL`
  - `profile_schema_version` `VARCHAR(32)` `NULL`
  - `profile_json` `JSONB` `NULL` (validated `DatasetProfile` JSON; bounded, excludes raw CSV rows)
  - `error_code` `VARCHAR(100)` `NULL` (sanitized profiling/storage error code when `failed`)
  - `error_summary` `VARCHAR(500)` `NULL` (sanitized user-safe message when `failed`)
  - `created_at` `TIMESTAMPTZ` `NOT NULL`
  - `updated_at` `TIMESTAMPTZ` `NOT NULL`
  - `profiled_at` `TIMESTAMPTZ` `NULL`
  - `deleted_at` `TIMESTAMPTZ` `NULL`
- **Constraints & Indexes:**
  - `UNIQUE (id, user_id)` (supports composite owner FK from `analyses` and `jobs`)
  - `UNIQUE (storage_key)`
  - `CHECK (status IN ('uploaded', 'profiling', 'ready', 'failed', 'deleting'))`
  - `CHECK (file_size_bytes > 0)` and `CHECK (row_count IS NULL OR row_count >= 0)` and `CHECK (column_count IS NULL OR column_count >= 1)`
  - `CHECK (status <> 'ready' OR (profile_json IS NOT NULL AND dataset_fingerprint IS NOT NULL AND profile_id IS NOT NULL AND row_count IS NOT NULL AND column_count IS NOT NULL))`
  - `CHECK (status <> 'failed' OR (error_code IS NOT NULL AND error_summary IS NOT NULL))`
  - Index on `(user_id, created_at DESC)` for paginated owner listing; index on `(user_id, status)`.
- **Ownership, Lifecycle & Deletion:** Owned strictly by `user_id`. Deletion transitions to `deleting`, cancels/fences active jobs referencing the dataset, deletes private CSV bytes, and cascades/purges derived `analyses`, `jobs`, `reports`, `findings`, `evidence`, and `analysis_events`.
- **Sensitive Fields & Retention:** `original_filename`, `profile_json` (contains column names and top category previews up to `ProfilerConfig.top_categories_limit`). Never exposed across users; purged upon user deletion request.

### 2.4 `analyses`
- **Purpose:** User-submitted natural-language analytical investigations bound to a single owner and a single `ready` dataset, separating technical lifecycle from semantic report outcomes.
- **Columns:**
  - `id` `UUID` PK, `NOT NULL`
  - `user_id` `UUID` FK -> `users(id)` `ON DELETE CASCADE`, `NOT NULL`
  - `dataset_id` `UUID` `NOT NULL`
  - `dataset_fingerprint` `CHAR(64)` `NOT NULL` (snapshot of `datasets.dataset_fingerprint` at submission time; verified by analytical worker)
  - `question` `TEXT` `NOT NULL` (bounded to engine `MAX_QUESTION_LENGTH`)
  - `status` `VARCHAR(32)` `NOT NULL` (`queued`, `running`, `completed`, `failed`, `cancelled` — mirrors durable job technical lifecycle)
  - `workflow_status` `VARCHAR(32)` `NULL` (engine `MultiAgentWorkflowStatus`: `pending`, `planning`, `analyzing`, `verifying`, `reanalyzing`, `reporting`, `completed`, `failed`)
  - `answer_status` `VARCHAR(32)` `NULL` (`answered`, `insufficient_evidence`, `needs_clarification`, `unsupported` — set ONLY when `status = 'completed'`)
  - `answer_completeness` `VARCHAR(32)` `NULL` (`complete`, `partial`, `insufficient` — set ONLY when `status = 'completed'`)
  - `model_provider` `VARCHAR(32)` `NOT NULL` (e.g., `gemini`)
  - `model_name` `VARCHAR(128)` `NOT NULL`
  - `metrics_json` `JSONB` `NULL` (validated `MultiAgentExecutionMetrics` JSON)
  - `error_code` `VARCHAR(100)` `NULL` (sanitized `FlowFailureInfo.error_code` or infra code)
  - `error_reason` `VARCHAR(100)` `NULL` (sanitized allowlisted reason)
  - `error_summary` `VARCHAR(500)` `NULL` (sanitized generic failure message)
  - `cancel_requested_at` `TIMESTAMPTZ` `NULL`
  - `started_at` `TIMESTAMPTZ` `NULL`
  - `completed_at` `TIMESTAMPTZ` `NULL`
  - `created_at` `TIMESTAMPTZ` `NOT NULL`
  - `updated_at` `TIMESTAMPTZ` `NOT NULL`
- **Constraints & Indexes:**
  - `UNIQUE (id, user_id)` (supports composite owner FK from `jobs`)
  - **Composite FK:** `FOREIGN KEY (dataset_id, user_id) REFERENCES datasets(id, user_id) ON DELETE CASCADE` (blocks cross-owner dataset binding at DB level)
  - `CHECK (status IN ('queued', 'running', 'completed', 'failed', 'cancelled'))`
  - `CHECK (workflow_status IS NULL OR workflow_status IN ('pending', 'planning', 'analyzing', 'verifying', 'reanalyzing', 'reporting', 'completed', 'failed'))`
  - `CHECK (answer_status IS NULL OR answer_status IN ('answered', 'insufficient_evidence', 'needs_clarification', 'unsupported'))`
  - `CHECK (answer_completeness IS NULL OR answer_completeness IN ('complete', 'partial', 'insufficient'))`
  - `CHECK ((status = 'completed' AND answer_status IS NOT NULL AND answer_completeness IS NOT NULL AND error_code IS NULL) OR (status <> 'completed' AND answer_status IS NULL AND answer_completeness IS NULL))`
  - Index on `(user_id, created_at DESC)` and `(dataset_id, created_at DESC)`.
- **Ownership, Lifecycle & Deletion:** Owned by `user_id`; cascades on dataset or user deletion.
- **Sensitive Fields & Retention:** `question` (user-supplied analytical intent). Retained with parent dataset until dataset/account deletion.

### 2.5 `jobs`
- **Purpose:** Shared PostgreSQL durable queue coordinating isolated profiling and analytical worker executions with atomic `FOR UPDATE SKIP LOCKED` claiming, leases, fencing tokens, cancellation, and failure metadata.
- **Columns:**
  - `id` `UUID` PK, `NOT NULL`
  - `job_type` `VARCHAR(32)` `NOT NULL` (`profile_dataset`, `run_analysis`)
  - `user_id` `UUID` FK -> `users(id)` `ON DELETE CASCADE`, `NOT NULL`
  - `dataset_id` `UUID` `NULL` (populated iff `job_type = 'profile_dataset'`)
  - `analysis_id` `UUID` `NULL` (populated iff `job_type = 'run_analysis'`)
  - `status` `VARCHAR(32)` `NOT NULL` (`queued`, `running`, `completed`, `failed`, `cancelled`)
  - `available_at` `TIMESTAMPTZ` `NOT NULL` (earliest eligible execution time)
  - `attempt_count` `INTEGER` `NOT NULL` DEFAULT `0`
  - `max_attempts` `INTEGER` `NOT NULL` DEFAULT `1` (provisional default `1` for both profiling and analysis)
  - `lease_owner` `VARCHAR(128)` `NULL` (trusted supervisor instance identifier holding active lease)
  - `lease_expires_at` `TIMESTAMPTZ` `NULL` (provisional `clock_timestamp() + 30s`, renewed every `10s`; renewal MUST lock the job row `FOR UPDATE` and require `status = 'running'`, matching `fencing_token`, matching `lease_owner`, `lease_expires_at > clock_timestamp()`, and `cancel_requested_at IS NULL` — an expired lease is never resurrected)
  - `fencing_token` `BIGINT` `NOT NULL` DEFAULT `0` (sole canonical monotonic execution-attempt fence incremented on every `queued -> running` claim; verified alongside `lease_owner` and post-lock `clock_timestamp()` in heartbeat, failure/cancellation, and result-publication transactions — see `docs/FULL_STACK_APPLICATION_DESIGN.md` §7.2)
  - `cancel_requested_at` `TIMESTAMPTZ` `NULL`
  - `started_at` `TIMESTAMPTZ` `NULL`
  - `completed_at` `TIMESTAMPTZ` `NULL`
  - `error_code` `VARCHAR(100)` `NULL`
  - `error_reason` `VARCHAR(100)` `NULL`
  - `error_summary` `VARCHAR(500)` `NULL`
  - `created_at` `TIMESTAMPTZ` `NOT NULL`
  - `updated_at` `TIMESTAMPTZ` `NOT NULL`
- **Constraints & Indexes:**
  - **Composite Owner FKs:**
    - `FOREIGN KEY (dataset_id, user_id) REFERENCES datasets(id, user_id) ON DELETE CASCADE`
    - `FOREIGN KEY (analysis_id, user_id) REFERENCES analyses(id, user_id) ON DELETE CASCADE`
  - **Strict Typed Resource Association (No Unconstrained Polymorphic ID):**
    - `CHECK ((job_type = 'profile_dataset' AND dataset_id IS NOT NULL AND analysis_id IS NULL) OR (job_type = 'run_analysis' AND analysis_id IS NOT NULL AND dataset_id IS NULL))`
  - `CHECK (status IN ('queued', 'running', 'completed', 'failed', 'cancelled'))`
  - `CHECK (attempt_count >= 0 AND max_attempts >= 1 AND attempt_count <= max_attempts)`
  - `CHECK (fencing_token >= 0)`
  - `CHECK (status <> 'running' OR (lease_owner IS NOT NULL AND lease_expires_at IS NOT NULL AND fencing_token >= 1))`
  - **Single Active Job per Resource (Partial Unique Indexes):**
    - `UNIQUE (dataset_id) WHERE job_type = 'profile_dataset' AND status IN ('queued', 'running')`
    - `UNIQUE (analysis_id) WHERE job_type = 'run_analysis' AND status IN ('queued', 'running')`
  - **Queue & Reaper Partial Indexes:**
    - `INDEX idx_jobs_claimable ON jobs (available_at, created_at) WHERE status = 'queued'`
    - `INDEX idx_jobs_running_lease ON jobs (lease_expires_at) WHERE status = 'running'`
    - `INDEX idx_jobs_active_user ON jobs (user_id, status) WHERE status IN ('queued', 'running')`
- **Ownership, Lifecycle & Deletion:** Owned by `user_id`; cascades on parent dataset/analysis deletion. Terminal states (`completed`, `failed`, `cancelled`) are immutable. Profiling (`Phase 4.4`) and analytical (`Phase 4.6`) job submissions share one atomic global + per-user admission coordination mechanism with consistent lock ordering (locking only `users` per user cannot enforce a global cap; exact coordination mechanism and numeric caps remain provisional until implementation review).
- **Sensitive Fields & Retention:** Contains sanitized error codes/summaries only—zero credentials, prompts, or CSV cells. Retain bounded operational history alongside parent dataset/analysis.

### 2.6 `analysis_events`
- **Purpose:** Ordered, sanitized stage execution trace persisted from `MultiAgentWorkflowState.stage_summaries` (and sanitized supervisor lifecycle events) for `GET /api/v1/analyses/{analysis_id}/trace`.
- **Columns:**
  - `id` `UUID` PK, `NOT NULL`
  - `analysis_id` `UUID` FK -> `analyses(id)` `ON DELETE CASCADE`, `NOT NULL`
  - `sequence_number` `INTEGER` `NOT NULL` (`>= 1`)
  - `stage` `VARCHAR(64)` `NOT NULL` (`MultiAgentStageName` or sanitized supervisor milestone)
  - `round_number` `SMALLINT` `NOT NULL` DEFAULT `0` (`0..2`)
  - `status` `VARCHAR(32)` `NOT NULL` (`completed`, `skipped`, `failed`, `cancelled`)
  - `duration_ms` `DOUBLE PRECISION` `NULL` (`>= 0`)
  - `provider_requests_attempted` `INTEGER` `NOT NULL` DEFAULT `0`
  - `tool_calls_admitted` `INTEGER` `NOT NULL` DEFAULT `0`
  - `evidence_created_count` `INTEGER` `NOT NULL` DEFAULT `0`
  - `failure_reason` `VARCHAR(100)` `NULL`
  - `metadata_json` `JSONB` `NOT NULL` DEFAULT `'{}'` (strictly allowlisted scalar counters/denial reasons—never prompts, `tool_args`, raw SQL errors, or dataset rows)
  - `created_at` `TIMESTAMPTZ` `NOT NULL`
- **Constraints & Indexes:**
  - `UNIQUE (analysis_id, sequence_number)`
  - `CHECK (sequence_number >= 1)` and `CHECK (round_number BETWEEN 0 AND 2)`
- **Ownership, Lifecycle & Deletion:** Indirectly owned via `analyses.user_id`; cascades on `analyses` delete. Written atomically when analysis reaches terminal state (`completed` or controlled `failed`).
- **Sensitive Fields & Retention:** Must remain strictly sanitized; purged with parent analysis.

### 2.7 `evidence`
- **Purpose:** Authoritative retained DuckDB `EvidenceRecord` snapshots cited by accepted findings on `completed` analyses, serving `GET /api/v1/analyses/{analysis_id}/evidence/{evidence_id}` and detached chart extraction without duplicating multi-MB evidence blobs inside `reports.report_json`.
- **Columns:**
  - `id` `UUID` PK, `NOT NULL`
  - `analysis_id` `UUID` FK -> `analyses(id)` `ON DELETE CASCADE`, `NOT NULL`
  - `evidence_id` `VARCHAR(64)` `NOT NULL` (authoritative engine `EvidenceRecord.evidence_id`)
  - `dataset_fingerprint` `CHAR(64)` `NOT NULL` (must equal parent `analyses.dataset_fingerprint`)
  - `dataset_profile_id` `VARCHAR(128)` `NOT NULL`
  - `operation_type` `VARCHAR(64)` `NOT NULL`
  - `query_fingerprint` `CHAR(64)` `NOT NULL` (`datasense.query.v2` or `v3`)
  - `executed_query` `TEXT` `NOT NULL` (canonical parameterized/validated DuckDB SQL)
  - `returned_row_count` `INTEGER` `NOT NULL` (`>= 0`)
  - `truncated` `BOOLEAN` `NOT NULL`
  - `serialized_bytes` `INTEGER` `NOT NULL` (`>= 0`)
  - `evidence_record_json` `JSONB` `NOT NULL` (complete validated `EvidenceRecord` JSON preserving `exact_int_string`/`decimal_string`/`iso_date`/`iso_datetime`, bounded by engine `2 MiB` per-result / `8 MiB` cumulative caps)
  - `created_at` `TIMESTAMPTZ` `NOT NULL`
- **Constraints & Indexes:**
  - `UNIQUE (analysis_id, evidence_id)`
  - `CHECK (returned_row_count >= 0 AND serialized_bytes >= 0)`
  - Index on `(analysis_id)` for fast authorized lookup.
- **Ownership, Lifecycle & Deletion:** Owned via `analyses.user_id`; **zero rows persisted on `failed` or `cancelled` analyses** (matching engine failed-state privacy invariant); cascades on `analyses` delete.
- **Sensitive Fields & Retention:** **HIGH SENSITIVITY** — `evidence_record_json` contains actual computed dataset values/categories. Strictly gated by owner AuthZ and `Cache-Control: no-store`; never logged; purged on dataset/analysis deletion.

### 2.8 `findings`
- **Purpose:** Indexed relational projection of accepted `IndexedVerifiedFinding` records for structured querying and UI presentation while preserving exact composite cross-round finding identity.
- **Columns:**
  - `id` `UUID` PK, `NOT NULL`
  - `analysis_id` `UUID` FK -> `analyses(id)` `ON DELETE CASCADE`, `NOT NULL`
  - `round_number` `SMALLINT` `NOT NULL` (`1` or `2`)
  - `finding_id` `VARCHAR(32)` `NOT NULL` (round-local engine ID matching `^F[1-9][0-9]*$`)
  - `presentation_order` `INTEGER` `NOT NULL` (`>= 0`, preserves canonical/report ordering)
  - `evidence_id` `VARCHAR(64)` `NOT NULL`
  - `claim_type` `VARCHAR(32)` `NOT NULL` (`scalar_value`, `tabular_cell`, `top_ranked_cell`)
  - `label` `VARCHAR(200)` `NOT NULL`
  - `verified_value_json` `JSONB` `NOT NULL` (preserves exact scalar/string representation including `exact_int_string`/`decimal_string`)
  - `rendered_statement` `TEXT` `NOT NULL` (authoritative deterministic statement)
  - `finding_json` `JSONB` `NOT NULL` (complete validated `IndexedVerifiedFinding` JSON)
  - `created_at` `TIMESTAMPTZ` `NOT NULL`
- **Constraints & Indexes:**
  - **Composite Finding Identity (Mandatory):** `UNIQUE (analysis_id, round_number, finding_id)` *(bare `finding_id` is NOT unique across Rounds 1 and 2)*
  - `UNIQUE (analysis_id, presentation_order)`
  - **Composite Evidence FK:** `FOREIGN KEY (analysis_id, evidence_id) REFERENCES evidence(analysis_id, evidence_id) ON DELETE CASCADE` (guarantees zero dangling `evidence_id` references inside the database)
  - `CHECK (round_number IN (1, 2))` and `CHECK (presentation_order >= 0)`
- **Ownership, Lifecycle & Deletion:** Owned via `analyses.user_id`; cascades on `analyses` delete. Written atomically in the same publication transaction as `reports` and `evidence`.
- **Sensitive Fields & Retention:** Contains verified dataset-derived metrics/labels; same ownership and retention controls as `evidence`.

### 2.9 `reports`
- **Purpose:** Canonical persisted analytical report record for a `completed` analysis (`1:1` with `analyses`).
- **Columns:**
  - `id` `UUID` PK, `NOT NULL`
  - `analysis_id` `UUID` FK -> `analyses(id)` `ON DELETE CASCADE`, `NOT NULL`
  - `schema_version` `VARCHAR(32)` `NOT NULL` (application projection schema version, e.g., `datasense.report_projection.v1`)
  - `report_generation_mode` `VARCHAR(32)` `NOT NULL` (`model_assisted`, `deterministic_non_answer`)
  - `rounds_analyzed` `SMALLINT` `NOT NULL` (`0..2`)
  - `answer_status` `VARCHAR(32)` `NOT NULL` (`answered`, `insufficient_evidence`, `needs_clarification`, `unsupported`)
  - `answer_completeness` `VARCHAR(32)` `NOT NULL` (`complete`, `partial`, `insufficient`)
  - `report_title` `VARCHAR(160)` `NOT NULL` (authoritative neutral title)
  - `report_json` `JSONB` `NOT NULL` (validated application report projection payload — distinct from engine `FinalAnalyticalReport` because raw `evidence_records` live in `evidence`; see Section 3 below)
  - `created_at` `TIMESTAMPTZ` `NOT NULL`
- **Constraints & Indexes:**
  - `UNIQUE (analysis_id)` (prevents duplicate report publication per analysis)
  - `CHECK (report_generation_mode IN ('model_assisted', 'deterministic_non_answer'))`
  - `CHECK (rounds_analyzed BETWEEN 0 AND 2)`
  - `CHECK (answer_status IN ('answered', 'insufficient_evidence', 'needs_clarification', 'unsupported'))`
  - `CHECK (answer_completeness IN ('complete', 'partial', 'insufficient'))`
- **Ownership, Lifecycle & Deletion:** Owned via `analyses.user_id`; created once atomically upon fenced job completion; immutable thereafter; cascades on `analyses` delete.
- **Sensitive Fields & Retention:** Contains analytical findings summaries, chart specs, and unverified commentary. Served with `Cache-Control: no-store` strictly to owning user.

---

## 3. Report Persistence Transformation and Authority Policy *(Proposed)*

The Phase 3 engine's `FinalAnalyticalReport` (`backend/src/datasense/orchestration/report_models.py:1073`) embeds `evidence_records: tuple[EvidenceRecord, ...]` and enforces 1-to-1 alignment between `verified_findings`, `evidence_references`, and `evidence_records`. Phase 4 preserves `FinalAnalyticalReport` unchanged in the engine while applying a **deterministic, versioned persistence transformation** inside the fenced publication transaction so multi-MB evidence payloads are not duplicated across `reports` and `evidence`:

1. **Pre-Transformation Validation & Failure Rollback:**
   - Before transformation, the supervisor validates the **complete** worker result contract (`MultiAgentWorkflowState` + `FinalAnalyticalReport`, including `evidence_records` alignment, `dataset_fingerprint` parity, composite `(round_number, finding_id)` uniqueness, `ChartSpec` references, finite-number rules, and exact numeric string preservation).
   - Malformed or inconsistent worker outputs are rejected before persistence (or roll back the entire publication transaction) and never publish partial rows.
2. **Authoritative Source per Field (Application Projection vs. Engine Model):**
   - **`reports.report_json` (`schema_version = "datasense.report_projection.v1"`):** Explicitly an **application-owned persisted projection** with its own strict schema—**NOT** an unchanged engine `FinalAnalyticalReport` JSON—because it intentionally excludes raw `evidence_records` row payloads. It is authoritative for report metadata (`report_title`, `question`, `dataset_fingerprint`, `dataset_profile_id`, `rounds_analyzed`, `effective_verification_decision`, `answer_status`, `answer_completeness`, `report_generation_mode`), `evidence_references` (lightweight summaries), `validated_chart_specs` (authoritative structure + segregated `unverified_presentation`), `data_quality_observations`, `deterministic_limitations`, `unverified_commentary`, and `report_verification_notice`.
   - **`evidence.evidence_record_json`:** Single authoritative store for full `EvidenceRecord` row payloads keyed by `(analysis_id, evidence_id)` (preserving `exact_int_string`, `decimal_string`, `iso_date`, `iso_datetime`, `warnings`, and `precision_limitations`, bounded by engine `12`-record / `8 MiB` limits).
   - **Composite Finding Identity & Prevention of Contradictory Duplicates:** Findings are uniquely keyed by `(analysis_id, round_number, finding_id)` and constrained by composite FK `(analysis_id, evidence_id) -> evidence(analysis_id, evidence_id)`. Under Option A below, `findings` rows are derived deterministically in the same atomic transaction and are immutable after publication (zero independent mutation path that could contradict `reports.report_json`).
   - **`analyses.metrics_json` & `analysis_events`:** Authoritative persisted store for `MultiAgentExecutionMetrics` and sanitized `StageExecutionSummary` records, committed in the same fenced transaction.
3. **Read-Path & Reconstruction Qualification:**
   - `GET /api/v1/analyses/{id}/results` reads `reports.report_json` + `analyses.metrics_json` directly (fast, compact, zero multi-MB row dump) while returning `evidence_references` and `validated_chart_specs`.
   - `GET /api/v1/analyses/{id}/evidence/{evidence_id}` reads the single authorized row from `evidence`.
   - `GET /api/v1/analyses/{id}/charts/{chart_id}/data` fetches the matching `ChartSpec` from `reports.report_json` and the cited `EvidenceRecord` from `evidence`, runs detached `extract_chart_data()` (preserving `exact_int_string`/`decimal_string`), and returns validated chart points on demand.
   - **No Unverified Lossless-Reconstruction Claim:** Because `reports.report_json` is a split application projection rather than an unchanged `FinalAnalyticalReport`, Phase 4 does **not** claim lossless reconstruction of engine `FinalAnalyticalReport` unless Phase 4.6 explicitly defines a deterministic reconstruction helper (rejoining `reports.report_json` + ordered `evidence` rows) and verifies `FinalAnalyticalReport.model_validate(...)` round-trip parity via automated tests.
4. **Open Normalization Decision (Phase 4.3 / 4.6 Review):**
   - *Option A (Recommended):* `reports.report_json` (`datasense.report_projection.v1`, omitting `evidence_records`) + `evidence` table + immutable derived `findings` table populated in one atomic transaction (avoiding contradictory duplicates via write-once immutability).
   - *Option B (Minimalist alternative):* Omit the derived `findings` table in Phase 4 MVP and store findings solely inside `reports.report_json` while keeping `evidence` separate for bounded lookup and chart extraction. Exact choice will be finalized before generating Phase 4.3/4.6 Alembic migrations.
