# API Specification (Phase 4 — Proposed)

> **Status: Proposed (Phase 4 — Not Implemented).** No FastAPI endpoints or HTTP services exist yet in the repository. This document defines the proposed `/api/v1` HTTP contract aligned with `docs/FULL_STACK_APPLICATION_DESIGN.md` and `docs/DATABASE_SCHEMA.md`.

---

## 1. Global API Conventions & Security Rules *(Proposed)*

- **Base Path:** `/api/v1`
- **Content Types:** JSON (`application/json`) for all requests/responses except `POST /api/v1/datasets` (`multipart/form-data`). JSON serialization enforces strict finite numbers (`allow_nan=False`) and preserves precision-sensitive exact strings (`exact_int_string`, `decimal_string`).
- **Request Correlation:** Every response includes `X-Request-Id: <uuid>` matching `error.request_id` on failures.
- **Authentication:** Server-managed opaque cookie session (`HttpOnly`, `SameSite=Lax`, host-only, `Path=/`, `Secure` in HTTPS; explicit dev-only local HTTP flag). Never accept session tokens in URLs or JSON bodies.
- **Authorization:** Every protected resource is strictly scoped to `current_user.id` at the persistence query boundary. Inaccessible or unknown UUIDs return consistent `404 Not Found` (reducing resource existence disclosure).
- **CSRF Protection:** All state-changing routes (`POST`, `PUT`, `PATCH`, `DELETE`) require explicit `Origin`/`Referer` allowlist validation **plus** a valid `X-CSRF-Token` header. Authenticated mutations use a **synchronizer CSRF token** verified against `user_sessions.csrf_token_hash`. Pre-authentication mutations (`/auth/login`, `/auth/register`) require a short-lived browser-context-bound pre-authentication CSRF token (either a server-stored pre-auth synchronizer token or a stateless HMAC-signed double-submit cookie—exact mechanism subject to Phase 4.3 security review; invalidated upon successful login). Zero state-changing `GET` routes.
- **CORS:** Exact configured frontend origin allowlist with `allow_credentials=True`; never `*`.
- **Caching Policy:** All authenticated responses return `Cache-Control: no-store`.
- **Asynchronous Submission Semantics:** `202 Accepted` indicates only that the resource and durable PostgreSQL job were persisted and queued—**never** that profiling or analytical execution succeeded. Never return a successful report before validated, fenced atomic publication.
- **Consistent Error Envelope:**
  ```json
  {
    "error": {
      "code": "INVALID_DATASET",
      "message": "The uploaded CSV could not be processed.",
      "request_id": "550e8400-e29b-41d4-a716-446655440000"
    }
  }
  ```
  Never return raw Python exceptions, SQL errors, provider bodies, credentials, private filesystem paths, `tool_args`, or raw CSV rows in error responses.

---

## 2. Application Health Endpoints *(Proposed)*

### `GET /api/v1/health`
- **Purpose:** Process liveness probe (does not query external dependencies).
- **AuthN / AuthZ / CSRF:** Public / None / Not required.
- **Response (`200 OK`):** `{ "status": "ok" }` (never exposes version secrets, env vars, DB URLs, or host paths).

### `GET /api/v1/ready`
- **Purpose:** Dependency readiness probe verifying minimal database connectivity (`SELECT 1`) and private storage root accessibility.
- **AuthN / AuthZ / CSRF:** Public / None / Not required.
- **Responses:**
  - `200 OK`: `{ "status": "ready", "checks": { "database": "ok", "storage": "ok" } }`
  - `503 Service Unavailable`: `{ "status": "not_ready", "checks": { "database": "unavailable", "storage": "ok" } }` (sanitized status strings only; zero hostnames, paths, or connection errors).

---

## 3. Authentication Endpoints *(Proposed)*

### `GET /api/v1/auth/csrf`
- **Purpose:** Issue or return the active CSRF token for the browser SPA. When unauthenticated, issues a short-lived pre-authentication CSRF token bound to the caller's browser context (exact mechanism—pre-auth server-stored synchronizer token vs. signed double-submit cookie—subject to Phase 4.3 review); when authenticated, returns the active session-bound synchronizer CSRF token.
- **AuthN / AuthZ / CSRF:** Public or Authenticated / None / Not required (`Cache-Control: no-store`).
- **Response (`200 OK`):** `{ "csrf_token": "<opaque-token>" }`.

### `POST /api/v1/auth/register`
- **Purpose:** Create a new local user account when explicitly enabled (`DATASENSE_ALLOW_REGISTRATION=true` in local development; disabled by default outside dev).
- **AuthN / AuthZ / CSRF:** Public / Feature-gated (`403 REGISTRATION_DISABLED` when disabled) / Requires browser-context-bound pre-auth `X-CSRF-Token` + `Origin` check (invalidated on success). Rate-limited per IP and normalized email *(thresholds provisional until Phase 4.3)*.
- **Request:** `{ "email": "user@example.com", "password": "<bounded string; e.g. provisional 12..128 chars>" }` (strict Pydantic `extra="forbid"`; exact length policy and Argon2id parameters provisional until Phase 4.3 review).
- **Response (`201 Created`, sets rotated session cookie & invalidates pre-auth CSRF state, `Cache-Control: no-store`):** `{ "user": { "id": "uuid", "email": "user@example.com", "created_at": "..." }, "csrf_token": "<session-csrf-token>" }`.
- **Errors:** `400`/`422` (`VALIDATION_ERROR`), `403` (`REGISTRATION_DISABLED`, `CSRF_INVALID`), `409` (`EMAIL_ALREADY_REGISTERED` or generic policy as finalized in 4.3), `429` (`RATE_LIMITED`).

### `POST /api/v1/auth/login`
- **Purpose:** Authenticate email + password via Argon2id, rotate session cookie (session fixation protection), invalidate pre-authentication CSRF bootstrap state, and issue a fresh session-bound synchronizer CSRF token.
- **AuthN / AuthZ / CSRF:** Public / None / Requires browser-context-bound pre-auth `X-CSRF-Token` + `Origin` check. Rate-limited per IP and normalized email *(thresholds provisional until Phase 4.3)*.
- **Request:** `{ "email": "user@example.com", "password": "<string>" }` (bounded length).
- **Response (`200 OK`, `Set-Cookie`, `Cache-Control: no-store`):** `{ "user": { "id": "uuid", "email": "user@example.com" }, "csrf_token": "<session-csrf-token>" }`.
- **Errors:** `401 Unauthorized` (`INVALID_CREDENTIALS` — identical generic message for unknown email and wrong password, with constant-time dummy verification), `403` (`CSRF_INVALID`), `422` (`VALIDATION_ERROR`), `429` (`RATE_LIMITED`).

### `POST /api/v1/auth/logout`
- **Purpose:** Immediately revoke the active server-side session row and clear the session cookie.
- **AuthN / AuthZ / CSRF:** Authenticated / Own session / Requires session-bound `X-CSRF-Token` + `Origin` check.
- **Response (`204 No Content`, clears cookie, `Cache-Control: no-store`).**
- **Errors:** `401` (`UNAUTHENTICATED`), `403` (`CSRF_INVALID`).

### `GET /api/v1/auth/me`
- **Purpose:** Return currently authenticated user profile and active session CSRF token for SPA hydration.
- **AuthN / AuthZ / CSRF:** Authenticated / Own session / Not required (`Cache-Control: no-store`).
- **Response (`200 OK`):** `{ "user": { "id": "uuid", "email": "user@example.com", "created_at": "..." }, "csrf_token": "<session-csrf-token>" }`.
- **Errors:** `401` (`UNAUTHENTICATED`).

---

## 4. Dataset Endpoints *(Proposed)*

### `POST /api/v1/datasets`
- **Purpose:** Stream-upload a CSV file into private storage (bounded `<= 10 MiB`, matching `ProfilerConfig.max_file_size_bytes`) and atomically enqueue an isolated `profile_dataset` job. Does **not** parse untrusted CSV contents in-process.
- **AuthN / AuthZ / CSRF:** Authenticated / Owner = `current_user.id` / Requires `X-CSRF-Token` + `Origin` check.
- **Request:** `multipart/form-data` with single `file` field (`.csv` extension check; server never trusts browser MIME or filename for storage path).
- **Payload Limits:** Hard streaming byte cap (`10 MiB` default, aligned across proxy/ASGI/FastAPI/engine) + per-user and global storage quotas + active-job admission limits.
- **Response (`202 Accepted`, `Cache-Control: no-store`):**
  ```json
  {
    "dataset_id": "uuid",
    "original_filename": "sales.csv",
    "file_size_bytes": 12345,
    "status": "uploaded",
    "job_id": "uuid",
    "job_status": "queued",
    "created_at": "2026-12-07T00:00:00Z"
  }
  ```
- **Errors:** `400` (`INVALID_UPLOAD`), `401` (`UNAUTHENTICATED`), `403` (`CSRF_INVALID`), `413` (`FILE_TOO_LARGE` / `STORAGE_QUOTA_EXCEEDED`), `429` (`ADMISSION_LIMIT_EXCEEDED` / `RATE_LIMITED`), `503` (`SERVICE_UNAVAILABLE`).

### `GET /api/v1/datasets`
- **Purpose:** Paginated list of the authenticated user's non-deleted datasets.
- **AuthN / AuthZ / CSRF:** Authenticated / `user_id == current_user.id` / Not required (`Cache-Control: no-store`).
- **Query Params:** `limit` (`1..100`, default `20`), `offset` (`>= 0`, default `0`, or cursor pagination finalized in 4.4).
- **Response (`200 OK`):** `{ "items": [ { "dataset_id": "...", "original_filename": "...", "file_size_bytes": 12345, "status": "ready", "row_count": 1000, "column_count": 8, "created_at": "...", "profiled_at": "..." } ], "total": 1, "limit": 20, "offset": 0 }`.

### `GET /api/v1/datasets/{dataset_id}`
- **Purpose:** Retrieve metadata, readiness status (`uploaded`, `profiling`, `ready`, `failed`, `deleting`), profiling job status, and sanitized profiling error summary (if `failed`).
- **AuthN / AuthZ / CSRF:** Authenticated / Owner-scoped (`404` if missing or owned by another user) / Not required (`Cache-Control: no-store`).
- **Response (`200 OK`):** Metadata envelope including `dataset_fingerprint` (when `ready`), `row_count`, `column_count`, `status`, `job_status`, `error_code`, `error_summary`.

### `GET /api/v1/datasets/{dataset_id}/profile`
- **Purpose:** Retrieve deterministic `DatasetProfile` JSON once profiling succeeded.
- **AuthN / AuthZ / CSRF:** Authenticated / Owner-scoped (`404` if inaccessible) / Not required (`Cache-Control: no-store`).
- **Lifecycle Restriction:** Available **only** when `datasets.status == "ready"`; returns `409 Conflict` (`DATASET_NOT_READY`) when `uploaded`/`profiling`/`failed`/`deleting`.
- **Response (`200 OK`):** Validated `DatasetProfile` payload (`dataset_id`, `dataset_fingerprint`, `profile`).

### `DELETE /api/v1/datasets/{dataset_id}`
- **Purpose:** Safely delete an owned dataset, requesting cancellation on any queued/running jobs referencing it and removing stored CSV bytes and derived records per retention policy.
- **AuthN / AuthZ / CSRF:** Authenticated / Owner-scoped (`404` if inaccessible) / Requires `X-CSRF-Token` + `Origin` check.
- **Responses:** `204 No Content` (deleted immediately) or `202 Accepted` (`{ "dataset_id": "...", "status": "deleting" }` when active jobs must terminate first).
- **Errors:** `401`, `403` (`CSRF_INVALID`), `404` (`RESOURCE_NOT_FOUND`), `409` (`DATASET_DELETION_IN_PROGRESS`).

---

## 5. Analysis, Evidence, Chart, and Trace Endpoints *(Proposed)*

### `POST /api/v1/analyses`
- **Purpose:** Validate a question against an owned `ready` dataset, enforce atomic per-user and global admission limits, and enqueue a durable `run_analysis` job.
- **AuthN / AuthZ / CSRF:** Authenticated / Dataset owner-scoped (`404` if dataset missing/unowned) / Requires `X-CSRF-Token` + `Origin` check.
- **Request (strict `extra="forbid"`):**
  ```json
  {
    "dataset_id": "uuid",
    "question": "Which region had the highest total revenue?"
  }
  ```
  - `question` bounded to engine `MAX_QUESTION_LENGTH` (non-blank, control-char validated).
  - **Duplicate Submission Policy:** Submitting the same question creates a distinct `analysis_id` unless an optional client `Idempotency-Key` header is explicitly approved in Phase 4.6; admission limits prevent spam/flooding.
- **Lifecycle Restriction:** Requires `datasets.status == "ready"`; returns `409 Conflict` (`DATASET_NOT_READY`) otherwise.
- **Response (`202 Accepted`, `Cache-Control: no-store`):**
  ```json
  {
    "analysis_id": "uuid",
    "dataset_id": "uuid",
    "job_id": "uuid",
    "status": "queued",
    "created_at": "2026-12-07T00:00:00Z"
  }
  ```
- **Errors:** `401`, `403` (`CSRF_INVALID`), `404` (`RESOURCE_NOT_FOUND`), `409` (`DATASET_NOT_READY`), `422` (`VALIDATION_ERROR`), `429` (`ADMISSION_LIMIT_EXCEEDED` / `RATE_LIMITED`), `503`.

### `GET /api/v1/analyses`
- **Purpose:** Paginated list of the authenticated user's analyses (optional `dataset_id` filter).
- **AuthN / AuthZ / CSRF:** Authenticated / Owner-scoped / Not required (`Cache-Control: no-store`).
- **Query Params:** `dataset_id` (optional UUID), `limit` (`1..100`, default `20`), `offset` (`>= 0`, default `0`).
- **Response (`200 OK`):** Paginated summary items containing `analysis_id`, `dataset_id`, `question`, technical `status`, `cancel_requested`, semantic `answer_status`, `answer_completeness`, timestamps.

### `GET /api/v1/analyses/{analysis_id}`
- **Purpose:** Polling endpoint returning technical job status (`queued`, `running`, `completed`, `failed`, `cancelled`), `cancel_requested` boolean, coarse stage/timestamps, semantic `answer_status`/`answer_completeness` (when `completed`), and sanitized failure info (when `failed`).
- **AuthN / AuthZ / CSRF:** Authenticated / Owner-scoped (`404` if inaccessible) / Not required (`Cache-Control: no-store`).
- **Response (`200 OK`):**
  ```json
  {
    "analysis_id": "uuid",
    "dataset_id": "uuid",
    "status": "completed",
    "cancel_requested": false,
    "workflow_status": "completed",
    "answer_status": "answered",
    "answer_completeness": "complete",
    "model_provider": "gemini",
    "model_name": "gemini-3.5-flash-lite",
    "started_at": "...",
    "completed_at": "...",
    "error": null
  }
  ```

### `GET /api/v1/analyses/{analysis_id}/results`
- **Purpose:** Retrieve the validated, versioned application report projection (`datasense.report_projection.v1`, derived deterministically from `FinalAnalyticalReport` while keeping multi-MB `evidence_records` rows in the `evidence` table), strictly separating authoritative fields from `unverified_commentary`, validated `ChartSpec`s (zero embedded data arrays), `evidence_references`, and `MultiAgentExecutionMetrics`.
- **AuthN / AuthZ / CSRF:** Authenticated / Owner-scoped (`404` if inaccessible) / Not required (`Cache-Control: no-store`).
- **Lifecycle Restriction:** Returns `200 OK` **only** when `analyses.status == "completed"` and atomic fenced report publication succeeded. Returns `409 Conflict` (`ANALYSIS_NOT_COMPLETED`) for `queued`/`running`/`failed`/`cancelled`. Note: completed `insufficient_evidence`, `needs_clarification`, and `unsupported` reports return `200 OK` with their explicit semantic `answer_status` and `deterministic_limitations`.
- **Response (`200 OK`):** Application report projection carrying `schema_version` (`datasense.report_projection.v1`), `answer_status`, `answer_completeness`, `report_generation_mode`, `report_title`, `verified_findings` (each carrying composite `(round_number, finding_id)`), `evidence_references`, `validated_chart_specs` (with neutral `authoritative_*` labels, `precision_sensitive`, `scope_caveats`, separated `unverified_presentation`), `data_quality_observations`, `deterministic_limitations`, `unverified_commentary`, `report_verification_notice`, `metrics`.

### `POST /api/v1/analyses/{analysis_id}/cancel`
- **Purpose:** Request cancellation of a `queued` or `running` analysis.
- **AuthN / AuthZ / CSRF:** Authenticated / Owner-scoped (`404` if inaccessible) / Requires `X-CSRF-Token` + `Origin` check.
- **Cancellation Race Semantics (Serialized via `FOR UPDATE` Row Lock + `clock_timestamp()`):**
  - Acquires `SELECT ... FROM jobs WHERE analysis_id = :id FOR UPDATE` so cancellation serializes atomically with supervisor claiming, heartbeat renewal, expired-lease recovery, and result publication:
  - If `queued`: atomically transitions job & analysis to terminal `cancelled` (`cancel_requested_at = clock_timestamp()`, `completed_at = clock_timestamp()`) -> returns `200 OK` (`{ "analysis_id": "...", "status": "cancelled", "cancel_requested": true }`).
  - If `running`: atomically sets `cancel_requested_at = COALESCE(cancel_requested_at, clock_timestamp())` while status remains `running` until supervisor confirms container kill -> returns `202 Accepted` (`{ "analysis_id": "...", "status": "running", "cancel_requested": true }`).
  - If already `completed`, `failed`, or `cancelled`: returns `409 Conflict` (`JOB_ALREADY_TERMINAL`).
- **Errors:** `401`, `403` (`CSRF_INVALID`), `404` (`RESOURCE_NOT_FOUND`), `409` (`JOB_ALREADY_TERMINAL`).

### `GET /api/v1/analyses/{analysis_id}/trace`
- **Purpose:** Retrieve ordered, sanitized `analysis_events` (per-stage execution timings, provider/tool/evidence counts, re-analysis admission/denial reasons, sanitized failure reasons) and `tool_failures` summaries (zero `tool_args` or raw exception text).
- **AuthN / AuthZ / CSRF:** Authenticated / Owner-scoped (`404` if inaccessible) / Not required (`Cache-Control: no-store`).
- **Response (`200 OK`):** `{ "analysis_id": "uuid", "status": "completed", "events": [ ... ], "tool_failures": [ ... ] }`.

### `GET /api/v1/analyses/{analysis_id}/evidence/{evidence_id}`
- **Purpose:** Retrieve one authorized `EvidenceRecord` snapshot cited by an accepted finding of a `completed` analysis.
- **AuthN / AuthZ / CSRF:** Authenticated / Owner-scoped (`404` if analysis or `evidence_id` inaccessible or not cited) / Not required (`Cache-Control: no-store`).
- **Lifecycle Restriction:** Available **only** on `completed` analyses (`failed`/`cancelled` retain `0` evidence records).
- **Payload Limits:** Bounded by engine `2 MiB` single-result row cap (`AnalyticsConfig.max_serialized_result_bytes`); preserves exact `exact_int_string`, `decimal_string`, `iso_date`, `iso_datetime`, `warnings`, and `precision_limitations`.

### `GET /api/v1/analyses/{analysis_id}/charts/{chart_id}/data`
- **Purpose:** Deterministically extract and serve validated chart points for one `ChartSpec` of a `completed` analysis via detached `extract_chart_data()`.
- **AuthN / AuthZ / CSRF:** Authenticated / Owner-scoped (`404` if analysis or `chart_id` inaccessible) / Not required (`Cache-Control: no-store`).
- **Lifecycle Restriction:** Available **only** on `completed` analyses; fails closed if detached structural integrity validation fails.
- **Response (`200 OK`):** `{ "chart_id": "...", "chart_type": "bar", "evidence_id": "...", "precision_sensitive": false, "point_count": 4, "null_row_count": 0, "evidence_truncated": false, "scope_caveats": [], "points": [ { ... } ] }` (preserving exact strings verbatim when `precision_sensitive=true`).

---

## 6. Standardized Error Code & HTTP Status Mapping *(Proposed)*

| Condition | HTTP Status | Canonical `error.code` | Sanitization Rule |
|---|---|---|---|
| Invalid JSON / Pydantic body / query params | `400` / `422` | `VALIDATION_ERROR` | Allowlisted field names only; never echo secrets or raw input values |
| Missing or expired session cookie | `401` | `UNAUTHENTICATED` | Generic message |
| Bad email or password | `401` | `INVALID_CREDENTIALS` | Identical generic message regardless of whether account exists |
| Invalid CSRF token / disallowed Origin / disabled registration | `403` | `CSRF_INVALID` / `REGISTRATION_DISABLED` | Never leak expected token |
| Missing or another user's resource UUID | `404` | `RESOURCE_NOT_FOUND` | Identical response for nonexistent vs. unowned IDs |
| Dataset not `ready` / analysis not `completed` / job already terminal / deletion active | `409` | `DATASET_NOT_READY` / `ANALYSIS_NOT_COMPLETED` / `JOB_ALREADY_TERMINAL` / `DATASET_DELETION_IN_PROGRESS` | Safe lifecycle state summary only |
| Upload exceeds `10 MiB` or storage quota exceeded | `413` | `FILE_TOO_LARGE` / `STORAGE_QUOTA_EXCEEDED` | Numeric policy cap only; no filesystem paths |
| Auth brute-force limit or per-user/global active job admission cap | `429` | `RATE_LIMITED` / `ADMISSION_LIMIT_EXCEEDED` | Include optional `Retry-After` header |
| Database/storage unavailable | `503` | `SERVICE_UNAVAILABLE` | No connection strings, hostnames, or tracebacks |
| Unhandled internal failure | `500` | `INTERNAL_ERROR` | Generic message + `request_id` only; zero raw exceptions or paths |

> **Worker Termination Error Codes (on `GET /api/v1/analyses/{id}` / `GET /api/v1/datasets/{id}` when `status == "failed"`):** `MEMORY_LIMIT_EXCEEDED` is emitted only with corroborating OOM runtime evidence (`State.OOMKilled` / cgroup `oom_kill`, never exit `137` alone); deadline/CPU termination maps to `EXECUTION_TIMEOUT` / `CPU_LIMIT_EXCEEDED`; expired leases map to `LEASE_EXPIRED`; ambiguous `SIGKILL` or abnormal container exits map conservatively to `WORKER_TERMINATED`.
