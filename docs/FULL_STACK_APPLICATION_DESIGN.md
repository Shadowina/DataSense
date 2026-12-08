# DataSense — Full-Stack Application Architecture and Integration Design (Phase 4)

> **Status & Governance Notice:**
> - **Implemented and accepted (Phases 0–3):** Deterministic CSV profiling (`datasense.profiling`), hardened in-memory DuckDB analytical engine (`datasense.analytics`), fail-closed SQLGlot AST SQL validator (`datasense.validation`), centralized Gemini/CrewAI privacy runtime & request budget (`datasense.llm`), six least-privilege analytical tools (`datasense.tools`), and the four-agent bounded CrewAI Flow workflow (`datasense.orchestration`, `run_multi_agent_investigation()`), committed at `db87632` and merged into `main` via PR #5 (`9477c44`) with `527` passing offline tests (`1` intentionally skipped opt-in live test, `0` reported pytest warnings; in-process CrewAI execution emits `13` upstream deprecation warnings).
> - **Approved Phase 4 Architecture (Proposed — Not Implemented):** This document is the canonical application architecture and decision specification for **Phase 4 (`4.1`–`4.9`)**. None of the FastAPI, PostgreSQL, queue, authentication, supervisor, container worker, gateway, or React/TypeScript components described here are implemented yet.
> - **Open Security Gate (`TD-008`):** `TD-008` remains **OPEN**. DataSense is **not** production-ready, **not** Linux-verified, **not** live multi-agent/tool validated, and **not** safe for untrusted public or multi-tenant execution until all `TD-008` verification gates in Section 5.4 are independently demonstrated.

---

## 1. Purpose, Scope, and Status Taxonomy

This specification establishes the implementation-ready architecture for Phase 4 (`4.2`–`4.9`) so coding agents can build vertical slices cleanly without introducing unapproved infrastructure, weakening security invariants, or modifying the accepted Phase 0–3 AI engine.

### 1.1 Document Ownership Map

To avoid specification drift, each document owns one canonical concern:

| Document | Canonical Ownership |
|---|---|
| `docs/FULL_STACK_APPLICATION_DESIGN.md` *(this file)* | Phase 4 application architecture, trust boundaries, ADRs, `TD-008` worker isolation, preferred LLM gateway, queue/auth/storage/frontend design, and compatibility plan. |
| `docs/API_SPEC.md` | Proposed `/api/v1` HTTP endpoints, schemas, CSRF/cookie headers, status codes, payload limits, and error envelopes. |
| `docs/DATABASE_SCHEMA.md` | Proposed PostgreSQL tables, columns, ownership FKs, CHECK constraints, partial indexes, canonical report persistence, and deletion semantics. |
| `docs/IMPLEMENTATION_PLAN.md` | Authoritative 7-phase roadmap and detailed Phase 4 (`4.1`–`4.9`) milestone scope, acceptance criteria, security gates, and exclusions. |
| `docs/TECHNICAL_DEBT.md` | Active technical debt (`TD-001`–`TD-010`, including open `TD-008` and `TD-010`) and documented engine limitations. |
| `docs/TESTING_AND_EVALUATION.md` | Accepted Phase 0–3 test baseline, Phase 4 verification gates (real PostgreSQL, container isolation, gateway, auth, frontend), and Phase 5 benchmark strategy. |
| `docs/PROJECT_HANDOVER.md` | Current project state, verified baseline, public engine interface inventory, and session onboarding. |
| `docs/ANALYTICAL_TOOL_DESIGN.md`, `docs/MULTI_AGENT_WORKFLOW_DESIGN.md`, `docs/AGENT_DESIGN.md` | Accepted Phase 2–3 engine, tool, and multi-agent contracts. |

### 1.2 Implementation Status Categories

| Category | Scope in Phase 4 |
|---|---|
| **Implemented and accepted** | Phases 0–3 in `backend/src/datasense/` (`527` passing offline tests on Windows `win_amd64`, Python `3.12.10`). Preserved unchanged. |
| **Approved architecture (Proposed)** | Modular full-stack architecture: React + TypeScript (Vite), FastAPI `/api/v1`, PostgreSQL + synchronous SQLAlchemy 2.x + Psycopg 3 + Alembic, private dataset storage, PostgreSQL durable `jobs` queue (`SKIP LOCKED`), dedicated trusted supervisor, ephemeral Linux container workers for **both** CSV profiling and analytical execution, server-managed opaque cookie sessions (`Argon2id` + synchronizer CSRF), separate API/worker dependency environments, and preferred trusted outbound LLM gateway. |
| **Provisional configuration values** | Queue poll (`1s` + bounded idle backoff), lease (`30s`), heartbeat (`10s`), default max attempts (`1` profiling / `1` analysis), external analytical deadline (`210s` wrapping `180s` cooperative workflow deadline), profiling deadline (`45s`–`60s` subject to measurement), session TTL (`7d` absolute / `24h` idle), container RAM/CPU/PIDs caps, and per-user/global admission limits. Require empirical validation during Milestones `4.3`–`4.7`. |
| **Unverified compatibility hypotheses** | FastAPI + `starlette` resolution; exact `sqlalchemy`/`psycopg`/`alembic`/Argon2id lockfile resolution (including whether `greenlet` is pulled transitively); Linux `x86_64` wheel parity for `crewai==1.15.45` + `duckdb==2.0.1` + `pandas==3.1.1`; Docker Desktop WSL 2 cgroups v2 / `pids` / seccomp behavior; `google-genai==1.65.0` base-URL/header compatibility with the preferred trusted LLM gateway; live Gemini server-side nested tool-schema acceptance. |
| **Deferred / open decisions** | Exact Python packaging layout for shared interchange schemas; exact Argon2id library (`argon2-cffi` vs. `pwdlib[argon2]`) and cost parameters; global atomic admission lock mechanism; `LISTEN/NOTIFY` optimization; optional relational normalization of derived findings/evidence beyond canonical report JSON; production deployment & cloud object storage (Phase 6); benchmark evaluation (Phase 5). |
| **Explicitly excluded (Phase 4)** | Microservices platforms, Kubernetes, Redis, Celery/RQ/ARQ, OAuth/SSO/third-party IdPs, JWT browser sessions, email verification/password-reset infrastructure, multi-file joins, Excel/PDF ingestion, arbitrary LLM-generated Python execution, live Gemini execution in default automated tests, and claims of production readiness. |

---

## 2. System Architecture and Component Responsibilities *(Proposed — Not Implemented)*

DataSense uses a **modular application architecture within a single repository**, strictly distinguishing **logical application modules** from **runtime execution and trust boundaries**:

- **Trusted Web Boundary:** FastAPI HTTP application (auth, CSRF, validation, ownership, streaming bounded uploads, reading PostgreSQL, enqueuing durable jobs). **Never** parses untrusted CSV contents via the analytical engine, **never** executes DuckDB/CrewAI in-process, and **never** accesses the Docker Engine API.
- **Trusted Persistence & Storage Boundary:** PostgreSQL database + private filesystem/object storage outside any public web root.
- **Trusted Job & Container Supervision Boundary:** Dedicated trusted worker-supervisor process (the **only** component authorized to talk to the Docker Engine API), plus the preferred **trusted outbound LLM gateway** (holding `LLM_API_KEY` outside untrusted workers).
- **Untrusted Ephemeral Execution Boundary:** Single-job, unprivileged Linux container workers running `datasense.profiling` (`--network=none`) or `datasense.analytics`/`datasense.orchestration` (no DB creds, no Docker socket, no shared uploads directory, no unrestricted internet).

### 2.1 Component Responsibilities

| Component | Logical Role & Concrete Responsibilities | Explicit Prohibitions |
|---|---|---|
| **Browser Frontend** (`React + TypeScript + Vite`) | Auth forms, protected routing, dataset upload/list/profile UI, question submission, coarse status polling, cancellation, segregated report/chart/evidence/trace presentation, safe `precision_sensitive` formatting. | Never an authorization boundary; never stores raw session tokens in `localStorage`; never renders `unverified_commentary` as verified fact; never coerces `exact_int_string`/`decimal_string` blindly to JS `Number`. |
| **FastAPI Application** (`/api/v1`) | Request parsing/validation, `request_id` correlation, strict CORS, error-envelope mapping, health/readiness endpoints, bounded upload streaming to private storage, delegating to application services. | No in-process untrusted CSV profiling; no in-process `AnalyticalSession` or CrewAI calls; no Docker socket access; no raw stack traces/paths/secrets in responses. |
| **AuthN & AuthZ Layer** | Argon2id password verification, opaque 256-bit cookie sessions (hashed in DB), rotation/fixation protection, idle/absolute expiry, synchronizer CSRF enforcement, auth rate limiting, owner context resolution. | No client-trusted `user_id`; no JWT browser cookies; no state-changing `GET` routes; no logging of cookies, passwords, or CSRF secrets. |
| **Application Services** | Dataset upload/delete orchestration, analysis submission/cancellation, job admission checks, safe read projections (report, detached chart extraction, bounded evidence, sanitized traces). | Never holds DB transactions across external I/O or container lifetimes; never publishes unvalidated worker output. |
| **Persistence Repositories** | Synchronous SQLAlchemy 2.x + Psycopg 3 queries scoped explicitly by `user_id`, short-lived transactions, atomic job submission/claiming/fencing/publication. | Never performs unowned resource lookups on protected endpoints; never runs blocking SQL directly inside `async def` event-loop handlers without safe threadpool offloading. |
| **PostgreSQL Database** | Durable ACID source of truth for users, hashed sessions, dataset metadata/profiles, analyses, durable `jobs` queue, events, bounded evidence, findings, and canonical reports. | Never accessible from untrusted worker containers. |
| **Private Dataset Storage** | Private directory (outside static/web roots and disjoint from `CREWAI_STORAGE_DIR`) storing uploaded CSVs under server-generated UUID storage keys with SHA-256 checksums. | Never served statically; never mounted wholesale into workers; never trusts original user filename as a path. |
| **Durable Job Queue (`jobs`)** | Shared PostgreSQL table coordinating profiling and analytical jobs via `FOR UPDATE SKIP LOCKED`, leases, heartbeats, fencing tokens, cancellation flags, and atomic admission controls. | No Redis/Celery broker in MVP; no blind automatic retries of LLM analysis jobs. |
| **Trusted Supervisor** | Claims eligible `jobs`, prepares private per-job workspace and read-only single-file input mount, spawns ephemeral Linux container via Docker Engine API, renews leases, enforces hard external wall-clock & aggregate CPU budgets, handles cancellation (`docker kill`), reads & validates bounded output JSON, commits fenced results atomically, removes containers/temp dirs, reaps orphans. | Never runs untrusted CSV/DuckDB/CrewAI parsing inside its own process; never grants workers DB credentials, Docker socket, or real `LLM_API_KEY` (under preferred gateway design). |
| **Profiling Workers** *(Ephemeral Linux Container)* | Invokes public `profile_csv()` on `/input/dataset.csv:ro` with `--network=none`, emits bounded JSON `DatasetProfile` + `dataset_fingerprint` (or sanitized `ProfilingError`) over bounded IPC, exits. | Zero network access, zero DB access, zero CrewAI/LLM imports, zero write access outside bounded ephemeral scratch. |
| **Analytical Workers** *(Ephemeral Linux Container)* | Opens `AnalyticalSession.from_csv()` (`with session:`), calls `run_multi_agent_investigation()` with explicit isolated `CREWAI_STORAGE_DIR` and `LLMConfig.from_mapping()`, emits bounded JSON `MultiAgentWorkflowState` (or sanitized failure) over bounded IPC, closes session, exits. | No DB credentials, no Docker socket, no unrelated datasets, no unrestricted internet, no private engine hooks. |
| **Preferred Trusted LLM Gateway** *(Compatibility Unverified)* | Holds real `LLM_API_KEY` outside workers; authenticates short-lived job-scoped tokens; forwards only explicitly allowed Gemini API operations; enforces secondary hard per-job request & byte limits; blocks redirects and arbitrary destinations. | Never acts as an open/generic proxy; never logs keys, job tokens, raw prompts, or evidence rows. |
| **Existing Analytical Engine** (`datasense.*`) | Accepted Phase 1–3 deterministic profiling, DuckDB analytics, SQLGlot validation, tools, and 4-agent CrewAI Flow. | Remains unchanged in Phase 4 (no unapproved public API expansion or engine pin changes). |

### 2.2 Architecture and Workflow Diagrams *(All Proposed — Not Implemented)*

#### System Architecture & Runtime Boundaries *(Proposed)*

```mermaid
flowchart LR
    Browser["Browser SPA\n(React + TS + Vite)"]
    API["FastAPI App (/api/v1)\nAuthN/AuthZ · CSRF · Validation\n(No DuckDB / No CrewAI / No Docker)"]
    PG[("PostgreSQL\nUsers · Sessions · Datasets\nAnalyses · Jobs Queue · Reports")]
    Store[("Private Dataset Storage\nUUID Keys · Outside Web Root")]
    Sup["Dedicated Trusted Supervisor\n(Only Docker API Client)\nLease · Hard Kill · Validate · Publish"]
    GW["Preferred Trusted LLM Gateway\n[Compatibility Unverified]\nHolds LLM_API_KEY · Job-Scoped Token"]
    Gemini["External Google Gemini API"]

    subgraph Ephemeral["Untrusted Ephemeral Linux Containers (TD-008)"]
        PWorker["Profiling Worker\n--network=none · RO dataset\nprofile_csv()"]
        AWorker["Analytical Worker\nGateway-only net · RO dataset\nAnalyticalSession + Flow"]
    end

    Browser -->|"HTTPS + Cookie + CSRF"| API
    API -->|"Sync SQLAlchemy 2.x + Psycopg 3"| PG
    API -->|"Bounded Stream Write / Delete"| Store
    Sup <-->|"SKIP LOCKED · Heartbeat · Fenced Publish"| PG
    Sup -->|"RO Single-File Bind Mount"| Store
    Sup -->|"Docker Engine API (Spawn / Kill / RM)"| PWorker
    Sup -->|"Docker Engine API (Spawn / Kill / RM)"| AWorker
    AWorker -->|"Job Token + Allowed Ops Only"| GW
    GW -->|"Injects LLM_API_KEY"| Gemini
```

#### Trust Boundaries *(Proposed)*

```mermaid
flowchart TD
    TB1["UNTRUSTED: Browser Client, Uploaded CSV Bytes, Filenames, User Questions"]
    TB2["TRUSTED WEB BOUNDARY: FastAPI API\nAuthN/AuthZ · CSRF · Size/Rate/Admission Limits · No Untrusted Parsing"]
    TB3["TRUSTED STATE & STORAGE: PostgreSQL + Private Dataset Volume"]
    TB4["HIGH-PRIVILEGE TRUSTED BOUNDARY: Dedicated Worker Supervisor\nDocker Engine API · Lease Fencing · Output Re-Validation · Atomic Publish"]
    TB5["UNTRUSTED EPHEMERAL SANDBOX: Linux Container Workers\nNon-Root · RO RootFS · Cgroup RAM/CPU/PIDs · No DB Creds · No Docker Socket"]
    TB6["TRUSTED EGRESS BOUNDARY: Preferred Outbound LLM Gateway\nReal LLM_API_KEY · Destination Lock · Secondary Request/Byte Cap"]
    TB7["EXTERNAL THIRD PARTY: Google Gemini API\n(Untrusted Model Output Re-Validated Deterministically Inside Engine)"]

    TB1 --> TB2
    TB2 --> TB3
    TB3 <--> TB4
    TB4 -->|"Bounded Job Spec + Single RO File"| TB5
    TB5 -->|"Bounded Untrusted JSON Result"| TB4
    TB5 -->|"Job-Scoped Token Only"| TB6
    TB6 --> TB7
```

#### Dataset Upload and Isolated Profiling Lifecycle *(Proposed)*

```mermaid
sequenceDiagram
    participant U as Browser
    participant A as FastAPI API
    participant S as Private Storage
    participant DB as PostgreSQL
    participant Sup as Trusted Supervisor
    participant PW as Profiling Worker (--network=none)

    U->>A: POST /api/v1/datasets (multipart CSV + Cookie + CSRF)
    A->>A: AuthN, CSRF, Quota/Admission Check, Stream & Hash (<=10 MiB)
    A->>S: Write private file (<storage_key>)
    A->>DB: TX1: Insert datasets(status=uploaded) + jobs(type=profile, status=queued)
    A-->>U: 202 Accepted {dataset_id, status="uploaded", job_status="queued"}
    Sup->>DB: TX2: Claim job (FOR UPDATE SKIP LOCKED, lease+fencing) -> status=running
    Sup->>PW: Spawn ephemeral Linux container (RO single CSV, --network=none, cgroups)
    PW->>PW: profile_csv(/input/dataset.csv)
    PW-->>Sup: Bounded JSON (DatasetProfile / sanitized ProfilingError)
    Sup->>Sup: Validate IPC schema + destroy container & workspace
    Sup->>DB: TX3: Verify lease+fencing+not-cancelled -> persist profile, dataset=ready, job=completed
    U->>A: GET /api/v1/datasets/{id} / /profile
    A->>DB: Scoped query (user_id == current_user.id)
    A-->>U: 200 OK (Dataset metadata / DatasetProfile)
```

#### Analytical Investigation Lifecycle *(Proposed)*

```mermaid
sequenceDiagram
    participant U as Browser
    participant A as FastAPI API
    participant DB as PostgreSQL
    participant Sup as Trusted Supervisor
    participant AW as Analytical Worker (Container)
    participant GW as Trusted LLM Gateway

    U->>A: POST /api/v1/analyses {dataset_id, question}
    A->>DB: TX1: Verify dataset owned & ready + atomic admission cap -> insert analyses + jobs(queued)
    A-->>U: 202 Accepted {analysis_id, job_status="queued"}
    Sup->>DB: TX2: Claim job (SKIP LOCKED, increment fencing_token, clock_timestamp()) -> running
    Sup->>GW: Issue short-lived job-scoped token (budget cap, expiry)
    Sup->>AW: Spawn container (RO CSV, private /tmp, job token, NO DB creds)
    loop Heartbeat every 10s
        Sup->>DB: TX_HB: Lock job row -> check clock_timestamp() < lease_expires_at, fencing_token, lease_owner, not-cancelled
    end
    AW->>AW: with AnalyticalSession.from_csv(): run_multi_agent_investigation()
    AW->>GW: Gemini requests (job token, strict allowlisted path)
    GW-->>AW: Provider response (enforces request/byte limits)
    AW-->>Sup: Bounded JSON (MultiAgentWorkflowState snapshot)
    Sup->>GW: Revoke job token
    Sup->>Sup: Remove container/workspace + validate full worker contract
    Sup->>DB: TX3: Lock job row -> re-check clock_timestamp() < lease_expires_at, fencing_token, not-cancelled -> transform & publish atomically
    U->>A: GET /api/v1/analyses/{id}/results
    A-->>U: 200 OK (Authoritative facts segregated from unverified_commentary)
```

#### Job Cancellation and Failure Recovery *(Proposed)*

```mermaid
flowchart TD
    Req["POST /api/v1/analyses/{id}/cancel"] --> LockC["Short TX: SELECT ... FROM jobs WHERE id=:id FOR UPDATE"]
    LockC --> Check{"Current job status?"}
    Check -->|"queued"| CancelQ["Same TX: UPDATE jobs SET status='cancelled',\ncancel_requested_at=clock_timestamp()"]
    Check -->|"running"| MarkC["Same TX: SET cancel_requested_at=clock_timestamp()\n(Status remains running / cancel_requested)"]
    Check -->|"completed / failed / cancelled"| Term["409 Conflict (already terminal)"]
    MarkC --> HB["Supervisor heartbeat rejected or detects cancel_requested_at\n(or deadline / OOM / expired lease)"]
    HB --> Kill["Supervisor issues docker kill + docker rm -f\n+ revokes gateway token + wipes workspace"]
    Kill --> PubC["Fenced TX (FOR UPDATE): verify status='running' & fencing_token\n-> transition to 'cancelled' (if cancel_requested_at set) or 'failed'"]
    Crash["Supervisor crash / stall"] --> Exp["Lease expires (lease_expires_at <= clock_timestamp())"]
    Exp --> Reap["Recovery TX (FOR UPDATE): verify running & expired via clock_timestamp()\n-> mark failed (or re-queue if retryable) + reap orphaned containers"]
    Late["Late / zombie worker output"] --> Fence{"Publication TX (FOR UPDATE):\nstatus='running', fencing_token & lease_owner match,\nlease_expires_at > clock_timestamp(),\ncancel_requested_at IS NULL?"}
    Fence -->|"No"| Discard["Rollback TX & discard output; ZERO partial/stale publication"]
    Fence -->|"Yes"| Commit["Same TX transforms & persists validated result + status='completed'"]
```

#### Worker-to-Provider Communication *(Proposed — Gateway Compatibility Unverified)*

```mermaid
flowchart LR
    AW["Analytical Worker Container\n(No internet route · No LLM_API_KEY)\nHolds: ephemeral job_token + gateway_url"]
    Net["Isolated Internal Docker Network\n(No route to PG, host LAN, metadata, or public internet)"]
    GW["Trusted Outbound LLM Gateway\n1. Verify HMAC/opaque job_token & expiry\n2. Check per-job request & byte counters\n3. Allowlist exact Gemini API path/method\n4. Block redirects & arbitrary Host/URL\n5. Inject real LLM_API_KEY\n6. Sanitize logs (no keys/prompts/rows)"]
    API["Google Gemini Developer API\n(generativelanguage.googleapis.com:443)"]

    AW --> Net --> GW -->|"TLS HTTPS + Real LLM_API_KEY"| API
```

---

## 3. Proposed Repository Organization *(Proposal — Not Created)*

Exact package and directory names below are proposals to be finalized during Milestones `4.2`–`4.8`. No directories or files below exist yet.

```text
Datasense/
├── docs/                                    # Specifications (this doc, API, DB, Plan, Testing, TD, Handover)
├── infra/                                   # [PROPOSED 4.3/4.5] Local Docker Compose (PostgreSQL), Dockerfiles
├── backend/
│   ├── pyproject.toml                       # Existing pytest/ruff config (extended cleanly when Phase 4 starts)
│   ├── requirements.in / requirements.txt   # Existing accepted AI-engine pins (preserved)
│   ├── requirements-api.in / .txt           # [PROPOSED 4.2] Lightweight API + DB + Auth runtime pins
│   ├── requirements-worker.in / .txt        # [PROPOSED 4.5] Linux-verified engine worker pins
│   ├── alembic.ini & alembic/               # [PROPOSED 4.3] Alembic migrations
│   ├── src/
│   │   ├── datasense/                       # [IMPLEMENTED Ph 1-3] Unchanged AI engine packages
│   │   │   ├── profiling/
│   │   │   ├── analytics/
│   │   │   ├── validation/
│   │   │   ├── llm/
│   │   │   ├── tools/
│   │   │   └── orchestration/
│   │   ├── datasense_contracts/             # [PROPOSED 4.5] Lightweight versioned IPC/report schemas (zero CrewAI/DuckDB)
│   │   ├── datasense_app/                   # [PROPOSED 4.2-4.7] Trusted FastAPI + DB + Auth + Storage + Supervisor
│   │   │   ├── api/                         # FastAPI app factory, /api/v1 routers, error envelopes, middleware
│   │   │   ├── auth/                        # Argon2id, opaque sessions, cookies, CSRF, rate limiting
│   │   │   ├── services/                    # Dataset, analysis, report, evidence, chart services
│   │   │   ├── db/                          # Sync SQLAlchemy 2.x engine, session factory, ORM models, repositories
│   │   │   ├── storage/                     # Private dataset storage adapter, hashing, quotas, cleanup
│   │   │   ├── jobs/                        # Durable PostgreSQL queue, admission controls, leases, fencing
│   │   │   ├── supervisor/                  # Dedicated trusted Docker supervisor, hard timeouts, orphan reaper
│   │   │   └── gateway/                     # [PROPOSED 4.5] Preferred trusted outbound LLM gateway
│   │   └── datasense_worker/                # [PROPOSED 4.5-4.6] Ephemeral container entrypoints (profiling & analysis)
│   └── tests/                               # Existing 37 engine test modules + proposed API/DB/auth/worker/gateway suites
└── frontend/                                # [PROPOSED 4.8] React + TypeScript + Vite SPA
```

---

## 4. Architectural Decision Records (ADRs)

### ADR-001 — Modular Application Architecture Within One Repository
- **Context:** Phase 4 integrates HTTP APIs, persistence, auth, job coordination, isolated workers, and a React SPA around the accepted Phase 0–3 AI engine.
- **Decision:** Build a modular application within the existing repository with clear runtime execution boundaries (FastAPI API, PostgreSQL, dedicated trusted supervisor, ephemeral Linux worker containers, preferred LLM gateway, React SPA).
- **Alternatives Considered:** General microservices platform with Kubernetes/service mesh; monolithic single-process FastAPI running DuckDB/CrewAI in-process.
- **Rationale:** Microservices add operational sprawl without MVP benefit; single-process execution violates `TD-008` isolation requirements.
- **Benefits / Trade-offs:** Single repo simplifies cross-boundary contract testing and local setup; requires disciplined module and runtime dependency boundaries.
- **Risks:** Accidental coupling between API and engine/worker modules.
- **Verification Requirements:** Fresh-process import-isolation tests confirming API modules never import `crewai`, `duckdb`, `pandas`, or `google.genai`, and never receive Docker socket access.
- **Status:** Approved architecture *(Proposed — Not Implemented)*.

### ADR-002 — Separate Runtime Dependency Environments & Lightweight Versioned Interchange Contracts
- **Context:** Phase 4.1A found `backend/requirements.txt` pins `starlette==1.10.0` (via `mcp==1.30.0`) and `crewai==1.15.45` caps `pydantic<2.13,>=2.11.9`, creating a potential version-resolution conflict with FastAPI and coupling web API deployments to heavyweight ML/analytics packages (`duckdb`, `pandas`, `pyarrow`, `lancedb`, `crewai`, `google-genai`).
- **Decision:** Adopt separate API and analytical worker dependency environments as the preferred architecture, connected by a lightweight, versioned JSON interchange contract (`schema_version`) without importing heavyweight engine modules into the API or supervisor.
- **Alternatives Considered:** Single monolithic Python lockfile for API, supervisor, and worker; duplicating ad-hoc dict schemas in API and worker.
- **Rationale:** Decouples FastAPI/`starlette` from `crewai`/`mcp`, dramatically shrinks the API container attack surface and image size, and keeps engine dependency pins untouched.
- **Interchange Contract Governance:**
  - **Schema Ownership:** A lightweight contracts package (e.g., `datasense_contracts`, depending only on `pydantic` and stdlib—zero CrewAI/DuckDB/Pandas/SDK imports) or validated JSON schemas derived from engine models owns versioned worker request/response envelopes (e.g., `datasense.worker.profile.v1`, `datasense.worker.analysis.v1`) and canonical report/profile projections.
  - **Compatibility & Strict Validation:** Both supervisor and workers enforce `extra="forbid"`, explicit `schema_version` matching, and bounded byte sizes fail-closed.
  - **Avoiding Divergent Report Contracts:** Canonical report schemas remain aligned 1-to-1 with `FinalAnalyticalReport` / `MultiAgentWorkflowState` JSON dumps; cross-environment contract compatibility tests in CI/Phase 4.6 serialize real engine outputs in the worker environment and validate them strictly in the API/supervisor environment.
  - **Supervisor Dependencies:** Supervisor runs in the lightweight API/control-plane environment (SQLAlchemy, Psycopg, Docker SDK/HTTP client, Pydantic contracts)—zero CrewAI/DuckDB/Pandas imports.
- **Risks:** Contract drift if engine models evolve without running cross-environment compatibility tests; packaging layout needs resolution testing.
- **Verification Requirements:** Clean-room dependency resolution for API, supervisor, and worker environments (Windows + Linux); cross-environment JSON round-trip compatibility tests covering all 6 terminal workflow outcomes and `DatasetProfile`.
- **Status:** Approved preferred architecture *(Proposed — packaging layout & resolution Unverified)*.

### ADR-003 — Synchronous SQLAlchemy 2.x + Psycopg 3 + Alembic
- **Context:** FastAPI must coordinate short transactional PostgreSQL operations alongside a synchronous supervisor and Alembic migrations.
- **Decision:** Use **synchronous SQLAlchemy 2.x** with **Psycopg 3 (`psycopg`)** and **Alembic** as the preferred MVP database execution model.
- **Alternatives Considered:** Async SQLAlchemy (`sqlalchemy.ext.asyncio` + async `psycopg`); raw SQL without ORM/migrations.
- **Rationale:** Synchronous SQLAlchemy avoids async-session lazy-loading pitfalls, keeps short explicit transaction semantics uniform across FastAPI, supervisor, and Alembic, and eliminates unnecessary async complexity for low-concurrency MVP workloads.
- **Implementation Obligations:**
  - **Short-Lived Transactions & Rollback:** Explicit session-per-request / session-per-unit-of-work context managers with automatic rollback on exception and guaranteed `session.close()` in `finally:`. Never hold transactions open across file streaming, gateway HTTP calls, or worker execution.
  - **FastAPI Event-Loop Safety:** Handlers performing synchronous SQLAlchemy I/O MUST be declared as synchronous `def` endpoints (which FastAPI/Starlette automatically executes in its bounded worker threadpool) or explicitly offload DB calls via `anyio.to_thread.run_sync(...)`—**never** call blocking DB operations directly inside an `async def` handler on the main event loop.
  - **Connection Pooling & Migrations:** Explicit bounded pool (`pool_size`, `max_overflow`, `pool_pre_ping=True`, `pool_recycle`), separate pools for API vs. supervisor, and Alembic as sole schema-migration owner (never `Base.metadata.create_all()` in runtime startup).
  - **`greenlet` Qualification:** Do **not** assume synchronous SQLAlchemy eliminates `greenlet` from resolved dependencies; actual isolated `pip` resolution during Phase 4.3 must verify the exact transitive set.
- **Verification Requirements:** Real PostgreSQL migration upgrade/downgrade tests, rollback tests, pool exhaustion bounds, and concurrent FastAPI request tests.
- **Status:** Approved architecture *(Proposed — dependency resolution Unverified)*.

### ADR-004 — Preserve Public Analytical Engine Interfaces Unchanged
- **Context:** Phase 4.1A discovered that `load_and_profile_csv` and `ProfiledDataset` are internal helpers in `datasense.profiling.profiler` not exported in `datasense.profiling.__all__`.
- **Decision:** Preserve all existing public AI-engine interfaces untouched. Profiling workers call public `profile_csv()`; analytical workers call public `AnalyticalSession.from_csv()` and `run_multi_agent_investigation()`. Do **not** expand `datasense.profiling.__all__`, do **not** promote internal helpers, do **not** depend on private CrewAI/DuckDB internals (`TD-010`), and preserve `run_analytical_investigation()` intact for Phase 5 Baseline A.
- **Trade-offs:** Profiling occurs in a profiling worker (`profile_csv()`), and each analytical investigation later re-parses the stored CSV inside its ephemeral analytical worker (`AnalyticalSession.from_csv()`). Because profiling and analysis execute in **separate ephemeral containers anyway**, re-parsing the bounded (`<= 10 MiB`) CSV in the analytical container is an acceptable MVP performance trade-off and guarantees independent fingerprint verification (checking the analytical session's `dataset_fingerprint` against the profiled `datasets.dataset_fingerprint`).
- **Verification Requirements:** All `527` existing offline engine tests remain unmodified and passing; worker tests verify dataset fingerprint parity between profiling and analysis.
- **Status:** Approved architecture *(Engine implemented; worker callers Proposed)*.

### ADR-005 — TD-008 Ephemeral Linux Container Workers for Profiling and Analysis
- **Context:** In-process DuckDB/SQLGlot/Pandas execution and cooperative timeouts do not constitute a security sandbox (`TD-008`).
- **Decision:** Isolate **both** untrusted CSV profiling and multi-agent analytical execution inside ephemeral, unprivileged Linux containers managed exclusively by a dedicated trusted supervisor via Docker Desktop / Linux Docker Engine. See Section 5 for full controls, mentor qualifications, and acceptance gates.
- **Alternatives Considered:** In-process execution (rejected—unsafe); Windows Job Objects only (rejected—weaker filesystem/network/PID/mount isolation and diverges from Linux deployment).
- **Status:** Approved architecture; **`TD-008` remains OPEN** *(Linux container enforcement Unverified until Phase 4.5)*.

### ADR-006 — Preferred Trusted Outbound LLM Gateway
- **Context:** Default-denied container networking conflicts with live Gemini API calls during multi-agent analysis, and passing raw `LLM_API_KEY` into untrusted containers exposes the key on worker compromise.
- **Decision:** Evaluate a **trusted outbound LLM gateway** first, keeping `LLM_API_KEY` outside untrusted workers and issuing short-lived job-scoped credentials. See Section 6 for design, compatibility investigation plan, and escalation gate.
- **Alternatives Considered:** Allowlisting HTTPS forward proxy with `LLM_API_KEY` injected into workers (explicitly deferred—must not be selected automatically without owner/mentor review if gateway proves incompatible).
- **Status:** Approved for evaluation *(Proposed — SDK compatibility Unverified)*.

### ADR-007 — PostgreSQL-Backed Durable Job Queue (Deferring Redis)
- **Context:** Long-running profiling and analytical jobs require durable async execution, cancellation, crash recovery, and atomic consistency with PostgreSQL domain tables.
- **Decision:** Use a shared PostgreSQL `jobs` table (`FOR UPDATE SKIP LOCKED`, leases, heartbeats, fencing tokens, atomic admission) for both profiling and analytical jobs; defer Redis and Celery/RQ/ARQ. See Section 7 and `docs/DATABASE_SCHEMA.md`.
- **Status:** Approved architecture *(Proposed — Not Implemented; throughput unbenchmarked)*.

### ADR-008 — Server-Managed Opaque Cookie Sessions with Argon2id and Synchronizer CSRF
- **Context:** Browser-based React + FastAPI authentication requires immediate revocation, XSS token protection, CSRF defense, and strict per-owner authorization over sensitive datasets/evidence.
- **Decision:** Use server-managed 256-bit opaque cookie sessions (hashed in `user_sessions`), `Argon2id` password hashing, `HttpOnly`/`SameSite=Lax`/`Secure` (HTTPS) cookies, explicit origin checks + synchronizer CSRF token protection, and strict persistence-layer ownership filtering. See Section 8 and `docs/API_SPEC.md`.
- **Alternatives Considered:** Stateless JWT in `localStorage` or cookies (rejected—harder immediate revocation and XSS/payload exposure); OAuth/external IdP (out of MVP scope).
- **Status:** Approved architecture *(Proposed — Argon2id library selection pending Phase 4.3 review)*.

---

## 5. TD-008 — Worker Isolation Architecture *(OPEN Security Gate)*

> **`TD-008` Status: OPEN.** Documentation of this architecture does **not** resolve `TD-008`. No untrusted public or multi-tenant profiling or analytical execution may be enabled until every verification gate in Section 5.4 passes on Linux containers.

### 5.1 Dual Isolation Scope

Both untrusted workloads MUST execute inside ephemeral isolated Linux containers:
1. **Untrusted CSV Ingestion & Profiling (`profile_csv()`):** Isolates Python `csv.reader`, regex probing, Pandas 3.1.1 parsing, and `TD-001`/`TD-002` RAM spikes inside a **`--network=none`** container. FastAPI performs only bounded streaming copy, byte counting (`<= 10 MiB`), and SHA-256 hashing into private storage—never untrusted CSV parsing.
2. **Multi-Agent Analytical Investigation (`AnalyticalSession.from_csv()` + `run_multi_agent_investigation()`):** Isolates DuckDB `2.0.1`, SQLGlot, Pandas, and CrewAI `1.15.45` execution from FastAPI, PostgreSQL, unrelated datasets, host filesystem, and real provider credentials.

### 5.2 Dedicated Trusted Supervisor & Docker Socket Boundary

Only the **dedicated trusted worker supervisor** may communicate with the Docker Engine API:
- **Responsibilities:** Claiming eligible `jobs`, verifying dataset/analysis DB invariants, allocating a private ephemeral per-job workspace, launching a single-use Linux container with mandatory security flags, renewing DB leases on heartbeats, monitoring wall-clock/aggregate-CPU/cancellation, forcing hard container termination (`docker kill` + `docker rm -f`), reading byte-capped worker IPC output, strictly validating returned JSON against versioned contracts, committing fenced results atomically to PostgreSQL, deleting ephemeral workspaces, and reaping orphaned labeled containers on startup/recovery.
- **Elevated Trust Boundary:** Access to the Docker Engine socket (`/var/run/docker.sock` or Windows named pipe `//./pipe/dockerDesktopLinuxEngine`) is **equivalent to host/VM root privilege**. Neither the HTTP-facing FastAPI application nor any untrusted worker container may ever receive Docker socket access, Docker client credentials, or container-management capabilities. The supervisor itself never parses untrusted CSVs or executes DuckDB/CrewAI in-process.

### 5.3 Mandatory Worker Container Controls & Technical Qualifications

Every profiling and analytical worker container MUST enforce:

| Control | Required Enforcement Mechanism | Required Technical Qualifications & Residual Risks |
|---|---|---|
| **Memory & swap** | Cgroup hard memory cap (`--memory=<cap>`, `--memory-swap=<cap>` disabling swap) | **DuckDB's `256 MB` `memory_limit` bounds only DuckDB's buffer manager, NOT total Python/Pandas/container RAM.** OOM termination happens abruptly via kernel `SIGKILL` without in-container cleanup—external supervisor cleanup is mandatory. **Exit code `137` (`128 + 9`) is consistent with `SIGKILL` from any cause and does NOT independently prove OOM**; OOM classification requires corroborating runtime evidence (`State.OOMKilled == true` and/or cgroup `memory.events` `oom_kill > 0`). |
| **CPU throttling & aggregate CPU time** | Cgroup CPU rate limit (`--cpus`) **plus** externally monitored aggregate container CPU accounting (`cpu.stat` / Docker container stats) with hard supervisor kill | **CPU quotas constrain rate, NOT cumulative CPU time.** **`RLIMIT_CPU` applies per process and does not establish an aggregate process-tree CPU-time budget.** Phase 4.5 must investigate and verify aggregate container CPU-time enforcement via external cgroup accounting + supervisor termination. |
| **Hard external wall-clock deadline** | External supervisor monotonic timer issuing `docker kill` (e.g., provisional `210s` for analysis wrapping `180s` cooperative workflow deadline; separate tighter deadline e.g. `45s`–`60s` for profiling) | **Cooperative deadlines (`180s`/`60s`/`15s`) are NOT hard termination.** External kill must also bound container startup and teardown phases so slow image/container init cannot bypass limits. Supervisor records explicit kill intent (cancellation vs. deadline vs. lease-loss) before issuing `docker kill` so `SIGKILL` (exit `137`) is never misclassified as OOM. |
| **Process-tree & PID limits** | Linux PID namespace (`--init`) + `--pids-limit=<N>` + `docker kill` + `docker rm -f` | Exact safe `<N>` for Python + DuckDB (`threads=2`) + CrewAI threads must be empirically profiled in Phase 4.5. **Process-tree termination and cleanup must be proven by tests**, not assumed. |
| **Unprivileged execution** | Non-root `--user <uid>:<gid>`, `--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, restrictive seccomp profile (Docker default or stricter) | **Container restrictions reduce attack surface but do NOT eliminate kernel privilege-escalation or container-escape risks.** |
| **Filesystem, scratch & log bounds** | `--read-only` rootfs + bounded ephemeral `--tmpfs` (e.g., `/tmp`, `CREWAI_STORAGE_DIR`, `HOME`/`XDG_DATA_HOME`, `noexec,nosuid,size=<cap>`) + bounded container logging (`--log-driver` size cap) + bounded IPC file/pipe | **A read-only rootfs does NOT prevent exhaustion of writable tmpfs mounts, scratch workspaces, or container stdout/stderr logs.** All writable mounts and log drivers must carry explicit byte caps. |
| **Dataset & workspace isolation** | Single authorized CSV bind-mounted read-only at `/input/dataset.csv:ro`; private per-job scratch workspace destroyed in `finally:` | Never mount the parent uploads directory; never share workspaces across jobs; zero access to unrelated users' datasets. |
| **Zero DB credentials & network denial** | Zero `DATABASE_URL`/session/admin secrets in worker env; **profiling workers strictly `--network=none`**; analytical workers on default-denied network with egress restricted strictly to preferred trusted gateway (Section 6) | Docker configuration flags alone do not prove enforcement; active egress-denial tests (DB, host, LAN, metadata `169.254.169.254`, public internet) are mandatory. |
| **Bounded IPC & stale-result prevention** | Byte-capped JSON request & response envelopes validated fail-closed by supervisor; lock-then-check fenced DB publication verifying `status='running'`, `fencing_token`, `lease_owner`, `lease_expires_at > clock_timestamp()`, and `cancel_requested_at IS NULL` | Prevents supervisor OOM from malicious worker stdout and eliminates partial or stale success publication after timeout, OOM, crash, lease expiry, or cancellation. |
| **Orphan & failure cleanup** | Label every worker container (`datasense.managed=true`, `datasense.job_id=<id>`, `datasense.fencing_token=<tok>`); unconditional `finally:` `docker rm -f` + workspace wipe + supervisor startup orphan reaper | Mandatory across success, controlled failure, OOM, timeout, lease-loss, cancellation, and supervisor crash/restart. |

#### Termination Classification Policy *(Proposed)*
- **Exit code `137` alone is never proof of OOM:** On Linux, exit `137` (`128 + 9`) indicates `SIGKILL` from any source (kernel OOM killer, supervisor `docker kill` for deadline/cancellation/lease-loss, or external host signal).
- **Deterministic precedence for classifying abnormal termination:**
  1. **Supervisor-initiated termination:** When the supervisor itself issued `docker kill` due to cancellation, external wall-clock/aggregate-CPU deadline, or rejected lease renewal, record the explicit sanitized cause (`CANCELLED`, `EXECUTION_TIMEOUT` / `CPU_LIMIT_EXCEEDED`, or `LEASE_EXPIRED`) rather than inferring OOM from exit `137`.
  2. **Corroborated OOM termination:** Classify as `MEMORY_LIMIT_EXCEEDED` only when container/cgroup inspection corroborates OOM (Docker `State.OOMKilled == true` and/or cgroup `memory.events` `oom_kill > 0`).
  3. **Ambiguous termination:** Any `SIGKILL` / abnormal exit lacking explicit supervisor intent or corroborating OOM evidence receives a conservative sanitized infrastructure failure classification (e.g., `WORKER_TERMINATED` / `unexpected_termination`).
- **Mandatory invariant:** External container/workspace cleanup runs unconditionally on every exit path, and failed, expired, or cancelled executions MUST NEVER publish a successful analytical report.

> **Platform Qualification:** Having Docker Desktop and WSL 2 installed on Windows does **not** prove Linux dependency compatibility, cgroup v2 controller availability, or effective runtime isolation. All controls above must be verified against a running Linux container engine in Phase 4.5.

### 5.4 Exact Verification Gates Required to Close TD-008

`TD-008` may be marked resolved **only** after automated verification in Phase 4.5/4.9 demonstrates all of the following inside real Linux containers:
1. OOM-inducing workload is killed by OS cgroup memory cap, corroborated via runtime OOM evidence (`State.OOMKilled` / cgroup `oom_kill`, not exit code `137` alone), without impacting API/supervisor stability; supervisor-initiated `SIGKILL` (cancellation/deadline/lease-loss) and ambiguous `SIGKILL` are classified distinctly from OOM, with guaranteed container/workspace cleanup and zero report publication.
2. CPU-bound and multi-process workloads obey CPU throttling, aggregate container CPU-time enforcement, and `--pids-limit`.
3. Hung workload exceeding external wall-clock deadline is hard-killed (`docker kill`), killing the entire process tree with zero surviving child processes.
4. Worker container verifies non-root UID, dropped capabilities, `no-new-privileges`, read-only rootfs, bounded tmpfs exhaustion rejection, and bounded log/IPC truncation/rejection.
5. Profiling worker proves total network isolation (`--network=none`); analytical worker proves inability to reach PostgreSQL, host services, LAN, cloud metadata (`169.254.169.254`), and arbitrary internet hosts.
6. Worker proves absence of Docker socket, `DATABASE_URL`, unrelated datasets, and (under preferred gateway) real `LLM_API_KEY`.
7. Cancellation, OOM, timeout, and simulated supervisor crash leave zero orphaned containers, zero leaked workspaces, and zero partial/stale published results.

---

## 6. Preferred Trusted Outbound LLM Gateway *(Proposed — Compatibility Unverified)*

The project owner approved evaluating the **trusted outbound LLM gateway** first. Gateway compatibility with pinned `crewai==1.15.45` and `google-genai==1.65.0` is **currently unverified** and must not be assumed.

### 6.1 Target Gateway Design

- **Credential Isolation:** Real `LLM_API_KEY` resides exclusively inside the trusted gateway process—never inside untrusted analytical worker containers.
- **Job-Scoped Authorization:** Before spawning an analytical worker, the supervisor mints a short-lived, single-job bearer credential (TTL <= external job deadline, bound to `job_id`, `attempt_number`, per-job max requests, and max payload bytes) and revokes it immediately upon job exit/cancellation.
- **Strict Destination & Operation Allowlist:** The gateway forwards **only** explicitly permitted Google Gemini Developer API paths/methods (e.g., `generateContent` / `countTokens` for the configured model on fixed `https://generativelanguage.googleapis.com`), injecting real `LLM_API_KEY` on outbound forwarding. Arbitrary destination URLs, host overrides, HTTP redirects (`follow_redirects=False`), and generic HTTP `CONNECT` / forward-proxy behavior are prohibited.
- **Independent Secondary Budgets:** The gateway enforces hard per-job HTTP request count and request/response byte limits independently of the in-worker `ProviderRequestBudget` (`1..30`, default `16`).
  - **Budget Coordination & Honest Accounting:** The gateway cap must accommodate legitimate SDK attempts (including CrewAI `1.15.45`'s built-in up-to-3 HTTP `429` retry wrapper when applicable, or strictly bound total network attempts >= worker budget ceiling as configured). **Neither the engine's `16`-request default nor a gateway request counter constitutes a billing guarantee or a complete measurement of provider-side token cost.**
- **Logging Hygiene:** Gateway logs record only `job_id`, `request_id`, HTTP status, latency, and byte/request counts—never `LLM_API_KEY`, job tokens, raw prompts, dataset values, evidence rows, or provider response bodies.
- **External Data-Transfer Caveat:** Isolating `LLM_API_KEY` prevents credential theft by a compromised worker, **not** data transfer to Google's Gemini API. Authorized analytical runs intentionally transmit bounded dataset metadata (`BoundedDatasetContext`), user questions, and bounded tool previews (`<= 16 KiB`) to the external provider; credential isolation does not provide confidentiality from the LLM provider itself.

### 6.2 Required Offline Compatibility Investigation (Phase 4.5 Gate)

Before authorizing live analytical execution, Phase 4.5 MUST execute an **offline/locally mocked compatibility probe** (zero live Gemini calls) against pinned `crewai==1.15.45` and `google-genai==1.65.0` verifying:
1. Whether `google-genai==1.65.0` `HttpOptions(base_url=...)` (and custom auth/headers) forwards cleanly through `crewai==1.15.45` `GeminiCompletion` (`client_params`) without modifying CrewAI source or breaking `validate_native_gemini_llm()` / `attach_provider_request_budget()`.
2. Exact authentication header behavior (`x-goog-api-key` vs. custom token header) when routing through a local mock gateway -> local mock Gemini HTTP endpoint.
3. Structured `output_pydantic` (`response_json_schema`) and all six native `FunctionDeclaration` tool schemas over HTTP through the mock gateway.
4. Provider retry behavior (HTTP `429`/`503`), request-budget reconciliation between worker `ProviderRequestBudget` and gateway counters, and clean sanitized error mapping when the gateway rejects expired tokens, unauthorized paths, or exceeded budgets.

> **Escalation Rule (Mandatory):** If the preferred gateway proves incompatible with pinned `crewai==1.15.45` / `google-genai==1.65.0`, coding agents MUST **NOT** silently fall back to an allowlisting forward proxy that exposes real `LLM_API_KEY` inside untrusted workers. Stop and request explicit owner and mentor security review before altering the approved architecture.

---

## 7. PostgreSQL Durable Job Queue *(Proposed — Not Implemented)*

DataSense uses a **shared PostgreSQL `jobs` table** for both CSV profiling and analytical investigation jobs, deferring Redis and dedicated broker infrastructure. Full column types, constraints, and indexes are specified in `docs/DATABASE_SCHEMA.md`.

### 7.1 Typed Resource Binding & Lifecycle

- **Strict Resource Association (No Unconstrained Polymorphic ID):** `jobs` carries explicit nullable FKs `dataset_id` (for `job_type = 'profile_dataset'`) and `analysis_id` (for `job_type = 'run_analysis'`) enforced by a database `CHECK` constraint requiring **exactly one** matching non-null FK for the declared `job_type` plus composite owner matching (`user_id`).
- **Valid Technical States & Transitions:**
  - `queued -> running` (atomic supervisor claim)
  - `queued -> cancelled` (immediate API cancellation)
  - `running -> completed` (fenced atomic result publication)
  - `running -> failed` (controlled failure, OOM, timeout, crash/lease expiry when non-retryable or attempts exhausted)
  - `running -> cancelled` (supervisor confirms container kill after `cancel_requested_at` was set)
  - `running -> queued` (ONLY if explicitly configured retryable & `attempt_count < max_attempts` after lease expiry; disabled by default when `max_attempts = 1`)
  - `completed`, `failed`, `cancelled` are **immutable terminal states**.
- **Cancellation Requested vs. Completed:** Setting `cancel_requested_at` on a `running` job does **not** immediately mark the job `cancelled`. The API reports `status="running"` with `cancel_requested=true` until the supervisor kills the container (or invalidates execution via expired/revoked lease) and commits the terminal `cancelled` state.

### 7.2 Short Transactions, Clock Semantics, Claiming, Leases, Fencing, and Publication Protocol

**Terminology Standardization:** This specification uses a single canonical monotonic execution-attempt fence named **`fencing_token`** (`BIGINT`, incremented on every `queued -> running` claim) paired with **`lease_owner`** (`VARCHAR(128)`, identifying the supervisor instance holding the active lease). No separate `lease_token` column exists.

**PostgreSQL Clock Rule (`clock_timestamp()` vs. `now()`):** PostgreSQL `now()` and `CURRENT_TIMESTAMP` return the **transaction start timestamp**, NOT fresh wall-clock time after a transaction blocks waiting for a row lock (`FOR UPDATE`). Every time-sensitive lease acquisition, renewal, expiry, recovery, and publication predicate MUST **first acquire the row lock** and **then evaluate the current database wall clock via `clock_timestamp()`**.

> **Concurrency Qualification:** Replacing `now()` with `clock_timestamp()` prevents stale transaction-start timestamps from misjudging lease expiry after lock contention, but **does NOT by itself eliminate every concurrency race** (for example, a worker continuing to run between heartbeats, or a supervisor stalling/crashing after a DB commit before receiving the acknowledgement). Safe execution relies on the **combined** protocol: `FOR UPDATE` row serialization + post-lock `clock_timestamp()` validation + monotonic `fencing_token` + atomic ACID persistence + unique constraints (`UNIQUE(analysis_id)` on `reports`) + immediate external `docker kill` on lease loss or cancellation.

**No Long Transactions:** Database connections and row locks are **never** held open across container startup, worker execution, gateway HTTP calls, or container teardown. All worker I/O and IPC schema validation occur **outside** DB transactions.

#### 1. Atomic Job Claim *(Short TX)*
```sql
BEGIN;
WITH candidate AS (
    SELECT id
    FROM jobs
    WHERE status = 'queued'
      AND available_at <= clock_timestamp()
    ORDER BY created_at ASC
    FOR UPDATE SKIP LOCKED
    LIMIT 1
)
UPDATE jobs AS j
SET status = 'running',
    attempt_count = j.attempt_count + 1,
    fencing_token = j.fencing_token + 1,
    lease_owner = :supervisor_id,
    started_at = COALESCE(j.started_at, clock_timestamp()),
    lease_expires_at = clock_timestamp() + INTERVAL '30 seconds',
    updated_at = clock_timestamp()
FROM candidate
WHERE j.id = candidate.id
RETURNING j.id, j.job_type, j.dataset_id, j.analysis_id,
          j.fencing_token, j.lease_owner, j.lease_expires_at;
COMMIT;
```

#### 2. Heartbeat Lease Renewal *(Short TX — Never Resurrects Expired Leases)*
```sql
BEGIN;
SELECT id, status, fencing_token, lease_owner, lease_expires_at, cancel_requested_at
FROM jobs
WHERE id = :job_id
FOR UPDATE;

-- Evaluate using fresh DB wall clock AFTER acquiring FOR UPDATE lock:
-- Authorized ONLY iff ALL predicates hold:
--   1. row exists (matching job_id)
--   2. status = 'running'
--   3. fencing_token = :expected_fencing_token
--   4. lease_owner = :supervisor_id
--   5. lease_expires_at > clock_timestamp()   -- NEVER resurrect an expired lease even if reaper has not run
--   6. cancel_requested_at IS NULL
UPDATE jobs
SET lease_expires_at = clock_timestamp() + INTERVAL '30 seconds',
    updated_at = clock_timestamp()
WHERE id = :job_id
  AND status = 'running'
  AND fencing_token = :expected_fencing_token
  AND lease_owner = :supervisor_id
  AND lease_expires_at > clock_timestamp()
  AND cancel_requested_at IS NULL
RETURNING lease_expires_at;
COMMIT;
```
- **Mandatory Rejection Handling:** If the `UPDATE` returns `0` rows (lease already expired, `fencing_token` superseded, `lease_owner` mismatch, job already terminal, or `cancel_requested_at IS NOT NULL`), the supervisor MUST treat its attempt as **revoked**, immediately issue `docker kill` + `docker rm -f`, revoke any gateway token, wipe the ephemeral workspace, and **discard all unpublished output**.

#### 3. Successful Result Publication *(Short TX — Authoritative Linearization Point)*
Before opening the publication transaction, the supervisor kills/removes the finished container, wipes its workspace, and validates the complete bounded IPC payload strictly in memory (zero DB locks held during validation or cleanup).
```sql
BEGIN;
-- 1. Acquire exclusive row lock on the authoritative job row (serializes publication,
--    heartbeat renewal, API cancellation, and expired-lease recovery on the same row):
SELECT id, status, fencing_token, lease_owner, lease_expires_at, cancel_requested_at
FROM jobs
WHERE id = :job_id
FOR UPDATE;

-- 2. Publication Authorization / Linearization Point (evaluated AFTER lock acquisition
--    using clock_timestamp()):
--    MUST satisfy:
--      status = 'running'
--      AND fencing_token = :expected_fencing_token
--      AND lease_owner = :supervisor_id
--      AND lease_expires_at > clock_timestamp()
--      AND cancel_requested_at IS NULL
--    If ANY condition fails -> ROLLBACK immediately and discard output!

-- 3. In the SAME ACID transaction (zero external I/O):
--    - For profile_dataset: update datasets (profile_json, dataset_fingerprint, status='ready', ...)
--    - For run_analysis: insert reports (projection), evidence, derived findings (if enabled),
--      analysis_events, update analyses (status='completed', answer_status, answer_completeness, metrics_json)
--    - Update jobs SET status = 'completed', completed_at = clock_timestamp(), updated_at = clock_timestamp()
--      WHERE id = :job_id AND status = 'running' AND fencing_token = :expected_fencing_token
--        AND lease_owner = :supervisor_id AND lease_expires_at > clock_timestamp()
--        AND cancel_requested_at IS NULL;
--    If any validation, FK, UNIQUE, or rowcount check fails -> ROLLBACK completely.
COMMIT;
```

#### 4. Failure, Cancellation, and Expired-Attempt Recovery Transitions *(Distinct from Success Publication)*
All non-success transitions acquire `SELECT ... FROM jobs WHERE id = :job_id FOR UPDATE` first so they serialize strictly with publication and renewal:
- **API Cancellation Request (`POST /api/v1/analyses/{id}/cancel`):** Locks the job row `FOR UPDATE`. If `status = 'queued'`, immediately transitions `status = 'cancelled'`, `cancel_requested_at = clock_timestamp()`, `completed_at = clock_timestamp()`. If `status = 'running'`, sets `cancel_requested_at = COALESCE(cancel_requested_at, clock_timestamp())` while leaving `status = 'running'` until the supervisor confirms termination. If already terminal (`completed`/`failed`/`cancelled`), returns `409 Conflict`.
- **Supervisor Cancellation Completion (`running -> cancelled`):** After `docker kill` + cleanup completes for a cancellation-requested attempt, locks the job row `FOR UPDATE`, verifies `status = 'running'`, `fencing_token = :expected_fencing_token`, `lease_owner = :supervisor_id`, and `cancel_requested_at IS NOT NULL`, then sets `status = 'cancelled'`, `completed_at = clock_timestamp()` (zero report/evidence persisted). *(Note: unlike success publication, confirming cancellation after killing the container is permitted even if the lease expired during teardown, provided `fencing_token` still matches and the job has not already been finalized by recovery.)*
- **Supervisor Controlled / Infrastructure Failure (`running -> failed`):** After cleanup, locks the job row `FOR UPDATE`, verifies `status = 'running'`, `fencing_token = :expected_fencing_token`, and `lease_owner = :supervisor_id`, then persists sanitized `error_code`/`error_reason`/`error_summary`, optional sanitized failure `analysis_events`, and sets `status = 'failed'` (zero report/evidence persisted; if `cancel_requested_at IS NOT NULL`, transitions to `cancelled` instead).
- **Expired-Attempt Recovery Reaper (`running -> failed` or retryable `queued`):** Scans `status = 'running' AND lease_expires_at <= clock_timestamp()` with `FOR UPDATE SKIP LOCKED`, re-checks `status = 'running' AND lease_expires_at <= clock_timestamp()` after lock acquisition, and transitions atomically to `cancelled` (if `cancel_requested_at IS NOT NULL`), `failed` (`LEASE_EXPIRED`, default when `attempt_count >= max_attempts`), or `queued` (only if explicitly retryable and `attempt_count < max_attempts`), while reaping orphaned containers matching `datasense.job_id` / stale `datasense.fencing_token`.

### 7.3 Provisional Queue Policies & Admission Controls

| Parameter | Provisional Value | Notes / Verification Requirement |
|---|---|---|
| Poll interval | `1s` with bounded idle backoff (e.g., up to `3s`–`5s`) | Partial index on `(available_at, created_at) WHERE status = 'queued'`. Optional `LISTEN/NOTIFY` deferred/open. |
| Lease duration / heartbeat | `30s` lease / `10s` heartbeat | Must detect supervisor crashes promptly without false expiry under normal DB latency. |
| Max attempts | `1` (analysis), `1` (profiling) | No automatic analytical retries by default (protects free-tier Gemini quota from duplicate calls). |
| Analytical deadlines | `180s` engine cooperative / `210s` external container kill | Plus bounded startup/cleanup allowances (e.g., `15s` startup, `10s` teardown) enforced externally. |
| Profiling deadlines | `45s`–`60s` external container kill *(provisional)* | Separate tighter budget since profiling makes zero network calls; tune against 10 MiB / 100k-row fixture in Phase 4.5. |
| Admission & concurrency | Per-user active cap (provisional, e.g., `2`–`3` active jobs) + global active cap (provisional, e.g., `4`–`8`) + supervisor worker concurrency limit (provisional, e.g., `1`–`2` local containers) | **Mandatory concurrency rule:** Locking a user row (`SELECT ... FROM users WHERE id = :uid FOR UPDATE`) enforces per-user caps atomically but **cannot** enforce a global cap across concurrent users. Both profiling submission (`Phase 4.4`) and analytical submission (`Phase 4.6`) MUST share one common atomic global admission coordination mechanism (e.g., transaction-scoped `pg_advisory_xact_lock(...)` or a singleton admission-control row locked `FOR UPDATE`) with **consistent lock ordering** (e.g., global admission lock -> user row lock) to prevent deadlocks. Exact numeric caps and final coordination mechanism remain provisional until implementation review; real PostgreSQL race tests are required in **Phase 4.4** (profiling), **Phase 4.6** (analytical), and **Phase 4.7** (cross-workload stress/hardening). |

> **Suitability Qualification:** PostgreSQL queue suitability is an architectural assessment for DataSense's low-frequency, long-running workload—**not** a measured throughput benchmark.

---

## 8. Authentication and Authorization *(Proposed — Not Implemented)*

Full endpoint payloads and table columns live in `docs/API_SPEC.md` and `docs/DATABASE_SCHEMA.md`.

- **Authentication vs. Authorization:** Authentication establishes `current_user.id` via server-managed opaque cookie sessions; Authorization enforces `resource.user_id == current_user.id` at the persistence query layer on **every** protected resource (`datasets`, profiles, `analyses`, `jobs`, `reports`, `findings`, `evidence`, charts, `analysis_events`). Never trust client-supplied `user_id`; return consistent `404 Not Found` for missing or unauthorized resource IDs to reduce existence disclosure.
- **Password Security (`Argon2id` — Parameters & Bounds Provisional):** Unique random salt, standard encoded Argon2id hashes, provisional bounded password length (e.g., min `12`, max `128` UTF-8 chars to prevent hashing DoS), generic auth failure errors, constant-time dummy Argon2id verification on unknown email to mitigate timing-based account enumeration, and provisional per-IP + per-account rate limiting on `/auth/login` and `/auth/register`. Exact library (`argon2-cffi` vs. `pwdlib[argon2]`), Argon2id memory/time/parallelism parameters, password length bounds, and rate-limit thresholds remain **explicitly provisional** until Phase 4.3 dependency and security review.
- **Session Lifecycle:** `secrets.token_urlsafe(32)` (`256` bits entropy); store **only** `SHA-256` (or server-keyed `HMAC-SHA256`) digest in `user_sessions`; provisional `7`-day absolute lifetime and `24`-hour idle timeout; mandatory session rotation on login (session fixation protection); immediate revocation on `POST /api/v1/auth/logout`; periodic cleanup of expired/revoked rows; zero raw tokens in logs, URLs, or JSON bodies.
- **Cookie, CORS, & CSRF Policy (Authenticated vs. Pre-Authentication):**
  - Session cookie: `HttpOnly=True`, `SameSite=Lax`, host-only (no `Domain` attribute), `Path=/`, `Secure=True` by default in HTTPS environments (with an explicit opt-in local-HTTP flag e.g. `DATASENSE_COOKIE_SECURE=false` strictly for local `http://localhost` development—rejected if `DATASENSE_ENV=production`).
  - CORS: Exact allowlisted origins only (e.g., `http://localhost:5173` in dev; prefer same-origin deployment in production), `allow_credentials=True`, never wildcard `*`.
  - **Authenticated CSRF Defense (Synchronizer Token):** Do **not** rely on `SameSite` or CORS alone. For all authenticated state-changing routes (`POST`, `PUT`, `PATCH`, `DELETE`), enforce explicit `Origin`/`Referer` validation **plus** a **synchronizer CSRF token** (`X-CSRF-Token` header verified constant-time against the server-stored `user_sessions.csrf_token_hash` bound to the active authenticated session), with zero state-changing `GET` routes.
  - **Pre-Authentication CSRF Defense (`/auth/login`, `/auth/register` — Mechanism Subject to Phase 4.3 Review):** Before an authenticated session exists, the frontend obtains a short-lived pre-authentication CSRF token via `GET /api/v1/auth/csrf`, which MUST be cryptographically bound to a short-lived browser context (preventing token reuse across browsers or after expiry) and invalidated upon successful authentication (when the rotated session-bound synchronizer token takes over). Two distinct candidate designs are recognized for Phase 4.3 security review:
    1. **Pre-auth synchronizer token:** Server stores a short-lived pre-auth CSRF record keyed by an `HttpOnly` pre-auth browser-context cookie and verifies the submitted `X-CSRF-Token` constant-time against server state (deleting/invalidating the record on login or expiry).
    2. **Signed double-submit cookie:** Server issues a short-lived HMAC-signed token bound to an `HttpOnly` browser-context nonce/cookie (carrying expiry and purpose claims) and verifies the `X-CSRF-Token` header against both the `HttpOnly` cookie and server HMAC key without pre-auth DB writes (clearing the pre-auth cookie upon login).
    Both options pair with mandatory `Origin`/`Referer` verification; the exact choice is finalized during Phase 4.3 review.
- **Registration & Excluded Account Features:** `POST /api/v1/auth/register` may be enabled only when explicitly configured in local development (`DATASENSE_ALLOW_REGISTRATION=true`, default `false` outside dev); public registration stays disabled until deployment policy is approved. OAuth, SSO, JWT browser sessions, email verification, and password-reset flows are explicitly excluded from Phase 4 (implication: single-node/local/portfolio users only until account-recovery flows are separately designed and approved).
- **Sensitive Response Caching:** All authenticated API responses (especially `/auth/me`, profiles, reports, evidence, chart data, traces) set `Cache-Control: no-store`.

---

## 9. Private Dataset Storage and Lifecycle *(Proposed — Not Implemented)*

- **Bounded Streaming & Limit Parity:** FastAPI streams multipart CSV uploads in fixed chunks with running byte count enforced against `DATASENSE_MAX_UPLOAD_SIZE_MB` (default `10 MiB`, matching `ProfilerConfig.max_file_size_bytes = 10 * 1024 * 1024`), computing SHA-256 during streaming. Reverse-proxy, ASGI server, FastAPI, and engine upload ceilings must stay aligned.
- **Storage Isolation & Path Safety:** Store bytes under private server-generated UUID storage keys (`<upload_root>/<user_id>/<dataset_id>.csv` or flat `<storage_key>.csv`) outside any static/public web root with restrictive filesystem permissions (`0700`/`0600` on Linux). Original filename is sanitized and stored strictly as untrusted display metadata—never used in filesystem paths. Resolve paths strictly via `Path.resolve()` + `is_relative_to(upload_root)`, reject symlinks/aliases, and verify explicit `Path.is_relative_to()` disjointness between `DATASENSE_UPLOAD_DIR` and `CREWAI_STORAGE_DIR` (in both directions).
- **Upload Acceptance vs. Analytical Readiness:** Completing upload streaming transitions a dataset to `uploaded` (with a queued `profile_dataset` job). A dataset is **not** analytically ready (`ready`) until an isolated profiling worker succeeds and persists its `DatasetProfile` and `dataset_fingerprint`. Phase 4.4 implements bounded upload acceptance + profiling job submission; Phase 4.5 implements isolated profiling execution—**no insecure in-process profiling fallback is permitted in Phase 4.4**.
- **Consistency, Quotas, & Orphan Recovery:** Write to a temp file in private storage first, atomically rename, then commit DB metadata + queued job; delete the staged file immediately on any error. Track per-user and global storage quotas atomically before persisting. Run periodic/startup orphan reconciliation (files lacking DB rows past a grace window; DB rows whose files vanished).
- **Safe Deletion & Concurrency:** Deleting a dataset (`DELETE /api/v1/datasets/{dataset_id}`) marks the dataset `deleting` (preventing new analyses), requests cancellation on any queued/running jobs referencing it, waits for or fences active jobs before removing stored CSV bytes and cascading/purging derived metadata per retention policy so a running worker never reads a deleted path or publishes results for a deleted dataset.
- **Fingerprint Consistency:** Analytical workers compute `session.dataset_fingerprint` via `AnalyticalSession.from_csv()` and verify exact equality with the stored `datasets.dataset_fingerprint` before executing investigation stages (failing closed on storage tampering or drift).

---

## 10. Analytical Engine Integration and Trust Model

Phase 4 integrates exclusively with the verified public contracts in `backend/src/datasense/` (exact source references verified in Phase 4.1A):

| Public Contract | Authoritative Source | Phase 4 Worker Usage |
|---|---|---|
| `profile_csv(source, config=None, *, source_name=None) -> DatasetProfile` | `backend/src/datasense/profiling/profiler.py:1179` (`__all__` in `profiling/__init__.py`) | Profiling worker (`--network=none`) over `/input/dataset.csv:ro`. Maps `ProfilingError` subclasses (`FileSizeLimitExceededError`, `RowLimitExceededError`, `ColumnLimitExceededError`, `EmptyDatasetError`, `MalformedCSVError`, `UnsupportedEncodingError`, `InvalidCSVError`) to sanitized job failures. |
| `AnalyticalSession.from_csv(source, *, profiler_config=None, analytics_config=None, source_name=None) -> AnalyticalSession` | `backend/src/datasense/analytics/session.py:303` | Analytical worker opens with `with AnalyticalSession.from_csv(...):` guaranteeing caller-owned `session.close()`. Verifies `session.dataset_fingerprint == job.expected_dataset_fingerprint`. |
| `LLMConfig.from_mapping(data)` / `LLMConfig.from_env(...)` | `backend/src/datasense/llm/config.py:204,219` | Sanitized config construction inside analytical worker (never raw `LLMConfig(...)`). |
| `initialize_crewai_runtime(storage_dir=...)` | `backend/src/datasense/llm/runtime.py:200` | Always receives explicit ephemeral per-job `storage_dir` inside bounded container scratch (disjoint from uploads; also isolate `HOME`/`XDG_DATA_HOME`/`LOCALAPPDATA`). |
| `run_multi_agent_investigation(session, question, *, config=None, llm_config=None, storage_dir=None, raise_on_failure=False) -> MultiAgentWorkflowState` | `backend/src/datasense/orchestration/multi_agent_flow.py:1827` | Core investigation runner. Uses `MultiAgentWorkflowConfig` (actual defaults: `max_provider_requests=16` in `1..30`, `ToolExecutionConfig.max_tool_wall_clock_seconds=60.0`, `cooperative_workflow_deadline_seconds=180.0`, `max_charts=4` [`0..4`], `max_chart_points=100` [`2..500`], `max_chart_series=12` [`1..50`], `max_reanalysis_steps=4` [`1..6`]). |
| `MultiAgentWorkflowState` / `FinalAnalyticalReport` / `ChartSpec` / `FlowFailureInfo` | `workflow_models.py:1149`, `report_models.py:591,1073`, `models.py:419` | Serialized via `state.model_dump(mode="json")` (`json.dumps(..., allow_nan=False)`) over bounded worker IPC; supervisor validates strictly via contract schema before persisting. Defensive accessors: `to_snapshot()`, `get_evidence(eid)`, `get_chart_data(chart_id)` / `extract_chart_data()`. |

### 10.1 Failure Semantics, Mutability, and Residual Integrity Boundary

- **Pre-Flight vs. Controlled vs. Post-`COMPLETED` vs. Process Signals:**
  - Pre-flight errors (`OrchestrationInputError`, `LLMConfigurationError`) raise directly before Flow kickoff.
  - Controlled runtime failures with `raise_on_failure=False` return `MultiAgentWorkflowState(status="failed", failure=FlowFailureInfo(...), report=None)` with `0` retained evidence.
  - Post-`COMPLETED` integrity/divergence errors (`OrchestrationStateError`) propagate even when `raise_on_failure=False` and MUST be treated as job failure (never publishing a stale `COMPLETED` state).
  - Process termination signals (`SIGTERM`, `SIGKILL`, `SIGINT`, exit `137`, `KeyboardInterrupt`/`SystemExit`) are infrastructure/cancellation/timeout/OOM outcomes distinct from controlled workflow failures and are classified using supervisor intent plus corroborating runtime evidence (Section 5.3); failed, expired, or cancelled jobs MUST NEVER publish a report.
- **Snapshot Mutability:** Outer models use `frozen=True` and `tuple`, but nested Phase 2 `EvidenceRecord` lists/dicts are not recursively immutable; callers must rely on defensive deep-copy accessors and JSON serialization boundaries.
- **Untrusted Worker Output & Residual Trust Assumption:** The trusted supervisor treats worker JSON output as **untrusted** until byte-cap, version, schema, dataset-fingerprint, and composite finding-reference invariants pass strict revalidation. However, **schema validation alone cannot mathematically prove that a compromised analytical worker did not fabricate coherent JSON output**. Mitigation relies on defense in depth: hardened DuckDB + SQLGlot + read-only CSV + non-root container isolation (`TD-008`) reducing worker compromise risk, plus independent dataset-fingerprint and structural/detached chart checks (`extract_chart_data()`) at the application read/persistence boundary. Alternative LLM-only analytical calculations remain strictly prohibited.

### 10.2 Report Persistence Transformation and Authority Policy *(Proposed)*

The Phase 3 engine's `FinalAnalyticalReport` (`backend/src/datasense/orchestration/report_models.py:1073`) embeds `evidence_records: tuple[EvidenceRecord, ...]` and enforces 1-to-1 alignment between `verified_findings`, `evidence_references`, and `evidence_records`. To avoid duplicating multi-MB evidence row payloads across both `reports` and `evidence`, Phase 4 separates **worker contract validation** from **persisted application projection** without altering `FinalAnalyticalReport`:

1. **Pre-Transformation Validation (Fail-Closed):** Before opening the publication DB transaction, the supervisor validates the complete bounded worker IPC payload (including full `MultiAgentWorkflowState` / `FinalAnalyticalReport` structural invariants, `dataset_fingerprint` parity against `analyses.dataset_fingerprint`, `evidence_records` alignment with `evidence_references` and `verified_findings`, `validated_chart_specs` references, finite-number checks, and exact string preservation). Any malformed or inconsistent worker output is rejected before persistence (or rolls back the publication transaction completely) and marks the job `failed`.
2. **Deterministic, Versioned Persistence Transformation (`datasense.report_projection.v1`):**
   - `reports.report_json` is explicitly an **application-owned persisted projection** with its own strict `schema_version` (`datasense.report_projection.v1`)—**NOT** an unchanged `FinalAnalyticalReport` JSON document—because it intentionally excludes raw `evidence_records` row arrays.
   - Authoritative ownership per persisted domain element (single source of truth; zero contradictory duplicated analytical values):
     - **Report header, narrative & presentation (`reports.report_json`):** `schema_version`, `report_title`, `question`, `dataset_fingerprint`, `dataset_profile_id`, `rounds_analyzed`, `effective_verification_decision`, `answer_status`, `answer_completeness`, `report_generation_mode`, `evidence_references`, `validated_chart_specs` (authoritative structure + segregated `unverified_presentation`), `data_quality_observations`, `deterministic_limitations`, `unverified_commentary`, `report_verification_notice`, and ordered `verified_findings` (authoritative or synchronized—see `docs/DATABASE_SCHEMA.md` §3 for the pending Phase 4.3/4.6 `findings` normalization choice).
     - **Authoritative Evidence Rows (`evidence.evidence_record_json`):** Complete validated `EvidenceRecord` JSON stored **once** per `(analysis_id, evidence_id)`, preserving `exact_int_string`, `decimal_string`, `iso_date`, `iso_datetime`, `warnings`, and `precision_limitations`.
     - **Composite Finding Identity & Referential Integrity:** Every finding retains composite `(analysis_id, round_number, finding_id)` identity; every finding's `evidence_id` and every `ChartSpec.evidence_id` MUST reference an existing `(analysis_id, evidence_id)` row committed in the same transaction.
     - **Execution Metrics & Trace (`analyses.metrics_json`, `analysis_events`):** Persisted atomically in the same fenced transaction from validated `MultiAgentExecutionMetrics` and `StageExecutionSummary`.
3. **Reconstruction Qualification:** Phase 4 does **not** assume or claim lossless reconstruction of engine `FinalAnalyticalReport` from split persistence unless the finalized Phase 4.6 mapping explicitly preserves every field required by `FinalAnalyticalReport` and passes a dedicated automated round-trip test verifying `FinalAnalyticalReport.model_validate(reconstructed_payload)` across all six terminal outcomes and precision-sensitive edge cases.

---

## 11. Four-Dimension State Model and Semantic Outcomes *(Proposed)*

Phase 4 MUST preserve four distinct state dimensions rather than collapsing them into one overloaded field:

| Dimension | Allowed Values | Owner / Source | Notes |
|---|---|---|---|
| **1. Dataset Readiness** (`datasets.status`) | `uploaded`, `profiling`, `ready`, `failed`, `deleting` | Application / PostgreSQL | Only `ready` datasets accept new analyses. |
| **2. Durable Job Lifecycle** (`jobs.status` & `analyses.status`) | `queued`, `running`, `completed`, `failed`, `cancelled` *(plus boolean `cancel_requested` while `running`)* | Application / PostgreSQL Queue | Technical execution lifecycle only. |
| **3. AI-Engine Workflow Stages** (`MultiAgentWorkflowStatus`) | `pending`, `planning`, `analyzing`, `verifying`, `reanalyzing`, `reporting`, `completed`, `failed` | `datasense.orchestration` (`workflow_models.py:196-203`) | Recorded in persisted execution summary / `stage_summaries` once workflow returns. |
| **4. Semantic Report Outcome** (`ReportAnswerStatus` & `ReportAnswerCompleteness`) | `answer_status`: `answered`, `insufficient_evidence`, `needs_clarification`, `unsupported`<br>`answer_completeness`: `complete`, `partial`, `insufficient` | `datasense.orchestration` (`report_models.py:178-193`) | Present **only** when technical job status is `completed`. `insufficient_evidence`, `needs_clarification`, and `unsupported` are valid **completed** outcomes—never technical `failed` jobs. |

**Coarse Progress Policy:** Because `run_multi_agent_investigation()` executes synchronously inside the ephemeral worker and does not currently emit streaming inter-stage callbacks across the public boundary, Phase 4 provides **coarse job progress** (`queued` -> `running` -> `completed` | `failed` | `cancelled`, with full per-stage `StageExecutionSummary` history persisted upon completion/controlled failure). Real-time live stage-progress streaming is explicitly deferred and would require a separately approved engine callback/event interface.

---

## 12. Frontend Application Design *(Proposed — React + TypeScript + Vite)*

### 12.1 Views, Routing, and API Boundaries

- **Auth Views:** Login (`/login`), local-dev-only Registration (`/register`, hidden/disabled when backend disables registration), Logout action.
- **Protected Application Routes:** Dataset Dashboard (`/datasets`), Dataset Upload & Profile Explorer (`/datasets/:id`), Analysis Workspace & Submission (`/datasets/:id/analyze` or `/analyses/new`), Analysis Detail with Polling/Cancellation, Report, Charts, Evidence, & Trace (`/analyses/:id`).
- **Frontend Is Not an Authorization Boundary:** Route guards improve UX only; all data isolation is enforced server-side via authenticated cookie sessions and owner-scoped queries. Handle `401` by redirecting to login and `404`/`403` cleanly without leaking assumptions.
- **Polling & Cancellation UX:** Poll `GET /api/v1/analyses/{id}` (and `GET /api/v1/datasets/{id}` while profiling) at bounded intervals (e.g., `2s`–`3s`, backing off or pausing on hidden tab) until terminal state (`completed`, `failed`, `cancelled`). Clearly distinguish `cancel_requested` (cancellation in progress) from terminal `cancelled`. Render explicit loading, empty, error (`request_id` displayed for support/debugging), and all four semantic completed states (`answered`, `insufficient_evidence`, `needs_clarification`, `unsupported`).

### 12.2 Analytical Integrity and Numeric Precision Policy

- **Structural Visual Segregation:** The UI MUST visually separate authoritative deterministic sections (`report_title`, `verified_findings` keyed by composite `(round_number, finding_id)`, `evidence_references`/`evidence_records`, `validated_chart_specs` with `authoritative_title`/`authoritative_*_label`, `data_quality_observations`, `deterministic_limitations`, `report_verification_notice`) from explicitly labeled unverified model sections (`unverified_commentary` including `suggested_title`, `executive_summary`, `interpretations`, `suggested_follow_ups`, and `ChartSpec.unverified_presentation`). Never display LLM prose as deterministically verified fact or invent chart points from commentary.
- **Authoritative Chart Data:** Charts render strictly from `GET /api/v1/analyses/{id}/charts/{chart_id}/data` (backed by detached `extract_chart_data()`) paired with `ChartSpec` metadata (`scope_caveats`, `null_row_count`, `evidence_truncated`, `precision_sensitive`).
- **Exact Numeric Precision Policy (`precision_sensitive=True`):**
  1. Preserve `exact_int_string` and `decimal_string` values verbatim as TypeScript `string`s in API DTOs, findings cards, evidence tables, and chart tooltips—**never** blindly coerce them via `Number(...)` or `parseFloat(...)`.
  2. For charts with `precision_sensitive === true`, the default safe policy renders an **explicit exact-value tabular fallback** (with a clear precision banner explaining why IEEE-754 float plotting is withheld), OR if an approximate visual preview is explicitly supported, any float projection must be deliberate, clearly badged as an approximation for plotting scale only, and paired with exact string tooltips/table values.

---

## 13. Dependency and Platform Compatibility Plan *(Unverified — No Installs Performed)*

### 13.1 Preserved Engine Pins *(Verified in `backend/requirements.in` & `requirements-dev.in`)*

- Runtime engine pins preserved untouched: `crewai[google-genai]==1.15.45`, `duckdb==2.0.1`, `google-genai==1.65.0`, `pandas==3.1.1`, `pydantic==2.12.5`, `python-dotenv==1.2.4`, `sqlglot==30.35.0` (`129` locked runtime pins total in `backend/requirements.txt`).
- Dev pins: `pytest==9.2.0`, `ruff==0.17.6` (`4` disjoint dev-only pins in `backend/requirements-dev.txt`).

### 13.2 Unresolved Phase 4.1A Findings & Isolated Verification Plan

The following items remain **Unverified** and must be tested in clean isolated environments during Milestones `4.2`, `4.3`, and `4.5` before locking Phase 4 dependencies:

1. **API environment (`4.2`):** FastAPI is not installed; `starlette==1.10.0` (transitive via `mcp==1.30.0`) and `crewai==1.15.45`'s `pydantic<2.13,>=2.11.9` cap create a plausible conflict if API and engine share one venv (not yet confirmed). Under ADR-002's separate API environment, verify clean resolution of `fastapi`, `uvicorn`, `python-multipart`, `pydantic==2.12.5` (for schema parity), and `httpx` in an isolated Python `3.12` venv.
2. **Persistence & Auth dependencies (`4.3`):** `sqlalchemy` (2.x), `psycopg` (`psycopg[binary]` for local dev vs. `libpq` + `psycopg[c]`/`psycopg` in Linux containers), `alembic`, and an Argon2id library (`argon2-cffi` or `pwdlib[argon2]`) are not installed. Resolve in an isolated venv, verify exact transitive dependencies (including whether `greenlet` appears), and check security advisories.
3. **Supervisor dependencies (`4.5`):** Verify lightweight Docker Engine client dependency (e.g., `docker` SDK or minimal HTTP/Unix/npipe client) inside the control-plane environment without importing engine packages.
4. **Linux worker parity & Docker Desktop backend (`4.5`):** Docker Desktop's Linux daemon was stopped during Phase 4.1A (`dockerDesktopLinuxEngine` unavailable; WSL 2 `Ubuntu` and `docker-desktop` stopped). Once started by the owner, verify `docker info` (Linux engine, cgroup v2, `pids`, seccomp), resolve Linux `x86_64` wheels for the worker lockfile (`duckdb==2.0.1`, `lancedb`, `pyarrow`, `cryptography`, `crewai==1.15.45`, `google-genai==1.65.0`, omitting Windows-only `pywin32`/`colorama`), and run all `527` offline engine tests inside the Linux worker image.
5. **Gateway compatibility (`4.5`):** Execute the offline mock-gateway probe defined in Section 6.2.

---

*Cross-references: See `docs/API_SPEC.md`, `docs/DATABASE_SCHEMA.md`, `docs/IMPLEMENTATION_PLAN.md`, `docs/TECHNICAL_DEBT.md`, `docs/TESTING_AND_EVALUATION.md`, and `docs/PROJECT_HANDOVER.md`.*
