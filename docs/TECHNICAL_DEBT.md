# Technical Debt Register

This document is the living technical debt register for DataSense. It records intentionally deferred engineering improvements identified during completed milestones and code audits.

## Classification Rules

To keep prioritization disciplined, this register distinguishes four categories:

1. **Genuine Technical Debt (tracked under Active Technical Debt Entries)**: Known engineering shortcuts or scalability/maintainability limitations that are intentionally deferred to keep early vertical slices small, testable, and aligned with the roadmap.
2. **Known Bugs**: Incorrect behavior, silent data corruption, security boundary flaws, or unhandled failures. Bugs are **not** deferred as technical debt; they are fixed before committing a milestone (as done in Phase 1.1 and Phase 2.1 audit remediation). *Currently open: none.*
3. **Documented Engine & MVP Policy Limitations (tracked separately below)**: Deliberate conservative policies or inherent embedded-engine boundaries (not bugs or shortcuts) that must be respected by downstream phases and user documentation.
4. **Intentional MVP Scope Limitations**: Features explicitly excluded from the first release by `docs/PROJECT_SPEC.md` and `README.md` (for example: Excel/PDF ingestion, multi-file joins, predictive model training, scheduled reports, arbitrary Python execution, multi-tenant enterprise administration). These are product scope decisions, not technical debt.

---

## Active Technical Debt Entries

### TD-001 — Full-buffer multi-representation CSV ingestion and in-memory batch insertion

- **Description**: `load_csv` materializes multiple full copies of the input payload in memory during validation and DataFrame creation, and Phase 2.1 DuckDB registration inserts rows in memory via batched Python tuples.
- **Current implementation and limitation**: In `backend/src/datasense/profiling/loader.py`, `_read_source` reads `raw_bytes` and decodes the full `text` string; `load_csv` wraps `text` in `io.StringIO`, collects parsed cells into `rows: list[list[str]]`, and constructs a Pandas `DataFrame` before releasing `text` and `rows`. In `backend/src/datasense/analytics/materializer.py`, `materialize_dataset_into_duckdb` converts columns into Python lists and inserts batches of 5,000 tuples via `executemany`. Although bounded by `max_file_size_bytes` (default 10 MiB) and `max_rows` (default 100,000), peak RAM significantly exceeds raw CSV size.
- **Reason for deferral**: The current design kept Phase 1.1 validation and Phase 2.1 PyArrow-free exact typed materialization simple, strict, and 100% deterministic.
- **Potential impact**: Elevated peak RAM usage and ingestion latency when approaching or raising the 10 MiB / 100,000-row ceiling, especially under concurrent uploads in Phase 4.
- **Priority**: Medium
- **Proposed improvement**: Stream bytes through a bounded byte-counting binary wrapper and `io.TextIOWrapper` directly into `csv.reader`, and evaluate columnar/bulk DuckDB loading once streaming ingestion is introduced.
- **Target milestone or conditions for revisiting**: Phase 4 (when multi-request API ingestion is introduced) or earlier if `max_file_size_bytes` / `max_rows` limits are raised above MVP defaults.
- **Status**: Open (Deferred from Phase 1.1; updated in Phase 2.1)

---

### TD-002 — Peak memory overhead during column-level Pandas profiling

- **Description**: Per-column profiling allocates multiple temporary Series copies (`non_null`, `stripped`, `stripped_lower`, regex masks, coerced numeric/date Series) and converts non-null cells via `.tolist()` for integer parsing and formula-prefix inspection.
- **Current implementation and limitation**: In `backend/src/datasense/profiling/profiler.py`, `_profile_column` operates eagerly on full-column Pandas Series and Python lists. For 100,000 rows × 100 columns, repeated temporary allocations increase latency and peak memory.
- **Reason for deferral**: Correctness and clarity (exact Python `int` parsing, scaled float aggregation, semantic vs. raw distinct counts, and safe formula scanning) were prioritized over micro-optimization in Phase 1/1.1.
- **Potential impact**: Higher profiling latency and memory spikes on wide or near-limit datasets.
- **Priority**: Low–Medium
- **Proposed improvement**: Vectorize formula-prefix checks, reuse stripped/lowercased Series where safe, and release per-column temporaries promptly; pair with DuckDB-backed profiling (TD-003) if dataset ceilings grow.
- **Target milestone or conditions for revisiting**: Phase 5 (Evaluation and reliability benchmarking) or if profiling latency exceeds acceptable bounds on the 10,000-row benchmark dataset.
- **Status**: Open (Deferred from Phase 1.1)

---

### TD-003 — Pandas-only profiling scalability (DuckDB-backed profiling for larger datasets)

- **Description**: Profiling remains implemented solely on an in-memory Pandas `DataFrame`, even though DuckDB (`duckdb==2.0.1`) is now integrated for Phase 2.1 analytics.
- **Current implementation and limitation**: `profile_csv` and `load_and_profile_csv` load the validated CSV into Pandas (`StringDtype`) and compute all profile statistics in Python/Pandas. This scales cleanly for MVP single-CSV sizes (≤ 10 MiB / ≤ 100,000 rows) but would not scale to hundreds of megabytes or millions of rows.
- **Reason for deferral**: Keeping Phase 1 profiling independent of DuckDB preserved clean module boundaries and guaranteed exact Phase 1.1 numerical precision contracts during Phase 2.1.
- **Potential impact**: Cannot support larger-than-RAM or multi-hundred-MB CSVs without revisiting the profiling backend.
- **Priority**: Low
- **Proposed improvement**: Evaluate offloading heavy profiling aggregations to DuckDB if dataset limits grow beyond MVP ceilings, while preserving Phase 1.1's exact precision and conservative inference guarantees.
- **Target milestone or conditions for revisiting**: Post-MVP or Phase 5 if larger dataset limits are required.
- **Status**: Open (Deferred from Phase 1.1; updated in Phase 2.1)

---

### TD-004 — Heuristic-only identifier inference

- **Description**: Identifier detection relies on column-name patterns, leading-zero numeric codes, and strictly monotonic pre-sorted integer sequences (≥ 20 rows, zero nulls).
- **Current implementation and limitation**: In `backend/src/datasense/profiling/profiler.py`, `_is_strong_identifier_name` matches a curated set of identifier names/prefixes/suffixes, and `_is_strictly_sequential_exact_ints` detects pre-sorted unit-step sequences. Shuffled sequential IDs (e.g., `1..25` out of order), sequences containing a missing value, domain-specific ID names not in the list (e.g., `ref`), and single-value string IDs (`raw_distinct_count < 2`) may not be flagged as identifiers.
- **Reason for deferral**: Simple, transparent rules are predictable, explainable, and avoid false positives on small synthetic measurement columns during Phase 1.
- **Potential impact**: Occasional non-standard ID columns may be profiled as `integer` or `categorical` without an `IDENTIFIER_LIKE_COLUMN` warning; downstream agents must still rely on column semantics and profile metadata.
- **Priority**: Low
- **Proposed improvement**: Add sorted-sequence detection (checking `sorted(unique_ints)` for contiguous unit steps), configurable identifier name patterns, and consistent single-value string-ID handling.
- **Target milestone or conditions for revisiting**: Phase 3 / Phase 5 (during agent evaluation on benchmark datasets if identifier misclassification causes analytical errors).
- **Status**: Open (Deferred from Phase 1.1)

---

### TD-005 — Single-delimiter (comma) and limited locale format support

- **Description**: Ingestion accepts standard RFC-4180 comma-delimited CSVs only, and type inference intentionally recognizes a conservative set of explicit ISO, named-month, and unambiguous slash date formats without stripping currency or thousands-separator formatting.
- **Current implementation and limitation**: `load_csv` hardcodes `delimiter=","` and Python's default `csv.field_size_limit()` (128 KiB). `_detect_date_series` does not parse dash-separated non-ISO dates (`DD-MM-YYYY`) or dot-separated European dates (`DD.MM.YYYY`), and formatted numeric strings (`$1,200.50`, `1,000`) remain `categorical`.
- **Reason for deferral**: Auto-sniffing delimiters and locale formats introduces silent misparsing risks that conflict with Phase 1's conservative deterministic design.
- **Potential impact**: European semicolon-delimited CSVs, tab-separated files, or currency-formatted numeric columns require pre-cleaning or remain typed as `categorical` until explicit configuration is supported.
- **Priority**: Low
- **Proposed improvement**: Add explicit optional `delimiter` configuration in `ProfilerConfig` (never silent guessing) and documentable opt-in date/number format extensions if user workflows require them.
- **Target milestone or conditions for revisiting**: Post-Phase 4 (after core end-to-end MVP workflow is proven).
- **Status**: Open (Deferred from Phase 1.1)

---

### TD-007 — Result-memory consumption before serialized byte-limit enforcement

- **Description**: `AnalyticalSession._execute_trusted_sql` fetches up to `max_result_rows + 1` rows and builds the full `serialized_rows` list in Python memory before checking `max_serialized_result_bytes`.
- **Current implementation and limitation**: In `backend/src/datasense/analytics/session.py`, `cursor.fetchmany(effective_max_rows + 1)` materializes all candidate rows into Python objects before JSON serialization and byte-length checking (`max_serialized_result_bytes` also currently measures the `QueryResult.rows` JSON payload only, not the full `EvidenceRecord`). A query returning wide text cells or constructed string concatenations (e.g., `REPEAT(...)` in LLM-generated SQL) could allocate excessive Python RAM before rejection.
- **Reason for deferral**: Phase 2.1 only executes trusted application-generated aggregations and summaries over CSVs already bounded to 10 MiB; streaming byte checks were deferred to avoid premature complexity before Phase 2.2 SQL policy design.
- **Potential impact**: Memory spikes or OOM risk once LLM-generated `SELECT` queries are permitted in Phase 2.2/2.4.
- **Priority**: High
- **Proposed improvement**: Replace eager `fetchmany` with incremental row fetching (`fetchone` or small batches) that enforces a running serialized byte budget and per-cell size guard before accumulating rows in memory, paired with Phase 2.2 SQLGlot function allowlisting (blocking string-amplification functions such as `REPEAT`).
- **Target milestone or conditions for revisiting**: Phase 2.2 (SQL safety and validation, before exposing LLM-generated SQL).
- **Status**: Open (Added in Phase 2.1)

---

## Resolved Technical Debt

### TD-006 — Shared validated-dataset handoff between profiling and DuckDB analytics

- **Description**: `profile_csv` previously discarded `LoadedCSV` after profiling, requiring a second CSV parse for analytical registration.
- **Resolution (Phase 2.1)**: Introduced internal single-pass `load_and_profile_csv` returning a deeply immutable `ProfiledDataset` snapshot (`_profile_json`, `MappingProxyType` of value tuples, `dataset_fingerprint`, and `profile_integrity_hash`), consumed directly by `AnalyticalSession` and validated in `validate_prepared_dataset` without re-parsing CSVs or changing `profile_csv`.
- **Status**: Resolved (Phase 2.1)

---

## Documented Engine & MVP Policy Limitations (Not Technical Debt)

The following constraints are intentional MVP policies or inherent embedded-engine properties rather than deferred shortcuts:

- **Cooperative query cancellation and process-memory bounds**: DuckDB's `connection.interrupt()` is cooperative (not a hard OS execution deadline), and DuckDB's `memory_limit` caps DuckDB's internal buffer manager rather than total Python process RAM.
- **Incomplete sandbox prior to Phase 2.2**: DuckDB engine-level controls (`enable_external_access=false`, `python_enable_replacements=false`, disabled extensions, `lock_configuration=true`) and internal `_execute_trusted_sql` do not constitute a complete sandbox for untrusted SQL; SQLGlot AST policy validation is required in Phase 2.2.
- **Application-level prepared-dataset integrity**: `ProfiledDataset`'s defensive snapshot and `profile_integrity_hash` protect against accidental mutation or metadata drift across module boundaries, not against arbitrary malicious Python code executing inside the same process.
- **Conservative column-level large-integer statistical policy**: Integer columns containing any registered value outside IEEE-754 float64 exact integer precision (`±2^53`) restrict float-cast DuckDB operations (`AVG`, `MEDIAN`, `STDDEV_SAMP`, `QUANTILE_CONT`, `CORR`) at the column level to prevent silent precision loss or false zero variance—even if a filtered subset happens to fall within `±2^53`. Implementing an arbitrary-precision statistical engine is intentionally out of MVP scope.
- **Extreme floating-point aggregation limitations**: DuckDB's `AVG` and `STDDEV_SAMP` on extreme finite `DOUBLE` values (e.g., `1e308`) may overflow internally to non-finite values; these are explicitly omitted as `None` with a warning rather than fabricating values.
- **Timestamp precision fallbacks**: DuckDB `TIMESTAMP`/`TIMESTAMPTZ` and Python `datetime` operate at microsecond precision; timestamps containing non-zero nanosecond digits fall back explicitly to `VARCHAR` with `fallback_applied=True` to avoid silent truncation.
