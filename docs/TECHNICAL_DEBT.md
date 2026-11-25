# Technical Debt Register

This document is the living technical debt register for DataSense. It records intentionally deferred engineering improvements identified during completed milestones and code audits.

## Classification Rules

To keep prioritization disciplined, this register distinguishes three categories:

1. **Genuine Technical Debt (tracked below)**: Known engineering shortcuts or scalability/maintainability limitations that are intentionally deferred to keep early vertical slices small, testable, and aligned with the roadmap.
2. **Known Bugs**: Incorrect behavior, silent data corruption, security boundary flaws, or unhandled failures. Bugs are **not** deferred as technical debt; they are fixed before committing a milestone (as done in Phase 1.1). *Currently open: none.*
3. **Intentional MVP Scope Limitations**: Features explicitly excluded from the first release by `docs/PROJECT_SPEC.md` and `README.md` (for example: Excel/PDF ingestion, multi-file joins, predictive model training, scheduled reports, arbitrary Python execution, multi-tenant enterprise administration). These are product scope decisions, not technical debt.

---

## Active Technical Debt Entries

### TD-001 — Full-buffer multi-representation CSV ingestion

- **Description**: `load_csv` currently materializes multiple full copies of the input payload in memory during validation and DataFrame creation.
- **Current implementation and limitation**: In `backend/src/datasense/profiling/loader.py`, `_read_source` reads `raw_bytes` and decodes the full `text` string; `load_csv` wraps `text` in `io.StringIO`, collects all parsed cells into `rows: list[list[str]]`, and then constructs a Pandas `DataFrame` before deleting `text` and `rows`. Although bounded by `max_file_size_bytes` (default 10 MiB) and `max_rows` (default 100,000), peak memory significantly exceeds raw file size because Python `str` objects in `rows` coexist with `text` and the resulting `DataFrame`.
- **Reason for deferral**: The current two-stage design kept Phase 1/1.1 validation simple, strict, and 100% deterministic (supporting unclosed-quote detection, strict `csv.reader`, and exact line-number errors without complex stream state).
- **Potential impact**: Elevated peak RAM usage when approaching or raising the 10 MiB / 100,000-row ceiling, especially under concurrent uploads in Phase 4.
- **Priority**: Medium
- **Proposed improvement**: Stream bytes through a bounded byte-counting binary wrapper and `io.TextIOWrapper` directly into `csv.reader` (eliminating simultaneous `raw_bytes` and `text` buffers), and build column arrays directly rather than materializing an intermediate `list[list[str]]`.
- **Target milestone or conditions for revisiting**: Phase 4 (when multi-request API ingestion is introduced) or earlier if `max_file_size_bytes` / `max_rows` limits are raised above MVP defaults.
- **Status**: Open (Deferred from Phase 1.1)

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

- **Description**: Profiling is currently implemented solely on an in-memory Pandas `DataFrame`, independent of DuckDB.
- **Current implementation and limitation**: `profile_csv` loads the entire validated CSV into Pandas (`StringDtype`) and computes all statistics in Python/Pandas. This scales cleanly for MVP single-CSV sizes (≤ 10 MiB / ≤ 100,000 rows) but would not scale to hundreds of megabytes or millions of rows.
- **Reason for deferral**: Phase 1 intentionally kept the profiler self-contained and free of DuckDB dependencies so deterministic profiling could be built and tested first.
- **Potential impact**: Cannot support larger-than-RAM or multi-hundred-MB CSVs without revisiting the profiling backend.
- **Priority**: Low
- **Proposed improvement**: Evaluate migrating heavy aggregations (quantiles, distinct counts, duplicate counts) to DuckDB once the controlled DuckDB engine is established, while preserving Phase 1.1's exact numerical precision and conservative inference contracts.
- **Target milestone or conditions for revisiting**: Post-MVP or Phase 5 if larger dataset limits are required.
- **Status**: Open (Deferred from Phase 1.1)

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

### TD-006 — Shared validated-dataset handoff between profiling and DuckDB analytics

- **Description**: `profile_csv` currently loads, validates, normalizes, and profiles a CSV in one call and discards the `LoadedCSV` DataFrame afterward, while `_profile_dataframe` is internal.
- **Current implementation and limitation**: Calling `profile_csv` followed by a separate analytical loader would require reading and parsing the CSV twice unless a shared controlled ingestion/registration layer bridges `LoadedCSV` + `DatasetProfile` to DuckDB.
- **Reason for deferral**: Phase 1.1 intentionally kept the public profiling API minimal (`profile_csv`, `load_csv`) and avoided premature abstractions before designing the DuckDB analytical engine.
- **Potential impact**: Without a shared handoff in Phase 2.1, DuckDB could either duplicate CSV parsing work or diverge from the profiler's missing-value policy, identifier preservation, date parsing, and precision rules.
- **Priority**: Medium–High (address during Phase 2.1 design)
- **Proposed improvement**: Introduce a controlled analytical dataset preparation/registration boundary in Phase 2.1 that consumes `LoadedCSV` and `DatasetProfile` (from a single validated ingestion pass) to materialize a consistently typed DuckDB table.
- **Target milestone or conditions for revisiting**: Phase 2.1 (Analytical execution engine).
- **Status**: Open (Planned for Phase 2.1)
