"""Isolated in-memory DuckDB analytical session with security and resource controls.

Security, resource & serialization boundaries:
- Security and resource controls (`enable_external_access=false`,
  `python_enable_replacements=false`, extension loading/installation disabled,
  `memory_limit`, `threads`, `max_temp_directory_size`, and `lock_configuration=true`)
  are applied and explicitly verified BEFORE any dataset content is inserted.
- `memory_limit` bounds DuckDB's buffer manager, not total Python process memory.
- `query_timeout_seconds` relies on DuckDB's cooperative `connection.interrupt()` hook
  and is a best-effort safeguard rather than a hard OS-level execution deadline.
- `max_serialized_result_bytes` bounds the UTF-8 byte length of the serialized
  `QueryResult.rows` JSON payload after final column-level normalization (not the full
  `EvidenceRecord` envelope). Result rows are fetched before byte-limit measurement;
  streaming byte controls should be revisited before exposing LLM-generated SQL in Phase 2.2.
- JSON integer serialization uses JavaScript's safe integer range [-(2^53 - 1), 2^53 - 1]
  (`JS_SAFE_INT_MAX = 9,007,199,254,740,991`), distinct from the float64 exact integer
  input precision boundary (±2^53) used for statistical computations. If any integer in a
  returned column falls outside ±(2^53 - 1), all non-null integers in that returned column
  are serialized uniformly as exact decimal strings (`exact_int_string`).
- Phase 2.1 does NOT expose unrestricted SQL execution and does NOT claim complete
  sandboxing; full SQLGlot AST policy validation is scheduled for Phase 2.2.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import threading
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

import duckdb

from datasense.analytics.config import AnalyticsConfig
from datasense.analytics.exceptions import (
    DatasetRegistrationError,
    QueryExecutionError,
    QueryTimeoutError,
    ResultLimitExceededError,
    SessionClosedError,
)
from datasense.analytics.materializer import materialize_dataset_into_duckdb
from datasense.analytics.models import (
    DatasetSchema,
    EvidenceRecord,
    ExecutionPolicyMetadata,
    QueryResult,
    ResultColumn,
    TypedParameter,
)
from datasense.profiling.config import ProfilerConfig
from datasense.profiling.loader import CSVSource
from datasense.profiling.models import DatasetProfile
from datasense.profiling.profiler import ProfiledDataset, load_and_profile_csv

# JavaScript Number.MAX_SAFE_INTEGER (2^53 - 1) for JSON interoperability.
# Distinct from FLOAT64_EXACT_INT_MAX (2^53) used for statistical precision checks.
JS_SAFE_INT_MAX = (2**53) - 1


def _as_bool_setting(value: Any, setting_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    raise DatasetRegistrationError(
        f"Unexpected value for DuckDB setting '{setting_name}'.",
        details={"setting": setting_name},
    )


def _serialize_parameter(value: Any) -> TypedParameter:
    """Convert a bound SQL parameter into an explicitly type-tagged, JSON-safe model."""
    if value is None:
        return TypedParameter(type="null", value=None)
    if isinstance(value, bool):
        return TypedParameter(type="bool", value=value)
    if isinstance(value, int):
        encoded: int | str = str(value) if abs(value) > JS_SAFE_INT_MAX else value
        return TypedParameter(type="int", value=encoded)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise QueryExecutionError("Query parameters must be finite numbers.")
        return TypedParameter(type="float", value=value)
    if isinstance(value, Decimal):
        return TypedParameter(type="decimal", value=str(value))
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            return TypedParameter(type="timestamptz", value=value.astimezone(UTC).isoformat())
        return TypedParameter(type="timestamp", value=value.isoformat())
    if isinstance(value, date):
        return TypedParameter(type="date", value=value.isoformat())
    if isinstance(value, str):
        return TypedParameter(type="str", value=value)
    return TypedParameter(type="str", value=str(value))


def _serialize_cell(
    value: Any,
    column_name: str,
    warnings: list[str],
    precision_notes: list[str],
    *,
    force_int_string: bool = False,
) -> tuple[Any, str]:
    """Convert a DuckDB cell value into a strict JSON-safe value and representation tag."""
    if value is None:
        return None, "null"

    if isinstance(value, bool):
        return value, "bool"

    if isinstance(value, int):
        if force_int_string or abs(value) > JS_SAFE_INT_MAX:
            note = (
                f"Column '{column_name}' contains integer value(s) outside JavaScript safe "
                "integer range [-(2^53 - 1), 2^53 - 1]; all non-null integers in this column "
                "are serialized as exact decimal strings for JSON interoperability."
            )
            if note not in precision_notes:
                precision_notes.append(note)
            return str(value), "exact_int_string"
        return value, "int"

    if isinstance(value, Decimal):
        note = (
            f"Column '{column_name}' returned exact Decimal value(s); serialized as exact "
            "decimal string(s) to preserve precision."
        )
        if note not in precision_notes:
            precision_notes.append(note)
        return str(value), "decimal_string"

    if isinstance(value, float):
        if not math.isfinite(value):
            msg = f"Non-finite floating-point value in column '{column_name}' was omitted as null."
            if msg not in warnings:
                warnings.append(msg)
            return None, "null"
        return value, "float"

    if isinstance(value, datetime):
        if value.tzinfo is not None:
            return value.astimezone(UTC).isoformat(), "iso_datetime"
        return value.isoformat(), "iso_datetime"

    if isinstance(value, date):
        return value.isoformat(), "iso_date"

    if isinstance(value, (bytes, bytearray)):
        return bytes(value).hex(), "str"

    return str(value), "str"


def _compute_query_fingerprint(
    operation_type: str,
    sql: str,
    typed_params: list[TypedParameter],
    dataset_fingerprint: str,
) -> str:
    """Compute a deterministic SHA-256 fingerprint including explicit parameter type tags."""
    payload = {
        "schema_version": "datasense.query.v2",
        "operation_type": operation_type,
        "dataset_fingerprint": dataset_fingerprint,
        "sql": sql,
        "parameters": [{"type": p.type, "value": p.value} for p in typed_params],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _validate_result_column_names(col_names: Sequence[str]) -> None:
    """Reject empty, duplicate, or case-insensitively colliding SQL result column names."""
    seen_lower: set[str] = set()
    for name in col_names:
        if not name or name.strip() == "":
            raise QueryExecutionError("Query returned an empty result column name.")
        lowered = name.lower()
        if lowered in seen_lower:
            raise QueryExecutionError(
                "Query returned duplicate or case-insensitively conflicting result column names.",
                details={"column_count": len(col_names)},
            )
        seen_lower.add(lowered)


class AnalyticalSession:
    """Context manager owning an isolated, hardened in-memory DuckDB analytical session."""

    def __init__(
        self,
        prepared: ProfiledDataset,
        config: AnalyticsConfig | None = None,
    ) -> None:
        self._config = config or AnalyticsConfig()
        self._prepared = prepared
        self._closed = False
        self._exec_lock = threading.Lock()
        self._interrupt_lock = threading.Lock()

        conn: duckdb.DuckDBPyConnection | None = None
        try:
            conn = self._open_hardened_connection(self._config)
            self._policy = self._verify_and_lock_connection(conn, self._config)
            self._schema = materialize_dataset_into_duckdb(
                conn,
                prepared,
                table_name=self._config.table_name,
            )
        except Exception:
            if conn is not None:
                with contextlib.suppress(duckdb.Error):
                    conn.close()
            raise

        self._conn = conn

    @classmethod
    def from_csv(
        cls,
        source: CSVSource,
        *,
        profiler_config: ProfilerConfig | None = None,
        analytics_config: AnalyticsConfig | None = None,
        source_name: str | None = None,
    ) -> AnalyticalSession:
        """Validate, profile once, and register a CSV source into an isolated DuckDB session."""
        prepared = load_and_profile_csv(source, config=profiler_config, source_name=source_name)
        return cls(prepared, config=analytics_config)

    @classmethod
    def from_prepared(
        cls,
        prepared: ProfiledDataset,
        *,
        analytics_config: AnalyticsConfig | None = None,
    ) -> AnalyticalSession:
        """Create an AnalyticalSession from an integrity-verified ProfiledDataset."""
        return cls(prepared, config=analytics_config)

    @staticmethod
    def _open_hardened_connection(config: AnalyticsConfig) -> duckdb.DuckDBPyConnection:
        duckdb_config: dict[str, Any] = {
            "enable_external_access": False,
            "python_enable_replacements": False,
            "allow_community_extensions": False,
            "allow_unsigned_extensions": False,
            "autoinstall_known_extensions": False,
            "autoload_known_extensions": False,
            "memory_limit": config.memory_limit,
            "threads": config.threads,
            "max_temp_directory_size": config.max_temp_directory_size,
        }
        try:
            return duckdb.connect(database=":memory:", config=duckdb_config)
        except duckdb.Error as exc:
            raise DatasetRegistrationError(
                "Failed to initialize hardened DuckDB analytical connection."
            ) from exc

    @staticmethod
    def _verify_and_lock_connection(
        conn: duckdb.DuckDBPyConnection,
        config: AnalyticsConfig,
    ) -> ExecutionPolicyMetadata:
        """Verify every required DuckDB security/resource setting and lock configuration."""
        required_false = (
            "enable_external_access",
            "python_enable_replacements",
            "allow_community_extensions",
            "allow_unsigned_extensions",
            "autoinstall_known_extensions",
            "autoload_known_extensions",
        )
        for setting in required_false:
            try:
                row = conn.execute(f"SELECT current_setting('{setting}')").fetchone()
            except duckdb.Error as exc:
                raise DatasetRegistrationError(
                    f"Required DuckDB security setting '{setting}' is unsupported or unavailable.",
                    details={"setting": setting},
                ) from exc
            if row is None or _as_bool_setting(row[0], setting) is not False:
                raise DatasetRegistrationError(
                    f"Required DuckDB security setting '{setting}' failed to disable.",
                    details={"setting": setting},
                )

        try:
            mem_row = conn.execute("SELECT current_setting('memory_limit')").fetchone()
            threads_row = conn.execute("SELECT current_setting('threads')").fetchone()
            temp_row = conn.execute("SELECT current_setting('max_temp_directory_size')").fetchone()
        except duckdb.Error as exc:
            raise DatasetRegistrationError(
                "Failed to verify DuckDB resource limit settings."
            ) from exc

        if mem_row is None or threads_row is None or temp_row is None:
            raise DatasetRegistrationError("DuckDB resource limit settings could not be verified.")

        if int(threads_row[0]) != config.threads:
            raise DatasetRegistrationError(
                "DuckDB threads setting did not match requested configuration.",
                details={"expected": config.threads, "actual": int(threads_row[0])},
            )

        # Lock configuration BEFORE any untrusted dataset content enters DuckDB.
        try:
            conn.execute("SET lock_configuration = true;")
            locked_row = conn.execute("SELECT current_setting('lock_configuration')").fetchone()
        except duckdb.Error as exc:
            raise DatasetRegistrationError("Failed to lock DuckDB configuration.") from exc

        if locked_row is None or _as_bool_setting(locked_row[0], "lock_configuration") is not True:
            raise DatasetRegistrationError("DuckDB configuration lock did not take effect.")

        return ExecutionPolicyMetadata(
            duckdb_version=str(duckdb.__version__),
            memory_limit=str(mem_row[0]),
            threads=int(threads_row[0]),
            max_temp_directory_size=str(temp_row[0]),
            query_timeout_seconds=config.query_timeout_seconds,
            max_result_rows=config.max_result_rows,
            max_result_columns=config.max_result_columns,
            max_serialized_result_bytes=config.max_serialized_result_bytes,
            external_access_disabled=True,
            python_replacements_disabled=True,
            extensions_disabled=True,
            configuration_locked=True,
        )

    @property
    def is_closed(self) -> bool:
        """Return True once the underlying DuckDB connection has been closed."""
        return self._closed

    @property
    def config(self) -> AnalyticsConfig:
        """Return the immutable AnalyticsConfig active for this session."""
        return self._config

    @property
    def profile(self) -> DatasetProfile:
        """Return a fresh copy of the DatasetProfile associated with the registered dataset."""
        return self._prepared.profile

    @property
    def dataset_fingerprint(self) -> str:
        """Return the stable SHA-256 dataset fingerprint."""
        return self._prepared.dataset_fingerprint

    @property
    def schema(self) -> DatasetSchema:
        """Return the registered DuckDB DatasetSchema."""
        self._ensure_open()
        return self._schema

    @property
    def policy(self) -> ExecutionPolicyMetadata:
        """Return the verified DuckDB security and resource policy snapshot."""
        self._ensure_open()
        return self._policy

    def _ensure_open(self) -> None:
        if self._closed:
            raise SessionClosedError("AnalyticalSession is closed and cannot execute operations.")

    def close(self) -> None:
        """Close the DuckDB connection safely and idempotently."""
        with self._exec_lock:
            if self._closed:
                return
            self._closed = True
            with contextlib.suppress(duckdb.Error):
                self._conn.close()

    def __enter__(self) -> AnalyticalSession:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _execute_trusted_sql(
        self,
        sql: str,
        params: Sequence[Any] | None = None,
        *,
        operation_type: str,
        max_rows_override: int | None = None,
        extra_warnings: Sequence[str] | None = None,
        extra_precision_notes: Sequence[str] | None = None,
    ) -> EvidenceRecord:
        """INTERNAL TRUSTED-ONLY SQL EXECUTOR.

        Only trusted, application-generated parameterized SQL from `datasense.analytics`
        may call this method. Never pass raw user input, LLM output, or CrewAI tool input
        here; full SQLGlot AST read-only validation will be introduced in Phase 2.2.
        """
        param_list = list(params) if params is not None else []
        typed_params = [_serialize_parameter(p) for p in param_list]

        effective_max_rows = self._config.max_result_rows
        if max_rows_override is not None:
            effective_max_rows = max(1, min(max_rows_override, self._config.max_result_rows))

        with self._exec_lock:
            self._ensure_open()
            query_finished = threading.Event()
            timed_out = False

            def _on_timeout() -> None:
                nonlocal timed_out
                with self._interrupt_lock:
                    if not query_finished.is_set() and not self._closed:
                        timed_out = True
                        with contextlib.suppress(duckdb.Error):
                            self._conn.interrupt()

            timer = threading.Timer(self._config.query_timeout_seconds, _on_timeout)
            timer.daemon = True
            started_ns = time.perf_counter_ns()
            timer.start()
            try:
                cursor = self._conn.execute(sql, param_list)
                description = cursor.description or []
                if len(description) > self._config.max_result_columns:
                    raise ResultLimitExceededError(
                        f"Query returned {len(description)} columns, exceeding the configured "
                        f"maximum of {self._config.max_result_columns}.",
                        details={
                            "column_count": len(description),
                            "max_result_columns": self._config.max_result_columns,
                        },
                    )
                col_names = [str(desc[0]) for desc in description]
                _validate_result_column_names(col_names)
                raw_rows = cursor.fetchmany(effective_max_rows + 1)
            except duckdb.InterruptException as exc:
                raise QueryTimeoutError(
                    f"Query exceeded timeout of {self._config.query_timeout_seconds} seconds "
                    "and was interrupted.",
                    details={"query_timeout_seconds": self._config.query_timeout_seconds},
                ) from exc
            except (ResultLimitExceededError, QueryExecutionError):
                raise
            except duckdb.OutOfRangeException as exc:
                raise QueryExecutionError(
                    "Analytical query encountered a numerical overflow (value out of supported "
                    "DuckDB numeric range).",
                    details={"error_type": "OutOfRangeException", "overflow": True},
                ) from exc
            except duckdb.Error as exc:
                if timed_out:
                    raise QueryTimeoutError(
                        f"Query exceeded timeout of {self._config.query_timeout_seconds} seconds "
                        "and was interrupted.",
                        details={"query_timeout_seconds": self._config.query_timeout_seconds},
                    ) from exc
                raise QueryExecutionError(
                    "Analytical query execution failed in DuckDB.",
                    details={"error_type": type(exc).__name__},
                ) from exc
            finally:
                with self._interrupt_lock:
                    query_finished.set()
                timer.cancel()
                timer.join(timeout=1.0)

            elapsed_ms = round((time.perf_counter_ns() - started_ns) / 1_000_000.0, 3)

        truncated = len(raw_rows) > effective_max_rows
        kept_rows = raw_rows[:effective_max_rows]

        warnings: list[str] = list(extra_warnings or [])
        precision_notes: list[str] = list(extra_precision_notes or [])

        col_types = [str(desc[1]) for desc in description]
        col_repr_sets: list[set[str]] = [set() for _ in col_names]

        # Column-level pass: if any integer in a column falls outside JavaScript's safe integer
        # range [-(2^53 - 1), 2^53 - 1], serialize EVERY non-null int in that column as string.
        force_int_str_cols = [
            any(
                isinstance(raw_row[idx], int)
                and not isinstance(raw_row[idx], bool)
                and abs(raw_row[idx]) > JS_SAFE_INT_MAX
                for raw_row in kept_rows
            )
            for idx in range(len(col_names))
        ]

        serialized_rows: list[dict[str, Any]] = []
        for raw_row in kept_rows:
            row_dict: dict[str, Any] = {}
            for idx, (col_name, cell_val) in enumerate(zip(col_names, raw_row, strict=True)):
                safe_val, repr_tag = _serialize_cell(
                    cell_val,
                    col_name,
                    warnings,
                    precision_notes,
                    force_int_string=force_int_str_cols[idx],
                )
                row_dict[col_name] = safe_val
                if repr_tag != "null":
                    col_repr_sets[idx].add(repr_tag)
            serialized_rows.append(row_dict)

        # Measure serialized rows payload AFTER final column-level normalization.
        encoded_rows = json.dumps(serialized_rows, allow_nan=False, separators=(",", ":")).encode(
            "utf-8"
        )
        serialized_bytes = len(encoded_rows)
        if serialized_bytes > self._config.max_serialized_result_bytes:
            raise ResultLimitExceededError(
                f"Serialized query result rows ({serialized_bytes} bytes) exceed the configured "
                f"maximum of {self._config.max_serialized_result_bytes} bytes.",
                details={
                    "serialized_bytes": serialized_bytes,
                    "max_serialized_result_bytes": self._config.max_serialized_result_bytes,
                },
            )

        result_columns: list[ResultColumn] = []
        for name, dtype_str, reprs in zip(col_names, col_types, col_repr_sets, strict=True):
            if not reprs:
                json_repr = "null"
            elif len(reprs) == 1:
                json_repr = next(iter(reprs))
            else:
                json_repr = "mixed"
            result_columns.append(
                ResultColumn(name=name, duckdb_type=dtype_str, json_representation=json_repr)
            )

        returned_count = len(serialized_rows)
        query_result = QueryResult(
            columns=result_columns,
            rows=serialized_rows,
            returned_row_count=returned_count,
            truncated=truncated,
            total_matching_row_count=None if truncated else returned_count,
            serialized_bytes=serialized_bytes,
        )

        if truncated:
            warnings.append(
                f"Result set was truncated at {effective_max_rows} rows; total matching row "
                "count is unknown."
            )

        query_fingerprint = _compute_query_fingerprint(
            operation_type=operation_type,
            sql=sql,
            typed_params=typed_params,
            dataset_fingerprint=self._prepared.dataset_fingerprint,
        )

        return EvidenceRecord(
            evidence_id=str(uuid.uuid4()),
            created_at=datetime.now(UTC),
            dataset_profile_id=self._prepared.profile.profile_id,
            dataset_fingerprint=self._prepared.dataset_fingerprint,
            operation_type=operation_type,
            executed_query=sql,
            parameters=typed_params,
            query_fingerprint=query_fingerprint,
            result=query_result,
            execution_ms=elapsed_ms,
            policy=self._policy,
            warnings=warnings,
            precision_limitations=precision_notes,
        )
