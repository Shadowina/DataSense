"""Tests for single-pass ingestion, dataset fingerprinting, and typed DuckDB registration."""

from __future__ import annotations

import io
import json
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import pytest

from datasense.analytics import (
    AggregationOp,
    AggregationSpec,
    AnalyticalSession,
    DatasetRegistrationError,
    DuckDBType,
    count_rows,
    grouped_aggregation,
)
from datasense.profiling import InferredType, ProfilerConfig
from datasense.profiling import profiler as profiler_module
from datasense.profiling.profiler import ProfiledDataset, load_and_profile_csv

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_single_pass_ingestion_and_deep_immutability(monkeypatch: pytest.MonkeyPatch) -> None:
    call_count = 0
    original_load_csv = profiler_module.load_csv

    def counting_load_csv(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return original_load_csv(*args, **kwargs)

    monkeypatch.setattr(profiler_module, "load_csv", counting_load_csv)

    prepared = load_and_profile_csv(FIXTURES_DIR / "sales_sample.csv")
    assert call_count == 1

    # Frozen dataclass and MappingProxyType prevent value mutation.
    with pytest.raises(TypeError):
        prepared.column_values["region"] = ("hacked",)  # type: ignore[index]

    # Mutating nested Pydantic models, lists, and dicts on a returned profile copy MUST NOT
    # affect the immutable snapshot inside ProfiledDataset.
    mutated_copy = prepared.profile
    mutated_copy.row_count = 999
    mutated_copy.columns[0].inferred_type = InferredType.EMPTY
    qty_col = next(c for c in mutated_copy.columns if c.name == "quantity")
    assert qty_col.numeric_stats is not None
    qty_col.numeric_stats.quantiles["p50"] = -999.0
    mutated_copy.warnings.clear()

    fresh_copy = prepared.profile
    assert fresh_copy.row_count == 6
    assert fresh_copy.columns[0].inferred_type == InferredType.IDENTIFIER
    fresh_qty = next(c for c in fresh_copy.columns if c.name == "quantity")
    assert fresh_qty.numeric_stats is not None
    assert fresh_qty.numeric_stats.quantiles["p50"] == pytest.approx(3.5)

    with AnalyticalSession.from_prepared(prepared) as session_from_prep:
        assert session_from_prep.schema.row_count == 6
        assert session_from_prep.schema.get_column("quantity").duckdb_type == DuckDBType.BIGINT  # type: ignore[union-attr]

    with AnalyticalSession.from_csv(FIXTURES_DIR / "sales_sample.csv") as session:
        assert call_count == 2
        assert session.schema.row_count == 6
        assert session.schema.column_count == 7


def test_from_prepared_rejects_mismatched_profile_values_config_and_fingerprint() -> None:
    prepared = load_and_profile_csv(io.StringIO("a,b\n1,2\n3,4\n"))

    # 1. Tampered profile metadata (changed inferred_type while keeping old dataset_fingerprint)
    tampered_profile = prepared.profile
    tampered_profile.columns[0].inferred_type = InferredType.CATEGORICAL
    tampered_profile.columns[0].numeric_stats = None
    bad_meta = replace(prepared, _profile_json=tampered_profile.model_dump_json())
    with pytest.raises(DatasetRegistrationError):
        AnalyticalSession.from_prepared(bad_meta)

    # 2. Mismatched column ordering
    bad_order = replace(prepared, columns=("b", "a"))
    with pytest.raises(DatasetRegistrationError):
        AnalyticalSession.from_prepared(bad_order)

    # 3. Mismatched column_values keys
    bad_keys = ProfiledDataset(
        _profile_json=prepared._profile_json,
        config=prepared.config,
        encoding=prepared.encoding,
        source_name=prepared.source_name,
        dataset_fingerprint=prepared.dataset_fingerprint,
        profile_integrity_hash=prepared.profile_integrity_hash,
        columns=prepared.columns,
        column_values=MappingProxyType({"a": ("1", "3"), "extra": ("2", "4")}),
    )
    with pytest.raises(DatasetRegistrationError):
        AnalyticalSession.from_prepared(bad_keys)

    # 4. Mismatched effective profiling config
    bad_cfg = replace(prepared, config=ProfilerConfig(missing_value_tokens=frozenset({"", "NA"})))
    with pytest.raises(DatasetRegistrationError):
        AnalyticalSession.from_prepared(bad_cfg)

    # 5. Tampered dataset_fingerprint
    bad_fp = replace(prepared, dataset_fingerprint="0" * 64)
    with pytest.raises(DatasetRegistrationError):
        AnalyticalSession.from_prepared(bad_fp)


def test_dataset_fingerprint_stability_and_sensitivity() -> None:
    csv_lf = "a,b\n1,North\n2,\n"
    csv_crlf = "a,b\r\n1,North\r\n2,\r\n"

    p_lf = load_and_profile_csv(io.BytesIO(csv_lf.encode("utf-8")), source_name="first.csv")
    p_crlf = load_and_profile_csv(io.BytesIO(csv_crlf.encode("utf-8")), source_name="second.csv")
    p_bom = load_and_profile_csv(io.BytesIO(csv_lf.encode("utf-8-sig")), source_name="third.csv")

    assert p_lf.dataset_fingerprint == p_crlf.dataset_fingerprint == p_bom.dataset_fingerprint
    assert p_lf.profile.profile_id != p_crlf.profile.profile_id

    # Changing cell data changes fingerprint.
    p_changed = load_and_profile_csv(io.StringIO("a,b\n1,South\n2,\n"))
    assert p_changed.dataset_fingerprint != p_lf.dataset_fingerprint

    # Changing missing-value policy changes fingerprint.
    p_custom = load_and_profile_csv(
        io.StringIO(csv_lf),
        config=ProfilerConfig(missing_value_tokens=frozenset({"", "NA"})),
    )
    assert p_custom.dataset_fingerprint != p_lf.dataset_fingerprint

    # Length-prefixed framing prevents boundary collisions.
    p_bound_1 = load_and_profile_csv(io.StringIO('a,b\n"x,y",z\n'))
    p_bound_2 = load_and_profile_csv(io.StringIO('a,b\nx,"y,z"\n'))
    assert p_bound_1.dataset_fingerprint != p_bound_2.dataset_fingerprint


def test_sales_sample_exact_types_row_and_null_parity() -> None:
    with AnalyticalSession.from_csv(FIXTURES_DIR / "sales_sample.csv") as session:
        schema = session.schema
        assert schema.row_count == 6
        assert schema.column_count == 7

        expected_types = {
            "order_id": DuckDBType.VARCHAR,
            "postal_code": DuckDBType.VARCHAR,
            "transaction_date": DuckDBType.DATE,
            "region": DuckDBType.VARCHAR,
            "quantity": DuckDBType.BIGINT,
            "unit_price": DuckDBType.DOUBLE,
            "is_returned": DuckDBType.BOOLEAN,
        }
        for col_name, expected_type in expected_types.items():
            col = schema.get_column(col_name)
            assert col is not None
            assert col.duckdb_type == expected_type
            assert col.fallback_applied is False
            assert col.null_count == 0
            assert col.non_null_count == 6

        # Leading-zero postal codes preserved verbatim as VARCHAR.
        ev = grouped_aggregation(
            session,
            group_by=["postal_code"],
            aggregations=[AggregationSpec(op=AggregationOp.COUNT)],
        )
        codes = [row["postal_code"] for row in ev.result.rows]
        assert codes == ["01234", "02138", "03456", "04567", "05678", "06789"]


def test_header_only_and_empty_columns_register_cleanly() -> None:
    with AnalyticalSession.from_csv(FIXTURES_DIR / "header_only.csv") as session:
        assert session.schema.row_count == 0
        assert session.schema.column_count == 3
        for col in session.schema.columns:
            assert col.duckdb_type == DuckDBType.VARCHAR
            assert col.non_null_count == 0
            assert col.null_count == 0
        total, _ = count_rows(session)
        assert total == 0

    with AnalyticalSession.from_csv(FIXTURES_DIR / "quality_issues.csv") as session:
        empty_col = session.schema.get_column("empty_notes")
        assert empty_col is not None
        assert empty_col.duckdb_type == DuckDBType.VARCHAR
        assert empty_col.null_count == 6
        assert empty_col.non_null_count == 0


def test_temporal_type_mappings_and_partial_date_and_nanosecond_fallbacks() -> None:
    rows = [
        ["clean_date", "naive_dt", "utc_dt", "partial_date", "nano_dt"],
        [
            "2025-01-01",
            "2025-01-01 08:30:00",
            "2025-01-01T08:30:00Z",
            "2025-01-01",
            "2025-01-01T08:30:00.123456789",
        ],
        [
            "2025-01-02",
            "2025-01-02 09:45:00",
            "2025-01-02T11:45:00+02:00",
            "2025-01-02",
            "2025-01-02T09:45:00.000000001",
        ],
        [
            "2025-01-03",
            "2025-01-03 10:00:00",
            "2025-01-03T10:00:00Z",
            "2025-01-03",
            "2025-01-03T10:00:00.000000000",
        ],
        [
            "2025-01-04",
            "2025-01-04 11:00:00",
            "2025-01-04T11:00:00Z",
            "2025-01-04",
            "2025-01-04T11:00:00.000000000",
        ],
        [
            "2025-01-05",
            "2025-01-05 12:00:00",
            "2025-01-05T12:00:00Z",
            "2025-01-05",
            "2025-01-05T12:00:00.000000000",
        ],
        [
            "2025-01-06",
            "2025-01-06 13:00:00",
            "2025-01-06T13:00:00Z",
            "2025-01-06",
            "2025-01-06T13:00:00.000000000",
        ],
        [
            "2025-01-07",
            "2025-01-07 14:00:00",
            "2025-01-07T14:00:00Z",
            "2025-01-07",
            "2025-01-07T14:00:00.000000000",
        ],
        [
            "2025-01-08",
            "2025-01-08 15:00:00",
            "2025-01-08T15:00:00Z",
            "2025-01-08",
            "2025-01-08T15:00:00.000000000",
        ],
        [
            "2025-01-09",
            "2025-01-09 16:00:00",
            "2025-01-09T16:00:00Z",
            "2025-01-09",
            "2025-01-09T16:00:00.000000000",
        ],
        [
            "2025-01-10",
            "2025-01-10 17:00:00",
            "2025-01-10T17:00:00Z",
            "bad_date",
            "2025-01-10T17:00:00.000000000",
        ],
    ]
    csv_text = "\n".join(",".join(r) for r in rows) + "\n"

    with AnalyticalSession.from_csv(io.StringIO(csv_text)) as session:
        clean_date = session.schema.get_column("clean_date")
        assert clean_date is not None and clean_date.duckdb_type == DuckDBType.DATE

        naive_dt = session.schema.get_column("naive_dt")
        assert naive_dt is not None and naive_dt.duckdb_type == DuckDBType.TIMESTAMP

        utc_dt = session.schema.get_column("utc_dt")
        assert utc_dt is not None and utc_dt.duckdb_type == DuckDBType.TIMESTAMPTZ

        # Partial date (9/10 valid, 1 unparsed) MUST fall back to VARCHAR with 0 new NULLs!
        partial = session.schema.get_column("partial_date")
        assert partial is not None
        assert partial.duckdb_type == DuckDBType.VARCHAR
        assert partial.fallback_applied is True
        assert partial.fallback_reason is not None
        assert partial.null_count == 0
        assert partial.non_null_count == 10

        # Sub-microsecond nanosecond timestamps fall back to VARCHAR without truncating digits!
        nano = session.schema.get_column("nano_dt")
        assert nano is not None
        assert nano.duckdb_type == DuckDBType.VARCHAR
        assert nano.fallback_applied is True
        assert nano.null_count == 0

        # Naive TIMESTAMP stays naive; UTC TIMESTAMPTZ normalizes deterministically to UTC.
        ev_naive = grouped_aggregation(
            session,
            group_by=[],
            aggregations=[
                AggregationSpec(op=AggregationOp.MIN, column="naive_dt", alias="min_naive")
            ],
        )
        assert ev_naive.result.rows[0]["min_naive"] == "2025-01-01T08:30:00"

        ev_utc = grouped_aggregation(
            session,
            group_by=[],
            aggregations=[AggregationSpec(op=AggregationOp.MIN, column="utc_dt", alias="min_utc")],
        )
        assert ev_utc.result.rows[0]["min_utc"] == "2025-01-01T08:30:00+00:00"


def test_integer_boundaries_and_exact_large_integer_json_serialization() -> None:
    int64_min = str(-(2**63))
    int64_max = str(2**63 - 1)
    above_2_53_a = str(2**53 + 1)
    above_2_53_b = str(2**53 + 2)
    huge_min = str(-(2**127))
    huge_max = str(2**127 - 1)
    beyond_huge_a = str(2**127)
    beyond_huge_b = str(-(2**127) - 1)

    csv_text = (
        "safe_int,above_f64,int64_bounds,huge_bounds,beyond_huge\n"
        f"10,{above_2_53_a},{int64_min},{huge_min},{beyond_huge_a}\n"
        f"20,{above_2_53_b},{int64_max},{huge_max},{beyond_huge_b}\n"
    )

    with AnalyticalSession.from_csv(io.StringIO(csv_text)) as session:
        assert session.schema.get_column("safe_int").duckdb_type == DuckDBType.BIGINT  # type: ignore[union-attr]
        assert session.schema.get_column("above_f64").duckdb_type == DuckDBType.BIGINT  # type: ignore[union-attr]
        assert session.schema.get_column("int64_bounds").duckdb_type == DuckDBType.BIGINT  # type: ignore[union-attr]
        assert session.schema.get_column("huge_bounds").duckdb_type == DuckDBType.HUGEINT  # type: ignore[union-attr]

        beyond = session.schema.get_column("beyond_huge")
        assert beyond is not None
        assert beyond.duckdb_type == DuckDBType.VARCHAR
        assert beyond.fallback_applied is True
        assert beyond.fallback_reason is not None

        # Values > 2^53 serialize as exact decimal strings, never imprecise floats.
        ev = grouped_aggregation(
            session,
            group_by=["above_f64"],
            aggregations=[AggregationSpec(op=AggregationOp.COUNT)],
        )
        returned_vals = [row["above_f64"] for row in ev.result.rows]
        assert returned_vals == [above_2_53_a, above_2_53_b]
        assert ev.result.columns[0].json_representation == "exact_int_string"
        assert ev.precision_limitations

        # HUGEINT exact arithmetic: (-2^127) + (2^127 - 1) == -1.
        ev_huge = grouped_aggregation(
            session,
            group_by=[],
            aggregations=[
                AggregationSpec(op=AggregationOp.SUM, column="huge_bounds", alias="sum_huge"),
                AggregationSpec(op=AggregationOp.MAX, column="huge_bounds", alias="max_huge"),
            ],
        )
        assert ev_huge.result.rows[0]["sum_huge"] == -1
        assert ev_huge.result.rows[0]["max_huge"] == huge_max

        # Strict JSON serialization round-trip preserves exact string digits.
        raw_json = ev_huge.model_dump_json()
        parsed = json.loads(raw_json, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        assert parsed["result"]["rows"][0]["max_huge"] == huge_max


def test_default_and_custom_missing_value_policies_align_with_duckdb() -> None:
    csv_text = "region,val\nNA,10\nEU,\nAPAC,20\n"

    with AnalyticalSession.from_csv(io.StringIO(csv_text)) as default_sess:
        region = default_sess.schema.get_column("region")
        val = default_sess.schema.get_column("val")
        assert region is not None and region.null_count == 0
        assert val is not None and val.null_count == 1
        assert default_sess.schema.missing_value_policy.tokens == [""]

    custom_cfg = ProfilerConfig(missing_value_tokens=frozenset({"", "NA"}))
    with AnalyticalSession.from_csv(
        io.StringIO(csv_text), profiler_config=custom_cfg
    ) as custom_sess:
        region_c = custom_sess.schema.get_column("region")
        assert region_c is not None and region_c.null_count == 1
        assert custom_sess.schema.missing_value_policy.tokens == ["", "na"]


def test_case_insensitive_column_collision_rejected() -> None:
    csv_text = "Amount,amount\n10,20\n"
    with pytest.raises(DatasetRegistrationError) as exc_info:
        AnalyticalSession.from_csv(io.StringIO(csv_text))
    assert exc_info.value.code == "DATASET_REGISTRATION_ERROR"


def test_all_eight_hugeint_boundaries_and_mixed_negative_large_integers() -> None:
    expected_values = [
        str(-(2**127)),
        str(-(2**63) - 1),
        str(-(2**63)),
        str(-(2**53) - 1),
        str(2**53 + 1),
        str(2**63 - 1),
        str(2**63),
        str(2**127 - 1),
    ]
    csv_boundaries = "h\n" + "\n".join(expected_values) + "\n"
    with AnalyticalSession.from_csv(io.StringIO(csv_boundaries)) as session:
        col = session.schema.get_column("h")
        assert col is not None
        assert col.duckdb_type == DuckDBType.HUGEINT
        assert col.exceeds_float64_exact_int is True
        ev = grouped_aggregation(
            session,
            group_by=["h"],
            aggregations=[AggregationSpec(op=AggregationOp.COUNT)],
        )
        assert [row["h"] for row in ev.result.rows] == expected_values
        assert ev.result.columns[0].json_representation == "exact_int_string"

    # Mixed negative and unsigned-64-bit integer register as exact HUGEINT with exact SUM.
    mixed_csv = f"m\n-5\n{2**63}\n"
    with AnalyticalSession.from_csv(io.StringIO(mixed_csv)) as session:
        m_col = session.schema.get_column("m")
        assert m_col is not None
        assert m_col.duckdb_type == DuckDBType.HUGEINT
        assert m_col.exceeds_float64_exact_int is True
        ev_sum = grouped_aggregation(
            session,
            group_by=[],
            aggregations=[AggregationSpec(op=AggregationOp.SUM, column="m", alias="sum_m")],
        )
        assert ev_sum.result.rows[0]["sum_m"] == str((2**63) - 5)


def test_special_column_names_with_quotes_and_sql_text_safely_quoted() -> None:
    csv_text = '"user ""nick"" name","select; drop table dataset --"\nAlice,10\nBob,20\n'
    with AnalyticalSession.from_csv(io.StringIO(csv_text)) as session:
        ev = grouped_aggregation(
            session,
            group_by=['user "nick" name'],
            aggregations=[
                AggregationSpec(
                    op=AggregationOp.SUM,
                    column="select; drop table dataset --",
                    alias="total_val",
                )
            ],
        )
        assert ev.result.rows == [
            {'user "nick" name': "Alice", "total_val": 10},
            {'user "nick" name': "Bob", "total_val": 20},
        ]
