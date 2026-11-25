"""Tests for CSV validation, limits, encodings, blank-record policy, and malformed inputs."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from datasense.profiling import (
    ColumnLimitExceededError,
    EmptyDatasetError,
    FileSizeLimitExceededError,
    InvalidCSVError,
    MalformedCSVError,
    ProfilerConfig,
    RowLimitExceededError,
    UnsupportedEncodingError,
    load_csv,
    profile_csv,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


class _DuckTextStream:
    """Minimal non-TextIOBase text stream to test the generic duck-typed text path."""

    def __init__(self, text: str) -> None:
        self._buf = io.StringIO(text)
        self.closed = False

    def read(self, size: int = -1) -> str:
        return self._buf.read(size)


def test_load_csv_from_path() -> None:
    loaded = load_csv(FIXTURES_DIR / "sales_sample.csv")
    assert loaded.source_name == "sales_sample.csv"
    assert loaded.encoding == "utf-8"
    assert len(loaded.dataframe) == 6
    assert list(loaded.dataframe.columns) == [
        "order_id",
        "postal_code",
        "transaction_date",
        "region",
        "quantity",
        "unit_price",
        "is_returned",
    ]


def test_load_csv_from_bytes_and_string_io() -> None:
    csv_text = "a,b\n1,2\n3,4\n"

    from_bytes = load_csv(io.BytesIO(csv_text.encode("utf-8")), source_name="in_memory.csv")
    assert from_bytes.source_name == "in_memory.csv"
    assert from_bytes.encoding == "utf-8"
    assert len(from_bytes.dataframe) == 2

    from_text = load_csv(io.StringIO(csv_text))
    assert from_text.encoding == "pre-decoded"
    assert len(from_text.dataframe) == 2


def test_source_name_sanitization_strips_directory_paths() -> None:
    csv_bytes = b"a,b\n1,2\n"

    win_loaded = load_csv(io.BytesIO(csv_bytes), source_name=r"C:\Users\secret\data.csv")
    assert win_loaded.source_name == "data.csv"

    posix_loaded = load_csv(io.BytesIO(csv_bytes), source_name="/var/private/uploads/report.csv")
    assert posix_loaded.source_name == "report.csv"

    traversal_loaded = load_csv(io.BytesIO(csv_bytes), source_name="../../sensitive.csv")
    assert traversal_loaded.source_name == "sensitive.csv"

    path_override = load_csv(
        FIXTURES_DIR / "sales_sample.csv", source_name=r"D:\hidden\custom_name.csv"
    )
    assert path_override.source_name == "custom_name.csv"


def test_load_csv_with_utf8_bom() -> None:
    raw = "col_a,col_b\n1,2\n".encode("utf-8-sig")
    loaded = load_csv(io.BytesIO(raw))
    assert loaded.encoding == "utf-8-sig"
    assert list(loaded.dataframe.columns) == ["col_a", "col_b"]


def test_quoted_commas_multiline_embedded_blanks_and_escaped_quotes() -> None:
    csv_text = 'id,note\n1,"hello, world"\n2,"line1\nline2"\n3,"line1\n\nline2"\n4,"say ""hi"""\n'
    loaded = load_csv(io.StringIO(csv_text))
    assert len(loaded.dataframe) == 4
    assert loaded.dataframe.iloc[0, 1] == "hello, world"
    assert loaded.dataframe.iloc[1, 1] == "line1\nline2"
    assert loaded.dataframe.iloc[2, 1] == "line1\n\nline2"
    assert loaded.dataframe.iloc[3, 1] == 'say "hi"'


def test_blank_record_policy_leading_trailing_and_single_column() -> None:
    # Trailing blank lines at EOF are ignored without fabricating rows.
    trailing = load_csv(io.StringIO("a,b\n1,2\n\n\n"))
    assert len(trailing.dataframe) == 1

    # Leading blank line before header is rejected as malformed (not EmptyDatasetError).
    with pytest.raises(MalformedCSVError) as exc_info:
        load_csv(io.StringIO("\na,b\n1,2\n"))
    assert exc_info.value.code == "MALFORMED_CSV"

    # Single-column CSV: explicit quoted empty string or whitespace represents a missing cell.
    one_col_quoted = load_csv(io.StringIO('score\n10\n""\n \n20\n""\n'))
    assert len(one_col_quoted.dataframe) == 5
    assert int(one_col_quoted.dataframe["score"].isna().sum()) == 3

    # Single-column CSV: ambiguous unquoted embedded blank line is explicitly rejected.
    with pytest.raises(MalformedCSVError) as one_col_exc:
        load_csv(io.StringIO("score\n10\n\n20\n"))
    assert one_col_exc.value.code == "MALFORMED_CSV"


def test_empty_file_raises_empty_dataset_error() -> None:
    with pytest.raises(EmptyDatasetError) as exc_info:
        profile_csv(FIXTURES_DIR / "empty.csv")
    assert exc_info.value.code == "EMPTY_DATASET"


def test_whitespace_only_input_raises_empty_dataset_error() -> None:
    with pytest.raises(EmptyDatasetError):
        load_csv(io.BytesIO(b"   \r\n  \n"))


def test_header_only_file_allowed_by_default() -> None:
    profile = profile_csv(FIXTURES_DIR / "header_only.csv")
    assert profile.row_count == 0
    assert profile.column_count == 3
    assert profile.empty_column_count == 3
    assert profile.total_missing_percentage == 0.0
    warning_codes = {w.code for w in profile.warnings}
    assert "NO_DATA_ROWS" in warning_codes
    assert "EMPTY_COLUMN" in warning_codes
    empty_warnings = [w for w in profile.warnings if w.code == "EMPTY_COLUMN"]
    assert all(w.metric_value == 0 for w in empty_warnings)


def test_header_only_file_rejected_when_disallowed() -> None:
    config = ProfilerConfig(allow_header_only=False)
    with pytest.raises(EmptyDatasetError):
        profile_csv(FIXTURES_DIR / "header_only.csv", config=config)


def test_invalid_source_conditions(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(InvalidCSVError) as exc_info:
        load_csv(missing)
    # Ensure raw absolute paths are not leaked in error messages.
    assert str(tmp_path) not in exc_info.value.message

    with pytest.raises(InvalidCSVError):
        load_csv(tmp_path)

    txt_file = tmp_path / "not_a_csv.txt"
    txt_file.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(InvalidCSVError):
        load_csv(txt_file)

    closed = io.BytesIO(b"a,b\n1,2\n")
    closed.close()
    with pytest.raises(InvalidCSVError):
        load_csv(closed)

    with pytest.raises(InvalidCSVError):
        load_csv(12345)  # type: ignore[arg-type]


def test_null_bytes_in_utf8_input_rejected() -> None:
    with pytest.raises(InvalidCSVError):
        load_csv(io.BytesIO(b"a,b\n1,\x002\n"))


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b"col\n\xff\xfe\xfd\n",
        "col,val\ncafé,1\n".encode("latin-1"),
        "col,val\n1,2\n".encode("utf-16"),
    ],
)
def test_unsupported_encodings_raise_error(raw_bytes: bytes) -> None:
    with pytest.raises(UnsupportedEncodingError) as exc_info:
        load_csv(io.BytesIO(raw_bytes))
    assert exc_info.value.code == "UNSUPPORTED_ENCODING"


def test_oversized_file_path_and_streams_below_and_above_chunk_size(tmp_path: Path) -> None:
    # Below 64 KiB internal chunk size
    small_limit = 50
    small_cfg = ProfilerConfig(max_file_size_bytes=small_limit)
    payload_small = "a,b\n" + ("12345,67890\n" * 20)

    csv_path = tmp_path / "large.csv"
    csv_path.write_text(payload_small, encoding="utf-8")

    with pytest.raises(FileSizeLimitExceededError) as path_exc:
        load_csv(csv_path, config=small_cfg)
    assert path_exc.value.code == "FILE_TOO_LARGE"
    assert path_exc.value.details["max_file_size_bytes"] == small_limit

    for stream_small in (
        io.BytesIO(payload_small.encode("utf-8")),
        io.StringIO(payload_small),
        _DuckTextStream(payload_small),
    ):
        with pytest.raises(FileSizeLimitExceededError) as exc_small:
            load_csv(stream_small, config=small_cfg)
        assert exc_small.value.details["max_file_size_bytes"] == small_limit
        assert str(small_limit) in exc_small.value.message

    # Regression: above 64 KiB internal chunk size must still report original limit (not remainder)
    large_limit = 70_000
    large_cfg = ProfilerConfig(max_file_size_bytes=large_limit)
    payload_large = "a,b\n" + ("1234567890,1234567890\n" * 4000)

    for stream_large in (
        io.BytesIO(payload_large.encode("utf-8")),
        io.StringIO(payload_large),
        _DuckTextStream(payload_large),
    ):
        with pytest.raises(FileSizeLimitExceededError) as exc_large:
            load_csv(stream_large, config=large_cfg)
        assert exc_large.value.details["max_file_size_bytes"] == large_limit
        assert str(large_limit) in exc_large.value.message


def test_row_limit_exceeded() -> None:
    csv_data = "a,b\n1,2\n3,4\n5,6\n"
    config = ProfilerConfig(max_rows=2)
    with pytest.raises(RowLimitExceededError) as exc_info:
        load_csv(io.StringIO(csv_data), config=config)
    assert exc_info.value.code == "ROW_LIMIT_EXCEEDED"


def test_column_limit_exceeded() -> None:
    csv_data = "c1,c2,c3,c4\n1,2,3,4\n"
    config = ProfilerConfig(max_columns=3)
    with pytest.raises(ColumnLimitExceededError) as exc_info:
        load_csv(io.StringIO(csv_data), config=config)
    assert exc_info.value.code == "COLUMN_LIMIT_EXCEEDED"


def test_malformed_ragged_short_row_fixture() -> None:
    with pytest.raises(MalformedCSVError) as exc_info:
        profile_csv(FIXTURES_DIR / "malformed_ragged.csv")
    assert exc_info.value.code == "MALFORMED_CSV"
    assert exc_info.value.details["expected_columns"] == 3
    assert exc_info.value.details["found_columns"] == 2


@pytest.mark.parametrize(
    "bad_csv",
    [
        "a,b\n1,2,3\n",  # Extra column
        'a,b\n1,"unclosed quote\n2,3\n',  # Unclosed quote at EOF
        'a,b\n1,"bad"quote,3\n',  # Broken quoting
        "a,a\n1,2\n",  # Duplicate header
        "a,,c\n1,2,3\n",  # Blank header
        "a,b\n1,2\n\n3,4\n",  # Embedded blank line
    ],
)
def test_malformed_csv_variants_rejected(bad_csv: str) -> None:
    with pytest.raises(MalformedCSVError) as exc_info:
        load_csv(io.StringIO(bad_csv))
    assert exc_info.value.code == "MALFORMED_CSV"
