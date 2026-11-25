"""Controlled CSV validation and loading for the profiling engine.

Blank-record policy:
- Leading blank lines before the header row in a non-empty file raise MalformedCSVError.
- Trailing blank lines at EOF are ignored without adding synthetic rows.
- Embedded unquoted blank lines between data rows raise MalformedCSVError for both
  multi-column and single-column CSVs so row counts are never guessed. In a single-column
  CSV, an explicit missing cell must be represented as a quoted empty string (`""`) or
  whitespace cell rather than an unquoted blank line.
- Blank lines *inside* quoted multiline fields are preserved as part of the field value.

Text-stream encoding note:
- Binary paths and binary streams are strictly decoded using `config.allowed_encodings`.
- Pre-decoded text streams (`TextIO` / `io.StringIO`) have already been decoded by the
  caller, so byte-level encoding validation cannot be performed; their reported encoding
  explicitly indicates `pre-decoded` rather than asserting byte validation.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, TextIO

import pandas as pd

from datasense.profiling.config import ProfilerConfig
from datasense.profiling.exceptions import (
    ColumnLimitExceededError,
    EmptyDatasetError,
    FileSizeLimitExceededError,
    InvalidCSVError,
    MalformedCSVError,
    RowLimitExceededError,
    UnsupportedEncodingError,
)

CSVSource = str | Path | BinaryIO | TextIO
_CHUNK_SIZE = 64 * 1024
_PATH_SPLIT_RE = re.compile(r"[/\\]+")


@dataclass(slots=True)
class LoadedCSV:
    """Validated tabular data loaded from a CSV source."""

    dataframe: pd.DataFrame
    encoding: str
    source_name: str | None


def _sanitize_source_name(name: str | None) -> str | None:
    """Reduce any path-like source label to a safe basename without directory segments."""
    if name is None:
        return None
    cleaned = name.strip()
    if not cleaned:
        return None
    parts = [part for part in _PATH_SPLIT_RE.split(cleaned) if part]
    if not parts:
        return None
    basename = parts[-1]
    if basename in (".", ".."):
        return None
    return basename


def _has_unclosed_quote(text: str, *, delimiter: str = ",", quotechar: str = '"') -> bool:
    """Return True if RFC-4180 quote state remains open at end of input."""
    in_quotes = False
    at_field_start = True
    i = 0
    length = len(text)

    while i < length:
        ch = text[i]
        if in_quotes:
            if ch == quotechar:
                if i + 1 < length and text[i + 1] == quotechar:
                    i += 2
                    continue
                in_quotes = False
        else:
            if at_field_start and ch == quotechar:
                in_quotes = True
                at_field_start = False
            elif ch == delimiter or ch in ("\r", "\n"):
                at_field_start = True
            else:
                at_field_start = False
        i += 1

    return in_quotes


def _raise_size_limit_error(limit_bytes: int, *, file_size_bytes: int | None = None) -> None:
    details: dict[str, int] = {"max_file_size_bytes": limit_bytes}
    if file_size_bytes is not None:
        details["file_size_bytes"] = file_size_bytes
        message = (
            f"CSV file size ({file_size_bytes} bytes) exceeds the maximum allowed size of "
            f"{limit_bytes} bytes."
        )
    else:
        message = f"CSV input exceeds the maximum allowed size of {limit_bytes} bytes."
    raise FileSizeLimitExceededError(message, details=details)


def _read_bounded_bytes(
    stream: BinaryIO,
    max_bytes: int,
    *,
    reported_limit: int | None = None,
) -> bytes:
    """Read at most max_bytes + 1 bytes from a binary stream."""
    limit_to_report = reported_limit if reported_limit is not None else max_bytes
    chunks: list[bytes] = []
    total = 0

    while True:
        remaining = (max_bytes + 1) - total
        chunk = stream.read(min(_CHUNK_SIZE, remaining))
        if not chunk:
            break
        if not isinstance(chunk, (bytes, bytearray)):
            raise InvalidCSVError("Binary CSV stream returned non-bytes content.")
        chunk_bytes = bytes(chunk)
        chunks.append(chunk_bytes)
        total += len(chunk_bytes)
        if total > max_bytes:
            _raise_size_limit_error(limit_to_report)

    return b"".join(chunks)


def _read_bounded_text(
    stream: TextIO,
    max_bytes: int,
    *,
    reported_limit: int | None = None,
) -> str:
    """Read text incrementally while enforcing a UTF-8 byte-size ceiling."""
    limit_to_report = reported_limit if reported_limit is not None else max_bytes
    chunks: list[str] = []
    total_bytes = 0

    while True:
        remaining = (max_bytes + 1) - total_bytes
        read_chars = min(_CHUNK_SIZE, max(1, remaining))
        try:
            chunk = stream.read(read_chars)
        except UnicodeDecodeError as exc:
            raise UnsupportedEncodingError(
                "Unable to decode text stream using its configured encoding."
            ) from exc

        if not chunk:
            break
        if not isinstance(chunk, str):
            raise InvalidCSVError("Text CSV stream returned non-string content.")

        total_bytes += len(chunk.encode("utf-8"))
        if total_bytes > max_bytes:
            _raise_size_limit_error(limit_to_report)
        chunks.append(chunk)

    return "".join(chunks)


def _decode_bytes(raw_bytes: bytes, allowed_encodings: tuple[str, ...]) -> tuple[str, str]:
    """Decode raw bytes strictly using configured allowed encodings."""
    has_utf8_bom = raw_bytes.startswith(b"\xef\xbb\xbf")

    for encoding in allowed_encodings:
        try:
            decoded = raw_bytes.decode(encoding, errors="strict")
        except LookupError as exc:
            raise UnsupportedEncodingError(
                f"Configured encoding '{encoding}' is not recognized.",
                details={"encoding": encoding},
            ) from exc
        except UnicodeDecodeError:
            continue

        reported_encoding = (
            "utf-8" if encoding.lower() == "utf-8-sig" and not has_utf8_bom else encoding
        )
        return decoded, reported_encoding

    raise UnsupportedEncodingError(
        "Unable to decode CSV input using any allowed encoding.",
        details={"allowed_encodings": list(allowed_encodings)},
    )


def _format_predecoded_encoding(source: object, *, had_bom: bool) -> str:
    """Describe encoding metadata honestly for pre-decoded text streams."""
    declared = getattr(source, "encoding", None)
    if isinstance(declared, str) and declared.strip():
        label = declared.strip()
        return f"pre-decoded ({label}, bom)" if had_bom else f"pre-decoded ({label})"
    return "pre-decoded (bom)" if had_bom else "pre-decoded"


def _read_source(
    source: CSVSource,
    config: ProfilerConfig,
    source_name: str | None = None,
) -> tuple[str, str, str | None]:
    """Read and decode a path or file-like CSV source with size limits enforced."""
    max_limit = config.max_file_size_bytes

    if isinstance(source, (str, Path)):
        path = Path(source)
        safe_name = _sanitize_source_name(source_name) or _sanitize_source_name(path.name)

        if not path.exists():
            raise InvalidCSVError("CSV file does not exist.")
        if not path.is_file():
            raise InvalidCSVError("Provided CSV path is not a regular file.")
        if config.require_csv_extension and path.suffix.lower() != ".csv":
            raise InvalidCSVError(
                "Unsupported file extension; only .csv files are accepted.",
                details={"extension": path.suffix.lower()},
            )

        try:
            file_size = path.stat().st_size
        except OSError as exc:
            raise InvalidCSVError("Unable to inspect CSV file metadata.") from exc

        if file_size == 0:
            raise EmptyDatasetError("CSV file is empty.")
        if file_size > max_limit:
            _raise_size_limit_error(max_limit, file_size_bytes=file_size)

        try:
            with path.open("rb") as handle:
                raw_bytes = _read_bounded_bytes(handle, max_limit, reported_limit=max_limit)
        except OSError as exc:
            raise InvalidCSVError("Unable to read CSV file.") from exc

        if not raw_bytes:
            raise EmptyDatasetError("CSV file is empty.")

        text, encoding = _decode_bytes(raw_bytes, config.allowed_encodings)
        return text, encoding, safe_name

    if not hasattr(source, "read"):
        raise InvalidCSVError("CSV source must be a file path or a readable file-like object.")
    if getattr(source, "closed", False):
        raise InvalidCSVError("Provided CSV file-like object is closed.")

    inferred_name = _sanitize_source_name(source_name)
    if inferred_name is None:
        raw_name = getattr(source, "name", None)
        if isinstance(raw_name, str) and raw_name:
            inferred_name = _sanitize_source_name(raw_name)

    if isinstance(source, io.TextIOBase):
        text = _read_bounded_text(source, max_limit, reported_limit=max_limit)
        if not text:
            raise EmptyDatasetError("CSV input is empty.")
        had_bom = text.startswith("\ufeff")
        if had_bom:
            text = text.removeprefix("\ufeff")
        return text, _format_predecoded_encoding(source, had_bom=had_bom), inferred_name

    # Handle generic binary streams (including BytesIO and uploaded spooled streams)
    # as well as duck-typed file-like objects.
    peek_size = min(_CHUNK_SIZE, max_limit + 1)
    try:
        peek_chunk = source.read(peek_size)
    except UnicodeDecodeError as exc:
        raise UnsupportedEncodingError(
            "Unable to decode CSV stream using its configured encoding."
        ) from exc
    except OSError as exc:
        raise InvalidCSVError("Unable to read from CSV file-like object.") from exc

    if not peek_chunk:
        raise EmptyDatasetError("CSV input is empty.")

    if isinstance(peek_chunk, (bytes, bytearray)):
        first_bytes = bytes(peek_chunk)
        if len(first_bytes) > max_limit:
            _raise_size_limit_error(max_limit)
        remaining = _read_bounded_bytes(
            source,
            max_limit - len(first_bytes),
            reported_limit=max_limit,
        )
        raw_bytes = first_bytes + remaining
        text, encoding = _decode_bytes(raw_bytes, config.allowed_encodings)
        return text, encoding, inferred_name

    if isinstance(peek_chunk, str):
        first_size = len(peek_chunk.encode("utf-8"))
        if first_size > max_limit:
            _raise_size_limit_error(max_limit)
        rest = _read_bounded_text(
            source,
            max_limit - first_size,
            reported_limit=max_limit,
        )
        text = peek_chunk + rest
        had_bom = text.startswith("\ufeff")
        if had_bom:
            text = text.removeprefix("\ufeff")
        return text, _format_predecoded_encoding(source, had_bom=had_bom), inferred_name

    raise InvalidCSVError("CSV file-like object returned an unsupported data type.")


def _validate_headers(headers: list[str], config: ProfilerConfig) -> None:
    """Validate header row cardinality, non-emptiness, and uniqueness."""
    if not headers:
        raise MalformedCSVError("Malformed CSV: unexpected blank line before header row.")

    if len(headers) > config.max_columns:
        raise ColumnLimitExceededError(
            f"CSV column count ({len(headers)}) exceeds the maximum allowed limit of "
            f"{config.max_columns}.",
            details={"column_count": len(headers), "max_columns": config.max_columns},
        )

    blank_indices = [idx for idx, name in enumerate(headers) if name.strip() == ""]
    if blank_indices:
        raise MalformedCSVError(
            "CSV header contains one or more empty column names.",
            details={"empty_header_positions": blank_indices},
        )

    seen: set[str] = set()
    duplicates: list[str] = []
    for name in headers:
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)

    if duplicates:
        raise MalformedCSVError(
            "CSV header contains duplicate column names.",
            details={"duplicate_column_count": len(duplicates)},
        )


def _normalize_missing_values(df: pd.DataFrame, config: ProfilerConfig) -> pd.DataFrame:
    """Normalize configured missing-value tokens to pd.NA on string columns.

    Matching strips surrounding whitespace and compares case-insensitively against
    `config.missing_value_tokens`. Non-missing values keep their exact original text.
    """
    tokens = config.missing_value_tokens
    if not tokens:
        return df

    for column in df.columns:
        series = df[column]
        normalized = series.str.strip().str.lower()
        missing_mask = series.isna() | normalized.isin(tokens)
        if bool(missing_mask.any()):
            df[column] = series.mask(missing_mask, pd.NA)
    return df


def load_csv(
    source: CSVSource,
    config: ProfilerConfig | None = None,
    *,
    source_name: str | None = None,
) -> LoadedCSV:
    """Validate and load a CSV path or stream into a string-typed Pandas DataFrame.

    CSV cells and headers are treated strictly as untrusted text and are never executed
    or coerced into numeric/date types during loading.
    """
    cfg = config or ProfilerConfig()
    text, encoding, resolved_name = _read_source(source, cfg, source_name=source_name)

    if "\x00" in text:
        raise InvalidCSVError(
            "CSV input contains null characters and does not appear to be valid text CSV."
        )

    if text.strip() == "":
        raise EmptyDatasetError("CSV input contains only whitespace.")

    if _has_unclosed_quote(text):
        raise MalformedCSVError("Malformed CSV: unclosed quoted field detected.")

    stream = io.StringIO(text, newline="")
    reader = csv.reader(stream, delimiter=",", quotechar='"', strict=True)

    try:
        headers = next(reader, None)
    except csv.Error as exc:
        raise MalformedCSVError(
            f"Malformed CSV header at line {reader.line_num}.",
            details={"line_number": reader.line_num},
        ) from exc

    if headers is None:
        raise EmptyDatasetError("CSV input contains no header row.")

    _validate_headers(headers, cfg)
    expected_columns = len(headers)

    rows: list[list[str]] = []
    pending_blank_line: int | None = None

    while True:
        try:
            row = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            raise MalformedCSVError(
                f"Malformed CSV syntax at line {reader.line_num}.",
                details={"line_number": reader.line_num},
            ) from exc

        if not row:
            if pending_blank_line is None:
                pending_blank_line = reader.line_num
            continue

        if pending_blank_line is not None:
            raise MalformedCSVError(
                f"Malformed CSV: unexpected blank line at line {pending_blank_line}.",
                details={"line_number": pending_blank_line},
            )

        if len(row) != expected_columns:
            raise MalformedCSVError(
                f"Malformed CSV at line {reader.line_num}: expected {expected_columns} "
                f"columns, found {len(row)}.",
                details={
                    "line_number": reader.line_num,
                    "expected_columns": expected_columns,
                    "found_columns": len(row),
                },
            )

        if len(rows) + 1 > cfg.max_rows:
            raise RowLimitExceededError(
                f"CSV row count exceeds the maximum allowed limit of {cfg.max_rows}.",
                details={"max_rows": cfg.max_rows},
            )

        rows.append(row)

    del text
    stream.close()

    if not rows and not cfg.allow_header_only:
        raise EmptyDatasetError("CSV dataset contains headers but no data rows.")

    if rows:
        df = pd.DataFrame(rows, columns=headers, dtype="string")
    else:
        df = pd.DataFrame({col: pd.Series(dtype="string") for col in headers})

    del rows
    df = _normalize_missing_values(df, cfg)

    return LoadedCSV(dataframe=df, encoding=encoding, source_name=resolved_name)
