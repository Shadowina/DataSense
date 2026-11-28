"""Comprehensive positive, negative, adversarial, and precision SQL validation tests (Phase 2.2)."""

from __future__ import annotations

import io

import pytest

from datasense.analytics import AnalyticalSession, DatasetSchema
from datasense.validation import (
    SQL_DIALECT,
    SQL_POLICY_VERSION,
    SQLValidationConfig,
    SQLValidationError,
    SQLValidationErrorCode,
    validate_sql,
)
from datasense.validation.policy import ALLOWED_AST_NODE_TYPES, ALLOWED_NODE_ARG_KEYS


def _build_rich_schema() -> DatasetSchema:
    csv_text = (
        "order_id,region,amount,quantity,big_int,is_active,"
        'order_date,created_at,event_tz,"weird ""col"""\n'
        "ORD-001,North,100.5,2,9007199254740993,true,"
        "2024-01-15,2024-01-15T10:30:00,2024-01-15T10:30:00Z,x\n"
        "ORD-002,South,200.0,4,9007199254740995,false,"
        "2024-02-20,2024-02-20T14:45:00,2024-02-20T14:45:00Z,y\n"
        "ORD-003,North,,3,10,true,"
        "2024-03-10,2024-03-10T08:00:00,2024-03-10T08:00:00Z,z\n"
        "ORD-004,East,50.25,1,-9007199254740993,true,"
        "2024-03-12,2024-03-12T12:00:00,2024-03-12T12:00:00Z,w\n"
    )
    with AnalyticalSession.from_csv(io.StringIO(csv_text)) as session:
        return session.schema


@pytest.fixture(scope="module")
def rich_schema() -> DatasetSchema:
    return _build_rich_schema()


# ---------------------------------------------------------------------------
# Positive validation tests
# ---------------------------------------------------------------------------


def test_validate_simple_select_and_canonical_quoting(rich_schema: DatasetSchema) -> None:
    validated = validate_sql("SELECT region, amount FROM dataset;", rich_schema)
    assert validated.dialect == SQL_DIALECT
    assert validated.policy_version == SQL_POLICY_VERSION
    assert validated.table_name == "dataset"
    assert validated.referenced_columns == ["region", "amount"]
    assert validated.output_columns == ["region", "amount"]
    assert validated.explicit_limit is None
    assert validated.approved_sql == 'SELECT "region", "amount" FROM "dataset"'
    assert validated.validation_metadata.referenced_tables == ["dataset"]
    assert validated.validation_metadata.referenced_columns == ["region", "amount"]


def test_validate_case_insensitive_identifiers_and_quoted_unusual_column(
    rich_schema: DatasetSchema,
) -> None:
    sql = 'SELECT REGION AS reg, "weird ""col""" AS special_col FROM DATASET'
    validated = validate_sql(sql, rich_schema)
    assert validated.referenced_columns == ["region", 'weird "col"']
    assert validated.output_columns == ["reg", "special_col"]
    assert '"region" AS "reg"' in validated.approved_sql
    assert '"weird ""col""" AS "special_col"' in validated.approved_sql
    assert 'FROM "dataset"' in validated.approved_sql


def test_validate_select_star_and_table_alias_expansion(rich_schema: DatasetSchema) -> None:
    v1 = validate_sql("SELECT * FROM dataset LIMIT 5", rich_schema)
    assert v1.explicit_limit == 5
    assert v1.effective_max_rows == 5
    assert len(v1.output_columns) == rich_schema.column_count
    assert "*" not in v1.approved_sql

    v2 = validate_sql("SELECT d.* FROM dataset AS d LIMIT 5", rich_schema)
    assert v2.output_columns == [c.name for c in rich_schema.columns]
    assert '"d"."region"' in v2.approved_sql
    assert "*" not in v2.approved_sql


def test_validate_filters_nulls_group_having_order_and_functions(
    rich_schema: DatasetSchema,
) -> None:
    sql = """
    SELECT
        LOWER(TRIM(d.region)) AS norm_region,
        COUNT(*) AS row_cnt,
        COUNT(DISTINCT d.order_id) AS unique_orders,
        SUM(d.amount) AS total_amount,
        AVG(d.amount) AS avg_amount,
        MEDIAN(d.quantity) AS med_qty,
        STDDEV(d.amount) AS std_amount,
        STDDEV_SAMP(d.amount) AS std_samp_amount,
        MIN(d.big_int) AS min_big,
        MAX(d.big_int) AS max_big,
        SUM(d.big_int) AS sum_big,
        ROUND(AVG(d.amount), 2) AS rounded_avg
    FROM dataset AS d
    WHERE d.amount IS NOT NULL
      AND d.region IN ('North', 'South')
      AND d.quantity BETWEEN 1 AND 10
      AND d.order_id LIKE 'ORD-%'
      AND d.region ILIKE '%th'
      AND d.is_active = TRUE
      AND d.order_date >= '2024-01-01'
      AND d.created_at < '2025-01-01T00:00:00'
      AND d.event_tz >= '2024-01-01T00:00:00Z'
      AND NOT (d.quantity = 999)
    GROUP BY LOWER(TRIM(d.region))
    HAVING COUNT(*) >= 1 AND SUM(d.amount) > 0
    ORDER BY total_amount DESC NULLS LAST, norm_region ASC
    LIMIT 20
    """
    validated = validate_sql(sql, rich_schema)
    assert validated.explicit_limit == 20
    assert validated.effective_max_rows == 20
    assert "total_amount" in validated.output_columns


def test_validate_case_if_coalesce_nullif_and_temporal_functions(
    rich_schema: DatasetSchema,
) -> None:
    sql = """
    SELECT
        EXTRACT(YEAR FROM order_date) AS yr,
        EXTRACT(HOUR FROM created_at) AS hr,
        DATE_TRUNC('month', order_date) AS ord_month,
        DATE_TRUNC('hour', created_at) AS created_hour,
        COALESCE(amount, 0.0) AS safe_amount,
        NULLIF(quantity, 0) AS nonzero_qty,
        CASE WHEN amount > 100 THEN 'high' ELSE 'low' END AS tier,
        CASE region WHEN 'North' THEN 1 WHEN 'South' THEN 2 ELSE 0 END AS reg_code,
        IF(is_active, ABS(quantity), 0) AS active_qty,
        FLOOR(amount) AS fl_amt,
        CEIL(amount) AS cl_amt,
        LENGTH(region) AS reg_len,
        UPPER(region) AS reg_upper
    FROM dataset
    """
    validated = validate_sql(sql, rich_schema)
    assert len(validated.output_columns) == 13


def test_validate_select_distinct_and_from_first_canonicalization(
    rich_schema: DatasetSchema,
) -> None:
    v1 = validate_sql("SELECT DISTINCT region FROM dataset ORDER BY region", rich_schema)
    assert v1.approved_sql == 'SELECT DISTINCT "region" FROM "dataset" ORDER BY "region"'

    # DuckDB FROM-first syntax parses to a standard SELECT and canonicalizes cleanly.
    v2 = validate_sql("FROM dataset SELECT region", rich_schema)
    assert v2.approved_sql == 'SELECT "region" FROM "dataset"'


# ---------------------------------------------------------------------------
# Negative & adversarial tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sql", "expected_code"),
    [
        ("", SQLValidationErrorCode.EMPTY_SQL),
        ("   \n\t  ", SQLValidationErrorCode.EMPTY_SQL),
        ("SELECT region FROM dataset\x00", SQLValidationErrorCode.SQL_PARSE_ERROR),
        ("SELECT FROM WHERE", SQLValidationErrorCode.SQL_PARSE_ERROR),
        (
            "SELECT region FROM dataset; SELECT amount FROM dataset",
            SQLValidationErrorCode.MULTIPLE_STATEMENTS,
        ),
        (
            "SELECT region FROM dataset; DROP TABLE dataset",
            SQLValidationErrorCode.MULTIPLE_STATEMENTS,
        ),
        ("; SELECT region FROM dataset", SQLValidationErrorCode.MULTIPLE_STATEMENTS),
        ("DROP TABLE dataset", SQLValidationErrorCode.UNSUPPORTED_STATEMENT),
        ("DELETE FROM dataset", SQLValidationErrorCode.UNSUPPORTED_STATEMENT),
        ("UPDATE dataset SET amount = 0", SQLValidationErrorCode.UNSUPPORTED_STATEMENT),
        ("INSERT INTO dataset VALUES (1)", SQLValidationErrorCode.UNSUPPORTED_STATEMENT),
        ("CREATE TABLE evil (x INT)", SQLValidationErrorCode.UNSUPPORTED_STATEMENT),
        ("ALTER TABLE dataset ADD COLUMN z INT", SQLValidationErrorCode.UNSUPPORTED_STATEMENT),
        ("TRUNCATE TABLE dataset", SQLValidationErrorCode.UNSUPPORTED_STATEMENT),
        ("BEGIN TRANSACTION", SQLValidationErrorCode.UNSUPPORTED_STATEMENT),
        ("COMMIT", SQLValidationErrorCode.UNSUPPORTED_STATEMENT),
        ("SET enable_external_access = true", SQLValidationErrorCode.UNSUPPORTED_STATEMENT),
        ("PRAGMA database_list", SQLValidationErrorCode.UNSUPPORTED_STATEMENT),
        ("CALL pragma_database_list()", SQLValidationErrorCode.UNSUPPORTED_STATEMENT),
        ("COPY dataset TO 'out.csv'", SQLValidationErrorCode.UNSUPPORTED_STATEMENT),
        ("ATTACH 'other.duckdb' AS ext", SQLValidationErrorCode.UNSUPPORTED_STATEMENT),
        ("DETACH ext", SQLValidationErrorCode.UNSUPPORTED_STATEMENT),
        ("INSTALL httpfs", SQLValidationErrorCode.UNSUPPORTED_STATEMENT),
        ("LOAD httpfs", SQLValidationErrorCode.UNSUPPORTED_STATEMENT),
        (
            "SELECT region FROM dataset UNION SELECT region FROM dataset",
            SQLValidationErrorCode.UNSUPPORTED_STATEMENT,
        ),
    ],
)
def test_rejects_empty_malformed_multi_and_non_select_statements(
    rich_schema: DatasetSchema,
    sql: str,
    expected_code: SQLValidationErrorCode,
) -> None:
    with pytest.raises(SQLValidationError) as exc_info:
        validate_sql(sql, rich_schema)
    assert exc_info.value.error_code == expected_code


@pytest.mark.parametrize(
    ("sql", "expected_codes"),
    [
        ("SELECT 1", {SQLValidationErrorCode.UNAUTHORIZED_TABLE}),
        ("SELECT * FROM other_table", {SQLValidationErrorCode.UNAUTHORIZED_TABLE}),
        ("SELECT region FROM main.dataset", {SQLValidationErrorCode.UNAUTHORIZED_TABLE}),
        ("SELECT region FROM memory.main.dataset", {SQLValidationErrorCode.UNAUTHORIZED_TABLE}),
        ("SELECT * FROM information_schema.tables", {SQLValidationErrorCode.UNAUTHORIZED_TABLE}),
        ("SELECT * FROM pg_catalog.pg_tables", {SQLValidationErrorCode.UNAUTHORIZED_TABLE}),
        ("SELECT * FROM sqlite_master", {SQLValidationErrorCode.UNAUTHORIZED_TABLE}),
        ("SELECT * FROM 'synthetic.csv'", {SQLValidationErrorCode.UNAUTHORIZED_TABLE}),
        (
            "SELECT * FROM read_csv('synthetic.csv')",
            {
                SQLValidationErrorCode.UNSUPPORTED_FUNCTION,
                SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
            },
        ),
        (
            "SELECT * FROM read_parquet('synthetic.parquet')",
            {
                SQLValidationErrorCode.UNSUPPORTED_FUNCTION,
                SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
            },
        ),
        (
            "SELECT * FROM duckdb_tables()",
            {
                SQLValidationErrorCode.UNSUPPORTED_FUNCTION,
                SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
            },
        ),
        (
            "SELECT * FROM range(10)",
            {
                SQLValidationErrorCode.UNSUPPORTED_FUNCTION,
                SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
            },
        ),
        (
            "SELECT * FROM glob('*')",
            {
                SQLValidationErrorCode.UNSUPPORTED_FUNCTION,
                SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
            },
        ),
        ("SELECT nonexistent FROM dataset", {SQLValidationErrorCode.UNAUTHORIZED_COLUMN}),
        ("SELECT other.region FROM dataset", {SQLValidationErrorCode.UNAUTHORIZED_TABLE}),
        ("SELECT dataset.region FROM dataset AS d", {SQLValidationErrorCode.UNAUTHORIZED_TABLE}),
        ("SELECT d.nonexistent FROM dataset AS d", {SQLValidationErrorCode.UNAUTHORIZED_COLUMN}),
        ("SELECT main.dataset.region FROM dataset", {SQLValidationErrorCode.UNAUTHORIZED_TABLE}),
    ],
)
def test_rejects_unauthorized_tables_files_catalogs_and_columns(
    rich_schema: DatasetSchema,
    sql: str,
    expected_codes: set[SQLValidationErrorCode],
) -> None:
    with pytest.raises(SQLValidationError) as exc_info:
        validate_sql(sql, rich_schema)
    assert exc_info.value.error_code in expected_codes


@pytest.mark.parametrize(
    "sql",
    [
        "WITH c AS (SELECT region FROM dataset) SELECT region FROM c",
        "SELECT region FROM (SELECT region FROM dataset) AS sub",
        "SELECT region FROM dataset WHERE region IN (SELECT region FROM dataset)",
        "SELECT (SELECT COUNT(*) FROM dataset) AS c FROM dataset",
        "SELECT a.region FROM dataset AS a JOIN dataset AS b ON a.region = b.region",
        "SELECT a.region FROM dataset AS a CROSS JOIN dataset AS b",
        "SELECT region, SUM(amount) OVER (PARTITION BY region) AS s FROM dataset",
        "SELECT CAST(amount AS VARCHAR) FROM dataset",
        "SELECT amount::VARCHAR FROM dataset",
        "SELECT TRY_CAST(region AS DOUBLE) FROM dataset",
        "SELECT RANDOM() FROM dataset",
        "SELECT CURRENT_TIMESTAMP FROM dataset",
        "SELECT NOW() FROM dataset",
        "SELECT UUID() FROM dataset",
        "SELECT VERSION() FROM dataset",
        "SELECT current_setting('memory_limit') FROM dataset",
        "SELECT * EXCLUDE (region) FROM dataset",
        "SELECT DISTINCT ON (region) region, amount FROM dataset",
        "SELECT SUM(DISTINCT quantity) FROM dataset",
        "SELECT COUNT(DISTINCT region, order_id) FROM dataset",
        "SELECT AVG(amount) FILTER (WHERE amount > 0) FROM dataset",
        "SELECT region FROM dataset LIMIT 5 OFFSET 2",
        "SELECT region FROM dataset GROUP BY 1",
        "SELECT region FROM dataset ORDER BY 1",
        "SELECT region FROM dataset WHERE COUNT(*) > 1",
        "SELECT SUM(COUNT(*)) FROM dataset",
        "SELECT region FROM dataset GROUP BY SUM(amount)",
        "SELECT quantity // 2 FROM dataset",
        "SELECT CASE WHEN region = 'North' THEN RANDOM() ELSE 0.0 END FROM dataset",
        "SELECT COALESCE(amount, CAST(quantity AS DOUBLE)) FROM dataset",
    ],
)
def test_rejects_prohibited_constructs_and_nested_prohibited_functions(
    rich_schema: DatasetSchema,
    sql: str,
) -> None:
    with pytest.raises(SQLValidationError) as exc_info:
        validate_sql(sql, rich_schema)
    assert exc_info.value.error_code in {
        SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
        SQLValidationErrorCode.UNSUPPORTED_FUNCTION,
        SQLValidationErrorCode.UNAUTHORIZED_TABLE,
    }


def test_alias_collisions_and_resolution_errors(rich_schema: DatasetSchema) -> None:
    for sql in (
        "SELECT region, region FROM dataset",
        "SELECT region, REGION FROM dataset",
        "SELECT region AS R, amount AS r FROM dataset",
        "SELECT *, region FROM dataset",
        "SELECT COUNT(*), COUNT(*) FROM dataset",
    ):
        with pytest.raises(SQLValidationError) as exc_info:
            validate_sql(sql, rich_schema)
        assert exc_info.value.error_code == SQLValidationErrorCode.ALIAS_COLLISION

    # Ambiguous ORDER BY alias shadowing a different source column.
    with pytest.raises(SQLValidationError) as shadow_exc:
        validate_sql("SELECT amount AS region FROM dataset ORDER BY region", rich_schema)
    assert shadow_exc.value.error_code == SQLValidationErrorCode.INVALID_ALIAS

    # Qualified source column in ORDER BY resolves unambiguously even if aliased differently.
    ok = validate_sql("SELECT amount AS region FROM dataset ORDER BY dataset.region", rich_schema)
    assert 'ORDER BY "dataset"."region"' in ok.approved_sql

    # Column-list table alias rejected.
    with pytest.raises(SQLValidationError) as col_alias_exc:
        validate_sql("SELECT d.a FROM dataset AS d(a)", rich_schema)
    assert col_alias_exc.value.error_code == SQLValidationErrorCode.INVALID_ALIAS

    # Output alias cannot be referenced in WHERE or HAVING.
    with pytest.raises(SQLValidationError) as where_alias_exc:
        validate_sql("SELECT amount AS amt FROM dataset WHERE amt > 10", rich_schema)
    assert where_alias_exc.value.error_code == SQLValidationErrorCode.UNAUTHORIZED_COLUMN

    with pytest.raises(SQLValidationError) as having_alias_exc:
        validate_sql(
            "SELECT region, COUNT(*) AS cnt FROM dataset GROUP BY region HAVING cnt > 1",
            rich_schema,
        )
    assert having_alias_exc.value.error_code == SQLValidationErrorCode.UNAUTHORIZED_COLUMN


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT region FROM dataset WHERE amount = '100'",
        "SELECT amount + region FROM dataset",
        "SELECT region FROM dataset WHERE amount = NULL",
        "SELECT region FROM dataset WHERE amount != NULL",
        "SELECT region FROM dataset WHERE amount IN (1, NULL)",
        "SELECT region FROM dataset WHERE amount",
        "SELECT region FROM dataset WHERE 1",
        "SELECT region FROM dataset WHERE is_active > TRUE",
        "SELECT region FROM dataset WHERE order_date = 'not-a-date'",
        "SELECT region FROM dataset WHERE event_tz = '2024-01-15T10:00:00'",
        "SELECT region FROM dataset WHERE created_at = '2024-01-15T10:00:00Z'",
        "SELECT EXTRACT(HOUR FROM order_date) FROM dataset",
        "SELECT DATE_TRUNC('hour', order_date) FROM dataset",
        "SELECT SUM(region) FROM dataset",
        "SELECT SUM(order_id) FROM dataset",
        "SELECT AVG(order_id) FROM dataset",
        "SELECT order_id + 1 FROM dataset",
        "SELECT ABS(order_id) FROM dataset",
        "SELECT LOWER(amount) FROM dataset",
        "SELECT LENGTH(quantity) FROM dataset",
        "SELECT CASE WHEN region = 'North' THEN 1 ELSE 'two' END FROM dataset",
        "SELECT COALESCE(amount, 'zero') FROM dataset",
        "SELECT region FROM dataset GROUP BY region HAVING SUM(amount)",
    ],
)
def test_rejects_type_mismatches_and_identifier_numeric_misuse(
    rich_schema: DatasetSchema,
    sql: str,
) -> None:
    with pytest.raises(SQLValidationError) as exc_info:
        validate_sql(sql, rich_schema)
    assert exc_info.value.error_code == SQLValidationErrorCode.TYPE_MISMATCH


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT AVG(big_int) FROM dataset",
        "SELECT MEDIAN(big_int) FROM dataset",
        "SELECT STDDEV(big_int) FROM dataset",
        "SELECT STDDEV_SAMP(big_int) FROM dataset",
        "SELECT AVG(big_int + 0) FROM dataset",
        "SELECT AVG(big_int * 1) FROM dataset",
        "SELECT AVG(ABS(big_int)) FROM dataset",
        "SELECT AVG(COALESCE(big_int, 0)) FROM dataset",
        "SELECT AVG(CASE WHEN big_int > 0 THEN big_int ELSE 0 END) FROM dataset",
        "SELECT SUM(big_int) / COUNT(*) FROM dataset",
        "SELECT big_int / 2 FROM dataset",
        "SELECT big_int + 0.5 FROM dataset",
        "SELECT big_int FROM dataset WHERE big_int = 1.5",
        "SELECT ROUND(big_int, 2) FROM dataset",
        "SELECT FLOOR(big_int) FROM dataset",
        "SELECT CEIL(big_int) FROM dataset",
    ],
)
def test_blocks_all_precision_policy_bypass_attempts(
    rich_schema: DatasetSchema,
    sql: str,
) -> None:
    with pytest.raises(SQLValidationError) as exc_info:
        validate_sql(sql, rich_schema)
    assert exc_info.value.error_code == SQLValidationErrorCode.PRECISION_POLICY_VIOLATION


def test_enforces_length_complexity_in_list_and_limit_bounds(rich_schema: DatasetSchema) -> None:
    # SQL length check before parsing.
    small_len_cfg = SQLValidationConfig(max_sql_length=40)
    with pytest.raises(SQLValidationError) as len_exc:
        validate_sql(
            "SELECT region, amount, quantity FROM dataset WHERE amount > 0",
            rich_schema,
            config=small_len_cfg,
        )
    assert len_exc.value.error_code == SQLValidationErrorCode.SQL_TOO_LONG

    # AST node count limit.
    small_nodes_cfg = SQLValidationConfig(max_ast_nodes=12)
    with pytest.raises(SQLValidationError) as nodes_exc:
        validate_sql(
            "SELECT region, amount, quantity, order_id FROM dataset "
            "WHERE quantity > 0 AND amount > 0",
            rich_schema,
            config=small_nodes_cfg,
        )
    assert nodes_exc.value.error_code == SQLValidationErrorCode.COMPLEXITY_LIMIT_EXCEEDED

    # AST depth limit via nested parentheses / arithmetic.
    small_depth_cfg = SQLValidationConfig(max_ast_depth=6)
    with pytest.raises(SQLValidationError) as depth_exc:
        validate_sql(
            "SELECT (((((quantity + 1) + 1) + 1))) FROM dataset",
            rich_schema,
            config=small_depth_cfg,
        )
    assert depth_exc.value.error_code == SQLValidationErrorCode.COMPLEXITY_LIMIT_EXCEEDED

    # Function call count limit.
    small_fn_cfg = SQLValidationConfig(max_function_calls=2)
    with pytest.raises(SQLValidationError) as fn_exc:
        validate_sql(
            "SELECT LOWER(region), UPPER(region), TRIM(region) FROM dataset",
            rich_schema,
            config=small_fn_cfg,
        )
    assert fn_exc.value.error_code == SQLValidationErrorCode.COMPLEXITY_LIMIT_EXCEEDED

    # IN list item limit.
    small_in_cfg = SQLValidationConfig(max_in_list_items=3)
    with pytest.raises(SQLValidationError) as in_exc:
        validate_sql(
            "SELECT region FROM dataset WHERE quantity IN (1, 2, 3, 4)",
            rich_schema,
            config=small_in_cfg,
        )
    assert in_exc.value.error_code == SQLValidationErrorCode.COMPLEXITY_LIMIT_EXCEEDED

    # GROUP BY expression limit.
    small_gb_cfg = SQLValidationConfig(max_group_by_expressions=1)
    with pytest.raises(SQLValidationError) as gb_exc:
        validate_sql(
            "SELECT region, is_active FROM dataset GROUP BY region, is_active",
            rich_schema,
            config=small_gb_cfg,
        )
    assert gb_exc.value.error_code == SQLValidationErrorCode.COMPLEXITY_LIMIT_EXCEEDED

    # SELECT * respects max_selected_expressions and max_result_columns.
    small_sel_cfg = SQLValidationConfig(max_selected_expressions=3)
    with pytest.raises(SQLValidationError) as star_exc:
        validate_sql("SELECT * FROM dataset", rich_schema, config=small_sel_cfg)
    assert star_exc.value.error_code == SQLValidationErrorCode.COMPLEXITY_LIMIT_EXCEEDED

    with pytest.raises(SQLValidationError) as col_cap_exc:
        validate_sql("SELECT * FROM dataset", rich_schema, max_result_columns=2)
    assert col_cap_exc.value.error_code == SQLValidationErrorCode.COMPLEXITY_LIMIT_EXCEEDED

    # SELECT * disabled policy.
    no_star_cfg = SQLValidationConfig(allow_select_star=False)
    with pytest.raises(SQLValidationError) as nostar_exc:
        validate_sql("SELECT * FROM dataset", rich_schema, config=no_star_cfg)
    assert nostar_exc.value.error_code == SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT

    # LIMIT bounds (0, negative, exceeding config limit, exceeding session max_result_rows).
    for bad_limit_sql in (
        "SELECT region FROM dataset LIMIT 0",
        "SELECT region FROM dataset LIMIT -5",
        "SELECT region FROM dataset LIMIT 1001",
    ):
        with pytest.raises(SQLValidationError) as lim_exc:
            validate_sql(bad_limit_sql, rich_schema)
        assert lim_exc.value.error_code == SQLValidationErrorCode.SQL_LIMIT_EXCEEDED

    with pytest.raises(SQLValidationError) as session_lim_exc:
        validate_sql("SELECT region FROM dataset LIMIT 50", rich_schema, max_result_rows=10)
    assert session_lim_exc.value.error_code == SQLValidationErrorCode.SQL_LIMIT_EXCEEDED


def test_validation_error_does_not_leak_literal_values(rich_schema: DatasetSchema) -> None:
    secret_token = "SENSITIVE_CANARY_987654321"
    with pytest.raises(SQLValidationError) as exc_info:
        validate_sql(f"SELECT region FROM dataset WHERE amount = '{secret_token}'", rich_schema)
    assert secret_token not in str(exc_info.value)
    assert secret_token not in str(exc_info.value.details)

    # Raw filesystem paths and unknown quoted identifiers must not leak in error messages/details.
    path_canary = "C:/private/user_docs/secret_payroll.csv"
    with pytest.raises(SQLValidationError) as path_exc:
        validate_sql(f"SELECT * FROM '{path_canary}'", rich_schema)
    assert path_exc.value.error_code == SQLValidationErrorCode.UNAUTHORIZED_TABLE
    assert path_canary not in str(path_exc.value)
    assert "secret_payroll" not in str(path_exc.value)
    assert "secret_payroll" not in str(path_exc.value.details)

    col_canary = "private_ssn_column_999"
    with pytest.raises(SQLValidationError) as col_exc:
        validate_sql(f'SELECT "{col_canary}" FROM dataset', rich_schema)
    assert col_exc.value.error_code == SQLValidationErrorCode.UNAUTHORIZED_COLUMN
    assert col_canary not in str(col_exc.value)
    assert col_canary not in str(col_exc.value.details)


def test_allowed_node_arg_keys_covers_every_allowed_ast_node_class() -> None:
    assert set(ALLOWED_NODE_ARG_KEYS.keys()) == set(ALLOWED_AST_NODE_TYPES)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT LENGTH(region, 1) FROM dataset",
        "SELECT LENGTH(region, 0) FROM dataset",
        "SELECT FLOOR(amount, 1) FROM dataset",
        "SELECT FLOOR(amount, 0) FROM dataset",
        "SELECT CEIL(amount, 1) FROM dataset",
        "SELECT CEIL(amount, 0) FROM dataset",
        "SELECT MIN(amount, 2) FROM dataset",
        "SELECT MAX(amount, 2) FROM dataset",
        "SELECT ROUND(amount, 2, 1) FROM dataset",
        "SELECT ROUND(amount, 2, 0) FROM dataset",
        "SELECT * ILIKE '%a%' FROM dataset",
        "SELECT region FROM dataset WHERE amount BETWEEN SYMMETRIC 1 AND 5",
        "SELECT region FROM dataset LIMIT 10 PERCENT",
        "SELECT region FROM dataset LIMIT 10 WITH TIES",
        "SELECT region FROM dataset ORDER BY ALL",
        "SELECT region FROM dataset WHERE (amount AS x) > 1",
    ],
)
def test_rejects_unchecked_ast_arguments_and_modifiers(
    rich_schema: DatasetSchema,
    sql: str,
) -> None:
    with pytest.raises(SQLValidationError) as exc_info:
        validate_sql(sql, rich_schema)
    assert exc_info.value.error_code in {
        SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT,
        SQLValidationErrorCode.UNSUPPORTED_FUNCTION,
        SQLValidationErrorCode.SQL_PARSE_ERROR,
    }


def test_canonical_roundtrip_rejects_unauthorized_generated_sql(
    rich_schema: DatasetSchema,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlglot import exp

    original_sql = exp.Select.sql

    def _tampered_sql(self: exp.Select, *args: object, **kwargs: object) -> str:
        rendered = original_sql(self, *args, **kwargs)  # type: ignore[misc]
        if "POWER(" not in rendered:
            return 'SELECT POWER("amount", 2) FROM "dataset"'
        return rendered

    monkeypatch.setattr(exp.Select, "sql", _tampered_sql)
    with pytest.raises(SQLValidationError) as exc_info:
        validate_sql("SELECT amount FROM dataset", rich_schema)
    assert exc_info.value.error_code == SQLValidationErrorCode.UNSUPPORTED_SQL_CONSTRUCT


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT AVG(quantity * quantity) FROM dataset",
        "SELECT MEDIAN(quantity * quantity) FROM dataset",
        "SELECT STDDEV_SAMP(quantity * quantity) FROM dataset",
        "SELECT AVG(quantity + quantity) FROM dataset",
        "SELECT AVG(quantity - 1) FROM dataset",
        "SELECT AVG(9007199254740992 + 1) FROM dataset",
        "SELECT SUM(quantity) / COUNT(*) FROM dataset",
        "SELECT SUM(quantity) + 0.5 FROM dataset",
        "SELECT quantity FROM dataset WHERE (quantity * quantity) = 10000000200000000.0",
        "SELECT ROUND(quantity * quantity, 0) FROM dataset",
        "SELECT FLOOR(quantity * quantity) FROM dataset",
        "SELECT CEIL(quantity * quantity) FROM dataset",
        "SELECT AVG(COALESCE(quantity * quantity, 0)) FROM dataset",
    ],
)
def test_blocks_derived_integer_range_precision_bypasses(
    rich_schema: DatasetSchema,
    sql: str,
) -> None:
    with pytest.raises(SQLValidationError) as exc_info:
        validate_sql(sql, rich_schema)
    assert exc_info.value.error_code == SQLValidationErrorCode.PRECISION_POLICY_VIOLATION


def test_allows_exact_derived_integer_operations_and_safe_literal_folding(
    rich_schema: DatasetSchema,
) -> None:
    # Exact integer arithmetic and exact aggregates remain supported.
    v1 = validate_sql(
        "SELECT quantity * quantity AS sq, SUM(quantity) AS total_q, "
        "MIN(quantity * quantity) AS min_sq, MAX(quantity * quantity) AS max_sq, "
        "COUNT(DISTINCT quantity * quantity) AS distinct_sq FROM dataset",
        rich_schema,
    )
    assert len(v1.output_columns) == 5

    # Small compile-time literal integer arithmetic folds safely within ±2^53.
    v2 = validate_sql("SELECT AVG(1 + 2) AS avg_lit FROM dataset", rich_schema)
    assert v2.output_columns == ["avg_lit"]

    # STDDEV / STDDEV_SAMP attach explicit float64 cancellation precision note.
    v3 = validate_sql("SELECT STDDEV_SAMP(amount) AS s FROM dataset", rich_schema)
    assert any("cancellation" in note.lower() for note in v3.precision_limitations)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT (amount), amount FROM dataset",
        "SELECT ((amount)), (amount) FROM dataset",
        "SELECT (1 + 2), 1 + 2 FROM dataset",
        "SELECT (region), REGION FROM dataset",
        "SELECT *, (region) FROM dataset",
        "SELECT (amount) AS x, amount AS X FROM dataset",
    ],
)
def test_rejects_parenthesized_duplicate_projections(
    rich_schema: DatasetSchema,
    sql: str,
) -> None:
    with pytest.raises(SQLValidationError) as exc_info:
        validate_sql(sql, rich_schema)
    assert exc_info.value.error_code == SQLValidationErrorCode.ALIAS_COLLISION


def test_strips_sql_comments_while_preserving_string_literals(rich_schema: DatasetSchema) -> None:
    sql = """
    /* multi-line
       /* nested comment */
       comment */
    SELECT region -- inline comment
    FROM dataset
    WHERE region = 'North -- /* keep literal */'
    """
    validated = validate_sql(sql, rich_schema)
    assert "/*" not in validated.approved_sql.replace("'North -- /* keep literal */'", "")
    assert "--" not in validated.approved_sql.replace("'North -- /* keep literal */'", "")
    assert "'North -- /* keep literal */'" in validated.approved_sql
