"""SQLite ingestion, curated enterprise SQL queries, and safe read-only SQL execution."""

from __future__ import annotations

import sqlite3
import time
from typing import Any

import pandas as pd

from src.data_engine import DatasetSchema


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def build_sqlite_connection(df: pd.DataFrame, table_name: str = "customers") -> sqlite3.Connection:
    """Load the cleaned dataframe into an in-memory SQLite database with read-only authorizer."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    export_df = df.copy()
    export_df.to_sql(table_name, conn, index=False, if_exists="replace")
    return conn


def _read_only_authorizer(
    action: int, arg1: str | None, arg2: str | None, db_name: str | None, trigger: str | None
) -> int:
    allowed = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_PRAGMA,
    }
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


def run_sql_query(conn: sqlite3.Connection, query: str, max_rows: int = 5000) -> tuple[pd.DataFrame, float]:
    """Execute a read-only SQL SELECT/WITH query safely and return (dataframe, elapsed_ms)."""
    stripped = query.strip()
    if not stripped:
        raise ValueError("SQL query cannot be empty.")

    # Reject multi-statement queries (allow trailing semicolon only)
    body = stripped.rstrip(";").strip()
    if ";" in body:
        raise ValueError("Multiple SQL statements are not permitted in a single query.")

    first_token = body.lstrip("(").split(None, 1)[0].upper()
    if first_token not in {"SELECT", "WITH", "PRAGMA", "EXPLAIN"}:
        raise ValueError("Only read-only SELECT, WITH, PRAGMA, or EXPLAIN queries are permitted.")

    conn.set_authorizer(_read_only_authorizer)
    start = time.perf_counter()
    try:
        result_df = pd.read_sql_query(body, conn)
    finally:
        conn.set_authorizer(None)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    if len(result_df) > max_rows:
        result_df = result_df.head(max_rows)
    return result_df, elapsed_ms


def get_table_schema(conn: sqlite3.Connection, table_name: str = "customers") -> pd.DataFrame:
    """Return SQLite PRAGMA table_info metadata for the active table."""
    df, _ = run_sql_query(conn, f"PRAGMA table_info({_quote_ident(table_name)})")
    return df


def build_curated_queries(schema: DatasetSchema, table_name: str = "customers") -> dict[str, dict[str, str]]:
    """Generate curated SQL analytics queries adapted dynamically to the active dataset schema."""
    tbl = _quote_ident(table_name)
    queries: dict[str, dict[str, str]] = {}

    # 1. Executive Summary Query
    rev_select = ""
    if schema.monthly_revenue_col:
        rev_q = _quote_ident(schema.monthly_revenue_col)
        rev_select = (
            f",\n    ROUND(SUM({rev_q}), 2) AS total_monthly_revenue,\n"
            f"    ROUND(SUM(CASE WHEN __churn_binary__ = 1 THEN {rev_q} ELSE 0 END), 2) AS monthly_revenue_at_risk,\n"
            f"    ROUND(AVG(CASE WHEN __churn_binary__ = 1 THEN {rev_q} END), 2) AS avg_monthly_churned,\n"
            f"    ROUND(AVG(CASE WHEN __churn_binary__ = 0 THEN {rev_q} END), 2) AS avg_monthly_retained"
        )
    ten_select = ""
    if schema.tenure_col:
        ten_q = _quote_ident(schema.tenure_col)
        ten_select = (
            f",\n    ROUND(AVG(CASE WHEN __churn_binary__ = 1 THEN {ten_q} END), 1) AS avg_tenure_churned,\n"
            f"    ROUND(AVG(CASE WHEN __churn_binary__ = 0 THEN {ten_q} END), 1) AS avg_tenure_retained"
        )

    queries["Executive Churn & Revenue Summary"] = {
        "description": "Overall customer base size, churn rate, and revenue/tenure benchmarks.",
        "sql": (
            f"SELECT\n"
            f"    COUNT(*) AS total_customers,\n"
            f"    SUM(__churn_binary__) AS churned_customers,\n"
            f"    COUNT(*) - SUM(__churn_binary__) AS retained_customers,\n"
            f"    ROUND(100.0 * AVG(__churn_binary__), 2) AS churn_rate_pct"
            f"{rev_select}"
            f"{ten_select}\n"
            f"FROM {tbl};"
        ),
    }

    # 2. Primary Categorical Driver Breakdown
    if schema.categorical_cols:
        preferred = [
            c for c in ("Contract", "InternetService", "PaymentMethod") if c in schema.categorical_cols
        ]
        primary_cat = preferred[0] if preferred else schema.categorical_cols[0]
        cat_q = _quote_ident(primary_cat)
        rev_part = (
            f",\n    ROUND(SUM(CASE WHEN __churn_binary__ = 1 THEN {_quote_ident(schema.monthly_revenue_col)} ELSE 0 END), 2) AS mrr_at_risk"
            if schema.monthly_revenue_col
            else ""
        )
        queries[f"Churn by {primary_cat}"] = {
            "description": f"Customer volume, churn count, and churn rate grouped by {primary_cat}.",
            "sql": (
                f"SELECT\n"
                f"    COALESCE(CAST({cat_q} AS TEXT), 'Missing') AS segment,\n"
                f"    COUNT(*) AS customers,\n"
                f"    SUM(__churn_binary__) AS churned,\n"
                f"    ROUND(100.0 * AVG(__churn_binary__), 2) AS churn_rate_pct"
                f"{rev_part}\n"
                f"FROM {tbl}\n"
                f"GROUP BY {cat_q}\n"
                f"ORDER BY churn_rate_pct DESC, customers DESC;"
            ),
        }

    # 3. Tenure Cohort Analysis (if tenure column exists)
    if schema.tenure_col:
        ten_q = _quote_ident(schema.tenure_col)
        rev_part = (
            f",\n    ROUND(SUM(CASE WHEN __churn_binary__ = 1 THEN {_quote_ident(schema.monthly_revenue_col)} ELSE 0 END), 2) AS mrr_at_risk"
            if schema.monthly_revenue_col
            else ""
        )
        queries["Tenure Cohort Churn Funnel"] = {
            "description": "Churn concentration across customer lifecycle tenure cohorts.",
            "sql": (
                f"WITH cohorts AS (\n"
                f"    SELECT\n"
                f"        CASE\n"
                f"            WHEN {ten_q} <= 6 THEN '01. 0-6 Months'\n"
                f"            WHEN {ten_q} <= 12 THEN '02. 7-12 Months'\n"
                f"            WHEN {ten_q} <= 24 THEN '03. 13-24 Months'\n"
                f"            WHEN {ten_q} <= 48 THEN '04. 25-48 Months'\n"
                f"            ELSE '05. 49+ Months'\n"
                f"        END AS tenure_cohort,\n"
                f"        *\n"
                f"    FROM {tbl}\n"
                f"    WHERE {ten_q} IS NOT NULL\n"
                f")\n"
                f"SELECT\n"
                f"    tenure_cohort,\n"
                f"    COUNT(*) AS customers,\n"
                f"    SUM(__churn_binary__) AS churned,\n"
                f"    ROUND(100.0 * AVG(__churn_binary__), 2) AS churn_rate_pct"
                f"{rev_part}\n"
                f"FROM cohorts\n"
                f"GROUP BY tenure_cohort\n"
                f"ORDER BY tenure_cohort;"
            ),
        }

    # 4. High-Value vs Standard-Value Customer Churn (if monthly revenue column exists)
    if schema.monthly_revenue_col:
        rev_q = _quote_ident(schema.monthly_revenue_col)
        queries["High-Value vs Standard Spend Churn"] = {
            "description": "Compares churn and revenue exposure above vs. below median/mean monthly spend.",
            "sql": (
                f"WITH avg_ref AS (\n"
                f"    SELECT AVG({rev_q}) AS mean_rev FROM {tbl}\n"
                f")\n"
                f"SELECT\n"
                f"    CASE WHEN c.{rev_q} >= a.mean_rev THEN 'Above-Avg Spend' ELSE 'Below-Avg Spend' END AS spend_tier,\n"
                f"    COUNT(*) AS customers,\n"
                f"    SUM(c.__churn_binary__) AS churned,\n"
                f"    ROUND(100.0 * AVG(c.__churn_binary__), 2) AS churn_rate_pct,\n"
                f"    ROUND(AVG(c.{rev_q}), 2) AS avg_monthly_spend,\n"
                f"    ROUND(SUM(CASE WHEN c.__churn_binary__ = 1 THEN c.{rev_q} ELSE 0 END), 2) AS monthly_revenue_at_risk\n"
                f"FROM {tbl} c\n"
                f"CROSS JOIN avg_ref a\n"
                f"WHERE c.{rev_q} IS NOT NULL\n"
                f"GROUP BY spend_tier\n"
                f"ORDER BY churn_rate_pct DESC;"
            ),
        }

    # 5. Two-Factor Cross-Segment Analysis
    if len(schema.categorical_cols) >= 2:
        c1, c2 = schema.categorical_cols[0], schema.categorical_cols[1]
        if "Contract" in schema.categorical_cols and "InternetService" in schema.categorical_cols:
            c1, c2 = "Contract", "InternetService"
        c1_q, c2_q = _quote_ident(c1), _quote_ident(c2)
        queries[f"Cross-Segment: {c1} × {c2}"] = {
            "description": f"Multi-dimensional churn hotspots across {c1} and {c2}.",
            "sql": (
                f"SELECT\n"
                f"    {c1_q},\n"
                f"    {c2_q},\n"
                f"    COUNT(*) AS customers,\n"
                f"    SUM(__churn_binary__) AS churned,\n"
                f"    ROUND(100.0 * AVG(__churn_binary__), 2) AS churn_rate_pct\n"
                f"FROM {tbl}\n"
                f"GROUP BY {c1_q}, {c2_q}\n"
                f"HAVING COUNT(*) >= 5\n"
                f"ORDER BY churn_rate_pct DESC, customers DESC\n"
                f"LIMIT 25;"
            ),
        }

    return queries
