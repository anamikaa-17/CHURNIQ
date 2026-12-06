"""Dataset ingestion, schema auto-detection, validation, cleaning, and KPI computation."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TARGET_SYNONYMS = (
    "churn",
    "churned",
    "is_churn",
    "exited",
    "attrition",
    "attrition_flag",
    "left",
    "cancelled",
    "canceled",
    "target",
)

ID_SYNONYMS = (
    "customerid",
    "customer_id",
    "cust_id",
    "client_id",
    "user_id",
    "userid",
    "account_id",
    "subscriber_id",
    "id",
)

TENURE_SYNONYMS = (
    "tenure",
    "tenure_months",
    "months_active",
    "subscription_months",
    "account_age",
    "months",
)

MONTHLY_REV_SYNONYMS = (
    "monthlycharges",
    "monthly_charges",
    "monthly_charge",
    "mrr",
    "monthly_revenue",
    "monthly_spend",
    "monthly_fee",
    "monthly_bill",
)

TOTAL_REV_SYNONYMS = (
    "totalcharges",
    "total_charges",
    "total_charge",
    "total_revenue",
    "total_spend",
    "ltv",
    "lifetime_value",
)

POSITIVE_LABEL_HINTS = {
    "yes",
    "1",
    "1.0",
    "true",
    "churn",
    "churned",
    "exited",
    "attrited",
    "attrition",
    "left",
    "cancelled",
    "canceled",
    "y",
}

IBM_SIGNATURE_COLS = {
    "customerID",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "InternetService",
    "Churn",
}


def _norm_name(name: str) -> str:
    return re.sub(r"[^a-z0-9_]", "", name.strip().lower().replace(" ", "_").replace("-", "_"))


@dataclass
class DatasetSchema:
    """Detected or user-configured semantic roles for the active dataset."""

    id_col: str | None = None
    target_col: str | None = None
    positive_label: Any = None
    tenure_col: str | None = None
    monthly_revenue_col: str | None = None
    total_revenue_col: str | None = None
    numeric_cols: list[str] = field(default_factory=list)
    categorical_cols: list[str] = field(default_factory=list)
    high_cardinality_cols: list[str] = field(default_factory=list)
    constant_cols: list[str] = field(default_factory=list)
    binary_candidates: list[str] = field(default_factory=list)
    is_ibm_telco: bool = False


@dataclass
class DataQualityReport:
    """Diagnostics collected during dataset loading and cleaning."""

    dataset_name: str
    raw_rows: int
    raw_cols: int
    clean_rows: int
    dropped_missing_target_rows: int
    duplicate_rows: int
    coerced_numeric_cols: dict[str, int] = field(default_factory=dict)
    missing_by_col: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    fingerprint: str = ""


def load_csv_source(source: Path | str | io.BytesIO | Any, filename: str | None = None) -> tuple[pd.DataFrame, str]:
    """Load a CSV file from a path or Streamlit UploadedFile with robust encoding fallback."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        raw_bytes = path.read_bytes()
        resolved_name = filename or path.name
    else:
        if hasattr(source, "seek"):
            source.seek(0)
        raw_bytes = source.read()
        if isinstance(raw_bytes, str):
            raw_bytes = raw_bytes.encode("utf-8")
        resolved_name = filename or getattr(source, "name", "uploaded_dataset.csv")

    if not raw_bytes or not raw_bytes.strip():
        raise ValueError(f"The file '{resolved_name}' is empty.")

    last_err: Exception | None = None
    df: pd.DataFrame | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)
            break
        except Exception as exc:  # pragma: no cover - fallback path
            last_err = exc

    if df is None:
        raise ValueError(f"Could not parse '{resolved_name}' as CSV: {last_err}")

    if df.empty or len(df.columns) < 2:
        raise ValueError(
            f"Dataset '{resolved_name}' must contain at least 2 columns and 1 data row "
            f"(found {len(df)} rows, {len(df.columns)} columns)."
        )

    df.columns = [str(c).strip() for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise ValueError("Dataset contains duplicate column names. Please ensure all column headers are unique.")

    return df, resolved_name


def _coerce_numeric_strings(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Convert string/object columns that are predominantly numeric (e.g. 'TotalCharges' with blanks)."""
    cleaned = df.copy()
    coerced_counts: dict[str, int] = {}

    for col in cleaned.columns:
        if pd.api.types.is_object_dtype(cleaned[col]) or pd.api.types.is_string_dtype(cleaned[col]):
            series_str = cleaned[col].astype("string").str.strip()
            cleaned[col] = series_str.replace({"": pd.NA, "NA": pd.NA, "null": pd.NA, "None": pd.NA, "nan": pd.NA})
            non_null = cleaned[col].dropna()
            if len(non_null) == 0:
                continue
            parsed = pd.to_numeric(non_null, errors="coerce")
            valid_ratio = float(parsed.notna().mean())
            if valid_ratio >= 0.85 and non_null.nunique() > 2:
                full_parsed = pd.to_numeric(cleaned[col], errors="coerce")
                newly_na = int(full_parsed.isna().sum() - cleaned[col].isna().sum())
                blank_na = int(cleaned[col].isna().sum())
                cleaned[col] = full_parsed.astype(float)
                if newly_na + blank_na > 0:
                    coerced_counts[col] = newly_na + blank_na
            else:
                cleaned[col] = cleaned[col].astype(object)
                cleaned[col] = cleaned[col].where(cleaned[col].notna(), np.nan)

    return cleaned, coerced_counts


def detect_positive_label(series: pd.Series) -> Any:
    """Pick the most likely positive churn class from a binary series."""
    unique_vals = [v for v in series.dropna().unique().tolist()]
    if not unique_vals:
        return None
    for val in unique_vals:
        if str(val).strip().lower() in POSITIVE_LABEL_HINTS:
            return val
    # Fallback: minority class is typically positive churn
    counts = series.dropna().value_counts()
    return counts.index[-1]


def detect_schema(df: pd.DataFrame, overrides: dict[str, Any] | None = None) -> DatasetSchema:
    """Automatically detect column roles without hardcoding IBM-only assumptions."""
    overrides = overrides or {}
    cols = list(df.columns)
    norm_map = {_norm_name(c): c for c in cols}

    # 1. Binary target candidates
    binary_candidates: list[str] = []
    for col in cols:
        nunique = int(df[col].dropna().nunique())
        if nunique == 2:
            binary_candidates.append(col)

    # 2. Target column detection
    target_col = overrides.get("target_col")
    if target_col not in cols:
        target_col = None
    if target_col is None:
        for syn in TARGET_SYNONYMS:
            if syn in norm_map and norm_map[syn] in binary_candidates:
                target_col = norm_map[syn]
                break
        if target_col is None:
            for col in binary_candidates:
                if "churn" in _norm_name(col) or "exit" in _norm_name(col) or "attrit" in _norm_name(col):
                    target_col = col
                    break
        if target_col is None and binary_candidates:
            target_col = binary_candidates[-1]

    positive_label = overrides.get("positive_label")
    if target_col is not None:
        valid_labels = df[target_col].dropna().unique().tolist()
        if positive_label not in valid_labels:
            positive_label = detect_positive_label(df[target_col])

    # 3. ID column detection
    id_col = overrides.get("id_col")
    if id_col == "__none__":
        id_col = None
    elif id_col not in cols or id_col == target_col:
        id_col = None
        for syn in ID_SYNONYMS:
            if syn in norm_map and norm_map[syn] != target_col:
                candidate = norm_map[syn]
                if df[candidate].nunique(dropna=True) >= 0.8 * len(df):
                    id_col = candidate
                    break
        if id_col is None:
            for col in cols:
                if col == target_col:
                    continue
                n = _norm_name(col)
                if (n.endswith("id") or "customer" in n) and df[col].nunique(dropna=True) >= 0.95 * len(df):
                    if not pd.api.types.is_float_dtype(df[col]):
                        id_col = col
                        break

    # 4. Numeric & Categorical separation (before semantic revenue/tenure assignment)
    numeric_all = [
        c
        for c in cols
        if c not in (id_col, target_col) and pd.api.types.is_numeric_dtype(df[c])
    ]

    def _find_numeric_by_synonyms(synonyms: tuple[str, ...], keywords: tuple[str, ...]) -> str | None:
        for syn in synonyms:
            if syn in norm_map and norm_map[syn] in numeric_all:
                return norm_map[syn]
        for col in numeric_all:
            n = _norm_name(col)
            if any(kw in n for kw in keywords):
                return col
        return None

    tenure_col = overrides.get("tenure_col")
    if tenure_col == "__none__":
        tenure_col = None
    elif tenure_col not in numeric_all:
        tenure_col = _find_numeric_by_synonyms(TENURE_SYNONYMS, ("tenure", "month"))

    monthly_revenue_col = overrides.get("monthly_revenue_col")
    if monthly_revenue_col == "__none__":
        monthly_revenue_col = None
    elif monthly_revenue_col not in numeric_all:
        monthly_revenue_col = _find_numeric_by_synonyms(
            MONTHLY_REV_SYNONYMS, ("monthly", "mrr", "price", "fee", "rate")
        )

    total_revenue_col = overrides.get("total_revenue_col")
    if total_revenue_col == "__none__":
        total_revenue_col = None
    elif total_revenue_col not in numeric_all:
        total_revenue_col = _find_numeric_by_synonyms(
            TOTAL_REV_SYNONYMS, ("totalcharge", "total_charge", "total_rev", "ltv", "spend")
        )
        if total_revenue_col == monthly_revenue_col:
            total_revenue_col = None

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    high_cardinality_cols: list[str] = []
    constant_cols: list[str] = []

    for col in cols:
        if col in (id_col, target_col):
            continue
        nunique = int(df[col].nunique(dropna=True))
        if nunique <= 1:
            constant_cols.append(col)
            continue
        if pd.api.types.is_bool_dtype(df[col]):
            categorical_cols.append(col)
        elif pd.api.types.is_numeric_dtype(df[col]):
            # Treat low-cardinality integer indicators (like SeniorCitizen 0/1) cleanly as numeric or binary
            numeric_cols.append(col)
        else:
            if nunique <= 30:
                categorical_cols.append(col)
            else:
                high_cardinality_cols.append(col)

    is_ibm = IBM_SIGNATURE_COLS.issubset(set(cols))

    return DatasetSchema(
        id_col=id_col,
        target_col=target_col,
        positive_label=positive_label,
        tenure_col=tenure_col,
        monthly_revenue_col=monthly_revenue_col,
        total_revenue_col=total_revenue_col,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        high_cardinality_cols=high_cardinality_cols,
        constant_cols=constant_cols,
        binary_candidates=binary_candidates,
        is_ibm_telco=is_ibm,
    )


def prepare_dataset(
    raw_df: pd.DataFrame,
    dataset_name: str,
    overrides: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, DatasetSchema, DataQualityReport]:
    """Validate, clean, and normalize a dataframe along with schema and quality diagnostics."""
    coerced_df, coerced_counts = _coerce_numeric_strings(raw_df)
    schema = detect_schema(coerced_df, overrides=overrides)

    errors: list[str] = []
    warnings: list[str] = []

    if schema.target_col is None:
        errors.append(
            "No binary churn target column (exactly 2 distinct values) was detected. "
            "Please upload a dataset containing a binary churn/retention target column."
        )
    elif coerced_df[schema.target_col].dropna().nunique() != 2:
        errors.append(
            f"Selected target column '{schema.target_col}' must have exactly 2 unique non-null values "
            f"(found {coerced_df[schema.target_col].dropna().nunique()})."
        )

    if len(schema.numeric_cols) + len(schema.categorical_cols) == 0:
        errors.append("No usable numeric or categorical feature columns found after excluding ID/target.")

    duplicate_rows = int(coerced_df.duplicated().sum())
    if duplicate_rows > 0:
        warnings.append(f"Detected {duplicate_rows:,} exact duplicate rows in the dataset.")

    for col, count in coerced_counts.items():
        warnings.append(
            f"Column '{col}' had {count:,} non-numeric/blank entries coerced to missing values (NaN) during numeric parsing."
        )

    if schema.high_cardinality_cols:
        warnings.append(
            f"Excluded high-cardinality text columns (>30 unique values) from modeling/encoding: "
            f"{', '.join(schema.high_cardinality_cols)}."
        )

    if schema.constant_cols:
        warnings.append(f"Excluded constant columns (<=1 unique value): {', '.join(schema.constant_cols)}.")

    missing_by_col = {
        col: int(coerced_df[col].isna().sum())
        for col in coerced_df.columns
        if int(coerced_df[col].isna().sum()) > 0
    }

    clean_df = coerced_df.copy()
    dropped_missing_target = 0
    if not errors and schema.target_col is not None:
        before = len(clean_df)
        clean_df = clean_df[clean_df[schema.target_col].notna()].copy()
        dropped_missing_target = before - len(clean_df)
        if dropped_missing_target > 0:
            warnings.append(f"Removed {dropped_missing_target:,} rows with missing target '{schema.target_col}'.")

        pos_str = str(schema.positive_label)
        clean_df["__churn_binary__"] = (clean_df[schema.target_col].astype(str) == pos_str).astype(int)

        if len(clean_df) < 30:
            warnings.append(
                f"Dataset has only {len(clean_df)} usable rows; ML and statistical power may be limited."
            )

    fingerprint_src = (
        f"{dataset_name}|{clean_df.shape}|{list(clean_df.columns)}|"
        f"{schema.target_col}|{schema.positive_label}|{schema.id_col}"
    )
    fingerprint = hashlib.sha256(fingerprint_src.encode("utf-8")).hexdigest()[:16]

    report = DataQualityReport(
        dataset_name=dataset_name,
        raw_rows=len(raw_df),
        raw_cols=len(raw_df.columns),
        clean_rows=len(clean_df),
        dropped_missing_target_rows=dropped_missing_target,
        duplicate_rows=duplicate_rows,
        coerced_numeric_cols=coerced_counts,
        missing_by_col=missing_by_col,
        warnings=warnings,
        errors=errors,
        fingerprint=fingerprint,
    )

    return clean_df, schema, report


def compute_kpis(df: pd.DataFrame, schema: DatasetSchema) -> dict[str, Any]:
    """Compute core customer, churn, tenure, and revenue-at-risk KPIs strictly from actual data."""
    total = int(len(df))
    if total == 0 or "__churn_binary__" not in df.columns:
        return {
            "total_customers": 0,
            "churned_customers": 0,
            "retained_customers": 0,
            "churn_rate": 0.0,
            "retention_rate": 0.0,
            "total_mrr": None,
            "mrr_at_risk": None,
            "annual_revenue_at_risk": None,
            "avg_monthly_churned": None,
            "avg_monthly_retained": None,
            "avg_tenure": None,
            "avg_tenure_churned": None,
            "avg_tenure_retained": None,
            "total_ltv_churned": None,
        }

    churn_mask = df["__churn_binary__"] == 1
    churned = int(churn_mask.sum())
    retained = total - churned
    churn_rate = (churned / total) * 100.0
    retention_rate = 100.0 - churn_rate

    kpis: dict[str, Any] = {
        "total_customers": total,
        "churned_customers": churned,
        "retained_customers": retained,
        "churn_rate": churn_rate,
        "retention_rate": retention_rate,
        "total_mrr": None,
        "mrr_at_risk": None,
        "annual_revenue_at_risk": None,
        "avg_monthly_churned": None,
        "avg_monthly_retained": None,
        "avg_tenure": None,
        "avg_tenure_churned": None,
        "avg_tenure_retained": None,
        "total_ltv_churned": None,
    }

    if schema.monthly_revenue_col and schema.monthly_revenue_col in df.columns:
        rev = pd.to_numeric(df[schema.monthly_revenue_col], errors="coerce").fillna(0.0)
        kpis["total_mrr"] = float(rev.sum())
        kpis["mrr_at_risk"] = float(rev[churn_mask].sum())
        kpis["annual_revenue_at_risk"] = float(rev[churn_mask].sum() * 12.0)
        kpis["avg_monthly_churned"] = float(rev[churn_mask].mean()) if churned > 0 else 0.0
        kpis["avg_monthly_retained"] = float(rev[~churn_mask].mean()) if retained > 0 else 0.0

    if schema.tenure_col and schema.tenure_col in df.columns:
        ten = pd.to_numeric(df[schema.tenure_col], errors="coerce")
        kpis["avg_tenure"] = float(ten.mean()) if ten.notna().any() else None
        kpis["avg_tenure_churned"] = float(ten[churn_mask].mean()) if churned > 0 and ten[churn_mask].notna().any() else None
        kpis["avg_tenure_retained"] = float(ten[~churn_mask].mean()) if retained > 0 and ten[~churn_mask].notna().any() else None

    if schema.total_revenue_col and schema.total_revenue_col in df.columns:
        ltv = pd.to_numeric(df[schema.total_revenue_col], errors="coerce").fillna(0.0)
        kpis["total_ltv_churned"] = float(ltv[churn_mask].sum())

    return kpis
