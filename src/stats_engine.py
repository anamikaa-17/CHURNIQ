"""Statistical hypothesis testing, effect sizes, and segment aggregations using SciPy."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.data_engine import DatasetSchema


def _cramers_v_interpretation(v: float) -> str:
    if v >= 0.30:
        return "Strong"
    if v >= 0.15:
        return "Moderate"
    if v >= 0.05:
        return "Weak"
    return "Negligible"


def _cohens_d_interpretation(d: float) -> str:
    ad = abs(d)
    if ad >= 0.80:
        return "Large"
    if ad >= 0.50:
        return "Medium"
    if ad >= 0.20:
        return "Small"
    return "Negligible"


def run_categorical_tests(df: pd.DataFrame, schema: DatasetSchema, alpha: float = 0.05) -> pd.DataFrame:
    """Run Chi-Square tests of independence and Cramér's V for categorical features vs. Churn."""
    if "__churn_binary__" not in df.columns:
        return pd.DataFrame()

    candidate_cols = list(schema.categorical_cols)
    # Include low-cardinality numeric indicators (e.g. SeniorCitizen 0/1) in categorical tests as well
    for num_col in schema.numeric_cols:
        if 2 <= df[num_col].dropna().nunique() <= 5 and num_col not in candidate_cols:
            candidate_cols.append(num_col)

    rows: list[dict[str, Any]] = []
    for col in candidate_cols:
        sub = df[[col, "__churn_binary__"]].dropna()
        if len(sub) < 10 or sub[col].nunique() < 2 or sub["__churn_binary__"].nunique() < 2:
            continue

        ct = pd.crosstab(sub[col], sub["__churn_binary__"])
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            continue

        chi2, p_val, dof, expected = stats.chi2_contingency(ct)
        n = float(ct.to_numpy().sum())
        min_dim = min(ct.shape) - 1
        cramers_v = float(np.sqrt(chi2 / (n * min_dim))) if n > 0 and min_dim > 0 else 0.0

        rates = sub.groupby(col, observed=True)["__churn_binary__"].agg(["count", "mean"])
        rates["rate_pct"] = rates["mean"] * 100.0
        highest_seg = str(rates["rate_pct"].idxmax())
        highest_rate = float(rates["rate_pct"].max())
        lowest_seg = str(rates["rate_pct"].idxmin())
        lowest_rate = float(rates["rate_pct"].min())

        rows.append(
            {
                "Feature": col,
                "Categories": int(ct.shape[0]),
                "Chi2 Statistic": round(float(chi2), 3),
                "DoF": int(dof),
                "p-value": float(p_val),
                "Significant (p < 0.05)": bool(p_val < alpha),
                "Cramer's V": round(cramers_v, 4),
                "Association": _cramers_v_interpretation(cramers_v),
                "Highest Risk Group": f"{highest_seg} ({highest_rate:.1f}%)",
                "Lowest Risk Group": f"{lowest_seg} ({lowest_rate:.1f}%)",
                "Min Expected Freq": round(float(expected.min()), 2),
            }
        )

    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(by=["Cramer's V", "p-value"], ascending=[False, True]).reset_index(drop=True)
    return result


def run_numeric_tests(df: pd.DataFrame, schema: DatasetSchema, alpha: float = 0.05) -> pd.DataFrame:
    """Run Mann-Whitney U, Welch's t-test, Cohen's d, and point-biserial correlation on numeric features."""
    if "__churn_binary__" not in df.columns:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for col in schema.numeric_cols:
        sub = df[[col, "__churn_binary__"]].dropna()
        if len(sub) < 10 or sub["__churn_binary__"].nunique() < 2:
            continue

        churned = pd.to_numeric(sub.loc[sub["__churn_binary__"] == 1, col], errors="coerce").dropna().to_numpy()
        retained = pd.to_numeric(sub.loc[sub["__churn_binary__"] == 0, col], errors="coerce").dropna().to_numpy()

        if len(churned) < 3 or len(retained) < 3:
            continue

        mw_stat, mw_p = stats.mannwhitneyu(churned, retained, alternative="two-sided")
        t_stat, t_p = stats.ttest_ind(churned, retained, equal_var=False)

        # Cohen's d using pooled std
        s1, s0 = np.std(churned, ddof=1), np.std(retained, ddof=1)
        n1, n0 = len(churned), len(retained)
        pooled_denom = np.sqrt(((n1 - 1) * s1**2 + (n0 - 1) * s0**2) / max(n1 + n0 - 2, 1))
        cohens_d = float((np.mean(churned) - np.mean(retained)) / pooled_denom) if pooled_denom > 0 else 0.0

        # Point-biserial correlation
        r_pb, _ = stats.pointbiserialr(sub["__churn_binary__"].to_numpy(), sub[col].to_numpy())
        r_pb_val = 0.0 if np.isnan(r_pb) else float(r_pb)

        rows.append(
            {
                "Feature": col,
                "Churned Mean": round(float(np.mean(churned)), 2),
                "Retained Mean": round(float(np.mean(retained)), 2),
                "Churned Median": round(float(np.median(churned)), 2),
                "Retained Median": round(float(np.median(retained)), 2),
                "Mann-Whitney U": round(float(mw_stat), 1),
                "MW p-value": float(mw_p),
                "Welch t-stat": round(float(t_stat), 3),
                "Welch p-value": float(t_p),
                "Significant (p < 0.05)": bool(mw_p < alpha),
                "Cohen's d": round(cohens_d, 3),
                "Effect Size": _cohens_d_interpretation(cohens_d),
                "Point-Biserial r": round(r_pb_val, 3),
            }
        )

    result = pd.DataFrame(rows)
    if not result.empty:
        result["__abs_d"] = result["Cohen's d"].abs()
        result = result.sort_values(by=["__abs_d", "MW p-value"], ascending=[False, True]).drop(columns=["__abs_d"])
        result = result.reset_index(drop=True)
    return result


def compute_segment_churn_breakdown(
    df: pd.DataFrame, segment_col: str, schema: DatasetSchema
) -> pd.DataFrame:
    """Aggregate customer counts, churn rate, share of churn, and MRR at risk per segment."""
    if segment_col not in df.columns or "__churn_binary__" not in df.columns:
        return pd.DataFrame()

    working = df.copy()
    working[segment_col] = working[segment_col].fillna("Missing").astype(str)

    agg_dict: dict[str, Any] = {
        "customers": ("__churn_binary__", "count"),
        "churned": ("__churn_binary__", "sum"),
        "churn_rate_pct": ("__churn_binary__", lambda s: float(s.mean() * 100.0)),
    }

    if schema.monthly_revenue_col and schema.monthly_revenue_col in working.columns:
        working["__rev_at_risk__"] = np.where(
            working["__churn_binary__"] == 1,
            pd.to_numeric(working[schema.monthly_revenue_col], errors="coerce").fillna(0.0),
            0.0,
        )
        working["__total_rev__"] = pd.to_numeric(working[schema.monthly_revenue_col], errors="coerce").fillna(0.0)
        agg_dict["mrr_at_risk"] = ("__rev_at_risk__", "sum")
        agg_dict["avg_monthly_charge"] = ("__total_rev__", "mean")

    grouped = working.groupby(segment_col, observed=True).agg(**agg_dict).reset_index()
    total_churned = max(int(grouped["churned"].sum()), 1)
    grouped["share_of_churn_pct"] = (grouped["churned"] / total_churned) * 100.0
    grouped = grouped.sort_values(by="churn_rate_pct", ascending=False).reset_index(drop=True)
    return grouped


def compute_numeric_correlation(df: pd.DataFrame, schema: DatasetSchema, method: str = "pearson") -> pd.DataFrame:
    """Compute numeric correlation matrix including binary churn target."""
    cols = [c for c in schema.numeric_cols if c in df.columns]
    if "__churn_binary__" in df.columns:
        cols = cols + ["__churn_binary__"]
    if len(cols) < 2:
        return pd.DataFrame()
    corr = df[cols].corr(method=method)
    corr = corr.rename(index={"__churn_binary__": "Churn (Binary)"}, columns={"__churn_binary__": "Churn (Binary)"})
    return corr
