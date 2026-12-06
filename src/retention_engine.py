"""Customer risk scoring, revenue-at-risk estimation, and data-driven retention recommendations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import HIGH_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD
from src.data_engine import DatasetSchema
from src.ml_engine import predict_batch


def assign_risk_tier(prob: float) -> str:
    """Map predicted churn probability into High / Medium / Low risk tiers."""
    if prob >= HIGH_RISK_THRESHOLD:
        return "High Risk"
    if prob >= MEDIUM_RISK_THRESHOLD:
        return "Medium Risk"
    return "Low Risk"


def score_customer_base(
    df: pd.DataFrame,
    schema: DatasetSchema,
    pipeline: Pipeline,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Score every customer in the dataframe with churn probability, risk tier, and expected revenue at risk."""
    scored = df.copy()
    probs = predict_batch(pipeline, scored, feature_cols)
    scored["churn_probability"] = np.round(probs, 4)
    scored["churn_risk_pct"] = np.round(probs * 100.0, 1)
    scored["risk_tier"] = [assign_risk_tier(float(p)) for p in probs]

    if schema.monthly_revenue_col and schema.monthly_revenue_col in scored.columns:
        mrr = pd.to_numeric(scored[schema.monthly_revenue_col], errors="coerce").fillna(0.0)
        scored["expected_monthly_loss"] = np.round(mrr * probs, 2)
        scored["expected_annual_loss"] = np.round(mrr * probs * 12.0, 2)
    else:
        scored["expected_monthly_loss"] = np.nan
        scored["expected_annual_loss"] = np.nan

    return scored


def summarize_risk_portfolio(scored_df: pd.DataFrame, schema: DatasetSchema) -> dict[str, Any]:
    """Summarize scored customer portfolio across High, Medium, and Low risk tiers."""
    total = len(scored_df)
    high_df = scored_df[scored_df["risk_tier"] == "High Risk"]
    med_df = scored_df[scored_df["risk_tier"] == "Medium Risk"]
    low_df = scored_df[scored_df["risk_tier"] == "Low Risk"]

    summary: dict[str, Any] = {
        "total_scored": total,
        "high_risk_count": int(len(high_df)),
        "medium_risk_count": int(len(med_df)),
        "low_risk_count": int(len(low_df)),
        "high_risk_share_pct": (len(high_df) / total * 100.0) if total else 0.0,
        "avg_churn_prob_pct": float(scored_df["churn_risk_pct"].mean()) if total else 0.0,
        "high_risk_mrr": None,
        "expected_monthly_loss_total": None,
        "expected_annual_loss_total": None,
    }

    if schema.monthly_revenue_col and schema.monthly_revenue_col in scored_df.columns:
        summary["high_risk_mrr"] = float(
            pd.to_numeric(high_df[schema.monthly_revenue_col], errors="coerce").fillna(0.0).sum()
        )
        summary["expected_monthly_loss_total"] = float(scored_df["expected_monthly_loss"].fillna(0.0).sum())
        summary["expected_annual_loss_total"] = float(scored_df["expected_annual_loss"].fillna(0.0).sum())

    return summary


def generate_customer_retention_plan(
    customer_record: dict[str, Any],
    prob: float,
    schema: DatasetSchema,
    reference_df: pd.DataFrame,
    grouped_importance: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Generate personalized risk drivers and retention playbook based on real dataset benchmarks."""
    tier = assign_risk_tier(prob)
    drivers: list[str] = []
    actions: list[dict[str, str]] = []

    # 1. Domain-specific checks only when matching columns actually exist in the active dataset
    if "Contract" in customer_record and "Contract" in reference_df.columns:
        contract_val = str(customer_record["Contract"])
        if "month" in contract_val.lower():
            seg_rate = (
                reference_df.loc[reference_df["Contract"].astype(str) == contract_val, "__churn_binary__"].mean()
                * 100.0
            )
            drivers.append(f"Short-term '{contract_val}' contract (segment historical churn: {seg_rate:.1f}%).")
            actions.append(
                {
                    "title": "Annual Contract Upgrade Incentive",
                    "detail": "Offer 15% discount or 1-month loyalty credit to migrate from month-to-month to a 1-year agreement.",
                    "priority": "High",
                }
            )

    if schema.tenure_col and schema.tenure_col in customer_record and schema.tenure_col in reference_df.columns:
        ten_val = pd.to_numeric(customer_record[schema.tenure_col], errors="coerce")
        if pd.notna(ten_val):
            churned_med = float(
                pd.to_numeric(
                    reference_df.loc[reference_df["__churn_binary__"] == 1, schema.tenure_col], errors="coerce"
                ).median()
            )
            retained_med = float(
                pd.to_numeric(
                    reference_df.loc[reference_df["__churn_binary__"] == 0, schema.tenure_col], errors="coerce"
                ).median()
            )
            if float(ten_val) <= max(12.0, churned_med):
                drivers.append(
                    f"Early lifecycle tenure ({ten_val:.0f} vs. retained median {retained_med:.0f})."
                )
                actions.append(
                    {
                        "title": "Early-Tenure Onboarding & Concierge Check-in",
                        "detail": "Schedule proactive account health call and value-realization walkthrough before next billing cycle.",
                        "priority": "High",
                    }
                )

    if (
        schema.monthly_revenue_col
        and schema.monthly_revenue_col in customer_record
        and schema.monthly_revenue_col in reference_df.columns
    ):
        rev_val = pd.to_numeric(customer_record[schema.monthly_revenue_col], errors="coerce")
        if pd.notna(rev_val):
            p75 = float(pd.to_numeric(reference_df[schema.monthly_revenue_col], errors="coerce").quantile(0.75))
            if float(rev_val) >= p75:
                drivers.append(
                    f"High monthly spend ({rev_val:,.2f} >= 75th percentile {p75:,.2f}) increases price sensitivity."
                )
                actions.append(
                    {
                        "title": "Value Optimization & Plan Right-Sizing",
                        "detail": "Review utilization and introduce bundled perks or a targeted 10% retention credit without degrading margin.",
                        "priority": "High" if prob >= HIGH_RISK_THRESHOLD else "Medium",
                    }
                )

    # Optional Telco add-on protection signals if those exact columns exist
    missing_protections = [
        col
        for col in ("OnlineSecurity", "TechSupport", "OnlineBackup", "DeviceProtection")
        if col in customer_record and str(customer_record[col]).strip().lower() == "no"
    ]
    if missing_protections:
        drivers.append(f"Low service stickiness: no {', '.join(missing_protections[:3])} add-on coverage.")
        actions.append(
            {
                "title": "Sticky Add-On Trial Bundle",
                "detail": f"Provide complimentary 60-day trial of {missing_protections[0]} / TechSupport to increase switching value.",
                "priority": "Medium",
            }
        )

    if "PaymentMethod" in customer_record and "PaymentMethod" in reference_df.columns:
        pm_val = str(customer_record["PaymentMethod"])
        if "electronic check" in pm_val.lower():
            pm_rate = (
                reference_df.loc[reference_df["PaymentMethod"].astype(str) == pm_val, "__churn_binary__"].mean()
                * 100.0
            )
            drivers.append(f"Payment friction on '{pm_val}' (segment churn rate: {pm_rate:.1f}%).")
            actions.append(
                {
                    "title": "Auto-Pay Migration Bonus",
                    "detail": "Incentivize switching from manual electronic check to automatic bank/card billing with a one-time bill credit.",
                    "priority": "Medium",
                }
            )

    # 2. Generic, dataset-agnostic driver detection for custom CSVs (or additional signals)
    if len(drivers) < 3 and grouped_importance is not None and not grouped_importance.empty:
        overall_churn = float(reference_df["__churn_binary__"].mean() * 100.0)
        for feat in grouped_importance["Source Feature"].head(6):
            if feat not in customer_record:
                continue
            val = customer_record[feat]
            if feat in schema.categorical_cols:
                mask = reference_df[feat].astype(str) == str(val)
                if mask.sum() >= 5:
                    seg_rate = float(reference_df.loc[mask, "__churn_binary__"].mean() * 100.0)
                    if seg_rate > overall_churn + 5.0:
                        msg = f"'{feat} = {val}' shows elevated historical churn ({seg_rate:.1f}% vs. {overall_churn:.1f}% avg)."
                        if msg not in drivers:
                            drivers.append(msg)
            elif feat in schema.numeric_cols and pd.notna(pd.to_numeric(val, errors="coerce")):
                num_v = float(pd.to_numeric(val, errors="coerce"))
                c_med = float(
                    pd.to_numeric(reference_df.loc[reference_df["__churn_binary__"] == 1, feat], errors="coerce").median()
                )
                r_med = float(
                    pd.to_numeric(reference_df.loc[reference_df["__churn_binary__"] == 0, feat], errors="coerce").median()
                )
                if abs(num_v - c_med) < abs(num_v - r_med):
                    msg = f"'{feat}' ({num_v:.2f}) aligns closer to churned median ({c_med:.2f}) than retained ({r_med:.2f})."
                    if msg not in drivers:
                        drivers.append(msg)

    if not drivers:
        if prob >= MEDIUM_RISK_THRESHOLD:
            drivers.append("Combined multi-feature profile places this account above baseline churn risk.")
        else:
            drivers.append("Customer profile aligns closely with retained cohort benchmarks.")

    if not actions:
        if tier == "High Risk":
            actions.append(
                {
                    "title": "Immediate Account Manager Outreach",
                    "detail": "Trigger high-priority retention workflow with personalized loyalty incentive within 48 hours.",
                    "priority": "High",
                }
            )
        elif tier == "Medium Risk":
            actions.append(
                {
                    "title": "Proactive Satisfaction & Engagement Campaign",
                    "detail": "Enroll customer in targeted NPS pulse check and tiered loyalty benefit communication.",
                    "priority": "Medium",
                }
            )
        else:
            actions.append(
                {
                    "title": "Standard Loyalty & Cross-Sell Cadence",
                    "detail": "Maintain regular cadence; eligible for referral rewards or subtle tier expansion.",
                    "priority": "Low",
                }
            )

    return {
        "risk_tier": tier,
        "churn_probability": prob,
        "drivers": drivers[:5],
        "actions": actions[:4],
    }
