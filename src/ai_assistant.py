"""AI Analytics Assistant with configurable LLM API backend and metric-grounded rule-based fallback."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

import pandas as pd

from src.config import SUPPORTED_LLM_PROVIDERS
from src.data_engine import DatasetSchema
from src.stats_engine import compute_segment_churn_breakdown


def resolve_api_key(provider_label: str, user_api_key: str = "") -> str:
    """Resolve API key from explicit user session input or configured environment variables."""
    if user_api_key and user_api_key.strip():
        return user_api_key.strip()
    meta = SUPPORTED_LLM_PROVIDERS.get(provider_label, {})
    for env_name in meta.get("env_vars", []):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    return ""


def build_analytics_context(
    df: pd.DataFrame,
    schema: DatasetSchema,
    kpis: dict[str, Any],
    cat_tests: pd.DataFrame,
    num_tests: pd.DataFrame,
    ml_bundle: dict[str, Any] | None = None,
    risk_summary: dict[str, Any] | None = None,
    dataset_name: str = "Active Dataset",
) -> dict[str, Any]:
    """Assemble a strictly factual JSON-serializable snapshot of all live analytics metrics."""
    top_cat_drivers = []
    if cat_tests is not None and not cat_tests.empty:
        for _, row in cat_tests.head(6).iterrows():
            top_cat_drivers.append(
                {
                    "feature": str(row["Feature"]),
                    "cramers_v": float(row["Cramer's V"]),
                    "p_value": float(row["p-value"]),
                    "significant": bool(row["Significant (p < 0.05)"]),
                    "highest_risk_group": str(row["Highest Risk Group"]),
                    "lowest_risk_group": str(row["Lowest Risk Group"]),
                }
            )

    top_num_drivers = []
    if num_tests is not None and not num_tests.empty:
        for _, row in num_tests.head(6).iterrows():
            top_num_drivers.append(
                {
                    "feature": str(row["Feature"]),
                    "churned_mean": float(row["Churned Mean"]),
                    "retained_mean": float(row["Retained Mean"]),
                    "cohens_d": float(row["Cohen's d"]),
                    "mw_p_value": float(row["MW p-value"]),
                    "significant": bool(row["Significant (p < 0.05)"]),
                }
            )

    segment_snapshots: dict[str, list[dict[str, Any]]] = {}
    for col in schema.categorical_cols[:5]:
        seg_df = compute_segment_churn_breakdown(df, col, schema)
        if not seg_df.empty:
            segment_snapshots[col] = [
                {
                    "segment": str(r[col]),
                    "customers": int(r["customers"]),
                    "churned": int(r["churned"]),
                    "churn_rate_pct": round(float(r["churn_rate_pct"]), 2),
                }
                for _, r in seg_df.head(5).iterrows()
            ]

    ml_summary: dict[str, Any] = {}
    if ml_bundle:
        best = ml_bundle["best_model_name"]
        metrics_df = ml_bundle["metrics_df"]
        best_row = metrics_df.loc[metrics_df["Model"] == best].iloc[0].to_dict()
        imp_df = ml_bundle["feature_importances"][best]["grouped"]
        ml_summary = {
            "best_model": best,
            "best_metrics": best_row,
            "all_models": metrics_df.to_dict(orient="records"),
            "top_model_features": [
                {"feature": str(r["Source Feature"]), "importance": round(float(r["Importance"]), 4)}
                for _, r in imp_df.head(6).iterrows()
            ],
        }

    return {
        "dataset_name": dataset_name,
        "schema": {
            "target_col": schema.target_col,
            "positive_label": str(schema.positive_label),
            "tenure_col": schema.tenure_col,
            "monthly_revenue_col": schema.monthly_revenue_col,
            "total_features": len(schema.numeric_cols) + len(schema.categorical_cols),
        },
        "kpis": kpis,
        "top_categorical_drivers": top_cat_drivers,
        "top_numeric_drivers": top_num_drivers,
        "segment_snapshots": segment_snapshots,
        "ml_summary": ml_summary,
        "risk_summary": risk_summary or {},
    }


def answer_with_rule_based_assistant(question: str, context: dict[str, Any]) -> str:
    """Generate a thorough, metric-grounded analytical answer using only actual project metrics."""
    q = question.lower().strip()
    kpis = context.get("kpis", {})
    cat_drivers = context.get("top_categorical_drivers", [])
    num_drivers = context.get("top_numeric_drivers", [])
    ml_summary = context.get("ml_summary", {})
    risk_summary = context.get("risk_summary", {})
    segments = context.get("segment_snapshots", {})

    total = kpis.get("total_customers", 0)
    churned = kpis.get("churned_customers", 0)
    churn_rate = kpis.get("churn_rate", 0.0)
    mrr_risk = kpis.get("mrr_at_risk")
    annual_risk = kpis.get("annual_revenue_at_risk")

    # Check if user specifically asked about a feature/column name in the dataset
    mentioned_cat = next((c for c in segments if c.lower() in q), None)
    if mentioned_cat:
        rows = segments[mentioned_cat]
        lines = [f"### Segment Analysis: `{mentioned_cat}`\n"]
        for r in rows:
            lines.append(
                f"- **{r['segment']}**: {r['customers']:,} customers, {r['churned']:,} churned "
                f"(**{r['churn_rate_pct']:.1f}%** churn rate)"
            )
        match_stat = next((d for d in cat_drivers if d["feature"] == mentioned_cat), None)
        if match_stat:
            lines.append(
                f"\nStatistical test: Cramér's V = **{match_stat['cramers_v']:.3f}**, "
                f"p-value = **{match_stat['p_value']:.2e}** "
                f"({'statistically significant' if match_stat['significant'] else 'not statistically significant'})."
            )
        return "\n".join(lines)

    # Revenue / risk portfolio questions
    if any(w in q for w in ("revenue", "mrr", "money", "financial", "cost", "loss", "risk", "high-risk", "high risk")):
        lines = ["### Revenue Exposure & Risk Portfolio\n"]
        lines.append(
            f"- **Observed Churn**: **{churned:,}** of **{total:,}** customers churned (**{churn_rate:.2f}%**)."
        )
        if mrr_risk is not None:
            lines.append(
                f"- **Monthly Revenue at Risk (Observed Churned)**: **\\${mrr_risk:,.2f}/mo** "
                f"(**\\${annual_risk:,.2f}/yr** annualized)."
            )
            avg_c = kpis.get("avg_monthly_churned")
            avg_r = kpis.get("avg_monthly_retained")
            if avg_c is not None and avg_r is not None:
                lines.append(
                    f"- **Avg Monthly Charge**: Churned customers pay **\\${avg_c:,.2f}** vs. **\\${avg_r:,.2f}** for retained."
                )
        else:
            lines.append("- No monthly revenue column is mapped for this dataset, so dollar exposure is not calculated.")

        if risk_summary:
            lines.append(
                f"- **Predictive Risk Tiers**: **{risk_summary.get('high_risk_count', 0):,}** High-Risk "
                f"(≥70% prob), **{risk_summary.get('medium_risk_count', 0):,}** Medium-Risk, "
                f"**{risk_summary.get('low_risk_count', 0):,}** Low-Risk customers."
            )
            if risk_summary.get("expected_annual_loss_total") is not None:
                lines.append(
                    f"- **Probability-Weighted Expected Annual Loss**: "
                    f"**\\${risk_summary['expected_annual_loss_total']:,.2f}** "
                    f"(High-Risk segment MRR: **\\${risk_summary.get('high_risk_mrr', 0):,.2f}/mo**)."
                )
        return "\n".join(lines)

    # ML model performance questions
    if any(w in q for w in ("model", "auc", "accuracy", "f1", "recall", "precision", "machine learning", "predict")):
        if not ml_summary:
            return "ML models have not been trained on this dataset yet. Open **ML Modeling Lab** to run training."
        best = ml_summary["best_model"]
        bm = ml_summary["best_metrics"]
        lines = [
            f"### Machine Learning Performance Summary\n",
            f"- **Top Model**: **{best}** achieved **ROC-AUC {bm['ROC-AUC']:.4f}**, "
            f"**PR-AUC {bm['PR-AUC']:.4f}**, **F1 {bm['F1-Score']:.4f}**, "
            f"**Recall {bm['Recall']:.4f}**, and **Precision {bm['Precision']:.4f}**.",
            "\n**Leaderboard Comparison:**",
        ]
        for row in ml_summary["all_models"]:
            lines.append(
                f"- **{row['Model']}**: ROC-AUC `{row['ROC-AUC']:.4f}` | F1 `{row['F1-Score']:.4f}` | "
                f"Recall `{row['Recall']:.4f}` | Accuracy `{row['Accuracy']:.4f}`"
            )
        top_feats = ml_summary.get("top_model_features", [])
        if top_feats:
            feat_str = ", ".join(f"`{f['feature']}` ({f['importance']*100:.1f}%)" for f in top_feats[:4])
            lines.append(f"\n**Top Predictive Drivers**: {feat_str}.")
        return "\n".join(lines)

    # Statistical significance questions
    if any(w in q for w in ("stat", "p-value", "chi", "significant", "hypothesis", "scipy", "mann", "cohen")):
        lines = ["### Statistical Hypothesis Testing Summary (SciPy)\n"]
        if cat_drivers:
            lines.append("**Top Categorical Associations (Chi-Square & Cramér's V):**")
            for d in cat_drivers[:4]:
                lines.append(
                    f"- `{d['feature']}`: Cramér's V = **{d['cramers_v']:.3f}**, p = **{d['p_value']:.2e}** "
                    f"— Highest risk: **{d['highest_risk_group']}** vs. Lowest: **{d['lowest_risk_group']}**"
                )
        if num_drivers:
            lines.append("\n**Top Numerical Differences (Mann-Whitney U & Cohen's d):**")
            for d in num_drivers[:4]:
                lines.append(
                    f"- `{d['feature']}`: Churned avg **{d['churned_mean']:,.2f}** vs. Retained avg "
                    f"**{d['retained_mean']:,.2f}** (Cohen's d = **{d['cohens_d']:.3f}**, p = **{d['mw_p_value']:.2e}**)"
                )
        return "\n".join(lines)

    # Retention strategy & driver questions
    if any(w in q for w in ("strategy", "retention", "reduce", "improve", "recommend", "action", "why", "driver", "cause")):
        lines = ["### Key Churn Drivers & Recommended Retention Actions\n"]
        if cat_drivers:
            lines.append("**Primary Structural Drivers:**")
            for d in cat_drivers[:3]:
                lines.append(
                    f"- **{d['feature']}** (Cramér's V = `{d['cramers_v']:.3f}`): "
                    f"Churn peaks in **{d['highest_risk_group']}** compared to **{d['lowest_risk_group']}**."
                )
        if num_drivers:
            lines.append("\n**Behavioral / Numeric Signals:**")
            for d in num_drivers[:2]:
                lines.append(
                    f"- **{d['feature']}**: Churned mean **{d['churned_mean']:,.2f}** vs. "
                    f"Retained mean **{d['retained_mean']:,.2f}** (Cohen's d = `{d['cohens_d']:.3f}`)."
                )
        lines.append("\n**Recommended Retention Playbook:**")
        if cat_drivers:
            top_cat = cat_drivers[0]
            lines.append(
                f"1. **Target `{top_cat['highest_risk_group']}` in `{top_cat['feature']}`**: "
                "Deploy targeted migration incentives or loyalty perks toward this highest-churn segment."
            )
        if kpis.get("avg_tenure_churned") is not None:
            lines.append(
                f"2. **Early-Lifecycle Intervention**: Churned accounts average **{kpis['avg_tenure_churned']:.1f}** "
                f"months tenure vs. **{kpis.get('avg_tenure_retained', 0):.1f}** for retained — launch proactive 30/60/90-day onboarding."
            )
        if mrr_risk is not None:
            lines.append(
                f"3. **Protect High-Value At-Risk MRR**: Prioritize accounts in the High-Risk tier (≥70% predicted churn) "
                f"with above-median monthly charges using personalized retention credits."
            )
        return "\n".join(lines)

    # Default Executive Brief
    lines = [
        f"### ChurnIQ Executive Analytics Brief — `{context.get('dataset_name', 'Dataset')}`\n",
        f"- **Customer Base**: **{total:,}** customers | **{churned:,}** churned (**{churn_rate:.2f}%** churn rate).",
    ]
    if mrr_risk is not None:
        lines.append(
            f"- **Revenue Exposure**: **\\${mrr_risk:,.2f}/mo** (**\\${annual_risk:,.2f}/yr** annualized) in churned MRR."
        )
    if kpis.get("avg_tenure_churned") is not None:
        lines.append(
            f"- **Tenure Gap**: Churned customers average **{kpis['avg_tenure_churned']:.1f}** vs. "
            f"**{kpis.get('avg_tenure_retained', 0):.1f}** for retained accounts."
        )
    if cat_drivers:
        top = cat_drivers[0]
        lines.append(
            f"- **#1 Categorical Driver**: `{top['feature']}` (Cramér's V = **{top['cramers_v']:.3f}**, "
            f"hotspot: **{top['highest_risk_group']}**)."
        )
    if ml_summary:
        bm = ml_summary["best_metrics"]
        lines.append(
            f"- **Best Predictive Model**: **{ml_summary['best_model']}** (ROC-AUC **{bm['ROC-AUC']:.4f}**, F1 **{bm['F1-Score']:.4f}**)."
        )
    lines.append(
        "\n*Ask about specific columns (e.g., `Contract`, `tenure`), revenue at risk, statistical tests, "
        "model performance, or retention strategies for deeper analysis.*"
    )
    return "\n".join(lines)


def query_llm_provider(
    provider_label: str,
    api_key: str,
    model_name: str,
    question: str,
    context: dict[str, Any],
    custom_base_url: str = "",
) -> tuple[str, str]:
    """Query configured LLM API securely with live analytics context; returns (response_text, mode_used)."""
    meta = SUPPORTED_LLM_PROVIDERS.get(provider_label, {})
    provider_id = meta.get("id", "rule_based")

    if provider_id == "rule_based":
        return answer_with_rule_based_assistant(question, context), "Rule-Based Engine"

    resolved_key = resolve_api_key(provider_label, api_key)
    if not resolved_key:
        fallback = answer_with_rule_based_assistant(question, context)
        return (
            f"> *No API key configured for {provider_label}; using ChurnIQ's built-in Rule-Based Analytics Engine.*\n\n"
            f"{fallback}",
            "Rule-Based Fallback",
        )

    system_prompt = (
        "You are ChurnIQ AI, a senior customer retention & data science advisor. "
        "Answer the user's question concisely using ONLY the live computed metrics in the JSON context below. "
        "Do NOT invent any numbers, customer counts, or column names not present in the context. "
        "Provide crisp executive bullet points and actionable retention recommendations."
    )
    user_payload = (
        f"LIVE ANALYTICS CONTEXT (JSON):\n{json.dumps(context, indent=2, default=str)}\n\n"
        f"USER QUESTION:\n{question}"
    )

    try:
        if provider_id in ("openai", "openai_compatible"):
            base = (custom_base_url or meta.get("base_url") or "https://api.openai.com/v1").rstrip("/")
            url = f"{base}/chat/completions"
            body = json.dumps(
                {
                    "model": model_name or meta.get("default_model", "gpt-4o-mini"),
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_payload},
                    ],
                    "temperature": 0.2,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {resolved_key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip(), f"{provider_label} ({model_name})"

        if provider_id == "gemini":
            chosen_model = model_name or meta.get("default_model", "gemini-2.0-flash")
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/{chosen_model}"
                f":generateContent?key={resolved_key}"
            )
            body = json.dumps(
                {
                    "system_instruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_payload}]}],
                    "generationConfig": {"temperature": 0.2},
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            return text, f"Google Gemini ({chosen_model})"

        if provider_id == "anthropic":
            chosen_model = model_name or meta.get("default_model", "claude-3-5-sonnet-latest")
            url = "https://api.anthropic.com/v1/messages"
            body = json.dumps(
                {
                    "model": chosen_model,
                    "max_tokens": 1024,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_payload}],
                    "temperature": 0.2,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": resolved_key,
                    "anthropic-version": "2023-06-01",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["content"][0]["text"].strip(), f"Anthropic ({chosen_model})"

    except (urllib.error.URLError, urllib.error.HTTPError, KeyError, TimeoutError, ValueError) as exc:
        fallback = answer_with_rule_based_assistant(question, context)
        return (
            f"> *LLM API request failed ({exc}); displaying verified Rule-Based Analytics response instead.*\n\n"
            f"{fallback}",
            "Rule-Based Fallback",
        )

    return answer_with_rule_based_assistant(question, context), "Rule-Based Engine"
