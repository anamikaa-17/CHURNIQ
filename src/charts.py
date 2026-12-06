"""Plotly, Matplotlib, and Seaborn visualizations styled to the ChurnIQ dark SaaS palette."""

from __future__ import annotations

from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns

from src.config import PALETTE
from src.data_engine import DatasetSchema

matplotlib.use("Agg")

PLOTLY_BASE_LAYOUT = dict(
    paper_bgcolor=PALETTE["card"],
    plot_bgcolor=PALETTE["card"],
    font=dict(family="Inter, sans-serif", color=PALETTE["text"], size=12),
    margin=dict(l=24, r=24, t=48, b=24),
    xaxis=dict(gridcolor=PALETTE["border"], zerolinecolor=PALETTE["border"], linecolor=PALETTE["border"]),
    yaxis=dict(gridcolor=PALETTE["border"], zerolinecolor=PALETTE["border"], linecolor=PALETTE["border"]),
    legend=dict(bgcolor="rgba(17,27,50,0.6)", bordercolor=PALETTE["border"], borderwidth=1),
)

MODEL_COLORS = {
    "Logistic Regression": PALETTE["blue"],
    "Decision Tree": PALETTE["amber"],
    "Random Forest": PALETTE["green"],
    "Gradient Boosting": PALETTE["purple"],
}


def _apply_plotly_theme(fig: go.Figure, title: str = "", height: int = 360) -> go.Figure:
    fig.update_layout(**PLOTLY_BASE_LAYOUT, title=dict(text=title, font=dict(size=15, color=PALETTE["text"])), height=height)
    return fig


def plot_churn_donut(kpis: dict[str, Any]) -> go.Figure:
    """Donut chart comparing Retained vs. Churned customers."""
    retained = kpis.get("retained_customers", 0)
    churned = kpis.get("churned_customers", 0)
    churn_rate = kpis.get("churn_rate", 0.0)

    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Retained", "Churned"],
                values=[retained, churned],
                hole=0.64,
                marker=dict(colors=[PALETTE["blue"], PALETTE["red"]], line=dict(color=PALETTE["card"], width=2)),
                textinfo="label+percent",
                textfont=dict(color=PALETTE["text"], size=12),
                hovertemplate="<b>%{label}</b><br>Customers: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{churn_rate:.1f}%</b><br><span style='font-size:11px;color:#94A3B8'>Churn Rate</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=20, color=PALETTE["text"]),
    )
    return _apply_plotly_theme(fig, "Customer Retention Split", height=340)


def plot_segment_churn_bar(seg_df: pd.DataFrame, segment_col: str) -> go.Figure:
    """Horizontal bar chart of churn rate (%) and customer volume across segments."""
    if seg_df.empty:
        return _apply_plotly_theme(go.Figure(), f"Churn Rate by {segment_col}", height=340)

    ordered = seg_df.sort_values("churn_rate_pct", ascending=True)
    colors = [
        PALETTE["red"] if r >= 35 else (PALETTE["amber"] if r >= 20 else PALETTE["blue"])
        for r in ordered["churn_rate_pct"]
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                y=ordered[segment_col].astype(str),
                x=ordered["churn_rate_pct"],
                orientation="h",
                marker=dict(color=colors, line=dict(width=0)),
                text=[f"{r:.1f}% (n={n:,})" for r, n in zip(ordered["churn_rate_pct"], ordered["customers"])],
                textposition="outside",
                textfont=dict(color=PALETTE["text"], size=11),
                hovertemplate=(
                    "<b>%{y}</b><br>Churn Rate: %{x:.1f}%<br>"
                    "Customers: %{customdata[0]:,}<br>Churned: %{customdata[1]:,}<extra></extra>"
                ),
                customdata=np.stack([ordered["customers"], ordered["churned"]], axis=1),
            )
        ]
    )
    max_x = max(float(ordered["churn_rate_pct"].max()) * 1.28, 10.0)
    fig = _apply_plotly_theme(fig, f"Churn Rate by {segment_col}", height=max(320, 48 * len(ordered) + 110))
    fig.update_xaxes(title="Churn Rate (%)", range=[0, min(115.0, max_x)])
    fig.update_yaxes(title="")
    return fig


def plot_tenure_cohort_curve(df: pd.DataFrame, tenure_col: str) -> go.Figure:
    """Tenure cohort churn rate bar + customer count overlay."""
    working = df[[tenure_col, "__churn_binary__"]].dropna().copy()
    working[tenure_col] = pd.to_numeric(working[tenure_col], errors="coerce")
    working = working.dropna()

    max_val = float(working[tenure_col].max()) if not working.empty else 72.0
    if max_val <= 12:
        bins = [-0.1, 3, 6, 9, max(12.0, max_val + 1)]
        labels = ["0-3", "4-6", "7-9", "10+"]
    else:
        bins = [-0.1, 6, 12, 24, 48, max(72.0, max_val + 1)]
        labels = ["0-6m", "7-12m", "13-24m", "25-48m", "49m+"]

    working["cohort"] = pd.cut(working[tenure_col], bins=bins, labels=labels)
    grouped = (
        working.groupby("cohort", observed=True)["__churn_binary__"]
        .agg(customers="count", churn_rate=lambda s: float(s.mean() * 100.0))
        .reset_index()
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=grouped["cohort"].astype(str),
            y=grouped["customers"],
            name="Customer Count",
            marker_color=PALETTE["card_alt"],
            marker_line=dict(color=PALETTE["border"], width=1),
            yaxis="y2",
            opacity=0.85,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=grouped["cohort"].astype(str),
            y=grouped["churn_rate"],
            name="Churn Rate (%)",
            mode="lines+markers+text",
            text=[f"{v:.1f}%" for v in grouped["churn_rate"]],
            textposition="top center",
            line=dict(color=PALETTE["purple"], width=3),
            marker=dict(size=9, color=PALETTE["purple"], line=dict(color=PALETTE["text"], width=1.5)),
        )
    )
    fig = _apply_plotly_theme(fig, f"Churn Rate Across {tenure_col} Cohorts", height=350)
    fig.update_layout(
        yaxis=dict(title="Churn Rate (%)", gridcolor=PALETTE["border"], range=[0, max(grouped["churn_rate"].max() * 1.25, 10)]),
        yaxis2=dict(title="Customers", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_revenue_risk_by_segment(seg_df: pd.DataFrame, segment_col: str) -> go.Figure:
    """Bar chart of Monthly Revenue at Risk by segment."""
    if seg_df.empty or "mrr_at_risk" not in seg_df.columns:
        return _apply_plotly_theme(go.Figure(), "Monthly Revenue at Risk", height=340)

    ordered = seg_df.sort_values("mrr_at_risk", ascending=False)
    fig = go.Figure(
        data=[
            go.Bar(
                x=ordered[segment_col].astype(str),
                y=ordered["mrr_at_risk"],
                marker=dict(color=PALETTE["purple"]),
                text=[f"${v:,.0f}" for v in ordered["mrr_at_risk"]],
                textposition="outside",
                textfont=dict(color=PALETTE["text"], size=11),
                hovertemplate="<b>%{x}</b><br>Monthly Revenue at Risk: $%{y:,.2f}<extra></extra>",
            )
        ]
    )
    fig = _apply_plotly_theme(fig, f"Monthly Revenue at Risk by {segment_col}", height=350)
    fig.update_yaxes(title="Monthly Revenue at Risk ($)", range=[0, max(ordered["mrr_at_risk"].max() * 1.22, 10)])
    return fig


def plot_numeric_distribution_plotly(df: pd.DataFrame, col: str) -> go.Figure:
    """Interactive Plotly violin + box comparison for Churned vs. Retained customers."""
    sub = df[[col, "__churn_binary__"]].dropna().copy()
    sub["Status"] = np.where(sub["__churn_binary__"] == 1, "Churned", "Retained")

    fig = go.Figure()
    for status, color in [("Retained", PALETTE["blue"]), ("Churned", PALETTE["red"])]:
        vals = sub.loc[sub["Status"] == status, col]
        fig.add_trace(
            go.Violin(
                y=vals,
                name=status,
                box_visible=True,
                meanline_visible=True,
                fillcolor=color,
                opacity=0.65,
                line_color=PALETTE["text"],
            )
        )
    return _apply_plotly_theme(fig, f"{col}: Retained vs. Churned Distribution", height=360)


def plot_roc_curves(roc_curves: dict[str, dict[str, Any]]) -> go.Figure:
    """Overlaid ROC curves for all 4 ML classifiers."""
    fig = go.Figure()
    for name, data in roc_curves.items():
        fig.add_trace(
            go.Scatter(
                x=data["fpr"],
                y=data["tpr"],
                mode="lines",
                name=f"{name} (AUC = {data['auc']:.3f})",
                line=dict(color=MODEL_COLORS.get(name, PALETTE["purple"]), width=2.5),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(color=PALETTE["text_muted"], width=1.5, dash="dash"),
        )
    )
    fig = _apply_plotly_theme(fig, "ROC Curve Comparison", height=370)
    fig.update_xaxes(title="False Positive Rate")
    fig.update_yaxes(title="True Positive Rate")
    return fig


def plot_pr_curves(pr_curves: dict[str, dict[str, Any]]) -> go.Figure:
    """Overlaid Precision-Recall curves for all 4 ML classifiers."""
    fig = go.Figure()
    for name, data in pr_curves.items():
        fig.add_trace(
            go.Scatter(
                x=data["recall"],
                y=data["precision"],
                mode="lines",
                name=f"{name} (AP = {data['ap']:.3f})",
                line=dict(color=MODEL_COLORS.get(name, PALETTE["blue"]), width=2.5),
            )
        )
    fig = _apply_plotly_theme(fig, "Precision-Recall Curve Comparison", height=370)
    fig.update_xaxes(title="Recall")
    fig.update_yaxes(title="Precision")
    return fig


def plot_feature_importance_bar(imp_df: pd.DataFrame, title: str = "Top Feature Drivers", top_n: int = 12) -> go.Figure:
    """Horizontal bar chart of top ML feature importances."""
    if imp_df.empty:
        return _apply_plotly_theme(go.Figure(), title, height=360)
    col_name = "Source Feature" if "Source Feature" in imp_df.columns else "Encoded Feature"
    top = imp_df.head(top_n).iloc[::-1]
    fig = go.Figure(
        data=[
            go.Bar(
                x=top["Importance"] * 100.0,
                y=top[col_name],
                orientation="h",
                marker=dict(color=PALETTE["purple"]),
                text=[f"{v*100:.1f}%" for v in top["Importance"]],
                textposition="outside",
                textfont=dict(color=PALETTE["text"], size=11),
            )
        ]
    )
    fig = _apply_plotly_theme(fig, title, height=max(340, 32 * len(top) + 100))
    fig.update_xaxes(title="Relative Importance (%)", range=[0, max(float(top["Importance"].max()) * 125.0, 10)])
    return fig


def plot_risk_tier_distribution(scored_df: pd.DataFrame, schema: DatasetSchema) -> go.Figure:
    """Customer count and optional MRR across High / Medium / Low predicted risk tiers."""
    order = ["High Risk", "Medium Risk", "Low Risk"]
    colors = [PALETTE["red"], PALETTE["amber"], PALETTE["green"]]
    counts = [int((scored_df["risk_tier"] == t).sum()) for t in order]

    fig = go.Figure(
        data=[
            go.Bar(
                x=order,
                y=counts,
                marker=dict(color=colors),
                text=[f"{c:,}" for c in counts],
                textposition="outside",
                textfont=dict(color=PALETTE["text"], size=12),
            )
        ]
    )
    fig = _apply_plotly_theme(fig, "Predicted Risk Tier Portfolio", height=330)
    fig.update_yaxes(title="Customers", range=[0, max(max(counts) * 1.22, 5)])
    return fig


def plot_correlation_heatmap_mpl(corr_df: pd.DataFrame) -> plt.Figure:
    """Seaborn + Matplotlib dark-themed correlation heatmap."""
    fig, ax = plt.subplots(figsize=(7.5, 5.2), facecolor=PALETTE["card"])
    ax.set_facecolor(PALETTE["card"])

    if corr_df.empty:
        ax.text(0.5, 0.5, "Insufficient numeric columns for correlation heatmap", color=PALETTE["text_muted"], ha="center")
        ax.axis("off")
        return fig

    cmap = sns.diverging_palette(250, 15, s=80, l=55, as_cmap=True)
    sns.heatmap(
        corr_df,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.6,
        linecolor=PALETTE["border"],
        cbar_kws={"shrink": 0.85},
        annot_kws={"size": 9, "color": PALETTE["text"]},
        ax=ax,
    )
    ax.set_title("Numeric Feature Correlation Matrix (Seaborn)", color=PALETTE["text"], fontsize=12, fontweight="bold", pad=12)
    ax.tick_params(colors=PALETTE["text_muted"], labelsize=9)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    cbar = ax.collections[0].colorbar
    if cbar:
        cbar.ax.tick_params(colors=PALETTE["text_muted"], labelsize=8)
    fig.tight_layout()
    return fig


def plot_numeric_kde_mpl(df: pd.DataFrame, col: str) -> plt.Figure:
    """Seaborn + Matplotlib KDE density comparison for Churned vs. Retained."""
    fig, ax = plt.subplots(figsize=(7.2, 4.2), facecolor=PALETTE["card"])
    ax.set_facecolor(PALETTE["card"])

    sub = df[[col, "__churn_binary__"]].dropna()
    retained_vals = pd.to_numeric(sub.loc[sub["__churn_binary__"] == 0, col], errors="coerce").dropna()
    churned_vals = pd.to_numeric(sub.loc[sub["__churn_binary__"] == 1, col], errors="coerce").dropna()

    if len(retained_vals) > 2:
        sns.kdeplot(retained_vals, ax=ax, fill=True, alpha=0.30, linewidth=2.2, color=PALETTE["blue"], label="Retained")
    if len(churned_vals) > 2:
        sns.kdeplot(churned_vals, ax=ax, fill=True, alpha=0.30, linewidth=2.2, color=PALETTE["red"], label="Churned")

    ax.set_title(f"{col} Density Distribution (Matplotlib + Seaborn)", color=PALETTE["text"], fontsize=12, fontweight="bold")
    ax.set_xlabel(col, color=PALETTE["text_muted"], fontsize=10)
    ax.set_ylabel("Density", color=PALETTE["text_muted"], fontsize=10)
    ax.tick_params(colors=PALETTE["text_muted"], labelsize=9)
    ax.grid(color=PALETTE["border"], linestyle="--", linewidth=0.5, alpha=0.6)
    for spine in ax.spines.values():
        spine.set_color(PALETTE["border"])
    leg = ax.legend(facecolor=PALETTE["card_alt"], edgecolor=PALETTE["border"], labelcolor=PALETTE["text"])
    if leg:
        leg.get_frame().set_alpha(0.9)
    fig.tight_layout()
    return fig


def plot_confusion_matrix_mpl(cm: np.ndarray, model_name: str) -> plt.Figure:
    """Seaborn + Matplotlib confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(4.8, 4.0), facecolor=PALETTE["card"])
    ax.set_facecolor(PALETTE["card"])

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=sns.color_palette("blend:#17243D,#8B5CF6", as_cmap=True),
        cbar=False,
        linewidths=1.0,
        linecolor=PALETTE["border"],
        xticklabels=["Pred: Retained", "Pred: Churned"],
        yticklabels=["Actual: Retained", "Actual: Churned"],
        annot_kws={"size": 12, "weight": "bold", "color": PALETTE["text"]},
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {model_name}", color=PALETTE["text"], fontsize=11, fontweight="bold", pad=10)
    ax.tick_params(colors=PALETTE["text_muted"], labelsize=9)
    fig.tight_layout()
    return fig
