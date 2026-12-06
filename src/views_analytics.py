"""Executive Overview, EDA & Statistical Lab, and SQL Analytics Studio views."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.charts import (
    plot_churn_donut,
    plot_correlation_heatmap_mpl,
    plot_numeric_distribution_plotly,
    plot_numeric_kde_mpl,
    plot_revenue_risk_by_segment,
    plot_segment_churn_bar,
    plot_tenure_cohort_curve,
)
from src.data_engine import DatasetSchema, compute_kpis
from src.retention_engine import score_customer_base
from src.sql_engine import (
    build_curated_queries,
    build_sqlite_connection,
    get_table_schema,
    run_sql_query,
)
from src.stats_engine import (
    compute_numeric_correlation,
    compute_segment_churn_breakdown,
)
from src.ui_components import render_kpi_card, render_page_header


def _apply_overview_filters(df: pd.DataFrame, schema: DatasetSchema) -> pd.DataFrame:
    """Render compact interactive cross-filters for Executive Overview."""
    filter_candidates = [
        c for c in ("Contract", "InternetService", "PaymentMethod") if c in schema.categorical_cols
    ]
    if not filter_candidates:
        filter_candidates = schema.categorical_cols[:3]

    if not filter_candidates and not schema.tenure_col:
        return df

    with st.expander("Interactive Cohort Filters", expanded=False):
        cols = st.columns(min(4, len(filter_candidates) + (1 if schema.tenure_col else 0)))
        filtered = df.copy()
        idx = 0
        for col in filter_candidates[:3]:
            options = sorted(filtered[col].dropna().astype(str).unique().tolist())
            selected = cols[idx].multiselect(col, options=options, default=[], key=f"ov_filter_{col}")
            if selected:
                filtered = filtered[filtered[col].astype(str).isin(selected)]
            idx += 1

        if schema.tenure_col and idx < len(cols):
            ten_series = pd.to_numeric(df[schema.tenure_col], errors="coerce").dropna()
            if not ten_series.empty and float(ten_series.max()) > float(ten_series.min()):
                t_min, t_max = float(ten_series.min()), float(ten_series.max())
                sel_range = cols[idx].slider(
                    f"{schema.tenure_col} Range",
                    min_value=t_min,
                    max_value=t_max,
                    value=(t_min, t_max),
                    key="ov_filter_tenure",
                )
                ten_col_vals = pd.to_numeric(filtered[schema.tenure_col], errors="coerce")
                filtered = filtered[(ten_col_vals >= sel_range[0]) & (ten_col_vals <= sel_range[1])]
    return filtered


def render_executive_overview(
    df: pd.DataFrame,
    schema: DatasetSchema,
    dataset_name: str,
    ml_bundle: dict[str, Any] | None,
) -> None:
    """Render Executive Overview dashboard with real-time KPIs, cohort charts, and high-risk watchlist."""
    filtered_df = _apply_overview_filters(df, schema)
    kpis = compute_kpis(filtered_df, schema)

    badge = f"{dataset_name} • {len(filtered_df):,} / {len(df):,} Customers"
    render_page_header(
        "Executive Churn & Revenue Overview",
        "Real-time customer attrition telemetry, revenue exposure, and predictive watchlist.",
        badge_text=badge,
    )

    if filtered_df.empty:
        st.warning("No records match the current filter selection. Clear one or more filters above.")
        return

    # Row 1: 5 KPI Cards
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card(
            "Total Customers",
            f"{kpis['total_customers']:,}",
            f"{kpis['retained_customers']:,} retained",
            delta_tone="good",
        )
    with c2:
        rate = kpis["churn_rate"]
        tone = "bad" if rate >= 25 else ("warn" if rate >= 15 else "good")
        render_kpi_card(
            "Churn Rate",
            f"{rate:.1f}%",
            f"{kpis['churned_customers']:,} churned accounts",
            delta_tone=tone,
            highlight=True,
        )
    with c3:
        render_kpi_card(
            "Retention Rate",
            f"{kpis['retention_rate']:.1f}%",
            f"Target: {schema.target_col} = {schema.positive_label}",
            delta_tone="good",
        )
    with c4:
        if kpis["mrr_at_risk"] is not None:
            mrr_pct = (kpis["mrr_at_risk"] / kpis["total_mrr"] * 100.0) if kpis["total_mrr"] else 0.0
            render_kpi_card(
                "Monthly Revenue at Risk",
                f"${kpis['mrr_at_risk']:,.0f}",
                f"{mrr_pct:.1f}% of ${kpis['total_mrr']:,.0f} MRR",
                delta_tone="bad",
                highlight=True,
            )
        else:
            render_kpi_card(
                "Active Features",
                f"{len(schema.numeric_cols) + len(schema.categorical_cols)}",
                "No monthly revenue column mapped",
                delta_tone="neutral",
            )
    with c5:
        if kpis["annual_revenue_at_risk"] is not None:
            avg_c = kpis["avg_monthly_churned"] or 0.0
            render_kpi_card(
                "Annual Revenue at Risk",
                f"${kpis['annual_revenue_at_risk']:,.0f}",
                f"Avg churned bill: ${avg_c:,.2f}/mo",
                delta_tone="warn",
            )
        elif kpis["avg_tenure"] is not None:
            render_kpi_card(
                f"Avg {schema.tenure_col}",
                f"{kpis['avg_tenure']:.1f}",
                f"Churned: {kpis['avg_tenure_churned']:.1f} vs Retained: {kpis['avg_tenure_retained']:.1f}",
                delta_tone="warn",
            )
        else:
            render_kpi_card("Numeric Features", f"{len(schema.numeric_cols)}", f"{len(schema.categorical_cols)} categorical", "neutral")

    st.markdown("<div style='height: 14px'></div>", unsafe_allow_html=True)

    # Row 2: Donut + Primary Segment Breakdown
    col_left, col_right = st.columns([1.0, 1.5])
    with col_left:
        st.plotly_chart(plot_churn_donut(kpis), use_container_width=True)
    with col_right:
        if schema.categorical_cols:
            default_seg = "Contract" if "Contract" in schema.categorical_cols else schema.categorical_cols[0]
            seg_col = st.selectbox(
                "Segment Breakdown Dimension",
                options=schema.categorical_cols,
                index=schema.categorical_cols.index(default_seg),
                key="ov_seg_select",
            )
            seg_df = compute_segment_churn_breakdown(filtered_df, seg_col, schema)
            st.plotly_chart(plot_segment_churn_bar(seg_df, seg_col), use_container_width=True)
        else:
            st.info("No categorical segment columns available in this dataset.")

    # Row 3: Tenure Cohort Curve & Revenue Risk by Segment (if applicable)
    row3_left, row3_right = st.columns(2)
    with row3_left:
        if schema.tenure_col and schema.tenure_col in filtered_df.columns:
            st.plotly_chart(plot_tenure_cohort_curve(filtered_df, schema.tenure_col), use_container_width=True)
        elif schema.numeric_cols:
            num_pick = schema.numeric_cols[0]
            st.plotly_chart(plot_numeric_distribution_plotly(filtered_df, num_pick), use_container_width=True)
    with row3_right:
        if schema.monthly_revenue_col and schema.categorical_cols:
            rev_seg_default = "InternetService" if "InternetService" in schema.categorical_cols else schema.categorical_cols[0]
            seg_rev_df = compute_segment_churn_breakdown(filtered_df, rev_seg_default, schema)
            st.plotly_chart(plot_revenue_risk_by_segment(seg_rev_df, rev_seg_default), use_container_width=True)
        elif len(schema.categorical_cols) > 1:
            alt_seg = schema.categorical_cols[1]
            st.plotly_chart(
                plot_segment_churn_bar(compute_segment_churn_breakdown(filtered_df, alt_seg, schema), alt_seg),
                use_container_width=True,
            )

    # Row 4: Top High-Risk Customer Watchlist
    if ml_bundle:
        best_model = ml_bundle["best_model_name"]
        scored = score_customer_base(filtered_df, schema, ml_bundle["pipelines"][best_model], ml_bundle["feature_cols"])
        st.subheader(f"High-Risk Customer Watchlist ({best_model})")
        display_cols = []
        if schema.id_col and schema.id_col in scored.columns:
            display_cols.append(schema.id_col)
        for c in ("Contract", "InternetService", schema.tenure_col, schema.monthly_revenue_col):
            if c and c in scored.columns and c not in display_cols:
                display_cols.append(c)
        if len(display_cols) < 4:
            for c in schema.categorical_cols + schema.numeric_cols:
                if c not in display_cols:
                    display_cols.append(c)
                if len(display_cols) >= 5:
                    break
        display_cols += ["churn_risk_pct", "risk_tier"]
        if schema.monthly_revenue_col:
            display_cols.append("expected_annual_loss")
        display_cols.append(schema.target_col)

        watchlist = scored.sort_values("churn_probability", ascending=False).head(15)[display_cols]
        st.dataframe(watchlist, use_container_width=True, hide_index=True)


def render_eda_and_stats(
    df: pd.DataFrame,
    schema: DatasetSchema,
    cat_tests: pd.DataFrame,
    num_tests: pd.DataFrame,
) -> None:
    """Render Exploratory Data Analysis & SciPy Statistical Testing Lab."""
    render_page_header(
        "Exploratory Data Analysis & Statistical Lab",
        "Interactive segment breakdowns, Matplotlib/Seaborn density diagnostics, and SciPy hypothesis testing.",
        badge_text="SciPy + Seaborn + Plotly",
    )

    tab_seg, tab_num, tab_stat = st.tabs(
        ["Categorical Segment Explorer", "Numeric Distributions (Seaborn & Plotly)", "Statistical Hypothesis Tests (SciPy)"]
    )

    with tab_seg:
        if not schema.categorical_cols:
            st.info("No categorical columns available for segment analysis.")
        else:
            selected_cat = st.selectbox("Select Categorical Feature", schema.categorical_cols, key="eda_cat_col")
            seg_df = compute_segment_churn_breakdown(df, selected_cat, schema)
            c1, c2 = st.columns([1.25, 1.0])
            with c1:
                st.plotly_chart(plot_segment_churn_bar(seg_df, selected_cat), use_container_width=True)
            with c2:
                st.markdown("**Segment Churn & Revenue Breakdown**")
                fmt_df = seg_df.copy()
                fmt_df["churn_rate_pct"] = fmt_df["churn_rate_pct"].round(2)
                fmt_df["share_of_churn_pct"] = fmt_df["share_of_churn_pct"].round(2)
                if "mrr_at_risk" in fmt_df.columns:
                    fmt_df["mrr_at_risk"] = fmt_df["mrr_at_risk"].round(2)
                    fmt_df["avg_monthly_charge"] = fmt_df["avg_monthly_charge"].round(2)
                st.dataframe(fmt_df, use_container_width=True, hide_index=True)

            if not cat_tests.empty and selected_cat in cat_tests["Feature"].values:
                row = cat_tests.loc[cat_tests["Feature"] == selected_cat].iloc[0]
                cramers_v = row["Cramer's V"]
                st.info(
                    f"Chi-Square Test for `{selected_cat}`: χ² = {row['Chi2 Statistic']:.2f} "
                    f"(dof = {row['DoF']}), p = {row['p-value']:.2e}, Cramér's V = {cramers_v:.4f} "
                    f"({row['Association']} association)."
                )

    with tab_num:
        if not schema.numeric_cols:
            st.info("No numeric feature columns detected in this dataset.")
        else:
            selected_num = st.selectbox("Select Numeric Feature", schema.numeric_cols, key="eda_num_col")
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(plot_numeric_distribution_plotly(df, selected_num), use_container_width=True)
            with c2:
                fig_kde = plot_numeric_kde_mpl(df, selected_num)
                st.pyplot(fig_kde, use_container_width=True)

            if not num_tests.empty and selected_num in num_tests["Feature"].values:
                row = num_tests.loc[num_tests["Feature"] == selected_num].iloc[0]
                cohens_d = row["Cohen's d"]
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Churned Mean", f"{row['Churned Mean']:,.2f}")
                m2.metric("Retained Mean", f"{row['Retained Mean']:,.2f}")
                m3.metric("Cohen's d", f"{cohens_d:.3f}", row["Effect Size"])
                m4.metric("Mann-Whitney p", f"{row['MW p-value']:.2e}")

    with tab_stat:
        c_heat, c_note = st.columns([1.3, 1.0])
        with c_heat:
            corr_method = st.radio("Correlation Method", ["pearson", "spearman"], horizontal=True, key="corr_method")
            corr_df = compute_numeric_correlation(df, schema, method=corr_method)
            st.pyplot(plot_correlation_heatmap_mpl(corr_df), use_container_width=True)
        with c_note:
            st.markdown("#### Statistical Significance Summary")
            sig_cats = int(cat_tests["Significant (p < 0.05)"].sum()) if not cat_tests.empty else 0
            sig_nums = int(num_tests["Significant (p < 0.05)"].sum()) if not num_tests.empty else 0
            st.markdown(
                f"- **Significant Categorical Features (α = 0.05)**: `{sig_cats}` of `{len(cat_tests)}`\n"
                f"- **Significant Numerical Features (α = 0.05)**: `{sig_nums}` of `{len(num_tests)}`"
            )
            if not cat_tests.empty:
                top_c = cat_tests.iloc[0]
                top_cv = top_c["Cramer's V"]
                st.success(
                    f"Strongest Categorical Driver: **{top_c['Feature']}** "
                    f"(Cramér's V = {top_cv:.3f}, p = {top_c['p-value']:.2e})"
                )
            if not num_tests.empty:
                top_n = num_tests.iloc[0]
                top_cd = top_n["Cohen's d"]
                st.success(
                    f"Strongest Numeric Driver: **{top_n['Feature']}** "
                    f"(Cohen's d = {top_cd:.3f}, p = {top_n['MW p-value']:.2e})"
                )

        st.markdown("#### Categorical Chi-Square & Cramér's V Table")
        if cat_tests.empty:
            st.info("No eligible categorical features for Chi-Square testing.")
        else:
            st.dataframe(cat_tests, use_container_width=True, hide_index=True)

        st.markdown("#### Numerical Mann-Whitney U & Welch's t-test Table")
        if num_tests.empty:
            st.info("No eligible numerical features for group comparison tests.")
        else:
            st.dataframe(num_tests, use_container_width=True, hide_index=True)


def render_sql_studio(df: pd.DataFrame, schema: DatasetSchema, fingerprint: str) -> None:
    """Render SQLite Analytics Studio with curated enterprise queries and interactive SQL editor."""
    render_page_header(
        "SQL Analytics Studio (SQLite)",
        "Query the live cleaned dataset (`customers` table) using curated enterprise SQL or custom SELECT statements.",
        badge_text="SQLite Read-Only Engine",
    )

    if st.session_state.get("sql_conn_fp") != fingerprint:
        st.session_state["sql_conn"] = build_sqlite_connection(df, table_name="customers")
        st.session_state["sql_conn_fp"] = fingerprint

    conn = st.session_state["sql_conn"]
    curated = build_curated_queries(schema, table_name="customers")

    col_left, col_right = st.columns([1.0, 2.0])
    with col_left:
        st.markdown("#### Curated Business Queries")
        query_names = list(curated.keys())
        chosen_name = st.selectbox("Select Analytical Query", query_names, key="sql_preset_select")
        st.caption(curated[chosen_name]["description"])
        if st.button("Load Preset into Editor", type="secondary", use_container_width=True):
            st.session_state["sql_editor_text"] = curated[chosen_name]["sql"]

        with st.expander("SQLite Table Schema (`customers`)", expanded=False):
            schema_df = get_table_schema(conn, "customers")[["cid", "name", "type"]]
            st.dataframe(schema_df, use_container_width=True, hide_index=True)

    with col_right:
        default_sql = curated[chosen_name]["sql"]
        if "sql_editor_text" not in st.session_state or st.session_state.get("sql_last_fp") != fingerprint:
            st.session_state["sql_editor_text"] = default_sql
            st.session_state["sql_last_fp"] = fingerprint

        sql_input = st.text_area(
            "SQL Query Editor (SELECT / WITH only)",
            value=st.session_state["sql_editor_text"],
            height=210,
            key="sql_textarea_widget",
        )
        st.session_state["sql_editor_text"] = sql_input

        run_col1, run_col2 = st.columns([1, 3])
        with run_col1:
            execute_clicked = st.button("Execute SQL", type="primary", use_container_width=True)

        if execute_clicked or "sql_last_result" not in st.session_state or st.session_state.get("sql_res_fp") != fingerprint:
            try:
                res_df, elapsed_ms = run_sql_query(conn, st.session_state["sql_editor_text"])
                st.session_state["sql_last_result"] = res_df
                st.session_state["sql_last_ms"] = elapsed_ms
                st.session_state["sql_last_err"] = None
                st.session_state["sql_res_fp"] = fingerprint
            except Exception as exc:
                st.session_state["sql_last_err"] = str(exc)

        if st.session_state.get("sql_last_err"):
            st.error(f"SQL Error: {st.session_state['sql_last_err']}")
        elif "sql_last_result" in st.session_state:
            res_df = st.session_state["sql_last_result"]
            ms = st.session_state.get("sql_last_ms", 0.0)
            st.caption(f"Returned **{len(res_df):,}** rows in **{ms:.2f} ms**.")
            st.dataframe(res_df, use_container_width=True, hide_index=True)
            csv_bytes = res_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download SQL Result CSV",
                data=csv_bytes,
                file_name="churniq_sql_result.csv",
                mime="text/csv",
            )
