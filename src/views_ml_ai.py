"""ML Modeling Lab, Risk Predictor & Retention Strategy, AI Assistant, and Data Manager views."""

from __future__ import annotations

import html
import json
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.ai_assistant import build_analytics_context, query_llm_provider, resolve_api_key
from src.charts import (
    plot_confusion_matrix_mpl,
    plot_feature_importance_bar,
    plot_pr_curves,
    plot_risk_tier_distribution,
    plot_roc_curves,
)
from src.config import SUPPORTED_LLM_PROVIDERS
from src.data_engine import DataQualityReport, DatasetSchema, compute_kpis
from src.ml_engine import predict_single, save_model_bundle, train_and_evaluate_models
from src.retention_engine import (
    generate_customer_retention_plan,
    score_customer_base,
    summarize_risk_portfolio,
)
from src.ui_components import render_kpi_card, render_page_header, render_risk_pill


def render_ml_lab(
    df: pd.DataFrame,
    schema: DatasetSchema,
    fingerprint: str,
    ml_bundle: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Render ML Modeling & Evaluation Lab comparing 4 Scikit-learn algorithms."""
    render_page_header(
        "ML Modeling & Evaluation Lab",
        "Train, benchmark, and persist Scikit-learn churn prediction pipelines with Joblib.",
        badge_text="4 Models • Stratified Validation",
    )

    with st.expander("Model Training & Validation Configuration", expanded=ml_bundle is None):
        c1, c2, c3, c4 = st.columns([1.2, 1.0, 1.2, 1.0])
        test_pct = c1.slider("Test Split (%)", min_value=10, max_value=40, value=int(st.session_state.get("ml_test_pct", 20)), step=5)
        seed = c2.number_input("Random Seed", min_value=0, max_value=9999, value=int(st.session_state.get("ml_seed", 42)), step=1)
        balanced = c3.checkbox(
            "Balanced Class Weights",
            value=bool(st.session_state.get("ml_balanced", False)),
            help="Adjusts Logistic Regression, Decision Tree, and Random Forest weights for class imbalance.",
        )
        retrain = c4.button("Train / Retrain Models", type="primary", use_container_width=True)

        st.session_state["ml_test_pct"] = test_pct
        st.session_state["ml_seed"] = int(seed)
        st.session_state["ml_balanced"] = balanced

    if retrain or ml_bundle is None:
        with st.spinner("Training Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting..."):
            try:
                ml_bundle = train_and_evaluate_models(
                    df=df,
                    schema=schema,
                    test_size=test_pct / 100.0,
                    random_state=int(seed),
                    balanced_weights=balanced,
                )
                bundle_path = save_model_bundle(ml_bundle, fingerprint=fingerprint)
                ml_bundle["saved_path"] = str(bundle_path)
                st.session_state["ml_bundle"] = ml_bundle
                st.session_state["ml_bundle_fp"] = fingerprint
                st.success(f"Models trained & persisted via Joblib (`{bundle_path.name}`).")
            except Exception as exc:
                st.error(f"Model training error: {exc}")
                return None

    metrics_df = ml_bundle["metrics_df"]
    best_name = ml_bundle["best_model_name"]
    best_row = metrics_df.loc[metrics_df["Model"] == best_name].iloc[0]

    # Champion KPIs
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Champion Model", best_name, f"Train: {ml_bundle['train_rows']:,} | Test: {ml_bundle['test_rows']:,}", "good", highlight=True)
    with k2:
        render_kpi_card("Best ROC-AUC", f"{best_row['ROC-AUC']:.4f}", "Discrimination strength", "good")
    with k3:
        render_kpi_card("Best PR-AUC", f"{best_row['PR-AUC']:.4f}", "Positive-class precision/recall", "good")
    with k4:
        render_kpi_card("F1-Score", f"{best_row['F1-Score']:.4f}", f"Precision: {best_row['Precision']:.3f}", "neutral")
    with k5:
        render_kpi_card("Recall (Sensitivity)", f"{best_row['Recall']:.4f}", f"Accuracy: {best_row['Accuracy']:.3f}", "neutral")

    st.markdown("<div style='height: 12px'></div>", unsafe_allow_html=True)
    st.markdown("#### Model Comparison Leaderboard")
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    # ROC + PR curves
    c_roc, c_pr = st.columns(2)
    with c_roc:
        st.plotly_chart(plot_roc_curves(ml_bundle["roc_curves"]), use_container_width=True)
    with c_pr:
        st.plotly_chart(plot_pr_curves(ml_bundle["pr_curves"]), use_container_width=True)

    # Deep-dive model inspector
    st.markdown("#### Model Diagnostics & Feature Drivers")
    inspect_model = st.selectbox(
        "Inspect Model",
        options=metrics_df["Model"].tolist(),
        index=0,
        key="ml_inspect_model",
    )
    c_cm, c_imp = st.columns([1.0, 1.4])
    with c_cm:
        cm = ml_bundle["confusion_matrices"][inspect_model]
        st.pyplot(plot_confusion_matrix_mpl(cm, inspect_model), use_container_width=True)
    with c_imp:
        imp_mode = st.radio(
            "Feature Importance Granularity",
            ["Source Feature (Aggregated)", "Encoded Feature Level"],
            horizontal=True,
            key="ml_imp_mode",
        )
        imp_dict = ml_bundle["feature_importances"][inspect_model]
        imp_df = imp_dict["grouped"] if imp_mode.startswith("Source") else imp_dict["detail"]
        st.plotly_chart(plot_feature_importance_bar(imp_df, f"Top Churn Drivers — {inspect_model}"), use_container_width=True)

    return ml_bundle


def render_predictor_and_retention(
    df: pd.DataFrame,
    schema: DatasetSchema,
    ml_bundle: dict[str, Any] | None,
) -> None:
    """Render Single Customer Predictor and Portfolio Risk Scoring & Retention Playbook."""
    render_page_header(
        "Risk Predictor & Retention Playbook",
        "Predict individual customer churn risk, quantify revenue exposure, and prioritize retention interventions.",
        badge_text="Predictive Scoring + Strategy",
    )

    if not ml_bundle:
        st.warning("Train the ML models in the **ML Modeling Lab** first to unlock predictive risk scoring.")
        return

    model_names = ml_bundle["metrics_df"]["Model"].tolist()
    selected_model = st.selectbox("Active Prediction Model", options=model_names, index=0, key="pred_model_select")
    pipeline = ml_bundle["pipelines"][selected_model]
    feature_cols = ml_bundle["feature_cols"]
    grouped_imp = ml_bundle["feature_importances"][selected_model]["grouped"]

    tab_single, tab_batch = st.tabs(["Single Customer Churn Simulator", "Portfolio Risk Scoring & Action List"])

    with tab_single:
        st.caption("Inputs are dynamically generated from the active dataset schema and initialized to median/mode values.")
        with st.form("single_customer_predict_form"):
            input_values: dict[str, Any] = {}
            cols_per_row = 3
            for i in range(0, len(feature_cols), cols_per_row):
                row_cols = st.columns(cols_per_row)
                for j, feat in enumerate(feature_cols[i : i + cols_per_row]):
                    with row_cols[j]:
                        if feat in schema.numeric_cols:
                            series = pd.to_numeric(df[feat], errors="coerce").dropna()
                            min_v = float(series.min()) if not series.empty else 0.0
                            max_v = float(series.max()) if not series.empty else 100.0
                            med_v = float(series.median()) if not series.empty else 0.0
                            is_int = bool(pd.api.types.is_integer_dtype(df[feat]))
                            if is_int and max_v - min_v <= 5:
                                input_values[feat] = st.number_input(
                                    feat,
                                    min_value=int(min_v),
                                    max_value=int(max_v),
                                    value=int(round(med_v)),
                                    step=1,
                                )
                            else:
                                step = 1.0 if is_int else max(round((max_v - min_v) / 100.0, 2), 0.1)
                                input_values[feat] = st.number_input(
                                    feat,
                                    min_value=float(min_v),
                                    max_value=float(max_v * 1.5) if max_v > 0 else 100.0,
                                    value=float(round(med_v, 2)),
                                    step=step,
                                )
                        else:
                            options = sorted(df[feat].dropna().astype(str).unique().tolist())
                            if not options:
                                options = ["Unknown"]
                            mode_val = str(df[feat].mode().iloc[0]) if not df[feat].mode().empty else options[0]
                            default_idx = options.index(mode_val) if mode_val in options else 0
                            input_values[feat] = st.selectbox(feat, options=options, index=default_idx)

            submitted = st.form_submit_button("Predict Churn Risk & Generate Retention Plan", type="primary")

        if submitted or "last_single_pred" not in st.session_state:
            # Build default prediction on first load or submission
            if not submitted:
                default_rec = {}
                for feat in feature_cols:
                    if feat in schema.numeric_cols:
                        default_rec[feat] = float(pd.to_numeric(df[feat], errors="coerce").median())
                    else:
                        default_rec[feat] = str(df[feat].mode().iloc[0]) if not df[feat].mode().empty else "Unknown"
                active_rec = default_rec
            else:
                active_rec = input_values

            prob = predict_single(pipeline, active_rec, feature_cols)
            plan = generate_customer_retention_plan(
                customer_record=active_rec,
                prob=prob,
                schema=schema,
                reference_df=df,
                grouped_importance=grouped_imp,
            )
            st.session_state["last_single_pred"] = (active_rec, prob, plan)

        active_rec, prob, plan = st.session_state["last_single_pred"]
        tier = plan["risk_tier"]

        st.markdown("<div style='height: 8px'></div>", unsafe_allow_html=True)
        r1, r2, r3 = st.columns(3)
        with r1:
            tone = "bad" if prob >= 0.70 else ("warn" if prob >= 0.40 else "good")
            render_kpi_card("Predicted Churn Probability", f"{prob*100:.1f}%", f"Model: {selected_model}", tone, highlight=True)
        with r2:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Assigned Risk Tier</div>
                    <div style="margin: 8px 0;">{render_risk_pill(tier)}</div>
                    <div class="kpi-delta">Thresholds: High ≥70% | Med 40-69%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r3:
            if schema.monthly_revenue_col and schema.monthly_revenue_col in active_rec:
                mrr_val = float(active_rec[schema.monthly_revenue_col])
                exp_ann = mrr_val * prob * 12.0
                render_kpi_card("Expected Annual Loss", f"${exp_ann:,.2f}", f"Monthly Bill: ${mrr_val:,.2f}", "warn")
            else:
                render_kpi_card("Retention Priority", "Immediate" if tier == "High Risk" else ("Proactive" if tier == "Medium Risk" else "Monitor"), "Based on predicted risk score", "neutral")

        st.markdown("<div style='height: 12px'></div>", unsafe_allow_html=True)
        c_drv, c_act = st.columns(2)
        with c_drv:
            st.markdown("#### Key Contributing Risk Factors")
            for d in plan["drivers"]:
                st.markdown(f"- {d}")
        with c_act:
            st.markdown("#### Recommended Retention Strategies")
            for act in plan["actions"]:
                st.markdown(
                    f"""
                    <div class="action-card">
                        <div class="action-title">{html.escape(act['title'])} • <span style="color:#8B5CF6">{html.escape(act['priority'])} Priority</span></div>
                        <div class="action-detail">{html.escape(act['detail'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with tab_batch:
        scored_df = score_customer_base(df, schema, pipeline, feature_cols)
        portfolio = summarize_risk_portfolio(scored_df, schema)

        p1, p2, p3, p4 = st.columns(4)
        with p1:
            render_kpi_card(
                "High-Risk Customers",
                f"{portfolio['high_risk_count']:,}",
                f"{portfolio['high_risk_share_pct']:.1f}% of total base",
                "bad",
                highlight=True,
            )
        with p2:
            render_kpi_card("Medium-Risk Customers", f"{portfolio['medium_risk_count']:,}", "40% - 69.9% probability", "warn")
        with p3:
            render_kpi_card("Low-Risk Customers", f"{portfolio['low_risk_count']:,}", "< 40% probability", "good")
        with p4:
            if portfolio["expected_annual_loss_total"] is not None:
                render_kpi_card(
                    "Expected Annual Loss",
                    f"${portfolio['expected_annual_loss_total']:,.0f}",
                    f"High-Risk MRR: ${portfolio['high_risk_mrr']:,.0f}/mo",
                    "bad",
                )
            else:
                render_kpi_card("Mean Churn Probability", f"{portfolio['avg_churn_prob_pct']:.1f}%", f"Model: {selected_model}", "neutral")

        st.markdown("<div style='height: 12px'></div>", unsafe_allow_html=True)
        c_chart, c_tbl = st.columns([1.0, 1.5])
        with c_chart:
            st.plotly_chart(plot_risk_tier_distribution(scored_df, schema), use_container_width=True)
        with c_tbl:
            tier_filter = st.multiselect(
                "Filter Risk Tiers",
                options=["High Risk", "Medium Risk", "Low Risk"],
                default=["High Risk", "Medium Risk"],
                key="batch_tier_filter",
            )
            filtered_scored = scored_df[scored_df["risk_tier"].isin(tier_filter)] if tier_filter else scored_df
            filtered_scored = filtered_scored.sort_values("churn_probability", ascending=False)

            show_cols = []
            if schema.id_col and schema.id_col in filtered_scored.columns:
                show_cols.append(schema.id_col)
            for c in (schema.tenure_col, schema.monthly_revenue_col):
                if c and c in filtered_scored.columns and c not in show_cols:
                    show_cols.append(c)
            for c in schema.categorical_cols[:3]:
                if c not in show_cols:
                    show_cols.append(c)
            show_cols += ["churn_risk_pct", "risk_tier"]
            if schema.monthly_revenue_col:
                show_cols.append("expected_annual_loss")

            st.dataframe(filtered_scored[show_cols].head(200), use_container_width=True, hide_index=True)
            export_bytes = filtered_scored[show_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                "Export Filtered Risk Action List (CSV)",
                data=export_bytes,
                file_name="churniq_high_risk_action_list.csv",
                mime="text/csv",
            )


def render_ai_assistant(
    df: pd.DataFrame,
    schema: DatasetSchema,
    cat_tests: pd.DataFrame,
    num_tests: pd.DataFrame,
    ml_bundle: dict[str, Any] | None,
    dataset_name: str,
) -> None:
    """Render AI Analytics Assistant with configurable LLM provider and rule-based fallback."""
    render_page_header(
        "AI Analytics Assistant",
        "Ask business questions grounded in your live dataset metrics, SciPy tests, and ML predictions.",
        badge_text="Configurable LLM + Rule-Based Engine",
    )

    kpis = compute_kpis(df, schema)
    risk_summary: dict[str, Any] = {}
    if ml_bundle:
        best_model = ml_bundle["best_model_name"]
        scored = score_customer_base(df, schema, ml_bundle["pipelines"][best_model], ml_bundle["feature_cols"])
        risk_summary = summarize_risk_portfolio(scored, schema)

    context = build_analytics_context(
        df=df,
        schema=schema,
        kpis=kpis,
        cat_tests=cat_tests,
        num_tests=num_tests,
        ml_bundle=ml_bundle,
        risk_summary=risk_summary,
        dataset_name=dataset_name,
    )

    with st.expander("LLM Provider & Security Settings", expanded=False):
        p_col, m_col, k_col = st.columns([1.4, 1.0, 1.4])
        provider_label = p_col.selectbox(
            "AI Backend Provider",
            options=list(SUPPORTED_LLM_PROVIDERS.keys()),
            index=0,
            key="ai_provider_label",
        )
        default_model = SUPPORTED_LLM_PROVIDERS[provider_label]["default_model"]
        model_name = m_col.text_input("Model Name", value=default_model, key=f"ai_model_{provider_label}")
        api_key = k_col.text_input(
            "API Key (kept in memory only)",
            type="password",
            value="",
            placeholder="Optional — falls back to env var or Rule-Based Engine",
            key="ai_api_key_input",
        )
        custom_base = ""
        if SUPPORTED_LLM_PROVIDERS[provider_label]["id"] == "openai_compatible":
            custom_base = st.text_input(
                "Custom OpenAI-Compatible Base URL",
                value="https://api.openai.com/v1",
                key="ai_custom_base_url",
            )
        has_key = bool(resolve_api_key(provider_label, api_key))
        if SUPPORTED_LLM_PROVIDERS[provider_label]["id"] == "rule_based":
            st.info("Using built-in deterministic Rule-Based Analytics Engine powered by live dataset metrics.")
        elif has_key:
            st.success(f"API key detected for {provider_label}. Responses will use `{model_name}`.")
        else:
            st.warning("No API key set in input or environment variables — queries will use Rule-Based fallback.")

    with st.expander("Inspect Live Analytics Context Snapshot (JSON)", expanded=False):
        st.code(json.dumps(context, indent=2, default=str)[:4500], language="json")

    st.markdown("**Quick Executive Prompts**")
    quick_prompts = [
        "Give me an executive churn summary.",
        "What are the top statistical churn drivers?",
        "How much revenue is at risk?",
        "Compare ML model performance.",
        "Recommend top retention strategies.",
    ]
    q_cols = st.columns(len(quick_prompts))
    triggered_prompt: str | None = None
    for idx, qp in enumerate(quick_prompts):
        if q_cols[idx].button(qp, key=f"qp_btn_{idx}", use_container_width=True):
            triggered_prompt = qp

    if "ai_chat_history" not in st.session_state:
        st.session_state["ai_chat_history"] = [
            {
                "role": "assistant",
                "mode": "System Ready",
                "content": (
                    f"Hello! I am **ChurnIQ AI**, connected to `{dataset_name}` "
                    f"(**{kpis['total_customers']:,}** customers, **{kpis['churn_rate']:.2f}%** churn rate). "
                    "Ask me about churn drivers, revenue at risk, SciPy hypothesis tests, ML models, or retention strategies."
                ),
            }
        ]

    for msg in st.session_state["ai_chat_history"]:
        with st.chat_message(msg["role"]):
            if msg.get("mode"):
                st.caption(f"Source: {msg['mode']}")
            st.markdown(msg["content"])

    user_q = st.chat_input("Ask ChurnIQ AI about your customer churn analytics...")
    active_q = triggered_prompt or user_q
    if active_q:
        st.session_state["ai_chat_history"].append({"role": "user", "content": active_q})
        with st.chat_message("user"):
            st.markdown(active_q)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing live metrics..."):
                answer, mode_used = query_llm_provider(
                    provider_label=provider_label,
                    api_key=api_key,
                    model_name=model_name,
                    question=active_q,
                    context=context,
                    custom_base_url=custom_base,
                )
            st.caption(f"Source: {mode_used}")
            st.markdown(answer)
        st.session_state["ai_chat_history"].append({"role": "assistant", "mode": mode_used, "content": answer})


def render_data_manager(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    schema: DatasetSchema,
    report: DataQualityReport,
) -> None:
    """Render Dataset Upload, Validation, Schema Mapping Overrides, and Data Preview."""
    render_page_header(
        "Data & Schema Manager",
        "Load the IBM Telco dataset or upload any custom CSV with automatic validation and column-role mapping.",
        badge_text=f"{report.dataset_name} • {report.clean_rows:,} rows",
    )

    c_src, c_map = st.columns([1.1, 1.2])

    with c_src:
        st.markdown("#### Dataset Source")
        uploaded = st.file_uploader("Upload Custom Customer Churn CSV", type=["csv"], key="data_mgr_uploader")
        if uploaded is not None:
            if st.button("Activate Uploaded CSV", type="primary"):
                st.session_state["uploaded_file_bytes"] = uploaded.getvalue()
                st.session_state["uploaded_file_name"] = uploaded.name
                st.session_state["dataset_source_mode"] = "custom"
                st.session_state["schema_overrides"] = {}
                st.session_state.pop("ml_bundle", None)
                st.rerun()

        if st.session_state.get("dataset_source_mode") == "custom":
            if st.button("Switch Back to Built-in IBM Telco Dataset", type="secondary"):
                st.session_state["dataset_source_mode"] = "ibm"
                st.session_state["schema_overrides"] = {}
                st.session_state.pop("ml_bundle", None)
                st.rerun()

        st.markdown("#### Data Quality & Validation Report")
        q1, q2, q3 = st.columns(3)
        q1.metric("Raw Rows", f"{report.raw_rows:,}")
        q2.metric("Usable Rows", f"{report.clean_rows:,}")
        q3.metric("Duplicate Rows", f"{report.duplicate_rows:,}")

        for err in report.errors:
            st.error(err)
        for warn in report.warnings:
            st.warning(warn)
        if not report.errors and not report.warnings:
            st.success("All validation checks passed with zero data quality warnings.")

    with c_map:
        st.markdown("#### Column Role Detection & Overrides")
        st.caption(
            "Detected automatically without hardcoding IBM assumptions. Override any column role below if needed."
        )
        all_cols = list(raw_df.columns)
        none_opt = ["__none__"]

        with st.form("schema_override_form"):
            bin_opts = schema.binary_candidates if schema.binary_candidates else all_cols
            tgt_idx = bin_opts.index(schema.target_col) if schema.target_col in bin_opts else 0
            sel_target = st.selectbox("Binary Churn Target Column", options=bin_opts, index=tgt_idx)

            pos_opts = raw_df[sel_target].dropna().unique().tolist() if sel_target in raw_df.columns else ["Yes"]
            pos_idx = pos_opts.index(schema.positive_label) if schema.positive_label in pos_opts else 0
            sel_pos = st.selectbox("Positive Churn Label", options=pos_opts, index=pos_idx)

            id_opts = none_opt + all_cols
            id_idx = id_opts.index(schema.id_col) if schema.id_col in id_opts else 0
            sel_id = st.selectbox("Customer ID Column (optional)", options=id_opts, index=id_idx)

            num_opts = none_opt + [c for c in schema.numeric_cols]
            ten_idx = num_opts.index(schema.tenure_col) if schema.tenure_col in num_opts else 0
            sel_tenure = st.selectbox("Tenure Column (optional)", options=num_opts, index=ten_idx)

            rev_idx = num_opts.index(schema.monthly_revenue_col) if schema.monthly_revenue_col in num_opts else 0
            sel_mrr = st.selectbox("Monthly Revenue / Charge Column (optional)", options=num_opts, index=rev_idx)

            tot_idx = num_opts.index(schema.total_revenue_col) if schema.total_revenue_col in num_opts else 0
            sel_tot = st.selectbox("Total Revenue / LTV Column (optional)", options=num_opts, index=tot_idx)

            if st.form_submit_button("Apply Schema Mapping", type="primary"):
                st.session_state["schema_overrides"] = {
                    "target_col": sel_target,
                    "positive_label": sel_pos,
                    "id_col": sel_id,
                    "tenure_col": sel_tenure,
                    "monthly_revenue_col": sel_mrr,
                    "total_revenue_col": sel_tot,
                }
                st.session_state.pop("ml_bundle", None)
                st.rerun()

    st.markdown("#### Dataset Preview & Column Summary")
    prev_tab, schema_tab = st.tabs(["Preview (First 100 Rows)", "Column Diagnostics"])
    with prev_tab:
        display_df = clean_df.drop(columns=["__churn_binary__"], errors="ignore")
        st.dataframe(display_df.head(100), use_container_width=True, hide_index=True)
    with schema_tab:
        diag_rows = []
        for col in raw_df.columns:
            role = "Feature"
            if col == schema.target_col:
                role = "Target (Churn)"
            elif col == schema.id_col:
                role = "Customer ID"
            elif col == schema.monthly_revenue_col:
                role = "Monthly Revenue"
            elif col == schema.tenure_col:
                role = "Tenure"
            elif col == schema.total_revenue_col:
                role = "Total Revenue"
            elif col in schema.high_cardinality_cols:
                role = "Excluded (High Cardinality)"
            elif col in schema.constant_cols:
                role = "Excluded (Constant)"
            diag_rows.append(
                {
                    "Column": col,
                    "Assigned Role": role,
                    "Dtype": str(clean_df[col].dtype) if col in clean_df.columns else str(raw_df[col].dtype),
                    "Unique Values": int(clean_df[col].nunique(dropna=True)) if col in clean_df.columns else 0,
                    "Missing Values": report.missing_by_col.get(col, 0),
                }
            )
        st.dataframe(pd.DataFrame(diag_rows), use_container_width=True, hide_index=True)
