"""ChurnIQ — AI-Powered Customer Churn Analytics & Prediction Platform."""

from __future__ import annotations

import io
from typing import Any

import pandas as pd
import streamlit as st

from src.config import APP_NAME, DEFAULT_DATASET_PATH
from src.data_engine import compute_kpis, load_csv_source, prepare_dataset
from src.ml_engine import load_model_bundle, save_model_bundle, train_and_evaluate_models
from src.stats_engine import run_categorical_tests, run_numeric_tests
from src.ui_components import inject_enterprise_css, render_sidebar_brand
from src.views_analytics import render_eda_and_stats, render_executive_overview, render_sql_studio
from src.views_ml_ai import (
    render_ai_assistant,
    render_data_manager,
    render_ml_lab,
    render_predictor_and_retention,
)

st.set_page_config(
    page_title=f"{APP_NAME} — Customer Churn Analytics & Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def _load_default_csv() -> tuple[pd.DataFrame, str]:
    return load_csv_source(DEFAULT_DATASET_PATH)


@st.cache_data(show_spinner=False)
def _load_uploaded_csv(file_bytes: bytes, file_name: str) -> tuple[pd.DataFrame, str]:
    return load_csv_source(io.BytesIO(file_bytes), filename=file_name)


@st.cache_data(show_spinner=False)
def _cached_prepare(
    raw_df: pd.DataFrame,
    dataset_name: str,
    overrides_json: str,
) -> tuple[pd.DataFrame, Any, Any]:
    import json

    overrides = json.loads(overrides_json) if overrides_json else {}
    return prepare_dataset(raw_df, dataset_name=dataset_name, overrides=overrides)


@st.cache_data(show_spinner=False)
def _cached_stat_tests(clean_df: pd.DataFrame, _schema: Any, fingerprint: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    del fingerprint  # used as cache key
    return run_categorical_tests(clean_df, _schema), run_numeric_tests(clean_df, _schema)


def _ensure_ml_bundle(clean_df: pd.DataFrame, schema: Any, fingerprint: str) -> dict[str, Any] | None:
    if (
        st.session_state.get("ml_bundle") is not None
        and st.session_state.get("ml_bundle_fp") == fingerprint
    ):
        return st.session_state["ml_bundle"]

    test_size = float(st.session_state.get("ml_test_pct", 20)) / 100.0
    balanced = bool(st.session_state.get("ml_balanced", False))

    loaded = load_model_bundle(fingerprint=fingerprint, test_size=test_size, balanced_weights=balanced)
    if loaded is not None:
        st.session_state["ml_bundle"] = loaded
        st.session_state["ml_bundle_fp"] = fingerprint
        return loaded

    try:
        bundle = train_and_evaluate_models(
            df=clean_df,
            schema=schema,
            test_size=test_size,
            random_state=int(st.session_state.get("ml_seed", 42)),
            balanced_weights=balanced,
        )
        save_model_bundle(bundle, fingerprint=fingerprint)
        st.session_state["ml_bundle"] = bundle
        st.session_state["ml_bundle_fp"] = fingerprint
        return bundle
    except Exception:
        return None


def main() -> None:
    inject_enterprise_css()
    render_sidebar_brand()

    # Sidebar quick CSV upload
    with st.sidebar.expander("Dataset Source", expanded=False):
        sb_upload = st.file_uploader("Upload CSV", type=["csv"], key="sidebar_csv_uploader")
        if sb_upload is not None:
            new_bytes = sb_upload.getvalue()
            if st.session_state.get("uploaded_file_bytes") != new_bytes:
                st.session_state["uploaded_file_bytes"] = new_bytes
                st.session_state["uploaded_file_name"] = sb_upload.name
                st.session_state["dataset_source_mode"] = "custom"
                st.session_state["schema_overrides"] = {}
                st.session_state.pop("ml_bundle", None)
                st.rerun()

        if st.session_state.get("dataset_source_mode") == "custom":
            if st.button("Reset to IBM Telco Dataset", use_container_width=True):
                st.session_state["dataset_source_mode"] = "ibm"
                st.session_state["schema_overrides"] = {}
                st.session_state.pop("ml_bundle", None)
                st.rerun()

    # Load active dataset
    try:
        if st.session_state.get("dataset_source_mode") == "custom" and st.session_state.get("uploaded_file_bytes"):
            raw_df, dataset_name = _load_uploaded_csv(
                st.session_state["uploaded_file_bytes"],
                st.session_state.get("uploaded_file_name", "custom_dataset.csv"),
            )
        else:
            raw_df, dataset_name = _load_default_csv()
    except Exception as exc:
        st.error(f"Failed to load dataset: {exc}")
        st.info("Please upload a valid CSV dataset using the sidebar Dataset Source panel.")
        return

    import json

    overrides_json = json.dumps(st.session_state.get("schema_overrides", {}), sort_keys=True)
    clean_df, schema, report = _cached_prepare(raw_df, dataset_name, overrides_json)

    nav_options = [
        "Executive Overview",
        "EDA & Statistical Lab",
        "SQL Analytics Studio",
        "ML Modeling Lab",
        "Risk Predictor & Retention",
        "AI Analytics Assistant",
        "Data & Schema Manager",
    ]
    selected_page = st.sidebar.radio("Platform Navigation", options=nav_options, index=0, key="nav_radio")

    # If schema validation has blocking errors, route directly to Data Manager with clear error details
    if report.errors:
        st.sidebar.error("Dataset validation errors detected.")
        render_data_manager(raw_df, clean_df, schema, report)
        return

    # Compute stats & load/train ML bundle
    cat_tests, num_tests = _cached_stat_tests(clean_df, schema, report.fingerprint)
    ml_bundle = _ensure_ml_bundle(clean_df, schema, report.fingerprint)

    # Sidebar live telemetry footer
    kpis = compute_kpis(clean_df, schema)
    best_auc_str = (
        f"{ml_bundle['metrics_df'].iloc[0]['ROC-AUC']:.3f} ({ml_bundle['best_model_name']})"
        if ml_bundle
        else "Not trained"
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"**Active Dataset:** `{dataset_name}`  \n"
        f"**Customers:** `{kpis['total_customers']:,}`  \n"
        f"**Churn Rate:** `{kpis['churn_rate']:.2f}%`  \n"
        f"**Best Model AUC:** `{best_auc_str}`"
    )

    if selected_page == "Executive Overview":
        render_executive_overview(clean_df, schema, dataset_name, ml_bundle)
    elif selected_page == "EDA & Statistical Lab":
        render_eda_and_stats(clean_df, schema, cat_tests, num_tests)
    elif selected_page == "SQL Analytics Studio":
        render_sql_studio(clean_df, schema, report.fingerprint)
    elif selected_page == "ML Modeling Lab":
        render_ml_lab(clean_df, schema, report.fingerprint, ml_bundle)
    elif selected_page == "Risk Predictor & Retention":
        render_predictor_and_retention(clean_df, schema, ml_bundle)
    elif selected_page == "AI Analytics Assistant":
        render_ai_assistant(clean_df, schema, cat_tests, num_tests, ml_bundle, dataset_name)
    elif selected_page == "Data & Schema Manager":
        render_data_manager(raw_df, clean_df, schema, report)


if __name__ == "__main__":
    main()
