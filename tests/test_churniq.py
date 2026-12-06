"""End-to-end automated unit and integration tests for ChurnIQ."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ai_assistant import answer_with_rule_based_assistant, build_analytics_context
from src.charts import (
    plot_churn_donut,
    plot_confusion_matrix_mpl,
    plot_correlation_heatmap_mpl,
    plot_numeric_kde_mpl,
    plot_roc_curves,
    plot_segment_churn_bar,
)
from src.config import DEFAULT_DATASET_PATH
from src.data_engine import compute_kpis, load_csv_source, prepare_dataset
from src.ml_engine import (
    load_model_bundle,
    predict_single,
    save_model_bundle,
    train_and_evaluate_models,
)
from src.retention_engine import generate_customer_retention_plan, score_customer_base, summarize_risk_portfolio
from src.sql_engine import build_curated_queries, build_sqlite_connection, run_sql_query
from src.stats_engine import compute_numeric_correlation, compute_segment_churn_breakdown, run_categorical_tests, run_numeric_tests


class TestChurnIQPlatform(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_df, cls.name = load_csv_source(DEFAULT_DATASET_PATH)
        cls.clean_df, cls.schema, cls.report = prepare_dataset(cls.raw_df, cls.name)
        cls.kpis = compute_kpis(cls.clean_df, cls.schema)
        cls.cat_tests = run_categorical_tests(cls.clean_df, cls.schema)
        cls.num_tests = run_numeric_tests(cls.clean_df, cls.schema)
        cls.ml_bundle = train_and_evaluate_models(cls.clean_df, cls.schema, test_size=0.20, random_state=42)

    def test_ibm_dataset_ingestion_and_schema(self) -> None:
        self.assertEqual(len(self.raw_df), 7043)
        self.assertEqual(self.report.errors, [])
        self.assertTrue(self.schema.is_ibm_telco)
        self.assertEqual(self.schema.target_col, "Churn")
        self.assertEqual(self.schema.positive_label, "Yes")
        self.assertEqual(self.schema.id_col, "customerID")
        self.assertEqual(self.schema.tenure_col, "tenure")
        self.assertEqual(self.schema.monthly_revenue_col, "MonthlyCharges")
        self.assertEqual(self.schema.total_revenue_col, "TotalCharges")
        self.assertEqual(self.report.coerced_numeric_cols.get("TotalCharges"), 11)
        self.assertAlmostEqual(self.kpis["churn_rate"], (1869 / 7043) * 100.0, places=2)
        self.assertGreater(self.kpis["mrr_at_risk"], 0)

    def test_custom_non_ibm_csv_and_invalid_csv(self) -> None:
        custom_csv = "\n".join(
            [
                "account_id,plan_tier,seats,mrr_usd,support_tickets,exited",
                *[
                    f"ACC-{i},{'Starter' if i % 2 == 0 else 'Pro'},{5 + (i % 10)},{49.0 if i % 2 == 0 else 199.0},{i % 5},{'1' if i % 4 == 0 else '0'}"
                    for i in range(60)
                ],
            ]
        )
        df_c, name_c = load_csv_source(io.BytesIO(custom_csv.encode("utf-8")), filename="saas_custom.csv")
        clean_c, schema_c, report_c = prepare_dataset(df_c, name_c)
        self.assertEqual(report_c.errors, [])
        self.assertFalse(schema_c.is_ibm_telco)
        self.assertEqual(schema_c.target_col, "exited")
        self.assertIsNone(schema_c.tenure_col)
        self.assertEqual(schema_c.monthly_revenue_col, "mrr_usd")
        kpis_c = compute_kpis(clean_c, schema_c)
        self.assertIsNone(kpis_c["avg_tenure"])
        self.assertIsNotNone(kpis_c["mrr_at_risk"])

        # Custom ML & retention should run without any IBM columns
        bundle_c = train_and_evaluate_models(clean_c, schema_c, test_size=0.25, random_state=7)
        self.assertEqual(len(bundle_c["metrics_df"]), 4)
        best = bundle_c["best_model_name"]
        scored_c = score_customer_base(clean_c, schema_c, bundle_c["pipelines"][best], bundle_c["feature_cols"])
        self.assertEqual(len(scored_c), 60)

        # Incompatible CSV (no binary column)
        bad_csv = "a,b,c\n1,2,3\n4,5,6\n7,8,9\n"
        df_b, name_b = load_csv_source(io.BytesIO(bad_csv.encode("utf-8")), filename="bad.csv")
        _, _, report_b = prepare_dataset(df_b, name_b)
        self.assertTrue(len(report_b.errors) > 0)

    def test_sql_engine_curated_and_readonly(self) -> None:
        conn = build_sqlite_connection(self.clean_df, "customers")
        curated = build_curated_queries(self.schema, "customers")
        self.assertGreaterEqual(len(curated), 4)
        for q_meta in curated.values():
            res_df, elapsed = run_sql_query(conn, q_meta["sql"])
            self.assertFalse(res_df.empty)
            self.assertGreaterEqual(elapsed, 0.0)

        with self.assertRaises(ValueError):
            run_sql_query(conn, "DROP TABLE customers")
        with self.assertRaises(ValueError):
            run_sql_query(conn, "DELETE FROM customers WHERE 1=1")

    def test_statistical_tests(self) -> None:
        self.assertFalse(self.cat_tests.empty)
        self.assertFalse(self.num_tests.empty)
        self.assertIn("Contract", self.cat_tests["Feature"].values)
        self.assertIn("tenure", self.num_tests["Feature"].values)
        self.assertTrue(bool(self.cat_tests.iloc[0]["Significant (p < 0.05)"]))

    def test_ml_models_joblib_and_retention(self) -> None:
        models = set(self.ml_bundle["metrics_df"]["Model"].tolist())
        self.assertEqual(
            models,
            {"Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"},
        )
        best_auc = float(self.ml_bundle["metrics_df"].iloc[0]["ROC-AUC"])
        self.assertGreater(best_auc, 0.78)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            save_model_bundle(self.ml_bundle, fingerprint=self.report.fingerprint, models_dir=tmp_path)
            reloaded = load_model_bundle(
                fingerprint=self.report.fingerprint,
                test_size=0.20,
                balanced_weights=False,
                models_dir=tmp_path,
            )
            self.assertIsNotNone(reloaded)

        best_name = self.ml_bundle["best_model_name"]
        pipe = self.ml_bundle["pipelines"][best_name]
        sample = self.clean_df[self.ml_bundle["feature_cols"]].iloc[0].to_dict()
        prob = predict_single(pipe, sample, self.ml_bundle["feature_cols"])
        self.assertTrue(0.0 <= prob <= 1.0)

        plan = generate_customer_retention_plan(
            customer_record=sample,
            prob=prob,
            schema=self.schema,
            reference_df=self.clean_df,
            grouped_importance=self.ml_bundle["feature_importances"][best_name]["grouped"],
        )
        self.assertIn(plan["risk_tier"], ("High Risk", "Medium Risk", "Low Risk"))
        self.assertGreater(len(plan["drivers"]), 0)
        self.assertGreater(len(plan["actions"]), 0)

        scored = score_customer_base(self.clean_df, self.schema, pipe, self.ml_bundle["feature_cols"])
        portfolio = summarize_risk_portfolio(scored, self.schema)
        self.assertEqual(portfolio["total_scored"], 7043)

    def test_ai_assistant_grounded_rule_based(self) -> None:
        best_name = self.ml_bundle["best_model_name"]
        scored = score_customer_base(
            self.clean_df, self.schema, self.ml_bundle["pipelines"][best_name], self.ml_bundle["feature_cols"]
        )
        risk_summary = summarize_risk_portfolio(scored, self.schema)
        ctx = build_analytics_context(
            df=self.clean_df,
            schema=self.schema,
            kpis=self.kpis,
            cat_tests=self.cat_tests,
            num_tests=self.num_tests,
            ml_bundle=self.ml_bundle,
            risk_summary=risk_summary,
            dataset_name=self.name,
        )
        ans_rev = answer_with_rule_based_assistant("How much revenue is at risk?", ctx)
        self.assertIn("139,130.85", ans_rev)
        ans_ml = answer_with_rule_based_assistant("Compare ML model performance", ctx)
        self.assertIn(best_name, ans_ml)

    def test_visualizations_smoke(self) -> None:
        fig_donut = plot_churn_donut(self.kpis)
        self.assertEqual(len(fig_donut.data), 1)
        seg_df = compute_segment_churn_breakdown(self.clean_df, "Contract", self.schema)
        fig_seg = plot_segment_churn_bar(seg_df, "Contract")
        self.assertEqual(len(fig_seg.data), 1)
        fig_roc = plot_roc_curves(self.ml_bundle["roc_curves"])
        self.assertEqual(len(fig_roc.data), 5)

        corr = compute_numeric_correlation(self.clean_df, self.schema)
        fig_hm = plot_correlation_heatmap_mpl(corr)
        fig_kde = plot_numeric_kde_mpl(self.clean_df, "MonthlyCharges")
        fig_cm = plot_confusion_matrix_mpl(
            self.ml_bundle["confusion_matrices"][self.ml_bundle["best_model_name"]],
            self.ml_bundle["best_model_name"],
        )
        plt.close(fig_hm)
        plt.close(fig_kde)
        plt.close(fig_cm)


if __name__ == "__main__":
    unittest.main()
