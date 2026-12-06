"""Scikit-learn churn modeling pipelines, evaluation metrics, feature importance, and Joblib persistence."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import MODELS_DIR
from src.data_engine import DatasetSchema


def _build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, numeric_cols))
    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _build_estimators(random_state: int, balanced_weights: bool) -> dict[str, Any]:
    cw = "balanced" if balanced_weights else None
    return {
        "Logistic Regression": LogisticRegression(max_iter=1500, random_state=random_state, class_weight=cw),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=15, random_state=random_state, class_weight=cw
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=1,
            class_weight=cw,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=180,
            learning_rate=0.06,
            max_depth=3,
            subsample=0.9,
            random_state=random_state,
        ),
    }


def _extract_feature_importance(
    pipeline: Pipeline,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract both encoded-level and source-feature aggregated importance."""
    pre: ColumnTransformer = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]

    encoded_names: list[str] = []
    source_map: list[str] = []

    if numeric_cols:
        encoded_names.extend(numeric_cols)
        source_map.extend(numeric_cols)
    if categorical_cols and "cat" in pre.named_transformers_:
        ohe: OneHotEncoder = pre.named_transformers_["cat"].named_steps["onehot"]
        for col, cats in zip(categorical_cols, ohe.categories_):
            for cat in cats:
                encoded_names.append(f"{col} = {cat}")
                source_map.append(col)

    if hasattr(clf, "feature_importances_"):
        raw_scores = np.asarray(clf.feature_importances_, dtype=float)
        signed_scores = raw_scores.copy()
    elif hasattr(clf, "coef_"):
        coefs = np.asarray(clf.coef_[0], dtype=float)
        raw_scores = np.abs(coefs)
        signed_scores = coefs
    else:
        raw_scores = np.zeros(len(encoded_names), dtype=float)
        signed_scores = raw_scores

    total = float(raw_scores.sum())
    norm_scores = (raw_scores / total) if total > 0 else raw_scores

    detail_df = pd.DataFrame(
        {
            "Encoded Feature": encoded_names[: len(norm_scores)],
            "Source Feature": source_map[: len(norm_scores)],
            "Importance": norm_scores,
            "Signed Effect": signed_scores[: len(norm_scores)],
        }
    ).sort_values("Importance", ascending=False).reset_index(drop=True)

    grouped_df = (
        detail_df.groupby("Source Feature", as_index=False)["Importance"]
        .sum()
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    return grouped_df, detail_df


def train_and_evaluate_models(
    df: pd.DataFrame,
    schema: DatasetSchema,
    test_size: float = 0.20,
    random_state: int = 42,
    balanced_weights: bool = False,
) -> dict[str, Any]:
    """Train Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting pipelines."""
    if "__churn_binary__" not in df.columns:
        raise ValueError("Dataset must contain a valid binary churn target before modeling.")

    numeric_cols = [c for c in schema.numeric_cols if c in df.columns]
    categorical_cols = [c for c in schema.categorical_cols if c in df.columns]
    feature_cols = numeric_cols + categorical_cols

    if not feature_cols:
        raise ValueError("No feature columns available for model training.")

    working = df[feature_cols + ["__churn_binary__"]].copy()
    for col in categorical_cols:
        working[col] = working[col].astype(object)

    X = working[feature_cols]
    y = working["__churn_binary__"].astype(int)

    if y.nunique() < 2 or y.value_counts().min() < 4:
        raise ValueError("Both churn classes need at least 4 samples for stratified train/test modeling.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    estimators = _build_estimators(random_state=random_state, balanced_weights=balanced_weights)

    pipelines: dict[str, Pipeline] = {}
    metrics_rows: list[dict[str, Any]] = []
    roc_curves: dict[str, dict[str, Any]] = {}
    pr_curves: dict[str, dict[str, Any]] = {}
    confusion_matrices: dict[str, np.ndarray] = {}
    feature_importances: dict[str, dict[str, pd.DataFrame]] = {}

    for name, clf in estimators.items():
        t0 = time.perf_counter()
        preprocessor = _build_preprocessor(numeric_cols, categorical_cols)
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])
        pipe.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        roc_auc = float(roc_auc_score(y_test, y_prob))
        pr_auc = float(average_precision_score(y_test, y_prob))

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        pr_p, pr_r, _ = precision_recall_curve(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)
        grouped_imp, detail_imp = _extract_feature_importance(pipe, numeric_cols, categorical_cols)

        pipelines[name] = pipe
        roc_curves[name] = {"fpr": fpr, "tpr": tpr, "auc": roc_auc}
        pr_curves[name] = {"precision": pr_p, "recall": pr_r, "ap": pr_auc}
        confusion_matrices[name] = cm
        feature_importances[name] = {"grouped": grouped_imp, "detail": detail_imp}

        metrics_rows.append(
            {
                "Model": name,
                "ROC-AUC": round(roc_auc, 4),
                "PR-AUC": round(pr_auc, 4),
                "F1-Score": round(f1, 4),
                "Accuracy": round(acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "Train Time (s)": round(elapsed, 2),
            }
        )

    metrics_df = pd.DataFrame(metrics_rows).sort_values(
        by=["ROC-AUC", "F1-Score", "Recall"], ascending=False
    ).reset_index(drop=True)
    best_model_name = str(metrics_df.iloc[0]["Model"])

    return {
        "pipelines": pipelines,
        "metrics_df": metrics_df,
        "best_model_name": best_model_name,
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
        "confusion_matrices": confusion_matrices,
        "feature_importances": feature_importances,
        "feature_cols": feature_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_size": float(test_size),
        "random_state": int(random_state),
        "balanced_weights": bool(balanced_weights),
    }


def save_model_bundle(bundle: dict[str, Any], fingerprint: str, models_dir: Path = MODELS_DIR) -> Path:
    """Persist trained ML bundle to disk via Joblib."""
    models_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = models_dir / f"churniq_models_{fingerprint}.joblib"
    payload = dict(bundle)
    payload["fingerprint"] = fingerprint
    joblib.dump(payload, bundle_path, compress=3)
    return bundle_path


def load_model_bundle(
    fingerprint: str,
    test_size: float,
    balanced_weights: bool,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any] | None:
    """Load persisted Joblib model bundle if fingerprint and hyperparameters match."""
    bundle_path = models_dir / f"churniq_models_{fingerprint}.joblib"
    if not bundle_path.exists():
        return None
    try:
        payload = joblib.load(bundle_path)
        if (
            payload.get("fingerprint") == fingerprint
            and abs(float(payload.get("test_size", -1)) - float(test_size)) < 1e-6
            and bool(payload.get("balanced_weights", False)) == bool(balanced_weights)
        ):
            return payload
    except Exception:
        return None
    return None


def predict_batch(pipeline: Pipeline, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    """Predict churn probabilities for a dataframe using a fitted pipeline."""
    X = df[feature_cols].copy()
    for col in X.columns:
        if pd.api.types.is_string_dtype(X[col]):
            X[col] = X[col].astype(object)
    return pipeline.predict_proba(X)[:, 1]


def predict_single(pipeline: Pipeline, customer_record: dict[str, Any], feature_cols: list[str]) -> float:
    """Predict churn probability for a single customer feature dictionary."""
    row_df = pd.DataFrame([{col: customer_record.get(col, np.nan) for col in feature_cols}])
    return float(predict_batch(pipeline, row_df, feature_cols)[0])
