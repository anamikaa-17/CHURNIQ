# ChurnIQ — AI-Powered Customer Churn Analytics & Prediction Platform

> **Understand Customers. Predict Churn. Improve Retention.**

ChurnIQ is an end-to-end Data Analytics, Statistical Analysis, SQLite Querying, Machine Learning, Retention Strategy, and AI Assistant platform built with **Python** and **Streamlit**.

## Key Capabilities

1. **Executive Churn & Revenue Overview** — Real-time KPIs (churn rate, retention rate, monthly & annualized revenue at risk), interactive cohort filters, Plotly visualizations, and a predictive high-risk watchlist.
2. **EDA & Statistical Lab** — Categorical segment breakdowns, **Matplotlib + Seaborn** KDE density and correlation heatmaps, Plotly violin/box distributions, and **SciPy** hypothesis testing (Chi-Square, Cramér's V, Mann-Whitney U, Welch's t-test, Cohen's d).
3. **SQL Analytics Studio (SQLite)** — In-memory SQLite engine (`customers` table) with dynamically generated enterprise SQL queries and a read-only custom `SELECT` / `WITH` editor with CSV export.
4. **ML Modeling & Evaluation Lab** — Scikit-learn pipelines comparing **Logistic Regression**, **Decision Tree**, **Random Forest**, and **Gradient Boosting** with ROC/PR curves, confusion matrices, feature importance drivers, and **Joblib** model persistence.
5. **Risk Predictor & Retention Playbook** — Dynamic single-customer churn simulator, portfolio risk tiering (`High` / `Medium` / `Low`), expected revenue loss quantification, and personalized retention recommendations.
6. **AI Analytics Assistant** — Configurable LLM backend (OpenAI, Google Gemini, Anthropic Claude, or OpenAI-compatible endpoints via env vars or in-memory key) plus a deterministic rule-based analytics engine grounded in live computed metrics.
7. **Universal CSV Ingestion & Validation** — Ships with the IBM Telco Customer Churn dataset (`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`) and supports custom CSV uploads with automatic column role detection and manual overrides.

## Setup & Run

```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Install dependencies (if needed)
pip install -r requirements.txt

# Run ChurnIQ
streamlit run app.py
```

## Run Automated Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
