"""
Streamlit dashboard for Telco customer churn prediction and retention recommendations.

Usage:
    streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    BEST_MODEL_PATH,
    EDA_DIR,
    METRICS_PATH,
    MODELS_DIR,
    SHAP_DIR,
)
from src.feature_engineering import engineer_features, get_feature_columns  # noqa: E402
from src.preprocessing import clean_data  # noqa: E402
from src.recommendations import generate_recommendations  # noqa: E402


st.set_page_config(
    page_title="Telco Churn Prediction & Retention",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_model():
    if not BEST_MODEL_PATH.exists():
        return None
    return joblib.load(BEST_MODEL_PATH)


@st.cache_data
def load_metrics() -> dict | None:
    if not METRICS_PATH.exists():
        return None
    with open(METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_feature_config() -> dict | None:
    path = MODELS_DIR / "feature_names.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def predict_churn(customer: dict, pipeline) -> tuple[int, float]:
    """Predict churn label and probability for a single customer."""
    numeric_features, categorical_features = get_feature_columns()
    df = pd.DataFrame([customer])
    df = engineer_features(df)

    feature_cols = numeric_features + categorical_features
    X = df[feature_cols]
    proba = float(pipeline.predict_proba(X)[0, 1])
    label = int(proba >= 0.5)
    return label, proba


def risk_color(probability: float) -> str:
    if probability >= 0.75:
        return "#dc3545"
    if probability >= 0.5:
        return "#fd7e14"
    if probability >= 0.3:
        return "#ffc107"
    return "#28a745"


def render_sidebar() -> None:
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Home", "Predict Churn", "Model Performance", "EDA Insights", "SHAP Analysis"],
    )
    st.session_state["page"] = page


def page_home() -> None:
    st.title("Telco Customer Churn Prediction System")
    st.markdown(
        """
        AI-powered system for predicting customer churn and generating personalized
        retention recommendations using the **IBM Telco Customer Churn** dataset.

        ### Features
        - Data cleaning, feature engineering, and model training pipeline
        - Logistic Regression, Random Forest, and XGBoost comparison
        - Automatic best model selection (ROC-AUC + F1)
        - SHAP explainable AI for model interpretability
        - Interactive churn prediction with retention action plans
        """
    )

    metrics = load_metrics()
    if metrics:
        best = metrics.get("best_model", "N/A").replace("_", " ").title()
        st.success(f"Best model loaded: **{best}**")
        cols = st.columns(4)
        best_metrics = metrics["models"][metrics["best_model"]]
        cols[0].metric("Accuracy", f"{best_metrics['accuracy']:.1%}")
        cols[1].metric("Precision", f"{best_metrics['precision']:.1%}")
        cols[2].metric("Recall", f"{best_metrics['recall']:.1%}")
        cols[3].metric("ROC-AUC", f"{best_metrics['roc_auc']:.3f}")
    else:
        st.warning(
            "No trained model found. Run `python train_model.py` first to train models."
        )


def page_predict() -> None:
    st.title("Churn Prediction & Retention Recommendations")
    pipeline = load_model()

    if pipeline is None:
        st.error("Model not found. Please run `python train_model.py` to train the model.")
        return

    st.markdown("Enter customer details to predict churn probability and get retention actions.")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No phone service", "No", "Yes"],
        )

    with col2:
        internet = st.selectbox(
            "Internet Service",
            ["No", "DSL", "Fiber optic"],
        )
        online_security = st.selectbox(
            "Online Security",
            ["No", "Yes", "No internet service"],
        )
        online_backup = st.selectbox(
            "Online Backup",
            ["No", "Yes", "No internet service"],
        )
        device_protection = st.selectbox(
            "Device Protection",
            ["No", "Yes", "No internet service"],
        )
        tech_support = st.selectbox(
            "Tech Support",
            ["No", "Yes", "No internet service"],
        )

    with col3:
        streaming_tv = st.selectbox(
            "Streaming TV",
            ["No", "Yes", "No internet service"],
        )
        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["No", "Yes", "No internet service"],
        )
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"],
        )
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=50.0)
        total = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=500.0)

    customer = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }

    if st.button("Predict Churn", type="primary", use_container_width=True):
        label, proba = predict_churn(customer, pipeline)
        color = risk_color(proba)

        st.markdown("---")
        result_col1, result_col2 = st.columns([1, 2])

        with result_col1:
            st.markdown(f"### Churn Probability")
            st.markdown(
                f"<h1 style='color:{color};'>{proba:.1%}</h1>",
                unsafe_allow_html=True,
            )
            prediction_text = "**Likely to Churn**" if label == 1 else "**Likely to Stay**"
            st.markdown(f"Prediction: {prediction_text}")

        with result_col2:
            st.markdown("### Retention Recommendations")
            recs = generate_recommendations(customer, proba)
            for rec in recs:
                priority_colors = {
                    "Critical": "🔴",
                    "High": "🟠",
                    "Medium": "🟡",
                    "Low": "🟢",
                }
                icon = priority_colors.get(rec.priority, "⚪")
                with st.expander(f"{icon} [{rec.priority}] {rec.category}", expanded=rec.priority in {"Critical", "High"}):
                    st.write(f"**Action:** {rec.action}")
                    st.caption(rec.rationale)


def page_model_performance() -> None:
    st.title("Model Performance Comparison")
    metrics = load_metrics()

    if not metrics:
        st.warning("No metrics available. Run `python train_model.py` first.")
        return

    df = pd.DataFrame(metrics["models"]).T
    df.index = df.index.str.replace("_", " ").str.title()
    st.dataframe(df.style.format("{:.4f}"), use_container_width=True)

    st.markdown(f"**Best Model (auto-selected):** {metrics['best_model'].replace('_', ' ').title()}")

    chart_cols = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    st.bar_chart(df[chart_cols])


def page_eda() -> None:
    st.title("Exploratory Data Analysis")
    eda_files = sorted(EDA_DIR.glob("*.png")) if EDA_DIR.exists() else []

    if not eda_files:
        st.warning("No EDA plots found. Run `python train_model.py` to generate visualizations.")
        return

    for img_path in eda_files:
        st.subheader(img_path.stem.replace("_", " ").title())
        st.image(str(img_path), use_container_width=True)


def page_shap() -> None:
    st.title("SHAP Explainable AI")
    metrics = load_metrics()

    if not metrics:
        st.warning("No model metrics found. Run `python train_model.py` first.")
        return

    best_model = metrics.get("best_model", "")
    summary_path = SHAP_DIR / f"{best_model}_shap_summary.png"
    bar_path = SHAP_DIR / f"{best_model}_shap_bar.png"
    importance_path = SHAP_DIR / f"{best_model}_feature_importance.csv"

    if summary_path.exists():
        st.subheader("SHAP Summary Plot")
        st.image(str(summary_path), use_container_width=True)

    if bar_path.exists():
        st.subheader("Feature Importance (Mean |SHAP|)")
        st.image(str(bar_path), use_container_width=True)

    if importance_path.exists():
        st.subheader("Top Features by SHAP Importance")
        importance_df = pd.read_csv(importance_path)
        st.dataframe(importance_df.head(20), use_container_width=True)

    if not summary_path.exists():
        st.info("SHAP plots not generated yet. Re-run training without `--skip-shap`.")


def main() -> None:
    render_sidebar()
    page = st.session_state.get("page", "Home")

    pages = {
        "Home": page_home,
        "Predict Churn": page_predict,
        "Model Performance": page_model_performance,
        "EDA Insights": page_eda,
        "SHAP Analysis": page_shap,
    }
    pages[page]()


if __name__ == "__main__":
    main()
