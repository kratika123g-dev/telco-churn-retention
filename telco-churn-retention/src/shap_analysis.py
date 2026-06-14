"""SHAP explainability analysis."""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from config import SHAP_DIR


def get_transformed_feature_names(preprocessor) -> list[str]:
    """Extract feature names after preprocessing."""
    try:
        return list(preprocessor.get_feature_names_out())
    except AttributeError:
        return []


def generate_shap_analysis(
    pipeline: Pipeline,
    X_sample: pd.DataFrame,
    model_name: str,
    output_dir: Path = SHAP_DIR,
    max_samples: int = 500,
) -> dict[str, str]:
    """Generate SHAP summary and bar plots for the best model."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if len(X_sample) > max_samples:
        X_sample = X_sample.sample(n=max_samples, random_state=42)

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    X_transformed = preprocessor.transform(X_sample)

    feature_names = get_transformed_feature_names(preprocessor)
    if not feature_names:
        feature_names = [f"feature_{i}" for i in range(X_transformed.shape[1])]

    if model_name == "logistic_regression":
        explainer = shap.LinearExplainer(classifier, X_transformed, feature_names=feature_names)
        shap_values = explainer.shap_values(X_transformed)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
    elif model_name in {"random_forest", "xgboost"}:
        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer.shap_values(X_transformed)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
    else:
        explainer = shap.Explainer(classifier, X_transformed, feature_names=feature_names)
        shap_values = explainer(X_transformed).values

    summary_path = output_dir / f"{model_name}_shap_summary.png"
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_transformed, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(summary_path, bbox_inches="tight")
    plt.close()

    bar_path = output_dir / f"{model_name}_shap_bar.png"
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values,
        X_transformed,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
    )
    plt.tight_layout()
    plt.savefig(bar_path, bbox_inches="tight")
    plt.close()

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": mean_abs_shap}
    ).sort_values("mean_abs_shap", ascending=False)

    importance_path = output_dir / f"{model_name}_feature_importance.csv"
    importance_df.to_csv(importance_path, index=False)

    explainer_path = output_dir / f"{model_name}_explainer.joblib"
    joblib.dump({"explainer": explainer, "feature_names": feature_names}, explainer_path)

    return {
        "summary_plot": str(summary_path),
        "bar_plot": str(bar_path),
        "importance_csv": str(importance_path),
        "explainer_path": str(explainer_path),
    }
