"""
Train churn prediction models on IBM Telco Customer Churn dataset.

Usage:
    python train_model.py
    python train_model.py --skip-shap
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    BEST_MODEL_PATH,
    METRICS_CSV_PATH,
    METRICS_PATH,
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.data_loader import load_raw_data  # noqa: E402
from src.eda import run_eda  # noqa: E402
from src.evaluation import (  # noqa: E402
    compare_models,
    cross_validate_model,
    evaluate_model,
    save_metrics,
    select_best_model,
)
from src.feature_engineering import engineer_features, get_feature_columns  # noqa: E402
from src.model_training import build_model_pipeline, get_models  # noqa: E402
from src.preprocessing import (  # noqa: E402
    build_preprocessor,
    clean_data,
    get_feature_matrix,
    map_binary_columns,
)
from src.shap_analysis import generate_shap_analysis  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Telco churn prediction models")
    parser.add_argument(
        "--skip-shap",
        action="store_true",
        help="Skip SHAP analysis (faster training)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Telco Customer Churn — Model Training Pipeline")
    print("=" * 60)

    print("\n[1/7] Loading dataset...")
    raw_df = load_raw_data()
    print(f"      Loaded {len(raw_df):,} records")

    print("\n[2/7] Cleaning and preprocessing...")
    cleaned_df = clean_data(raw_df)
    print(f"      {len(cleaned_df):,} records after cleaning")

    print("\n[3/7] Engineering features...")
    engineered_df = engineer_features(cleaned_df)
    numeric_features, categorical_features = get_feature_columns()
    print(
        f"      {len(numeric_features)} numeric + "
        f"{len(categorical_features)} categorical features"
    )

    print("\n[4/7] Running exploratory data analysis...")
    eda_df = map_binary_columns(engineered_df.copy())
    eda_summary = run_eda(eda_df)
    print(f"      Churn rate: {eda_summary['churn_rate']}")
    print("      Visualizations saved to outputs/eda/")

    print("\n[5/7] Preparing train/test split...")
    X, y = get_feature_matrix(engineered_df, numeric_features, categorical_features)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"      Train: {len(X_train):,} | Test: {len(X_test):,}")

    preprocessor = build_preprocessor(numeric_features, categorical_features)
    models = get_models()
    results: dict[str, dict[str, float]] = {}
    trained_pipelines: dict[str, object] = {}

    print("\n[6/7] Training and evaluating models...")
    for name, model in models.items():
        print(f"\n      Training {name.replace('_', ' ').title()}...")
        pipeline = build_model_pipeline(preprocessor, model)
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        metrics = evaluate_model(y_test, y_pred, y_proba)
        metrics.update(cross_validate_model(pipeline, X_train, y_train))
        results[name] = metrics
        trained_pipelines[name] = pipeline

        print(
            f"        Accuracy: {metrics['accuracy']:.4f} | "
            f"F1: {metrics['f1_score']:.4f} | "
            f"ROC-AUC: {metrics['roc_auc']:.4f}"
        )
        joblib.dump(pipeline, MODELS_DIR / f"{name}.joblib")

    print("\n[7/7] Selecting best model...")
    comparison_df = compare_models(results)
    best_model_name = select_best_model(comparison_df)
    best_pipeline = trained_pipelines[best_model_name]

    joblib.dump(best_pipeline, BEST_MODEL_PATH)

    feature_names_path = MODELS_DIR / "feature_names.json"
    with open(feature_names_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "numeric_features": numeric_features,
                "categorical_features": categorical_features,
                "best_model": best_model_name,
            },
            f,
            indent=2,
        )

    save_metrics(results, best_model_name, METRICS_PATH, METRICS_CSV_PATH)

    print(f"\n      Best model: {best_model_name.replace('_', ' ').title()}")
    print("\n      Model Comparison:")
    print(comparison_df.round(4).to_string())

    if not args.skip_shap:
        print("\n      Generating SHAP analysis...")
        shap_outputs = generate_shap_analysis(best_pipeline, X_test, best_model_name)
        for key, path in shap_outputs.items():
            print(f"        {key}: {path}")

    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Best model saved to: {BEST_MODEL_PATH}")
    print(f"Metrics saved to:    {METRICS_PATH}")
    print("Run the dashboard:   streamlit run app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
