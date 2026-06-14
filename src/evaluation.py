"""Model evaluation and best model selection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score


def evaluate_model(y_true, y_pred, y_proba) -> dict[str, float]:
    """Compute classification metrics for a single model."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def cross_validate_model(pipeline, X, y, cv: int = 5) -> dict[str, float]:
    """Run cross-validation and return mean ROC-AUC."""
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    return {"cv_roc_auc_mean": float(np.mean(scores)), "cv_roc_auc_std": float(np.std(scores))}


def compare_models(results: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Build comparison DataFrame from evaluation results."""
    return pd.DataFrame(results).T.sort_values("roc_auc", ascending=False)


def select_best_model(metrics_df: pd.DataFrame) -> str:
    """Select best model based on ROC-AUC, then F1 as tiebreaker."""
    sorted_df = metrics_df.sort_values(["roc_auc", "f1_score"], ascending=False)
    return str(sorted_df.index[0])


def save_metrics(
    results: dict[str, dict[str, float]],
    best_model: str,
    json_path: Path,
    csv_path: Path,
) -> pd.DataFrame:
    """Persist metrics to JSON and CSV."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {"best_model": best_model, "models": results}
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    comparison_df = compare_models(results)
    comparison_df.to_csv(csv_path)
    return comparison_df
