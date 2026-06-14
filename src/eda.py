"""Exploratory data analysis and visualization."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import EDA_DIR, TARGET_COLUMN


def _setup_style() -> None:
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams["figure.figsize"] = (10, 6)
    plt.rcParams["figure.dpi"] = 120


def plot_churn_distribution(df: pd.DataFrame, output_dir: Path = EDA_DIR) -> Path:
    _setup_style()
    output_dir.mkdir(parents=True, exist_ok=True)

    churn_counts = df[TARGET_COLUMN].value_counts()
    labels = ["No Churn", "Churn"] if churn_counts.index.tolist() == [0, 1] else churn_counts.index

    fig, ax = plt.subplots()
    sns.barplot(
        x=churn_counts.index.astype(str),
        y=churn_counts.values,
        hue=churn_counts.index.astype(str),
        ax=ax,
        palette="Set2",
        legend=False,
    )
    ax.set_title("Customer Churn Distribution")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Count")
    ax.set_xticks(range(len(churn_counts)))
    ax.set_xticklabels(labels)
    for i, v in enumerate(churn_counts.values):
        ax.text(i, v + 20, str(v), ha="center", fontweight="bold")

    path = output_dir / "churn_distribution.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_numeric_distributions(df: pd.DataFrame, output_dir: Path = EDA_DIR) -> list[Path]:
    _setup_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    paths: list[Path] = []

    for col in numeric_cols:
        if col not in df.columns:
            continue
        fig, ax = plt.subplots()
        sns.histplot(data=df, x=col, hue=TARGET_COLUMN, kde=True, ax=ax, palette="Set1")
        ax.set_title(f"Distribution of {col} by Churn")
        path = output_dir / f"{col.lower()}_distribution.png"
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    return paths


def plot_categorical_churn_rates(df: pd.DataFrame, output_dir: Path = EDA_DIR) -> list[Path]:
    _setup_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    categorical_cols = ["Contract", "InternetService", "PaymentMethod", "SeniorCitizen"]
    paths: list[Path] = []

    for col in categorical_cols:
        if col not in df.columns:
            continue
        rates = df.groupby(col)[TARGET_COLUMN].mean().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(
            x=rates.index.astype(str),
            y=rates.values,
            hue=rates.index.astype(str),
            ax=ax,
            palette="rocket",
            legend=False,
        )
        ax.set_title(f"Churn Rate by {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Churn Rate")
        ax.set_ylim(0, 1)
        plt.xticks(rotation=30, ha="right")
        path = output_dir / f"churn_rate_by_{col.lower()}.png"
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    return paths


def plot_correlation_heatmap(df: pd.DataFrame, output_dir: Path = EDA_DIR) -> Path:
    _setup_style()
    output_dir.mkdir(parents=True, exist_ok=True)

    numeric_df = df.select_dtypes(include=["number"])
    if numeric_df.empty:
        return output_dir / "correlation_heatmap.png"

    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax, linewidths=0.5)
    ax.set_title("Feature Correlation Heatmap")
    path = output_dir / "correlation_heatmap.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def run_eda(df: pd.DataFrame, output_dir: Path = EDA_DIR) -> dict[str, str]:
    """Generate all EDA visualizations and return summary statistics."""
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_churn_distribution(df, output_dir)
    plot_numeric_distributions(df, output_dir)
    plot_categorical_churn_rates(df, output_dir)
    plot_correlation_heatmap(df, output_dir)

    churn_rate = df[TARGET_COLUMN].mean()
    summary = {
        "total_customers": str(len(df)),
        "churn_rate": f"{churn_rate:.2%}",
        "avg_tenure": f"{df['tenure'].mean():.1f} months",
        "avg_monthly_charges": f"${df['MonthlyCharges'].mean():.2f}",
    }
    return summary
