"""Data cleaning and preprocessing pipeline."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import BINARY_MAP, ID_COLUMN, TARGET_COLUMN


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean IBM Telco dataset: fix types, handle missing values, encode target."""
    data = df.copy()

    if ID_COLUMN in data.columns:
        data = data.drop(columns=[ID_COLUMN])

    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

    data = data.dropna(subset=["TotalCharges"])

    object_cols = data.select_dtypes(include=["object"]).columns
    for col in object_cols:
        if col != TARGET_COLUMN:
            data[col] = data[col].astype(str).str.strip()

    if TARGET_COLUMN in data.columns:
        data[TARGET_COLUMN] = data[TARGET_COLUMN].map({"Yes": 1, "No": 0}).astype(int)

    return data.reset_index(drop=True)


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """Build sklearn preprocessing pipeline for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def get_feature_matrix(
    df: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> tuple[pd.DataFrame, pd.Series]:
    """Split cleaned dataframe into features and target."""
    feature_cols = numeric_features + categorical_features
    X = df[feature_cols].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def map_binary_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map common Yes/No binary columns for EDA convenience."""
    mapped = df.copy()
    binary_cols = [
        "Partner",
        "Dependents",
        "PhoneService",
        "PaperlessBilling",
        "Churn",
    ]
    for col in binary_cols:
        if col in mapped.columns and mapped[col].dtype == object:
            mapped[col] = mapped[col].map(BINARY_MAP)
    return mapped
