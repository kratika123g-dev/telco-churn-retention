"""Feature engineering for churn prediction."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features to improve model performance."""
    data = df.copy()

    data["AvgMonthlyCharge"] = np.where(
        data["tenure"] > 0,
        data["TotalCharges"] / data["tenure"],
        data["MonthlyCharges"],
    )

    data["ChargeRatio"] = np.where(
        data["MonthlyCharges"] > 0,
        data["AvgMonthlyCharge"] / data["MonthlyCharges"],
        1.0,
    )

    data["TenureGroup"] = pd.cut(
        data["tenure"],
        bins=[-1, 12, 24, 48, 72, np.inf],
        labels=["0-12", "13-24", "25-48", "49-72", "72+"],
    ).astype(str)

    data["HighMonthlyCharge"] = (
        data["MonthlyCharges"] > data["MonthlyCharges"].median()
    ).astype(int)

    streaming_cols = ["StreamingTV", "StreamingMovies"]
    if all(col in data.columns for col in streaming_cols):
        data["StreamingServices"] = (
            (data["StreamingTV"] == "Yes").astype(int)
            + (data["StreamingMovies"] == "Yes").astype(int)
        )

    support_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]
    if all(col in data.columns for col in support_cols):
        data["SupportServicesCount"] = sum(
            (data[col] == "Yes").astype(int) for col in support_cols
        )

    if "Contract" in data.columns:
        contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
        data["ContractOrdinal"] = (
            data["Contract"].map(contract_map).fillna(0).astype(int)
        )

    if "InternetService" in data.columns:
        data["HasInternet"] = (data["InternetService"] != "No").astype(int)

    return data


def get_feature_columns() -> tuple[list[str], list[str]]:
    """Return numeric and categorical feature columns including engineered ones."""
    numeric = copy.deepcopy(NUMERIC_FEATURES) + [
        "AvgMonthlyCharge",
        "ChargeRatio",
        "HighMonthlyCharge",
        "StreamingServices",
        "SupportServicesCount",
        "ContractOrdinal",
        "HasInternet",
    ]
    categorical = copy.deepcopy(CATEGORICAL_FEATURES) + ["TenureGroup"]
    return numeric, categorical
