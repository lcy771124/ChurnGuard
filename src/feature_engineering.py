"""Reusable feature engineering for ChurnGuard."""

import numpy as np
import pandas as pd


def engineer_features(data):

    # Preserve the original input data
    result = data.copy()

    # Define additional service attributes
    support_columns = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport"
    ]

    streaming_columns = [
        "StreamingTV",
        "StreamingMovies"
    ]

    # 1. Number of support-related services
    result["SupportServices"] = (
        result[support_columns]
        .eq("Yes")
        .sum(axis=1)
    )

    # 2. Number of streaming services
    result["StreamingServices"] = (
        result[streaming_columns]
        .eq("Yes")
        .sum(axis=1)
    )

    # 3. Total number of subscribed service components
    result["TotalServices"] = (
        result["PhoneService"].eq("Yes").astype(int)
        + result["MultipleLines"].eq("Yes").astype(int)
        + result["InternetService"].ne("No").astype(int)
        + result["SupportServices"]
        + result["StreamingServices"]
    )

    # 4. Automatic payment indicator
    result["AutoPayment"] = (
        result["PaymentMethod"].isin([
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ])
    ).astype(int)

    # 5. Average historical monthly expenditure
    result["AvgHistoricalCharge"] = (
        result["TotalCharges"]
        .div(result["tenure"].replace(0, np.nan))
        .fillna(0.0)
    )

    return result

