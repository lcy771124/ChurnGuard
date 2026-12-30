"""Verify ChurnGuard inference in an independent Python process."""

from pathlib import Path
import sys
import json

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from scipy.special import expit

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_engineering import engineer_features

MODEL_DIR = PROJECT_ROOT / "models"


def main():

    with (MODEL_DIR / "model_metadata.json").open(
        "r", encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    with (MODEL_DIR / "feature_schema.json").open(
        "r", encoding="utf-8"
    ) as file:
        schema = json.load(file)

    model = joblib.load(
        MODEL_DIR / "churn_model.joblib"
    )

    input_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2])

    # Read raw customer attributes
    with input_path.open(
        "r", encoding="utf-8"
    ) as file:
        records = json.load(file)

    raw_data = pd.DataFrame(records)

    expected_columns = schema["raw_input_features"]

    if set(raw_data.columns) != set(expected_columns):
        raise ValueError("Unexpected raw input columns.")

    raw_data = raw_data[expected_columns]

    # Generate engineered variables
    engineered_data = engineer_features(
        raw_data.copy()
    )

    engineered_data = engineered_data[
        schema["model_input_features"]
    ]

    threshold = float(
        metadata["decision_threshold"]
    )

    # Generate classifications
    probabilities = model.predict_proba(
        engineered_data
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Calculate SHAP contributions
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    transformed_data = preprocessor.transform(
        engineered_data
    )

    names = [
        name.split("__", 1)[-1]
        for name in preprocessor.get_feature_names_out()
    ]

    if names != schema["transformed_feature_names"]:
        raise ValueError("Transformed feature mismatch.")

    booster = classifier.get_booster()

    dmatrix = xgb.DMatrix(
        transformed_data,
        feature_names=booster.feature_names,
        missing=classifier.missing
    )

    contributions = booster.predict(
        dmatrix,
        pred_contribs=True
    )

    shap_values = contributions[:, :-1].astype(float)
    baseline = contributions[:, -1].astype(float)

    reconstructed = expit(
        baseline + shap_values.sum(axis=1)
    )

    reconstruction_error = np.max(
        np.abs(
            reconstructed - probabilities
        )
    )

    # Aggregate business-level explanations
    mapping = schema["business_feature_mapping"]

    grouped_values = np.column_stack([
        shap_values[:, [
            i for i, name in enumerate(names)
            if mapping[name] == feature
        ]].sum(axis=1)

        for feature in schema["model_input_features"]
    ])

    if not np.allclose(
        grouped_values.sum(axis=1),
        shap_values.sum(axis=1),
        atol=1e-7,
        rtol=0
    ):
        raise ValueError("Grouped SHAP mismatch.")

    # Save temporary verification outputs
    np.savez_compressed(
        output_path,
        probabilities=probabilities,
        predictions=predictions,
        shap_values=shap_values,
        baseline=baseline,
        grouped_values=grouped_values
    )

    summary = {
        "raw_features": int(raw_data.shape[1]),
        "engineered_features": int(engineered_data.shape[1]),
        "transformed_features": int(transformed_data.shape[1]),
        "observations": int(len(raw_data)),
        "decision_threshold": threshold,
        "maximum_shap_reconstruction_error": float(
            reconstruction_error
        )
    }

    print(json.dumps(summary))


if __name__ == "__main__":
    main()
