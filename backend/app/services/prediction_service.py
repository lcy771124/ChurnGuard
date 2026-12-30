"""Machine learning inference service for ChurnGuard."""

import hashlib
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from scipy.special import expit  # pylint: disable=no-name-in-module

from backend.app.core.config import (
    MODEL_PATH,
    METADATA_PATH,
    SCHEMA_PATH,
    MANIFEST_PATH,
    POSITIVE_CLASS,
    DEFAULT_EXPLANATION_COUNT,
)

from backend.app.schemas.prediction import (
    CustomerInput,
    PredictionResponse,
    RiskFactor,
)

from src.feature_engineering import engineer_features


logger = logging.getLogger(__name__)


class PredictionService:
    """Manage model loading, prediction and explanations."""

    def __init__(self):

        self.model = None
        self.metadata = None
        self.schema = None
        self.threshold = None
        self.is_loaded = False
        self.integrity_verified = False

    @staticmethod
    def calculate_sha256(file_path: Path) -> str:
        """Calculate the SHA-256 checksum of a file."""

        digest = hashlib.sha256()

        with file_path.open("rb") as file:

            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):
                digest.update(chunk)

        return digest.hexdigest()

    def verify_artefacts(self) -> None:
        """Verify locally generated model artefacts."""

        required_files = [
            MODEL_PATH,
            METADATA_PATH,
            SCHEMA_PATH,
            MANIFEST_PATH
        ]

        for file_path in required_files:

            if not file_path.is_file():

                raise FileNotFoundError(
                    f"Required artefact missing: {file_path.name}"
                )

        with MANIFEST_PATH.open(
            "r",
            encoding="utf-8"
        ) as file:

            manifest = json.load(file)

        expected_files = {
            MODEL_PATH.name: MODEL_PATH,
            METADATA_PATH.name: METADATA_PATH,
            SCHEMA_PATH.name: SCHEMA_PATH
        }

        if manifest.get("hash_algorithm") != "SHA-256":

            raise ValueError(
                "Unsupported checksum algorithm."
            )

        records = manifest["artefacts"]

        if (
            len(records) != len(expected_files)
            or {item["filename"] for item in records}
            != set(expected_files)
        ):

            raise ValueError(
                "Unexpected model artefact manifest."
            )

        for record in records:

            file_path = expected_files[
                record["filename"]
            ]

            if file_path.stat().st_size != record["size_bytes"]:

                raise ValueError(
                    f"File size mismatch: {file_path.name}"
                )

            actual_checksum = self.calculate_sha256(
                file_path
            )

            if actual_checksum != record["sha256"]:

                raise ValueError(
                    f"Checksum mismatch: {file_path.name}"
                )

        self.integrity_verified = True

        logger.info(
            "Model artefact integrity verified."
        )

    def load_model(self) -> None:
        """Load the model and validate its configuration."""

        self.is_loaded = False
        self.integrity_verified = False

        self.verify_artefacts()

        with METADATA_PATH.open(
            "r",
            encoding="utf-8"
        ) as file:

            self.metadata = json.load(file)

        with SCHEMA_PATH.open(
            "r",
            encoding="utf-8"
        ) as file:

            self.schema = json.load(file)

        self.model = joblib.load(MODEL_PATH)

        self.threshold = float(
            self.metadata["decision_threshold"]
        )

        if not 0 < self.threshold < 1:

            raise ValueError(
                "Invalid decision threshold."
            )

        required_steps = {
            "preprocessor",
            "classifier"
        }

        if not required_steps.issubset(
            self.model.named_steps
        ):

            raise ValueError(
                "Invalid prediction pipeline."
            )

        classifier = self.model.named_steps[
            "classifier"
        ]

        preprocessor = self.model.named_steps[
            "preprocessor"
        ]

        if not np.array_equal(
            classifier.classes_,
            [0, POSITIVE_CLASS]
        ):

            raise ValueError(
                "Unexpected classification labels."
            )

        if list(self.model.feature_names_in_) != (
            self.schema["model_input_features"]
        ):

            raise ValueError(
                "Model input feature mismatch."
            )

        transformed_names = [
            name.split("__", 1)[-1]
            for name in
            preprocessor.get_feature_names_out()
        ]

        if transformed_names != (
            self.schema["transformed_feature_names"]
        ):

            raise ValueError(
                "Transformed feature mismatch."
            )

        if classifier.n_features_in_ != len(
            transformed_names
        ):

            raise ValueError(
                "Classifier feature count mismatch."
            )

        if set(CustomerInput.model_fields) != set(
            self.schema["raw_input_features"]
        ):

            raise ValueError(
                "API input schema does not match model schema."
            )

        self.is_loaded = True

        logger.info(
            "ChurnGuard model loaded successfully."
        )

    def get_model_info(self) -> dict:
        """Return model information for health checks."""

        if not self.is_loaded:

            return {
                "model_loaded": False
            }

        return {
            "model_loaded": True,

            "model_name": self.metadata[
                "model_name"
            ],

            "model_version": self.metadata[
                "model_version"
            ],

            "decision_threshold": self.threshold,

            "raw_input_features": len(
                self.schema["raw_input_features"]
            ),

            "engineered_features": len(
                self.schema["model_input_features"]
            ),

            "transformed_features": len(
                self.schema["transformed_feature_names"]
            ),

            "integrity_verified": self.integrity_verified
        }

    @staticmethod
    def convert_value(value):
        """Convert NumPy values into JSON-compatible values."""

        if isinstance(value, np.generic):

            return value.item()

        return value

    def prepare_customer_data(
        self,
        customer: CustomerInput
    ) -> pd.DataFrame:
        """Convert validated customer inputs into model features."""

        raw_data = pd.DataFrame(
            [customer.model_dump()]
        )

        raw_data = raw_data[
            self.schema["raw_input_features"]
        ]

        engineered_data = engineer_features(
            raw_data
        )

        engineered_data = engineered_data[
            self.schema["model_input_features"]
        ]

        if engineered_data.isna().any().any():

            raise ValueError(
                "Missing values detected after feature engineering."
            )

        return engineered_data

    def predict(
        self,
        customer: CustomerInput
    ) -> PredictionResponse:
        """Generate churn predictions and SHAP explanations."""

        if not self.is_loaded:

            raise RuntimeError(
                "Prediction service is unavailable."
            )

        # Generate model input features
        engineered_data = (
            self.prepare_customer_data(customer)
        )

        # Calculate the churn probability
        probability = float(
            self.model.predict_proba(
                engineered_data
            )[0, 1]
        )

        if not np.isfinite(probability):

            raise RuntimeError(
                "Invalid prediction probability."
            )

        predicted_churn = bool(
            probability >= self.threshold
        )

        # Retrieve fitted pipeline components
        preprocessor = self.model.named_steps[
            "preprocessor"
        ]

        classifier = self.model.named_steps[
            "classifier"
        ]

        transformed_data = preprocessor.transform(
            engineered_data
        )

        booster = classifier.get_booster()

        dmatrix = xgb.DMatrix(
            transformed_data,
            feature_names=booster.feature_names,
            missing=classifier.missing
        )

        # Calculate native TreeSHAP contributions
        contributions = booster.predict(
            dmatrix,
            pred_contribs=True
        )[0]

        shap_values = contributions[:-1].astype(float)

        baseline = float(
            contributions[-1]
        )

        # Verify explanation additivity
        reconstructed_probability = float(
            expit(
                baseline + shap_values.sum()
            )
        )

        if not np.isclose(
            reconstructed_probability,
            probability,
            atol=1e-5,
            rtol=0
        ):

            raise RuntimeError(
                "SHAP consistency verification failed."
            )

        # Aggregate transformed features
        feature_names = self.schema[
            "transformed_feature_names"
        ]

        mapping = self.schema[
            "business_feature_mapping"
        ]

        grouped_contributions = {
            name: 0.0
            for name in self.schema[
                "model_input_features"
            ]
        }

        for name, contribution in zip(
            feature_names,
            shap_values,
            strict=True
        ):

            business_name = mapping[name]

            grouped_contributions[
                business_name
            ] += float(contribution)

        # Rank business-level contributions
        ranked_contributions = sorted(
            grouped_contributions.items(),
            key=lambda item: abs(item[1]),
            reverse=True
        )

        positive_factors = []
        negative_factors = []

        selected_total = 0.0

        for feature, contribution in ranked_contributions:

            customer_value = self.convert_value(
                engineered_data.iloc[0][feature]
            )

            factor = RiskFactor(
                feature=feature,
                value=customer_value,
                shap_contribution=round(
                    contribution,
                    6
                )
            )

            if (
                contribution > 1e-8
                and len(positive_factors)
                < DEFAULT_EXPLANATION_COUNT
            ):

                positive_factors.append(factor)

                selected_total += contribution

            elif (
                contribution < -1e-8
                and len(negative_factors)
                < DEFAULT_EXPLANATION_COUNT
            ):

                negative_factors.append(factor)

                selected_total += contribution

        remaining_contribution = (
            sum(grouped_contributions.values())
            - selected_total
        )

        # Return the structured prediction
        return PredictionResponse(

            model=self.metadata["model_name"],

            model_version=self.metadata["model_version"],

            churn_probability=round(
                probability,
                6
            ),

            decision_threshold=self.threshold,

            predicted_churn=predicted_churn,

            predicted_outcome=(
                "Churn"
                if predicted_churn
                else "Retained"
            ),

            baseline_probability=round(
                float(expit(baseline)),
                6
            ),

            baseline_log_odds=round(
                baseline,
                6
            ),

            contribution_unit="log_odds",

            risk_increasing_factors=positive_factors,

            risk_reducing_factors=negative_factors,

            remaining_shap_contribution=round(
                remaining_contribution,
                6
            )
        )
