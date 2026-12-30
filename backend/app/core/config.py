"""Application configuration for the ChurnGuard backend."""

from pathlib import Path


# Application information
APP_NAME = "ChurnGuard API"

APP_VERSION = "1.0.0"

APP_DESCRIPTION = """
ChurnGuard is an explainable customer churn prediction
and intelligent retention support system.

The API provides machine learning predictions,
customer-level explanations and retention support services.
"""


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_DIR = PROJECT_ROOT / "models"

DOCUMENTS_DIR = PROJECT_ROOT / "documents"

REPORTS_DIR = PROJECT_ROOT / "reports"


# Machine learning artefacts
MODEL_PATH = MODEL_DIR / "churn_model.joblib"

METADATA_PATH = MODEL_DIR / "model_metadata.json"

SCHEMA_PATH = MODEL_DIR / "feature_schema.json"

MANIFEST_PATH = MODEL_DIR / "model_manifest.json"


# Prediction configuration
POSITIVE_CLASS = 1

DEFAULT_EXPLANATION_COUNT = 5
