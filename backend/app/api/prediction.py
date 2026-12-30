"""API routes for customer churn prediction."""

import logging

from fastapi import (
    APIRouter,
    HTTPException,
    Request,
    status,
)

from backend.app.schemas.prediction import (
    CustomerInput,
    PredictionResponse,
)


logger = logging.getLogger(__name__)

router = APIRouter(
    tags=["Churn Prediction"]
)


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict customer churn",
    description=(
        "Predict customer churn probability using the "
        "optimised XGBoost classifier and return "
        "customer-level SHAP explanations."
    ),
    responses={
        422: {
            "description": "Invalid customer input"
        },
        503: {
            "description": "Prediction service unavailable"
        },
        500: {
            "description": "Prediction processing failed"
        }
    }
)
def predict_customer_churn(
    customer: CustomerInput,
    request: Request
) -> PredictionResponse:
    """Generate an explainable customer churn prediction."""

    service = request.app.state.prediction_service

    if not service.is_loaded:

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction service is unavailable."
        )

    try:

        from backend.app.services.history_db import record_history
        return record_history(request, "/predict", service.predict(customer))

    except Exception as exc:

        logger.exception(
            "Customer churn prediction failed."
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to generate the prediction."
        ) from exc
