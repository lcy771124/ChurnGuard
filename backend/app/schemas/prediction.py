"""Request and response schemas for churn prediction."""

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


# Reusable categorical definitions
YesNo = Literal["Yes", "No"]

InternetAddon = Literal[
    "Yes",
    "No",
    "No internet service"
]


# Example customer selected during model evaluation
EXAMPLE_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 1,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 11,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Credit card (automatic)",
    "MonthlyCharges": 84.80,
    "TotalCharges": 906.85
}


class CustomerInput(BaseModel):
    """Original customer attributes required for prediction."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        json_schema_extra={
            "examples": [EXAMPLE_CUSTOMER]
        }
    )

    gender: Literal[
        "Male",
        "Female"
    ]

    SeniorCitizen: int = Field(
        ge=0,
        le=1,
        description="0 = No, 1 = Yes"
    )

    Partner: YesNo

    Dependents: YesNo

    tenure: int = Field(
        ge=0,
        description="Customer tenure in months"
    )

    PhoneService: YesNo

    MultipleLines: Literal[
        "Yes",
        "No",
        "No phone service"
    ]

    InternetService: Literal[
        "DSL",
        "Fiber optic",
        "No"
    ]

    OnlineSecurity: InternetAddon

    OnlineBackup: InternetAddon

    DeviceProtection: InternetAddon

    TechSupport: InternetAddon

    StreamingTV: InternetAddon

    StreamingMovies: InternetAddon

    Contract: Literal[
        "Month-to-month",
        "One year",
        "Two year"
    ]

    PaperlessBilling: YesNo

    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]

    MonthlyCharges: float = Field(
        ge=0,
        description="Current monthly charges"
    )

    TotalCharges: float = Field(
        ge=0,
        description="Total accumulated charges"
    )

    @model_validator(mode="after")
    def validate_service_consistency(self):
        """Validate relationships between service attributes."""

        internet_addons = [
            self.OnlineSecurity,
            self.OnlineBackup,
            self.DeviceProtection,
            self.TechSupport,
            self.StreamingTV,
            self.StreamingMovies
        ]

        if self.InternetService == "No":

            if any(
                value != "No internet service"
                for value in internet_addons
            ):
                raise ValueError(
                    "Internet-related services must be "
                    "'No internet service' when "
                    "InternetService is 'No'."
                )

        else:

            if any(
                value == "No internet service"
                for value in internet_addons
            ):
                raise ValueError(
                    "Customers with internet service must "
                    "use 'Yes' or 'No' for internet add-ons."
                )

        if self.PhoneService == "No":

            if self.MultipleLines != "No phone service":

                raise ValueError(
                    "MultipleLines must be 'No phone service' "
                    "when PhoneService is 'No'."
                )

        elif self.MultipleLines == "No phone service":

            raise ValueError(
                "MultipleLines must be 'Yes' or 'No' "
                "when PhoneService is 'Yes'."
            )

        return self


class RiskFactor(BaseModel):
    """An individual model contribution."""

    feature: str

    value: str | int | float

    shap_contribution: float


class PredictionResponse(BaseModel):
    """Structured churn prediction and SHAP explanation."""

    model: str

    model_version: str

    churn_probability: float = Field(
        ge=0,
        le=1
    )

    decision_threshold: float = Field(
        ge=0,
        le=1
    )

    predicted_churn: bool

    predicted_outcome: Literal[
        "Churn",
        "Retained"
    ]

    baseline_probability: float

    baseline_log_odds: float

    contribution_unit: Literal["log_odds"]

    risk_increasing_factors: list[RiskFactor]

    risk_reducing_factors: list[RiskFactor]

    remaining_shap_contribution: float
