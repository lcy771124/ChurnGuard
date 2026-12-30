"""Automated integration tests for the ChurnGuard prediction API."""

import json
import math
import unittest

from datetime import datetime, timezone
from pathlib import Path

import httpx


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_ROOT / "reports"

BASE_URL = "http://127.0.0.1:8000"


# Higher-risk customer from the held-out test set
HIGH_RISK_CUSTOMER = {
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


# Lower-risk customer from the held-out test set
LOW_RISK_CUSTOMER = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 13,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "No",
    "OnlineSecurity": "No internet service",
    "OnlineBackup": "No internet service",
    "DeviceProtection": "No internet service",
    "TechSupport": "No internet service",
    "StreamingTV": "No internet service",
    "StreamingMovies": "No internet service",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Mailed check",
    "MonthlyCharges": 19.75,
    "TotalCharges": 265.75
}


class PredictionAPITests(unittest.TestCase):
    """Integration tests against the running FastAPI server."""

    @classmethod
    def setUpClass(cls):

        cls.client = httpx.Client(
            base_url=BASE_URL,
            timeout=30.0,
            trust_env=False
        )

    @classmethod
    def tearDownClass(cls):

        cls.client.close()

    def test_01_api_root(self):
        """API root availability."""

        response = self.client.get("/")

        self.assertEqual(
            response.status_code,
            200
        )

        self.assertEqual(
            response.json()["status"],
            "running"
        )

    def test_02_health_check(self):
        """API health and model availability."""

        response = self.client.get("/health")

        self.assertEqual(
            response.status_code,
            200
        )

        data = response.json()

        self.assertEqual(
            data["status"],
            "healthy"
        )

        self.assertTrue(data["model_loaded"])

        self.assertTrue(data["integrity_verified"])

    def test_03_model_configuration(self):
        """Verify the deployed model configuration."""

        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["model_name"], "XGBoost")

        self.assertEqual(data["model_version"], "1.0.0")

        self.assertAlmostEqual(
            data["decision_threshold"],
            0.34
        )

        self.assertEqual(data["raw_input_features"], 19)

        self.assertEqual(data["engineered_features"], 24)

        self.assertEqual(data["transformed_features"], 50)

    def test_04_high_risk_prediction(self):
        """Verify higher-risk prediction against Notebook results."""

        response = self.client.post(
            "/predict",
            json=HIGH_RISK_CUSTOMER
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertAlmostEqual(
            data["churn_probability"],
            0.658578,
            places=5
        )

        self.assertTrue(data["predicted_churn"])

        self.assertEqual(
            data["predicted_outcome"],
            "Churn"
        )

        self.assertGreater(
            len(data["risk_increasing_factors"]),
            0
        )

        self.assertEqual(
            data["risk_increasing_factors"][0]["feature"],
            "Contract"
        )

    def test_05_low_risk_prediction(self):
        """Verify lower-risk prediction against Notebook results."""

        response = self.client.post(
            "/predict",
            json=LOW_RISK_CUSTOMER
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertAlmostEqual(
            data["churn_probability"],
            0.015984,
            places=5
        )

        self.assertFalse(data["predicted_churn"])

        self.assertEqual(
            data["predicted_outcome"],
            "Retained"
        )

        self.assertGreater(
            len(data["risk_reducing_factors"]),
            0
        )

    def test_06_missing_required_field(self):
        """Reject missing required fields."""

        customer = HIGH_RISK_CUSTOMER.copy()

        customer.pop("Contract")

        response = self.client.post(
            "/predict",
            json=customer
        )

        self.assertEqual(response.status_code, 422)

        self.assertIn(
            "Contract",
            str(response.json()["detail"])
        )

    def test_07_negative_monthly_charges(self):
        """Reject negative monthly charges."""

        customer = HIGH_RISK_CUSTOMER.copy()

        customer["MonthlyCharges"] = -50

        response = self.client.post(
            "/predict",
            json=customer
        )

        self.assertEqual(response.status_code, 422)

        self.assertIn(
            "MonthlyCharges",
            response.json()["detail"][0]["loc"]
        )

    def test_08_negative_tenure(self):
        """Reject negative customer tenure."""

        customer = HIGH_RISK_CUSTOMER.copy()

        customer["tenure"] = -12

        response = self.client.post(
            "/predict",
            json=customer
        )

        self.assertEqual(response.status_code, 422)

        self.assertIn(
            "tenure",
            response.json()["detail"][0]["loc"]
        )

    def test_09_invalid_contract(self):
        """Reject unsupported contract categories."""

        customer = HIGH_RISK_CUSTOMER.copy()

        customer["Contract"] = "Five year"

        response = self.client.post(
            "/predict",
            json=customer
        )

        self.assertEqual(response.status_code, 422)

        self.assertIn(
            "Contract",
            response.json()["detail"][0]["loc"]
        )

    def test_10_invalid_senior_citizen(self):
        """Reject invalid binary indicator values."""

        customer = HIGH_RISK_CUSTOMER.copy()

        customer["SeniorCitizen"] = 3

        response = self.client.post(
            "/predict",
            json=customer
        )

        self.assertEqual(response.status_code, 422)

        self.assertIn(
            "SeniorCitizen",
            response.json()["detail"][0]["loc"]
        )

    def test_11_inconsistent_internet_services(self):
        """Reject inconsistent internet service attributes."""

        customer = LOW_RISK_CUSTOMER.copy()

        customer["OnlineSecurity"] = "Yes"

        response = self.client.post(
            "/predict",
            json=customer
        )

        self.assertEqual(response.status_code, 422)

        self.assertIn(
            "Internet-related services",
            response.json()["detail"][0]["msg"]
        )

    def test_12_inconsistent_phone_services(self):
        """Reject inconsistent phone service attributes."""

        customer = HIGH_RISK_CUSTOMER.copy()

        customer["PhoneService"] = "No"

        customer["MultipleLines"] = "Yes"

        response = self.client.post(
            "/predict",
            json=customer
        )

        self.assertEqual(response.status_code, 422)

        self.assertIn(
            "MultipleLines",
            response.json()["detail"][0]["msg"]
        )

    def test_13_unexpected_input_field(self):
        """Reject unexpected input variables."""

        customer = HIGH_RISK_CUSTOMER.copy()

        customer["UnexpectedFeature"] = 100

        response = self.client.post(
            "/predict",
            json=customer
        )

        self.assertEqual(response.status_code, 422)

        self.assertIn(
            "UnexpectedFeature",
            response.json()["detail"][0]["loc"]
        )

    def test_14_shap_reconstruction(self):
        """Verify SHAP additivity for both customer profiles."""

        for customer in [
            HIGH_RISK_CUSTOMER,
            LOW_RISK_CUSTOMER
        ]:

            response = self.client.post(
                "/predict",
                json=customer
            )

            self.assertEqual(response.status_code, 200)

            data = response.json()

            positive = data["risk_increasing_factors"]

            negative = data["risk_reducing_factors"]

            self.assertTrue(
                all(
                    item["shap_contribution"] >= 0
                    for item in positive
                )
            )

            self.assertTrue(
                all(
                    item["shap_contribution"] <= 0
                    for item in negative
                )
            )

            margin = (
                data["baseline_log_odds"]
                + sum(
                    item["shap_contribution"]
                    for item in positive
                )
                + sum(
                    item["shap_contribution"]
                    for item in negative
                )
                + data["remaining_shap_contribution"]
            )

            reconstructed_probability = (
                1 / (1 + math.exp(-margin))
            )

            self.assertAlmostEqual(
                reconstructed_probability,
                data["churn_probability"],
                delta=1e-5
            )

    def test_15_prediction_reproducibility(self):
        """Verify repeated prediction consistency."""

        first_response = self.client.post(
            "/predict",
            json=HIGH_RISK_CUSTOMER
        )

        second_response = self.client.post(
            "/predict",
            json=HIGH_RISK_CUSTOMER
        )

        self.assertEqual(first_response.status_code, 200)

        self.assertEqual(second_response.status_code, 200)

        self.assertEqual(
            first_response.json(),
            second_response.json()
        )


class ReportingTestResult(unittest.TextTestResult):
    """Collect individual test outcomes for reporting."""

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.records = []

    def record_result(self, test, status):

        self.records.append({
            "test": test.id().split(".")[-1],
            "description": test.shortDescription(),
            "status": status
        })

    def addSuccess(self, test):

        super().addSuccess(test)

        self.record_result(test, "Passed")

    def addFailure(self, test, err):

        super().addFailure(test, err)

        self.record_result(test, "Failed")

    def addError(self, test, err):

        super().addError(test, err)

        self.record_result(test, "Error")


def run_api_tests():
    """Execute the API test suite and save its report."""

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        PredictionAPITests
    )

    runner = unittest.TextTestRunner(
        verbosity=2,
        resultclass=ReportingTestResult
    )

    result = runner.run(suite)

    passed = sum(
        record["status"] == "Passed"
        for record in result.records
    )

    report = {
        "project": "ChurnGuard",
        "test_type": "API Integration Testing",
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "base_url": BASE_URL,
        "total_tests": result.testsRun,
        "passed": passed,
        "failed": len(result.failures),
        "errors": len(result.errors),
        "success_rate": round(
            100 * passed / result.testsRun,
            2
        ) if result.testsRun else 0,
        "test_results": result.records
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        REPORT_DIR / "api_test_report.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("CHURNGUARD API INTEGRATION TEST SUMMARY")
    print("=" * 65)

    print(f"Total tests: {report['total_tests']}")
    print(f"Passed: {report['passed']}")
    print(f"Failed: {report['failed']}")
    print(f"Errors: {report['errors']}")

    print(
        f"Success rate: "
        f"{report['success_rate']:.2f}%"
    )

    print(f"\nReport saved to: {report_path}")

    if result.wasSuccessful() and result.testsRun == 15:

        print("\nAll API integration tests passed.")

    else:

        print("\nAPI integration testing requires review.")

        raise SystemExit(1)


if __name__ == "__main__":
    run_api_tests()
