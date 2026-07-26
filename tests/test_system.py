
import sys
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.main import app
from src.features import create_features


client = TestClient(app)

SAMPLE_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.0,
    "TotalCharges": 190.0
}


def test_feature_engineering():
    customer_df = pd.DataFrame([SAMPLE_CUSTOMER])
    featured_data = create_features(customer_df)

    expected_features = [
        "TotalServices",
        "AverageMonthlySpend",
        "TenureGroup",
        "SupportGap",
        "MonthToMonthElectronicCheck"
    ]

    for feature in expected_features:
        assert feature in featured_data.columns

    assert featured_data[expected_features].isna().sum().sum() == 0


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_version"] == "1.0"


def test_prediction_endpoint():
    response = client.post(
        "/predict",
        json=SAMPLE_CUSTOMER
    )

    result = response.json()

    assert response.status_code == 200
    assert result["prediction"] in ["Churn", "No Churn"]
    assert 0 <= result["churn_probability"] <= 1
    assert result["model_version"] == "1.0"


def test_invalid_customer_is_rejected():
    invalid_customer = SAMPLE_CUSTOMER.copy()
    invalid_customer["tenure"] = -1

    response = client.post(
        "/predict",
        json=invalid_customer
    )

    assert response.status_code == 422
