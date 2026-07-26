
import sys
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features import create_features


MODEL_PATH = PROJECT_ROOT / "models" / "churn_model_v1.joblib"
MODEL_VERSION = "1.0"

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="Customer Churn Prediction API",
    version=MODEL_VERSION
)


class CustomerInput(BaseModel):
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0)
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_version": MODEL_VERSION
    }


@app.post("/predict")
def predict_churn(customer: CustomerInput):
    customer_df = pd.DataFrame([customer.model_dump()])
    model_input = create_features(customer_df)

    predicted_class = int(model.predict(model_input)[0])

    positive_class_index = list(model.classes_).index(1)
    churn_probability = float(
        model.predict_proba(model_input)[0][positive_class_index]
    )

    return {
        "prediction": "Churn" if predicted_class == 1 else "No Churn",
        "churn_probability": round(churn_probability, 4),
        "model_version": MODEL_VERSION
    }
