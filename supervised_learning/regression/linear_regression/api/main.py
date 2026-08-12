"""
LINEAR REGRESSION - FastAPI Prediction Service
===============================================

This file is the API folder's PREDICTION step. It:
    1. Loads the model saved by train.py.
    2. Serves one endpoint: POST /predict.

Start the server with:
    python main.py
    # or: uvicorn main:app --reload

Call it (curl, Postman, Swagger UI at http://localhost:8000/docs):
    curl -X POST http://localhost:8000/predict \\
        -H "Content-Type: application/json" \\
        -d '{"age": 0.05, "sex": 0.0, "bmi": 0.1, "bp": 0.2, "s1": 0.1, "s2": 0.0, "s3": 0.0, "s4": 0.0, "s5": 0.0, "s6": 0.0}'
"""

import sys
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

# Where train.py saved its output.
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "saved_models" / "model.joblib"
SCALER_PATH = BASE_DIR / "saved_models" / "scaler.joblib"

# Fail early with a clear message if training was never run.
if not MODEL_PATH.exists():
    raise RuntimeError("No saved model found. Run 'python train.py' first.")

# Load the model and scaler once at startup.
model = joblib.load(str(MODEL_PATH))
scaler = joblib.load(str(SCALER_PATH))
feature_names = model.feature_names  # e.g. ["age", "sex", "bmi", ...]


# ----------------------------------------------------------------------
# Pydantic models
# ----------------------------------------------------------------------
class PredictRequest(BaseModel):
    """
    Request body: a flat JSON object where keys are feature names, e.g.
        {"age": 0.05, "sex": 0.0, "bmi": 0.1, ...}
    `extra="allow"` accepts any keys; we validate them against the real
    feature names inside the endpoint.
    """
    model_config = ConfigDict(extra="allow")


class PredictResponse(BaseModel):
    """Response body: the predicted value."""
    prediction: float


# ----------------------------------------------------------------------
# FastAPI app
# ----------------------------------------------------------------------
app = FastAPI(title="Linear Regression Prediction API")


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    Send feature values as JSON, get a prediction back.

    Example request:
        {"age": 0.05, "sex": 0.0, "bmi": 0.1, "bp": 0.2,
         "s1": 0.1, "s2": 0.0, "s3": 0.0, "s4": 0.0, "s5": 0.0, "s6": 0.0}

    Example response:
        {"prediction": 125.32}
    """
    # Turn the request into a plain dictionary of the user's values.
    user_values = request.model_dump()

    # 1) Check every required feature is present.
    missing = [name for name in feature_names if name not in user_values]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing feature(s): {missing}. Required: {feature_names}",
        )

    # 2) Reject unexpected keys (catches typos).
    extra = [name for name in user_values if name not in feature_names]
    if extra:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown feature(s): {extra}. Valid features: {feature_names}",
        )

    # 3) Build a row of values in the model's feature order.
    try:
        values = [float(user_values[name]) for name in feature_names]
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="All values must be numbers.")

    # 4) Scale with the SAME scaler used in training, then predict.
    sample = scaler.transform(np.array([values]).reshape(1, -1))
    prediction = float(model.predict(sample)[0])

    return PredictResponse(prediction=round(prediction, 4))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
