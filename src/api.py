import os
import json
import joblib
import pandas as pd
from datetime import datetime
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="Nordic Energy Demand Forecasting API",
    description="Serves hourly electricity load forecasts using Prophet & LightGBM.",
    version="1.0.0"
)

# Load trained models and metrics at startup
LGB_MODEL_PATH = os.path.join("models", "lgb_model.joblib")
PROPHET_MODEL_PATH = os.path.join("models", "prophet_model.joblib")
METRICS_PATH = os.path.join("models", "metrics.json")

lgb_model = joblib.load(LGB_MODEL_PATH) if os.path.exists(LGB_MODEL_PATH) else None
prophet_model = joblib.load(PROPHET_MODEL_PATH) if os.path.exists(PROPHET_MODEL_PATH) else None
metrics = json.load(open(METRICS_PATH)) if os.path.exists(METRICS_PATH) else {}

class ForecastRequest(BaseModel):
    timestamp: str = Field(..., example="2026-12-16 14:00:00", description="Target timestamp (YYYY-MM-DD HH:MM:SS)")
    wind_mw: float = Field(1800.0, example=2100.0, description="Expected onshore wind generation (MW)")
    lag_24h: float = Field(10200.0, example=10500.0, description="Electricity load 24 hours ago (MW)")
    lag_168h: float = Field(10100.0, example=10300.0, description="Electricity load 7 days ago (MW)")
    rolling_mean_24h: float = Field(9950.0, example=10150.0, description="Previous 24h average load (MW)")

@app.get("/")
def health_check():
    return {
        "status": "healthy",
        "models_loaded": {
            "lightgbm": lgb_model is not None,
            "prophet": prophet_model is not None
        },
        "evaluation_metrics": metrics
    }

@app.post("/predict")
def predict_load(req: ForecastRequest):
    if lgb_model is None or prophet_model is None:
        raise HTTPException(status_code=503, detail="Models not loaded. Run src/train.py first.")

    try:
        ts = pd.to_datetime(req.timestamp)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid timestamp format. Use YYYY-MM-DD HH:MM:SS")

    # 1. LightGBM prediction
    features = pd.DataFrame([{
        "hour": ts.hour,
        "day_of_week": ts.dayofweek,
        "month": ts.month,
        "day_of_year": ts.dayofyear,
        "is_weekend": int(ts.dayofweek >= 5),
        "wind_mw": req.wind_mw,
        "lag_24h": req.lag_24h,
        "lag_168h": req.lag_168h,
        "rolling_mean_24h": req.rolling_mean_24h
    }])
    lgb_pred = float(lgb_model.predict(features)[0])

    # 2. Prophet prediction
    prophet_df = pd.DataFrame({"ds": [ts]})
    prophet_pred = float(prophet_model.predict(prophet_df)["yhat"].iloc[0])

    return {
        "timestamp": str(ts),
        "lightgbm_forecast_mw": round(lgb_pred, 2),
        "prophet_forecast_mw": round(prophet_pred, 2),
        "ensemble_average_mw": round((lgb_pred + prophet_pred) / 2, 2)
    }
