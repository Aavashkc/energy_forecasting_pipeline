import os
import json
import joblib
import numpy as np
import pandas as pd
from prophet import Prophet
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create calendar and lag features for gradient boosting."""
    df = df.copy()
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.day_of_week
    df["month"] = df["timestamp"].dt.month
    df["day_of_year"] = df["timestamp"].dt.dayofyear
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Lag features (24 hours ago and 7 days ago) + rolling 24h mean
    df["lag_24h"] = df["load_mw"].shift(24)
    df["lag_168h"] = df["load_mw"].shift(168)
    df["rolling_mean_24h"] = df["load_mw"].shift(24).rolling(window=24).mean()
    return df

def train_and_evaluate():
    os.makedirs("models", exist_ok=True)
    data_path = os.path.join("data", "energy_data.csv")
    df = pd.read_csv(data_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Time-based split: last 14 days (336 hours) as test set
    test_hours = 24 * 14
    train_df = df.iloc[:-test_hours].copy()
    test_df = df.iloc[-test_hours:].copy()

    print(f"Training rows: {len(train_df):,} | Testing rows (last 14 days): {len(test_df):,}")

    # ---------------------------------------------------------
    # 1. Model A: Prophet (Baseline Statistical Time-Series)
    # ---------------------------------------------------------
    print("\nTraining Prophet model...")
    prophet_train = train_df[["timestamp", "load_mw"]].rename(columns={"timestamp": "ds", "load_mw": "y"})
    prophet_model = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True)
    prophet_model.fit(prophet_train)

    future = test_df[["timestamp"]].rename(columns={"timestamp": "ds"})
    prophet_forecast = prophet_model.predict(future)
    prophet_preds = prophet_forecast["yhat"].values

    prophet_mae = mean_absolute_error(test_df["load_mw"], prophet_preds)
    prophet_rmse = root_mean_squared_error(test_df["load_mw"], prophet_preds)
    print(f"Prophet  -> MAE: {prophet_mae:.2f} MW | RMSE: {prophet_rmse:.2f} MW")

    # ---------------------------------------------------------
    # 2. Model B: LightGBM (Feature-Engineered ML Model)
    # ---------------------------------------------------------
    print("\nTraining LightGBM model...")
    featured_df = create_time_features(df).dropna().reset_index(drop=True)
    feature_cols = ["hour", "day_of_week", "month", "day_of_year", "is_weekend", "wind_mw", "lag_24h", "lag_168h", "rolling_mean_24h"]

    lgb_train = featured_df.iloc[:-test_hours]
    lgb_test = featured_df.iloc[-test_hours:]

    lgb_model = lgb.LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbose=-1
    )
    lgb_model.fit(lgb_train[feature_cols], lgb_train["load_mw"])
    lgb_preds = lgb_model.predict(lgb_test[feature_cols])

    lgb_mae = mean_absolute_error(lgb_test["load_mw"], lgb_preds)
    lgb_rmse = root_mean_squared_error(lgb_test["load_mw"], lgb_preds)
    print(f"LightGBM -> MAE: {lgb_mae:.2f} MW | RMSE: {lgb_rmse:.2f} MW")

    # ---------------------------------------------------------
    # 3. Save Models, Predictions & Evaluation Metrics
    # ---------------------------------------------------------
    joblib.dump(prophet_model, os.path.join("models", "prophet_model.joblib"))
    joblib.dump(lgb_model, os.path.join("models", "lgb_model.joblib"))

    results_df = lgb_test[["timestamp", "load_mw", "wind_mw"]].copy()
    results_df["prophet_pred"] = np.round(prophet_preds, 2)
    results_df["lgb_pred"] = np.round(lgb_preds, 2)
    results_df.to_csv(os.path.join("data", "test_predictions.csv"), index=False)

    metrics = {
        "prophet": {"mae": round(prophet_mae, 2), "rmse": round(prophet_rmse, 2)},
        "lightgbm": {"mae": round(lgb_mae, 2), "rmse": round(lgb_rmse, 2)},
        "feature_cols": feature_cols
    }
    with open(os.path.join("models", "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nSaved trained models to models/ and test predictions to data/test_predictions.csv!")

if __name__ == "__main__":
    train_and_evaluate()
