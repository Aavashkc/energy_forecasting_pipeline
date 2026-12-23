import os
import json
import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Nordic Energy Demand Forecasting", page_icon="⚡", layout="wide")

# Load artifacts
METRICS_PATH = os.path.join("models", "metrics.json")
PREDS_PATH = os.path.join("data", "test_predictions.csv")
LGB_PATH = os.path.join("models", "lgb_model.joblib")
PROPHET_PATH = os.path.join("models", "prophet_model.joblib")

st.title("⚡ Nordic Grid Electricity Demand Forecasting Pipeline")
st.markdown("End-to-end time-series forecasting comparing **Facebook Prophet** vs. **LightGBM** on hourly Finnish/Nordic grid load (MW).")

if not (os.path.exists(METRICS_PATH) and os.path.exists(PREDS_PATH)):
    st.error("Missing trained models or predictions. Run `python src/train.py` first.")
    st.stop()

metrics = json.load(open(METRICS_PATH))
preds_df = pd.read_csv(PREDS_PATH)
preds_df["timestamp"] = pd.to_datetime(preds_df["timestamp"])

# ---------------------------------------------------------
# Section 1: Model Evaluation KPIs
# ---------------------------------------------------------
st.subheader("1. Model Performance Comparison (14-Day Holdout Test)")
col1, col2, col3, col4 = st.columns(4)

lgb_mae = metrics["lightgbm"]["mae"]
prophet_mae = metrics["prophet"]["mae"]
improvement = round(((prophet_mae - lgb_mae) / prophet_mae) * 100, 2)

col1.metric("LightGBM MAE", f"{lgb_mae} MW", delta=f"-{round(prophet_mae - lgb_mae, 2)} MW vs Prophet", delta_color="normal")
col2.metric("LightGBM RMSE", f"{metrics['lightgbm']['rmse']} MW")
col3.metric("Prophet MAE", f"{prophet_mae} MW")
col4.metric("Error Reduction", f"{improvement}%", help="Improvement of feature-engineered LightGBM over baseline Prophet")

# ---------------------------------------------------------
# Section 2: Interactive Forecast Chart
# ---------------------------------------------------------
st.subheader("2. Actual vs. Predicted Hourly Load (MW)")
days_to_show = st.slider("Select forecast window to inspect (days)", min_value=1, max_value=14, value=7)
plot_df = preds_df.tail(days_to_show * 24)

fig = go.Figure()
fig.add_trace(go.Scatter(x=plot_df["timestamp"], y=plot_df["load_mw"], mode="lines", name="Actual Load (MW)", line=dict(color="#1f77b4", width=2.5)))
fig.add_trace(go.Scatter(x=plot_df["timestamp"], y=plot_df["lgb_pred"], mode="lines", name="LightGBM Forecast", line=dict(color="#ff7f0e", width=2, dash="dash")))
fig.add_trace(go.Scatter(x=plot_df["timestamp"], y=plot_df["prophet_pred"], mode="lines", name="Prophet Forecast", line=dict(color="#2ca02c", width=1.8, dash="dot")))

fig.update_layout(
    xaxis_title="Timestamp",
    yaxis_title="Electricity Demand (MW)",
    hovermode="x unified",
    height=430,
    margin=dict(l=20, r=20, t=30, b=20)
)
st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------
# Section 3: Interactive Live Forecast Simulator
# ---------------------------------------------------------
st.subheader("3. Interactive Demand Simulator")
st.caption("Simulate next-hour grid load by adjusting timestamp, onshore wind generation, and lagged consumption.")

lgb_model = joblib.load(LGB_PATH)
prophet_model = joblib.load(PROPHET_PATH)

s_col1, s_col2, s_col3 = st.columns(3)
with s_col1:
    sim_date = st.date_input("Target Date", value=pd.to_datetime("2026-12-16"))
    sim_hour = st.slider("Hour of Day (0–23)", 0, 23, 18)
with s_col2:
    wind_mw = st.number_input("Expected Wind Generation (MW)", min_value=0.0, max_value=6000.0, value=2100.0, step=100.0)
    lag_24h = st.number_input("Load 24 Hours Ago (MW)", min_value=5000.0, max_value=16000.0, value=10800.0, step=100.0)
with s_col3:
    lag_168h = st.number_input("Load 7 Days Ago (MW)", min_value=5000.0, max_value=16000.0, value=10600.0, step=100.0)
    rolling_24h = st.number_input("24h Rolling Average Load (MW)", min_value=5000.0, max_value=16000.0, value=10400.0, step=100.0)

ts = pd.to_datetime(f"{sim_date} {sim_hour:02d}:00:00")
features = pd.DataFrame([{
    "hour": ts.hour,
    "day_of_week": ts.dayofweek,
    "month": ts.month,
    "day_of_year": ts.dayofyear,
    "is_weekend": int(ts.dayofweek >= 5),
    "wind_mw": wind_mw,
    "lag_24h": lag_24h,
    "lag_168h": lag_168h,
    "rolling_mean_24h": rolling_24h
}])

lgb_out = float(lgb_model.predict(features)[0])
prophet_out = float(prophet_model.predict(pd.DataFrame({"ds": [ts]}))["yhat"].iloc[0])

r_col1, r_col2, r_col3 = st.columns(3)
r_col1.success(f"**LightGBM Prediction:** {lgb_out:,.2f} MW")
r_col2.info(f"**Prophet Prediction:** {prophet_out:,.2f} MW")
r_col3.warning(f"**Ensemble Average:** {(lgb_out + prophet_out) / 2:,.2f} MW")
