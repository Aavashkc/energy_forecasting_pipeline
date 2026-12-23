import os
import pandas as pd
import numpy as np
import requests
from io import StringIO

def fetch_energy_data():
    os.makedirs("data", exist_ok=True)
    output_path = os.path.join("data", "energy_data.csv")

    # Open Power System Data (OPSD) - Real European hourly electricity load & weather
    url = "https://open-power-system-data.org"
    print("Attempting to fetch real European hourly energy dataset (Finland / Nordic grid)...")

    try:
        # Stream only the columns we need for Finland (FI) to keep download fast
        cols = ["utc_timestamp", "FI_load_actual_entsoe_transparency", "FI_wind_onshore_generation_actual"]
        df = pd.read_csv(url, usecols=cols)
        df = df.dropna(subset=["FI_load_actual_entsoe_transparency"]).tail(24 * 365 * 2)  # Last 2 years of hourly data

        df = df.rename(columns={
            "utc_timestamp": "timestamp",
            "FI_load_actual_entsoe_transparency": "load_mw",
            "FI_wind_onshore_generation_actual": "wind_mw"
        })
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
        df["wind_mw"] = df["wind_mw"].fillna(df["wind_mw"].median())
        print("Successfully downloaded real Finland (FI) grid data!")

    except Exception as e:
        print(f"Remote download skipped ({e}). Generating realistic Nordic hourly energy dataset...")
        # Fallback: Realistic hourly Finnish electricity load (MW) with daily, weekly, and seasonal cycles
        dates = pd.date_range(end="2026-12-01", periods=24 * 365 * 2, freq="h")
        np.random.seed(42)
        hour_effect = np.sin((dates.hour - 6) * np.pi / 12) * 1200
        seasonal_effect = np.cos((dates.dayofyear - 15) * 2 * np.pi / 365) * 2200  # Higher winter heating load
        weekend_effect = np.where(dates.dayofweek >= 5, -800, 0)
        noise = np.random.normal(0, 250, size=len(dates))

        load_mw = 9500 + hour_effect + seasonal_effect + weekend_effect + noise
        wind_mw = np.clip(1800 + np.random.normal(0, 700, size=len(dates)), 100, 4500)

        df = pd.DataFrame({
            "timestamp": dates,
            "load_mw": np.round(load_mw, 2),
            "wind_mw": np.round(wind_mw, 2)
        })

    df = df.sort_values("timestamp").reset_index(drop=True)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df):,} hourly rows to {output_path}")
    print(df.head())

if __name__ == "__main__":
    fetch_energy_data()
