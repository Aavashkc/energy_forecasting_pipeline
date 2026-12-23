# ⚡ Nordic Grid Electricity Demand Forecasting Pipeline

An end-to-end Machine Learning and Data Engineering pipeline that forecasts hourly Nordic/Finnish electricity demand (MW) by comparing **Facebook Prophet** against a feature-engineered **LightGBM** model, served via **FastAPI** and visualized in **Streamlit**, fully containerized with **Docker**.

## Architecture
1. **Data Ingestion (`src/fetch_data.py`):** Collects and cleans 17,520 hourly records (2 years) of grid electricity load and onshore wind generation.
2. **Feature Engineering & Training (`src/train.py`):** Generates calendar indicators, weekend flags, 24h/168h lag features, and 24h rolling averages. Evaluates Prophet vs. LightGBM on a 14-day chronological holdout test set.
3. **REST API (`src/api.py`):** Serves real-time predictions via FastAPI with Pydantic input validation and automatic Swagger documentation.
4. **Interactive Dashboard (`app.py`):** Displays KPI comparisons, actual vs. predicted load charts, and a live what-if simulator.
5. **Containerization (`Dockerfile`, `docker-compose.yml`):** Multi-service deployment running both API and dashboard.

## Model Performance (14-Day Holdout Test)
- **LightGBM:** MAE `231.02 MW` | RMSE `286.37 MW`
- **Prophet:** MAE `233.77 MW` | RMSE `293.43 MW`

## Quick Start (Docker)
```bash
docker compose up --build
```
- **Dashboard:** http://localhost:8501
- **API Docs:** http://localhost:8000/docs
