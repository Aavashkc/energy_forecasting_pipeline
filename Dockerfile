FROM python:3.11-slim

WORKDIR /app

# Install system dependencies required by LightGBM and Prophet
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Run data fetch & model training during build if artifacts don't exist
RUN python src/fetch_data.py && python src/train.py

EXPOSE 8000 8501
