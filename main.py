from fastapi import FastAPI
import pickle
import pandas as pd
import numpy as np
import os
from typing import List
from pydantic import BaseModel
from datetime import datetime, timedelta

app = FastAPI(title="Stock Forecast API")

# ----------------------------
# Load LSTM models
# ----------------------------
loaded_lstm = {}
for file in os.listdir():
    if file.endswith("_lstm.pkl"):
        ticker = file.replace("_lstm.pkl", "")
        with open(file, "rb") as f:
            saved = pickle.load(f)
        loaded_lstm[ticker] = saved

# ----------------------------
# Load exogenous models
# ----------------------------
exogen_models = {}
exogen_tickers = ["Nickel", "Gold", "Copper",
                  "USDtoIDR", "Coal"]  # adjust as needed

for ticker in exogen_tickers:
    with open(f"{ticker}_hybrid.pkl", "rb") as f:
        saved = pickle.load(f)
    exogen_models[ticker] = saved

# ----------------------------
# Forecast input schema
# ----------------------------


class ForecastRequest(BaseModel):
    tickers: List[str]
    start_date: str  # e.g., "2025-01-01"
    end_date: str    # e.g., "2025-01-30"

# ----------------------------
# Recursive forecast function
# ----------------------------


def recursive_forecast(model, scaler_X, scaler_y, last_sequence, future_exogen, n_forecast):
    predictions = []
    seq = last_sequence.copy()
    for i in range(n_forecast):
        exog_row = future_exogen[i].reshape(1, -1)
        exog_scaled = scaler_X.transform(exog_row)
        seq_input = seq[-1].copy()
        seq_input[1:] = exog_scaled
        seq = np.vstack([seq[1:], seq_input])
        X_input = seq.reshape(1, seq.shape[0], seq.shape[1])
        y_pred_scaled = model.predict(X_input, verbose=0)
        y_pred = scaler_y.inverse_transform(y_pred_scaled)
        predictions.append(y_pred[0, 0])
        seq[-1, 0] = y_pred_scaled
    return predictions

# ----------------------------
# Generate exogenous forecast
# ----------------------------


def generate_exogen_forecast(start_date, end_date):
    forecast_df = pd.DataFrame()
    for ticker, model_data in exogen_models.items():
        model = model_data["prophet"]
        model_xgb = model_data["xgb"]
        last_residuals = model_data["last_residuals"].copy()
        last_date = model_data["last_date"]

        n_forecast = (pd.to_datetime(end_date) - last_date).days
        if n_forecast <= 0:
            continue

        future = model.make_future_dataframe(periods=n_forecast, freq="D")
        prophet_forecast = model.predict(future)
        prophet_forecast = prophet_forecast.set_index(
            "ds")["yhat"].loc[start_date:end_date]

        xgb_forecast = []
        for _ in range(len(prophet_forecast)):
            features = last_residuals[-10:].reshape(1, -1)
            res_pred = model_xgb.predict(features)[0]
            xgb_forecast.append(res_pred)
            last_residuals = np.append(last_residuals, res_pred)

        hybrid_forecast = prophet_forecast.values + np.array(xgb_forecast)
        forecast_df[ticker] = hybrid_forecast

    forecast_df.index = prophet_forecast.index
    return forecast_df

# ----------------------------
# Forecast endpoint
# ----------------------------


@app.post("/forecast")
def forecast(request: ForecastRequest):
    start_date = pd.to_datetime(request.start_date)
    end_date = pd.to_datetime(request.end_date)
    n_forecast = (end_date - start_date).days + 1

    # 1. Generate exogenous forecasts
    exogen_future = generate_exogen_forecast(start_date, end_date)

    results = {}
    for ticker in request.tickers:
        if ticker not in loaded_lstm:
            continue

        model_data = loaded_lstm[ticker]
        last_sequence = model_data["x_seq"][-1]
        model = model_data["model"]
        scaler_X = model_data["scaler_X"]
        scaler_y = model_data["scaler_y"]

        # drop target column from exogen_future if present
        exog_for_lstm = exogen_future.values

        preds = recursive_forecast(
            model, scaler_X, scaler_y, last_sequence, exog_for_lstm, n_forecast)
        results[ticker] = {
            "dates": exogen_future.index.strftime("%Y-%m-%d").tolist(),
            "predicted_close": preds
        }

    return results
