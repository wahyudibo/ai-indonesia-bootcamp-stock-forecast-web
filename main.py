from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from starlette.requests import Request
import pickle
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

# --- CONFIG ---
MODEL_DIR = "./models/lstm"
EXOG_DIR = "./models/exogen"
TIME_STEPS_DEFAULT = 30

app = FastAPI()
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

# --- LOAD LSTM MODELS ---
loaded_lstm = {}
for file in os.listdir(MODEL_DIR):
    if file.endswith("_lstm.pkl"):
        ticker = file.replace("_lstm.pkl", "")
        with open(os.path.join(MODEL_DIR, file), "rb") as f:
            saved = pickle.load(f)
        loaded_lstm[ticker] = {
            "model": saved["model"],
            "x_seq": saved["X_seq"],
            "scaler_y": saved["scaler_y"],
            "scaler_X": saved["scaler_X"],
            "time_steps": saved["time_steps"]
        }

# --- LOAD HYBRID EXOGENOUS MODELS ---
pickle_exogen = []
for file in os.listdir(EXOG_DIR):
    if file.endswith("_hybrid.pkl"):
        ticker = file.replace("_hybrid.pkl", "")
        with open(os.path.join(EXOG_DIR, file), "rb") as f:
            saved_model = pickle.load(f)
        pickle_exogen.append({
            "ticker": ticker,
            "model": saved_model["prophet"],
            "model_xgb": saved_model["xgb"],
            "last_residuals": saved_model["last_residuals"],
            "last_date": saved_model["last_date"]
        })

# -------------------------------
# UTIL: Generate exogenous forecasts
# -------------------------------


def generate_exogen_forecast(start_date, end_date):
    """
    Generate hybrid (Prophet + XGB) forecasts for all tickers
    and pivot into wide format for LSTM input.
    """
    forecast_exogen = {}

    for tickers in pickle_exogen:
        n_forecast = (end_date - tickers["last_date"]).days
        if n_forecast <= 0:
            continue

        # Prophet forecast
        future = tickers["model"].make_future_dataframe(
            periods=n_forecast, freq="D")
        forecast_prophet = tickers["model"].predict(future)
        prophet_forecast = forecast_prophet.set_index(
            "ds")["yhat"].loc[start_date:end_date]

        # XGB residual forecast
        xgb_forecast = []
        residuals_roll = tickers["last_residuals"].copy()
        for _ in range(len(prophet_forecast)):
            features = residuals_roll[-10:].reshape(1, -1)
            res_pred = tickers["model_xgb"].predict(features)[0]
            xgb_forecast.append(res_pred)
            residuals_roll = np.append(residuals_roll, res_pred)

        hybrid_forecast = prophet_forecast.values + np.array(xgb_forecast)

        res = pd.DataFrame({
            "Date": prophet_forecast.index,
            "Hybrid": hybrid_forecast
        })
        forecast_exogen[tickers["ticker"]] = res

    # Merge into pivot table
    all_forecasts = []
    for ticker, df_forecast in forecast_exogen.items():
        temp = df_forecast.copy()
        temp["Ticker"] = ticker
        all_forecasts.append(temp)

    forecast_df = pd.concat(all_forecasts, ignore_index=True)
    pivot_forecast = forecast_df.pivot(
        index="Date", columns="Ticker", values="Hybrid").reset_index()
    return pivot_forecast

# -------------------------------
# UTIL: Recursive LSTM forecast
# -------------------------------


def recursive_forecast(model, scaler_X, scaler_y, last_sequence, future_exogen, n_forecast):
    """
    Rolling forecast for LSTM using exogenous features
    """
    predictions = []
    seq = last_sequence.copy()

    for i in range(n_forecast):
        exog_row = future_exogen.iloc[i].values.reshape(1, -1)
        exog_scaled = scaler_X.transform(exog_row)

        # replace exogenous features in sequence
        seq_input = seq[-1].copy()
        seq_input[1:] = exog_scaled

        seq = np.vstack([seq[1:], seq_input])
        X_input = seq.reshape(1, seq.shape[0], seq.shape[1])

        y_pred_scaled = model.predict(X_input, verbose=0)
        y_pred = scaler_y.inverse_transform(y_pred_scaled)[0, 0]
        predictions.append(y_pred)

        seq[-1, 0] = y_pred_scaled

    return predictions

# -------------------------------
# WEB FORM ROUTE
# -------------------------------


@app.get("/", response_class=HTMLResponse)
async def landing(request: Request):
    stocks = list(loaded_lstm.keys())
    today = datetime.today()
    start_date = today.strftime("%Y-%m-%d")
    end_date = (today + timedelta(days=30)).strftime("%Y-%m-%d")
    return templates.TemplateResponse("index.html", {
        "request": request,
        "stocks": stocks,
        "start_date": start_date,
        "end_date": end_date
    })

# -------------------------------
# JSON PREDICTION ROUTE
# -------------------------------


@app.post("/api/predict")
async def predict(stock: str = Form(...),
                  start_date: str = Form(...),
                  end_date: str = Form(...)):

    if stock not in loaded_lstm:
        return JSONResponse({"error": f"Unknown stock: {stock}"})

    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    n_days = (end_dt - start_dt).days + 1

    # Generate exogenous forecast (Prophet + XGB)
    pivot_forecast = generate_exogen_forecast(start_dt, end_dt)

    # Drop Date + Nickel for exogenous features
    future_exogen = pivot_forecast.drop(columns=["Date", "Nickel"])

    # Predict with LSTM
    saved = loaded_lstm[stock]
    last_sequence = saved["x_seq"][-1]
    preds = recursive_forecast(
        saved["model"], saved["scaler_X"], saved["scaler_y"],
        last_sequence, future_exogen, n_days
    )

    # Historic values (last TIME_STEPS days)
    hist_seq = saved["x_seq"][-saved["time_steps"]:, 0, 0]
    historic = saved["scaler_y"].inverse_transform(
        hist_seq.reshape(-1, 1)).ravel()
    historic_dates = pd.date_range(
        start=start_dt - timedelta(days=saved["time_steps"]),
        end=start_dt - timedelta(days=1)
    )
    forecast_dates = pd.date_range(start=start_dt, end=end_dt)

    return JSONResponse({
        "historic": {
            "dates": [d.strftime("%Y-%m-%d") for d in historic_dates],
            "values": [float(v) for v in historic],   # cast to Python float
        },
        "predicted": {
            "dates": [d.strftime("%Y-%m-%d") for d in forecast_dates],
            "values": [float(v) for v in preds],      # cast to Python float
        },
    })
