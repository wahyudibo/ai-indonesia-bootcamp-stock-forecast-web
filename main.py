from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
import pickle
import pandas as pd
from pathlib import Path
from datetime import timedelta

app = FastAPI()
templates = Jinja2Templates(directory="templates")

STOCK_MODELS = {
    "AAPL": "models/aapl_model.pkl",
    "MSFT": "models/msft_model.pkl",
    "GOOG": "models/goog_model.pkl",
}

# Landing page
@app.get("/", response_class=HTMLResponse)
async def get_landing(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

# JSON API: returns historic + predicted
@app.post("/predict/json")
async def predict_json(
    start_date: str = Form(...),
    end_date: str = Form(...),
    stock: str = Form(...)
):
    model_path = Path(STOCK_MODELS.get(stock))
    if not model_path.exists():
        return JSONResponse({"error": "Stock model not found"}, status_code=404)

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    # Parse dates
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)

    # Generate predicted date range
    pred_dates = pd.date_range(start=start_dt, end=end_dt)
    pred_X = pd.DataFrame({"days": range(len(pred_dates))})
    predicted = model.predict(pred_X)

    # Generate historic date range (1 month before start_date)
    hist_start = start_dt - pd.Timedelta(days=30)
    hist_end = start_dt - pd.Timedelta(days=1)
    hist_dates = pd.date_range(start=hist_start, end=hist_end)
    hist_X = pd.DataFrame({"days": range(-30, 0)})
    historic = model.predict(hist_X)  # dummy historic values from model

    return JSONResponse({
        "stock": stock,
        "historic": {
            "dates": hist_dates.strftime("%Y-%m-%d").tolist(),
            "prices": historic.tolist()
        },
        "predicted": {
            "dates": pred_dates.strftime("%Y-%m-%d").tolist(),
            "prices": predicted.tolist()
        }
    })
