from fastapi import FastAPI,Request
from contextlib import asynccontextmanager
import joblib
import json
from app.schemas import OrderFeatures,PredictionResponse
import pandas as pd
import numpy as np
from datetime import datetime,timezone
from app.monitoring import calculate_psi

@asynccontextmanager
async def lifespan(app: FastAPI):
    model = joblib.load("artifacts/late_delivery_model.joblib")
    app.state.model = model
    with open("artifacts/reference_data.json","r",encoding="utf-8") as file:
        reference_data = json.load(file)

    app.state.reference_data = reference_data

    model_version = reference_data["model_version"]
    app.state.model_version = model_version

    reference_cutoff = reference_data["reference_cutoff"]
    app.state.reference_cutoff = reference_cutoff

    # rolling window 
    app.state.score_window = []
    app.state.window_size = 100
    app.state.alert_budget = 0.20

    # drift monitor
    app.state.feature_window = []
    app.state.feature_window_size = 500

    yield


app = FastAPI(lifespan=lifespan)

@app.get("/")
def read_root():
    return {"Hello": "world"}

# endpoints 
# GET/HEALTH 
"""
should return,
    service status eg 'ok',
    Whether the model is loaded     
    model version
    cutoff source 

"""
@app.get("/health")
def get_health(request: Request):
    response = request.app.state
    model_loaded = response.model is not None

    if len(response.score_window) == response.window_size:
        cutoff_source = "rolling"
    else:
        cutoff_source = "reference"

    result = {
        "status": "ok",
        "model_version": response.model_version,
        "cutoff_source":cutoff_source,
        "model_loaded":model_loaded
        }

    return result

# POST/predict
# recieve an order features 
# pass them to the Ml Model 
@app.post("/predict",response_model=PredictionResponse)
def predict(order_feature: OrderFeatures):
    df = pd.DataFrame([{
        "promised_days":order_feature.promised_days,
        "n_items":order_feature.n_items,
        "n_sellers":order_feature.n_sellers,
        "total_freight":order_feature.total_freight,
        "total_price":order_feature.total_price,
        "total_weight_g":order_feature.total_weight_g,
        "dist":order_feature.dist,
        "weight_missing": order_feature.total_weight_g is None
    }])


    probability = app.state.model.predict_proba(df)[0,1]

    if len(app.state.score_window) < app.state.window_size:
        flagged = (probability >= app.state.reference_cutoff)
        app.state.score_window.append(probability)
        cutoff_source = "reference"

    else:    
        rolling_cutoff = np.percentile(app.state.score_window, 100 *(1-app.state.alert_budget))
        flagged = (probability >= rolling_cutoff)
        app.state.score_window.append(probability)
        app.state.score_window.pop(0)
        cutoff_source = "rolling"

    # drift monitor 
    features = {
        "promised_days":order_feature.promised_days,
        "n_items":order_feature.n_items,
        "n_sellers":order_feature.n_sellers,
        "total_freight":order_feature.total_freight,
        "total_price":order_feature.total_price,
        "total_weight_g":order_feature.total_weight_g,
        "dist":order_feature.dist,
        "weight_missing": order_feature.total_weight_g is None
        }
    
    if len(app.state.feature_window) < app.state.feature_window_size:
        flagged = (probability >= app.state.reference_cutoff)
        app.state.feature_window.append(features)
    
    else:    
        flagged = (probability >= app.state.reference_cutoff)
        app.state.feature_window.append(features)
        app.state.feature_window.pop(0)
        

    result = {
        "late_probability":probability,
        "flagged":flagged,
        "cutoff_used":app.state.reference_cutoff,
        "cutoff_source":cutoff_source,
        "model_version":app.state.model_version
    }

    logging_record ={
        "time recorded": datetime.now(timezone.utc).isoformat(),
        "order_id":order_feature.order_id,
        "late probability": result["late_probability"],
        "cut off used": result["cutoff_used"],
        "cut off source": result["cutoff_source"],
        "flagged": bool(result["flagged"]),
        "model version": result["model_version"],
        "promised_days": order_feature.promised_days,
        "n_items":order_feature.n_items,
        "n_sellers":order_feature.n_sellers,
        "total_freight":order_feature.total_freight,
        "total_price":order_feature.total_price,
        "total_weight_g":order_feature.total_weight_g,
        "dist":order_feature.dist,
        "weight_missing":order_feature.total_weight_g is None
    }

    with open("logs/prediction_logs.jsonl","a",encoding="utf-8") as file:
        file.write(json.dumps(logging_record,ensure_ascii=False) + "\n")

    print("order logged successifully!")

    # print(app.state.feature_window)
    return result

@app.get('/debug/window')
def window(request: Request):
    score_window_length = len(request.app.state.score_window)
    window_size = request.app.state.window_size

    # drift monitor
    feature_window_length = len(request.app.state.feature_window)
    feature_window_size = request.app.state.feature_window_size

    result = {
        "window_length": score_window_length,
        "window_size": window_size,
        "feature_windows_length": feature_window_length,
        "feature_window_size":feature_window_size
    }

    return result

@app.get("/monitor/drift")
def get_drift(request: Request):
    response = request.app.state
    psi = calculate_psi(response.reference_data,response.feature_window)

    if psi < 0.10:
        status = "Stable"
    elif psi < 0.25:
        status = "Warning"
    else:
        status = "Alarm"


    return {
        "psi": psi,
        "status":status
        }


