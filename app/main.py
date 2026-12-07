from fastapi import FastAPI,Request
from contextlib import asynccontextmanager
import joblib
import json
from app.schemas import OrderFeatures,PredictionResponse
import pandas as pd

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

    result = {
        "status": "ok",
        "model_version": response.model_version,
        "cutoff_source":"reference",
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
    flagged = (probability >= app.state.reference_cutoff)

    result = {
        "late_probability":probability,
        "flagged":flagged,
        "cutoff_used":app.state.reference_cutoff,
        "cutoff_source":"reference",
        "model_version":app.state.model_version
    }

    return result
