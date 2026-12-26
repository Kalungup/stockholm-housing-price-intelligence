
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, Request

from src.models.predict import load_model
from api.schemas import PropertyInput, PredictionResponse
from src.explainability.explanations import explain_prediction


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once when the API starts
    app.state.model = load_model()

    yield

    # Clean up when the API shuts down
    app.state.model = None


app = FastAPI(
    title="Stockholm Housing Price Intelligence API",
    description="An ML-powered housing price prediction service.",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def home():
    return {
        "message": "Stockholm Housing Price Intelligence API",
        "status": "running"
    }


@app.get("/health")
def health(request: Request):
    return {
        "status": "healthy",
        "model_loaded": request.app.state.model is not None
    }


@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict_property(
    property_data: PropertyInput,
    request: Request
):
    model = request.app.state.model

    input_data = pd.DataFrame(
        [property_data.model_dump()]
    )

    prediction = model.predict(input_data)[0]

    return PredictionResponse(
        predicted_price_sek=round(float(prediction), 2)
    )

@app.post("/explain")
def explain_property(
    property_data: PropertyInput,
    request: Request
):
    model = request.app.state.model

    explanation = explain_prediction(
        model,
        property_data.model_dump()
    )

    return explanation