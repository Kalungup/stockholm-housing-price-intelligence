from pathlib import Path

import joblib
import pandas as pd


# Locate the project root and model artifact
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "housing_price_model.joblib"
)


def load_model():
    """Load the saved housing price prediction pipeline."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def predict_price(property_data: dict) -> float:
    """Predict the price of a property in SEK."""

    model = load_model()

    input_data = pd.DataFrame([property_data])

    prediction = model.predict(input_data)

    return float(prediction[0])