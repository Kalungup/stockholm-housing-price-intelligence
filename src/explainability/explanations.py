
import pandas as pd


def explain_prediction(model, property_data: dict) -> dict:
    """
    Explain one prediction using the fitted linear regression pipeline.

    Returns the prediction, intercept and contribution
    of every transformed feature.
    """

    # Convert the incoming property to a DataFrame
    input_data = pd.DataFrame([property_data])

    # Get the fitted preprocessing and regression steps
    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["regressor"]

    # Apply the same preprocessing used during model training
    transformed_data = preprocessor.transform(input_data)

    # Convert sparse matrices to dense arrays if necessary
    if hasattr(transformed_data, "toarray"):
        transformed_data = transformed_data.toarray()

    # Obtain the transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    # Get the fitted regression coefficients
    coefficients = regressor.coef_

    # Calculate each feature's contribution
    contributions = transformed_data[0] * coefficients

    # Calculate the model intercept
    intercept = float(regressor.intercept_)

    # Reconstruct the prediction
    predicted_price = intercept + contributions.sum()

    # Build an explanation for the API
    feature_contributions = [
        {
            "feature": str(feature),
            "contribution_sek": round(float(contribution), 2)
        }
        for feature, contribution in zip(
            feature_names,
            contributions
        )
    ]

    # Sort from largest positive to most negative contribution
    feature_contributions.sort(
        key=lambda item: item["contribution_sek"],
        reverse=True
    )

    return {
        "predicted_price_sek": round(float(predicted_price), 2),
        "baseline_sek": round(intercept, 2),
        "contributions": feature_contributions
    }
