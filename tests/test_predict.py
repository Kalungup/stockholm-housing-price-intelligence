from src.models.predict import predict_price


def test_predict_price_returns_number():

    property_data = {
        "area": "Solna",
        "living_area_sqm": 100,
        "bedrooms": 3,
        "bathrooms": 2,
        "year_built": 2015,
        "balcony": "Yes",
        "property_type": "house"
    }

    prediction = predict_price(property_data)

    assert isinstance(prediction, float)
    assert prediction > 0