
from pydantic import BaseModel, Field


class PropertyInput(BaseModel):
    area: str
    living_area_sqm: float = Field(gt=0)
    bedrooms: int = Field(ge=0)
    bathrooms: int = Field(ge=0)
    year_built: int = Field(ge=1800, le=2100)
    balcony: str
    property_type: str


class PredictionResponse(BaseModel):
    predicted_price_sek: float
    currency: str = "SEK"
