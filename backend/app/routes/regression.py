from typing import List, Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field, model_validator

from app.controllers.regression import (
    predict_bike_rentals_batch,
    predict_regression,
    predict_regression_batch,
    regression_info,
)

router = APIRouter(prefix="/regression", tags=["regression"])
bike_rentals_router = APIRouter(prefix="/predict", tags=["bike-rentals"])


class RegressionPayload(BaseModel):
    features: Optional[List[float]] = Field(
        default=None,
        description="Prebuilt feature vector (20 numbers); alternative to raw fields",
    )
    date: Optional[str] = Field(
        default=None,
        description="Observation date in DD/MM/YYYY format",
    )
    hour: Optional[float] = Field(
        default=None,
        description="Hour of day (0-23)",
    )
    temperature: Optional[float] = None
    humidity: Optional[float] = None
    wind_speed: Optional[float] = None
    visibility: Optional[float] = None
    dew_point_temperature: Optional[float] = None
    solar_radiation: Optional[float] = None
    rainfall: Optional[float] = None
    snowfall: Optional[float] = None
    seasons: Optional[str] = Field(
        default=None,
        description="Ignored by the model; accepted for raw row compatibility",
    )
    holiday: Optional[str] = Field(
        default=None,
        description="Ignored by the model; accepted for raw row compatibility",
    )
    work_hours: Optional[str] = Field(
        default=None,
        description="Ignored by the model; accepted for raw row compatibility",
    )


class RegressionBatchPayload(BaseModel):
    samples: List[List[float]] = Field(
        ...,
        description="List of feature vectors for batch predictions",
    )


class BikeRentalsBatchPayload(BaseModel):
    samples: List[RegressionPayload] = Field(
        ...,
        min_length=1,
        description="List of raw bike_data-style rows",
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_input(cls, data):
        if isinstance(data, list):
            return {"samples": data}
        if isinstance(data, dict) and "samples" not in data:
            for key in ("rows", "records", "items", "inputs"):
                if key in data:
                    return {"samples": data[key]}
        return data


@router.get("/info")
def info():
    return regression_info()


@router.post("/predict")
def predict(payload: RegressionPayload):
    return predict_regression(payload.model_dump(exclude_none=True))


@router.post("/predict-batch")
def predict_batch(payload: RegressionBatchPayload):
    return predict_regression_batch(payload.samples)


@bike_rentals_router.post("/bike-rentals")
def predict_bike_rentals(payload: RegressionPayload):
    result = predict_regression(payload.model_dump(exclude_none=True))
    return {"prediction": result["prediction"]}


@bike_rentals_router.post("/bike-rentals/batch")
def predict_bike_rentals_batch_endpoint(payload: BikeRentalsBatchPayload):
    rows = [sample.model_dump(exclude_none=True) for sample in payload.samples]
    return predict_bike_rentals_batch(rows)
