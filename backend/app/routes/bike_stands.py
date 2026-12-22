from typing import List, Optional

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field, model_validator

from app.controllers.bike_stands import (
    bike_stands_example,
    bike_stands_info,
    predict_bike_stands,
    predict_bike_stands_batch,
)

bike_stands_router = APIRouter(prefix="/predict", tags=["bike-stands"])


class BikeStandsPayload(BaseModel):
    values: List[float] = Field(
        ...,
        description=(
            "Chronologically ordered available_bike_stands values "
            "(oldest to newest), exactly 186 values"
        ),
    )


class BikeStandsBatchPayload(BaseModel):
    samples: List[List[float]] = Field(
        ...,
        min_length=1,
        description="List of 186-value sequences",
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_input(cls, data):
        if isinstance(data, list):
            return {"samples": data}
        if isinstance(data, dict) and "samples" not in data:
            for key in ("sequences", "windows", "inputs", "items", "rows"):
                if key in data:
                    return {"samples": data[key]}
        return data


@bike_stands_router.get("/bike-stands/info")
def info():
    return bike_stands_info()


@bike_stands_router.get("/bike-stands/example")
def example():
    return bike_stands_example()


@bike_stands_router.post("/bike-stands")
def predict(
    payload: BikeStandsPayload,
    model: Optional[str] = Query(
        default=None,
        description="Model to use: 'gru' (default) or 'lstm'",
    ),
):
    result = predict_bike_stands(payload.values, model)
    return {"prediction": result["prediction"]}


@bike_stands_router.post("/bike-stands/batch")
def predict_batch(
    payload: BikeStandsBatchPayload,
    model: Optional[str] = Query(
        default=None,
        description="Model to use: 'gru' (default) or 'lstm'",
    ),
):
    result = predict_bike_stands_batch(payload.samples, model)
    return {"predictions": result["predictions"]}
