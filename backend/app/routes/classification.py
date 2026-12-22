from typing import List, Union

from fastapi import APIRouter
from pydantic import BaseModel, Field, model_validator

from app.controllers.classification import (
    CLASS_NAMES,
    PREDICTION_NAMES,
    decode_and_preprocess,
    predict_image,
    predict_shape,
    predict_shapes_batch,
)

router = APIRouter(prefix="/classification", tags=["classification"])
shapes_router = APIRouter(prefix="/predict", tags=["shapes"])


class ImagePayload(BaseModel):
    image: str = Field(default="", description="Base64 image or image data URL")


class ShapeImagePayload(BaseModel):
    image_base64: str = Field(
        default="",
        description="Base64 image or image data URL",
    )
    image: str = Field(
        default="",
        description="Legacy alias for image_base64",
    )


class ShapeBatchPayload(BaseModel):
    samples: List[Union[ShapeImagePayload, str]] = Field(
        ...,
        min_length=1,
        description="List of image objects or base64 image strings",
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_input(cls, data):
        if isinstance(data, list):
            return {"samples": data}
        if isinstance(data, dict) and "samples" not in data:
            for key in ("images", "inputs", "items", "rows"):
                if key in data:
                    return {"samples": data[key]}
        return data


@router.get("/classes")
def classes():
    return {"class_names": CLASS_NAMES}


@router.post("/preprocess")
def preprocess(payload: ImagePayload):
    pil, arr = decode_and_preprocess(payload.image)
    return {
        "mode": pil.mode,
        "width": pil.width,
        "height": pil.height,
        "shape": list(arr.shape),
    }


@router.post("/predict")
def predict(payload: ImagePayload):
    return predict_image(payload.image)


@shapes_router.post("/shapes")
def predict_shapes(payload: ShapeImagePayload):
    image = payload.image_base64 or payload.image
    result = predict_shape(image)
    return {"prediction": PREDICTION_NAMES[result["class_index"]]}


@shapes_router.post("/shapes/batch")
def predict_shapes_batch_endpoint(payload: ShapeBatchPayload):
    images = []
    for item in payload.samples:
        if isinstance(item, str):
            images.append(item)
        else:
            images.append(item.image_base64 or item.image)
    return {"predictions": predict_shapes_batch(images)}
