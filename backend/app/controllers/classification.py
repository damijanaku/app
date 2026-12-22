import base64
import binascii
import re
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path

from fastapi import HTTPException, status
from PIL import Image, UnidentifiedImageError
import numpy as np
import tensorflow as tf

DATA_URL_PATTERN = re.compile(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$", re.DOTALL)

MODEL_DIR = Path(__file__).resolve().parents[2] / "ml_models"
MODEL_PATH = MODEL_DIR / "classifier.keras"
SHAPE_MODEL_PATH = MODEL_DIR / "shape_classifier.keras"

IMAGE_SIZE = (28, 28)
RESAMPLING = getattr(Image, "Resampling", Image).BILINEAR

CLASS_NAMES = ["circles", "squares", "triangles"]
PREDICTION_NAMES = ["circle", "square", "triangle"]


@dataclass(frozen=True)
class DecodedImage:
    data: bytes
    mime_type: str


def decode_base64_image(image: str) -> DecodedImage:
    if not isinstance(image, str) or not image.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing base64 image",
        )

    match = DATA_URL_PATTERN.match(image.strip())
    base64_data = match.group(2) if match else image.strip()
    mime_type = match.group(1) if match else "image/png"

    base64_data = "".join(base64_data.split())

    try:
        buffer = base64.b64decode(base64_data, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid Base64 image",
        )

    if not buffer:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid Base64 image",
        )

    return DecodedImage(data=buffer, mime_type=mime_type)


def open_image(data: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(data)) as img:
            img.load()
            return img.copy()
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image data",
        )


def decode_and_preprocess(image: str, size=IMAGE_SIZE):
    decoded = decode_base64_image(image)
    pil = open_image(decoded.data).convert("L").resize(size, RESAMPLING)

    arr = 1.0 - np.asarray(pil, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=-1)[None, ...]  # (1, 28, 28, 1)
    return pil, arr


def preprocess_image(image: str, size=IMAGE_SIZE) -> np.ndarray:
    _, arr = decode_and_preprocess(image, size)
    return arr


def _load_model(path: Path, label: str):
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"{label} file not found: {path}",
        )
    try:
        model = tf.keras.models.load_model(path)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load {label.lower()}: {exc}",
        )
    output_size = int(model.output_shape[-1])
    if output_size != len(CLASS_NAMES):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                f"{label} {path.name} has {output_size} outputs; "
                f"expected {len(CLASS_NAMES)}"
            ),
        )
    return model


@lru_cache(maxsize=1)
def get_model():
    return _load_model(MODEL_PATH, "Model")


@lru_cache(maxsize=1)
def get_shape_model():
    return _load_model(SHAPE_MODEL_PATH, "Shape model")


def _run_prediction(image: str, load_model):
    pil, arr = decode_and_preprocess(image)
    model = load_model()
    probabilities = np.asarray(model.predict(arr, verbose=0)[0], dtype=np.float32)
    class_index = int(np.argmax(probabilities))
    return {
        "label": CLASS_NAMES[class_index],
        "class_index": class_index,
        "class_names": CLASS_NAMES,
        "confidence": round(float(probabilities[class_index]), 6),
        "probabilities": [round(float(p), 6) for p in probabilities],
        "width": pil.width,
        "height": pil.height,
    }


def predict_image(image: str):
    return _run_prediction(image, get_model)


def predict_shape(image: str):
    return _run_prediction(image, get_shape_model)


def predict_shapes_batch(images):
    """Razvrsti več slik v enem klicu modela; vrstni red sledi vhodu."""
    if not images:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="At least one image is required",
        )

    arrays = []
    for index, image in enumerate(images):
        try:
            _, arr = decode_and_preprocess(image)
        except HTTPException as exc:
            exc.detail = f"Sample {index}: {exc.detail}"
            raise
        arrays.append(arr)

    batch = np.concatenate(arrays, axis=0)
    model = get_shape_model()
    probabilities = np.asarray(model.predict(batch, verbose=0), dtype=np.float32)
    class_indices = np.argmax(probabilities, axis=1)
    return [PREDICTION_NAMES[int(index)] for index in class_indices]
