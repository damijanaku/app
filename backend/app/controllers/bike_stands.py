import json
import os
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException, status
import numpy as np
import tensorflow as tf
from .preprocessing_config import UNIVARIATE_PREPROCESSING

MODEL_DIR = Path(__file__).resolve().parents[2] / "ml_models"
UNIVARIATE_SAMPLE_PATH = MODEL_DIR / "univariate_sample.json"
DEFAULT_MODEL = "gru"
MODEL_FILES = {
    "gru": MODEL_DIR / "gru.keras",
    "lstm": MODEL_DIR / "mbajk_LSTM.keras",
}


def resolve_model_name(model_name=None) -> str:
    name = (model_name or DEFAULT_MODEL).strip().lower()
    if name not in MODEL_FILES:
        available = ", ".join(sorted(MODEL_FILES))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported model '{model_name}'. "
                f"Available models: {available}"
            ),
        )
    return name


def _load_json(path: Path, label: str):
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"{label} file not found: {path}",
        )
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load {label.lower()}: {exc}",
        )


def _make_compat_keras_copy(source: Path) -> str:
    """Ustvari združljivo kopijo modela za novejšo različico Keras."""
    handle, target = tempfile.mkstemp(suffix=".keras")
    os.close(handle)

    with zipfile.ZipFile(source) as zin, zipfile.ZipFile(
        target, "w", zipfile.ZIP_DEFLATED
    ) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "config.json":
                config = json.loads(data)

                def clean(node):
                    if isinstance(node, dict):
                        node.pop("input_axes", None)
                        node.pop("output_axes", None)
                        node.pop("quantization_config", None)
                        for value in node.values():
                            clean(value)
                    elif isinstance(node, list):
                        for value in node:
                            clean(value)

                clean(config)
                data = json.dumps(config).encode("utf-8")
            zout.writestr(item, data)

    return target


@lru_cache(maxsize=len(MODEL_FILES))
def get_univariate_model(model_name=DEFAULT_MODEL):
    name = resolve_model_name(model_name)
    model_path = MODEL_FILES[name]
    if not model_path.exists():
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Univariate model file not found: {model_path}",
        )

    try:
        return tf.keras.models.load_model(model_path, compile=False)
    except Exception:
        pass

    compat_path = None
    try:
        compat_path = _make_compat_keras_copy(model_path)
        return tf.keras.models.load_model(compat_path, compile=False)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load {name} model: {exc}",
        )
    finally:
        if compat_path and os.path.exists(compat_path):
            os.remove(compat_path)


def get_univariate_preprocessing():
    return UNIVARIATE_PREPROCESSING


def _get_sample_values():
    payload = _load_json(UNIVARIATE_SAMPLE_PATH, "Example sample")
    values = payload.get("values", [])
    if not isinstance(values, list) or not values:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Example sample file has no values",
        )
    return [float(value) for value in values]


def _prepare_input(values):
    spec = get_univariate_preprocessing()
    window_size = int(spec["window_size"])
    scaler = spec["scaler"]
    data_min = float(scaler["data_min"])
    data_max = float(scaler["data_max"])
    feature_min = float(scaler["feature_range"][0])
    feature_max = float(scaler["feature_range"][1])

    if len(values) != window_size:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Expected {window_size} values, got {len(values)}",
        )

    arr = np.asarray(values, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="All values must be finite numbers",
        )

    if np.any(arr < data_min) or np.any(arr > data_max):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "available_bike_stands values must be between "
                f"{data_min:g} and {data_max:g}"
            ),
        )

    scaled = (
        (arr - data_min) / (data_max - data_min)
        * (feature_max - feature_min)
        + feature_min
    )
    return scaled.astype(np.float32).reshape(1, window_size, 1)


def _inverse_transform(value: float) -> float:
    spec = get_univariate_preprocessing()
    scaler = spec["scaler"]
    data_min = float(scaler["data_min"])
    data_max = float(scaler["data_max"])
    feature_min = float(scaler["feature_range"][0])
    feature_max = float(scaler["feature_range"][1])

    return (
        (value - feature_min)
        / (feature_max - feature_min)
        * (data_max - data_min)
        + data_min
    )


def predict_bike_stands(values, model_name=DEFAULT_MODEL):
    spec = get_univariate_preprocessing()
    name = resolve_model_name(model_name)
    window_size = int(spec["window_size"])
    features = _prepare_input(values)

    model = get_univariate_model(name)
    scaled_prediction = float(
        np.asarray(model.predict(features, verbose=0)).reshape(-1)[0]
    )
    prediction = _inverse_transform(scaled_prediction)

    return {
        "prediction": float(prediction),
        "model": name,
        "input_count": int(len(values)),
        "window_size": window_size,
        "feature": spec["feature"],
        "scaled_prediction": scaled_prediction,
    }


def predict_bike_stands_batch(sequences, model_name=DEFAULT_MODEL):
    """Napove naslednjo vrednost za vsak vhodni niz v enem klicu modela."""
    if not sequences:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="At least one sample is required",
        )

    name = resolve_model_name(model_name)
    arrays = []
    for index, values in enumerate(sequences):
        try:
            arrays.append(_prepare_input(values))
        except HTTPException as exc:
            exc.detail = f"Sample {index}: {exc.detail}"
            raise

    batch = np.concatenate(arrays, axis=0)
    model = get_univariate_model(name)
    scaled_predictions = np.asarray(model.predict(batch, verbose=0)).reshape(-1)
    predictions = [_inverse_transform(float(value)) for value in scaled_predictions]
    return {
        "predictions": [float(p) for p in predictions],
        "model": name,
    }


def bike_stands_info():
    spec = get_univariate_preprocessing()
    return {
        "model": MODEL_FILES[DEFAULT_MODEL].name,
        "default_model": DEFAULT_MODEL,
        "available_models": {
            name: path.name for name, path in sorted(MODEL_FILES.items())
        },
        "feature": spec["feature"],
        "window_size": int(spec["window_size"]),
        "scaler": spec["scaler"],
    }


def bike_stands_example():
    values = _get_sample_values()
    return {
        "values": values,
        "count": len(values),
    }
