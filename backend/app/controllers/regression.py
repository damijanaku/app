from datetime import datetime
from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException, status
import numpy as np
import tensorflow as tf
from .preprocessing_config import REGRESSION_PREPROCESSING

MODEL_DIR = Path(__file__).resolve().parents[2] / "ml_models"
REGRESSION_MODEL_PATH = MODEL_DIR / "regression.keras"

RAW_COLUMNS = (
    "hour",
    "temperature",
    "humidity",
    "wind_speed",
    "visibility",
    "dew_point_temperature",
    "solar_radiation",
    "rainfall",
    "snowfall",
)

LOG_COLUMNS = ("solar_radiation", "wind_speed")
DATE_FORMATS = ("%d/%m/%Y", "%Y-%m-%d", "%d.%m.%Y")
TRAIN_DATE_MIN = datetime(2017, 12, 1)
TRAIN_DATE_MAX = datetime(2018, 11, 30)


@lru_cache(maxsize=1)
def get_regression_model():
    if not REGRESSION_MODEL_PATH.exists():
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Regression model file not found: {REGRESSION_MODEL_PATH}",
        )
    try:
        model = tf.keras.models.load_model(REGRESSION_MODEL_PATH)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load regression model: {exc}",
        )
    return model


def get_regression_preprocessing():
    return REGRESSION_PREPROCESSING


def _input_feature_count(model) -> int:
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    if len(input_shape) != 2 or input_shape[-1] is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unsupported regression model input shape: {input_shape}",
        )
    return int(input_shape[-1])


def _parse_date(value: str) -> datetime:
    text = value.strip()
    for fmt in DATE_FORMATS:
        try:
            parsed = datetime.strptime(text, fmt)
            break
        except ValueError:
            continue
    else:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="date must be in DD/MM/YYYY format",
        )

    if not TRAIN_DATE_MIN <= parsed <= TRAIN_DATE_MAX:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "date is outside the model's training range "
                "(01/12/2017 - 30/11/2018)"
            ),
        )
    return parsed


def _impute(values: dict, spec: dict) -> None:
    initial = spec["imputer"]["initial_statistics"]
    missing = {column for column in RAW_COLUMNS if values.get(column) is None}
    for column in missing:
        values[column] = float(initial[column])
    if not missing:
        return

    # Zaporedje že vsebuje korake, naučene med fit_transform v zvezku.
    sequence = spec["imputer"].get("imputation_sequence", [])
    for item in sequence:
        feature = item["feature"]
        if feature not in missing or feature not in values:
            continue
        prediction = float(item["intercept"])
        for neighbor, coef in zip(item["neighbors"], item["coef"]):
            prediction += float(coef) * float(values[neighbor])
        values[feature] = prediction


def build_features_from_row(row: dict) -> np.ndarray:
    """Vrstico podatkov pretvori v 20 značilk za regresijski model."""
    spec = get_regression_preprocessing()
    parsed_date = _parse_date(str(row["date"]))

    values = {}
    for column in RAW_COLUMNS:
        value = row.get(column)
        values[column] = None if value is None else float(value)
    values["day"] = float(parsed_date.day)
    values["year"] = float(parsed_date.year)
    values["month"] = float(parsed_date.month)

    _impute(values, spec)

    for column in LOG_COLUMNS:
        values[column] = float(np.log1p(max(values[column], 0.0)))

    values["wind_temp_interaction"] = values["wind_speed"] * values["temperature"]
    values["temp_dew_diff"] = values["temperature"] - values["dew_point_temperature"]
    values["feels_like_temp"] = (
        values["temperature"] - ((100.0 - values["humidity"]) / 5.0)
    )

    hour = values["hour"]
    values["part_of_day_night"] = 1.0 if hour <= 5 else 0.0
    values["part_of_day_morning"] = 1.0 if 5 < hour <= 11 else 0.0
    values["part_of_day_afternoon"] = 1.0 if 11 < hour <= 17 else 0.0
    values["part_of_day_evening"] = 1.0 if 17 < hour <= 23 else 0.0
    values["is_bad_weather"] = (
        1.0 if values["rainfall"] > 0 or values["snowfall"] > 0 else 0.0
    )

    mean = spec["scaler"]["mean"]
    scale = spec["scaler"]["scale"]
    feature_order = spec["feature_order"]

    vector = np.array(
        [(values[name] - mean[name]) / scale[name] for name in feature_order],
        dtype=np.float32,
    )
    if not np.all(np.isfinite(vector)):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Features must be finite numbers",
        )
    return vector


def _validate_features(features):
    model = get_regression_model()
    expected = _input_feature_count(model)

    if len(features) != expected:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Expected {expected} features, got {len(features)}",
        )

    values = np.asarray(features, dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Features must be finite numbers",
        )
    return model, values


def _predict_values(model, values: np.ndarray):
    predictions = model.predict(values, verbose=0)
    return np.asarray(predictions, dtype=np.float32)


def predict_regression(payload):
    """Sprejme surove podatke ali že pripravljen vektor značilk."""
    if isinstance(payload, dict):
        if "features" in payload and payload["features"] is not None:
            feature_input = payload["features"]
            model, vector = _validate_features(feature_input)
            batch = vector.reshape(1, -1)
        elif payload.get("date"):
            model = get_regression_model()
            vector = build_features_from_row(payload)
            batch = vector.reshape(1, -1)
        else:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    "Provide either 'features' or the raw row fields "
                    "including 'date' and 'hour'"
                ),
            )
    else:
        model, vector = _validate_features(payload)
        batch = vector.reshape(1, -1)

    output = _predict_values(model, batch)
    return {
        "prediction": float(output.reshape(-1)[0]),
        "input_count": int(batch.shape[-1]),
    }


def predict_regression_batch(samples):
    if not samples:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="At least one feature vector is required",
        )

    model = get_regression_model()
    expected = _input_feature_count(model)
    rows = []

    for index, features in enumerate(samples):
        if len(features) != expected:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"Sample {index}: expected {expected} features, "
                    f"got {len(features)}"
                ),
            )
        rows.append(features)

    values = np.asarray(rows, dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Features must be finite numbers",
        )

    output = _predict_values(model, values).reshape(-1)
    return {
        "predictions": [float(p) for p in output],
        "count": int(output.shape[0]),
        "input_count": expected,
    }


def predict_bike_rentals_batch(rows):
    """Napove rezultate za več vrstic podatkov v enem klicu modela."""
    if not rows:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="At least one sample is required",
        )

    model = get_regression_model()
    vectors = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Sample {index}: expected a JSON object",
            )
        if row.get("features") is not None:
            model_check, vector = _validate_features(row["features"])
            model = model_check
            vectors.append(vector)
        elif row.get("date"):
            vectors.append(build_features_from_row(row))
        else:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"Sample {index}: provide raw row fields including "
                    "'date' and 'hour'"
                ),
            )

    batch = np.stack(vectors).astype(np.float32).reshape(len(vectors), -1)
    if not np.all(np.isfinite(batch)):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Features must be finite numbers",
        )
    output = _predict_values(model, batch).reshape(-1)
    return {"predictions": [float(p) for p in output]}


def regression_info():
    model = get_regression_model()
    output_shape = model.output_shape
    if isinstance(output_shape, list):
        output_shape = output_shape[0]
    return {
        "model": REGRESSION_MODEL_PATH.name,
        "input_count": _input_feature_count(model),
        "output_shape": list(output_shape),
        "output_count": int(np.prod(output_shape[1:])) if len(output_shape) > 1 else 1,
        "raw_fields": list(RAW_COLUMNS),
        "date_format": "DD/MM/YYYY",
    }
