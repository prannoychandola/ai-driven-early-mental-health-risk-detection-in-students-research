"""Artifact loading and schema-checked, row-at-a-time model inference."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any
import math

import joblib
import numpy as np
import pandas as pd


def load_artifact(path: str | Path, allow_test_only: bool = False) -> dict[str, Any]:
    artifact_path = Path(path)
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}")
    # Joblib/pickle artifacts must come from a trusted source; loading an
    # untrusted artifact can execute arbitrary code.
    artifact = joblib.load(artifact_path)
    required = {"artifact_version", "pipeline", "model_name", "feature_columns", "classes", "numeric_features"}
    if not isinstance(artifact, dict) or not required.issubset(artifact):
        raise ValueError("Model artifact is missing required metadata.")
    if artifact["artifact_version"] != 1:
        raise ValueError("Unsupported model artifact version.")
    label_schema = artifact.get("label_schema")
    approval = label_schema.get("approval") if isinstance(label_schema, Mapping) else None
    if not isinstance(approval, Mapping):
        raise ValueError("Model artifact has no validated label provenance.")
    label_status = approval.get("status")
    if label_status == "test_only" and not allow_test_only:
        raise ValueError("Refusing to load a test-only model artifact outside an explicit test environment.")
    if label_status not in {"approved", "test_only"}:
        raise ValueError("Model artifact does not have an approved or explicitly test-only label schema.")
    columns = artifact["feature_columns"]
    numeric = artifact["numeric_features"]
    classes = artifact["classes"]
    if (not isinstance(columns, list) or not columns or
            any(not isinstance(column, str) or not column.strip() for column in columns) or
            len(set(columns)) != len(columns) or not isinstance(numeric, list) or
            any(not isinstance(column, str) for column in numeric) or not set(numeric).issubset(columns)):
        raise ValueError("Model artifact has an invalid feature schema.")
    if not isinstance(classes, list) or len(classes) < 2 or len(set(map(str, classes))) != len(classes):
        raise ValueError("Model artifact has invalid class metadata.")
    if not callable(getattr(artifact["pipeline"], "predict", None)):
        raise ValueError("Model artifact does not contain a prediction pipeline.")
    fitted_classes = getattr(artifact["pipeline"], "classes_", None)
    if fitted_classes is None or list(map(str, fitted_classes)) != list(map(str, classes)):
        raise ValueError("Model artifact class metadata does not match the fitted estimator.")
    return artifact


def validate_features(artifact: Mapping[str, Any], features: Mapping[str, Any]) -> pd.DataFrame:
    if not isinstance(features, Mapping) or not features:
        raise ValueError("features must be a non-empty object.")
    expected = set(artifact["feature_columns"])
    supplied = set(features)
    extra = sorted(supplied - expected)
    if extra:
        raise ValueError("Unexpected feature fields; use the model feature schema.")

    numeric_features = set(artifact["numeric_features"])
    row: dict[str, Any] = {}
    for column in artifact["feature_columns"]:
        value = features.get(column)
        if isinstance(value, (dict, list, tuple)):
            raise ValueError(f"Feature {column!r} must be a scalar value or null.")
        if value is not None and column in numeric_features:
            try:
                valid_number = not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
            except OverflowError:
                valid_number = False
            if not valid_number:
                raise ValueError(f"Feature {column!r} must be a finite number or null.")
            value = float(value)
        elif isinstance(value, str) and len(value) > 512:
            raise ValueError(f"Feature {column!r} must contain no more than 512 characters.")
        elif isinstance(value, (float, int)) and not isinstance(value, bool):
            try:
                if not math.isfinite(value):
                    raise ValueError(f"Feature {column!r} must be a finite scalar or null.")
            except OverflowError as exc:
                raise ValueError(f"Feature {column!r} must be a finite scalar or null.") from exc
        row[column] = value if value is not None else np.nan
    return pd.DataFrame([row], columns=artifact["feature_columns"])


def predict(artifact: Mapping[str, Any], features: Mapping[str, Any]) -> dict[str, Any]:
    frame = validate_features(artifact, features)
    pipeline = artifact["pipeline"]
    label = pipeline.predict(frame)[0]
    if hasattr(label, "item"):
        label = label.item()
    result: dict[str, Any] = {
        "prediction": str(label),
        "model": artifact["model_name"],
        "probabilities": None,
    }
    if callable(getattr(pipeline, "predict_proba", None)):
        probabilities = pipeline.predict_proba(frame)[0]
        classes = pipeline.classes_
        result["probabilities"] = {
            str(label.item() if hasattr(label, "item") else label): float(probability)
            for label, probability in zip(classes, probabilities, strict=True)
        }
    return result

