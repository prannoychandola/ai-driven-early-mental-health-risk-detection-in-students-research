"""Validation for approved, explicit classification-label definitions."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd


def _python_value(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def _label_key(value: Any) -> tuple[str, str]:
    value = _python_value(value)
    if value is None or not isinstance(value, (str, int, float, bool)):
        raise ValueError("Target labels must be simple text or numeric class values.")
    return type(value).__name__, json.dumps(value, ensure_ascii=False, allow_nan=False)


def validate_label_schema(
    schema: dict[str, Any], target_column: str, y: pd.Series, allow_test_schema: bool = False
) -> dict[str, Any]:
    if not isinstance(schema, dict) or schema.get("schema_version") != 1:
        raise ValueError("Label schema must be a JSON object with schema_version 1.")
    if schema.get("target_column") != target_column:
        raise ValueError("Label schema target_column must exactly match the selected target.")
    if not isinstance(schema.get("intended_construct"), str) or not schema["intended_construct"].strip():
        raise ValueError("Label schema must describe the intended construct.")

    classes = schema.get("classes")
    if not isinstance(classes, list) or len(classes) < 2:
        raise ValueError("Label schema must define at least two target classes.")
    values: list[tuple[str, str]] = []
    names: set[str] = set()
    for item in classes:
        if not isinstance(item, dict) or "value" not in item:
            raise ValueError("Every label class must define a value, name, and operational definition.")
        key = _label_key(item["value"])
        name = item.get("name")
        definition = item.get("definition")
        if not isinstance(name, str) or not name.strip() or not isinstance(definition, str) or not definition.strip():
            raise ValueError("Every label class must define a non-empty name and operational definition.")
        if key in values or name.strip() in names:
            raise ValueError("Label schema class values and names must be unique.")
        values.append(key)
        names.add(name.strip())

    observed = {_label_key(value) for value in pd.unique(y)}
    if observed != set(values):
        raise ValueError("Observed target classes must exactly match the approved label schema.")

    approval = schema.get("approval")
    if not isinstance(approval, dict):
        raise ValueError("Label schema must include approval metadata.")
    status = approval.get("status")
    if status != "approved" and not (allow_test_schema and status == "test_only"):
        raise ValueError("Training requires a human-approved label schema.")
    required_approval_fields = ("reference", "reviewer", "date")
    if any(not isinstance(approval.get(key), str) or not approval[key].strip() for key in required_approval_fields):
        raise ValueError("Approval metadata must include reference, reviewer, and date.")
    if not isinstance(schema.get("reference_procedure"), str) or not schema["reference_procedure"].strip():
        raise ValueError("Label schema must document how target labels were assigned.")

    return schema
