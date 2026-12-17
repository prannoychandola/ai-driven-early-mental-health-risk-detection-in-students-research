"""Fold-fitted schema filtering for identifiers, free text, and duplicate inputs."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class FeatureSchemaSelector(BaseEstimator, TransformerMixin):
    """Remove identifiers and high-cardinality text using each fit fold only."""

    IDENTIFIER_PATTERN = re.compile(
        r"(?:^|[^a-z])(?:email|e mail|full name|first name|last name|phone|mobile|"
        r"timestamp|time stamp|datetime|date of birth|student id|user id|response id|"
        r"record id|address|identifier)(?:$|[^a-z])",
        re.IGNORECASE,
    )
    SENSITIVE_PREDICTOR_PATTERN = re.compile(
        r"(?:^|[^a-z])(?:risk|diagnos(?:is|tic)|outcome|target|label|prediction|severity)(?:$|[^a-z])",
        re.IGNORECASE,
    )

    @staticmethod
    def normalized_name(column: Any) -> str:
        name = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(column))
        return re.sub(r"[^a-zA-Z0-9]+", " ", name).strip().casefold()

    @classmethod
    def is_identifier(cls, column: Any) -> bool:
        return bool(cls.IDENTIFIER_PATTERN.search(cls.normalized_name(column)))

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FeatureSchemaSelector":
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Model features must be supplied as a pandas DataFrame.")
        if X.empty or X.shape[1] == 0:
            raise ValueError("No predictor features were supplied.")
        self.input_features_ = list(X.columns)
        self.drop_reasons_: dict[str, str] = {}
        kept: list[str] = []
        n_rows = max(len(X), 1)

        for column in X.columns:
            series = X[column]
            if self.is_identifier(column):
                self.drop_reasons_[str(column)] = "identifier_or_direct_contact_field"
                continue
            if self.SENSITIVE_PREDICTOR_PATTERN.search(self.normalized_name(column)):
                self.drop_reasons_[str(column)] = "suspicious_target_or_outcome_name_requires_review"
                continue
            if y is not None and len(series) == len(y) and series.reset_index(drop=True).equals(
                pd.Series(y).reset_index(drop=True)
            ):
                self.drop_reasons_[str(column)] = "exact_copy_of_target"
                continue
            if series.isna().all():
                self.drop_reasons_[str(column)] = "entirely_missing"
                continue
            if series.nunique(dropna=True) <= 1:
                self.drop_reasons_[str(column)] = "constant_or_single_value"
                continue
            if any(series.equals(X[prior]) for prior in kept):
                self.drop_reasons_[str(column)] = "duplicate_predictor"
                continue
            if not pd.api.types.is_numeric_dtype(series.dtype):
                unique_count = int(series.nunique(dropna=True))
                text_limit = max(10, min(25, int(np.sqrt(n_rows) * 1.5)))
                if unique_count > text_limit:
                    self.drop_reasons_[str(column)] = "high_cardinality_text_or_free_response"
                    continue
            kept.append(column)

        if not kept:
            raise ValueError("No usable predictor features remain after fold-fitted schema checks.")
        self.selected_features_ = kept
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "selected_features_")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Model features must be supplied as a pandas DataFrame.")
        missing = [column for column in self.selected_features_ if column not in X.columns]
        if missing:
            raise ValueError(f"Missing required predictor columns: {missing}")
        return X.loc[:, self.selected_features_].copy()
