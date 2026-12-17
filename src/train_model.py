"""Leakage-safe model comparison for an explicitly labeled survey dataset."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_schema import FeatureSchemaSelector  # noqa: E402
from src.labels import validate_label_schema  # noqa: E402

LOGGER = logging.getLogger("mental_health.training")
METRICS = {
    "accuracy": "accuracy",
    "precision_weighted": make_scorer(precision_score, average="weighted", zero_division=0),
    "recall_weighted": make_scorer(recall_score, average="weighted", zero_division=0),
    "f1_weighted": make_scorer(f1_score, average="weighted", zero_division=0),
    "roc_auc_ovr_weighted": "roc_auc_ovr_weighted",
}


def load_dataset(path: Path) -> pd.DataFrame:
    """Load a spreadsheet without printing or logging any row-level values."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    frame = pd.read_excel(path)
    if frame.empty:
        raise ValueError("Dataset is empty.")
    if not frame.columns.is_unique:
        raise ValueError("Dataset has duplicate column names; rename them before training.")
    return frame


def prepare_data(
    frame: pd.DataFrame, target_column: str, feature_columns: list[str]
) -> tuple[pd.DataFrame, pd.Series]:
    """Validate labels and choose predictors without learning from validation folds."""
    if frame.empty:
        raise ValueError("Dataset is empty.")
    if not frame.columns.is_unique:
        raise ValueError("Dataset has duplicate column names; rename them before training.")
    if target_column not in frame.columns:
        raise ValueError(
            f"Target column {target_column!r} was not found. Select an explicitly labeled target; "
            "the training command never assumes the last column is the target."
        )
    y = frame[target_column].copy()
    if y.isna().any():
        raise ValueError("Target labels contain missing values; resolve or remove them before training.")
    if y.nunique(dropna=True) < 2:
        raise ValueError("Classification requires at least two distinct target labels.")

    if not feature_columns:
        raise ValueError("An explicit predictor feature schema is required; provide one or more --feature columns.")
    missing = [column for column in feature_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Feature columns were not found: {missing}")
    if target_column in feature_columns:
        raise ValueError("The target column cannot also be a feature.")
    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError("Feature columns must be unique.")
    selected = feature_columns

    # Schema-name exclusions are deterministic. Any data-derived filtering,
    # including target-copy and high-cardinality checks, is fit inside each CV fold.
    predictors = [
        column for column in selected if not FeatureSchemaSelector.is_identifier(column)
    ]
    if not predictors:
        raise ValueError("No predictor columns remain after identifier-field checks.")

    # Remove repeated feature profiles before any CV split so copies cannot land
    # in both training and validation folds. Conflicting labels for the same
    # reviewed feature profile require human resolution rather than guessing.
    labeled_profiles = frame.loc[:, [*predictors, target_column]]
    distinct_profiles = labeled_profiles.drop_duplicates()
    conflicting_profiles = distinct_profiles.loc[
        distinct_profiles.duplicated(subset=predictors, keep=False)
    ]
    if not conflicting_profiles.empty:
        raise ValueError(
            "Identical predictor profiles have conflicting target labels; resolve these duplicate-label conflicts before training."
        )
    duplicate_mask = labeled_profiles.duplicated(keep="first")
    duplicate_count = int(duplicate_mask.sum())
    cleaned = labeled_profiles.loc[~duplicate_mask].reset_index(drop=True)
    X = cleaned.loc[:, predictors].copy()
    X.attrs["duplicate_predictor_rows_removed"] = duplicate_count
    return X, cleaned[target_column].copy()


def make_models(random_state: int, calibration_folds: int = 3) -> dict[str, object]:
    models = {
        "dummy_majority": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=random_state
        ),
        "decision_tree": DecisionTreeClassifier(
            class_weight="balanced", random_state=random_state
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=random_state, n_jobs=1
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=random_state),
    }
    if calibration_folds >= 2:
        models["support_vector_machine"] = CalibratedClassifierCV(
            estimator=SVC(class_weight="balanced", random_state=random_state),
            method="sigmoid", cv=calibration_folds, ensemble=False,
        )
    return models


def make_pipeline(estimator: object) -> Pipeline | CalibratedClassifierCV:
    # Calibration has its own validation folds. Fit schema selection and all
    # preprocessing within each inner training fold, not before calibration.
    if isinstance(estimator, CalibratedClassifierCV):
        return clone(estimator).set_params(estimator=make_pipeline(estimator.estimator))
    numeric = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric, make_column_selector(dtype_include=np.number)),
            ("categorical", categorical, make_column_selector(dtype_exclude=np.number)),
        ],
        remainder="drop",
        sparse_threshold=0,
    )
    return Pipeline(
        steps=[
            ("feature_schema", FeatureSchemaSelector()),
            ("preprocessing", preprocessing),
            ("model", clone(estimator)),
        ]
    )


def compare_models(
    X: pd.DataFrame, y: pd.Series, folds: int = 5, random_state: int = 42
) -> tuple[dict[str, dict], str, dict[str, Pipeline | CalibratedClassifierCV], StratifiedKFold]:
    if folds < 2:
        raise ValueError("At least two cross-validation folds are required.")
    if random_state < 0:
        raise ValueError("Random seed must be a non-negative integer.")
    counts = y.value_counts(dropna=False)
    if len(counts) < 2 or y.isna().any():
        raise ValueError("At least two classes and no missing target labels are required.")
    if int(counts.min()) < folds:
        raise ValueError(
            f"Each target class needs at least {folds} examples for {folds}-fold stratified CV; "
            f"the rarest class has {int(counts.min())}."
        )
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    smallest_class = int(counts.min())
    # The largest outer validation fold can contain ceil(n / folds) examples.
    minimum_train_class = smallest_class - (smallest_class + folds - 1) // folds
    models = make_models(random_state, calibration_folds=min(3, minimum_train_class))
    pipelines = {name: make_pipeline(model) for name, model in models.items()}
    results: dict[str, dict] = {}

    for name, pipeline in pipelines.items():
        scores = cross_validate(
            pipeline, X, y, cv=cv, scoring=METRICS, return_train_score=False, error_score="raise"
        )
        results[name] = {
            metric: {
                "mean": float(np.mean(scores[f"test_{metric}"])),
                "std": float(np.std(scores[f"test_{metric}"])),
                "folds": [float(value) for value in scores[f"test_{metric}"]],
            }
            for metric in METRICS
        }
    best_name = max(
        results,
        key=lambda name: (
            results[name]["f1_weighted"]["mean"],
            results[name]["accuracy"]["mean"],
            name,
        ),
    )
    return results, best_name, pipelines, cv


def train(
    frame: pd.DataFrame,
    target_column: str,
    label_schema: dict,
    artifact_path: Path,
    report_path: Path,
    feature_columns: list[str] | None,
    folds: int = 5,
    random_state: int = 42,
    allow_test_schema: bool = False,
) -> dict:
    X, y = prepare_data(frame, target_column, feature_columns)
    validated_label_schema = validate_label_schema(label_schema, target_column, y, allow_test_schema)
    results, best_name, pipelines, cv = compare_models(X, y, folds, random_state)

    out_of_fold = cross_val_predict(pipelines[best_name], X, y, cv=cv, method="predict")
    labels = list(pd.unique(y))
    report = {
        "status": "research_only_requires_human_validated_labels",
        "data_provenance": "synthetic_test_only" if allow_test_schema else "approved_external_dataset",
        "target_column": target_column,
        "label_schema": validated_label_schema,
        "input_rows": int(len(frame)),
        "rows": int(len(X)),
        "predictor_columns": list(X.columns),
        "excluded_identifier_columns": [
            column
            for column in frame.columns
            if column != target_column and FeatureSchemaSelector.is_identifier(column)
        ],
        "duplicate_predictor_rows_removed": int(X.attrs.get("duplicate_predictor_rows_removed", 0)),
        "class_counts": {str(label): int(count) for label, count in y.value_counts().items()},
        "cross_validation": {"strategy": "StratifiedKFold", "folds": folds, "random_state": random_state},
        "selection_rule": "Highest mean weighted F1 across the same CV folds; accuracy breaks ties.",
        "models": results,
        "skipped_models": ({} if "support_vector_machine" in results else {
            "support_vector_machine": "Insufficient examples per class in an outer training fold for calibration."
        }),
        "svm_calibration_folds": (pipelines["support_vector_machine"].cv
                                  if "support_vector_machine" in results else None),
        "selected_model": best_name,
        "selected_model_out_of_fold_confusion_matrix": {
            "labels": [str(label) for label in labels],
            "matrix": confusion_matrix(y, out_of_fold, labels=labels).tolist(),
        },
        "selected_model_out_of_fold_per_class": classification_report(
            y, out_of_fold, labels=labels, target_names=[str(label) for label in labels],
            output_dict=True, zero_division=0,
        ),
        "metric_caveat": (
            "Cross-validation comparisons are exploratory and use the same folds for model selection; "
            "they are not an independent estimate of the selected model's generalization performance."
        ),
        "augmentation": "None. Synthetic augmentation is omitted because no validated method is justified for these mixed survey features.",
    }

    final_pipeline = pipelines[best_name].fit(X, y)
    # ensemble=False calibrates via inner out-of-fold predictions, then refits
    # one underlying pipeline on all training rows.
    fitted_predictor = (final_pipeline.calibrated_classifiers_[0].estimator
                        if isinstance(final_pipeline, CalibratedClassifierCV) else final_pipeline)
    fitted_selector = fitted_predictor.named_steps["feature_schema"]
    report["final_fit_schema"] = {
        "included_features": [str(column) for column in fitted_selector.selected_features_],
        "excluded_feature_count": len(fitted_selector.drop_reasons_),
        "exclusion_reasons": sorted(set(fitted_selector.drop_reasons_.values())),
    }
    classes = [
        item.item() if hasattr(item, "item") else item
        for item in final_pipeline.classes_
    ]
    artifact = {
        "artifact_version": 1,
        "pipeline": final_pipeline,
        "model_name": best_name,
        "target_column": target_column,
        "label_schema": validated_label_schema,
        "feature_columns": list(fitted_selector.selected_features_),
        "numeric_features": list(X.loc[:, fitted_selector.selected_features_].select_dtypes(include=np.number).columns),
        "classes": classes,
        "validation_summary": report["cross_validation"],
    }
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, artifact_path)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    LOGGER.info("Training completed", extra={"model": best_name, "rows": len(frame), "features": len(X.columns)})
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Path to a separately approved and labeled dataset")
    parser.add_argument("--target", required=True, help="Explicit human-validated target column")
    parser.add_argument("--label-schema", type=Path, required=True, help="Approved JSON label definitions and review metadata")
    parser.add_argument("--feature", action="append", dest="features", required=True, help="Reviewed predictor column; repeat to define the explicit feature schema")
    parser.add_argument("--artifact", type=Path, default=ROOT / "artifacts" / "model.joblib")
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "cv-results.json")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.folds < 2:
        parser.error("--folds must be at least 2")
    if args.seed < 0:
        parser.error("--seed must be a non-negative integer")
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    args = parse_args()
    try:
        frame = load_dataset(args.data)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"Cannot load the training dataset: {error}") from error
    try:
        label_schema = json.loads(args.label_schema.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"Cannot read the approved label schema: {error}") from error
    report = train(
        frame, args.target, label_schema, args.artifact, args.report,
        args.features, args.folds, args.seed,
    )
    print(json.dumps({"selected_model": report["selected_model"], "report": str(args.report), "artifact": str(args.artifact)}, indent=2))


if __name__ == "__main__":
    main()

